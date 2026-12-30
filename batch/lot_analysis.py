"""
COVID-19 Vaccine Lot-Level Analysis

Analyzes VAERS data to produce lot-level adverse event profiles.
Generates deployment maps with temporal windows and geographic distribution.

Usage:
    python batch/lot_analysis.py --processed-dir /path/to/vaers/processed
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ingest.vaers_raw.ingest import (
    deduplicate_vaers_reports,
    guard_frozen_output_dir,
    resolve_default_vaers_output_dir,
)
from pipeline.paths import VAERS_PROC_DIR


def load_processed(processed_dir: str) -> dict:
    """Load processed VAERS parquet files."""
    data = {}
    for name in ["covid_data", "covid_vax", "covid_symptoms"]:
        path = os.path.join(processed_dir, f"{name}.parquet")
        if os.path.exists(path):
            data[name] = pd.read_parquet(path)
            print(f"Loaded {name}: {len(data[name]):,} rows")
    return data


def build_lot_profile(data: dict) -> pd.DataFrame:
    """Build comprehensive lot-level profiles with temporal and geographic data.

    Aggregation rules:
    - Assigns each lot to its majority manufacturer (canonicalized PFIZER-BIONTECH -> PFIZER\\BIONTECH).
    - Uses 5th-95th percentile for deployment_days instead of min/max, preferring VAX_DATE over ONSET_DATE/RECVDATE.
    - Dedup: Deduplicates (VAERS_ID, VAX_LOT) prior to outcome/demographic aggregation so multi-dose/duplicate VAX rows never double-count patients.
    - Serious union: Computes serious as union of DIED | L_THREAT | HOSPITAL | DISABLE (never additive sum).
    """
    vax = data["covid_vax"].copy()
    main = deduplicate_vaers_reports(data["covid_data"])

    main_cols = [
        c for c in [
            "VAERS_ID", "VAX_DATE", "RECVDATE", "ONSET_DATE", "STATE",
            "DIED", "L_THREAT", "HOSPITAL", "DISABLE", "AGE_YRS", "SEX",
        ]
        if c in main.columns
    ]
    merged = vax[["VAERS_ID", "VAX_LOT", "VAX_MANU", "VAX_DOSE_SERIES"]].merge(
        main[main_cols],
        on="VAERS_ID", how="left"
    )
    merged = merged[merged["VAX_LOT"].notna() & (merged["VAX_LOT"].astype(str).str.strip() != "")].copy()
    merged["VAX_MANU_CLEAN"] = (
        merged["VAX_MANU"]
        .fillna("UNKNOWN")
        .astype(str)
        .replace({"PFIZER-BIONTECH": "PFIZER\\BIONTECH"})
    )

    # Parse and clean dates
    date_cols = [c for c in ["VAX_DATE", "ONSET_DATE", "RECVDATE"] if c in merged.columns]
    valid_start = pd.Timestamp("2020-12-01")
    valid_end = pd.Timestamp("2026-12-31")
    for col in date_cols:
        merged[col] = pd.to_datetime(merged[col], errors="coerce")
        bad = merged[col].notna() & ((merged[col] < valid_start) | (merged[col] > valid_end))
        merged.loc[bad, col] = pd.NaT

    if "VAX_DATE" in merged.columns:
        merged["best_date"] = merged["VAX_DATE"].fillna(merged["ONSET_DATE"]).fillna(merged["RECVDATE"])
    else:
        merged["best_date"] = merged["ONSET_DATE"].fillna(merged["RECVDATE"])

    # Deduplicate (VAERS_ID, VAX_LOT) BEFORE patient-level aggregation
    dedup = merged.drop_duplicates(subset=["VAERS_ID", "VAX_LOT"], keep="first").copy()

    # Majority manufacturer per lot (counted across unique VAERS_IDs)
    mfr_counts = (dedup.groupby(["VAX_LOT", "VAX_MANU_CLEAN"])["VAERS_ID"]
                  .nunique().reset_index(name="n"))
    majority_mfr = (mfr_counts.sort_values(["n", "VAX_MANU_CLEAN"], ascending=[False, True])
                    .drop_duplicates("VAX_LOT", keep="first")
                    [["VAX_LOT", "VAX_MANU_CLEAN"]]
                    .rename(columns={"VAX_MANU_CLEAN": "MAJORITY_MANU"}))
    dedup = dedup.merge(majority_mfr, on="VAX_LOT", how="left")

    dedup["is_died"] = dedup["DIED"] == "Y"
    dedup["is_lthreat"] = (dedup["L_THREAT"] == "Y") if "L_THREAT" in dedup.columns else False
    dedup["is_hosp"] = dedup["HOSPITAL"] == "Y"
    dedup["is_disab"] = dedup["DISABLE"] == "Y"
    dedup["is_serious"] = dedup["is_died"] | dedup["is_lthreat"] | dedup["is_hosp"] | dedup["is_disab"]

    # Aggregate by lot + majority manufacturer (1 row per unique patient-lot)
    lot_profile = dedup.groupby(["VAX_LOT", "MAJORITY_MANU"]).agg(
        report_count=("VAERS_ID", "nunique"),
        deaths=("is_died", "sum"),
        l_threat=("is_lthreat", "sum"),
        hospitalizations=("is_hosp", "sum"),
        disabilities=("is_disab", "sum"),
        serious=("is_serious", "sum"),
        earliest_date=("best_date", lambda x: x.quantile(0.05) if len(x.dropna()) >= 10 else x.min()),
        latest_date=("best_date", lambda x: x.quantile(0.95) if len(x.dropna()) >= 10 else x.max()),
        median_date=("best_date", "median"),
        mean_age=("AGE_YRS", "mean"),
        pct_female=("SEX", lambda x: (x == "F").mean() * 100),
        states_count=("STATE", lambda x: x.dropna().nunique()),
        top_state=("STATE", lambda x: x.value_counts().index[0] if len(x.dropna()) > 0 else None),
        top_state_pct=("STATE", lambda x: x.value_counts().iloc[0] / len(x.dropna()) * 100 if len(x.dropna()) > 0 else 0),
    ).reset_index().rename(columns={"MAJORITY_MANU": "VAX_MANU"})

    # 5th-95th percentile deployment window instead of min/max
    lot_profile["deployment_days"] = (
        lot_profile["latest_date"] - lot_profile["earliest_date"]
    ).dt.days
    lot_profile["death_rate_pct"] = (
        lot_profile["deaths"] / lot_profile["report_count"] * 100
    ).round(2)

    return lot_profile.sort_values("report_count", ascending=False)


def print_summary(lots: pd.DataFrame):
    """Print summary statistics."""
    total = lots["report_count"].sum()
    total_deaths = lots["deaths"].sum()
    total_serious = lots["serious"].sum()

    print(f"\nTotal lots: {len(lots):,}")
    print(f"Total patient-lot reports: {total:,}")
    print(f"Total deaths: {total_deaths:,}")
    print(f"Total serious (union): {total_serious:,}")

    for pct in [1, 5, 10]:
        n = max(1, len(lots) * pct // 100)
        top = lots.head(n)
        r = top["report_count"].sum()
        d = top["deaths"].sum()
        print(f"Top {pct}% ({n} lots): {r:,} reports ({100*r/total:.1f}%), {d:,} deaths ({100*d/total_deaths:.1f}%)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", default=resolve_default_vaers_output_dir())
    parser.add_argument("--allow-overwrite-frozen", action="store_true")
    args = parser.parse_args()

    guard_frozen_output_dir(args.processed_dir, allow_overwrite_frozen=args.allow_overwrite_frozen)
    data = load_processed(args.processed_dir)
    lots = build_lot_profile(data)

    # Save
    lots.to_parquet(os.path.join(args.processed_dir, "lot_deployment_map.parquet"), index=False)
    lots.to_csv(os.path.join(args.processed_dir, "lot_deployment_map.csv"), index=False)
    print_summary(lots)


if __name__ == "__main__":
    main()
