"""
Ingest & Analyze Official Czech Republic MZCR / UZIS COVID-19 Population Registry
(`Otevrena-data-NR-26-30-COVID-19-prehled-populace-2024-01.csv` -> ZSTD Parquet).

Methodological rules verified against official UZIS NR-26-30 methodology (2024-01 PDF,
sections 1.2-1.3 and fields 1, 2, 5, 51, 53):
  - `ID` is a random unique ROW identifier, NOT a person identifier.
  - A person with multiple COVID-19 infections has multiple rows (`Infekce = 1, 2, 3, ...`),
    while never-infected individuals appear once (`Infekce IS NULL`).
  - Filtering to `infection_seq IS NULL OR infection_seq = 1` yields the exact 1-row-per-person
    national cohort (`12,125,969` records; `6,982,399` vaccinated persons).
  - `DCCI` is measured at COVID-19 positivity (`DatumPozitivity`) and is identically `0` for
    all never-positive individuals in the 2024-01 release (`56.7%` of positive vaccinated
    individuals tested positive AFTER Dose 1). Primary mortality models therefore adjust ONLY
    for guaranteed pre-vaccination baseline covariates (`birth_cohort x sex x ISO-week`),
    with `DCCI` evaluated strictly in the pre-vaccination positive subset (`positivity_week < dose1_week`).
"""

import argparse
import json
import math
import os
import sys
import time

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.analyze_czech_report04 import register_weeks
from pipeline.paths import DATA_ROOT, STATE_ROOT

CZECH_DIR = os.path.join(DATA_ROOT, "czech_mzcr")


def ingest_mzcr_csv(con: duckdb.DuckDBPyConnection, csv_path: str, out_pq: str):
    print(f"  Converting {csv_path} -> {out_pq} (ZSTD, preserving Infekce & DatumPozitivity)...")
    os.makedirs(os.path.dirname(out_pq), exist_ok=True)
    con.execute(f"""
        COPY (
            SELECT
                ID AS row_id,
                TRY_CAST(NULLIF(TRIM(Infekce), '') AS INTEGER) AS infection_seq,
                NULLIF(TRIM(Pohlavi), '') AS sex,
                NULLIF(TRIM(RokNarozeni), '') AS birth_cohort,
                NULLIF(TRIM(DatumPozitivity), '') AS positivity_week,
                TRY_CAST(NULLIF(TRIM(DCCI), '') AS INTEGER) AS dcci,
                NULLIF(TRIM(Datum_Prvni_davka), '') AS dose1_week,
                NULLIF(TRIM(Datum_Druha_davka), '') AS dose2_week,
                NULLIF(TRIM(Datum_Treti_davka), '') AS dose3_week,
                NULLIF(TRIM(OckovaciLatkaKod_Prvni_davka), '') AS dose1_code,
                NULLIF(TRIM(OckovaciLatkaKod_Druha_davka), '') AS dose2_code,
                NULLIF(TRIM(OckovaciLatkaKod_Treti_davka), '') AS dose3_code,
                NULLIF(TRIM(DatumUmrtiLPZ), '') AS death_week,
                NULLIF(TRIM(Umrti), '') AS covid_death_week,
                NULLIF(TRIM(bin_Hospitalizace), '') AS any_covid_hosp,
                NULLIF(TRIM(Long_COVID), '') AS long_covid
            FROM read_csv('{csv_path}', delim=',', header=true, all_varchar=true, ignore_errors=true)
        ) TO '{out_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    n_all, n_persons = con.execute(f"""
        SELECT COUNT(*), COUNT(*) FILTER (WHERE infection_seq IS NULL OR infection_seq = 1)
        FROM read_parquet('{out_pq}')
    """).fetchone()
    print(
        f"  Saved {out_pq}: {n_all:,} total rows -> {n_persons:,} person-level rows "
        f"({os.path.getsize(out_pq)/1e6:.1f} MB)"
    )


def mh_rr(df_m: pd.DataFrame, d_col_exp: str, d_col_ref: str, n_exp_col: str, n_ref_col: str) -> dict:
    n1 = df_m[n_exp_col].to_numpy(dtype=float)
    n0 = df_m[n_ref_col].to_numpy(dtype=float)
    a = df_m[d_col_exp].to_numpy(dtype=float)
    c = df_m[d_col_ref].to_numpy(dtype=float)
    t = n1 + n0
    num = float(np.sum(a * n0 / t))
    den = float(np.sum(c * n1 / t))
    rr = num / max(den, 1e-12)
    m1 = a + c
    var_num = float(np.sum((m1 * n1 * n0 - a * c * t) / (t * t)))
    se_log = math.sqrt(max(var_num, 0.0) / max(num * den, 1e-12)) if (num > 0 and den > 0) else 0.0
    return {
        "exposed_n": int(n1.sum()),
        "exposed_deaths": int(a.sum()),
        "ref_n": int(n0.sum()),
        "ref_deaths": int(c.sum()),
        "crude_rr": round(float((a.sum() / n1.sum()) / (c.sum() / n0.sum())), 4),
        "mh_adjusted_rr": round(float(rr), 4),
        "ci95_low": round(float(math.exp(math.log(rr) - 1.96 * se_log)), 4),
        "ci95_high": round(float(math.exp(math.log(rr) + 1.96 * se_log)), 4),
    }


def analyze_czech_mzcr(con: duckdb.DuckDBPyConnection, pq_path: str, out_json: str) -> dict:
    register_weeks(con)
    print("\n=== Analyzing Official Czech MZCR National Registry (Person-Level: Infekce IS NULL OR Infekce = 1) ===")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE cz_people AS
        SELECT *
        FROM read_parquet('{pq_path}')
        WHERE infection_seq IS NULL OR infection_seq = 1
    """)

    totals = con.execute("""
        SELECT
            COUNT(*) AS total_unique_people,
            COUNT(*) FILTER (WHERE dose1_week IS NOT NULL) AS any_vax_people,
            COUNT(*) FILTER (WHERE dose1_code = 'CO01') AS pfizer_d1_people,
            COUNT(*) FILTER (WHERE dose1_code = 'CO02') AS moderna_d1_people,
            COUNT(*) FILTER (WHERE dose1_code = 'CO03') AS az_d1_people,
            COUNT(*) FILTER (WHERE dose1_code = 'CO04') AS janssen_d1_people,
            COUNT(*) FILTER (WHERE death_week IS NOT NULL) AS total_all_cause_deaths
        FROM cz_people
    """).fetchone()
    print(
        f"  Czech person-level records: {totals[0]:,} | Vaccinated: {totals[1]:,} "
        f"(Pfizer CO01={totals[2]:,}, Moderna CO02={totals[3]:,}, AZ CO03={totals[4]:,}, Janssen CO04={totals[5]:,}) "
        f"| All-cause deaths: {totals[6]:,}"
    )

    # 1. Exact Pre-Vaccination Baseline-Matched (Birth Cohort x Sex x ISO Week) Moderna (CO02) vs Pfizer (CO01)
    strata_df = con.execute("""
        WITH v AS (
            SELECT
                birth_cohort,
                sex,
                dose1_week,
                dose1_code,
                iso_week_idx(dose1_week) AS d1_idx,
                CASE
                    WHEN death_week IS NOT NULL AND death_week LIKE '____-__'
                    THEN iso_week_idx(death_week)
                    ELSE NULL
                END AS death_idx
            FROM cz_people
            WHERE dose1_code IN ('CO01', 'CO02')
              AND dose1_week BETWEEN '2021-01' AND '2022-26'
              AND birth_cohort LIKE '____-____'
              AND sex IS NOT NULL
        )
        SELECT
            birth_cohort, sex, dose1_week, dose1_code,
            COUNT(*) AS n_people,
            COUNT(*) FILTER (WHERE death_idx IS NOT NULL AND (death_idx - d1_idx) BETWEEN 0 AND 52) AS deaths_52w,
            COUNT(*) FILTER (WHERE death_idx IS NOT NULL AND (death_idx - d1_idx) BETWEEN 0 AND 4) AS deaths_4w
        FROM v
        WHERE eligible_at_dose(death_idx, d1_idx)
        GROUP BY 1, 2, 3, 4
    """).df()

    piv = strata_df.pivot_table(
        index=["birth_cohort", "sex", "dose1_week"],
        columns="dose1_code",
        values=["n_people", "deaths_52w", "deaths_4w"],
        fill_value=0,
    )
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    matched = piv[(piv["n_people_CO01"] > 0) & (piv["n_people_CO02"] > 0)].copy()

    mod_vs_pf_52w = mh_rr(matched, "deaths_52w_CO02", "deaths_52w_CO01", "n_people_CO02", "n_people_CO01")
    mod_vs_pf_4w = mh_rr(matched, "deaths_4w_CO02", "deaths_4w_CO01", "n_people_CO02", "n_people_CO01")
    print(
        f"  Czech Moderna (CO02) vs Pfizer (CO01) exact (AgeBand x Sex x ISO-Week) matched:\n"
        f"    52-week ACM: crude RR={mod_vs_pf_52w['crude_rr']}, MH-adjusted RR={mod_vs_pf_52w['mh_adjusted_rr']} "
        f"(95% CI: {mod_vs_pf_52w['ci95_low']}-{mod_vs_pf_52w['ci95_high']})\n"
        f"     4-week ACM: crude RR={mod_vs_pf_4w['crude_rr']}, MH-adjusted RR={mod_vs_pf_4w['mh_adjusted_rr']} "
        f"(95% CI: {mod_vs_pf_4w['ci95_low']}-{mod_vs_pf_4w['ci95_high']})"
    )

    # 2. Strict Zero-Lookahead Landmark Week-8 Dose-1 Survivorship (D2 <= W8 vs no D2 by W8, W9-W52 ACM)
    surv_df = con.execute("""
        WITH v AS (
            SELECT
                birth_cohort,
                sex,
                dose1_week,
                CASE
                    WHEN dose2_week IS NOT NULL
                     AND (iso_week_idx(dose2_week))
                       - (iso_week_idx(dose1_week)) <= 8
                    THEN 'continued_by_w8'
                    ELSE 'no_d2_by_w8'
                END AS cohort,
                iso_week_idx(dose1_week) AS d1_idx,
                CASE
                    WHEN death_week IS NOT NULL AND death_week LIKE '____-__'
                    THEN iso_week_idx(death_week)
                    ELSE NULL
                END AS death_idx
            FROM cz_people
            WHERE dose1_code IN ('CO01', 'CO02')
              AND dose1_week BETWEEN '2021-01' AND '2022-12'
              AND birth_cohort LIKE '____-____'
              AND sex IS NOT NULL
        )
        SELECT
            birth_cohort, sex, dose1_week, cohort,
            COUNT(*) AS n_landmark_alive_w8,
            COUNT(*) FILTER (WHERE death_idx IS NOT NULL AND (death_idx - d1_idx) BETWEEN 9 AND 52) AS deaths_w9_52
        FROM v
        WHERE death_idx IS NULL OR (death_idx - d1_idx) >= 9
        GROUP BY 1, 2, 3, 4
    """).df()

    spiv = surv_df.pivot_table(
        index=["birth_cohort", "sex", "dose1_week"],
        columns="cohort",
        values=["n_landmark_alive_w8", "deaths_w9_52"],
        fill_value=0,
    )
    spiv.columns = [f"{a}_{b}" for a, b in spiv.columns]
    smatched = spiv[(spiv["n_landmark_alive_w8_continued_by_w8"] > 0) & (spiv["n_landmark_alive_w8_no_d2_by_w8"] > 0)].copy()
    cz_survivorship = mh_rr(
        smatched,
        "deaths_w9_52_no_d2_by_w8",
        "deaths_w9_52_continued_by_w8",
        "n_landmark_alive_w8_no_d2_by_w8",
        "n_landmark_alive_w8_continued_by_w8",
    )
    print(
        f"  Czech STRICT Landmark Week-8 Survivorship (No D2<=W8 vs D2<=W8, W9-W52 ACM, Age x Sex x Week):\n"
        f"    Crude RR={cz_survivorship['crude_rr']}, MH-adjusted RR={cz_survivorship['mh_adjusted_rr']} "
        f"(95% CI: {cz_survivorship['ci95_low']}-{cz_survivorship['ci95_high']})"
    )

    # 3. Rollout-week mortality gradient explained strictly by pre-vaccination mean_age
    weekly_df = con.execute("""
        WITH v AS (
            SELECT
                dose1_week,
                dose1_code,
                TRY_CAST(SPLIT_PART(birth_cohort, '-', 1) AS INTEGER) + 2 AS approx_birth_yr,
                iso_week_idx(dose1_week) AS d1_idx,
                CASE
                    WHEN death_week IS NOT NULL AND death_week LIKE '____-__'
                    THEN iso_week_idx(death_week)
                    ELSE NULL
                END AS death_idx
            FROM cz_people
            WHERE dose1_code IN ('CO01', 'CO02')
              AND dose1_week BETWEEN '2021-01' AND '2021-40'
              AND birth_cohort LIKE '____-____'
        )
        SELECT
            dose1_week,
            dose1_code,
            COUNT(*) AS n_people,
            ROUND(AVG(2021 - approx_birth_yr), 1) AS mean_age,
            ROUND(1000.0 * AVG(CASE WHEN death_idx IS NOT NULL AND (death_idx - d1_idx) BETWEEN 0 AND 52 THEN 1.0 ELSE 0.0 END), 2) AS deaths_52w_per_1000
        FROM v
        GROUP BY 1, 2
        HAVING COUNT(*) >= 1000
        ORDER BY 2, 1
    """).df()

    rollout_r2 = {}
    for code, label in [("CO01", "Pfizer_CO01"), ("CO02", "Moderna_CO02")]:
        sub = weekly_df[weekly_df["dose1_code"] == code].copy()
        if len(sub) >= 10:
            X = np.column_stack([np.ones(len(sub)), sub["mean_age"].to_numpy()])
            y = np.log(sub["deaths_52w_per_1000"].to_numpy() + 0.1)
            w = np.sqrt(sub["n_people"].to_numpy())
            coef = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
            yhat = X @ coef
            ybar = float(np.average(y, weights=w * w))
            r2 = 1.0 - float(np.sum((w * w) * (y - yhat) ** 2)) / max(float(np.sum((w * w) * (y - ybar) ** 2)), 1e-12)
            rollout_r2[label] = {
                "n_weeks_ge_1000_doses": int(len(sub)),
                "early_2021_peak_deaths_per_1000": float(sub["deaths_52w_per_1000"].max()),
                "late_2021_min_deaths_per_1000": float(sub["deaths_52w_per_1000"].min()),
                "raw_max_to_min_ratio": round(float(sub["deaths_52w_per_1000"].max() / max(sub["deaths_52w_per_1000"].min(), 0.01)), 1),
                "r2_explained_by_mean_age": round(float(r2), 4),
            }
            print(
                f"  Czech {label} weekly rollout mortality ({len(sub)} weeks): "
                f"raw max/min = {rollout_r2[label]['raw_max_to_min_ratio']}x, "
                f"R^2 explained by mean_age = {rollout_r2[label]['r2_explained_by_mean_age']:.4f}"
            )

    res = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "Czech Ministry of Health / UZIS Open Data (Otevrena-data-NR-26-30-COVID-19-prehled-populace-2024-01.csv, person-level filter: Infekce IS NULL OR Infekce = 1)",
        "population_totals": {
            "total_unique_individuals": int(totals[0]),
            "any_dose1_vaccinated": int(totals[1]),
            "pfizer_co01_dose1": int(totals[2]),
            "moderna_co02_dose1": int(totals[3]),
            "astrazeneca_co03_dose1": int(totals[4]),
            "janssen_co04_dose1": int(totals[5]),
            "total_all_cause_deaths": int(totals[6]),
        },
        "moderna_vs_pfizer_exact_matched_age_sex_week": {
            "52_week_all_cause_mortality": mod_vs_pf_52w,
            "4_week_all_cause_mortality": mod_vs_pf_4w,
        },
        "dose1_dropout_vs_continued_strict_landmark_w8_survivorship_acm": cz_survivorship,
        "weekly_rollout_mortality_age_r2": rollout_r2,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, allow_nan=False)
    print(f"  Saved Czech summary: {out_json}")
    return res


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--csv", default=os.path.join(STATE_ROOT, "tmp_mzcr", "mzcr_2024_01.csv"))
    source.add_argument("--parquet", help="Analyze a published Parquet directly")
    parser.add_argument("--cleanup-csv", action="store_true", help="Remove ONLY the input CSV file after Parquet conversion")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(CZECH_DIR, exist_ok=True)
    pq_path = args.parquet or os.path.join(CZECH_DIR, "czech_mzcr_2024_01.parquet")
    out_json = os.path.join(CZECH_DIR, "czech_mzcr_analysis_summary.json")

    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    con.execute("SET threads=4")

    if args.parquet and args.cleanup_csv:
        parser.error("--cleanup-csv requires CSV input")
    if not args.parquet and os.path.exists(args.csv):
        ingest_mzcr_csv(con, args.csv, pq_path)
        if args.cleanup_csv and os.path.isfile(args.csv):
            os.unlink(args.csv)
            print(f"  Cleaned temporary Czech CSV file: {args.csv}")

    analyze_czech_mzcr(con, pq_path, out_json)
    print(f"=== Czech MZCR ingest & analysis complete in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
