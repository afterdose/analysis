"""
VAERS Raw Data Ingestion

Processes raw domestic VAERS annual ZIP or CSV files from vaers.hhs.gov/data/datasets.html.

VAERS consists of three CSV files per year (all carrying VAERS_ID and ORDER):
  - {YEAR}VAERSDATA.csv    - Patient demographics, onset dates, symptoms text, ORDER
  - {YEAR}VAERSSYMPTOMS.csv - MedDRA-coded symptom terms (up to 5 per row), ORDER
  - {YEAR}VAERSVAX.csv     - Vaccine info: VAX_TYPE, manufacturer, lot number, dose, ORDER

Default product scope includes both primary/monovalent (`COVID19`) and bivalent (`COVID19-2`)
COVID-19 vaccine rows while excluding unrelated co-administered non-COVID vaccines from
vaccine and lot counts.

Usage:
    python -m ingest.vaers_raw.ingest --data-dir /path/to/raw --output-dir /path/to/vaers/processed
"""

import argparse
import glob
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pipeline.paths import STATE_ROOT, VAERS_PROC_DIR, VAERS_RAW_DIR

# Versioned COVID-19 VAERS product scope (monovalent/updated COVID19 + bivalent COVID19-2)
COVID_VAX_TYPES = ("COVID19", "COVID19-2")
DEFAULT_VAERS_PROC_DIR = os.path.join(STATE_ROOT, "work", "vaers", "processed")


def _frozen_vaers_dirs() -> set[str]:
    """Protect baseline data and the sources of all staged VAERS tables."""
    protected = {os.path.realpath(os.path.join(STATE_ROOT, "data", "vaers", "processed"))}
    for path in glob.glob(os.path.join(STATE_ROOT, "*", "*_data", "vaers", "processed")):
        protected.add(os.path.realpath(path))
    for bundle in glob.glob(os.path.join(STATE_ROOT, "release_staging", "*")):
        for fname in ("vaers_covid_data.parquet", "vaers_covid_vax.parquet", "vaers_lot_analysis_clean.parquet"):
            p = os.path.join(bundle, "tables", fname)
            if os.path.lexists(p):
                protected.add(os.path.dirname(os.path.realpath(p)))
    return protected


def guard_frozen_output_dir(output_dir: str, allow_overwrite_frozen: bool = False) -> None:
    """Refuse to write into any directory backing a staged bundle."""
    if allow_overwrite_frozen:
        return
    real_out = os.path.realpath(os.path.expanduser(output_dir))
    if real_out in _frozen_vaers_dirs():
        raise RuntimeError(
            f"REFUSING TO OVERWRITE FROZEN VAERS BASELINE DIRECTORY: {output_dir} (resolves to {real_out}). "
            "Pass an isolated --output-dir (e.g. /path/to/work/vaers/processed) "
            "or explicitly pass --allow-overwrite-frozen."
        )


def resolve_default_vaers_output_dir() -> str:
    """Resolve safe default output dir: $VSAFE_DATA_DIR/vaers/processed if set, else $VSAFE_STATE_DIR/work/vaers/processed."""
    env_dir = os.environ.get("VSAFE_DATA_DIR")
    if env_dir:
        return os.path.join(os.path.abspath(os.path.expanduser(env_dir)), "vaers", "processed")
    return DEFAULT_VAERS_PROC_DIR


# Known COVID-19 vaccine manufacturers in VAERS
COVID_MANUFACTURERS = {
    "PFIZER\\BIONTECH", "MODERNA", "JANSSEN",
    "PFIZER-BIONTECH", "NOVAVAX",
}

# Manufacturer-specific canonical lot extractors
# These extract the canonical token from a cleaned lot string.
# Patterns are ordered: try the most specific first.
LOT_EXTRACTORS = {
    "PFIZER\\BIONTECH": [
        re.compile(r'([A-Z]{2}\d{4})'),
        re.compile(r'(\d{5}[A-Z]{2})'),
    ],
    "PFIZER-BIONTECH": [
        re.compile(r'([A-Z]{2}\d{4})'),
        re.compile(r'(\d{5}[A-Z]{2})'),
    ],
    "MODERNA": [
        re.compile(r'(\d{3}[A-Z]\d{2}2?[A-Z])'),
        re.compile(r'([A-Z]{2}\d{4}[A-Z])'),
        re.compile(r'^(\d{6})$'),
    ],
    "JANSSEN": [
        re.compile(r'(\d{3}[A-Z]\d{2}[A-Z])'),
        re.compile(r'^(\d{7})$'),
    ],
    "NOVAVAX": [
        re.compile(r'(\d{4}MF\d{2,3}[A-Z]?)'),
    ],
}

# Junk lot strings to exclude
JUNK_LOTS = {
    "unknown", "unk", "n/a", "na", "none", "nolot",
    "lot", "notavailable", "notrecorded", "pending",
    "notavail", "moderna", "pfizer", "janssen", "johnson",
    "pfizerbiontec", "pfizerbiontech", "johnsonjohnson",
    "covid19", "covid", "000000", "0000", "asku",
}


def extract_zips(data_dir: str) -> list[str]:
    """Extract all VAERS zip files in data_dir."""
    extracted = []
    for zf in sorted(glob.glob(os.path.join(data_dir, "*.zip"))):
        print(f"Extracting {zf}...")
        with zipfile.ZipFile(zf, "r") as z:
            z.extractall(data_dir)
        extracted.append(zf)
    return extracted


def load_vaers_year(data_dir: str, year: int) -> dict[str, pd.DataFrame]:
    """Load all three VAERS CSVs for a given year (directly from {year}VAERSData.zip if present, else loose CSVs)."""
    files = {}
    zip_path = os.path.join(data_dir, f"{year}VAERSData.zip")
    if os.path.isfile(zip_path):
        with zipfile.ZipFile(zip_path, "r") as zf:
            for suffix, name in [("DATA", "data"), ("SYMPTOMS", "symptoms"), ("VAX", "vax")]:
                member = f"{year}VAERS{suffix}.csv"
                if member in zf.namelist():
                    with zf.open(member) as fh:
                        df = pd.read_csv(fh, encoding="latin-1", low_memory=False)
                    files[name] = df
                    print(f"  {year} {suffix} (zip): {len(df):,} rows, {len(df.columns)} cols")
        return files

    for suffix, name in [("DATA", "data"), ("SYMPTOMS", "symptoms"), ("VAX", "vax")]:
        path = os.path.join(data_dir, f"{year}VAERS{suffix}.csv")
        if os.path.exists(path):
            df = pd.read_csv(path, encoding="latin-1", low_memory=False)
            files[name] = df
            print(f"  {year} {suffix}: {len(df):,} rows, {len(df.columns)} cols")
    return files


def load_all_years(data_dir: str, years: range = range(2020, 2027)) -> dict[str, pd.DataFrame]:
    """Load and concatenate VAERS data across all years."""
    all_data = {"data": [], "symptoms": [], "vax": []}
    for year in years:
        year_files = load_vaers_year(data_dir, year)
        for key in all_data:
            if key in year_files:
                all_data[key].append(year_files[key])
    result = {}
    for key, dfs in all_data.items():
        if dfs:
            result[key] = pd.concat(dfs, ignore_index=True)
            print(f"\nCombined {key}: {len(result[key]):,} rows")
    return result


def inventory_vax_types(vax_df: pd.DataFrame) -> dict:
    """Census every VAX_TYPE code before filtering, including COVID19 / COVID19-2 overlap."""
    vt_series = vax_df["VAX_TYPE"].fillna("").astype(str).str.strip()
    tmp = pd.DataFrame({"VAX_TYPE": vt_series, "VAERS_ID": vax_df["VAERS_ID"]})
    grouped = (
        tmp.groupby("VAX_TYPE", as_index=False)
        .agg(rows=("VAERS_ID", "size"), distinct_vaers_ids=("VAERS_ID", "nunique"))
        .sort_values("rows", ascending=False)
    )
    c1_ids = set(tmp.loc[tmp["VAX_TYPE"] == "COVID19", "VAERS_ID"].unique())
    c2_ids = set(tmp.loc[tmp["VAX_TYPE"] == "COVID19-2", "VAERS_ID"].unique())
    return {
        "total_vax_rows": int(len(vax_df)),
        "total_distinct_vaers_ids": int(vax_df["VAERS_ID"].nunique()),
        "n_distinct_vax_types": int(len(grouped)),
        "covid19_distinct_vaers_ids": int(len(c1_ids)),
        "covid19_2_distinct_vaers_ids": int(len(c2_ids)),
        "covid19_and_covid19_2_overlap_ids": int(len(c1_ids & c2_ids)),
        "covid19_or_covid19_2_union_ids": int(len(c1_ids | c2_ids)),
        "vax_types": [
            {"vax_type": str(r.VAX_TYPE), "rows": int(r.rows), "distinct_vaers_ids": int(r.distinct_vaers_ids)}
            for r in grouped.itertuples(index=False)
        ],
    }


def filter_covid_vaccines(
    data: dict[str, pd.DataFrame],
    vax_types: tuple[str, ...] = COVID_VAX_TYPES,
) -> dict[str, pd.DataFrame]:
    """Filter to specified COVID-19 vaccine-type codes (default: COVID19 and COVID19-2).

    Filter the VAX frame itself on VAX_TYPE.isin(vax_types),
    not just the VAERS_IDs. This keeps unrelated co-administered non-COVID
    vaccines (flu, shingles, etc.) out of vaccine and lot counts while
    retaining all DATA and SYMPTOMS rows for matching VAERS_IDs.
    """
    vax = data["vax"]
    vt_clean = vax["VAX_TYPE"].fillna("").astype(str).str.strip()
    allowed = tuple(vax_types)

    # Filter VAX rows strictly to allowed COVID vaccine types
    covid_vax = vax[vt_clean.isin(allowed)].copy()
    covid_ids = set(covid_vax["VAERS_ID"].unique())

    filtered = {
        "vax": covid_vax,  # Only allowed COVID vaccine rows, excluding co-administered non-COVID vaccines
        "data": data["data"][data["data"]["VAERS_ID"].isin(covid_ids)].copy(),
        "symptoms": data["symptoms"][data["symptoms"]["VAERS_ID"].isin(covid_ids)].copy(),
    }

    print(f"Product scope VAX_TYPE IN {list(allowed)}:")
    for key, df in filtered.items():
        print(f"  COVID-19 filtered {key}: {len(df):,} rows ({df['VAERS_ID'].nunique():,} distinct VAERS_IDs)")

    # Report any co-administered non-COVID vaccine rows excluded from VAX
    old_vax = vax[vax["VAERS_ID"].isin(covid_ids)]
    non_covid = old_vax[~old_vax["VAX_TYPE"].fillna("").astype(str).str.strip().isin(allowed)]
    if len(non_covid) > 0:
        leaked_mfrs = non_covid["VAX_MANU"].value_counts().head(10)
        print(f"\nExcluded {len(non_covid):,} co-administered non-COVID vax rows:")
        for mfr, n in leaked_mfrs.items():
            print(f"  {mfr}: {n:,}")

    return filtered


NDC_PREFIXES = re.compile(r'^(?:59267|80777|59676|80631)')

def normalize_lot_string(lot: str) -> str:
    """Basic normalization: uppercase, strip whitespace/punctuation."""
    if not isinstance(lot, str):
        return ""
    s = lot.strip().upper()
    for prefix in ["LOT#", "LOT #", "LOT:", "LOT ", "PFIZER ", "MODERNA ", "JANSSEN ", "NOVAVAX "]:
        if s.startswith(prefix):
            s = s[len(prefix):].strip()
    s = re.sub(r'[^A-Z0-9]', '', s)
    if NDC_PREFIXES.match(s):
        return ''
    return s


def is_junk_lot(lot_normalized) -> bool:
    """Check if a normalized lot string is junk."""
    if lot_normalized is None or not isinstance(lot_normalized, str) or len(lot_normalized) <= 2:
        return True
    lower = lot_normalized.lower().replace(" ", "")
    if lower in JUNK_LOTS:
        return True
    # Pure numbers under 4 digits are likely junk
    if lot_normalized.isdigit() and len(lot_normalized) < 4:
        return True
    return False


def extract_canonical_lot(lot_normalized: str, manufacturer: str):
    """Extract the canonical lot token using manufacturer-specific patterns.

    Returns the canonical token, or None if missing, junk, or no pattern matches.
    """
    if not lot_normalized or is_junk_lot(lot_normalized):
        return None

    mfr_key = str(manufacturer).strip().upper() if manufacturer else ""
    if not mfr_key:
        return None

    # Find matching extractor
    for pattern_mfr, extractors in LOT_EXTRACTORS.items():
        if pattern_mfr in mfr_key or mfr_key in pattern_mfr:
            for extractor in extractors:
                m = extractor.search(lot_normalized)
                if m:
                    tok = m.group(1)
                    return None if is_junk_lot(tok) else tok
            break

    # No pattern matched — return None (unparsed, excluded from concentration)
    return None


def deduplicate_vaers_reports(main_df: pd.DataFrame) -> pd.DataFrame:
    """Apply a single consistent VAERS follow-up report policy (1 row per VAERS_ID).

    Per the HHS/CDC VAERS Data Use Guide, follow-up reports share the same VAERS_ID
    across yearly releases. To prevent both double-counting and loss of serious
    outcomes reported only on an initial or follow-up submission:
      - Sort submissions chronologically (by parsed RECVDATE then original row order).
      - Keep the latest submission's demographic/date attributes per VAERS_ID.
      - Compute binary serious flags (DIED, L_THREAT, HOSPITAL, DISABLE) as the
        logical union ('Y' if recorded as 'Y' on ANY submission for that VAERS_ID).
    """
    df = main_df.copy()
    if df["VAERS_ID"].is_unique:
        return df

    df["_orig_idx"] = np.arange(len(df))
    if "RECVDATE" in df.columns:
        df["_recv_dt"] = pd.to_datetime(df["RECVDATE"], errors="coerce")
        df = df.sort_values(["VAERS_ID", "_recv_dt", "_orig_idx"], na_position="first")
    else:
        df = df.sort_values(["VAERS_ID", "_orig_idx"])

    latest = df.drop_duplicates(subset=["VAERS_ID"], keep="last").set_index("VAERS_ID")
    # Fast vectorized union for serious flags across all submissions per VAERS_ID
    for flag in ("DIED", "L_THREAT", "HOSPITAL", "DISABLE"):
        if flag in df.columns:
            has_y = (df[flag] == "Y").groupby(df["VAERS_ID"]).any()
            latest.loc[has_y[has_y].index, flag] = "Y"

    drop_cols = [c for c in ("_orig_idx", "_recv_dt") if c in latest.columns]
    return latest.drop(columns=drop_cols).reset_index()


def lot_analysis(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Compute adverse event counts per vaccine lot.

    Aggregation rules:
    - Only COVID vaccine rows (non-COVID filtered upstream)
    - Lot strings normalized (including PFIZER-BIONTECH and NOVAVAX), junk excluded
    - Dates parsed before min/max, not string-sorted
    - Consistent 1-row-per-VAERS_ID follow-up union + (VAERS_ID, VAX_LOT) dedup
    - serious_count computed as regulatory union (DIED | L_THREAT | HOSPITAL | DISABLE)
    """
    vax = data["vax"].copy()
    main = deduplicate_vaers_reports(data["data"])

    # Normalize and extract canonical lot tokens (preserving VAX_LOT_RAW if recomputing)
    if "VAX_LOT_RAW" not in vax.columns:
        vax["VAX_LOT_RAW"] = vax["VAX_LOT"]
    vax["VAX_LOT_NORM"] = vax["VAX_LOT_RAW"].apply(normalize_lot_string)
    vax["VAX_LOT"] = vax.apply(
        lambda r: extract_canonical_lot(r["VAX_LOT_NORM"], r.get("VAX_MANU", "")),
        axis=1
    )

    # Filter out empty/junk/unparsed lot numbers
    before = len(vax)
    vax = vax[vax["VAX_LOT"].apply(lambda x: not is_junk_lot(x))].copy()
    print(f"Lot normalization: {before:,} -> {len(vax):,} rows "
          f"({before - len(vax):,} junk/empty removed)")

    vax["VAX_MANU_CLEAN"] = (
        vax["VAX_MANU"]
        .fillna("UNKNOWN")
        .astype(str)
        .replace({"PFIZER-BIONTECH": "PFIZER\\BIONTECH"})
    )

    raw_variants = (
        vax.groupby("VAX_LOT")["VAX_LOT_RAW"]
        .nunique()
        .reset_index(name="n_raw_variants")
    )

    # Merge vax with main data
    main_cols = [
        c for c in [
            "VAERS_ID", "DIED", "L_THREAT", "HOSPITAL", "DISABLE",
            "ONSET_DATE", "RECVDATE", "AGE_YRS", "SEX", "SYMPTOM_TEXT",
        ]
        if c in main.columns
    ]
    merged = vax.merge(main[main_cols], on="VAERS_ID", how="left")

    # Parse dates before aggregating
    merged["RECVDATE_DT"] = pd.to_datetime(merged["RECVDATE"], errors="coerce")
    merged["ONSET_DATE_DT"] = pd.to_datetime(merged["ONSET_DATE"], errors="coerce")

    # Floor dates to 2020-12-01 (COVID vaccines didn't exist before)
    date_floor = pd.Timestamp("2020-12-01")
    merged.loc[merged["RECVDATE_DT"] < date_floor, "RECVDATE_DT"] = pd.NaT
    merged.loc[merged["ONSET_DATE_DT"] < date_floor, "ONSET_DATE_DT"] = pd.NaT

    # Deduplicate (VAERS_ID, VAX_LOT) so multi-dose/duplicate VAX rows never double-count a patient
    dedup = merged.drop_duplicates(subset=["VAERS_ID", "VAX_LOT"], keep="first").copy()

    # Assign each lot to its majority manufacturer across unique reports
    mfr_counts = (
        dedup.groupby(["VAX_LOT", "VAX_MANU_CLEAN"])["VAERS_ID"]
        .nunique()
        .reset_index(name="n")
    )
    lot_mfr = (
        mfr_counts.sort_values(["n", "VAX_MANU_CLEAN"], ascending=[False, True])
        .drop_duplicates("VAX_LOT", keep="first")[["VAX_LOT", "VAX_MANU_CLEAN"]]
        .rename(columns={"VAX_MANU_CLEAN": "PRIMARY_MANU"})
    )

    dedup["is_died"] = dedup["DIED"] == "Y"
    dedup["is_lthreat"] = (dedup["L_THREAT"] == "Y") if "L_THREAT" in dedup.columns else False
    dedup["is_hosp"] = dedup["HOSPITAL"] == "Y"
    dedup["is_disab"] = dedup["DISABLE"] == "Y"
    dedup["is_serious"] = dedup["is_died"] | dedup["is_lthreat"] | dedup["is_hosp"] | dedup["is_disab"]

    # Aggregate by normalized lot (1 row per unique patient-lot)
    lot_stats = dedup.groupby("VAX_LOT").agg(
        total_reports=("VAERS_ID", "nunique"),
        death_count=("is_died", "sum"),
        l_threat_count=("is_lthreat", "sum"),
        hospitalized_count=("is_hosp", "sum"),
        disabled_count=("is_disab", "sum"),
        serious_count=("is_serious", "sum"),
        earliest_date=("RECVDATE_DT", "min"),
        latest_date=("RECVDATE_DT", "max"),
        mean_age=("AGE_YRS", "mean"),
    ).reset_index()

    lot_stats = lot_stats.merge(raw_variants, on="VAX_LOT", how="left")
    lot_stats = lot_stats.merge(lot_mfr, on="VAX_LOT", how="left")
    lot_stats["VAX_MANU"] = lot_stats["PRIMARY_MANU"]
    lot_stats = lot_stats.drop(columns=["PRIMARY_MANU"])

    lot_stats = lot_stats.sort_values("total_reports", ascending=False)

    # Report normalization impact
    n_collapsed = (lot_stats["n_raw_variants"] > 1).sum()
    print(f"Lots with multiple raw variants: {n_collapsed:,}")

    return lot_stats


def normalize_vax_lots(data):
    """Apply canonical lot normalization to the vax frame."""
    vax = data["vax"].copy()
    if "VAX_LOT_RAW" not in vax.columns:
        vax["VAX_LOT_RAW"] = vax["VAX_LOT"]
    vax["VAX_LOT_NORM"] = vax["VAX_LOT_RAW"].apply(normalize_lot_string)
    vax["VAX_LOT"] = vax.apply(
        lambda r: extract_canonical_lot(r["VAX_LOT_NORM"], r.get("VAX_MANU", "")),
        axis=1
    )
    raw_n = vax["VAX_LOT_RAW"].dropna().nunique()
    canon_n = vax["VAX_LOT"].dropna().nunique()
    unparsed = vax["VAX_LOT"].isna().sum()
    print(f"Lot normalization: {raw_n:,} raw -> {canon_n:,} canonical, {unparsed:,} unparsed/missing")
    # unparsed/missing lots stay as None (never empty string)
    data["vax"] = vax
    return data


def save_processed(data: dict[str, pd.DataFrame], lot_stats: pd.DataFrame,
                   output_dir: str, only_vax_and_lots: bool = False):
    """Save processed data as parquet files."""
    os.makedirs(output_dir, exist_ok=True)

    keys = ["vax"] if only_vax_and_lots else list(data.keys())
    for key in keys:
        if key in data:
            df = data[key]
            path = os.path.join(output_dir, f"covid_{key}.parquet")
            df.to_parquet(path, index=False)
            print(f"Saved {path}: {len(df):,} rows")

    lot_path = os.path.join(output_dir, "covid_lot_analysis.parquet")
    lot_stats.to_parquet(lot_path, index=False)
    print(f"Saved {lot_path}: {len(lot_stats):,} lots")

    csv_path = os.path.join(output_dir, "covid_lot_analysis.csv")
    lot_stats.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Ingest and process raw VAERS data")
    parser.add_argument("--data-dir", default=VAERS_RAW_DIR,
                        help="Directory containing VAERS zip/csv files")
    parser.add_argument("--output-dir", default=resolve_default_vaers_output_dir(),
                        help="Isolated output directory for processed VAERS parquets (refuses frozen directories by default)")
    parser.add_argument("--allow-overwrite-frozen", action="store_true",
                        help="Explicitly allow writing into frozen VAERS baseline directories (not recommended)")
    parser.add_argument("--skip-extract", action="store_true",
                        help="Skip zip extraction (CSVs already extracted or read directly from ZIPs)")
    parser.add_argument("--recompute-from-processed", action="store_true",
                        help="Re-normalize VAX_LOT from VAX_LOT_RAW and recompute lot stats using existing covid_{data,vax}.parquet")
    parser.add_argument("--vax-types", default=",".join(COVID_VAX_TYPES),
                        help="Comma-separated VAERS VAX_TYPE codes to include (default: COVID19,COVID19-2)")
    parser.add_argument("--inventory-out", default=None,
                        help="Optional JSON path to write pre-filter VAX_TYPE census")
    args = parser.parse_args()
    guard_frozen_output_dir(args.output_dir, allow_overwrite_frozen=args.allow_overwrite_frozen)
    vax_types = tuple(t.strip() for t in args.vax_types.split(",") if t.strip())

    if args.recompute_from_processed:
        print("\n=== Loading existing processed covid_data & covid_vax ===")
        covid_data = {
            "data": pd.read_parquet(os.path.join(args.output_dir, "covid_data.parquet")),
            "vax": pd.read_parquet(os.path.join(args.output_dir, "covid_vax.parquet")),
        }
        print(f"  covid_data: {len(covid_data['data']):,} rows")
        print(f"  covid_vax:  {len(covid_data['vax']):,} rows")
    else:
        print("\n=== Loading VAERS data (directly from annual ZIPs if present) ===")
        data = load_all_years(args.data_dir)

        print("\n=== Pre-filter VAX_TYPE inventory ===")
        inv = inventory_vax_types(data["vax"])
        print(
            f"  Total VAX rows: {inv['total_vax_rows']:,} | Distinct VAERS_IDs: {inv['total_distinct_vaers_ids']:,} | "
            f"Distinct VAX_TYPEs: {inv['n_distinct_vax_types']} | "
            f"COVID19={inv['covid19_distinct_vaers_ids']:,}, COVID19-2={inv['covid19_2_distinct_vaers_ids']:,}, "
            f"overlap={inv['covid19_and_covid19_2_overlap_ids']:,}, union={inv['covid19_or_covid19_2_union_ids']:,}"
        )
        if args.inventory_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.inventory_out)), exist_ok=True)
            with open(args.inventory_out, "w", encoding="utf-8") as f:
                json.dump(inv, f, indent=2)
            print(f"  Saved pre-filter VAX_TYPE inventory to {args.inventory_out}")

        print("\n=== Filtering to COVID-19 vaccines ===")
        covid_data = filter_covid_vaccines(data, vax_types=vax_types)

    print("\n=== Running lot-level analysis ===")
    lot_stats = lot_analysis(covid_data)

    # Summary stats
    total_lots = len(lot_stats)
    total_reports = lot_stats["total_reports"].sum()
    total_deaths = lot_stats["death_count"].sum()
    total_serious = lot_stats["serious_count"].sum()
    print(f"\nTotal COVID-19 vaccine lots: {total_lots:,}")
    print(f"Total patient-lot reports: {total_reports:,}")
    print(f"Total deaths: {total_deaths:,}")
    print(f"Total serious (union): {total_serious:,}")

    print(f"\nTop 10 lots by report count:")
    print(lot_stats[["VAX_LOT", "VAX_MANU", "total_reports", "death_count",
                      "serious_count", "mean_age"]].head(10).to_string(index=False))

    # Concentration at different thresholds
    print(f"\nConcentration analysis:")
    for min_reports in [1, 10, 50, 100]:
        subset = lot_stats[lot_stats["total_reports"] >= min_reports]
        n = len(subset)
        top_1pct = subset.head(max(1, round(0.01 * n)))
        pct_reports = 100 * top_1pct["total_reports"].sum() / subset["total_reports"].sum()
        pct_deaths = 100 * top_1pct["death_count"].sum() / max(1, subset["death_count"].sum())
        print(f"  min {min_reports:>3d} reports: {n:,} lots, "
              f"top 1% = {pct_reports:.1f}% reports, {pct_deaths:.1f}% deaths")

    print("\n=== Saving processed data ===")
    covid_data = normalize_vax_lots(covid_data)
    save_processed(covid_data, lot_stats, args.output_dir,
                   only_vax_and_lots=args.recompute_from_processed)

    print("\nDone.")


if __name__ == "__main__":
    main()
