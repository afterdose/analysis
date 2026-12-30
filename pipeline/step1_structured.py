"""
Step 1: Extract Structured Data from V-Safe Health Check-Ins

Extracts the 25GB CSV from its zip, converts to parquet via DuckDB,
then deletes the CSV. Also converts registrants and vaccinations.

Requires ~25GB free disk temporarily for the CSV extraction.
Uses all_varchar=true for consistent key types across tables.

Usage:
    python pipeline/step1_structured.py
"""

import os
import subprocess
import sys
import time

import duckdb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import VSAFE_PROC_DIR, VSAFE_RAW_DIR

OUTPUT_DIR = os.path.join(VSAFE_PROC_DIR, "structured")
RAW_DIR = os.path.join(VSAFE_RAW_DIR, "prepopulated")

CHECKIN_COLS = """
    SURVEY_STATIC_ID, REGISTRANT_CODE, STARTED_ON, DAYS_SINCE,
    ABDOMINAL_PAIN, CHILLS, DIARRHEA, FATIGUE, FEELING_TODAY,
    FEVER, HAD_SYMPTOMS, HEADACHE, HEALTH_IMPACT, HEALTH_NOW,
    VACCINE_CAUSED_HEALTH_ISSUES, HEALTHCARE_VISITS,
    ITCHING, JOINT_PAINS, MUSCLE_OR_BODY_ACHES, NAUSEA, PAIN,
    PREGNANT, RASH_OUTSIDE_INJECTION_SITE, REDNESS,
    SITE_REACTION, SWELLING, SYSTEMIC_REACTION,
    TEMPERATURE_FAHRENHEIT, TESTED_POSITIVE, TESTED_POSITIVE_DATE,
    VOMITING
"""


def convert_checkins():
    """Extract and convert the 25GB health check-in CSV."""
    print("=== Step 1a: Health Check-Ins ===")
    zip_path = f"{RAW_DIR}/consolidated_health_checkin.zip"
    csv_path = f"{RAW_DIR}/consolidated_health_checkin.csv"
    out_dir = f"{OUTPUT_DIR}/checkins"
    outfile = f"{out_dir}/health_checkins.parquet"
    os.makedirs(out_dir, exist_ok=True)

    # Extract CSV if not already present
    if not os.path.exists(csv_path):
        print(f"  Extracting {zip_path}...")
        t0 = time.time()
        subprocess.run(["unzip", "-o", zip_path, "-d", RAW_DIR], check=True)
        print(f"  Extracted in {time.time() - t0:.0f}s")
    else:
        print(f"  CSV already extracted: {csv_path}")

    # Convert with DuckDB — all_varchar for consistent types
    print(f"  Converting to parquet...")
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    con.execute("SET preserve_insertion_order=false")

    # Use store_rejects to count dropped rows
    con.execute(f"""
        COPY (
            SELECT {CHECKIN_COLS}
            FROM read_csv('{csv_path}',
                delim=',', header=true, all_varchar=true,
                ignore_errors=true, store_rejects=true,
                max_line_size=1048576)
        ) TO '{outfile}' (FORMAT PARQUET, COMPRESSION ZSTD,
                          ROW_GROUP_SIZE 500000)
    """)

    elapsed = time.time() - t0
    n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{outfile}')").fetchone()[0]
    size = os.path.getsize(outfile) / 1e6

    # Check for rejected rows
    try:
        rejects = con.execute("SELECT COUNT(*) FROM reject_errors").fetchone()[0]
        print(f"  Rejected rows: {rejects:,}")
    except Exception:
        print(f"  Rejected rows: unknown (store_rejects may not be supported)")

    print(f"  Wrote {n:,} rows, {size:.0f}MB, {elapsed:.0f}s")

    # Clean up the 25GB CSV
    if os.path.exists(csv_path) and os.path.exists(outfile):
        os.remove(csv_path)
        print(f"  Deleted extracted CSV to reclaim disk space")

    return n


def consolidated_csv(name):
    standard = os.path.join(RAW_DIR, f"consolidated_{name}.csv")
    alternate = os.path.join(RAW_DIR, f"consolidated_{name}[1].csv")
    return alternate if not os.path.isfile(standard) and os.path.isfile(alternate) else standard


def convert_vaccinations():
    """Convert vaccinations CSV to parquet with all_varchar."""
    print("\n=== Step 1b: Vaccinations ===")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    con = duckdb.connect()
    csv_path = consolidated_csv("vaccinations")
    outfile = f"{OUTPUT_DIR}/vaccinations.parquet"

    # Parse VACCINATION_DATE to DATE for consistent type downstream.
    # Keep all_varchar for keys (REGISTRANT_CODE, ZIP_CODE etc).
    con.execute(f"""
        COPY (
            SELECT * REPLACE (
                CAST(try_strptime(VACCINATION_DATE, '%m/%d/%Y') AS DATE) AS VACCINATION_DATE,
                TRY_CAST(DOSE_NUMBER AS INTEGER) AS DOSE_NUMBER
            )
            FROM read_csv('{csv_path}',
                delim=',', header=true, all_varchar=true)
        ) TO '{outfile}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{outfile}')").fetchone()[0]
    print(f"  {n:,} rows")

    # Warn if date parsing produced unexpected NULLs
    null_dates = con.execute(f"""
        SELECT COUNT(*)
        FROM read_parquet('{outfile}')
        WHERE VACCINATION_DATE IS NULL
    """).fetchone()[0]
    if null_dates > 0:
        pct = 100 * null_dates / n
        print(f"  WARNING: {null_dates:,} rows ({pct:.1f}%) have NULL VACCINATION_DATE after parsing")
        if pct > 5.0:
            raise ValueError(f"Too many NULL dates ({pct:.1f}%) — check date format")

    return n


def convert_registrants():
    """Convert registrants CSV to parquet with all_varchar."""
    print("\n=== Step 1c: Registrants ===")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    con = duckdb.connect()
    csv_path = consolidated_csv("registrants")
    outfile = f"{OUTPUT_DIR}/registrants.parquet"

    # Registrants has REGISTRANT_CODE, ZIP_CODE, SEX, REGISTERED_DATE.
    # No VACCINATION_DATE or DOSE_NUMBER — those are in vaccinations.
    con.execute(f"""
        COPY (
            SELECT *
            FROM read_csv('{csv_path}',
                delim=',', header=true, all_varchar=true)
        ) TO '{outfile}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{outfile}')").fetchone()[0]
    print(f"  {n:,} rows")
    return n


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    t0 = time.time()

    n_checkins = convert_checkins()
    n_vax = convert_vaccinations()
    n_reg = convert_registrants()

    elapsed = time.time() - t0
    print(f"\n=== Step 1 Complete ({elapsed:.0f}s) ===")
    print(f"  Check-ins: {n_checkins:,}")
    print(f"  Vaccinations: {n_vax:,}")
    print(f"  Registrants: {n_reg:,}")


if __name__ == "__main__":
    main()
