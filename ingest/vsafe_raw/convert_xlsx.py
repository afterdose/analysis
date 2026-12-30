"""
Convert v-safe FOIA xlsx files to parquet for fast reads.

The ICAN FOIA releases come as xlsx files which are slow to read.
This converts them to parquet once, for all subsequent analysis.

Usage:
    python ingest/vsafe_raw/convert_xlsx.py
"""

import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pipeline.paths import VSAFE_PROC_DIR, VSAFE_RAW_DIR

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=os.path.join(VSAFE_RAW_DIR, "freetext_updated"))
    parser.add_argument("--output-dir", default=os.path.join(VSAFE_PROC_DIR, "freetext"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.input_dir, "*.xlsx")))
    total_rows = 0

    for f in files:
        name = os.path.basename(f)
        if os.path.getsize(f) < 1000:
            print(f"SKIP {name} (too small)")
            continue

        outfile = os.path.join(args.output_dir, name.replace(".xlsx", ".parquet"))
        print(f"Converting {name}...")

        df = pd.read_excel(f, engine="openpyxl", dtype=str)
        rows = len(df)
        total_rows += rows

        symp = df["SYMPTOMS_DESCRIPTION"].notna().sum() if "SYMPTOMS_DESCRIPTION" in df.columns else 0
        syst = df["SYSTEMIC_REACTION_OTHER"].notna().sum() if "SYSTEMIC_REACTION_OTHER" in df.columns else 0
        hc = df["HEALTHCARE_VISITS_OTHER"].notna().sum() if "HEALTHCARE_VISITS_OTHER" in df.columns else 0

        print(f"  {rows:,} rows | symptoms: {symp:,} | systemic: {syst:,} | healthcare: {hc:,}")
        df.to_parquet(outfile, index=False)
        del df

    print(f"\nTotal rows across all files: {total_rows:,}")


if __name__ == "__main__":
    main()
