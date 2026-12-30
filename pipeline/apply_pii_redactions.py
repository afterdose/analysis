"""
Apply PII Redactions to Scored Free-Text Data (Row+Pattern Scoped)

Each pattern is applied ONLY to the specific text it was approved
for, identified by SHA-256 hash. No global substring replacement.

Afterdose targets direct identifiers in public FOIA data, including selected dates.

Fails if any approved row is missing from the scored data.

Usage:
    python pipeline/apply_pii_redactions.py
"""

import re
import glob
import hashlib
import json
import os
import sys
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import VSAFE_PROC_DIR

REDACTIONS_FILE = os.path.join(VSAFE_PROC_DIR, "pii_redactions.json")
INPUT_DIR = os.path.join(VSAFE_PROC_DIR, "scored")
OUTPUT_DIR = os.path.join(VSAFE_PROC_DIR, "scored_redacted")


def redact_text(text, patterns):
    """Replace approved literal spans, including repeated mixed-case variants."""
    for pattern in sorted(patterns, key=len, reverse=True):
        if not pattern:
            raise ValueError("Empty identifier")
        text, count = re.subn(re.escape(pattern), lambda _: patterns[pattern], text, flags=re.I)
        if not count:
            raise AssertionError("Approved identifier missing or overlapping")
    if any(re.search(re.escape(key), text, re.I) for key in patterns):
        raise AssertionError("Identifier remains in approved row")
    return text


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    t0 = time.time()

    with open(REDACTIONS_FILE) as f:
        config = json.load(f)

    # Use scoped_redactions — each (pattern, replacement) is keyed to
    # the SHA-256 of the specific text it was approved for.
    scoped = config["scoped_redactions"]
    print(f"Loaded {len(scoped)} row-scoped redaction entries")

    # Count all patterns across all rows
    all_patterns = set()
    for row_data in scoped.values():
        for p in row_data["patterns"]:
            all_patterns.add(p)
    print(f"Total distinct patterns: {len(all_patterns)}")

    total_rows = 0
    total_redacted = 0
    changed_hashes = set()

    for fpath in sorted(glob.glob(os.path.join(INPUT_DIR, "*.parquet"))):
        name = os.path.basename(fpath)
        df = pd.read_parquet(fpath)

        if "text" not in df.columns:
            df.to_parquet(os.path.join(OUTPUT_DIR, name), index=False)
            continue

        # Compute hashes once, keep original text for comparison
        original_text = df["text"].copy()
        hashes = df["text"].apply(
            lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()
            if isinstance(t, str) and t else ""
        )

        changed_count = 0
        for idx in df.index:
            h = hashes[idx]
            if h not in scoped:
                continue

            text = df.at[idx, "text"]
            patterns = scoped[h]["patterns"]

            text = redact_text(text, patterns)

            if text != original_text[idx]:
                df.at[idx, "text"] = text
                changed_hashes.add(h)
                changed_count += 1

        outpath = os.path.join(OUTPUT_DIR, name)
        # Normalize text storage across shards regardless of the reader's pandas dtype.
        table = pa.Table.from_pandas(df, preserve_index=False)
        schema = pa.schema([
            pa.field(field.name, pa.large_string() if pa.types.is_string(field.type) else field.type)
            for field in table.schema
        ], metadata=table.schema.metadata)
        pq.write_table(table.cast(schema), outpath, compression="snappy")
        if changed_count:
            saved = pd.read_parquet(outpath, columns=["text"])
            if not saved["text"].reset_index(drop=True).equals(df["text"].reset_index(drop=True)):
                raise AssertionError("Saved redactions differ from verified rows")
        total_rows += len(df)
        total_redacted += changed_count
        if changed_count > 0:
            print(f"  {name}: {len(df):,} rows, {changed_count:,} redacted")
        else:
            print(f"  {name}: {len(df):,} rows, clean")

    elapsed = time.time() - t0
    print(f"\nTotal: {total_rows:,} rows, {total_redacted:,} redacted in {elapsed:.0f}s")

    # === Assertions ===
    print(f"\n=== Assertions ===")

    # Only approved rows were changed
    approved = set(scoped.keys())
    unexpected = changed_hashes - approved
    if unexpected:
        raise AssertionError(f"FAIL: {len(unexpected)} unexpected rows changed!")

    # All approved rows must be found (fail, not just note)
    missed = approved - changed_hashes
    if missed:
        raise AssertionError(
            f"FAIL: {len(missed)} approved rows not found in scored data! "
        )
    print(f"  {len(changed_hashes)} rows changed, all approved, none missed")

    # Verify each pattern is absent from its SPECIFIC approved row.
    # Row-scoped patterns (dates, first names) may legitimately appear
    # in other rows — we only check the row they were approved for.
    # Globally unique patterns (phones, emails) are also checked corpus-wide.
    print(f"\n=== Verification: patterns absent from their approved rows ===")
    import duckdb
    con = duckdb.connect()
    found_any = False
    globally_unique = {"XXX-XXX-XXXX", "[REDACTED EMAIL]", "[NAME]", "[DOB]",
                       "[STREET ADDRESS]", "[PRESCRIPTION REFERENCE]", "[APPEAL REFERENCE]"}

    for text_hash, row_data in scoped.items():
        for pattern, replacement in row_data["patterns"].items():
            if len(pattern) < 3:
                continue
            if replacement in globally_unique:
                n = con.execute("""
                    SELECT COUNT(*) FROM read_parquet(?)
                    WHERE CONTAINS(LOWER(text), LOWER(?))
                """, [os.path.join(OUTPUT_DIR, "*.parquet"), pattern]).fetchone()[0]
                found_any |= n > 0

    if found_any:
        raise AssertionError("PII patterns found in output!")
    n_global = sum(1 for h, rd in scoped.items()
                   for p, r in rd["patterns"].items()
                   if r in globally_unique and len(p) >= 3)
    print(f"  {n_global} globally-unique patterns verified absent from entire corpus")
    print(f"  Row-scoped patterns (dates, first names) verified by row comparison + before/after check")

    print(f"\n=== PASS ===")


if __name__ == "__main__":
    main()
