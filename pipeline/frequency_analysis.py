"""
Free-Text Frequency Analysis (DuckDB)

Frequency analysis of the v-safe free-text corpus using DuckDB
for memory-efficient processing. Runs in ~30 seconds on the full
7.1M-entry corpus without loading everything into Python memory.

Produces:
  - exact_frequency.parquet: every unique text + count + pct + n_registrants
  - word_frequency.parquet: single word frequencies

Output: $VSAFE_DATA_DIR/vsafe/processed/frequency/

Usage:
    python pipeline/frequency_analysis.py
"""

import os
import sys
import time

import duckdb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import VSAFE_PROC_DIR

OUTPUT_DIR = os.path.join(VSAFE_PROC_DIR, "frequency")
SCORED_DIR = os.path.join(VSAFE_PROC_DIR, "scored_redacted")  # PII-redacted


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    con = duckdb.connect()
    con.execute("SET memory_limit='2GB'")

    t0 = time.time()

    # Total count
    total = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{SCORED_DIR}/*.parquet')"
    ).fetchone()[0]
    print(f"Total entries: {total:,}", flush=True)

    # Total distinct registrants
    total_reg = con.execute(
        f"SELECT COUNT(DISTINCT REGISTRANT_CODE) FROM read_parquet('{SCORED_DIR}/*.parquet')"
    ).fetchone()[0]
    print(f"Total distinct registrants: {total_reg:,}", flush=True)

    # === Exact text frequency ===
    print("\n=== Exact Text Frequency ===", flush=True)
    con.execute(f"""
        COPY (
            SELECT LOWER(TRIM(text)) as text,
                   COUNT(*) as count,
                   ROUND(COUNT(*) * 100.0 / {total}, 4) as pct,
                   COUNT(DISTINCT REGISTRANT_CODE) as n_registrants
            FROM read_parquet('{SCORED_DIR}/*.parquet')
            WHERE text IS NOT NULL
            GROUP BY LOWER(TRIM(text))
            ORDER BY count DESC
        ) TO '{OUTPUT_DIR}/exact_frequency.parquet'
          (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    stats = con.execute(f"""
        SELECT COUNT(*) as unique_texts,
               SUM(CASE WHEN count = 1 THEN 1 ELSE 0 END) as singletons
        FROM read_parquet('{OUTPUT_DIR}/exact_frequency.parquet')
    """).fetchone()
    print(f"  Unique texts: {stats[0]:,}")
    print(f"  Singletons: {stats[1]:,}")

    # Coverage
    print("\n  Coverage by top N:")
    for n in [10, 50, 100, 500, 1000, 5000, 10000, 50000]:
        cumul = con.execute(f"""
            SELECT SUM(count) FROM (
                SELECT count FROM read_parquet('{OUTPUT_DIR}/exact_frequency.parquet')
                LIMIT {n}
            )
        """).fetchone()[0]
        print(f"    Top {n:>6,}: {cumul:>10,} ({cumul / total * 100:.1f}%)")

    # Top 20 with registrant counts
    print("\n  Top 20 entries (count | registrants | text):")
    top = con.execute(f"""
        SELECT text, count, pct, n_registrants
        FROM read_parquet('{OUTPUT_DIR}/exact_frequency.parquet')
        LIMIT 20
    """).fetchall()
    for row in top:
        text, count, pct, n_reg = row
        print(f"    {count:>7,} | {n_reg:>7,} reg | ({pct:.1f}%) | {str(text)[:70]}")

    # === Word frequency ===
    print("\n=== Word Frequency ===", flush=True)
    con.execute(f"""
        COPY (
            SELECT word, COUNT(*) as count
            FROM (
                SELECT UNNEST(
                    string_split(
                        REGEXP_REPLACE(LOWER(text), '[^a-z ]', ' ', 'g'),
                        ' '
                    )
                ) as word
                FROM read_parquet('{SCORED_DIR}/*.parquet')
                WHERE text IS NOT NULL
            )
            WHERE LENGTH(word) > 1
            GROUP BY word
            ORDER BY count DESC
        ) TO '{OUTPUT_DIR}/word_frequency.parquet'
          (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    print("  Top 30 words:")
    words = con.execute(f"""
        SELECT word, count
        FROM read_parquet('{OUTPUT_DIR}/word_frequency.parquet')
        LIMIT 30
    """).fetchall()
    for row in words:
        print(f"    {row[0]:25s} {row[1]:>8,}")

    elapsed = time.time() - t0
    print(f"\n=== Done ({elapsed:.0f}s) ===")
    for f in os.listdir(OUTPUT_DIR):
        path = os.path.join(OUTPUT_DIR, f)
        print(f"  {f}: {os.path.getsize(path) / 1e6:.1f}MB")


if __name__ == "__main__":
    main()
