"""
Build scored free-text parquets from converted freetext parquets.

Applies keyword severity scoring
to produce $VSAFE_DATA_DIR/vsafe/processed/scored/*.parquet files.

Apply row-scoped redactions before frequency or survivorship analysis.

Usage:
    python pipeline/build_scored.py
"""
import glob
import os
import re
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import VSAFE_PROC_DIR

INPUT_DIR = os.path.join(VSAFE_PROC_DIR, "freetext")
OUTPUT_DIR = os.path.join(VSAFE_PROC_DIR, "scored")


def _build_pattern(keywords):
    """Build a compiled regex that matches any keyword at word boundaries."""
    escaped = [re.escape(kw) for kw in keywords]
    return re.compile(r'\b(?:' + '|'.join(escaped) + r')\b', re.IGNORECASE)


# Pre-compiled patterns for severity scoring
_CRITICAL_KEYWORDS = [
    "died", "death", "dead", "dying", "suicidal", "suicide",
    "emergency room", "er visit", "icu", "intensive care",
    "hospitalized", "hospitalization", "hospital", "ambulance", "911",
    "heart attack", "cardiac arrest", "seizure",
    "anaphylaxis", "paralyzed", "paralysis",
    "blood clot", "pulmonary embolism",
]
# "stroke" needs special handling to exclude "heat stroke" and "sun stroke"
_STROKE_PATTERN = re.compile(r'\bstroke\b', re.IGNORECASE)
_STROKE_EXCLUDE = re.compile(r'\b(?:heat|sun)\s+stroke\b', re.IGNORECASE)

_CRITICAL_RE = _build_pattern(_CRITICAL_KEYWORDS)

_SEVERE_RE = _build_pattern([
    "pericarditis", "myocarditis", "chest pain", "heart palpitations",
    "bell's palsy", "facial paralysis", "blood pressure",
    "can't walk", "cannot walk", "unable to walk",
    "can't move", "cannot move", "unable to move",
    "miscarriage", "pregnancy loss", "stillborn",
    "vision loss", "hearing loss", "tinnitus",
    "autoimmune", "guillain", "tremor", "convulsion",
])

_MODERATE_RE = _build_pattern([
    "doctor", "urgent care", "clinic visit", "medical care",
    "severe pain", "extreme", "unbearable", "debilitating",
    "missed work", "can't function", "bed ridden", "bedridden",
    "numbness", "tingling", "brain fog", "confusion",
    "shortness of breath", "difficulty breathing",
    "swollen", "rash", "hives",
])


def score_freetext_severity(text: str) -> int:
    """
    Keyword-based severity scoring for v-safe free-text entries.
    Returns 0 (none/mild), 1 (moderate), 2 (severe), 3 (critical/emergency).

    Uses word-boundary regex matching to avoid substring false positives
    (e.g. "icu" inside "difficulty", "dead" inside "deadline").
    """
    if not isinstance(text, str) or not text.strip():
        return 0

    # Critical
    if _CRITICAL_RE.search(text):
        return 3
    # "stroke" excluding "heat stroke" / "sun stroke"
    if _STROKE_PATTERN.search(text) and not _STROKE_EXCLUDE.search(text):
        return 3

    # Severe
    if _SEVERE_RE.search(text):
        return 2

    # Moderate
    if _MODERATE_RE.search(text):
        return 1

    return 0


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    t0 = time.time()
    total = 0

    for f in sorted(glob.glob(os.path.join(INPUT_DIR, "*.parquet"))):
        name = os.path.basename(f)
        outfile = os.path.join(OUTPUT_DIR, name)
        df = pd.read_parquet(f)

        # The freetext parquets have multiple text columns; combine them
        text_cols = ["SYSTEMIC_REACTION_OTHER", "SYMPTOMS_DESCRIPTION",
                     "HEALTHCARE_VISITS_OTHER"]
        available = [c for c in text_cols if c in df.columns]

        if available:
            df["text"] = df[available].fillna("").agg(" ".join, axis=1).str.strip()
        elif "text" in df.columns:
            pass  # already has a text column
        else:
            print(f"  SKIP {name}: no text columns found")
            continue

        # Keep only rows with actual text
        df = df[df["text"].str.len() > 3].copy()

        # Score
        df["severity"] = df["text"].apply(score_freetext_severity)

        # Deterministic tie-break for fan-out rows.
        # Source XLSX files contain exact duplicates on the join key
        # (REGISTRANT_CODE, SURVEY_STATIC_ID, STARTED_ON). Deduplicate,
        # keeping the row with the longest text (most information).
        dedup_key = ["REGISTRANT_CODE", "SURVEY_STATIC_ID", "STARTED_ON"]
        dedup_key = [k for k in dedup_key if k in df.columns]
        if dedup_key:
            before = len(df)
            # Sort lexically first so equal lengths retain the smaller text.
            df = df.sort_values("text", kind="mergesort").sort_values(
                "text", key=lambda s: s.str.len(), ascending=False, kind="mergesort"
            )
            df = df.drop_duplicates(subset=dedup_key, keep="first")
            n_dedup = before - len(df)
            if n_dedup > 0:
                print(f"    Deduplicated {n_dedup} fan-out rows")

        # Keep key columns
        keep = ["REGISTRANT_CODE", "STARTED_ON", "SURVEY_STATIC_ID", "text", "severity"]
        keep = [c for c in keep if c in df.columns]
        df[keep].to_parquet(outfile, index=False)

        n_crit = (df["severity"] == 3).sum()
        total += len(df)
        print(f"  {name}: {len(df):,} entries, {n_crit:,} critical", flush=True)

    print(f"\nTotal: {total:,} entries in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
