"""
Step 2 Validation Sample: Stratified random sample for manual inspection.

Draws 1,000 texts stratified by frequency band from the LLM-remaining pool,
runs extraction on them, and outputs a CSV for manual inspection.

Extraction schema: pregnant/breastfeeding split, category-free
output, provider pinning, error column.

Usage:
    python pipeline/step2_sample.py                    # seed=42 (tuning set)
    python pipeline/step2_sample.py --seed 99           # held-out
    python pipeline/step2_sample.py --seed 42 --repeat  # stability test
"""

import csv
import duckdb
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.step2_nlp import (
    VSAFE_PROC_DIR,
    load_credentials, load_dictionary, load_frequency_table,
    llm_extract_batch, llm_extract_single, _make_extra_body,
    FREQ_DIR, DICT_PATH, SYSTEM_PROMPT, EMPTY_RESULT, normalize_result,
    VOCAB_CATEGORIES, VALID_CATEGORIES
)

try:
    from openai import OpenAI
except ImportError:
    print("ERROR: pip install openai"); sys.exit(1)

SAMPLE_SIZE_PER_BAND = 200
DEFAULT_SEED = 42
OUTPUT_DIR = os.path.join(VSAFE_PROC_DIR, "nlp_extracted")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Random seed (default 42; use 99 for held-out)")
    parser.add_argument("--repeat", action="store_true",
                        help="Run same seed twice, report agreement")
    parser.add_argument("--provider", default="DeepInfra",
                        help="OpenRouter provider to pin (default: DeepInfra)")
    parser.add_argument("--output", default=os.path.join(OUTPUT_DIR, "validation_sample.csv"))
    sargs = parser.parse_args()

    SEED = sargs.seed
    random.seed(SEED)
    print(f"Seed: {SEED}" + (" (held-out)" if SEED != DEFAULT_SEED else ""))
    con = duckdb.connect()
    con.execute("SET memory_limit='2GB'")

    print("Loading frequency table (ORDER BY count DESC, text)...", flush=True)
    freq = load_frequency_table(con)
    total_entries = sum(r[1] for r in freq)
    print(f"  {len(freq):,} unique texts, {total_entries:,} total entries")

    print("Loading dictionary...", flush=True)
    dictionary = load_dictionary(DICT_PATH)
    print(f"  {len(dictionary):,} dictionary entries")

    remaining = [(t, c, n) for t, c, n in freq if t not in dictionary]
    print(f"  Remaining for LLM: {len(remaining):,} texts")

    # Stratified sampling
    bands = [
        ("count_1",     1,    1),
        ("count_2_5",   2,    5),
        ("count_6_20",  6,   20),
        ("count_21_100", 21, 100),
        ("count_101_plus", 101, 999999999),
    ]

    sample = []
    print("\n=== Stratified Sample ===")
    for label, lo, hi in bands:
        band = [r for r in remaining if lo <= r[1] <= hi]
        n = min(SAMPLE_SIZE_PER_BAND, len(band))
        chosen = random.sample(band, n)
        sample.extend([(t, c, nr, label) for t, c, nr in chosen])
        entries_covered = sum(r[1] for r in chosen)
        print(f"  {label}: {n} texts sampled from {len(band):,} "
              f"(covers {entries_covered:,} entries)")

    print(f"\n  Total sample: {len(sample)} texts")

    # Dictionary comparison texts
    dict_matched = [(t, c, n) for t, c, n in freq if t in dictionary]
    dict_sample = random.sample(dict_matched, min(100, len(dict_matched)))
    print(f"  + {len(dict_sample)} dictionary-matched texts for comparison")

    # Run LLM
    creds = load_credentials()
    api_key = creds.get("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: No OPENROUTER_API_KEY"); return

    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
    model = "deepseek/deepseek-v4.1-flash"
    extra_body = _make_extra_body(sargs.provider)

    print(f"\n=== LLM Extraction ({len(sample)} texts, v6 schema) ===", flush=True)
    print(f"  Provider: {sargs.provider}")
    t0 = time.time()
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0}
    errors = 0
    retries = 0

    results = []
    batch_size = 25
    for i in range(0, len(sample), batch_size):
        batch = sample[i:i+batch_size]
        texts = [s[0].strip() for s in batch]
        ids = list(range(1, len(texts) + 1))

        batch_results, usage, error = llm_extract_batch(
            client, texts, ids, model, extra_body)
        if usage:
            total_usage["prompt_tokens"] += usage.prompt_tokens
            total_usage["completion_tokens"] += usage.completion_tokens

        if batch_results is None:
            retries += len(batch)
            for j, s in enumerate(batch):
                r, u = llm_extract_single(
                    client, s[0].strip(), 1, model, extra_body)
                if u:
                    total_usage["prompt_tokens"] += u.prompt_tokens
                    total_usage["completion_tokens"] += u.completion_tokens
                if "_error" in r:
                    errors += 1
                results.append(r)
        else:
            results.extend(batch_results)

        if (i + batch_size) % 100 == 0:
            print(f"    {min(i + batch_size, len(sample))}/{len(sample)}...",
                  flush=True)

    elapsed = time.time() - t0
    cost = (total_usage["prompt_tokens"] / 1e6 * 0.20 +
            total_usage["completion_tokens"] / 1e6 * 0.60)
    print(f"\n  Done: {elapsed:.1f}s, ~${cost:.4f} est, {errors} errors, "
          f"{retries} retries")

    # Write output CSV with v6 schema columns
    csv_path = sargs.output
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "count", "n_registrants", "frequency_band",
                     "source", "symptoms_json", "covid_infection",
                     "pregnant", "breastfeeding",
                     "healthcare_event", "conditions_mentioned",
                     "attributed_other_cause", "error", "text_length"])

        for i, (text, count, n_reg, band) in enumerate(sample):
            if i < len(results) and results[i]:
                r = results[i]
                symp = json.dumps(r.get("symptoms", []))
                covid = r.get("covid_infection", False)
                preg = r.get("pregnant", False)
                bf = r.get("breastfeeding", False)
                hce = r.get("healthcare_event") or ""
                conds = json.dumps(r.get("conditions_mentioned", []))
                other = r.get("attributed_other_cause", False)
                err = r.get("_error", "")
            else:
                symp, covid, preg, bf = "[]", False, False, False
                hce, conds, other, err = "", "[]", False, ""
            w.writerow([text, count, n_reg, band, "llm",
                        symp, covid, preg, bf, hce, conds, other, err,
                        len(text)])

        # Dictionary texts through LLM
        print(f"\n=== LLM extraction of {len(dict_sample)} dictionary texts ===",
              flush=True)
        dict_results = []
        for i in range(0, len(dict_sample), batch_size):
            batch = dict_sample[i:i+batch_size]
            texts = [s[0].strip() for s in batch]
            ids = list(range(1, len(texts) + 1))
            br, u, err = llm_extract_batch(
                client, texts, ids, model, extra_body)
            if u:
                total_usage["prompt_tokens"] += u.prompt_tokens
                total_usage["completion_tokens"] += u.completion_tokens
            if br is None:
                for s in batch:
                    r, u2 = llm_extract_single(
                        client, s[0].strip(), 1, model, extra_body)
                    if u2:
                        total_usage["prompt_tokens"] += u2.prompt_tokens
                        total_usage["completion_tokens"] += u2.completion_tokens
                    dict_results.append(r)
            else:
                dict_results.extend(br)
        print(f"  Done ({len(dict_results)} results)")

        for i, (text, count, n_reg) in enumerate(dict_sample):
            if i < len(dict_results) and dict_results[i]:
                r = dict_results[i]
                w.writerow([text, count, n_reg, "dict_matched", "llm_on_dict",
                            json.dumps(r.get("symptoms", [])),
                            r.get("covid_infection", False),
                            r.get("pregnant", False),
                            r.get("breastfeeding", False),
                            r.get("healthcare_event") or "",
                            json.dumps(r.get("conditions_mentioned", [])),
                            r.get("attributed_other_cause", False),
                            r.get("_error", ""),
                            len(text)])

    print(f"\n  Saved: {csv_path}")
    print(f"  {len(sample)} LLM + {len(dict_sample)} dict = "
          f"{len(sample) + len(dict_sample)} rows")

    # Summary stats
    print("\n=== Extraction Summary ===")
    has_symptoms = sum(1 for r in results if r and r.get("symptoms"))
    has_covid = sum(1 for r in results if r and r.get("covid_infection"))
    has_preg = sum(1 for r in results if r and r.get("pregnant"))
    has_bf = sum(1 for r in results if r and r.get("breastfeeding"))
    has_hce = sum(1 for r in results if r and r.get("healthcare_event"))
    has_conds = sum(1 for r in results if r and r.get("conditions_mentioned"))
    has_other = sum(1 for r in results if r and r.get("attributed_other_cause"))
    has_err = sum(1 for r in results if r and r.get("_error"))
    empty = sum(1 for r in results if r and not r.get("symptoms")
                and not r.get("covid_infection") and not r.get("pregnant")
                and not r.get("breastfeeding")
                and not r.get("healthcare_event") and not r.get("conditions_mentioned"))

    n = len(results)
    print(f"  Symptoms found:          {has_symptoms}/{n}")
    print(f"  COVID infection:         {has_covid}/{n}")
    print(f"  Pregnant:                {has_preg}/{n}")
    print(f"  Breastfeeding:           {has_bf}/{n}")
    print(f"  Healthcare event:        {has_hce}/{n}")
    print(f"  Conditions mentioned:    {has_conds}/{n}")
    print(f"  Attributed other cause:  {has_other}/{n}")
    print(f"  Errors:                  {has_err}/{n}")
    print(f"  Truly empty:             {empty}/{n}")

    # Term distribution
    cat_counts = {}
    term_counts = {}
    for r in results:
        if r:
            for s in r.get("symptoms", []):
                if isinstance(s, dict):
                    cat_counts[s.get("category", "?")] = cat_counts.get(
                        s.get("category", "?"), 0) + 1
                    term_counts[s.get("term", "?")] = term_counts.get(
                        s.get("term", "?"), 0) + 1

    print(f"\n  Category distribution:")
    for cat, cnt in sorted(cat_counts.items(), key=lambda x: -x[1])[:15]:
        print(f"    {cat}: {cnt}")

    print(f"\n  Top 20 canonical terms:")
    for term, cnt in sorted(term_counts.items(), key=lambda x: -x[1])[:20]:
        print(f"    {term}: {cnt}")

    other_terms = sum(1 for r in results if r and r.get("_other_count", 0) > 0)
    total_others = sum(r.get("_other_count", 0) for r in results if r)
    unique_terms = set(term_counts.keys())
    print(f"\n  Unique symptom terms: {len(unique_terms)}")
    print(f"  Rows using 'other': {other_terms}/{n} ({total_others} total)")

    # Sample outputs
    print("\n=== Sample Extractions (first 15 with symptoms) ===")
    shown = 0
    for i, (text, count, n_reg, band) in enumerate(sample):
        if i < len(results) and results[i] and results[i].get("symptoms"):
            symp = results[i]["symptoms"]
            extras = []
            if results[i].get("covid_infection"): extras.append("COVID+")
            if results[i].get("pregnant"): extras.append("PREG")
            if results[i].get("breastfeeding"): extras.append("BF")
            if results[i].get("healthcare_event"):
                extras.append(f"HCE:{results[i]['healthcare_event']}")
            extra_str = f" [{', '.join(extras)}]" if extras else ""
            print(f"  [{count:,}x | {band}] {text[:100]}")
            print(f"    -> {symp}{extra_str}")
            shown += 1
            if shown >= 15:
                break

    # Repeat run
    if sargs.repeat:
        print("\n=== Repeat run for stability measurement ===", flush=True)
        results2 = []
        for i in range(0, len(sample), batch_size):
            batch = sample[i:i+batch_size]
            texts = [s[0].strip() for s in batch]
            ids = list(range(1, len(texts) + 1))
            br, u, err = llm_extract_batch(
                client, texts, ids, model, extra_body)
            if u:
                total_usage["prompt_tokens"] += u.prompt_tokens
                total_usage["completion_tokens"] += u.completion_tokens
            if br is None:
                for s in batch:
                    r2, u2 = llm_extract_single(
                        client, s[0].strip(), 1, model, extra_body)
                    if u2:
                        total_usage["prompt_tokens"] += u2.prompt_tokens
                        total_usage["completion_tokens"] += u2.completion_tokens
                    results2.append(r2)
            else:
                results2.extend(br)

        agree = disagree = 0
        for i in range(min(len(results), len(results2))):
            r1t = {s.get("term", "") for s in (results[i] or {}).get("symptoms", [])}
            r2t = {s.get("term", "") for s in (results2[i] or {}).get("symptoms", [])}
            if r1t == r2t:
                agree += 1
            else:
                disagree += 1
        total_compared = agree + disagree
        print(f"  Agreement: {agree}/{total_compared} "
              f"({agree/max(total_compared,1)*100:.1f}%)")
        print(f"  Disagreement: {disagree}/{total_compared}")

    # Cost projection
    if len(sample) > 0:
        remaining_total = len(remaining)
        proj_cost = cost / len(sample) * remaining_total
        print(f"\n=== Cost Projection ===")
        print(f"  Sample: {len(sample)} texts, ~${cost:.4f} est")
        print(f"  Full run: {remaining_total:,} texts, ~${proj_cost:.2f} est")
        print(f"  NOTE: Check OpenRouter dashboard for actual spend.")


if __name__ == "__main__":
    main()
