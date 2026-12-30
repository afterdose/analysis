"""
Re-extract the 2,633 truncated (>500-char) narratives in symptom_lookup.parquet
with a strict hard USD spend cap circuit breaker.

The original extraction sent `text.strip()[:500]` to
DeepSeek V4.1 Flash, truncating 2,633 long narratives (avg 692 chars, max 3,598 chars).
This script:
  1. Loads only those 2,633 rows where LENGTH(TRIM(text)) > 500.
  2. Uses the EXACT `SYSTEM_PROMPT`, `llm_extract_batch`, and `normalize_result`
     from `pipeline/step2_nlp.py`, sending FULL untruncated narratives.
  3. Enforces a hard `--max-usd` spend cap (default $0.40, conservatively priced
     at $0.25/M prompt + $0.75/M completion) checked after every batch.
  4. Saves the re-extracted JSONL + before-vs-after symptom recovery diff report,
     and (when `--apply` is passed) atomically patches `symptom_lookup.parquet`.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import sys
import threading
import time
from collections import Counter

import duckdb
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import VSAFE_PROC_DIR, load_project_credentials
from pipeline.step2_nlp import (
    EMPTY_RESULT,
    _make_extra_body,
    llm_extract_batch,
    llm_extract_single,
    normalize_result,
)

NLP_DIR = os.path.join(VSAFE_PROC_DIR, "nlp_extracted")
LOOKUP_PQ = os.path.join(NLP_DIR, "symptom_lookup.parquet")
REEXTRACT_JSONL = os.path.join(NLP_DIR, "reextracted_gt500.jsonl")
DIFF_JSON = os.path.join(NLP_DIR, "reextracted_gt500_diff_report.json")


def estimate_cost_conservative(prompt_tokens: int, completion_tokens: int) -> float:
    # Conservative buffer above DeepSeek V4.1 Flash ($0.20 / $0.60 per M)
    return (prompt_tokens / 1e6) * 0.25 + (completion_tokens / 1e6) * 0.75


def extract_terms(symptoms_json: str) -> set[str]:
    try:
        arr = json.loads(symptoms_json) if symptoms_json else []
    except Exception:
        return set()
    return {x.get("term", "") for x in arr if isinstance(x, dict) and x.get("term")}


def main():
    parser = argparse.ArgumentParser(description="Re-extract 2,633 truncated >500-char rows")
    parser.add_argument("--model", default="deepseek/deepseek-v4.1-flash")
    parser.add_argument("--provider", default="DeepInfra")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--pilot", type=int, default=0, help="If >0, run only N rows and do not patch parquet")
    parser.add_argument("--max-usd", type=float, default=0.45, help="Hard USD spend cap circuit breaker")
    parser.add_argument("--apply", action="store_true", help="Patch symptom_lookup.parquet after full extraction")
    args = parser.parse_args()

    t0 = time.time()
    creds = load_project_credentials()
    api_key = creds.get("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)

    con = duckdb.connect()
    rows = con.execute(f"""
        SELECT text, symptoms_json, covid_infection, pregnant, breastfeeding,
               healthcare_event, conditions, other_cause, count, n_registrants
        FROM read_parquet('{LOOKUP_PQ}')
        WHERE LENGTH(TRIM(text)) > 500
        ORDER BY count DESC, text
    """).fetchall()
    print(f"Found {len(rows):,} truncated (>500-char) rows in symptom_lookup.parquet")

    # Resume support: load any already-completed texts from REEXTRACT_JSONL (unless --pilot)
    done_map = {}
    if args.pilot == 0 and os.path.exists(REEXTRACT_JSONL):
        with open(REEXTRACT_JSONL, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if not rec.get("error"):
                        done_map[rec["text"]] = rec
        if done_map:
            print(f"  Resuming: {len(done_map):,} rows already completed in {REEXTRACT_JSONL}")

    if args.pilot > 0:
        pending_rows = rows[: args.pilot]
        print(f"  PILOT MODE: running {len(pending_rows)} rows only (cap=${args.max_usd:.2f})")
    else:
        pending_rows = [r for r in rows if r[0] not in done_map]
        print(f"  Remaining to extract: {len(pending_rows):,} rows (hard cap=${args.max_usd:.2f})")

    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
    extra_body = _make_extra_body(args.provider)

    prompt_toks = 0
    comp_toks = 0
    errors = 0
    new_records = {}

    out_mode = "a" if (args.pilot == 0 and done_map) else "w"
    out_path = REEXTRACT_JSONL if args.pilot == 0 else os.path.join(NLP_DIR, "_pilot_gt500.jsonl")

    batches = [pending_rows[s : s + args.batch_size] for s in range(0, len(pending_rows), args.batch_size)]
    lock = threading.Lock()
    halted = threading.Event()
    done_so_far = 0

    def process_batch(batch):
        if halted.is_set():
            return None
        texts = [r[0].strip() for r in batch]
        ids = list(range(1, len(texts) + 1))
        b_pt = 0
        b_ct = 0
        res, usage, err = llm_extract_batch(client, texts, ids, args.model, extra_body)
        if usage:
            b_pt += usage.prompt_tokens
            b_ct += usage.completion_tokens
        if res is not None and len(res) == len(batch):
            batch_out = res
        else:
            batch_out = []
            for txt in texts:
                r_single, u_single = llm_extract_single(client, txt, 1, args.model, extra_body)
                if u_single:
                    b_pt += u_single.prompt_tokens
                    b_ct += u_single.completion_tokens
                batch_out.append(r_single)
        return (batch, batch_out, b_pt, b_ct)

    with open(out_path, out_mode, encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(process_batch, b) for b in batches]
            for fut in as_completed(futures):
                item = fut.result()
                if item is None:
                    continue
                batch, batch_out, b_pt, b_ct = item
                with lock:
                    prompt_toks += b_pt
                    comp_toks += b_ct
                    for orig_row, extracted in zip(batch, batch_out):
                        txt, _, _, _, _, _, _, _, cnt, nreg = orig_row
                        err_str = extracted.get("_error", "") if isinstance(extracted, dict) else "bad_type"
                        if err_str:
                            errors += 1
                        rec = {
                            "text": txt,
                            "symptoms_json": json.dumps(extracted.get("symptoms", [])),
                            "covid_infection": bool(extracted.get("covid_infection", False)),
                            "pregnant": bool(extracted.get("pregnant", False)),
                            "breastfeeding": bool(extracted.get("breastfeeding", False)),
                            "healthcare_event": extracted.get("healthcare_event"),
                            "conditions": json.dumps(extracted.get("conditions_mentioned", [])),
                            "other_cause": bool(extracted.get("attributed_other_cause", False)),
                            "error": err_str,
                            "source": "llm_reextracted_full",
                            "count": int(cnt),
                            "n_registrants": int(nreg),
                        }
                        out_f.write(json.dumps(rec) + "\n")
                        new_records[txt] = rec
                    out_f.flush()
                    done_so_far += len(batch)
                    cur_usd = estimate_cost_conservative(prompt_toks, comp_toks)
                    if cur_usd >= args.max_usd:
                        halted.set()
                        print(f"  HALT: Reached hard spend cap ${cur_usd:.4f} >= ${args.max_usd:.2f}", file=sys.stderr)
                    if done_so_far % 400 < args.batch_size or done_so_far == len(pending_rows):
                        print(
                            f"  Progress: {done_so_far:,}/{len(pending_rows):,} | "
                            f"tokens={prompt_toks:,}p/{comp_toks:,}c | "
                            f"est_cost<=${cur_usd:.4f} | errors={errors}",
                            flush=True,
                        )
    if halted.is_set():
        sys.exit(2)

    all_re = {**done_map, **new_records}
    est_final = estimate_cost_conservative(prompt_toks, comp_toks)
    est_list_price = (prompt_toks / 1e6) * 0.20 + (comp_toks / 1e6) * 0.60

    # Diff analysis: what symptoms were silently dropped past char 500?
    rows_gained_terms = 0
    total_terms_gained = 0
    gained_counter = Counter()
    hc_upgraded = 0
    covid_gained = 0
    for orig in rows:
        txt = orig[0]
        if txt not in all_re:
            continue
        re_rec = all_re[txt]
        old_terms = extract_terms(orig[1])
        new_terms = extract_terms(re_rec["symptoms_json"])
        added = new_terms - old_terms
        if added:
            rows_gained_terms += 1
            total_terms_gained += len(added)
            for t in added:
                gained_counter[t] += 1
        if (orig[5] is None) and (re_rec["healthcare_event"] is not None):
            hc_upgraded += 1
        if (not orig[2]) and re_rec["covid_infection"]:
            covid_gained += 1

    diff_summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pilot_mode": args.pilot > 0,
        "rows_processed_this_run": len(pending_rows),
        "total_reextracted_rows": len(all_re),
        "errors": errors,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "estimated_usd_list_price": round(est_list_price, 4),
        "estimated_usd_conservative": round(est_final, 4),
        "rows_that_gained_previously_truncated_symptoms": rows_gained_terms,
        "pct_rows_gained_symptoms": round(100.0 * rows_gained_terms / max(1, len(all_re)), 2),
        "total_symptom_mentions_recovered": total_terms_gained,
        "healthcare_events_newly_recovered": hc_upgraded,
        "covid_infections_newly_recovered": covid_gained,
        "top_25_recovered_terms": gained_counter.most_common(25),
    }

    print(
        f"\n=== Diff Report ===\n"
        f"  Re-extracted: {len(all_re):,} rows | errors={errors} | cost=~${est_list_price:.4f} (conservative <=${est_final:.4f})\n"
        f"  Rows gaining newly recovered symptoms past char 500: {rows_gained_terms:,} ({diff_summary['pct_rows_gained_symptoms']}%)\n"
        f"  Total symptom extractions recovered: {total_terms_gained:,} | healthcare_events recovered: {hc_upgraded:,}"
    )

    if args.pilot > 0:
        if os.path.exists(out_path):
            os.remove(out_path)
        return

    with open(DIFF_JSON, "w", encoding="utf-8") as f:
        json.dump(diff_summary, f, indent=2)
    print(f"  Saved diff report: {DIFF_JSON}")

    if args.apply:
        if len(all_re) != len(rows) or errors > 10:
            print(f"  SKIP --apply: incomplete ({len(all_re)}/{len(rows)}) or errors={errors}", file=sys.stderr)
            sys.exit(1)
        # Write deduplicated JSONL then atomically replace those 2,633 rows in symptom_lookup.parquet
        clean_jsonl = os.path.join(NLP_DIR, "_clean_reextracted_gt500.jsonl")
        with open(clean_jsonl, "w", encoding="utf-8") as cf:
            for rec in all_re.values():
                cf.write(json.dumps(rec) + "\n")
        tmp_pq = LOOKUP_PQ + ".tmp_patched"
        con.execute(f"""
            COPY (
                SELECT * FROM read_parquet('{LOOKUP_PQ}')
                WHERE LENGTH(TRIM(text)) <= 500
                UNION ALL
                SELECT
                    text, symptoms_json, covid_infection, pregnant, breastfeeding,
                    healthcare_event, conditions, other_cause, error, source,
                    CAST(count AS INTEGER) AS count,
                    CAST(n_registrants AS INTEGER) AS n_registrants
                FROM read_json('{clean_jsonl}',
                    columns={{text: 'VARCHAR', symptoms_json: 'VARCHAR',
                             covid_infection: 'BOOLEAN', pregnant: 'BOOLEAN',
                             breastfeeding: 'BOOLEAN', healthcare_event: 'VARCHAR',
                             conditions: 'VARCHAR', other_cause: 'BOOLEAN',
                             error: 'VARCHAR', source: 'VARCHAR',
                             count: 'BIGINT', n_registrants: 'BIGINT'}})
                ORDER BY count DESC, text
            ) TO '{tmp_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        n_before = con.execute(f"SELECT COUNT(*) FROM read_parquet('{LOOKUP_PQ}')").fetchone()[0]
        n_after = con.execute(f"SELECT COUNT(*) FROM read_parquet('{tmp_pq}')").fetchone()[0]
        n_dist = con.execute(f"SELECT COUNT(DISTINCT text) FROM read_parquet('{tmp_pq}')").fetchone()[0]
        assert n_before == n_after == n_dist, f"Row count mismatch: {n_before} vs {n_after} vs {n_dist}"
        os.replace(tmp_pq, LOOKUP_PQ)
        os.remove(clean_jsonl)
        print(f"  Atomically patched {LOOKUP_PQ}: {n_after:,} distinct texts verified (elapsed {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
