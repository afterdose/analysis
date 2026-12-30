"""
Finalize AESI adjudication and count distinct registrants offline.

  1. Decision provenance (`verdict_source`).
     Tracks exact source (`auto_rule`, `opus_4_6_audit`, `dual_llm_consensus`,
     `opus_4_6_tiebreak`, `opus_4_6_death_consensus`, `three_way_split`).
  2. Three-way tie-break & evidence-span verification across Luna (`gpt-6-luna`),
     DeepSeek (`deepseek-v4.1-flash`), and claude-opus-4-6 (`opus_review/*.jsonl`):
     - Held rows require 2-of-3 agreement with a verified substring `evidence_span` for
       `confirmed`; 1-1-1 splits (`confirmed` vs `not_event`/`reclassify` vs `uncertain`)
       route conservatively to `uncertain` (`three_way_split`) and `deadlocked_review.jsonl`.
     - Deaths require claude-opus-4-6 + >=1 independent model (`2+ of 3` consensus) for strict
       confirmation; 1-vs-2 disagreements route to `uncertain` (`three_way_split`) while
       also reporting Opus-direct counts for cross-comparison with OpenVSafe.
  3. Deterministic VTE promotion (`blood_clots` -> `pulmonary_embolism` / `deep_vein_thrombosis`)
     across DeepSeek `llm_reclassify_to`, Luna `llm_reclassify_to`, and Opus `reason`.
  4. True person-level epidemiology (`COUNT(DISTINCT REGISTRANT_CODE)`) by joining
     normalized free-text back to `scored_redacted/*.parquet`, including:
     - `confirmed_people_strict` (lower bound)
     - `confirmed_plus_uncertain_people` (sensitivity upper bound)
     - `confirmed_people_excl_other_cause` (excluding explicit non-vaccine cause attribution)
     - Person-level VTE hierarchy (`PE > DVT > blood_clots`) + `any_vte` unique people
     - Auto-confirm Positive Predictive Value (PPV) calibration from `audit_results.jsonl`
       with Wilson 95% confidence intervals.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict

import duckdb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import STATE_ROOT, VSAFE_PROC_DIR

DEFAULT_AESI_DIR = os.path.join(STATE_ROOT, "adjudication", "aesi")
DEFAULT_OUT_DIR = os.path.join(VSAFE_PROC_DIR, "aesi")
SCORED_GLOB = os.path.join(VSAFE_PROC_DIR, "scored_redacted", "*.parquet")
LOOKUP_PARQUET = os.path.join(VSAFE_PROC_DIR, "nlp_extracted", "symptom_lookup.parquet")

VTE_HIERARCHY = {
    "pulmonary_embolism": 1,
    "deep_vein_thrombosis": 2,
    "blood_clots": 3,
}


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def norm_verdict(v: str | None) -> str | None:
    if not v:
        return None
    v = v.strip().lower()
    if v in ("confirmed", "confirmed_proxy"):
        return "confirmed"
    if v in ("not_event", "reclassify", "uncertain"):
        return v
    return None


def valid_span(span: str | None, text: str) -> bool:
    if not span or not text:
        return False
    return span.strip().lower() in text.lower()


def classify_vte_from_structured_target(target_str: str | None) -> str | None:
    if not target_str:
        return None
    t = target_str.lower()
    if re.search(r"\b(?:no|not|without|ruled out)\b", t):
        return None
    has_dvt = bool(re.search(r"\b(?:dvt|deep[\s_-]*vein)\b", t))
    has_pe = bool(re.search(r"\b(?:pe\b|pulmonary[\s_-]*embol)", t))
    if has_pe:
        return "pulmonary_embolism"
    if has_dvt:
        return "deep_vein_thrombosis"
    return None


def classify_vte_from_opus_reason(reason_str: str | None) -> str | None:
    if not reason_str:
        return None
    r = reason_str.lower()
    # Match explicit positive reclassification statements in Opus's 1-sentence reason
    if re.search(
        r"(?:belongs under|is a|are|classified as|counted under)\s+(?:a\s+)?(?:pulmonary\s+embol\w*|pes?\b)",
        r,
    ):
        return "pulmonary_embolism"
    if re.search(
        r"(?:belongs under|is a|are|classified as|counted under)\s+(?:a\s+)?(?:deep\s+vein\s+thrombos\w*|dvts?\b)",
        r,
    ):
        return "deep_vein_thrombosis"
    return None


def load_jsonl_map(path: str, required: bool = True) -> dict[tuple[str, str], dict]:
    out = {}
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(
                f"Required AESI judgment input missing: {path}. "
                f"Refusing to run partial/silent finalization."
            )
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (r.get("text_sha256", ""), r.get("term", ""))
            out[key] = r
    return out


def write_decisions(con, decisions_jsonl, decisions_pq):
    """Type even rare fields whose initial sample can be entirely null."""
    con.execute("""
        COPY (SELECT * FROM read_json(?, format='newline_delimited', columns={
            text_sha256:'VARCHAR', text_sha256_16:'VARCHAR', term:'VARCHAR',
            effective_term:'VARCHAR', count:'BIGINT', n_registrants:'BIGINT',
            base_verdict:'VARCHAR', luna_verdict:'VARCHAR', deepseek_verdict:'VARCHAR',
            opus_verdict:'VARCHAR', in_audit_sample:'BOOLEAN', opus_audit_verdict:'VARCHAR',
            evidence_span_verified:'BOOLEAN', reclassify_vte_target:'VARCHAR',
            llm_other_cause:'BOOLEAN', final_verdict:'VARCHAR', verdict_source:'VARCHAR'
        })) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
    """, [str(decisions_jsonl), str(decisions_pq)])


def main():
    parser = argparse.ArgumentParser(description="AESI adjudication & person rollup")
    parser.add_argument("--aesi-dir", default=DEFAULT_AESI_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    print("=== Step 1: Loading AESI base adjudications & 3-model panels ===")
    adjudications = load_jsonl_map(os.path.join(args.aesi_dir, "adjudications.jsonl"))
    luna_map = load_jsonl_map(os.path.join(args.aesi_dir, "llm_adjudications.jsonl"))
    ds_map = load_jsonl_map(os.path.join(args.aesi_dir, "full_deepseek.jsonl"))

    opus_dir = os.path.join(args.aesi_dir, "opus_review")
    opus_held = load_jsonl_map(os.path.join(opus_dir, "held_results.jsonl"))
    opus_death = load_jsonl_map(os.path.join(opus_dir, "death_results.jsonl"))
    opus_audit = load_jsonl_map(os.path.join(opus_dir, "audit_results.jsonl"))

    print(f"  Base candidate (text, term) pairs: {len(adjudications):,}")
    print(f"  Luna verdicts:      {len(luna_map):,}")
    print(f"  DeepSeek verdicts:  {len(ds_map):,}")
    print(f"  Opus held:         {len(opus_held):,}")
    print(f"  Opus death:        {len(opus_death):,}")
    print(f"  Opus audit sample: {len(opus_audit):,}")

    # Step 1b: Compute auto-confirm PPV per term from audit_results.jsonl
    audit_by_term = defaultdict(lambda: {"n": 0, "confirmed": 0, "uncertain": 0, "rejected": 0})
    for (sha, term), r in opus_audit.items():
        nv = norm_verdict(r.get("verdict"))
        audit_by_term[term]["n"] += 1
        if nv == "confirmed":
            audit_by_term[term]["confirmed"] += 1
        elif nv == "uncertain":
            audit_by_term[term]["uncertain"] += 1
        else:
            audit_by_term[term]["rejected"] += 1

    print("\n=== Step 2: Resolving clean consensus verdicts (zero fake human_verdict) ===")
    final_rows = []
    deadlocked_rows = []
    opus_direct_death_texts = set()

    for key, adj in adjudications.items():
        sha, term = key
        text = adj.get("text", "")
        base = adj.get("verdict", "")

        luna_r = luna_map.get(key)
        ds_r = ds_map.get(key)
        luna_v = norm_verdict(luna_r.get("llm_verdict")) if luna_r and luna_r.get("llm_verdict") != "error" else None
        ds_v = norm_verdict(ds_r.get("llm_verdict")) if ds_r and ds_r.get("llm_verdict") != "error" else None

        any_llm_other_cause = (
            (luna_r and luna_r.get("llm_reason_code") == "other_cause")
            or (ds_r and ds_r.get("llm_reason_code") == "other_cause")
        )

        final_verdict = None
        verdict_source = None
        reclassify_hint = None
        opus_verdict_any = None
        span_verified = None

        # A. Death candidates (all 3,190 reviewed by claude-opus-4-6 + Luna + DeepSeek)
        if term == "death":
            opus = opus_death.get(key)
            opus_v = norm_verdict(opus.get("verdict")) if opus else None
            opus_verdict_any = opus_v
            opus_span_ok = valid_span(opus.get("evidence_span"), text) if opus else False
            if opus_v == "confirmed" and opus_span_ok:
                opus_direct_death_texts.add(text)

            votes = [v for v in (luna_v, ds_v, opus_v) if v is not None]
            n_conf = sum(1 for v in votes if v == "confirmed")
            n_reject = sum(1 for v in votes if v in ("not_event", "reclassify"))

            if opus_v == "confirmed" and n_conf >= 2:
                # Verify at least one confirming model has a valid evidence span
                span_ok = opus_span_ok or (
                    luna_v == "confirmed" and valid_span(luna_r.get("llm_evidence_span"), text)
                ) or (
                    ds_v == "confirmed" and valid_span(ds_r.get("llm_evidence_span"), text)
                )
                span_verified = bool(span_ok)
                if span_ok:
                    final_verdict = "confirmed"
                    verdict_source = "opus_4_6_death_consensus"
                else:
                    final_verdict = "uncertain"
                    verdict_source = "three_way_split"
                    deadlocked_rows.append({
                        "text_sha256": sha, "term": term, "text": text,
                        "luna": luna_v, "deepseek": ds_v, "opus": opus_v,
                        "opus_reason": opus.get("reason") if opus else None,
                        "issue": "missing_valid_evidence_span",
                    })
            elif opus_v in ("not_event", "reclassify") and n_reject >= 2:
                final_verdict = "not_event"
                verdict_source = "opus_4_6_death_consensus"
            elif opus_v == "uncertain" and (n_conf == 0 or votes.count("uncertain") >= 2):
                final_verdict = "uncertain"
                verdict_source = "opus_4_6_death_consensus"
            else:
                # 1-vs-2 disagreement between claude-opus-4-6 and (Luna+DeepSeek), or 1-1-1 split
                final_verdict = "uncertain"
                verdict_source = "three_way_split"
                deadlocked_rows.append({
                    "text_sha256": sha, "term": term, "text": text,
                    "count": adj.get("count", 1),
                    "luna": luna_v, "deepseek": ds_v, "opus": opus_v,
                    "opus_reason": opus.get("reason") if opus else None,
                    "issue": "death_panel_disagreement",
                })

        # B. Audited auto-confirm rows (1,050 sampled rows reviewed by claude-opus-4-6)
        elif key in opus_audit:
            opus = opus_audit[key]
            opus_v = norm_verdict(opus.get("verdict"))
            opus_verdict_any = opus_v
            final_verdict = opus_v or "uncertain"
            verdict_source = "opus_4_6_audit"
            if final_verdict == "confirmed":
                span_verified = bool(valid_span(opus.get("evidence_span"), text))
            if final_verdict == "reclassify" and term == "blood_clots":
                reclassify_hint = classify_vte_from_opus_reason(opus.get("reason"))

        # C. Held non-death rows (3,390 Luna vs DeepSeek disagreements reviewed by claude-opus-4-6)
        elif key in opus_held:
            opus = opus_held[key]
            opus_v = norm_verdict(opus.get("verdict"))
            opus_verdict_any = opus_v
            votes = [v for v in (luna_v, ds_v, opus_v) if v is not None]
            n_conf = sum(1 for v in votes if v == "confirmed")
            n_reject = sum(1 for v in votes if v in ("not_event", "reclassify"))

            if n_conf >= 2:
                span_ok = (
                    (opus_v == "confirmed" and valid_span(opus.get("evidence_span"), text))
                    or (luna_v == "confirmed" and valid_span(luna_r.get("llm_evidence_span"), text))
                    or (ds_v == "confirmed" and valid_span(ds_r.get("llm_evidence_span"), text))
                )
                span_verified = bool(span_ok)
                if span_ok:
                    final_verdict = "confirmed"
                    verdict_source = "opus_4_6_tiebreak"
                else:
                    final_verdict = "uncertain"
                    verdict_source = "three_way_split"
                    deadlocked_rows.append({
                        "text_sha256": sha, "term": term, "text": text,
                        "count": adj.get("count", 1),
                        "luna": luna_v, "deepseek": ds_v, "opus": opus_v,
                        "opus_reason": opus.get("reason"),
                        "issue": "missing_valid_evidence_span",
                    })
            elif n_reject >= 2:
                # Determine whether majority non-confirmed is reclassify or not_event
                non_conf = [v for v in votes if v in ("not_event", "reclassify")]
                if non_conf.count("reclassify") >= 1 and opus_v == "reclassify":
                    final_verdict = "reclassify"
                elif non_conf.count("reclassify") >= 2:
                    final_verdict = "reclassify"
                else:
                    final_verdict = "not_event"
                verdict_source = "opus_4_6_tiebreak"
                if final_verdict == "reclassify" and term == "blood_clots":
                    reclassify_hint = (
                        classify_vte_from_opus_reason(opus.get("reason"))
                        or (classify_vte_from_structured_target(ds_r.get("llm_reclassify_to")) if ds_r and ds_v == "reclassify" else None)
                        or (classify_vte_from_structured_target(luna_r.get("llm_reclassify_to")) if luna_r and luna_v == "reclassify" else None)
                    )
            elif votes.count("uncertain") >= 2:
                final_verdict = "uncertain"
                verdict_source = "opus_4_6_tiebreak"
            else:
                # True 1-1-1 split: 1 confirmed + 1 reject + 1 uncertain
                final_verdict = "uncertain"
                verdict_source = "three_way_split"
                deadlocked_rows.append({
                    "text_sha256": sha, "term": term, "text": text,
                    "count": adj.get("count", 1),
                    "luna": luna_v, "deepseek": ds_v, "opus": opus_v,
                    "opus_reason": opus.get("reason"),
                    "issue": "three_way_1_1_1_split",
                })

        # D. Dual-LLM adjudicated rows (distinguishing exact 2-model consensus vs single-model fallback vs non-confirmed disagreement)
        elif base == "adjudicate" and (luna_v is not None or ds_v is not None):
            both_voted = (luna_v is not None) and (ds_v is not None)
            primary_v = luna_v if luna_v is not None else ds_v
            if primary_v == "confirmed":
                # Check substring evidence span across Luna and DeepSeek
                span_ok = (
                    (luna_r and valid_span(luna_r.get("llm_evidence_span"), text))
                    or (ds_r and valid_span(ds_r.get("llm_evidence_span"), text))
                )
                span_verified = bool(span_ok)
                if span_ok and both_voted and ds_v == "confirmed":
                    final_verdict = "confirmed"
                    verdict_source = "dual_llm_consensus"
                elif span_ok and not both_voted:
                    final_verdict = "confirmed"
                    verdict_source = "single_llm_fallback"
                else:
                    final_verdict = "uncertain"
                    verdict_source = "three_way_split"
                    deadlocked_rows.append({
                        "text_sha256": sha, "term": term, "text": text,
                        "count": adj.get("count", 1),
                        "luna": luna_v, "deepseek": ds_v, "opus": None,
                        "issue": "unheld_disagreement_or_invalid_span",
                    })
            else:
                if both_voted and ds_v == "confirmed":
                    final_verdict = "uncertain"
                    verdict_source = "three_way_split"
                    deadlocked_rows.append({
                        "text_sha256": sha, "term": term, "text": text,
                        "count": adj.get("count", 1),
                        "luna": luna_v, "deepseek": ds_v, "opus": None,
                        "issue": "unheld_disagreement",
                    })
                else:
                    final_verdict = primary_v
                    if not both_voted:
                        verdict_source = "single_llm_fallback"
                    elif luna_v == ds_v:
                        verdict_source = "dual_llm_consensus"
                    else:
                        verdict_source = "dual_llm_disagreement_nonconfirmed"
                    if final_verdict == "reclassify" and term == "blood_clots":
                        reclassify_hint = (
                            (classify_vte_from_structured_target(luna_r.get("llm_reclassify_to")) if luna_r and luna_v == "reclassify" else None)
                            or (classify_vte_from_structured_target(ds_r.get("llm_reclassify_to")) if ds_r and ds_v == "reclassify" else None)
                        )

        # E. Deterministic regex rules (auto_confirm / auto_reclassify / hierarchy_demoted)
        else:
            if base == "auto_confirm":
                final_verdict = "confirmed"
                verdict_source = "auto_rule"
            elif base == "auto_reclassify":
                final_verdict = "reclassify"
                verdict_source = "auto_rule"
                if term == "blood_clots":
                    reclassify_hint = classify_vte_from_structured_target(adj.get("reclassify_to"))
            elif base == "hierarchy_demoted":
                final_verdict = "hierarchy_demoted"
                verdict_source = "auto_rule"
            else:
                final_verdict = "uncertain"
                verdict_source = "unadjudicated"

        in_audit = key in opus_audit
        opus_audit_v = norm_verdict(opus_audit[key].get("verdict")) if in_audit else None
        final_rows.append({
            "text_sha256": sha,
            "term": term,
            "text": text,
            "count": int(adj.get("count", 1)),
            "n_registrants": int(adj.get("n_registrants", 1)),
            "base_verdict": base,
            "luna_verdict": luna_v,
            "deepseek_verdict": ds_v,
            "opus_verdict": opus_verdict_any,
            "in_audit_sample": bool(in_audit),
            "opus_audit_verdict": opus_audit_v,
            "evidence_span_verified": span_verified,
            "final_verdict": final_verdict,
            "verdict_source": verdict_source,
            "reclassify_vte_target": reclassify_hint,
            "llm_other_cause": bool(any_llm_other_cause),
        })

    # Step 2b: Promote blood_clots reclassifications targeting PE or DVT
    n_vte_promoted = 0
    for r in final_rows:
        if r["term"] == "blood_clots" and r["final_verdict"] == "reclassify" and r["reclassify_vte_target"]:
            r["final_verdict"] = "reclassify_promoted"
            r["effective_term"] = r["reclassify_vte_target"]
            n_vte_promoted += 1
        else:
            r["effective_term"] = r["term"]

    print(f"  Promoted blood_clots -> PE/DVT: {n_vte_promoted:,} unique texts")

    # Step 2c: Enforce text-level VTE hierarchy (PE > DVT > blood_clots) across post-LLM confirmations
    vte_by_text = defaultdict(list)
    for r in final_rows:
        if r["effective_term"] in VTE_HIERARCHY and r["final_verdict"] in ("confirmed", "reclassify_promoted"):
            vte_by_text[r["text"]].append(r)

    n_vte_text_demoted = 0
    for txt, rows in vte_by_text.items():
        best_rank = min(VTE_HIERARCHY[r["effective_term"]] for r in rows)
        for r in rows:
            if VTE_HIERARCHY[r["effective_term"]] > best_rank:
                r["final_verdict"] = "vte_dedup_demoted"
                n_vte_text_demoted += 1

    print(f"  Post-LLM text-level VTE hierarchy demotions: {n_vte_text_demoted:,}")
    print(f"  Deadlocked / 3-way split rows routed to uncertain: {len(deadlocked_rows):,}")

    # Save deadlocked_review.jsonl
    deadlock_path = os.path.join(args.out_dir, "deadlocked_review.jsonl")
    with open(deadlock_path, "w", encoding="utf-8") as f:
        for d in sorted(deadlocked_rows, key=lambda x: (x["term"], -x.get("count", 1))):
            f.write(json.dumps(d) + "\n")

    # Save compact, decision table (hash-keyed, zero raw prose) for independent recount
    decisions_jsonl = os.path.join(args.out_dir, "_tmp_adjudication_decisions.jsonl")
    decisions_pq = os.path.join(args.out_dir, "adjudication_decisions.parquet")
    with open(decisions_jsonl, "w", encoding="utf-8") as f:
        for r in final_rows:
            norm_text = r["text"].strip().lower()
            full_sha256 = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()
            rec = {
                "text_sha256": full_sha256,
                "text_sha256_16": r["text_sha256"],
                "term": r["term"],
                "effective_term": r["effective_term"],
                "count": r["count"],
                "n_registrants": r["n_registrants"],
                "base_verdict": r["base_verdict"],
                "luna_verdict": r["luna_verdict"],
                "deepseek_verdict": r["deepseek_verdict"],
                "opus_verdict": r["opus_verdict"],
                "in_audit_sample": r["in_audit_sample"],
                "opus_audit_verdict": r["opus_audit_verdict"],
                "evidence_span_verified": r["evidence_span_verified"],
                "reclassify_vte_target": r["reclassify_vte_target"],
                "llm_other_cause": r["llm_other_cause"],
                "final_verdict": r["final_verdict"],
                "verdict_source": r["verdict_source"],
            }
            f.write(json.dumps(rec) + "\n")

    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'")
    con.execute("SET threads=4")
    write_decisions(con, decisions_jsonl, decisions_pq)
    os.remove(decisions_jsonl)
    print(f"  Saved compact recount decision table: {decisions_pq} ({len(final_rows):,} rows)")

    print("\n=== Step 3: Joining to scored_redacted/*.parquet & symptom_lookup for exact REGISTRANT_CODE counts ===")

    # Build in-memory table of confirmed and uncertain (effective_term, text) rows
    # Count each (effective_term, text) ONCE while retaining EVERY strict verdict_source
    # supporting that (effective_term, text) (e.g., direct auto_rule + promoted dual_llm_consensus).
    term_text_map = {}
    for r in final_rows:
        fv = r["final_verdict"]
        if fv in ("confirmed", "reclassify_promoted"):
            status = "confirmed"
        elif fv == "uncertain":
            status = "uncertain"
        else:
            continue

        eterm = r["effective_term"]
        key = (eterm, r["text"])
        prev = term_text_map.get(key)
        if prev is None:
            term_text_map[key] = {
                "term": eterm,
                "text": r["text"],
                "status": status,
                "strict_sources": {r["verdict_source"]} if status == "confirmed" else set(),
                "all_sources": {r["verdict_source"]},
                "strict_other_cause": bool(r["llm_other_cause"]) if status == "confirmed" else False,
                "any_other_cause": bool(r["llm_other_cause"]),
            }
        else:
            prev["all_sources"].add(r["verdict_source"])
            prev["any_other_cause"] = prev["any_other_cause"] or bool(r["llm_other_cause"])
            if status == "confirmed":
                prev["status"] = "confirmed"
                prev["strict_sources"].add(r["verdict_source"])
                prev["strict_other_cause"] = prev["strict_other_cause"] or bool(r["llm_other_cause"])

    tt_list = []
    for item in term_text_map.values():
        is_conf = item["status"] == "confirmed"
        s_srcs = item["strict_sources"]
        active_srcs = sorted(s_srcs if is_conf else item["all_sources"])
        tt_list.append({
            "term": item["term"],
            "text": item["text"],
            "status": item["status"],
            "verdict_sources": ",".join(active_srcs),
            "has_strict_auto": is_conf and ("auto_rule" in s_srcs),
            "has_strict_non_auto": is_conf and any(s != "auto_rule" for s in s_srcs),
            "has_strict_non_fb_dis": is_conf and any(
                s not in ("single_llm_fallback", "dual_llm_disagreement_nonconfirmed")
                for s in s_srcs
            ),
            "llm_other_cause": item["strict_other_cause"] if is_conf else item["any_other_cause"],
        })
    tt_json_path = os.path.join(args.out_dir, "_tmp_term_texts.jsonl")
    with open(tt_json_path, "w", encoding="utf-8") as f:
        for item in tt_list:
            f.write(json.dumps(item) + "\n")

    # Also write Opus-direct death texts for exact comparison against OpenVSafe's 1,576 people
    opus_death_path = os.path.join(args.out_dir, "_tmp_opus_death_texts.jsonl")
    with open(opus_death_path, "w", encoding="utf-8") as f:
        for txt in opus_direct_death_texts:
            f.write(json.dumps({"text": txt}) + "\n")

    reg_term_parquet = os.path.join(args.out_dir, "confirmed_registrants_by_term.parquet")
    con.execute(f"""
        CREATE TEMP TABLE tt AS
        SELECT t.term,
               t.text,
               t.status,
               t.verdict_sources,
               t.has_strict_auto,
               t.has_strict_non_auto,
               t.has_strict_non_fb_dis,
               (t.llm_other_cause OR COALESCE(lk.other_cause, false)) AS has_other_cause
        FROM read_json('{tt_json_path}',
                       columns={{term: 'VARCHAR', text: 'VARCHAR', status: 'VARCHAR',
                                verdict_sources: 'VARCHAR',
                                has_strict_auto: 'BOOLEAN',
                                has_strict_non_auto: 'BOOLEAN',
                                has_strict_non_fb_dis: 'BOOLEAN',
                                llm_other_cause: 'BOOLEAN'}}) t
        LEFT JOIN read_parquet('{LOOKUP_PARQUET}') lk
            ON t.text = lk.text
    """)

    con.execute(f"""
        COPY (
            SELECT
                tt.term,
                s.REGISTRANT_CODE,
                COUNT(*) AS n_entries,
                COUNT(*) FILTER (WHERE tt.status = 'confirmed') AS n_strict_entries,
                MIN(s.STARTED_ON) AS first_started_on,
                MAX(s.STARTED_ON) AS last_started_on,
                BOOL_OR(tt.status = 'confirmed') AS strict_confirmed,
                BOOL_OR(tt.status = 'confirmed' AND tt.has_strict_non_fb_dis) AS strict_excl_fallback_disagreement,
                BOOL_OR(tt.status = 'confirmed' AND NOT tt.has_other_cause) AS strict_excl_other_cause,
                BOOL_OR(tt.status = 'confirmed' AND tt.has_strict_auto) AS has_uncalibrated_auto_rule,
                (
                    BOOL_OR(tt.status = 'confirmed')
                    AND NOT BOOL_OR(tt.status = 'confirmed' AND tt.has_strict_non_auto)
                ) AS strictly_auto_rule_only,
                ARRAY_TO_STRING(
                    LIST_SORT(LIST_DISTINCT(FLATTEN(LIST(STRING_SPLIT(tt.verdict_sources, ','))))),
                    ','
                ) AS verdict_sources
            FROM read_parquet('{SCORED_GLOB}') s
            JOIN tt
                ON LOWER(TRIM(s.text)) = tt.text
            GROUP BY tt.term, s.REGISTRANT_CODE
        ) TO '{reg_term_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    opus_death_stats = con.execute(f"""
        SELECT COUNT(*) AS entries, COUNT(DISTINCT s.REGISTRANT_CODE) AS people
        FROM read_parquet('{SCORED_GLOB}') s
        JOIN read_json('{opus_death_path}', columns={{text: 'VARCHAR'}}) d
            ON LOWER(TRIM(s.text)) = d.text
    """).fetchone()

    os.remove(tt_json_path)
    os.remove(opus_death_path)

    print(f"  Saved registrant-term table: {reg_term_parquet}")
    print(f"  Opus-direct death cross-check: {opus_death_stats[1]:,} people ({opus_death_stats[0]:,} entries) "
          f"[OpenVSafe manual benchmark: 1,576 free-text death people / 1,986 entries]")

    # Step 4: Person-level VTE hierarchy (PE > DVT > blood_clots) + per-term rollup
    # Restrict ranking strictly to strict_confirmed rows so an uncertain higher-priority VTE subtype
    # never overrides a strict-confirmed lower-priority VTE subtype.
    vte_person_counts = dict(
        con.execute(f"""
            WITH vte_people AS (
                SELECT
                    REGISTRANT_CODE,
                    MIN(CASE term
                        WHEN 'pulmonary_embolism' THEN 1
                        WHEN 'deep_vein_thrombosis' THEN 2
                        WHEN 'blood_clots' THEN 3
                    END) AS best_rank
                FROM read_parquet('{reg_term_parquet}')
                WHERE term IN ('pulmonary_embolism', 'deep_vein_thrombosis', 'blood_clots')
                  AND strict_confirmed
                GROUP BY REGISTRANT_CODE
            )
            SELECT
                CASE best_rank
                    WHEN 1 THEN 'pulmonary_embolism'
                    WHEN 2 THEN 'deep_vein_thrombosis'
                    WHEN 3 THEN 'blood_clots'
                END AS vte_winner_term,
                COUNT(*) AS strict_people
            FROM vte_people
            GROUP BY best_rank
        """).fetchall()
    )

    any_vte_row = con.execute(f"""
        SELECT
            COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE strict_confirmed) AS strict_people,
            COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE strict_excl_fallback_disagreement) AS strict_excl_fb_dis_people,
            COUNT(DISTINCT REGISTRANT_CODE) AS plus_uncertain_people,
            COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE strict_excl_other_cause) AS excl_oc_people,
            COALESCE(SUM(n_strict_entries), 0) AS strict_entries
        FROM read_parquet('{reg_term_parquet}')
        WHERE term IN ('pulmonary_embolism', 'deep_vein_thrombosis', 'blood_clots')
    """).fetchone()

    per_term_people = {
        r[0]: r[1:]
        for r in con.execute(f"""
            SELECT
                term,
                COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE strict_confirmed) AS strict_people,
                COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE strict_excl_fallback_disagreement) AS strict_excl_fb_dis_people,
                COUNT(DISTINCT REGISTRANT_CODE) AS plus_uncertain_people,
                COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE strict_excl_other_cause) AS excl_oc_people,
                COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE strictly_auto_rule_only) AS auto_rule_only_people,
                COALESCE(SUM(n_strict_entries), 0) AS strict_entries
            FROM read_parquet('{reg_term_parquet}')
            GROUP BY term
        """).fetchall()
    }

    # Text-level source counts per effective term
    all_terms = sorted(set(r["term"] for r in final_rows))
    summary_records = []
    audit_records = []

    print(f"\n{'Term':<28} {'People(Strict)':>14} {'People(+Unc)':>13} {'ExclOtherCause':>15} {'PPV_Calib':>11} {'Texts':>8} {'Entries':>9}")
    print("-" * 105)

    for term in all_terms:
        t_rows = [r for r in final_rows if r["effective_term"] == term]
        orig_rows = [r for r in final_rows if r["term"] == term]

        strict_texts = len({r["text"] for r in t_rows if r["final_verdict"] in ("confirmed", "reclassify_promoted")})
        uncertain_texts = len({r["text"] for r in t_rows if r["final_verdict"] == "uncertain"})
        deadlock_texts = sum(1 for d in deadlocked_rows if d["term"] == term)

        sp, sp_no_fb, pup, eop, arp_only, sentries = per_term_people.get(term, (0, 0, 0, 0, 0, 0))

        # Audit PPV sensitivity applied ONLY to registrants depending strictly on unreviewed auto_rule
        # (never discounting registrants who also have an independent reviewed confirmation)
        aud = audit_by_term.get(term, {"n": 0, "confirmed": 0, "uncertain": 0, "rejected": 0})
        if aud["n"] > 0:
            ppv = aud["confirmed"] / aud["n"]
            ppv_lo, ppv_hi = wilson_ci(aud["confirmed"], aud["n"])
        else:
            ppv, ppv_lo, ppv_hi = (1.0, 1.0, 1.0)

        non_auto_only_people = sp - arp_only
        ppv_calib_people = round(non_auto_only_people + arp_only * ppv)

        src_counts = Counter(r["verdict_source"] for r in orig_rows)

        rec = {
            "term": term,
            "confirmed_people_strict": int(sp),
            "confirmed_people_excl_fallback_disagreement": int(sp_no_fb),
            "confirmed_plus_uncertain_people": int(pup),
            "confirmed_people_excl_other_cause": int(eop),
            "auto_rule_only_people": int(arp_only),
            "ppv_calibrated_people": int(ppv_calib_people),
            "vte_hierarchy_dedup_people": int(vte_person_counts.get(term, sp)) if term in VTE_HIERARCHY else None,
            "confirmed_texts_strict": int(strict_texts),
            "uncertain_texts": int(uncertain_texts),
            "deadlocked_texts": int(deadlock_texts),
            "confirmed_entries_strict": int(sentries),
            "auto_confirm_audit_n": int(aud["n"]),
            "auto_confirm_ppv": round(ppv, 4) if aud["n"] > 0 else None,
            "auto_confirm_ppv_ci95_low": round(ppv_lo, 4) if aud["n"] > 0 else None,
            "auto_confirm_ppv_ci95_high": round(ppv_hi, 4) if aud["n"] > 0 else None,
            "source_auto_rule": int(src_counts.get("auto_rule", 0)),
            "source_dual_llm_consensus": int(src_counts.get("dual_llm_consensus", 0)),
            "source_single_llm_fallback": int(src_counts.get("single_llm_fallback", 0)),
            "source_dual_llm_disagreement_nonconfirmed": int(src_counts.get("dual_llm_disagreement_nonconfirmed", 0)),
            "source_opus_4_6_tiebreak": int(src_counts.get("opus_4_6_tiebreak", 0)),
            "source_opus_4_6_death_consensus": int(src_counts.get("opus_4_6_death_consensus", 0)),
            "source_opus_4_6_audit": int(src_counts.get("opus_4_6_audit", 0)),
            "source_three_way_split": int(src_counts.get("three_way_split", 0)),
        }
        summary_records.append(rec)

        if aud["n"] > 0:
            audit_records.append({
                "term": term,
                "audited_n": aud["n"],
                "opus_confirmed": aud["confirmed"],
                "opus_uncertain": aud["uncertain"],
                "opus_rejected": aud["rejected"],
                "strict_ppv": round(ppv, 4),
                "wilson_ci95_low": round(ppv_lo, 4),
                "wilson_ci95_high": round(ppv_hi, 4),
            })

        print(f"{term:<28} {sp:>14,} {pup:>13,} {eop:>15,} {ppv_calib_people:>11,} {strict_texts:>8,} {sentries:>9,}")

    # Append any_vte composite row
    any_vte_rec = {
        "term": "any_vte",
        "confirmed_people_strict": int(any_vte_row[0]),
        "confirmed_people_excl_fallback_disagreement": int(any_vte_row[1]),
        "confirmed_plus_uncertain_people": int(any_vte_row[2]),
        "confirmed_people_excl_other_cause": int(any_vte_row[3]),
        "auto_rule_only_people": None,
        "ppv_calibrated_people": None,
        "vte_hierarchy_dedup_people": int(sum(vte_person_counts.values())),
        "confirmed_texts_strict": int(
            len({
                r["text"]
                for r in final_rows
                if r["effective_term"] in VTE_HIERARCHY
                and r["final_verdict"] in ("confirmed", "reclassify_promoted")
            })
        ),
        "uncertain_texts": int(
            len({
                r["text"]
                for r in final_rows
                if r["effective_term"] in VTE_HIERARCHY and r["final_verdict"] == "uncertain"
            })
        ),
        "deadlocked_texts": int(sum(1 for d in deadlocked_rows if d["term"] in VTE_HIERARCHY)),
        "confirmed_entries_strict": int(any_vte_row[4]),
        "auto_confirm_audit_n": None,
        "auto_confirm_ppv": None,
        "auto_confirm_ppv_ci95_low": None,
        "auto_confirm_ppv_ci95_high": None,
        "source_auto_rule": 0,
        "source_dual_llm_consensus": 0,
        "source_single_llm_fallback": 0,
        "source_dual_llm_disagreement_nonconfirmed": 0,
        "source_opus_4_6_tiebreak": 0,
        "source_opus_4_6_death_consensus": 0,
        "source_opus_4_6_audit": 0,
        "source_three_way_split": 0,
    }
    summary_records.append(any_vte_rec)
    print("-" * 105)
    print(
        f"{'any_vte':<28} {any_vte_rec['confirmed_people_strict']:>14,} "
        f"{any_vte_rec['confirmed_plus_uncertain_people']:>13,} "
        f"{any_vte_rec['confirmed_people_excl_other_cause']:>15,} {'—':>11} "
        f"{any_vte_rec['confirmed_texts_strict']:>8,} {any_vte_rec['confirmed_entries_strict']:>9,}"
    )

    # Write CSV, Parquet, and JSON outputs
    summary_csv = os.path.join(args.out_dir, "summary_person_level.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_records[0].keys()))
        w.writeheader()
        w.writerows(summary_records)

    audit_csv = os.path.join(args.out_dir, "audit_ppv_by_term.csv")
    if audit_records:
        with open(audit_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(audit_records[0].keys()))
            w.writeheader()
            w.writerows(audit_records)

    summary_pq = os.path.join(args.out_dir, "summary_person_level.parquet")
    con.execute(f"""
        COPY (SELECT * FROM read_csv_auto('{summary_csv}'))
        TO '{summary_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    meta = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_human_verdict_spoofing": True,
        "models_in_panel": [
            "openai/gpt-6-luna",
            "deepseek/deepseek-v4.1-flash",
            "claude-opus-4-6 two-pass + QA",
        ],
        "total_candidate_pairs": len(final_rows),
        "vte_blood_clots_promoted": n_vte_promoted,
        "deadlocked_rows_routed_to_uncertain": len(deadlocked_rows),
        "opus_direct_death_people": int(opus_death_stats[1]),
        "opus_direct_death_entries": int(opus_death_stats[0]),
        "openvsafe_manual_death_people_benchmark": 1576,
        "overall_audit_sample_n": sum(a["audited_n"] for a in audit_records),
        "overall_audit_strict_ppv": round(
            sum(a["opus_confirmed"] for a in audit_records)
            / max(1, sum(a["audited_n"] for a in audit_records)),
            4,
        ),
        "summary_by_term": summary_records,
    }
    with open(os.path.join(args.out_dir, "opus_death_counts.json"), "w", encoding="utf-8") as f:
        json.dump({k: meta[k] for k in ("opus_direct_death_people", "opus_direct_death_entries")}, f, indent=2)
    meta_path = os.path.join(args.out_dir, "aesi_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\n=== Done in {time.time() - t0:.1f}s ===")
    print(f"  Summary CSV:      {summary_csv}")
    print(f"  Summary Parquet:  {summary_pq}")
    print(f"  Audit PPV CSV:    {audit_csv}")
    print(f"  Deadlocks JSONL:  {deadlock_path} ({len(deadlocked_rows)} rows)")
    print(f"  Metadata JSON:    {meta_path}")


if __name__ == "__main__":
    main()
