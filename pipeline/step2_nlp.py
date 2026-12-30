"""
Step 2: Free-Text Symptom Extraction via LLM

All unique texts (4.37M) are sent through DeepSeek V4.1 Flash on OpenRouter
with 173 prompted terms and one additional synonym. Results are written as JSONL shards
(one per 50K-text mega-batch) and merged into a parquet lookup table by DuckDB.

Output: symptom_lookup.parquet — a lookup table joining text to
        extracted symptoms and categories, with source attribution.

Columns:
  text             — normalized (lower/trimmed) free-text entry
  symptoms_json    — JSON array of {term, category} objects (normalized)
  covid_infection  — bool: reported COVID infection or positive test
  pregnant         — bool: currently pregnant
  breastfeeding    — bool: currently breastfeeding/nursing/pumping
  healthcare_event — string or null: highest-acuity event mentioned
  conditions       — JSON array of conditions with onset
  other_cause      — bool: explicitly attributes symptoms to non-vaccine cause
  error            — string: non-empty if extraction failed for this row
  source           — "llm"
  count            — how many entries this text appeared in
  n_registrants    — how many distinct people reported this text

Checkpoint shards record progress. Resume requires the same model, provider
and batch settings. Failed extractions are marked in the error column.

Usage:
    python pipeline/step2_nlp.py                # Full run
    python pipeline/step2_nlp.py --resume       # Resume from last shard
    python pipeline/step2_nlp.py --test 5000    # Pool-weighted cost test
"""

import argparse
import sys
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import duckdb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import VSAFE_PROC_DIR, load_project_credentials

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # Only needed for LLM pass


# ---------------------------------------------------------------------------
# System prompt — v6
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = r"""Extract structured information from vaccine check-in entries. For each numbered entry, return a JSON array with one object per entry, IN ORDER. Each object MUST include "id".

Schema: {"id": N, "symptoms": ["term1", "term2", ...or {"term": "other", "raw": "...", "category": "..."}], "covid_infection": bool, "pregnant": bool, "breastfeeding": bool, "healthcare_event": str|null, "conditions_mentioned": [...], "attributed_other_cause": bool}

OMIT fields that are false, null, or []. Example: a row with only symptoms returns {"id": 1, "symptoms": ["headache", "fatigue"]}.

FIELDS:
- id: REQUIRED. Matches the [N] number.
- symptoms: List canonical terms from the vocabulary below as plain strings. ALWAYS prefer a vocabulary term when one fits, including for misspellings, slang, abbreviations, and other languages (cansancio=fatigue, tored=fatigue, mareo=dizziness, sueno=sleep disturbance, charlie horses=muscle spasm, herpes outbreak=cold sores). When NO vocabulary term fits, use {"term": "other", "raw": "<as written>", "category": "<cat>"}.
- covid_infection: true ONLY for a reported COVID-19 infection or POSITIVE test. A NEGATIVE COVID test = false (omit).
- pregnant: true if currently pregnant.
- breastfeeding: true if currently breastfeeding, nursing, or pumping.
- healthcare_event: "hospitalization"/"emergency_room"/"urgent_care"/"doctor_visit"/"surgery"/null. When multiple apply, choose highest acuity: hospitalization > surgery > emergency_room > urgent_care > doctor_visit.
- conditions_mentioned: ALL conditions and acute illnesses. [{"condition": "lupus", "onset": "existing"}, {"condition": "flu", "onset": "new"}, {"condition": "bronchitis", "onset": "unclear"}]. onset: "new"/"existing"/"unclear". Includes acute infections (cold, flu, UTI, pneumonia, norovirus). Extract attached symptoms separately ("ehlers danlos pain" -> condition + "myalgia"). A NEGATIVE test for a condition ("strep test negative", "tested negative for flu") means do NOT record that condition.
- attributed_other_cause: true ONLY when the writer explicitly attributes their symptoms to something other than the vaccine (e.g., "probably just the flu not the shot"). Do NOT set true merely because other conditions exist.

CATEGORIES: cardiac, neurological, autoimmune, respiratory, gastrointestinal, musculoskeletal, dermatological, reproductive, hematological, ophthalmological, audiological, psychiatric, allergic, injection_site, systemic, urinary, dental, metabolic, sensory.

VOCABULARY:
injection_site: injection site pain, injection site swelling, injection site redness, injection site warmth, injection site itching, injection site bruising, injection site lump, injection site numbness
systemic: fatigue, malaise, chills, fever, sweating, weakness, lymphadenopathy, weight loss, weight gain, dehydration, flushing, hot flashes, appetite loss, thirst, peripheral edema, flu-like symptoms
neurological: headache, migraine, dizziness, lightheadedness, paresthesia, numbness, brain fog, cognitive impairment, memory loss, tremor, seizure, Bell's palsy, facial paralysis, syncope, presyncope, vertigo, balance problems, speech difficulty, confusion, insomnia, hypersomnia, sleep disturbance, nerve pain, head pressure
musculoskeletal: myalgia, arthralgia, back pain, neck pain, joint swelling, muscle weakness, muscle spasm, muscle twitching, leg pain, arm pain, shoulder pain, hip pain, knee pain, foot pain, hand pain, axillary pain, fibromyalgia flare
gastrointestinal: nausea, vomiting, diarrhea, constipation, abdominal pain, bloating, acid reflux, difficulty swallowing, dry mouth, mouth sores, hematemesis, rectal bleeding, belching
cardiac: chest pain, palpitations, tachycardia, bradycardia, myocarditis, pericarditis, blood pressure elevation, blood pressure drop, irregular heartbeat, chest tightness
respiratory: cough, shortness of breath, sore throat, nasal congestion, runny nose, wheezing, chest congestion, sneezing, voice changes, sinus pain, hypoxemia, post-nasal drip
dermatological: rash, hives, itching, skin swelling, bruising, petechiae, eczema flare, psoriasis flare, hair loss, skin discoloration, blistering, cold sores, shingles
ophthalmological: blurry vision, eye pain, eye swelling, floaters, vision loss, light sensitivity, double vision, dry eyes, eye redness, watery eyes
audiological: tinnitus, hearing loss, ear pain, ear fullness
reproductive: menstrual changes, heavy periods, missed period, irregular periods, breast pain, pelvic pain, vaginal bleeding, testicular pain, dysmenorrhea
hematological: blood clots, deep vein thrombosis, pulmonary embolism, bruising easily, nosebleed, anemia
psychiatric: anxiety, depression, mood changes, panic attacks, irritability, emotional lability
allergic: anaphylaxis, allergic reaction, angioedema, throat swelling, facial swelling
autoimmune: Guillain-Barre syndrome, autoimmune flare, lupus flare, rheumatoid arthritis flare, multiple sclerosis flare, thyroid disorder
urinary: dysuria, urinary retention, hematuria
dental: toothache, tooth sensitivity, oral pain
metabolic: elevated blood sugar, elevated liver enzymes, low sodium
sensory: anosmia, parosmia, phantosmia, dysgeusia, loss of taste

Negation: "no fever" = do NOT extract. "not a problem" = do NOT extract. "did not have X" = do NOT extract X. "tested negative for X" = do NOT record X as a condition. A negative COVID test does NOT make covid_infection true.
If an event is in the vocabulary, put it in symptoms even when phrased as a diagnosis.
Arm soreness/sore arm after vaccination = "injection site pain" ONLY. Do NOT also extract "arm pain".
Return ONLY a JSON array. No markdown, no explanation."""

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
FREQ_DIR = os.path.join(VSAFE_PROC_DIR, "frequency")
DICT_PATH = os.path.join(VSAFE_PROC_DIR, "symptom_dictionary.json")
OUTPUT_DIR = os.path.join(VSAFE_PROC_DIR, "nlp_extracted")
SHARD_DIR = os.path.join(OUTPUT_DIR, "shards")

# Halt if a shard's error rate exceeds this threshold
MAX_SHARD_ERROR_RATE = 0.02  # 2%
MAX_API_RETRIES = 3  # retries on 429/5xx before giving up
MAX_CONSECUTIVE_FAILURES = 50  # abort shard early if this many calls fail in a row

# pregnancy split into pregnant + breastfeeding
EMPTY_RESULT = {
    "symptoms": [],
    "covid_infection": False,
    "pregnant": False,
    "breastfeeding": False,
    "healthcare_event": None,
    "conditions_mentioned": [],
    "attributed_other_cause": False,
}

# ---------------------------------------------------------------------------
# Vocabulary and validation — all module-level
# ---------------------------------------------------------------------------
VALID_CATEGORIES = {
    "cardiac", "neurological", "autoimmune", "respiratory", "gastrointestinal",
    "musculoskeletal", "dermatological", "reproductive", "hematological",
    "ophthalmological", "audiological", "psychiatric", "allergic",
    "injection_site", "systemic", "urinary", "dental", "metabolic",
    "sensory", "unclassified",
}

VALID_HEALTHCARE_EVENTS = {
    "hospitalization", "emergency_room", "urgent_care", "doctor_visit", "surgery",
}

VALID_ONSETS = {"new", "existing", "unclear"}

# Built from the vocabulary in the prompt — one source of truth
VOCAB_CATEGORIES = {
    "injection site pain": "injection_site", "injection site swelling": "injection_site",
    "injection site redness": "injection_site", "injection site warmth": "injection_site",
    "injection site itching": "injection_site", "injection site bruising": "injection_site",
    "injection site lump": "injection_site", "injection site numbness": "injection_site",
    "fatigue": "systemic", "malaise": "systemic", "chills": "systemic",
    "fever": "systemic", "sweating": "systemic", "weakness": "systemic",
    "lymphadenopathy": "systemic", "weight loss": "systemic", "weight gain": "systemic",
    "dehydration": "systemic", "flushing": "systemic", "hot flashes": "systemic",
    "appetite loss": "systemic", "thirst": "systemic", "peripheral edema": "systemic",
    "flu-like symptoms": "systemic",
    "headache": "neurological", "migraine": "neurological", "dizziness": "neurological",
    "lightheadedness": "neurological", "paresthesia": "neurological",
    "numbness": "neurological", "brain fog": "neurological",
    "cognitive impairment": "neurological", "memory loss": "neurological",
    "tremor": "neurological", "seizure": "neurological", "Bell's palsy": "neurological",
    "facial paralysis": "neurological", "syncope": "neurological",
    "presyncope": "neurological", "vertigo": "neurological",
    "balance problems": "neurological", "speech difficulty": "neurological",
    "confusion": "neurological", "insomnia": "neurological",
    "hypersomnia": "neurological", "sleep disturbance": "neurological",
    "nerve pain": "neurological", "head pressure": "neurological",
    "myalgia": "musculoskeletal", "arthralgia": "musculoskeletal",
    "back pain": "musculoskeletal", "neck pain": "musculoskeletal",
    "joint swelling": "musculoskeletal", "muscle weakness": "musculoskeletal",
    "muscle spasm": "musculoskeletal", "muscle twitching": "musculoskeletal",
    "leg pain": "musculoskeletal", "arm pain": "musculoskeletal",
    "shoulder pain": "musculoskeletal", "hip pain": "musculoskeletal",
    "knee pain": "musculoskeletal", "foot pain": "musculoskeletal",
    "hand pain": "musculoskeletal", "axillary pain": "musculoskeletal",
    "fibromyalgia flare": "musculoskeletal",
    "nausea": "gastrointestinal", "vomiting": "gastrointestinal",
    "diarrhea": "gastrointestinal", "constipation": "gastrointestinal",
    "abdominal pain": "gastrointestinal", "bloating": "gastrointestinal",
    "acid reflux": "gastrointestinal", "difficulty swallowing": "gastrointestinal",
    "dry mouth": "gastrointestinal", "mouth sores": "gastrointestinal",
    "hematemesis": "gastrointestinal",
    "rectal bleeding": "gastrointestinal", "hematochezia": "gastrointestinal",
    "belching": "gastrointestinal",
    "chest pain": "cardiac", "palpitations": "cardiac", "tachycardia": "cardiac",
    "bradycardia": "cardiac", "myocarditis": "cardiac", "pericarditis": "cardiac",
    "blood pressure elevation": "cardiac", "blood pressure drop": "cardiac",
    "irregular heartbeat": "cardiac", "chest tightness": "cardiac",
    "cough": "respiratory", "shortness of breath": "respiratory",
    "sore throat": "respiratory", "nasal congestion": "respiratory",
    "runny nose": "respiratory", "wheezing": "respiratory",
    "chest congestion": "respiratory", "sneezing": "respiratory",
    "voice changes": "respiratory", "sinus pain": "respiratory",
    "hypoxemia": "respiratory", "post-nasal drip": "respiratory",
    "rash": "dermatological", "hives": "dermatological", "itching": "dermatological",
    "skin swelling": "dermatological", "bruising": "dermatological",
    "petechiae": "dermatological", "eczema flare": "dermatological",
    "psoriasis flare": "dermatological", "hair loss": "dermatological",
    "skin discoloration": "dermatological", "blistering": "dermatological",
    "cold sores": "dermatological", "shingles": "dermatological",
    "blurry vision": "ophthalmological", "eye pain": "ophthalmological",
    "eye swelling": "ophthalmological", "floaters": "ophthalmological",
    "vision loss": "ophthalmological", "light sensitivity": "ophthalmological",
    "double vision": "ophthalmological", "dry eyes": "ophthalmological",
    "eye redness": "ophthalmological", "watery eyes": "ophthalmological",
    "tinnitus": "audiological", "hearing loss": "audiological",
    "ear pain": "audiological", "ear fullness": "audiological",
    "menstrual changes": "reproductive", "heavy periods": "reproductive",
    "missed period": "reproductive", "irregular periods": "reproductive",
    "breast pain": "reproductive", "pelvic pain": "reproductive",
    "vaginal bleeding": "reproductive", "testicular pain": "reproductive",
    "dysmenorrhea": "reproductive",
    "blood clots": "hematological", "deep vein thrombosis": "hematological",
    "pulmonary embolism": "hematological", "bruising easily": "hematological",
    "nosebleed": "hematological", "anemia": "hematological",
    "anxiety": "psychiatric", "depression": "psychiatric",
    "mood changes": "psychiatric", "panic attacks": "psychiatric",
    "irritability": "psychiatric", "emotional lability": "psychiatric",
    "anaphylaxis": "allergic", "allergic reaction": "allergic",
    "angioedema": "allergic", "throat swelling": "allergic",
    "facial swelling": "allergic",
    "Guillain-Barre syndrome": "autoimmune", "autoimmune flare": "autoimmune",
    "lupus flare": "autoimmune", "rheumatoid arthritis flare": "autoimmune",
    "multiple sclerosis flare": "autoimmune", "thyroid disorder": "autoimmune",
    "dysuria": "urinary", "urinary retention": "urinary", "hematuria": "urinary",
    "toothache": "dental", "tooth sensitivity": "dental", "oral pain": "dental",
    "elevated blood sugar": "metabolic", "elevated liver enzymes": "metabolic",
    "low sodium": "metabolic",
    "anosmia": "sensory", "parosmia": "sensory", "phantosmia": "sensory",
    "dysgeusia": "sensory", "loss of taste": "sensory",
}

# Pre-built lowercase lookup (built once, not per symptom)
VOCAB_LOWER = {k.lower(): (k, v) for k, v in VOCAB_CATEGORIES.items()}

# Synonym canonicalization (hematochezia -> rectal bleeding)
VOCAB_CANONICAL = {
    "hematochezia": "rectal bleeding",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_credentials():
    return load_project_credentials()


def load_dictionary(path):
    if not os.path.exists(path):
        print(f"WARNING: No dictionary at {path}, skipping dict pass")
        return {}
    with open(path) as f:
        return json.load(f)


def load_frequency_table(con):
    rows = con.execute(f"""
        SELECT text, count, n_registrants
        FROM read_parquet('{FREQ_DIR}/exact_frequency.parquet')
        ORDER BY count DESC, text
    """).fetchall()
    return rows


def parse_json_response(content):
    if not content:
        return None
    content = content.strip()
    if content.startswith("```"):
        lines = content.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        content = "\n".join(lines).strip()
    content = re.sub(r',\s*([}\]])', r'\1', content)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r'\[.*\]', content, re.DOTALL)
        if match:
            try:
                return json.loads(re.sub(r',\s*([}\]])', r'\1', match.group()))
            except json.JSONDecodeError:
                pass
    return None


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def normalize_result(r):
    """Module-level VOCAB_LOWER, plain-string symptoms, validation, dedup."""
    if not isinstance(r, dict):
        return dict(EMPTY_RESULT)

    symptoms = r.get("symptoms", [])
    norm_symptoms = []
    seen_terms = set()

    for s in symptoms:
        if isinstance(s, str):
            s_lower = s.lower()
            canonical = VOCAB_CANONICAL.get(s_lower)
            if canonical:
                s_lower = canonical.lower()
            match = VOCAB_LOWER.get(s_lower)
            if match:
                canon_term, canon_cat = match
                if canon_term.lower() not in seen_terms:
                    norm_symptoms.append({"term": canon_term, "category": canon_cat})
                    seen_terms.add(canon_term.lower())
            else:
                norm_symptoms.append({"term": "other", "raw": s, "category": "unclassified"})
        elif isinstance(s, dict) and "term" in s:
            term = s["term"]
            cat = s.get("category", "systemic")
            if term == "other":
                raw = s.get("raw", "")
                if not raw:
                    continue
                entry = {"term": "other", "raw": raw, "category": cat}
                if cat not in VALID_CATEGORIES:
                    entry["category"] = "unclassified"
                norm_symptoms.append(entry)
            else:
                term_lower = term.lower()
                canonical = VOCAB_CANONICAL.get(term_lower)
                if canonical:
                    term_lower = canonical.lower()
                match = VOCAB_LOWER.get(term_lower)
                if match:
                    canon_term, canon_cat = match
                    if canon_term.lower() not in seen_terms:
                        norm_symptoms.append({"term": canon_term, "category": canon_cat})
                        seen_terms.add(canon_term.lower())
                else:
                    norm_symptoms.append({
                        "term": "other", "raw": term,
                        "category": cat if cat in VALID_CATEGORIES else "unclassified",
                    })

    conditions = r.get("conditions_mentioned", r.get("preexisting_conditions", [])) or []
    norm_conditions = []
    for c in conditions:
        if isinstance(c, dict):
            onset = c.get("onset", "unclear")
            if onset not in VALID_ONSETS:
                onset = "unclear"
            norm_conditions.append({
                "condition": c.get("condition", str(c)),
                "onset": onset,
            })
        elif isinstance(c, str):
            norm_conditions.append({"condition": c, "onset": "unclear"})

    diagnoses = r.get("diagnoses", []) or []
    existing_conds = {c["condition"].lower() for c in norm_conditions}
    for dx in diagnoses:
        if isinstance(dx, str) and dx.lower() not in existing_conds:
            norm_conditions.append({"condition": dx, "onset": "new"})
            existing_conds.add(dx.lower())

    for c in norm_conditions:
        onset = c.get("onset", "unclear")
        if onset == "existing":
            continue
        cond_lower = c.get("condition", "").lower()
        canonical = VOCAB_CANONICAL.get(cond_lower, cond_lower)
        match = VOCAB_LOWER.get(canonical)
        if match and canonical not in seen_terms:
            canon_term, canon_cat = match
            norm_symptoms.append({"term": canon_term, "category": canon_cat})
            seen_terms.add(canonical)

    he = r.get("healthcare_event") or None
    if he and he not in VALID_HEALTHCARE_EVENTS:
        he = None

    pregnant = bool(r.get("pregnant", r.get("pregnancy", False)))
    breastfeeding = bool(r.get("breastfeeding", False))
    other_count = sum(1 for s in norm_symptoms if s.get("term") == "other")

    return {
        "symptoms": norm_symptoms,
        "covid_infection": bool(r.get("covid_infection", False)),
        "pregnant": pregnant,
        "breastfeeding": breastfeeding,
        "healthcare_event": he,
        "conditions_mentioned": norm_conditions,
        "attributed_other_cause": bool(r.get("attributed_other_cause", False)),
        "_other_count": other_count,
    }


# ---------------------------------------------------------------------------
# LLM extraction
# ---------------------------------------------------------------------------

def _make_extra_body(provider=None):
    extra = {"reasoning_effort": "none"}
    if provider:
        extra["provider"] = {"order": [provider], "allow_fallbacks": False}
    return extra


def llm_extract_batch(client, texts, ids, model, extra_body):
    numbered = "\n".join(f"[{ids[i]}] {t}" for i, t in enumerate(texts))
    try:
        # Retry with backoff on 429/5xx
        response = None
        for _attempt in range(MAX_API_RETRIES):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": numbered}
                    ],
                    temperature=0, seed=1,
                    max_tokens=len(texts) * 120,
                    extra_body=extra_body,
                )
                break
            except Exception as _retry_err:
                _err_s = str(_retry_err)
                # Retry on rate limits, server errors, and connection issues
                import urllib.error, http.client
                retryable = (ConnectionError, TimeoutError,
                             urllib.error.URLError, http.client.RemoteDisconnected)
                try:
                    import openai as _oai
                    retryable = retryable + (_oai.APIConnectionError, _oai.APITimeoutError)
                except (ImportError, AttributeError):
                    pass
                if (any(c in _err_s for c in ("429", "500", "502", "503", "529"))
                        or isinstance(_retry_err, retryable)):
                    time.sleep(2 ** _attempt)
                    continue
                raise
        if response is None:
            return None, None, "max_retries_exhausted"
        finish = response.choices[0].finish_reason
        if finish == "length":
            return None, response.usage, "truncated"
        content = response.choices[0].message.content
        parsed = parse_json_response(content)
        if parsed is None:
            return None, response.usage, "parse_failed"
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list):
            return None, response.usage, "not_list"
        result_by_id = {}
        for r in parsed:
            if isinstance(r, dict) and "id" in r:
                try:
                    rid = int(r["id"])
                except (ValueError, TypeError):
                    continue
                if rid in result_by_id:
                    return None, response.usage, f"duplicate_id_{rid}"
                result_by_id[rid] = normalize_result(r)
        results = []
        for entry_id in ids:
            if entry_id in result_by_id:
                results.append(result_by_id[entry_id])
            else:
                return None, response.usage, f"id_mismatch_missing_{entry_id}"
        return results, response.usage, None
    except Exception as e:
        return None, None, str(e)


def llm_extract_single(client, text, entry_id, model, extra_body):
    try:
        # Backoff + finish_reason check on singles
        response = None
        for _attempt in range(MAX_API_RETRIES):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"[{entry_id}] {text}"}
                    ],
                    temperature=0, seed=1, max_tokens=300,
                    extra_body=extra_body,
                )
                break
            except Exception as _retry_err:
                _err_s = str(_retry_err)
                # Retry on rate limits, server errors, and connection issues
                import urllib.error, http.client
                retryable = (ConnectionError, TimeoutError,
                             urllib.error.URLError, http.client.RemoteDisconnected)
                try:
                    import openai as _oai
                    retryable = retryable + (_oai.APIConnectionError, _oai.APITimeoutError)
                except (ImportError, AttributeError):
                    pass
                if (any(c in _err_s for c in ("429", "500", "502", "503", "529"))
                        or isinstance(_retry_err, retryable)):
                    time.sleep(2 ** _attempt)
                    continue
                raise
        if response is None:
            result = dict(EMPTY_RESULT)
            result["_error"] = "max_retries_exhausted"
            return result, None
        if response.choices[0].finish_reason == "length":
            result = dict(EMPTY_RESULT)
            result["_error"] = "truncated"
            return result, response.usage
        content = response.choices[0].message.content
        parsed = parse_json_response(content)
        if parsed is None:
            result = dict(EMPTY_RESULT)
            result["_error"] = "parse_failed"
            return result, response.usage
        if isinstance(parsed, list):
            parsed = parsed[0] if parsed else {}
        return normalize_result(parsed), response.usage
    except Exception as e:
        result = dict(EMPTY_RESULT)
        result["_error"] = str(e)
        return result, None


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------

def _schema_hash():
    import hashlib
    return hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:16]


def _text_list_hash(texts_with_meta):
    import hashlib
    h = hashlib.sha256()
    h.update(str(len(texts_with_meta)).encode())
    for t, c, n in texts_with_meta:
        h.update(t.encode('utf-8', errors='replace'))
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Shard-based LLM pass
# ---------------------------------------------------------------------------

def _write_shard(shard_path, indexed_results, texts_with_meta):
    """Write shard from list of (global_idx, result) pairs."""
    tmp = shard_path + ".tmp"
    with open(tmp, "w") as f:
        for global_idx, r in indexed_results:
            text, count, n_reg = texts_with_meta[global_idx]
            if r is None:
                r = dict(EMPTY_RESULT)
                r["_error"] = "no_result"
            row = {
                "text": text, "count": count, "n_registrants": n_reg,
                "symptoms_json": json.dumps(r.get("symptoms", [])),
                "covid_infection": r.get("covid_infection", False),
                "pregnant": r.get("pregnant", False),
                "breastfeeding": r.get("breastfeeding", False),
                "healthcare_event": r.get("healthcare_event"),
                "conditions": json.dumps(r.get("conditions_mentioned", [])),
                "other_cause": r.get("attributed_other_cause", False),
                "error": r.get("_error", ""),
                "source": r.get("source", "llm"),
            }
            f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, shard_path)


def _write_progress(progress_path, data):
    tmp = progress_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, progress_path)


def run_llm_pass(texts_with_meta, client, model, extra_body,
                 workers=20, entries_per_call=25, checkpoint_every=50000,
                 resume=False, shard_dir=None):
    if shard_dir is None:
        shard_dir = SHARD_DIR
    os.makedirs(shard_dir, exist_ok=True)
    total = len(texts_with_meta)

    # Refuse stale shards on fresh (non-resume) start
    if not resume:
        import glob as _g
        existing = _g.glob(os.path.join(shard_dir, "shard_*.jsonl"))
        if existing:
            print(f"  FATAL: {len(existing)} shard files already in {shard_dir}.\n"
                  f"  Use --resume to continue, or delete the shards to restart.",
                  file=sys.stderr)
            sys.exit(1)
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0}
    total_errors = 0
    total_retries = 0

    progress_path = os.path.join(shard_dir, "progress.json")
    resume_from = 0

    # Warn if shards exist but no progress file
    if resume and not os.path.exists(progress_path):
        import glob as _g2
        existing_shards = _g2.glob(os.path.join(shard_dir, "shard_*.jsonl"))
        if existing_shards:
            print(f"  FATAL: {len(existing_shards)} shards exist but no progress.json.\n"
                  f"  Cannot determine where to resume. Delete shards to restart.",
                  file=sys.stderr)
            sys.exit(1)
    if resume and os.path.exists(progress_path):
        with open(progress_path) as f:
            progress = json.load(f)
        cp_schema = progress.get("schema_hash", "")
        cp_texts = progress.get("text_list_hash", "")
        if not cp_schema or not cp_texts:
            print("  FATAL: Progress file has no hashes. Clear shards and restart.",
                  file=sys.stderr)
            sys.exit(1)
        if cp_schema != _schema_hash():
            print("  FATAL: Schema changed. Clear shards and restart.", file=sys.stderr)
            sys.exit(1)
        if cp_texts != _text_list_hash(texts_with_meta):
            print("  FATAL: Text list changed. Clear shards and restart.", file=sys.stderr)
            sys.exit(1)
        # Refuse resume with different model/provider/entries_per_call
        saved_model = progress.get("model")
        saved_provider = progress.get("provider")
        cur_provider = extra_body.get("provider", {}).get("order", [None])[0]
        saved_epc = progress.get("entries_per_call")
        mismatches = []
        if saved_model and saved_model != model:
            mismatches.append(f"model: {saved_model} -> {model}")
        if saved_provider and saved_provider != cur_provider:
            mismatches.append(f"provider: {saved_provider} -> {cur_provider}")
        if saved_epc and saved_epc != entries_per_call:
            mismatches.append(f"entries_per_call: {saved_epc} -> {entries_per_call}")
        if mismatches:
            print(f"  FATAL: Run parameters changed:\n"
                  f"    {'; '.join(mismatches)}\n"
                  f"  Clear shards and restart, or use original parameters.",
                  file=sys.stderr)
            sys.exit(1)
        resume_from = progress["completed"]
        total_usage = progress.get("usage", total_usage)
        total_errors = progress.get("errors", 0)
        total_retries = progress.get("retries", 0)
        print(f"  Resumed from shard at {resume_from:,}")

    t0 = time.time()
    logged_provider = False

    # Global shuffle so mega-batch windows aren't
    # 50K alphabetical neighbours among singletons
    global_order = list(range(total))
    random.Random(42).shuffle(global_order)

    for mega_start in range(resume_from, total, checkpoint_every):
        mega_end = min(mega_start + checkpoint_every, total)
        mega_indices = global_order[mega_start:mega_end]

        mega_results = {}
        chunks = []
        cur_texts = []
        cur_indices = []

        for global_idx in mega_indices:
            text = texts_with_meta[global_idx][0]
            if isinstance(text, str) and len(text.strip()) > 2:
                # Full untruncated narrative (previously truncated via [:500])
                cur_texts.append(text.strip())
                cur_indices.append(global_idx)
                if len(cur_texts) >= entries_per_call:
                    chunks.append((cur_texts, cur_indices))
                    cur_texts = []
                    cur_indices = []
            else:
                r = dict(EMPTY_RESULT)
                r["source"] = "llm"
                mega_results[global_idx] = r
        if cur_texts:
            chunks.append((cur_texts, cur_indices))

        retry_texts = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_ci = {}
            for ci, (texts, indices) in enumerate(chunks):
                ids = list(range(1, len(texts) + 1))
                future = executor.submit(llm_extract_batch, client, texts, ids,
                                         model, extra_body)
                future_to_ci[future] = ci

            done_count = len(mega_results)
            for future in as_completed(future_to_ci):
                ci = future_to_ci[future]
                batch_texts, batch_indices = chunks[ci]
                batch_results, usage, error = future.result()
                if usage:
                    total_usage["prompt_tokens"] += usage.prompt_tokens
                    total_usage["completion_tokens"] += usage.completion_tokens
                    if not logged_provider:
                        logged_provider = True
                        pinned = extra_body.get("provider", {}).get("order", ["any"])[0]
                        print(f"  First batch OK. Pinned provider: {pinned}")
                if batch_results is None:
                    total_retries += len(batch_indices)
                    consecutive_fails = getattr(run_llm_pass, '_consec', 0) + 1
                    run_llm_pass._consec = consecutive_fails
                    if consecutive_fails >= MAX_CONSECUTIVE_FAILURES:
                        print(f"\n  HALT: {consecutive_fails} consecutive batch "
                              f"failures. Provider may be down.", file=sys.stderr)
                        sys.exit(1)
                    for j, idx in enumerate(batch_indices):
                        retry_texts.append((idx, batch_texts[j]))
                else:
                    run_llm_pass._consec = 0  # reset on success
                    for j, idx in enumerate(batch_indices):
                        if j < len(batch_results):
                            r = batch_results[j]
                            r["source"] = "llm"
                            mega_results[idx] = r
                        else:
                            retry_texts.append((idx, batch_texts[j]))
                done_count += len(batch_indices)
                if done_count % 5000 < entries_per_call:
                    elapsed = time.time() - t0
                    processed = mega_start + done_count - resume_from
                    eps = processed / elapsed if elapsed > 0 else 0
                    cost_est = (total_usage["prompt_tokens"] / 1e6 * 0.20 +
                                total_usage["completion_tokens"] / 1e6 * 0.60)
                    print(f"    {mega_start + done_count:,}/{total:,} "
                          f"({eps:.0f} texts/s, ~${cost_est:.2f} est, "
                          f"{len(retry_texts)} retries)", flush=True)

        # Phase 2: binary split retry
        if retry_texts:
            half_size = max(entries_per_call // 2, 2)
            half_chunks = [retry_texts[i:i + half_size]
                           for i in range(0, len(retry_texts), half_size)]
            print(f"    Retrying {len(retry_texts)} texts in {len(half_chunks)} "
                  f"half-batches...", flush=True)
            still_failed = []
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_hc = {}
                for hci, half in enumerate(half_chunks):
                    texts = [t for _, t in half]
                    ids = list(range(1, len(texts) + 1))
                    future = executor.submit(llm_extract_batch, client, texts, ids,
                                             model, extra_body)
                    future_to_hc[future] = hci
                for future in as_completed(future_to_hc):
                    hci = future_to_hc[future]
                    half = half_chunks[hci]
                    batch_results, usage, error = future.result()
                    if usage:
                        total_usage["prompt_tokens"] += usage.prompt_tokens
                        total_usage["completion_tokens"] += usage.completion_tokens
                    if batch_results is None:
                        still_failed.extend(half)
                    else:
                        for j, (idx, txt) in enumerate(half):
                            if j < len(batch_results):
                                r = batch_results[j]
                                r["source"] = "llm"
                                mega_results[idx] = r
                            else:
                                still_failed.append((idx, txt))

            # Phase 3: individual retry
            if still_failed:
                print(f"    Retrying {len(still_failed)} texts individually...",
                      flush=True)
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    future_to_idx = {}
                    for idx, text in still_failed:
                        future = executor.submit(llm_extract_single, client,
                                                 text, 1, model, extra_body)
                        future_to_idx[future] = idx
                    for future in as_completed(future_to_idx):
                        idx = future_to_idx[future]
                        r, usage = future.result()
                        r["source"] = "llm"
                        if "_error" in r:
                            total_errors += 1
                        mega_results[idx] = r
                        if usage:
                            total_usage["prompt_tokens"] += usage.prompt_tokens
                            total_usage["completion_tokens"] += usage.completion_tokens

        # Build shard from the actual shuffled indices that were processed
        indexed_results = [(idx, mega_results.get(idx)) for idx in mega_indices]

        # Halt if shard error rate exceeds threshold
        shard_errors = sum(1 for _, r in indexed_results
                           if r is None or (isinstance(r, dict) and r.get("_error")))
        shard_error_rate = shard_errors / max(len(indexed_results), 1)
        if shard_error_rate > MAX_SHARD_ERROR_RATE:
            print(f"\n  HALT: Shard error rate {shard_error_rate:.1%} "
                  f"({shard_errors}/{len(indexed_results)}) exceeds "
                  f"{MAX_SHARD_ERROR_RATE:.0%} threshold.\n"
                  f"  NOT writing shard or advancing progress.\n"
                  f"  Check provider status and re-run with --resume.",
                  file=sys.stderr, flush=True)
            sys.exit(1)

        shard_path = os.path.join(shard_dir, f"shard_{mega_end:010d}.jsonl")
        _write_shard(shard_path, indexed_results, texts_with_meta)

        _write_progress(progress_path, {
            "completed": mega_end, "total": total,
            "usage": total_usage, "errors": total_errors,
            "retries": total_retries,
            "schema_hash": _schema_hash(),
            "text_list_hash": _text_list_hash(texts_with_meta),
            "model": model,
            "provider": extra_body.get("provider", {}).get("order", [None])[0],
            "entries_per_call": entries_per_call,
        })

        mega_results = None
        indexed_results = None

        elapsed = time.time() - t0
        cost_est = (total_usage["prompt_tokens"] / 1e6 * 0.20 +
                    total_usage["completion_tokens"] / 1e6 * 0.60)
        print(f"    Shard saved at {mega_end:,} (~${cost_est:.2f} est)", flush=True)

    elapsed = time.time() - t0
    cost_est = (total_usage["prompt_tokens"] / 1e6 * 0.20 +
                total_usage["completion_tokens"] / 1e6 * 0.60)
    print(f"\n  LLM pass complete: {total:,} texts, {total_errors} errors, "
          f"{total_retries} retries, ~${cost_est:.2f} est, {elapsed/3600:.1f}h")
    print(f"  Token split: {total_usage['prompt_tokens']:,} prompt, "
          f"{total_usage['completion_tokens']:,} completion")
    print(f"  NOTE: Cost uses $0.20/$0.60 per M tokens. "
          f"Check OpenRouter dashboard for actual spend.")
    return total_usage, total_errors, total_retries


# ---------------------------------------------------------------------------
# Save lookup from shards
# ---------------------------------------------------------------------------

def _save_lookup_from_shards(con, shard_dir, output_dir):
    import glob as _glob
    shards = sorted(_glob.glob(os.path.join(shard_dir, "shard_*.jsonl")))
    if not shards:
        print("  No shards to save.")
        return
    shard_glob = os.path.join(shard_dir, "shard_*.jsonl")
    out_path = os.path.join(output_dir, "symptom_lookup.parquet")
    con.execute(f"""
        COPY (
            SELECT text, symptoms_json, covid_infection,
                   pregnant, breastfeeding,
                   healthcare_event, conditions, other_cause,
                   error, source,
                   CAST(count AS INTEGER) as count,
                   CAST(n_registrants AS INTEGER) as n_registrants
            FROM read_json('{shard_glob}',
                           columns={{text: 'VARCHAR', symptoms_json: 'VARCHAR',
                                    covid_infection: 'BOOLEAN',
                                    pregnant: 'BOOLEAN',
                                    breastfeeding: 'BOOLEAN',
                                    healthcare_event: 'VARCHAR',
                                    conditions: 'VARCHAR',
                                    other_cause: 'BOOLEAN',
                                    error: 'VARCHAR',
                                    source: 'VARCHAR',
                                    count: 'BIGINT', n_registrants: 'BIGINT'}})
            ORDER BY count DESC, text
        ) TO '{out_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    size = os.path.getsize(out_path) / 1e6
    n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_path}')").fetchone()[0]
    errs = con.execute(f"""
        SELECT COUNT(*) FROM read_parquet('{out_path}')
        WHERE error IS NOT NULL AND error != ''
    """).fetchone()[0]
    print(f"  Saved: {out_path} ({n:,} texts, {size:.1f}MB, {errs} errors)")

    # Assert row count == distinct texts == expected
    n_distinct = con.execute(f"""
        SELECT COUNT(DISTINCT text) FROM read_parquet('{out_path}')
    """).fetchone()[0]
    if n != n_distinct:
        print(f"  ERROR: {n} rows but {n_distinct} distinct texts. "
              f"Stale shards?", file=sys.stderr)
        sys.exit(1)


# _save_lookup_test removed — --test now uses run_llm_pass + _save_lookup_from_shards


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Step 2: LLM extraction")
    parser.add_argument("--test", type=int, default=0,
                        help="Pool-weighted cost test on N texts")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last shard")
    parser.add_argument("--model", default="deepseek/deepseek-v4.1-flash")
    parser.add_argument("--provider", default="DeepInfra",
                        help="OpenRouter provider to pin (default: DeepInfra)")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--entries-per-call", type=int, default=25)
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='2GB'")
    t0 = time.time()

    print("Loading frequency table...", flush=True)
    freq = load_frequency_table(con)
    total_entries = sum(r[1] for r in freq)
    print(f"  {len(freq):,} unique texts, {total_entries:,} total entries")

    print("Loading dictionary...", flush=True)
    dictionary = load_dictionary(DICT_PATH)
    dict_text_set = set(dictionary.keys())
    dict_count = sum(1 for t, c, n in freq if t in dict_text_set)
    print(f"  {len(dictionary):,} dictionary entries")

    print(f"\n=== Text inventory ===", flush=True)
    print(f"  {len(freq):,} unique texts ({total_entries:,} entries)")
    print(f"  {dict_count:,} match dictionary (LLM-extracted; dict is cross-check)")

    if OpenAI is None:
        print("ERROR: openai package not installed. Run: pip install openai")
        return

    creds = load_credentials()
    api_key = creds.get("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: No OPENROUTER_API_KEY in credentials")
        return

    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
    extra_body = _make_extra_body(args.provider)

    remaining = list(freq)
    remaining.sort(key=lambda x: (-x[1], x[0]))

    if args.test > 0:
        # Route --test through run_llm_pass with temp shard dir
        import shutil
        rng = random.Random(42)
        test_indices = rng.sample(range(len(remaining)),
                                  min(args.test, len(remaining)))
        test_set = [remaining[i] for i in sorted(test_indices)]

        print(f"\n=== Cost Test ({len(test_set):,} texts via run_llm_pass) ===",
              flush=True)
        print(f"  Provider: {args.provider}")

        test_shard_dir = os.path.join(OUTPUT_DIR, "_test_shards")
        if os.path.exists(test_shard_dir):
            shutil.rmtree(test_shard_dir)

        usage, errors, retries = run_llm_pass(
            test_set, client, args.model, extra_body,
            workers=args.workers,
            entries_per_call=args.entries_per_call,
            checkpoint_every=1000,  # small shards to exercise boundaries
            resume=False,
            shard_dir=test_shard_dir,
        )

        # Write to test filename, not the real lookup
        test_out_dir = os.path.join(OUTPUT_DIR, "_test_output")
        os.makedirs(test_out_dir, exist_ok=True)
        print(f"\n  Building test parquet from shards...", flush=True)
        _save_lookup_from_shards(con, test_shard_dir, test_out_dir)

        out_path = os.path.join(test_out_dir, "symptom_lookup.parquet")
        n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_path}')").fetchone()[0]
        if n != len(test_set):
            print(f"  ERROR: Expected {len(test_set)} rows, got {n}", file=sys.stderr)
            sys.exit(1)

        cost_est = (usage["prompt_tokens"] / 1e6 * 0.20 +
                    usage["completion_tokens"] / 1e6 * 0.60)
        proj_cost = cost_est / len(test_set) * len(remaining) if test_set else 0
        print(f"\n  Test: {n} rows, {errors} errors, {retries} retries")
        print(f"  Cost: ~${cost_est:.2f} est for {len(test_set):,} texts")
        print(f"  Projected full: ~${proj_cost:.2f} est for {len(remaining):,} texts")
        print(f"  Token split: {usage['prompt_tokens']:,} prompt, "
              f"{usage['completion_tokens']:,} completion")
        print(f"  NOTE: Check OpenRouter dashboard for actual spend.")

        # Cleanup
        shutil.rmtree(test_shard_dir, ignore_errors=True)
        shutil.rmtree(test_out_dir, ignore_errors=True)
        # Verify real shard dir is untouched
        import glob as _g
        real_shards = _g.glob(os.path.join(SHARD_DIR, "shard_*.jsonl"))
        if real_shards:
            print(f"  WARNING: {len(real_shards)} files in real shard dir {SHARD_DIR}")
        else:
            print(f"  Real shard dir untouched: OK")
        return
    # === Full run ===
    print(f"\n=== Full LLM Pass ({len(remaining):,} texts) ===", flush=True)
    print(f"  Provider: {args.provider}")
    print(f"  Shard dir: {SHARD_DIR}")

    usage, errors, retries = run_llm_pass(
        remaining, client, args.model, extra_body,
        workers=args.workers,
        entries_per_call=args.entries_per_call,
        checkpoint_every=50000,
        resume=args.resume,
    )

    print(f"\n  Building parquet from shards...", flush=True)
    _save_lookup_from_shards(con, SHARD_DIR, OUTPUT_DIR)

    # Verify row count matches expected
    out_path = os.path.join(OUTPUT_DIR, "symptom_lookup.parquet")
    n_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_path}')").fetchone()[0]
    if n_rows != len(remaining):
        print(f"  ERROR: Expected {len(remaining):,} rows, got {n_rows:,}. "
              f"Missing shard?", file=sys.stderr)
        sys.exit(1)

    elapsed = time.time() - t0
    print(f"\n=== Complete ({elapsed / 3600:.1f}h) ===")


if __name__ == "__main__":
    main()
