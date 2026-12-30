# NLP extraction validation samples

These samples document the earlier v5 output schema. The current extractor
separates pregnancy and breastfeeding. Repeating the sampling procedure
sends text to OpenRouter and incurs charges.

## Sample schema

Per-entry output:
- `symptoms`: `[{"term": "<canonical>", "category": "<cat>"}]` — from 174-term
  controlled vocabulary. Off-vocabulary → `{"term": "other", "raw": "...", "category": "..."}`
- `covid_infection`: bool
- `pregnancy`: bool
- `healthcare_event`: hospitalization / ER / urgent_care / doctor_visit / surgery / null
- `conditions_mentioned`: `[{"condition": "...", "onset": "new|existing|unclear"}]`
  — includes acute infections (cold, flu, UTI) and chronic conditions
- `attributed_other_cause`: bool
- 19 categories: cardiac, neurological, autoimmune, respiratory, gastrointestinal,
  musculoskeletal, dermatological, reproductive, hematological, ophthalmological,
  audiological, psychiatric, allergic, injection_site, systemic, urinary, dental,
  metabolic, sensory

## Sample Design

**Population:** 4,365,859 unique texts (7,096,111 total entries), all sent through LLM.
The dictionary (7,993 texts) is excluded from the stratified bands and sampled
separately (100 texts, labeled `llm_on_dict`). Dictionary kept as cross-check only.

**Method:** Stratified random sample, 200 texts per frequency band:

| Band | Pool | Sampled |
|------|------|---------|
| count=1 | 4,164,155 | 200 |
| count 2-5 | 156,978 | 200 |
| count 6-20 | 29,432 | 200 |
| count 21-100 | 6,628 | 200 |
| count 101+ | 673 | 200 |
| **LLM total** | **4,357,866** | **1,000** |
| Dict comparison | 7,993 | 100 |

## Results (v5, seed=42 — from committed CSV)

| Metric | Value |
|--------|-------|
| Symptoms found | 860/1000 |
| COVID infection | 41/1000 |
| Pregnancy | 5/1000 |
| Healthcare event | 26/1000 |
| Conditions mentioned | 102/1000 |
| Attributed other cause | 19/1000 |
| "other" (with raw text) | 37/1000 (3.7%) |
| Truly empty | 32/1000 |
| Errors | 0 |
| Retries (ID mismatch) | 25 |
| Unique canonical terms | 144 |
| Cost per 1000 texts | $0.042 |

## Stability

### Held-out sample (seed=99)

The held-out sample shares 71 of 1,000 texts with the tuning set (57 from
the count 101+ band, whose pool is only 673; 12 from 21-100; 2 from 6-20).
Excluding those, the held-out "other" rate is 49/929 = 5.3%.

| Metric | seed=42 | seed=99 |
|--------|---------|---------|
| Symptoms found | 860/1000 | 870/1000 |
| "other" rows | 37 (3.7%) | 51 (5.1%) |
| "other" excl. overlap | — | 49/929 (5.3%) |
| Truly empty | 32 | 31 |
| Cost per 1000 | $0.042 | $0.042 |
| Unique terms | 144 | 131 |

The 5.3% held-out "other" rate (excluding overlap) vs 3.7% on the tuning
set confirms mild overfitting to prompt examples but not a fundamental gap.

### Repeat run (seed=42 twice)

**94.5% row-level term-set agreement** (945/1000 identical, 55/1000 differ).

The 5.5% noise floor at temperature=0 includes systematic flips
(arm pain vs injection site pain, nasal vs chest congestion). These
pairs should be combined in analysis.

### Projected full run cost

- From seed=42 (tuning): ~$182
- From seed=99 (held-out): ~$185

These estimates reflect the original sampling rates. Actual provider charges may vary.

## Files

- `validation_sample.csv` — 1,100 rows (seed=42, v5 schema)
- `validation_sample_seed99.csv` — 1,100 rows (seed=99, held-out)
- `README.md` — this file

## Repeating the sampling procedure

The sample script writes `validation_sample.csv` in the NLP output directory.
Save each sample separately before running another seed.

```bash
python pipeline/step2_sample.py                    # seed=42 (tuning set)
python pipeline/step2_sample.py --seed 99           # held-out
python pipeline/step2_sample.py --seed 42 --repeat  # stability test
```
