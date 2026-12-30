# Validation Results

## 1. Row Counts vs Published Statistics (FOIA `22-0128` Extract Ending `2022-08-01`)

> **Observation cutoff:** Both local structured check-in tables (`health_checkins.parquet` and `health_checkins_u3.parquet`) end on **`2022-08-01`**, prior to CDC's end-of-program cutoff (`2023-06-30`, `151,847,152` combined check-ins across `9,609,282` participants).

| Dataset | Frozen FOIA Extract (`<= 2022-08-01`) | Later Complete-Program Reference (`<= 2023-06-30`) | Net Difference |
|---|---:|---:|---:|
| Registrants | `10,094,310` | `10,147,001` | `52,691` |
| Vaccinations | `20,140,862` | `21,066,361` | `925,499` |
| Standard Check-ins | `144,856,043` | `151,581,805` | `6,725,762` |
| Under-3 Check-ins | `116,294` | `265,347` | `149,053` |
| Combined Check-ins | `144,972,337` | `151,847,152` | `6,874,815` |
| Distinct Check-in Participants | `9,565,929` | `9,609,282` | `43,353` |

`store_rejects` captured `0` rejected rows during DuckDB conversion of the frozen `22-0128` structured core.

## 2. Join Integrity (Direct Per-Row Measurement)

**Free-text (`scored_redacted/`, `7,096,111` rows) <-> Standard Check-ins (`health_checkins.parquet`, `<= 2022-08-01`)** on `(REGISTRANT_CODE, SURVEY_STATIC_ID, DATE(STARTED_ON))`, counting every scored row once:
- Total scored free-text rows: **`7,096,111`**
- Matched **`0`** standard check-ins: **`405,091`** (`5.71%`)
- Matched **`1`** standard check-in: **`6,690,791`** (`94.29%`)
- Matched **`>= 2`** standard check-ins: **`229`** (`0.003%`)
- Total distinct scored rows matching `>= 1` standard check-in: **`6,691,020`** (`6,691,020 + 405,091 = 7,096,111` exact; `6,691,321` total joined rows due to `+301` check-in-side fan-out rows)
- Separate exact 1:1 matches against `health_checkins_u3.parquet` (`116,294` rows): **`5,730`** (`0` multi-matches)

**Key finding**: SURVEY_STATIC_ID covers multi-day ranges (e.g.
`vsafe-1-6-daily-dose1` spans days 1-6). Joining on just
(REGISTRANT_CODE, SURVEY_STATIC_ID) causes 1:N multiplication.
Must include STARTED_ON (with date normalization) as a third key.

Date formats differ: free-text uses `2021-10-04 00:00:00`,
check-ins use `10/04/2021`. Normalize with:
```sql
CAST(ft.STARTED_ON AS DATE) = CAST(strptime(ci.STARTED_ON, '%m/%d/%Y') AS DATE)
```

**Check-in <-> Vaccination join**: 100% of check-in registrants
have vaccination records.

## 3. Structured Severity Indicators

### FEELING_TODAY (144.9M check-ins)
- Good: 129,260,658 (89.2%)
- Fair: 13,125,377 (9.1%)
- Poor: 2,470,008 (1.7%)

### HEALTHCARE_VISITS (871,608 check-ins, 0.6%)
- Outpatient/urgent care: 476,200
- Emergency room: 179,393
- Hospitalization: 83,690
- Telehealth: 314,193 (including 234,093 standalone)
(Values are colon-separated when multiple apply)

### HEALTH_IMPACT (top non-null values from SELECT DISTINCT)
- Be unable to do your normal daily activities: 3,251,921
- Be unable to work:Be unable to do your normal daily activities: 934,307
- Be unable to work: 784,565
- Get care from a doctor or other healthcare professional: 519,373
- Be unable to work or attend school:Be unable to do your normal daily activities: 328,150

### Symptom Checkboxes = "Severe"
- Fatigue: 1,051,525
- Muscle/body aches: 682,579
- Headache: 677,446
- Pain: 457,867
- Joint pains: 404,117
- Chills: 400,406
- Nausea: 137,101
- Swelling: 84,123
- Diarrhea: 73,419
- Redness: 58,446

## 4. Data Quality & Source Reconciliation (`7,554,929 → 7,096,111`)

- **Staged uniqueness (`scored_redacted/`):** All **`7,096,111`** rows in `vsafe_free_text_scored_redacted/` are **100% unique (`0` duplicates)** on the 4-tuple `(REGISTRANT_CODE, SURVEY_STATIC_ID, STARTED_ON, text)` (an earlier draft note citing `261` duplicates / `7,096,133` unique rows was stale pre-deduplication text).
- **Exact 13-workbook source reconciliation (`pipeline/reconcile_freetext_24_01322.py`):** Streaming all 13 updated ICAN `24-01322-FOIA` workbooks (`--prepare-xlsx-dir` / `--download-xlsx`; `1st–11th Interim` + `12th Final` = `7,538,511` rows; `12th Under-3 Final` = `16,418` rows; combined **`7,554,929`** raw rows) achieves **exact row-count and bidirectional key agreement** with the staged `7,096,111` rows (`0` staged-only or reconstructed-only keys; `7,229,650` retained before NA/error handling vs `7,096,111` after):
  - **Combined text rule (`pipeline/build_scored.py`):** Concatenate `SYSTEMIC_REACTION_OTHER`, `SYMPTOMS_DESCRIPTION`, and `HEALTHCARE_VISITS_OTHER` with single spaces and trim, after treating standard `pandas.read_excel(keep_default_na=True)` default NA tokens (`None`, `N/A`, `NA`, `NULL`, `NaN`, `null`, `#N/A`, etc.) and Excel formula error markers (`#NAME?`, plus `1` `#VALUE!` cell in `01st_interim`) as empty:
    - `17,557` genuinely blank rows + `133,511` pandas-NA / Excel-error-only rows = **`151,068`** empty after NA/error handling
    - **`307,467`** short strings (`LENGTH <= 3`, predominantly `"No"`)
    - **`7,096,394`** rows with `LENGTH > 3`
  - **Intra-shard deduplication key:** `(source_workbook, REGISTRANT_CODE, SURVEY_STATIC_ID, STARTED_ON)`, retaining the row with longest combined text (current `build_scored.py` and the comparator break ties lexically, while the released corpus used length alone), removing **`283`** intra-shard duplicates → **`7,096,111`** retained rows (`delta = 0`).
  - **Paired text comparison (`7,096,111` matched keys):** **`7,096,016`** match character-for-character and all **`95` text differences** fall into four categories: **`44`** documented targeted PII redactions (`REDACTIONS.md`), **`47`** Excel serial vs formatted date/time equivalents, **`3`** leading/trailing whitespace differences, and **`1`** equal-length tie (`3` keys had distinct max-length texts).
- **Date format mismatch** between datasets — handled in join queries via explicit `%m/%d/%Y` parsing (`COALESCE(TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE, TRY_CAST(STARTED_ON AS DATE))`).

## 5. Cross-Validation

- Free-text entries mentioning "hospital": 26,151 (check-in rows, not people)
- Structured hospitalization check-ins: 83,690 (check-in rows, not people)
- NOTE: These are check-in counts, not person counts. One hospitalization
  event can appear in multiple daily/weekly check-ins. The substring
  "hospital" also matches non-relevant text ("I work at a hospital").
- Per-person: of 71,911 registrants with structured hospitalization,
  12,806 (17.8%) also mention "hospital" in free text.
  23,624 people mention "hospital" in free text total.
  Low overlap expected: most people don't write about what
  they already checked on the form.

## 6. Example joins (synthetic)

A narrative mentioning an emergency visit can be paired with the structured
Emergency room response for the same registrant, survey and start time.

## 7. Verification results

### Duplicate rows in the redacted corpus
- Total rows: **`7,096,111`**
- Unique on 4-key `(REGISTRANT_CODE, SURVEY_STATIC_ID, STARTED_ON, text)`: **`7,096,111`** (**`0` duplicates**)
- The `283` intra-shard duplicates on `(source_workbook, REGISTRANT_CODE, SURVEY_STATIC_ID, STARTED_ON)` in the raw 13 workbooks (`7,554,929` source rows) were already removed during `build_scored.py` (`7,096,394 − 283 = 7,096,111`, verified to exact `0`-row delta in `pipeline/reconcile_freetext_24_01322.py`).

### Join Fan-Out
- Every scored free-text row (`7,096,111` total) counted once against standard `health_checkins.parquet` (`<= 2022-08-01`):
  - `6,690,791` matched `1` check-in + `229` matched `>= 2` check-ins = **`6,691,020`** distinct matched scored rows (`6,691,321` joined rows; `+301` check-in-side fan-out).
  - **`405,091`** matched `0` standard check-ins (`6,691,020 + 405,091 = 7,096,111` exact; separately, `5,730` scored rows match `health_checkins_u3.parquet` 1:1, and post-`2022-08-01` / dose-4+ free-text entries fall after the structured extract cutoff).

### People Who Sought Care
In the main structured check-ins, 797,396 registrants selected `Get care` in `HEALTH_IMPACT` on 1,060,209 rows. Of those registrants, 679,277 specified a visit type in `HEALTHCARE_VISITS` and 118,119 never specified one. Comparing either count with ICAN's 782,913 requires matching the care definition, files and observation cutoff.

### Per-Person Care Rollup
| Metric | Check-in rows | Distinct registrants | Overcounting |
|--------|--------------|---------------------|-------------|
| Hospitalization | 83,690 | 71,911 | 16.4% |
| Emergency room | 179,393 | 155,362 | 15.5% |
| Get care (HEALTH_IMPACT) | 1,060,209 | 797,396 | 33.0% |
| Any specified visit (HEALTHCARE_VISITS) | 871,608 | 679,277 | 28.3% |
