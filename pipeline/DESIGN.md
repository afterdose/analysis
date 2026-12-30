# Hybrid Extraction Pipeline — Design

## Principle

Structured data first. Don't guess what we know.

## Data Sources

| Source | Format | Size | Key fields |
|--------|--------|------|------------|
| Health check-ins | CSV (zipped) | 25GB | REGISTRANT_CODE, SURVEY_STATIC_ID, symptom checkboxes, HEALTHCARE_VISITS, HEALTH_IMPACT, FEELING_TODAY, TEMPERATURE |
| Free-text entries | Parquet (scored) | 308,499,877 bytes (308.5 MB, SNAPPY) | REGISTRANT_CODE, SURVEY_STATIC_ID, text |
| Vaccinations | CSV | 868MB | REGISTRANT_CODE, MANUFACTURER, DOSE_NUMBER, VACCINATION_DATE |
| Registrants | CSV | 504MB | REGISTRANT_CODE, ZIP_CODE, SEX, REGISTERED_DATE |
| VAERS lot data | Parquet | processed | VAX_LOT, manufacturer, event counts |

## Join Key

Free-text entries join to health check-ins on:
  (REGISTRANT_CODE, SURVEY_STATIC_ID, STARTED_ON)

This links each free-text report to the same person's structured
check-in for the same survey occasion.

## Pipeline Steps

### Step 1: Structured Data Extraction (Cost: $0)

Convert the 25GB health check-in CSV to parquet with DuckDB.

Per check-in, ground truth fields:
- Symptom checkboxes: HEADACHE, FATIGUE, CHILLS, FEVER, NAUSEA,
  DIARRHEA, VOMITING, JOINT_PAINS, MUSCLE_OR_BODY_ACHES,
  ABDOMINAL_PAIN, RASH_OUTSIDE_INJECTION_SITE, SWELLING,
  REDNESS, ITCHING, PAIN
  (each recorded as None / Mild / Moderate / Severe).
  The survivorship indicator `had_severe_symptom` covers the first 11
  systemic and rash checkboxes through RASH_OUTSIDE_INJECTION_SITE.
  It excludes SWELLING, REDNESS, ITCHING and PAIN at the injection site.
- HEALTHCARE_VISITS — whether they sought care
- HEALTH_IMPACT — affected daily activities
- FEELING_TODAY — Good / Fair / Poor
- SYSTEMIC_REACTION — colon-separated list
- SITE_REACTION — colon-separated list
- TEMPERATURE_FAHRENHEIT
- TESTED_POSITIVE, TESTED_POSITIVE_DATE
- DAYS_SINCE — days since vaccination

### Step 2: Free-text symptom extraction

DeepSeek V4.1 Flash via OpenRouter processed 4,365,859 distinct normalized
texts. The vocabulary has 173 prompt terms and one additional synonym. The lookup includes symptoms, pregnancy, breastfeeding, healthcare
events, conditions and attribution. A dictionary provides a separate
comparison sample. See [validation samples](../data/validation/README.md).

### Step 3: Severity Aggregation (Cost: $0)

`survivorship_bias.py` keeps the maximum of each structured measure separately
for each person in the analysis window.

| Measure | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| `max_care_level` | No recognized care | Urgent, clinic, doctor, telehealth or outpatient | Emergency | Hospitalization |
| `max_health_impact` | No qualifying impact | Care or other qualifying impact | Unable to work or perform activities | — |
| `worst_feeling` | Neither poor nor fair | Fair | Poor | — |

`had_severe_symptom` is a separate binary indicator for severe checkbox responses.

`build_scored.py` assigns each narrative an independent keyword score.
Case-insensitive word-boundary matches take the highest applicable score.
Unmatched or blank text scores 0. The critical list also includes `stroke`
unless the text contains `heat stroke` or `sun stroke`.

The **Critical (3)** keywords are `died`, `death`, `dead`, `dying`, `suicidal`, `suicide`,
`emergency room`, `er visit`, `icu`, `intensive care`, `hospitalized`, `hospitalization`,
`hospital`, `ambulance`, `911`, `heart attack`, `cardiac arrest`, `seizure`, `anaphylaxis`,
`paralyzed`, `paralysis`, `blood clot`, `pulmonary embolism`.

The **Severe (2)** keywords are `pericarditis`, `myocarditis`, `chest pain`, `heart palpitations`, `bell's palsy`, `facial paralysis`, `blood pressure`, `can't walk`, `cannot walk`, `unable to walk`, `can't move`, `cannot move`, `unable to move`, `miscarriage`,
`pregnancy loss`, `stillborn`, `vision loss`, `hearing loss`, `tinnitus`, `autoimmune`,
`guillain`, `tremor`, `convulsion`.

The **Moderate (1)** keywords are `doctor`, `urgent care`, `clinic visit`, `medical care`,
`severe pain`, `extreme`, `unbearable`, `debilitating`, `missed work`, `can't function`, `bed ridden`, `bedridden`, `numbness`, `tingling`, `brain fog`, `confusion`, `shortness of breath`,
`difficulty breathing`, `swollen`, `rash`, `hives`.

Keyword scores are a sensitivity measure. They can count negated symptoms,
prior history and events affecting someone else. Only people who contributed
text can receive these scores, so structured comparisons use the separate
measures above. Count distinct registrants for person-level comparisons.

### Step 4: Joining the results

Use the survey key above to relate check-ins to narratives. Join normalized
text to the symptom lookup. For AESI recounts, join its full SHA-256 digest
to the decision table, then count distinct registrants by effective term.
The [verification script](../validate/verify_reports.py) implements the
person-level hierarchy and sensitivity calculations.

See [validation results](VALIDATION.md) for duplicate counts and join coverage.

## Related Literature

The lot-concentration pattern should be evaluated alongside
contradictory findings:

- **Schmeling et al. 2023**: Reported batch-dependent safety
  profiles for BNT162b2 in Denmark (52 batches). Found significant
  variation in adverse event rates between batches.

- **Hviid & Svalgaard 2024**: Danish nationwide cohort matching
  vaccinated individuals 1:1 between batch groups on age, sex, and
  priority group (~10M doses, 52 Pfizer batches). Found no clinically
  significant safety differences between batches after matching.

Both studies used the same Danish batch data. The conflicting results
likely stem from confounding: early batches went to older/high-risk
populations, and the Hviid study controlled for this while Schmeling
did not. Reporter age and deployment timing can also confound VAERS lot comparisons.
