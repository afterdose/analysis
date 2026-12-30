# afterdose/analysis

Reproducible pharmacovigilance analysis pipelines, offline verification suite, and
release-packaging toolchain for CDC v-safe FOIA releases, VAERS COVID-19 reports,
U.S. federal CDC FOIA lot shipments, and the Czech Ministry of Health / ÚZIS
national population registry (`NR-26-30`).

[Analysis code](https://github.com/afterdose/analysis) · [Reports](https://github.com/afterdose/reports) · [Dataset](https://huggingface.co/datasets/afterdose/vsafe-vaers-mzcr)

## Verify Reports 01–05 offline

Download the dataset with its `tables/` hierarchy intact. The verifier looks
in `~/.local/state/vsafe/release_staging/vsafe-vaers-mzcr` by default.
Run these commands from the analysis repository using Python 3.12 or 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
python validate/verify_reports.py --staging-dir ~/.local/state/vsafe/release_staging/vsafe-vaers-mzcr
```

If the dataset is elsewhere, pass its root to `--staging-dir`. The four
[starter queries](release/starter_queries.sql) return 20, 20, 8 and 9 rows.
Place `reports` alongside `analysis` to verify the aggregate JSON files and replay
the Bridge A dispersion tests. The full run also checks the tables printed in
[Report 05](https://github.com/afterdose/reports/blob/main/05-meddra-crosswalk-longitudinal-persistence-and-care-waterfall/REPORT.md).
No API keys or model calls are needed.

[Report 05 reproduction instructions](PIPELINE.md#report-05) cover the MedDRA
crosswalk, three-wave follow-up and the person-level medical-care breakdown.

The bundle includes 30 Parquet tables and 13 redacted narrative shards.
See the [hashes](release/approved_hashes.json), [redaction policy](pipeline/REDACTIONS.md)
and [pipeline guide](PIPELINE.md) for coverage, upstream inputs and optional
paid extraction. Row-level v-safe to VAERS linkages and original model responses
are withheld.

## Upstream Data Sources & Licensing

| Source | Description | Upstream License / Legal Status |
|---|---|---|
| **CDC v-safe FOIA** (`22-0128` ending `2022-08-01`; `23-00925`, `23-00926`, MedDRA `2021-09` / `2023-04` / `2024-11`) | `10.09M` registrants, `144.97M` check-ins ending `2022-08-01` (`144.86M` standard + `116K` u3), `3.21M` lossless `cp1252` call-center records (`1,606,548` + `1,605,019`), `30.99M` MedDRA rows, and `7,096,111` scored free-text entries (`44` rows PII-redacted per [REDACTIONS.md](pipeline/REDACTIONS.md)) | Agency-created structured fields & metadata: U.S. Public Domain (`17 U.S.C. § 105`). Participant-submitted free-text narratives: third-party factual adverse-event reports released via federal FOIA, redistributed strictly for scientific verification / pharmacovigilance. |
| **CDC / FDA VAERS (`COVID19` + `COVID19-2`, `2020–2026`, published `2026-12-04`)** | `1,061,454` submission rows across `1,038,298` unique `VAERS_ID`s (reports processed as of `2026-11-27`; includes bivalent `COVID19-2`; `27,320` co-administered non-COVID vaccine rows excluded from VAX/lots; full 7-ZIP SHA-256 source manifest pinned via `pipeline/reconcile_vaers_refresh.py` and `reports/tables/vaers_order_and_lot_sensitivity.json`) | Agency-created structured fields & metadata: U.S. Public Domain (`17 U.S.C. § 105`). Reporter-submitted `SYMPTOM_TEXT` narratives: third-party factual adverse-event reports released via public CDC/FDA VAERS portals. |
| **CDC FOIA Lot Shipments** (`22-01962`, `23-00086`) | `715.5M` federal COVID-19 vaccine doses shipped across `474` canonical Pfizer and Moderna lots (including dated ZIP3 Moderna shipments) | U.S. Federal Government Work — Public Domain (`17 U.S.C. § 105`). |
| **Czech MZCR / ÚZIS `NR-26-30`** (`2024-01`, NZIP `2135-covid-19-prehled-populace`) | `12,597,668` registry rows (`12,125,969` 1-row-per-person cohort via `Infekce IS NULL OR Infekce = 1`) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Šanca O., Jarkovský J., Klimeš D. et al., ÚZIS ČR / Ministerstvo zdravotnictví ČR, [NZIP](https://www.nzip.cz/data/2135-covid-19-prehled-populace). Afterdose renamed columns in English and converted the CSV to Parquet. |

## License

MIT License — Copyright (c) 2026 Afterdose (see [LICENSE](LICENSE)). Upstream source datasets retain their original licenses listed above.
