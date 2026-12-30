# Reproducing the analyses

For an offline check of Reports 01–05, use the [README](README.md).
The downloadable dataset contains the inputs for the verifier. Rebuilding
individual tables from source requires additional files as described below.
Run commands from the analysis repository with the Python environment active.

## Paths

`VSAFE_STATE_DIR` defaults to `~/.local/state/vsafe`. The dataset directory
defaults to `$VSAFE_STATE_DIR/release_staging/vsafe-vaers-mzcr`.
Use a separate working directory for upstream processing. Keep raw narratives,
redaction maps, model responses and row-level linkage files outside Git.

```bash
export VSAFE_DATA_DIR="$HOME/vsafe-work"
```

Set this variable for every processing step. Without it, analysis scripts
read from the state directory's `data` folder. VAERS ingestion writes to
`work/vaers/processed` under the state directory by default and protects
directories backing staged data.

## Domestic VAERS

Supply the seven annual ZIPs for 2020–2026 in `$VSAFE_DATA_DIR/vaers/raw`.
The [source inventory](https://github.com/afterdose/reports/blob/main/tables/vaers_order_and_lot_sensitivity.json)
records sizes, members and hashes for the December 4, 2026 snapshot.

```bash
python -m ingest.vaers_raw.ingest --vax-types COVID19,COVID19-2 \
  --inventory-out "$VSAFE_DATA_DIR/vaers/inventory.json"
python batch/lot_analysis.py --processed-dir "$VSAFE_DATA_DIR/vaers/processed"
```

The two steps produce COVID-19 submissions, vaccine rows, symptoms, lot
statistics and deployment profiles. For the historical comparison in
`pipeline/reconcile_vaers_refresh.py`, supply a prior COVID19-only bundle
with `--baseline-staging-dir`, the prior processed root with
`--baseline-data-dir`, and the expanded root with `--data-dir`. This also
requires both sets of bridge summaries, the seven ZIPs and
`vaers_source_manifest.json` in the raw VAERS directory.

## V-safe

Place structured FOIA files in `vsafe/raw/prepopulated` and the updated
free-text workbooks in `vsafe/raw/freetext_updated` under the working root.
Structured extraction requires the unzip utility and about 25 GB of temporary space.

```bash
python pipeline/step1_structured.py
python ingest/vsafe_raw/convert_xlsx.py
python pipeline/build_scored.py
```

The following steps require the original, withheld row-scoped
`vsafe/processed/pii_redactions.json`. See [the redaction policy](pipeline/REDACTIONS.md).
Only the redacted corpus is suitable for subsequent analysis.

```bash
python pipeline/apply_pii_redactions.py
python pipeline/frequency_analysis.py
python pipeline/survivorship_bias.py
```

For the separate national CDC comparison, install `inflate64` only if using
`pipeline/compare_cdc_dqgu_gg5d_national.py --stream-zip` with the Deflate64
archive. Keep these records separate from the public tables. To reconcile
the 13 original free-text workbooks, use
`pipeline/reconcile_freetext_24_01322.py --prepare-xlsx-dir` with their directory.

## Model extraction and adjudication

The released symptom lookup and AESI decisions support offline recounting.
An optional new extraction with `pipeline/step2_nlp.py` sends narrative text to
OpenRouter and its model provider and incurs usage charges. It requires
`OPENROUTER_API_KEY`. The sample and re-extraction tools also make paid calls.
Use `--resume` with the original extraction configuration to resume interrupted work.

`pipeline/finalize_aesi_adjudication.py --aesi-dir` takes a directory of original
candidate and panel JSONL files, including the `opus_review` subdirectory.
These contain narrative text and are withheld. The public decision table records
the results for Luna, DeepSeek and `claude-opus-4-6` (two-pass + QA).

## Additional source files

Place these six inputs in `DIR` for `pipeline/ingest_supplementary.py --tmp-raw DIR`.

- `consolidated_race_ethnicity.zip`
- `vsafe_meddra_20210906.zip`
- `vsafe_meddra_sro_prelim.zip`
- `vsafe_meddra_110124.zip`
- `vsafe_call_center_23_00926.csv`
- `vsafe_gdit_call_center_23_00925.csv`

Both Windows-1252 call-center CSVs are required. The under-3 and MedDRA
imports use DuckDB `store_rejects=true` and fail before replacing output
when a CSV contains rejected fields.

Put `pregnancy_registry.xlsx` and `consolidated_health_checkin_u3.zip` in
`vsafe/raw/prepopulated`. `pipeline/ingest_foia_lot_shipments.py --tmp-dir DIR`
reads `pfizer_22_01962.xlsx` and `moderna_23_00086.xlsx` to build the US
shipment denominators. The structured converter prefers
`consolidated_vaccinations.csv` and `consolidated_registrants.csv`, with
`[1]` suffixes accepted for duplicate downloads.

Run `python pipeline/reconcile_call_center_cp1252.py --staging-dir BUNDLE --output counts.json`
for the current ZIP3 and outcome counts. Add `--previous-tables DIR` to compare
an earlier UTF-8 conversion with the same filenames.

## Bridges and Czech registry

For the US bridge analyses, the working root must also contain the call-center,
MedDRA and shipment data and the processed AESI tables. Run
`pipeline/audit_openvsafe_and_bridges.py` locally before
`pipeline/build_public_bridge_a_summary.py` and
`pipeline/bridge_c_and_diagnosis_clustering.py`. Keep the row-level Bridge A
crosswalk local. The bundle contains only aggregate Bridge A summaries.
For Czech ingestion, `python pipeline/ingest_and_analyze_czech_mzcr.py --csv FILE`
converts the national CSV. Pass `--parquet FILE` instead to analyze an existing
Parquet directly. For Report 04, `pipeline/analyze_czech_report04.py --parquet` accepts the
released `tables/czech_mzcr_population_2024_01.parquet`.

## Report 05

[Report 05](https://github.com/afterdose/reports/blob/main/05-meddra-crosswalk-longitudinal-persistence-and-care-waterfall/REPORT.md) uses the published files directly. The script compares
strict event mentions with active MedDRA terms, follows Dose-2 responses at
3, 6 and 12 months and partitions medical-care reporters by highest visit type.

Run from the analysis checkout. Set `DATA` to the downloaded dataset root and
choose an output directory outside that root.

```bash
DATA="$HOME/.local/state/vsafe/release_staging/vsafe-vaers-mzcr"
python pipeline/analyze_report05_complements.py --staging-dir "$DATA" --output-dir ./report05-output
python validate/verify_reports.py --staging-dir "$DATA"
```

The producer also accepts `--data-dir "$DATA/tables"`. It writes
`report05_complements_summary.json` with aggregate counts only. The keys
in `longitudinal.primary.paths` give the three answers in chronological order.
`Blank` indicates an eligible survey with an empty field. `Missing` indicates
no eligible survey at that wave. Both states remain separate from `No`.

With the reports checkout alongside analysis, Section 5 independently recounts
the published JSON and checks the Markdown tables. To compare a new aggregate
file with the published one, run

```bash
cmp report05-output/report05_complements_summary.json ../reports/tables/report05_complements_summary.json
```

## Packaging processed data

The packager expects the full processed layout defined in
[build_table_specs](release/package_local_release.py). It links the source
Parquets, so retain the source files. It checks all 43 hashes before replacing
an existing recognized bundle. A mismatch leaves the destination unchanged.
Restore the approved inputs before retrying.

```bash
python release/package_local_release.py --data-dir "$VSAFE_DATA_DIR"
python release/publish_hf_dataset.py --dry-run
```

The dry run verifies the inventory and hashes locally. Omitting `--dry-run`
requires `HF_TOKEN` and writes the approved files to the existing Hugging Face dataset.
