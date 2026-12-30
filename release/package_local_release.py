"""Build the Afterdose dataset locally with schemas, checksums and documentation."""

import argparse
import ctypes
import errno
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time

import duckdb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import DATA_ROOT, DATASET_NAME, STATE_ROOT, STAGING_DIR

DATASET_ID = f"afterdose/{DATASET_NAME}"
RELEASE_DATA_DIR = os.path.join(STATE_ROOT, DATASET_NAME, "processed")
WORK_DATA_DIR = os.path.join(STATE_ROOT, "work")
APPROVED_HASHES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "approved_hashes.json")
REDACTIONS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline", "REDACTIONS.md")


def resolve_data_root(data_dir: str | None = None) -> str:
    """Prefer explicit inputs, then release inputs, the working copy and the data root."""
    explicit = data_dir or os.environ.get("VSAFE_DATA_DIR")
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    for root in (RELEASE_DATA_DIR, WORK_DATA_DIR):
        if os.path.isdir(root):
            return root
    return DATA_ROOT


def build_table_specs(data_root: str) -> tuple[list[tuple[str, str, str]], str]:
    """Return (tables_list, scored_redacted_dir) rooted cleanly under `data_root`."""
    vsafe_proc = os.path.join(data_root, "vsafe", "processed")
    vaers_proc = os.path.join(data_root, "vaers", "processed")
    tables = [
        ("vsafe_registrants", os.path.join(vsafe_proc, "structured", "registrants.parquet"), "v-safe registrant demographics & ZIP3 (ICAN FOIA 22-0128)"),
        ("vsafe_race_ethnicity", os.path.join(vsafe_proc, "structured", "race_ethnicity.parquet"), "v-safe multi-label race & ethnicity"),
        ("vsafe_vaccinations", os.path.join(vsafe_proc, "structured", "vaccinations.parquet"), "v-safe dose records (manufacturer, dose number, date)"),
        ("vsafe_health_checkins", os.path.join(vsafe_proc, "structured", "checkins", "health_checkins.parquet"), "v-safe structured health check-ins (ages 3+, FOIA 22-0128 extract ending 2022-08-01)"),
        ("vsafe_health_checkins_u3", os.path.join(vsafe_proc, "structured", "checkins", "health_checkins_u3.parquet"), "v-safe pediatric under-3 health check-ins (FOIA 22-0128 extract ending 2022-08-01; 116,294 rows)"),
        ("vsafe_pregnancy_registry", os.path.join(vsafe_proc, "structured", "pregnancy_registry.parquet"), "v-safe pregnancy registry survey (79,265 responses)"),
        ("vsafe_call_center_reports", os.path.join(vsafe_proc, "call_center", "call_center_reports.parquet"), "v-safe call center reports (FOIA 23_00926, lossless cp1252, includes exact integer AGE_AT_VX)"),
        ("vsafe_call_center_gdit", os.path.join(vsafe_proc, "call_center", "call_center_gdit.parquet"), "v-safe GDIT call center outcomes (FOIA 23_00925, lossless cp1252, shifted rows normalized via *_CLEAN)"),
        ("vsafe_meddra_202109", os.path.join(vsafe_proc, "meddra", "meddra_202109.parquet"), "CDC MedDRA coding release 2021-09 (SD/SRO/HCVO, includes ACTIVE flag)"),
        ("vsafe_meddra_202304", os.path.join(vsafe_proc, "meddra", "meddra_202304.parquet"), "CDC MedDRA coding release 2023-04 (SD/SRO/HCVO, includes ACTIVE flag)"),
        ("vsafe_meddra_202411", os.path.join(vsafe_proc, "meddra", "meddra_202411.parquet"), "CDC MedDRA coding release 2024-11 (SD/SRO/HCVO, includes ACTIVE flag)"),
        ("vsafe_nlp_symptom_lookup", os.path.join(vsafe_proc, "nlp_extracted", "symptom_lookup.parquet"), "4.37M unique free-text entries mapped to 174-term vocabulary (untruncated)"),
        ("vsafe_aesi_person_summary", os.path.join(vsafe_proc, "aesi", "summary_person_level.parquet"), "Three-model (including claude-opus-4-6, two-pass + QA) serious AESI person-level summary (19 terms + any_vte + fallback/disagreement sensitivity + auto-rule-only model-reviewer sensitivity)"),
        ("vsafe_aesi_registrants_by_term", os.path.join(vsafe_proc, "aesi", "confirmed_registrants_by_term.parquet"), "Person-level (REGISTRANT_CODE x term) confirmed/uncertain AESI table"),
        ("vsafe_aesi_adjudication_decisions", os.path.join(vsafe_proc, "aesi", "adjudication_decisions.parquet"), "Compact hash-keyed (full 64-char SHA256(LOWER(TRIM(text))) x term) 3-model adjudication & audit decisions for independent recount (zero raw prose)"),
        ("vsafe_survivorship_cohorts", os.path.join(vsafe_proc, "survivorship", "survivorship_cohorts.parquet"), "mRNA Dose-1 continued vs dropout survivorship cohorts"),
        ("vaers_covid_data", os.path.join(vaers_proc, "covid_data.parquet"), "VAERS domestic COVID-19 submission headers (2020-2026; ORDER preserved)"),
        ("vaers_covid_vax", os.path.join(vaers_proc, "covid_vax.parquet"), "VAERS domestic COVID-19 vaccine rows (co-administered non-COVID vaccines excluded; canonical VAX_LOT with Novavax & PFIZER-BIONTECH rescued)"),
        ("vaers_covid_symptoms", os.path.join(vaers_proc, "covid_symptoms.parquet"), "VAERS domestic COVID-19 MedDRA symptom terms (2020-2026; ORDER preserved)"),
        ("vaers_lot_analysis_clean", os.path.join(vaers_proc, "covid_lot_analysis.parquet"), "Deduplicated patient-lot VAERS stats with unified 1-row-per-VAERS_ID any-submission union serious_count"),
        ("vaers_lot_deployment_map", os.path.join(vaers_proc, "lot_deployment_map.parquet"), "Lot temporal/geographic deployment profiles (5th-95th pct window; unified VAERS follow-up policy)"),
        ("us_foia_lot_shipments", os.path.join(vaers_proc, "us_foia_lot_shipments.parquet"), "US federal CDC FOIA doses shipped per canonical lot (Pfizer 22-01962 + Moderna 23-00086)"),
        ("us_foia_zip3_lot_shipments", os.path.join(vaers_proc, "us_foia_zip3_lot_shipments.parquet"), "US federal CDC FOIA doses shipped by ZIP3 x canonical lot"),
        ("us_foia_dated_zip3_lot_shipments", os.path.join(vaers_proc, "us_foia_dated_zip3_lot_shipments.parquet"), "Moderna dated CDC FOIA shipments by ZIP3 x ship_week x canonical lot"),
        ("bridge_a_linkage_tiers_summary", os.path.join(vsafe_proc, "openvsafe_audit_and_bridges", "bridge_a_linkage_tiers_summary.parquet"), "De-identified Bridge A v-safe <-> VAERS linkage counts by age-match tier and manufacturer (zero individual IDs)"),
        ("bridge_a_followup_quartile_summary", os.path.join(vsafe_proc, "openvsafe_audit_and_bridges", "bridge_a_followup_quartile_summary.parquet"), "De-identified Bridge A 3-12m vax-date-anchored longitudinal check-in rates by age-match tier and LOO VAERS lot seriousness quartile"),
        ("bridge_a_partial_correlations_summary", os.path.join(vsafe_proc, "openvsafe_audit_and_bridges", "bridge_a_partial_correlations_summary.parquet"), "De-identified Bridge A confounder-adjusted partial correlations across age-match tiers (anchored 80-400d window, LOO union serious rate)"),
        ("bridge_b_state_week_cells", os.path.join(vsafe_proc, "openvsafe_audit_and_bridges", "bridge_b_state_week_cells.parquet"), "Leave-One-State-Out unified-VAERS-policy lot exposure vs v-safe Day 0-7 check-in rates"),
        ("bridge_c_us_lots_with_denominators", os.path.join(vsafe_proc, "bridge_c_and_clustering", "us_lots_with_foia_denominators.parquet"), "US canonical lots joined with CDC FOIA doses_shipped & unified-policy per-100k rates"),
        ("czech_mzcr_population_2024_01", os.path.join(data_root, "czech_mzcr", "czech_mzcr_2024_01.parquet"), "Official Czech Ministry of Health / UZIS NR-26-30 (2024-01) registry (12,597,668 rows; filter infection_seq IS NULL OR infection_seq = 1 for 12,125,969 person-level cohort; covid_death_week is ISIN Umrti marker, death_week is LPZ DatumUmrtiLPZ)"),
    ]
    return tables, os.path.join(vsafe_proc, "scored_redacted")


# Default table inventory
TABLES, _DEFAULT_SCORED_DIR = build_table_specs(resolve_data_root())

# Exact 13 expected narrative shards for vsafe_free_text_scored_redacted/
EXPECTED_SCORED_REDACTED_SHARDS = (
    "10th_interim.parquet",
    "11th_interim.parquet",
    "12th_final.parquet",
    "12th_final_under3.parquet",
    "1st_interim.parquet",
    "2nd_interim.parquet",
    "3rd_interim_revised.parquet",
    "4th_interim.parquet",
    "5th_interim.parquet",
    "6th_interim.parquet",
    "7th_interim.parquet",
    "8th_interim.parquet",
    "9th_interim.parquet",
)


def validate_expected_shards(scored_dir: str) -> list[str]:
    """Require the exact 13 expected narrative shard filenames (fail loudly on any missing or extra shard)."""
    if not os.path.isdir(scored_dir):
        raise FileNotFoundError(f"REFUSING PARTIAL STAGING: missing required sharded directory {scored_dir}")
    actual = sorted(f for f in os.listdir(scored_dir) if f.endswith(".parquet"))
    expected = sorted(EXPECTED_SCORED_REDACTED_SHARDS)
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing:
        raise FileNotFoundError(
            f"REFUSING PARTIAL STAGING: missing {len(missing)} required shard(s) in {scored_dir}: {missing}"
        )
    if extra:
        raise ValueError(
            f"REFUSING STAGING: unexpected extra shard(s) in {scored_dir}: {extra}"
        )
    return actual


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_against_approved_hashes(manifest: dict, approved_hashes_path: str) -> None:
    """Verify every table and shard in `manifest` matches the approved lockfile (rows, bytes, SHA-256)."""
    if not os.path.isfile(approved_hashes_path):
        raise FileNotFoundError(f"Approved hash lockfile missing: {approved_hashes_path}")
    with open(approved_hashes_path, "r", encoding="utf-8") as f:
        approved = json.load(f)

    expected = {}
    expected.update(approved.get("tables", {}))
    expected.update(approved.get("shards", {}))

    actual = {}
    for t in manifest.get("tables", []):
        actual[t["filename"]] = {"rows": int(t["rows"]), "size_bytes": int(t["size_bytes"]), "sha256": t["sha256"]}
    for st in manifest.get("sharded_tables", []):
        for sh in st.get("shards", []):
            actual[sh["filename"]] = {"rows": int(sh["rows"]), "size_bytes": int(sh["size_bytes"]), "sha256": sh["sha256"]}

    mismatches = []
    for rel_path, exp in sorted(expected.items()):
        got = actual.get(rel_path)
        if got is None:
            mismatches.append(f"MISSING {rel_path}")
        elif got["sha256"] != exp["sha256"] or got["size_bytes"] != int(exp["size_bytes"]) or got["rows"] != int(exp["rows"]):
            mismatches.append(
                f"MISMATCH {rel_path}: got rows={got['rows']} sha256={got['sha256'][:12]}... "
                f"!= approved rows={exp['rows']} sha256={exp['sha256'][:12]}..."
            )
    extra = sorted(set(actual) - set(expected))
    if extra:
        mismatches.append(f"UNEXPECTED files: {extra}")
    if mismatches:
        raise RuntimeError(
            f"REFUSING CANDIDATE: {len(mismatches)} file(s) failed approved-hash check against {approved_hashes_path}:\n  "
            + "\n  ".join(mismatches)
        )


def _populate_staging_dir(
    work_dir: str,
    resolved_bundle_name: str,
    resolved_tables: list[tuple[str, str, str]],
    resolved_scored_dir: str,
    generated_at: str | None = None,
) -> tuple[dict, int, int]:
    """Populate a fresh candidate directory with table symlinks, manifest.json, DATA_DICTIONARY.md, and DATASET_CARD.md."""
    tables_out_dir = os.path.join(work_dir, "tables")
    os.makedirs(tables_out_dir, exist_ok=True)
    con = duckdb.connect()

    manifest = {
        "bundle_name": resolved_bundle_name,
        "dataset_id": DATASET_ID,
        "generated_at": generated_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tables": [],
    }

    dd_lines = [
        "# Afterdose Clean Pharmacovigilance Warehouse — Data Dictionary",
        "",
        f"Generated: `{manifest['generated_at']}` | [afterdose/vsafe-vaers-mzcr](https://huggingface.co/datasets/afterdose/vsafe-vaers-mzcr)",
        "",
        "| Table | Rows | Size (MB) | Columns | Description |",
        "|---|---:|---:|---:|---|",
    ]
    detail_lines = ["", "## Table Schemas", ""]

    # Inspect actual VAERS metrics dynamically from staged Parquets so docs NEVER misstate staged counts
    table_path_map = {name: src_path for name, src_path, _ in resolved_tables}
    vaers_meta = {
        "data_rows": 0,
        "unique_ids": 0,
        "vax_rows": 0,
        "vax_types": [],
        "lot_count": 0,
        "lot_pairs": 0,
        "lot_serious": 0,
    }
    vd_p = table_path_map.get("vaers_covid_data")
    vv_p = table_path_map.get("vaers_covid_vax")
    vl_p = table_path_map.get("vaers_lot_analysis_clean")
    if vd_p and os.path.exists(vd_p):
        vd_cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{vd_p}') LIMIT 1").fetchall()}
        if "VAERS_ID" in vd_cols:
            r_vd = con.execute(f"SELECT COUNT(*), COUNT(DISTINCT VAERS_ID) FROM read_parquet('{vd_p}')").fetchone()
            vaers_meta["data_rows"], vaers_meta["unique_ids"] = int(r_vd[0]), int(r_vd[1])
        else:
            vaers_meta["data_rows"] = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{vd_p}')").fetchone()[0])
    if vv_p and os.path.exists(vv_p):
        vv_cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{vv_p}') LIMIT 1").fetchall()}
        vaers_meta["vax_rows"] = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{vv_p}')").fetchone()[0])
        if "VAX_TYPE" in vv_cols:
            vaers_meta["vax_types"] = sorted(
                str(r[0]) for r in con.execute(f"SELECT DISTINCT TRIM(VAX_TYPE) FROM read_parquet('{vv_p}') WHERE VAX_TYPE IS NOT NULL").fetchall()
            )
    if vl_p and os.path.exists(vl_p):
        vl_cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{vl_p}') LIMIT 1").fetchall()}
        if {"total_reports", "serious_count"}.issubset(vl_cols):
            r_vl = con.execute(f"SELECT COUNT(*), COALESCE(SUM(total_reports), 0), COALESCE(SUM(serious_count), 0) FROM read_parquet('{vl_p}')").fetchone()
            vaers_meta["lot_count"], vaers_meta["lot_pairs"], vaers_meta["lot_serious"] = int(r_vl[0]), int(r_vl[1]), int(r_vl[2])
        else:
            vaers_meta["lot_count"] = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{vl_p}')").fetchone()[0])

    has_bivalent = "COVID19-2" in vaers_meta["vax_types"]
    vax_types_label = ", ".join(f"'{t}'" for t in vaers_meta["vax_types"]) if vaers_meta["vax_types"] else "staged"
    vaers_scope_desc = (
        f"VAX_TYPE IN ({vax_types_label}); {vaers_meta['data_rows']:,} submission rows across "
        f"{vaers_meta['unique_ids']:,} unique VAERS_IDs"
        + ("; published 2026-12-04, processed as of 2026-11-27, includes bivalent COVID19-2" if has_bivalent else "; excludes COVID19-2 bivalent")
    )

    total_bytes = 0
    for name, src_path, desc in resolved_tables:
        if not os.path.exists(src_path):
            raise FileNotFoundError(f"REFUSING PARTIAL STAGING: missing required table '{name}' at {src_path}")
        if name == "vaers_covid_data" and vaers_meta["unique_ids"] > 0:
            desc = f"VAERS domestic COVID-19 submission headers (2020-2026; {vaers_scope_desc})"
        elif name == "vaers_covid_vax" and vaers_meta["vax_types"]:
            desc = (
                f"VAERS domestic COVID-19 vaccine rows (VAX_TYPE IN ({vax_types_label}); "
                f"{vaers_meta['vax_rows']:,} rows; co-administered non-COVID vaccines excluded; "
                f"canonical VAX_LOT with Novavax & PFIZER-BIONTECH rescued)"
            )
        link_path = os.path.join(tables_out_dir, f"{name}.parquet")
        if os.path.lexists(link_path):
            os.remove(link_path)
        os.symlink(src_path, link_path)

        size_bytes = os.path.getsize(src_path)
        total_bytes += size_bytes
        n_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{src_path}')").fetchone()[0])
        schema = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{src_path}') LIMIT 1").fetchall()
        cols = [{"name": r[0], "type": r[1]} for r in schema]
        digest = sha256_file(src_path)

        manifest["tables"].append({
            "name": name,
            "filename": f"tables/{name}.parquet",
            "rows": n_rows,
            "size_bytes": size_bytes,
            "sha256": digest,
            "description": desc,
            "columns": cols,
        })

        dd_lines.append(f"| `{name}` | `{n_rows:,}` | `{size_bytes/1e6:.1f}` | `{len(cols)}` | {desc} |")
        detail_lines.append(f"### `{name}` (`{n_rows:,}` rows)")
        detail_lines.append(f"{desc}")
        detail_lines.append("")
        detail_lines.append("| Column | DuckDB Type |")
        detail_lines.append("|---|---|")
        for c in cols:
            detail_lines.append(f"| `{c['name']}` | `{c['type']}` |")
        if name == "vsafe_aesi_adjudication_decisions":
            detail_lines.extend([
                "",
                "For `dual_llm_disagreement_nonconfirmed`, `gpt-6-luna` breaks VTE ties. "
                "Of 423 `blood_clots` disagreements with a Luna `reclassify` vote and "
                "a DeepSeek `not_event` or `uncertain` vote, 42 with structured PE/DVT targets were promoted. "
                "Zero of 439 in the reverse direction were promoted. Report 02 excludes these "
                "promotions in `Excl. Fallback / Disagr.`.",
                "",
                "`llm_other_cause` is false on all 88,792 rows because the three-model reason-code "
                "taxonomy omitted `other_cause`. All explicit other-cause exclusions use "
                "`vsafe_nlp_symptom_lookup.other_cause`.",
            ])
        if name == "czech_mzcr_population_2024_01":
            detail_lines.append("")
            detail_lines.append(
                "> **Field note (`death_week` vs legacy `covid_death_week`):** `death_week` maps to ÚZIS Field 51 "
                "(`DatumUmrtiLPZ`, all-cause death week from the LPZ death-certificate registry). Legacy column name "
                "`covid_death_week` maps to ÚZIS Field 8 (`Umrti`), an ISIN infection-surveillance death-with-COVID "
                "marker — **not** an ICD-10 underlying cause-of-death classification (`1,180` retained person rows "
                "have `Umrti` where `DatumUmrtiLPZ` is missing [`827`] or differs by week [`353`], and `85` `Umrti` "
                "markers appear on excluded `infection_seq >= 2` re-infection rows). Filter `infection_seq IS NULL OR "
                "infection_seq = 1` for the `12,125,969` 1-row-per-person cohort."
            )
        detail_lines.append("")

    # Also symlink scored_redacted directory for 7.10M entry-level free text and record shard checksums
    scored_link = os.path.join(tables_out_dir, "vsafe_free_text_scored_redacted")
    scored_shards_manifest = []
    scored_total_rows = 0
    scored_total_bytes = 0
    scored_cols = []
    shard_files = validate_expected_shards(resolved_scored_dir)

    if os.path.lexists(scored_link):
        os.remove(scored_link)
    os.symlink(resolved_scored_dir, scored_link)

    for shard in shard_files:
        sp = os.path.join(resolved_scored_dir, shard)
        ssz = os.path.getsize(sp)
        srows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{sp}')").fetchone()[0])
        if not scored_cols:
            schema = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{sp}') LIMIT 1").fetchall()
            scored_cols = [{"name": r[0], "type": r[1]} for r in schema]
        scored_shards_manifest.append({
            "filename": f"tables/vsafe_free_text_scored_redacted/{shard}",
            "rows": srows,
            "size_bytes": ssz,
            "sha256": sha256_file(sp),
        })
        scored_total_rows += srows
        scored_total_bytes += ssz

    manifest["sharded_tables"] = [
        {
            "name": "vsafe_free_text_scored_redacted",
            "directory": "tables/vsafe_free_text_scored_redacted/",
            "n_shards": len(scored_shards_manifest),
            "rows": scored_total_rows,
            "size_bytes": scored_total_bytes,
            "description": (
                "Sharded CDC v-safe FOIA free-text check-in narratives across 13 interim/final releases "
                "(targeted 44-row manual PII redaction applied per REDACTIONS.md)"
            ),
            "columns": scored_cols,
            "shards": scored_shards_manifest,
        }
    ]

    dd_lines.append(
        f"| `vsafe_free_text_scored_redacted/` ({len(scored_shards_manifest)} shards) "
        f"| `{scored_total_rows:,}` | `{scored_total_bytes/1e6:.1f}` | `{len(scored_cols)}` "
        f"| Sharded CDC v-safe FOIA free-text narratives (44-row targeted PII redaction per REDACTIONS.md) |"
    )
    detail_lines.append(
        f"### `vsafe_free_text_scored_redacted/` (`{scored_total_rows:,}` rows across `{len(scored_shards_manifest)}` Parquet shards)"
    )
    detail_lines.append(
        "All shards use SNAPPY compression and the same nullable Arrow schema "
        "(`large_string` for text fields, `int64` for severity). Targeted manual PII redaction "
        "(44 of 7,096,111 rows modified, 0.0006%, documented in [REDACTIONS.md](REDACTIONS.md))."
    )
    detail_lines.append("")
    detail_lines.append("| Column | DuckDB Type |")
    detail_lines.append("|---|---|")
    for c in scored_cols:
        detail_lines.append(f"| `{c['name']}` | `{c['type']}` |")
    detail_lines.append("")

    dd_provenance = [
        "## Provenance, Licensing & MedDRA® Compliance",
        "",
        "| Source / Table Group | Upstream Origin | License / Legal Status | Attribution / Notes |",
        "|---|---|---|---|",
        "| CDC v-safe FOIA (`vsafe_*`, `vsafe_free_text_scored_redacted/`) | U.S. CDC v-safe FOIA releases via ICAN litigation (`22-0128`, `23-00925`, `23-00926`, CDC MedDRA releases `2021-09`, `2023-04`, `2024-11`) | Agency-created structured fields & metadata: U.S. Public Domain (`17 U.S.C. § 105`); participant-submitted free-text narratives: third-party factual adverse-event reports released via federal FOIA (see redistribution basis below) | Targeted manual PII redaction on 44 of 7,096,111 free-text rows (0.0006%) documented in [REDACTIONS.md](REDACTIONS.md). |",
        "| VAERS COVID-19 (`vaers_*`) | U.S. CDC / FDA Vaccine Adverse Event Reporting System public downloads (2020–2026) | Agency-created structured fields & metadata: U.S. Public Domain (`17 U.S.C. § 105`); reporter-submitted `SYMPTOM_TEXT` narratives: third-party factual adverse-event reports released via public CDC/FDA VAERS portals (see redistribution basis below) | Passive surveillance system; reports alone do not establish causality. |",
        "| US Federal FOIA Lot Shipments (`us_foia_*`, `bridge_c_*`) | U.S. CDC FOIA lot distribution releases (`Pfizer 22-01962`, `Moderna 23-00086`, 715.5M doses shipped) | U.S. Federal Government Work — Public Domain (`17 U.S.C. § 105`) | Denominators represent federal doses shipped by lot / ZIP3, not exact doses administered. |",
        "| Czech MZCR / ÚZIS Population Registry (`czech_mzcr_population_2024_01`) | Czech Ministry of Health (MZ ČR) & Institute of Health Information and Statistics (ÚZIS ČR), NZIP open dataset `2135-covid-19-prehled-populace` (`Otevrena-data-NR-26-30-COVID-19-prehled-populace-2024-01.csv`) | **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)** (Creative Commons Attribution 4.0 International; Czech Act No. 106/1999 Coll. open data) | Required attribution: *Šanca O., Jarkovský J., Klimeš D. et al., ÚZIS ČR / Ministerstvo zdravotnictví ČR, NZIP (`https://www.nzip.cz/data/2135-covid-19-prehled-populace`)*. Afterdose renamed columns in English and converted the CSV to Parquet. |",
        "| Afterdose Derived Tables (`vsafe_nlp_symptom_lookup`, `vsafe_aesi_*`, `vsafe_survivorship_cohorts`, `vaers_lot_*`, `bridge_*`) | Reproducible transformations of the public datasets above | **MIT License** | All Afterdose-produced tables, code, and documentation are MIT-licensed; upstream source datasets retain their original licenses above. |",
        "",
        "### Participant-Authored Free-Text Redistribution Basis",
        "- U.S. Copyright Act `17 U.S.C. § 105` places works prepared by U.S. federal employees in the public domain, but does **not** automatically extinguish copyright in third-party prose submitted by private citizens (v-safe free-text check-ins and VAERS `SYMPTOM_TEXT` narratives).",
        "- Participant narratives included here consist of short, factual medical adverse-event reports already released publicly by CDC/FDA under the Freedom of Information Act and federal pharmacovigilance portals; they are preserved strictly for transparent scientific verification, reproducible epidemiology, and public-interest safety auditing (`17 U.S.C. § 107` / factual data reporting) with targeted manual PII redaction documented in [REDACTIONS.md](REDACTIONS.md).",
        "- We omit the precomputed Bridge A crosswalk (`bridge_a_linked_registrants.parquet`) so the warehouse does not distribute ready-made cross-system person links. Heuristic matching remains reproducible from published CDC FOIA and VAERS variables.",
        "",
        "### Known Upstream Data-Hygiene Notes",
        "",
        "- CDC `MEDDRA_VERSION` tags can postdate the release label. "
        "`vsafe_meddra_202109` includes 25.1, 26.0 and 26.1, while "
        "`vsafe_meddra_202304` includes 25.1 and 26.0. Both also contain 24.0.",
        "- Raw 23-00926 fields preserve column shifts beyond the 32 malformed ZIP3 values, including two registrant codes in HEALTHCARE_VISITS. In 23-00925 two English values are excluded from Manufacturer_CLEAN. The pregnancy registry preserves 428 misencoded PREFERRED_LANGUAGE values (UTF-8 interpreted as Windows-1252). The symptom lookup includes three parse_failed records. Treat these as missing extractions.",
        "",
        "### MedDRA® Non-Redistribution Confirmation",
        "- **Zero** proprietary MedDRA® master dictionary tables, numeric MedDRA codes, SOC/HLGT/HLT hierarchy tables, SMQ definitions, or MSSO `.asc` distribution files are included or redistributed in this bundle.",
        "- Tables `vsafe_meddra_202109`, `vsafe_meddra_202304`, `vsafe_meddra_202411`, and `vaers_covid_symptoms` preserve only the verbatim public symptom strings (`PT_NAME`, `LLT_NAME`, `SYMPTOM1..5`) already published by CDC/FDA in public FOIA / VAERS downloads, while `vsafe_nlp_symptom_lookup` uses Afterdose's own open 174-term NLP vocabulary.",
        "- MedDRA® terminology is the international medical terminology developed under the auspices of the International Council for Harmonisation (ICH); MedDRA® trademark is registered by ICH.",
        "",
    ]

    manifest["total_size_bytes"] = total_bytes
    manifest["total_size_with_shards_bytes"] = total_bytes + scored_total_bytes
    with open(os.path.join(work_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    with open(os.path.join(work_dir, "DATA_DICTIONARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(dd_lines + [""] + dd_provenance + detail_lines))

    total_with_shards_gib = (total_bytes + scored_total_bytes) / (1024**3)
    card = f"""---
license:
  - mit
  - cc-by-4.0
pretty_name: Afterdose COVID-19 Vaccine Safety Open Research Warehouse ({resolved_bundle_name})
tags:
  - pharmacovigilance
  - covid-19
  - vaccine-safety
  - public-health
  - parquet
  - duckdb
---

# Afterdose COVID-19 Vaccine Safety Open Research Warehouse ({resolved_bundle_name})

[afterdose/vsafe-vaers-mzcr](https://huggingface.co/datasets/afterdose/vsafe-vaers-mzcr) · [Data dictionary](DATA_DICTIONARY.md) · [Redactions](REDACTIONS.md)

**Generated:** `{manifest['generated_at']}`
**Table size:** `{total_bytes / (1024**3):.2f} GiB` across `{len(manifest['tables'])}` validated ZSTD/SNAPPY Parquet tables (`{total_with_shards_gib:.2f} GiB` including the `{scored_total_rows:,}`-row, `{len(scored_shards_manifest)}`-shard `vsafe_free_text_scored_redacted/` directory).

## Provenance, Licensing & Attribution

This warehouse combines U.S. federal public-domain pharmacovigilance releases with the Czech Republic's official open-data population vaccination and mortality registry:

| Source | Tables | License / Legal Status | Attribution & Notes |
|---|---|---|---|
| **CDC v-safe FOIA** | `vsafe_registrants`, `vsafe_race_ethnicity`, `vsafe_vaccinations`, `vsafe_health_checkins*`, `vsafe_pregnancy_registry`, `vsafe_call_center_*`, `vsafe_meddra_*`, `vsafe_free_text_scored_redacted/` | Agency-created structured fields & metadata: **U.S. Public Domain** (`17 U.S.C. § 105`); participant-submitted free-text narratives: third-party factual adverse-event reports released via federal FOIA (see note below) | CDC FOIA releases via ICAN litigation (`22-0128`, `23-00925`, `23-00926`, MedDRA `2021-09` / `2023-04` / `2024-11`). Targeted manual PII redaction on 44 of 7,096,111 free-text rows (`0.0006%`) per [REDACTIONS.md](REDACTIONS.md). |
| **CDC / FDA VAERS COVID-19** | `vaers_covid_data`, `vaers_covid_vax`, `vaers_covid_symptoms` | Agency-created structured fields & metadata: **U.S. Public Domain** (`17 U.S.C. § 105`); reporter-submitted `SYMPTOM_TEXT` narratives: third-party factual adverse-event reports released via public CDC/FDA VAERS portals (see note below) | Domestic annual VAERS ZIPs (2020–2026; {vaers_scope_desc}). Passive surveillance; reports alone do not establish causality. |
| **CDC FOIA US Federal Lot Shipments** | `us_foia_lot_shipments`, `us_foia_zip3_lot_shipments`, `us_foia_dated_zip3_lot_shipments` | U.S. Federal Government Work — **Public Domain** (`17 U.S.C. § 105`) | CDC FOIA releases `Pfizer 22-01962` (`410.3M` doses) & `Moderna 23-00086` (`305.2M` doses; `715.5M` total across `474` canonical lots). |
| **Czech MZCR / ÚZIS National Population Registry** | `czech_mzcr_population_2024_01` (`12,597,668` rows) | **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)** (Creative Commons Attribution 4.0 International; Czech Act No. 106/1999 Coll. open data) | Source: *Očkování, pozitivity, hospitalizace pro COVID-19, úmrtí, long covid a komorbidity u osob v ČR* (`Otevrena-data-NR-26-30-COVID-19-prehled-populace-2024-01.csv`), NZIP dataset `2135-covid-19-prehled-populace`. **Required attribution:** *Šanca O., Jarkovský J., Klimeš D. et al., Institute of Health Information and Statistics of the Czech Republic (ÚZIS ČR) & Ministry of Health of the Czech Republic (MZ ČR), NZIP (`https://www.nzip.cz/data/2135-covid-19-prehled-populace`)*. Afterdose renamed columns in English and converted the CSV to Parquet. |
| **Afterdose Derived Tables & Docs** | `vsafe_nlp_symptom_lookup`, `vsafe_aesi_*`, `vsafe_survivorship_cohorts`, `vaers_lot_*`, `bridge_*` | **MIT License** | Everything produced by Afterdose (code, reports, derived tables, docs) is MIT-licensed; upstream source datasets retain their original licenses above. |

### Participant-Authored Prose & Disclosure Boundary
- While U.S. federal agency records are public domain under `17 U.S.C. § 105`, short participant-authored adverse-event narratives in CDC v-safe FOIA releases and VAERS `SYMPTOM_TEXT` are submitted by private individuals. They are redistributed here strictly as factual public-health records already published under federal FOIA / FDA portals for reproducible scientific research and public-interest pharmacovigilance auditing, with targeted 44-row PII redaction documented in [REDACTIONS.md](REDACTIONS.md).
- We omit the precomputed Bridge A crosswalk (`bridge_a_linked_registrants.parquet`) so the warehouse does not distribute ready-made cross-system person links. Heuristic matching remains reproducible from published CDC FOIA and VAERS variables.

### MedDRA® Non-Redistribution Notice
- **Zero** proprietary MedDRA® master dictionary tables, numeric codes, SOC/HLGT/HLT hierarchies, SMQs, or MSSO distribution files are redistributed in this warehouse.
- `vsafe_meddra_*` and `vaers_covid_symptoms` contain only the verbatim public symptom strings (`PT_NAME`, `LLT_NAME`, `SYMPTOM1..5`) already published by CDC/FDA in public FOIA and VAERS releases. `vsafe_nlp_symptom_lookup` maps narratives to Afterdose's own open 174-term vocabulary. MedDRA® is a registered trademark of ICH.

## Explicit Data Coverage Dates
| Source Layer | Coverage Cutoff / Snapshot Date | Inclusion Scope |
|---|---|---|
| **Downloadable FOIA v-safe structured check-ins (`22-0128`)** | **August 1, 2022** (`2022-08-01`) | Standard (`144,856,043`) + under-3 (`116,294`) structured check-ins in this bundle |
| **Separate national CDC `dqgu-gg5d` validation** | **June 30, 2023** (`2023-06-30`) | Quarantined national-only aggregate validation reported in Report 01 (raw rows excluded from bundle & subnational bridges) |
| **Domestic VAERS (`2020–2026`, {vax_types_label})** | {"Published **December 4, 2026** (`2026-12-04`; reports processed through **November 27, 2026**)" if has_bivalent else "Frozen baseline extract (excludes `COVID19-2`)"} | `{vaers_meta['data_rows']:,}` submission rows across `{vaers_meta['unique_ids']:,}` distinct `VAERS_ID`s (co-administered non-COVID vaccine rows excluded from VAX/lots) |

## Methods and coverage
1. **Multi-Table v-safe FOIA Warehouse (Structured Core Ending `2022-08-01`):** Structured check-ins from ICAN FOIA `22-0128` (`144.86M` ages 3+ and `116,294` under-3, both ending **August 1, 2022**, prior to CDC's **June 30, 2023** end-of-program archive), `7,096,111` (`7.10M`) redacted scored free-text narratives across 13 Parquet shards (`2020-12-14` to `2022-12-31`), all 3 CDC MedDRA releases (`30.99M` rows with `ACTIVE` flag preserved), `3.21M` lossless `cp1252`-parsed Call Center records (`1,606,548` + `1,605,019`, including digit-only integer `AGE_AT_VX` for `795,381` unique registrants and GDIT `*_CLEAN` shift columns), `8.93M` race/ethnicity rows, and `79,265` pregnancy registry survey responses. *(Quarantined national-only validation against CDC `dqgu-gg5d` through **June 30, 2023** is reported in aggregate in Report 01; raw `dqgu-gg5d` rows are not included in this bundle.)*
2. **Untruncated NLP, 3-Model AESI Adjudication & Independent Recount Table:** Full untruncated extraction (`2,633` previously `[:500]`-truncated narratives re-extracted), 3-model adjudication (`gpt-6-luna`, `deepseek-v4.1-flash`, `claude-opus-4-6` two-pass + QA) with explicit labeling of exact 2-model consensus vs single-model fallback and non-confirmed disagreements, auto-only text-level model-reviewer sensitivity estimates, true `COUNT(DISTINCT REGISTRANT_CODE)` person-level rollups, and compact hash-keyed `vsafe_aesi_adjudication_decisions.parquet` (`88,792` candidate pairs keyed by full 64-char `SHA256(LOWER(TRIM(text)))`, zero raw prose) for independent recounting.
3. **Unified-Policy Domestic VAERS ({vax_types_label}) + US Federal FOIA Lot Denominators (`Bridge A / B / C`):** `{vaers_meta['data_rows']:,}` submission rows / `{vaers_meta['unique_ids']:,}` unique `VAERS_ID`s (co-administered non-COVID vaccine rows excluded; Novavax & `PFIZER-BIONTECH` rescued), unified 1-row-per-`VAERS_ID` any-submission serious union across May-2025 `ORDER` submissions (`{vaers_meta['lot_serious']:,}` serious across `{vaers_meta['lot_pairs']:,}` patient-lot pairs and `{vaers_meta['lot_count']:,}` canonical lots), joined to `715.5M` US federal doses shipped (`Pfizer 22-01962` + `Moderna 23-00086`) and de-identified Bridge A/B/C active-surveillance tables.
4. **Independent European National Registry Cross-Check (`Czech MZCR NR-26-30`):** Official Czech Ministry of Health / ÚZIS vaccination and all-cause mortality registry preserving `infection_seq` (`Infekce`) and `positivity_week` (`DatumPozitivity`) so analyses filter strictly to the `12,125,969` 1-row-per-person cohort (`6,982,399` vaccinated) using guaranteed pre-vaccination baseline covariates (`birth_cohort × sex × ISO-week`).

## Quickstart (DuckDB)
```bash
duckdb -c "SELECT * FROM read_parquet('tables/vsafe_aesi_person_summary.parquet') ORDER BY confirmed_people_strict DESC;"
```
See `starter_queries.sql` for reproducible epidemiology & batch-linkage queries.
"""
    with open(os.path.join(work_dir, "DATASET_CARD.md"), "w", encoding="utf-8") as f:
        f.write(card)

    shutil.copyfile(os.path.join(os.path.dirname(__file__), "starter_queries.sql"), os.path.join(work_dir, "starter_queries.sql"))
    shutil.copyfile(REDACTIONS, os.path.join(work_dir, "REDACTIONS.md"))
    return manifest, total_bytes, len(scored_shards_manifest)


ALLOWED_STAGING_TOP_ENTRIES = frozenset({"manifest.json", "DATASET_CARD.md", "DATA_DICTIONARY.md", "REDACTIONS.md", "starter_queries.sql", "tables"})


def _validate_existing_staging_dir(target_dir: str, expected_table_names: set[str]) -> None:
    """Refuse to overwrite a nonempty directory unless it is a recognized Afterdose staging bundle."""
    if not os.path.lexists(target_dir):
        return
    if os.path.islink(target_dir) or not os.path.isdir(target_dir):
        raise RuntimeError(f"REFUSING TO REPLACE non-directory path: {target_dir}")
    entries = set(os.listdir(target_dir))
    if not entries:
        return  # empty directory is safe to populate
    unexpected_top = sorted(entries - ALLOWED_STAGING_TOP_ENTRIES)
    if unexpected_top or "manifest.json" not in entries or "tables" not in entries:
        raise RuntimeError(
            f"REFUSING TO REPLACE unrecognized nonempty directory {target_dir}: "
            f"unexpected_top={unexpected_top}, entries={sorted(entries)}"
        )
    manifest_p = os.path.join(target_dir, "manifest.json")
    try:
        with open(manifest_p, "r", encoding="utf-8") as f:
            prev_manifest = json.load(f)
    except Exception as exc:
        raise RuntimeError(f"REFUSING TO REPLACE directory with unreadable manifest.json at {target_dir}: {exc}") from exc
    if not isinstance(prev_manifest, dict) or prev_manifest.get("dataset_id") != DATASET_ID or not isinstance(prev_manifest.get("tables"), list):
        raise RuntimeError(f"REFUSING TO REPLACE directory whose manifest.json is not a recognized staging bundle: {target_dir}")
    for top_name in sorted(entries - {"tables"}):
        top_p = os.path.join(target_dir, top_name)
        if os.path.islink(top_p) or not os.path.isfile(top_p):
            raise RuntimeError(f"REFUSING TO REPLACE directory with non-file top-level entry {top_name}: {target_dir}")
    tables_p = os.path.join(target_dir, "tables")
    if os.path.islink(tables_p) or not os.path.isdir(tables_p):
        raise RuntimeError(f"REFUSING TO REPLACE directory with invalid tables/ entry: {target_dir}")
    allowed_table_entries = {f"{n}.parquet" for n in expected_table_names} | {"vsafe_free_text_scored_redacted"}
    table_entries = sorted(os.listdir(tables_p))
    unexpected_tables = sorted(set(table_entries) - allowed_table_entries)
    if unexpected_tables:
        raise RuntimeError(
            f"REFUSING TO REPLACE directory containing unexpected files in tables/: {unexpected_tables}"
        )
    allowed_shards = set(EXPECTED_SCORED_REDACTED_SHARDS)
    for entry_name in table_entries:
        entry_p = os.path.join(tables_p, entry_name)
        if entry_name == "vsafe_free_text_scored_redacted":
            if os.path.islink(entry_p):
                continue
            if not os.path.isdir(entry_p):
                raise RuntimeError(
                    f"REFUSING TO REPLACE directory with invalid tables/vsafe_free_text_scored_redacted entry: {target_dir}"
                )
            shard_entries = sorted(os.listdir(entry_p))
            unexpected_shards = sorted(set(shard_entries) - allowed_shards)
            if unexpected_shards:
                raise RuntimeError(
                    f"REFUSING TO REPLACE directory containing unexpected files in "
                    f"tables/vsafe_free_text_scored_redacted/: {unexpected_shards}"
                )
            for shard_name in shard_entries:
                shard_p = os.path.join(entry_p, shard_name)
                if not os.path.islink(shard_p) and not os.path.isfile(shard_p):
                    raise RuntimeError(
                        f"REFUSING TO REPLACE directory with non-file entry inside "
                        f"tables/vsafe_free_text_scored_redacted/: {shard_name}"
                    )
        else:
            if not os.path.islink(entry_p) and not os.path.isfile(entry_p):
                raise RuntimeError(
                    f"REFUSING TO REPLACE directory with non-file entry in tables/: {entry_name}"
                )


def _linux_renameat2_exchange(src: str, dst: str) -> bool:
    """Atomically exchange two existing directories via Linux renameat2(RENAME_EXCHANGE). Returns False if unsupported."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        renameat2 = libc.renameat2
        renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        renameat2.restype = ctypes.c_int
    except (OSError, AttributeError):
        return False
    AT_FDCWD = -100
    RENAME_EXCHANGE = 2
    rc = renameat2(AT_FDCWD, os.fsencode(src), AT_FDCWD, os.fsencode(dst), RENAME_EXCHANGE)
    if rc == 0:
        return True
    err = ctypes.get_errno()
    if err in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
        return False
    raise OSError(err, os.strerror(err), src, None, dst)


def _promote_candidate_dir(cand_dir: str, resolved_staging_dir: str) -> None:
    """Promote `cand_dir` into `resolved_staging_dir` atomically, restoring on BaseException (incl. KeyboardInterrupt)."""
    if not os.path.lexists(resolved_staging_dir):
        os.rename(cand_dir, resolved_staging_dir)
        return

    # True single-syscall atomic exchange on Linux: destination is never absent even under SIGKILL/KeyboardInterrupt
    if _linux_renameat2_exchange(cand_dir, resolved_staging_dir):
        shutil.rmtree(cand_dir, ignore_errors=True)
        return

    # Fallback two-step swap with BaseException restore (catches KeyboardInterrupt too)
    parent_dir = os.path.dirname(resolved_staging_dir) or "."
    backup_dir = os.path.join(
        parent_dir, f".{os.path.basename(resolved_staging_dir)}.prev_{os.getpid()}_{int(time.time()*1000)}"
    )
    os.rename(resolved_staging_dir, backup_dir)
    try:
        os.rename(cand_dir, resolved_staging_dir)
    except BaseException:
        if os.path.exists(backup_dir) and not os.path.exists(resolved_staging_dir):
            os.rename(backup_dir, resolved_staging_dir)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)


def _guard_frozen_staging_dir(target_dir: str) -> None:
    """Protect other snapshots in the staging area, including symlink aliases."""
    path = os.path.realpath(os.path.expanduser(target_dir))
    root = os.path.realpath(os.path.join(STATE_ROOT, "release_staging"))
    if os.path.dirname(path) == root and os.path.basename(path).endswith("_private"):
        raise RuntimeError(f"REFUSING TO OVERWRITE FROZEN STAGING BUNDLE: {target_dir}")


def _validate_version_compatibility(verify_hashes_path: str | None, resolved_bundle_name: str) -> None:
    """Reject locks for another dataset or the earlier COVID19-only extract."""
    if not verify_hashes_path:
        return
    with open(verify_hashes_path, encoding="utf-8") as f:
        lock = json.load(f)
    rows = lock["tables"].get("tables/vaers_covid_data.parquet", {}).get("rows")
    if lock.get("bundle_name", resolved_bundle_name) != resolved_bundle_name or rows == 1019289:
        raise RuntimeError(f"REFUSING INCOMPATIBLE VERSION: {verify_hashes_path}")


def build_staging_bundle(
    staging_dir: str,
    bundle_name: str | None = None,
    tables: list[tuple[str, str, str]] | None = None,
    scored_dir: str | None = None,
    data_dir: str | None = None,
    verify_hashes_path: str | None = None,
) -> dict:
    """
    Atomically build and validate a staging bundle in a temporary sibling candidate directory,
    promoting into `staging_dir` ONLY after all tables, shards, and approved-hash checks pass.
    Refuses to replace frozen bundles, incompatible lockfiles, or unrecognized nonempty directories.
    """
    resolved_staging_dir = os.path.abspath(os.path.expanduser(staging_dir))
    resolved_bundle_name = bundle_name or DATASET_NAME
    resolved_data_root = resolve_data_root(data_dir)
    if tables is None or scored_dir is None:
        auto_tables, auto_scored = build_table_specs(resolved_data_root)
        resolved_tables = auto_tables if tables is None else tables
        resolved_scored_dir = auto_scored if scored_dir is None else scored_dir
    else:
        resolved_tables = tables
        resolved_scored_dir = scored_dir

    # Fail fast before writing anything on frozen bundles, version mismatches, unrecognized dirs, or missing lockfile
    _guard_frozen_staging_dir(resolved_staging_dir)
    _validate_existing_staging_dir(resolved_staging_dir, {name for name, _, _ in resolved_tables})
    if verify_hashes_path is not None and not verify_hashes_path.strip():
        raise ValueError("Empty approved hash path")
    if verify_hashes_path and not os.path.isfile(verify_hashes_path):
        raise FileNotFoundError(f"Approved hash lockfile missing: {verify_hashes_path}")
    _validate_version_compatibility(verify_hashes_path, resolved_bundle_name)

    t0 = time.time()
    parent_dir = os.path.dirname(resolved_staging_dir) or "."
    os.makedirs(parent_dir, exist_ok=True)
    cand_dir = tempfile.mkdtemp(dir=parent_dir, prefix=f".{os.path.basename(resolved_staging_dir)}.cand_")

    try:
        # Pin the document timestamp for byte-identical rebuilds of a locked release.
        generated_at = None
        if verify_hashes_path:
            with open(verify_hashes_path, encoding="utf-8") as lock:
                generated_at = json.load(lock).get("generated_at")
        manifest, total_bytes, n_shards = _populate_staging_dir(
            cand_dir, resolved_bundle_name, resolved_tables, resolved_scored_dir, generated_at
        )

        # Validate approved hashes inside candidate dir BEFORE touching resolved_staging_dir
        if verify_hashes_path:
            verify_manifest_against_approved_hashes(manifest, verify_hashes_path)
            print(
                f"  Approved hash check PASSED ({len(manifest['tables']) + n_shards} files "
                f"matched {os.path.basename(verify_hashes_path)})"
            )

        # Atomically promote candidate -> resolved_staging_dir
        _promote_candidate_dir(cand_dir, resolved_staging_dir)
        cand_dir = None
    finally:
        if cand_dir and os.path.exists(cand_dir):
            shutil.rmtree(cand_dir, ignore_errors=True)

    print(f"=== Dataset assembled in {time.time() - t0:.1f}s ===")
    print(f"  Data root:   {resolved_data_root}")
    print(f"  Staging dir: {resolved_staging_dir}")
    print(f"  Tables staged: {len(manifest['tables'])} ({total_bytes / (1024**3):.2f} GiB)")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build the Afterdose dataset locally")
    parser.add_argument("--staging-dir", default=STAGING_DIR)
    parser.add_argument("--data-dir", help="Processed data root (overrides VSAFE_DATA_DIR)")
    parser.add_argument("--verify-hashes", default=APPROVED_HASHES, help="Expected rows, sizes and SHA-256 digests")
    args = parser.parse_args()
    build_staging_bundle(
        staging_dir=args.staging_dir,
        data_dir=args.data_dir,
        verify_hashes_path=args.verify_hashes,
    )


if __name__ == "__main__":
    main()
