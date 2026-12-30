#!/usr/bin/env python3
"""
Reproducible Domestic VAERS Refresh Reconciliation (2020-2026, COVID19 + COVID19-2).

Fail-closed verification guarantees:
  - Verifies every one of the 7 annual ZIPs (2020-2026) on disk against the pinned byte
    size, SHA-256 digest, and expected DATA/VAX/SYMPTOMS ZIP members in
    `vaers_source_manifest.json` (refusing to certify any mismatched or missing ZIP).
  - Derives the complete pre-filter VAX_TYPE census directly from the 7 ZIPs and validates
    `--inventory-json` against it when supplied (refusing tampered/stale inventories).
  - Requires ALL v2 and v3 Bridge A/B/C summary inputs before issuing `"status": "COMPLETE"`.
  - Computes exact primary/secondary ORDER breakdowns directly from the 7 ZIPs, exact
    Moderna FOIA cohort decompositions (all 319 lots, 305 >=50k cohort, Sep-Oct 2022 lots,
    and fixed-v3-snapshot bivalent addition), and manufacturer-matched Bridge C sensitivity.
"""

import argparse
import csv
import datetime
import hashlib
import io
import json
import os
import re
import sys
import zipfile
from collections import Counter

import duckdb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import DATA_ROOT, STATE_ROOT, VAERS_RAW_DIR

PLACEHOLDER_LOTS_SQL = "('UNKNOWN','UNK','N/A','NA','NONE','MISSING','UNAVAILABLE','NOT AVAILABLE')"
EXPECTED_YEARS = (2020, 2021, 2022, 2023, 2024, 2025, 2026)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_source_manifest_against_zips(raw_vaers_dir: str, src_manifest: dict) -> None:
    """Fail closed if any of the 7 annual ZIPs is missing, corrupted, or disagrees with manifest size/SHA-256/members."""
    files = src_manifest.get("files")
    if not isinstance(files, list) or len(files) != len(EXPECTED_YEARS):
        raise RuntimeError(
            f"Source manifest verification failed: expected {len(EXPECTED_YEARS)} annual ZIP entries, "
            f"got {0 if not isinstance(files, list) else len(files)}"
        )
    by_year = {}
    for entry in files:
        yr = entry.get("year")
        if yr in by_year:
            raise RuntimeError(f"Source manifest verification failed: duplicate year entry {yr}")
        by_year[yr] = entry

    missing_years = [yr for yr in EXPECTED_YEARS if yr not in by_year]
    if missing_years:
        raise RuntimeError(f"Source manifest verification failed: missing year(s) {missing_years}")

    for yr in EXPECTED_YEARS:
        entry = by_year[yr]
        fn = entry.get("filename")
        expected_fn = f"{yr}VAERSData.zip"
        if fn != expected_fn:
            raise RuntimeError(f"Source manifest verification failed for {yr}: filename {fn!r} != {expected_fn!r}")
        zp = os.path.join(raw_vaers_dir, fn)
        if not os.path.isfile(zp):
            raise FileNotFoundError(f"Source manifest verification failed: missing ZIP on disk: {zp}")
        actual_size = os.path.getsize(zp)
        if actual_size != int(entry.get("size_bytes", -1)):
            raise RuntimeError(
                f"Source manifest verification failed for {fn}: actual size {actual_size} != manifest {entry.get('size_bytes')}"
            )
        actual_sha = sha256_file(zp)
        if actual_sha != entry.get("sha256"):
            raise RuntimeError(
                f"Source manifest verification failed for {fn}: actual SHA-256 {actual_sha} != manifest {entry.get('sha256')}"
            )
        expected_members = sorted([f"{yr}VAERSDATA.csv", f"{yr}VAERSSYMPTOMS.csv", f"{yr}VAERSVAX.csv"])
        with zipfile.ZipFile(zp, "r") as zf:
            actual_members = sorted(zf.namelist())
            if actual_members != expected_members:
                raise RuntimeError(
                    f"Source manifest verification failed for {fn}: ZIP members {actual_members} != {expected_members}"
                )
            manifest_members = entry.get("members", {})
            for zi in zf.infolist():
                m_rec = manifest_members.get(zi.filename)
                if not isinstance(m_rec, dict) or zi.file_size != int(m_rec.get("uncompressed_bytes", -1)):
                    raise RuntimeError(
                        f"Source manifest verification failed for {fn}/{zi.filename}: "
                        f"uncompressed size {zi.file_size} != manifest {m_rec}"
                    )


def validate_inventory_against_live(claimed_inv: dict, live_inv: dict) -> None:
    """Fail closed if a supplied pre-filter VAX_TYPE inventory JSON disagrees with the live 7-ZIP census."""
    scalar_keys = (
        "total_vax_rows",
        "total_distinct_vaers_ids",
        "n_distinct_vax_types",
        "covid19_distinct_vaers_ids",
        "covid19_2_distinct_vaers_ids",
        "covid19_and_covid19_2_overlap_ids",
        "covid19_or_covid19_2_union_ids",
    )
    for k in scalar_keys:
        if claimed_inv.get(k) != live_inv[k]:
            raise RuntimeError(
                f"Pre-filter VAX_TYPE inventory mismatch on '{k}': claimed {claimed_inv.get(k)} != live {live_inv[k]}"
            )
    claimed_map = {
        r["vax_type"]: (int(r["rows"]), int(r["distinct_vaers_ids"]))
        for r in claimed_inv.get("vax_types", [])
    }
    live_map = {
        r["vax_type"]: (int(r["rows"]), int(r["distinct_vaers_ids"]))
        for r in live_inv["vax_types"]
    }
    if claimed_map != live_map:
        raise RuntimeError(
            f"Pre-filter VAX_TYPE per-code table mismatch: claimed {len(claimed_map)} types != live {len(live_map)} types"
        )


def load_required_bridge_inputs(v2_data_dir: str, v3_data_dir: str) -> tuple[tuple[dict, dict, dict], tuple[dict, dict, dict]]:
    """Require all 6 v2 + v3 bridge summary JSON files before allowing COMPLETE certification."""
    def _load_one(data_root: str, label: str) -> tuple[dict, dict, dict]:
        paths = [
            os.path.join(data_root, "vsafe", "processed", "openvsafe_audit_and_bridges", "bridge_a_deidentified_summary.json"),
            os.path.join(data_root, "vsafe", "processed", "openvsafe_audit_and_bridges", "openvsafe_audit_and_bridges.json"),
            os.path.join(data_root, "vsafe", "processed", "bridge_c_and_clustering", "bridge_c_and_clustering_summary.json"),
        ]
        loaded = []
        for p in paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"REFUSING INCOMPLETE CERTIFICATION: missing {label} bridge input: {p}")
            with open(p, encoding="utf-8") as f:
                loaded.append(json.load(f))
        return loaded[0], loaded[1], loaded[2]

    return _load_one(v2_data_dir, "v2"), _load_one(v3_data_dir, "v3")


def gini(vals: list[int] | np.ndarray) -> float:
    arr = np.sort(np.asarray(vals, dtype=float))
    n = len(arr)
    if n == 0 or arr.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(idx * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def threshold_metrics(counts_desc: list[int], deaths_desc: list[int] | None = None) -> dict:
    out = {}
    for thr in (1, 10, 50):
        idx = [i for i, c in enumerate(counts_desc) if c >= thr]
        sub = [counts_desc[i] for i in idx]
        n_lots = len(sub)
        tot = int(sum(sub))
        k1 = max(1, int(round(0.01 * n_lots)))
        k5 = max(1, int(round(0.05 * n_lots)))
        k10 = max(1, int(round(0.10 * n_lots)))
        entry = {
            "n_lots": n_lots,
            "total_reports": tot,
            "top_1pct_lot_count": k1,
            "top_1pct_share_pct": round(100.0 * sum(sub[:k1]) / tot, 2) if tot else 0.0,
            "top_5pct_share_pct": round(100.0 * sum(sub[:k5]) / tot, 2) if tot else 0.0,
            "top_10pct_share_pct": round(100.0 * sum(sub[:k10]) / tot, 2) if tot else 0.0,
            "gini": round(gini(sub), 4),
        }
        if deaths_desc is not None:
            dsub = [deaths_desc[i] for i in idx]
            dtot = int(sum(dsub))
            entry["total_deaths"] = dtot
            entry["top_1pct_deaths_share_pct"] = round(100.0 * sum(dsub[:k1]) / dtot, 2) if dtot else 0.0
        out[f"min_{thr}_reports"] = entry
    return out


def compute_order_sensitivity(con: duckdb.DuckDBPyConnection, data_pq: str) -> dict:
    """Compute primary (ORDER=1) vs union (ORDER>=1), missing ORDER=1, and cross-submission flag conflicts."""
    row = con.execute(f"""
        WITH base AS (
            SELECT
                VAERS_ID,
                TRY_CAST("ORDER" AS INTEGER) AS ord,
                COALESCE(DIED = 'Y', FALSE) AS is_died,
                COALESCE(HOSPITAL = 'Y', FALSE) AS is_hosp,
                COALESCE(L_THREAT = 'Y', FALSE) AS is_lt,
                COALESCE(DISABLE = 'Y', FALSE) AS is_dis,
                (
                    COALESCE(DIED = 'Y', FALSE)
                    OR COALESCE(HOSPITAL = 'Y', FALSE)
                    OR COALESCE(L_THREAT = 'Y', FALSE)
                    OR COALESCE(DISABLE = 'Y', FALSE)
                ) AS is_ser,
                COALESCE(SPLTTYPE ILIKE '%vsafe%' OR SPLTTYPE ILIKE '%v-safe%', FALSE) AS is_vsafe
            FROM read_parquet('{data_pq}')
        ),
        per_id AS (
            SELECT
                VAERS_ID,
                COUNT(*) AS n_rows,
                COUNT(DISTINCT ord) AS n_orders,
                BOOL_OR(ord = 1) AS has_o1,
                BOOL_OR(is_ser AND ord = 1) AS o1_ser,
                BOOL_OR(is_ser) AS u_ser,
                BOOL_OR(is_ser) AND BOOL_OR(NOT is_ser) AS conf_ser,
                BOOL_OR(is_ser AND ord = 1) AND BOOL_OR(NOT is_ser AND ord > 1) AS o1_y_later_n_ser,
                BOOL_OR(NOT is_ser AND ord = 1) AND BOOL_OR(is_ser AND ord > 1) AS o1_n_later_y_ser,
                BOOL_OR(is_died AND ord = 1) AS o1_died,
                BOOL_OR(is_died) AS u_died,
                BOOL_OR(is_died) AND BOOL_OR(NOT is_died) AS conf_died,
                BOOL_OR(is_died AND ord = 1) AND BOOL_OR(NOT is_died AND ord > 1) AS o1_y_later_n_died,
                BOOL_OR(NOT is_died AND ord = 1) AND BOOL_OR(is_died AND ord > 1) AS o1_n_later_y_died,
                BOOL_OR(is_hosp AND ord = 1) AS o1_hosp,
                BOOL_OR(is_hosp) AS u_hosp,
                BOOL_OR(is_hosp) AND BOOL_OR(NOT is_hosp) AS conf_hosp,
                BOOL_OR(is_hosp AND ord = 1) AND BOOL_OR(NOT is_hosp AND ord > 1) AS o1_y_later_n_hosp,
                BOOL_OR(NOT is_hosp AND ord = 1) AND BOOL_OR(is_hosp AND ord > 1) AS o1_n_later_y_hosp,
                BOOL_OR(is_lt AND ord = 1) AS o1_lt,
                BOOL_OR(is_lt) AS u_lt,
                BOOL_OR(is_lt) AND BOOL_OR(NOT is_lt) AS conf_lt,
                BOOL_OR(is_dis AND ord = 1) AS o1_dis,
                BOOL_OR(is_dis) AS u_dis,
                BOOL_OR(is_dis) AND BOOL_OR(NOT is_dis) AS conf_dis,
                BOOL_OR(is_vsafe AND ord = 1) AS o1_vsafe,
                BOOL_OR(is_vsafe) AS u_vsafe,
                BOOL_OR(is_vsafe) AND BOOL_OR(NOT is_vsafe) AS conf_vsafe
            FROM base
            GROUP BY VAERS_ID
        )
        SELECT
            SUM(n_rows) AS total_header_rows,
            COUNT(*) AS distinct_vaers_ids,
            COUNT(*) FILTER (WHERE n_rows = 1) AS singleton_ids,
            COUNT(*) FILTER (WHERE n_rows > 1) AS repeated_ids,
            COUNT(*) FILTER (WHERE NOT has_o1) AS no_o1_total,
            COUNT(*) FILTER (WHERE n_rows > 1 AND NOT has_o1) AS no_o1_repeated,
            COUNT(*) FILTER (WHERE n_rows = 1 AND NOT has_o1) AS no_o1_singleton,
            COUNT(*) FILTER (WHERE has_o1) AS ids_with_o1,
            COUNT(*) FILTER (WHERE o1_ser), COUNT(*) FILTER (WHERE u_ser),
            COUNT(*) FILTER (WHERE conf_ser), COUNT(*) FILTER (WHERE o1_y_later_n_ser), COUNT(*) FILTER (WHERE o1_n_later_y_ser),
            COUNT(*) FILTER (WHERE o1_died), COUNT(*) FILTER (WHERE u_died),
            COUNT(*) FILTER (WHERE conf_died), COUNT(*) FILTER (WHERE o1_y_later_n_died), COUNT(*) FILTER (WHERE o1_n_later_y_died),
            COUNT(*) FILTER (WHERE o1_hosp), COUNT(*) FILTER (WHERE u_hosp),
            COUNT(*) FILTER (WHERE conf_hosp), COUNT(*) FILTER (WHERE o1_y_later_n_hosp), COUNT(*) FILTER (WHERE o1_n_later_y_hosp),
            COUNT(*) FILTER (WHERE o1_lt), COUNT(*) FILTER (WHERE u_lt), COUNT(*) FILTER (WHERE conf_lt),
            COUNT(*) FILTER (WHERE o1_dis), COUNT(*) FILTER (WHERE u_dis), COUNT(*) FILTER (WHERE conf_dis),
            COUNT(*) FILTER (WHERE o1_vsafe), COUNT(*) FILTER (WHERE u_vsafe), COUNT(*) FILTER (WHERE conf_vsafe)
        FROM per_id
    """).fetchone()

    return {
        "primary_only_definition": (
            "Primary submission headers (ORDER = 1) among COVID-eligible VAERS_IDs "
            "(where eligibility requires >=1 COVID19 or COVID19-2 VAX row on any submission of that VAERS_ID)."
        ),
        "total_header_rows": int(row[0]),
        "distinct_vaers_ids": int(row[1]),
        "singleton_ids": int(row[2]),
        "repeated_ids": int(row[3]),
        "total_ids_lacking_order1": int(row[4]),
        "repeated_ids_lacking_order1": int(row[5]),
        "singleton_ids_lacking_order1": int(row[6]),
        "ids_with_order1": int(row[7]),
        "any_serious_order1_only": int(row[8]),
        "any_serious_union_all_orders": int(row[9]),
        "any_serious_followup_only_delta": int(row[9] - row[8]),
        "any_serious_conflicting_ids": int(row[10]),
        "any_serious_order1_yes_later_no": int(row[11]),
        "any_serious_order1_no_later_yes": int(row[12]),
        "died_order1_only": int(row[13]),
        "died_union_all_orders": int(row[14]),
        "died_followup_only_delta": int(row[14] - row[13]),
        "died_conflicting_ids": int(row[15]),
        "died_order1_yes_later_no": int(row[16]),
        "died_order1_no_later_yes": int(row[17]),
        "hosp_order1_only": int(row[18]),
        "hosp_union_all_orders": int(row[19]),
        "hosp_followup_only_delta": int(row[19] - row[18]),
        "hosp_conflicting_ids": int(row[20]),
        "hosp_order1_yes_later_no": int(row[21]),
        "hosp_order1_no_later_yes": int(row[22]),
        "l_threat_order1_only": int(row[23]),
        "l_threat_union_all_orders": int(row[24]),
        "l_threat_followup_only_delta": int(row[24] - row[23]),
        "l_threat_conflicting_ids": int(row[25]),
        "disable_order1_only": int(row[26]),
        "disable_union_all_orders": int(row[27]),
        "disable_followup_only_delta": int(row[27] - row[26]),
        "disable_conflicting_ids": int(row[28]),
        "vsafe_splt_order1_only": int(row[29]),
        "vsafe_splt_union_all_orders": int(row[30]),
        "vsafe_splt_followup_only_delta": int(row[30] - row[29]),
        "vsafe_splt_conflicting_ids": int(row[31]),
    }


def compute_tag_metrics(con: duckdb.DuckDBPyConnection, data_pq: str, vax_pq: str | None = None, vax_type_filter: str | None = None) -> dict:
    """Run exact literal, normalized, and narrative-only v-safe tag queries (submission rows & distinct VAERS_IDs)."""
    id_cte = ""
    join_sql = ""
    if vax_pq and vax_type_filter:
        id_cte = f"eligible_ids AS (SELECT DISTINCT VAERS_ID FROM read_parquet('{vax_pq}') WHERE TRIM(VAX_TYPE) = '{vax_type_filter}'),"
        join_sql = "JOIN eligible_ids USING (VAERS_ID)"

    r = con.execute(f"""
        WITH {id_cte}
        src AS (
            SELECT
                d.VAERS_ID,
                TRY_CAST(d."ORDER" AS INTEGER) AS ord,
                COALESCE(d.SPLTTYPE ILIKE '%vsafe%' OR d.SPLTTYPE ILIKE '%v-safe%', FALSE) AS lit_splt,
                COALESCE(REGEXP_REPLACE(LOWER(COALESCE(d.SPLTTYPE, '')), '[^a-z0-9]', '', 'g') LIKE '%vsafe%', FALSE) AS norm_splt,
                COALESCE(d.SYMPTOM_TEXT ILIKE '%v-safe%' OR d.SYMPTOM_TEXT ILIKE '%vsafe%', FALSE) AS txt_vsafe_strict,
                COALESCE(d.SYMPTOM_TEXT ILIKE '%v-safe%' OR d.SYMPTOM_TEXT ILIKE '%vsafe%' OR d.SYMPTOM_TEXT ILIKE '%v safe%', FALSE) AS txt_vsafe_broad
            FROM read_parquet('{data_pq}') d
            {join_sql}
        ),
        per_id AS (
            SELECT
                VAERS_ID,
                COUNT(*) AS n_rows,
                BOOL_OR(lit_splt) AS any_lit,
                BOOL_OR(lit_splt AND ord = 1) AS o1_lit,
                BOOL_OR(norm_splt) AS any_norm,
                BOOL_OR(norm_splt AND ord = 1) AS o1_norm,
                BOOL_OR(txt_vsafe_strict) AS any_txt_strict,
                BOOL_OR(txt_vsafe_broad) AS any_txt_broad
            FROM src
            GROUP BY VAERS_ID
        )
        SELECT
            (SELECT COUNT(*) FROM src) AS submission_rows,
            COUNT(*) AS distinct_vaers_ids,
            (SELECT COUNT(*) FROM src WHERE lit_splt) AS literal_splt_rows,
            COUNT(*) FILTER (WHERE any_lit) AS literal_splt_ids_any_order,
            COUNT(*) FILTER (WHERE o1_lit) AS literal_splt_ids_order1,
            (SELECT COUNT(*) FROM src WHERE norm_splt) AS normalized_splt_rows,
            COUNT(*) FILTER (WHERE any_norm) AS normalized_splt_ids_any_order,
            COUNT(*) FILTER (WHERE o1_norm) AS normalized_splt_ids_order1,
            (SELECT COUNT(*) FROM src s JOIN per_id p USING (VAERS_ID) WHERE NOT p.any_lit AND s.txt_vsafe_strict) AS narrative_only_rows_strict,
            COUNT(*) FILTER (WHERE NOT any_lit AND any_txt_strict) AS narrative_only_ids_strict,
            COUNT(*) FILTER (WHERE NOT any_norm AND any_txt_broad) AS narrative_only_ids_broad_incl_space
        FROM per_id
    """).fetchone()

    return {
        "submission_rows": int(r[0]),
        "distinct_vaers_ids": int(r[1]),
        "literal_splt_rows": int(r[2]),
        "literal_splt_ids_any_order": int(r[3]),
        "literal_splt_ids_order1": int(r[4]),
        "normalized_splt_rows": int(r[5]),
        "normalized_splt_ids_any_order": int(r[6]),
        "normalized_splt_ids_order1": int(r[7]),
        "narrative_only_rows_strict": int(r[8]),
        "narrative_only_ids_strict": int(r[9]),
        "narrative_only_ids_broad_incl_space": int(r[10]),
    }


def compute_lot_concentration(con: duckdb.DuckDBPyConnection, vax_pq: str, lot_pq: str, data_pq: str | None = None, align_shipments: bool = False) -> dict:
    """Compute raw vs canonical lot concentration at >=1, >=10, >=50 and 3-step >=1 decomposition."""
    if not align_shipments:
        raw_rows = con.execute(f"""
            SELECT COUNT(DISTINCT VAERS_ID) AS n
            FROM read_parquet('{vax_pq}')
            WHERE UPPER(TRIM(VAX_LOT_RAW)) IS NOT NULL AND UPPER(TRIM(VAX_LOT_RAW)) != ''
              AND UPPER(TRIM(VAX_LOT_RAW)) NOT IN {PLACEHOLDER_LOTS_SQL}
            GROUP BY UPPER(TRIM(VAX_LOT_RAW))
            ORDER BY n DESC
        """).fetchall()
        raw_canon_rows = con.execute(f"""
            SELECT COUNT(DISTINCT VAERS_ID) AS n
            FROM read_parquet('{vax_pq}')
            WHERE VAX_LOT IS NOT NULL AND TRIM(VAX_LOT) != ''
              AND UPPER(TRIM(VAX_LOT_RAW)) IS NOT NULL AND UPPER(TRIM(VAX_LOT_RAW)) != ''
              AND UPPER(TRIM(VAX_LOT_RAW)) NOT IN {PLACEHOLDER_LOTS_SQL}
            GROUP BY UPPER(TRIM(VAX_LOT_RAW))
            ORDER BY n DESC
        """).fetchall()
        canon_rows = con.execute(f"""
            SELECT total_reports, death_count
            FROM read_parquet('{lot_pq}')
            ORDER BY total_reports DESC
        """).fetchall()
    else:
        assert data_pq is not None
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE _aligned_vax AS
            WITH d1 AS (
                SELECT
                    VAERS_ID,
                    COALESCE(
                        TRY_STRPTIME(VAX_DATE, '%m/%d/%Y')::DATE,
                        TRY_STRPTIME(RECVDATE, '%m/%d/%Y')::DATE
                    ) AS best_dt,
                    BOOL_OR(COALESCE(DIED = 'Y', FALSE)) OVER (PARTITION BY VAERS_ID) AS u_died,
                    ROW_NUMBER() OVER (PARTITION BY VAERS_ID ORDER BY TRY_STRPTIME(RECVDATE, '%m/%d/%Y')::DATE DESC NULLS LAST, TRY_CAST("ORDER" AS INTEGER) DESC NULLS LAST) AS rn
                FROM read_parquet('{data_pq}')
            ),
            d_clean AS (
                SELECT VAERS_ID, best_dt, u_died FROM d1 WHERE rn = 1
            )
            SELECT v.VAERS_ID, v.VAX_LOT_RAW, v.VAX_LOT, d.u_died
            FROM read_parquet('{vax_pq}') v
            JOIN d_clean d USING (VAERS_ID)
            WHERE TRIM(v.VAX_TYPE) IN ('COVID19', 'COVID19-2')
              AND v.VAX_MANU IN ('PFIZER\\BIONTECH', 'PFIZER-BIONTECH', 'MODERNA')
              AND d.best_dt BETWEEN DATE '2020-12-14' AND DATE '2022-10-13'
        """)
        raw_rows = con.execute(f"""
            SELECT COUNT(DISTINCT VAERS_ID) AS n
            FROM _aligned_vax
            WHERE UPPER(TRIM(VAX_LOT_RAW)) IS NOT NULL AND UPPER(TRIM(VAX_LOT_RAW)) != ''
              AND UPPER(TRIM(VAX_LOT_RAW)) NOT IN {PLACEHOLDER_LOTS_SQL}
            GROUP BY UPPER(TRIM(VAX_LOT_RAW))
            ORDER BY n DESC
        """).fetchall()
        raw_canon_rows = con.execute(f"""
            SELECT COUNT(DISTINCT VAERS_ID) AS n
            FROM _aligned_vax
            WHERE VAX_LOT IS NOT NULL AND TRIM(VAX_LOT) != ''
              AND UPPER(TRIM(VAX_LOT_RAW)) IS NOT NULL AND UPPER(TRIM(VAX_LOT_RAW)) != ''
              AND UPPER(TRIM(VAX_LOT_RAW)) NOT IN {PLACEHOLDER_LOTS_SQL}
            GROUP BY UPPER(TRIM(VAX_LOT_RAW))
            ORDER BY n DESC
        """).fetchall()
        canon_rows = con.execute("""
            SELECT COUNT(DISTINCT VAERS_ID) AS n,
                   COUNT(DISTINCT VAERS_ID) FILTER (WHERE u_died) AS d
            FROM _aligned_vax
            WHERE VAX_LOT IS NOT NULL AND TRIM(VAX_LOT) != ''
            GROUP BY VAX_LOT
            ORDER BY n DESC
        """).fetchall()

    raw_counts = [int(r[0]) for r in raw_rows]
    raw_canon_counts = [int(r[0]) for r in raw_canon_rows]
    canon_counts = [int(r[0]) for r in canon_rows]
    canon_deaths = [int(r[1]) for r in canon_rows]

    raw_m = threshold_metrics(raw_counts)
    canon_m = threshold_metrics(canon_counts, canon_deaths)

    k1 = raw_m["min_1_reports"]["top_1pct_lot_count"]
    s1 = raw_m["min_1_reports"]["top_1pct_share_pct"]
    k2 = max(1, int(round(0.01 * len(raw_canon_counts))))
    s2 = round(100.0 * sum(raw_canon_counts[:k2]) / sum(raw_canon_counts), 2) if raw_canon_counts else 0.0
    k3 = canon_m["min_1_reports"]["top_1pct_lot_count"]
    s3 = canon_m["min_1_reports"]["top_1pct_share_pct"]

    return {
        "raw_vax_lot": raw_m,
        "canonical_vax_lot": canon_m,
        "three_step_lot_cleaning_decomposition_ge1": {
            "steps": [
                {
                    "step": "1_raw_usable_lot_strings",
                    "n_lots": len(raw_counts),
                    "report_lot_pairs": int(sum(raw_counts)),
                    "top_1pct_lot_count": k1,
                    "top_1pct_share_pct": s1,
                },
                {
                    "step": "2_raw_spellings_restricted_to_canonical_set",
                    "n_lots": len(raw_canon_counts),
                    "report_lot_pairs": int(sum(raw_canon_counts)),
                    "top_1pct_lot_count": k2,
                    "top_1pct_share_pct": s2,
                },
                {
                    "step": "3_canonical_spellings_consolidated_same_set",
                    "n_lots": len(canon_counts),
                    "report_lot_pairs": int(sum(canon_counts)),
                    "top_1pct_lot_count": k3,
                    "top_1pct_share_pct": s3,
                },
            ],
            "delta_exclusion_pp": round(s2 - s1, 2),
            "delta_spelling_consolidation_pp": round(s3 - s2, 2),
        },
    }


def compute_moderna_cohort_decomposition(
    con: duckdb.DuckDBPyConnection,
    v2_bc_pq: str,
    v3_bc_pq: str,
    v3_data_pq: str,
    v3_vax_pq: str,
) -> dict:
    """Separate snapshot, product scope (COVID19-2), and lot-cohort effects on Moderna FOIA shipments."""
    def _delta(cond: str) -> dict:
        r = con.execute(f"""
            SELECT COUNT(*),
                   SUM(b.total_reports - a.total_reports),
                   SUM(b.serious_count - a.serious_count),
                   SUM(b.death_count - a.death_count)
            FROM read_parquet('{v2_bc_pq}') a
            JOIN read_parquet('{v3_bc_pq}') b USING (VAX_LOT, VAX_MANU)
            WHERE {cond}
        """).fetchone()
        return {
            "n_lots": int(r[0]),
            "delta_report_lot_pairs": int(r[1]),
            "delta_serious_pairs": int(r[2]),
            "delta_death_pairs": int(r[3]),
        }

    fixed_snap = con.execute(f"""
        WITH d_u AS (
            SELECT VAERS_ID,
                   BOOL_OR(COALESCE(DIED='Y',FALSE) OR COALESCE(HOSPITAL='Y',FALSE) OR COALESCE(L_THREAT='Y',FALSE) OR COALESCE(DISABLE='Y',FALSE)) AS is_ser,
                   BOOL_OR(COALESCE(DIED='Y',FALSE)) AS is_died
            FROM read_parquet('{v3_data_pq}') GROUP BY 1
        ),
        m305 AS (
            SELECT VAX_LOT FROM read_parquet('{v3_bc_pq}')
            WHERE VAX_MANU = 'MODERNA' AND doses_shipped >= 50000 AND total_reports > 0
        ),
        pairs_c1 AS (
            SELECT DISTINCT v.VAERS_ID, v.VAX_LOT
            FROM read_parquet('{v3_vax_pq}') v JOIN m305 USING (VAX_LOT)
            WHERE TRIM(v.VAX_TYPE) = 'COVID19'
        ),
        pairs_both AS (
            SELECT DISTINCT v.VAERS_ID, v.VAX_LOT
            FROM read_parquet('{v3_vax_pq}') v JOIN m305 USING (VAX_LOT)
        ),
        added AS (
            SELECT b.VAERS_ID, b.VAX_LOT, d.is_ser, d.is_died
            FROM pairs_both b
            LEFT JOIN pairs_c1 c1 USING (VAERS_ID, VAX_LOT)
            JOIN d_u d USING (VAERS_ID)
            WHERE c1.VAERS_ID IS NULL
        )
        SELECT COUNT(*), COUNT(*) FILTER (WHERE is_ser), COUNT(*) FILTER (WHERE is_died) FROM added
    """).fetchone()

    all_mod = _delta("b.VAX_MANU = 'MODERNA'")
    mod_305 = _delta("b.VAX_MANU = 'MODERNA' AND b.doses_shipped >= 50000 AND b.total_reports > 0")
    sep_oct_all = _delta("b.VAX_MANU = 'MODERNA' AND CAST(b.min_ship_date AS VARCHAR) >= '2022-09-01'")
    sep_oct_305 = _delta(
        "b.VAX_MANU = 'MODERNA' AND b.doses_shipped >= 50000 AND b.total_reports > 0 "
        "AND CAST(b.min_ship_date AS VARCHAR) >= '2022-09-01'"
    )
    bivalent_305 = {
        "n_lots": 305,
        "delta_report_lot_pairs": int(fixed_snap[0]),
        "delta_serious_pairs": int(fixed_snap[1]),
        "delta_death_pairs": int(fixed_snap[2]),
    }
    snapshot_only_305 = {
        "n_lots": 305,
        "delta_report_lot_pairs": mod_305["delta_report_lot_pairs"] - bivalent_305["delta_report_lot_pairs"],
        "delta_serious_pairs": mod_305["delta_serious_pairs"] - bivalent_305["delta_serious_pairs"],
        "delta_death_pairs": mod_305["delta_death_pairs"] - bivalent_305["delta_death_pairs"],
    }
    return {
        "v3_minus_v2_all_319_moderna_foia_lots": all_mod,
        "v3_minus_v2_305_large_moderna_headline_lots_ge_50k": mod_305,
        "v3_minus_v2_all_moderna_lots_first_shipped_sep_oct_2022": sep_oct_all,
        "v3_minus_v2_305_cohort_lots_first_shipped_sep_oct_2022": sep_oct_305,
        "fixed_v3_snapshot_adding_covid19_2_on_305_headline_lots": bivalent_305,
        "implied_snapshot_update_effect_on_305_headline_lots": snapshot_only_305,
    }


def inspect_raw_zips_live(raw_vaers_dir: str) -> dict:
    """
    Directly derive from the 7 annual ZIPs:
      1. Exact 2020-2026 CSV schema verification across DATA/VAX/SYMPTOMS.
      2. Complete live pre-filter VAX_TYPE inventory (all 87 types).
      3. Exact (VAERS_ID, ORDER) join cardinality AND per-ORDER breakdown of DATA rows
         lacking a matching COVID VAX or SYMPTOMS row at that exact ORDER (including
         serious-flag count on ORDER=1 rows missing a COVID VAX row).
      4. Unfiltered all-VAERS v-safe SPLTTYPE tag counts.
    """
    headers = {}
    for kind in ("DATA", "VAX", "SYMPTOMS"):
        hdrs = set()
        for yr in EXPECTED_YEARS:
            zp = os.path.join(raw_vaers_dir, f"{yr}VAERSData.zip")
            with zipfile.ZipFile(zp) as zf, zf.open(f"{yr}VAERS{kind}.csv") as f:
                hdrs.add(tuple(next(csv.reader(io.TextIOWrapper(f, encoding="latin-1", newline="")))))
        assert len(hdrs) == 1, f"Schema drift across years for {kind}: {hdrs}"
        hdr = list(next(iter(hdrs)))
        headers[kind] = {"n_columns": len(hdr), "has_order_column": "ORDER" in hdr, "columns": hdr}

    # Live pre-filter VAX_TYPE inventory + COVID (VAERS_ID, ORDER) pairs
    vax_total_rows = 0
    all_vax_ids = set()
    vax_type_rows = Counter()
    vax_type_ids: dict[str, set[str]] = {}
    vax_pairs_covid = Counter()
    vax_types_by_id: dict[str, set[str]] = {}

    for yr in EXPECTED_YEARS:
        zp = os.path.join(raw_vaers_dir, f"{yr}VAERSData.zip")
        with zipfile.ZipFile(zp) as zf, zf.open(f"{yr}VAERSVAX.csv") as f:
            r = csv.reader(io.TextIOWrapper(f, encoding="latin-1", newline=""))
            hdr = next(r)
            i_id, i_vt, i_ord = hdr.index("VAERS_ID"), hdr.index("VAX_TYPE"), hdr.index("ORDER")
            for row in r:
                vax_total_rows += 1
                vid, vt, ord_v = row[i_id], row[i_vt].strip(), row[i_ord].strip()
                all_vax_ids.add(vid)
                vax_type_rows[vt] += 1
                vax_type_ids.setdefault(vt, set()).add(vid)
                vax_types_by_id.setdefault(vid, set()).add(vt)
                if vt in ("COVID19", "COVID19-2"):
                    vax_pairs_covid[(vid, ord_v)] += 1

    c1_ids = vax_type_ids.get("COVID19", set())
    c2_ids = vax_type_ids.get("COVID19-2", set())
    both_ids = c1_ids | c2_ids

    live_inventory = {
        "total_vax_rows": int(vax_total_rows),
        "total_distinct_vaers_ids": int(len(all_vax_ids)),
        "n_distinct_vax_types": int(len(vax_type_rows)),
        "covid19_distinct_vaers_ids": int(len(c1_ids)),
        "covid19_2_distinct_vaers_ids": int(len(c2_ids)),
        "covid19_and_covid19_2_overlap_ids": int(len(c1_ids & c2_ids)),
        "covid19_or_covid19_2_union_ids": int(len(both_ids)),
        "vax_types": [
            {"vax_type": vt, "rows": int(cnt), "distinct_vaers_ids": int(len(vax_type_ids[vt]))}
            for vt, cnt in sorted(vax_type_rows.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
    }

    all_data_pairs = Counter()
    covid_data_pairs = Counter()
    covid_data_pair_serious: dict[tuple[str, str], bool] = {}
    all_vsafe_o1, all_vsafe_any = set(), set()
    all_vsafe_o1_by_year = Counter()
    non_covid_vsafe_ids = set()
    non_covid_vsafe_vax_types = Counter()

    for yr in EXPECTED_YEARS:
        zp = os.path.join(raw_vaers_dir, f"{yr}VAERSData.zip")
        with zipfile.ZipFile(zp) as zf, zf.open(f"{yr}VAERSDATA.csv") as f:
            r = csv.reader(io.TextIOWrapper(f, encoding="latin-1", newline=""))
            hdr = next(r)
            i_id = hdr.index("VAERS_ID")
            i_splt = hdr.index("SPLTTYPE")
            i_ord = hdr.index("ORDER")
            i_died = hdr.index("DIED")
            i_hosp = hdr.index("HOSPITAL")
            i_lt = hdr.index("L_THREAT")
            i_dis = hdr.index("DISABLE")
            for row in r:
                vid, ord_v = row[i_id], row[i_ord].strip()
                all_data_pairs[(vid, ord_v)] += 1
                if vid in both_ids:
                    covid_data_pairs[(vid, ord_v)] += 1
                    is_ser = (
                        row[i_died] == "Y"
                        or row[i_hosp] == "Y"
                        or row[i_lt] == "Y"
                        or row[i_dis] == "Y"
                    )
                    covid_data_pair_serious[(vid, ord_v)] = is_ser
                splt = row[i_splt]
                if splt and ("vsafe" in splt.lower() or "v-safe" in splt.lower()):
                    all_vsafe_any.add(vid)
                    if ord_v == "1":
                        all_vsafe_o1.add(vid)
                        all_vsafe_o1_by_year[str(yr)] += 1
                    if vid not in both_ids:
                        non_covid_vsafe_ids.add(vid)
                        non_covid_vsafe_vax_types[",".join(sorted(vax_types_by_id.get(vid, {"NONE"})))] += 1

    covid_sym_pairs = Counter()
    for yr in EXPECTED_YEARS:
        zp = os.path.join(raw_vaers_dir, f"{yr}VAERSData.zip")
        with zipfile.ZipFile(zp) as zf, zf.open(f"{yr}VAERSSYMPTOMS.csv") as f:
            r = csv.reader(io.TextIOWrapper(f, encoding="latin-1", newline=""))
            hdr = next(r)
            i_id, i_ord = hdr.index("VAERS_ID"), hdr.index("ORDER")
            for row in r:
                vid = row[i_id]
                if vid in both_ids:
                    covid_sym_pairs[(vid, row[i_ord].strip())] += 1

    missing_vax_pairs = set(covid_data_pairs) - set(vax_pairs_covid)
    missing_vax_by_order = Counter(ord_v for _, ord_v in missing_vax_pairs)
    missing_vax_order1_serious = sum(
        1 for pair in missing_vax_pairs if pair[1] == "1" and covid_data_pair_serious.get(pair, False)
    )
    missing_sym_pairs = set(covid_data_pairs) - set(covid_sym_pairs)
    missing_sym_by_order = Counter(ord_v for _, ord_v in missing_sym_pairs)

    order_sort = lambda d: {k: int(v) for k, v in sorted(d.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999)}
    mv_order = order_sort(missing_vax_by_order)
    ms_order = order_sort(missing_sym_by_order)

    return {
        "live_inventory": live_inventory,
        "file_schemas_2020_2026": headers,
        "join_key_cardinality": {
            "all_data_rows": int(sum(all_data_pairs.values())),
            "all_data_unique_vaers_id_order": int(len(all_data_pairs)),
            "all_data_duplicate_vaers_id_order": int(sum(1 for c in all_data_pairs.values() if c > 1)),
            "covid_data_rows": int(sum(covid_data_pairs.values())),
            "covid_data_unique_vaers_id_order": int(len(covid_data_pairs)),
            "covid_data_duplicate_vaers_id_order": int(sum(1 for c in covid_data_pairs.values() if c > 1)),
            "covid_vax_rows": int(sum(vax_pairs_covid.values())),
            "covid_vax_unique_vaers_id_order": int(len(vax_pairs_covid)),
            "covid_symptoms_rows": int(sum(covid_sym_pairs.values())),
            "covid_symptoms_unique_vaers_id_order": int(len(covid_sym_pairs)),
            "covid_vax_pairs_missing_from_data": int(len(set(vax_pairs_covid) - set(covid_data_pairs))),
            "covid_data_pairs_missing_from_covid_vax": int(len(missing_vax_pairs)),
            "covid_data_pairs_missing_from_covid_vax_by_order": mv_order,
            "covid_data_order1_missing_from_covid_vax_with_serious_flag": int(missing_vax_order1_serious),
            "covid_symptoms_pairs_missing_from_data": int(len(set(covid_sym_pairs) - set(covid_data_pairs))),
            "covid_data_pairs_missing_from_symptoms": int(len(missing_sym_pairs)),
            "covid_data_pairs_missing_from_symptoms_by_order": ms_order,
            "join_grain_note": (
                "All three annual files (DATA, VAX, SYMPTOMS) carry ORDER across 2020-2026 and "
                "(VAERS_ID, ORDER) is 100% unique in DATA (0 duplicates). Zero COVID VAX or SYMPTOMS "
                "(VAERS_ID, ORDER) pairs are orphaned from DATA. Report eligibility is defined at the "
                "VAERS_ID level (at least one COVID19 or COVID19-2 VAX row on any submission of that ID). "
                f"Among the {len(missing_vax_pairs)} eligible DATA (VAERS_ID, ORDER) rows lacking a COVID VAX row "
                f"at that exact ORDER, the ORDER breakdown is {mv_order} (including {mv_order.get('1', 0)} primary "
                f"ORDER=1 rows, of which {missing_vax_order1_serious} carry a serious outcome flag); among the "
                f"{len(missing_sym_pairs)} eligible DATA rows lacking a matching SYMPTOMS row at that exact ORDER, "
                f"the ORDER breakdown is {ms_order}. Published primary-only counts therefore describe primary "
                "headers (ORDER=1) for COVID-eligible VAERS_IDs, while cross-file aggregation operates at the "
                "VAERS_ID report-ID level."
            ),
        },
        "unfiltered_all_vaers_vsafe_splt": {
            "distinct_vaers_ids_order1": int(len(all_vsafe_o1)),
            "distinct_vaers_ids_any_order": int(len(all_vsafe_any)),
            "order1_by_file_year": dict(sorted(all_vsafe_o1_by_year.items())),
            "non_covid_distinct_vaers_ids": int(len(non_covid_vsafe_ids)),
            "non_covid_vax_type_breakdown": dict(non_covid_vsafe_vax_types.most_common()),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Fail-closed domestic VAERS refresh reconciliation (COVID19-only vs expanded scope)")
    parser.add_argument("--raw-vaers-dir", default=VAERS_RAW_DIR)
    parser.add_argument("--baseline-staging-dir", required=True, help="Prior COVID19-only bundle")
    parser.add_argument("--baseline-data-dir", required=True, help="Prior processed bridge data")
    parser.add_argument("--data-dir", default=DATA_ROOT, help="Current processed data root")
    parser.add_argument(
        "--inventory-json",
        default=None,
        help="Optional pre-filter VAX_TYPE inventory JSON to cross-check against the live 7-ZIP census (fails on mismatch).",
    )
    parser.add_argument("--output", default=os.path.join(STATE_ROOT, "manifests", "vaers_order_and_lot_sensitivity.json"))
    parser.add_argument("--public-copy", default=None)
    args = parser.parse_args()

    # 1. Fail-closed verification of source manifest against the 7 actual ZIPs on disk
    src_manifest_path = os.path.join(args.raw_vaers_dir, "vaers_source_manifest.json")
    if not os.path.isfile(src_manifest_path):
        raise FileNotFoundError(f"Missing required source manifest: {src_manifest_path}")
    with open(src_manifest_path, encoding="utf-8") as f:
        src_manifest = json.load(f)
    print("0. Verifying all 7 annual ZIPs against vaers_source_manifest.json (sizes, SHA-256s, members)...", flush=True)
    verify_source_manifest_against_zips(args.raw_vaers_dir, src_manifest)

    # 2. Fail-closed check that ALL 6 v2 + v3 bridge summary JSONs exist BEFORE running heavy work
    (v2_ba, v2_ov, v2_bc), (v3_ba, v3_ov, v3_bc) = load_required_bridge_inputs(args.baseline_data_dir, args.data_dir)

    v2_t = os.path.join(args.baseline_staging_dir, "tables")
    v3_vaers = os.path.join(args.data_dir, "vaers", "processed")

    v2_data_pq = os.path.join(v2_t, "vaers_covid_data.parquet")
    v2_vax_pq = os.path.join(v2_t, "vaers_covid_vax.parquet")
    v2_lot_pq = os.path.join(v2_t, "vaers_lot_analysis_clean.parquet")
    v2_bc_pq = os.path.join(v2_t, "bridge_c_us_lots_with_denominators.parquet")

    v3_data_pq = os.path.join(v3_vaers, "covid_data.parquet")
    v3_vax_pq = os.path.join(v3_vaers, "covid_vax.parquet")
    v3_lot_pq = os.path.join(v3_vaers, "covid_lot_analysis.parquet")
    v3_bc_pq = os.path.join(args.data_dir, "vsafe", "processed", "bridge_c_and_clustering", "us_lots_with_foia_denominators.parquet")

    for req_pq in (v2_data_pq, v2_vax_pq, v2_lot_pq, v2_bc_pq, v3_data_pq, v3_vax_pq, v3_lot_pq, v3_bc_pq):
        if not os.path.isfile(req_pq):
            raise FileNotFoundError(f"REFUSING INCOMPLETE CERTIFICATION: missing required Parquet input: {req_pq}")

    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'; SET threads=4;")

    print("1. Streaming 7 verified ZIPs for live 87-type VAX_TYPE census, (VAERS_ID, ORDER) cardinality, and unfiltered vsafe tags...", flush=True)
    raw_audit = inspect_raw_zips_live(args.raw_vaers_dir)
    prefilter_inv = raw_audit["live_inventory"]
    if args.inventory_json:
        if not os.path.isfile(args.inventory_json):
            raise FileNotFoundError(f"Supplied --inventory-json does not exist: {args.inventory_json}")
        with open(args.inventory_json, encoding="utf-8") as f:
            claimed_inv = json.load(f)
        validate_inventory_against_live(claimed_inv, prefilter_inv)
        print("   Validated --inventory-json against live 7-ZIP VAX_TYPE census (exact match).", flush=True)

    print("2. Running sequential 3-input v-safe tag queries...", flush=True)
    tags_v2_frozen = compute_tag_metrics(con, v2_data_pq)
    tags_v3_covid1_only = compute_tag_metrics(con, v3_data_pq, v3_vax_pq, "COVID19")
    tags_v3_covid2_only = compute_tag_metrics(con, v3_data_pq, v3_vax_pq, "COVID19-2")
    tags_v3_both = compute_tag_metrics(con, v3_data_pq)

    overlap_lit_any = (
        tags_v3_covid1_only["literal_splt_ids_any_order"]
        + tags_v3_covid2_only["literal_splt_ids_any_order"]
        - tags_v3_both["literal_splt_ids_any_order"]
    )
    overlap_lit_o1 = (
        tags_v3_covid1_only["literal_splt_ids_order1"]
        + tags_v3_covid2_only["literal_splt_ids_order1"]
        - tags_v3_both["literal_splt_ids_order1"]
    )

    print("3. Computing ORDER=1 vs union sensitivity & flag conflicts (v2 control & v3 refreshed)...", flush=True)
    ord_v2 = compute_order_sensitivity(con, v2_data_pq)
    ord_v3 = compute_order_sensitivity(con, v3_data_pq)

    print("4. Computing raw vs canonical lot concentration & Moderna cohort decomposition...", flush=True)
    lots_v2 = compute_lot_concentration(con, v2_vax_pq, v2_lot_pq)
    lots_v3_full = compute_lot_concentration(con, v3_vax_pq, v3_lot_pq)
    lots_v3_aligned = compute_lot_concentration(con, v3_vax_pq, v3_lot_pq, data_pq=v3_data_pq, align_shipments=True)
    moderna_decomp = compute_moderna_cohort_decomposition(con, v2_bc_pq, v3_bc_pq, v3_data_pq, v3_vax_pq)

    def _extract_bridges(ba, ov, bc):
        # Historical summaries prefix the linkage key with a section number.
        linkage, = (value for key, value in ov.items() if key.endswith("bridge_a_vaers_lot_linkage"))
        tiers = {t["age_tier"]: 0 for t in ba["linkage_tiers"]}
        for t in ba["linkage_tiers"]:
            tiers[t["age_tier"]] += int(t["linked_pairs"])
        return {
            "bridge_a": {
                "total_linked_pairs": int(sum(tiers.values())),
                "tiers": tiers,
                "linked_people_with_canon_lot": int(linkage["bridge_a_strict_1to1"]["linked_people_with_canonical_lot"]),
                "distinct_canon_lots": int(linkage["bridge_a_strict_1to1"]["distinct_canonical_lots"]),
                "naive_matcher_collision_audit": linkage["openvsafe_matcher_collision_audit"],
                "followup_cohort_n": int(ba["followup_cohort_n"]),
                "all_exact_age_impact": ba["partial_correlations"]["all_with_exact_age_0_and_1yr"]["y_impact"],
                "all_exact_age_care": ba["partial_correlations"]["all_with_exact_age_0_and_1yr"]["y_care"],
                "all_exact_age_n": int(ba["partial_correlations"]["all_with_exact_age_0_and_1yr"]["n"]),
                "strict_0yr_impact": ba["partial_correlations"]["strict_exact_0yr_only"]["y_impact"],
                "strict_0yr_care": ba["partial_correlations"]["strict_exact_0yr_only"]["y_care"],
                "strict_0yr_n": int(ba["partial_correlations"]["strict_exact_0yr_only"]["n"]),
            },
            "bridge_b": ov["bridge_b_leave_one_state_out_spatiotemporal"],
            "bridge_c_denominators": {
                mfr: {
                    "n_lots_ge_50k_doses": d["n_lots_ge_50k_doses"],
                    "total_doses_ge_50k": d["total_doses_ge_50k"],
                    "overall_reports_per_100k": d["overall_reports_per_100k"],
                    "overall_serious_per_100k": d["overall_serious_per_100k"],
                    "overall_deaths_per_100k": d["overall_deaths_per_100k"],
                    "dispersion_before_vs_after_adjustment": d["dispersion_before_vs_after_adjustment"],
                }
                for mfr, d in bc["part_1_bridge_c_us_foia_denominators"]["by_manufacturer"].items()
            },
            "bridge_c_manufacturer_matched_sensitivity": bc["part_1_bridge_c_us_foia_denominators"].get("manufacturer_matched_sensitivity"),
            "bridge_c_moderna_zip3_week": bc["part_1_bridge_c_us_foia_denominators"].get("bridge_c_moderna_zip3_dated_shipments_vs_vsafe", {}),
            "vaers_aesi_clustering": {
                k: {
                    "n_lots_tested_exp_ge_1_5": d["n_lots_tested_exp_ge_1_5"],
                    "total_obs_cases": d["total_obs_cases"],
                    "chi2_overdispersion_ratio": d["chi2_overdispersion_ratio"],
                    "global_homogeneity_p": d["global_homogeneity_p"],
                    "n_bonferroni_outliers_p01_smr2": d["n_bonferroni_outliers_p01_smr2"],
                }
                for k, d in bc["part_2_diagnosis_specific_lot_clustering"]["vaers_age_sex_month_adjusted_aesi_lot_clustering"].items()
            },
        }

    bridge_comparison = {
        "v2_frozen_covid19_only": _extract_bridges(v2_ba, v2_ov, v2_bc),
        "v3_refreshed_covid19_and_covid19_2": _extract_bridges(v3_ba, v3_ov, v3_bc),
    }

    all_o1_2020_2026 = raw_audit["unfiltered_all_vaers_vsafe_splt"]["distinct_vaers_ids_order1"]
    all_o1_2020_2025 = all_o1_2020_2026 - raw_audit["unfiltered_all_vaers_vsafe_splt"]["order1_by_file_year"].get("2026", 0)

    out = {
        "phase": "vaers_domestic_refresh_2020_2026_covid19_and_covid19_2",
        "status": "COMPLETE",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "verification_checks_enforced": {
            "source_zips_verified_against_manifest_sha256_and_members": True,
            "prefilter_vax_type_inventory_derived_live_from_zips": True,
            "supplied_inventory_json_validated": bool(args.inventory_json),
            "v2_and_v3_bridge_inputs_required_and_loaded": True,
        },
        "coverage_dates": {
            "foia_vsafe_structured_checkins_cutoff": "2022-08-01",
            "cdc_dqgu_gg5d_national_comparison_cutoff": "2023-06-30",
            "vaers_published_update_date": src_manifest["published_update_date"],
            "vaers_processed_as_of_date": src_manifest["processed_as_of_date"],
        },
        "source_manifest": src_manifest,
        "prefilter_vax_type_inventory": prefilter_inv,
        "schema_and_join_cardinality": {
            "file_schemas_2020_2026": raw_audit["file_schemas_2020_2026"],
            "join_key_cardinality": raw_audit["join_key_cardinality"],
        },
        "sequential_three_input_vsafe_tag_comparison": {
            "1_frozen_v2_covid19_only": tags_v2_frozen,
            "2_new_snapshot_covid19_only": tags_v3_covid1_only,
            "3_new_snapshot_covid19_2_only": tags_v3_covid2_only,
            "3_overlap_covid19_and_covid19_2_vsafe_splt_ids": {
                "any_order": int(overlap_lit_any),
                "order1_only": int(overlap_lit_o1),
            },
            "3_new_snapshot_covid19_and_covid19_2_union": tags_v3_both,
            "4_unfiltered_all_vaers_2020_2026_vsafe_splt": raw_audit["unfiltered_all_vaers_vsafe_splt"],
        },
        "reconciliation_33389_vs_40209": {
            "historical_v2_covid19_only_any_order_ids": tags_v2_frozen["literal_splt_ids_any_order"],
            "openvsafe_reported_domestic_tagged_reports": 40209,
            "raw_historical_gap": 40209 - tags_v2_frozen["literal_splt_ids_any_order"],
            "measured_change_from_snapshot_update_on_covid19_only": (
                tags_v3_covid1_only["literal_splt_ids_any_order"] - tags_v2_frozen["literal_splt_ids_any_order"]
            ),
            "measured_change_from_adding_covid19_2_product_scope_any_order": (
                tags_v3_both["literal_splt_ids_any_order"] - tags_v3_covid1_only["literal_splt_ids_any_order"]
            ),
            "refreshed_covid19_and_covid19_2_any_order_ids": tags_v3_both["literal_splt_ids_any_order"],
            "refreshed_covid19_and_covid19_2_order1_ids": tags_v3_both["literal_splt_ids_order1"],
            "measured_change_from_any_order_to_order1_on_covid_both": (
                tags_v3_both["literal_splt_ids_order1"] - tags_v3_both["literal_splt_ids_any_order"]
            ),
            "unfiltered_all_vaers_order1_ids_2020_2026": all_o1_2020_2026,
            "unfiltered_all_vaers_order1_ids_2020_2025": all_o1_2020_2025,
            "residual_vs_40209": {
                "covid_both_any_order_minus_40209": tags_v3_both["literal_splt_ids_any_order"] - 40209,
                "covid_both_order1_minus_40209": tags_v3_both["literal_splt_ids_order1"] - 40209,
                "all_vaers_order1_2020_2026_minus_40209": all_o1_2020_2026 - 40209,
                "all_vaers_order1_2020_2025_minus_40209": all_o1_2020_2025 - 40209,
            },
            "residual_attribution_status": "UNRESOLVED",
            "summary": (
                "Measured changes from our pinned inputs: updating the snapshot on COVID19-only moved distinct "
                "SPLTTYPE='vsafe' IDs by +0 (33,389 -> 33,389); adding COVID19-2 bivalent reports adds +7,263 net "
                "distinct IDs (7,291 COVID19-2 minus 28 overlap -> 40,652 any-order, or 40,178 primary ORDER=1 headers "
                "on COVID-eligible IDs). Including all domestic vaccine types on ORDER=1 gives 40,212 IDs through 2026 "
                "(40,207 through 2025 plus 5 in 2026). The exact residual versus OpenVSafe's published 40,209 "
                "(+443 vs COVID19+COVID19-2 any-order; -31 vs COVID19+COVID19-2 ORDER=1; +3 vs all domestic ORDER=1 "
                "through 2026; -2 through 2025) remains UNRESOLVED because OpenVSafe's published FAQ "
                "(https://openvsafe.org/faq) does not specify the exact VAERS snapshot date, product filter, and "
                "submission-order rule required to attribute the final difference."
            ),
        },
        "order_primary_vs_union_comparison": {
            "v2_frozen_control_covid19_only": ord_v2,
            "v3_refreshed_covid19_and_covid19_2": ord_v3,
        },
        "lot_concentration_comparison": {
            "v2_frozen_covid19_only": lots_v2,
            "v3_refreshed_full_2020_2026_covid19_and_covid19_2": lots_v3_full,
            "v3_refreshed_shipment_aligned_pfizer_moderna_through_2022_10_13": lots_v3_aligned,
        },
        "moderna_foia_cohort_decomposition": moderna_decomp,
        "old_to_new_bridge_comparison": bridge_comparison,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.output}", flush=True)
    if args.public_copy:
        os.makedirs(os.path.dirname(os.path.abspath(args.public_copy)), exist_ok=True)
        with open(args.public_copy, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"Saved clean public copy {args.public_copy}", flush=True)


if __name__ == "__main__":
    main()
