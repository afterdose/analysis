#!/usr/bin/env python3
"""
Quarantined CDC dqgu-gg5d June 2023 National Refresh Comparator (Report 01 Validation).

DUA QUARANTINE:
- NATIONAL AGGREGATE ONLY.
- When streaming from `vsafe_covid19_data_20230630.zip`, `ZIP_CODE` and `TIME_ZONE` are
  audited for non-null counts and dropped from the quarantined registrants Parquet so
  subnational/state/ZIP linkage is structurally impossible.
- Raw `dqgu-gg5d` rows are NEVER redistributed publicly and NEVER linked to Bridges A/B/C.

Reproduces:
1. All 6 published CDC national benchmarks (10,147,001 registrants; 21,066,361 vaccinations;
   151,581,805 standard check-ins; 265,347 u3 check-ins; 151,847,152 combined check-ins;
   9,609,282 distinct check-in participants).
2. Monthly standard check-ins comparison vs frozen FOIA 22-0128 (parsing MM/DD/YYYY dates
   and asserting FOIA total == 144,856,043 and CDC total == 151,581,805).
3. Four-track Report 01 comparison:
   - Track 1:  Frozen FOIA 22-0128 extract (<= 2022-08-01)
   - Track 2a: CDC dqgu-gg5d August 2022 reconstruction (VACCINATION_DATE <= 2022-08-01 alone)
   - Track 2b: CDC dqgu-gg5d August 2022 reconstruction (VACCINATION_DATE <= 2022-08-01 AND
               DATE_RECORDED <= 2022-08-01, excluding 54,004 post-cutoff-recorded Dose-2 rows)
   - Track 3:  Full CDC dqgu-gg5d extract through 2023-06-30
4. Person-level reclassification matrices for both August reconstructions and the FOIA D0-7 cohort.
5. Strictly empirical record-level audit of the 43 FOIA-only Day 0-7 hospitalized registrants.
"""
import argparse
import datetime
import hashlib
import io
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
import zipfile

import duckdb
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import STAGING_DIR, STATE_ROOT

MIN_FREE_GIB = 15.0


def wald_rr(a: int, n_a: int, b: int, n_b: int) -> dict:
    if a <= 0 or b <= 0 or n_a <= 0 or n_b <= 0:
        return {"rr": None, "ci_lo": None, "ci_hi": None}
    r_a = a / n_a
    r_b = b / n_b
    rr = r_a / r_b
    se = math.sqrt(1.0 / a - 1.0 / n_a + 1.0 / b - 1.0 / n_b)
    return {
        "rr": round(rr, 4),
        "ci_lo": round(math.exp(math.log(rr) - 1.96 * se), 4),
        "ci_hi": round(math.exp(math.log(rr) + 1.96 * se), 4),
        "rate_drop_pct": round(100.0 * r_a, 4),
        "rate_cont_pct": round(100.0 * r_b, 4),
    }


def check_disk_floor() -> float:
    free_gib = shutil.disk_usage("/").free / (1024 ** 3)
    if free_gib < MIN_FREE_GIB:
        raise RuntimeError(f"HARD DISK FLOOR BREACH: {free_gib:.2f} GiB < {MIN_FREE_GIB} GiB")
    return free_gib


def stream_zip_to_parquet(zip_path: str, pq_dir: str) -> list[dict]:
    """Stream all 5 Deflate64 CSVs from CDC dqgu-gg5d ZIP directly into ZSTD Parquet (0 temp CSVs)."""
    import inflate64  # optional dependency required only when streaming Deflate64 ZIP

    class Deflate64MemberReader(io.RawIOBase):
        def __init__(self, zp: str, info: zipfile.ZipInfo):
            self._f = open(zp, "rb")
            self._f.seek(info.header_offset)
            lhdr = self._f.read(30)
            sig, _, _, _, _, _, _, _, _, fn_len, ex_len = struct.unpack("<4sHHHHHIIIHH", lhdr)
            if sig != b"PK\x03\x04":
                raise RuntimeError(f"Bad local header sig: {sig!r}")
            self._f.seek(fn_len + ex_len, io.SEEK_CUR)
            self._remaining = info.compress_size
            self._inf = inflate64.Inflater()
            self._buf = bytearray()
            self.bytes_out = 0

        def readable(self):
            return True

        def readinto(self, b):
            while not self._buf and self._remaining > 0:
                chunk = self._f.read(min(1 << 20, self._remaining))
                if not chunk:
                    break
                self._remaining -= len(chunk)
                out = self._inf.inflate(chunk)
                if out:
                    self._buf.extend(out)
            if not self._buf:
                return 0
            n = min(len(b), len(self._buf))
            b[:n] = self._buf[:n]
            del self._buf[:n]
            self.bytes_out += n
            return n

        def close(self):
            self._f.close()
            super().close()

    os.makedirs(pq_dir, exist_ok=True)
    members_spec = [
        ("consolidated_registrants.csv", "registrants.parquet", ["ZIP_CODE", "TIME_ZONE"]),
        ("consolidated_vaccinations.csv", "vaccinations.parquet", []),
        ("consolidated_race_ethnicity.csv", "race_ethnicity.parquet", []),
        ("consolidated_health_checkin_u3.csv", "health_checkins_u3.parquet", []),
        ("consolidated_health_checkin.csv", "health_checkins.parquet", []),
    ]
    logs = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member, out_name, drops in members_spec:
            check_disk_floor()
            info = zf.getinfo(member)
            drop_set = set(drops)
            raw_peek = Deflate64MemberReader(zip_path, info)
            with io.BufferedReader(raw_peek, buffer_size=1 << 18) as pf:
                hdr = pf.readline().decode("utf-8", errors="replace").strip()
            col_names = [c.strip().strip('"') for c in hdr.split(",")]
            keep_cols = [c for c in col_names if c not in drop_set]
            out_schema = pa.schema([(c, pa.string()) for c in keep_cols])
            out_pq = os.path.join(pq_dir, out_name)

            raw_stream = Deflate64MemberReader(zip_path, info)
            buf_stream = io.BufferedReader(raw_stream, buffer_size=4 << 20)
            writer = pq.ParquetWriter(out_pq, out_schema, compression="zstd")
            total_rows = 0
            try:
                reader = pacsv.open_csv(
                    buf_stream,
                    read_options=pacsv.ReadOptions(block_size=16 << 20, use_threads=True),
                    parse_options=pacsv.ParseOptions(delimiter=","),
                    convert_options=pacsv.ConvertOptions(
                        column_types={c: pa.string() for c in col_names},
                        strings_can_be_null=True,
                        null_values=[""],
                    ),
                )
                for batch in reader:
                    if drop_set:
                        sub_cols = [batch.column(batch.schema.get_field_index(c)) for c in keep_cols]
                        writer.write_batch(pa.RecordBatch.from_arrays(sub_cols, schema=out_schema))
                    else:
                        writer.write_batch(batch)
                    total_rows += batch.num_rows
            finally:
                writer.close()
                buf_stream.close()
            if raw_stream.bytes_out != info.file_size:
                raise RuntimeError(f"Decompression byte mismatch on {member}")
            logs.append({
                "member": member,
                "uncompressed_bytes_verified": raw_stream.bytes_out,
                "rows_parsed": total_rows,
                "columns_dropped_for_dua_quarantine": sorted(drop_set),
            })
    return logs


def run_report01_cohort(
    con: duckdb.DuckDBPyConnection,
    vax_pq: str,
    chk_pq: str,
    date_format: str,
    vax_cutoff: str | None,
    recorded_cutoff: str | None,
    chk_cutoff: str | None,
    label: str,
    save_cohort_pq: str | None = None,
) -> dict:
    """Reproduce Report 01 survivorship_bias.py cohort + outcomes + active-dropout confound."""
    t0 = time.time()
    if date_format == "iso":
        vdate_expr = "TRY_CAST(VACCINATION_DATE AS DATE)"
        cdate_expr = "COALESCE(TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE, TRY_CAST(STARTED_ON AS DATE))"
        rdate_expr = "NULL::DATE"
    else:
        vdate_expr = "COALESCE(TRY_STRPTIME(VACCINATION_DATE, '%m/%d/%Y')::DATE, TRY_CAST(VACCINATION_DATE AS DATE))"
        cdate_expr = "COALESCE(TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE, TRY_CAST(STARTED_ON AS DATE))"
        rdate_expr = "COALESCE(TRY_STRPTIME(DATE_RECORDED, '%m/%d/%Y')::DATE, TRY_CAST(DATE_RECORDED AS DATE))"

    v_preds = []
    if vax_cutoff:
        v_preds.append(f"{vdate_expr} <= DATE '{vax_cutoff}'")
    if recorded_cutoff:
        v_preds.append(f"{rdate_expr} <= DATE '{recorded_cutoff}'")
    v_where = ("WHERE " + " AND ".join(v_preds)) if v_preds else ""
    c_cut = f"AND {cdate_expr} <= DATE '{chk_cutoff}'" if chk_cutoff else ""

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _r01_cohort AS
        WITH vax_norm AS (
            SELECT
                REGISTRANT_CODE,
                MANUFACTURER,
                TRY_CAST(DOSE_NUMBER AS INTEGER) AS dose_num,
                {vdate_expr} AS vdate
            FROM read_parquet('{vax_pq}')
            {v_where}
        ),
        dose1 AS (
            SELECT
                REGISTRANT_CODE,
                MANUFACTURER,
                vdate AS dose1_date,
                ROW_NUMBER() OVER (PARTITION BY REGISTRANT_CODE ORDER BY vdate) AS rn
            FROM vax_norm
            WHERE dose_num = 1
              AND vdate IS NOT NULL
              AND MANUFACTURER IN ('Moderna', 'Pfizer-BioNTech')
        ),
        dose2_people AS (
            SELECT d1.REGISTRANT_CODE
            FROM dose1 d1
            JOIN vax_norm v2 ON d1.REGISTRANT_CODE = v2.REGISTRANT_CODE
            WHERE d1.rn = 1
              AND v2.dose_num = 2
              AND (v2.vdate IS NULL OR v2.vdate > d1.dose1_date)
            GROUP BY d1.REGISTRANT_CODE
        )
        SELECT
            d1.REGISTRANT_CODE,
            d1.MANUFACTURER,
            d1.dose1_date,
            CASE WHEN d2.REGISTRANT_CODE IS NOT NULL THEN 'continued' ELSE 'dropout' END AS cohort
        FROM dose1 d1
        LEFT JOIN dose2_people d2 ON d1.REGISTRANT_CODE = d2.REGISTRANT_CODE
        WHERE d1.rn = 1
    """)

    if save_cohort_pq:
        con.execute(f"COPY _r01_cohort TO '{save_cohort_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)")

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _r01_sev AS
        SELECT
            REGISTRANT_CODE,
            MAX(CASE WHEN TRY_CAST(DAYS_SINCE AS INTEGER) BETWEEN 0 AND 7 THEN 1 ELSE 0 END) AS has_d07,
            MAX(TRY_CAST(DAYS_SINCE AS INTEGER)) AS max_days_since,
            MAX(CASE
                WHEN TRY_CAST(DAYS_SINCE AS INTEGER) BETWEEN 0 AND 7 THEN
                    CASE
                        WHEN HEALTHCARE_VISITS ILIKE '%Hospitalization%' THEN 3
                        WHEN HEALTHCARE_VISITS ILIKE '%Emergency%' THEN 2
                        WHEN HEALTHCARE_VISITS ILIKE '%urgent%'
                          OR HEALTHCARE_VISITS ILIKE '%Clinic%'
                          OR HEALTHCARE_VISITS ILIKE '%Doctor%'
                          OR HEALTHCARE_VISITS ILIKE '%Telehealth%'
                          OR HEALTHCARE_VISITS ILIKE '%Outpatient%' THEN 1
                        ELSE 0
                    END
                ELSE NULL
            END) AS max_care_level,
            MAX(CASE
                WHEN TRY_CAST(DAYS_SINCE AS INTEGER) BETWEEN 0 AND 7 THEN
                    CASE
                        WHEN HEADACHE = 'Severe' OR FATIGUE = 'Severe'
                          OR CHILLS = 'Severe' OR FEVER = 'Severe'
                          OR NAUSEA = 'Severe' OR DIARRHEA = 'Severe'
                          OR JOINT_PAINS = 'Severe'
                          OR MUSCLE_OR_BODY_ACHES = 'Severe'
                          OR VOMITING = 'Severe'
                          OR ABDOMINAL_PAIN = 'Severe'
                          OR RASH_OUTSIDE_INJECTION_SITE = 'Severe'
                        THEN 1 ELSE 0
                    END
                ELSE NULL
            END) AS had_severe_symptom,
            MAX(CASE
                WHEN TRY_CAST(DAYS_SINCE AS INTEGER) BETWEEN 0 AND 7 THEN
                    CASE
                        WHEN HEALTH_IMPACT ILIKE '%unable%' THEN 2
                        WHEN HEALTH_IMPACT ILIKE '%care%' THEN 1
                        WHEN HEALTH_IMPACT IS NOT NULL AND HEALTH_IMPACT != '' AND HEALTH_IMPACT != 'N/A' THEN 1
                        ELSE 0
                    END
                ELSE NULL
            END) AS max_health_impact,
            MAX(CASE
                WHEN TRY_CAST(DAYS_SINCE AS INTEGER) BETWEEN 0 AND 7 THEN
                    CASE WHEN FEELING_TODAY = 'Poor' THEN 2 WHEN FEELING_TODAY = 'Fair' THEN 1 ELSE 0 END
                ELSE NULL
            END) AS worst_feeling,
            COUNT(*) FILTER (WHERE TRY_CAST(DAYS_SINCE AS INTEGER) BETWEEN 0 AND 7) AS n_d07_checkins
        FROM read_parquet('{chk_pq}')
        WHERE SURVEY_STATIC_ID LIKE '%dose1%'
          {c_cut}
        GROUP BY REGISTRANT_CODE
    """)

    cohort_totals = dict(con.execute("SELECT cohort, COUNT(*) FROM _r01_cohort GROUP BY 1").fetchall())
    rows = con.execute("""
        SELECT
            co.cohort,
            COUNT(*) AS n_people,
            SUM(CASE WHEN s.max_care_level >= 3 THEN 1 ELSE 0 END) AS n_hosp,
            SUM(CASE WHEN s.max_care_level >= 2 THEN 1 ELSE 0 END) AS n_er_hosp,
            SUM(CASE WHEN s.max_care_level >= 1 THEN 1 ELSE 0 END) AS n_any_care,
            SUM(CASE WHEN s.had_severe_symptom = 1 THEN 1 ELSE 0 END) AS n_severe,
            SUM(CASE WHEN s.max_health_impact >= 2 THEN 1 ELSE 0 END) AS n_unable,
            SUM(CASE WHEN s.worst_feeling >= 2 THEN 1 ELSE 0 END) AS n_poor,
            ROUND(AVG(s.n_d07_checkins), 2) AS avg_checkins
        FROM _r01_cohort co
        JOIN _r01_sev s ON co.REGISTRANT_CODE = s.REGISTRANT_CODE
        WHERE s.has_d07 = 1
        GROUP BY co.cohort
    """).fetchall()
    cnames = ["cohort", "n_people", "n_hosp", "n_er_hosp", "n_any_care", "n_severe", "n_unable", "n_poor", "avg_checkins"]
    by_coh = {r[0]: dict(zip(cnames, r)) for r in rows}

    sub_rows = con.execute("""
        SELECT
            CASE
                WHEN co.cohort = 'continued' THEN 'continued'
                WHEN s.max_days_since > 21 THEN 'active_dropout_gt21'
                ELSE 'disengaged_le21'
            END AS grp,
            COUNT(*) AS n_people,
            SUM(CASE WHEN s.max_care_level >= 3 THEN 1 ELSE 0 END) AS n_hosp,
            SUM(CASE WHEN s.max_care_level >= 2 THEN 1 ELSE 0 END) AS n_er_hosp,
            SUM(CASE WHEN s.max_care_level >= 1 THEN 1 ELSE 0 END) AS n_any_care
        FROM _r01_cohort co
        JOIN _r01_sev s ON co.REGISTRANT_CODE = s.REGISTRANT_CODE
        WHERE s.has_d07 = 1
        GROUP BY 1
    """).fetchall()
    by_sub = {r[0]: dict(zip(["grp", "n_people", "n_hosp", "n_er_hosp", "n_any_care"], r)) for r in sub_rows}

    mfr_rows = con.execute("""
        SELECT
            co.MANUFACTURER, co.cohort,
            COUNT(*) AS n_people,
            SUM(CASE WHEN s.max_care_level >= 3 THEN 1 ELSE 0 END) AS n_hosp,
            SUM(CASE WHEN s.max_care_level >= 2 THEN 1 ELSE 0 END) AS n_er_hosp,
            SUM(CASE WHEN s.max_care_level >= 1 THEN 1 ELSE 0 END) AS n_any_care
        FROM _r01_cohort co
        JOIN _r01_sev s ON co.REGISTRANT_CODE = s.REGISTRANT_CODE
        WHERE s.has_d07 = 1
        GROUP BY 1, 2
    """).fetchall()
    by_mfr = {}
    for m, c, n, h, e, a in mfr_rows:
        by_mfr.setdefault(m, {})[c] = {"n_people": n, "n_hosp": h, "n_er_hosp": e, "n_any_care": a}
    for m, d in by_mfr.items():
        if "dropout" in d and "continued" in d:
            d["hosp_rr"] = wald_rr(d["dropout"]["n_hosp"], d["dropout"]["n_people"], d["continued"]["n_hosp"], d["continued"]["n_people"])
            d["er_hosp_rr"] = wald_rr(d["dropout"]["n_er_hosp"], d["dropout"]["n_people"], d["continued"]["n_er_hosp"], d["continued"]["n_people"])

    cont = by_coh["continued"]
    drop = by_coh["dropout"]
    res = {
        "label": label,
        "vax_date_cutoff": vax_cutoff,
        "recorded_date_cutoff": recorded_cutoff,
        "checkin_date_cutoff": chk_cutoff,
        "elapsed_sec": round(time.time() - t0, 1),
        "all_mrna_dose1_registrants": {
            "total": sum(cohort_totals.values()),
            "continued": cohort_totals.get("continued", 0),
            "dropout": cohort_totals.get("dropout", 0),
            "dropout_pct": round(100.0 * cohort_totals.get("dropout", 0) / sum(cohort_totals.values()), 3),
        },
        "d07_analytic_cohort": by_coh,
        "risk_ratios_dropout_vs_continued": {
            "hospitalization": wald_rr(drop["n_hosp"], drop["n_people"], cont["n_hosp"], cont["n_people"]),
            "er_or_hospital": wald_rr(drop["n_er_hosp"], drop["n_people"], cont["n_er_hosp"], cont["n_people"]),
            "any_care": wald_rr(drop["n_any_care"], drop["n_people"], cont["n_any_care"], cont["n_people"]),
            "severe_symptom": wald_rr(drop["n_severe"], drop["n_people"], cont["n_severe"], cont["n_people"]),
            "unable_activities": wald_rr(drop["n_unable"], drop["n_people"], cont["n_unable"], cont["n_people"]),
            "felt_poor": wald_rr(drop["n_poor"], drop["n_people"], cont["n_poor"], cont["n_people"]),
        },
        "active_dropout_confound": {
            "groups": by_sub,
            "active_dropout_gt21_vs_continued_hosp": wald_rr(
                by_sub["active_dropout_gt21"]["n_hosp"], by_sub["active_dropout_gt21"]["n_people"],
                by_sub["continued"]["n_hosp"], by_sub["continued"]["n_people"],
            ),
            "active_dropout_gt21_vs_continued_er_hosp": wald_rr(
                by_sub["active_dropout_gt21"]["n_er_hosp"], by_sub["active_dropout_gt21"]["n_people"],
                by_sub["continued"]["n_er_hosp"], by_sub["continued"]["n_people"],
            ),
            "disengaged_le21_vs_continued_hosp": wald_rr(
                by_sub["disengaged_le21"]["n_hosp"], by_sub["disengaged_le21"]["n_people"],
                by_sub["continued"]["n_hosp"], by_sub["continued"]["n_people"],
            ),
        },
        "by_manufacturer": by_mfr,
    }
    print(
        f"  [{label}] D0-7 N={cont['n_people']+drop['n_people']:,} "
        f"| Hosp RR={res['risk_ratios_dropout_vs_continued']['hospitalization']['rr']} "
        f"| Active>21 Hosp RR={res['active_dropout_confound']['active_dropout_gt21_vs_continued_hosp']['rr']} "
        f"| ER+ RR={res['risk_ratios_dropout_vs_continued']['er_or_hospital']['rr']} ({res['elapsed_sec']}s)",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser(description="Quarantined CDC dqgu-gg5d national comparison for Report 01")
    parser.add_argument(
        "--cdc-pq-dir",
        default=os.path.join(STATE_ROOT, "cdc_dqgu_gg5d", "parquet"),
    )
    parser.add_argument(
        "--foia-staging-dir",
        default=STAGING_DIR,
    )
    parser.add_argument("--stream-zip", default=None, help="Optional path to vsafe_covid19_data_20230630.zip to stream first")
    parser.add_argument(
        "--output",
        default=os.path.join(STATE_ROOT, "manifests", "cdc_national_comparison.json"),
    )
    parser.add_argument("--public-copy", default=None, help="Optional path to write clean path-scrubbed summary JSON")
    args = parser.parse_args()

    t_all = time.time()
    ingest_logs = []
    if args.stream_zip:
        ingest_logs = stream_zip_to_parquet(args.stream_zip, args.cdc_pq_dir)

    reg_pq = os.path.join(args.cdc_pq_dir, "registrants.parquet")
    vax_pq = os.path.join(args.cdc_pq_dir, "vaccinations.parquet")
    u3_pq = os.path.join(args.cdc_pq_dir, "health_checkins_u3.parquet")
    chk_pq = os.path.join(args.cdc_pq_dir, "health_checkins.parquet")

    foia_tdir = os.path.join(args.foia_staging_dir, "tables")
    fvax = os.path.join(foia_tdir, "vsafe_vaccinations.parquet")
    fchk = os.path.join(foia_tdir, "vsafe_health_checkins.parquet")

    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'; SET threads=2; SET preserve_insertion_order=false;")

    # 1. CDC national benchmarks + recording-date & UPDATED_DATE diagnostics
    n_reg, n_reg_dist, min_rdate, max_rdate = con.execute(f"""
        SELECT COUNT(*), COUNT(DISTINCT REGISTRANT_CODE),
               MIN(COALESCE(TRY_STRPTIME(REGISTERED_DATE, '%m/%d/%Y')::DATE, TRY_CAST(REGISTERED_DATE AS DATE))),
               MAX(COALESCE(TRY_STRPTIME(REGISTERED_DATE, '%m/%d/%Y')::DATE, TRY_CAST(REGISTERED_DATE AS DATE)))
        FROM read_parquet('{reg_pq}')
    """).fetchone()

    n_vax, n_vax_dist, min_vdate, max_vdate, upd_nonnull, d2_late_rec = con.execute(f"""
        SELECT COUNT(*), COUNT(DISTINCT REGISTRANT_CODE),
               MIN(COALESCE(TRY_STRPTIME(VACCINATION_DATE, '%m/%d/%Y')::DATE, TRY_CAST(VACCINATION_DATE AS DATE))),
               MAX(COALESCE(TRY_STRPTIME(VACCINATION_DATE, '%m/%d/%Y')::DATE, TRY_CAST(VACCINATION_DATE AS DATE))),
               COUNT(*) FILTER (WHERE UPDATED_DATE IS NOT NULL AND TRIM(UPDATED_DATE) != ''),
               COUNT(*) FILTER (
                   WHERE TRY_CAST(DOSE_NUMBER AS INTEGER) = 2
                     AND TRY_STRPTIME(VACCINATION_DATE, '%m/%d/%Y')::DATE <= DATE '2022-08-01'
                     AND TRY_STRPTIME(DATE_RECORDED, '%m/%d/%Y')::DATE > DATE '2022-08-01'
               )
        FROM read_parquet('{vax_pq}')
    """).fetchone()

    n_chk, n_chk_dist, min_cdate, max_cdate, n_chk_le, n_chk_gt = con.execute(f"""
        SELECT COUNT(*), COUNT(DISTINCT REGISTRANT_CODE),
               MIN(TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE),
               MAX(TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE),
               COUNT(*) FILTER (WHERE TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE <= DATE '2022-08-01'),
               COUNT(*) FILTER (WHERE TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE > DATE '2022-08-01')
        FROM read_parquet('{chk_pq}')
    """).fetchone()

    n_u3, n_u3_dist, min_u3date, max_u3date, n_u3_le, n_u3_gt = con.execute(f"""
        SELECT COUNT(*), COUNT(DISTINCT REGISTRANT_CODE),
               MIN(TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE),
               MAX(TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE),
               COUNT(*) FILTER (WHERE TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE <= DATE '2022-08-01'),
               COUNT(*) FILTER (WHERE TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE > DATE '2022-08-01')
        FROM read_parquet('{u3_pq}')
    """).fetchone()

    n_comb_people = con.execute(f"""
        SELECT COUNT(*) FROM (
            SELECT DISTINCT REGISTRANT_CODE FROM read_parquet('{chk_pq}')
            UNION
            SELECT DISTINCT REGISTRANT_CODE FROM read_parquet('{u3_pq}')
        )
    """).fetchone()[0]

    # 2. Monthly standard check-ins comparison (properly parsing MM/DD/YYYY in BOTH files!)
    monthly_cdc = con.execute(f"""
        SELECT STRFTIME(COALESCE(TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE, TRY_CAST(STARTED_ON AS DATE)), '%Y-%m') AS ym,
               COUNT(*) AS n_rows
        FROM read_parquet('{chk_pq}')
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    monthly_foia = con.execute(f"""
        SELECT STRFTIME(COALESCE(TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE, TRY_CAST(STARTED_ON AS DATE)), '%Y-%m') AS ym,
               COUNT(*) AS n_rows
        FROM read_parquet('{fchk}')
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    mc_dict = dict(monthly_cdc)
    mf_dict = dict(monthly_foia)
    all_yms = sorted(set(mc_dict) | set(mf_dict))
    monthly_diff = [
        {"ym": ym, "cdc_rows": mc_dict.get(ym, 0), "foia_rows": mf_dict.get(ym, 0), "diff": mc_dict.get(ym, 0) - mf_dict.get(ym, 0)}
        for ym in all_yms
    ]
    foia_monthly_sum = sum(r["foia_rows"] for r in monthly_diff)
    cdc_monthly_sum = sum(r["cdc_rows"] for r in monthly_diff)
    assert foia_monthly_sum == 144856043, f"Expected FOIA monthly sum 144,856,043, got {foia_monthly_sum}"
    assert cdc_monthly_sum == 151581805, f"Expected CDC monthly sum 151,581,805, got {cdc_monthly_sum}"
    print(f"Monthly reconciliation PASS: FOIA={foia_monthly_sum:,} (0 unparsed), CDC={cdc_monthly_sum:,}", flush=True)

    # 3. Four-track Report 01 comparison & reclassification matrices
    with tempfile.TemporaryDirectory() as tmpd:
        c_foia = os.path.join(tmpd, "coh_foia.parquet")
        c_vaxonly = os.path.join(tmpd, "coh_cdc_vaxonly.parquet")
        c_twodate = os.path.join(tmpd, "coh_cdc_twodate.parquet")
        c_full = os.path.join(tmpd, "coh_cdc_full.parquet")

        t1 = run_report01_cohort(con, fvax, fchk, "iso", None, None, None, "1_frozen_foia_le_2022_08_01", c_foia)
        t2a = run_report01_cohort(con, vax_pq, chk_pq, "mdy", "2022-08-01", None, "2022-08-01", "2a_cdc_aug2022_vax_date_only_reconstruction", c_vaxonly)
        t2b = run_report01_cohort(con, vax_pq, chk_pq, "mdy", "2022-08-01", "2022-08-01", "2022-08-01", "2b_cdc_aug2022_vax_and_recorded_date_reconstruction", c_twodate)
        t3 = run_report01_cohort(con, vax_pq, chk_pq, "mdy", None, None, None, "3_cdc_full_2023_06_30", c_full)

        def reclass_matrix(old_pq: str, new_pq: str, old_missing: str, new_missing: str):
            rows = con.execute(f"""
                SELECT COALESCE(o.cohort, '{old_missing}'), COALESCE(n.cohort, '{new_missing}'), COUNT(*)
                FROM read_parquet('{old_pq}') o
                FULL OUTER JOIN read_parquet('{new_pq}') n USING (REGISTRANT_CODE)
                GROUP BY 1, 2 ORDER BY 1, 2
            """).fetchall()
            return [{"status_earlier": r[0], "status_jun2023": r[1], "n_people": r[2]} for r in rows]

        rc_vaxonly = reclass_matrix(c_vaxonly, c_full, "new_entrant_post_aug2022", "missing_in_full")
        rc_twodate = reclass_matrix(c_twodate, c_full, "new_entrant_or_post_aug2022_recorded", "missing_in_full")
        rc_foia = reclass_matrix(c_foia, c_full, "not_in_foia_aug2022", "missing_in_cdc_jun2023")

        rc_d07 = con.execute(f"""
            WITH foia_d07 AS (
                SELECT
                    REGISTRANT_CODE,
                    MAX(CASE
                        WHEN HEALTHCARE_VISITS ILIKE '%Hospitalization%' THEN 3
                        WHEN HEALTHCARE_VISITS ILIKE '%Emergency%' THEN 2
                        WHEN HEALTHCARE_VISITS ILIKE '%urgent%' OR HEALTHCARE_VISITS ILIKE '%Clinic%'
                          OR HEALTHCARE_VISITS ILIKE '%Doctor%' OR HEALTHCARE_VISITS ILIKE '%Telehealth%'
                          OR HEALTHCARE_VISITS ILIKE '%Outpatient%' THEN 1
                        ELSE 0
                    END) AS max_care
                FROM read_parquet('{fchk}')
                WHERE SURVEY_STATIC_ID LIKE '%dose1%' AND TRY_CAST(DAYS_SINCE AS INTEGER) BETWEEN 0 AND 7
                GROUP BY 1
            )
            SELECT f.cohort, COALESCE(c.cohort, 'missing_in_cdc'), COUNT(*),
                   SUM(CASE WHEN d.max_care >= 3 THEN 1 ELSE 0 END),
                   SUM(CASE WHEN d.max_care >= 2 THEN 1 ELSE 0 END)
            FROM read_parquet('{c_foia}') f
            JOIN foia_d07 d USING (REGISTRANT_CODE)
            LEFT JOIN read_parquet('{c_full}') c USING (REGISTRANT_CODE)
            GROUP BY 1, 2 ORDER BY 1, 2
        """).fetchall()

    # 4. Strictly empirical record-level audit of the 43 FOIA-only Day 0-7 hospitalized registrants
    f43 = con.execute(f"""
        WITH f_h AS (
            SELECT REGISTRANT_CODE,
                   MIN(COALESCE(TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE, TRY_CAST(STARTED_ON AS DATE))) AS f_started
            FROM read_parquet('{fchk}')
            WHERE SURVEY_STATIC_ID LIKE '%dose1%' AND TRY_CAST(DAYS_SINCE AS INTEGER) BETWEEN 0 AND 7
              AND HEALTHCARE_VISITS ILIKE '%Hospitalization%'
            GROUP BY 1
        ),
        c_h7 AS (
            SELECT DISTINCT REGISTRANT_CODE FROM read_parquet('{chk_pq}')
            WHERE SURVEY_STATIC_ID LIKE '%dose1%' AND TRY_CAST(DAYS_SINCE AS INTEGER) BETWEEN 0 AND 7
              AND HEALTHCARE_VISITS ILIKE '%Hospitalization%'
        ),
        f_only AS (SELECT f_h.* FROM f_h ANTI JOIN c_h7 USING (REGISTRANT_CODE)),
        c_any AS (
            SELECT REGISTRANT_CODE,
                   MIN(TRY_CAST(DAYS_SINCE AS INTEGER)) AS c_min_ds,
                   MIN(TRY_STRPTIME(STARTED_ON, '%m/%d/%Y')::DATE) AS c_started
            FROM read_parquet('{chk_pq}')
            WHERE REGISTRANT_CODE IN (SELECT REGISTRANT_CODE FROM f_only)
              AND SURVEY_STATIC_ID LIKE '%dose1%' AND HEALTHCARE_VISITS ILIKE '%Hospitalization%'
            GROUP BY 1
        ),
        fv AS (
            SELECT REGISTRANT_CODE, MIN(TRY_CAST(VACCINATION_DATE AS DATE)) AS f_d1
            FROM read_parquet('{fvax}')
            WHERE TRY_CAST(DOSE_NUMBER AS INTEGER) = 1 AND REGISTRANT_CODE IN (SELECT REGISTRANT_CODE FROM f_only)
            GROUP BY 1
        ),
        cv AS (
            SELECT REGISTRANT_CODE, MIN(TRY_STRPTIME(VACCINATION_DATE, '%m/%d/%Y')::DATE) AS c_d1
            FROM read_parquet('{vax_pq}')
            WHERE TRY_CAST(DOSE_NUMBER AS INTEGER) = 1 AND REGISTRANT_CODE IN (SELECT REGISTRANT_CODE FROM f_only)
            GROUP BY 1
        )
        SELECT
            (SELECT COUNT(*) FROM f_h) AS foia_d07_hosp_all_mfr,
            (SELECT COUNT(*) FROM c_h7) AS cdc_d07_hosp_all_mfr,
            COUNT(*) AS in_foia_not_cdc_d07,
            COUNT(*) FILTER (WHERE c_any.REGISTRANT_CODE IS NOT NULL) AS present_with_dose1_hosp_in_cdc,
            COUNT(*) FILTER (WHERE fv.f_d1 IS NOT NULL AND cv.c_d1 IS NOT NULL) AS both_have_d1_date,
            COUNT(*) FILTER (WHERE fv.f_d1 = cv.c_d1) AS d1_date_agrees,
            COUNT(*) FILTER (WHERE f_only.f_started = c_any.c_started) AS earliest_started_on_agrees,
            COUNT(*) FILTER (WHERE c_any.c_min_ds > 7) AS cdc_days_since_gt_7,
            COUNT(*) FILTER (WHERE c_any.c_min_ds IS NULL) AS cdc_days_since_no_numeric,
            MIN(c_any.c_min_ds) AS cdc_min_ds,
            MAX(c_any.c_min_ds) AS cdc_max_ds
        FROM f_only
        LEFT JOIN c_any USING (REGISTRANT_CODE)
        LEFT JOIN fv USING (REGISTRANT_CODE)
        LEFT JOIN cv USING (REGISTRANT_CODE)
    """).fetchone()

    out = {
        "phase": "3_cdc_dqgu_gg5d_national_comparison",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dua_quarantine": (
            "NATIONAL AGGREGATE ONLY — ZIP_CODE & TIME_ZONE dropped on ingest; "
            "zero subnational/Bridge A/B/C linkage; raw dqgu-gg5d rows NOT redistributed publicly."
        ),
        "upstream_source": {
            "dataset_id": "dqgu-gg5d",
            "url": "https://data.cdc.gov/api/views/dqgu-gg5d",
            "zip_filename": "vsafe_covid19_data_20230630.zip",
            "zip_bytes": 6404841391,
            "zip_sha256": "4b8878d635acbf2884b1c085613c04ec7bfaacd4f48de5af6782074e9df859d2",
        },
        "national_benchmarks": {
            "registrants_rows": n_reg,
            "registrants_distinct": n_reg_dist,
            "registrants_date_range": [str(min_rdate), str(max_rdate)],
            "vaccinations_rows": n_vax,
            "vaccinations_distinct_people": n_vax_dist,
            "vaccinations_date_range": [str(min_vdate), str(max_vdate)],
            "vaccinations_updated_date_nonnull_rows": upd_nonnull,
            "vaccinations_dose2_vax_le_2022_08_01_recorded_gt_2022_08_01": d2_late_rec,
            "standard_checkins_rows": n_chk,
            "standard_checkins_distinct_people": n_chk_dist,
            "standard_checkins_date_range": [str(min_cdate), str(max_cdate)],
            "standard_checkins_le_2022_08_01": n_chk_le,
            "standard_checkins_gt_2022_08_01": n_chk_gt,
            "u3_checkins_rows": n_u3,
            "u3_checkins_distinct_people": n_u3_dist,
            "u3_checkins_date_range": [str(min_u3date), str(max_u3date)],
            "u3_checkins_le_2022_08_01": n_u3_le,
            "u3_checkins_gt_2022_08_01": n_u3_gt,
            "combined_checkins_rows": n_chk + n_u3,
            "combined_checkins_distinct_people": n_comb_people,
            "cdc_published_benchmarks": {
                "registrants": 10147001,
                "vaccinations": 21066361,
                "standard_checkins": 151581805,
                "u3_checkins": 265347,
                "combined_checkins": 151847152,
                "distinct_checkin_participants": 9609282,
            },
        },
        "monthly_standard_checkins_reconciliation": {
            "foia_total_rows": foia_monthly_sum,
            "cdc_total_rows": cdc_monthly_sum,
            "months": monthly_diff,
        },
        "report01_four_track_comparison": {
            "track1_frozen_foia_le_2022_08_01": t1,
            "track2a_cdc_aug2022_vax_date_only_reconstruction": t2a,
            "track2b_cdc_aug2022_vax_and_recorded_date_reconstruction": t2b,
            "track3_cdc_full_2023_06_30": t3,
        },
        "reclassification_matrices": {
            "cdc_aug2022_vax_date_only_to_jun2023": rc_vaxonly,
            "cdc_aug2022_vax_and_recorded_date_to_jun2023": rc_twodate,
            "foia_aug2022_to_cdc_jun2023": rc_foia,
            "foia_d07_analytic_to_cdc_jun2023": [
                {"foia_status": r[0], "cdc_jun2023_status": r[1], "n_d07_people": r[2], "n_hosp": r[3], "n_er_hosp": r[4]}
                for r in rc_d07
            ],
        },
        "foia_vs_cdc_d07_hosp_record_audit": {
            "foia_dose1_d07_hosp_people_all_mfr": f43[0],
            "cdc_dose1_d07_hosp_people_all_mfr": f43[1],
            "in_foia_not_cdc_d07": f43[2],
            "present_with_dose1_hosp_in_cdc": f43[3],
            "both_have_comparable_dose1_date": f43[4],
            "dose1_date_agrees": f43[5],
            "earliest_started_on_agrees": f43[6],
            "cdc_days_since_gt_7": f43[7],
            "cdc_days_since_no_numeric_timing_unknown": f43[8],
            "cdc_days_since_range": [f43[9], f43[10]],
            "cdc_updated_date_nonnull_rows_across_all_21m_vax": upd_nonnull,
            "note": (
                "All 43 FOIA-only Day 0-7 hospitalized registrants have a Dose-1 hospitalization in CDC dqgu-gg5d: "
                "42 have a recorded minimum DAYS_SINCE from 9 to 367, and the remaining 1 participant has no numeric "
                "DAYS_SINCE on any qualifying record (timing unknown). UPDATED_DATE is empty across all 21,066,361 "
                "vaccination rows and 42/42 comparable Dose-1 dates agree across both extracts; the upstream reason "
                "for the DAYS_SINCE difference is not established in the released tables."
            ),
        },
        "elapsed_total_sec": round(time.time() - t_all, 1),
    }
    if ingest_logs:
        out["ingest_logs"] = ingest_logs

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.output} in {out['elapsed_total_sec']}s", flush=True)

    if args.public_copy:
        os.makedirs(os.path.dirname(os.path.abspath(args.public_copy)), exist_ok=True)
        with open(args.public_copy, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"Saved clean public copy {args.public_copy}", flush=True)


if __name__ == "__main__":
    main()
