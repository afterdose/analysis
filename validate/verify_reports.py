"""
End-to-End Reproducibility Verification Script for Afterdose Reports 01-05.

Runs directly against the staged Parquet bundle
(`~/.local/state/vsafe/release_staging/vsafe-vaers-mzcr` by default)
plus `analysis/release/starter_queries.sql` and asserts that every headline
table and statistic across Reports 01, 02, 03, 04, and 05 reproduces cleanly
(including Bridge A tier/quartile + adjusted partial r, Bridge B LOSO,
Bridge C Moderna ZIP3xWeek FE, unified VAERS per-ID follow-up union,
3-step VAERS lot decomposition, compact AESI adjudication recount parity,
person-level Czech MZCR and the survey, attribution and care breakdowns).

Usage:
    python validate/verify_reports.py
    python validate/verify_reports.py --staging-dir /path/to/vsafe-vaers-mzcr
"""

import argparse
import json
from pathlib import Path
import math
import os
import sys
import time

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.analyze_czech_report04 import compute_report04_metrics
from pipeline.paths import STAGING_DIR
from validate.report05 import compare, connect as connect_report05, recount, repeat_care_sensitivity, verify_tables
from pipeline.stats_utils import conditional_dispersion, partial_correlation, poisson_dispersion
from pipeline.finalize_aesi_adjudication import wilson_ci
from pipeline.reconcile_call_center_cp1252 import reconcile
from pipeline.bridge_c_and_diagnosis_clustering import vaers_dispersion


REPORTS = Path(__file__).resolve().parents[2] / "reports" / "tables"


def report_table(name):
    return json.loads((REPORTS / (name + ".json")).read_text(encoding="utf-8"))


def check_fit(v, label, actual, expected):
    for key in ("r", "p", "cluster_se", "cluster_p", "df", "n_clusters"):
        v.check_close(f"{label}.{key}", actual[key], expected[key], 1e-8)



STARTER_SQL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "release",
    "starter_queries.sql",
)


class Verifier:
    def __init__(self):
        self.passed = 0
        self.failed = []

    def check_eq(self, label: str, actual, expected):
        if actual == expected:
            self.passed += 1
        else:
            msg = f"FAIL [{label}]: actual={actual!r} != expected={expected!r}"
            print(f"  {msg}")
            self.failed.append(msg)

    def check_close(self, label: str, actual: float, expected: float, tol: float = 0.01):
        if actual is not None and not math.isnan(actual) and abs(float(actual) - float(expected)) <= tol:
            self.passed += 1
        else:
            msg = f"FAIL [{label}]: actual={actual!r} != expected={expected!r} (tol={tol})"
            print(f"  {msg}")
            self.failed.append(msg)


def wald_rr(a: int, n_a: int, b: int, n_b: int):
    rr = (a / n_a) / (b / n_b)
    se = math.sqrt(1.0 / a - 1.0 / n_a + 1.0 / b - 1.0 / n_b)
    return rr, math.exp(math.log(rr) - 1.96 * se), math.exp(math.log(rr) + 1.96 * se)


def verify_starter_queries(v: Verifier, staging_dir: str):
    print("\n=== 0. Verifying release/starter_queries.sql & disclosure boundary ===")
    # Confirm row-level Bridge A crosswalk is withheld from staged bundle
    crosswalk_staged = os.path.join(staging_dir, "tables", "bridge_a_linked_registrants.parquet")
    v.check_eq("disclosure.bridge_a_crosswalk_withheld", os.path.lexists(crosswalk_staged), False)

    with open(STARTER_SQL, encoding="utf-8") as f:
        sql_text = f.read()
    stmts = []
    for chunk in sql_text.split(";"):
        lines = [ln for ln in chunk.splitlines() if not ln.strip().startswith("--")]
        body = "\n".join(lines).strip()
        if body:
            stmts.append(body)
    v.check_eq("starter_sql.query_count", len(stmts), 4)
    old_cwd = os.getcwd()
    try:
        os.chdir(staging_dir)
        con = duckdb.connect()
        for idx, stmt in enumerate(stmts, 1):
            rows = con.execute(stmt).fetchall()
            v.check_eq(f"starter_sql.q{idx}_nonempty", len(rows) > 0, True)
            print(f"  Query {idx}: {len(rows)} rows returned OK")
    finally:
        os.chdir(old_cwd)


def compare_table(v, label, actual, expected, keys):
    """Compare every column and row, allowing only serialization noise."""
    try:
        pd.testing.assert_frame_equal(
            actual.sort_values(keys).reset_index(drop=True),
            expected.sort_values(keys).reset_index(drop=True),
            check_dtype=False, check_like=True, rtol=1e-10, atol=1e-13,
        )
    except AssertionError as error:
        v.check_eq(label, str(error), "matching tables")
    else:
        v.check_eq(label, len(actual), len(expected))


def verify_report_01(v: Verifier, con: duckdb.DuckDBPyConnection, tdir: str):
    print("\n=== 1. Verifying Report 01 (Survivorship & Call-Center Outcomes) ===")
    vax = os.path.join(tdir, "vsafe_vaccinations.parquet")
    chk = os.path.join(tdir, "vsafe_health_checkins.parquet")
    surv = os.path.join(tdir, "vsafe_survivorship_cohorts.parquet")
    scored = os.path.join(tdir, "vsafe_free_text_scored_redacted", "*.parquet")
    gdit = os.path.join(tdir, "vsafe_call_center_gdit.parquet")
    ccr = os.path.join(tdir, "vsafe_call_center_reports.parquet")
    vaers = os.path.join(tdir, "vaers_covid_data.parquet")

    ft_rows, ft_uniq4 = con.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT (REGISTRANT_CODE, SURVEY_STATIC_ID, STARTED_ON, text)) FROM read_parquet('{scored}')"
    ).fetchone()
    v.check_eq("r1.free_text_rows", ft_rows, 7096111)
    v.check_eq("r1.free_text_unique_4tuple", ft_uniq4, 7096111)

    d1_stats = dict(
        con.execute(
            f"""
            WITH dose1 AS (
                SELECT REGISTRANT_CODE, MANUFACTURER, VACCINATION_DATE AS dose1_date,
                       ROW_NUMBER() OVER (PARTITION BY REGISTRANT_CODE ORDER BY VACCINATION_DATE) AS rn
                FROM read_parquet('{vax}')
                WHERE DOSE_NUMBER = 1 AND VACCINATION_DATE IS NOT NULL
                  AND MANUFACTURER IN ('Moderna', 'Pfizer-BioNTech')
            ),
            dose2_people AS (
                SELECT d1.REGISTRANT_CODE
                FROM dose1 d1
                JOIN read_parquet('{vax}') v2 ON d1.REGISTRANT_CODE = v2.REGISTRANT_CODE
                WHERE d1.rn = 1 AND v2.DOSE_NUMBER = 2
                  AND (v2.VACCINATION_DATE IS NULL OR v2.VACCINATION_DATE > d1.dose1_date)
                GROUP BY d1.REGISTRANT_CODE
            )
            SELECT CASE WHEN d2.REGISTRANT_CODE IS NOT NULL THEN 'continued' ELSE 'dropout' END AS cohort,
                   COUNT(*) AS n
            FROM dose1 d1
            LEFT JOIN dose2_people d2 ON d1.REGISTRANT_CODE = d2.REGISTRANT_CODE
            WHERE d1.rn = 1
            GROUP BY 1
            """
        ).fetchall()
    )
    v.check_eq("r1.mrna_d1_continued", d1_stats["continued"], 7323066)
    v.check_eq("r1.mrna_d1_dropout", d1_stats["dropout"], 2256304)
    v.check_eq("r1.mrna_d1_total", d1_stats["continued"] + d1_stats["dropout"], 9579370)
    v.check_close("r1.mrna_dropout_pct", 100.0 * d1_stats["dropout"] / 9579370, 23.55, 0.01)

    srows = {
        r[0]: r[1:]
        for r in con.execute(
            f"""
            SELECT cohort,
                   COUNT(*) AS n,
                   SUM(CASE WHEN max_care_level >= 3 THEN 1 ELSE 0 END) AS hosp,
                   SUM(CASE WHEN max_care_level >= 2 THEN 1 ELSE 0 END) AS er_hosp,
                   SUM(CASE WHEN max_care_level >= 1 THEN 1 ELSE 0 END) AS any_care,
                   SUM(CASE WHEN had_severe_symptom = 1 THEN 1 ELSE 0 END) AS severe,
                   SUM(CASE WHEN max_health_impact >= 2 THEN 1 ELSE 0 END) AS unable,
                   SUM(CASE WHEN worst_feeling >= 2 THEN 1 ELSE 0 END) AS poor,
                   ROUND(AVG(n_checkins), 1) AS mean_chk
            FROM read_parquet('{surv}')
            GROUP BY 1
            """
        ).fetchall()
    }
    cont = srows["continued"]
    drop = srows["dropout"]
    v.check_eq("r1.checkin_cohort_total", cont[0] + drop[0], 7139267)
    v.check_eq("r1.continued_n", cont[0], 5302747)
    v.check_eq("r1.dropout_n", drop[0], 1836520)
    v.check_eq("r1.hosp_cont", cont[1], 1095)
    v.check_eq("r1.hosp_drop", drop[1], 996)
    v.check_eq("r1.er_cont", cont[2], 6230)
    v.check_eq("r1.er_drop", drop[2], 5754)
    v.check_eq("r1.care_cont", cont[3], 30830)
    v.check_eq("r1.care_drop", drop[3], 18673)
    v.check_eq("r1.sev_cont", cont[4], 234908)
    v.check_eq("r1.sev_drop", drop[4], 129737)
    v.check_eq("r1.unable_cont", cont[5], 581312)
    v.check_eq("r1.unable_drop", drop[5], 268823)
    v.check_eq("r1.poor_cont", cont[6], 239795)
    v.check_eq("r1.poor_drop", drop[6], 141080)
    v.check_close("r1.mean_chk_cont", cont[7], 6.0, 0.05)
    v.check_close("r1.mean_chk_drop", drop[7], 4.0, 0.05)

    rr_h, lo_h, hi_h = wald_rr(drop[1], drop[0], cont[1], cont[0])
    v.check_close("r1.hosp_rr", rr_h, 2.63, 0.01)
    v.check_close("r1.hosp_ci_lo", lo_h, 2.41, 0.01)
    v.check_close("r1.hosp_ci_hi", hi_h, 2.86, 0.01)

    rr_e, lo_e, hi_e = wald_rr(drop[2], drop[0], cont[2], cont[0])
    v.check_close("r1.er_rr", rr_e, 2.67, 0.01)
    v.check_close("r1.er_ci_lo", lo_e, 2.57, 0.01)
    v.check_close("r1.er_ci_hi", hi_e, 2.76, 0.01)

    rr_c, _, _ = wald_rr(drop[3], drop[0], cont[3], cont[0])
    v.check_close("r1.care_rr", rr_c, 1.75, 0.01)

    eng = {
        r[0]: (r[1], r[2])
        for r in con.execute(
            f"""
            WITH maxd AS (
                SELECT REGISTRANT_CODE, MAX(TRY_CAST(DAYS_SINCE AS INTEGER)) AS max_ds
                FROM read_parquet('{chk}')
                WHERE SURVEY_STATIC_ID LIKE '%dose1%'
                GROUP BY 1
            )
            SELECT
                CASE
                    WHEN s.cohort = 'continued' THEN 'continued'
                    WHEN m.max_ds > 21 THEN 'active_dropout'
                    ELSE 'disengaged'
                END AS sub,
                COUNT(*) AS n,
                SUM(CASE WHEN s.max_care_level >= 3 THEN 1 ELSE 0 END) AS hosp
            FROM read_parquet('{surv}') s
            JOIN maxd m USING (REGISTRANT_CODE)
            GROUP BY 1
            """
        ).fetchall()
    }
    v.check_eq("r1.disengaged_n", eng["disengaged"][0], 1066670)
    v.check_eq("r1.disengaged_hosp", eng["disengaged"][1], 494)
    v.check_eq("r1.active_dropout_n", eng["active_dropout"][0], 769850)
    v.check_eq("r1.active_dropout_hosp", eng["active_dropout"][1], 502)
    rr_ad, lo_ad, hi_ad = wald_rr(eng["active_dropout"][1], eng["active_dropout"][0], cont[1], cont[0])
    v.check_close("r1.active_dropout_rr", rr_ad, 3.16, 0.01)
    v.check_close("r1.active_dropout_ci_lo", lo_ad, 2.84, 0.01)
    v.check_close("r1.active_dropout_ci_hi", hi_ad, 3.51, 0.01)

    ad42 = con.execute(
        f"""
        WITH maxd AS (
            SELECT REGISTRANT_CODE, MAX(TRY_CAST(DAYS_SINCE AS INTEGER)) AS max_ds
            FROM read_parquet('{chk}')
            WHERE SURVEY_STATIC_ID LIKE '%dose1%'
            GROUP BY 1
        )
        SELECT COUNT(*) AS n, SUM(CASE WHEN s.max_care_level >= 3 THEN 1 ELSE 0 END) AS hosp
        FROM read_parquet('{surv}') s
        JOIN maxd m USING (REGISTRANT_CODE)
        WHERE s.cohort = 'dropout' AND m.max_ds > 42
        """
    ).fetchone()
    v.check_eq("r1.active_dropout_42_n", ad42[0], 701256)
    v.check_eq("r1.active_dropout_42_hosp", ad42[1], 413)

    # Pre-2022-05-01 cutoff sensitivity (>=90 days prior to 2022-08-01 structured cutoff)
    may1 = {
        r[0]: (r[1], r[2])
        for r in con.execute(
            f"""
            WITH d1 AS (
                SELECT REGISTRANT_CODE, MIN(TRY_CAST(VACCINATION_DATE AS DATE)) AS dose1_date
                FROM read_parquet('{vax}')
                WHERE DOSE_NUMBER = 1 AND VACCINATION_DATE IS NOT NULL
                  AND MANUFACTURER IN ('Moderna', 'Pfizer-BioNTech')
                GROUP BY 1
            ),
            maxd AS (
                SELECT REGISTRANT_CODE, MAX(TRY_CAST(DAYS_SINCE AS INTEGER)) AS max_ds
                FROM read_parquet('{chk}')
                WHERE SURVEY_STATIC_ID LIKE '%dose1%'
                GROUP BY 1
            )
            SELECT
                CASE
                    WHEN s.cohort = 'continued' THEN 'continued'
                    WHEN m.max_ds > 21 THEN 'active_dropout'
                    ELSE 'disengaged'
                END AS sub,
                COUNT(*) AS n,
                SUM(CASE WHEN s.max_care_level >= 3 THEN 1 ELSE 0 END) AS hosp
            FROM read_parquet('{surv}') s
            JOIN d1 USING (REGISTRANT_CODE)
            JOIN maxd m USING (REGISTRANT_CODE)
            WHERE d1.dose1_date <= DATE '2022-05-01'
            GROUP BY 1
            """
        ).fetchall()
    }
    m1_drop_n = may1["active_dropout"][0] + may1["disengaged"][0]
    m1_drop_h = may1["active_dropout"][1] + may1["disengaged"][1]
    rr_m1_all, _, _ = wald_rr(m1_drop_h, m1_drop_n, may1["continued"][1], may1["continued"][0])
    rr_m1_act, _, _ = wald_rr(may1["active_dropout"][1], may1["active_dropout"][0], may1["continued"][1], may1["continued"][0])
    v.check_close("r1.may1_all_drop_hosp_rr", rr_m1_all, 2.631, 0.002)
    v.check_close("r1.may1_active_drop_hosp_rr", rr_m1_act, 3.165, 0.002)

    ft_comp = {
        r[0]: r[1:]
        for r in con.execute(
            f"""
            WITH dose1 AS (
                SELECT REGISTRANT_CODE, VACCINATION_DATE AS dose1_date,
                       ROW_NUMBER() OVER (PARTITION BY REGISTRANT_CODE ORDER BY VACCINATION_DATE) AS rn
                FROM read_parquet('{vax}')
                WHERE DOSE_NUMBER = 1 AND VACCINATION_DATE IS NOT NULL
                  AND MANUFACTURER IN ('Moderna', 'Pfizer-BioNTech')
            ),
            dose2_people AS (
                SELECT d1.REGISTRANT_CODE
                FROM dose1 d1
                JOIN read_parquet('{vax}') v2 ON d1.REGISTRANT_CODE = v2.REGISTRANT_CODE
                WHERE d1.rn = 1 AND v2.DOSE_NUMBER = 2
                  AND (v2.VACCINATION_DATE IS NULL OR v2.VACCINATION_DATE > d1.dose1_date)
                GROUP BY d1.REGISTRANT_CODE
            ),
            cohorts AS (
                SELECT d1.REGISTRANT_CODE, d1.dose1_date,
                       CASE WHEN d2.REGISTRANT_CODE IS NOT NULL THEN 'continued' ELSE 'dropout' END AS cohort
                FROM dose1 d1 LEFT JOIN dose2_people d2 USING (REGISTRANT_CODE)
                WHERE d1.rn = 1
            )
            SELECT c.cohort,
                   COUNT(*) AS n_entries,
                   COUNT(DISTINCT s.REGISTRANT_CODE) AS n_people,
                   ROUND(AVG(s.severity), 4) AS avg_sev,
                   ROUND(AVG(CASE WHEN s.severity >= 3 THEN 1.0 ELSE 0 END) * 100, 3) AS pct_crit,
                   ROUND(AVG(CASE WHEN s.severity >= 2 THEN 1.0 ELSE 0 END) * 100, 3) AS pct_sev,
                   ROUND(AVG(CASE WHEN s.severity >= 1 THEN 1.0 ELSE 0 END) * 100, 3) AS pct_mod
            FROM read_parquet('{scored}') s
            JOIN cohorts c ON s.REGISTRANT_CODE = c.REGISTRANT_CODE
            WHERE s.SURVEY_STATIC_ID LIKE '%dose1%'
              AND TRY_CAST(s.STARTED_ON AS DATE) IS NOT NULL
              AND DATEDIFF('day', c.dose1_date, TRY_CAST(s.STARTED_ON AS DATE)) BETWEEN 0 AND 7
            GROUP BY 1
            """
        ).fetchall()
    }
    v.check_eq("r1.ft_continued_entries", ft_comp["continued"][0], 1160255)
    v.check_eq("r1.ft_continued_people", ft_comp["continued"][1], 778610)
    v.check_close("r1.ft_continued_crit_pct", ft_comp["continued"][3], 0.214, 0.002)
    v.check_eq("r1.ft_dropout_entries", ft_comp["dropout"][0], 322531)
    v.check_eq("r1.ft_dropout_people", ft_comp["dropout"][1], 224330)
    v.check_close("r1.ft_dropout_crit_pct", ft_comp["dropout"][3], 0.723, 0.002)
    v.check_close("r1.ft_crit_ratio", ft_comp["dropout"][3] / ft_comp["continued"][3], 3.38, 0.02)

    funnel = con.execute(
        f"""
        SELECT
            COUNT(*) AS gdit_rows,
            COUNT(DISTINCT RegistrantCode) AS gdit_people,
            COUNT(*) FILTER (WHERE AllReportOutcomes IS NULL OR TRIM(AllReportOutcomes) = '') AS no_outcome,
            COUNT(*) FILTER (WHERE AllReportOutcomes ILIKE '%Not applicable%') AS dismissed,
            COUNT(*) FILTER (WHERE AllReportOutcomes ILIKE '%prefers to complete VAERS report online%') AS online_ref,
            COUNT(*) FILTER (WHERE AllReportOutcomes ILIKE '%Does not wish%' AND AllReportOutcomes NOT ILIKE '%Not applicable%') AS declined,
            COUNT(*) FILTER (WHERE AllReportOutcomes ILIKE '%Completed over the phone%') AS phone_cases,
            COUNT(DISTINCT RegistrantCode) FILTER (WHERE AllReportOutcomes ILIKE '%Completed over the phone%') AS phone_people,
            COUNT(*) FILTER (WHERE AllReportOutcomes ILIKE '%voluntarily prior to GDIT%') AS prior_self,
            COUNT(*) FILTER (WHERE SurveyStaticID_CLEAN IS NULL AND SurveyStaticID IS NOT NULL) AS shifted_rows
        FROM read_parquet('{gdit}')
        """
    ).fetchone()
    # Check every pair at the row level, independently of the residual category.
    overlaps = con.execute(f"""
        WITH outcomes AS (
            SELECT coalesce(trim(AllReportOutcomes), '') AS outcome FROM read_parquet('{gdit}')
        )
        SELECT count(*) FROM outcomes WHERE
            (outcome = '')::INT + (outcome ILIKE '%Not applicable%')::INT
            + (outcome ILIKE '%prefers to complete VAERS report online%')::INT
            + (outcome ILIKE '%Does not wish%' AND outcome NOT ILIKE '%Not applicable%')::INT
            + (outcome ILIKE '%Completed over the phone%')::INT
            + (outcome ILIKE '%voluntarily prior to GDIT%')::INT > 1
    """).fetchone()[0]
    v.check_eq("r1.gdit_overlaps", overlaps, 0)
    v.check_eq("r1.gdit_previous_or_other", funnel[0] - sum(funnel[i] for i in (2, 3, 4, 5, 6, 8)), 6465)
    v.check_eq("r1.inclusive_telehealth", con.execute(f"""
        SELECT count(*) FROM read_parquet('{chk}') WHERE HEALTHCARE_VISITS ILIKE '%Telehealth%'
    """).fetchone()[0], 314193)
    v.check_eq("r1.gdit_total_cases", funnel[0], 1605019)
    v.check_eq("r1.gdit_distinct_people", funnel[1], 1127849)
    v.check_eq("r1.gdit_blank_outcomes", funnel[2], 1092087)
    v.check_eq("r1.gdit_dismissed", funnel[3], 261296)
    v.check_eq("r1.gdit_online_ref", funnel[4], 109535)
    v.check_eq("r1.gdit_declined", funnel[5], 67913)
    v.check_eq("r1.gdit_phone_cases", funnel[6], 50670)
    v.check_eq("r1.gdit_phone_people", funnel[7], 35292)
    v.check_eq("r1.gdit_prior_self", funnel[8], 17053)
    v.check_eq("r1.gdit_shifted_rows", funnel[9], 4)

    # Blank AllReportOutcomes decomposition
    blank_dec = con.execute(
        f"""
        SELECT
            COUNT(*) FILTER (WHERE FinalOutcome = 'Unsuccessful') AS unsuc,
            COUNT(*) FILTER (WHERE FinalOutcome = 'priority 2/3') AS prio,
            COUNT(*) FILTER (WHERE FinalOutcome = 'Successful') AS succ,
            COUNT(*) FILTER (WHERE NULLIF(TRIM(Call1Date),'') IS NOT NULL
                             OR NULLIF(TRIM(Call2Date),'') IS NOT NULL
                             OR NULLIF(TRIM(Call3Date),'') IS NOT NULL
                             OR NULLIF(TRIM(CallXDate),'') IS NOT NULL) AS any_call_date
        FROM read_parquet('{gdit}')
        WHERE AllReportOutcomes IS NULL OR TRIM(AllReportOutcomes) = ''
        """
    ).fetchone()
    v.check_eq("r1.gdit_blank_final_unsuccessful", blank_dec[0], 748816)
    v.check_eq("r1.gdit_blank_final_priority23", blank_dec[1], 342036)
    v.check_eq("r1.gdit_blank_final_successful", blank_dec[2], 1235)
    v.check_eq("r1.gdit_blank_any_call_date", blank_dec[3], 660961)

    ccr_rows, bad_zip = con.execute(
        f"""
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE ZIP_CODE IS NOT NULL AND NOT regexp_matches(ZIP_CODE, '^[0-9]{{3}}$'))
        FROM read_parquet('{ccr}')
        """
    ).fetchone()
    v.check_eq("r1.ccr_total_rows", ccr_rows, 1606548)
    v.check_eq("r1.ccr_bad_zip", bad_zip, 32)
    v.check_eq("r1.invalid_clean_manufacturer", con.execute(f"""
        SELECT COUNT(*) FROM read_parquet('{gdit}') WHERE Manufacturer_CLEAN NOT IN
        ('Pfizer-BioNTech','Moderna','Janssen/Johnson & Johnson','Other-Unknown','Novavax')
    """).fetchone()[0], 0)
    if REPORTS.is_dir():
        receipt = report_table("call_center_cp1252_reconciliation")["sources"]
        reports, cases = receipt["foia_23_00926"], receipt["foia_23_00925"]
        v.check_eq("r1.reconciliation", reconcile(con, Path(tdir)), {
            "reports": reports["old_vs_new"]["new"],
            "funnel": cases["exact_funnel_old_vs_new"]["new"],
            "vsafe_call_center_reports.parquet": reports["parquet_sha256"],
            "vsafe_call_center_gdit.parquet": cases["parquet_sha256"],
        })

    vs_splt, vs_txt = con.execute(
        f"""
        WITH per_id AS (
            SELECT
                VAERS_ID,
                COALESCE(BOOL_OR(SPLTTYPE ILIKE '%vsafe%' OR SPLTTYPE ILIKE '%v-safe%'), FALSE) AS has_splt,
                COALESCE(BOOL_OR(SYMPTOM_TEXT ILIKE '%v-safe%' OR SYMPTOM_TEXT ILIKE '%vsafe%'), FALSE) AS has_text
            FROM read_parquet('{vaers}')
            GROUP BY VAERS_ID
        )
        SELECT
            COUNT(*) FILTER (WHERE has_splt),
            COUNT(*) FILTER (WHERE NOT has_splt AND has_text)
        FROM per_id
        """
    ).fetchone()
    v.check_eq("r1.vaers_splttype_vsafe", vs_splt, 40652)
    v.check_eq("r1.vaers_symptom_text_vsafe", vs_txt, 1008)


def verify_report_02(v: Verifier, con: duckdb.DuckDBPyConnection, tdir: str):
    print("\n=== 2. Verifying Report 02 (AESI Adjudication, Recount Table, MedDRA Gaps & Exact Age) ===")
    aesi_sum = os.path.join(tdir, "vsafe_aesi_person_summary.parquet")
    aesi_reg = os.path.join(tdir, "vsafe_aesi_registrants_by_term.parquet")
    aesi_dec = os.path.join(tdir, "vsafe_aesi_adjudication_decisions.parquet")
    m21 = os.path.join(tdir, "vsafe_meddra_202109.parquet")
    m23 = os.path.join(tdir, "vsafe_meddra_202304.parquet")
    m24 = os.path.join(tdir, "vsafe_meddra_202411.parquet")
    nlp = os.path.join(tdir, "vsafe_nlp_symptom_lookup.parquet")
    ccr = os.path.join(tdir, "vsafe_call_center_reports.parquet")
    gdit = os.path.join(tdir, "vsafe_call_center_gdit.parquet")
    ba_tiers = os.path.join(tdir, "bridge_a_linkage_tiers_summary.parquet")

    v.check_eq("r2.nlp_lookup_rows", con.execute(f"SELECT COUNT(*) FROM read_parquet('{nlp}')").fetchone()[0], 4365859)

    # Compact hash-keyed adjudication decision table check (zero raw prose, full 64-char SHA-256 join parity)
    dec_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{aesi_dec}') LIMIT 1").fetchall()]
    v.check_eq("r2.aesi_decisions_no_raw_text_col", "text" not in dec_cols, True)
    v.check_eq("r2.target_type", con.execute(f"""
        SELECT typeof(reclassify_vte_target) FROM read_parquet('{aesi_dec}') LIMIT 1
    """).fetchone()[0], "VARCHAR")
    v.check_eq("r2.verdicts_and_targets", con.execute(f"""
        SELECT count(luna_verdict), count(deepseek_verdict), count(reclassify_vte_target),
               count(reclassify_vte_target) FILTER (WHERE final_verdict='reclassify_promoted'),
               count(reclassify_vte_target) FILTER (WHERE final_verdict='vte_dedup_demoted'),
               count(*) FILTER (WHERE reclassify_vte_target IS DISTINCT FROM
                   CASE WHEN term='blood_clots' AND effective_term IN
                   ('pulmonary_embolism','deep_vein_thrombosis') THEN effective_term END)
        FROM read_parquet('{aesi_dec}')
    """).fetchone(), (48042, 47708, 1875, 1863, 12, 0))
    v.check_eq("r2.parse_failed", con.execute(f"""
        SELECT count(*) FROM read_parquet('{nlp}') WHERE error='parse_failed'
    """).fetchone()[0], 3)
    dec_n, dec_audit_n, dec_audit_conf, dec_audit_span_ok, min_sha_len, max_sha_len, bad_dual = con.execute(
        f"""
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE in_audit_sample),
               COUNT(*) FILTER (WHERE in_audit_sample AND opus_audit_verdict = 'confirmed'),
               COUNT(*) FILTER (WHERE verdict_source = 'opus_4_6_audit' AND final_verdict = 'confirmed' AND evidence_span_verified = true),
               MIN(LENGTH(text_sha256)),
               MAX(LENGTH(text_sha256)),
               COUNT(*) FILTER (
                   WHERE verdict_source = 'dual_llm_consensus'
                     AND (luna_verdict IS NULL OR deepseek_verdict IS NULL OR luna_verdict != deepseek_verdict)
               )
        FROM read_parquet('{aesi_dec}')
        """
    ).fetchone()
    v.check_eq("r2.aesi_decisions_rows", dec_n, 88792)
    v.check_eq("r2.aesi_decisions_audit_n", dec_audit_n, 1050)
    v.check_eq("r2.aesi_decisions_audit_confirmed", dec_audit_conf, 931)
    v.check_eq("r2.aesi_decisions_audit_span_verified", dec_audit_span_ok, 931)
    v.check_eq("r2.aesi_decisions_sha256_len_min", min_sha_len, 64)
    v.check_eq("r2.aesi_decisions_sha256_len_max", max_sha_len, 64)
    v.check_eq("r2.aesi_dual_llm_consensus_nonmatching", bad_dual, 0)

    v.check_eq("r2.panel_other_cause", con.execute(f"""
        SELECT count(*) FROM read_parquet('{aesi_dec}') WHERE llm_other_cause IS DISTINCT FROM false
    """).fetchone()[0], 0)
    for primary, other, expected in [("luna", "deepseek", (423, 42)), ("deepseek", "luna", (439, 0))]:
        v.check_eq(f"r2.vte.{primary}", con.execute(f"""
            SELECT count(*), count(*) FILTER (WHERE final_verdict='reclassify_promoted')
            FROM read_parquet('{aesi_dec}') WHERE term='blood_clots'
              AND verdict_source='dual_llm_disagreement_nonconfirmed'
              AND {primary}_verdict='reclassify' AND {other}_verdict IN ('not_event', 'uncertain')
        """).fetchone(), expected)

    src_breakdown = {
        r[0]: (r[1], r[2])
        for r in con.execute(
            f"""
            SELECT verdict_source, COUNT(*),
                   COUNT(*) FILTER (WHERE final_verdict IN ('confirmed', 'reclassify_promoted'))
            FROM read_parquet('{aesi_dec}')
            GROUP BY 1
            """
        ).fetchall()
    }
    v.check_eq("r2.aesi_src_dual_llm_consensus", src_breakdown["dual_llm_consensus"], (35921, 18436))
    v.check_eq("r2.aesi_src_single_llm_fallback", src_breakdown["single_llm_fallback"], (301, 89))
    v.check_eq("r2.aesi_src_dual_llm_disagreement", src_breakdown["dual_llm_disagreement_nonconfirmed"], (5240, 42))

    # Independent recount: join full 64-char SHA256(LOWER(TRIM(text))) directly to vsafe_free_text_scored_redacted/
    ft_glob = os.path.join(tdir, "vsafe_free_text_scored_redacted", "*.parquet")
    if REPORTS.is_dir():
        summary = pd.read_parquet(aesi_sum)
        compare_table(v, "r2.person_csv", pd.read_csv(REPORTS / "summary_person_level.csv"), summary, ["term"])
        audit = con.execute(f"""
            SELECT term, count(*) audited_n,
                count(*) FILTER (WHERE opus_audit_verdict='confirmed') opus_confirmed,
                count(*) FILTER (WHERE opus_audit_verdict='uncertain') opus_uncertain,
                count(*) FILTER (WHERE opus_audit_verdict NOT IN ('confirmed','uncertain')) opus_rejected
            FROM read_parquet('{aesi_dec}') WHERE in_audit_sample GROUP BY term
        """).df()
        audit["strict_ppv"] = (audit.opus_confirmed / audit.audited_n).round(4)
        audit[["wilson_ci95_low", "wilson_ci95_high"]] = np.round(
            [wilson_ci(r.opus_confirmed, r.audited_n) for r in audit.itertuples()], 4)
        compare_table(v, "r2.audit_csv", pd.read_csv(REPORTS / "audit_ppv_by_term.csv"), audit, ["term"])
        people, entries = con.execute(f"""
            SELECT count(DISTINCT REGISTRANT_CODE), count(*) FROM read_parquet('{ft_glob}') f
            JOIN read_parquet('{aesi_dec}') d ON sha256(lower(trim(f.text))) = d.text_sha256
            WHERE d.term='death' AND d.opus_verdict='confirmed'
        """).fetchone()
        v.check_eq("r2.opus_death_counts", report_table("opus_death_counts"),
                   dict(opus_direct_death_people=people, opus_direct_death_entries=entries))

    matched_pairs = con.execute(
        f"""
        WITH ft_hashes AS (
            SELECT DISTINCT SHA256(LOWER(TRIM(text))) AS h
            FROM read_parquet('{ft_glob}')
        )
        SELECT COUNT(*)
        FROM read_parquet('{aesi_dec}') d
        JOIN ft_hashes f ON d.text_sha256 = f.h
        """
    ).fetchone()[0]
    v.check_eq("r2.aesi_decisions_sha256_join_all_pairs", matched_pairs, 88792)

    recount_rows = {
        r[0]: r[1:]
        for r in con.execute(
            f"""
            WITH strict_dec AS (
                SELECT effective_term AS term, text_sha256,
                       BOOL_OR(verdict_source NOT IN ('single_llm_fallback', 'dual_llm_disagreement_nonconfirmed')) AS is_non_fb,
                       BOOL_OR(verdict_source != 'auto_rule') AS has_non_auto,
                       BOOL_OR(llm_other_cause) AS llm_other_cause
                FROM read_parquet('{aesi_dec}')
                WHERE final_verdict IN ('confirmed', 'reclassify_promoted')
                GROUP BY 1, 2
            ),
            ft AS (
                SELECT REGISTRANT_CODE, SHA256(LOWER(TRIM(text))) AS text_sha256
                FROM read_parquet('{ft_glob}')
            ),
            per_person AS (
                SELECT d.term,
                       f.REGISTRANT_CODE,
                       COUNT(*) AS n_entries,
                       BOOL_OR(d.is_non_fb) AS is_non_fb,
                       NOT BOOL_OR(d.has_non_auto) AS is_auto_only,
                       BOOL_OR(NOT (d.llm_other_cause OR coalesce(l.other_cause, false))) AS eligible
                FROM strict_dec d
                JOIN ft f USING (text_sha256)
                JOIN read_parquet('{nlp}') l ON sha256(lower(trim(l.text))) = d.text_sha256
                GROUP BY 1, 2
            )
            SELECT term,
                   COUNT(*) AS sp,
                   SUM(n_entries) AS sentries,
                   COUNT(*) FILTER (WHERE is_non_fb) AS sp_no_fb,
                   COUNT(*) FILTER (WHERE is_auto_only) AS auto_only_p,
                   COUNT(*) FILTER (WHERE eligible) AS excl_other
            FROM per_person
            GROUP BY term
            UNION ALL
            SELECT 'any_vte', NULL, NULL, NULL, NULL,
                   COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE eligible)
            FROM per_person
            WHERE term IN ('pulmonary_embolism', 'deep_vein_thrombosis', 'blood_clots')
            """
        ).fetchall()
    }
    audit_rates = {
        r[0]: (r[1], r[2])
        for r in con.execute(
            f"""
            SELECT term,
                   COUNT(*) FILTER (WHERE in_audit_sample) AS aud_n,
                   COUNT(*) FILTER (WHERE in_audit_sample AND opus_audit_verdict = 'confirmed') AS aud_conf
            FROM read_parquet('{aesi_dec}')
            GROUP BY 1
            """
        ).fetchall()
    }
    recount_vte_hier = dict(
        con.execute(
            f"""
            WITH strict_dec AS (
                SELECT DISTINCT effective_term AS term, text_sha256
                FROM read_parquet('{aesi_dec}')
                WHERE final_verdict IN ('confirmed', 'reclassify_promoted')
                  AND effective_term IN ('pulmonary_embolism', 'deep_vein_thrombosis', 'blood_clots')
            ),
            ft AS (
                SELECT REGISTRANT_CODE, SHA256(LOWER(TRIM(text))) AS text_sha256
                FROM read_parquet('{ft_glob}')
            ),
            vte_p AS (
                SELECT f.REGISTRANT_CODE,
                       MIN(CASE d.term
                           WHEN 'pulmonary_embolism' THEN 1
                           WHEN 'deep_vein_thrombosis' THEN 2
                           WHEN 'blood_clots' THEN 3
                       END) AS best_rank
                FROM strict_dec d
                JOIN ft f USING (text_sha256)
                GROUP BY f.REGISTRANT_CODE
            )
            SELECT CASE best_rank WHEN 1 THEN 'pulmonary_embolism' WHEN 2 THEN 'deep_vein_thrombosis' WHEN 3 THEN 'blood_clots' END,
                   COUNT(*)
            FROM vte_p
            GROUP BY best_rank
            """
        ).fetchall()
    )
    v.check_eq("r2.aesi_recount_vte_hier_pe", recount_vte_hier["pulmonary_embolism"], 3267)
    v.check_eq("r2.aesi_recount_vte_hier_dvt", recount_vte_hier["deep_vein_thrombosis"], 1607)
    v.check_eq("r2.aesi_recount_vte_hier_clots", recount_vte_hier["blood_clots"], 3760)
    v.check_eq("r2.aesi_recount_vte_hier_sum", sum(recount_vte_hier.values()), 8634)

    expected_aesi = {
        "syncope": (12798, 12793, 13077, 12260, 11410, 13758),
        "any_vte": (8634, 8609, 9267, 8295, None, 10399),
        "throat_swelling": (7799, 7795, 7863, 7619, 7115, 9338),
        "stroke": (6092, 6091, 6625, 5889, 5800, 7224),
        "hearing_loss": (5799, 5798, 6233, 5649, 5799, 7630),
        "miscarriage": (4154, 4151, 4215, 4075, 4126, 4706),
        "blood_clots": (4036, 4016, 4621, 3876, 4036, 4703),
        "heart_attack": (3644, 3644, 3712, 3466, 3254, 4126),
        "facial_paralysis": (3537, 3530, 3694, 3491, 3381, 5399),
        "seizure": (3423, 3419, 3620, 3279, 2996, 4335),
        "pulmonary_embolism": (3267, 3266, 3315, 3152, 3239, 3804),
        "anaphylaxis": (1625, 1623, 1666, 1534, 1459, 1931),
        "deep_vein_thrombosis": (1636, 1629, 1715, 1555, 1583, 1892),
        "pericarditis": (1571, 1568, 1622, 1539, 1487, 1891),
        "vision_loss": (1552, 1532, 1812, 1507, 1524, 1752),
        "death": (1383, 1383, 1650, 1344, 1383, 1712),
        "myocarditis": (782, 781, 884, 777, 577, 908),
        "subconjunctival_hemorrhage": (481, 481, 485, 442, 476, 577),
        "guillain_barre": (323, 322, 374, 323, 294, 407),
        "foot_drop": (145, 145, 146, 133, 145, 164),
    }
    rows = con.execute(
        f"""
        SELECT term, confirmed_people_strict, confirmed_people_excl_fallback_disagreement,
               confirmed_plus_uncertain_people, confirmed_people_excl_other_cause,
               auto_rule_only_people, ppv_calibrated_people, confirmed_entries_strict,
               vte_hierarchy_dedup_people
        FROM read_parquet('{aesi_sum}')
        """
    ).fetchall()
    v.check_eq("r2.aesi_term_count", len(rows), 20)
    for term, sp, sp_no_fb, su, ex, arp_only, ppv_cal, ent, vte_h in rows:
        exp = expected_aesi[term]
        v.check_eq(f"r2.aesi.{term}.strict", sp, exp[0])
        v.check_eq(f"r2.aesi.{term}.excl_fb_dis", sp_no_fb, exp[1])
        v.check_eq(f"r2.aesi.{term}.plus_unc", su, exp[2])
        v.check_eq(f"r2.aesi.{term}.excl_other", ex, exp[3])
        if exp[4] is not None:
            v.check_eq(f"r2.aesi.{term}.ppv_cal_auto_only", ppv_cal, exp[4])
        v.check_eq(f"r2.aesi.{term}.entries", ent, exp[5])
        v.check_eq(f"r2.recount_excl_other.{term}", recount_rows[term][4], ex)
        if term != "any_vte":
            rc_sp, rc_ent, rc_no_fb, rc_auto_only = recount_rows[term][:4]
            v.check_eq(f"r2.aesi_recount_parity.{term}", (rc_sp, rc_ent, rc_no_fb, rc_auto_only), (sp, ent, sp_no_fb, arp_only))
            aud_n, aud_conf = audit_rates[term]
            rc_ppv = (aud_conf / aud_n) if aud_n > 0 else 1.0
            rc_sens = round((rc_sp - rc_auto_only) + rc_auto_only * rc_ppv)
            v.check_eq(f"r2.aesi_recount_ppv_sens.{term}", rc_sens, ppv_cal)
        if term in recount_vte_hier:
            v.check_eq(f"r2.aesi_vte_hier_parity.{term}", vte_h, recount_vte_hier[term])

    split_sum = con.execute(
        f"SELECT SUM(source_three_way_split) FROM read_parquet('{aesi_sum}') WHERE term != 'any_vte'"
    ).fetchone()[0]
    v.check_eq("r2.aesi_three_way_splits", split_sum, 431)

    med = {
        r[0]: r[1:]
        for r in con.execute(
            f"""
            SELECT RELEASE_TAG, COUNT(*),
                   COUNT(*) FILTER (WHERE UPPER(ACTIVE) != 'YES' OR ACTIVE IS NULL),
                   COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE UPPER(ACTIVE) != 'YES' OR ACTIVE IS NULL)
            FROM (
                SELECT RELEASE_TAG, ACTIVE, REGISTRANT_CODE FROM read_parquet('{m21}')
                UNION ALL SELECT RELEASE_TAG, ACTIVE, REGISTRANT_CODE FROM read_parquet('{m23}')
                UNION ALL SELECT RELEASE_TAG, ACTIVE, REGISTRANT_CODE FROM read_parquet('{m24}')
            )
            GROUP BY 1
            """
        ).fetchall()
    }
    v.check_eq("r2.meddra_202109_rows", med["2021-09"][0], 8815237)
    v.check_eq("r2.meddra_202109_inactive", med["2021-09"][1], 156563)
    v.check_eq("r2.meddra_202304_rows", med["2023-04"][0], 8037844)
    v.check_eq("r2.meddra_202304_inactive", med["2023-04"][1], 81347)
    v.check_eq("r2.meddra_202411_rows", med["2024-11"][0], 14134779)
    v.check_eq("r2.meddra_202411_inactive", med["2024-11"][1], 223034)
    v.check_eq("r2.meddra_202411_inactive_people", med["2024-11"][2], 169889)
    v.check_eq(
        "r2.meddra_total_inactive",
        med["2021-09"][1] + med["2023-04"][1] + med["2024-11"][1],
        460944,
    )

    term_pt_map = {
        "death": ["Death", "Sudden death", "Sudden cardiac death", "Brain death", "Completed suicide"],
        "myocarditis": ["Myocarditis"],
        "pericarditis": ["Pericarditis"],
        "pulmonary_embolism": ["Pulmonary embolism", "Pulmonary thrombosis"],
        "deep_vein_thrombosis": ["Deep vein thrombosis"],
        "guillain_barre": ["Guillain-Barre syndrome"],
        "miscarriage": ["Abortion spontaneous", "Abortion missed", "Abortion incomplete"],
        "heart_attack": ["Myocardial infarction", "Acute myocardial infarction", "Silent myocardial infarction"],
        "stroke": [
            "Cerebrovascular accident", "Transient ischaemic attack", "Ischaemic stroke",
            "Haemorrhagic stroke", "Cerebral infarction", "Cerebral haemorrhage", "Brain stem stroke",
        ],
        "anaphylaxis": ["Anaphylactic reaction", "Anaphylactic shock", "Anaphylactoid reaction"],
        "seizure": ["Seizure", "Generalised tonic-clonic seizure", "Epilepsy", "Status epilepticus", "Partial seizures"],
        "facial_paralysis": ["Bell's palsy", "Facial paralysis", "Facial paresis", "VIIth nerve paralysis"],
        "syncope": ["Syncope", "Loss of consciousness"],
    }
    expected_ov = {
        "myocarditis": (782, 583, 529, 253, 0),
        "pericarditis": (1571, 1152, 1085, 486, 1),
        "guillain_barre": (323, 299, 235, 88, 2),
        "deep_vein_thrombosis": (1636, 2025, 1214, 422, 4),
        "seizure": (3423, 3243, 2943, 480, 14),
        "stroke": (6092, 6402, 5236, 856, 18),
        "anaphylaxis": (1625, 1493, 1433, 192, 6),
        "pulmonary_embolism": (3267, 3202, 2915, 352, 1),
        "facial_paralysis": (3537, 3547, 3224, 313, 13),
        "syncope": (12798, 14360, 11528, 1270, 43),
        "heart_attack": (3644, 3952, 3321, 323, 4),
        "miscarriage": (4154, 4150, 3930, 224, 4),
        "death": (1383, 1739, 1327, 56, 0),
    }
    rescued = set()
    for term, pts in term_pt_map.items():
        pt_sql = ", ".join(f"'{p.replace(chr(39), chr(39)*2)}'" for p in pts)
        row = con.execute(
            f"""
            WITH g AS (
                SELECT DISTINCT REGISTRANT_CODE FROM read_parquet('{aesi_reg}')
                WHERE term = '{term}' AND strict_confirmed
            ),
            ma AS (
                SELECT DISTINCT REGISTRANT_CODE FROM read_parquet('{m24}')
                WHERE UPPER(ACTIVE) = 'YES' AND PT_NAME IN ({pt_sql})
            ),
            mi AS (
                SELECT DISTINCT REGISTRANT_CODE FROM read_parquet('{m24}')
                WHERE UPPER(ACTIVE) = 'NO' AND PT_NAME IN ({pt_sql})
            )
            SELECT
                (SELECT COUNT(*) FROM g) AS g_n,
                (SELECT COUNT(*) FROM ma) AS ma_n,
                (SELECT COUNT(*) FROM g JOIN ma USING (REGISTRANT_CODE)) AS both_n,
                (SELECT COUNT(*) FROM g LEFT JOIN ma USING (REGISTRANT_CODE) WHERE ma.REGISTRANT_CODE IS NULL) AS g_only,
                (SELECT list(g.REGISTRANT_CODE) FROM g JOIN mi USING (REGISTRANT_CODE)
                 LEFT JOIN ma USING (REGISTRANT_CODE) WHERE ma.REGISTRANT_CODE IS NULL) AS rescued
            """
        ).fetchone()
        rescued.update(row[4] or [])
        v.check_eq(f"r2.overlap.{term}", (*row[:4], len(row[4] or [])), expected_ov[term])
    v.check_eq("r2.distinct_registrants", len(rescued), 110)
    if REPORTS.is_dir():
        counts = report_table("openvsafe_audit_and_bridges")["meddra_deactivations_and_aesi_overlap"]
        v.check_eq("r2.deactivation_summary", counts["distinct_registrants"], len(rescued))

    age_stats = con.execute(
        f"""
        WITH combined AS (
            SELECT REGISTRANT_CODE AS reg, TRY_CAST(AGE_AT_VX AS INTEGER) AS age
            FROM read_parquet('{ccr}') WHERE TRY_CAST(AGE_AT_VX AS INTEGER) BETWEEN 0 AND 115
            UNION ALL
            SELECT RegistrantCode AS reg, TRY_CAST(AGE_AT_VX AS INTEGER) AS age
            FROM read_parquet('{gdit}') WHERE TRY_CAST(AGE_AT_VX AS INTEGER) BETWEEN 0 AND 115
        )
        SELECT COUNT(*), COUNT(DISTINCT reg), MIN(age), MAX(age) FROM combined
        """
    ).fetchone()
    v.check_eq("r2.exact_age_stats", age_stats, (1907685, 795381, 0, 108))

    # De-identified Bridge A linkage tiers verification (unified 1-row-per-VAERS_ID policy)
    tier_totals = dict(
        con.execute(
            f"SELECT age_tier, SUM(linked_pairs) FROM read_parquet('{ba_tiers}') GROUP BY 1"
        ).fetchall()
    )
    v.check_eq("r2.bridge_a_tier_exact_0yr", tier_totals["exact_0yr"], 10493)
    v.check_eq("r2.bridge_a_tier_within_1yr", tier_totals["within_1yr"], 6187)
    v.check_eq("r2.bridge_a_tier_age_missing", tier_totals["age_missing_in_vsafe"], 3036)
    v.check_eq("r2.bridge_a_total_pairs", sum(tier_totals.values()), 19716)
    return term_pt_map


def verify_report_03(v: Verifier, con: duckdb.DuckDBPyConnection, tdir: str):
    print("\n=== 3. Verifying Report 03 (Unified VAERS, Bridge A/B/C & ZIP3xWeek FE) ===")
    vd = os.path.join(tdir, "vaers_covid_data.parquet")
    vl = os.path.join(tdir, "vaers_lot_analysis_clean.parquet")
    bc = os.path.join(tdir, "bridge_c_us_lots_with_denominators.parquet")
    bb = os.path.join(tdir, "bridge_b_state_week_cells.parquet")
    ba_q = os.path.join(tdir, "bridge_a_followup_quartile_summary.parquet")
    dated_pq = os.path.join(tdir, "us_foia_dated_zip3_lot_shipments.parquet")
    reg_pq = os.path.join(tdir, "vsafe_registrants.parquet")
    vax_pq = os.path.join(tdir, "vsafe_vaccinations.parquet")
    chk_pq = os.path.join(tdir, "vsafe_health_checkins.parquet")

    vd_rows, vd_ids = con.execute(
        f"SELECT COUNT(*), COUNT(DISTINCT VAERS_ID) FROM read_parquet('{vd}')"
    ).fetchone()
    v.check_eq("r3.vaers_rows", vd_rows, 1061454)
    v.check_eq("r3.vaers_unique_ids", vd_ids, 1038298)

    # Confirm VAX_TYPE scope includes both COVID19 and COVID19-2 and excludes non-COVID
    vvax = os.path.join(tdir, "vaers_covid_vax.parquet")
    vax_type_map = dict(
        con.execute(f"SELECT TRIM(VAX_TYPE), COUNT(DISTINCT VAERS_ID) FROM read_parquet('{vvax}') GROUP BY 1").fetchall()
    )
    v.check_eq("r3.vaers_vax_types_exact", sorted(vax_type_map.keys()), ["COVID19", "COVID19-2"])
    v.check_eq("r3.vaers_covid19_ids", vax_type_map["COVID19"], 997437)
    v.check_eq("r3.vaers_covid19_2_ids", vax_type_map["COVID19-2"], 41851)

    # VAERS ORDER primary-only vs any-submission union sensitivity & flag conflicts
    ord_stats = con.execute(
        f"""
        WITH base AS (
            SELECT
                VAERS_ID,
                TRY_CAST("ORDER" AS INTEGER) AS ord,
                COALESCE(DIED = 'Y', FALSE) AS is_died,
                COALESCE(HOSPITAL = 'Y', FALSE) AS is_hosp,
                COALESCE(L_THREAT = 'Y', FALSE) AS is_lt,
                COALESCE(DISABLE = 'Y', FALSE) AS is_dis,
                (
                    COALESCE(DIED = 'Y', FALSE) OR COALESCE(HOSPITAL = 'Y', FALSE)
                    OR COALESCE(L_THREAT = 'Y', FALSE) OR COALESCE(DISABLE = 'Y', FALSE)
                ) AS is_ser,
                COALESCE(SPLTTYPE ILIKE '%vsafe%' OR SPLTTYPE ILIKE '%v-safe%', FALSE) AS is_vsafe
            FROM read_parquet('{vd}')
        ),
        per_id AS (
            SELECT
                VAERS_ID,
                COUNT(*) AS n_rows,
                BOOL_OR(ord = 1) AS has_o1,
                BOOL_OR(is_ser AND ord = 1) AS o1_ser,
                BOOL_OR(is_ser) AS u_ser,
                BOOL_OR(is_ser) AND BOOL_OR(NOT is_ser) AS conf_ser,
                BOOL_OR(is_died AND ord = 1) AS o1_died,
                BOOL_OR(is_died) AS u_died,
                BOOL_OR(is_died) AND BOOL_OR(NOT is_died) AS conf_died,
                BOOL_OR(is_hosp AND ord = 1) AS o1_hosp,
                BOOL_OR(is_hosp) AS u_hosp,
                BOOL_OR(is_hosp) AND BOOL_OR(NOT is_hosp) AS conf_hosp,
                BOOL_OR(is_lt AND ord = 1) AS o1_lt,
                BOOL_OR(is_lt) AS u_lt,
                BOOL_OR(is_dis AND ord = 1) AS o1_dis,
                BOOL_OR(is_dis) AS u_dis,
                BOOL_OR(is_vsafe AND ord = 1) AS o1_vsafe,
                BOOL_OR(is_vsafe) AS u_vsafe
            FROM base
            GROUP BY VAERS_ID
        )
        SELECT
            COUNT(*) FILTER (WHERE n_rows > 1) AS repeated,
            COUNT(*) FILTER (WHERE NOT has_o1) AS no_o1_tot,
            COUNT(*) FILTER (WHERE n_rows > 1 AND NOT has_o1) AS no_o1_rep,
            COUNT(*) FILTER (WHERE n_rows = 1 AND NOT has_o1) AS no_o1_sing,
            COUNT(*) FILTER (WHERE o1_died), COUNT(*) FILTER (WHERE u_died), COUNT(*) FILTER (WHERE conf_died),
            COUNT(*) FILTER (WHERE o1_hosp), COUNT(*) FILTER (WHERE u_hosp), COUNT(*) FILTER (WHERE conf_hosp),
            COUNT(*) FILTER (WHERE o1_lt), COUNT(*) FILTER (WHERE u_lt),
            COUNT(*) FILTER (WHERE o1_dis), COUNT(*) FILTER (WHERE u_dis),
            COUNT(*) FILTER (WHERE o1_ser), COUNT(*) FILTER (WHERE u_ser), COUNT(*) FILTER (WHERE conf_ser),
            COUNT(*) FILTER (WHERE o1_vsafe), COUNT(*) FILTER (WHERE u_vsafe)
        FROM per_id
        """
    ).fetchone()
    v.check_eq("r3.vaers_repeated_ids", ord_stats[0], 21266)
    v.check_eq("r3.vaers_no_order1_total", ord_stats[1], 77)
    v.check_eq("r3.vaers_no_order1_repeated", ord_stats[2], 18)
    v.check_eq("r3.vaers_no_order1_singleton", ord_stats[3], 59)
    v.check_eq("r3.vaers_order1_vs_union_died", (ord_stats[4], ord_stats[5], ord_stats[6]), (19798, 20084, 308))
    v.check_eq("r3.vaers_order1_vs_union_hosp", (ord_stats[7], ord_stats[8], ord_stats[9]), (92234, 93300, 1725))
    v.check_eq("r3.vaers_order1_vs_union_lt", (ord_stats[10], ord_stats[11]), (16074, 16868))
    v.check_eq("r3.vaers_order1_vs_union_dis", (ord_stats[12], ord_stats[13]), (19983, 20811))
    v.check_eq("r3.vaers_order1_vs_union_any_serious", (ord_stats[14], ord_stats[15], ord_stats[16]), (121347, 122853, 2420))
    v.check_eq("r3.vaers_order1_vs_union_vsafe_splt", (ord_stats[17], ord_stats[18]), (40178, 40652))

    # Raw VAX_LOT_RAW concentration at identical thresholds (>=1, >=10, >=50)
    v.check_eq("r3.raw_lot_strings", con.execute(f"""
        SELECT count(DISTINCT VAX_LOT_RAW) FROM read_parquet('{vvax}')
    """).fetchone()[0], 44583)
    raw_counts = [
        r[0]
        for r in con.execute(
            f"""
            SELECT COUNT(DISTINCT VAERS_ID) AS n
            FROM read_parquet('{vvax}')
            WHERE UPPER(TRIM(VAX_LOT_RAW)) IS NOT NULL AND UPPER(TRIM(VAX_LOT_RAW)) != ''
              AND UPPER(TRIM(VAX_LOT_RAW)) NOT IN ('UNKNOWN','UNK','N/A','NA','NONE','MISSING','UNAVAILABLE','NOT AVAILABLE')
            GROUP BY UPPER(TRIM(VAX_LOT_RAW))
            ORDER BY n DESC
            """
        ).fetchall()
    ]
    for thr, exp_n, exp_top1 in [(1, 38976, 79.75), (10, 2147, 11.93), (50, 827, 5.68)]:
        sub_r = [c for c in raw_counts if c >= thr]
        v.check_eq(f"r3.raw_lots_ge{thr}_count", len(sub_r), exp_n)
        tk = max(1, int(round(0.01 * len(sub_r))))
        v.check_close(f"r3.raw_top1pct_ge{thr}_share", 100.0 * sum(sub_r[:tk]) / sum(sub_r), exp_top1, 0.05)

    # 3-step decomposition step 2: raw spellings restricted to rows receiving a canonical lot
    raw_canon_counts = [
        r[0]
        for r in con.execute(
            f"""
            SELECT COUNT(DISTINCT VAERS_ID) AS n
            FROM read_parquet('{vvax}')
            WHERE VAX_LOT IS NOT NULL AND TRIM(VAX_LOT) != ''
              AND UPPER(TRIM(VAX_LOT_RAW)) IS NOT NULL AND UPPER(TRIM(VAX_LOT_RAW)) != ''
              AND UPPER(TRIM(VAX_LOT_RAW)) NOT IN ('UNKNOWN','UNK','N/A','NA','NONE','MISSING','UNAVAILABLE','NOT AVAILABLE')
            GROUP BY UPPER(TRIM(VAX_LOT_RAW))
            ORDER BY n DESC
            """
        ).fetchall()
    ]
    v.check_eq("r3.decomp_step2_raw_on_canon_lots", len(raw_canon_counts), 19006)
    v.check_eq("r3.decomp_step2_raw_on_canon_pairs", sum(raw_canon_counts), 707848)
    tk2 = max(1, int(round(0.01 * len(raw_canon_counts))))
    v.check_close("r3.decomp_step2_top1pct_share", 100.0 * sum(raw_canon_counts[:tk2]) / sum(raw_canon_counts), 61.83, 0.05)

    # Unified 1-row-per-VAERS_ID any-submission union serious count
    vl_tot = con.execute(
        f"SELECT COUNT(*), SUM(total_reports), SUM(serious_count), SUM(death_count) FROM read_parquet('{vl}')"
    ).fetchone()
    v.check_eq("r3.vaers_canonical_lots", vl_tot[0], 12393)
    v.check_eq("r3.vaers_patient_lot_reports", vl_tot[1], 707471)
    v.check_eq("r3.vaers_union_serious", vl_tot[2], 104192)
    v.check_eq("r3.vaers_union_deaths", vl_tot[3], 17056)

    for thr, exp_lots, exp_r_share, exp_d_share in [
        (1, 12393, 47.97, 58.99),
        (10, 1053, 7.48, 7.41),
        (50, 676, 5.23, 3.56),
    ]:
        df_thr = con.execute(
            f"SELECT total_reports, death_count FROM read_parquet('{vl}') WHERE total_reports >= {thr} ORDER BY total_reports DESC"
        ).df()
        v.check_eq(f"r3.lots_ge{thr}_count", len(df_thr), exp_lots)
        top_k = max(1, int(round(0.01 * len(df_thr))))
        v.check_close(f"r3.top1pct_ge{thr}_reports_share", 100.0 * df_thr.head(top_k)["total_reports"].sum() / df_thr["total_reports"].sum(), exp_r_share, 0.05)
        v.check_close(f"r3.top1pct_ge{thr}_deaths_share", 100.0 * df_thr.head(top_k)["death_count"].sum() / df_thr["death_count"].sum(), exp_d_share, 0.05)

    df_bc = con.execute(f"SELECT * FROM read_parquet('{bc}')").df()
    v.check_eq("r3.foia_lots_total", len(df_bc), 474)
    v.check_eq("r3.foia_doses_total", int(df_bc["doses_shipped"].sum()), 715461810)

    expected_bc = {
        "PFIZER\\BIONTECH": (152, 410208020, 70.42, 12.22, 1.84, 0.9461, 9.76, 1.84, 0.9390, 33.03, 2.44),
        "MODERNA": (305, 304910090, 98.35, 12.84, 2.48, 0.8298, 13.26, 2.58, 0.8327, 35.21, 4.37),
    }
    for mfr, exp in expected_bc.items():
        sub = df_bc[(df_bc["VAX_MANU"] == mfr) & (df_bc["doses_shipped"] >= 50000) & (df_bc["total_reports"] > 0)].copy()
        v.check_eq(f"r3.bc.{mfr}.lots", len(sub), exp[0])
        v.check_eq(f"r3.bc.{mfr}.doses", int(sub["doses_shipped"].sum()), exp[1])
        v.check_close(f"r3.bc.{mfr}.rpt100k", sub["total_reports"].sum() * 1e5 / sub["doses_shipped"].sum(), exp[2], 0.02)
        v.check_close(f"r3.bc.{mfr}.ser100k", sub["serious_count"].sum() * 1e5 / sub["doses_shipped"].sum(), exp[3], 0.02)
        v.check_close(f"r3.bc.{mfr}.dth100k", sub["death_count"].sum() * 1e5 / sub["doses_shipped"].sum(), exp[4], 0.02)

        sub_reg = sub.dropna(subset=["mean_age", "pct_female", "median_month"]).copy()
        Z = pd.get_dummies(sub_reg[["median_month"]], dtype=float)
        Z["mean_age"] = sub_reg["mean_age"].astype(float)
        Z["pct_female"] = sub_reg["pct_female"].astype(float)
        Z["intercept"] = 1.0
        Zm = Z.to_numpy()
        w = np.sqrt(sub_reg["doses_shipped"].to_numpy(dtype=float))
        for col, eps, er2, eraw, eadj in [
            ("serious_per_100k", 0.1, exp[5], exp[6], exp[7]),
            ("deaths_per_100k", 0.05, exp[8], exp[9], exp[10]),
        ]:
            y = np.log(sub_reg[col].to_numpy(dtype=float) + eps)
            coef = np.linalg.lstsq(Zm * w[:, None], y * w, rcond=None)[0]
            yhat = Zm @ coef
            ybar = np.average(y, weights=w * w)
            r2 = 1.0 - np.sum((w * w) * (y - yhat) ** 2) / np.sum((w * w) * (y - ybar) ** 2)
            raw_p = float(np.exp(np.quantile(y, 0.90) - np.quantile(y, 0.10)))
            adj_p = float(np.exp(np.quantile(y - yhat, 0.90) - np.quantile(y - yhat, 0.10)))
            if col == "serious_per_100k":
                rank = np.linalg.matrix_rank(Zm * w[:, None])
                adj = 1 - (1 - r2) * (len(y) - 1) / (len(y) - rank)
                v.check_close(f"r3.adjusted_r2.{mfr}", adj, 0.8132 if mfr == "MODERNA" else 0.9379, 0.0001)
            v.check_close(f"r3.bc.{mfr}.{col}.r2", r2, er2, 0.001)
            v.check_close(f"r3.bc.{mfr}.{col}.raw_p90p10", raw_p, eraw, 0.05)
            v.check_close(f"r3.bc.{mfr}.{col}.adj_p90p10", adj_p, eadj, 0.05)

    # Bridge A de-identified quartile table & UNCONDITIONAL staged partial correlations verification
    q_all = con.execute(
        f"SELECT quartile, n_people, pct_3_12m_health_impact, pct_3_12m_medical_care FROM read_parquet('{ba_q}') WHERE age_tier = 'ALL_TIERS' ORDER BY quartile"
    ).fetchall()
    v.check_eq("r3.ba.quartile_ns", [r[1] for r in q_all], [3254, 3254, 3254, 3253])
    v.check_eq("r3.ba.quartile_n_total", sum(r[1] for r in q_all), 13015)
    v.check_close("r3.ba.q1_impact", q_all[0][2], 57.68, 0.02)
    v.check_close("r3.ba.q4_impact", q_all[3][2], 72.24, 0.02)
    v.check_close("r3.ba.q1_care", q_all[0][3], 44.81, 0.02)
    v.check_close("r3.ba.q4_care", q_all[3][3], 57.02, 0.02)

    ba_pc = os.path.join(tdir, "bridge_a_partial_correlations_summary.parquet")
    v.check_eq("r3.ba.partial_corr_table_exists", os.path.isfile(ba_pc), True)
    if REPORTS.is_dir():
        ba = report_table("bridge_a_deidentified_summary")
        compare_table(v, "r3.ba.tiers_json", pd.DataFrame(ba["linkage_tiers"]),
                      pd.read_parquet(Path(tdir) / "bridge_a_linkage_tiers_summary.parquet"),
                      ["age_tier", "mfr_norm"])
        pooled = pd.read_parquet(ba_q).query("age_tier == 'ALL_TIERS'")
        compare_table(v, "r3.ba.quartiles_json", pd.DataFrame(ba["quartiles_all_tiers"]), pooled, ["quartile"])
        raw = ba["raw_all_tiers_correlations"]
        v.check_eq("r3.ba.n_json", (ba["followup_cohort_n"], raw["n"]), (13015, 13015))
        v.check_eq("r3.ba.pooled_tail", 0 < raw["y_impact"]["raw_p"] < 1e-36, True)
        pcs = ba["partial_correlations"]
        v.check_close("r3.ba.measured_tail", pcs["all_with_exact_age_0_and_1yr"]["y_impact"]["raw_p"],
                      1.0785623774e-9, 1e-17)
        rows = []
        for tier, values in pcs.items():
            for outcome in ("y_impact", "y_care"):
                result = values[outcome]
                rows.append(dict(tier=tier, outcome=outcome, n=values["n"],
                                 age_control_source="vaers_age" if tier == "age_missing_using_vaers_age" else "vsafe_exact_age",
                                 lot_rate_definition=ba["lot_rate_definition"],
                                 followup_window_definition=ba["followup_window_definition"], **result))
                rows[-1]["raw_p"] = round(result["raw_p"], 6)
        compare_table(v, "r3.ba.partial_json", pd.DataFrame(rows), pd.read_parquet(ba_pc), ["tier", "outcome"])
    pc_rows = {
        (r[0], r[1]): r[2:]
        for r in con.execute(
            f"""
            SELECT tier, outcome, n, adj_r, adj_p, df, n_clusters, cluster_se, cluster_p, lot_rate_definition, followup_window_definition
            FROM read_parquet('{ba_pc}')
            """
        ).fetchall()
    }
    v.check_eq("r3.ba.pc_row_count", len(pc_rows), 8)
    for (tier, outcome), expected in [
        (("all_with_exact_age_0_and_1yr", "y_impact"), (11367, -0.000537156708, 0.954381655, 11342, 434, 0.0879062514, 0.955685614)),
        (("all_with_exact_age_0_and_1yr", "y_care"), (11367, -0.00176433876, 0.850958169, 11342, 434, 0.0975774465, 0.852231973)),
        (("strict_exact_0yr_only", "y_impact"), (7662, -0.00666090737, 0.560484678, 7638, 404, 0.11823229, 0.617651304)),
        (("strict_exact_0yr_only", "y_care"), (7662, -0.00183082313, 0.872880382, 7638, 404, 0.132301206, 0.882063581)),
        (("within_1yr_only", "y_impact"), (3705, -0.0005698573, 0.972421342, 3681, 373, 0.155648965, 0.970044236)),
        (("within_1yr_only", "y_care"), (3705, -0.0167066241, 0.310767173, 3681, 373, 0.156212267, 0.263373999)),
        (("age_missing_using_vaers_age", "y_impact"), (1639, 0.00249286578, 0.919942421, 1626, 160, 0.245223538, 0.920894253)),
        (("age_missing_using_vaers_age", "y_care"), (1639, -0.0114421445, 0.64455924, 1626, 160, 0.160965123, 0.687744294)),
    ]:
        *actual, ldef, fdef = pc_rows[(tier, outcome)]
        for field, value, target in zip(("n", "r", "p", "df", "clusters", "se", "cluster_p"), actual, expected):
            v.check_close(f"r3.ba.{tier}.{outcome}.{field}", value, target, 1e-7)
        v.check_eq(f"r3.ba.{tier}.{outcome}.loo_def", ldef, "leave_one_out_union_serious")
        v.check_eq(f"r3.ba.{tier}.{outcome}.fu_def", fdef, "DATEDIFF(day, vax_date, STARTED_ON) BETWEEN 80 AND 400")

    # Bridge B State x Week LOSO cells (unified 1-row-per-VAERS_ID policy)
    df_bb = con.execute(f"SELECT * FROM read_parquet('{bb}')").df()
    v.check_eq("r3.bb.cells", len(df_bb), 2077)
    v.check_eq("r3.bb.total_people", int(df_bb["n_vsafe_people"].sum()), 6711277)
    expected_b = {
        "Pfizer-BioNTech": {
            "er_plus": {"r": 0.01617757228, "p": 0.6061596433, "df": 1016, "n_clusters": 51, "cluster_se": 0.002793487613, "cluster_p": 0.5590867514},
            "hosp": {"r": -0.01101528051, "p": 0.7255631175, "df": 1016, "n_clusters": 51, "cluster_se": 0.001085616732, "cluster_p": 0.6958296826},
        },
        "Moderna": {
            "er_plus": {"r": 0.01712429465, "p": 0.6117389393, "df": 879, "n_clusters": 52, "cluster_se": 0.004706907321, "cluster_p": 0.5748273004},
            "hosp": {"r": 0.0005383596814, "p": 0.9872689241, "df": 879, "n_clusters": 52, "cluster_se": 0.001923107964, "cluster_p": 0.9848549283},
        },
    }
    for mfr, exp_rho_h in [("Pfizer-BioNTech", 0.1470), ("Moderna", 0.0665)]:
        sub = df_bb[df_bb["mfr"] == mfr].copy()
        rho_h, _ = stats.spearmanr(sub["loso_lot_hosp_rate"], sub["vsafe_hosp_rate"])
        v.check_close(f"r3.bb.{mfr}.raw_rho_hosp", rho_h, exp_rho_h, 0.001)
        Z = pd.get_dummies(sub[["state", "vax_week"]].astype(str), dtype=float).to_numpy()
        for outcome, expected in expected_b[mfr].items():
            fit = partial_correlation(sub["loso_lot_hosp_rate"], sub[f"vsafe_{outcome}_rate"], Z,
                                      sub["state"], sub["n_vsafe_people"])
            check_fit(v, f"r3.bb.{mfr}.{outcome}", fit, expected)

    # Bridge C Moderna dated ZIP3 x Week fixed effects (directly recomputed from staged Parquet!)
    mod_df = con.execute(
        f"""
        WITH lot_rates AS (
            SELECT VAX_LOT, serious_count * 1e5 / doses_shipped AS lot_serious_per_100k
            FROM read_parquet('{bc}')
            WHERE VAX_MANU = 'MODERNA' AND doses_shipped >= 50000 AND total_reports >= 20
        ),
        zip_week_exposure AS (
            SELECT s.ZIP3, s.STATE, CAST(s.ship_week AS DATE) AS ship_week,
                   SUM(s.doses_shipped) AS cell_doses_shipped,
                   SUM(s.doses_shipped * lr.lot_serious_per_100k) / SUM(s.doses_shipped) AS foia_weighted_lot_ser_100k
            FROM read_parquet('{dated_pq}') s
            JOIN lot_rates lr ON s.VAX_LOT = lr.VAX_LOT
            WHERE s.VAX_MANU = 'MODERNA'
              AND CAST(s.ship_week AS DATE) BETWEEN DATE '2020-12-14' AND DATE '2021-09-30'
            GROUP BY 1, 2, 3
            HAVING SUM(s.doses_shipped) >= 500
        ),
        vs_mod_d1 AS (
            SELECT v.REGISTRANT_CODE, SUBSTR(TRIM(r.ZIP_CODE), 1, 3) AS ZIP3,
                   DATE_TRUNC('week', TRY_CAST(v.VACCINATION_DATE AS DATE)) AS vax_week
            FROM read_parquet('{vax_pq}') v
            JOIN read_parquet('{reg_pq}') r USING (REGISTRANT_CODE)
            WHERE TRY_CAST(v.DOSE_NUMBER AS INTEGER) = 1
              AND v.MANUFACTURER ILIKE '%Moderna%'
              AND TRY_CAST(v.VACCINATION_DATE AS DATE) BETWEEN DATE '2020-12-14' AND DATE '2021-10-15'
        ),
        vs_d07 AS (
            SELECT d.REGISTRANT_CODE, d.ZIP3, d.vax_week,
                   BOOL_OR(c.HEALTHCARE_VISITS ILIKE '%Hospitalization%' OR c.HEALTHCARE_VISITS ILIKE '%Emergency%') AS er_plus,
                   BOOL_OR(c.HEALTHCARE_VISITS ILIKE '%Hospitalization%') AS hosp
            FROM vs_mod_d1 d
            JOIN read_parquet('{chk_pq}') c USING (REGISTRANT_CODE)
            WHERE c.SURVEY_STATIC_ID LIKE '%dose1%' AND TRY_CAST(c.DAYS_SINCE AS INTEGER) BETWEEN 0 AND 7
            GROUP BY 1, 2, 3
        ),
        vs_cells AS (
            SELECT ZIP3, vax_week, COUNT(*) AS n_vsafe,
                   AVG(CASE WHEN er_plus THEN 1.0 ELSE 0.0 END) AS vsafe_er_rate,
                   AVG(CASE WHEN hosp THEN 1.0 ELSE 0.0 END) AS vsafe_hosp_rate
            FROM vs_d07
            GROUP BY 1, 2
            HAVING COUNT(*) >= 50
        )
        SELECT vc.ZIP3, CAST(vc.vax_week AS VARCHAR) AS vax_week, vc.n_vsafe,
               vc.vsafe_er_rate, vc.vsafe_hosp_rate,
               SUM(ze.cell_doses_shipped * ze.foia_weighted_lot_ser_100k) / SUM(ze.cell_doses_shipped) AS shipped_lot_ser_100k
        FROM vs_cells vc
        JOIN zip_week_exposure ze
          ON vc.ZIP3 = ze.ZIP3 AND DATEDIFF('day', ze.ship_week, vc.vax_week) BETWEEN 0 AND 14
        GROUP BY 1, 2, 3, 4, 5
        """
    ).df()
    v.check_eq("r3.bc_zip_week.cells", len(mod_df), 10637)
    v.check_eq("r3.bc_zip_week.people", int(mod_df["n_vsafe"].sum()), 3128311)
    Z = pd.get_dummies(mod_df[["ZIP3", "vax_week"]], dtype=float).to_numpy()
    for outcome, expected in {
        "er": {"r": -0.009152184705, "p": 0.3650742722, "df": 9794, "n_clusters": 814, "cluster_se": 8.89356529e-06, "cluster_p": 0.4017722317},
        "hosp": {"r": -0.01942105281, "p": 0.05458943853, "df": 9794, "n_clusters": 814, "cluster_se": 3.490247111e-06, "cluster_p": 0.05104514631},
    }.items():
        fit = partial_correlation(mod_df["shipped_lot_ser_100k"], mod_df[f"vsafe_{outcome}_rate"],
                                  Z, mod_df["ZIP3"], mod_df["n_vsafe"])
        check_fit(v, f"r3.bc.{outcome}", fit, expected)

    vaers = vaers_dispersion(con, vd, vvax, os.path.join(tdir, "vaers_covid_symptoms.parquet"),
                             os.path.join(tdir, "us_foia_lot_shipments.parquet"))
    v.check_eq("r3.vaers.terms", len(vaers), 8)
    v.check_eq("r3.vaers.global", sum(d["global_homogeneity_p"] < 0.05 for d in vaers.values()), 7)
    for term, d in vaers.items():
        hits = int(term == "tinnitus")
        v.check_eq(f"r3.vaers.{term}", (d["n_bonferroni_p01"], d["n_bonferroni_outliers_p01_smr2"]), (hits, hits))

    # Anonymous margins permit replay without the person crosswalk.
    # People, tested lots, observed cases, chi2/df, asymptotic, Poisson and conditional p.
    expected_a = {
        "anaphylaxis": (65, 5, 5, 4.126, 0.0024, 0.02716, 0.02179),
        "blood_clots": (154, 95, 63, 1.345, 0.0144, 0.05726, 0.02619),
        "deep_vein_thrombosis": (63, 14, 8, 0.615, 0.8443, 0.84714, 0.84433),
        "facial_paralysis": (89, 19, 8, 0.79, 0.7141, 0.67787, 0.66579),
        "hearing_loss": (124, 50, 25, 0.681, 0.9571, 0.92647, 0.93081),
        "heart_attack": (76, 7, 1, 0.626, 0.7099, 0.69959, 0.69504),
        "miscarriage": (90, 25, 11, 1.01, 0.4479, 0.44803, 0.42278),
        "pulmonary_embolism": (124, 52, 31, 0.852, 0.7637, 0.70847, 0.6993),
        "seizure": (76, 11, 2, 0.649, 0.7727, 0.7542, 0.75414),
        "stroke": (168, 107, 74, 1.162, 0.1224, 0.19169, 0.13376),
        "syncope": (223, 165, 130, 1.074, 0.2443, 0.29547, 0.20836),
        "throat_swelling": (154, 88, 61, 0.983, 0.5245, 0.51312, 0.46579),
        "vision_loss": (61, 9, 5, 1.077, 0.3758, 0.3322, 0.30322),
    }
    if REPORTS.is_dir():
        summary = report_table("bridge_c_and_clustering_summary")["part_2_diagnosis_specific_lot_clustering"]
        terms = summary["vsafe_bridge_a_exact_lot_aesi_clustering"]
        v.check_eq("r3.ba.tested", {k for k, d in terms.items() if "n_lots_tested" in d}, set(expected_a))
        for term, expected in expected_a.items():
            d = terms[term]
            stat = d["pearson_statistic"]
            means = d["expected_counts"]
            df = len(means) - 1
            sizes = np.asarray(d["manufacturer_sizes"])
            totals = np.asarray(d["manufacturer_cases"])
            v.check_eq(f"r3.ba.{term}.people", (int(sizes.sum()), int(totals.sum())), (15951, d["bridge_a_people"]))
            fitted = (totals / sizes.sum(axis=1)) @ sizes[:, :-1]
            v.check_eq(f"r3.ba.{term}.means", np.allclose(fitted, means, rtol=0, atol=1e-10), True)
            computed = (d["bridge_a_people"], len(means), d["observed_cases"], round(stat / df, 3),
                        round(float(stats.chi2.sf(stat, df)), 4), poisson_dispersion(means, stat),
                        conditional_dispersion(sizes, totals, means, stat))
            v.check_eq(f"r3.ba.{term}.dispersion", computed, expected)
            v.check_eq(f"r3.ba.{term}.published", (d["n_lots_tested"], d["observed_cases"],
                       d["dispersion_chi2_df"], d["p_homogeneity"], d["poisson_mc_p"], d["permutation_mc_p"]), expected[1:])
    else:
        print("For aggregate JSON and Bridge A simulations, place reports/tables beside the analysis repo.")


def verify_report_04(v: Verifier, tdir: str):
    print("\n=== 4. Verifying Report 04 (Czech MZCR Person-Level Cohort & Pre-Vax Models) ===")
    cz_pq = os.path.join(tdir, "czech_mzcr_population_2024_01.parquet")
    m = compute_report04_metrics(cz_pq)

    if REPORTS.is_dir():
        published = report_table("czech_mzcr_report04_metrics")
        published.pop("generated_at")
        v.check_eq("r4.metrics_json", published == {k: val for k, val in m.items() if k != "generated_at"}, True)
    ov = m["overview"]
    v.check_eq("r4.total_raw_rows", ov["total_raw_rows"], 12597668)
    v.check_eq("r4.duplicate_reinfection_rows_excluded", ov["duplicate_reinfection_rows_excluded"], 471699)
    v.check_eq("r4.person_level_records", ov["person_level_records"], 12125969)
    v.check_eq("r4.any_dose1_vaccinated", ov["any_dose1_vaccinated"], 6982399)
    v.check_eq("r4.persons_with_known_sex", ov["persons_with_known_sex"], 10506165)
    v.check_eq("r4.unvaccinated_missing_sex", ov["unvaccinated_missing_sex"], 1619804)
    v.check_eq("r4.vaccinated_missing_sex", ov["vaccinated_missing_sex"], 0)
    v.check_eq("r4.total_all_cause_deaths", ov["total_all_cause_deaths"], 556076)
    v.check_eq("r4.total_retained_umrti_marker_rows", ov["total_retained_umrti_marker_rows"], 43548)
    v.check_eq("r4.retained_umrti_without_lpz_death", ov["retained_umrti_without_lpz_death"], 827)
    v.check_eq("r4.retained_umrti_lpz_week_differs", ov["retained_umrti_lpz_week_differs"], 353)
    v.check_eq("r4.retained_umrti_lpz_missing_or_differs", ov["retained_umrti_lpz_missing_or_differs"], 1180)
    v.check_eq("r4.umrti_on_excluded_reinfection_rows", ov["umrti_on_excluded_reinfection_rows"], 85)

    # DCCI timing audit (confirm never-positive mean_dcci == 0.0)
    dt = {r["dcci_timing"]: r for r in m["dcci_timing_audit_mrna"]}
    v.check_eq("r4.dcci_never_pos_n", dt["never_positive"]["n_people"], 3746902)
    v.check_close("r4.dcci_never_pos_mean", dt["never_positive"]["mean_dcci"], 0.0, 0.0001)
    v.check_eq("r4.dcci_pos_after_d1_n", dt["positive_after_dose1"]["n_people"], 1341562)
    v.check_eq("r4.dcci_pos_before_d1_n", dt["positive_before_dose1"]["n_people"], 1022003)

    by_prod = {r["prod"]: r for r in m["baseline_by_product"]}
    v.check_eq("r4.co01_n", by_prod["CO01"]["n_people"], 5586684)
    v.check_eq("r4.co02_n", by_prod["CO02"]["n_people"], 526434)
    v.check_eq("r4.co03_n", by_prod["CO03"]["n_people"], 447432)
    v.check_eq("r4.co04_n", by_prod["CO04"]["n_people"], 412304)

    rw = m["rollout_weekly_confounding"]
    v.check_close("r4.pfizer_rollout_r2_mean_age", rw["Pfizer_CO01"]["r2_explained_by_mean_age"], 0.7181, 0.0005)
    v.check_close("r4.pfizer_rollout_r2_age_struct", rw["Pfizer_CO01"]["r2_explained_by_age_structure"], 0.8869, 0.0005)
    v.check_close("r4.moderna_rollout_r2_mean_age", rw["Moderna_CO02"]["r2_explained_by_mean_age"], 0.7435, 0.0005)
    v.check_close("r4.moderna_rollout_r2_age_struct", rw["Moderna_CO02"]["r2_explained_by_age_structure"], 0.9087, 0.0005)
    v.check_close("r4.az_rollout_r2_age_struct", rw["AstraZeneca_CO03"]["r2_explained_by_age_structure"], 0.8819, 0.0005)
    v.check_close("r4.janssen_rollout_r2_age_struct", rw["Janssen_CO04"]["r2_explained_by_age_structure"], 0.9316, 0.0005)

    lm = m["dose1_survivorship"]["landmarks"]
    v.check_close("r4.surv_w6_strict_mh", lm["W6"]["strict_zero_lookahead_acm"]["mh_adjusted_rr"], 2.6124, 0.001)
    v.check_close("r4.surv_w8_strict_mh", lm["W8"]["strict_zero_lookahead_acm"]["mh_adjusted_rr"], 2.6325, 0.001)
    v.check_close("r4.surv_w8_future_informed_mh", lm["W8"]["ever_d2_future_informed_acm"]["mh_adjusted_rr"], 4.2142, 0.001)
    v.check_close("r4.surv_w12_strict_mh", lm["W12"]["strict_zero_lookahead_acm"]["mh_adjusted_rr"], 2.3932, 0.001)

    bumrti = m["dose1_survivorship"]["strict_w8_stratified"]["by_retained_umrti_marker"]
    v.check_close("r4.surv_w8_strict_with_umrti", bumrti["with_retained_umrti_marker"]["mh_adjusted_rr"], 2.1799, 0.001)
    v.check_close("r4.surv_w8_strict_without_umrti", bumrti["without_retained_umrti_marker"]["mh_adjusted_rr"], 2.6535, 0.001)

    mp = m["moderna_vs_pfizer"]
    di = mp["dose1_disjoint_intervals_conditional"]
    v.check_close("r4.mp_disjoint_w0_w4", di["W0_W4_acm"]["mh_adjusted_rr"], 1.2391, 0.001)
    v.check_close("r4.mp_disjoint_w5_w12", di["W5_W12_acm"]["mh_adjusted_rr"], 1.2678, 0.001)
    v.check_close("r4.mp_disjoint_w13_w52", di["W13_W52_acm"]["mh_adjusted_rr"], 1.2238, 0.001)
    v.check_close("r4.mp_disjoint_w53_w104", di["W53_W104_acm"]["mh_adjusted_rr"], 1.2649, 0.001)
    v.check_close("r4.mp_disjoint_w0_w4_no_umrti", di["W0_W4_without_umrti_marker"]["mh_adjusted_rr"], 1.2963, 0.001)
    v.check_close("r4.mp_disjoint_w5_w12_no_umrti", di["W5_W12_without_umrti_marker"]["mh_adjusted_rr"], 1.3040, 0.001)
    v.check_close("r4.mp_disjoint_w13_w52_no_umrti", di["W13_W52_without_umrti_marker"]["mh_adjusted_rr"], 1.2416, 0.001)
    v.check_close("r4.mp_disjoint_w53_w104_no_umrti", di["W53_W104_without_umrti_marker"]["mh_adjusted_rr"], 1.2660, 0.001)

    cw = mp["dose1_cumulative_windows"]
    v.check_eq("r4.mp_matched_co02_n", cw["0_52w_acm"]["exposed_n"], 525504)
    v.check_eq("r4.mp_matched_co01_n", cw["0_52w_acm"]["ref_n"], 5503227)
    v.check_close("r4.mp_0_52w", cw["0_52w_acm"]["mh_adjusted_rr"], 1.2273, 0.001)
    v.check_close("r4.mp_0_104w", cw["0_104w_acm"]["mh_adjusted_rr"], 1.2370, 0.001)
    v.check_close("r4.mp_0_52w_with_umrti", cw["0_52w_with_umrti_marker"]["mh_adjusted_rr"], 0.9051, 0.001)
    v.check_close("r4.mp_0_52w_without_umrti", cw["0_52w_without_umrti_marker"]["mh_adjusted_rr"], 1.2495, 0.001)

    waves = mp["dose1_52w_by_wave"]
    v.check_close("r4.mp_wave1", waves["Wave 1 Early (2021-W01..W12)"]["mh_adjusted_rr"], 1.3201, 0.001)
    v.check_close("r4.mp_wave2", waves["Wave 2 Mass (2021-W13..W26)"]["mh_adjusted_rr"], 1.1896, 0.001)
    v.check_close("r4.mp_wave3", waves["Wave 3 Late (2021-W27..2022-W26)"]["mh_adjusted_rr"], 1.0317, 0.001)

    pv = mp["prevax_positive_dcci_sensitivity"]["overall_0_52w_acm_matched_with_prevax_dcci"]
    v.check_close("r4.mp_prevax_dcci_sens", pv["mh_adjusted_rr"], 1.1837, 0.001)

    d3 = mp["dose3_booster"]
    v.check_close("r4.d3_overall_52w", d3["overall_0_52w_acm"]["mh_adjusted_rr"], 1.0560, 0.001)
    v.check_close("r4.d3_prior_co02_52w", d3["prior_moderna_d1_0_52w_acm"]["mh_adjusted_rr"], 0.9806, 0.001)


def verify_report_05(v: Verifier, tdir: str, targets):
    print("\n=== 5. Verifying Report 05 (MedDRA alternatives, follow-up and care) ===", flush=True)
    counts = recount(tdir, targets)
    terms = counts["crosswalk"]
    v.check_eq("r5.terms", len(terms), 13)
    for metric, expected in (("strict", 44235), ("gap", 5315), ("inactive_target", 110)):
        v.check_eq(f"r5.{metric}", sum(t[metric] for t in terms.values()), expected)
    for scope, expected in (("same", 5295), ("any", 5305)):
        v.check_eq(f"r5.{scope}.active", sum(t[scope]["active"] for t in terms.values()), expected)
        for term, row in terms.items():
            v.check_eq(f"r5.{scope}.{term}.partition", sum(row[scope]["priority"].values()), row["gap"])
    waves = counts["longitudinal"]["primary"]
    for period, expected in (("pair", (14613, 3517, 2662, 1972)), ("triple", (4930, 851, 571, 401))):
        summary = waves["repeat"][period]
        v.check_eq(f"r5.{period}.impact", tuple(summary["overall"][k] for k in ("n", "unable", "care", "visit")), expected)
        for dim in ("manufacturer", "age", "sex"):
            v.check_eq(f"r5.{period}.{dim}", sum(row["n"] for row in summary[dim].values()), expected[0])
    for key, expected in (("main", (9552126, 797396, 679277, 172192)),
                          ("with_u3", (9565928, 798405, 680210, 172299))):
        row = counts["waterfall"][key]
        v.check_eq(f"r5.{key}.registered", row["registered"], 10094310)
        v.check_eq(f"r5.{key}.care", tuple(row[k] for k in ("respondents", "care", "specified", "repeat")), expected)
        v.check_eq(f"r5.{key}.tiers", sum(row["tiers"].values()), row["care"])
        v.check_eq(f"r5.{key}.horizons", sum(r["care_rows"] for r in row["horizons"].values()), row["care_rows"])
        v.check_eq(f"r5.{key}.unpaired", row["visit_without_care_rows"], 0)
    with connect_report05(tdir) as con:
        v.check_eq("r5.main.checkin_columns", len(con.table("health_checkins").columns), 31)
        duplicates, repeat = repeat_care_sensitivity(con)
        v.check_eq("r5.main.duplicate_care_rows", duplicates, 35)
        v.check_eq("r5.main.repeat_distinct_rows", repeat, 172175)
    if REPORTS.is_dir():
        compare(v, "r5.aggregate", counts, report_table("report05_complements_summary"))
        report_md = REPORTS.parent / "05-meddra-crosswalk-longitudinal-persistence-and-care-waterfall" / "REPORT.md"
        if report_md.is_file():
            verify_tables(v, counts, report_md)
        else:
            print("Report 05 Markdown unavailable. Skipping displayed table checks.")
    else:
        print("Place reports/tables beside analysis to compare all Report 05 aggregates.")


def main():
    parser = argparse.ArgumentParser(description="Verify Reports 01-05 reproducibility from staged Parquet bundle")
    parser.add_argument("--staging-dir", default=STAGING_DIR)
    args = parser.parse_args()

    t0 = time.time()
    tdir = os.path.join(args.staging_dir, "tables")
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    con.execute("SET threads=4")

    v = Verifier()
    verify_starter_queries(v, args.staging_dir)
    verify_report_01(v, con, tdir)
    targets = verify_report_02(v, con, tdir)
    verify_report_03(v, con, tdir)
    con.close()
    verify_report_04(v, tdir)
    verify_report_05(v, tdir, targets)

    elapsed = time.time() - t0
    print(f"\n=== VERIFICATION COMPLETE in {elapsed:.1f}s: {v.passed} PASSED, {len(v.failed)} FAILED ===")
    if v.failed:
        for f in v.failed:
            print(f"  {f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
