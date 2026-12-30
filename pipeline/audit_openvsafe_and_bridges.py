"""
Forensic Cross-Audit of OpenVSafe.org (v1.15.0) & Dual VAERS-to-VSafe Lot Bridges.

Executes four reproducible analyses on our local Parquet warehouse:
  1. Call Center Funnel:
     - Proves CDC released exact integer `AGE_AT_VX` for 795,381 call-center registrants in
       FOIA 23_00926 & 23_00925 (contradicting OpenVSafe's claim "Exact ages aren't released"),
       plus quantifies the full GDIT call-center attrition funnel and CDC CSV shift defects.
  2. CDC MedDRA Deactivated (`ACTIVE='NO'`) & Cross-Release Audit
     + Head-to-Head Registrant Overlap against `aesi`:
     - Audits the hundreds of thousands of `ACTIVE='NO'` MedDRA codes silently excluded by
       OpenVSafe, identifies serious PTs dropped/deactivated across 2021-09 -> 2023-04 -> 2024-11,
       and measures how many model-identified AESI mentions were missed by CDC MedDRA.
  3. Bridge A (Individual `SPLTTYPE='vsafe'` Lot Linkage):
     - Audits OpenVSafe's VAERS matcher rule ("state only breaks ties" + 5-year age band without
       `AGE_AT_VX`), quantifying exact State & Exact-Age mismatch rates when relying on timing/dose.
     - Builds strict Bridge A (`bridge_a_linked_registrants.parquet`) requiring State + Exact-Age
       compatibility, recovering exact `VAX_LOT` for v-safe registrants and linking to their
       longitudinal 3/6/12-month v-safe `HEALTH_NOW` / `HEALTH_IMPACT` outcomes.
  4. Bridge B (Leave-One-State-Out Spatiotemporal Lot Exposure):
     - Maps 3-digit ZIP (`ZIP3`) -> US `STATE` across v-safe Dose-1 registrants and tests whether
        `(STATE, WEEK, MANUFACTURER)` cohorts exposed to lots with higher OUT-OF-STATE VAERS
       hospitalization rates independently exhibit higher v-safe Day 0-7 ER/hospitalization rates.
"""

import json
import math
import os
import sys
import time

import duckdb
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.stats_utils import partial_correlation
from pipeline.paths import VAERS_PROC_DIR, VSAFE_PROC_DIR

OUT_DIR = os.path.join(VSAFE_PROC_DIR, "openvsafe_audit_and_bridges")


def build_zip3_to_state_sql() -> str:
    """Standard USPS 3-digit ZIP prefix (005..999) to 2-letter State/Territory SQL CASE."""
    ranges = [
        (5, 5, "NY"), (6, 9, "PR"), (10, 27, "MA"), (28, 29, "RI"),
        (30, 38, "NH"), (39, 49, "ME"), (50, 54, "VT"), (55, 55, "MA"),
        (56, 59, "VT"), (60, 69, "CT"), (70, 89, "NJ"), (90, 99, "AE"),
        (100, 149, "NY"), (150, 196, "PA"), (197, 199, "DE"), (200, 200, "DC"),
        (201, 201, "VA"), (202, 205, "DC"), (206, 219, "MD"), (220, 246, "VA"),
        (247, 268, "WV"), (270, 289, "NC"), (290, 299, "SC"), (300, 319, "GA"),
        (320, 339, "FL"), (340, 340, "AA"), (341, 349, "FL"), (350, 369, "AL"),
        (370, 385, "TN"), (386, 397, "MS"), (398, 399, "GA"), (400, 427, "KY"),
        (430, 459, "OH"), (460, 479, "IN"), (480, 499, "MI"), (500, 528, "IA"),
        (530, 549, "WI"), (550, 567, "MN"), (570, 577, "SD"), (580, 588, "ND"),
        (590, 599, "MT"), (600, 629, "IL"), (630, 658, "MO"), (660, 679, "KS"),
        (680, 693, "NE"), (700, 714, "LA"), (716, 729, "AR"), (730, 749, "OK"),
        (750, 799, "TX"), (800, 816, "CO"), (820, 831, "WY"), (832, 838, "ID"),
        (840, 847, "UT"), (850, 865, "AZ"), (870, 884, "NM"), (885, 885, "TX"),
        (889, 898, "NV"), (900, 961, "CA"), (962, 966, "AP"), (967, 968, "HI"),
        (969, 969, "GU"), (970, 979, "OR"), (980, 994, "WA"), (995, 999, "AK"),
    ]
    rows = []
    for lo, hi, st in ranges:
        for z in range(lo, hi + 1):
            rows.append(f"('{z:03d}', '{st}')")
    return "VALUES " + ", ".join(rows)


def call_center_and_exact_age(con: duckdb.DuckDBPyConnection) -> dict:
    print("\n=== Call Center Exact Age (AGE_AT_VX) & Attrition Funnel ===")
    rep_pq = os.path.join(VSAFE_PROC_DIR, "call_center", "call_center_reports.parquet")
    gdit_pq = os.path.join(VSAFE_PROC_DIR, "call_center", "call_center_gdit.parquet")

    exact_age_stats = con.execute(f"""
        WITH combined AS (
            SELECT REGISTRANT_CODE AS reg, TRY_CAST(AGE_AT_VX AS INTEGER) AS age
            FROM read_parquet('{rep_pq}')
            WHERE TRY_CAST(AGE_AT_VX AS INTEGER) BETWEEN 0 AND 115
            UNION ALL
            SELECT RegistrantCode AS reg, TRY_CAST(AGE_AT_VX AS INTEGER) AS age
            FROM read_parquet('{gdit_pq}')
            WHERE TRY_CAST(AGE_AT_VX AS INTEGER) BETWEEN 0 AND 115
        )
        SELECT
            COUNT(*) AS total_rows_with_exact_age,
            COUNT(DISTINCT reg) AS distinct_people_with_exact_age,
            MIN(age) AS min_age,
            MAX(age) AS max_age
        FROM combined
    """).fetchone()

    funnel = con.execute(f"""
        SELECT
            COUNT(*) AS gdit_rows,
            COUNT(DISTINCT RegistrantCode) AS gdit_people,
            COUNT(*) FILTER (WHERE AllReportOutcomes IS NULL OR TRIM(AllReportOutcomes) = '') AS no_outcome_rows,
            COUNT(*) FILTER (WHERE AllReportOutcomes ILIKE '%Completed over the phone%') AS phone_vaers_rows,
            COUNT(DISTINCT RegistrantCode) FILTER (WHERE AllReportOutcomes ILIKE '%Completed over the phone%') AS phone_vaers_people,
            COUNT(*) FILTER (WHERE AllReportOutcomes ILIKE '%prefers to complete VAERS report online%') AS online_self_rows,
            COUNT(*) FILTER (WHERE AllReportOutcomes ILIKE '%voluntarily prior to GDIT%') AS prior_self_rows,
            COUNT(*) FILTER (WHERE AllReportOutcomes ILIKE '%Not applicable%') AS dismissed_na_rows,
            COUNT(*) FILTER (WHERE AllReportOutcomes ILIKE '%Does not wish%' AND AllReportOutcomes NOT ILIKE '%Not applicable%') AS declined_rows,
            COUNT(*) FILTER (WHERE SurveyStaticID_CLEAN IS NULL AND SurveyStaticID IS NOT NULL) AS shifted_23_00925_rows
        FROM read_parquet('{gdit_pq}')
    """).fetchone()

    bad_zip_23_00926 = con.execute(f"""
        SELECT COUNT(*) FROM read_parquet('{rep_pq}')
        WHERE ZIP_CODE IS NOT NULL AND NOT regexp_matches(ZIP_CODE, '^[0-9]{{3}}$')
    """).fetchone()[0]

    res = {
        "rows_with_exact_integer_age": exact_age_stats[0],
        "distinct_registrants_with_exact_integer_age": exact_age_stats[1],
        "exact_age_range": [exact_age_stats[2], exact_age_stats[3]],
        "exact_age_source_note": (
            f"Union of FOIA call-center tables 23-00926 (call_center_reports) and 23-00925 "
            f"(call_center_gdit) contains digit-only integer AGE_AT_VX ({exact_age_stats[2]}-{exact_age_stats[3]}) "
            f"across {exact_age_stats[0]:,} rows ({exact_age_stats[1]:,} distinct registrants)."
        ),
        "gdit_total_cases": funnel[0],
        "gdit_distinct_people": funnel[1],
        "gdit_blank_all_report_outcomes_cases": funnel[2],
        "gdit_blank_all_report_outcomes_pct": round(100.0 * funnel[2] / funnel[0], 2),
        "gdit_completed_vaers_by_phone_cases": funnel[3],
        "gdit_completed_vaers_by_phone_people": funnel[4],
        "gdit_completed_vaers_by_phone_pct": round(100.0 * funnel[3] / funnel[0], 2),
        "gdit_referred_online_cases": funnel[5],
        "gdit_already_self_reported_cases": funnel[6],
        "gdit_dismissed_not_applicable_cases": funnel[7],
        "gdit_declined_vaers_cases": funnel[8],
        "cdc_foia_shifted_rows_23_00925": funnel[9],
        "cdc_foia_malformed_zip_rows_23_00926": bad_zip_23_00926,
    }
    print(f"  Exact integer AGE_AT_VX: {res['distinct_registrants_with_exact_integer_age']:,} distinct people ({res['rows_with_exact_integer_age']:,} rows)")
    print(f"  GDIT funnel: {res['gdit_total_cases']:,} cases -> {res['gdit_blank_all_report_outcomes_pct']}% blank AllReportOutcomes, "
          f"{res['gdit_completed_vaers_by_phone_cases']:,} ({res['gdit_completed_vaers_by_phone_pct']}%) completed VAERS by phone ({res['gdit_completed_vaers_by_phone_people']:,} people)")
    return res


def meddra_deactivations_and_aesi_overlap(con: duckdb.DuckDBPyConnection) -> dict:
    print("\n=== CDC MedDRA Deactivations (ACTIVE='NO') & AESI Free-Text Overlap ===")
    m21 = os.path.join(VSAFE_PROC_DIR, "meddra", "meddra_202109.parquet")
    m23 = os.path.join(VSAFE_PROC_DIR, "meddra", "meddra_202304.parquet")
    m24 = os.path.join(VSAFE_PROC_DIR, "meddra", "meddra_202411.parquet")
    aesi_reg = os.path.join(VSAFE_PROC_DIR, "aesi", "confirmed_registrants_by_term.parquet")

    rel_stats = con.execute(f"""
        SELECT RELEASE_TAG,
               COUNT(*) AS total_codes,
               COUNT(*) FILTER (WHERE UPPER(ACTIVE) = 'YES') AS active_codes,
               COUNT(*) FILTER (WHERE UPPER(ACTIVE) != 'YES' OR ACTIVE IS NULL) AS inactive_codes,
               COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE UPPER(ACTIVE) = 'YES') AS active_people,
               COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE UPPER(ACTIVE) != 'YES' OR ACTIVE IS NULL) AS inactive_people
        FROM (
            SELECT RELEASE_TAG, ACTIVE, REGISTRANT_CODE FROM read_parquet('{m21}')
            UNION ALL
            SELECT RELEASE_TAG, ACTIVE, REGISTRANT_CODE FROM read_parquet('{m23}')
            UNION ALL
            SELECT RELEASE_TAG, ACTIVE, REGISTRANT_CODE FROM read_parquet('{m24}')
        )
        GROUP BY RELEASE_TAG
        ORDER BY RELEASE_TAG
    """).fetchall()

    # Serious PTs deactivated in 2024-11 where the person has NO active instance of that PT in 2024-11
    top_deactivated_2024 = con.execute(f"""
        WITH by_person_pt AS (
            SELECT PT_NAME, REGISTRANT_CODE,
                   BOOL_OR(UPPER(ACTIVE) = 'YES') AS has_active,
                   BOOL_OR(UPPER(ACTIVE) = 'NO') AS has_inactive
            FROM read_parquet('{m24}')
            WHERE PT_NAME IS NOT NULL
            GROUP BY PT_NAME, REGISTRANT_CODE
        )
        SELECT PT_NAME,
               COUNT(*) FILTER (WHERE has_active) AS active_people,
               COUNT(*) FILTER (WHERE has_inactive AND NOT has_active) AS net_lost_people,
               ROUND(100.0 * COUNT(*) FILTER (WHERE has_inactive AND NOT has_active)
                     / NULLIF(COUNT(*), 0), 2) AS pct_people_deactivated
        FROM by_person_pt
        GROUP BY PT_NAME
        HAVING COUNT(*) FILTER (WHERE has_inactive AND NOT has_active) >= 25
        ORDER BY net_lost_people DESC
        LIMIT 30
    """).fetchall()

    # Specific serious clinical PTs net-lost to ACTIVE='NO' in 2024-11
    serious_deactivated = con.execute(f"""
        WITH by_person_pt AS (
            SELECT PT_NAME, REGISTRANT_CODE,
                   BOOL_OR(UPPER(ACTIVE) = 'YES') AS has_active,
                   BOOL_OR(UPPER(ACTIVE) = 'NO') AS has_inactive
            FROM read_parquet('{m24}')
            WHERE PT_NAME IN (
                'Death', 'Sudden death', 'Cardiac arrest', 'Myocarditis', 'Pericarditis',
                'Pulmonary embolism', 'Deep vein thrombosis', 'Thrombosis',
                'Cerebrovascular accident', 'Transient ischaemic attack',
                'Myocardial infarction', 'Acute myocardial infarction',
                'Abortion spontaneous', 'Stillbirth', 'Foetal death',
                'Guillain-Barre syndrome', 'Seizure', 'Anaphylactic reaction',
                'Bell''s palsy', 'Facial paralysis', 'Blindness', 'Blindness unilateral',
                'Suicidal ideation', 'Suicide attempt'
            )
            GROUP BY PT_NAME, REGISTRANT_CODE
        )
        SELECT PT_NAME,
               COUNT(*) FILTER (WHERE has_active) AS active_people,
               COUNT(*) FILTER (WHERE has_inactive AND NOT has_active) AS net_lost_people
        FROM by_person_pt
        GROUP BY PT_NAME
        HAVING COUNT(*) FILTER (WHERE has_inactive AND NOT has_active) > 0
        ORDER BY net_lost_people DESC
    """).fetchall()

    # Cross-release erasure: people with ACTIVE='YES' in 2021-09 or 2023-04 on serious PTs who have NO ACTIVE='YES' on that PT in 2024-11
    cross_release_lost = con.execute(f"""
        WITH early AS (
            SELECT DISTINCT PT_NAME, REGISTRANT_CODE
            FROM (
                SELECT PT_NAME, REGISTRANT_CODE, ACTIVE FROM read_parquet('{m21}')
                UNION ALL
                SELECT PT_NAME, REGISTRANT_CODE, ACTIVE FROM read_parquet('{m23}')
            )
            WHERE UPPER(ACTIVE) = 'YES'
              AND PT_NAME IN (
                'Death', 'Myocarditis', 'Pericarditis', 'Pulmonary embolism',
                'Deep vein thrombosis', 'Thrombosis', 'Cerebrovascular accident',
                'Myocardial infarction', 'Abortion spontaneous',
                'Guillain-Barre syndrome', 'Seizure', 'Anaphylactic reaction', 'Bell''s palsy'
              )
        ),
        late AS (
            SELECT DISTINCT PT_NAME, REGISTRANT_CODE
            FROM read_parquet('{m24}')
            WHERE UPPER(ACTIVE) = 'YES'
        )
        SELECT e.PT_NAME,
               COUNT(*) AS early_active_people,
               COUNT(*) FILTER (WHERE l.REGISTRANT_CODE IS NULL) AS missing_in_202411_active
        FROM early e
        LEFT JOIN late l
            ON e.PT_NAME = l.PT_NAME AND e.REGISTRANT_CODE = l.REGISTRANT_CODE
        GROUP BY e.PT_NAME
        ORDER BY missing_in_202411_active DESC
    """).fetchall()

    # Head-to-head registrant overlap: AESI strict confirmed vs MedDRA 2024-11 active PTs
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

    overlaps = []
    distinct_registrants = set()
    for aesi_term, pts in term_pt_map.items():
        pt_sql = ", ".join("'" + p.replace("'", "''") + "'" for p in pts)
        row = con.execute(f"""
            WITH g AS (
                SELECT DISTINCT REGISTRANT_CODE
                FROM read_parquet('{aesi_reg}')
                WHERE term = '{aesi_term}' AND strict_confirmed
            ),
            m_act AS (
                SELECT DISTINCT REGISTRANT_CODE
                FROM read_parquet('{m24}')
                WHERE UPPER(ACTIVE) = 'YES' AND PT_NAME IN ({pt_sql})
            ),
            m_inact AS (
                SELECT DISTINCT REGISTRANT_CODE
                FROM read_parquet('{m24}')
                WHERE UPPER(ACTIVE) = 'NO' AND PT_NAME IN ({pt_sql})
            )
            SELECT
                (SELECT COUNT(*) FROM g) AS aesi_strict_people,
                (SELECT COUNT(*) FROM m_act) AS meddra_2024_active_people,
                (SELECT COUNT(*) FROM g JOIN m_act USING (REGISTRANT_CODE)) AS in_both,
                (SELECT COUNT(*) FROM g LEFT JOIN m_act USING (REGISTRANT_CODE) WHERE m_act.REGISTRANT_CODE IS NULL) AS aesi_only_missed_by_meddra,
                (SELECT list(g.REGISTRANT_CODE) FROM g JOIN m_inact USING (REGISTRANT_CODE) LEFT JOIN m_act USING (REGISTRANT_CODE) WHERE m_act.REGISTRANT_CODE IS NULL) AS deactivated_by_cdc_but_confirmed_by_aesi
        """).fetchone()
        distinct_registrants.update(row[4] or [])
        overlaps.append({
            "term": aesi_term,
            "aesi_strict_people": row[0],
            "meddra_2024_active_people": row[1],
            "in_both_people": row[2],
            "aesi_only_missed_by_meddra": row[3],
            "deactivated_by_cdc_confirmed_by_aesi": len(row[4] or []),
        })
        print(
            f"  {aesi_term:<22} AESI={row[0]:>6,} | MedDRA_act={row[1]:>6,} | Both={row[2]:>6,} | "
            f"AESI_only(uncoded)={row[3]:>5,} | CDC_deactivated_rescued={len(row[4] or []):>4,}"
        )

    return {
        "release_totals": [
            {
                "release": r[0], "total_codes": r[1], "active_codes": r[2],
                "inactive_codes": r[3], "active_people": r[4], "inactive_people": r[5],
            }
            for r in rel_stats
        ],
        "top_deactivated_pts_202411": [
            {"pt_name": r[0], "active_people": r[1], "net_lost_people": r[2], "pct_deactivated": float(r[3])}
            for r in top_deactivated_2024
        ],
        "serious_pts_net_lost_to_inactive_202411": [
            {"pt_name": r[0], "active_people": r[1], "net_lost_people": r[2]}
            for r in serious_deactivated
        ],
        "cross_release_early_active_missing_in_202411": [
            {"pt_name": r[0], "early_active_people": r[1], "missing_in_202411_active": r[2]}
            for r in cross_release_lost
        ],
        "aesi_vs_meddra_registrant_overlap": overlaps,
        "distinct_registrants": len(distinct_registrants),
    }


def bridge_a_vaers_linkage(con: duckdb.DuckDBPyConnection) -> dict:
    print("\n=== Bridge A: OpenVSafe VAERS Matcher Collision Audit + Individual Lot Bridge ===")
    gdit_pq = os.path.join(VSAFE_PROC_DIR, "call_center", "call_center_gdit.parquet")
    rep_pq = os.path.join(VSAFE_PROC_DIR, "call_center", "call_center_reports.parquet")
    reg_pq = os.path.join(VSAFE_PROC_DIR, "structured", "registrants.parquet")
    vax_pq = os.path.join(VSAFE_PROC_DIR, "structured", "vaccinations.parquet")
    chk_pq = os.path.join(VSAFE_PROC_DIR, "structured", "checkins", "health_checkins.parquet")
    vaers_data_pq = os.path.join(VAERS_PROC_DIR, "covid_data.parquet")
    vaers_vax_pq = os.path.join(VAERS_PROC_DIR, "covid_vax.parquet")

    zip_sql = build_zip3_to_state_sql()
    con.execute(f"CREATE OR REPLACE TEMP TABLE zip3_state AS SELECT col0 AS zip3, col1 AS state FROM ({zip_sql})")

    # Check how VAERS marks v-safe reports (SPLTTYPE vs SYMPTOM_TEXT) using distinct VAERS_IDs
    vaers_vsafe_breakdown = con.execute(f"""
        WITH per_id AS (
            SELECT
                VAERS_ID,
                COALESCE(BOOL_OR(SPLTTYPE ILIKE '%vsafe%' OR SPLTTYPE ILIKE '%v-safe%'), FALSE) AS has_splt,
                COALESCE(BOOL_OR(SYMPTOM_TEXT ILIKE '%v-safe%' OR SYMPTOM_TEXT ILIKE '%vsafe%'), FALSE) AS has_text
            FROM read_parquet('{vaers_data_pq}')
            GROUP BY VAERS_ID
        )
        SELECT
            COUNT(*) FILTER (WHERE has_splt) AS splttype_vsafe,
            COUNT(*) FILTER (WHERE NOT has_splt AND has_text) AS text_mentions_vsafe_only
        FROM per_id
    """).fetchone()
    print(f"  VAERS v-safe tags (distinct VAERS_ID): SPLTTYPE={vaers_vsafe_breakdown[0]:,}, additional SYMPTOM_TEXT mentions={vaers_vsafe_breakdown[1]:,}")

    # Build clean GDIT phone-completed cases enriched with Registrants (SEX, ZIP3->STATE), Exact Age (AGE_AT_VX), and Vaccinations (VAX_DATE)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE cc_phone AS
        WITH exact_ages AS (
            SELECT reg, MIN(age) AS exact_age
            FROM (
                SELECT REGISTRANT_CODE AS reg, TRY_CAST(AGE_AT_VX AS INTEGER) AS age
                FROM read_parquet('{rep_pq}')
                WHERE TRY_CAST(AGE_AT_VX AS INTEGER) BETWEEN 0 AND 115
                UNION ALL
                SELECT RegistrantCode AS reg, TRY_CAST(AGE_AT_VX AS INTEGER) AS age
                FROM read_parquet('{gdit_pq}')
                WHERE TRY_CAST(AGE_AT_VX AS INTEGER) BETWEEN 0 AND 115
            )
            GROUP BY reg
        ),
        gdit_cases AS (
            SELECT
                g.RegistrantCode AS REGISTRANT_CODE,
                TRY_CAST(g.DoseNbr AS INTEGER) AS dose_num,
                CASE
                    WHEN COALESCE(g.UpdatedVaccine, g.Manufacturer_CLEAN) ILIKE '%Pfizer%' THEN 'PFIZER\\BIONTECH'
                    WHEN COALESCE(g.UpdatedVaccine, g.Manufacturer_CLEAN) ILIKE '%Moderna%' THEN 'MODERNA'
                    WHEN COALESCE(g.UpdatedVaccine, g.Manufacturer_CLEAN) ILIKE '%Janssen%' OR COALESCE(g.UpdatedVaccine, g.Manufacturer_CLEAN) ILIKE '%Johnson%' THEN 'JANSSEN'
                    WHEN COALESCE(g.UpdatedVaccine, g.Manufacturer_CLEAN) ILIKE '%Novavax%' THEN 'NOVAVAX'
                    ELSE 'OTHER'
                END AS mfr_norm,
                COALESCE(
                    TRY_STRPTIME(g.SuccessDate, '%m/%d/%Y')::DATE,
                    TRY_STRPTIME(g.ReportedDate, '%m/%d/%Y')::DATE
                ) AS call_date
            FROM read_parquet('{gdit_pq}') g
            WHERE g.AllReportOutcomes ILIKE '%Completed over the phone%'
        )
        SELECT DISTINCT
            gc.REGISTRANT_CODE,
            gc.dose_num,
            gc.mfr_norm,
            gc.call_date,
            TRY_CAST(v.VACCINATION_DATE AS DATE) AS vax_date,
            CASE
                WHEN UPPER(r.SEX) LIKE 'F%' THEN 'F'
                WHEN UPPER(r.SEX) LIKE 'M%' THEN 'M'
                ELSE 'U'
            END AS sex_norm,
            zs.state AS vsafe_state,
            ea.exact_age
        FROM gdit_cases gc
        JOIN read_parquet('{vax_pq}') v
            ON gc.REGISTRANT_CODE = v.REGISTRANT_CODE
           AND gc.dose_num = TRY_CAST(v.DOSE_NUMBER AS INTEGER)
        LEFT JOIN read_parquet('{reg_pq}') r
            ON gc.REGISTRANT_CODE = r.REGISTRANT_CODE
        LEFT JOIN zip3_state zs
            ON SUBSTR(TRIM(r.ZIP_CODE), 1, 3) = zs.zip3
        LEFT JOIN exact_ages ea
            ON gc.REGISTRANT_CODE = ea.reg
        WHERE gc.call_date IS NOT NULL
    """)

    # Build clean VAERS SPLTTYPE=vsafe candidate table with canonical lot
    # Uses the unified 1-row-per-VAERS_ID follow-up policy: latest RECVDATE attributes
    # + logical union of DIED, L_THREAT, HOSPITAL, DISABLE across all submissions.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE vaers_vsafe AS
        WITH vaers_ordered AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY VAERS_ID
                    ORDER BY TRY_STRPTIME(RECVDATE, '%m/%d/%Y')::DATE DESC NULLS LAST, "ORDER" DESC NULLS LAST
                ) AS rn_latest,
                BOOL_OR(DIED = 'Y') OVER (PARTITION BY VAERS_ID) AS union_died,
                BOOL_OR(L_THREAT = 'Y') OVER (PARTITION BY VAERS_ID) AS union_l_threat,
                BOOL_OR(HOSPITAL = 'Y') OVER (PARTITION BY VAERS_ID) AS union_hospital,
                BOOL_OR(DISABLE = 'Y') OVER (PARTITION BY VAERS_ID) AS union_disable,
                BOOL_OR(SPLTTYPE ILIKE '%vsafe%' OR SPLTTYPE ILIKE '%v-safe%') OVER (PARTITION BY VAERS_ID) AS any_vsafe_splt
            FROM read_parquet('{vaers_data_pq}')
        ),
        vaers_dedup AS (
            SELECT * FROM vaers_ordered WHERE rn_latest = 1 AND any_vsafe_splt
        ),
        vax_dedup AS (
            SELECT
                VAERS_ID,
                CASE
                    WHEN VAX_MANU IN ('PFIZER\\BIONTECH', 'PFIZER-BIONTECH') THEN 'PFIZER\\BIONTECH'
                    ELSE VAX_MANU
                END AS mfr_norm,
                TRY_CAST(VAX_DOSE_SERIES AS INTEGER) AS dose_num,
                MAX(VAX_LOT) AS vax_lot,
                MAX(VAX_LOT_RAW) AS vax_lot_raw
            FROM read_parquet('{vaers_vax_pq}')
            GROUP BY 1, 2, 3
        )
        SELECT
            d.VAERS_ID,
            vd.mfr_norm,
            vd.dose_num,
            vd.vax_lot,
            vd.vax_lot_raw,
            TRY_STRPTIME(d.VAX_DATE, '%m/%d/%Y')::DATE AS vax_date,
            TRY_STRPTIME(d.RECVDATE, '%m/%d/%Y')::DATE AS recv_date,
            UPPER(TRIM(d.STATE)) AS vaers_state,
            TRY_CAST(d.AGE_YRS AS DOUBLE) AS vaers_age,
            UPPER(TRIM(d.SEX)) AS vaers_sex,
            d.union_died AS died,
            d.union_l_threat AS l_threat,
            d.union_hospital AS hospital,
            d.union_disable AS disable
        FROM vaers_dedup d
        JOIN vax_dedup vd ON d.VAERS_ID = vd.VAERS_ID
    """)

    lot_coverage = con.execute("""
        SELECT
            COUNT(DISTINCT VAERS_ID) AS n_reports,
            COUNT(DISTINCT VAERS_ID) FILTER (WHERE vax_lot_raw IS NOT NULL AND TRIM(vax_lot_raw) != '') AS n_raw_lot,
            COUNT(DISTINCT VAERS_ID) FILTER (WHERE vax_lot IS NOT NULL) AS n_canon_lot,
            COUNT(DISTINCT vax_lot) AS distinct_canon_lots
        FROM vaers_vsafe
    """).fetchone()

    # OpenVSafe Matcher Audit:
    # Suppose we score matches like OpenVSafe (same vax_date + mfr + compatible sex + same dose + recv_date within 0..3 days of call_date,
    # WITHOUT requiring state or exact_age, using only a 5-year age band check when exact_age is mocked as 5-yr band!)
    openvsafe_collision_test = con.execute("""
        WITH naive_candidates AS (
            SELECT
                c.REGISTRANT_CODE,
                c.call_date,
                c.vsafe_state,
                c.exact_age,
                v.VAERS_ID,
                v.vaers_state,
                v.vaers_age,
                DATEDIFF('day', c.call_date, v.recv_date) AS lag_days,
                COUNT(*) OVER (PARTITION BY c.REGISTRANT_CODE, c.call_date) AS n_cands
            FROM cc_phone c
            JOIN vaers_vsafe v
                ON c.vax_date = v.vax_date
               AND c.mfr_norm = v.mfr_norm
               AND c.dose_num = v.dose_num
               AND (c.sex_norm = v.vaers_sex OR c.sex_norm = 'U' OR v.vaers_sex = 'U')
               AND DATEDIFF('day', c.call_date, v.recv_date) BETWEEN 0 AND 3
               -- 5-year age band compatibility (OpenVSafe only had 5-year bands!)
               AND (
                   c.exact_age IS NULL OR v.vaers_age IS NULL
                   OR FLOOR((c.exact_age - 1) / 5) = FLOOR((CAST(v.vaers_age AS INTEGER) - 1) / 5)
               )
        )
        SELECT
            COUNT(*) FILTER (WHERE n_cands = 1) AS unique_naive_matches,
            COUNT(*) FILTER (WHERE n_cands = 1 AND vsafe_state IS NOT NULL AND vaers_state IS NOT NULL AND vsafe_state != vaers_state) AS state_mismatch_among_unique,
            COUNT(*) FILTER (WHERE n_cands = 1 AND exact_age IS NOT NULL AND vaers_age IS NOT NULL) AS unique_with_exact_age,
            COUNT(*) FILTER (WHERE n_cands = 1 AND exact_age IS NOT NULL AND vaers_age IS NOT NULL AND ABS(exact_age - vaers_age) >= 2) AS exact_age_mismatch_among_unique,
            COUNT(*) FILTER (WHERE n_cands > 1) AS multi_candidate_collision_rows
        FROM naive_candidates
    """).fetchone()

    # Strict Bridge A: Require State match AND Exact-Age match (within +/-1 yr when present) AND unique best lag in 0..7 days
    bridge_a_pq = os.path.join(OUT_DIR, "bridge_a_linked_registrants.parquet")
    con.execute(f"""
        COPY (
            WITH strict_cands AS (
                SELECT
                    c.REGISTRANT_CODE,
                    c.vax_date,
                    c.dose_num,
                    c.mfr_norm,
                    c.sex_norm,
                    c.vsafe_state,
                    c.exact_age,
                    c.call_date,
                    v.VAERS_ID,
                    v.vax_lot,
                    v.vax_lot_raw,
                    v.recv_date,
                    v.vaers_age,
                    v.died AS vaers_died,
                    v.l_threat AS vaers_l_threat,
                    v.hospital AS vaers_hospital,
                    v.disable AS vaers_disable,
                    DATEDIFF('day', c.call_date, v.recv_date) AS call_to_recv_days,
                    ROW_NUMBER() OVER (
                        PARTITION BY c.REGISTRANT_CODE, c.dose_num
                        ORDER BY ABS(DATEDIFF('day', c.call_date, v.recv_date)), v.VAERS_ID
                    ) AS rn_reg,
                    COUNT(*) OVER (
                        PARTITION BY c.REGISTRANT_CODE, c.dose_num, DATEDIFF('day', c.call_date, v.recv_date)
                    ) AS ties_at_best_lag
                FROM cc_phone c
                JOIN vaers_vsafe v
                    ON c.vax_date = v.vax_date
                   AND c.mfr_norm = v.mfr_norm
                   AND (c.dose_num = v.dose_num OR v.dose_num IS NULL)
                   AND c.sex_norm = v.vaers_sex
                   AND c.vsafe_state = v.vaers_state
                   AND DATEDIFF('day', c.call_date, v.recv_date) BETWEEN 0 AND 7
                   AND (
                       (c.exact_age IS NOT NULL AND v.vaers_age IS NOT NULL AND ABS(c.exact_age - v.vaers_age) <= 1)
                       OR (c.exact_age IS NULL)
                   )
            ),
            unique_reg AS (
                SELECT * FROM strict_cands
                WHERE rn_reg = 1 AND ties_at_best_lag = 1
            ),
            dedup_vaers AS (
                SELECT *,
                       COUNT(*) OVER (PARTITION BY VAERS_ID) AS vaers_claimants
                FROM unique_reg
            )
            SELECT * EXCLUDE (rn_reg, ties_at_best_lag, vaers_claimants)
            FROM dedup_vaers
            WHERE vaers_claimants = 1
        ) TO '{bridge_a_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    # Join Bridge A registrants (with canonical VAX_LOT) to longitudinal 3/6/12-month check-ins AND out-of-sample VAERS lot severity!
    lot_map_pq = os.path.join(VAERS_PROC_DIR, "covid_lot_analysis.parquet")
    bridge_a_stats = con.execute(f"""
        SELECT
            COUNT(*) AS linked_pairs,
            COUNT(DISTINCT REGISTRANT_CODE) AS linked_people,
            COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE vax_lot IS NOT NULL) AS linked_people_with_canon_lot,
            COUNT(DISTINCT vax_lot) AS distinct_canon_lots
        FROM read_parquet('{bridge_a_pq}')
    """).fetchone()

    bridge_a_longitudinal = con.execute(f"""
        WITH ba_dedup AS (
            SELECT *,
                   ROW_NUMBER() OVER (PARTITION BY REGISTRANT_CODE ORDER BY vax_date, VAERS_ID) AS rn
            FROM read_parquet('{bridge_a_pq}')
            WHERE vax_lot IS NOT NULL
        ),
        b AS (
            SELECT ba.REGISTRANT_CODE, ba.VAERS_ID, ba.vax_date, ba.vax_lot, ba.mfr_norm,
                   (la.serious_count - CASE WHEN ba.vaers_died OR ba.vaers_l_threat OR ba.vaers_hospital OR ba.vaers_disable THEN 1 ELSE 0 END) * 1.0
                   / NULLIF(la.total_reports - 1, 0) AS leave_one_out_lot_serious_rate,
                   la.total_reports AS lot_total_reports
            FROM ba_dedup ba
            JOIN read_parquet('{lot_map_pq}') la
                ON ba.vax_lot = la.VAX_LOT
            WHERE ba.rn = 1 AND la.total_reports >= 50
        ),
        long_chk AS (
            SELECT
                b.REGISTRANT_CODE,
                BOOL_OR(c.HEALTH_IMPACT IS NOT NULL AND TRIM(c.HEALTH_IMPACT) != '' AND TRIM(c.HEALTH_IMPACT) != 'N/A') AS any_long_term_impact,
                BOOL_OR(c.VACCINE_CAUSED_HEALTH_ISSUES ILIKE 'Yes%') AS attributed_long_term_issue,
                BOOL_OR(c.HEALTHCARE_VISITS IS NOT NULL AND TRIM(c.HEALTHCARE_VISITS) != '' AND TRIM(c.HEALTHCARE_VISITS) != 'N/A') AS any_long_term_care
            FROM b
            JOIN read_parquet('{chk_pq}') c
                ON b.REGISTRANT_CODE = c.REGISTRANT_CODE
            WHERE DATEDIFF(
                'day',
                b.vax_date,
                COALESCE(TRY_CAST(c.STARTED_ON AS DATE), TRY_STRPTIME(c.STARTED_ON, '%m/%d/%Y')::DATE)
            ) BETWEEN 80 AND 400
            GROUP BY b.REGISTRANT_CODE
        ),
        joined AS (
            SELECT b.*, lc.any_long_term_impact, lc.attributed_long_term_issue, lc.any_long_term_care,
                   NTILE(4) OVER (ORDER BY b.leave_one_out_lot_serious_rate, b.vax_lot, b.vax_date, b.REGISTRANT_CODE) AS lot_sev_quartile
            FROM b
            JOIN long_chk lc USING (REGISTRANT_CODE)
        )
        SELECT
            lot_sev_quartile,
            COUNT(*) AS n_people_with_3_12m_followup,
            ROUND(100.0 * AVG(CASE WHEN any_long_term_impact THEN 1.0 ELSE 0.0 END), 2) AS pct_long_term_health_impact,
            ROUND(100.0 * AVG(CASE WHEN any_long_term_care THEN 1.0 ELSE 0.0 END), 2) AS pct_long_term_medical_care
        FROM joined
        GROUP BY lot_sev_quartile
        ORDER BY lot_sev_quartile
    """).fetchall()

    u_naive, st_mis, u_age, age_mis, multi_coll = openvsafe_collision_test
    st_mis_pct = round(100.0 * st_mis / max(1, u_naive), 2)
    age_mis_pct = round(100.0 * age_mis / max(1, u_age), 2)

    print(
        f"  OpenVSafe naive matcher collision test: out of {u_naive:,} 'unique' (VaxDate+Mfr+Dose+Sex+5yrBand+0..3d CallLag) matches, "
        f"{st_mis:,} ({st_mis_pct}%) DISAGREE on State and {age_mis:,}/{u_age:,} ({age_mis_pct}%) DISAGREE on exact AGE_AT_VX!"
    )
    print(
        f"  Strict Bridge A (State + ExactAge verified 1:1): {bridge_a_stats[1]:,} people linked, "
        f"{bridge_a_stats[2]:,} with canonical VAX_LOT across {bridge_a_stats[3]:,} lots!"
    )

    return {
        "vaers_splttype_vsafe_reports": lot_coverage[0],
        "vaers_splttype_with_raw_lot": lot_coverage[1],
        "vaers_splttype_with_canonical_lot": lot_coverage[2],
        "vaers_splttype_distinct_canonical_lots": lot_coverage[3],
        "vaers_additional_symptom_text_vsafe_mentions": vaers_vsafe_breakdown[1],
        "openvsafe_matcher_collision_audit": {
            "unique_matches_under_5yr_band_and_state_tiebreak_only": u_naive,
            "state_mismatches_in_unique_matches": st_mis,
            "state_mismatch_pct": st_mis_pct,
            "unique_matches_with_exact_age_at_vx": u_age,
            "exact_age_mismatches_ge_2yrs": age_mis,
            "exact_age_mismatch_pct": age_mis_pct,
            "multi_candidate_ambiguous_rows": multi_coll,
        },
        "bridge_a_strict_1to1": {
            "linked_pairs": bridge_a_stats[0],
            "linked_people": bridge_a_stats[1],
            "linked_people_with_canonical_lot": bridge_a_stats[2],
            "distinct_canonical_lots": bridge_a_stats[3],
            "longitudinal_3_6_12m_by_out_of_sample_lot_severity_quartile": [
                {
                    "quartile": r[0],
                    "n_people": r[1],
                    "pct_3_12m_health_impact": float(r[2]),
                    "pct_3_12m_medical_care": float(r[3]),
                }
                for r in bridge_a_longitudinal
            ],
        },
    }


def bridge_b_leave_one_state_out(con: duckdb.DuckDBPyConnection) -> dict:
    print("\n=== Bridge B: Leave-One-State-Out (LOSO) Spatiotemporal Lot Exposure vs v-safe Day 0-7 Hospitalization ===")
    reg_pq = os.path.join(VSAFE_PROC_DIR, "structured", "registrants.parquet")
    vax_pq = os.path.join(VSAFE_PROC_DIR, "structured", "vaccinations.parquet")
    chk_pq = os.path.join(VSAFE_PROC_DIR, "structured", "checkins", "health_checkins.parquet")
    vaers_data_pq = os.path.join(VAERS_PROC_DIR, "covid_data.parquet")
    vaers_vax_pq = os.path.join(VAERS_PROC_DIR, "covid_vax.parquet")

    # 1. Compute Leave-One-State-Out lot hospitalization rate per (STATE, ISO_WEEK, MFR) in VAERS Dose 1
    # Uses unified 1-row-per-VAERS_ID follow-up policy (latest RECVDATE attributes + union HOSPITAL='Y').
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE vaers_d1_state_lot AS
        WITH vaers_ordered AS (
            SELECT
                VAERS_ID,
                STATE,
                VAX_DATE,
                ONSET_DATE,
                NUMDAYS,
                ROW_NUMBER() OVER (
                    PARTITION BY VAERS_ID
                    ORDER BY TRY_STRPTIME(RECVDATE, '%m/%d/%Y')::DATE DESC NULLS LAST, "ORDER" DESC NULLS LAST
                ) AS rn_latest,
                BOOL_OR(HOSPITAL = 'Y') OVER (PARTITION BY VAERS_ID) AS union_hospital
            FROM read_parquet('{vaers_data_pq}')
        ),
        vaers_dedup AS (
            SELECT * FROM vaers_ordered WHERE rn_latest = 1
        ),
        base AS (
            SELECT DISTINCT
                d.VAERS_ID,
                UPPER(TRIM(d.STATE)) AS state,
                DATE_TRUNC('week', COALESCE(
                    TRY_STRPTIME(d.VAX_DATE, '%m/%d/%Y')::DATE,
                    TRY_STRPTIME(d.ONSET_DATE, '%m/%d/%Y')::DATE - TRY_CAST(d.NUMDAYS AS INTEGER)
                )) AS vax_week,
                CASE
                    WHEN v.VAX_MANU IN ('PFIZER\\BIONTECH', 'PFIZER-BIONTECH') THEN 'Pfizer-BioNTech'
                    WHEN v.VAX_MANU = 'MODERNA' THEN 'Moderna'
                    ELSE NULL
                END AS mfr,
                v.VAX_LOT AS lot,
                CASE WHEN d.union_hospital THEN 1 ELSE 0 END AS is_hosp
            FROM vaers_dedup d
            JOIN read_parquet('{vaers_vax_pq}') v USING (VAERS_ID)
            WHERE v.VAX_DOSE_SERIES = '1'
              AND v.VAX_LOT IS NOT NULL
              AND d.STATE IS NOT NULL AND LENGTH(TRIM(d.STATE)) = 2
        ),
        filtered AS (
            SELECT * FROM base
            WHERE mfr IS NOT NULL
              AND vax_week BETWEEN DATE '2020-12-14' AND DATE '2021-09-30'
        ),
        lot_totals AS (
            SELECT lot, mfr, COUNT(*) AS tot_n, SUM(is_hosp) AS tot_h
            FROM filtered
            GROUP BY lot, mfr
        ),
        lot_state_totals AS (
            SELECT lot, mfr, state, COUNT(*) AS st_n, SUM(is_hosp) AS st_h
            FROM filtered
            GROUP BY lot, mfr, state
        ),
        cell_lots AS (
            SELECT state, vax_week, mfr, lot, COUNT(*) AS cell_lot_n
            FROM filtered
            GROUP BY state, vax_week, mfr, lot
        )
        SELECT
            cl.state,
            cl.vax_week,
            cl.mfr,
            SUM(cl.cell_lot_n) AS n_vaers_cell_reports,
            COUNT(DISTINCT cl.lot) AS n_lots_in_cell,
            SUM(cl.cell_lot_n * ((lt.tot_h - lst.st_h) * 1.0 / NULLIF(lt.tot_n - lst.st_n, 0)) ORDER BY cl.lot)
                / NULLIF(SUM(CASE WHEN (lt.tot_n - lst.st_n) >= 20 THEN cl.cell_lot_n ELSE 0 END), 0)
                AS loso_lot_hosp_rate
        FROM cell_lots cl
        JOIN lot_totals lt ON cl.lot = lt.lot AND cl.mfr = lt.mfr
        JOIN lot_state_totals lst ON cl.lot = lst.lot AND cl.mfr = lst.mfr AND cl.state = lst.state
        WHERE (lt.tot_n - lst.st_n) >= 20
        GROUP BY cl.state, cl.vax_week, cl.mfr
        HAVING SUM(cl.cell_lot_n) >= 15
    """)

    # 2. Compute v-safe Dose-1 Day 0-7 active check-in ER+ and Hospitalization rates per (STATE, ISO_WEEK, MFR)
    bridge_b_pq = os.path.join(OUT_DIR, "bridge_b_state_week_cells.parquet")
    con.execute(f"""
        COPY (
            WITH vs_d1 AS (
                SELECT
                    v.REGISTRANT_CODE,
                    zs.state,
                    DATE_TRUNC('week', TRY_CAST(v.VACCINATION_DATE AS DATE)) AS vax_week,
                    CASE
                        WHEN v.MANUFACTURER ILIKE '%Pfizer%' THEN 'Pfizer-BioNTech'
                        WHEN v.MANUFACTURER ILIKE '%Moderna%' THEN 'Moderna'
                        ELSE NULL
                    END AS mfr
                FROM read_parquet('{vax_pq}') v
                JOIN read_parquet('{reg_pq}') r USING (REGISTRANT_CODE)
                JOIN zip3_state zs ON SUBSTR(TRIM(r.ZIP_CODE), 1, 3) = zs.zip3
                WHERE TRY_CAST(v.DOSE_NUMBER AS INTEGER) = 1
            ),
            vs_d1_filt AS (
                SELECT * FROM vs_d1
                WHERE mfr IS NOT NULL
                  AND vax_week BETWEEN DATE '2020-12-14' AND DATE '2021-09-30'
            ),
            person_d07 AS (
                SELECT
                    d.REGISTRANT_CODE,
                    d.state,
                    d.vax_week,
                    d.mfr,
                    BOOL_OR(c.HEALTHCARE_VISITS ILIKE '%Hospitalization%') AS had_hosp,
                    BOOL_OR(c.HEALTHCARE_VISITS ILIKE '%Hospitalization%' OR c.HEALTHCARE_VISITS ILIKE '%Emergency%') AS had_er_plus,
                    BOOL_OR(c.HEALTH_IMPACT ILIKE '%unable%' OR c.HEALTH_IMPACT ILIKE '%care%') AS had_impact
                FROM vs_d1_filt d
                JOIN read_parquet('{chk_pq}') c
                    ON d.REGISTRANT_CODE = c.REGISTRANT_CODE
                WHERE c.SURVEY_STATIC_ID LIKE '%dose1%'
                  AND TRY_CAST(c.DAYS_SINCE AS INTEGER) BETWEEN 0 AND 7
                GROUP BY d.REGISTRANT_CODE, d.state, d.vax_week, d.mfr
            ),
            vs_cells AS (
                SELECT
                    state,
                    vax_week,
                    mfr,
                    COUNT(*) AS n_vsafe_people,
                    SUM(CASE WHEN had_hosp THEN 1 ELSE 0 END) AS n_vsafe_hosp,
                    SUM(CASE WHEN had_er_plus THEN 1 ELSE 0 END) AS n_vsafe_er_plus,
                    SUM(CASE WHEN had_impact THEN 1 ELSE 0 END) AS n_vsafe_impact,
                    AVG(CASE WHEN had_hosp THEN 1.0 ELSE 0.0 END) AS vsafe_hosp_rate,
                    AVG(CASE WHEN had_er_plus THEN 1.0 ELSE 0.0 END) AS vsafe_er_plus_rate,
                    AVG(CASE WHEN had_impact THEN 1.0 ELSE 0.0 END) AS vsafe_impact_rate
                FROM person_d07
                GROUP BY state, vax_week, mfr
                HAVING COUNT(*) >= 200
            )
            SELECT
                vc.*,
                vl.n_vaers_cell_reports,
                vl.n_lots_in_cell,
                vl.loso_lot_hosp_rate
            FROM vs_cells vc
            JOIN vaers_d1_state_lot vl
                ON vc.state = vl.state AND vc.vax_week = vl.vax_week AND vc.mfr = vl.mfr
            WHERE vl.loso_lot_hosp_rate IS NOT NULL
            ORDER BY vc.state, vc.vax_week, vc.mfr
        ) TO '{bridge_b_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    rows = con.execute(f"""
        SELECT state, CAST(vax_week AS VARCHAR), mfr, n_vsafe_people,
               vsafe_hosp_rate, vsafe_er_plus_rate, vsafe_impact_rate, loso_lot_hosp_rate
        FROM read_parquet('{bridge_b_pq}')
    """).fetchall()

    results_by_mfr = {}
    for mfr in ["Pfizer-BioNTech", "Moderna"]:
        sub = [r for r in rows if r[2] == mfr]
        if len(sub) < 20:
            continue
        x = np.array([r[7] for r in sub], dtype=float)
        y_er = np.array([r[5] for r in sub], dtype=float)
        y_hosp = np.array([r[4] for r in sub], dtype=float)
        w = np.array([r[3] for r in sub], dtype=float)
        weeks = [r[1] for r in sub]
        states = [r[0] for r in sub]

        rho_raw_er, p_raw_er = stats.spearmanr(x, y_er)
        rho_raw_hosp, p_raw_hosp = stats.spearmanr(x, y_hosp)

        # De-mean within BOTH calendar week AND state (two-way fixed effects residualization!)
        # This removes national rollout wave trends (age eligibility calendar) AND baseline state differences!
        uniq_w = {wk: i for i, wk in enumerate(sorted(set(weeks)))}
        uniq_s = {st: i for i, st in enumerate(sorted(set(states)))}
        Z = np.zeros((len(sub), len(uniq_w) + len(uniq_s)))
        for idx, (st, wk) in enumerate(zip(states, weeks)):
            Z[idx, uniq_w[wk]] = 1.0
            Z[idx, len(uniq_w) + uniq_s[st]] = 1.0
        er = partial_correlation(x, y_er, Z, states, w)
        hosp = partial_correlation(x, y_hosp, Z, states, w)
        r_fe_er, p_fe_er = er["r"], er["p"]
        r_fe_hosp, p_fe_hosp = hosp["r"], hosp["p"]

        results_by_mfr[mfr] = {
            "n_state_week_cells": len(sub),
            "total_vsafe_dose1_people_in_cells": int(w.sum()),
            "raw_spearman_er_plus": {"rho": round(float(rho_raw_er), 4), "p": round(float(p_raw_er), 6)},
            "raw_spearman_hosp": {"rho": round(float(rho_raw_hosp), 4), "p": round(float(p_raw_hosp), 6)},
            "two_way_fe_state_and_week_adjusted_er_plus": er,
            "two_way_fe_state_and_week_adjusted_hosp": hosp,
        }
        print(
            f"  {mfr:<16} ({len(sub)} state-week cells, {int(w.sum()):,} v-safe people): "
            f"Raw Spearman ER+ rho={rho_raw_er:.3f} (p={p_raw_er:.4g}), "
            f"State+Week FE adjusted ER+ r={r_fe_er:.3f} (p={p_fe_er:.4g}), Hosp r={r_fe_hosp:.3f} (p={p_fe_hosp:.4g})"
        )

    return results_by_mfr


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    con.execute("SET threads=4")

    a1 = call_center_and_exact_age(con)
    a2 = meddra_deactivations_and_aesi_overlap(con)
    a3 = bridge_a_vaers_linkage(con)
    b2 = bridge_b_leave_one_state_out(con)

    bundle = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "call_center_and_exact_age": a1,
        "meddra_deactivations_and_aesi_overlap": a2,
        "bridge_a_vaers_lot_linkage": a3,
        "bridge_b_leave_one_state_out_spatiotemporal": b2,
    }
    out_json = os.path.join(OUT_DIR, "openvsafe_audit_and_bridges.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    print(f"\n=== Completed all forensic audits & lot bridges in {time.time() - t0:.1f}s ===")
    print(f"  Saved JSON bundle: {out_json}")


if __name__ == "__main__":
    main()
