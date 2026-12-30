"""
Survivorship Bias Analysis

Quantifies the selection effect in v-safe data: people who did not
return for dose 2 had different adverse event profiles during their
dose-1 experience compared to those who continued.

Cohort and analysis rules:
  - mRNA only: excludes Janssen (single-dose vaccine)
  - Equalized window: DAYS_SINCE 0-7 only (daily phase both cohorts share)
  - ILIKE for case-insensitive matching
  - TRY_CAST for DOSE_NUMBER
  - Association language, not causal claims
  - INNER JOIN: only people with at least one check-in in the window
  - One row per registrant (deduped on REGISTRANT_CODE)

Output: $VSAFE_DATA_DIR/vsafe/processed/survivorship/

Usage:
    python pipeline/survivorship_bias.py
"""

import os
import sys
import time
import duckdb
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import VSAFE_PROC_DIR

OUTPUT_DIR = os.path.join(VSAFE_PROC_DIR, "survivorship")
CHECKINS = os.path.join(VSAFE_PROC_DIR, "structured", "checkins", "health_checkins.parquet")
VACCINATIONS = os.path.join(VSAFE_PROC_DIR, "structured", "vaccinations.parquet")
SCORED_DIR = os.path.join(VSAFE_PROC_DIR, "scored_redacted")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    con.execute("SET threads=1")
    con.execute("SET preserve_insertion_order=false")

    t0 = time.time()

    # === Step 1: mRNA-only dose cohorts ===
    print("=== Step 1: mRNA-only dose cohorts ===", flush=True)

    # One row per registrant for dose-1 mRNA (Pfizer or Moderna)
    # If someone has dose-1 records for both manufacturers, take the first
    cohort_path = os.path.join(OUTPUT_DIR, "_cohort_tmp.parquet")
    con.execute(f"""
        COPY (
            WITH dose1 AS (
                SELECT REGISTRANT_CODE, MANUFACTURER, VACCINATION_DATE as dose1_date,
                       ROW_NUMBER() OVER (PARTITION BY REGISTRANT_CODE ORDER BY VACCINATION_DATE) as rn
                FROM read_parquet('{VACCINATIONS}')
                WHERE DOSE_NUMBER = 1
                  AND VACCINATION_DATE IS NOT NULL
                  AND MANUFACTURER IN ('Moderna', 'Pfizer-BioNTech')
            ),
            dose2_people AS (
                SELECT d1.REGISTRANT_CODE
                FROM dose1 d1
                JOIN read_parquet('{VACCINATIONS}') v2
                  ON d1.REGISTRANT_CODE = v2.REGISTRANT_CODE
                WHERE d1.rn = 1
                  AND v2.DOSE_NUMBER = 2
                  AND (v2.VACCINATION_DATE IS NULL OR v2.VACCINATION_DATE > d1.dose1_date)
                GROUP BY d1.REGISTRANT_CODE
            )
            SELECT
                d1.REGISTRANT_CODE,
                d1.MANUFACTURER,
                d1.dose1_date,
                CASE WHEN d2.REGISTRANT_CODE IS NOT NULL THEN 'continued'
                     ELSE 'dropout' END as cohort
            FROM dose1 d1
            LEFT JOIN dose2_people d2 ON d1.REGISTRANT_CODE = d2.REGISTRANT_CODE
            WHERE d1.rn = 1
        ) TO '{cohort_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    stats = con.execute(f"""
        SELECT cohort, MANUFACTURER, COUNT(*) as n
        FROM read_parquet('{cohort_path}')
        GROUP BY cohort, MANUFACTURER
        ORDER BY MANUFACTURER, cohort
    """).fetchall()

    total_d1 = sum(r[2] for r in stats)
    total_dropout = sum(r[2] for r in stats if r[0] == 'dropout')
    total_continued = sum(r[2] for r in stats if r[0] == 'continued')

    print(f"  mRNA dose-1: {total_d1:,}")
    print(f"  Continued to dose 2: {total_continued:,}")
    print(f"  Dropout: {total_dropout:,} ({total_dropout / total_d1 * 100:.1f}%)")
    print()
    for mfr, cohort, n in [(r[1], r[0], r[2]) for r in stats]:
        print(f"    {mfr}: {cohort} = {n:,}")

    # === Step 2: Dose-1 check-in severity per person ===
    # ONLY dose-1 check-ins (SURVEY_STATIC_ID LIKE '%dose1%')
    print("\n=== Step 2: Per-person dose-1 check-in severity ===", flush=True)

    severity_path = os.path.join(OUTPUT_DIR, "_severity_tmp.parquet")
    con.execute(f"""
        COPY (
            SELECT
                REGISTRANT_CODE,
                MAX(CASE
                    WHEN HEALTHCARE_VISITS ILIKE '%Hospitalization%' THEN 3
                    WHEN HEALTHCARE_VISITS ILIKE '%Emergency%' THEN 2
                    WHEN HEALTHCARE_VISITS ILIKE '%urgent%'
                      OR HEALTHCARE_VISITS ILIKE '%Clinic%'
                      OR HEALTHCARE_VISITS ILIKE '%Doctor%'
                      OR HEALTHCARE_VISITS ILIKE '%Telehealth%'
                      OR HEALTHCARE_VISITS ILIKE '%Outpatient%' THEN 1
                    ELSE 0
                END) as max_care_level,
                MAX(CASE
                    WHEN HEADACHE = 'Severe' OR FATIGUE = 'Severe'
                      OR CHILLS = 'Severe' OR FEVER = 'Severe'
                      OR NAUSEA = 'Severe' OR DIARRHEA = 'Severe'
                      OR JOINT_PAINS = 'Severe'
                      OR MUSCLE_OR_BODY_ACHES = 'Severe'
                      OR VOMITING = 'Severe'
                      OR ABDOMINAL_PAIN = 'Severe'
                      OR RASH_OUTSIDE_INJECTION_SITE = 'Severe'
                    THEN 1 ELSE 0
                END) as had_severe_symptom,
                MAX(CASE
                    WHEN HEALTH_IMPACT ILIKE '%unable%' THEN 2
                    WHEN HEALTH_IMPACT ILIKE '%care%' THEN 1
                    WHEN HEALTH_IMPACT IS NOT NULL
                      AND HEALTH_IMPACT != ''
                      AND HEALTH_IMPACT != 'N/A' THEN 1
                    ELSE 0
                END) as max_health_impact,
                MAX(CASE
                    WHEN FEELING_TODAY = 'Poor' THEN 2
                    WHEN FEELING_TODAY = 'Fair' THEN 1
                    ELSE 0
                END) as worst_feeling,
                COUNT(*) as n_checkins
            FROM read_parquet('{CHECKINS}')
            WHERE SURVEY_STATIC_ID LIKE '%dose1%'
              AND TRY_CAST(DAYS_SINCE AS INTEGER) BETWEEN 0 AND 7
            GROUP BY REGISTRANT_CODE
        ) TO '{severity_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    sev_n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{severity_path}')").fetchone()[0]
    print(f"  Dose-1 severity aggregated for {sev_n:,} people")

    # === Step 3: Compare cohorts ===
    print("\n=== Step 3: Dropout vs Continued (dose-1 experience only) ===", flush=True)

    comparison = con.execute(f"""
        SELECT
            co.cohort,
            COUNT(*) as n_people,
            SUM(CASE WHEN cs.max_care_level >= 3 THEN 1 ELSE 0 END) as n_hospitalized,
            SUM(CASE WHEN cs.max_care_level >= 2 THEN 1 ELSE 0 END) as n_er_or_hospital,
            SUM(CASE WHEN cs.max_care_level >= 1 THEN 1 ELSE 0 END) as n_any_care,
            SUM(CASE WHEN cs.had_severe_symptom = 1 THEN 1 ELSE 0 END) as n_severe_symptom,
            SUM(CASE WHEN cs.max_health_impact >= 2 THEN 1 ELSE 0 END) as n_unable_activities,
            SUM(CASE WHEN cs.worst_feeling >= 2 THEN 1 ELSE 0 END) as n_felt_poor,
            ROUND(AVG(COALESCE(cs.n_checkins, 0)), 1) as avg_dose1_checkins
        FROM read_parquet('{cohort_path}') co
        JOIN read_parquet('{severity_path}') cs
            ON co.REGISTRANT_CODE = cs.REGISTRANT_CODE
        GROUP BY co.cohort
        ORDER BY co.cohort
    """).fetchall()

    cols = ["cohort", "n_people", "n_hospitalized", "n_er_or_hospital",
            "n_any_care", "n_severe_symptom", "n_unable_activities",
            "n_felt_poor", "avg_dose1_checkins"]

    results = {}
    for row in comparison:
        results[row[0]] = dict(zip(cols, row))

    print(f"\n  {'Metric':<25s} {'Continued':>12s} {'Dropout':>12s} {'Ratio':>8s}")
    print(f"  {'-'*60}")

    import math

    def wald_ci(a, n_a, b, n_b):
        """Wald 95% CI on risk ratio from integer counts."""
        if a <= 0 or b <= 0 or n_a <= 0 or n_b <= 0:
            return None, None, None
        rr = (a / n_a) / (b / n_b)
        se_ln = math.sqrt(1/a - 1/n_a + 1/b - 1/n_b)
        ci_lo = math.exp(math.log(rr) - 1.96 * se_ln)
        ci_hi = math.exp(math.log(rr) + 1.96 * se_ln)
        return rr, ci_lo, ci_hi

    if "continued" in results and "dropout" in results:
        cont = results["continued"]
        drop = results["dropout"]
        n_c = cont["n_people"]
        n_d = drop["n_people"]
        print(f"  {'N people':<25s} {n_c:>12,} {n_d:>12,}")

        for metric, label in [
            ("n_hospitalized", "% Hospitalized"),
            ("n_er_or_hospital", "% ER or Hospital"),
            ("n_any_care", "% Any Healthcare"),
            ("n_severe_symptom", "% Severe Symptom"),
            ("n_unable_activities", "% Unable Activities"),
            ("n_felt_poor", "% Felt Poor"),
        ]:
            b = cont[metric]  # events in continued
            a = drop[metric]  # events in dropout
            pct_c = 100.0 * b / n_c if n_c > 0 else 0
            pct_d = 100.0 * a / n_d if n_d > 0 else 0
            ratio = pct_d / pct_c if pct_c > 0 else float('inf')
            print(f"  {label:<25s} {pct_c:>12.3f} {pct_d:>12.3f} {ratio:>7.2f}x")
        print(f"  {'Avg Dose-1 Check-ins':<25s} {cont['avg_dose1_checkins']:>12.1f} {drop['avg_dose1_checkins']:>12.1f}")

    # 95% CIs from integer event counts
    print(f"\n  95% confidence intervals (Wald on log RR, from integer counts):")
    for metric, label in [
        ("n_hospitalized", "Hospitalization"),
        ("n_er_or_hospital", "ER or Hospital"),
        ("n_any_care", "Any Healthcare"),
    ]:
        a = drop[metric]
        b = cont[metric]
        rr, ci_lo, ci_hi = wald_ci(a, n_d, b, n_c)
        if rr is not None:
            print(f"    {label}: RR={rr:.2f} (95% CI: {ci_lo:.2f}-{ci_hi:.2f})")

    # === Step 3b: v-safe-dropout vs vaccine-dropout confound ===
    # A "dropout" = no dose-2 in v-safe. But they may have gotten dose-2
    # without logging it. Split dropouts into:
    #   - "active_dropout": still completing surveys past day 21 (engaged
    #     with v-safe, chose not to get dose-2 or got it elsewhere without logging)
    #   - "disengaged": last check-in on day ≤21 (may have left v-safe entirely;
    #     could have gotten dose-2 elsewhere)
    # If active_dropouts still show elevated severity, the finding is robust.
    print("\n=== Step 3b: Dropout confound test ===", flush=True)

    confound_path = os.path.join(OUTPUT_DIR, "_confound_tmp.parquet")
    con.execute(f"""
        COPY (
            SELECT
                co.REGISTRANT_CODE,
                co.cohort,
                MAX(TRY_CAST(c.DAYS_SINCE AS INTEGER)) as max_days_since
            FROM read_parquet('{cohort_path}') co
            JOIN read_parquet('{CHECKINS}') c
                ON co.REGISTRANT_CODE = c.REGISTRANT_CODE
            WHERE c.SURVEY_STATIC_ID LIKE '%dose1%'
            GROUP BY co.REGISTRANT_CODE, co.cohort
        ) TO '{confound_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    # Split dropouts by engagement
    confound = con.execute(f"""
        SELECT
            CASE
                WHEN cf.cohort = 'continued' THEN 'continued'
                WHEN cf.max_days_since > 21 THEN 'active_dropout'
                ELSE 'disengaged'
            END as sub_cohort,
            COUNT(*) as n_people,
            ROUND(AVG(CASE WHEN cs.max_care_level >= 3 THEN 1.0 ELSE 0 END) * 100, 3) as pct_hospitalized,
            ROUND(AVG(CASE WHEN cs.max_care_level >= 2 THEN 1.0 ELSE 0 END) * 100, 3) as pct_er_or_hospital,
            ROUND(AVG(CASE WHEN cs.max_care_level >= 1 THEN 1.0 ELSE 0 END) * 100, 3) as pct_any_care,
            ROUND(AVG(CASE WHEN cs.had_severe_symptom = 1 THEN 1.0 ELSE 0 END) * 100, 3) as pct_severe_symptom,
            ROUND(AVG(CASE WHEN cs.worst_feeling >= 2 THEN 1.0 ELSE 0 END) * 100, 3) as pct_felt_poor,
            ROUND(AVG(COALESCE(cs.n_checkins, 0)), 1) as avg_checkins
        FROM read_parquet('{confound_path}') cf
        JOIN read_parquet('{severity_path}') cs
            ON cf.REGISTRANT_CODE = cs.REGISTRANT_CODE
        GROUP BY sub_cohort
        ORDER BY sub_cohort
    """).fetchall()

    confound_cols = ["sub_cohort", "n_people", "pct_hospitalized", "pct_er_or_hospital",
                     "pct_any_care", "pct_severe_symptom", "pct_felt_poor", "avg_checkins"]

    print(f"\n  {'Sub-cohort':<18s} {'N':>10s} {'%Hosp':>8s} {'%ER+':>8s} {'%Care':>8s} {'%Severe':>8s} {'%Poor':>8s}")
    print(f"  {'-'*70}")
    for row in confound:
        sub, n, hosp, er, care, sev, poor, ck = row
        print(f"  {sub:<18s} {n:>10,} {hosp:>8.3f} {er:>8.3f} {care:>8.3f} {sev:>8.3f} {poor:>8.3f}")

    confound_dict = {r[0]: dict(zip(confound_cols, r)) for r in confound}

    # Also split at day 42 (3-month check-in) for a stricter tier
    confound_strict = con.execute(f"""
        SELECT
            CASE
                WHEN cf.cohort = 'continued' THEN 'continued'
                WHEN cf.max_days_since > 42 THEN 'active_dropout_42'
                ELSE 'other_dropout'
            END as sub_cohort,
            COUNT(*) as n_people,
            ROUND(AVG(CASE WHEN cs.max_care_level >= 3 THEN 1.0 ELSE 0 END) * 100, 3) as pct_hospitalized
        FROM read_parquet('{confound_path}') cf
        JOIN read_parquet('{severity_path}') cs
            ON cf.REGISTRANT_CODE = cs.REGISTRANT_CODE
        GROUP BY sub_cohort
        ORDER BY sub_cohort
    """).fetchall()
    strict_dict = {r[0]: {"n": r[1], "pct_hosp": float(r[2])} for r in confound_strict}

    if "active_dropout_42" in strict_dict:
        ad42 = strict_dict["active_dropout_42"]
        print(f"\n  Stricter tier (surveys past day 42, no dose-2):")
        print(f"    N={ad42['n']:,}, hosp={ad42['pct_hosp']:.3f}%")

    # Subgroup ratios with 95% CIs from integer counts
    confound_int = con.execute(f"""
        SELECT
            CASE
                WHEN cf.cohort = 'continued' THEN 'continued'
                WHEN cf.max_days_since > 21 THEN 'active_dropout'
                ELSE 'disengaged'
            END as sub_cohort,
            COUNT(*) as n_people,
            SUM(CASE WHEN cs.max_care_level >= 3 THEN 1 ELSE 0 END) as n_hosp
        FROM read_parquet('{confound_path}') cf
        JOIN read_parquet('{severity_path}') cs
            ON cf.REGISTRANT_CODE = cs.REGISTRANT_CODE
        GROUP BY sub_cohort
    """).fetchall()
    ci_sub = {r[0]: {"n": r[1], "n_hosp": r[2]} for r in confound_int}

    print(f"\n  Subgroup hospitalization ratios vs continued (with 95% CI):")
    if "continued" in ci_sub:
        b_cont = ci_sub["continued"]["n_hosp"]
        n_cont = ci_sub["continued"]["n"]
        for label, key in [("Active dropout (>day 21)", "active_dropout"),
                           ("Disengaged (<=day 21)", "disengaged")]:
            if key in ci_sub:
                a = ci_sub[key]["n_hosp"]
                n_a = ci_sub[key]["n"]
                rr, ci_lo, ci_hi = wald_ci(a, n_a, b_cont, n_cont)
                if rr is not None:
                    print(f"    {label:30s} RR={rr:.2f} (95% CI: {ci_lo:.2f}-{ci_hi:.2f})")

        # Strict day-42 tier
        r42 = con.execute(f"""
            SELECT COUNT(*) as n,
                   SUM(CASE WHEN cs.max_care_level >= 3 THEN 1 ELSE 0 END) as n_hosp
            FROM read_parquet('{confound_path}') cf
            JOIN read_parquet('{severity_path}') cs
                ON cf.REGISTRANT_CODE = cs.REGISTRANT_CODE
            WHERE cf.cohort != 'continued' AND cf.max_days_since > 42
        """).fetchone()
        rr42, lo42, hi42 = wald_ci(r42[1], r42[0], b_cont, n_cont)
        if rr42 is not None:
            print(f"    {'Active dropout (>day 42)':30s} RR={rr42:.2f} (95% CI: {lo42:.2f}-{hi42:.2f})")

    print(f"\n  Limitation: unlogged second doses cannot be ruled out without")
    print(f"  external vaccination records (e.g., state IIS).")

    # Cleanup confound tmp
    if os.path.exists(confound_path):
        os.remove(confound_path)

    # === Step 4: By manufacturer ===
    print("\n=== Step 4: By manufacturer ===", flush=True)

    by_mfr = con.execute(f"""
        SELECT
            co.MANUFACTURER,
            co.cohort,
            COUNT(*) as n,
            ROUND(AVG(CASE WHEN cs.max_care_level >= 2 THEN 1.0 ELSE 0 END) * 100, 3) as pct_er_plus,
            ROUND(AVG(CASE WHEN cs.had_severe_symptom = 1 THEN 1.0 ELSE 0 END) * 100, 3) as pct_severe,
            ROUND(AVG(CASE WHEN cs.worst_feeling >= 2 THEN 1.0 ELSE 0 END) * 100, 3) as pct_poor,
            ROUND(AVG(COALESCE(cs.n_checkins, 0)), 1) as avg_checkins
        FROM read_parquet('{cohort_path}') co
        JOIN read_parquet('{severity_path}') cs
            ON co.REGISTRANT_CODE = cs.REGISTRANT_CODE
        GROUP BY co.MANUFACTURER, co.cohort
        ORDER BY co.MANUFACTURER, co.cohort
    """).fetchall()

    print(f"\n  {'Mfr':<15s} {'Cohort':<12s} {'N':>10s} {'%ER+':>8s} {'%Severe':>8s} {'%Poor':>8s} {'Chk-ins':>8s}")
    print(f"  {'-'*70}")
    for row in by_mfr:
        mfr, cohort, n, er, sev, poor, ck = row
        print(f"  {str(mfr)[:14]:<15s} {cohort:<12s} {n:>10,} {er:>8.3f} {sev:>8.3f} {poor:>8.3f} {ck:>8.1f}")

    # === Step 5: Free-text severity (equalized days 0-7 after dose 1) ===
    print("\n=== Step 5: Free-text severity (equalized days 0-7 after dose 1) ===", flush=True)

    freetext_comparison = con.execute(f"""
        SELECT
            co.cohort,
            COUNT(*) as n_entries,
            COUNT(DISTINCT s.REGISTRANT_CODE) as n_people,
            ROUND(AVG(s.severity), 4) as avg_severity,
            ROUND(AVG(CASE WHEN s.severity >= 3 THEN 1.0 ELSE 0 END) * 100, 3) as pct_critical,
            ROUND(AVG(CASE WHEN s.severity >= 2 THEN 1.0 ELSE 0 END) * 100, 3) as pct_severe_plus,
            ROUND(AVG(CASE WHEN s.severity >= 1 THEN 1.0 ELSE 0 END) * 100, 3) as pct_moderate_plus
        FROM read_parquet('{SCORED_DIR}/*.parquet') s
        JOIN read_parquet('{cohort_path}') co ON s.REGISTRANT_CODE = co.REGISTRANT_CODE
        WHERE s.SURVEY_STATIC_ID LIKE '%dose1%'
          AND TRY_CAST(s.STARTED_ON AS DATE) IS NOT NULL
          AND DATEDIFF('day', co.dose1_date, TRY_CAST(s.STARTED_ON AS DATE)) BETWEEN 0 AND 7
        GROUP BY co.cohort
        ORDER BY co.cohort
    """).fetchall()

    print(f"\n  {'Cohort':<12s} {'Entries':>10s} {'People':>10s} {'AvgSev':>8s} {'%Crit':>8s} {'%Sev+':>8s} {'%Mod+':>8s}")
    print(f"  {'-'*70}")
    for row in freetext_comparison:
        cohort, entries, people, avg_sev, crit, sev, mod = row
        print(f"  {cohort:<12s} {entries:>10,} {people:>10,} {avg_sev:>8.4f} {crit:>8.3f} {sev:>8.3f} {mod:>8.3f}")

    # === Save ===
    print("\n=== Saving ===", flush=True)

    final_path = os.path.join(OUTPUT_DIR, "survivorship_cohorts.parquet")
    con.execute(f"""
        COPY (
            SELECT co.REGISTRANT_CODE, co.MANUFACTURER, co.cohort,
                   cs.max_care_level, cs.had_severe_symptom,
                   cs.max_health_impact, cs.worst_feeling, cs.n_checkins
            FROM read_parquet('{cohort_path}') co
            JOIN read_parquet('{severity_path}') cs
                ON co.REGISTRANT_CODE = cs.REGISTRANT_CODE
        ) TO '{final_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    # Build risk_ratios block from integer counts
    def _rr_entry(label, events_exposed, n_exposed, events_unexposed, n_unexposed):
        rr, ci_lo, ci_hi = wald_ci(events_exposed, n_exposed, events_unexposed, n_unexposed)
        return {
            "comparison": label,
            "exposed_events": int(events_exposed), "exposed_n": int(n_exposed),
            "unexposed_events": int(events_unexposed), "unexposed_n": int(n_unexposed),
            "rr": round(rr, 4) if rr else None,
            "ci_low": round(ci_lo, 4) if ci_lo else None,
            "ci_high": round(ci_hi, 4) if ci_hi else None,
        }

    risk_ratios = []
    if "continued" in results and "dropout" in results:
        co = results["continued"]
        dr = results["dropout"]
        for metric, label in [
            ("n_hospitalized", "Hospitalization (days 0-7)"),
            ("n_er_or_hospital", "ER or Hospital (days 0-7)"),
            ("n_any_care", "Any Healthcare (days 0-7)"),
        ]:
            risk_ratios.append(_rr_entry(
                f"Dropout vs Continued: {label}",
                dr[metric], dr["n_people"], co[metric], co["n_people"]))

    # Subgroup RRs
    if "continued" in ci_sub:
        b_c = ci_sub["continued"]["n_hosp"]
        n_c_sub = ci_sub["continued"]["n"]
        for label, key in [("Active dropout (>day 21)", "active_dropout"),
                           ("Disengaged (<=day 21)", "disengaged")]:
            if key in ci_sub:
                risk_ratios.append(_rr_entry(
                    f"{label} vs Continued: Hospitalization",
                    ci_sub[key]["n_hosp"], ci_sub[key]["n"], b_c, n_c_sub))
        risk_ratios.append(_rr_entry(
            "Active dropout (>day 42) vs Continued: Hospitalization",
            r42[1], r42[0], b_c, n_c_sub))

    summary = {
        "method": "mRNA only, DAYS_SINCE 0-7 window (equalized), ILIKE, people with check-ins only",
        "total_mrna_dose1": total_d1,
        "continued": total_continued,
        "dropout": total_dropout,
        "dropout_rate_pct": round(total_dropout / total_d1 * 100, 2),
        "note": "Association, not causal. Limitation: unlogged second doses cannot be ruled out without external records (e.g., state IIS). Confound test narrows but does not close this.",
        "risk_ratios": risk_ratios,
        "confound_test": {
            "method": "Split dropouts by max DAYS_SINCE: >21 = active_dropout, <=21 = disengaged",
            "sub_cohorts": {r[0]: {"n": ci_sub[r[0]]["n"], "n_hosp": ci_sub[r[0]]["n_hosp"]}
                           for r in confound_int if r[0] in ci_sub},
        },
        "cohort_comparison": {r[0]: dict(zip(cols, r)) for r in comparison},
        "by_manufacturer": [
            {"manufacturer": r[0], "cohort": r[1], "n": r[2],
             "pct_er_plus": float(r[3]), "pct_severe": float(r[4]),
             "pct_poor": float(r[5]), "avg_checkins": float(r[6])}
            for r in by_mfr
        ],
        "freetext_window": "equalized DAYS 0-7 from dose1_date to STARTED_ON (scored_redacted)",
        "freetext_comparison": [
            {"cohort": r[0], "n_entries": r[1], "n_people": r[2],
             "avg_severity": float(r[3]), "pct_critical": float(r[4]),
             "pct_severe_plus": float(r[5]), "pct_moderate_plus": float(r[6])}
            for r in freetext_comparison
        ],
    }
    with open(os.path.join(OUTPUT_DIR, "survivorship_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Cleanup
    for tmp in [cohort_path, severity_path]:
        if os.path.exists(tmp):
            os.remove(tmp)

    elapsed = time.time() - t0
    print(f"\n=== Done ({elapsed:.0f}s) ===")
    for fn in os.listdir(OUTPUT_DIR):
        path = os.path.join(OUTPUT_DIR, fn)
        if os.path.isfile(path):
            print(f"  {fn}: {os.path.getsize(path) / 1e6:.1f}MB")


if __name__ == "__main__":
    main()
