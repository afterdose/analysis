"""
Reproducible Analysis Pipeline for Report 04:
Czech Republic MZCR / UZIS National Population Registry (`NR-26-30`, 2024-01).

Strictly implements the official UZIS NR-26-30 methodology (2024-01 PDF, §§1.2-1.3 & fields 1, 2, 5, 51, 53):
  1. Unit of observation: `ID` is a random row identifier; multi-infection individuals have
     multiple rows (`infection_seq = 1, 2, 3`). Filtering to `infection_seq IS NULL OR infection_seq = 1`
     recovers the exact 1-row-per-person national cohort (`12,125,969` records; `6,982,399` vaccinated).
  2. Pre-vaccination baseline covariates only (`birth_cohort x sex x ISO-week`): In the 2024-01 release,
     `DCCI` is measured at COVID-19 positivity (`positivity_week`) and is identically `0` for all
     `3.75M` never-positive mRNA recipients, while `56.7%` of positive mRNA recipients tested positive
     AFTER Dose 1. Primary models therefore omit `DCCI` to avoid post-treatment / collider bias, and
     evaluate `DCCI` ONLY in a dedicated pre-vaccination prior-positive sensitivity cohort
     (`positivity_week < dose1_week`, where `DCCI` is strictly pre-vaccination).
  3. Disjoint interval conditional risk ratios (`W0-W4`, `W5-W12`, `W13-W52`, `W53-W104` among
     interval-start survivors) alongside cumulative risk ratios (`W0-W52`, `W0-W104`).
  4. Strict zero-lookahead landmark survivorship (`D2 <= L` vs `no D2 <= L` at Landmarks W6, W8, W12),
     separately quantifying the immortal-time bias of naive "ever-D2" classification.

Data attribution (CC BY 4.0):
  Sanca O., Jarkovsky J., Klimes D. et al., Institute of Health Information and Statistics
  of the Czech Republic (UZIS CR) & Ministry of Health of the Czech Republic (MZ CR),
  NZIP open dataset 2135-covid-19-prehled-populace.
"""

import argparse
import json
import math
import os
import sys
import time

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import DATA_ROOT, STAGING_DIR, STATE_ROOT


DEFAULT_STAGED_PQ = os.path.join(
    STAGING_DIR,
    "tables",
    "czech_mzcr_population_2024_01.parquet",
)
FALLBACK_PQ = os.path.join(DATA_ROOT, "czech_mzcr", "czech_mzcr_2024_01.parquet")


def mh_rr(df_m: pd.DataFrame, d_exp: str, d_ref: str, n_exp: str, n_ref: str) -> dict:
    """Mantel-Haenszel pooled Risk Ratio with Greenland-Robins 95% confidence interval."""
    n1 = df_m[n_exp].to_numpy(dtype=float)
    n0 = df_m[n_ref].to_numpy(dtype=float)
    a = df_m[d_exp].to_numpy(dtype=float)
    c = df_m[d_ref].to_numpy(dtype=float)
    t = n1 + n0
    num = float(np.sum(a * n0 / t))
    den = float(np.sum(c * n1 / t))
    rr = num / max(den, 1e-12)
    m1 = a + c
    var_num = float(np.sum((m1 * n1 * n0 - a * c * t) / (t * t)))
    se_log = math.sqrt(max(var_num, 0.0) / max(num * den, 1e-12)) if (num > 0 and den > 0) else 0.0
    crude = (float(a.sum()) / float(n1.sum())) / (float(c.sum()) / float(n0.sum())) if (a.sum() > 0 and c.sum() > 0) else float("nan")
    return {
        "exposed_n": int(n1.sum()),
        "exposed_deaths": int(a.sum()),
        "ref_n": int(n0.sum()),
        "ref_deaths": int(c.sum()),
        "n_matched_strata": int(len(df_m)),
        "crude_rr": round(float(crude), 4),
        "mh_adjusted_rr": round(float(rr), 4),
        "ci95_low": round(float(math.exp(math.log(rr) - 1.96 * se_log)), 4),
        "ci95_high": round(float(math.exp(math.log(rr) + 1.96 * se_log)), 4),
    }


def register_weeks(con):
    """Count Mondays from a fixed Monday, including ISO years with week 53."""
    con.execute("""
        CREATE OR REPLACE TEMP MACRO iso_week_idx(w) AS
            (date_diff('day', DATE '1970-01-05', strptime(w || '-1', '%G-%V-%u')) // 7)
    """)
    con.execute("""
        CREATE OR REPLACE TEMP MACRO eligible_at_dose(death_idx, dose_idx) AS
            (death_idx IS NULL OR death_idx >= dose_idx)
    """)


def compute_report04_metrics(pq_path: str) -> dict:
    con = duckdb.connect()
    register_weeks(con)
    con.execute("SET memory_limit='6GB'")
    con.execute("SET threads=4")

    # Audit row-vs-person deduplication + Umrti vs DatumUmrtiLPZ discrepancies explicitly
    raw_audit = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_raw_rows,
            COUNT(*) FILTER (WHERE infection_seq IS NULL) AS never_positive_rows,
            COUNT(*) FILTER (WHERE infection_seq = 1) AS first_infection_rows,
            COUNT(*) FILTER (WHERE infection_seq >= 2) AS duplicate_reinfection_rows,
            COUNT(*) FILTER (WHERE infection_seq >= 2 AND dose1_week IS NOT NULL) AS duplicate_reinfection_vax_rows,
            COUNT(*) FILTER (WHERE infection_seq >= 2 AND death_week IS NOT NULL) AS duplicate_reinfection_death_rows,
            COUNT(*) FILTER (WHERE infection_seq >= 2 AND covid_death_week IS NOT NULL) AS duplicate_reinfection_umrti_rows
        FROM read_parquet('{pq_path}')
        """
    ).fetchone()

    # Exact 1-row-per-person national cohort (infection_seq IS NULL OR infection_seq = 1)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE cz AS
        SELECT
            row_id,
            infection_seq,
            sex,
            birth_cohort,
            CASE
                WHEN birth_cohort LIKE '____-____'
                THEN 2021 - (TRY_CAST(SPLIT_PART(birth_cohort, '-', 1) AS INTEGER) + 2)
                ELSE NULL
            END AS approx_age,
            positivity_week,
            LEAST(COALESCE(dcci, 0), 3) AS dcci_bin,
            COALESCE(dcci, 0) AS dcci_raw,
            dose1_week AS d1w,
            dose2_week AS d2w,
            dose3_week AS d3w,
            dose1_code AS d1c,
            dose2_code AS d2c,
            dose3_code AS d3c,
            death_week AS dw,
            covid_death_week AS cdw
        FROM read_parquet('{pq_path}')
        WHERE infection_seq IS NULL OR infection_seq = 1
        """
    )

    # 1. Population overview & DCCI timing audit
    ov = con.execute(
        """
        SELECT
            COUNT(*) AS person_level_records,
            COUNT(*) FILTER (WHERE d1w IS NOT NULL) AS any_dose1_vaccinated,
            COUNT(*) FILTER (WHERE d1w IS NULL) AS unvaccinated_records,
            COUNT(*) FILTER (WHERE d1w IS NULL AND sex IS NULL) AS unvaccinated_missing_sex,
            COUNT(*) FILTER (WHERE d1w IS NOT NULL AND sex IS NULL) AS vaccinated_missing_sex,
            COUNT(*) FILTER (WHERE sex IS NOT NULL) AS persons_with_known_sex,
            COUNT(*) FILTER (WHERE dw IS NOT NULL) AS total_all_cause_deaths,
            COUNT(*) FILTER (WHERE cdw IS NOT NULL) AS total_retained_umrti_marker_rows,
            COUNT(*) FILTER (WHERE cdw IS NOT NULL AND dw IS NULL) AS retained_umrti_without_lpz_death,
            COUNT(*) FILTER (WHERE cdw IS NOT NULL AND dw IS NOT NULL AND cdw != dw) AS retained_umrti_lpz_week_differs,
            MIN(d1w) AS min_dose1_week,
            MAX(d1w) AS max_dose1_week,
            MIN(dw) AS min_death_week,
            MAX(dw) AS max_death_week
        FROM cz
        """
    ).fetchone()
    overview = {
        "total_raw_rows": int(raw_audit[0]),
        "never_positive_rows": int(raw_audit[1]),
        "first_infection_rows": int(raw_audit[2]),
        "duplicate_reinfection_rows_excluded": int(raw_audit[3]),
        "duplicate_reinfection_vax_rows_excluded": int(raw_audit[4]),
        "duplicate_reinfection_death_rows_excluded": int(raw_audit[5]),
        "umrti_on_excluded_reinfection_rows": int(raw_audit[6]),
        "person_level_records": int(ov[0]),
        "any_dose1_vaccinated": int(ov[1]),
        "unvaccinated_records": int(ov[2]),
        "unvaccinated_missing_sex": int(ov[3]),
        "vaccinated_missing_sex": int(ov[4]),
        "persons_with_known_sex": int(ov[5]),
        "total_all_cause_deaths": int(ov[6]),
        "total_retained_umrti_marker_rows": int(ov[7]),
        "retained_umrti_without_lpz_death": int(ov[8]),
        "retained_umrti_lpz_week_differs": int(ov[9]),
        "retained_umrti_lpz_missing_or_differs": int(ov[8] + ov[9]),
        "min_dose1_week": ov[10],
        "max_dose1_week": ov[11],
        "min_death_week": ov[12],
        "max_death_week": ov[13],
    }

    dcci_timing_df = con.execute(
        """
        SELECT
            CASE
                WHEN positivity_week IS NULL THEN 'never_positive'
                WHEN positivity_week < d1w THEN 'positive_before_dose1'
                WHEN positivity_week = d1w THEN 'positive_same_week_dose1'
                ELSE 'positive_after_dose1'
            END AS dcci_timing,
            COUNT(*) AS n_people,
            ROUND(AVG(dcci_raw), 4) AS mean_dcci,
            ROUND(100.0 * AVG(CASE WHEN dw IS NOT NULL THEN 1.0 ELSE 0.0 END), 2) AS pct_ever_died
        FROM cz
        WHERE d1c IN ('CO01', 'CO02')
        GROUP BY 1
        ORDER BY 2 DESC
        """
    ).df()
    dcci_timing_audit = dcci_timing_df.to_dict(orient="records")

    # Baseline characteristics by Dose-1 product (strictly person-level)
    base_df = con.execute(
        """
        WITH b AS (
            SELECT
                CASE
                    WHEN d1c IN ('CO01', 'CO02', 'CO03', 'CO04') THEN d1c
                    WHEN d1w IS NOT NULL THEN 'OTHER_VAX'
                    ELSE 'UNVAX'
                END AS prod,
                approx_age, sex, d1w, dw, cdw
            FROM cz
        )
        SELECT
            prod,
            COUNT(*) AS n_people,
            ROUND(AVG(approx_age), 1) AS mean_age,
            ROUND(100.0 * AVG(CASE WHEN approx_age >= 70 THEN 1.0 ELSE 0.0 END), 1) AS pct_age_70plus,
            ROUND(100.0 * AVG(CASE WHEN sex = '2' THEN 1.0 ELSE 0.0 END) FILTER (WHERE sex IS NOT NULL), 1) AS pct_female_known_sex,
            PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY d1w) AS median_dose1_week,
            COUNT(*) FILTER (WHERE dw IS NOT NULL) AS all_cause_deaths,
            COUNT(*) FILTER (WHERE cdw IS NOT NULL) AS retained_umrti_marker_rows
        FROM b
        GROUP BY 1
        ORDER BY 2 DESC
        """
    ).df()
    baseline_by_product = base_df.astype(object).where(pd.notna(base_df), None).to_dict(orient="records")

    # 2. Weekly rollout mortality confounding across all 4 primary products (strictly pre-vax mean_age ONLY)
    wdf = con.execute(
        """
        WITH v AS (
            SELECT
                d1w, d1c, approx_age,
                iso_week_idx(d1w) AS d1_idx,
                CASE
                    WHEN dw LIKE '____-__'
                    THEN iso_week_idx(dw)
                    ELSE NULL
                END AS d_idx
            FROM cz
            WHERE d1c IN ('CO01', 'CO02', 'CO03', 'CO04')
              AND d1w BETWEEN '2021-01' AND '2021-40'
              AND approx_age IS NOT NULL
        )
        SELECT
            d1c, d1w,
            COUNT(*) AS n_people,
            ROUND(AVG(approx_age), 1) AS mean_age,
            ROUND(100.0 * AVG(CASE WHEN approx_age BETWEEN 70 AND 79 THEN 1.0 ELSE 0.0 END), 2) AS pct_70_79,
            ROUND(100.0 * AVG(CASE WHEN approx_age >= 80 THEN 1.0 ELSE 0.0 END), 2) AS pct_80plus,
            ROUND(1000.0 * AVG(CASE WHEN d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 0 AND 52 THEN 1.0 ELSE 0.0 END), 2) AS deaths_52w_per_1000
        FROM v
        GROUP BY 1, 2
        HAVING COUNT(*) >= 1000
        ORDER BY 1, 2
        """
    ).df()

    rollout_weekly = {}
    for code, label in [
        ("CO01", "Pfizer_CO01"),
        ("CO02", "Moderna_CO02"),
        ("CO03", "AstraZeneca_CO03"),
        ("CO04", "Janssen_CO04"),
    ]:
        sub = wdf[wdf["d1c"] == code].copy()
        y = np.log(sub["deaths_52w_per_1000"].to_numpy() + 0.1)
        w = np.sqrt(sub["n_people"].to_numpy())
        ybar = float(np.average(y, weights=w * w))
        ss_tot = max(float(np.sum((w * w) * ((y - ybar) ** 2))), 1e-12)

        # Model A: linear mean_age only
        X_lin = np.column_stack([np.ones(len(sub)), sub["mean_age"].to_numpy()])
        resid_lin = y - X_lin @ np.linalg.lstsq(X_lin * w[:, None], y * w, rcond=None)[0]
        r2_lin = 1.0 - float(np.sum((w * w) * (resid_lin ** 2))) / ss_tot

        # Model B: full pre-vaccination age distribution (mean_age + pct_70_79 + pct_80plus — Gompertz tail)
        X_age = np.column_stack([
            np.ones(len(sub)),
            sub["mean_age"].to_numpy(),
            sub["pct_70_79"].to_numpy(),
            sub["pct_80plus"].to_numpy(),
        ])
        resid_age = y - X_age @ np.linalg.lstsq(X_age * w[:, None], y * w, rcond=None)[0]
        r2_age = 1.0 - float(np.sum((w * w) * (resid_age ** 2))) / ss_tot

        raw_p90_p10 = float(np.percentile(sub["deaths_52w_per_1000"], 90)) / max(
            float(np.percentile(sub["deaths_52w_per_1000"], 10)), 0.01
        )
        adj_p90_p10 = math.exp(float(np.percentile(resid_age, 90) - np.percentile(resid_age, 10)))
        rollout_weekly[label] = {
            "n_weeks_ge_1000_doses": int(len(sub)),
            "peak_deaths_52w_per_1000": float(sub["deaths_52w_per_1000"].max()),
            "min_deaths_52w_per_1000": float(sub["deaths_52w_per_1000"].min()),
            "raw_max_to_min_ratio": round(
                float(sub["deaths_52w_per_1000"].max() / max(sub["deaths_52w_per_1000"].min(), 0.01)), 1
            ),
            "raw_p90_to_p10_ratio": round(raw_p90_p10, 2),
            "age_structure_adjusted_p90_to_p10_ratio": round(adj_p90_p10, 2),
            "r2_explained_by_mean_age": round(r2_lin, 4),
            "r2_explained_by_age_structure": round(r2_age, 4),
        }

    phase_df = con.execute(
        """
        WITH v AS (
            SELECT
                d1c,
                CASE
                    WHEN d1w BETWEEN '2021-01' AND '2021-08' THEN 'Phase 1A (2021-W01..W08)'
                    WHEN d1w BETWEEN '2021-09' AND '2021-16' THEN 'Phase 1B (2021-W09..W16)'
                    WHEN d1w BETWEEN '2021-17' AND '2021-24' THEN 'Phase 2 (2021-W17..W24)'
                    WHEN d1w BETWEEN '2021-25' AND '2021-40' THEN 'Phase 3 (2021-W25..W40)'
                END AS phase,
                approx_age,
                iso_week_idx(d1w) AS d1_idx,
                CASE
                    WHEN dw LIKE '____-__'
                    THEN iso_week_idx(dw)
                    ELSE NULL
                END AS d_idx
            FROM cz
            WHERE d1c IN ('CO01', 'CO02')
              AND d1w BETWEEN '2021-01' AND '2021-40'
              AND approx_age IS NOT NULL
        )
        SELECT
            d1c AS product,
            phase,
            COUNT(*) AS n_people,
            ROUND(AVG(approx_age), 1) AS mean_age,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 0 AND 52) AS deaths_52w,
            ROUND(1000.0 * AVG(CASE WHEN d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 0 AND 52 THEN 1.0 ELSE 0.0 END), 2) AS deaths_52w_per_1000
        FROM v
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).df()
    rollout_phases = phase_df.to_dict(orient="records")

    # 3. Dose-1 Survivorship (Strict Zero-Lookahead Landmarks W6, W8, W12 — primary: Birth Cohort x Sex x ISO Week)
    survivorship = {"landmarks": {}, "strict_w8_stratified": {}}
    for lm in [6, 8, 12]:
        sdf = con.execute(
            f"""
            WITH v AS (
                SELECT
                    birth_cohort, approx_age, sex, d1w, d1c,
                    CASE
                        WHEN approx_age < 50 THEN '<50'
                        WHEN approx_age < 70 THEN '50-69'
                        WHEN approx_age < 80 THEN '70-79'
                        ELSE '80+'
                    END AS age_grp,
                    CASE WHEN d2w IS NOT NULL THEN 'continued' ELSE 'dropout' END AS cohort_ever,
                    CASE
                        WHEN d2w IS NOT NULL
                         AND (iso_week_idx(d2w))
                           - (iso_week_idx(d1w)) <= {lm}
                        THEN 'continued_by_lm'
                        ELSE 'no_d2_by_lm'
                    END AS cohort_strict_lm,
                    iso_week_idx(d1w) AS d1_idx,
                    CASE
                        WHEN dw LIKE '____-__'
                        THEN iso_week_idx(dw)
                        ELSE NULL
                    END AS d_idx,
                    CASE WHEN cdw LIKE '____-__' THEN 1 ELSE 0 END AS is_cov
                FROM cz
                WHERE d1c IN ('CO01', 'CO02')
                  AND d1w BETWEEN '2021-01' AND '2022-12'
                  AND birth_cohort LIKE '____-____'
                  AND sex IS NOT NULL
            )
            SELECT
                birth_cohort, age_grp, sex, d1w, d1c, cohort_ever, cohort_strict_lm,
                COUNT(*) AS n,
                COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN {lm + 1} AND 52) AS d_acm,
                COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN {lm + 1} AND 52 AND is_cov = 1) AS d_cov,
                COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN {lm + 1} AND 52 AND is_cov = 0) AS d_noncov
            FROM v
            WHERE d_idx IS NULL OR (d_idx - d1_idx) >= {lm + 1}
            GROUP BY 1, 2, 3, 4, 5, 6, 7
            """
        ).df()

        p_ever = (
            sdf.groupby(["birth_cohort", "sex", "d1w", "cohort_ever"])[["n", "d_acm", "d_cov", "d_noncov"]]
            .sum()
            .unstack("cohort_ever", fill_value=0)
        )
        p_ever.columns = [f"{a}_{b}" for a, b in p_ever.columns]
        m_ever = p_ever[(p_ever["n_continued"] > 0) & (p_ever["n_dropout"] > 0)]

        p_strict = (
            sdf.groupby(["birth_cohort", "sex", "d1w", "cohort_strict_lm"])[
                ["n", "d_acm", "d_cov", "d_noncov"]
            ]
            .sum()
            .unstack("cohort_strict_lm", fill_value=0)
        )
        p_strict.columns = [f"{a}_{b}" for a, b in p_strict.columns]
        m_strict = p_strict[(p_strict["n_continued_by_lm"] > 0) & (p_strict["n_no_d2_by_lm"] > 0)]

        survivorship["landmarks"][f"W{lm}"] = {
            "ever_d2_future_informed_acm": mh_rr(m_ever, "d_acm_dropout", "d_acm_continued", "n_dropout", "n_continued"),
            "strict_zero_lookahead_acm": mh_rr(
                m_strict, "d_acm_no_d2_by_lm", "d_acm_continued_by_lm", "n_no_d2_by_lm", "n_continued_by_lm"
            ),
        }

        if lm == 8:
            survivorship["strict_w8_stratified"]["by_retained_umrti_marker"] = {
                "with_retained_umrti_marker": mh_rr(
                    m_strict, "d_cov_no_d2_by_lm", "d_cov_continued_by_lm", "n_no_d2_by_lm", "n_continued_by_lm"
                ),
                "without_retained_umrti_marker": mh_rr(
                    m_strict,
                    "d_noncov_no_d2_by_lm",
                    "d_noncov_continued_by_lm",
                    "n_no_d2_by_lm",
                    "n_continued_by_lm",
                ),
            }
            survivorship["strict_w8_stratified"]["by_product"] = {}
            for prod in ["CO01", "CO02"]:
                ps = (
                    sdf[sdf["d1c"] == prod]
                    .groupby(["birth_cohort", "sex", "d1w", "cohort_strict_lm"])[["n", "d_acm"]]
                    .sum()
                    .unstack("cohort_strict_lm", fill_value=0)
                )
                ps.columns = [f"{a}_{b}" for a, b in ps.columns]
                ms = ps[(ps["n_continued_by_lm"] > 0) & (ps["n_no_d2_by_lm"] > 0)]
                survivorship["strict_w8_stratified"]["by_product"][prod] = mh_rr(
                    ms, "d_acm_no_d2_by_lm", "d_acm_continued_by_lm", "n_no_d2_by_lm", "n_continued_by_lm"
                )
            survivorship["strict_w8_stratified"]["by_age_group"] = {}
            for ag in ["<50", "50-69", "70-79", "80+"]:
                ps = (
                    sdf[sdf["age_grp"] == ag]
                    .groupby(["birth_cohort", "sex", "d1w", "cohort_strict_lm"])[["n", "d_acm"]]
                    .sum()
                    .unstack("cohort_strict_lm", fill_value=0)
                )
                ps.columns = [f"{a}_{b}" for a, b in ps.columns]
                ms = ps[(ps["n_continued_by_lm"] > 0) & (ps["n_no_d2_by_lm"] > 0)]
                survivorship["strict_w8_stratified"]["by_age_group"][ag] = mh_rr(
                    ms, "d_acm_no_d2_by_lm", "d_acm_continued_by_lm", "n_no_d2_by_lm", "n_continued_by_lm"
                )

    # 4. Moderna (CO02) vs Pfizer (CO01) Exact-Matched Analysis (Birth Cohort x Sex x ISO Week)
    # Includes BOTH cumulative windows AND disjoint conditional-survivor intervals (W0-4, W5-12, W13-52, W53-104)
    df_mp = con.execute(
        """
        WITH v AS (
            SELECT
                birth_cohort, approx_age, sex, d1w, d1c,
                CASE
                    WHEN approx_age < 50 THEN '<50'
                    WHEN approx_age < 65 THEN '50-64'
                    WHEN approx_age < 75 THEN '65-74'
                    WHEN approx_age < 85 THEN '75-84'
                    ELSE '85+'
                END AS age_grp,
                CASE
                    WHEN d1w <= '2021-12' THEN 'Wave 1 Early (2021-W01..W12)'
                    WHEN d1w <= '2021-26' THEN 'Wave 2 Mass (2021-W13..W26)'
                    ELSE 'Wave 3 Late (2021-W27..2022-W26)'
                END AS wave,
                iso_week_idx(d1w) AS d1_idx,
                CASE
                    WHEN dw LIKE '____-__'
                    THEN iso_week_idx(dw)
                    ELSE NULL
                END AS d_idx,
                CASE WHEN cdw LIKE '____-__' THEN 1 ELSE 0 END AS is_cov
            FROM cz
            WHERE d1c IN ('CO01', 'CO02')
              AND d1w BETWEEN '2021-01' AND '2022-26'
              AND birth_cohort LIKE '____-____'
              AND sex IS NOT NULL
        )
        SELECT
            birth_cohort, age_grp, sex, wave, d1w, d1c,
            COUNT(*) AS n0,
            COUNT(*) FILTER (WHERE d_idx IS NULL OR (d_idx - d1_idx) >= 5) AS n_at_w5,
            COUNT(*) FILTER (WHERE d_idx IS NULL OR (d_idx - d1_idx) >= 13) AS n_at_w13,
            COUNT(*) FILTER (WHERE d_idx IS NULL OR (d_idx - d1_idx) >= 53) AS n_at_w53,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 0 AND 4) AS d_0_4,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 5 AND 12) AS d_5_12,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 13 AND 52) AS d_13_52,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 53 AND 104) AS d_53_104,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 0 AND 4 AND is_cov = 0) AS d_0_4_noncov,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 5 AND 12 AND is_cov = 0) AS d_5_12_noncov,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 13 AND 52 AND is_cov = 0) AS d_13_52_noncov,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 53 AND 104 AND is_cov = 0) AS d_53_104_noncov,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 0 AND 52) AS d_0_52,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 0 AND 104) AS d_0_104,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 0 AND 52 AND is_cov = 1) AS d_0_52_cov,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 0 AND 52 AND is_cov = 0) AS d_0_52_noncov
        FROM v
        WHERE eligible_at_dose(d_idx, d1_idx)
        GROUP BY 1, 2, 3, 4, 5, 6
        """
    ).df()

    val_cols = [
        "n0", "n_at_w5", "n_at_w13", "n_at_w53",
        "d_0_4", "d_5_12", "d_13_52", "d_53_104",
        "d_0_4_noncov", "d_5_12_noncov", "d_13_52_noncov", "d_53_104_noncov",
        "d_0_52", "d_0_104", "d_0_52_cov", "d_0_52_noncov",
    ]
    piv = df_mp.pivot_table(
        index=["birth_cohort", "age_grp", "sex", "wave", "d1w"],
        columns="d1c",
        values=val_cols,
        fill_value=0,
    )
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    m = piv[(piv["n0_CO01"] > 0) & (piv["n0_CO02"] > 0)].reset_index()

    m_w5 = m[(m["n_at_w5_CO01"] > 0) & (m["n_at_w5_CO02"] > 0)]
    m_w13 = m[(m["n_at_w13_CO01"] > 0) & (m["n_at_w13_CO02"] > 0)]
    m_w53 = m[(m["n_at_w53_CO01"] > 0) & (m["n_at_w53_CO02"] > 0)]

    mod_vs_pf = {
        "dose1_disjoint_intervals_conditional": {
            "W0_W4_acm": mh_rr(m, "d_0_4_CO02", "d_0_4_CO01", "n0_CO02", "n0_CO01"),
            "W5_W12_acm": mh_rr(m_w5, "d_5_12_CO02", "d_5_12_CO01", "n_at_w5_CO02", "n_at_w5_CO01"),
            "W13_W52_acm": mh_rr(m_w13, "d_13_52_CO02", "d_13_52_CO01", "n_at_w13_CO02", "n_at_w13_CO01"),
            "W53_W104_acm": mh_rr(m_w53, "d_53_104_CO02", "d_53_104_CO01", "n_at_w53_CO02", "n_at_w53_CO01"),
            "W0_W4_without_umrti_marker": mh_rr(m, "d_0_4_noncov_CO02", "d_0_4_noncov_CO01", "n0_CO02", "n0_CO01"),
            "W5_W12_without_umrti_marker": mh_rr(m_w5, "d_5_12_noncov_CO02", "d_5_12_noncov_CO01", "n_at_w5_CO02", "n_at_w5_CO01"),
            "W13_W52_without_umrti_marker": mh_rr(m_w13, "d_13_52_noncov_CO02", "d_13_52_noncov_CO01", "n_at_w13_CO02", "n_at_w13_CO01"),
            "W53_W104_without_umrti_marker": mh_rr(m_w53, "d_53_104_noncov_CO02", "d_53_104_noncov_CO01", "n_at_w53_CO02", "n_at_w53_CO01"),
        },
        "dose1_cumulative_windows": {
            "0_52w_acm": mh_rr(m, "d_0_52_CO02", "d_0_52_CO01", "n0_CO02", "n0_CO01"),
            "0_104w_acm": mh_rr(m, "d_0_104_CO02", "d_0_104_CO01", "n0_CO02", "n0_CO01"),
            "0_52w_with_umrti_marker": mh_rr(m, "d_0_52_cov_CO02", "d_0_52_cov_CO01", "n0_CO02", "n0_CO01"),
            "0_52w_without_umrti_marker": mh_rr(m, "d_0_52_noncov_CO02", "d_0_52_noncov_CO01", "n0_CO02", "n0_CO01"),
        },
        "dose1_52w_by_age_group": {
            ag: mh_rr(m[m["age_grp"] == ag], "d_0_52_CO02", "d_0_52_CO01", "n0_CO02", "n0_CO01")
            for ag in ["<50", "50-64", "65-74", "75-84", "85+"]
        },
        "dose1_52w_by_wave": {
            wv: mh_rr(m[m["wave"] == wv], "d_0_52_CO02", "d_0_52_CO01", "n0_CO02", "n0_CO01")
            for wv in sorted(m["wave"].unique())
        },
    }

    # Sensitivity: True pre-vaccination DCCI subset ONLY (positivity_week < dose1_week)
    df_prevax_dcci = con.execute(
        """
        WITH v AS (
            SELECT
                birth_cohort, sex, dcci_bin, d1w, d1c,
                iso_week_idx(d1w) AS d1_idx,
                CASE
                    WHEN dw LIKE '____-__'
                    THEN iso_week_idx(dw)
                    ELSE NULL
                END AS d_idx
            FROM cz
            WHERE d1c IN ('CO01', 'CO02')
              AND d1w BETWEEN '2021-01' AND '2022-26'
              AND positivity_week IS NOT NULL
              AND positivity_week < d1w
              AND birth_cohort LIKE '____-____'
              AND sex IS NOT NULL
        )
        SELECT
            birth_cohort, sex, dcci_bin, d1w, d1c,
            COUNT(*) AS n,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d1_idx) BETWEEN 0 AND 52) AS d52
        FROM v
        WHERE eligible_at_dose(d_idx, d1_idx)
        GROUP BY 1, 2, 3, 4, 5
        """
    ).df()
    piv_pv = df_prevax_dcci.pivot_table(
        index=["birth_cohort", "sex", "dcci_bin", "d1w"],
        columns="d1c",
        values=["n", "d52"],
        fill_value=0,
    )
    piv_pv.columns = [f"{a}_{b}" for a, b in piv_pv.columns]
    m_pv = piv_pv[(piv_pv["n_CO01"] > 0) & (piv_pv["n_CO02"] > 0)].reset_index()
    mod_vs_pf["prevax_positive_dcci_sensitivity"] = {
        "overall_0_52w_acm_matched_with_prevax_dcci": mh_rr(m_pv, "d52_CO02", "d52_CO01", "n_CO02", "n_CO01"),
        "by_prevax_dcci": {
            f"DCCI_{db}": mh_rr(m_pv[m_pv["dcci_bin"] == db], "d52_CO02", "d52_CO01", "n_CO02", "n_CO01")
            for db in [0, 1, 2, 3]
        },
    }

    # Dose-3 Booster sensitivity check (strictly pre-booster covariates: Birth Cohort x Sex x Prior Dose-1 Brand x Dose-3 Week)
    df_d3 = con.execute(
        """
        WITH v AS (
            SELECT
                birth_cohort, sex, d1c, d3w, d3c,
                iso_week_idx(d3w) AS d3_idx,
                CASE
                    WHEN dw LIKE '____-__'
                    THEN iso_week_idx(dw)
                    ELSE NULL
                END AS d_idx
            FROM cz
            WHERE d3c IN ('CO01', 'CO02')
              AND d3w BETWEEN '2021-38' AND '2022-26'
              AND birth_cohort LIKE '____-____'
              AND sex IS NOT NULL
              AND d1c IS NOT NULL
        )
        SELECT
            birth_cohort, sex, d1c, d3w, d3c,
            COUNT(*) AS n,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d3_idx) BETWEEN 0 AND 4) AS d4,
            COUNT(*) FILTER (WHERE d_idx IS NOT NULL AND (d_idx - d3_idx) BETWEEN 0 AND 52) AS d52
        FROM v
        WHERE eligible_at_dose(d_idx, d3_idx)
        GROUP BY 1, 2, 3, 4, 5
        """
    ).df()
    piv3 = df_d3.pivot_table(
        index=["birth_cohort", "sex", "d1c", "d3w"],
        columns="d3c",
        values=["n", "d4", "d52"],
        fill_value=0,
    )
    piv3.columns = [f"{a}_{b}" for a, b in piv3.columns]
    m3 = piv3[(piv3["n_CO01"] > 0) & (piv3["n_CO02"] > 0)].reset_index()

    mod_vs_pf["dose3_booster"] = {
        "overall_0_52w_acm": mh_rr(m3, "d52_CO02", "d52_CO01", "n_CO02", "n_CO01"),
        "overall_0_4w_acm": mh_rr(m3, "d4_CO02", "d4_CO01", "n_CO02", "n_CO01"),
        "prior_pfizer_d1_0_52w_acm": mh_rr(m3[m3["d1c"] == "CO01"], "d52_CO02", "d52_CO01", "n_CO02", "n_CO01"),
        "prior_moderna_d1_0_52w_acm": mh_rr(m3[m3["d1c"] == "CO02"], "d52_CO02", "d52_CO01", "n_CO02", "n_CO01"),
    }

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": (
            "Czech Ministry of Health (MZ CR) / UZIS CR Open Data — "
            "Otevrena-data-NR-26-30-COVID-19-prehled-populace-2024-01.csv "
            "(NZIP 2135-covid-19-prehled-populace, CC BY 4.0; person-level filter: Infekce IS NULL OR Infekce = 1)"
        ),
        "overview": overview,
        "dcci_timing_audit_mrna": dcci_timing_audit,
        "baseline_by_product": baseline_by_product,
        "rollout_weekly_confounding": rollout_weekly,
        "rollout_phases_mrna": rollout_phases,
        "dose1_survivorship": survivorship,
        "moderna_vs_pfizer": mod_vs_pf,
    }


def main():
    parser = argparse.ArgumentParser(description="Compute reproducible Report 04 Czech MZCR metrics")
    parser.add_argument("--parquet", default=DEFAULT_STAGED_PQ if os.path.exists(DEFAULT_STAGED_PQ) else FALLBACK_PQ)
    parser.add_argument(
        "--out-json",
        default=os.path.join(
            STATE_ROOT,
            "reports",
            "czech_mzcr_report04_metrics.json",
        ),
    )
    args = parser.parse_args()

    t0 = time.time()
    metrics = compute_report04_metrics(args.parquet)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, allow_nan=False)
    print(f"Saved Report 04 metrics to {args.out_json} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
