"""
Build De-Identified Aggregate Bridge A Summary Tables (Zero Cross-System IDs).

Replaces row-level `bridge_a_linked_registrants.parquet` (which contains individual
REGISTRANT_CODE <-> VAERS_ID cross-system links and is kept strictly private) in
the staged public release bundle with an aggregate, disclosure-safe Parquet summary
preserving exact linkage-tier counts, 3-12 month follow-up quartile rates, and
confounder-adjusted partial correlations across all age-match tiers.
"""

import json
import os
import sys

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.stats_utils import partial_correlation
from pipeline.paths import VAERS_PROC_DIR, VSAFE_PROC_DIR

OUT_DIR = os.path.join(VSAFE_PROC_DIR, "openvsafe_audit_and_bridges")


def raw_correlation(x, y):
    """Retain the full Pearson tail probability in the aggregate JSON."""
    r, p = stats.pearsonr(x, y)
    return {"raw_r": round(float(r), 4), "raw_p": float(p)}


def main():
    ba_pq = os.path.join(OUT_DIR, "bridge_a_linked_registrants.parquet")
    chk_pq = os.path.join(VSAFE_PROC_DIR, "structured", "checkins", "health_checkins.parquet")
    lot_pq = os.path.join(VAERS_PROC_DIR, "covid_lot_analysis.parquet")
    vaers_data_pq = os.path.join(VAERS_PROC_DIR, "covid_data.parquet")

    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    con.execute("SET threads=4")

    # 1. Exact linkage tier counts across all linked dose pairs (zero individual IDs)
    tier_df = con.execute(
        f"""
        SELECT
            CASE
                WHEN exact_age IS NULL THEN 'age_missing_in_vsafe'
                WHEN vaers_age IS NULL THEN 'age_missing_in_vaers'
                WHEN ABS(exact_age - vaers_age) < 0.001 THEN 'exact_0yr'
                WHEN ABS(exact_age - vaers_age) <= 1.0 THEN 'within_1yr'
                ELSE 'diff_gt_1yr'
            END AS age_tier,
            mfr_norm,
            COUNT(*) AS linked_pairs,
            COUNT(DISTINCT REGISTRANT_CODE) AS linked_people,
            COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE vax_lot IS NOT NULL) AS linked_people_with_lot,
            COUNT(DISTINCT vax_lot) FILTER (WHERE vax_lot IS NOT NULL) AS distinct_lots
        FROM read_parquet('{ba_pq}')
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    ).df()

    # 2. Longitudinal 3-12m follow-up cohort:
    #    - Strictly anchored to b.vax_date: DATEDIFF('day', b.vax_date, STARTED_ON) BETWEEN 80 AND 400
    #    - True leave-one-out (LOO) VAERS lot seriousness rate excluding the participant's own VAERS_ID
    #      using the unified 1-row-per-VAERS_ID union serious flag (DIED | L_THREAT | HOSPITAL | DISABLE)
    df = con.execute(
        f"""
        WITH ba AS (
            SELECT
                REGISTRANT_CODE,
                VAERS_ID,
                vax_date,
                mfr_norm,
                sex_norm,
                exact_age,
                vaers_age,
                vax_lot,
                CASE
                    WHEN exact_age IS NULL THEN 'age_missing_in_vsafe'
                    WHEN vaers_age IS NULL THEN 'age_missing_in_vaers'
                    WHEN ABS(exact_age - vaers_age) < 0.001 THEN 'exact_0yr'
                    WHEN ABS(exact_age - vaers_age) <= 1.0 THEN 'within_1yr'
                    ELSE 'diff_gt_1yr'
                END AS age_tier,
                ROW_NUMBER() OVER (PARTITION BY REGISTRANT_CODE ORDER BY vax_date, VAERS_ID) AS rn
            FROM read_parquet('{ba_pq}')
            WHERE vax_lot IS NOT NULL
        ),
        ba1 AS (SELECT * FROM ba WHERE rn = 1),
        vaers_self_serious AS (
            SELECT
                VAERS_ID,
                CASE
                    WHEN BOOL_OR(DIED = 'Y' OR L_THREAT = 'Y' OR HOSPITAL = 'Y' OR DISABLE = 'Y')
                    THEN 1 ELSE 0
                END AS is_self_serious
            FROM read_parquet('{vaers_data_pq}')
            GROUP BY 1
        ),
        lot_oos AS (
            SELECT
                VAX_LOT AS vax_lot,
                serious_count,
                total_reports
            FROM read_parquet('{lot_pq}')
            WHERE total_reports >= 50
        ),
        fu AS (
            SELECT
                b.REGISTRANT_CODE,
                BOOL_OR(c.HEALTH_IMPACT IS NOT NULL AND TRIM(c.HEALTH_IMPACT) != '' AND TRIM(c.HEALTH_IMPACT) != 'N/A') AS any_impact_3_12m,
                BOOL_OR(c.HEALTHCARE_VISITS IS NOT NULL AND TRIM(c.HEALTHCARE_VISITS) != '' AND TRIM(c.HEALTHCARE_VISITS) != 'N/A') AS any_care_3_12m
            FROM ba1 b
            JOIN read_parquet('{chk_pq}') c
                ON b.REGISTRANT_CODE = c.REGISTRANT_CODE
            WHERE DATEDIFF(
                'day',
                b.vax_date,
                COALESCE(TRY_CAST(c.STARTED_ON AS DATE), TRY_STRPTIME(c.STARTED_ON, '%m/%d/%Y')::DATE)
            ) BETWEEN 80 AND 400
            GROUP BY 1
        )
        SELECT
            b.age_tier,
            b.vax_lot,
            b.vax_date,
            b.exact_age,
            b.vaers_age,
            b.sex_norm,
            b.mfr_norm,
            STRFTIME(DATE_TRUNC('month', b.vax_date), '%Y-%m') AS vax_month,
            CAST(l.serious_count - COALESCE(vs.is_self_serious, 0) AS DOUBLE) / NULLIF(l.total_reports - 1, 0) AS lot_ser_rate,
            CAST(f.any_impact_3_12m AS INTEGER) AS y_impact,
            CAST(f.any_care_3_12m AS INTEGER) AS y_care,
            NTILE(4) OVER (
                ORDER BY
                    CAST(l.serious_count - COALESCE(vs.is_self_serious, 0) AS DOUBLE) / NULLIF(l.total_reports - 1, 0),
                    b.vax_lot,
                    b.vax_date,
                    b.REGISTRANT_CODE
            ) AS quartile
        FROM ba1 b
        JOIN lot_oos l USING (vax_lot)
        LEFT JOIN vaers_self_serious vs USING (VAERS_ID)
        JOIN fu f USING (REGISTRANT_CODE)
        ORDER BY lot_ser_rate, b.vax_lot, b.vax_date, b.REGISTRANT_CODE
        """
    ).df()
    if (df["lot_ser_rate"] < 0).any() or (df["lot_ser_rate"] > 1).any():
        raise ValueError("Leave-one-out lot_ser_rate out of [0, 1] bounds!")

    def adj_partial(sub: pd.DataFrame, age_col: str) -> dict:
        s = sub.dropna(subset=[age_col, "sex_norm", "mfr_norm", "vax_month", "lot_ser_rate"]).copy()
        s["age_sq"] = s[age_col].astype(float) ** 2
        Z = pd.get_dummies(s[["sex_norm", "mfr_norm", "vax_month"]], dtype=float)
        Z["age"] = s[age_col].astype(float)
        Z["age_sq"] = s["age_sq"]
        Z["intercept"] = 1.0
        Zm = Z.to_numpy()
        x = s["lot_ser_rate"].to_numpy(dtype=float)
        out = {"n": int(len(s))}
        for ycol in ("y_impact", "y_care"):
            y = s[ycol].to_numpy(dtype=float)
            fit = partial_correlation(x, y, Zm, s["vax_lot"])
            out[ycol] = {
                **raw_correlation(x, y),
                "adj_r": fit.pop("r"),
                "adj_p": fit.pop("p"),
                **fit,
            }
        return out

    df["quartile"] = df["quartile"].astype(int)
    q_df = (
        df.groupby(["age_tier", "quartile"], as_index=False)
        .agg(
            n_people=("y_impact", "size"),
            mean_lot_serious_rate=("lot_ser_rate", "mean"),
            pct_3_12m_health_impact=("y_impact", lambda s: round(100.0 * s.mean(), 2)),
            pct_3_12m_medical_care=("y_care", lambda s: round(100.0 * s.mean(), 2)),
        )
    )
    # Also add 'ALL_TIERS' pooled quartile rows
    q_all = (
        df.groupby(["quartile"], as_index=False)
        .agg(
            n_people=("y_impact", "size"),
            mean_lot_serious_rate=("lot_ser_rate", "mean"),
            pct_3_12m_health_impact=("y_impact", lambda s: round(100.0 * s.mean(), 2)),
            pct_3_12m_medical_care=("y_care", lambda s: round(100.0 * s.mean(), 2)),
        )
    )
    q_all.insert(0, "age_tier", "ALL_TIERS")
    q_out = pd.concat([q_all, q_df], ignore_index=True)

    partial_corrs = {
        "all_with_exact_age_0_and_1yr": adj_partial(df[df["exact_age"].notna()], "exact_age"),
        "strict_exact_0yr_only": adj_partial(df[df["age_tier"] == "exact_0yr"], "exact_age"),
        "within_1yr_only": adj_partial(df[df["age_tier"] == "within_1yr"], "exact_age"),
        "age_missing_using_vaers_age": adj_partial(df[df["age_tier"] == "age_missing_in_vsafe"], "vaers_age"),
    }

    pc_rows = []
    for tier_name, tier_res in partial_corrs.items():
        age_src = "vaers_age" if tier_name == "age_missing_using_vaers_age" else "vsafe_exact_age"
        for outcome_col in ("y_impact", "y_care"):
            stats_d = tier_res[outcome_col]
            pc_rows.append(
                {
                    "tier": tier_name,
                    "outcome": outcome_col,
                    "n": tier_res["n"],
                    **stats_d,
                    # Keep the published six-decimal Parquet projection stable.
                    "raw_p": round(stats_d["raw_p"], 6),
                    "age_control_source": age_src,
                    "lot_rate_definition": "leave_one_out_union_serious",
                    "followup_window_definition": "DATEDIFF(day, vax_date, STARTED_ON) BETWEEN 80 AND 400",
                }
            )
    pc_df = pd.DataFrame(pc_rows)

    tier_pq = os.path.join(OUT_DIR, "bridge_a_linkage_tiers_summary.parquet")
    quart_pq = os.path.join(OUT_DIR, "bridge_a_followup_quartile_summary.parquet")
    pc_pq = os.path.join(OUT_DIR, "bridge_a_partial_correlations_summary.parquet")
    tier_df.to_parquet(tier_pq, index=False, compression="zstd")
    q_out.to_parquet(quart_pq, index=False, compression="zstd")
    pc_df.to_parquet(pc_pq, index=False, compression="zstd")

    summary_json = {
        "linkage_tiers": tier_df.to_dict(orient="records"),
        "followup_cohort_n": int(len(df)),
        "raw_all_tiers_correlations": {
            "n": int(len(df)),
            "y_impact": raw_correlation(df["lot_ser_rate"], df["y_impact"]),
            "y_care": raw_correlation(df["lot_ser_rate"], df["y_care"]),
        },
        "lot_rate_definition": "leave_one_out_union_serious",
        "followup_window_definition": "DATEDIFF(day, vax_date, STARTED_ON) BETWEEN 80 AND 400",
        "partial_correlations": partial_corrs,
        "quartiles_all_tiers": q_all.to_dict(orient="records"),
    }
    json_path = os.path.join(OUT_DIR, "bridge_a_deidentified_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, allow_nan=False)

    print(
        f"Saved de-identified Bridge A tables:\n"
        f"  {tier_pq} ({len(tier_df)} rows)\n"
        f"  {quart_pq} ({len(q_out)} rows)\n"
        f"  {pc_pq} ({len(pc_df)} rows)\n"
        f"  {json_path}"
    )


if __name__ == "__main__":
    main()
