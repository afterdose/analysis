"""
Bridge C (US Federal CDC FOIA Lot + ZIP3 Denominators) & Diagnosis-Specific Lot Clustering.

1. Bridge C — True US Federal Denominators (`us_foia_lot_shipments.parquet`):
   - Joins CDC FOIA Pfizer (22-01962) & Moderna (23-00086) `doses_shipped` directly to our
     clean deduplicated `covid_lot_analysis.parquet`.
   - Computes raw AND age+sex+month-adjusted VAERS rates per 100,000 US doses shipped
     (directly auditing `howbad.info`'s unadjusted rankings!).
   - Links Moderna's DATED `ZIP3 x ship_week x VAX_LOT` shipments directly to v-safe Dose-1
     Day 0-7 active check-ins (`ZIP3 x vax_week`) for a shipment-weighted Bridge C test.

2. Diagnosis-Specific Lot Clustering (Age + Sex + Month Adjusted):
   - Tests 8 narrow clinical AESI phenotypes in VAERS (Myocarditis/Pericarditis, PE, DVT,
     Stroke/TIA, GBS, Bell's Palsy, Tinnitus, Anaphylaxis) across large US lots
     (`doses_shipped >= 100,000`), computing standardized reporting ratios (`SMR = O/E`),
     overdispersion (`chi2 / df`), and Bonferroni-significant outlier lots.
   - Tests model-identified AESI dispersion across exact-lot-linked v-safe Bridge-A
     registrants (`bridge_a_linked_registrants.parquet`).
"""

import json
import math
import os
import sys
import time

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.stats_utils import conditional_dispersion, partial_correlation, poisson_dispersion
from pipeline.paths import VAERS_PROC_DIR, VSAFE_PROC_DIR

OUT_DIR = os.path.join(VSAFE_PROC_DIR, "bridge_c_and_clustering")

VAERS_AESI_PTS = {
    "myo_pericarditis": ["Myocarditis", "Pericarditis", "Myopericarditis"],
    "pulmonary_embolism": ["Pulmonary embolism", "Pulmonary thrombosis"],
    "deep_vein_thrombosis": ["Deep vein thrombosis"],
    "stroke_tia": [
        "Cerebrovascular accident", "Ischaemic stroke", "Haemorrhagic stroke",
        "Transient ischaemic attack", "Cerebral infarction", "Cerebral haemorrhage",
    ],
    "guillain_barre": ["Guillain-Barre syndrome"],
    "bells_palsy": ["Bell's palsy", "Facial paralysis", "Facial paresis"],
    "tinnitus": ["Tinnitus"],
    "anaphylaxis": ["Anaphylactic reaction", "Anaphylactic shock", "Anaphylactoid reaction"],
}


def run_bridge_c_denominators(con: duckdb.DuckDBPyConnection) -> dict:
    print("\n=== Part 1: Bridge C — True US Federal Doses Shipped Denominators ===")
    foia_lot_pq = os.path.join(VAERS_PROC_DIR, "us_foia_lot_shipments.parquet")
    lot_an_pq = os.path.join(VAERS_PROC_DIR, "covid_lot_analysis.parquet")
    lot_dep_pq = os.path.join(VAERS_PROC_DIR, "lot_deployment_map.parquet")

    df = con.execute(f"""
        SELECT
            f.VAX_LOT,
            f.VAX_MANU,
            f.foia_source,
            f.doses_shipped,
            f.n_zip3s,
            f.min_ship_date,
            f.max_ship_date,
            COALESCE(a.total_reports, 0) AS total_reports,
            COALESCE(a.serious_count, 0) AS serious_count,
            COALESCE(a.death_count, 0) AS death_count,
            COALESCE(a.hospitalized_count, 0) AS hospitalized_count,
            a.mean_age,
            d.pct_female,
            CAST(DATE_TRUNC('month', d.median_date) AS VARCHAR) AS median_month
        FROM read_parquet('{foia_lot_pq}') f
        LEFT JOIN read_parquet('{lot_an_pq}') a ON f.VAX_LOT = a.VAX_LOT
        LEFT JOIN read_parquet('{lot_dep_pq}') d ON f.VAX_LOT = d.VAX_LOT
        WHERE f.doses_shipped > 0
    """).df()

    df["reports_per_100k"] = df["total_reports"] * 1e5 / df["doses_shipped"]
    df["serious_per_100k"] = df["serious_count"] * 1e5 / df["doses_shipped"]
    df["deaths_per_100k"] = df["death_count"] * 1e5 / df["doses_shipped"]

    out_pq = os.path.join(OUT_DIR, "us_lots_with_foia_denominators.parquet")
    df.to_parquet(out_pq, index=False, compression="zstd")
    df.to_csv(os.path.join(OUT_DIR, "us_lots_with_foia_denominators.csv"), index=False)

    summary = {
        "total_foia_canonical_lots": int(len(df)),
        "total_foia_doses_shipped": int(df["doses_shipped"].sum()),
        "lots_matched_in_vaers": int((df["total_reports"] > 0).sum()),
        "by_manufacturer": {},
    }

    for mfr in ["PFIZER\\BIONTECH", "MODERNA"]:
        sub = df[(df["VAX_MANU"] == mfr) & (df["doses_shipped"] >= 50000) & (df["total_reports"] > 0)].copy()
        if len(sub) < 10:
            continue

        # Variance explained (R^2) of log(serious_per_100k + 0.1) and log(deaths_per_100k + 0.05) by age + sex + deployment month!
        sub_reg = sub.dropna(subset=["mean_age", "pct_female", "median_month"]).copy()
        Z = pd.get_dummies(sub_reg[["median_month"]], dtype=float)
        Z["mean_age"] = sub_reg["mean_age"].astype(float)
        Z["pct_female"] = sub_reg["pct_female"].astype(float)
        Z["intercept"] = 1.0
        Zm = Z.to_numpy()
        w = np.sqrt(sub_reg["doses_shipped"].to_numpy(dtype=float))

        r2_metrics = {}
        for col, eps in [("reports_per_100k", 0.5), ("serious_per_100k", 0.1), ("deaths_per_100k", 0.05)]:
            raw_vals = sub_reg[col].to_numpy(dtype=float)
            y = np.log(raw_vals + eps)
            coef, _, rank, _ = np.linalg.lstsq(Zm * w[:, None], y * w, rcond=None)
            yhat = Zm @ coef
            y_bar = np.average(y, weights=w * w)
            ss_tot = np.sum((w * w) * (y - y_bar) ** 2)
            ss_res = np.sum((w * w) * (y - yhat) ** 2)
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            # Raw P90/P10 ratio (with model offset eps, AND unshifted) vs residual P90/P10 ratio
            raw_p90_p10 = float(np.exp(np.quantile(y, 0.90) - np.quantile(y, 0.10)))
            q90_raw = float(np.quantile(raw_vals, 0.90))
            q10_raw = float(np.quantile(raw_vals, 0.10))
            raw_p90_p10_unshifted = round(q90_raw / q10_raw, 2) if q10_raw > 0 else None
            resid = y - yhat
            adj_p90_p10 = float(np.exp(np.quantile(resid, 0.90) - np.quantile(resid, 0.10)))
            r2_metrics[col] = {
                "log_rate_offset_per_100k": eps,
                "r2_explained_by_age_sex_month": round(float(r2), 4),
                "adjusted_r2": round(float(1 - (1 - r2) * (len(y) - 1) / (len(y) - rank)), 4),
                "raw_p90_to_p10_ratio": round(raw_p90_p10, 2),
                "raw_p90_to_p10_ratio_unshifted": raw_p90_p10_unshifted,
                "age_sex_month_adjusted_p90_to_p10_ratio": round(adj_p90_p10, 2),
            }

        # Top 10 lots by raw serious_per_100k vs adjusted residual
        sub_reg["log_ser_resid"] = np.log(sub_reg["serious_per_100k"] + 0.1) - (
            Zm @ np.linalg.lstsq(Zm * w[:, None], np.log(sub_reg["serious_per_100k"].to_numpy() + 0.1) * w, rcond=None)[0]
        )
        top_adj = sub_reg.sort_values("log_ser_resid", ascending=False).head(5)[
            ["VAX_LOT", "doses_shipped", "total_reports", "serious_count", "death_count", "mean_age", "median_month", "serious_per_100k", "log_ser_resid"]
        ].to_dict(orient="records")

        summary["by_manufacturer"][mfr] = {
            "n_lots_ge_50k_doses": int(len(sub)),
            "total_doses_ge_50k": int(sub["doses_shipped"].sum()),
            "median_doses_per_lot": int(sub["doses_shipped"].median()),
            "overall_reports_per_100k": round(float(sub["total_reports"].sum() * 1e5 / sub["doses_shipped"].sum()), 2),
            "overall_serious_per_100k": round(float(sub["serious_count"].sum() * 1e5 / sub["doses_shipped"].sum()), 2),
            "overall_deaths_per_100k": round(float(sub["death_count"].sum() * 1e5 / sub["doses_shipped"].sum()), 2),
            "dispersion_before_vs_after_adjustment": r2_metrics,
            "top_5_adjusted_serious_residual_lots": top_adj,
        }
        print(
            f"  {mfr:<16} ({len(sub):,} lots >=50k doses, {sub['doses_shipped'].sum()/1e6:.1f}M doses): "
            f"serious={summary['by_manufacturer'][mfr]['overall_serious_per_100k']:.1f}/100k, "
            f"R^2(age+sex+month) on log(serious/100k)={r2_metrics['serious_per_100k']['r2_explained_by_age_sex_month']:.3f}, "
            f"P90/P10 shrinks {r2_metrics['serious_per_100k']['raw_p90_to_p10_ratio']:.1f}x -> {r2_metrics['serious_per_100k']['age_sex_month_adjusted_p90_to_p10_ratio']:.1f}x"
        )

    # Manufacturer-matched sensitivity: require VAERS VAX_MANU == FOIA VAX_MANU on the lot join
    vaers_data_pq = os.path.join(VAERS_PROC_DIR, "covid_data.parquet")
    vaers_vax_pq = os.path.join(VAERS_PROC_DIR, "covid_vax.parquet")
    summary["primary_join_policy"] = (
        "Primary staged table (bridge_c_us_lots_with_denominators.parquet) joins CDC FOIA shipments to "
        "covid_lot_analysis.parquet on canonical VAX_LOT string alone; manufacturer_matched_sensitivity "
        "below requires exact VAERS VAX_MANU == FOIA VAX_MANU agreement."
    )
    if os.path.exists(vaers_data_pq) and os.path.exists(vaers_vax_pq):
        mism_rows = con.execute(f"""
            WITH d_u AS (
                SELECT VAERS_ID,
                       BOOL_OR(COALESCE(DIED='Y',FALSE) OR COALESCE(HOSPITAL='Y',FALSE) OR COALESCE(L_THREAT='Y',FALSE) OR COALESCE(DISABLE='Y',FALSE)) AS is_ser,
                       BOOL_OR(COALESCE(DIED='Y',FALSE)) AS is_died
                FROM read_parquet('{vaers_data_pq}') GROUP BY 1
            ),
            pair_manus AS (
                SELECT v.VAERS_ID, v.VAX_LOT,
                       LIST(DISTINCT CASE WHEN v.VAX_MANU IN ('PFIZER\\BIONTECH','PFIZER-BIONTECH') THEN 'PFIZER\\BIONTECH' ELSE v.VAX_MANU END) AS manus
                FROM read_parquet('{vaers_vax_pq}') v
                WHERE v.VAX_LOT IS NOT NULL
                GROUP BY 1, 2
            )
            SELECT f.VAX_MANU AS foia_mfr,
                   COUNT(*) FILTER (WHERE NOT list_contains(p.manus, f.VAX_MANU)) AS non_matching_mfr_pairs,
                   COUNT(DISTINCT f.VAX_LOT) FILTER (WHERE NOT list_contains(p.manus, f.VAX_MANU)) AS lots_affected,
                   COUNT(*) FILTER (WHERE p.manus = ['JANSSEN']) AS all_janssen_pairs,
                   COUNT(DISTINCT f.VAX_LOT) FILTER (WHERE p.manus = ['JANSSEN']) AS all_janssen_lots,
                   COUNT(*) FILTER (WHERE p.manus = ['JANSSEN'] AND d.is_ser) AS all_janssen_serious,
                   COUNT(*) FILTER (WHERE p.manus = ['JANSSEN'] AND d.is_died) AS all_janssen_deaths
            FROM read_parquet('{out_pq}') f
            JOIN pair_manus p ON f.VAX_LOT = p.VAX_LOT
            JOIN d_u d ON p.VAERS_ID = d.VAERS_ID
            WHERE f.doses_shipped >= 50000 AND f.total_reports > 0
            GROUP BY 1
        """).fetchall()
        mism_dict = {
            r[0]: {
                "non_matching_mfr_pairs": int(r[1]),
                "lots_affected": int(r[2]),
                "all_janssen_pairs": int(r[3]),
                "all_janssen_lots": int(r[4]),
                "all_janssen_serious_pairs": int(r[5]),
                "all_janssen_death_pairs": int(r[6]),
            }
            for r in mism_rows
        }

        df_mfr = con.execute(f"""
            WITH d_u AS (
                SELECT
                    VAERS_ID,
                    TRY_CAST(AGE_YRS AS DOUBLE) AS age_yrs,
                    SEX,
                    COALESCE(
                        TRY_STRPTIME(VAX_DATE, '%m/%d/%Y')::DATE,
                        TRY_STRPTIME(ONSET_DATE, '%m/%d/%Y')::DATE,
                        TRY_STRPTIME(RECVDATE, '%m/%d/%Y')::DATE
                    ) AS best_dt,
                    BOOL_OR(COALESCE(DIED='Y',FALSE) OR COALESCE(HOSPITAL='Y',FALSE) OR COALESCE(L_THREAT='Y',FALSE) OR COALESCE(DISABLE='Y',FALSE)) OVER (PARTITION BY VAERS_ID) AS is_ser,
                    BOOL_OR(COALESCE(DIED='Y',FALSE)) OVER (PARTITION BY VAERS_ID) AS is_died,
                    ROW_NUMBER() OVER (PARTITION BY VAERS_ID ORDER BY TRY_STRPTIME(RECVDATE, '%m/%d/%Y')::DATE DESC NULLS LAST, TRY_CAST("ORDER" AS INTEGER) DESC NULLS LAST) AS rn
                FROM read_parquet('{vaers_data_pq}')
            ),
            d_clean AS (SELECT * FROM d_u WHERE rn = 1),
            vax_m AS (
                SELECT DISTINCT
                    VAERS_ID,
                    VAX_LOT,
                    CASE WHEN VAX_MANU IN ('PFIZER\\BIONTECH','PFIZER-BIONTECH') THEN 'PFIZER\\BIONTECH' ELSE VAX_MANU END AS mfr
                FROM read_parquet('{vaers_vax_pq}')
                WHERE VAX_LOT IS NOT NULL
            ),
            m_agg AS (
                SELECT
                    vm.VAX_LOT,
                    vm.mfr AS VAX_MANU,
                    COUNT(*) AS total_reports,
                    SUM(CASE WHEN d.is_ser THEN 1 ELSE 0 END) AS serious_count,
                    SUM(CASE WHEN d.is_died THEN 1 ELSE 0 END) AS death_count,
                    AVG(d.age_yrs) AS mean_age,
                    AVG(CASE WHEN d.SEX = 'F' THEN 100.0 ELSE 0.0 END) AS pct_female,
                    CAST(DATE_TRUNC('month', MEDIAN(CASE WHEN d.best_dt BETWEEN DATE '2020-12-01' AND DATE '2026-12-31' THEN d.best_dt ELSE NULL END)) AS VARCHAR) AS median_month
                FROM vax_m vm
                JOIN d_clean d USING (VAERS_ID)
                GROUP BY 1, 2
            )
            SELECT f.VAX_LOT, f.VAX_MANU, f.doses_shipped,
                   COALESCE(m.total_reports, 0) AS total_reports,
                   COALESCE(m.serious_count, 0) AS serious_count,
                   COALESCE(m.death_count, 0) AS death_count,
                   m.mean_age, m.pct_female, m.median_month
            FROM read_parquet('{foia_lot_pq}') f
            LEFT JOIN m_agg m ON f.VAX_LOT = m.VAX_LOT AND f.VAX_MANU = m.VAX_MANU
            WHERE f.doses_shipped > 0
        """).df()
        df_mfr["reports_per_100k"] = df_mfr["total_reports"] * 1e5 / df_mfr["doses_shipped"]
        df_mfr["serious_per_100k"] = df_mfr["serious_count"] * 1e5 / df_mfr["doses_shipped"]
        df_mfr["deaths_per_100k"] = df_mfr["death_count"] * 1e5 / df_mfr["doses_shipped"]

        mfr_sens = {"manufacturer_mismatch_audit_ge_50k_lots": mism_dict, "by_manufacturer": {}}
        for mfr in ["PFIZER\\BIONTECH", "MODERNA"]:
            sub = df_mfr[(df_mfr["VAX_MANU"] == mfr) & (df_mfr["doses_shipped"] >= 50000) & (df_mfr["total_reports"] > 0)].dropna(subset=["mean_age", "pct_female", "median_month"]).copy()
            Z = pd.get_dummies(sub[["median_month"]], dtype=float)
            Z["mean_age"] = sub["mean_age"].astype(float)
            Z["pct_female"] = sub["pct_female"].astype(float)
            Z["intercept"] = 1.0
            Zm = Z.to_numpy()
            w = np.sqrt(sub["doses_shipped"].to_numpy(dtype=float))
            rm = {}
            for col, eps in [("reports_per_100k", 0.5), ("serious_per_100k", 0.1), ("deaths_per_100k", 0.05)]:
                raw_vals = sub[col].to_numpy(dtype=float)
                y = np.log(raw_vals + eps)
                coef, _, rank, _ = np.linalg.lstsq(Zm * w[:, None], y * w, rcond=None)
                yhat = Zm @ coef
                y_bar = np.average(y, weights=w * w)
                r2 = 1.0 - np.sum((w * w) * (y - yhat) ** 2) / max(np.sum((w * w) * (y - y_bar) ** 2), 1e-12)
                raw_off = float(np.exp(np.quantile(y, 0.90) - np.quantile(y, 0.10)))
                q90_r, q10_r = float(np.quantile(raw_vals, 0.90)), float(np.quantile(raw_vals, 0.10))
                adj_off = float(np.exp(np.quantile(y - yhat, 0.90) - np.quantile(y - yhat, 0.10)))
                rm[col] = {
                    "log_rate_offset_per_100k": eps,
                    "r2_explained_by_age_sex_month": round(float(r2), 4),
                    "adjusted_r2": round(float(1 - (1 - r2) * (len(y) - 1) / (len(y) - rank)), 4),
                    "raw_p90_to_p10_ratio": round(raw_off, 2),
                    "raw_p90_to_p10_ratio_unshifted": round(q90_r / q10_r, 2) if q10_r > 0 else None,
                    "age_sex_month_adjusted_p90_to_p10_ratio": round(adj_off, 2),
                }
            mfr_sens["by_manufacturer"][mfr] = {
                "n_lots_ge_50k_doses": int(len(sub)),
                "total_doses_ge_50k": int(sub["doses_shipped"].sum()),
                "overall_reports_per_100k": round(float(sub["total_reports"].sum() * 1e5 / sub["doses_shipped"].sum()), 2),
                "overall_serious_per_100k": round(float(sub["serious_count"].sum() * 1e5 / sub["doses_shipped"].sum()), 2),
                "overall_deaths_per_100k": round(float(sub["death_count"].sum() * 1e5 / sub["doses_shipped"].sum()), 2),
                "dispersion_before_vs_after_adjustment": rm,
            }
        summary["manufacturer_matched_sensitivity"] = mfr_sens

    # Also test Moderna DATED ZIP3 x ship_week shipments vs v-safe Day 0-7 active check-ins!
    dated_pq = os.path.join(VAERS_PROC_DIR, "us_foia_dated_zip3_lot_shipments.parquet")
    if os.path.exists(dated_pq):
        reg_pq = os.path.join(VSAFE_PROC_DIR, "structured", "registrants.parquet")
        vax_pq = os.path.join(VSAFE_PROC_DIR, "structured", "vaccinations.parquet")
        chk_pq = os.path.join(VSAFE_PROC_DIR, "structured", "checkins", "health_checkins.parquet")

        mod_df = con.execute(f"""
            WITH lot_rates AS (
                SELECT VAX_LOT,
                       serious_count * 1e5 / doses_shipped AS lot_serious_per_100k,
                       reports_per_100k
                FROM read_parquet('{out_pq}')
                WHERE VAX_MANU = 'MODERNA' AND doses_shipped >= 50000 AND total_reports >= 20
            ),
            zip_week_exposure AS (
                SELECT
                    s.ZIP3,
                    s.STATE,
                    CAST(s.ship_week AS DATE) AS ship_week,
                    SUM(s.doses_shipped) AS cell_doses_shipped,
                    SUM(s.doses_shipped * lr.lot_serious_per_100k) / SUM(s.doses_shipped) AS foia_weighted_lot_ser_100k
                FROM read_parquet('{dated_pq}') s
                JOIN lot_rates lr ON s.VAX_LOT = lr.VAX_LOT
                WHERE s.VAX_MANU = 'MODERNA'
                  AND CAST(s.ship_week AS DATE) BETWEEN DATE '2020-12-14' AND DATE '2021-09-30'
                GROUP BY s.ZIP3, s.STATE, CAST(s.ship_week AS DATE)
                HAVING SUM(s.doses_shipped) >= 500
            ),
            vs_mod_d1 AS (
                SELECT
                    v.REGISTRANT_CODE,
                    SUBSTR(TRIM(r.ZIP_CODE), 1, 3) AS ZIP3,
                    DATE_TRUNC('week', TRY_CAST(v.VACCINATION_DATE AS DATE)) AS vax_week
                FROM read_parquet('{vax_pq}') v
                JOIN read_parquet('{reg_pq}') r USING (REGISTRANT_CODE)
                WHERE TRY_CAST(v.DOSE_NUMBER AS INTEGER) = 1
                  AND v.MANUFACTURER ILIKE '%Moderna%'
                  AND TRY_CAST(v.VACCINATION_DATE AS DATE) BETWEEN DATE '2020-12-14' AND DATE '2021-10-15'
            ),
            vs_d07 AS (
                SELECT
                    d.REGISTRANT_CODE,
                    d.ZIP3,
                    d.vax_week,
                    BOOL_OR(c.HEALTHCARE_VISITS ILIKE '%Hospitalization%' OR c.HEALTHCARE_VISITS ILIKE '%Emergency%') AS er_plus,
                    BOOL_OR(c.HEALTHCARE_VISITS ILIKE '%Hospitalization%') AS hosp
                FROM vs_mod_d1 d
                JOIN read_parquet('{chk_pq}') c USING (REGISTRANT_CODE)
                WHERE c.SURVEY_STATIC_ID LIKE '%dose1%'
                  AND TRY_CAST(c.DAYS_SINCE AS INTEGER) BETWEEN 0 AND 7
                GROUP BY d.REGISTRANT_CODE, d.ZIP3, d.vax_week
            ),
            vs_cells AS (
                SELECT
                    ZIP3,
                    vax_week,
                    COUNT(*) AS n_vsafe,
                    AVG(CASE WHEN er_plus THEN 1.0 ELSE 0.0 END) AS vsafe_er_rate,
                    AVG(CASE WHEN hosp THEN 1.0 ELSE 0.0 END) AS vsafe_hosp_rate
                FROM vs_d07
                GROUP BY ZIP3, vax_week
                HAVING COUNT(*) >= 50
            )
            -- Match v-safe vaccination week to shipments in same week or prior week (0..14 day shelf lag)
            SELECT
                vc.ZIP3,
                CAST(vc.vax_week AS VARCHAR) AS vax_week,
                vc.n_vsafe,
                vc.vsafe_er_rate,
                vc.vsafe_hosp_rate,
                SUM(ze.cell_doses_shipped * ze.foia_weighted_lot_ser_100k) / SUM(ze.cell_doses_shipped) AS shipped_lot_ser_100k
            FROM vs_cells vc
            JOIN zip_week_exposure ze
                ON vc.ZIP3 = ze.ZIP3
               AND DATEDIFF('day', ze.ship_week, vc.vax_week) BETWEEN 0 AND 14
            GROUP BY vc.ZIP3, vc.vax_week, vc.n_vsafe, vc.vsafe_er_rate, vc.vsafe_hosp_rate
        """).df()

        if len(mod_df) >= 50:
            rho_er, p_er = stats.spearmanr(mod_df["shipped_lot_ser_100k"], mod_df["vsafe_er_rate"])
            rho_h, p_h = stats.spearmanr(mod_df["shipped_lot_ser_100k"], mod_df["vsafe_hosp_rate"])
            # Two-way FE: ZIP3 + vax_week
            Z = pd.get_dummies(mod_df[["ZIP3", "vax_week"]], dtype=float).to_numpy()
            x = mod_df["shipped_lot_ser_100k"]
            er = partial_correlation(x, mod_df["vsafe_er_rate"], Z, mod_df["ZIP3"], mod_df["n_vsafe"])
            hosp = partial_correlation(x, mod_df["vsafe_hosp_rate"], Z, mod_df["ZIP3"], mod_df["n_vsafe"])
            r_fe_er, p_fe_er = er["r"], er["p"]
            r_fe_h, p_fe_h = hosp["r"], hosp["p"]
            summary["bridge_c_moderna_zip3_dated_shipments_vs_vsafe"] = {
                "n_zip3_week_cells": int(len(mod_df)),
                "total_vsafe_people": int(mod_df["n_vsafe"].sum()),
                "raw_spearman_er": {"rho": round(float(rho_er), 4), "p": round(float(p_er), 6)},
                "raw_spearman_hosp": {"rho": round(float(rho_h), 4), "p": round(float(p_h), 6)},
                "zip3_plus_week_fe_er": er,
                "zip3_plus_week_fe_hosp": hosp,
            }
            print(
                f"  Bridge C Moderna Dated ZIP3xWeek Shipments -> v-safe ({len(mod_df):,} cells, {int(mod_df['n_vsafe'].sum()):,} people): "
                f"ZIP3+Week FE ER+ r={r_fe_er:.4f} (p={p_fe_er:.4g}), Hosp r={r_fe_h:.4f} (p={p_fe_h:.4g})"
            )

    return summary


def run_diagnosis_specific_lot_clustering(con: duckdb.DuckDBPyConnection) -> dict:
    print("\n=== Part 2: Diagnosis-Specific Lot Clustering (Age + Sex + Month Adjusted) ===")
    vaers_data_pq = os.path.join(VAERS_PROC_DIR, "covid_data.parquet")
    vaers_vax_pq = os.path.join(VAERS_PROC_DIR, "covid_vax.parquet")
    vaers_sym_pq = os.path.join(VAERS_PROC_DIR, "covid_symptoms.parquet")
    foia_lot_pq = os.path.join(VAERS_PROC_DIR, "us_foia_lot_shipments.parquet")

    vaers_clustering = vaers_dispersion(con, vaers_data_pq, vaers_vax_pq, vaers_sym_pq, foia_lot_pq)
    return {
        "vaers_age_sex_month_adjusted_aesi_lot_clustering": vaers_clustering,
        "vsafe_bridge_a_exact_lot_aesi_clustering": bridge_a_dispersion(con),
    }


def vaers_dispersion(con, vaers_data_pq, vaers_vax_pq, vaers_sym_pq, foia_lot_pq):
    # Build clean per-(VAERS_ID, VAX_LOT) base table using consistent 1-row-per-VAERS_ID follow-up dedup
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE vaers_clean_reports AS
        WITH vaers_1row AS (
            SELECT
                VAERS_ID,
                AGE_YRS,
                SEX,
                VAX_DATE,
                RECVDATE
            FROM read_parquet('{vaers_data_pq}')
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY VAERS_ID
                ORDER BY TRY_STRPTIME(RECVDATE, '%m/%d/%Y') DESC NULLS LAST, "ORDER" DESC NULLS LAST
            ) = 1
        ),
        vax_u AS (
            SELECT DISTINCT
                v.VAERS_ID,
                v.VAX_LOT,
                CASE WHEN v.VAX_MANU IN ('PFIZER\\BIONTECH','PFIZER-BIONTECH') THEN 'PFIZER\\BIONTECH' ELSE v.VAX_MANU END AS mfr
            FROM read_parquet('{vaers_vax_pq}') v
            JOIN read_parquet('{foia_lot_pq}') f ON v.VAX_LOT = f.VAX_LOT
            WHERE v.VAX_LOT IS NOT NULL AND f.doses_shipped >= 100000
        )
        SELECT
            vu.VAERS_ID,
            vu.VAX_LOT,
            vu.mfr,
            CASE
                WHEN d.AGE_YRS < 18 THEN '00-17'
                WHEN d.AGE_YRS < 30 THEN '18-29'
                WHEN d.AGE_YRS < 45 THEN '30-44'
                WHEN d.AGE_YRS < 65 THEN '45-64'
                WHEN d.AGE_YRS >= 65 THEN '65+'
                ELSE 'UNK'
            END AS age_band,
            CASE WHEN UPPER(d.SEX) IN ('M','F') THEN UPPER(d.SEX) ELSE 'U' END AS sex_band,
            STRFTIME(DATE_TRUNC('month', COALESCE(
                TRY_STRPTIME(d.VAX_DATE, '%m/%d/%Y')::DATE,
                TRY_STRPTIME(d.RECVDATE, '%m/%d/%Y')::DATE
            )), '%Y-%m') AS vax_month
        FROM vax_u vu
        JOIN vaers_1row d USING (VAERS_ID)
    """)

    # Unpivot VAERS SYMPTOM1..5 into (VAERS_ID, pt)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE vaers_pts AS
        SELECT DISTINCT VAERS_ID, pt FROM (
            SELECT VAERS_ID, SYMPTOM1 AS pt FROM read_parquet('{vaers_sym_pq}') WHERE SYMPTOM1 IS NOT NULL
            UNION ALL SELECT VAERS_ID, SYMPTOM2 FROM read_parquet('{vaers_sym_pq}') WHERE SYMPTOM2 IS NOT NULL
            UNION ALL SELECT VAERS_ID, SYMPTOM3 FROM read_parquet('{vaers_sym_pq}') WHERE SYMPTOM3 IS NOT NULL
            UNION ALL SELECT VAERS_ID, SYMPTOM4 FROM read_parquet('{vaers_sym_pq}') WHERE SYMPTOM4 IS NOT NULL
            UNION ALL SELECT VAERS_ID, SYMPTOM5 FROM read_parquet('{vaers_sym_pq}') WHERE SYMPTOM5 IS NOT NULL
        )
    """)

    vaers_clustering = {}
    for aesi, pts in VAERS_AESI_PTS.items():
        pt_sql = ", ".join("'" + p.replace("'", "''") + "'" for p in pts)
        # Indirect standardization: within each (mfr, age_band, sex_band, vax_month) stratum,
        # compute baseline AESI share among VAERS reports, then sum expected AESI reports per lot!
        lot_df = con.execute(f"""
            WITH flagged AS (
                SELECT
                    r.*,
                    CASE WHEN EXISTS (
                        SELECT 1 FROM vaers_pts vp
                        WHERE vp.VAERS_ID = r.VAERS_ID AND vp.pt IN ({pt_sql})
                    ) THEN 1 ELSE 0 END AS is_aesi
                FROM vaers_clean_reports r
                WHERE r.vax_month BETWEEN '2020-12' AND '2022-06'
            ),
            strata_rate AS (
                SELECT mfr, age_band, sex_band, vax_month,
                       AVG(is_aesi) AS p_stratum
                FROM flagged
                GROUP BY 1, 2, 3, 4
            )
            SELECT
                f.VAX_LOT,
                f.mfr,
                COUNT(*) AS n_reports,
                SUM(f.is_aesi) AS obs,
                SUM(sr.p_stratum) AS exp
            FROM flagged f
            JOIN strata_rate sr
                ON f.mfr = sr.mfr AND f.age_band = sr.age_band
               AND f.sex_band = sr.sex_band AND f.vax_month = sr.vax_month
            GROUP BY f.VAX_LOT, f.mfr
            HAVING SUM(sr.p_stratum) >= 1.5
        """).df()

        if len(lot_df) < 10:
            continue

        obs = lot_df["obs"].to_numpy(dtype=float)
        exp = lot_df["exp"].to_numpy(dtype=float)
        chi2 = float(np.sum((obs - exp) ** 2 / exp))
        df_chi = len(lot_df) - 1
        dispersion = chi2 / max(1, df_chi)
        global_p = float(stats.chi2.sf(chi2, df_chi))

        # Exact upper-tail Poisson p-values per lot with Bonferroni adjustment
        lot_df["smr"] = lot_df["obs"] / lot_df["exp"]
        lot_df["p_upper"] = [float(stats.poisson.sf(int(o) - 1, e)) if o > 0 else 1.0 for o, e in zip(obs, exp)]
        lot_df["p_bonf"] = np.minimum(lot_df["p_upper"] * len(lot_df), 1.0)

        outliers = lot_df[(lot_df["p_bonf"] < 0.01) & (lot_df["smr"] >= 2.0)].sort_values("p_upper")
        vaers_clustering[aesi] = {
            "n_lots_tested_exp_ge_1_5": int(len(lot_df)),
            "total_obs_cases": int(obs.sum()),
            "chi2_overdispersion_ratio": round(dispersion, 3),
            "global_homogeneity_p": float(f"{global_p:.3e}"),
            "n_bonferroni_p01": int((lot_df["p_bonf"] < 0.01).sum()),
            "n_bonferroni_outliers_p01_smr2": int(len(outliers)),
            "top_outliers": outliers.head(5)[["VAX_LOT", "mfr", "n_reports", "obs", "exp", "smr", "p_bonf"]].round(3).to_dict(orient="records"),
        }
        print(
            f"  VAERS {aesi:<22}: {len(lot_df):>3} lots, obs={int(obs.sum()):>5,}, "
            f"dispersion(chi2/df)={dispersion:.2f} (p={global_p:.2e}), Bonf outliers(p<0.01 & SMR>=2)={len(outliers)}"
        )

    return vaers_clustering


def bridge_a_dispersion(con):
    ba_pq = os.path.join(VSAFE_PROC_DIR, "openvsafe_audit_and_bridges", "bridge_a_linked_registrants.parquet")
    aesi_pq = os.path.join(VSAFE_PROC_DIR, "aesi", "confirmed_registrants_by_term.parquet")
    # The same primary, non-null lot must define both the denominator and cases.
    ba = con.execute("""
        SELECT REGISTRANT_CODE, vax_lot, mfr_norm
        FROM read_parquet(?) WHERE vax_lot IS NOT NULL
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY REGISTRANT_CODE ORDER BY vax_date, VAERS_ID
        ) = 1
    """, [ba_pq]).df()
    if ba.REGISTRANT_CODE.duplicated().any() or ba.mfr_norm.isna().any():
        raise ValueError("Expected one primary lot and manufacturer per registrant")
    cases = con.execute("""
        SELECT DISTINCT REGISTRANT_CODE, term FROM read_parquet(?) WHERE strict_confirmed
    """, [aesi_pq]).df()
    cells = pd.crosstab(ba.mfr_norm, ba.vax_lot)
    sizes = cells.to_numpy()
    ba_tests = {}
    for term, group in cases.groupby("term"):
        flags = ba.REGISTRANT_CODE.isin(group.REGISTRANT_CODE)
        n = int(flags.sum())
        if not n:
            continue
        observed = flags.groupby(ba.vax_lot).sum().reindex(cells.columns).to_numpy()
        info = ba_tests[term] = {
            "bridge_a_people": n,
            "distinct_lots_hit": int(np.count_nonzero(observed)),
            "max_cases_in_single_lot": int(observed.max()),
        }
        if n < 40:
            continue
        totals = flags.groupby(ba.mfr_norm).sum().reindex(cells.index).to_numpy()
        expected = ((totals / sizes.sum(axis=1)) @ sizes).round(10)
        keep = expected >= 0.5
        if keep.sum() < 5:
            continue
        # Release only anonymous margins, ordered by expected count for replay.
        order = np.argsort(expected[keep], kind="stable")
        means = expected[keep][order]
        margins = np.column_stack((sizes[:, keep][:, order], sizes[:, ~keep].sum(axis=1)))
        chi2 = float(np.sum((observed[keep][order] - means) ** 2 / means))
        df = len(means) - 1
        info.update(
            n_lots_tested=len(means), observed_cases=int(observed[keep].sum()),
            expected_counts=means.tolist(), pearson_statistic=chi2,
            manufacturer_sizes=margins.tolist(), manufacturer_cases=totals.tolist(),
            dispersion_chi2_df=round(chi2 / df, 3),
            p_homogeneity=round(float(stats.chi2.sf(chi2, df)), 4),
            poisson_mc_p=poisson_dispersion(means, chi2),
            permutation_mc_p=conditional_dispersion(margins, totals, means, chi2),
        )
    return ba_tests


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    con.execute("SET threads=4")

    p1 = run_bridge_c_denominators(con)
    p1["raw_vaers_lot_strings"] = con.execute(
        "SELECT COUNT(DISTINCT VAX_LOT_RAW) FROM read_parquet(?)",
        [os.path.join(VAERS_PROC_DIR, "covid_vax.parquet")],
    ).fetchone()[0]
    p2 = run_diagnosis_specific_lot_clustering(con)

    bundle = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "part_1_bridge_c_us_foia_denominators": p1,
        "part_2_diagnosis_specific_lot_clustering": p2,
    }
    out_json = os.path.join(OUT_DIR, "bridge_c_and_clustering_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    print(f"\n=== Completed Bridge C & Diagnosis Clustering in {time.time() - t0:.1f}s ===")
    print(f"  Saved: {out_json}")


if __name__ == "__main__":
    main()
