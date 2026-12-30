"""
Manufacturer-Month Temporal Comparison: VAERS vs V-Safe

Compares VAERS and v-safe dose-1 hospitalization rates within 0-7
days of vaccination, by manufacturer and month.

Both sides measure the same construct:
  - VAERS: dose-1 reports (VAX_DOSE_SERIES='1') with onset 0-7 days
    post-vaccination (NUMDAYS), bucketed by vaccination month.
    Deaths/hospitalizations counted per distinct VAERS_ID.
  - V-safe: dose-1 registrants with hospitalization in days 0-7
    check-ins, bucketed by vaccination month. Inner join only.

CDC denominator is dose-1 recipients (administered_dose1_recip),
     not all-doses. Only available as all-manufacturer total.
Per-manufacturer correlations use VAERS case-mix hosp% (descriptive).
     All-manufacturer CDC-normalized rate is a separate descriptive series.
CDC data built by pipeline/build_cdc_doses.py (reproducible).
Caveat cites specific CDC dose-1 revision (Axios Dec 2021).
Uses integer hospitalization counts from queries, not rounded %.
Chi-square test for lot-level heterogeneity within manufacturer-months.

Correlation on first differences removes shared time trends.
Output folder retains legacy name lot_crossref for pipeline compat.

Usage:
    python pipeline/lot_crossref.py
"""

import os
import sys
import time
import json
import math
import duckdb
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import VSAFE_PROC_DIR, VAERS_PROC_DIR

OUTPUT_DIR = os.path.join(VSAFE_PROC_DIR, "lot_crossref")
VAERS_DIR = VAERS_PROC_DIR
VACCINATIONS = os.path.join(VSAFE_PROC_DIR, "structured", "vaccinations.parquet")
CHECKINS = os.path.join(VSAFE_PROC_DIR, "structured", "checkins", "health_checkins.parquet")


def spearman_rank(xs, ys):
    """Compute Spearman rank correlation."""
    n = len(xs)
    if n < 4:
        return None

    return float(spearmanr(xs, ys).statistic)


def spearman_p(rho, n):
    """Two-sided p-value for Spearman rho via t-approximation."""
    if n < 4 or rho is None or abs(rho) >= 1.0:
        return 0.0 if (rho is not None and abs(rho) >= 1.0) else None
    t_stat = rho * math.sqrt((n - 2) / (1 - rho * rho))
    df = n - 2
    z = abs(t_stat) * (1 - 1 / (4 * df)) / math.sqrt(1 + t_stat * t_stat / (2 * df))
    p = 2 * (1 - 0.5 * (1 + math.erf(z / math.sqrt(2))))
    return p


def first_differences(series):
    """Return list of (x[i] - x[i-1])."""
    return [series[i] - series[i - 1] for i in range(1, len(series))]


def chi_square_lots(lot_rows):
    """Chi-square test for lot heterogeneity.
    lot_rows: list of (n_reports, n_hosp) per lot.
    Tests H0: all lots have the same hospitalization rate.
    Uses scipy.stats.chi2.sf for accurate p-values.
    df based on actually included lots, not all lots.
    Returns (chi2, df, p_value, n_included) or None if insufficient data."""
    from scipy.stats import chi2 as chi2_dist

    # Filter out lots with expected count < 1
    # First pass — filter to lots with expected >= 1
    # using a preliminary pooled rate from all lots
    total_n = sum(r[0] for r in lot_rows)
    total_h = sum(r[1] for r in lot_rows)

    if total_n == 0 or total_h == 0 or total_h == total_n:
        return None

    p_hat_prelim = total_h / total_n

    included = []
    for n_i, h_i in lot_rows:
        if n_i == 0:
            continue
        e_h = n_i * p_hat_prelim
        e_nh = n_i * (1 - p_hat_prelim)
        if e_h >= 1 and e_nh >= 1:
            included.append((n_i, h_i))

    k = len(included)
    if k < 2:
        return None

    # Recompute pooled rate from included lots only
    incl_n = sum(r[0] for r in included)
    incl_h = sum(r[1] for r in included)
    if incl_n == 0 or incl_h == 0 or incl_h == incl_n:
        return None
    p_hat = incl_h / incl_n

    chi2_val = 0.0
    for n_i, h_i in included:
        e_h = n_i * p_hat
        e_nh = n_i * (1 - p_hat)
        chi2_val += (h_i - e_h) ** 2 / e_h + ((n_i - h_i) - e_nh) ** 2 / e_nh

    # df based on included lots only
    df = k - 1
    if df < 1:
        return None

    # Use scipy for accurate p-value
    p_val = float(chi2_dist.sf(chi2_val, df))

    return (round(chi2_val, 2), df, p_val, k)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    con.execute("SET threads=1")
    con.execute("SET preserve_insertion_order=false")

    t0 = time.time()

    # === Step 1: VAERS dose-1, onset 0-7 days, by vax month ===
    # Store integer hospitalizations, not just rounded %
    print("=== Step 1: VAERS dose-1, onset 0-7 days, by vax month ===", flush=True)

    vaers_monthly = con.execute(f"""
        WITH per_report AS (
            SELECT
                d.VAERS_ID,
                CASE
                    WHEN v.VAX_MANU IN ('PFIZER\\BIONTECH', 'PFIZER-BIONTECH') THEN 'PFIZER\\BIONTECH'
                    ELSE v.VAX_MANU
                END as manufacturer,
                DATE_TRUNC('month',
                    COALESCE(
                        CAST(try_strptime(d.VAX_DATE, '%m/%d/%Y') AS DATE),
                        CAST(try_strptime(d.ONSET_DATE, '%m/%d/%Y') AS DATE)
                        - CAST(COALESCE(d.NUMDAYS, 0) AS INTEGER) * INTERVAL '1 day'
                    )
                ) as vax_month,
                MAX(CASE WHEN d.DIED = 'Y' THEN 1 ELSE 0 END) as died,
                MAX(CASE WHEN d.HOSPITAL = 'Y' THEN 1 ELSE 0 END) as hosp
            FROM read_parquet('{VAERS_DIR}/covid_vax.parquet') v
            JOIN read_parquet('{VAERS_DIR}/covid_data.parquet') d
                ON v.VAERS_ID = d.VAERS_ID
            WHERE v.VAX_DOSE_SERIES = '1'
              AND (
                  (d.VAX_DATE IS NOT NULL AND d.ONSET_DATE IS NOT NULL
                   AND DATEDIFF('day',
                       CAST(try_strptime(d.VAX_DATE, '%m/%d/%Y') AS DATE),
                       CAST(try_strptime(d.ONSET_DATE, '%m/%d/%Y') AS DATE)) BETWEEN 0 AND 7)
                  OR
                  (d.VAX_DATE IS NULL AND d.NUMDAYS >= 0 AND d.NUMDAYS <= 7
                   AND d.ONSET_DATE IS NOT NULL AND d.ONSET_DATE != '')
              )
            GROUP BY d.VAERS_ID, manufacturer, vax_month
        )
        SELECT
            manufacturer,
            vax_month as month,
            COUNT(*) as n_reports,
            SUM(died) as deaths,
            SUM(hosp) as hospitalizations,
            ROUND(SUM(hosp) * 100.0 / COUNT(*), 3) as hosp_rate_pct
        FROM per_report
        WHERE vax_month >= DATE '2020-12-01' AND vax_month <= DATE '2023-12-31'
        GROUP BY manufacturer, month
        HAVING COUNT(*) >= 10
        ORDER BY manufacturer, month
    """).fetchall()

    print(f"  VAERS monthly records: {len(vaers_monthly)}")
    for r in vaers_monthly[:5]:
        print(f"    {str(r[0])[:19]:<20s} {str(r[1])[:10]} {r[2]:>6,} reports, "
              f"{r[4]:>4,} hosp ({r[5]:.1f}%)")

    # === Step 2: V-safe denominator ===
    print("\n=== Step 2: V-safe dose-1 vaccinations per month ===", flush=True)

    vsafe_denom = con.execute(f"""
        SELECT
            MANUFACTURER,
            DATE_TRUNC('month', VACCINATION_DATE) as month,
            COUNT(DISTINCT REGISTRANT_CODE) as n_vaccinated
        FROM read_parquet('{VACCINATIONS}')
        WHERE DOSE_NUMBER = 1
          AND MANUFACTURER IN ('Moderna', 'Pfizer-BioNTech')
          AND VACCINATION_DATE >= DATE '2020-12-01'
          AND VACCINATION_DATE <= DATE '2023-12-31'
        GROUP BY MANUFACTURER, month
        ORDER BY MANUFACTURER, month
    """).fetchall()

    print(f"  {len(vsafe_denom)} records")

    # === Step 2b: CDC dose-1 denominator ===
    # dose-1 only, not all-doses
    # built by pipeline/build_cdc_doses.py
    # specific caveat about Dec 2021 revision
    print("\n=== Step 2b: CDC dose-1 administered (national, all manufacturers) ===", flush=True)

    cdc_dose1_path = os.path.join(VAERS_DIR, "cdc_monthly_dose1.csv")
    cdc_dose1_by_month = {}  # month -> new_dose1
    if os.path.exists(cdc_dose1_path):
        import csv as csvmod
        with open(cdc_dose1_path) as f:
            reader = csvmod.DictReader(f)
            for row in reader:
                month = row["month"] + "-01"
                dose1 = int(float(row["new_dose1"]))
                if dose1 > 0:
                    cdc_dose1_by_month[month] = dose1
        print(f"  {len(cdc_dose1_by_month)} months with dose-1 data")
        print(f"  NOTE: All-manufacturer total only (no per-mfr dose-1 in CDC API)")
        print(f"  NOTE: CDC revised dose-1 counts Dec 2021 — booster/dose-2 miscount")
        print(f"        (Axios Dec 18 2021: https://www.axios.com/2021/12/18/"
              f"cdc-revises-data-overcounting-number-vaccinations)")
    else:
        print(f"  WARNING: {cdc_dose1_path} not found. Run: python pipeline/build_cdc_doses.py")

    # === Step 3: V-safe hosp in days 0-7 by vax month (inner join) ===
    print("\n=== Step 3: V-safe hosp in days 0-7 by vax month ===", flush=True)

    vsafe_monthly = con.execute(f"""
        WITH dose1_people AS (
            SELECT REGISTRANT_CODE, MANUFACTURER,
                   DATE_TRUNC('month', VACCINATION_DATE) as vax_month
            FROM read_parquet('{VACCINATIONS}')
            WHERE DOSE_NUMBER = 1
              AND MANUFACTURER IN ('Moderna', 'Pfizer-BioNTech')
              AND VACCINATION_DATE >= DATE '2020-12-01'
              AND VACCINATION_DATE <= DATE '2023-12-31'
        ),
        person_sev AS (
            SELECT
                REGISTRANT_CODE,
                MAX(CASE
                    WHEN HEALTHCARE_VISITS ILIKE '%hospitalization%' THEN 1 ELSE 0
                END) as was_hosp,
                MAX(CASE
                    WHEN HEALTHCARE_VISITS ILIKE '%emergency%'
                      OR HEALTHCARE_VISITS ILIKE '%hospitalization%' THEN 1 ELSE 0
                END) as was_er_plus
            FROM read_parquet('{CHECKINS}')
            WHERE SURVEY_STATIC_ID LIKE '%dose1%'
              AND TRY_CAST(DAYS_SINCE AS INTEGER) BETWEEN 0 AND 7
            GROUP BY REGISTRANT_CODE
        )
        SELECT
            dp.MANUFACTURER,
            dp.vax_month as month,
            COUNT(DISTINCT dp.REGISTRANT_CODE) as n_people,
            SUM(CASE WHEN ps.was_hosp = 1 THEN 1 ELSE 0 END) as n_hosp,
            SUM(CASE WHEN ps.was_er_plus = 1 THEN 1 ELSE 0 END) as n_er_plus,
            ROUND(AVG(CASE WHEN ps.was_hosp = 1 THEN 1.0 ELSE 0 END) * 100, 4) as pct_hosp,
            ROUND(AVG(CASE WHEN ps.was_er_plus = 1 THEN 1.0 ELSE 0 END) * 100, 4) as pct_er_plus
        FROM dose1_people dp
        JOIN person_sev ps ON dp.REGISTRANT_CODE = ps.REGISTRANT_CODE
        GROUP BY dp.MANUFACTURER, dp.vax_month
        HAVING COUNT(DISTINCT dp.REGISTRANT_CODE) >= 100
        ORDER BY dp.MANUFACTURER, dp.vax_month
    """).fetchall()

    print(f"  {len(vsafe_monthly)} records")

    # === Step 4: Lot-level heterogeneity test ===
    # Chi-square test — do lots differ in hosp% more than binomial chance?
    print("\n=== Step 4: Lot-level heterogeneity test ===", flush=True)

    lot_detail = con.execute(f"""
        WITH per_report AS (
            SELECT
                d.VAERS_ID,
                CASE
                    WHEN v.VAX_MANU IN ('PFIZER\\BIONTECH', 'PFIZER-BIONTECH') THEN 'PFIZER\\BIONTECH'
                    ELSE v.VAX_MANU
                END as manufacturer,
                v.VAX_LOT,
                DATE_TRUNC('month',
                    COALESCE(
                        CAST(try_strptime(d.VAX_DATE, '%m/%d/%Y') AS DATE),
                        CAST(try_strptime(d.ONSET_DATE, '%m/%d/%Y') AS DATE)
                        - CAST(COALESCE(d.NUMDAYS, 0) AS INTEGER) * INTERVAL '1 day'
                    )
                ) as vax_month,
                MAX(CASE WHEN d.HOSPITAL = 'Y' THEN 1 ELSE 0 END) as hosp
            FROM read_parquet('{VAERS_DIR}/covid_vax.parquet') v
            JOIN read_parquet('{VAERS_DIR}/covid_data.parquet') d
                ON v.VAERS_ID = d.VAERS_ID
            WHERE v.VAX_DOSE_SERIES = '1'
              AND v.VAX_LOT IS NOT NULL AND v.VAX_LOT != ''
              AND (
                  (d.VAX_DATE IS NOT NULL AND d.ONSET_DATE IS NOT NULL
                   AND DATEDIFF('day',
                       CAST(try_strptime(d.VAX_DATE, '%m/%d/%Y') AS DATE),
                       CAST(try_strptime(d.ONSET_DATE, '%m/%d/%Y') AS DATE)) BETWEEN 0 AND 7)
                  OR
                  (d.VAX_DATE IS NULL AND d.NUMDAYS >= 0 AND d.NUMDAYS <= 7
                   AND d.ONSET_DATE IS NOT NULL AND d.ONSET_DATE != '')
              )
            GROUP BY d.VAERS_ID, manufacturer, v.VAX_LOT, vax_month
        )
        SELECT
            manufacturer,
            vax_month as month,
            VAX_LOT,
            COUNT(*) as n_reports,
            SUM(hosp) as n_hosp
        FROM per_report
        WHERE vax_month >= DATE '2020-12-01' AND vax_month <= DATE '2023-12-31'
        GROUP BY manufacturer, VAX_LOT, vax_month
        HAVING COUNT(*) >= 5
        ORDER BY manufacturer, vax_month, VAX_LOT
    """).fetchall()

    # Group by manufacturer-month for chi-square
    from collections import defaultdict
    lot_by_mfr_month = defaultdict(list)
    for r in lot_detail:
        key = (str(r[0]).strip(), str(r[1])[:10])
        lot_by_mfr_month[key].append((r[3], r[4]))  # (n_reports, n_hosp)

    lot_tests = []
    total_tested = 0
    for (mfr, month), lots in sorted(lot_by_mfr_month.items()):
        if len(lots) < 3:
            continue
        result = chi_square_lots(lots)
        if result:
            chi2, df, p_val, n_included = result
            total_tested += 1
            lot_tests.append({
                "manufacturer": mfr,
                "month": month,
                "n_lots_total": len(lots),
                "n_lots_included": n_included,
                "total_reports": sum(r[0] for r in lots),
                "total_hosp": sum(r[1] for r in lots),
                "chi2": chi2,
                "df": df,
                "p_value": p_val,
            })

    # Apply Bonferroni across all lot tests
    n_lot_tests = len(lot_tests)
    sig_nominal = 0
    sig_bonferroni = 0
    for t in lot_tests:
        t["p_bonferroni"] = min(t["p_value"] * n_lot_tests, 1.0)
        if t["p_value"] < 0.05:
            sig_nominal += 1
        if t["p_bonferroni"] < 0.05:
            sig_bonferroni += 1

    print(f"  Tested {total_tested} manufacturer-months (3+ lots, lots with expected>=1)")
    print(f"  Nominal p<0.05: {sig_nominal}/{total_tested}")
    print(f"  Bonferroni-adjusted p<0.05: {sig_bonferroni}/{total_tested}")
    expected_by_chance = total_tested * 0.05
    print(f"  Expected by chance at 5%: {expected_by_chance:.1f}")

    if lot_tests:
        top = sorted(lot_tests, key=lambda x: x["p_value"])[:5]
        print(f"  Top 5 (Bonferroni-adjusted):")
        for t in top:
            print(f"    {t['manufacturer']:<20s} {t['month']} "
                  f"{t['n_lots_included']:>3} lots (of {t['n_lots_total']}), "
                  f"chi2={t['chi2']:.1f}, df={t['df']}, "
                  f"p={t['p_value']:.2e}, Bonf={t['p_bonferroni']:.4f}")

    # Case-mix caveat
    print(f"\n  CAVEAT: Lot heterogeneity in hosp% may reflect who received")
    print(f"  which lot (age, geography, LTC status), not lot quality.")
    print(f"  Early-2021 lots went disproportionately to older people and")
    print(f"  long-term care residents. A case-mix-adjusted test (logistic")
    print(f"  model with age/sex/state) would be needed to distinguish.")

    # === Step 5: Spearman correlation ===
    print("\n=== Step 5: Spearman correlation ===", flush=True)

    vaers_lookup = {}
    for r in vaers_monthly:
        key = (str(r[0]).strip(), str(r[1])[:10])
        # store integer hosp count directly
        vaers_lookup[key] = {
            "hosp_rate": float(r[5]),
            "n_reports": r[2],
            "hospitalizations": r[4],  # integer count
        }

    vsafe_lookup = {}
    for r in vsafe_monthly:
        key = (str(r[0]).strip(), str(r[1])[:10])
        vsafe_lookup[key] = {"pct_hosp": float(r[5]), "pct_er_plus": float(r[6]),
                              "n_people": r[2]}

    pfizer_backslash = "PFIZER" + chr(92) + "BIONTECH"
    mfr_map = {
        pfizer_backslash: "Pfizer-BioNTech",
        "MODERNA": "Moderna",
    }

    correlations = {}
    for vaers_mfr, vsafe_mfr in mfr_map.items():
        vaers_months = {k[1] for k in vaers_lookup if k[0] == vaers_mfr}
        vsafe_months = {k[1] for k in vsafe_lookup if k[0] == vsafe_mfr}
        common = sorted(vaers_months & vsafe_months)

        if len(common) < 4:
            print(f"  {vsafe_mfr}: only {len(common)} common months, skipping")
            continue

        vaers_hosp = [vaers_lookup[(vaers_mfr, m)]["hosp_rate"] for m in common]
        vsafe_hosp = [vsafe_lookup[(vsafe_mfr, m)]["pct_hosp"] for m in common]

        rho_levels = spearman_rank(vaers_hosp, vsafe_hosp)

        dv = first_differences(vaers_hosp)
        ds = first_differences(vsafe_hosp)
        rho_fd = spearman_rank(dv, ds) if len(dv) >= 4 else None

        p_levels = spearman_p(rho_levels, len(common))
        p_fd = spearman_p(rho_fd, len(dv))

        correlations[vsafe_mfr] = {
            "n_common_months": len(common),
            "n_first_diff": len(dv),
            "spearman_levels": round(rho_levels, 4) if rho_levels is not None else None,
            "spearman_levels_p": round(p_levels, 4) if p_levels is not None else None,
            "spearman_first_diff": round(rho_fd, 4) if rho_fd is not None else None,
            "spearman_first_diff_p": round(p_fd, 4) if p_fd is not None else None,
            "note": "VAERS case-mix hosp% (descriptive); not CDC-normalized",
        }

        print(f"  {vsafe_mfr} ({len(common)} months, {len(dv)} first-diff obs):")
        rl = f"{rho_levels:.4f}" if rho_levels is not None else "N/A"
        rf = f"{rho_fd:.4f}" if rho_fd is not None else "N/A"
        pl = f"p={p_levels:.4f}" if p_levels is not None else ""
        pf = f"p={p_fd:.4f}" if p_fd is not None else ""
        print(f"    Levels:            rho = {rl}  {pl}")
        print(f"    First differences: rho = {rf}  {pf}")

    # All-manufacturer CDC-normalized rate (descriptive only)
    if cdc_dose1_by_month:
        print("\n  All-manufacturer CDC dose-1 normalized rate (descriptive):")
        all_vaers_months = defaultdict(lambda: {"n": 0, "hosp": 0})
        for (mfr, m), data in vaers_lookup.items():
            all_vaers_months[m]["n"] += data["n_reports"]
            all_vaers_months[m]["hosp"] += data["hospitalizations"]

        cdc_rate_series = []
        for month in sorted(all_vaers_months.keys()):
            dose1 = cdc_dose1_by_month.get(month, 0)
            hosp = all_vaers_months[month]["hosp"]
            if dose1 > 0 and hosp > 0:
                rate = hosp * 100000 / dose1
                cdc_rate_series.append({
                    "month": month, "vaers_hosp": hosp,
                    "cdc_dose1": dose1, "hosp_per_100k_dose1": round(rate, 4)
                })
                print(f"    {month}: {hosp} hosp / {dose1:,} dose-1 = "
                      f"{rate:.2f} per 100K")

        correlations["all_manufacturer_cdc_rate"] = {
            "description": "VAERS dose-1 hosp per 100K CDC dose-1 recipients "
                           "(all manufacturers combined). Descriptive only — "
                           "per-manufacturer dose-1 not available from CDC API.",
            "data": cdc_rate_series,
        }

    # Bonferroni
    all_p = []
    for mfr, data in correlations.items():
        if mfr == "all_manufacturer_cdc_rate":
            continue
        for key in ["spearman_levels_p", "spearman_first_diff_p"]:
            p = data.get(key)
            if p is not None:
                all_p.append((mfr, key, p))

    n_tests = len(all_p)
    if n_tests > 0:
        print(f"\n=== Multiple testing correction ({n_tests} tests) ===")
        for mfr, key, p in all_p:
            adj = min(p * n_tests, 1.0)
            label = key.replace("spearman_", "").replace("_p", "")
            print(f"  {mfr} {label}: p={p:.4f}, Bonferroni p={adj:.4f}")
            correlations[mfr][key.replace("_p", "_p_bonferroni")] = round(adj, 4)

    # === Save ===
    print("\n=== Saving ===", flush=True)

    result = {
        "description": (
            "Manufacturer-month temporal comparison. Both sides measure dose-1 "
            "hospitalization within 0-7 days of vaccination. "
            "Per-manufacturer correlations use VAERS case-mix hosp% (descriptive). "
            "CDC dose-1 normalized rate is all-manufacturer only (descriptive)."
        ),
        "vaers_monthly": [
            {"manufacturer": r[0], "month": str(r[1])[:10], "n_reports": r[2],
             "deaths": r[3], "hospitalizations": r[4], "hosp_rate_pct": float(r[5])}
            for r in vaers_monthly
        ],
        "vsafe_denominator": [
            {"manufacturer": str(r[0]), "month": str(r[1])[:10], "n_vaccinated": r[2]}
            for r in vsafe_denom
        ],
        "vsafe_monthly": [
            {"manufacturer": str(r[0]), "month": str(r[1])[:10], "n_people": r[2],
             "n_hosp": r[3], "n_er_plus": r[4],
             "pct_hosp": float(r[5]), "pct_er_plus": float(r[6])}
            for r in vsafe_monthly
        ],
        "correlations": correlations,
        "lot_heterogeneity_tests": lot_tests,
        "lot_heterogeneity_summary": {
            "description": "Chi-square test for lot-level heterogeneity "
                           "(scipy.stats.chi2.sf). Bonferroni-adjusted across all "
                           "manufacturer-months tested. CAVEAT: uncontrolled for "
                           "age, sex, geography, LTC status.",
            "total_tested": total_tested,
            "nominal_significant_0.05": sig_nominal,
            "bonferroni_significant_0.05": sig_bonferroni,
            "expected_by_chance": round(expected_by_chance, 1),
        },
        "limitations": [
            "Per-manufacturer correlations use VAERS case-mix hosp% (proportion of "
            "VAERS reports that are hospitalizations). This is NOT a population rate.",
            "CDC dose-1 denominator is all-manufacturer total only. Per-manufacturer "
            "dose-1 counts are not available from the CDC Vaccinations API (unsk-b7fc).",
            "CDC revised dose-1 counts in Dec 2021 after state audits found booster/"
            "dose-2 miscounted as first doses (Axios, Dec 18, 2021: "
            "https://www.axios.com/2021/12/18/cdc-revises-data-overcounting-number-vaccinations).",
            "VAERS vaccination month uses VAX_DATE when valid (>=2020-12-01), "
            "falling back to ONSET_DATE - NUMDAYS only when VAX_DATE is missing.",
            "First-difference correlation removes shared time trends but has "
            "limited power with ~20 observations per manufacturer.",
            "Lot heterogeneity test uses only VAERS-internal proportions. Report "
            "counts per lot track reporting, not doses shipped.",
            "Manufacturer-month temporal series includes all Dose-1 COVID-19 "
            "VAERS reports regardless of lot presence (months with <10 reports excluded); "
            "Step 1B lot-heterogeneity chi-square restricts to canonical non-empty lots.",
            "Lot heterogeneity is not adjusted for case mix (age, sex, geography). "
            "Early-2021 lots went disproportionately to older/LTC populations. "
            "A logistic model (hosp ~ lot + age + sex + state) is needed before "
            "interpreting any month as lot-quality variation.",
        ],
    }

    with open(os.path.join(OUTPUT_DIR, "lot_crossref_data.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)

    elapsed = time.time() - t0
    print(f"\n=== Done ({elapsed:.0f}s) ===")
    for fn in os.listdir(OUTPUT_DIR):
        path = os.path.join(OUTPUT_DIR, fn)
        if os.path.isfile(path):
            print(f"  {fn}: {os.path.getsize(path) / 1e6:.1f}MB")


if __name__ == "__main__":
    main()
