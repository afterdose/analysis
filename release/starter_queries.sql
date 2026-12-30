-- Afterdose Clean Pharmacovigilance Warehouse — DuckDB Starter Queries
-- Run from: ~/.local/state/vsafe/release_staging/vsafe-vaers-mzcr/
-- Example:  duckdb < starter_queries.sql

-- 1. Model-adjudicated person-level serious AESI mention counts (strict vs +uncertain vs PPV-calibrated)
SELECT
    term,
    confirmed_people_strict,
    confirmed_plus_uncertain_people,
    confirmed_people_excl_other_cause,
    ppv_calibrated_people,
    auto_confirm_ppv
FROM read_parquet('tables/vsafe_aesi_person_summary.parquet')
ORDER BY confirmed_people_strict DESC;

-- 2. Top 20 US COVID-19 lots by unified-policy VAERS serious reports per 100,000 CDC FOIA doses shipped (>=50k doses)
SELECT
    VAX_LOT,
    VAX_MANU,
    CAST(doses_shipped AS BIGINT) AS doses_shipped,
    total_reports,
    serious_count,
    death_count,
    ROUND(mean_age, 1) AS mean_age,
    median_month,
    ROUND(serious_per_100k, 2) AS serious_per_100k,
    ROUND(deaths_per_100k, 2) AS deaths_per_100k
FROM read_parquet('tables/bridge_c_us_lots_with_denominators.parquet')
WHERE doses_shipped >= 50000 AND total_reports >= 50
ORDER BY serious_per_100k DESC
LIMIT 20;

-- 3. De-identified Bridge A 3-12m follow-up rates by age-match tier and VAERS lot seriousness quartile
SELECT
    age_tier,
    quartile,
    n_people,
    ROUND(100.0 * mean_lot_serious_rate, 2) AS mean_lot_serious_pct,
    pct_3_12m_health_impact,
    pct_3_12m_medical_care
FROM read_parquet('tables/bridge_a_followup_quartile_summary.parquet')
WHERE age_tier IN ('ALL_TIERS', 'exact_0yr')
ORDER BY age_tier, quartile;

-- 4. Audit CDC MedDRA deactivated codes (ACTIVE='NO') in 2024-11
SELECT
    PT_NAME,
    COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE UPPER(ACTIVE) = 'YES') AS active_people,
    COUNT(DISTINCT REGISTRANT_CODE) FILTER (WHERE UPPER(ACTIVE) = 'NO') AS inactive_people
FROM read_parquet('tables/vsafe_meddra_202411.parquet')
WHERE PT_NAME IN ('Myocarditis','Pericarditis','Pulmonary embolism','Deep vein thrombosis',
                  'Thrombosis','Cerebrovascular accident','Seizure','Death','Bell''s palsy')
GROUP BY 1
ORDER BY inactive_people DESC;
