"""Reproduce Report 05 from the published dataset. Only aggregate counts leave memory."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import tempfile

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.paths import STAGING_DIR


TARGETS = {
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

# These finite lists describe co-coding. They never expand the target case definitions.
ADJACENT = {
    "myocarditis": ["Carditis", "Myopericarditis"],
    "pericarditis": ["Pericardial effusion", "Myopericarditis"],
    "guillain_barre": ["Polyneuropathy", "Peripheral neuropathy", "Neuropathy peripheral"],
    "deep_vein_thrombosis": ["Thrombosis", "Venous thrombosis"],
    "pulmonary_embolism": ["Thrombosis", "Embolism"],
    "seizure": ["Febrile convulsion", "Convulsion"],
    "stroke": ["Cerebrovascular disorder", "Hemiparesis"],
    "anaphylaxis": ["Hypersensitivity", "Drug hypersensitivity"],
    "facial_paralysis": ["Facial asymmetry", "Facial nerve disorder"],
    "syncope": ["Presyncope"],
    "heart_attack": ["Acute coronary syndrome", "Cardiac arrest"],
    "miscarriage": ["Abortion threatened", "Foetal death"],
    "death": ["Cardiac arrest", "Cardiorespiratory arrest"],
}
HISTORY = ["Pre-existing disease", "Condition aggravated"]
SYMPTOMS = ["Chest pain", "Dyspnoea", "Headache", "Dizziness", "Fatigue", "Pain",
            "Paraesthesia", "Hypoaesthesia", "Nausea", "Muscular weakness"]
PRIORITY = ("adjacent", "history", "symptom", "other", "inactive_only", "none")
WINDOWS = {"primary": {3: (80, 120), 6: (160, 210), 12: (330, 400)},
           "wider": {3: (75, 135), 6: (150, 225), 12: (300, 420)}}
VISITS = ("hospital", "emergency", "outpatient", "telehealth")
HORIZONS = ("week1", "weeks2_6", "3m", "6m", "12m", "other")
OUTPUT = "report05_complements_summary.json"


def bind(con, root, *names):
    for name in names:
        path = root / ("vsafe_" + name + ".parquet")
        con.read_parquet(str(path)).create_view(name, replace=True)


def coding_summary(term, people, active, inactive):
    markers, priority, pts = Counter(), Counter(), Counter()
    for person in people:
        codes = active.get(person, set())
        pts.update(codes)
        matched = [name for name, labels in zip(PRIORITY, (ADJACENT[term], HISTORY, SYMPTOMS))
                   if not codes.isdisjoint(labels)]
        markers.update(matched)
        if codes:
            priority[matched[0] if matched else "other"] += 1
        else:
            priority["inactive_only" if person in inactive else "none"] += 1
    return {
        "active": len(people) - priority["none"] - priority["inactive_only"],
        "markers": {k: markers[k] for k in PRIORITY[:3]},
        "priority": {k: priority[k] for k in PRIORITY},
        "top": [[k, pts[k]] for k in sorted(pts, key=lambda k: (-pts[k], k))[:5]],
    }


def crosswalk(con, root):
    bind(con, root, "aesi_registrants_by_term", "aesi_adjudication_decisions", "meddra_202411")
    con.read_parquet(str(root / "vsafe_free_text_scored_redacted/*.parquet")).create_view("narratives", replace=True)
    # Report 02 Table 2 uses strict_confirmed after text-level vte_dedup_demoted.
    # Separate narratives leave 29 people in both DVT (1,636) and PE (3,267).
    # Only vte_hierarchy_dedup_people applies cross-text deduplication (DVT 1,607).
    con.execute("""
        CREATE OR REPLACE TEMP TABLE strict_people AS
        SELECT DISTINCT term, registrant_code FROM aesi_registrants_by_term
        WHERE strict_confirmed::BOOLEAN AND term IN (SELECT unnest(?))
    """, [list(TARGETS)])
    con.execute("""
        CREATE OR REPLACE TEMP TABLE anchors AS
        SELECT DISTINCT s.term, s.registrant_code, f.survey_static_id, CAST(f.started_on AS DATE) AS dt
        FROM narratives f JOIN aesi_adjudication_decisions d
          ON sha256(lower(trim(f.text))) = d.text_sha256
        JOIN strict_people s ON s.term = d.effective_term AND s.registrant_code = f.registrant_code
        WHERE d.final_verdict IN ('confirmed', 'reclassify_promoted')
    """)
    if con.execute("""SELECT count(*) FROM strict_people ANTI JOIN anchors
                      USING (term, registrant_code)""").fetchall()[0][0]:
        raise ValueError("A strict term lacks a matching survey")
    strict = defaultdict(set)
    for term, person in con.execute("SELECT * FROM strict_people").fetchall():
        strict[term].add(person)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE codes AS
        SELECT s.term, s.registrant_code, m.pt_name, upper(trim(m.active, E' \\t\\r\\n')) AS status,
               a.dt IS NOT NULL AS on_form
        FROM strict_people s JOIN meddra_202411 m USING (registrant_code)
        LEFT JOIN anchors a ON s.term=a.term AND s.registrant_code=a.registrant_code
          AND m.survey_static_id=a.survey_static_id
          AND strptime(m.started_on, '%m/%d/%Y')::DATE=a.dt
    """)
    out = {}
    for term, targets in TARGETS.items():
        active = {scope: defaultdict(set) for scope in ("any", "same")}
        inactive = {scope: set() for scope in active}
        exact, deactivated = set(), set()
        for person, pt, status, same in con.execute(
                "SELECT DISTINCT registrant_code, pt_name, status, on_form FROM codes WHERE term=?", [term]
        ).fetchall():
            if pt in targets:
                (exact if status == "YES" else deactivated).add(person)
            for scope in (("any", "same") if same else ("any",)):
                if status == "YES":
                    active[scope][person].add(pt)
                elif status == "NO":
                    inactive[scope].add(person)
                else:
                    raise ValueError("Unknown MedDRA active flag")
        gap = strict[term] - exact
        out[term] = dict(strict=len(strict[term]), gap=len(gap), inactive_target=len(gap & deactivated))
        for scope in active:
            out[term][scope] = coding_summary(term, gap, active[scope], inactive[scope])
    return out


def strata(con, root, cohort, dose):
    """Attach one product and one age band per person without multiplying observations."""
    bind(con, root, "registrants", "vaccinations", "call_center_reports", "call_center_gdit")
    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW classified AS
        WITH product AS (
            SELECT registrant_code, CASE WHEN count(DISTINCT manufacturer)=1 THEN min(manufacturer) END AS m
            FROM vaccinations SEMI JOIN {cohort} USING (registrant_code)
            WHERE dose_number={dose} GROUP BY 1
        ), ages AS (
            SELECT registrant_code, try_cast(age_at_vx AS INT) AS age FROM call_center_reports
            UNION ALL
            SELECT RegistrantCode, try_cast(age_at_vx AS INT) FROM call_center_gdit
        ), bands AS (
            SELECT registrant_code, CASE WHEN age<18 THEN '<18' WHEN age<45 THEN '18-44'
                WHEN age<65 THEN '45-64' ELSE '65+' END AS band
            FROM ages WHERE age BETWEEN 0 AND 115
        ), known AS (
            SELECT registrant_code, min(band) AS age FROM bands GROUP BY 1 HAVING min(band)=max(band)
        )
        SELECT c.*, coalesce(age, 'Unknown/mixed') AS age,
            CASE WHEN sex IN ('Female','Male') THEN sex ELSE 'Other/unknown' END AS sex,
            CASE m WHEN 'Pfizer-BioNTech' THEN 'Pfizer' WHEN 'Moderna' THEN 'Moderna'
                WHEN 'Janssen/Johnson & Johnson' THEN 'Janssen' ELSE 'Other/unknown' END AS manufacturer
        FROM {cohort} c LEFT JOIN registrants USING (registrant_code)
        LEFT JOIN product USING (registrant_code) LEFT JOIN known USING (registrant_code)
    """)


def groups(rows, keys):
    result = {k: {} for k in keys}
    for *dims, counts in rows:
        pairs = [(key, value) for key, value in zip(keys, dims) if value is not None]
        if not pairs:
            result["overall"] = counts
        else:
            (key, value), = pairs
            result[key][value] = counts
    return result


def repeat_counts(con, root):
    strata(con, root, "repeaters", 2)
    result = {}
    for name, predicate, suffix in (("pair", "true", ""), ("triple", "third", "12")):
        rows = con.execute(f"""
            SELECT manufacturer, sex, age, {{
                'n': count(*), 'unable': count(*) FILTER (WHERE unable{suffix}),
                'care': count(*) FILTER (WHERE care{suffix}), 'visit': count(*) FILTER (WHERE visit{suffix})
            }}
            FROM classified WHERE {predicate}
            GROUP BY GROUPING SETS ((), (manufacturer), (sex), (age))
        """).fetchall()
        result[name] = groups(rows, ("manufacturer", "sex", "age"))
    return result


def longitudinal(con, root):
    bind(con, root, "health_checkins")
    cols = {name.lower() for name in con.table("health_checkins").columns}
    con.execute("""
        CREATE OR REPLACE TEMP TABLE forms AS
        SELECT registrant_code, split_part(survey_static_id, '-', 2)::INT AS wave,
               try_cast(days_since AS INT) AS elapsed, strptime(started_on, '%m/%d/%Y')::DATE AS dt,
               coalesce(nullif(trim(vaccine_caused_health_issues, E' \\t\\r\\n'),''), 'Blank') AS answer,
               health_now, coalesce(health_impact ILIKE '%unable%', false) AS unable,
               coalesce(health_impact ILIKE '%get care%', false) AS care,
               nullif(trim(healthcare_visits, E' \\t\\r\\n'),'') IS NOT NULL AS visit
        FROM health_checkins WHERE survey_static_id IN
            ('vsafe-3-month-dose2', 'vsafe-6-month-dose2', 'vsafe-12-month-dose2')
    """)
    if con.execute("SELECT count(*) FROM forms WHERE answer NOT IN ('Yes','No','Blank')").fetchall()[0][0]:
        raise ValueError("Unrecognized attribution response")
    fields = {"health_now_comparison": "present" if "health_now_comparison" in cols else "absent"}
    for m, n, blank, observed, observed_blank in con.execute("""
        SELECT wave, count(*), count(*) FILTER (answer='Blank'), count(health_now),
               count(health_now) FILTER (answer='Blank') FROM forms GROUP BY wave
    """).fetchall():
        fields[str(m)] = dict(rows=n, blank=blank, health_now=observed, health_now_if_blank=observed_blank)
    out = {"fields": fields}
    for label, windows in WINDOWS.items():
        clause = " OR ".join(f"(wave={m} AND elapsed BETWEEN {lo} AND {hi})"
                             for m, (lo, hi) in windows.items())
        projections = ", ".join(
            f"{op} FILTER (wave={m}) AS {field}{m}" for m in windows for field, op in
            [("n", "count(*)"), ("dt", "max(dt)"), ("day", "max(elapsed)"), ("s", "max(answer)"), ("u", "bool_or(unable)"),
             ("c", "bool_or(care)"), ("v", "bool_or(visit)")])
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE wide AS
            SELECT registrant_code, {projections} FROM forms WHERE {clause} GROUP BY 1
        """)
        duplicates = {str(m): con.execute(f"SELECT count(*) FROM wide WHERE n{m}>1").fetchall()[0][0]
                      for m in windows}
        con.execute("""
            CREATE OR REPLACE TEMP VIEW paths AS
            WITH six AS (
                SELECT *, n6=1 AND dt6>dt3 AS valid6 FROM wide WHERE n3=1 AND dt3 IS NOT NULL
            )
            SELECT *, CASE WHEN valid6 THEN s6 ELSE 'Missing' END AS b,
                   CASE WHEN n12=1 AND dt12>IF(valid6,dt6,dt3) THEN s12 ELSE 'Missing' END AS c
            FROM six
        """)
        paths = dict(con.execute("""
            SELECT concat_ws('/',s3,b,c), count(*) FROM paths GROUP BY 1
        """).fetchall())
        out[label] = dict(paths=paths, duplicate_people=duplicates)
        if label == "primary":
            # A complete observation opportunity does not imply actual follow-up.
            out[label]["full_opportunity_paths"] = dict(con.execute("""
                SELECT concat_ws('/',s3,b,c), count(*) FROM paths
                WHERE dt3 - day3 + 400 <= DATE '2022-08-01' GROUP BY 1
            """).fetchall())
            con.execute("""
                CREATE OR REPLACE TEMP TABLE repeaters AS
                SELECT registrant_code, c='Yes' AS third,
                    u3 AND u6 AS unable, c3 AND c6 AS care, v3 AND v6 AS visit,
                    u3 AND u6 AND u12 AS unable12, c3 AND c6 AND c12 AS care12,
                    v3 AND v6 AND v12 AS visit12
                FROM paths WHERE s3='Yes' AND b='Yes'
            """)
            out[label]["repeat"] = repeat_counts(con, root)
        con.execute("DROP VIEW paths")
        con.execute("DROP TABLE wide")
    con.execute("DROP TABLE forms")
    return out


def care_counts(con, root, source, registered):
    # Keep only positive rows for the detailed breakdown. The respondent base
    # includes every linked check-in, even if all impact fields are null.
    con.execute(f"CREATE OR REPLACE TEMP VIEW surveys AS {source}")
    respondents = con.execute("""
        SELECT count(*) FROM registrants SEMI JOIN
            (SELECT DISTINCT registrant_code FROM surveys) USING (registrant_code)
    """).fetchall()[0][0]
    con.execute("""
        CREATE OR REPLACE TEMP TABLE events AS
        SELECT registrant_code, strptime(started_on, '%m/%d/%Y')::DATE AS dt,
            try_cast(days_since AS INT) AS elapsed,
            coalesce(health_impact ILIKE '%get care%', false) AS checked,
            healthcare_visits ILIKE '%hospitalization%' AS hospital,
            healthcare_visits ILIKE '%emergency%' AS emergency,
            healthcare_visits ILIKE '%outpatient%' AS outpatient,
            healthcare_visits ILIKE '%telehealth%' AS telehealth,
            nullif(trim(healthcare_visits, E' \\t\\r\\n'),'') IS NOT NULL AS specified,
            CASE
                WHEN regexp_matches(survey_static_id, '^vsafe-(0-day|1-6-daily|7-day)-') THEN 'week1'
                WHEN regexp_matches(survey_static_id, '^vsafe-(14|21|28|35|42)-day-') THEN 'weeks2_6'
                WHEN survey_static_id LIKE 'vsafe-3-month-%' THEN '3m'
                WHEN survey_static_id LIKE 'vsafe-6-month-%' THEN '6m'
                WHEN survey_static_id LIKE 'vsafe-12-month-%' THEN '12m'
                ELSE 'other' END AS horizon
        FROM surveys SEMI JOIN registrants USING (registrant_code)
        WHERE health_impact ILIKE '%get care%' OR healthcare_visits IS NOT NULL
    """)
    if con.execute("""SELECT count(*) FROM events WHERE specified
                      AND NOT (hospital OR emergency OR outpatient OR telehealth)""").fetchall()[0][0]:
        raise ValueError("Unrecognized visit category")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE reporters AS
        SELECT registrant_code, count(*) AS n, min(dt) AS first_day,
            max(CASE WHEN hospital THEN 4 WHEN emergency THEN 3 WHEN outpatient THEN 2
                     WHEN telehealth THEN 1 ELSE 0 END) AS level
        FROM events WHERE checked GROUP BY registrant_code
    """)
    care, repeat, rows, jan, jun = con.execute("""
        SELECT count(*), count(*) FILTER (n>1), coalesce(sum(n),0),
               count(*) FILTER (first_day<DATE '2022-01-01'),
               count(*) FILTER (first_day<DATE '2022-07-01') FROM reporters
    """).fetchall()[0]
    tiers = dict.fromkeys((*VISITS, "unspecified"), 0)
    for level, n in con.execute("SELECT level, count(*) FROM reporters GROUP BY level").fetchall():
        tiers[("unspecified", "telehealth", "outpatient", "emergency", "hospital")[level]] = n
    inclusive = {}
    for kind in VISITS:
        people, entries = con.execute(f"""
            SELECT count(DISTINCT registrant_code), count(*) FROM events WHERE checked AND {kind}
        """).fetchall()[0]
        inclusive[kind] = dict(people=people, rows=entries)
    horizons = {k: dict(people=0, care_rows=0) for k in HORIZONS}
    for horizon, people, count in con.execute("""
        SELECT horizon, count(DISTINCT registrant_code), count(*) FROM events WHERE checked GROUP BY 1
    """).fetchall():
        horizons[horizon] = dict(people=people, care_rows=count)
    without, early = con.execute("""
        SELECT count(*) FILTER (specified AND NOT checked),
               count(*) FILTER (checked AND elapsed BETWEEN 0 AND 7) FROM events
    """).fetchall()[0]
    strata(con, root, "reporters", 1)
    breakdown = groups(con.execute("""
        SELECT manufacturer, age, {'care': count(*), 'repeat': count(*) FILTER (n>1)}
        FROM classified GROUP BY GROUPING SETS ((manufacturer), (age))
    """).fetchall(), ("manufacturer", "age"))
    return dict(registered=registered, respondents=respondents, care=care, repeat=repeat,
                specified=care-tiers["unspecified"], tiers=tiers, inclusive=inclusive,
                horizons=horizons, care_rows=rows, elapsed_days_0_7_rows=early,
                visit_without_care_rows=without, through_2021=jan, through_june_2022=jun, **breakdown)


def waterfall(con, root):
    bind(con, root, "registrants", "health_checkins", "health_checkins_u3")
    registered = con.execute("SELECT count(DISTINCT registrant_code) FROM registrants").fetchall()[0][0]
    columns = "registrant_code, survey_static_id, started_on, days_since, health_impact, healthcare_visits"
    main = f"SELECT {columns} FROM health_checkins"
    combined = main + f" UNION ALL SELECT {columns} FROM health_checkins_u3"
    return {"main": care_counts(con, root, main, registered),
            "with_u3": care_counts(con, root, combined, registered)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-dir", "--data-dir", type=Path, default=Path(STAGING_DIR),
                        help="Dataset root containing tables/ or the tables directory itself")
    parser.add_argument("--output-dir", required=True, type=Path, help="Separate aggregate output directory")
    args = parser.parse_args()
    base = args.staging_dir.expanduser().resolve(strict=True)
    root = base / "tables" if (base / "tables").is_dir() else base
    output = args.output_dir.expanduser().resolve()
    if output.is_relative_to(root.parent if root.name == "tables" else root):
        parser.error("Choose an output directory outside the dataset")
    summary = {}
    for fn in (crosswalk, longitudinal, waterfall):
        print(f"Computing {fn.__name__}...", flush=True)
        with duckdb.connect(config={"threads": 3, "memory_limit": "6GB",
                                    "preserve_insertion_order": False}) as con:
            summary[fn.__name__] = fn(con, root)
    output.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as f:
        f.write(payload)
    Path(f.name).replace(output / OUTPUT)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
