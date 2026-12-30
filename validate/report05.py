"""Independent aggregate recounts for Section 5. Only the marker vocabulary is shared."""
from pathlib import Path
import re


def connect(tdir):
    import duckdb

    con = duckdb.connect(config={"threads": 3, "memory_limit": "6GB", "preserve_insertion_order": False})
    for name in ("meddra_202411", "aesi_registrants_by_term", "aesi_adjudication_decisions",
                 "health_checkins", "health_checkins_u3", "registrants", "vaccinations",
                 "call_center_reports", "call_center_gdit"):
        con.read_parquet(str(Path(tdir) / f"vsafe_{name}.parquet")).create_view(name)
    return con


def check_coding(con, tdir, targets):
    """Apply Report 02 exclusions first, then test survey-key membership with EXISTS."""
    from pipeline.analyze_report05_complements import ADJACENT, HISTORY, SYMPTOMS

    if con.execute("""
        SELECT count(*) FROM meddra_202411 WHERE active IS NULL OR upper(trim(active, E' \\t\\r\\n')) NOT IN ('YES','NO')
    """).fetchall()[0][0]:
        raise ValueError("Unexpected MedDRA ACTIVE flag")
    con.execute("CREATE TEMP TABLE preferred(term VARCHAR, pt VARCHAR)")
    con.executemany("INSERT INTO preferred VALUES (?,?)",
                    [(term, pt) for term, pts in targets.items() for pt in pts])
    con.execute("""
        CREATE TEMP TABLE population AS
        SELECT DISTINCT term, registrant_code FROM aesi_registrants_by_term
        WHERE strict_confirmed AND term IN (SELECT term FROM preferred)
    """)
    con.execute("""
        CREATE TEMP TABLE gaps AS
        SELECT * FROM population EXCEPT
        SELECT term, registrant_code FROM meddra_202411 m JOIN preferred p ON m.pt_name=p.pt
        WHERE upper(trim(m.active, E' \\t\\r\\n'))='YES'
    """)
    con.read_parquet(str(Path(tdir) / "vsafe_free_text_scored_redacted/*.parquet")).create_view("ft")
    con.execute("""
        CREATE TEMP TABLE matches AS
        SELECT DISTINCT g.term, g.registrant_code, f.survey_static_id,
               cast(f.started_on AS DATE) AS survey_date
        FROM gaps g JOIN ft f USING (registrant_code)
        JOIN aesi_adjudication_decisions d ON d.effective_term=g.term
            AND d.text_sha256=sha256(lower(trim(f.text)))
        WHERE d.final_verdict='confirmed' OR d.final_verdict='reclassify_promoted'
    """)
    con.execute("""
        CREATE TEMP TABLE alternatives AS
        SELECT DISTINCT g.term, g.registrant_code, m.pt_name, upper(trim(m.active, E' \\t\\r\\n')) AS status,
            EXISTS (SELECT 1 FROM matches x WHERE x.term=g.term AND x.registrant_code=g.registrant_code
                    AND x.survey_static_id=m.survey_static_id AND x.survey_date=strptime(m.started_on, '%m/%d/%Y')::DATE) AS same_form
        FROM gaps g JOIN meddra_202411 m USING (registrant_code)
    """)
    strict = dict(con.execute("SELECT term, count(*) FROM population GROUP BY term").fetchall())
    results = {}
    for term in targets:
        n, inactive = con.execute("""
            SELECT count(DISTINCT g.registrant_code),
                   count(DISTINCT a.registrant_code) FILTER (WHERE a.status='NO' AND p.pt IS NOT NULL)
            FROM gaps g LEFT JOIN alternatives a USING(term, registrant_code)
            LEFT JOIN preferred p ON p.term=g.term AND p.pt=a.pt_name WHERE g.term=?
        """, [term]).fetchone()
        result = results[term] = dict(strict=strict.get(term, 0), gap=n, inactive_target=inactive)
        for scope in ("same", "any"):
            con.execute("""
                CREATE OR REPLACE TEMP TABLE pool AS
                SELECT * FROM alternatives WHERE term=? AND (same_form OR ?)
            """, [term, scope == "any"])
            tally = con.execute("""
                WITH flags AS (
                    SELECT registrant_code, coalesce(bool_or(status='YES'), false) act, coalesce(bool_or(status='NO'), false) off_flag,
                           coalesce(bool_or(status='YES' AND list_contains(?, pt_name)), false) adj,
                           coalesce(bool_or(status='YES' AND list_contains(?, pt_name)), false) hist,
                           coalesce(bool_or(status='YES' AND list_contains(?, pt_name)), false) sym
                    FROM pool GROUP BY registrant_code
                )
                SELECT count(*) FILTER (act), count(*) FILTER (adj), count(*) FILTER (hist),
                       count(*) FILTER (sym), count(*) FILTER (hist AND NOT adj),
                       count(*) FILTER (sym AND NOT (adj OR hist)),
                       count(*) FILTER (act AND NOT (adj OR hist OR sym)),
                       count(*) FILTER (off_flag AND NOT act), count(*) FROM flags
            """, [ADJACENT[term], HISTORY, SYMPTOMS]).fetchone()
            top = con.execute("""
                SELECT pt_name, count(DISTINCT registrant_code) n FROM pool WHERE status='YES' AND pt_name IS NOT NULL
                GROUP BY pt_name ORDER BY n DESC, pt_name LIMIT 5
            """).fetchall()
            result[scope] = dict(
                active=tally[0], markers=dict(adjacent=tally[1], history=tally[2], symptom=tally[3]),
                priority=dict(adjacent=tally[1], history=tally[4], symptom=tally[5],
                              other=tally[6], inactive_only=tally[7], none=n-tally[8]),
                top=[list(row) for row in top])
    return results


def attach(con, table, dose):
    """Classify by extrema of the observed ages and product labels."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE grouped AS
        WITH vx AS (
            SELECT registrant_code, min(manufacturer) lo, max(manufacturer) hi
            FROM vaccinations WHERE dose_number={dose} AND registrant_code IN (SELECT id FROM {table})
            GROUP BY 1
        ), age_rows AS (
            SELECT registrant_code id, try_cast(age_at_vx AS INT) yr FROM call_center_reports
            UNION SELECT RegistrantCode, try_cast(age_at_vx AS INT) FROM call_center_gdit
        ), age_range AS (
            SELECT id, min(yr) youngest, max(yr) oldest FROM age_rows WHERE yr BETWEEN 0 AND 115 GROUP BY id
        )
        SELECT t.*,
            CASE WHEN oldest<18 THEN '<18' WHEN youngest>=18 AND oldest<45 THEN '18-44'
                 WHEN youngest>=45 AND oldest<65 THEN '45-64' WHEN youngest>=65 THEN '65+'
                 ELSE 'Unknown/mixed' END AS age,
            CASE WHEN r.sex='Male' OR r.sex='Female' THEN r.sex ELSE 'Other/unknown' END AS sex,
            CASE WHEN lo=hi AND hi='Moderna' THEN 'Moderna'
                 WHEN lo=hi AND hi='Pfizer-BioNTech' THEN 'Pfizer'
                 WHEN lo=hi AND hi='Janssen/Johnson & Johnson' THEN 'Janssen'
                 ELSE 'Other/unknown' END AS manufacturer
        FROM {table} t LEFT JOIN registrants r ON t.id=r.registrant_code
        LEFT JOIN vx ON t.id=vx.registrant_code LEFT JOIN age_range ar ON t.id=ar.id
    """)


def check_visits(con, table):
    """Validate every choice, including multi-select responses with one unknown token."""
    allowed = {
        "telehealth, virtual health, or email health consultation",
        "outpatient clinic or urgent care clinic visit",
        "emergency room or emergency department visit",
        "hospitalization",
    }
    for (response,) in con.execute(f"SELECT DISTINCT visits FROM {table} WHERE visits IS NOT NULL").fetchall():
        if any(choice.strip() not in allowed for choice in response.split(":")):
            raise ValueError("Unexpected HEALTHCARE_VISITS category")


def check_transitions(con):
    """Join three separate one-record-per-wave cohorts, retaining nonreturners."""
    fields = {"health_now_comparison": "present" if "HEALTH_NOW_COMPARISON" in
              [c.upper() for c in con.table("health_checkins").columns] else "absent"}
    out = {"fields": fields}
    for month in (3, 6, 12):
        con.execute(f"""
            CREATE TEMP TABLE w{month} AS
            SELECT registrant_code id, try_cast(days_since AS INT) d, strptime(started_on,'%m/%d/%Y') dt,
                   nullif(trim(vaccine_caused_health_issues, E' \\t\\r\\n'),'') AS answer,
                   contains(lower(health_impact),'unable') u, contains(lower(health_impact),'get care') c,
                   lower(nullif(trim(healthcare_visits, E' \\t\\r\\n'),'')) AS visits, health_now
            FROM health_checkins WHERE survey_static_id='vsafe-{month}-month-dose2'
        """)
        check_visits(con, f"w{month}")
        n, obs, blank, both, invalid = con.execute(f"""
            SELECT count(*), count(health_now), count(*) FILTER (answer IS NULL),
                   count(health_now) FILTER (answer IS NULL), count(*) FILTER (answer NOT IN ('Yes','No'))
            FROM w{month}
        """).fetchone()
        if invalid:
            raise ValueError("Unexpected VACCINE_CAUSED_HEALTH_ISSUES response")
        fields[str(month)] = dict(rows=n, health_now=obs, blank=blank, health_now_if_blank=both)
    for name, limits in [("primary", [(80,120), (160,210), (330,400)]),
                         ("wider", [(75,135), (150,225), (300,420)])]:
        duplicates = {}
        for m, (low, high) in zip((3, 6, 12), limits):
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE selected{m} AS
                SELECT id, d, dt, u, c, coalesce(answer,'Blank') AS state, visits IS NOT NULL AS v,
                       count(*) OVER (PARTITION BY id) multiplicity
                FROM w{m} WHERE d>={low} AND d<={high}
            """)
            duplicates[str(m)] = con.execute(f"""
                SELECT count(DISTINCT id) FROM selected{m} WHERE multiplicity>1
            """).fetchone()[0]
        con.execute("""
            CREATE OR REPLACE TEMP TABLE timeline AS
            SELECT a.id, date_diff('day', a.dt, DATE '2022-08-01') + a.d AS available,
                   a.state m3, coalesce(b.state,'Missing') m6, coalesce(c.state,'Missing') m12,
                   a.u AND b.u unable, a.c AND b.c care, a.v AND b.v visit,
                   c.u u12, c.c c12, c.v v12
            FROM selected3 a LEFT JOIN selected6 b ON a.id=b.id AND b.multiplicity=1 AND b.dt>a.dt
            LEFT JOIN selected12 c ON a.id=c.id AND c.multiplicity=1 AND c.dt>coalesce(b.dt,a.dt)
            WHERE a.multiplicity=1 AND a.dt IS NOT NULL
        """)
        paths = {f"{a}/{b}/{c}": n for a, b, c, n in con.execute("""
            SELECT m3,m6,m12,count(*) FROM timeline GROUP BY ALL
        """).fetchall()}
        out[name] = dict(paths=paths, duplicate_people=duplicates)
        if name == "primary":
            out[name]["full_opportunity_paths"] = {f"{a}/{b}/{c}": n for a, b, c, n in con.execute("""
                SELECT m3, m6, m12, count(*) FROM timeline WHERE available >= 400 GROUP BY ALL
            """).fetchall()}
            con.execute("CREATE TEMP TABLE paired AS SELECT * FROM timeline WHERE m3='Yes' AND m6='Yes'")
            attach(con, "paired", 2)
            repeat = out[name]["repeat"] = {}
            for period in ("pair", "triple"):
                metrics = repeat[period] = {}
                for key in ("overall", "age", "sex", "manufacturer"):
                    dim = "'all'" if key == "overall" else key
                    triple = period == "triple"
                    counts = con.execute(f"""
                        SELECT {dim}, count(*), count(*) FILTER (unable AND (u12 OR ?)),
                               count(*) FILTER (care AND (c12 OR ?)), count(*) FILTER (visit AND (v12 OR ?))
                        FROM grouped WHERE m12='Yes' OR ? GROUP BY 1
                    """, [not triple]*4).fetchall()
                    levels = {label: dict(n=n, unable=u, care=c, visit=v) for label,n,u,c,v in counts}
                    metrics[key] = (levels.get("all", dict(n=0, unable=0, care=0, visit=0))
                                    if key == "overall" else levels)
    return out


def repeat_care_sensitivity(con):
    """Count excess identical main-file care rows and people with multiple distinct rows."""
    return con.execute("""
        WITH distinct_rows AS (
            SELECT *, count(*) AS copies
            FROM health_checkins WHERE health_impact ILIKE '%get care%'
            GROUP BY ALL
        ), per_person AS (
            SELECT registrant_code, sum(copies - 1) AS excess, count(*) AS responses
            FROM distinct_rows SEMI JOIN registrants USING (registrant_code)
            GROUP BY registrant_code
        )
        SELECT coalesce(sum(excess), 0), count(*) FILTER (responses > 1) FROM per_person
    """).fetchone()


def check_waterfall(con):
    """Count inclusive sets separately and subtract higher tiers to partition people."""
    registered = con.execute("SELECT count(*) FROM registrants").fetchone()[0]
    con.execute("""
        CREATE TEMP TABLE responders AS
        SELECT DISTINCT registrant_code FROM health_checkins
    """)
    results = {}
    for key in ("main", "with_u3"):
        union = "" if key == "main" else " UNION SELECT registrant_code FROM health_checkins_u3"
        respondents = con.execute(f"""
            SELECT count(*) FROM (SELECT * FROM responders {union}) r JOIN registrants USING (registrant_code)
        """).fetchone()[0]
        columns = "registrant_code, started_on, days_since, survey_static_id, health_impact, healthcare_visits"
        inputs = f"SELECT {columns} FROM health_checkins"
        if key == "with_u3":
            inputs += f" UNION ALL SELECT {columns} FROM health_checkins_u3"
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE encounters AS
            SELECT a.registrant_code id, strptime(a.started_on, '%m/%d/%Y') dt,
                   try_cast(days_since AS INT) elapsed,
                   coalesce(regexp_extract(survey_static_id, '^vsafe-([0-9]+-(day|month)|1-6-daily)-', 1), '') schedule,
                   contains(lower(health_impact), 'get care') checked,
                   lower(nullif(trim(healthcare_visits, E' \\t\\r\\n'),'')) visits
            FROM ({inputs}) a JOIN registrants USING (registrant_code)
            WHERE contains(lower(health_impact),'get care') OR healthcare_visits IS NOT NULL
        """)
        check_visits(con, "encounters")
        bad = con.execute("""
            SELECT count(*) FROM encounters WHERE checked IS NOT TRUE AND visits IS NOT NULL
        """).fetchone()[0]
        con.execute("""
            CREATE OR REPLACE TEMP TABLE check_people AS
            SELECT id, count(*) answers,
                   count(*) FILTER (contains(visits,'hospitalization')) hosp,
                   count(*) FILTER (contains(visits,'emergency')) er,
                   count(*) FILTER (contains(visits,'outpatient')) clinic,
                   count(*) FILTER (contains(visits,'telehealth')) tele,
                   count(visits) detailed
            FROM encounters WHERE checked GROUP BY id
        """)
        n, single, specified, hospital, er_plus, onsite = con.execute("""
            SELECT count(*), count(*) FILTER (answers=1), count(*) FILTER (detailed>0),
                   count(*) FILTER (hosp>0), count(*) FILTER (hosp+er>0),
                   count(*) FILTER (hosp+er+clinic>0) FROM check_people
        """).fetchone()
        result = results[key] = dict(
            registered=registered, respondents=respondents, care=n, repeat=n-single, specified=specified,
            visit_without_care_rows=bad, tiers=dict(hospital=hospital, emergency=er_plus-hospital,
            outpatient=onsite-er_plus, telehealth=specified-onsite, unspecified=n-specified))
        inclusive = result["inclusive"] = {}
        for kind, field in [("hospital", "hosp"), ("emergency", "er"), ("outpatient", "clinic"), ("telehealth", "tele")]:
            people, rows = con.execute(f"""
                SELECT count(*), coalesce(sum({field}),0) FROM check_people WHERE {field}>0
            """).fetchone()
            inclusive[kind] = dict(people=people, rows=rows)
        stats = con.execute("""
            SELECT count(*), count(*) FILTER (elapsed>=0 AND elapsed<8),
                   count(DISTINCT id) FILTER (year(dt)<2022),
                   count(DISTINCT id) FILTER (dt<=DATE '2022-06-30')
            FROM encounters WHERE checked
        """).fetchone()
        result.update(zip(("care_rows", "elapsed_days_0_7_rows", "through_2021", "through_june_2022"), stats))
        horizons = result["horizons"] = {}
        schedules = {
            "week1": ["0-day", "1-6-daily", "7-day"],
            "weeks2_6": ["14-day", "21-day", "28-day", "35-day", "42-day"],
            "3m": ["3-month"], "6m": ["6-month"], "12m": ["12-month"],
        }
        for horizon, tokens in schedules.items():
            people, rows = con.execute("""
                SELECT count(DISTINCT id), count(*) FROM encounters WHERE checked AND list_contains(?, schedule)
            """, [tokens]).fetchone()
            horizons[horizon] = dict(people=people, care_rows=rows)
        all_tokens = [token for tokens in schedules.values() for token in tokens]
        people, rows = con.execute("""
            SELECT count(DISTINCT id), count(*) FROM encounters WHERE checked AND NOT list_contains(?, schedule)
        """, [all_tokens]).fetchone()
        horizons["other"] = dict(people=people, care_rows=rows)
        attach(con, "check_people", 1)
        for dim in ("manufacturer", "age"):
            result[dim] = {level: dict(care=count, repeat=count-once) for level, count, once in con.execute(f"""
                SELECT {dim}, count(*), count(*) FILTER (answers=1) FROM grouped GROUP BY 1
            """).fetchall()}
    return results


def compare(v, label, actual, published):
    """Check all aggregate keys and leaves. Do not log unexpected file contents."""
    if isinstance(actual, dict):
        if not isinstance(published, dict) or actual.keys() != published.keys():
            v.check_eq(label + ".keys_match", False, True)
            return
        for key, value in actual.items():
            compare(v, f"{label}.{key}", value, published[key])
    else:
        v.check_eq(label, actual == published, True)


def recount(tdir, targets):
    with connect(tdir) as con:
        crosswalk = check_coding(con, tdir, targets)
    with connect(tdir) as con:
        longitudinal = check_transitions(con)
    with connect(tdir) as con:
        waterfall = check_waterfall(con)
    return dict(crosswalk=crosswalk, longitudinal=longitudinal, waterfall=waterfall)


def verify_tables(v, counts, path):
    """Match the displayed rows, including rounded percentages, to independent counts."""
    tables = {}
    duplicates = 0
    for paragraph in re.split(r"\n[ \t]*\n", path.read_text(encoding="utf-8")):
        lines = paragraph.strip().splitlines()
        if len(lines) < 2 or "|" not in lines[0]:
            continue
        rows = [[cell.strip() for cell in line.strip().removeprefix("|").removesuffix("|").split("|")]
                for line in lines]
        if len(rows[0]) != len(rows[1]) or not all(re.fullmatch(r":?-+:?", cell) for cell in rows[1]):
            continue
        header = tuple(rows[0])
        if header in tables:
            duplicates += 1
        else:
            tables[header] = rows[2:]
    v.check_eq("r5.duplicate_headers", duplicates, 0)

    def check(header, rows):
        # Consume each required header once. Any remaining table is unexpected.
        actual = tables.pop(header, None)
        expected = [[f"{cell:,}" if isinstance(cell, int) else cell for cell in row] for row in rows]
        v.check_eq(f"r5.table.{header[1]}", actual is not None and sorted(actual) == sorted(expected), True)

    def percent(n, base):
        return f"{n / base:.2%}" if base else "—"

    def rate(n, base):
        return f"{n:,} ({percent(n, base)})"

    gaps, partition = [], []
    for term, row in counts["crosswalk"].items():
        name = "Guillain–Barré" if term == "guillain_barre" else term.replace("_", " ").capitalize()
        same = row["same"]
        leaders = ", ".join(f"{pt} ({n:,})" for pt, n in same["top"][:2])
        gaps.append([name, row["strict"], row["gap"], same["active"], row["gap"]-same["active"],
                     row["any"]["active"], row["inactive_target"], leaders])
        categories = ("adjacent", "history", "symptom")
        partition.append([name, *[same["markers"][k] for k in categories],
                          *[same["priority"][k] for k in (*categories, "other", "inactive_only", "none")]])
    check(("AESI", "Strict", "Gap", "Same", "Zero on same", "Any", "Inactive target",
           "Leading alternatives (people)"), gaps)
    check(("AESI", "Any adjacent", "Any history", "Any symptom", "Adjacent first", "History next",
           "Symptom next", "Other active", "Inactive only", "None"), partition)

    follow = counts["longitudinal"]
    check(("Form", "Rows", "Attribution blank", "Health now populated",
           "Health now populated among blanks"),
          [[m+" months", f["rows"], f["blank"], f["health_now"], f["health_now_if_blank"]]
           for m, f in follow["fields"].items() if m.isdigit()])
    primary = follow["primary"]
    states = ("Yes", "No", "Blank", "Missing")

    def total(a=None, b=None, c=None, *, paths=primary["paths"]):
        def include(wanted, actual):
            return wanted is None or (actual != "Missing" if wanted == "*" else wanted == actual)
        return sum(n for key, n in paths.items()
                   if all(include(x, y) for x, y in zip((a, b, c), key.split("/"))))

    check(("3-month answer", "6m Yes", "6m No", "6m Blank", "6m Missing", "Baseline"),
          [[a, *[total(a, b) for b in states], total(a)] for a in states[:3]])
    check(("3-month answer", "Baseline", "At 6m", "Missing 6m", "At 12m", "Returned after missing 6m",
           "All three", "Lost after 6m"),
          [[a or "All", total(a), total(a, "*"), total(a, "Missing"), total(a, None, "*"),
            total(a, "Missing", "*"), total(a, "*", "*"), total(a, "*", "Missing")]
           for a in (*states[:3], None)])
    check(("3m → 6m", "12m Yes", "12m No", "12m Blank", "12m Missing"),
          [[f"{a} → {b}", *[total(a, b, c) for c in states]]
           for a in states[:3] for b in states[:3]])
    check(("Definition", "Baseline (people)", "3m + 6m", "All three", "3m Yes", "Yes twice",
           "Yes three times"),
          [[label, total(paths=data), total(None, "*", paths=data), total(None, "*", "*", paths=data),
            total("Yes", paths=data), total("Yes", "Yes", paths=data), total("Yes", "Yes", "Yes", paths=data)]
           for label, data in (("Primary", primary["paths"]), ("Wider", follow["wider"]["paths"]),
                               ("Full 400-day opportunity", primary["full_opportunity_paths"]))])
    repeat = primary["repeat"]
    check(("Yes at every wave", "People", "Unable every time", "Care every time",
           "Visit type every time"),
          [[label, d["n"], *[rate(d[k], d["n"]) for k in ("unable","care","visit")]]
           for label, d in (("3 + 6 months", repeat["pair"]["overall"]),
                            ("3 + 6 + 12 months", repeat["triple"]["overall"]))])
    check(("Group", "Yes twice", "Unable twice", "Care twice", "Yes three times",
           "Unable three times", "Care three times"),
          [[label, *[repeat[period][dim].get(label, {}).get(k, 0) for period in ("pair","triple")
                    for k in ("n","unable","care")]]
           for dim in ("manufacturer","sex","age") for label in repeat["pair"][dim]])
    v.check_eq("r5.repeated_yes_denominators", (total("Yes","*"), total("Yes","Yes","*")), (34633, 7735))
    v.check_eq("r5.retained_percent", percent(total("Yes","Yes","Yes"), total("Yes","Yes","*")), "63.74%")

    main, combined = (counts["waterfall"][k] for k in ("main","with_u3"))
    cohorts = (main, combined)
    waterfall = [["All registrants", *[d["registered"] for d in cohorts]],
                 ["At least one check-in", *[d["respondents"] for d in cohorts]]]
    for label, metric in (("Selected care", "care"), ("Specified visit", "specified"), ("No type anywhere", None)):
        for base in ("registered","respondents"):
            waterfall.append([f"{label} / {base}", *[
                rate(d[metric] if metric else d["care"]-d["specified"], d[base]) for d in cohorts]])
    check(("Measure", "Main file", "Main + under-three"), waterfall)
    tiers = []
    for k, label in [("hospital", "Hospitalization"), ("emergency", "Emergency department"),
                     ("outpatient", "Outpatient or urgent care"), ("telehealth", "Telehealth, virtual or email"),
                     ("unspecified", "Care with no type anywhere")]:
        tiers.append([label, *[d["tiers"][k] for d in cohorts],
                      *[main["inclusive"].get(k, {}).get(col, "—") for col in ("people","rows")]])
    check(("Level", "Highest, main", "Highest, combined", "Inclusive people, main",
           "Inclusive rows, main"),
          tiers + [["Partition total", main["care"], combined["care"], "—", "—"]])
    check(("Scheduled horizon", "Care-positive check-ins", "Share of care rows",
           "People within horizon"),
          [[label, h["care_rows"], percent(h["care_rows"], main["care_rows"]), h["people"]]
           for k, label in [("week1","First week"), ("weeks2_6","Weeks 2–6"), ("3m","Month 3"),
                            ("6m","Month 6"), ("12m","Month 12")] for h in [main["horizons"][k]]])
    check(("Group", "Care reporters", "One check-in", "Two or more (% of group)"),
          [[label, d["care"], d["care"]-d["repeat"], rate(d["repeat"], d["care"])]
           for dim in ("manufacturer","age") for label, d in main[dim].items()])
    v.check_eq("r5.additional_tables", len(tables), 0)
    v.check_eq("r5.late_care", main["care"]-main["through_june_2022"], 14952)
    v.check_eq("r5.monthly_care", sum(main["horizons"][k]["care_rows"] for k in ("3m","6m","12m")), 546027)
