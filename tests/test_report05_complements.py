"""Small synthetic Parquets for the three descriptive analyses."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import duckdb
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def db():
    with duckdb.connect(config={"threads": 2}) as con:
        yield con


def write(root, name, columns, rows):
    path = root / (name + ".parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns.split(), dtype="string").to_parquet(path, index=False)


def people(root):
    write(root, "vsafe_registrants", "registrant_code sex",
          [(p, "Female") for p in "abcdef"])
    write(root, "vsafe_vaccinations", "registrant_code dose_number manufacturer",
          [(p, dose, "Moderna") for p in "abcde" for dose in ("1", "2")]
          + [("a", "1", "Moderna"), ("b", "1", "Pfizer-BioNTech")])
    write(root, "vsafe_call_center_reports", "registrant_code age_at_vx",
          [("a", "25"), ("b", "17"), ("c", "invalid")])
    write(root, "vsafe_call_center_gdit", "RegistrantCode AGE_AT_VX",
          [("a", "26"), ("b", "18")])


def coding_files(tmp_path):
    pd.DataFrame({
        "registrant_code": list("abcde"), "term": "myocarditis",
        "strict_confirmed": [True, True, True, True, False],
    }).to_parquet(tmp_path / "vsafe_aesi_registrants_by_term.parquet", index=False)
    write(tmp_path, "vsafe_aesi_adjudication_decisions", "text_sha256 effective_term final_verdict",
          [(hashlib.sha256(b"example").hexdigest(), "myocarditis", "confirmed")])
    write(tmp_path, "vsafe_free_text_scored_redacted/shard",
          "registrant_code survey_static_id started_on text",
          [(p, "form", "2021-01-01 00:00:00", " Example ") for p in "aabcde"])


def test_same_survey_and_any_survey_are_distinct(tmp_path, db):
    from pipeline.analyze_report05_complements import crosswalk

    coding_files(tmp_path)
    write(tmp_path, "vsafe_meddra_202411", "registrant_code survey_static_id started_on pt_name active", [
        ("a", "form", "01/01/2021", pt, "YES")
        for pt in ["Carditis", "Carditis", "Chest pain", "Pre-existing disease"]
    ] + [
        ("b", "form", "01/01/2021", "Myocarditis", "NO"),
        ("b", "form", "01/02/2021", "Chest pain", "YES"),
        ("c", "different", "01/01/2021", "Myocarditis", "YES"),
        ("d", "other", "01/01/2021", "Carditis", "YES"),
    ])
    row = crosswalk(db, tmp_path)["myocarditis"]
    assert (row["strict"], row["gap"], row["inactive_target"]) == (4, 3, 1)
    assert row["same"]["active"] == 1 and row["any"]["active"] == 3
    assert row["same"]["markers"] == {"adjacent": 1, "history": 1, "symptom": 1}
    assert row["same"]["priority"] == {
        "adjacent": 1, "history": 0, "symptom": 0, "other": 0, "inactive_only": 1, "none": 1}
    assert row["same"]["top"][0] == ["Carditis", 1]
    assert "Example" not in json.dumps(row)


COLS = ("registrant_code survey_static_id started_on days_since "
        "vaccine_caused_health_issues health_now health_impact healthcare_visits")


TELEHEALTH = "Telehealth, virtual health, or email health consultation"


def survey(person, month, answer="Yes", day=None, impact="Unable to work:Get care", visit=TELEHEALTH):
    defaults = {3: 91, 6: 182, 12: 365}
    date = {3: "04/02/2021", 6: "07/02/2021", 12: "01/01/2022"}
    return (person, f"vsafe-{month}-month-dose2", date[month], day or defaults[month],
            answer, None, impact, visit)


def test_missing_blank_no_duplicates_and_window_sensitivity(tmp_path, db):
    from pipeline.analyze_report05_complements import longitudinal

    people(tmp_path)
    write(tmp_path, "vsafe_health_checkins", COLS, [
        survey("a", 3), survey("a", 6), survey("a", 12, impact="Get care", visit=None),
        survey("b", 3), survey("b", 6, None), survey("b", 12, "No"),
        survey("c", 3), survey("c", 6), survey("c", 6, "No"), survey("c", 12),
        survey("d", 3, "No"), survey("d", 6, day=155),
        survey("e", 3), survey("e", 3), survey("e", 6),
        survey("f", 3, None), survey("f", 6, "No"),
    ])
    result = longitudinal(db, tmp_path)
    primary = result["primary"]
    assert primary["paths"] == {"Yes/Yes/Yes": 1, "Yes/Blank/No": 1, "Yes/Missing/Yes": 1,
                                "No/Missing/Missing": 1, "Blank/No/Missing": 1}
    assert result["wider"]["paths"]["No/Yes/Missing"] == 1
    assert primary["repeat"]["pair"]["overall"] == {"n": 1, "care": 1, "unable": 1, "visit": 1}
    assert primary["repeat"]["triple"]["overall"] == {"n": 1, "care": 1, "unable": 0, "visit": 0}
    assert primary["repeat"]["pair"]["manufacturer"]["Moderna"]["n"] == 1
    assert result["fields"]["health_now_comparison"] == "absent"


def test_invalid_answer_is_not_a_blank(tmp_path, db):
    from pipeline.analyze_report05_complements import longitudinal

    people(tmp_path)
    write(tmp_path, "vsafe_health_checkins", COLS, [survey("a", 3, "Unexpected")])
    with pytest.raises(ValueError, match="attribution"):
        longitudinal(db, tmp_path)


def test_person_waterfall_repeats_and_inclusive_categories(tmp_path, db):
    from pipeline.analyze_report05_complements import waterfall

    people(tmp_path)
    write(tmp_path, "vsafe_health_checkins", COLS, [
        survey("a", 3, visit="Telehealth:Emergency room"),
        survey("a", 6, visit="Emergency room:Hospitalization"),
        survey("b", 3, visit=None), survey("c", 3, visit="Telehealth"),
        survey("d", 3, impact=None, visit="Outpatient"),
        survey("e", 3, impact=None, visit=None),
    ])
    write(tmp_path, "vsafe_health_checkins_u3", COLS, [
        survey("a", 3, visit="Telehealth"), survey("f", 3, visit="Outpatient"),
    ])
    result = waterfall(db, tmp_path)
    main = result["main"]
    assert (main["registered"], main["respondents"], main["care"], main["repeat"]) == (6, 5, 3, 1)
    assert main["tiers"] == {"hospital": 1, "emergency": 0, "outpatient": 0, "telehealth": 1, "unspecified": 1}
    assert main["inclusive"]["emergency"] == {"people": 1, "rows": 2}
    assert main["inclusive"]["telehealth"] == {"people": 2, "rows": 2}
    assert main["visit_without_care_rows"] == 1
    assert main["age"]["18-44"]["care"] == 1
    assert main["manufacturer"]["Other/unknown"]["care"] == 1
    assert (result["with_u3"]["care"], result["with_u3"]["respondents"]) == (4, 6)
    assert main["horizons"]["3m"]["care_rows"] == 3


def test_full_followup_opportunity_uses_elapsed_day_and_preserves_returners(tmp_path, db):
    from pipeline.analyze_report05_complements import longitudinal

    people(tmp_path)
    late = list(survey("b", 3))
    late[2] = "04/02/2022"
    write(tmp_path, "vsafe_health_checkins", COLS, [survey("a", 3), survey("a", 12), late])
    result = longitudinal(db, tmp_path)["primary"]
    assert sum(result["paths"].values()) == 2
    assert result["full_opportunity_paths"] == {"Yes/Missing/Yes": 1}


def test_local_validate_wins_over_installed_package(tmp_path):
    other = tmp_path / "validate"
    other.mkdir()
    (other / "__init__.py").write_text("raise AssertionError('shadow package imported')")
    subprocess.run([sys.executable, "-S", "-c",
                    "import sys; sys.path.append(sys.argv[1]); from validate.report05 import recount",
                    str(tmp_path)], cwd=Path(__file__).resolve().parents[1], check=True)


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "dataset" / "tables"
    people(root)
    coding_files(root)
    write(root, "vsafe_meddra_202411", "registrant_code survey_static_id started_on pt_name active", [
        ("a", "form", "1/1/2021", "Carditis", " YES "),
        ("b", "form", "01/01/2021", "Myocarditis", " NO "),
        ("c", "form", "01/01/2021", "Myocarditis", " YES "),
    ])
    # The unlinked respondent stays in the longitudinal cohort only.
    write(root, "vsafe_health_checkins", COLS, [
        survey("a", 3, " Yes\r "), survey("a", 6), survey("a", 12),
        survey("z", 3), survey("z", 6, visit=" \t "), survey("b", 3, " ", visit=" \t "),
        *[("c", f"vsafe-{token}-dose2", *survey("c", 3, impact="Get Care")[2:])
          for token in ("3-day", "6-day", "1-month", "7-day", "14-day")],
    ])
    write(root, "vsafe_health_checkins_u3", COLS, [survey("f", 3, visit=None)])
    return root


@pytest.fixture
def recounted(bundle):
    from pipeline.analyze_report05_complements import TARGETS
    from validate.report05 import recount

    return recount(bundle, TARGETS)


def test_recount_matches_cli(bundle, recounted, tmp_path, monkeypatch):
    from pipeline import analyze_report05_complements as producer
    from validate.report05 import compare
    from validate.verify_reports import Verifier

    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", ["report05", "--data-dir", str(bundle), "--output-dir", str(output)])
    producer.main()
    published = json.loads((output / producer.OUTPUT).read_text())
    counts = recounted
    v = Verifier()
    compare(v, "test", counts, published)
    assert v.passed and not v.failed
    assert counts["crosswalk"]["myocarditis"]["same"]["priority"]["adjacent"] == 1
    pair = counts["longitudinal"]["primary"]["repeat"]["pair"]
    assert pair["overall"]["visit"] == 1
    assert pair["sex"]["Other/unknown"]["n"] == 1
    main = counts["waterfall"]["main"]
    assert main["respondents"] == 3
    assert main["tiers"]["unspecified"] == 1
    assert main["horizons"]["other"] == {"people": 1, "care_rows": 3}
    assert main["horizons"]["week1"]["care_rows"] == main["horizons"]["weeks2_6"]["care_rows"] == 1
    published["waterfall"]["main"]["care"] += 1
    compare(v, "test", counts, published)
    assert len(v.failed) == 1 and "test.waterfall.main.care" in v.failed[0]


def test_verify_tables_checks_sparse_strata(recounted, tmp_path):
    from validate.report05 import verify_tables
    from validate.verify_reports import Verifier

    # Only the stratum table is present. Every omitted table should register a failure.
    md = tmp_path / "REPORT.md"
    md.write_text("""| Group | Yes twice | Unable twice | Care twice | Yes three times | Unable three times | Care three times |
| --- | --- | --- | --- | --- | --- | --- |
| Moderna | 1 | 1 | 1 | 1 | 1 | 1 |
| Other/unknown | 1 | 1 | 1 | 0 | 0 | 0 |
| Female | 1 | 1 | 1 | 1 | 1 | 1 |
| Other/unknown | 1 | 1 | 1 | 0 | 0 | 0 |
| 18-44 | 1 | 1 | 1 | 1 | 1 | 1 |
| Unknown/mixed | 1 | 1 | 1 | 0 | 0 | 0 |
""")
    v = Verifier()
    verify_tables(v, recounted, md)
    assert len([failure for failure in v.failed if "r5.table." in failure]) == 12
    assert not any("r5.table.Yes twice" in failure for failure in v.failed)
    md.write_text(md.read_text().replace("Moderna | 1", "Moderna | 2"))
    verify_tables(v, recounted, md)
    assert any("r5.table.Yes twice" in failure for failure in v.failed)


def test_cli_rejects_output_inside_dataset(bundle, monkeypatch, tmp_path, capsys):
    from pipeline.analyze_report05_complements import main

    link = tmp_path / "alias"
    link.symlink_to(bundle, target_is_directory=True)
    for output in (bundle.parent, bundle / "results", link / "results"):
        monkeypatch.setattr(sys, "argv", ["report05", "--staging-dir", str(bundle.parent),
                                         "--output-dir", str(output)])
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2 and "outside the dataset" in capsys.readouterr().err
    assert not (bundle / "results").exists()


@pytest.mark.parametrize("column,value,check", [
    ("vaccine_caused_health_issues", "Unexpected", "transitions"),
    ("vaccine_caused_health_issues", "Blank", "transitions"),
    ("healthcare_visits", TELEHEALTH + ":Unrecognized", "transitions"),
    ("healthcare_visits", "Hospitality", "waterfall"),
    ("healthcare_visits", TELEHEALTH + ":Unrecognized", "waterfall"),
])
def test_verifier_rejects_unexpected_responses(bundle, column, value, check):
    from validate import report05

    row = list(survey("a", 3))
    row[COLS.split().index(column)] = value
    write(bundle, "vsafe_health_checkins", COLS, [row])
    with report05.connect(bundle) as con, pytest.raises(ValueError, match=column.upper()):
        getattr(report05, "check_" + check)(con)


@pytest.mark.parametrize("active", ["UNKNOWN", None, "  "])
def test_verifier_rejects_unknown_active(bundle, active):
    from validate.report05 import check_coding, connect

    write(bundle, "vsafe_meddra_202411", "registrant_code survey_static_id started_on pt_name active",
          [("a", "form", "1/1/2021", "Carditis", active)])
    with connect(bundle) as con, pytest.raises(ValueError, match="ACTIVE"):
        check_coding(con, bundle, {"myocarditis": ["Myocarditis"]})


def test_verifier_null_pt_still_counts_as_other_active(bundle):
    from validate.report05 import check_coding, connect

    write(bundle, "vsafe_meddra_202411", "registrant_code survey_static_id started_on pt_name active",
          [("a", "form", "1/1/2021", None, "YES")])
    with connect(bundle) as con:
        row = check_coding(con, bundle, {"myocarditis": ["Myocarditis"]})["myocarditis"]
    assert row["same"]["priority"]["other"] == 1


SIX_MONTH_TABLE = """| 3-month answer | 6m Yes | 6m No | 6m Blank | 6m Missing | Baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Yes | 2 | 0 | 0 | 0 | 2 |
| No | 0 | 0 | 0 | 0 | 0 |
| Blank | 0 | 0 | 0 | 1 | 1 |
"""


@pytest.mark.parametrize("markdown,expected_failure", [
    pytest.param(SIX_MONTH_TABLE.replace("| --- | ---: |", "| --- |", 1),
                 "r5.table.6m Yes", id="malformed-separator"),
    pytest.param(SIX_MONTH_TABLE.replace("6m No | 6m Blank", "6m Blank | 6m No"),
                 "r5.table.6m Yes", id="swapped-columns"),
    pytest.param(SIX_MONTH_TABLE.replace("Yes | 2", "Yes | 9") + "\n" + SIX_MONTH_TABLE,
                 "r5.duplicate_headers", id="incorrect-duplicate-first"),
    pytest.param(SIX_MONTH_TABLE + "\n" + SIX_MONTH_TABLE,
                 "r5.duplicate_headers", id="identical-duplicate"),
    pytest.param("", "r5.table.6m Yes", id="missing-table"),
    pytest.param(SIX_MONTH_TABLE + "\n| Other | Extra |\n| --- | --- |\n| A | 1 |\n",
                 "r5.additional_tables", id="extra-table"),
    pytest.param(SIX_MONTH_TABLE.replace("3-month answer", "Other") + "\n" + SIX_MONTH_TABLE,
                 "r5.additional_tables", id="same-second-column"),
])
def test_verify_tables_rejects_header_changes(recounted, tmp_path, markdown, expected_failure):
    from validate.report05 import verify_tables
    from validate.verify_reports import Verifier

    def failures(text):
        md = tmp_path / "REPORT.md"
        md.write_text(text, encoding="utf-8")
        v = Verifier()
        verify_tables(v, recounted, md)
        return set(v.failed)

    # Ignore failures for the other twelve tables absent from this synthetic report.
    control = failures(SIX_MONTH_TABLE)
    assert not any(expected_failure in message for message in control)
    assert any(expected_failure in message for message in failures(markdown) - control)


def test_repeat_care_sensitivity_preserves_distinct_responses(bundle):
    from validate.report05 import connect, repeat_care_sensitivity

    # Changing just one field outside the survey key must preserve a second report.
    write(bundle, "vsafe_health_checkins", COLS + " fever", [
        (*survey("a", 3), "No"), (*survey("a", 3), "No"),
        (*survey("b", 3), "No"), (*survey("b", 3), "Yes"),
        (*survey("c", 3, impact=None), "Yes"), (*survey("c", 3, impact=None), "Yes"),
        (*survey("unlinked", 3), "No"), (*survey("unlinked", 3), "No"),
    ])
    with connect(bundle) as con:
        assert repeat_care_sensitivity(con) == (1, 1)
