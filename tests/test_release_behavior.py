"""Small offline examples for release, privacy and inference behavior."""

import json
from pathlib import Path
import re
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_public_redactions_are_aggregate():
    raw = (ROOT / "pipeline/pii_audit_manifest.json").read_text()
    summary = json.loads(raw)
    assert "redacted_rows" not in summary and not re.search(r"[a-f0-9]{64}", raw)
    assert summary["total_rows_redacted"] == 44
    assert sum(v["patterns"] for v in summary["by_category"].values()) == 55


def test_redaction_policy_omits_personal_domains_and_certification():
    policy = (ROOT / "pipeline/REDACTIONS.md").read_text().lower()
    assert not re.search(r"\b[a-z0-9-]+\.(?:com|net|org|edu)\b", policy)
    assert "safe harbor" not in policy


def test_generated_manifest_cannot_encode_row_keys(tmp_path, monkeypatch):
    from pipeline import build_pii_manifest as gen

    key = "a" * 64
    cfg = {"scoped_redactions": {key: {"patterns": {"Example": "[NAME]"}}}}
    (tmp_path / "pii_redactions.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(gen, "VSAFE_PROC_DIR", str(tmp_path))
    monkeypatch.setattr(gen, "__file__", str(tmp_path / "generate.py"))
    gen.main()
    raw = (tmp_path / "pii_audit_manifest.json").read_text()
    assert key not in raw and "Example" not in raw
    assert json.loads(raw)["by_category"] == {"[NAME]": {"rows": 1, "patterns": 1}}


def test_placeholder_templates_require_unchanged_context():
    from pipeline.reconcile_freetext_24_01322 import matches_redaction

    tokens = ["[NAME]", "XXX-XXX-XXXX"]
    staged = "(a+) [NAME] at XXX-XXX-XXXX."
    assert matches_redaction("(a+) Example at 123.", staged, tokens)
    assert not matches_redaction("aaa Example at 123.", staged, tokens)
    assert not matches_redaction("(a+) Example at 123. extra", staged, tokens)
    assert not matches_redaction("same", "same", tokens)


def test_scoped_replacement_catches_mixed_case_and_suppresses_input(tmp_path, monkeypatch, capsys):
    import hashlib
    from pipeline import apply_pii_redactions as red

    original = "Example+ and EXAMPLE+"
    key = hashlib.sha256(original.encode()).hexdigest()
    data = {"scoped_redactions": {key: {"patterns": {"Example+": "[FIRST NAME]"}}}}
    cfg = tmp_path / "map.json"
    cfg.write_text(json.dumps(data))
    pd.DataFrame({"text": [original, "unrelated"]}).to_parquet(tmp_path / "part.parquet")
    monkeypatch.setattr(red, "REDACTIONS_FILE", str(cfg))
    monkeypatch.setattr(red, "INPUT_DIR", str(tmp_path))
    monkeypatch.setattr(red, "OUTPUT_DIR", str(tmp_path / "out"))
    red.main()
    assert "example+" not in capsys.readouterr().out.lower()
    assert pd.read_parquet(tmp_path / "out/part.parquet").text.tolist() == [
        "[FIRST NAME] and [FIRST NAME]", "unrelated"
    ]
    with pytest.raises(AssertionError) as err:
        red.redact_text(original, {"Missing": "[NAME]"})
    assert "Missing" not in str(err.value) and "Example" not in str(err.value)


def test_rare_vte_target_survives_null_prefix(tmp_path):
    from pipeline.finalize_aesi_adjudication import write_decisions

    src, dest = tmp_path / "in.jsonl", tmp_path / "decisions.parquet"
    src.write_text('{"reclassify_vte_target":null}\n' * 25000 +
                   '{"reclassify_vte_target":"pulmonary_embolism"}\n')
    with duckdb.connect() as con:
        write_decisions(con, src, dest)
        assert con.execute("""
            SELECT typeof(max(reclassify_vte_target)), count(reclassify_vte_target),
                   max(reclassify_vte_target) FROM read_parquet(?)
        """, [str(dest)]).fetchone() == ("VARCHAR", 1, "pulmonary_embolism")


def test_weighted_partial_matches_full_model_sandwich():
    from pipeline.stats_utils import partial_correlation

    x = np.array([3, 1, 7, 5, 1, 2, 8, 3.])
    y = np.array([2, 1, 4, 8, 4, 7, 1, 2.])
    w = np.array([1, 2, 7, 6, 12, 3, 4, 1.])
    group = np.repeat(np.arange(4), 2)
    z = np.column_stack((np.ones(8), np.arange(8) % 2))
    fit = partial_correlation(x, y, np.c_[z, 1-z[:, 1]], group, w)
    design = np.c_[z, x]
    bread = np.linalg.inv(design.T @ np.diag(w) @ design)
    beta = bread @ design.T @ (w * y)
    resid = y - design @ beta
    scores = (design * (w * resid)[:, None]).reshape(4, 2, 3).sum(axis=1)
    covariance = bread @ scores.T @ scores @ bread * (4/3) * (7/5)
    se = np.sqrt(covariance[-1, -1])
    null = y - z @ np.linalg.solve(z.T @ np.diag(w) @ z, z.T @ (w * y))
    r = np.sign(beta[-1]) * np.sqrt(1 - (w @ resid**2) / (w @ null**2))
    assert (fit["rank"], fit["df"], fit["n_clusters"]) == (2, 5, 4)
    assert fit["r"] == pytest.approx(r)
    assert fit["p"] == pytest.approx(stats.beta.sf(r*r, 0.5, 2.5))
    assert fit["cluster_se"] == pytest.approx(se)
    assert fit["cluster_p"] == pytest.approx(2 * stats.t.sf(abs(beta[-1]) / se, 3))


def test_poisson_tail_matches_discrete_enumeration():
    from pipeline.stats_utils import poisson_dispersion

    # At mean 1, a squared deviation >= 4 means three or more events.
    p = poisson_dispersion([1.0], 4)
    assert p == poisson_dispersion([1.0], 4)
    assert abs(p - stats.poisson.sf(2, 1)) < .003


def test_three_digit_zip_and_phone_outcomes(tmp_path):
    from pipeline.reconcile_call_center_cp1252 import report_counts, funnel

    path = tmp_path / "calls.parquet"
    pd.DataFrame({"REGISTRANT_CODE": ["a"]*4, "AGE_AT_VX": ["25"]*4,
                  "ZIP_CODE": ["005", "902", "99", "12345"]}).to_parquet(path)
    with duckdb.connect() as con:
        assert report_counts(con, path)["malformed_zip_rows"] == 2
        pd.DataFrame({"RegistrantCode": ["a", "a", "b"], "FinalOutcome": ["Successful"]*3,
                      "Call1Date": ["01/01/2021"]*3, "AllReportOutcomes":
                      ["Completed over the phone", "Completed over the phone", None]}).to_parquet(path)
        result = funnel(con, path)
        assert (result["phone_cases"], result["phone_people"], result["blank_succ"]) == (2, 1, 1)


def test_language_in_manufacturer_column(tmp_path):
    from pipeline.ingest_supplementary import _csv_cp1252_to_parquet

    csv, dest = tmp_path / "in.csv", tmp_path / "out.parquet"
    csv.write_text("SurveyStaticID,Manufacturer\nvsafe-day,English\nModerna,Spanish\n")
    _csv_cp1252_to_parquet(csv, dest, add_gdit_norm=True)
    table = pd.read_parquet(dest)
    assert table.Manufacturer.tolist() == ["English", "Spanish"]
    assert table.Language_SHIFTED.tolist() == ["English", "Spanish"]
    assert pd.isna(table.Manufacturer_CLEAN[0]) and table.Manufacturer_CLEAN[1] == "Moderna"


def test_czech_parquet_bypasses_default_csv(tmp_path, monkeypatch):
    from pipeline import ingest_and_analyze_czech_mzcr as cz

    source = tmp_path / "published.parquet"
    pd.DataFrame({"id": [1]}).to_parquet(source)
    seen = []
    monkeypatch.setattr(cz, "CZECH_DIR", str(tmp_path))
    monkeypatch.setattr(cz, "analyze_czech_mzcr", lambda con, path, output: seen.append(path))
    monkeypatch.setattr(sys, "argv", ["analyze", "--parquet", str(source)])
    cz.main()
    assert seen == [str(source)]


def test_structured_sources_prefer_standard_name(tmp_path, monkeypatch):
    from pipeline import step1_structured as structured

    monkeypatch.setattr(structured, "RAW_DIR", str(tmp_path))
    for name in ("vaccinations", "registrants"):
        for suffix in ("[1]", ""):
            file = tmp_path / f"consolidated_{name}{suffix}.csv"
            file.touch()
            assert structured.consolidated_csv(name) == str(file)


def test_empty_hash_argument_refused_before_packaging(tmp_path, monkeypatch):
    from release import package_local_release as pack

    monkeypatch.setattr(sys, "argv", ["package", "--staging-dir", str(tmp_path / "bundle"),
                                      "--data-dir", str(tmp_path), "--verify-hashes", ""])
    with pytest.raises(ValueError, match="Empty approved hash"):
        pack.main()


def test_manifest_identity_checked_before_inventory(tmp_path):
    from release.publish_hf_dataset import validate_staging_against_manifest

    (tmp_path / "manifest.json").write_text('{"dataset_id":"example/unapproved"}')
    with pytest.raises(RuntimeError, match="dataset identifier"):
        validate_staging_against_manifest(str(tmp_path))


def test_download_layout_and_starter_sql(tmp_path):
    from release import package_local_release as pack
    from release.publish_hf_dataset import validate_staging_against_manifest

    base = tmp_path / "tiny.parquet"
    pd.DataFrame({"x": [1]}).to_parquet(base)
    shards = tmp_path / "shards"
    shards.mkdir()
    for name in pack.EXPECTED_SCORED_REDACTED_SHARDS:
        (shards / name).symlink_to(base)
    root = tmp_path / "bundle"
    pack.build_staging_bundle(str(root), tables=[(k, str(base), d) for k, _, d in pack.TABLES],
                              scored_dir=str(shards))
    card = (root / "DATASET_CARD.md").read_text()
    (root / "README.md").write_text(card)
    (root / ".gitattributes").write_text("*.parquet filter=lfs\n")
    docs, tables = validate_staging_against_manifest(str(root))
    assert len(tables) == 43 and len(docs) == 5
    assert "SNAPPY" in card and "heuristic matching" in card.lower()
    assert "ready-made cross-system person links" in (root / "DATA_DICTIONARY.md").read_text()
    (root / "starter_queries.sql").write_text("SELECT 1")
    with pytest.raises(RuntimeError, match="Starter SQL"):
        validate_staging_against_manifest(str(root))


def test_deactivated_overlap_counts_each_person_once(tmp_path, monkeypatch):
    from pipeline import audit_openvsafe_and_bridges as bridges

    monkeypatch.setattr(bridges, "VSAFE_PROC_DIR", str(tmp_path))
    (tmp_path / "meddra").mkdir()
    (tmp_path / "aesi").mkdir()
    for release in ("202109", "202304", "202411"):
        pd.DataFrame({
            "RELEASE_TAG": [release] * 4, "ACTIVE": ["NO", "NO", "NO", "YES"],
            "REGISTRANT_CODE": ["a", "a", "b", "b"],
            "PT_NAME": ["Syncope", "Seizure", "Syncope", "Loss of consciousness"],
        }).to_parquet(tmp_path / f"meddra/meddra_{release}.parquet")
    pd.DataFrame({
        "REGISTRANT_CODE": ["a", "a", "b"], "term": ["syncope", "seizure", "syncope"],
        "strict_confirmed": [True] * 3,
    }).to_parquet(tmp_path / "aesi/confirmed_registrants_by_term.parquet")
    with duckdb.connect() as con:
        summary = bridges.meddra_deactivations_and_aesi_overlap(con)
    assert sum(r["deactivated_by_cdc_confirmed_by_aesi"]
               for r in summary["aesi_vs_meddra_registrant_overlap"]) == 2
    assert summary["distinct_registrants"] == 1


def test_reporting_share_uses_report_mix_and_date_window(tmp_path):
    from pipeline.bridge_c_and_diagnosis_clustering import vaers_dispersion

    ids = np.arange(110)
    samples = [
        pd.DataFrame({"VAERS_ID": ids, "AGE_YRS": 45, "SEX": "F", "ORDER": 1,
                      "VAX_DATE": np.where(ids % 11 == 10, "07/01/2022", "06/30/2022"),
                      "RECVDATE": "07/01/2022"}),
        pd.DataFrame({"VAERS_ID": ids, "VAX_LOT": ids // 11, "VAX_MANU": "MODERNA"}),
        pd.DataFrame({"VAERS_ID": ids, "SYMPTOM1": np.where(ids % 11 >= 8, "Tinnitus", "Other"),
                      "SYMPTOM2": None, "SYMPTOM3": None, "SYMPTOM4": None, "SYMPTOM5": None}),
        pd.DataFrame({"VAX_LOT": np.arange(10), "doses_shipped": 100000 * np.arange(1, 11)}),
    ]
    paths = []
    for i, sample in enumerate(samples):
        paths.append(str(tmp_path / f"part{i}.parquet"))
        sample.to_parquet(paths[-1])
    with duckdb.connect() as con:
        result = vaers_dispersion(con, *paths)["tinnitus"]
    assert result["total_obs_cases"] == 20
    assert result["chi2_overdispersion_ratio"] == 0
    assert result["n_bonferroni_p01"] == result["n_bonferroni_outliers_p01_smr2"] == 0


def test_model_errors_are_missing_verdicts(tmp_path):
    from pipeline.finalize_aesi_adjudication import norm_verdict, write_decisions

    votes = ["confirmed", "api_error", "parse_error", "uncertain", "not_event"]
    src = tmp_path / "votes.jsonl"
    src.write_text("".join(json.dumps({"deepseek_verdict": norm_verdict(v)}) + "\n" for v in votes))
    target = tmp_path / "votes.parquet"
    with duckdb.connect() as con:
        write_decisions(con, src, target)
        assert con.execute("SELECT count(*), count(deepseek_verdict) FROM read_parquet(?)",
                           [str(target)]).fetchone() == (5, 3)
