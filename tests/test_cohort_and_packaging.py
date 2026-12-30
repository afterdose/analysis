"""Regression cases for cohort selection, input integrity and release stability."""
import os
from pathlib import Path
import sys
import zipfile

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_dispersion_counts_only_earliest_linked_lot(tmp_path, monkeypatch):
    from pipeline import bridge_c_and_diagnosis_clustering as bridge

    monkeypatch.setattr(bridge, "VSAFE_PROC_DIR", str(tmp_path))
    links = tmp_path / "openvsafe_audit_and_bridges"
    links.mkdir()
    (tmp_path / "aesi").mkdir()
    pd.DataFrame({
        "REGISTRANT_CODE": ["a", "a", "b", "b", "b"],
        "vax_lot": ["other", "first", None, "second", "first"],
        "mfr_norm": ["X"] * 5, "vax_date": [2, 1, 0, 1, 1], "VAERS_ID": [1, 2, 3, 5, 4],
    }).to_parquet(links / "bridge_a_linked_registrants.parquet")
    pd.DataFrame({"REGISTRANT_CODE": ["a", "b"], "term": ["event"] * 2,
                  "strict_confirmed": [True] * 2}).to_parquet(
        tmp_path / "aesi/confirmed_registrants_by_term.parquet")
    with duckdb.connect() as con:
        result = bridge.bridge_a_dispersion(con)["event"]
    assert result["bridge_a_people"] == result["max_cases_in_single_lot"] == 2
    assert result["distinct_lots_hit"] == 1


def test_permutations_preserve_manufacturer_case_totals():
    from pipeline.stats_utils import conditional_dispersion

    # A single manufacturer has four people per lot and two cases total.
    # Both cases in the same lot has probability 2 * choose(4,2) / choose(8,2).
    assert conditional_dispersion([[4, 4, 0]], [2], [1, 1], 2) == pytest.approx(3/7, abs=.01)
    assert conditional_dispersion([[4, 0, 0], [0, 4, 0]], [1, 1], [1, 1], 2) < .001


def test_raw_probability_preserves_small_tails():
    from pipeline.build_public_bridge_a_summary import raw_correlation

    x = np.arange(30)
    assert 0 < raw_correlation(x, x**2)["raw_p"] < 1e-9


def bundle(tmp_path, mixed=False):
    from release import package_local_release as pack

    base = tmp_path / "tiny.parquet"
    pd.DataFrame({"x": [1]}).to_parquet(base)
    shards = tmp_path / "shards"
    shards.mkdir()
    for name in sorted(pack.EXPECTED_SCORED_REDACTED_SHARDS):
        kind = pa.string() if mixed and name == "11th_interim.parquet" else pa.large_string()
        pq.write_table(pa.table({"text": pa.array(["sample"], type=kind)}), shards / name)
    root = tmp_path / "bundle"
    pack.build_staging_bundle(str(root), tables=[(k, str(base), d) for k, _, d in pack.TABLES],
                              scored_dir=str(shards))
    return root


def test_mixed_arrow_shards_refused_even_when_hashes_match(tmp_path):
    from release.publish_hf_dataset import validate_staging_against_manifest

    root = bundle(tmp_path, mixed=True)
    with pytest.raises(ValueError, match="Arrow schema"):
        validate_staging_against_manifest(str(root))


def test_checkout_metadata_ignored_only_for_dry_run(tmp_path):
    from release.publish_hf_dataset import validate_staging_against_manifest

    root = bundle(tmp_path)
    for name in (".git", ".cache"):
        (root / name).mkdir()
        (root / name / "metadata").touch()
    docs, tables = validate_staging_against_manifest(str(root), dry_run=True)
    assert len(docs) + len(tables) == 48
    with pytest.raises(RuntimeError, match="Unexpected"):
        validate_staging_against_manifest(str(root))
    (root / "unexpected").touch()
    with pytest.raises(RuntimeError, match="Unexpected"):
        validate_staging_against_manifest(str(root), dry_run=True)


def test_dictionary_explains_asymmetric_target_and_exclusions(tmp_path):
    text = (bundle(tmp_path) / "DATA_DICTIONARY.md").read_text()
    assert "gpt-6-luna" in text and "42" in text and "439" in text
    assert "vsafe_nlp_symptom_lookup.other_cause" in text


def test_validation_includes_combined_telehealth_visits():
    text = (ROOT / "pipeline/VALIDATION.md").read_text()
    assert f"Telehealth: {234093 + 80100:,}" in text
    assert f"{179393 / 155362 - 1:.1%}" in text


def test_iso_week_and_pre_dose_deaths():
    from pipeline.analyze_czech_report04 import register_weeks

    with duckdb.connect() as con:
        register_weeks(con)
        assert con.execute("SELECT iso_week_idx('2021-01') - iso_week_idx('2020-53')").fetchone() == (1,)
        assert con.execute("""
            SELECT count(*) FROM (VALUES ('2020-53'), ('2021-01'), (NULL)) AS v(dw)
            WHERE eligible_at_dose(iso_week_idx(dw), iso_week_idx('2021-01'))
        """).fetchone() == (2,)


def test_phone_and_online_cannot_overlap(tmp_path):
    from pipeline.reconcile_call_center_cp1252 import funnel

    path = tmp_path / "cases.parquet"
    pd.DataFrame({"RegistrantCode": ["a"], "FinalOutcome": ["Successful"], "Call1Date": ["today"],
                  "AllReportOutcomes": ["Completed over the phone, prefers to complete VAERS report online"]}).to_parquet(path)
    with duckdb.connect() as con, pytest.raises(ValueError, match="overlap"):
        funnel(con, path)


def test_missing_manufacturer_never_selects_an_extractor():
    from ingest.vaers_raw.ingest import extract_canonical_lot

    assert extract_canonical_lot("EL1234", "") is None


def test_spearman_uses_average_ranks_with_ties():
    from pipeline.lot_crossref import spearman_rank

    assert spearman_rank([1, 1, 2, 2], [1, 2, 3, 4]) == pytest.approx(2 / np.sqrt(5))


def test_missing_call_center_source_fails(tmp_path):
    from pipeline.ingest_supplementary import ingest_call_center

    with duckdb.connect() as con, pytest.raises(FileNotFoundError):
        ingest_call_center(con, str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), str(tmp_path))


def test_under_three_rejects_malformed_rows(tmp_path):
    from pipeline.ingest_supplementary import ingest_u3_checkins

    path = tmp_path / "source.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("source.csv", "code,age\na,1\nb,2\nc,3\nd,4,5\n")
    with duckdb.connect() as con, pytest.raises(ValueError, match="rejected"):
        ingest_u3_checkins(con, str(path), str(tmp_path))
    assert not (tmp_path / "health_checkins_u3.parquet").exists()


def test_equal_length_narratives_use_lexical_order(tmp_path, monkeypatch):
    from pipeline import build_scored

    monkeypatch.setattr(build_scored, "INPUT_DIR", str(tmp_path))
    monkeypatch.setattr(build_scored, "OUTPUT_DIR", str(tmp_path / "out"))
    pd.DataFrame({"REGISTRANT_CODE": ["a"] * 3, "text": ["zzzzz", "aaaaa", "0000"]}).to_parquet(tmp_path / "s.parquet")
    build_scored.main()
    assert pd.read_parquet(tmp_path / "out/s.parquet").text.tolist() == ["aaaaa"]


@pytest.mark.parametrize("bad", [np.nan, np.inf, None])
def test_controlled_regression_rejects_nonfinite_or_absorbed_predictors(bad):
    from pipeline.stats_utils import partial_correlation

    z = np.c_[np.ones(8), np.arange(8)]
    x = z[:, 1].copy()
    if bad is not None:
        x[0] = bad
    with pytest.raises(ValueError, match="finite" if bad is not None else "variation"):
        partial_correlation(x, x**0 + np.arange(8)**2, z, np.arange(8) // 2)


def test_sample_uses_package_extractor():
    from pipeline import step2_sample, step2_nlp

    assert step2_sample.normalize_result is step2_nlp.normalize_result


def test_concat_narrative_shards(tmp_path):
    """Use VSAFE_TEST_STAGING_DIR for a full release check, or tiny shards in CI."""
    from release.package_local_release import EXPECTED_SCORED_REDACTED_SHARDS

    live = os.environ.get("VSAFE_TEST_STAGING_DIR")
    root = Path(live) if live else bundle(tmp_path)
    shards = root / "tables" / "vsafe_free_text_scored_redacted"
    assert {p.name for p in shards.glob("*.parquet")} == set(EXPECTED_SCORED_REDACTED_SHARDS)
    files = [pq.ParquetFile(shards / name) for name in sorted(EXPECTED_SCORED_REDACTED_SHARDS)]
    combined = pa.concat_tables([f.read() for f in files])
    assert combined.num_rows == (7_096_111 if live else 13)
    for f in files:
        assert all(f.metadata.row_group(i).column(j).compression == "SNAPPY"
                   for i in range(f.num_row_groups) for j in range(f.metadata.num_columns))


def test_meddra_reject_in_first_file_preserves_previous_output(tmp_path):
    from pipeline.ingest_supplementary import ingest_meddra

    previous = tmp_path / "meddra_202109.parquet"
    pd.DataFrame({"code": ["previous"]}).to_parquet(previous)
    with zipfile.ZipFile(tmp_path / "vsafe_meddra_20210906.zip", "w") as archive:
        archive.writestr("a.csv", "code,age\na,1\nb,2\nc,3\nd,4,5\n")
        archive.writestr("b.csv", "code,age\ne,5\nf,6\n")
    with duckdb.connect() as con, pytest.raises(ValueError, match="rejected"):
        ingest_meddra(con, str(tmp_path), str(tmp_path))
    assert pd.read_parquet(previous).code.tolist() == ["previous"]
