"""
Regression tests for VAERS lot normalization, deduplication, serious-union logic,
and AESI clean consensus / VTE promotion.
"""

import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from batch.lot_analysis import build_lot_profile
from ingest.vaers_raw.ingest import (
    deduplicate_vaers_reports,
    extract_canonical_lot,
    lot_analysis,
    normalize_lot_string,
    normalize_vax_lots,
)
from pipeline.finalize_aesi_adjudication import (
    classify_vte_from_opus_reason,
    classify_vte_from_structured_target,
    valid_span,
    wilson_ci,
)


def test_novavax_and_pfizer_hyphen_lots_rescued():
    # Novavax canonical lot rescued
    norm = normalize_lot_string("Lot# 4302MF023")
    assert extract_canonical_lot(norm, "NOVAVAX") == "4302MF023"

    # Novavax NDC prefix rejected
    ndc_norm = normalize_lot_string("80631-0100-10")
    assert ndc_norm == ""
    assert extract_canonical_lot(ndc_norm, "NOVAVAX") is None

    # Hyphenated PFIZER-BIONTECH rescued
    pf_norm = normalize_lot_string("EN6201")
    assert extract_canonical_lot(pf_norm, "PFIZER-BIONTECH") == "EN6201"


def test_missing_and_junk_lots_return_none_never_empty_string():
    assert extract_canonical_lot("", "PFIZER\\BIONTECH") is None
    assert extract_canonical_lot(normalize_lot_string(None), "MODERNA") is None
    # 000000 must be excluded as junk even though Moderna has a 6-digit pattern
    assert extract_canonical_lot("000000", "MODERNA") is None


def test_vaers_patient_lot_dedup_and_serious_union():
    # Patient 1001 has TWO vax rows with the SAME lot EN6201, and BOTH died='Y' and hospital='Y'.
    # Old code counted 2 deaths, 2 hospitalizations, and serious_count = 4 on 1 report!
    vax = pd.DataFrame([
        {"VAERS_ID": 1001, "VAX_LOT": "EN6201", "VAX_MANU": "PFIZER-BIONTECH", "VAX_DOSE_SERIES": "1"},
        {"VAERS_ID": 1001, "VAX_LOT": "PFIZER EN6201", "VAX_MANU": "PFIZER\\BIONTECH", "VAX_DOSE_SERIES": "2"},
        {"VAERS_ID": 1002, "VAX_LOT": None, "VAX_MANU": "MODERNA", "VAX_DOSE_SERIES": "1"},
    ])
    main = pd.DataFrame([
        {
            "VAERS_ID": 1001, "DIED": "Y", "L_THREAT": "Y", "HOSPITAL": "Y", "DISABLE": "N",
            "ONSET_DATE": "02/01/2021", "RECVDATE": "02/05/2021", "VAX_DATE": "01/30/2021",
            "STATE": "MA", "AGE_YRS": 72.0, "SEX": "F", "SYMPTOM_TEXT": "test",
        },
        {
            "VAERS_ID": 1002, "DIED": "N", "L_THREAT": "N", "HOSPITAL": "N", "DISABLE": "N",
            "ONSET_DATE": "02/01/2021", "RECVDATE": "02/05/2021", "VAX_DATE": "01/30/2021",
            "STATE": "CA", "AGE_YRS": 40.0, "SEX": "M", "SYMPTOM_TEXT": "test2",
        },
    ])

    stats_df = lot_analysis({"vax": vax, "data": main})
    assert len(stats_df) == 1
    row = stats_df.iloc[0]
    assert row["VAX_LOT"] == "EN6201"
    assert row["total_reports"] == 1
    assert row["death_count"] == 1
    assert row["hospitalized_count"] == 1
    assert row["serious_count"] == 1  # Union, <= total_reports!
    assert row["n_raw_variants"] == 2

    norm_data = normalize_vax_lots({"vax": vax.copy(), "data": main})
    assert pd.isna(norm_data["vax"].loc[2, "VAX_LOT"])

    prof = build_lot_profile({"covid_vax": norm_data["vax"], "covid_data": main})
    assert len(prof) == 1
    prow = prof.iloc[0]
    assert prow["report_count"] == 1
    assert prow["deaths"] == 1
    assert prow["serious"] == 1


def test_aesi_vte_reclassify_classifiers():
    assert classify_vte_from_structured_target("pulmonary_embolism") == "pulmonary_embolism"
    assert classify_vte_from_structured_target("DVT in calf") == "deep_vein_thrombosis"
    assert classify_vte_from_structured_target("no PE or DVT") is None

    assert (
        classify_vte_from_opus_reason(
            "The only clots reported are in both lungs, which is a pulmonary embolism rather than this term."
        )
        == "pulmonary_embolism"
    )
    assert (
        classify_vte_from_opus_reason(
            "The writer calls a finger problem a blood clot, which is a cyst and not a pulmonary embolism."
        )
        is None
    )
    assert valid_span("Bell's palsy", "Diagnosed with Bell's Palsy at ER")
    lo, hi = wilson_ci(931, 1050)
    assert 0.86 < lo < 0.89 < hi < 0.91


def test_vaers_followup_union_preserves_serious_across_submissions():
    # Initial report records HOSPITAL='Y'; follow-up update has HOSPITAL='N', DIED='N'.
    # Unified per-VAERS_ID policy must collapse to 1 row AND retain HOSPITAL='Y' (any-submission union).
    df = pd.DataFrame([
        {"VAERS_ID": 5001, "RECVDATE": "02/01/2021", "DIED": None, "L_THREAT": None, "HOSPITAL": "Y", "DISABLE": None, "AGE_YRS": 60.0, "SEX": "F"},
        {"VAERS_ID": 5001, "RECVDATE": "03/15/2021", "DIED": None, "L_THREAT": None, "HOSPITAL": None, "DISABLE": None, "AGE_YRS": 61.0, "SEX": "F"},
        {"VAERS_ID": 5002, "RECVDATE": "02/02/2021", "DIED": None, "L_THREAT": None, "HOSPITAL": None, "DISABLE": None, "AGE_YRS": 40.0, "SEX": "M"},
    ])
    out = deduplicate_vaers_reports(df)
    assert len(out) == 2
    r1 = out[out["VAERS_ID"] == 5001].iloc[0]
    assert r1["HOSPITAL"] == "Y"
    assert r1["AGE_YRS"] == 61.0  # latest submission demographic kept


def test_dataset_manifest_validation_and_exact_13_shards(tmp_path):
    import hashlib
    import json
    import pytest
    from pathlib import Path
    from release.publish_hf_dataset import validate_target
    from release.package_local_release import (
        REDACTIONS,
        EXPECTED_SCORED_REDACTED_SHARDS,
        TABLES,
        validate_expected_shards,
    )
    from release.publish_hf_dataset import validate_staging_against_manifest

    # Build a complete 30-core-table + 13-shard fixture
    tables_dir = tmp_path / "tables"
    shards_dir = tables_dir / "vsafe_free_text_scored_redacted"
    shards_dir.mkdir(parents=True)
    payload = pd.DataFrame({"text": ["sample"]}).to_parquet(index=False)
    digest = hashlib.sha256(payload).hexdigest()

    (tmp_path / "DATASET_CARD.md").write_text("# card\n", encoding="utf-8")
    (tmp_path / "DATA_DICTIONARY.md").write_text("# dict\n", encoding="utf-8")

    (tmp_path / "REDACTIONS.md").write_bytes(Path(REDACTIONS).read_bytes())
    sql = Path(__file__).resolve().parents[1] / "release/starter_queries.sql"
    (tmp_path / sql.name).write_bytes(sql.read_bytes())
    table_entries = []
    for name, _, _ in TABLES:
        fp = tables_dir / f"{name}.parquet"
        fp.write_bytes(payload)
        table_entries.append({"name": name, "filename": f"tables/{name}.parquet", "size_bytes": len(payload), "sha256": digest})

    shard_entries = []
    for sh in EXPECTED_SCORED_REDACTED_SHARDS:
        sp = shards_dir / sh
        sp.write_bytes(payload)
        shard_entries.append({"filename": f"tables/vsafe_free_text_scored_redacted/{sh}", "size_bytes": len(payload), "sha256": digest})

    manifest = {
        "dataset_id": "afterdose/vsafe-vaers-mzcr",
        "tables": table_entries,
        "sharded_tables": [{"name": "vsafe_free_text_scored_redacted", "shards": shard_entries}],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # 1. Exact 30 core tables + 13 shards passes both packager shard validator and uploader manifest validator
    assert len(validate_expected_shards(str(shards_dir))) == 13
    docs, parquets = validate_staging_against_manifest(str(tmp_path))
    assert len(docs) == 5 and len(parquets) == len(TABLES) + 13

    # 2. Omitting 9th_interim.parquet (12 shards) MUST fail in BOTH packager and uploader validator
    (shards_dir / "9th_interim.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="9th_interim.parquet"):
        validate_expected_shards(str(shards_dir))

    manifest_12 = {
        "dataset_id": "afterdose/vsafe-vaers-mzcr",
        "tables": table_entries,
        "sharded_tables": [{
            "name": "vsafe_free_text_scored_redacted",
            "shards": [s for s in shard_entries if not s["filename"].endswith("9th_interim.parquet")],
        }],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest_12), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="9th_interim.parquet"):
        validate_staging_against_manifest(str(tmp_path))

    # Restore 9th_interim.parquet and manifest
    (shards_dir / "9th_interim.parquet").write_bytes(payload)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Unlisted row-level linkage or missing documentation prevents publication.
    crosswalk = tables_dir / "bridge_a_linked_registrants.parquet"
    crosswalk.write_bytes(payload)
    with pytest.raises(RuntimeError, match="Unexpected dataset entry"):
        validate_staging_against_manifest(str(tmp_path))
    crosswalk.unlink()
    (tmp_path / "REDACTIONS.md").unlink()
    with pytest.raises(FileNotFoundError, match="REDACTIONS.md"):
        validate_staging_against_manifest(str(tmp_path))
    (tmp_path / "REDACTIONS.md").write_bytes(Path(REDACTIONS).read_bytes())

    # 3. Corrupt hash -> must raise RuntimeError
    manifest_bad = json.loads(json.dumps(manifest))
    manifest_bad["tables"][0]["sha256"] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(manifest_bad), encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        validate_staging_against_manifest(str(tmp_path))

    # 4. Legacy unguarded uploaders must refuse execution
    root = Path(__file__).resolve().parents[1]
    assert not (root / "pipeline/push_to_hf.py").exists()
    assert not (root / "ingest/vaers_raw/push_to_hf.py").exists()
    with pytest.raises(RuntimeError, match="retired"):
        validate_target("afterdose/unapproved-target-a")
    with pytest.raises(RuntimeError, match="retired"):
        validate_target("afterdose/unapproved-target-b")


def test_cp1252_call_center_lossless_ingestion(tmp_path):
    """Verify cp1252 0x96 en-dash, 0xf1 Español, and RFC-4180 quoted commas are never silently dropped."""
    from pipeline.ingest_supplementary import _csv_cp1252_to_parquet

    gdit_csv = tmp_path / "gdit.csv"
    gdit_pq = tmp_path / "gdit.parquet"
    raw_bytes = (
        b"RegistrantCode,SurveyStaticID,Manufacturer,AllReportOutcomes\r\n"
        b"AAA-11111-11111,vsafe-14-day-dose1,Pfizer-BioNTech,Not applicable \x96 Participant does not believe\r\n"
        b'BBB-22222-22222,vsafe-7-day-dose1,Moderna,"Completed over the phone,Completed over the phone"\r\n'
        b"CCC-33333-33333,Pfizer-BioNTech,Espa\xf1ol,\r\n"
    )
    gdit_csv.write_bytes(raw_bytes)
    n, shifted = _csv_cp1252_to_parquet(str(gdit_csv), str(gdit_pq), add_gdit_norm=True)
    assert n == 3
    assert shifted == 1
    df = pd.read_parquet(gdit_pq)
    assert df.loc[0, "AllReportOutcomes"] == "Not applicable \u2013 Participant does not believe"
    assert df.loc[1, "AllReportOutcomes"] == "Completed over the phone,Completed over the phone"
    assert df.loc[2, "Manufacturer_CLEAN"] == "Pfizer-BioNTech"
    assert df.loc[2, "Language_SHIFTED"] == "Espa\u00f1ol"


def test_package_local_release_alternate_staging_dir_preserves_default(tmp_path, monkeypatch):
    """Packaging into --staging-dir must write every link/file there and never mutate STAGING_DIR."""
    import hashlib
    import json
    from release import package_local_release as plr
    from release.publish_hf_dataset import validate_staging_against_manifest

    # 1. Seed a sentinel default bundle
    default_dir = tmp_path / "default_bundle"
    default_tables = default_dir / "tables"
    default_tables.mkdir(parents=True)
    sentinel_file = default_tables / "vsafe_registrants.parquet"
    sentinel_payload = b"FROZEN_DEFAULT_SENTINEL"
    sentinel_file.write_bytes(sentinel_payload)
    sentinel_manifest = default_dir / "manifest.json"
    sentinel_manifest.write_text('{"sentinel": true}\n', encoding="utf-8")
    before_inventory = sorted(os.listdir(default_tables))
    before_hashes = {
        "sentinel": hashlib.sha256(sentinel_file.read_bytes()).hexdigest(),
        "manifest": hashlib.sha256(sentinel_manifest.read_bytes()).hexdigest(),
    }
    monkeypatch.setattr(plr, "STAGING_DIR", str(default_dir))

    # 2. Create real miniature source Parquets for all 30 core tables + 13 scored_redacted shards
    src_root = tmp_path / "src_parquets"
    src_root.mkdir()
    sample_df = pd.DataFrame({"id": [1, 2], "val": ["a", "b"]})
    custom_tables = []
    for name, _, desc in plr.TABLES:
        p = src_root / f"{name}.parquet"
        sample_df.to_parquet(p, index=False)
        custom_tables.append((name, str(p), desc))

    scored_src = src_root / "scored_redacted"
    scored_src.mkdir()
    for sh in plr.EXPECTED_SCORED_REDACTED_SHARDS:
        sample_df.to_parquet(scored_src / sh, index=False)

    # 3. Package into alternate directory
    alt_dir = tmp_path / "alt_bundle"
    manifest = plr.build_staging_bundle(
        staging_dir=str(alt_dir),
        bundle_name="alt_test_bundle",
        tables=custom_tables,
        scored_dir=str(scored_src),
    )

    # 4. Verify every manifest entry resolves inside alt_dir and passes SHA-256 + size validation
    assert manifest["bundle_name"] == "alt_test_bundle"
    docs, parquets = validate_staging_against_manifest(str(alt_dir))
    assert len(docs) == 5
    assert len(parquets) == len(plr.TABLES) + len(plr.EXPECTED_SCORED_REDACTED_SHARDS)
    for entry in manifest["tables"]:
        assert os.path.lexists(alt_dir / entry["filename"])
    assert os.path.lexists(alt_dir / "tables" / "vsafe_free_text_scored_redacted")

    # 5. Confirm default_dir retains its exact original inventory and SHA-256 hashes untouched
    assert sorted(os.listdir(default_tables)) == before_inventory
    assert hashlib.sha256(sentinel_file.read_bytes()).hexdigest() == before_hashes["sentinel"]
    assert hashlib.sha256(sentinel_manifest.read_bytes()).hexdigest() == before_hashes["manifest"]


def test_packaging_prefers_current_inputs_and_rejects_stale_hashes(tmp_path, monkeypatch):
    """With both v1 and v2 input roots on disk, documented packaging must pick v2 and reject v1 via approved hashes."""
    import json
    import pytest
    from release import package_local_release as plr
    from release.publish_hf_dataset import validate_staging_against_manifest

    def seed_data_root(root_path, tag: str):
        tables, scored_dir = plr.build_table_specs(str(root_path))
        df_base = pd.DataFrame({"id": [1, 2], "val": [f"common_{tag}", f"b_{tag}"]})
        df_common = pd.DataFrame({"id": [1, 2], "val": ["same_a", "same_b"]})
        for name, path, _ in tables:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # Only the 6 refreshed tables differ between v1 and v2 (mirroring real refresh)
            if name in {
                "vsafe_call_center_gdit",
                "vsafe_call_center_reports",
                "bridge_a_linkage_tiers_summary",
                "bridge_a_followup_quartile_summary",
                "bridge_a_partial_correlations_summary",
                "bridge_b_state_week_cells",
            }:
                df_base.to_parquet(path, index=False)
            else:
                df_common.to_parquet(path, index=False)
        os.makedirs(scored_dir, exist_ok=True)
        for sh in plr.EXPECTED_SCORED_REDACTED_SHARDS:
            df_common.to_parquet(os.path.join(scored_dir, sh), index=False)

    v1_root = tmp_path / "data_v1"
    v2_root = tmp_path / "work"
    seed_data_root(v1_root, "v1")
    seed_data_root(v2_root, "v2")

    monkeypatch.delenv("VSAFE_DATA_DIR", raising=False)
    monkeypatch.setattr(plr, "DATA_ROOT", str(v1_root))
    monkeypatch.setattr(plr, "RELEASE_DATA_DIR", str(tmp_path / "nonexistent_v3"))
    monkeypatch.setattr(plr, "WORK_DATA_DIR", str(v2_root))

    # 1. Build reference v2 bundle and lock its 43 hashes
    ref_v2_dir = tmp_path / "ref_v2"
    ref_manifest = plr.build_staging_bundle(staging_dir=str(ref_v2_dir), bundle_name="vsafe-vaers-mzcr")
    approved_lock = tmp_path / "approved_hashes.json"
    approved_lock.write_text(
        json.dumps({
            "tables": {t["filename"]: {"rows": t["rows"], "size_bytes": t["size_bytes"], "sha256": t["sha256"]} for t in ref_manifest["tables"]},
            "shards": {s["filename"]: {"rows": s["rows"], "size_bytes": s["size_bytes"], "sha256": s["sha256"]} for st in ref_manifest["sharded_tables"] for s in st["shards"]},
        }),
        encoding="utf-8",
    )

    # 2. Default resolution with BOTH v1 and v2 present MUST select v2 and pass approved hashes
    assert plr.resolve_data_root(None) == str(v2_root)
    alt_v2_dir = tmp_path / "alt_v2"
    plr.build_staging_bundle(
        staging_dir=str(alt_v2_dir),
        bundle_name="vsafe-vaers-mzcr",
        verify_hashes_path=str(approved_lock),
    )
    docs, parquets = validate_staging_against_manifest(str(alt_v2_dir), approved_hashes_path=str(approved_lock))
    assert len(docs) == 5 and len(parquets) == 43

    # 3. Explicitly pointing at stale v1 MUST fail approved-hash check AND never create stale_v1_dir
    stale_v1_dir = tmp_path / "stale_v1_attempt"
    with pytest.raises(RuntimeError, match="failed approved-hash check"):
        plr.build_staging_bundle(
            staging_dir=str(stale_v1_dir),
            bundle_name="vsafe-vaers-mzcr",
            data_dir=str(v1_root),
            verify_hashes_path=str(approved_lock),
        )
    assert not stale_v1_dir.exists()
    # Even if staged explicitly with verify_hashes_path=None, uploader MUST reject stale v1
    plr.build_staging_bundle(
        staging_dir=str(stale_v1_dir),
        bundle_name="vsafe-vaers-mzcr",
        data_dir=str(v1_root),
        verify_hashes_path=None,
    )
    with pytest.raises(RuntimeError, match="failed approved-hash check"):
        validate_staging_against_manifest(str(stale_v1_dir), approved_hashes_path=str(approved_lock))


def test_freetext_equal_length_tie_key_parity_and_tiebreak():
    """Verify length-only sort vs lexical tie-break preserve identical keys while differing predictably on equal-length ties."""
    df = pd.DataFrame([
        {"REGISTRANT_CODE": "R1", "SURVEY_STATIC_ID": "vsafe-1-6-daily-dose1", "STARTED_ON": "2021-03-01", "text": "severe chills"},
        {"REGISTRANT_CODE": "R1", "SURVEY_STATIC_ID": "vsafe-1-6-daily-dose1", "STARTED_ON": "2021-03-01", "text": "body weakness"},
        {"REGISTRANT_CODE": "R2", "SURVEY_STATIC_ID": "vsafe-1-6-daily-dose1", "STARTED_ON": "2021-03-02", "text": "short"},
        {"REGISTRANT_CODE": "R2", "SURVEY_STATIC_ID": "vsafe-1-6-daily-dose1", "STARTED_ON": "2021-03-02", "text": "longer narrative text"},
    ])
    key = ["REGISTRANT_CODE", "SURVEY_STATIC_ID", "STARTED_ON"]
    # Historical build_scored.py rule: length descending only (preserves input order on equal-length tie -> "severe chills")
    hist = (
        df.assign(_len=df["text"].str.len())
        .sort_values("_len", ascending=False, kind="mergesort")
        .drop_duplicates(subset=key, keep="first")
    )
    # Comparator rule: length descending + lexical ascending tie-break ("body weakness" < "severe chills")
    comp = (
        df.assign(_len=df["text"].str.len())
        .sort_values(["_len", "text"], ascending=[False, True], kind="mergesort")
        .drop_duplicates(subset=key, keep="first")
    )
    assert len(hist) == len(comp) == 2
    assert set(map(tuple, hist[key].to_numpy())) == set(map(tuple, comp[key].to_numpy()))
    # R2 (strictly longer) matches identically; R1 (equal-length tie, len=13) selects the alternate lexical candidate
    assert hist.set_index("REGISTRANT_CODE").loc["R2", "text"] == comp.set_index("REGISTRANT_CODE").loc["R2", "text"]
    assert hist.set_index("REGISTRANT_CODE").loc["R1", "text"] == "severe chills"
    assert comp.set_index("REGISTRANT_CODE").loc["R1", "text"] == "body weakness"


def test_atomic_rebuild_preserves_existing_approved_destination_and_fail_closed_lockfile(tmp_path, monkeypatch):
    """
    1. A failed rebuild with stale inputs into an ALREADY-APPROVED destination must NOT
       overwrite any symlink or manifest in that destination; the destination must still
       pass approved-hash validation afterward.
    2. A missing lockfile must fail closed (FileNotFoundError) in both packager and uploader.
    """
    import hashlib
    import json
    import pytest
    from release import package_local_release as plr
    from release import publish_hf_dataset as pbh

    def seed_data_root(root_path, tag: str):
        tables, scored_dir = plr.build_table_specs(str(root_path))
        df_var = pd.DataFrame({"id": [1, 2], "val": [f"v_{tag}", f"w_{tag}"]})
        df_same = pd.DataFrame({"id": [1, 2], "val": ["same_a", "same_b"]})
        for name, path, _ in tables:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            (df_var if name in {"vsafe_call_center_gdit", "vsafe_call_center_reports"} else df_same).to_parquet(
                path, index=False
            )
        os.makedirs(scored_dir, exist_ok=True)
        for sh in plr.EXPECTED_SCORED_REDACTED_SHARDS:
            df_same.to_parquet(os.path.join(scored_dir, sh), index=False)

    v1_root = tmp_path / "data_v1"
    v2_root = tmp_path / "data_v2"
    seed_data_root(v1_root, "v1")
    seed_data_root(v2_root, "v2")

    # 1. Build a valid approved destination from v2
    dest_dir = tmp_path / "approved_dest"
    m_v2 = plr.build_staging_bundle(staging_dir=str(dest_dir), bundle_name="vsafe-vaers-mzcr", data_dir=str(v2_root))
    lock_file = tmp_path / "approved_hashes.json"
    lock_file.write_text(
        json.dumps({
            "tables": {t["filename"]: {"rows": t["rows"], "size_bytes": t["size_bytes"], "sha256": t["sha256"]} for t in m_v2["tables"]},
            "shards": {s["filename"]: {"rows": s["rows"], "size_bytes": s["size_bytes"], "sha256": s["sha256"]} for st in m_v2["sharded_tables"] for s in st["shards"]},
        }),
        encoding="utf-8",
    )
    orig_manifest_sha = hashlib.sha256((dest_dir / "manifest.json").read_bytes()).hexdigest()
    orig_gdit_target = os.readlink(dest_dir / "tables" / "vsafe_call_center_gdit.parquet")

    # 2. Attempt stale v1 rebuild INTO THE SAME approved destination -> MUST fail AND preserve destination intact
    with pytest.raises(RuntimeError, match="failed approved-hash check"):
        plr.build_staging_bundle(
            staging_dir=str(dest_dir),
            bundle_name="vsafe-vaers-mzcr",
            data_dir=str(v1_root),
            verify_hashes_path=str(lock_file),
        )
    assert hashlib.sha256((dest_dir / "manifest.json").read_bytes()).hexdigest() == orig_manifest_sha
    assert os.readlink(dest_dir / "tables" / "vsafe_call_center_gdit.parquet") == orig_gdit_target
    # Destination must still pass full uploader + approved-hash verification
    pbh.validate_staging_against_manifest(str(dest_dir), approved_hashes_path=str(lock_file))
    # No leftover candidate temp dirs beside dest_dir
    leftovers = [p for p in os.listdir(tmp_path) if p.startswith(".approved_dest.cand_")]
    assert leftovers == []

    # 3. Missing lockfile must fail closed in BOTH packager and uploader (no silent bypass)
    missing_lock = str(tmp_path / "does_not_exist.json")
    with pytest.raises(FileNotFoundError, match="Approved hash lockfile missing"):
        plr.build_staging_bundle(
            staging_dir=str(tmp_path / "fresh_dest"),
            bundle_name="vsafe-vaers-mzcr",
            data_dir=str(v2_root),
            verify_hashes_path=missing_lock,
        )
    assert not (tmp_path / "fresh_dest").exists()
    with pytest.raises(FileNotFoundError, match="Approved hash lockfile missing"):
        pbh.validate_staging_against_manifest(str(dest_dir), approved_hashes_path=missing_lock)

    # Confirm CLI defaults fail closed when APPROVED_HASHES does not exist
    monkeypatch.setattr(plr, "APPROVED_HASHES", missing_lock)
    monkeypatch.setattr(pbh, "APPROVED_HASHES", missing_lock)
    monkeypatch.setattr(sys, "argv", ["package_local_release.py", "--staging-dir", str(tmp_path / "cli_dest"), "--data-dir", str(v2_root)])
    with pytest.raises(FileNotFoundError, match="Approved hash lockfile missing"):
        plr.main()


def test_strict_excel_serial_equivalence_rejects_false_positives():
    """Strict Excel serial equivalence must convert serials and compare full surrounding text."""
    from pipeline.reconcile_freetext_24_01322 import strict_excel_serial_equiv

    # Unrelated prose containing a number + unrelated timestamp MUST be rejected
    assert strict_excel_serial_equiv("3 mild symptoms", "unrelated event at 12:00:00") is False
    # Changed surrounding prose MUST be rejected even with valid date conversion
    assert strict_excel_serial_equiv("fever 44332 mild", "chills 2021-05-16 00:00:00 mild") is False
    # Wrong date for serial MUST be rejected
    assert strict_excel_serial_equiv("44332", "2021-05-17 00:00:00") is False
    # Exact Excel serial date, time fraction, and embedded serial with identical surrounding text MUST pass
    assert strict_excel_serial_equiv("44332", "2021-05-16 00:00:00") is True
    assert strict_excel_serial_equiv("0.5", "12:00:00") is True
    assert strict_excel_serial_equiv("fever 44332 mild", "fever 2021-05-16 00:00:00 mild") is True


def test_packager_refuses_unrelated_nonempty_dir_and_restores_on_keyboard_interrupt(tmp_path, monkeypatch):
    """Packager must never overwrite an unrelated nonempty directory and must restore on KeyboardInterrupt."""
    import shutil
    import pytest
    from release import package_local_release as plr

    # Seed minimal valid v2 data root
    v2_root = tmp_path / "data_v2"
    tables, scored_dir = plr.build_table_specs(str(v2_root))
    sample_df = pd.DataFrame({"id": [1, 2], "val": ["a", "b"]})
    for _, path, _ in tables:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        sample_df.to_parquet(path, index=False)
    os.makedirs(scored_dir, exist_ok=True)
    for sh in plr.EXPECTED_SCORED_REDACTED_SHARDS:
        sample_df.to_parquet(os.path.join(scored_dir, sh), index=False)

    # 1. Ordinary nonempty directory with an unrelated file MUST be refused untouched
    unrelated_dir = tmp_path / "unrelated_work"
    unrelated_dir.mkdir()
    unrelated_file = unrelated_dir / "notes.txt"
    unrelated_file.write_text("do not delete me\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="REFUSING TO REPLACE unrecognized nonempty directory"):
        plr.build_staging_bundle(staging_dir=str(unrelated_dir), data_dir=str(v2_root))
    assert unrelated_file.read_text(encoding="utf-8") == "do not delete me\n"

    # 2. Valid recognized staging bundle CAN be safely replaced (atomic renameat2 exchange on Linux)
    valid_dest = tmp_path / "valid_bundle"
    plr.build_staging_bundle(staging_dir=str(valid_dest), data_dir=str(v2_root))
    plr.build_staging_bundle(staging_dir=str(valid_dest), data_dir=str(v2_root))
    assert (valid_dest / "manifest.json").is_file()

    # 3. Adding an unexpected file inside an otherwise valid bundle MUST also refuse replacement
    stray = valid_dest / "stray_notes.txt"
    stray.write_text("keep\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="REFUSING TO REPLACE unrecognized nonempty directory"):
        plr.build_staging_bundle(staging_dir=str(valid_dest), data_dir=str(v2_root))
    assert stray.read_text(encoding="utf-8") == "keep\n"
    stray.unlink()

    # 3b. Replacing vsafe_free_text_scored_redacted symlink with a materialized directory holding
    #     an extra file (e.g., review-notes.txt) or nested subdirectory MUST be refused & preserved
    scored_entry = valid_dest / "tables" / "vsafe_free_text_scored_redacted"
    orig_scored_target = os.readlink(scored_entry)
    scored_entry.unlink()
    scored_entry.mkdir()
    for sh in plr.EXPECTED_SCORED_REDACTED_SHARDS:
        os.symlink(os.path.join(orig_scored_target, sh), scored_entry / sh)
    nested_note = scored_entry / "review-notes.txt"
    nested_note.write_text("important audit note\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unexpected files in tables/vsafe_free_text_scored_redacted/"):
        plr.build_staging_bundle(staging_dir=str(valid_dest), data_dir=str(v2_root))
    assert nested_note.read_text(encoding="utf-8") == "important audit note\n"
    nested_note.unlink()

    # 3c. A subdirectory masquerading as a shard filename inside the materialized dir MUST also be refused
    fake_shard_dir = scored_entry / "1st_interim.parquet"
    fake_shard_dir.unlink()
    fake_shard_dir.mkdir()
    (fake_shard_dir / "hidden.txt").write_text("hidden\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="non-file entry inside tables/vsafe_free_text_scored_redacted/"):
        plr.build_staging_bundle(staging_dir=str(valid_dest), data_dir=str(v2_root))
    assert (fake_shard_dir / "hidden.txt").read_text(encoding="utf-8") == "hidden\n"
    shutil.rmtree(fake_shard_dir)
    os.symlink(os.path.join(orig_scored_target, "1st_interim.parquet"), scored_entry / "1st_interim.parquet")

    # 3d. A clean materialized shard directory (exact 13 shards, no stray files) CAN be cleanly replaced
    plr.build_staging_bundle(staging_dir=str(valid_dest), data_dir=str(v2_root))
    assert os.path.islink(valid_dest / "tables" / "vsafe_free_text_scored_redacted")

    # 4. Fallback promotion path must restore original directory even on KeyboardInterrupt (BaseException)
    monkeypatch.setattr(plr, "_linux_renameat2_exchange", lambda s, d: False)
    real_rename = os.rename
    calls = {"n": 0}

    def interrupt_on_second_rename(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("simulated ctrl-c mid-swap")
        return real_rename(src, dst)

    monkeypatch.setattr(os, "rename", interrupt_on_second_rename)
    cand = tmp_path / "cand_interrupt"
    cand.mkdir()
    (cand / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(KeyboardInterrupt):
        plr._promote_candidate_dir(str(cand), str(valid_dest))
    # Original destination must be restored intact!
    assert (valid_dest / "manifest.json").is_file()
    assert not [p for p in os.listdir(tmp_path) if p.startswith(".valid_bundle.prev_")]


def test_cached_workbook_provenance_requires_matching_parquet_and_xlsx_pins():
    """Cached xlsx_pin_verified must only carry forward when BOTH Parquet and current XLSX pins match."""
    from pipeline.reconcile_freetext_24_01322 import resolve_cached_xlsx_provenance

    sidecar = {
        "parquet_bytes_observed": 12345,
        "parquet_sha256_observed": "a" * 64,
        "xlsx_bytes_observed": 99999,
        "xlsx_sha256_observed": "b" * 64,
        "xlsx_pin_verified": True,
        "retrieved_utc": "2026-12-05T00:00:00+00:00",
    }
    # Exact match on Parquet + XLSX pins -> carries forward
    matched = resolve_cached_xlsx_provenance(sidecar, 12345, "a" * 64, 99999, "b" * 64)
    assert matched is not None and matched["xlsx_pin_verified"] is True
    # Mismatched Parquet SHA-256 -> MUST NOT carry forward
    assert resolve_cached_xlsx_provenance(sidecar, 12345, "c" * 64, 99999, "b" * 64) is None
    # Mismatched Parquet byte size -> MUST NOT carry forward
    assert resolve_cached_xlsx_provenance(sidecar, 12346, "a" * 64, 99999, "b" * 64) is None
    # Mismatched current XLSX SHA-256 pin -> MUST NOT carry forward
    assert resolve_cached_xlsx_provenance(sidecar, 12345, "a" * 64, 99999, "d" * 64) is None
    # Mismatched current XLSX byte-size pin -> MUST NOT carry forward
    assert resolve_cached_xlsx_provenance(sidecar, 12345, "a" * 64, 99998, "b" * 64) is None
    # False xlsx_pin_verified -> MUST NOT carry forward
    bad_flag = dict(sidecar, xlsx_pin_verified=False)
    assert resolve_cached_xlsx_provenance(bad_flag, 12345, "a" * 64, 99999, "b" * 64) is None
    # Missing sidecar -> None
    assert resolve_cached_xlsx_provenance(None, 12345, "a" * 64, 99999, "b" * 64) is None


def test_vaers_covid19_and_covid19_2_filter_and_prefilter_inventory():
    """Ingester must census all VAX_TYPEs, retain COVID19 + COVID19-2, and exclude co-administered non-COVID vaccines."""
    from ingest.vaers_raw.ingest import COVID_VAX_TYPES, filter_covid_vaccines, inventory_vax_types

    assert COVID_VAX_TYPES == ("COVID19", "COVID19-2")
    vax = pd.DataFrame([
        {"VAERS_ID": 1, "VAX_TYPE": "COVID19", "VAX_MANU": "PFIZER\\BIONTECH", "VAX_LOT": "EK9231", "ORDER": 1},
        {"VAERS_ID": 1, "VAX_TYPE": "FLU4", "VAX_MANU": "SANOFI PASTEUR", "VAX_LOT": "FLU999", "ORDER": 1},
        {"VAERS_ID": 2, "VAX_TYPE": "COVID19-2", "VAX_MANU": "MODERNA", "VAX_LOT": "AS7147B", "ORDER": 1},
        {"VAERS_ID": 3, "VAX_TYPE": "COVID19", "VAX_MANU": "PFIZER\\BIONTECH", "VAX_LOT": "EL0140", "ORDER": 1},
        {"VAERS_ID": 3, "VAX_TYPE": "COVID19-2", "VAX_MANU": "PFIZER\\BIONTECH", "VAX_LOT": "GH9693", "ORDER": 2},
        {"VAERS_ID": 4, "VAX_TYPE": "VARZOS", "VAX_MANU": "GLAXOSMITHKLINE", "VAX_LOT": "SHING1", "ORDER": 1},
    ])
    data_df = pd.DataFrame([
        {"VAERS_ID": 1, "ORDER": 1, "SPLTTYPE": "vsafe"},
        {"VAERS_ID": 2, "ORDER": 1, "SPLTTYPE": "vsafe"},
        {"VAERS_ID": 3, "ORDER": 1, "SPLTTYPE": "vsafe"},
        {"VAERS_ID": 3, "ORDER": 2, "SPLTTYPE": ""},
        {"VAERS_ID": 4, "ORDER": 1, "SPLTTYPE": "vsafe"},
    ])
    sym_df = pd.DataFrame([
        {"VAERS_ID": 1, "ORDER": 1, "SYMPTOM1": "Pyrexia"},
        {"VAERS_ID": 2, "ORDER": 1, "SYMPTOM1": "Fatigue"},
        {"VAERS_ID": 3, "ORDER": 1, "SYMPTOM1": "Headache"},
        {"VAERS_ID": 4, "ORDER": 1, "SYMPTOM1": "Rash"},
    ])

    inv = inventory_vax_types(vax)
    assert inv["total_vax_rows"] == 6
    assert inv["n_distinct_vax_types"] == 4
    assert inv["covid19_distinct_vaers_ids"] == 2
    assert inv["covid19_2_distinct_vaers_ids"] == 2
    assert inv["covid19_and_covid19_2_overlap_ids"] == 1
    assert inv["covid19_or_covid19_2_union_ids"] == 3

    filtered = filter_covid_vaccines({"data": data_df, "vax": vax, "symptoms": sym_df})
    assert set(filtered["vax"]["VAX_TYPE"]) == {"COVID19", "COVID19-2"}
    assert "FLU4" not in set(filtered["vax"]["VAX_TYPE"])
    assert "VARZOS" not in set(filtered["vax"]["VAX_TYPE"])
    assert len(filtered["vax"]) == 4
    assert set(filtered["data"]["VAERS_ID"]) == {1, 2, 3}
    assert len(filtered["data"]) == 4  # preserves both ORDER=1 and ORDER=2 for VAERS_ID=3
    assert set(filtered["symptoms"]["VAERS_ID"]) == {1, 2, 3}


def test_frozen_vaers_and_staging_guards_and_dynamic_card(tmp_path, monkeypatch):
    """
    - Ingest & lot_analysis must refuse to overwrite frozen v1/v2 VAERS baseline directories.
    - Packager must refuse frozen v1/v2 staging dirs and incompatible v2 lockfiles by default.
    - Staged DATASET_CARD.md / DATA_DICTIONARY.md must reflect actual staged VAERS row counts.
    """
    import pytest
    from ingest.vaers_raw import ingest as vaers_ingest
    from release import package_local_release as plr

    fake_state = tmp_path / "state"
    frozen_vaers = fake_state / "data" / "vaers" / "processed"
    frozen_vaers.mkdir(parents=True)
    monkeypatch.setattr(vaers_ingest, "STATE_ROOT", str(fake_state))
    monkeypatch.setattr(plr, "STATE_ROOT", str(fake_state))

    with pytest.raises(RuntimeError, match="REFUSING TO OVERWRITE FROZEN VAERS BASELINE DIRECTORY"):
        vaers_ingest.guard_frozen_output_dir(str(frozen_vaers))
    # Isolated dir is allowed
    vaers_ingest.guard_frozen_output_dir(str(tmp_path / "isolated_v3" / "vaers" / "processed"))

    # Frozen staging dir must be refused by default
    staging = fake_state / "release_staging"
    staging.mkdir()
    frozen_v2_stage = staging / "baseline_reference"
    frozen_v2_stage.symlink_to(staging / "snapshot_private", target_is_directory=True)
    with pytest.raises(RuntimeError, match="REFUSING TO OVERWRITE FROZEN STAGING BUNDLE"):
        plr._guard_frozen_staging_dir(str(frozen_v2_stage))

    # The earlier COVID19-only snapshot is incompatible with the expanded cohort.
    old_lock = tmp_path / "baseline.json"
    old_lock.write_text('{"tables":{"tables/vaers_covid_data.parquet":{"rows":1019289}}}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="REFUSING INCOMPATIBLE VERSION"):
        plr._validate_version_compatibility(str(old_lock), "vsafe-vaers-mzcr")

    # Dynamic DATASET_CARD.md must report actual staged VAERS row count, never a hardcoded v3 count
    v_root = tmp_path / "mini_data"
    tables, scored_dir = plr.build_table_specs(str(v_root))
    sample_df = pd.DataFrame({"id": [1, 2], "val": ["a", "b"]})
    for name, path, _ in tables:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if name == "vaers_covid_data":
            pd.DataFrame({"VAERS_ID": [10, 11, 12], "ORDER": [1, 1, 1]}).to_parquet(path, index=False)
        elif name == "vaers_covid_vax":
            pd.DataFrame({"VAERS_ID": [10, 11, 12], "VAX_TYPE": ["COVID19", "COVID19", "COVID19"]}).to_parquet(path, index=False)
        else:
            sample_df.to_parquet(path, index=False)
    os.makedirs(scored_dir, exist_ok=True)
    for sh in plr.EXPECTED_SCORED_REDACTED_SHARDS:
        sample_df.to_parquet(os.path.join(scored_dir, sh), index=False)

    out_stage = tmp_path / "staged_mini"
    plr.build_staging_bundle(staging_dir=str(out_stage), data_dir=str(v_root))
    card_txt = (out_stage / "DATASET_CARD.md").read_text(encoding="utf-8")
    assert "1,061,454" not in card_txt
    assert "`3` submission rows across `3` distinct `VAERS_ID`s" in card_txt


def test_reconcile_vaers_refresh_fails_closed_on_bad_evidence(tmp_path):
    """
    reconcile_vaers_refresh must fail closed on:
      (a) mismatched source ZIP SHA-256 in vaers_source_manifest.json,
      (b) tampered pre-filter VAX_TYPE inventory (e.g. 999 types),
      (c) missing v2 or v3 bridge summary inputs.
    """
    import hashlib
    import zipfile
    import pytest
    from pipeline import reconcile_vaers_refresh as rvr

    # Build 7 tiny valid annual ZIPs + matching source manifest
    zdir = tmp_path / "vaers_zips"
    zdir.mkdir()
    files_meta = []
    for yr in rvr.EXPECTED_YEARS:
        fn = f"{yr}VAERSData.zip"
        zp = zdir / fn
        members = {}
        with zipfile.ZipFile(zp, "w") as zf:
            for kind, body in [
                ("DATA", "VAERS_ID,SPLTTYPE,ORDER,DIED,HOSPITAL,L_THREAT,DISABLE\n1,vsafe,1,,,,\n"),
                ("SYMPTOMS", "VAERS_ID,SYMPTOM1,ORDER\n1,Pyrexia,1\n"),
                ("VAX", "VAERS_ID,VAX_TYPE,ORDER\n1,COVID19,1\n"),
            ]:
                mname = f"{yr}VAERS{kind}.csv"
                zf.writestr(mname, body)
                members[mname] = {"uncompressed_bytes": len(body.encode("utf-8"))}
        raw = zp.read_bytes()
        files_meta.append({
            "year": yr,
            "filename": fn,
            "size_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "members": members,
        })
    good_manifest = {"files": files_meta}
    # Valid manifest passes
    rvr.verify_source_manifest_against_zips(str(zdir), good_manifest)

    # (a) Tampered 2020 SHA-256 MUST fail closed
    bad_files = [dict(x) for x in files_meta]
    bad_files[0]["sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="Source manifest verification failed for 2020VAERSData.zip"):
        rvr.verify_source_manifest_against_zips(str(zdir), {"files": bad_files})

    # (b) Tampered pre-filter inventory declaring 999 vaccine types MUST fail closed
    live_inv = {
        "total_vax_rows": 7,
        "total_distinct_vaers_ids": 1,
        "n_distinct_vax_types": 1,
        "covid19_distinct_vaers_ids": 1,
        "covid19_2_distinct_vaers_ids": 0,
        "covid19_and_covid19_2_overlap_ids": 0,
        "covid19_or_covid19_2_union_ids": 1,
        "vax_types": [{"vax_type": "COVID19", "rows": 7, "distinct_vaers_ids": 1}],
    }
    rvr.validate_inventory_against_live(dict(live_inv), live_inv)
    tampered_inv = dict(live_inv, n_distinct_vax_types=999)
    with pytest.raises(RuntimeError, match="Pre-filter VAX_TYPE inventory mismatch"):
        rvr.validate_inventory_against_live(tampered_inv, live_inv)

    # (c) Missing v2 bridge directory MUST fail closed
    with pytest.raises(FileNotFoundError, match="REFUSING INCOMPLETE CERTIFICATION: missing v2 bridge input"):
        rvr.load_required_bridge_inputs(str(tmp_path / "missing_v2"), str(tmp_path / "missing_v3"))


def test_publisher_only_accepts_the_public_dataset():
    import pytest
    from release.publish_hf_dataset import validate_target

    validate_target("afterdose/vsafe-vaers-mzcr")
    with pytest.raises(RuntimeError, match="unapproved"):
        validate_target("afterdose/unapproved-staging")
