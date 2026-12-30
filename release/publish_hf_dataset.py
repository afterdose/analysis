"""Validate the public dataset locally and optionally publish its approved files."""

import argparse
import json
import os
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from release.package_local_release import (
    APPROVED_HASHES,
    DATASET_ID,
    EXPECTED_SCORED_REDACTED_SHARDS,
    REDACTIONS,
    STAGING_DIR,
    TABLES,
    sha256_file,
    verify_manifest_against_approved_hashes,
)


def validate_target(repo_id: str) -> None:
    if repo_id != DATASET_ID:
        raise RuntimeError(f"Refusing retired or unapproved dataset target. Only {DATASET_ID} is supported.")


def validate_staging_against_manifest(
    staging_dir: str,
    approved_hashes_path: str | None = None,
    *, dry_run: bool = False,
) -> tuple[list[CommitOperationAdd], list[CommitOperationAdd]]:
    manifest_path = os.path.join(staging_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"REFUSING UPLOAD: manifest.json missing at {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    if manifest.get("dataset_id") != DATASET_ID:
        raise RuntimeError("Incorrect dataset identifier in manifest")

    # Required docs
    doc_ops: list[CommitOperationAdd] = []
    required_docs = [
        ("DATASET_CARD.md", os.path.join(staging_dir, "DATASET_CARD.md")),
        ("DATA_DICTIONARY.md", os.path.join(staging_dir, "DATA_DICTIONARY.md")),
        ("manifest.json", manifest_path),
        ("starter_queries.sql", os.path.join(staging_dir, "starter_queries.sql")),
        ("REDACTIONS.md", os.path.join(staging_dir, "REDACTIONS.md")),
    ]
    for repo_path, local_path in required_docs:
        if not os.path.isfile(local_path) or os.path.islink(local_path):
            raise FileNotFoundError(f"REFUSING UPLOAD: required doc missing at {local_path}")
        doc_ops.append(CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=local_path))

    declared_entries: list[tuple[str, int, str]] = []
    for t in manifest.get("tables", []):
        declared_entries.append((t["filename"], int(t["size_bytes"]), t["sha256"]))
    for st in manifest.get("sharded_tables", []):
        for sh in st.get("shards", []):
            declared_entries.append((sh["filename"], int(sh["size_bytes"]), sh["sha256"]))

    if not declared_entries:
        raise RuntimeError("REFUSING UPLOAD: manifest.json declares zero tables/shards!")

    # Enforce exact expected inventory (all 30 core tables + all 13 narrative shards) before publishing
    expected_files = (
        {f"tables/{name}.parquet" for name, _, _ in TABLES}
        | {f"tables/vsafe_free_text_scored_redacted/{sh}" for sh in EXPECTED_SCORED_REDACTED_SHARDS}
    )
    declared_files = {rel_path for rel_path, _, _ in declared_entries}
    missing_expected = sorted(expected_files - declared_files)
    extra_declared = sorted(declared_files - expected_files)
    if missing_expected:
        raise FileNotFoundError(
            f"REFUSING UPLOAD: manifest.json is missing {len(missing_expected)} required file(s): {missing_expected}"
        )
    if extra_declared:
        raise ValueError(
            f"REFUSING UPLOAD: manifest.json declares unexpected file(s): {extra_declared}"
        )

    if len(declared_entries) != 43 or len(declared_files) != 43:
        raise RuntimeError("Expected 43 distinct Parquets")
    root = Path(staging_dir)
    allowed = {"README.md", ".gitattributes"} | expected_files | {name for name, _ in required_docs}
    allowed_dirs = {"tables", "tables/vsafe_free_text_scored_redacted"}
    for folder in ("", *sorted(allowed_dirs)):
        for path in (root / folder).iterdir():
            relative = path.relative_to(root).as_posix()
            if dry_run and relative in {".cache", ".git"} and not path.is_symlink() and path.is_dir():
                continue
            if relative in allowed_dirs and path.is_dir():
                continue
            if relative not in allowed or not path.is_file():
                raise RuntimeError(f"Unexpected dataset entry: {relative}")
            if path.resolve().name == "bridge_a_linked_registrants.parquet":
                raise RuntimeError("Row-level Bridge A data is excluded")
    if approved_hashes_path is not None:
        verify_manifest_against_approved_hashes(manifest, approved_hashes_path)
    if (root / "REDACTIONS.md").read_bytes() != Path(REDACTIONS).read_bytes():
        raise RuntimeError("REDACTIONS.md does not match the dataset documentation")

    if (root / "starter_queries.sql").read_bytes() != Path(__file__).with_name("starter_queries.sql").read_bytes():
        raise RuntimeError("Starter SQL differs from the release")
    parquet_ops = []

    print(f"Validating {len(declared_entries)} manifest-declared Parquet files (size + SHA-256)...")
    for rel_path, expected_sz, expected_sha in declared_entries:
        full_p = os.path.join(staging_dir, rel_path)
        real_p = os.path.realpath(full_p)
        if not os.path.isfile(real_p):
            raise FileNotFoundError(f"REFUSING UPLOAD: manifest file missing on disk: {rel_path} ({real_p})")
        actual_sz = os.path.getsize(real_p)
        if actual_sz != expected_sz:
            raise RuntimeError(f"REFUSING UPLOAD: size mismatch for {rel_path} (expected {expected_sz}, got {actual_sz})")
        actual_sha = sha256_file(real_p)
        if actual_sha != expected_sha:
            raise RuntimeError(f"REFUSING UPLOAD: SHA-256 mismatch for {rel_path} (expected {expected_sha}, got {actual_sha})")

        op = CommitOperationAdd(path_in_repo=rel_path, path_or_fileobj=real_p)
        parquet_ops.append(op)

    shards = root / "tables" / "vsafe_free_text_scored_redacted"
    reference = None
    for name in sorted(EXPECTED_SCORED_REDACTED_SHARDS):
        schema = pq.read_schema(shards / name)
        if reference is not None and not schema.equals(reference, check_metadata=False):
            raise ValueError(f"Inconsistent narrative Arrow schema in {name}")
        reference = schema
    print(f"  Uniform Arrow schema across {len(EXPECTED_SCORED_REDACTED_SHARDS)} narrative shards.")
    print(f"  Manifest validation PASSED ({len(declared_entries)}/{len(declared_entries)} files verified).")
    if approved_hashes_path:
        print(f"  Approved hash check PASSED ({len(declared_entries)} files matched {os.path.basename(approved_hashes_path)}).")
    return doc_ops, parquet_ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-dir", default=STAGING_DIR)
    parser.add_argument("--repo-id", default=DATASET_ID)
    parser.add_argument("--dry-run", action="store_true", help="Verify locally without credentials or network access")
    args = parser.parse_args()
    validate_target(args.repo_id)
    docs, parquets = validate_staging_against_manifest(args.staging_dir, APPROVED_HASHES, dry_run=args.dry_run)
    operations = docs + parquets + [
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(Path(args.staging_dir) / "DATASET_CARD.md"))
    ]
    print(f"{DATASET_ID}: 43/43 SHA-256 matches, five required documents present, row-level Bridge A absent.")
    if args.dry_run:
        print("Dry run complete. No network requests or uploads.")
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        parser.error("Set HF_TOKEN to publish")
    api = HfApi(token=token)
    info = api.repo_info(repo_id=DATASET_ID, repo_type="dataset")
    validate_target(info.id)
    api.create_commit(
        repo_id=DATASET_ID, repo_type="dataset", parent_commit=info.sha,
        operations=operations, commit_message="Publish v-safe, VAERS and MZCR research tables",
    )


if __name__ == "__main__":
    main()
