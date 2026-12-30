"""Publish aggregate counts for the locally held redaction map."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import VSAFE_PROC_DIR

PLACEHOLDERS = frozenset({
    "XXX-XXX-XXXX", "[DATE]", "[DOB]", "[FIRST NAME]", "[NAME]",
    "[REDACTED EMAIL]", "[STREET ADDRESS]", "[TIME]",
    "[PRESCRIPTION REFERENCE]", "[APPEAL REFERENCE]",
})


def main():
    with open(os.path.join(VSAFE_PROC_DIR, "pii_redactions.json")) as f:
        config = json.load(f)

    scoped = config["scoped_redactions"]

    # Count by replacement type
    type_counts = {}
    for row_data in scoped.values():
        for pattern, replacement in row_data["patterns"].items():
            if replacement not in PLACEHOLDERS:
                raise ValueError("Unknown placeholder category")
            type_counts.setdefault(replacement, {"patterns": 0, "rows": set()})
            type_counts[replacement]["patterns"] += 1

    # Count unique rows per type (a row may have multiple types)
    for text_hash, row_data in scoped.items():
        for replacement in set(row_data["patterns"].values()):
            type_counts[replacement]["rows"].add(text_hash)

    manifest = {
        "description": "PII redaction audit manifest — no original text stored",
        "total_rows_redacted": len(scoped),
        "total_pattern_row_pairs": sum(len(v["patterns"]) for v in scoped.values()),
        "by_category": {
            repl: {"patterns": data["patterns"], "rows": len(data["rows"])}
            for repl, data in sorted(type_counts.items())
        },
    }

    out_path = os.path.join(os.path.dirname(__file__), "pii_audit_manifest.json")
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Manifest: {manifest['total_rows_redacted']} rows, "
          f"{manifest['total_pattern_row_pairs']} pattern-row pairs")
    print(f"\nBy category:")
    for repl, data in manifest["by_category"].items():
        print(f"  {repl:25s}  {data['patterns']:>3} patterns  {data['rows']:>3} rows")


if __name__ == "__main__":
    main()
