"""Recount the call-center funnel and ZIP3 quality from the published tables."""

import argparse
import hashlib
import json
from pathlib import Path

import duckdb


# Source pins and byte diagnostics recorded at CSV conversion time.
SOURCES = {
    "foia_23_00926": {
        "url": "https://fcdcproductions.s3.us-east-2.amazonaws.com/vsafe-followup-call-center-data/vsafe_call_center_data_12142020_05212023_foia_23_00926.csv",
        "bytes": 315474708,
        "sha256": "7b0470d5fe5115ee3c8af4991c880df08b8c843deb7d31b54fc0d3aace6b4b29",
        "parser1_csv_cp1252_rows": 1606548,
        "parser2_pandas_cp1252_rows": 1606548,
        "non_utf8_diagnostics": {
            "non_utf8_lines": 15,
            "high_byte_counts": {
                "0xf1": 15
            }
        }
    },
    "foia_23_00925": {
        "url": "https://fcdcproductions.s3.us-east-2.amazonaws.com/vsafe-followup-call-center-data/vsafe_gdit_call_center_data_12142020_06182023_foia_23_00925.csv",
        "bytes": 224575410,
        "sha256": "a55bc48cd4021cec0248c7a8fc8583cc33cbe9091e7afa14027911ff7573a984",
        "parser1_csv_cp1252_rows": 1605019,
        "parser2_pandas_cp1252_rows": 1605019,
        "non_utf8_diagnostics": {
            "non_utf8_lines": 101081,
            "high_byte_counts": {
                "0x96": 101081
            }
        }
    }
}


def aggregate(con, sql, path):
    cur = con.execute(sql, [str(path)])
    return dict(zip([c[0] for c in cur.description], cur.fetchone()))


def report_counts(con, path):
    return aggregate(con, """
        SELECT count(*) total_rows, count(DISTINCT REGISTRANT_CODE) distinct_people,
               count(try_cast(AGE_AT_VX AS INTEGER)) numeric_age_rows,
               min(try_cast(AGE_AT_VX AS INTEGER)) min_age,
               max(try_cast(AGE_AT_VX AS INTEGER)) max_age,
               count(*) FILTER (WHERE NOT regexp_full_match(ZIP_CODE, '[0-9]{3}')) malformed_zip_rows,
               count(*) FILTER (WHERE regexp_full_match(ZIP_CODE, '[0-9]{1,2}')) short_numeric_zip_rows
        FROM read_parquet(?)
    """, path)


def funnel(con, path):
    result = aggregate(con, """
        WITH cases AS (
            SELECT *, nullif(trim(AllReportOutcomes),'') IS NULL AS blank,
                   AllReportOutcomes ILIKE '%Completed over the phone%' AS phone,
                   AllReportOutcomes ILIKE '%Not applicable%' AS na,
                   AllReportOutcomes ILIKE '%Does not wish%' AS declined,
                   AllReportOutcomes ILIKE '%prefers to complete VAERS report online%' AS online_referral,
                   AllReportOutcomes ILIKE '%voluntarily prior to GDIT%' AS prior_report
            FROM read_parquet(?)
        )
        SELECT count(*) total_cases, count(DISTINCT RegistrantCode) distinct_people,
            count(*) FILTER (WHERE list_sum([blank::INT, phone::INT, na::INT,
                (declined AND NOT na)::INT, online_referral::INT, prior_report::INT]) > 1) AS overlaps,
            count(*) FILTER (WHERE blank) blank_outcomes,
            count(*) FILTER (WHERE blank AND FinalOutcome='Unsuccessful') blank_unsucc,
            count(*) FILTER (WHERE blank AND FinalOutcome='priority 2/3') blank_prio,
            count(*) FILTER (WHERE blank AND FinalOutcome='Successful') blank_succ,
            count(*) FILTER (WHERE blank AND nullif(trim(Call1Date),'') IS NOT NULL) blank_with_call1date,
            count(*) FILTER (WHERE phone) phone_cases,
            count(DISTINCT RegistrantCode) FILTER (WHERE phone) phone_people,
            count(*) FILTER (WHERE online_referral) online_ref,
            count(*) FILTER (WHERE prior_report) self_prior,
            count(*) FILTER (WHERE na) not_applicable_all,
            count(*) FILTER (WHERE na AND declined) na_not_related_declined,
            count(*) FILTER (WHERE NOT na AND declined) declined_direct,
            count(*) FILTER (WHERE FinalOutcome='Successful') final_successful,
            count(*) FILTER (WHERE FinalOutcome='Unsuccessful') final_unsuccessful,
            count(*) FILTER (WHERE FinalOutcome='priority 2/3') final_priority23
        FROM cases
    """, path)
    if result.pop("overlaps"):
        raise ValueError("GDIT outcome predicates overlap")
    return result


def reconcile(con, tables):
    reports = tables / "vsafe_call_center_reports.parquet"
    gdit = tables / "vsafe_call_center_gdit.parquet"
    result = {"reports": report_counts(con, reports), "funnel": funnel(con, gdit)}
    for path in (reports, gdit):
        with path.open("rb") as stream:
            result[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--previous-tables", type=Path, help="Optional earlier UTF-8 conversion for comparison")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    con = duckdb.connect(config={"threads": 2})
    releases = {"new": reconcile(con, args.staging_dir / "tables")}
    if args.previous_tables:
        releases["old"] = reconcile(con, args.previous_tables)
    result = {"encoding": "cp1252", "sources": {
        "foia_23_00926": {
            **SOURCES["foia_23_00926"],
            "parquet_sha256": releases["new"]["vsafe_call_center_reports.parquet"],
            "old_vs_new": {label: row["reports"] for label, row in releases.items()},
        },
        "foia_23_00925": {
            **SOURCES["foia_23_00925"],
            "parquet_sha256": releases["new"]["vsafe_call_center_gdit.parquet"],
            "exact_funnel_old_vs_new": {label: row["funnel"] for label, row in releases.items()},
        },
    }}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
