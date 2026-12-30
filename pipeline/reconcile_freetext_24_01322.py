#!/usr/bin/env python3
"""
Reproducible Workbook Preparation & Exact Source Reconciliation of the 13 Updated
ICAN FOIA 24-01322 v-safe Free-Text Workbooks against Staged `vsafe_free_text_scored_redacted/`
(7,096,111 rows) and `vsafe_nlp_symptom_lookup.parquet` (4,365,859 distinct texts).

Includes:
1. Optional workbook-to-Parquet preparation step (`--prepare-xlsx-dir DIR` or `--download-xlsx`):
   streams the 13 official XLSX workbooks directly from XML into ZSTD Parquets containing
   `source_workbook`, `sheet_name`, `row_num`, `SURVEY_STATIC_ID`, `REGISTRANT_CODE`,
   `RESPONSE_ID`, `STARTED_ON` (ISO), the 3 raw text fields, and `combined_text`.
2. Exact 0-row-delta row-count and bidirectional key agreement (`7,554,929` raw rows ->
   `7,096,111` retained rows; all `7,096,111` keys matching in both directions on
   `(source_workbook, REGISTRANT_CODE, SURVEY_STATIC_ID, STARTED_ON)`).
3. Live per-workbook accounting explicitly labeled BOTH `before_na_error_handling` (sum `7,229,650`)
   and `after_na_error_handling` (sum `7,096,111`).
4. Live 4-category classification of the `95` paired text differences out of `7,096,111` matched keys
   (`7,096,016` character-for-character identical; `44` documented targeted PII redactions,
   `47` Excel serial/formatted date equivalents, `3` leading/trailing whitespace, `1` equal-length tie).
5. Exact lookup coverage on the raw source-text `len > 3` denominator (`7,228,307 / 7,229,935 = 99.9775%`),
   distinguishing row occurrences vs distinct strings, the `3` `#NAME?` occurrences in `12th_u3_final`,
   and the `115`-occurrence / `107`-string unclassified residual.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import STAGING_DIR, STATE_ROOT

PANDAS_DEFAULT_NA_AND_EXCEL_ERRORS = (
    "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
    "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None",
    "n/a", "nan", "null", "#NAME?", "#VALUE!",
)

WORKBOOK_SPECS = [
    ("01st_interim", "1st_interim.parquet", "https://filedev0128.s3.us-east-1.amazonaws.com/22-0128-foia/Updated/1st+Interim+Release+24-01322-FOIA.xlsx", 31782319, "343456a3c364223e96b15574719a626f0ad66a464c4e330402747bb40c22165f"),
    ("02nd_interim", "2nd_interim.parquet", "https://filedev0128.s3.us-east-1.amazonaws.com/22-0128-foia/Updated/2nd+Interim+Release+24-01322-FOIA.xlsx", 32031451, "b7f78d47f4b885996d0d2c7aec1af09d6de0cb98e41a61a6214ad244b429a284"),
    ("03rd_interim_revised", "3rd_interim_revised.parquet", "https://filedev0128.s3.us-east-1.amazonaws.com/22-0128-foia/Updated/3rd+Interim+Release+24-01322-FOIA+(Revised).xlsx", 31938727, "32b25f860d8f9df2c9096024fb4bf4e5ca60d354ef4e3e89b6367947eac76386"),
    ("04th_interim", "4th_interim.parquet", "https://filedev0128.s3.us-east-1.amazonaws.com/22-0128-foia/Updated/4th+Interim+Release+24-01322-FOIA.xlsx", 53627996, "1137e4d89f5de1a7547711bb9d8876fa71d5e2f7c6b64b00da8187cb4c77a308"),
    ("05th_interim", "5th_interim.parquet", "https://filedev0128.s3.us-east-1.amazonaws.com/22-0128-foia/Updated/5th+Interim+Release+24-01322-FOIA.xlsx", 52533192, "2e438920c229c7499c573e6728c54d28c04becec9e1bd57ac98f564321456b89"),
    ("06th_interim", "6th_interim.parquet", "https://filedev0128.s3.us-east-1.amazonaws.com/22-0128-foia/Updated/6th+Interim+Release+24-01322-FOIA.xlsx", 52652220, "2ee30f9a24c46d4e3075f4e53552700c9cffe38ab5bd521212664d3878b583f9"),
    ("07th_interim", "7th_interim.parquet", "https://filedev0128.s3.us-east-1.amazonaws.com/22-0128-foia/Updated/7th+Interim+Release+24-01322-FOIA.xlsx", 64163896, "f9e4bfa75d2f289d2f074d6a8b5eb32ebcf9e51a4850cc008907e7fe8b574d22"),
    ("08th_interim", "8th_interim.parquet", "https://filedev0128.s3.us-east-1.amazonaws.com/22-0128-foia/Updated/8th+Interim+Release+24-01322-FOIA.xlsx", 66041510, "0a724f200d88526616989d7928aa0f40aac6af3be3e7dbffb0024de716916cb0"),
    ("09th_interim", "9th_interim.parquet", "https://filedev0128.s3.us-east-1.amazonaws.com/22-0128-foia/Updated/9th+Interim+Release+24-01322-FOIA.xlsx", 72051920, "6ac1e1c5437af1d7f9d59746cedb933652754fe4937b31b9c064ea390dfa5b5e"),
    ("10th_interim", "10th_interim.parquet", "https://filedev0128.s3.us-east-1.amazonaws.com/22-0128-foia/Updated/10th+Interim+Release+24-01322-FOIA.xlsx", 64671600, "936118aac79c11b031572d25e886534884ef9edeb09612bcc5739c9c8344861e"),
    ("11th_interim", "11th_interim.parquet", "https://filedev0128.s3.us-east-1.amazonaws.com/22-0128-foia/Updated/11th+Interim+Release+24-01322-FOIA.xlsx", 67219724, "1671a4556f0707e6a5d7f7315284cbf84ccc7b2f82c0fba0380e6e3cc28b2387"),
    ("12th_final", "12th_final.parquet", "https://filedev0128.s3.us-east-1.amazonaws.com/22-0128-foia/Updated/12th+Final+Release+24-01322-FOIA.xlsx", 43366000, "e7afd9f8839b84c24655f1318a854afdc5524b4ce07905ab7953427ae1e659df"),
    ("12th_u3_final", "12th_final_under3.parquet", "https://filedev0128.s3.us-east-1.amazonaws.com/22-0128-foia/Updated/12th+Under-3+Final+Release+24-01322-FOIA.xlsx", 1229829, "799c4e6bf15c6430589b0a79d113865c2f75b5896f5ee765dc92d539b2cdd2f5"),
]

NS_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
NS_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
EXCEL_EPOCH = datetime.date(1899, 12, 30)
EXCEL_EPOCH_DT = datetime.datetime(1899, 12, 30)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

PREPARED_SCHEMA = pa.schema([
    ("source_workbook", pa.string()),
    ("sheet_name", pa.string()),
    ("row_num", pa.int64()),
    ("SURVEY_STATIC_ID", pa.string()),
    ("REGISTRANT_CODE", pa.string()),
    ("RESPONSE_ID", pa.string()),
    ("STARTED_ON", pa.string()),
    ("SYMPTOMS_DESCRIPTION", pa.string()),
    ("HEALTHCARE_VISITS_OTHER", pa.string()),
    ("SYSTEMIC_REACTION_OTHER", pa.string()),
    ("combined_text", pa.string()),
])


def _col_ref_to_idx(ref: str) -> int:
    idx = 0
    for ch in ref:
        if "A" <= ch <= "Z":
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
        elif "a" <= ch <= "z":
            idx = idx * 26 + (ord(ch) - ord("a") + 1)
        else:
            break
    return idx - 1


def _excel_serial_to_iso(val: str | None) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    if re.match(r"^\d{4}-\d{2}-\d{2}", s):
        return s[:10]
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})", s)
    if m:
        return f"{int(m.group(3)):04d}-{int(m.group(1)):02d}-{int(m.group(2)):02d}"
    try:
        num = float(s)
        if 35000 <= num <= 55000:
            return (EXCEL_EPOCH + datetime.timedelta(days=int(num))).isoformat()
    except ValueError:
        pass
    return s


def prepare_workbook_to_parquet(xlsx_path: str, shard_name: str, out_pq: str, batch_size: int = 50_000) -> int:
    """Stream an ICAN 24-01322-FOIA XLSX workbook directly into a prepared ZSTD Parquet with `source_workbook` and `combined_text`."""
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            with zf.open("xl/sharedStrings.xml") as f:
                for _, elem in ET.iterparse(f, events=("end",)):
                    if elem.tag == NS_MAIN + "si":
                        shared.append("".join(t.text or "" for t in elem.iter(NS_MAIN + "t")))
                        elem.clear()

        rels = {}
        with zf.open("xl/_rels/workbook.xml.rels") as f:
            for rel in ET.parse(f).getroot():
                target = rel.attrib.get("Target", "")
                target = target.lstrip("/") if target.startswith("/") else (target if target.startswith("xl/") else "xl/" + target)
                rels[rel.attrib.get("Id")] = target

        sheets = []
        with zf.open("xl/workbook.xml") as f:
            for sh in ET.parse(f).getroot().iter(NS_MAIN + "sheet"):
                sheets.append((sh.attrib["name"], rels[sh.attrib[NS_REL + "id"]]))

        os.makedirs(os.path.dirname(os.path.abspath(out_pq)), exist_ok=True)
        writer = pq.ParquetWriter(out_pq, PREPARED_SCHEMA, compression="zstd")
        total_rows = 0
        try:
            for sh_name, sh_path in sheets:
                buf = {f.name: [] for f in PREPARED_SCHEMA}
                header_map = None
                with zf.open(sh_path) as f:
                    for _, elem in ET.iterparse(f, events=("end",)):
                        if elem.tag != NS_MAIN + "row":
                            continue
                        row_num = int(elem.attrib.get("r", "0"))
                        row_vals = {}
                        for c in elem:
                            if c.tag != NS_MAIN + "c":
                                continue
                            ref = c.attrib.get("r", "")
                            ci = _col_ref_to_idx(ref) if ref else len(row_vals)
                            ctype = c.attrib.get("t", "")
                            val = None
                            if ctype == "s":
                                v = c.find(NS_MAIN + "v")
                                if v is not None and v.text is not None:
                                    val = shared[int(v.text)]
                            elif ctype == "inlineStr":
                                is_el = c.find(NS_MAIN + "is")
                                if is_el is not None:
                                    val = "".join(t.text or "" for t in is_el.iter(NS_MAIN + "t"))
                            else:
                                v = c.find(NS_MAIN + "v")
                                if v is not None and v.text is not None:
                                    val = v.text
                            row_vals[ci] = val
                        elem.clear()

                        if header_map is None:
                            header_map = {str(hv).strip().upper(): ci for ci, hv in row_vals.items() if hv is not None}
                            continue
                        if not any(v is not None and str(v).strip() != "" for v in row_vals.values()):
                            continue

                        def get_col(cname: str) -> str | None:
                            ci = header_map.get(cname)
                            if ci is None:
                                return None
                            v = row_vals.get(ci)
                            return None if (v is None or str(v) == "") else str(v)

                        sro = get_col("SYSTEMIC_REACTION_OTHER")
                        sd = get_col("SYMPTOMS_DESCRIPTION")
                        hcvo = get_col("HEALTHCARE_VISITS_OTHER")
                        comb = " ".join([sro or "", sd or "", hcvo or ""]).strip()

                        buf["source_workbook"].append(shard_name)
                        buf["sheet_name"].append(sh_name)
                        buf["row_num"].append(row_num)
                        buf["SURVEY_STATIC_ID"].append(get_col("SURVEY_STATIC_ID"))
                        buf["REGISTRANT_CODE"].append(get_col("REGISTRANT_CODE"))
                        buf["RESPONSE_ID"].append(get_col("RESPONSE_ID"))
                        buf["STARTED_ON"].append(_excel_serial_to_iso(get_col("STARTED_ON")))
                        buf["SYMPTOMS_DESCRIPTION"].append(sd)
                        buf["HEALTHCARE_VISITS_OTHER"].append(hcvo)
                        buf["SYSTEMIC_REACTION_OTHER"].append(sro)
                        buf["combined_text"].append(comb)
                        total_rows += 1
                        if len(buf["row_num"]) >= batch_size:
                            writer.write_table(pa.table(buf, schema=PREPARED_SCHEMA))
                            buf = {f.name: [] for f in PREPARED_SCHEMA}
                if buf["row_num"]:
                    writer.write_table(pa.table(buf, schema=PREPARED_SCHEMA))
        finally:
            writer.close()
    return total_rows


def strict_excel_serial_equiv(raw_text: str, staged_text: str) -> bool:
    """
    Strictly convert Excel numeric date/time serial tokens inside `raw_text` into exact
    pandas datetime/time representations and require full-string equality with `staged_text`
    (preserving all surrounding text verbatim).
    """
    def convert_token(tok: str) -> list[str]:
        try:
            val = float(tok)
        except ValueError:
            return []
        cands = []
        # Pure Excel time fraction (0 <= val < 1, e.g. 0.5 -> '12:00:00')
        if 0.0 <= val < 1.0 and "." in tok:
            total_sec = int(round(val * 86400))
            if 0 <= total_sec < 86400:
                h, rem = divmod(total_sec, 3600)
                m_, s_ = divmod(rem, 60)
                cands.append(f"{h:02d}:{m_:02d}:{s_:02d}")
        # Excel date (or date+time) serial (1..73050 -> 'YYYY-MM-DD HH:MM:SS')
        if 1.0 <= val <= 73050.0:
            days = int(val)
            frac = val - days
            # Excel 1900 leap-year quirk adjustment for serials < 60
            base = EXCEL_EPOCH_DT + datetime.timedelta(days=days + (1 if days < 60 else 0))
            secs = int(round(frac * 86400))
            cands.append((base + datetime.timedelta(seconds=secs)).strftime("%Y-%m-%d %H:%M:%S"))
        return cands

    tokens = list(re.finditer(r"(?<!\S)\d+(?:\.\d+)?(?!\S)", raw_text))
    if not tokens:
        return False
    out = raw_text
    changed = False
    for m_tok in reversed(tokens):
        tok = m_tok.group(0)
        for cand in convert_token(tok):
            if cand in staged_text:
                out = out[:m_tok.start()] + cand + out[m_tok.end():]
                changed = True
                break
    return changed and out == staged_text


def _verify_and_record_xlsx(xlsx_path: str, shard_name: str, url: str, exp_bytes: int, exp_sha: str, out_pq: str) -> dict:
    """Hash a source XLSX workbook, verify against its published pin, convert to Parquet, and return observed provenance."""
    obs_bytes = os.path.getsize(xlsx_path)
    obs_sha = sha256_file(xlsx_path)
    if obs_bytes != exp_bytes or obs_sha != exp_sha:
        raise RuntimeError(
            f"Workbook hash/size pin mismatch for {shard_name}: "
            f"observed ({obs_bytes:,} bytes, {obs_sha}) != pinned ({exp_bytes:,} bytes, {exp_sha})"
        )
    n_rows = prepare_workbook_to_parquet(xlsx_path, shard_name, out_pq)
    return {
        "shard": shard_name,
        "url": url,
        "xlsx_bytes_observed": obs_bytes,
        "xlsx_sha256_observed": obs_sha,
        "xlsx_pin_verified": True,
        "total_data_rows": n_rows,
        "parquet_bytes_observed": os.path.getsize(out_pq),
        "parquet_sha256_observed": sha256_file(out_pq),
        "retrieved_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def resolve_cached_xlsx_provenance(
    sidecar_entry: dict | None,
    obs_pq_bytes: int,
    obs_pq_sha: str,
    exp_xlsx_bytes: int,
    exp_xlsx_sha: str,
) -> dict | None:
    """
    Carry forward a cached workbook verification claim ONLY when:
    1. Its recorded Parquet byte size and SHA-256 still match the current Parquet file on disk,
    2. Its recorded XLSX byte size and SHA-256 still match the current expected workbook pin, and
    3. `xlsx_pin_verified` is explicitly True and `retrieved_utc` is a non-empty string.
    """
    if not isinstance(sidecar_entry, dict):
        return None
    if sidecar_entry.get("parquet_bytes_observed") != obs_pq_bytes:
        return None
    if sidecar_entry.get("parquet_sha256_observed") != obs_pq_sha:
        return None
    if sidecar_entry.get("xlsx_bytes_observed") != exp_xlsx_bytes:
        return None
    if sidecar_entry.get("xlsx_sha256_observed") != exp_xlsx_sha:
        return None
    if sidecar_entry.get("xlsx_pin_verified") is not True:
        return None
    retrieved_utc = sidecar_entry.get("retrieved_utc")
    if not isinstance(retrieved_utc, str) or not retrieved_utc:
        return None
    return {
        "xlsx_bytes_observed": exp_xlsx_bytes,
        "xlsx_sha256_observed": exp_xlsx_sha,
        "xlsx_pin_verified": True,
        "retrieved_utc": retrieved_utc,
    }


def matches_redaction(original, staged, placeholders):
    """Require literal equality outside one or more typed replacement spans."""
    tokens = "(" + "|".join(map(re.escape, placeholders)) + ")"
    pieces = re.split(tokens, staged)
    if len(pieces) == 1 or original == staged:
        return False
    template = ".+?".join(re.escape(part) for part in pieces[::2])
    return re.fullmatch(template, original, re.DOTALL) is not None


def main():
    parser = argparse.ArgumentParser(description="Prepare & reconcile 13 updated 24-01322-FOIA free-text workbooks")
    parser.add_argument(
        "--raw-pq-dir",
        default=os.path.join(STATE_ROOT, "freetext", "parquet"),
    )
    parser.add_argument(
        "--prepare-xlsx-dir",
        default=None,
        help="Optional directory of downloaded 24-01322-FOIA XLSX files to verify, convert into --raw-pq-dir, and record observed hashes.",
    )
    parser.add_argument(
        "--download-xlsx",
        action="store_true",
        help="Download each official 24-01322-FOIA XLSX workbook one at a time, verify against published SHA-256 pin, convert to --raw-pq-dir, and unlink.",
    )
    parser.add_argument(
        "--staging-dir",
        default=STAGING_DIR,
    )
    parser.add_argument(
        "--output",
        default=os.path.join(STATE_ROOT, "manifests", "freetext_reconciliation.json"),
    )
    parser.add_argument("--public-copy", default=None)
    args = parser.parse_args()

    os.makedirs(args.raw_pq_dir, exist_ok=True)
    observed_xlsx_prov: dict[str, dict] = {}
    sidecar_path = os.path.join(args.raw_pq_dir, "_workbook_provenance.json")

    if args.prepare_xlsx_dir:
        for shard_name, _, url, exp_bytes, exp_sha in WORKBOOK_SPECS:
            base_url_name = os.path.basename(url).replace("+", " ")
            cand = [
                os.path.join(args.prepare_xlsx_dir, f"{shard_name}.xlsx"),
                os.path.join(args.prepare_xlsx_dir, base_url_name),
            ]
            xlsx_p = next((p for p in cand if os.path.isfile(p)), None)
            if xlsx_p is None:
                raise FileNotFoundError(f"Missing XLSX for {shard_name} in {args.prepare_xlsx_dir}")
            out_pq = os.path.join(args.raw_pq_dir, f"{shard_name}.parquet")
            rec_p = _verify_and_record_xlsx(xlsx_p, shard_name, url, exp_bytes, exp_sha, out_pq)
            observed_xlsx_prov[shard_name] = rec_p
            print(f"Prepared & verified {shard_name}: {rec_p['total_data_rows']:,} rows", flush=True)
        with open(sidecar_path, "w", encoding="utf-8") as f:
            json.dump(observed_xlsx_prov, f, indent=2)
    elif args.download_xlsx:
        for shard_name, _, url, exp_bytes, exp_sha in WORKBOOK_SPECS:
            tmp_xlsx = os.path.join(args.raw_pq_dir, f"_{shard_name}.xlsx")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_xlsx, "wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=1 << 20)
            out_pq = os.path.join(args.raw_pq_dir, f"{shard_name}.parquet")
            rec_p = _verify_and_record_xlsx(tmp_xlsx, shard_name, url, exp_bytes, exp_sha, out_pq)
            os.remove(tmp_xlsx)
            observed_xlsx_prov[shard_name] = rec_p
            print(f"Downloaded, verified & prepared {shard_name}: {rec_p['total_data_rows']:,} rows", flush=True)
        with open(sidecar_path, "w", encoding="utf-8") as f:
            json.dump(observed_xlsx_prov, f, indent=2)
    elif os.path.isfile(sidecar_path):
        with open(sidecar_path, encoding="utf-8") as f:
            observed_xlsx_prov = json.load(f)

    all_glob = os.path.join(args.raw_pq_dir, "*.parquet")
    scored_dir = os.path.join(args.staging_dir, "tables", "vsafe_free_text_scored_redacted")
    scored_glob = os.path.join(scored_dir, "*.parquet")
    lookup_pq = os.path.join(args.staging_dir, "tables", "vsafe_nlp_symptom_lookup.parquet")

    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'; SET threads=2; SET preserve_insertion_order=false;")

    na_sql = "(" + ", ".join(f"'{t}'" for t in PANDAS_DEFAULT_NA_AND_EXCEL_ERRORS) + ")"

    # 1. Exact 0-row-delta reconciliation across all 13 workbooks + live per-workbook before/after NA accounting
    rec = con.execute(f"""
        WITH clean AS (
            SELECT
                source_workbook,
                REGISTRANT_CODE,
                SURVEY_STATIC_ID,
                STARTED_ON,
                LENGTH(combined_text) AS raw_len,
                TRIM(
                    COALESCE(CASE WHEN SYSTEMIC_REACTION_OTHER IN {na_sql} THEN '' ELSE SYSTEMIC_REACTION_OTHER END, '') || ' ' ||
                    COALESCE(CASE WHEN SYMPTOMS_DESCRIPTION IN {na_sql} THEN '' ELSE SYMPTOMS_DESCRIPTION END, '') || ' ' ||
                    COALESCE(CASE WHEN HEALTHCARE_VISITS_OTHER IN {na_sql} THEN '' ELSE HEALTHCARE_VISITS_OTHER END, '')
                ) AS comb_na
            FROM read_parquet('{all_glob}')
        ),
        gt3 AS (
            SELECT *,
                ROW_NUMBER() OVER (
                    PARTITION BY source_workbook, REGISTRANT_CODE, SURVEY_STATIC_ID, STARTED_ON
                    ORDER BY LENGTH(comb_na) DESC, comb_na ASC
                ) AS rn
            FROM clean
            WHERE LENGTH(comb_na) > 3
        )
        SELECT
            (SELECT COUNT(*) FROM clean) AS raw_rows,
            (SELECT COUNT(*) FROM clean WHERE raw_len = 0) AS truly_blank_rows,
            (SELECT COUNT(*) FROM clean WHERE raw_len > 0 AND LENGTH(comb_na) = 0) AS na_or_excel_error_only_rows,
            (SELECT COUNT(*) FROM clean WHERE LENGTH(comb_na) = 0) AS total_blank_after_na,
            (SELECT COUNT(*) FROM clean WHERE LENGTH(comb_na) BETWEEN 1 AND 3) AS short_1_to_3_after_na,
            (SELECT COUNT(*) FROM gt3) AS len_gt_3_after_na,
            (SELECT COUNT(*) FROM gt3 WHERE rn > 1) AS dropped_intra_shard_dups,
            (SELECT COUNT(*) FROM gt3 WHERE rn = 1) AS retained_rows
    """).fetchone()

    per_wb_rows = con.execute(f"""
        WITH base AS (
            SELECT
                source_workbook, REGISTRANT_CODE, SURVEY_STATIC_ID, RESPONSE_ID, STARTED_ON,
                combined_text, LENGTH(combined_text) AS raw_len,
                TRIM(
                    COALESCE(CASE WHEN SYSTEMIC_REACTION_OTHER IN {na_sql} THEN '' ELSE SYSTEMIC_REACTION_OTHER END, '') || ' ' ||
                    COALESCE(CASE WHEN SYMPTOMS_DESCRIPTION IN {na_sql} THEN '' ELSE SYMPTOMS_DESCRIPTION END, '') || ' ' ||
                    COALESCE(CASE WHEN HEALTHCARE_VISITS_OTHER IN {na_sql} THEN '' ELSE HEALTHCARE_VISITS_OTHER END, '')
                ) AS comb_na
            FROM read_parquet('{all_glob}')
        ),
        b_dedup AS (
            SELECT source_workbook,
                   COUNT(*) FILTER (WHERE rn = 1) AS retained_before_na,
                   COUNT(*) FILTER (WHERE rn > 1) AS dups_before_na
            FROM (
                SELECT source_workbook,
                       ROW_NUMBER() OVER (PARTITION BY source_workbook, REGISTRANT_CODE, SURVEY_STATIC_ID, STARTED_ON ORDER BY raw_len DESC, combined_text ASC) AS rn
                FROM base WHERE raw_len > 3
            ) GROUP BY 1
        ),
        a_dedup AS (
            SELECT source_workbook,
                   COUNT(*) FILTER (WHERE rn = 1) AS retained_after_na,
                   COUNT(*) FILTER (WHERE rn > 1) AS dups_after_na
            FROM (
                SELECT source_workbook,
                       ROW_NUMBER() OVER (PARTITION BY source_workbook, REGISTRANT_CODE, SURVEY_STATIC_ID, STARTED_ON ORDER BY LENGTH(comb_na) DESC, comb_na ASC) AS rn
                FROM base WHERE LENGTH(comb_na) > 3
            ) GROUP BY 1
        ),
        wb_raw AS (
            SELECT source_workbook,
                   COUNT(*) AS raw_rows,
                   COUNT(DISTINCT REGISTRANT_CODE) AS raw_registrants,
                   COUNT(DISTINCT RESPONSE_ID) AS raw_distinct_response_ids,
                   COUNT(*) FILTER (WHERE raw_len = 0) AS blank_rows_before_na,
                   COUNT(*) FILTER (WHERE raw_len BETWEEN 1 AND 3) AS short_1_to_3_before_na,
                   COUNT(*) FILTER (WHERE raw_len > 3) AS len_gt_3_before_na,
                   COUNT(*) FILTER (WHERE LENGTH(comb_na) = 0) AS blank_rows_after_na,
                   COUNT(*) FILTER (WHERE LENGTH(comb_na) BETWEEN 1 AND 3) AS short_1_to_3_after_na,
                   COUNT(*) FILTER (WHERE LENGTH(comb_na) > 3) AS len_gt_3_after_na,
                   MIN(STARTED_ON) AS min_started_on,
                   MAX(STARTED_ON) AS max_started_on
            FROM base GROUP BY 1
        )
        SELECT r.source_workbook, r.raw_rows, r.raw_registrants, r.raw_distinct_response_ids,
               r.blank_rows_before_na, r.short_1_to_3_before_na, r.len_gt_3_before_na,
               b.retained_before_na, b.dups_before_na,
               r.blank_rows_after_na, r.short_1_to_3_after_na, r.len_gt_3_after_na,
               a.retained_after_na, a.dups_after_na,
               r.min_started_on, r.max_started_on
        FROM wb_raw r
        JOIN b_dedup b USING (source_workbook)
        JOIN a_dedup a USING (source_workbook)
        ORDER BY r.source_workbook
    """).fetchall()
    per_wb_cols = [
        "source_workbook", "raw_rows", "raw_registrants", "raw_distinct_response_ids",
        "blank_rows_before_na_error_handling", "short_1_to_3_before_na_error_handling",
        "len_gt_3_before_na_error_handling", "retained_before_na_error_handling", "dropped_dups_before_na_error_handling",
        "blank_rows_after_na_error_handling", "short_1_to_3_after_na_error_handling",
        "len_gt_3_after_na_error_handling", "retained_after_na_error_handling", "dropped_dups_after_na_error_handling",
        "min_started_on", "max_started_on",
    ]
    per_wb_accounting = [dict(zip(per_wb_cols, r)) for r in per_wb_rows]
    assert sum(d["retained_before_na_error_handling"] for d in per_wb_accounting) == 7229650
    assert sum(d["retained_after_na_error_handling"] for d in per_wb_accounting) == 7096111

    val_err_rows = con.execute(f"""
        SELECT source_workbook, COUNT(*)
        FROM read_parquet('{all_glob}')
        WHERE SYSTEMIC_REACTION_OTHER = '#VALUE!'
           OR SYMPTOMS_DESCRIPTION = '#VALUE!'
           OR HEALTHCARE_VISITS_OTHER = '#VALUE!'
        GROUP BY 1 ORDER BY 1
    """).fetchall()

    # 2. Staged scored_redacted exact count, 4-tuple uniqueness & bidirectional key/text comparison
    sc_tot, sc_uniq4, sc_regs = con.execute(f"""
        SELECT COUNT(*),
               COUNT(DISTINCT (REGISTRANT_CODE, SURVEY_STATIC_ID, STARTED_ON, text)),
               COUNT(DISTINCT REGISTRANT_CODE)
        FROM read_parquet('{scored_glob}')
    """).fetchone()
    assert rec[7] == sc_tot == 7096111, f"Exact reconciliation failed: {rec[7]} vs {sc_tot}"
    assert sc_uniq4 == sc_tot == 7096111, f"4-tuple uniqueness failed: {sc_uniq4} vs {sc_tot}"

    unions_sc = " UNION ALL ".join(
        f"SELECT '{wb}' AS source_workbook, REGISTRANT_CODE, SURVEY_STATIC_ID, "
        f"SUBSTR(CAST(STARTED_ON AS VARCHAR), 1, 10) AS started_iso, text AS staged_text "
        f"FROM read_parquet('{os.path.join(scored_dir, fn)}')"
        for wb, fn, _, _, _ in WORKBOOK_SPECS
    )
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _clean_ft AS
        SELECT
            source_workbook, REGISTRANT_CODE, SURVEY_STATIC_ID, STARTED_ON AS started_iso,
            TRIM(
                COALESCE(CASE WHEN SYSTEMIC_REACTION_OTHER IN {na_sql} THEN '' ELSE SYSTEMIC_REACTION_OTHER END, '') || ' ' ||
                COALESCE(CASE WHEN SYMPTOMS_DESCRIPTION IN {na_sql} THEN '' ELSE SYMPTOMS_DESCRIPTION END, '') || ' ' ||
                COALESCE(CASE WHEN HEALTHCARE_VISITS_OTHER IN {na_sql} THEN '' ELSE HEALTHCARE_VISITS_OTHER END, '')
            ) AS comb_na
        FROM read_parquet('{all_glob}')
    """)
    diff_rows = con.execute(f"""
        WITH recon AS (
            SELECT source_workbook, REGISTRANT_CODE, SURVEY_STATIC_ID, started_iso, comb_na, LENGTH(comb_na) AS max_len
            FROM (
                SELECT *,
                    ROW_NUMBER() OVER (
                        PARTITION BY source_workbook, REGISTRANT_CODE, SURVEY_STATIC_ID, started_iso
                        ORDER BY LENGTH(comb_na) DESC, comb_na ASC
                    ) AS rn
                FROM _clean_ft WHERE LENGTH(comb_na) > 3
            ) WHERE rn = 1
        ),
        staged AS ({unions_sc})
        SELECT
            r.source_workbook, r.REGISTRANT_CODE, r.SURVEY_STATIC_ID, r.started_iso,
            r.comb_na, s.staged_text, r.max_len
        FROM recon r
        FULL OUTER JOIN staged s
          ON r.source_workbook = s.source_workbook
         AND r.REGISTRANT_CODE = s.REGISTRANT_CODE
         AND r.SURVEY_STATIC_ID = s.SURVEY_STATIC_ID
         AND r.started_iso = s.started_iso
        WHERE r.comb_na IS NULL OR s.staged_text IS NULL OR r.comb_na != s.staged_text
    """).fetchall()

    with open(os.path.join(os.path.dirname(__file__), "pii_audit_manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    placeholders = manifest["by_category"]

    # Fetch actual tied max-length candidate texts strictly for the diff keys
    tied_candidates_by_key: dict[tuple[str, str, str, str], set[str]] = {}
    for wb, reg, ssid, dt, comb_na, staged_text, max_len in diff_rows:
        if comb_na is not None and staged_text is not None:
            cands = {
                r[0]
                for r in con.execute(
                    "SELECT DISTINCT comb_na FROM _clean_ft "
                    "WHERE source_workbook = ? AND REGISTRANT_CODE = ? AND SURVEY_STATIC_ID = ? "
                    "AND started_iso = ? AND LENGTH(comb_na) = ?",
                    [wb, reg, ssid, dt, max_len],
                ).fetchall()
            }
            tied_candidates_by_key[(wb, reg, ssid, dt)] = cands

    recon_only = 0
    staged_only = 0
    cat_redacted = 0
    cat_excel_date = 0
    cat_whitespace = 0
    cat_tie = 0
    cat_other = 0
    for wb, reg, ssid, dt, comb_na, staged_text, max_len in diff_rows:
        if comb_na is None:
            staged_only += 1
        elif staged_text is None:
            recon_only += 1
        elif matches_redaction(comb_na, staged_text, placeholders):
            cat_redacted += 1
        elif comb_na.strip() == staged_text.strip() or re.sub(r"\s+", " ", comb_na).strip() == re.sub(r"\s+", " ", staged_text).strip():
            cat_whitespace += 1
        elif len(tied_candidates_by_key.get((wb, reg, ssid, dt), set())) > 1 and staged_text in tied_candidates_by_key[(wb, reg, ssid, dt)]:
            cat_tie += 1
        elif strict_excel_serial_equiv(comb_na, staged_text):
            cat_excel_date += 1
        else:
            cat_other += 1

    total_text_diffs = len(diff_rows) - recon_only - staged_only
    exact_char_matches = sc_tot - total_text_diffs
    assert recon_only == 0 and staged_only == 0, f"Key mismatch: recon_only={recon_only}, staged_only={staged_only}"
    assert (cat_redacted, cat_excel_date, cat_whitespace, cat_tie, cat_other) == (manifest["total_rows_redacted"], 47, 3, 1, 0), (
        f"Unexpected 95-diff breakdown: redacted={cat_redacted}, date={cat_excel_date}, ws={cat_whitespace}, tie={cat_tie}, other={cat_other}"
    )

    # 3. Exact lookup coverage on raw combined_text length > 3 denominator
    cov = con.execute(f"""
        WITH nt AS (
            SELECT LOWER(TRIM(combined_text)) AS norm_text,
                   COUNT(*) AS occ,
                   COUNT(*) FILTER (WHERE source_workbook = '12th_u3_final') AS u3_occ
            FROM read_parquet('{all_glob}')
            WHERE LENGTH(combined_text) > 3
            GROUP BY 1
        ),
        ol AS (SELECT LOWER(TRIM(text)) AS norm_text FROM read_parquet('{lookup_pq}'))
        SELECT
            SUM(nt.occ) AS denom_rows_raw_len_gt3,
            SUM(nt.occ) FILTER (WHERE ol.norm_text IS NOT NULL) AS matched_rows,
            SUM(nt.occ) FILTER (WHERE ol.norm_text IS NULL) AS unmatched_rows,
            COUNT(*) AS denom_distinct_strings_raw_len_gt3,
            COUNT(*) FILTER (WHERE ol.norm_text IS NOT NULL) AS matched_distinct_strings,
            COUNT(*) FILTER (WHERE ol.norm_text IS NULL) AS unmatched_distinct_strings,
            SUM(nt.u3_occ) AS u3_denom_rows_raw_len_gt3,
            SUM(nt.u3_occ) FILTER (WHERE ol.norm_text IS NULL) AS u3_unmatched_rows,
            COUNT(*) FILTER (WHERE nt.u3_occ > 0 AND ol.norm_text IS NULL) AS u3_unmatched_distinct_strings,
            SUM(nt.occ) FILTER (WHERE ol.norm_text IS NULL AND nt.norm_text LIKE '%#name?%') AS unmatched_rows_with_name_err,
            COUNT(*) FILTER (WHERE ol.norm_text IS NULL AND nt.norm_text LIKE '%#name?%') AS unmatched_strings_with_name_err,
            SUM(nt.occ) FILTER (WHERE ol.norm_text IS NULL AND nt.norm_text NOT LIKE '%#name?%' AND nt.norm_text LIKE '%none%') AS unmatched_rows_with_none_only,
            COUNT(*) FILTER (WHERE ol.norm_text IS NULL AND nt.norm_text NOT LIKE '%#name?%' AND nt.norm_text LIKE '%none%') AS unmatched_strings_with_none_only,
            SUM(nt.occ) FILTER (WHERE ol.norm_text IS NULL AND nt.norm_text NOT LIKE '%#name?%' AND nt.norm_text NOT LIKE '%none%') AS unmatched_residual_rows_unclassified,
            COUNT(*) FILTER (WHERE ol.norm_text IS NULL AND nt.norm_text NOT LIKE '%#name?%' AND nt.norm_text NOT LIKE '%none%') AS unmatched_residual_strings_unclassified
        FROM nt LEFT JOIN ol USING (norm_text)
    """).fetchone()

    # Compute self-contained provenance directly from observed Parquets + verified XLSX pins (never copied from prior JSON)
    per_wb_by_name = {d["source_workbook"]: d for d in per_wb_accounting}
    clean_sources = []
    for shard_name, _, url, exp_bytes, exp_sha in WORKBOOK_SPECS:
        pq_path = os.path.join(args.raw_pq_dir, f"{shard_name}.parquet")
        obs_pq_bytes = os.path.getsize(pq_path)
        obs_pq_sha = sha256_file(pq_path)
        entry = {
            "shard": shard_name,
            "url": url,
            "total_data_rows": per_wb_by_name[shard_name]["raw_rows"],
            "parquet_bytes_observed": obs_pq_bytes,
            "parquet_sha256_observed": obs_pq_sha,
            "pinned_xlsx_bytes": exp_bytes,
            "pinned_xlsx_sha256": exp_sha,
        }
        verified_cached = resolve_cached_xlsx_provenance(
            observed_xlsx_prov.get(shard_name),
            obs_pq_bytes,
            obs_pq_sha,
            exp_bytes,
            exp_sha,
        )
        if verified_cached:
            entry.update(verified_cached)
        clean_sources.append(entry)

    out = {
        "phase": "2C_freetext_24_01322_reconciliation",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reconciliation_scope": "Exact row-count and bidirectional key agreement (7,096,111 / 7,096,111 keys); 7,096,016 exact character-for-character text matches and 95 accounted text differences across 4 categories.",
        "reconciliation_key_and_na_rule": {
            "dedup_key": ["source_workbook", "REGISTRANT_CODE", "SURVEY_STATIC_ID", "STARTED_ON"],
            "scorer_sort_note": "Historical build_scored.py sorted by text length descending alone; this comparator adds a lexical tie-break on equal length (producing 1 tie-selection difference among 3 keys with distinct equal-max-length texts).",
            "na_and_spreadsheet_error_tokens_treated_as_empty": list(PANDAS_DEFAULT_NA_AND_EXCEL_ERRORS),
            "excel_value_error_cells": [{"source_workbook": r[0], "count": r[1]} for r in val_err_rows],
        },
        "exact_row_reconciliation": {
            "raw_rows_all_13_workbooks": rec[0],
            "retained_sum_before_na_error_handling": sum(d["retained_before_na_error_handling"] for d in per_wb_accounting),
            "truly_blank_rows": rec[1],
            "pandas_na_and_excel_error_only_rows": rec[2],
            "total_blank_after_na_and_error_handling": rec[3],
            "short_1_to_3_rows_after_na": rec[4],
            "len_gt_3_rows_after_na": rec[5],
            "dropped_intra_shard_duplicates_after_na": rec[6],
            "retained_rows_after_na_error_handling": rec[7],
            "staged_scored_redacted_rows": sc_tot,
            "delta_vs_staged_scored_redacted": rec[7] - sc_tot,
        },
        "bidirectional_key_and_text_comparison": {
            "key": ["source_workbook", "REGISTRANT_CODE", "SURVEY_STATIC_ID", "STARTED_ON"],
            "matched_keys_both_directions": sc_tot,
            "reconstructed_only_keys": recon_only,
            "staged_only_keys": staged_only,
            "exact_character_for_character_matches": exact_char_matches,
            "total_text_differences": total_text_diffs,
            "text_difference_categories": {
                "documented_targeted_redactions": cat_redacted,
                "excel_serial_and_formatted_date_time_equivalents": cat_excel_date,
                "leading_or_trailing_whitespace": cat_whitespace,
                "equal_length_tie_different_source_text_selected": cat_tie,
                "other_unexplained": cat_other,
            },
        },
        "staged_scored_redacted_uniqueness": {
            "total_rows": sc_tot,
            "unique_on_4tuple_registrant_survey_started_text": sc_uniq4,
            "duplicate_rows_on_4tuple": sc_tot - sc_uniq4,
            "distinct_registrants": sc_regs,
        },
        "lookup_coverage_on_raw_len_gt_3_denominator": {
            "eligibility_rule": "Source rows with raw combined_text length > 3 characters prior to pandas NA/error stripping",
            "denom_rows": cov[0],
            "matched_rows": cov[1],
            "unmatched_rows": cov[2],
            "matched_rows_pct": round(100.0 * cov[1] / cov[0], 4),
            "denom_distinct_strings": cov[3],
            "matched_distinct_strings": cov[4],
            "unmatched_distinct_strings": cov[5],
            "u3_workbook_denom_rows": cov[6],
            "u3_workbook_unmatched_rows": cov[7],
            "u3_workbook_unmatched_distinct_strings": cov[8],
            "u3_workbook_unmatched_note": "3 row occurrences in 12th_u3_final sharing 1 literal '#NAME?' spreadsheet error marker",
            "unmatched_breakdown": {
                "contains_name_error": {"row_occurrences": cov[9], "distinct_strings": cov[10]},
                "contains_none_excluding_name_error": {"row_occurrences": cov[11], "distinct_strings": cov[12]},
                "residual_unclassified_neither_name_nor_none": {"row_occurrences": cov[13], "distinct_strings": cov[14]},
            },
        },
        "per_workbook_accounting": per_wb_accounting,
        "source_manifests": clean_sources,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {args.output}", flush=True)
    if args.public_copy:
        os.makedirs(os.path.dirname(os.path.abspath(args.public_copy)), exist_ok=True)
        with open(args.public_copy, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"Saved clean public copy {args.public_copy}", flush=True)

    print(json.dumps({
        "exact_row_reconciliation": out["exact_row_reconciliation"],
        "bidirectional_key_and_text_comparison": out["bidirectional_key_and_text_comparison"],
    }, indent=2))


if __name__ == "__main__":
    main()
