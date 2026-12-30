"""
Ingest supplementary public ICAN FOIA v-safe datasets into ZSTD Parquets:
  1. Race & ethnicity (consolidated_race_ethnicity.zip -> structured/race_ethnicity.parquet)
  2. Under-3 health check-ins (consolidated_health_checkin_u3.zip -> structured/checkins/health_checkins_u3.parquet)
  3. Pregnancy registry survey (pregnancy_registry.xlsx -> structured/pregnancy_registry.parquet)
  4. Call center reports & GDIT cases (23_00926 & 23_00925 -> call_center/*.parquet,
     including normalized columns for CDC's column-shifted non-report cases in 23_00925)
  5. CDC MedDRA coding releases (2021-09, 2023-04, 2024-11 -> meddra/meddra_<release>.parquet,
     skipping __MACOSX AppleDouble entries and tagging field_type SD/SRO/HCVO)
"""

import argparse
import csv
import os
import shutil
import sys
import tempfile
import time
import zipfile

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import STATE_ROOT, VSAFE_PROC_DIR, VSAFE_RAW_DIR


def _extract_valid_csvs(zip_path: str, dest_dir: str) -> list[str]:
    out = []
    with zipfile.ZipFile(zip_path, "r") as z:
        for info in z.infolist():
            base = os.path.basename(info.filename)
            if (
                info.is_dir()
                or "__MACOSX" in info.filename
                or base.startswith("._")
                or not base.lower().endswith(".csv")
            ):
                continue
            target = os.path.join(dest_dir, base)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            out.append(target)
    return sorted(out)


def ingest_race_ethnicity(con: duckdb.DuckDBPyConnection, zip_path: str, out_dir: str):
    if not os.path.exists(zip_path):
        print(f"  SKIP race_ethnicity (missing {zip_path})")
        return
    os.makedirs(out_dir, exist_ok=True)
    out_pq = os.path.join(out_dir, "race_ethnicity.parquet")
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        csvs = _extract_valid_csvs(zip_path, tmp)
        con.execute(f"""
            COPY (
                SELECT * FROM read_csv('{csvs[0]}', delim=',', header=true, all_varchar=true)
            ) TO '{out_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
    n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_pq}')").fetchone()[0]
    print(f"  race_ethnicity.parquet: {n:,} rows ({os.path.getsize(out_pq)/1e6:.1f} MB)")


def _copy_checked(con, query, output, tmp):
    """Inspect all CSV rejects before replacing a previously valid output."""
    pending = os.path.join(tmp, "pending.parquet")
    con.execute("DROP TABLE IF EXISTS temp.reject_errors")
    con.execute(f"COPY ({query}) TO '{pending}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    errors = con.execute("SELECT count(*) FROM reject_errors").fetchone()[0]
    if errors:
        raise ValueError(f"{errors} rejected CSV fields in {os.path.basename(output)}")
    os.replace(pending, output)


def ingest_u3_checkins(con: duckdb.DuckDBPyConnection, zip_path: str, out_dir: str):
    if not os.path.exists(zip_path):
        print(f"  SKIP u3 checkins (missing {zip_path})")
        return
    os.makedirs(out_dir, exist_ok=True)
    out_pq = os.path.join(out_dir, "health_checkins_u3.parquet")
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        csvs = _extract_valid_csvs(zip_path, tmp)
        _copy_checked(con, f"""
            SELECT * FROM read_csv('{csvs[0]}', delim=',', header=true, all_varchar=true,
                                       store_rejects=true, max_line_size=1048576)
        """, out_pq, tmp)
    n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_pq}')").fetchone()[0]
    print(f"  health_checkins_u3.parquet: {n:,} rows ({os.path.getsize(out_pq)/1e6:.1f} MB)")


def ingest_pregnancy_registry(xlsx_path: str, out_dir: str):
    if not os.path.exists(xlsx_path):
        print(f"  SKIP pregnancy_registry (missing {xlsx_path})")
        return
    os.makedirs(out_dir, exist_ok=True)
    out_pq = os.path.join(out_dir, "pregnancy_registry.parquet")
    df = pd.read_excel(xlsx_path, engine="openpyxl", dtype=str)
    df.to_parquet(out_pq, index=False, compression="zstd")
    print(f"  pregnancy_registry.parquet: {len(df):,} rows ({os.path.getsize(out_pq)/1e6:.1f} MB)")


MANUFACTURERS = {"Pfizer-BioNTech", "Moderna", "Janssen/Johnson & Johnson", "Other-Unknown", "Novavax"}


def normalize_gdit(ssid, manufacturer):
    """Preserve raw columns and separate languages from valid manufacturers."""
    if ssid and ssid.lower().startswith("vsafe-"):
        if manufacturer in MANUFACTURERS:
            return ssid, manufacturer, None
        return ssid, None, manufacturer if manufacturer in {"English", "Spanish"} else None
    return None, ssid if ssid in MANUFACTURERS else None, manufacturer


def _csv_cp1252_to_parquet(csv_path: str, out_pq: str, add_gdit_norm: bool = False, batch_size: int = 100_000) -> tuple[int, int]:
    """Losslessly convert a CDC FOIA cp1252 RFC-4180 CSV to ZSTD Parquet (zero silent row drops)."""
    total_rows = 0
    shifted_rows = 0
    with open(csv_path, "r", encoding="cp1252", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        ncols = len(header)
        out_cols = list(header)
        if add_gdit_norm:
            idx_ssid = header.index("SurveyStaticID")
            idx_mfr = header.index("Manufacturer")
            out_cols += ["SurveyStaticID_CLEAN", "Manufacturer_CLEAN", "Language_SHIFTED"]
        schema = pa.schema([(c, pa.string()) for c in out_cols])
        writer = pq.ParquetWriter(out_pq, schema, compression="zstd")
        try:
            buf = [[] for _ in out_cols]
            for line_num, row in enumerate(reader, start=2):
                if len(row) != ncols:
                    raise ValueError(
                        f"{os.path.basename(csv_path)} line {line_num}: expected {ncols} columns, got {len(row)}"
                    )
                for i, v in enumerate(row):
                    buf[i].append(v if v != "" else None)
                if add_gdit_norm:
                    ssid = row[idx_ssid] if row[idx_ssid] != "" else None
                    mfr = row[idx_mfr] if row[idx_mfr] != "" else None
                    clean = normalize_gdit(ssid, mfr)
                    for i, value in enumerate(clean):
                        buf[ncols + i].append(value)
                    if ssid is not None and clean[0] is None:
                        shifted_rows += 1
                total_rows += 1
                if len(buf[0]) >= batch_size:
                    writer.write_table(pa.table({c: buf[i] for i, c in enumerate(out_cols)}, schema=schema))
                    buf = [[] for _ in out_cols]
            if buf[0]:
                writer.write_table(pa.table({c: buf[i] for i, c in enumerate(out_cols)}, schema=schema))
        finally:
            writer.close()
    return total_rows, shifted_rows


def ingest_call_center(con: duckdb.DuckDBPyConnection, reports_csv: str, gdit_csv: str, out_dir: str):
    """Ingest FOIA 23-00926 & 23-00925 using strict cp1252 RFC-4180 parsing (no silent UTF-8 drops)."""
    os.makedirs(out_dir, exist_ok=True)
    for source in (reports_csv, gdit_csv):
        if not os.path.isfile(source):
            raise FileNotFoundError(source)

    out_rep = os.path.join(out_dir, "call_center_reports.parquet")
    n, _ = _csv_cp1252_to_parquet(reports_csv, out_rep, add_gdit_norm=False)
    print(f"  call_center_reports.parquet (23_00926): {n:,} rows ({os.path.getsize(out_rep)/1e6:.1f} MB)")

    out_gdit = os.path.join(out_dir, "call_center_gdit.parquet")
    # In FOIA 23_00925, rows opened without a check-in report shift Manufacturer into
    # SurveyStaticID and PreferredLanguage ('English'/'Spanish'...) into Manufacturer.
    # Preserve raw columns AND provide normalized *_CLEAN columns.
    n, shifted = _csv_cp1252_to_parquet(gdit_csv, out_gdit, add_gdit_norm=True)
    print(
        f"  call_center_gdit.parquet (23_00925): {n:,} rows, "
        f"{shifted:,} CDC column-shifted non-report cases normalized ({os.path.getsize(out_gdit)/1e6:.1f} MB)"
    )


def ingest_meddra(con: duckdb.DuckDBPyConnection, raw_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    releases = [
        ("2021-09", os.path.join(raw_dir, "vsafe_meddra_20210906.zip"), "meddra_202109.parquet"),
        ("2023-04", os.path.join(raw_dir, "vsafe_meddra_sro_prelim.zip"), "meddra_202304.parquet"),
        ("2024-11", os.path.join(raw_dir, "vsafe_meddra_110124.zip"), "meddra_202411.parquet"),
    ]
    for rel_tag, zip_path, out_name in releases:
        if not os.path.exists(zip_path):
            print(f"  SKIP MedDRA {rel_tag} (missing {zip_path})")
            continue
        out_pq = os.path.join(out_dir, out_name)
        with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
            csvs = _extract_valid_csvs(zip_path, tmp)
            unions = []
            for cp in csvs:
                bn = os.path.basename(cp).lower()
                if "hcvo" in bn:
                    ft = "HCVO"
                elif "sro" in bn:
                    ft = "SRO"
                else:
                    ft = "SD"
                unions.append(f"""
                    SELECT '{rel_tag}' AS RELEASE_TAG,
                           '{ft}' AS FIELD_TYPE,
                           *
                    FROM read_csv('{cp}', delim=',', header=true, all_varchar=true, store_rejects=true)
                """)
            sql_union = " UNION ALL ".join(unions)
            _copy_checked(con, sql_union, out_pq, tmp)
        n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_pq}')").fetchone()[0]
        print(f"  {out_name} ({rel_tag}): {n:,} codes ({os.path.getsize(out_pq)/1e6:.1f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tmp-raw", default=os.path.join(STATE_ROOT, "tmp_raw"))
    parser.add_argument("--cleanup-tmp", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET memory_limit='4GB'")
    con.execute("SET threads=4")
    con.execute("SET preserve_insertion_order=false")

    prep_dir = os.path.join(VSAFE_RAW_DIR, "prepopulated")
    struct_dir = os.path.join(VSAFE_PROC_DIR, "structured")

    print("=== Ingesting Supplementary ICAN FOIA Tables ===")
    ingest_race_ethnicity(con, os.path.join(args.tmp_raw, "consolidated_race_ethnicity.zip"), struct_dir)
    ingest_u3_checkins(con, os.path.join(prep_dir, "consolidated_health_checkin_u3.zip"), os.path.join(struct_dir, "checkins"))
    ingest_pregnancy_registry(os.path.join(prep_dir, "pregnancy_registry.xlsx"), struct_dir)
    ingest_call_center(
        con,
        os.path.join(args.tmp_raw, "vsafe_call_center_23_00926.csv"),
        os.path.join(args.tmp_raw, "vsafe_gdit_call_center_23_00925.csv"),
        os.path.join(VSAFE_PROC_DIR, "call_center"),
    )
    ingest_meddra(con, args.tmp_raw, os.path.join(VSAFE_PROC_DIR, "meddra"))

    if args.cleanup_tmp and os.path.exists(args.tmp_raw):
        shutil.rmtree(args.tmp_raw)
        print(f"  Cleaned temporary raw download dir: {args.tmp_raw}")

    print(f"=== Done in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
