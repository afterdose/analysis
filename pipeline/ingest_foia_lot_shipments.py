"""
Ingest US Federal CDC FOIA COVID-19 Vaccine Lot & ZIP-Code Shipment Denominators (Bridge C).

Converts public ICAN / CDC FOIA shipment releases into clean ZSTD Parquets:
  - Pfizer-BioNTech (FOIA 22-01962): PROVIDER_NAME, ZIPCODE_SHP, LOT_NUMBER, DOSES_SHIPPED
  - Moderna (FOIA 23-00086, unredacted appeal of 22-02076): city_shp, state_shp, zipcode_shp,
    order_shipped_date, lot_number, doses_shipped, #ofShipmentsbyLotbyDose#
  - Janssen (FOIA 23-01030, if present): auto-detected lot / zip / date / doses columns

Outputs under $VAERS_PROC_DIR:
  1. us_foia_lot_shipments.parquet       (1 row per canonical (VAX_LOT, VAX_MANU))
  2. us_foia_zip3_lot_shipments.parquet  (1 row per (ZIP3, STATE, VAX_LOT, VAX_MANU))
  3. us_foia_dated_zip3_lot_shipments.parquet (ZIP3 x STATE x ship_week x VAX_LOT x VAX_MANU)
"""

import argparse
import os
import re
import shutil
import sys
import time

import duckdb
import openpyxl
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ingest.vaers_raw.ingest import extract_canonical_lot, normalize_lot_string
from pipeline.paths import STATE_ROOT, VAERS_PROC_DIR


def _clean_zip3(z) -> str | None:
    if z is None:
        return None
    digits = re.sub(r"\D", "", str(z).strip())
    if len(digits) < 3:
        return None
    # Handle 4-digit leading-zero-stripped Excel numeric ZIPs (e.g. 1701 -> 01701)
    if len(digits) == 4:
        digits = "0" + digits
    elif len(digits) == 8:
        digits = "0" + digits
    return digits[:3]


def _parse_float(v) -> float:
    if v is None:
        return 0.0
    try:
        return float(str(v).replace(",", "").strip())
    except Exception:
        return 0.0


def parse_pfizer_22_01962(xlsx_path: str) -> pd.DataFrame:
    print(f"  Reading Pfizer FOIA 22-01962: {xlsx_path}")
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = []
    it = ws.iter_rows(values_only=True)
    header = [str(c).strip().upper() if c is not None else "" for c in next(it)]
    idx_zip = header.index("ZIPCODE_SHP")
    idx_lot = header.index("LOT_NUMBER")
    idx_doses = header.index("DOSES_SHIPPED")
    for r in it:
        if r is None or len(r) <= max(idx_zip, idx_lot, idx_doses):
            continue
        lot_raw = r[idx_lot]
        doses = _parse_float(r[idx_doses])
        if not lot_raw or doses <= 0:
            continue
        norm = normalize_lot_string(str(lot_raw))
        canon = extract_canonical_lot(norm, "PFIZER\\BIONTECH")
        if not canon:
            continue
        rows.append((canon, _clean_zip3(r[idx_zip]), None, None, doses, 1))
    wb.close()
    df = pd.DataFrame(rows, columns=["VAX_LOT", "ZIP3", "STATE", "SHIP_DATE", "doses_shipped", "n_shipments"])
    df["VAX_MANU"] = "PFIZER\\BIONTECH"
    df["foia_source"] = "CDC_FOIA_22_01962"
    print(f"    Pfizer rows parsed: {len(df):,}, canonical lots: {df['VAX_LOT'].nunique():,}, total doses: {df['doses_shipped'].sum():,.0f}")
    return df


def parse_moderna_23_00086(xlsx_path: str) -> pd.DataFrame:
    print(f"  Reading Moderna FOIA 23-00086: {xlsx_path}")
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    rows = []
    for sn in wb.sheetnames:
        ws = wb[sn]
        it = ws.iter_rows(values_only=True)
        try:
            header = [str(c).strip().lower() if c is not None else "" for c in next(it)]
        except StopIteration:
            continue
        if "lot_number" not in header or "doses_shipped" not in header:
            continue
        idx_st = header.index("state_shp") if "state_shp" in header else -1
        idx_zip = header.index("zipcode_shp") if "zipcode_shp" in header else -1
        idx_dt = header.index("order_shipped_date") if "order_shipped_date" in header else -1
        idx_lot = header.index("lot_number")
        idx_doses = header.index("doses_shipped")
        idx_nship = header.index("#ofshipmentsbylotbydose#") if "#ofshipmentsbylotbydose#" in header else -1

        for r in it:
            if r is None or len(r) <= max(idx_lot, idx_doses):
                continue
            lot_raw = r[idx_lot]
            doses = _parse_float(r[idx_doses])
            if not lot_raw or doses <= 0 or "(b)" in str(lot_raw).lower():
                continue
            norm = normalize_lot_string(str(lot_raw))
            canon = extract_canonical_lot(norm, "MODERNA")
            if not canon:
                continue
            st = str(r[idx_st]).strip().upper()[:2] if idx_st >= 0 and r[idx_st] else None
            z3 = _clean_zip3(r[idx_zip]) if idx_zip >= 0 else None
            dt = str(r[idx_dt])[:10] if idx_dt >= 0 and r[idx_dt] else None
            nship = int(_parse_float(r[idx_nship])) if idx_nship >= 0 and r[idx_nship] else 1
            rows.append((canon, z3, st, dt, doses, max(1, nship)))
    wb.close()
    df = pd.DataFrame(rows, columns=["VAX_LOT", "ZIP3", "STATE", "SHIP_DATE", "doses_shipped", "n_shipments"])
    df["VAX_MANU"] = "MODERNA"
    df["foia_source"] = "CDC_FOIA_23_00086"
    print(f"    Moderna rows parsed: {len(df):,}, canonical lots: {df['VAX_LOT'].nunique():,}, total doses: {df['doses_shipped'].sum():,.0f}")
    return df


def parse_janssen_generic(xlsx_path: str) -> pd.DataFrame:
    print(f"  Reading Janssen FOIA 23-01030: {xlsx_path}")
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    rows = []
    for sn in wb.sheetnames:
        ws = wb[sn]
        it = ws.iter_rows(values_only=True)
        try:
            header = [str(c).strip().lower() if c is not None else "" for c in next(it)]
        except StopIteration:
            continue
        lot_cols = [i for i, c in enumerate(header) if "lot" in c]
        dose_cols = [i for i, c in enumerate(header) if "dose" in c and "ship" in c] or [i for i, c in enumerate(header) if "dose" in c]
        if not lot_cols or not dose_cols:
            continue
        idx_lot = lot_cols[0]
        idx_doses = dose_cols[0]
        zip_cols = [i for i, c in enumerate(header) if "zip" in c]
        st_cols = [i for i, c in enumerate(header) if "state" in c]
        dt_cols = [i for i, c in enumerate(header) if "date" in c]
        idx_zip = zip_cols[0] if zip_cols else -1
        idx_st = st_cols[0] if st_cols else -1
        idx_dt = dt_cols[0] if dt_cols else -1

        for r in it:
            if r is None or len(r) <= max(idx_lot, idx_doses):
                continue
            lot_raw = r[idx_lot]
            doses = _parse_float(r[idx_doses])
            if not lot_raw or doses <= 0 or "(b)" in str(lot_raw).lower():
                continue
            norm = normalize_lot_string(str(lot_raw))
            canon = extract_canonical_lot(norm, "JANSSEN")
            if not canon:
                continue
            st = str(r[idx_st]).strip().upper()[:2] if idx_st >= 0 and r[idx_st] else None
            z3 = _clean_zip3(r[idx_zip]) if idx_zip >= 0 else None
            dt = str(r[idx_dt])[:10] if idx_dt >= 0 and r[idx_dt] else None
            rows.append((canon, z3, st, dt, doses, 1))
    wb.close()
    df = pd.DataFrame(rows, columns=["VAX_LOT", "ZIP3", "STATE", "SHIP_DATE", "doses_shipped", "n_shipments"])
    df["VAX_MANU"] = "JANSSEN"
    df["foia_source"] = "CDC_FOIA_23_01030"
    print(f"    Janssen rows parsed: {len(df):,}, canonical lots: {df['VAX_LOT'].nunique():,}, total doses: {df['doses_shipped'].sum():,.0f}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Ingest US CDC FOIA lot shipment tables")
    parser.add_argument("--tmp-dir", default=os.path.join(STATE_ROOT, "tmp_foia_lots"))
    parser.add_argument("--out-dir", default=VAERS_PROC_DIR)
    parser.add_argument("--cleanup-tmp", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    frames = []

    pf_path = os.path.join(args.tmp_dir, "pfizer_22_01962.xlsx")
    if os.path.exists(pf_path):
        frames.append(parse_pfizer_22_01962(pf_path))

    mod_path = os.path.join(args.tmp_dir, "moderna_23_00086.xlsx")
    if os.path.exists(mod_path):
        frames.append(parse_moderna_23_00086(mod_path))

    jj_path = os.path.join(args.tmp_dir, "janssen_23_01030.xlsx")
    if os.path.exists(jj_path) and os.path.getsize(jj_path) > 10000:
        frames.append(parse_janssen_generic(jj_path))

    if not frames:
        print("ERROR: No FOIA lot spreadsheets found!")
        sys.exit(1)

    all_df = pd.concat(frames, ignore_index=True)

    # 1. Lot-level denominator table
    lot_df = (
        all_df.groupby(["VAX_LOT", "VAX_MANU", "foia_source"], as_index=False)
        .agg(
            doses_shipped=("doses_shipped", "sum"),
            n_shipments=("n_shipments", "sum"),
            n_zip3s=("ZIP3", "nunique"),
            n_states=("STATE", "nunique"),
            min_ship_date=("SHIP_DATE", "min"),
            max_ship_date=("SHIP_DATE", "max"),
        )
        .sort_values("doses_shipped", ascending=False)
    )
    lot_pq = os.path.join(args.out_dir, "us_foia_lot_shipments.parquet")
    lot_df.to_parquet(lot_pq, index=False, compression="zstd")
    lot_df.to_csv(os.path.join(args.out_dir, "us_foia_lot_shipments.csv"), index=False)
    print(f"\n  Saved {lot_pq}: {len(lot_df):,} canonical US lots, {lot_df['doses_shipped'].sum():,.0f} total doses shipped")

    # 2. ZIP3 x Lot shipment table (joins directly to v-safe registrants' ZIP3!)
    zip_df = (
        all_df[all_df["ZIP3"].notna()]
        .groupby(["ZIP3", "VAX_LOT", "VAX_MANU", "foia_source"], as_index=False)
        .agg(
            doses_shipped=("doses_shipped", "sum"),
            n_shipments=("n_shipments", "sum"),
            state_hint=("STATE", "first"),
            min_ship_date=("SHIP_DATE", "min"),
            max_ship_date=("SHIP_DATE", "max"),
        )
    )
    zip_pq = os.path.join(args.out_dir, "us_foia_zip3_lot_shipments.parquet")
    zip_df.to_parquet(zip_pq, index=False, compression="zstd")
    print(f"  Saved {zip_pq}: {len(zip_df):,} (ZIP3, lot) pairs")

    # 3. Dated Moderna ZIP3 x Ship-Week x Lot table (Moderna has exact order_shipped_date!)
    dated = all_df[all_df["SHIP_DATE"].notna() & all_df["ZIP3"].notna()].copy()
    if len(dated) > 0:
        dated["ship_dt"] = pd.to_datetime(dated["SHIP_DATE"], errors="coerce")
        dated = dated[dated["ship_dt"].notna()]
        dated["ship_week"] = dated["ship_dt"].dt.to_period("W").apply(lambda p: p.start_time.strftime("%Y-%m-%d"))
        dated_agg = (
            dated.groupby(["ZIP3", "STATE", "ship_week", "VAX_LOT", "VAX_MANU"], as_index=False)
            .agg(doses_shipped=("doses_shipped", "sum"), n_shipments=("n_shipments", "sum"))
        )
        dated_pq = os.path.join(args.out_dir, "us_foia_dated_zip3_lot_shipments.parquet")
        dated_agg.to_parquet(dated_pq, index=False, compression="zstd")
        print(f"  Saved {dated_pq}: {len(dated_agg):,} dated (ZIP3, week, lot) rows")

    if args.cleanup_tmp and os.path.exists(args.tmp_dir):
        shutil.rmtree(args.tmp_dir)
        print(f"  Cleaned temp dir: {args.tmp_dir}")

    print(f"=== Done in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
