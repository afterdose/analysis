"""
Download and build monthly CDC dose-1 counts from data.cdc.gov.

Source: dataset unsk-b7fc (COVID-19 Vaccinations in the US, Jurisdiction)
API: https://data.cdc.gov/resource/unsk-b7fc.json

This script:
  1. Downloads US-level cumulative dose-1 counts by date
  2. Computes monthly deltas
  3. Logs and flags any negative deltas (data revisions)
  4. Saves to cdc_monthly_dose1.csv

The dataset provides:
  - administered_dose1_recip: cumulative dose-1 recipients (all manufacturers)
  - administered_pfizer / administered_moderna / administered_janssen: all doses by mfr
  - NO dose-1 breakdown by manufacturer

Known data quality issue: In Dec 2021, CDC lowered its 65+ "at least one
dose" figure from 99.9% to 95%, after state audits found second and booster
doses miscounted as first doses (Axios, Dec 18, 2021:
https://www.axios.com/2021/12/18/cdc-revises-data-overcounting-number-vaccinations).
This directly affects the dose-1 counts in this dataset.

Usage:
    python pipeline/build_cdc_doses.py
"""

from collections import defaultdict
import csv
import json
import os
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.paths import VAERS_PROC_DIR

OUTPUT_DIR = VAERS_PROC_DIR
API_URL = "https://data.cdc.gov/resource/unsk-b7fc.json"


def fetch_us_data():
    """Fetch US-level rows from CDC API, all dates."""
    all_rows = []
    offset = 0
    limit = 5000
    select_cols = ','.join([
        'date', 'administered_dose1_recip',
        'administered_pfizer', 'administered_moderna', 'administered_janssen'
    ])
    while True:
        params = urllib.parse.urlencode({
            '$where': "location='US'",
            '$order': 'date ASC',
            '$limit': str(limit),
            '$offset': str(offset),
            '$select': select_cols,
        })
        url = API_URL + '?' + params
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode())
        except Exception as e:
            print(f"  FATAL: API error at offset {offset}: {e}", file=sys.stderr)
            sys.exit(1)
        if not data:
            break
        all_rows.extend(data)
        offset += limit
        print(f"  Fetched {len(all_rows)} rows...", flush=True)
        if len(data) < limit:
            break
    return all_rows


def build_monthly(rows):
    """Aggregate to monthly: take the last (max) cumulative value per month.
    Then compute deltas."""
    # Take the value on the LAST date of each month (not max),
    # so within-month downward revisions are visible in the deltas.
    monthly_last = defaultdict(lambda: {
        "date": "",
        "dose1_recip": 0,
        "all_pfizer": 0,
        "all_moderna": 0,
        "all_janssen": 0,
    })

    for r in rows:
        date_str = r.get("date", "")[:10]  # YYYY-MM-DD
        if not date_str or len(date_str) < 7:
            continue
        month = date_str[:7]  # YYYY-MM

        dose1 = int(float(r.get("administered_dose1_recip", 0) or 0))
        pfizer = int(float(r.get("administered_pfizer", 0) or 0))
        moderna = int(float(r.get("administered_moderna", 0) or 0))
        janssen = int(float(r.get("administered_janssen", 0) or 0))

        # Keep the latest date per month
        if date_str >= monthly_last[month]["date"]:
            m = monthly_last[month]
            m["date"] = date_str
            m["dose1_recip"] = dose1
            m["all_pfizer"] = pfizer
            m["all_moderna"] = moderna
            m["all_janssen"] = janssen

    # Sort months and compute deltas
    months = sorted(monthly_last.keys())
    result = []
    negative_deltas = []

    for i, month in enumerate(months):
        if i == 0:
            # First month: the cumulative IS the delta
            delta_dose1 = monthly_last[month]["dose1_recip"]
            delta_pfizer = monthly_last[month]["all_pfizer"]
            delta_moderna = monthly_last[month]["all_moderna"]
            delta_janssen = monthly_last[month]["all_janssen"]
        else:
            prev = months[i - 1]
            delta_dose1 = monthly_last[month]["dose1_recip"] - monthly_last[prev]["dose1_recip"]
            delta_pfizer = monthly_last[month]["all_pfizer"] - monthly_last[prev]["all_pfizer"]
            delta_moderna = monthly_last[month]["all_moderna"] - monthly_last[prev]["all_moderna"]
            delta_janssen = monthly_last[month]["all_janssen"] - monthly_last[prev]["all_janssen"]

        # Log negative deltas (data revisions)
        for label, val in [("dose1", delta_dose1), ("pfizer", delta_pfizer),
                           ("moderna", delta_moderna), ("janssen", delta_janssen)]:
            if val < 0:
                negative_deltas.append((month, label, val))

        result.append({
            "month": month,
            "new_dose1": delta_dose1,
            "new_pfizer_all": delta_pfizer,
            "new_moderna_all": delta_moderna,
            "new_janssen_all": delta_janssen,
            "cumulative_dose1": monthly_last[month]["dose1_recip"],
        })

    return result, negative_deltas


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Fetching US-level data from data.cdc.gov/unsk-b7fc...", flush=True)
    rows = fetch_us_data()
    print(f"  {len(rows)} US rows fetched")

    if not rows:
        print("ERROR: No data returned from API", file=sys.stderr)
        sys.exit(1)

    # Assert we got the full dataset
    last_date = max(r.get("date", "")[:10] for r in rows)
    print(f"  Last date in dataset: {last_date}")
    if last_date < "2023-05-01":
        print(f"  WARNING: Expected data through at least 2023-05-10, "
              f"got {last_date}. Possible truncation.", file=sys.stderr)
        sys.exit(1)

    print("Computing monthly deltas...", flush=True)
    monthly, negative_deltas = build_monthly(rows)
    print(f"  {len(monthly)} months")

    if negative_deltas:
        print(f"\n  WARNING: {len(negative_deltas)} negative deltas (data revisions):")
        for month, field, val in negative_deltas:
            print(f"    {month} {field}: {val:,}")

    # Filter to months with actual data
    monthly = [m for m in monthly
               if m["new_dose1"] > 0 or m["new_pfizer_all"] > 0]
    print(f"  {len(monthly)} months with positive data")

    # Save
    out_path = os.path.join(OUTPUT_DIR, "cdc_monthly_dose1.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "month", "new_dose1", "new_pfizer_all", "new_moderna_all",
            "new_janssen_all", "cumulative_dose1"
        ])
        w.writeheader()
        for m in monthly:
            w.writerow(m)

    print(f"\n  Saved: {out_path}")
    print(f"  Columns: month, new_dose1 (dose-1 only), new_*_all (all doses by mfr)")
    print(f"\n  NOTE: new_dose1 is all-manufacturer (no per-manufacturer dose-1 in API).")
    print(f"  NOTE: new_*_all includes dose 1 + dose 2 + boosters.")
    print(f"  Known issue: CDC revised dose-1 counts in Dec 2021 (booster miscount).")
    print(f"  Source: https://www.axios.com/2021/12/18/cdc-revises-data-overcounting-number-vaccinations")

    # Summary
    print(f"\n  Sample data:")
    for m in monthly[:3]:
        print(f"    {m['month']}: dose1={m['new_dose1']:>12,}  pfizer_all={m['new_pfizer_all']:>12,}  "
              f"moderna_all={m['new_moderna_all']:>12,}")


if __name__ == "__main__":
    main()
