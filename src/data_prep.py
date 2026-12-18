"""Load, clean and perturb the UCI Individual Household Electric Power
Consumption dataset.

Outputs
  data/raw/household_power_consumption.zip   downloaded if missing (gitignored)
  data/processed/household_clean.parquet      original data, cleaned
  data/processed/power_perturbed.csv          what the models see
  data/perturbation.json                      everything needed to map
                                              perturbed <-> original

Perturbation (fixed before any model is run):
  1. Columns renamed to neutral names; Date+Time merged into one timestamp.
  2. Every timestamp shifted by a fixed number of days.
  3. A fixed-seed random subset of whole calendar days is kept.

Run from the repo root:  python -m src.data_prep
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from datetime import date

import numpy as np
import pandas as pd

from src.config import (
    CLEAN_PARQUET,
    ORIGINAL_CSV,
    PERTURBATION_JSON,
    PERTURBED_CSV,
    PROCESSED_DIR,
    RAW_DIR,
)

# ------------------------------------------------------------ source
UCI_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
RAW_ZIP = RAW_DIR / "household_power_consumption.zip"
RAW_TXT_NAME = "household_power_consumption.txt"

# Published facts about the file, used as sanity checks after parsing.
EXPECTED_ROWS = 2_075_259
EXPECTED_FIRST = pd.Timestamp("2006-12-16 17:24:00")
EXPECTED_LAST = pd.Timestamp("2010-11-26 21:02:00")

MEASUREMENTS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]

# ------------------------------------------------------ perturbation
PERTURBATION_VERSION = 1

COLUMN_MAP = {
    "timestamp": "timestamp",  # built from Date + Time
    "Global_active_power": "active_kw",
    "Global_reactive_power": "reactive_kvar",
    "Voltage": "volts",
    "Global_intensity": "amps",
    "Sub_metering_1": "meter_a",
    "Sub_metering_2": "meter_b",
    "Sub_metering_3": "meter_c",
}
DATE_OFFSET_DAYS = 4018   # 11 calendar years: 2006-12-16 -> 2017-12-16
DAY_SUBSET_SEED = 486
DAY_SUBSET_FRACTION = 0.60


# ---------------------------------------------------------- helpers
def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_if_missing() -> None:
    if RAW_ZIP.exists():
        print(f"raw zip present: {RAW_ZIP}")
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"downloading {UCI_URL} ...")
    urllib.request.urlretrieve(UCI_URL, RAW_ZIP)
    print(f"saved {RAW_ZIP} ({RAW_ZIP.stat().st_size / 1e6:.1f} MB)")


def load_clean() -> pd.DataFrame:
    """Parse the raw text file into a tidy frame with a timestamp column."""
    df = pd.read_csv(
        RAW_ZIP,
        sep=";",
        na_values=["?"],
        dtype={"Date": str, "Time": str},
        low_memory=False,
    )
    n_raw = len(df)
    df["timestamp"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S"
    )
    for col in MEASUREMENTS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
    df = df[["timestamp"] + MEASUREMENTS].sort_values("timestamp")
    df = df.reset_index(drop=True)

    # Sanity checks against the published description of the file.
    if n_raw != EXPECTED_ROWS:
        sys.exit(f"row count {n_raw} != expected {EXPECTED_ROWS}; wrong file?")
    if df["timestamp"].iloc[0] != EXPECTED_FIRST or df["timestamp"].iloc[-1] != EXPECTED_LAST:
        sys.exit("date range does not match the published file")
    if df["timestamp"].duplicated().any():
        sys.exit("duplicate timestamps found")
    return df


def perturb(clean: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Rename, shift dates, keep a fixed-seed subset of whole days."""
    df = clean.rename(columns=COLUMN_MAP)
    df["timestamp"] = df["timestamp"] + pd.Timedelta(days=DATE_OFFSET_DAYS)

    days = np.array(sorted(df["timestamp"].dt.normalize().unique()))
    rng = np.random.default_rng(DAY_SUBSET_SEED)
    n_keep = int(round(DAY_SUBSET_FRACTION * len(days)))
    kept = np.sort(rng.choice(days, size=n_keep, replace=False))
    df = df[df["timestamp"].dt.normalize().isin(kept)].reset_index(drop=True)

    kept_days = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in kept]
    info = {
        "column_map": COLUMN_MAP,
        "date_offset_days": DATE_OFFSET_DAYS,
        "day_subset": {
            "seed": DAY_SUBSET_SEED,
            "fraction": DAY_SUBSET_FRACTION,
            "rng": "numpy.random.default_rng(seed).choice(days, n_keep, replace=False)",
            "n_days_total": int(len(days)),
            "n_days_kept": int(n_keep),
            "kept_days_perturbed_calendar": kept_days,
        },
    }
    return df, info


def missing_report(df: pd.DataFrame) -> dict:
    per_col = {c: int(df[c].isna().sum()) for c in df.columns if c != "timestamp"}
    rows_any = int(df.drop(columns="timestamp").isna().any(axis=1).sum())
    return {"per_column": per_col, "rows_with_any_missing": rows_any}


def print_summary(label: str, df: pd.DataFrame) -> dict:
    miss = missing_report(df)
    print(f"\n== {label} ==")
    print(f"rows:        {len(df):,}")
    print(f"date range:  {df['timestamp'].min()}  ->  {df['timestamp'].max()}")
    print(f"days:        {df['timestamp'].dt.normalize().nunique():,}")
    print(f"missing rows: {miss['rows_with_any_missing']:,} "
          f"({100 * miss['rows_with_any_missing'] / len(df):.2f}%)")
    print("missing per column:")
    for col, n in miss["per_column"].items():
        print(f"  {col:22} {n:>8,}")
    return miss


def write_original_csv() -> None:
    """The clean (original) data as CSV with its original column names, for
    the memorization check's sandbox. Same timestamp format as the
    perturbed file, missing values as empty cells."""
    clean = pd.read_parquet(CLEAN_PARQUET)
    clean.to_csv(ORIGINAL_CSV, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"wrote {ORIGINAL_CSV} ({ORIGINAL_CSV.stat().st_size / 1e6:.1f} MB)")


# ------------------------------------------------------------- main
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--force-download", action="store_true",
                        help="re-download the UCI zip even if present")
    parser.add_argument("--original-csv-only", action="store_true",
                        help="only write power_original.csv from the existing clean parquet")
    args = parser.parse_args(argv)

    if args.original_csv_only:
        write_original_csv()
        return

    if args.force_download and RAW_ZIP.exists():
        RAW_ZIP.unlink()
    download_if_missing()
    zip_sha = sha256_of(RAW_ZIP)
    print(f"zip sha256:  {zip_sha}")

    clean = load_clean()
    clean_miss = print_summary("clean (original)", clean)

    perturbed, info = perturb(clean)
    pert_miss = print_summary("perturbed", perturbed)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(CLEAN_PARQUET, index=False)
    perturbed.to_csv(PERTURBED_CSV, index=False, date_format="%Y-%m-%d %H:%M:%S")
    write_original_csv()

    record = {
        "perturbation_version": PERTURBATION_VERSION,
        "created": date.today().isoformat(),
        "source_url": UCI_URL,
        "source_zip_sha256": zip_sha,
        "source_file": RAW_TXT_NAME,
        **info,
        "clean": {
            "path": str(CLEAN_PARQUET.relative_to(CLEAN_PARQUET.parents[2])),
            "rows": int(len(clean)),
            "first": str(clean["timestamp"].iloc[0]),
            "last": str(clean["timestamp"].iloc[-1]),
            "missing": clean_miss,
        },
        "perturbed": {
            "path": str(PERTURBED_CSV.relative_to(PERTURBED_CSV.parents[2])),
            "rows": int(len(perturbed)),
            "first": str(perturbed["timestamp"].iloc[0]),
            "last": str(perturbed["timestamp"].iloc[-1]),
            "missing": pert_miss,
        },
    }
    with open(PERTURBATION_JSON, "w") as f:
        json.dump(record, f, indent=2)

    print(f"\nwrote {CLEAN_PARQUET}")
    print(f"wrote {PERTURBED_CSV} ({PERTURBED_CSV.stat().st_size / 1e6:.1f} MB)")
    print(f"wrote {PERTURBATION_JSON}")


if __name__ == "__main__":
    main()
