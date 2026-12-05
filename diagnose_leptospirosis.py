"""Diagnostic inspection script for Leptospirosis clinical data.csv.

Outputs:
1. All 806 column names grouped by index range and clinical category.
2. All columns with < 45% missingness (excluding Serial, Indexno, Year, Isolate,
   ICU, and column indices 723-805), with dtype, % missing, nunique, and
   min/median/max (numeric) or 5 sample values (non-numeric).
3. Admission / Day-1 symptom, vital, lab, or exposure columns with 45-60% missingness.
4. Value counts and confirmation rates for Hospital, OPD, and Month by Final.
5. Non-numeric sentinel strings and suspicious sentinel codes in Day-1 columns
   (plus raw CSV checks across numeric-looking columns).
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
import re

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent / "data" / "Leptospirosis clinical data.csv"

CATEGORY_RANGES: list[tuple[str, int, int]] = [
    ("Identifiers & Admission Context", 0, 6),
    ("Demographics & Baseline Medical History", 7, 16),
    ("Exposure History (Water, Environment, Animals, Paddy, Handling)", 17, 130),
    ("Presenting Symptoms at Onset", 131, 154),
    ("Day-1 / Admission Symptoms, Signs & Vitals", 155, 186),
    ("Days 2-10 Longitudinal Symptoms & Vitals", 187, 465),
    ("Day-1 / Admission Labs & Additional Vitals", 466, 496),
    ("Days 2-10 Longitudinal Labs", 497, 721),
    ("Diagnostic Tests & Final Outcome", 722, 805),
]

EXCLUDED_NAMES = {"Serial", "Indexno", "Year", "Isolate", "ICU"}
EXCLUDED_INDEX_MIN = 723
EXCLUDED_INDEX_MAX = 805


def is_numeric_string(val: str) -> bool:
    """Return True if string represents an integer or decimal number."""
    return bool(re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)", val.strip()))


def print_section(title: str) -> None:
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def main() -> None:
    df = pd.read_csv(DATA_PATH, low_memory=False)
    n_rows, n_cols = df.shape
    print(f"Dataset: {DATA_PATH.name} | Shape: {n_rows} rows x {n_cols} columns")

    # -------------------------------------------------------------------------
    # 1. All column names grouped by index range / category
    # -------------------------------------------------------------------------
    print_section("1. ALL COLUMN NAMES GROUPED BY INDEX RANGE & CATEGORY")
    covered = 0
    for cat_name, start, end in CATEGORY_RANGES:
        cols = list(df.columns[start : end + 1])
        covered += len(cols)
        print(f"\n[{start}-{end}] {cat_name} ({len(cols)} columns):")
        tagged = [f"{start + offset}:{col}" for offset, col in enumerate(cols)]
        for i in range(0, len(tagged), 6):
            print("  " + " | ".join(tagged[i : i + 6]))
    print(f"\nTotal columns covered: {covered} / {n_cols}")

    # -------------------------------------------------------------------------
    # 2. Columns with < 45% missing values (with exclusions)
    # -------------------------------------------------------------------------
    print_section(
        "2. COLUMNS WITH < 45% MISSING VALUES "
        "(EXCLUDING Serial, Indexno, Year, Isolate, ICU, AND COLS 723-805)"
    )
    low_miss_rows = []
    for idx, col in enumerate(df.columns):
        if col in EXCLUDED_NAMES or (EXCLUDED_INDEX_MIN <= idx <= EXCLUDED_INDEX_MAX):
            continue
        miss_pct = df[col].isna().mean() * 100.0
        if miss_pct < 45.0:
            s = df[col]
            nunique = s.nunique(dropna=True)
            if pd.api.types.is_numeric_dtype(s):
                summary = (
                    f"min={s.min():.2f}, med={s.median():.2f}, max={s.max():.2f}"
                )
            else:
                samples = [repr(v) for v in s.dropna().unique()[:5]]
                summary = "samples=[" + ", ".join(samples) + "]"
            low_miss_rows.append(
                (idx, col, str(s.dtype), f"{miss_pct:5.1f}%", nunique, summary)
            )

    print(f"Count: {len(low_miss_rows)} columns")
    print(
        f"{'Idx':>3} | {'Column':<24} | {'Dtype':<8} | {'Miss%':>6} | "
        f"{'Uniq':>4} | Summary"
    )
    print("-" * 90)
    for idx, col, dtype_str, miss_str, nunique, summary in low_miss_rows:
        print(
            f"{idx:>3} | {col:<24} | {dtype_str:<8} | {miss_str:>6} | "
            f"{nunique:>4} | {summary}"
        )

    # -------------------------------------------------------------------------
    # 3. Day-1 / Admission symptoms, vitals, labs, exposures with 45-60% missing
    # -------------------------------------------------------------------------
    print_section(
        "3. DAY-1 / ADMISSION SYMPTOMS, VITALS, LABS & EXPOSURES WITH 45-60% MISSINGNESS"
    )
    day1_indices = list(range(17, 187)) + list(range(466, 497))
    mid_miss_rows = []
    for idx in day1_indices:
        col = df.columns[idx]
        miss_pct = df[col].isna().mean() * 100.0
        if 45.0 <= miss_pct <= 60.0:
            s = df[col]
            nunique = s.nunique(dropna=True)
            if pd.api.types.is_numeric_dtype(s):
                summary = (
                    f"min={s.min():.2f}, med={s.median():.2f}, max={s.max():.2f}"
                )
            else:
                samples = [repr(v) for v in s.dropna().unique()[:5]]
                summary = "samples=[" + ", ".join(samples) + "]"
            mid_miss_rows.append(
                (idx, col, str(s.dtype), f"{miss_pct:5.1f}%", nunique, summary)
            )

    print(f"Count: {len(mid_miss_rows)} Day-1/admission columns in 45-60% missingness")
    print(
        f"{'Idx':>3} | {'Column':<24} | {'Dtype':<8} | {'Miss%':>6} | "
        f"{'Uniq':>4} | Summary"
    )
    print("-" * 90)
    for idx, col, dtype_str, miss_str, nunique, summary in mid_miss_rows:
        print(
            f"{idx:>3} | {col:<24} | {dtype_str:<8} | {miss_str:>6} | "
            f"{nunique:>4} | {summary}"
        )

    # -------------------------------------------------------------------------
    # 4. Value counts for Hospital, OPD, and Month broken down by Final
    # -------------------------------------------------------------------------
    print_section("4. VALUE COUNTS BY FINAL (Confirmed vs Not detected)")
    for col in ("Hospital", "OPD", "Month"):
        series = df[col].fillna("<MISSING>")
        ct = pd.crosstab(series, df["Final"])
        ct["Total"] = ct.sum(axis=1)
        if "Confirmed" in ct.columns:
            ct["Confirmed_%"] = (ct["Confirmed"] / ct["Total"] * 100.0).round(1)
        if col == "Month":
            month_order = [
                "January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December",
            ]
            ordered = [m for m in month_order if m in ct.index] + [
                idx for idx in ct.index if idx not in month_order
            ]
            ct = ct.loc[ordered]
        else:
            ct = ct.sort_values("Total", ascending=False)
        print(f"\n--- {col} x Final ---")
        print(ct.to_string())

    # -------------------------------------------------------------------------
    # 5. Non-numeric sentinel strings / suspicious codes in numeric-looking cols
    # -------------------------------------------------------------------------
    print_section(
        "5. NON-NUMERIC SENTINEL STRINGS & SUSPICIOUS CODES IN NUMERIC-LOOKING COLUMNS"
    )
    with DATA_PATH.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        raw_header = [h.lstrip("\ufeff") for h in next(reader)]
        raw_cols: list[list[str]] = [[] for _ in raw_header]
        for row in reader:
            for i, val in enumerate(row):
                if val != "":
                    raw_cols[i].append(val)

    print("A) Day-1 / baseline columns (idx 0-186, 466-496) mixing numeric & non-numeric strings:")
    found_mixed = False
    for idx in list(range(0, 187)) + list(range(466, 497)):
        vals = raw_cols[idx]
        if not vals:
            continue
        num_vals = [v for v in vals if is_numeric_string(v)]
        non_num_vals = [v for v in vals if not is_numeric_string(v)]
        sentinel_nums = Counter(
            v for v in num_vals if v in {"99", "99.", "99.0", "999", "999.", "999.0", "9999"}
        )
        if (num_vals and non_num_vals) or (
            non_num_vals and any(v in {"99", "99.", "99.0", "999", "999.0"} for v in vals)
        ):
            found_mixed = True
            non_num_counts = dict(Counter(non_num_vals))
            print(
                f"  - [{idx}] {raw_header[idx]}: "
                f"numeric_n={len(num_vals)}, non_numeric={non_num_counts}, "
                f"numeric_sentinel_99/999={dict(sentinel_nums)}"
            )
    if not found_mixed:
        print("  (None found)")

    print("\nB) Raw literal '99.' / '99.0' / '999.0' occurrences across ALL numeric-looking columns:")
    for idx, vals in enumerate(raw_cols):
        if not vals:
            continue
        num_vals = [v for v in vals if is_numeric_string(v)]
        if len(num_vals) < 5:
            continue
        sentinel_hits = Counter(
            v for v in vals if v in {"99.", "99.0", "999.", "999.0", "9999", "9999.0"}
        )
        if sentinel_hits:
            print(
                f"  - [{idx}] {raw_header[idx]}: total_non_empty={len(vals)}, "
                f"hits={dict(sentinel_hits)}"
            )


if __name__ == "__main__":
    main()
