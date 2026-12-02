"""Data ingestion, strict Day-1 leakage firewall, clinical sanitization, and stratified splitting.

Run as:
    python -m src.preprocess
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "params.yaml"

CONTEXT_DEMOGRAPHICS_COLS = [
    "Month",
    "OPD",
    "Sex",
    "Age",
    "Income",
    "Education",
    "TertiaryEducation",
    "Prophylactics",
    "Pasttreatments",
    "Pastantibiotics",
    "Chronicillness",
]

EXPOSURE_COLS = [
    "Possibleexposure",
    "Paddyfieldexposure",
    "Floodexposure",
    "Marshlandexposure",
    "Wetsoilexposure",
    "Stagnantwaterexposure",
    "Naturalrunningwaterexposure",
    "Walkingbarefootoutdoor",
    "Rathome",
    "RatWorkplace",
    "RatNeighbourhood",
    "CattleHandle",
    "Doghandle",
    "Homeworkingpaddyfield",
    "WorkPlaceworkingpaddyfield",
]

VITAL_COLS = ["PRad", "SBPadd", "DBPadd"]

LAB_COLS = [
    "WBCcount",
    "Ncount",
    "N",
    "Lcount",
    "L",
    "Plateletcount",
    "PCV",
    "RBC",
    "Na",
    "K",
    "AST",
    "ALT",
    "S.creatinine",
    "B.urea",
    "CRP",
    "ESR",
    "T.Bilirubin",
    "Puscells",
]


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML pipeline configuration."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_raw_data(raw_path: Path) -> pd.DataFrame:
    """Load raw CSV while preserving literal 'None' strings (e.g., TertiaryEducation)."""
    return pd.read_csv(
        raw_path,
        encoding="utf-8-sig",
        low_memory=False,
        keep_default_na=False,
        na_values=["", "NA", "N/A", "nan", "NaN", "null", "NULL"],
    )


def get_day1_feature_groups(raw_columns: pd.Index) -> dict[str, list[str]]:
    """Define explicit, leakage-free Day-1 feature groups from raw schema."""
    onset_cols = list(raw_columns[131:155])
    assert len(onset_cols) == 24 and onset_cols[0] == "Feveronset" and onset_cols[-1] == "Confusiononset"

    ad_symptom_cols = list(raw_columns[155:183]) + [raw_columns[186]]
    assert (
        len(ad_symptom_cols) == 29
        and ad_symptom_cols[0] == "Feverad"
        and ad_symptom_cols[-2] == "Chestpainad"
        and ad_symptom_cols[-1] == "Bleedingad"
    )

    return {
        "context_demographics": CONTEXT_DEMOGRAPHICS_COLS,
        "exposure_history": EXPOSURE_COLS,
        "onset_symptoms": onset_cols,
        "admission_symptoms": ad_symptom_cols,
        "day1_vitals": VITAL_COLS,
        "day1_labs": LAB_COLS,
    }


def assert_leakage_firewall(output_cols: list[str], raw_columns: pd.Index) -> None:
    """Assert zero confirmatory, longitudinal (Days 2-10), or forbidden ID/outcome columns remain."""
    confirmatory_cols = set(raw_columns[722:806]) | {"Isolate"}
    longitudinal_cols = set(raw_columns[187:466]) | set(raw_columns[497:722])
    forbidden_id_outcome_cols = {
        "Serial",
        "Indexno",
        "Year",
        "ICU",
        "WBC_first_day",
        "WBCCount1",
        "Final",
    }

    out_set = set(output_cols)
    leaked_conf = out_set & confirmatory_cols
    leaked_long = out_set & longitudinal_cols
    leaked_forbidden = out_set & forbidden_id_outcome_cols

    assert not leaked_conf, f"Leakage Firewall violation (confirmatory cols): {sorted(leaked_conf)}"
    assert not leaked_long, f"Leakage Firewall violation (longitudinal cols): {sorted(leaked_long)}"
    assert not leaked_forbidden, f"Leakage Firewall violation (ID/outcome cols): {sorted(leaked_forbidden)}"


def standardize_whitespace(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Strip leading/trailing and collapse internal whitespace on non-null object values."""
    df = df.copy()
    changed_cells = 0
    for col in df.select_dtypes(include=["object"]).columns:
        non_null = df[col].notna()
        original = df.loc[non_null, col].astype(str)
        cleaned = original.str.strip().str.replace(r"\s+", " ", regex=True)
        changed_cells += int((original != cleaned).sum())
        df.loc[non_null, col] = cleaned
    return df, changed_cells


def sanitize_tertiary_education(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Replace sentinel codes ('99.0' / 99.0) in TertiaryEducation with NaN."""
    s = series.copy()
    sentinel_mask = s.isin(["99.0", "99.", "99", 99.0, 99])
    count = int(sentinel_mask.sum())
    s.loc[sentinel_mask] = np.nan
    return s, {"sentinel_99_to_nan": count}


def _map_puscell_value(val: Any) -> tuple[Any, str]:
    """Map raw Puscells entry to standardized clinical category and return transition tag."""
    if pd.isna(val):
        return np.nan, "already_nan"
    text = str(val).strip()
    if text in {"99.0", "99.", "99"}:
        return np.nan, "sentinel_99_to_nan"
    if text == "Fiel":
        return "Field_full", "fiel_to_field_full"
    if text == "occ":
        return "Occasional", "occ_to_occasional"
    try:
        num = float(text)
    except ValueError:
        return text, "unmapped_string"
    if num == 0:
        return "None (0)", "num_0_to_none"
    if 1 <= num <= 3:
        return "Low (1-3)", "num_1_3_to_low"
    if num > 3:
        return "Elevated (>3)", "num_gt3_to_elevated"
    return np.nan, "negative_to_nan"


def sanitize_puscells(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Standardize Puscells microscopy values into clean clinical categories."""
    mapped_vals: list[Any] = []
    counts: dict[str, int] = {}
    for val in series:
        new_val, tag = _map_puscell_value(val)
        mapped_vals.append(new_val)
        if tag != "already_nan":
            counts[tag] = counts.get(tag, 0) + 1
    return pd.Series(mapped_vals, index=series.index, dtype="object"), counts


def apply_plausibility_bounds(
    df: pd.DataFrame, bounds: dict[str, list[float]]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Nullify physiologically impossible values outside configured [low, high] bounds."""
    df = df.copy()
    sanitized_counts: dict[str, int] = {}
    for col, (low, high) in bounds.items():
        if col not in df.columns:
            continue
        numeric_col = pd.to_numeric(df[col], errors="coerce")
        out_of_range = numeric_col.notna() & ((numeric_col < low) | (numeric_col > high))
        n_bad = int(out_of_range.sum())
        sanitized_counts[col] = n_bad
        numeric_col.loc[out_of_range] = np.nan
        df[col] = numeric_col
    return df, sanitized_counts


def run_preprocessing(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Execute end-to-end Day-1 dataset cleaning, leakage validation, and 80/20 splitting."""
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    bounds = cfg["cleaning"]["plausibility_bounds"]

    raw_path = ROOT_DIR / data_cfg["raw_path"]
    processed_path = ROOT_DIR / data_cfg["processed_path"]
    train_path = ROOT_DIR / data_cfg["train_path"]
    test_path = ROOT_DIR / data_cfg["test_path"]
    target_col = data_cfg["target_col"]
    audit_only_cols = list(data_cfg["audit_only_cols"])

    raw_df = load_raw_data(raw_path)
    feature_groups = get_day1_feature_groups(raw_df.columns)

    # Map target
    target_map = {"Confirmed": 1, "Not detected": 0}
    target_series = raw_df["Final"].map(target_map)
    assert target_series.isna().sum() == 0, "Unexpected null/unmapped values in Final!"
    target_series = target_series.astype(int)
    n_pos = int((target_series == 1).sum())
    n_neg = int((target_series == 0).sum())
    assert n_pos == 591 and n_neg == 1143, f"Unexpected target counts: pos={n_pos}, neg={n_neg}"

    # Assemble Day-1 leakage-free DataFrame
    selected_feature_cols = [col for cols in feature_groups.values() for col in cols]
    ordered_cols = audit_only_cols + selected_feature_cols
    assert len(ordered_cols) == len(set(ordered_cols)), "Duplicate columns in feature selection!"

    clean_df = raw_df[ordered_cols].copy()
    clean_df[target_col] = target_series

    # Enforce leakage firewall
    assert_leakage_firewall(list(clean_df.columns), raw_df.columns)

    # Whitespace standardization
    clean_df, ws_changed = standardize_whitespace(clean_df)

    # Sentinel & clinical category sanitization
    clean_df["TertiaryEducation"], tert_counts = sanitize_tertiary_education(
        clean_df["TertiaryEducation"]
    )
    clean_df["Puscells"], pus_counts = sanitize_puscells(clean_df["Puscells"])
    clean_df, bound_counts = apply_plausibility_bounds(clean_df, bounds)

    # Ensure output directory exists and save full cleaned dataset
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(processed_path, index=False)

    # Deterministic Stratified 80/20 split
    train_df, test_df = train_test_split(
        clean_df,
        test_size=float(data_cfg["test_size"]),
        stratify=clean_df[target_col],
        random_state=int(data_cfg["random_state"]),
    )
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    # Summary output
    print("=" * 88)
    print("DAY-1 LEPTOSPIROSIS PREPROCESSING SUMMARY")
    print("=" * 88)
    print(f"Raw input shape           : {raw_df.shape}")
    print(f"Cleaned Day-1 output shape: {clean_df.shape} "
          f"({len(audit_only_cols)} audit-only + {len(selected_feature_cols)} features + 1 target)")
    print(f"Saved full dataset        : {processed_path}")
    print(f"Saved train split         : {train_path} -> {train_df.shape}")
    print(f"Saved test split          : {test_path} -> {test_df.shape}")
    print("Leakage firewall checks   : PASSED (0 confirmatory, 0 Days 2-10, 0 ID/outcome cols)")

    print("\nClass balance (leptospirosis_confirmed):")
    for split_name, split_df in [("Full", clean_df), ("Train", train_df), ("Test", test_df)]:
        pos = int((split_df[target_col] == 1).sum())
        neg = int((split_df[target_col] == 0).sum())
        tot = len(split_df)
        print(f"  {split_name:<5}: Total={tot:4d} | Pos={pos:3d} ({pos/tot*100:5.2f}%) | "
              f"Neg={neg:4d} ({neg/tot*100:5.2f}%)")

    print("\nSanitized anomalies & sentinel conversions:")
    print(f"  Whitespace standardized cells : {ws_changed}")
    print(f"  TertiaryEducation             : {tert_counts}")
    print(f"  Puscells                      : {pus_counts}")
    print("  Physiological bounds -> NaN   :")
    total_oob = 0
    for col, cnt in bound_counts.items():
        low, high = bounds[col]
        total_oob += cnt
        print(f"    - {col:<14} [{low}, {high}]: {cnt} out-of-range cell(s) -> NaN")
    print(f"  Total out-of-range numeric cells nullified: {total_oob}")

    print("\nMissingness summary by feature group (clean full dataset):")
    group_map = {"audit_only": audit_only_cols, **feature_groups}
    for grp_name, cols in group_map.items():
        miss_rates = clean_df[cols].isna().mean() * 100.0
        print(
            f"  {grp_name:<22} ({len(cols):2d} cols): "
            f"mean={miss_rates.mean():5.1f}%, min={miss_rates.min():5.1f}%, max={miss_rates.max():5.1f}%"
        )


if __name__ == "__main__":
    run_preprocessing()
