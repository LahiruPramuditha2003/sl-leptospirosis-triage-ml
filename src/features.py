"""Reusable XAI-guided Clinical Feature Engineering transformer for Day-1 triage."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RETAINED_CORE_FEATURES = [
    "Month",
    "Age",
    "Sex",
    "OPD",
    "Possibleexposure",
    "Neckstiffnessad",
    "Hepatictendernessad",
    "WBCcount",
    "Plateletcount",
    "N",
    "L",
    "S.creatinine",
    "AST",
]

ENGINEERED_FEATURES = [
    "NLR",
    "Platelet_WBC_Ratio",
    "Shock_Index",
    "AST_ALT_Ratio",
    "Conjunctival_Suffusion",
    "Myalgia_Tenderness",
    "Jaundice_Any",
    "Renal_Oliguria",
    "Hallmark_Symptom_Count",
    "Exposure_Risk_Score",
    "Monsoon_Season",
]

FINAL_24_FEATURES = RETAINED_CORE_FEATURES + ENGINEERED_FEATURES

MONSOON_MAP = {
    **{m: "NE_Monsoon_Oct_Feb" for m in ("October", "November", "December", "January", "February")},
    **{m: "SW_Monsoon_May_Jun" for m in ("May", "June")},
    **{m: "Intermonsoon_Mar_Apr" for m in ("March", "April")},
    **{m: "Dry_Jul_Sep" for m in ("July", "August", "September")},
}

HALLMARK_SYMPTOM_GROUPS: list[list[str]] = [
    ["Feveronset", "Feverad"],
    ["Headacheonset", "Headachead"],
    ["Musclepainonset", "Muscletendernessonset", "Musclepainad", "Muscletendernessad"],
    ["Cnsuffusiononset", "Cnsuffusionad"],
    ["Jaundiceonset", "Jaundicead"],
    ["Oliguriaonset", "Anuriaonset", "OliguriaAd", "Anuriaad"],
    ["Rigorsonset", "Chillsonset", "Rigorsad", "Chillsad"],
    ["Neckstiffnessad"],
    ["Bleedingonset", "Bleedingad"],
    ["Nauseaonset", "Vomitingonset", "Nauseaad", "Vomitingadmission"],
    ["Diarrhoeaonset", "Diarrhoeaad"],
    ["Prostrationonset", "Prostrationad"],
    ["Coughonset", "SOBonset", "Coughad", "SOBadd"],
]


def _or_consolidate_yes_no(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Return 1.0 if any col == 'Yes', 0.0 if any col == 'No' and none 'Yes', else NaN."""
    present_cols = [c for c in cols if c in df.columns]
    if not present_cols:
        return pd.Series(np.nan, index=df.index, dtype=float)
    sub = df[present_cols]
    any_yes = (sub == "Yes").any(axis=1)
    any_no = (sub == "No").any(axis=1)
    out = pd.Series(np.nan, index=df.index, dtype=float)
    out.loc[any_no] = 0.0
    out.loc[any_yes] = 1.0
    return out


def _or_consolidate_rat(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Return 1.0 if any rat sighting col is non-null and != 'never', 0.0 if any == 'never', else NaN."""
    present_cols = [c for c in cols if c in df.columns]
    if not present_cols:
        return pd.Series(np.nan, index=df.index, dtype=float)
    sub = df[present_cols]
    non_null = sub.notna()
    any_present = (non_null & (sub != "never")).any(axis=1)
    any_never = (sub == "never").any(axis=1)
    out = pd.Series(np.nan, index=df.index, dtype=float)
    out.loc[any_never] = 0.0
    out.loc[any_present] = 1.0
    return out


def _get_col(df: pd.DataFrame, col: str) -> pd.Series:
    """Safely retrieve a column or return an all-NaN Series if absent."""
    if col in df.columns:
        return df[col]
    return pd.Series(np.nan, index=df.index, dtype=float)


def _safe_ratio(num: pd.Series, denom: pd.Series, min_denom: float) -> pd.Series:
    """Compute num / clip(denom, min_denom, None), preserving NaN if either operand is NaN."""
    n = pd.to_numeric(num, errors="coerce")
    d = pd.to_numeric(denom, errors="coerce")
    valid = n.notna() & d.notna()
    out = pd.Series(np.nan, index=num.index, dtype=float)
    out.loc[valid] = n.loc[valid] / np.clip(d.loc[valid], min_denom, None)
    return out


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transforms the 100 Day-1 clinical columns into 24 high-signal, clinician-friendly features."""

    def __init__(self) -> None:
        self.output_features_: list[str] = list(FINAL_24_FEATURES)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "ClinicalFeatureEngineer":
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.output_features_, dtype=object)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        out = pd.DataFrame(index=df.index)

        # 1. Retained 13 core clinical & lab features
        for col in RETAINED_CORE_FEATURES:
            if col in df.columns:
                out[col] = df[col]
            else:
                out[col] = np.nan

        # Ensure numeric dtypes for retained continuous cols
        for num_col in ("Age", "WBCcount", "Plateletcount", "N", "L", "S.creatinine", "AST"):
            out[num_col] = pd.to_numeric(out[num_col], errors="coerce")

        # 2. Composite ratios
        out["NLR"] = _safe_ratio(_get_col(df, "N"), _get_col(df, "L"), min_denom=1.0)
        out["Platelet_WBC_Ratio"] = _safe_ratio(
            _get_col(df, "Plateletcount"), _get_col(df, "WBCcount"), min_denom=500.0
        )
        out["Shock_Index"] = _safe_ratio(_get_col(df, "PRad"), _get_col(df, "SBPadd"), min_denom=50.0)
        out["AST_ALT_Ratio"] = _safe_ratio(_get_col(df, "AST"), _get_col(df, "ALT"), min_denom=1.0)

        # 3. Consolidated binary symptom indicators
        out["Conjunctival_Suffusion"] = _or_consolidate_yes_no(df, ["Cnsuffusiononset", "Cnsuffusionad"])
        out["Myalgia_Tenderness"] = _or_consolidate_yes_no(
            df, ["Musclepainonset", "Muscletendernessonset", "Musclepainad", "Muscletendernessad"]
        )
        out["Jaundice_Any"] = _or_consolidate_yes_no(df, ["Jaundiceonset", "Jaundicead"])
        out["Renal_Oliguria"] = _or_consolidate_yes_no(
            df, ["Oliguriaonset", "Anuriaonset", "OliguriaAd", "Anuriaad"]
        )

        # 4. Hallmark Symptom Count across 13 Day-1 clinical symptom domains
        symptom_matrix = pd.concat(
            [_or_consolidate_yes_no(df, grp) for grp in HALLMARK_SYMPTOM_GROUPS],
            axis=1,
        )
        all_sym_missing = symptom_matrix.isna().all(axis=1)
        sym_count = symptom_matrix.fillna(0.0).sum(axis=1)
        sym_count.loc[all_sym_missing] = np.nan
        out["Hallmark_Symptom_Count"] = sym_count

        # 5. Weighted & normalized Exposure Risk Score (0..1 scale)
        poss_exp = _or_consolidate_yes_no(df, ["Possibleexposure"])
        paddy_exp = _or_consolidate_yes_no(
            df, ["Paddyfieldexposure", "Homeworkingpaddyfield", "WorkPlaceworkingpaddyfield"]
        )
        water_exp = _or_consolidate_yes_no(
            df, ["Floodexposure", "Marshlandexposure", "Wetsoilexposure", "Stagnantwaterexposure"]
        )
        rat_exp = _or_consolidate_rat(df, ["Rathome", "RatWorkplace", "RatNeighbourhood"])

        barefoot = pd.Series(np.nan, index=df.index, dtype=float)
        if "Walkingbarefootoutdoor" in df.columns:
            bf_valid = df["Walkingbarefootoutdoor"].notna()
            barefoot.loc[bf_valid] = (
                df.loc[bf_valid, "Walkingbarefootoutdoor"].isin(["often", "always"]).astype(float)
            )

        exp_domains = [
            (poss_exp, 2.0),
            (paddy_exp, 2.0),
            (water_exp, 1.5),
            (rat_exp, 1.5),
            (barefoot, 1.0),
        ]
        weighted_active = pd.Series(0.0, index=df.index, dtype=float)
        weighted_avail = pd.Series(0.0, index=df.index, dtype=float)
        for indicator, weight in exp_domains:
            avail = indicator.notna()
            weighted_avail.loc[avail] += weight
            weighted_active.loc[avail] += indicator.loc[avail] * weight

        exp_score = pd.Series(np.nan, index=df.index, dtype=float)
        has_avail = weighted_avail > 0
        exp_score.loc[has_avail] = weighted_active.loc[has_avail] / weighted_avail.loc[has_avail]

        # Explicit rule: 0 when Possibleexposure=='No' and no sub-exposures are active
        sub_active = (
            (paddy_exp == 1.0) | (water_exp == 1.0) | (rat_exp == 1.0) | (barefoot == 1.0)
        )
        no_exp_mask = (poss_exp == 0.0) & (~sub_active)
        exp_score.loc[no_exp_mask] = 0.0
        out["Exposure_Risk_Score"] = exp_score

        # 6. Monsoon Season
        out["Monsoon_Season"] = _get_col(df, "Month").map(MONSOON_MAP).astype("object")

        assert list(out.columns) == FINAL_24_FEATURES
        return out
