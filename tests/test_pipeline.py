"""Automated pipeline and UI tests for feature engineering, inference, zero-division safety, leakage, and Streamlit App."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.features import FINAL_24_FEATURES, ClinicalFeatureEngineer

ROOT_DIR = Path(__file__).resolve().parent.parent
NA_TOKENS = ["", "NA", "N/A", "nan", "NaN", "null", "NULL"]


def _load_clean_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        low_memory=False,
        keep_default_na=False,
        na_values=NA_TOKENS,
    )


def test_feature_engineer_exact_24_and_missing_labs() -> None:
    """ClinicalFeatureEngineer outputs exact 24 features and handles missing labs without crashing."""
    train_df = _load_clean_csv(ROOT_DIR / "data" / "processed" / "train.csv")
    X_raw = train_df.drop(columns=["Hospital", "Ethnicity", "leptospirosis_confirmed"])

    fe = ClinicalFeatureEngineer().fit(X_raw)
    X_24 = fe.transform(X_raw)
    assert list(X_24.columns) == FINAL_24_FEATURES
    assert X_24.shape == (len(train_df), 24)

    X_missing_labs = X_raw.iloc[:5].copy()
    lab_vital_cols = [
        "WBCcount", "Ncount", "N", "Lcount", "L", "Plateletcount",
        "PCV", "RBC", "Na", "K", "AST", "ALT", "S.creatinine",
        "B.urea", "CRP", "ESR", "T.Bilirubin", "Puscells",
        "PRad", "SBPadd", "DBPadd",
    ]
    for col in lab_vital_cols:
        X_missing_labs[col] = np.nan

    X_missing_24 = fe.transform(X_missing_labs)
    assert list(X_missing_24.columns) == FINAL_24_FEATURES
    assert X_missing_24.shape == (5, 24)
    assert X_missing_24["NLR"].isna().all()
    assert X_missing_24["Platelet_WBC_Ratio"].isna().all()
    assert X_missing_24["Shock_Index"].isna().all()
    assert X_missing_24["AST_ALT_Ratio"].isna().all()


def test_all_nan_and_zero_denominator_safety() -> None:
    """Verify all-NaN patient row and L=0/SBPadd=0/WBCcount=0/ALT=0 produce finite predictions."""
    fe = joblib.load(ROOT_DIR / "models" / "feature_engineer.joblib")
    ebm = joblib.load(ROOT_DIR / "models" / "ebm_final_production.joblib")
    raw_cols = list(fe.feature_names_in_)

    # (a) Completely blank / all-NaN patient
    df_all_nan = pd.DataFrame([{c: np.nan for c in raw_cols}], columns=raw_cols)
    x_nan_24 = fe.transform(df_all_nan)
    assert list(x_nan_24.columns) == FINAL_24_FEATURES
    assert x_nan_24.shape == (1, 24)
    prob_nan = float(ebm.predict_proba(x_nan_24)[0, 1])
    assert 0.0 <= prob_nan <= 1.0
    unc_nan = ebm.predict_with_uncertainty(x_nan_24)
    assert unc_nan.shape == (1, 2) and np.all(np.isfinite(unc_nan))
    loc_nan = ebm.explain_local(x_nan_24)
    assert len(loc_nan.data(0)["scores"]) == len(ebm.term_names_)

    # (b) Zero denominators: L=0, SBPadd=0, WBCcount=0, ALT=0
    df_zero = df_all_nan.copy()
    df_zero["Month"] = "November"
    df_zero["N"] = 80.0
    df_zero["L"] = 0.0
    df_zero["PRad"] = 100.0
    df_zero["SBPadd"] = 0.0
    df_zero["Plateletcount"] = 50000.0
    df_zero["WBCcount"] = 0.0
    df_zero["AST"] = 100.0
    df_zero["ALT"] = 0.0

    x_zero_24 = fe.transform(df_zero)
    for ratio_col in ("NLR", "Shock_Index", "Platelet_WBC_Ratio", "AST_ALT_Ratio"):
        val = float(x_zero_24[ratio_col].iloc[0])
        assert np.isfinite(val), f"Non-finite ratio for {ratio_col}: {val}"
    assert x_zero_24["NLR"].iloc[0] == 80.0
    assert x_zero_24["Shock_Index"].iloc[0] == 2.0
    assert x_zero_24["Platelet_WBC_Ratio"].iloc[0] == 100.0
    assert x_zero_24["AST_ALT_Ratio"].iloc[0] == 100.0
    prob_zero = float(ebm.predict_proba(x_zero_24)[0, 1])
    assert 0.0 <= prob_zero <= 1.0


def test_production_ebm_inference_and_local_xai() -> None:
    """Production EBM loads cleanly and returns valid probabilities and local explanations."""
    fe = joblib.load(ROOT_DIR / "models" / "feature_engineer.joblib")
    ebm = joblib.load(ROOT_DIR / "models" / "ebm_final_production.joblib")
    with (ROOT_DIR / "models" / "production_metadata.json").open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    assert metadata["n_features"] == 24
    assert metadata["feature_names"] == FINAL_24_FEATURES
    assert 0.0 < metadata["clinical_f2_threshold"] < 1.0

    test_df = _load_clean_csv(ROOT_DIR / "data" / "processed" / "test.csv")
    X_raw = test_df.drop(columns=["Hospital", "Ethnicity", "leptospirosis_confirmed"]).iloc[:4].copy()

    for col in ["WBCcount", "Plateletcount", "N", "L", "S.creatinine", "AST", "ALT", "PRad", "SBPadd"]:
        X_raw.loc[X_raw.index[2:], col] = np.nan

    X_24 = fe.transform(X_raw)
    probs = ebm.predict_proba(X_24)[:, 1]
    assert probs.shape == (4,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    unc = ebm.predict_with_uncertainty(X_24)
    assert unc.shape == (4, 2)
    assert np.all(np.isfinite(unc))

    local_exp = ebm.explain_local(X_24)
    for idx in range(4):
        d = local_exp.data(idx)
        assert len(d["names"]) == len(ebm.term_names_)
        assert len(d["scores"]) == len(ebm.term_names_)


def test_processed_dataset_leakage_firewall() -> None:
    """Verify zero confirmatory, longitudinal, or forbidden outcome/ID columns exist."""
    df = _load_clean_csv(ROOT_DIR / "data" / "processed" / "sl_leptospirosis_day1_triage.csv")
    cols = set(df.columns)

    forbidden_cols = {
        "WPqPCRDiagnosis",
        "UrineqPCRDiagnosis",
        "CultureqPCRDia",
        "SerumqPCRDiagnosis",
        "UFqPCRDiag",
        "Isolate",
        "MAT_set_1",
        "Final",
        "Serial",
        "Indexno",
        "Year",
        "ICU",
        "WBC_first_day",
        "WBCCount1",
        "Fever2",
        "SBP2",
        "WBCcount2",
        "S.Cr2",
    }
    assert not (cols & forbidden_cols), f"Leaked columns detected: {sorted(cols & forbidden_cols)}"
    assert df.shape == (1734, 103)
    assert int(df["leptospirosis_confirmed"].sum()) == 591
    assert df["leptospirosis_confirmed"].isna().sum() == 0


def test_streamlit_app_ui_flow_and_presets() -> None:
    """Verify initial blank state, manual submit, clear/reset, and all 3 sample presets in AppTest."""
    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert at.session_state["submitted"] is False
    # Tab 1 prediction KPIs must NOT appear before submit (only Tab 3's 4 benchmark metrics exist = 4)
    tab1_metric_labels = {m.label for m in at.metric}
    assert "Estimated Leptospirosis Risk" not in tab1_metric_labels

    # Verify inputs start empty
    assert at.session_state["Month"] is None
    assert at.session_state["Age"] is None
    assert at.session_state["Sex"] is None
    assert at.session_state["WBCcount"] is None

    # Manual entry + Submit click
    at.selectbox(key="Month").set_value("November").run()
    at.number_input(key="Age").set_value(40).run()
    at.selectbox(key="Sex").set_value("Male").run()
    at.number_input(key="WBCcount").set_value(12500.0).run()

    assess_btn = [b for b in at.button if "Assess Leptospirosis Risk" in b.label][0]
    assess_btn.click().run()
    assert not at.exception
    assert at.session_state["submitted"] is True
    assert "Estimated Leptospirosis Risk" in {m.label for m in at.metric}

    # Clear / Reset button click
    reset_btn = [b for b in at.button if "Clear / Reset Form" in b.label][0]
    reset_btn.click().run()
    assert not at.exception
    assert at.session_state["submitted"] is False
    assert at.session_state["Month"] is None
    assert at.session_state["Age"] is None
    assert at.session_state["WBCcount"] is None
    assert "Estimated Leptospirosis Risk" not in {m.label for m in at.metric}

    # Click all 3 sample presets
    preset_labels = [
        "High-Risk Paddy Farmer",
        "Ambiguous Febrile Admission",
        "Low-Risk Dry-Season Fever",
    ]
    preset_risks: dict[str, float] = {}
    for p_lbl in preset_labels:
        btn = [b for b in at.button if p_lbl in b.label][0]
        btn.click().run()
        assert not at.exception
        assert at.session_state["submitted"] is True
        risk_metric = [m for m in at.metric if m.label == "Estimated Leptospirosis Risk"][0]
        preset_risks[p_lbl] = float(risk_metric.value.rstrip("%"))

    assert preset_risks["High-Risk Paddy Farmer"] > preset_risks["Ambiguous Febrile Admission"]
    assert preset_risks["Ambiguous Febrile Admission"] > preset_risks["Low-Risk Dry-Season Fever"]
