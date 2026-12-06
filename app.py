"""Streamlit Clinical Decision-Support App: Ceylon Paper & Botanical Editorial Edition."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

HF_URL = "https://huggingface.co/datasets/LahiruPramuditha2003/sl-leptospirosis-triage-app"
DAGSHUB_URL = "https://dagshub.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml.mlflow"
GITHUB_URL = "https://github.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml"

# Ceylon Paper & Botanical Palette
PAPER_BG = "#F7F5F0"
STONE_BG = "#EFECE4"
CARD_WHITE = "#FFFFFF"
BORDER_SAND = "#DFD9CE"
GRID_WARM = "#E5E0D8"
INK_CHARCOAL = "#1E1E1C"
INK_MUTED = "#5C5B55"
PINE_PRIMARY = "#1B4332"
PINE_SAGE = "#2D6A4F"
TERRACOTTA = "#B5382A"
OCHRE_MOD = "#9A6700"

st.set_page_config(
    page_title="Day-1 Leptospirosis Triage — Sri Lanka Clinical Decision Support",
    page_icon="🩺",
    layout="wide",
)

EDITORIAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Newsreader:opsz,wght@6..72,500;6..72,600;6..72,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: #1E1E1C;
}

.stApp {
    background-color: #F7F5F0;
}

[data-testid="stSidebar"] {
    background-color: #EFECE4;
    border-right: 1px solid #DFD9CE;
}

h1, h2, h3, .editorial-serif {
    font-family: 'Newsreader', Georgia, "Times New Roman", serif !important;
    color: #1E1E1C !important;
    letter-spacing: -0.015em;
}

code, .mono-pill, .mono-hint, [data-testid="stMetricDelta"] {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
}

/* Masthead Header */
.masthead {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1rem;
    padding: 0.4rem 0 1.05rem 0;
    margin-bottom: 0.85rem;
    border-bottom: 1px solid #DFD9CE;
}
.masthead-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #1B4332;
    margin-bottom: 0.25rem;
}
.masthead-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 2.05rem;
    font-weight: 600;
    line-height: 1.15;
    color: #1E1E1C;
    margin: 0 0 0.28rem 0;
}
.masthead-sub {
    font-size: 0.94rem;
    color: #5C5B55;
    margin: 0;
    max-width: 720px;
}
.pill-group {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
}
.editorial-pill {
    display: inline-block;
    background: #FFFFFF;
    color: #1E1E1C !important;
    text-decoration: none !important;
    border: 1px solid #DFD9CE;
    border-radius: 999px;
    padding: 0.32rem 0.8rem;
    font-size: 0.79rem;
    font-weight: 600;
    transition: border-color 0.15s ease, color 0.15s ease;
}
.editorial-pill:hover {
    border-color: #1B4332;
    color: #1B4332 !important;
}

/* Editorial Underline Tabs */
[data-baseweb="tab-list"] {
    gap: 1.5rem;
    border-bottom: 1px solid #DFD9CE;
    background-color: transparent;
}
[data-baseweb="tab"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.92rem !important;
    font-weight: 600 !important;
    color: #5C5B55 !important;
    background-color: transparent !important;
    padding: 0.55rem 0.15rem !important;
    border-bottom: 2px solid transparent !important;
}
[data-baseweb="tab"][aria-selected="true"] {
    color: #1B4332 !important;
    border-bottom: 2px solid #1B4332 !important;
}
[data-baseweb="tab-highlight"] {
    background-color: #1B4332 !important;
}

/* Flat Crisp White Editorial Cards for st.container(border=True) */
[data-testid="stVerticalBlockBorderWrapper"] > div:has(> [data-testid="stVerticalBlock"]) {
    background-color: #FFFFFF;
    border: 1px solid #DFD9CE !important;
    border-radius: 8px !important;
    box-shadow: none !important;
}

.card-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #1B4332;
    border-bottom: 1px solid #EFECE4;
    padding-bottom: 0.45rem;
    margin-bottom: 0.75rem;
}

.mono-hint {
    font-size: 0.78rem;
    color: #5C5B55;
    margin-bottom: 0.65rem;
}

/* Minimalist KPI Metric Cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #DFD9CE;
    border-radius: 8px;
    padding: 0.95rem 1.1rem;
}
[data-testid="stMetricLabel"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #5C5B55 !important;
}
[data-testid="stMetricValue"] {
    font-family: 'Newsreader', Georgia, serif !important;
    font-size: 2.0rem !important;
    font-weight: 600 !important;
    color: #1E1E1C !important;
}
[data-testid="stMetricDelta"] {
    font-size: 0.76rem !important;
}

/* Editorial Verdict Strip */
.verdict-card {
    background: #FFFFFF;
    border: 1px solid #DFD9CE;
    border-radius: 8px;
    padding: 1.05rem 1.25rem;
    margin-bottom: 1rem;
}
.verdict-high {
    border-left: 5px solid #B5382A;
}
.verdict-mod {
    border-left: 5px solid #9A6700;
}
.verdict-low {
    border-left: 5px solid #2D6A4F;
}
.verdict-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    margin-bottom: 0.25rem;
}
.verdict-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.35rem;
    font-weight: 600;
    color: #1E1E1C;
    margin: 0 0 0.35rem 0;
}
.verdict-body {
    font-size: 0.92rem;
    color: #1E1E1C;
    margin: 0 0 0.55rem 0;
    line-height: 1.5;
}
.mono-pill {
    display: inline-block;
    background: #F7F5F0;
    border: 1px solid #DFD9CE;
    border-radius: 999px;
    padding: 0.2rem 0.65rem;
    font-size: 0.74rem;
    color: #5C5B55;
}

/* Buttons */
button[kind="primary"] {
    background-color: #1B4332 !important;
    border: 1px solid #1B4332 !important;
    color: #FFFFFF !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
}
button[kind="primary"]:hover {
    background-color: #2D6A4F !important;
    border-color: #2D6A4F !important;
}
button[kind="secondary"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DFD9CE !important;
    color: #1E1E1C !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    text-align: left !important;
}
button[kind="secondary"]:hover {
    border-color: #1B4332 !important;
    color: #1B4332 !important;
}

/* Sidebar preset sub-caption & footer */
.preset-sub {
    font-size: 0.75rem;
    color: #5C5B55;
    margin: -0.35rem 0 0.55rem 0.15rem;
    line-height: 1.35;
}
.sidebar-spec {
    background: #F7F5F0;
    border: 1px solid #DFD9CE;
    border-radius: 6px;
    padding: 0.65rem 0.75rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    color: #5C5B55;
    line-height: 1.5;
}

/* Editorial Insight Cards */
.insight-card {
    background: #FFFFFF;
    border: 1px solid #DFD9CE;
    border-top: 3px solid #1B4332;
    border-radius: 8px;
    padding: 0.95rem 1.05rem;
    height: 100%;
}
.insight-card h4 {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.08rem;
    margin: 0 0 0.4rem 0;
    color: #1E1E1C;
}
.insight-card p {
    font-size: 0.87rem;
    color: #5C5B55;
    margin: 0;
    line-height: 1.48;
}
.disclaimer-box {
    background: #FFFFFF;
    border: 1px solid #DFD9CE;
    border-left: 5px solid #9A6700;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    font-size: 0.9rem;
    color: #1E1E1C;
}
</style>
"""

MONTH_OPTIONS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

CARE_SETTING_MAP = {
    "Hospital Ward (Inpatient)": "Inward",
    "Outpatient Clinic (OPD)": "OPD",
}

RAT_OPTIONS_MAP = {
    "Never": "never",
    "Once a week or less": "once a week or less",
    "More than once a week": ">once a week",
    "Daily": "daily",
}

BAREFOOT_OPTIONS_MAP = {
    "Never": "never",
    "Rarely": "rarely",
    "Often": "often",
    "Always": "always",
}

CLINICAL_LABELS: dict[str, str] = {
    "Month": "Admission Month",
    "Monsoon_Season": "Sri Lanka Monsoon Season",
    "Age": "Patient Age (years)",
    "Sex": "Biological Sex",
    "OPD": "Hospital Care Setting",
    "Possibleexposure": "Mud / Paddy / Flood / Rodent Exposure",
    "Exposure_Risk_Score": "Composite Environmental Exposure Score",
    "Neckstiffnessad": "Neck Stiffness (Meningeal Irritation)",
    "Hepatictendernessad": "Upper-Right Abdominal / Liver Tenderness",
    "Conjunctival_Suffusion": "Red Eyes Without Pus (Conjunctival Suffusion)",
    "Myalgia_Tenderness": "Severe Calf / Muscle Pain (Myalgia)",
    "Jaundice_Any": "Yellowing of Eyes or Skin (Jaundice)",
    "Renal_Oliguria": "Markedly Reduced Urine Output (Oliguria)",
    "Hallmark_Symptom_Count": "Total Day-1 Hallmark Symptoms",
    "WBCcount": "White Blood Cell Count (cells/µL)",
    "Plateletcount": "Platelet Count (cells/µL)",
    "N": "Neutrophils (%)",
    "L": "Lymphocytes (%)",
    "S.creatinine": "Serum Creatinine (µmol/L)",
    "AST": "AST Liver Enzyme (U/L)",
    "NLR": "Neutrophil-to-Lymphocyte Ratio (NLR)",
    "Platelet_WBC_Ratio": "Platelet-to-WBC Ratio",
    "Shock_Index": "Shock Index (Pulse / SBP)",
    "AST_ALT_Ratio": "AST / ALT Liver Ratio",
}

OPTIONAL_LAB_KEYS = [
    "WBCcount", "Plateletcount", "N", "L",
    "S.creatinine", "AST", "ALT", "PRad", "SBPadd",
]

EMPTY_STATE: dict[str, Any] = {
    "submitted": False,
    "Month": None,
    "Age": None,
    "Sex": None,
    "care_setting": None,
    "Possibleexposure": None,
    "Paddyfieldexposure": None,
    "Floodexposure": None,
    "Wetsoilexposure": None,
    "Stagnantwaterexposure": None,
    "rat_home_label": None,
    "barefoot_label": None,
    "sym_conj": False,
    "sym_myalgia": False,
    "sym_neck": False,
    "sym_hepatic": False,
    "sym_jaundice": False,
    "sym_oliguria": False,
    "sym_rigors": False,
    "sym_headache": False,
    "sym_vomit": False,
    "sym_bleeding": False,
    "WBCcount": None,
    "Plateletcount": None,
    "N": None,
    "L": None,
    "S.creatinine": None,
    "AST": None,
    "ALT": None,
    "PRad": None,
    "SBPadd": None,
}

PRESETS: dict[str, dict[str, Any]] = {
    "high_risk": {
        **EMPTY_STATE,
        "submitted": True,
        "Month": "November",
        "Age": 42,
        "Sex": "Male",
        "care_setting": "Hospital Ward (Inpatient)",
        "Possibleexposure": "Yes",
        "Paddyfieldexposure": "Yes",
        "Floodexposure": "Yes",
        "Wetsoilexposure": "Yes",
        "Stagnantwaterexposure": "Yes",
        "rat_home_label": "Daily",
        "barefoot_label": "Often",
        "sym_conj": True,
        "sym_myalgia": True,
        "sym_neck": True,
        "sym_hepatic": True,
        "sym_jaundice": False,
        "sym_oliguria": False,
        "sym_rigors": True,
        "sym_headache": True,
        "sym_vomit": False,
        "sym_bleeding": False,
        "WBCcount": 13800.0,
        "Plateletcount": 68000.0,
        "N": 84.0,
        "L": 10.0,
        "S.creatinine": 168.0,
        "AST": 112.0,
        "ALT": 72.0,
        "PRad": 104.0,
        "SBPadd": 100.0,
    },
    "moderate": {
        **EMPTY_STATE,
        "submitted": True,
        "Month": "June",
        "Age": 34,
        "Sex": "Male",
        "care_setting": "Hospital Ward (Inpatient)",
        "Possibleexposure": "Yes",
        "Paddyfieldexposure": "No",
        "Floodexposure": "No",
        "Wetsoilexposure": "Yes",
        "Stagnantwaterexposure": "No",
        "rat_home_label": "Once a week or less",
        "barefoot_label": "Rarely",
        "sym_conj": False,
        "sym_myalgia": True,
        "sym_neck": False,
        "sym_hepatic": False,
        "sym_jaundice": False,
        "sym_oliguria": False,
        "sym_rigors": False,
        "sym_headache": True,
        "sym_vomit": False,
        "sym_bleeding": False,
        "WBCcount": 8900.0,
        "Plateletcount": 128000.0,
        "N": 74.0,
        "L": 18.0,
        "S.creatinine": 102.0,
        "AST": 58.0,
        "ALT": None,
        "PRad": None,
        "SBPadd": None,
    },
    "low_risk": {
        **EMPTY_STATE,
        "submitted": True,
        "Month": "July",
        "Age": 27,
        "Sex": "Female",
        "care_setting": "Outpatient Clinic (OPD)",
        "Possibleexposure": "No",
        "Paddyfieldexposure": "No",
        "Floodexposure": "No",
        "Wetsoilexposure": "No",
        "Stagnantwaterexposure": "No",
        "rat_home_label": "Never",
        "barefoot_label": "Never",
        "sym_conj": False,
        "sym_myalgia": False,
        "sym_neck": False,
        "sym_hepatic": False,
        "sym_jaundice": False,
        "sym_oliguria": False,
        "sym_rigors": False,
        "sym_headache": False,
        "sym_vomit": False,
        "sym_bleeding": False,
        "WBCcount": 6400.0,
        "Plateletcount": 235000.0,
        "N": 60.0,
        "L": 31.0,
        "S.creatinine": 74.0,
        "AST": 26.0,
        "ALT": None,
        "PRad": None,
        "SBPadd": None,
    },
}


@st.cache_resource
def load_artifacts() -> tuple[Any, Any, dict[str, Any]]:
    """Load production feature engineer, tuned EBM model, and metadata JSON."""
    fe = joblib.load(MODELS_DIR / "feature_engineer.joblib")
    ebm = joblib.load(MODELS_DIR / "ebm_final_production.joblib")
    with (MODELS_DIR / "production_metadata.json").open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    return fe, ebm, metadata


@st.cache_data
def load_reports() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load 6-model progression table and hospital subgroup fairness audit."""
    prog = pd.read_csv(REPORTS_DIR / "final_model_progression.csv")
    fair = pd.read_csv(REPORTS_DIR / "v3_hospital_subgroup_fairness.csv")
    return prog, fair


def init_session_state() -> None:
    """Initialize all intake form fields empty by default."""
    for key, val in EMPTY_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(preset_key: str) -> None:
    """Populate form fields from a sample patient case and mark submitted=True."""
    for key, val in PRESETS[preset_key].items():
        st.session_state[key] = val


def reset_form() -> None:
    """Clear all inputs back to empty defaults and hide prediction."""
    for key, val in EMPTY_STATE.items():
        st.session_state[key] = val


def submit_form() -> None:
    """Mark form as submitted to trigger triage assessment."""
    st.session_state["submitted"] = True


def _to_float_or_nan(val: Any) -> float:
    return float(val) if val is not None else np.nan


def build_engineered_patient_df(fe: Any) -> tuple[pd.DataFrame, int]:
    """Assemble 1-row raw Day-1 DataFrame from form inputs and transform to 24 features."""
    raw_cols = list(fe.feature_names_in_)
    row: dict[str, Any] = {col: np.nan for col in raw_cols}

    row["Month"] = st.session_state["Month"] if st.session_state["Month"] else np.nan
    row["Age"] = _to_float_or_nan(st.session_state["Age"])
    row["Sex"] = st.session_state["Sex"] if st.session_state["Sex"] else np.nan
    care_label = st.session_state["care_setting"]
    row["OPD"] = CARE_SETTING_MAP[care_label] if care_label in CARE_SETTING_MAP else np.nan

    poss = st.session_state["Possibleexposure"]
    row["Possibleexposure"] = poss if poss in {"Yes", "No"} else np.nan
    for exp_col in ("Paddyfieldexposure", "Floodexposure", "Wetsoilexposure", "Stagnantwaterexposure"):
        v = st.session_state[exp_col]
        row[exp_col] = v if v in {"Yes", "No"} else np.nan

    rat_lbl = st.session_state["rat_home_label"]
    row["Rathome"] = RAT_OPTIONS_MAP[rat_lbl] if rat_lbl in RAT_OPTIONS_MAP else np.nan
    bf_lbl = st.session_state["barefoot_label"]
    row["Walkingbarefootoutdoor"] = BAREFOOT_OPTIONS_MAP[bf_lbl] if bf_lbl in BAREFOOT_OPTIONS_MAP else np.nan

    row["Cnsuffusionad"] = "Yes" if st.session_state["sym_conj"] else "No"
    row["Musclepainad"] = "Yes" if st.session_state["sym_myalgia"] else "No"
    row["Neckstiffnessad"] = "Yes" if st.session_state["sym_neck"] else "No"
    row["Hepatictendernessad"] = "Yes" if st.session_state["sym_hepatic"] else "No"
    row["Jaundicead"] = "Yes" if st.session_state["sym_jaundice"] else "No"
    row["OliguriaAd"] = "Yes" if st.session_state["sym_oliguria"] else "No"
    row["Rigorsad"] = "Yes" if st.session_state["sym_rigors"] else "No"
    row["Headachead"] = "Yes" if st.session_state["sym_headache"] else "No"
    row["Vomitingadmission"] = "Yes" if st.session_state["sym_vomit"] else "No"
    row["Bleedingad"] = "Yes" if st.session_state["sym_bleeding"] else "No"

    labs_provided = 0
    for col in OPTIONAL_LAB_KEYS:
        val = st.session_state[col]
        if val is not None:
            row[col] = float(val)
            labs_provided += 1
        else:
            row[col] = np.nan

    raw_df = pd.DataFrame([row], columns=raw_cols)
    return fe.transform(raw_df), labs_provided


def format_term_label(term_name: str, X_24: pd.DataFrame) -> str:
    """Format EBM main or interaction term into a plain-English label with observed value."""
    if " & " in term_name:
        left, right = term_name.split(" & ", 1)
        return f"Interaction: {CLINICAL_LABELS.get(left, left)} × {CLINICAL_LABELS.get(right, right)}"

    label = CLINICAL_LABELS.get(term_name, term_name)
    if term_name in X_24.columns:
        val = X_24[term_name].iloc[0]
        if pd.isna(val):
            return f"{label} [Pending / Inferred]"
        if isinstance(val, (int, float, np.number)):
            if term_name in {"Conjunctival_Suffusion", "Myalgia_Tenderness", "Jaundice_Any", "Renal_Oliguria"}:
                return f"{label}: {'Present' if val == 1 else 'Absent'}"
            if term_name in {"WBCcount", "Plateletcount"}:
                return f"{label}: {val:,.0f}"
            return f"{label}: {val:.2f}"
        return f"{label}: {val}"
    return label


def format_plain_driver(term_name: str, score: float, X_24: pd.DataFrame, dot_color: str) -> str:
    """Create editorial HTML bullet with terracotta/pine dot for local risk drivers."""
    lbl = format_term_label(term_name, X_24)
    direction = "increases risk" if score >= 0 else "lowers risk"
    return (
        f'<div style="margin-bottom:0.52rem; font-size:0.9rem; line-height:1.45;">'
        f'<span style="color:{dot_color}; font-size:0.85rem; margin-right:0.4rem;">●</span>'
        f'<strong>{lbl}</strong> — {direction} '
        f'<span class="mono-pill" style="padding:0.08rem 0.45rem; font-size:0.75rem;">{score:+.3f}</span>'
        f"</div>"
    )


def _editorial_plot_layout(fig: go.Figure, title: str, x_title: str, y_title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family="Newsreader, Georgia, serif", size=16, color=INK_CHARCOAL)),
        xaxis=dict(
            title=x_title,
            gridcolor=GRID_WARM,
            zerolinecolor=BORDER_SAND,
            tickfont=dict(family="Plus Jakarta Sans, sans-serif", size=11, color=INK_MUTED),
            title_font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color=INK_MUTED),
        ),
        yaxis=dict(
            title=y_title,
            gridcolor=GRID_WARM,
            zerolinecolor=BORDER_SAND,
            tickfont=dict(family="Plus Jakarta Sans, sans-serif", size=11, color=INK_CHARCOAL),
            title_font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color=INK_MUTED),
        ),
        font=dict(family="Plus Jakarta Sans, sans-serif", color=INK_CHARCOAL),
        paper_bgcolor=CARD_WHITE,
        plot_bgcolor=CARD_WHITE,
        height=height,
        margin=dict(l=14, r=32, t=48, b=38),
    )
    return fig


def render_local_explanation_chart(df_loc: pd.DataFrame) -> go.Figure:
    """Render editorial Plotly local log-odds contribution bar chart."""
    top = df_loc.sort_values("abs_score", ascending=False).head(12).sort_values("score", ascending=True)
    colors = [TERRACOTTA if s >= 0 else PINE_SAGE for s in top["score"]]

    fig = go.Figure(
        go.Bar(
            x=top["score"],
            y=top["label"],
            orientation="h",
            marker_color=colors,
            text=[f"{s:+.3f}" for s in top["score"]],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10.5, color=INK_CHARCOAL),
            hovertemplate="%{y}<br>Log-Odds Impact: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_width=1.2, line_dash="dash", line_color=INK_MUTED)
    max_abs = max(0.22, float(top["abs_score"].max()) * 1.34)
    _editorial_plot_layout(
        fig,
        title="Local Log-Odds Contributions (Top 12 Terms)",
        x_title="Log-Odds Contribution  (Terracotta = Increases Risk  |  Pine = Protective)",
        y_title="",
        height=430,
    )
    fig.update_xaxes(range=[-max_abs, max_abs])
    return fig


def render_global_shape_figure(ebm: Any, term_name: str) -> go.Figure:
    """Render Ceylon Paper & Botanical themed 1D shape curve or 2D interaction heatmap."""
    global_exp = ebm.explain_global()
    term_idx = list(ebm.term_names_).index(term_name)
    data = global_exp.data(term_idx)

    if data["type"] == "interaction":
        z = np.asarray(data["scores"], dtype=float)
        left_names = [str(x) for x in data["left_names"]]
        right_names = [str(x) for x in data["right_names"]]
        if len(left_names) == z.shape[0] + 1:
            left_names = [f"{float(left_names[i]):.2f}–{float(left_names[i+1]):.2f}" for i in range(z.shape[0])]
        if len(right_names) == z.shape[1] + 1:
            right_names = [f"{float(right_names[i]):.2f}–{float(right_names[i+1]):.2f}" for i in range(z.shape[1])]

        fig = go.Figure(
            data=go.Heatmap(
                z=z,
                x=right_names,
                y=left_names,
                colorscale=[[0.0, PINE_SAGE], [0.5, PAPER_BG], [1.0, TERRACOTTA]],
                zmid=0.0,
                colorbar=dict(title="Log-Odds", tickfont=dict(family="JetBrains Mono, monospace", size=10)),
            )
        )
        left_t, right_t = term_name.split(" & ", 1)
        return _editorial_plot_layout(
            fig,
            title=f"Learned 2D Interaction: {term_name}",
            x_title=CLINICAL_LABELS.get(right_t, right_t),
            y_title=CLINICAL_LABELS.get(left_t, left_t),
            height=420,
        )

    scores = np.asarray(data["scores"], dtype=float)
    lower = np.asarray(data.get("lower_bounds", scores), dtype=float)
    upper = np.asarray(data.get("upper_bounds", scores), dtype=float)
    miss_score = float(ebm.term_scores_[term_idx][0])

    fig = go.Figure()
    if len(data["names"]) == len(scores) + 1:
        edges = np.asarray(data["names"], dtype=float)
        x_vals = edges[:-1]
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([x_vals, x_vals[::-1]]),
                y=np.concatenate([upper, lower[::-1]]),
                fill="toself",
                fillcolor="rgba(27, 67, 50, 0.13)",
                line=dict(color="rgba(255,255,255,0)"),
                name="95% Outer-Bag Band",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=scores,
                mode="lines",
                line_shape="hv",
                line=dict(color=PINE_PRIMARY, width=2.4),
                name="Risk Score (Log-Odds)",
            )
        )
    else:
        cats = [str(c) for c in data["names"]]
        colors = [TERRACOTTA if s >= 0 else PINE_SAGE for s in scores]
        fig.add_trace(
            go.Bar(
                x=cats,
                y=scores,
                marker_color=colors,
                error_y=dict(
                    type="data",
                    symmetric=False,
                    color=INK_MUTED,
                    array=np.maximum(0.0, upper - scores),
                    arrayminus=np.maximum(0.0, scores - lower),
                ),
                name="Category Log-Odds",
            )
        )

    fig.add_hline(y=0.0, line_dash="dash", line_color=INK_MUTED, line_width=1.1)
    return _editorial_plot_layout(
        fig,
        title=f"{CLINICAL_LABELS.get(term_name, term_name)} ({term_name})  ·  Missing bin = {miss_score:+.3f}",
        x_title=term_name,
        y_title="Log-Odds Contribution",
        height=420,
    )


def main() -> None:
    st.markdown(EDITORIAL_CSS, unsafe_allow_html=True)
    init_session_state()
    fe, ebm, metadata = load_artifacts()
    prog_df, fair_df = load_reports()
    clin_thr = float(metadata["clinical_f2_threshold"])

    # -------------------------------------------------------------------------
    # STREAMLINED SIDEBAR (WARM STONE #EFECE4)
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### Triage Configuration")

        st.markdown("**Operating Threshold**")
        mode = st.radio(
            "Operating Threshold",
            options=[
                f"Clinical Screening ({clin_thr*100:.1f}% — High Sensitivity)",
                "Standard Confirmation (50.0% — High Specificity)",
            ],
            index=0,
            label_visibility="collapsed",
        )
        if "Clinical Screening" in mode:
            active_threshold = clin_thr
            st.caption(f"Flags cases ≥ {clin_thr*100:.1f}% risk to capture 79.7% of true leptospirosis admissions (F2-calibrated).")
        else:
            active_threshold = 0.50
            st.caption("Flags only high-certainty cases ≥ 50.0% risk (90.4% specificity; fewer false positives).")

        st.divider()
        st.markdown("**Sample Sri Lankan Cases**")
        st.button(
            "1. High-Risk Paddy Farmer — Nov",
            on_click=apply_preset,
            args=("high_risk",),
            width="stretch",
        )
        st.markdown('<div class="preset-sub">42M inward, NE monsoon, paddy/flood exposure, neck stiffness, platelets 68k, Cr 168</div>', unsafe_allow_html=True)

        st.button(
            "2. Ambiguous Febrile Admission — Jun",
            on_click=apply_preset,
            args=("moderate",),
            width="stretch",
        )
        st.markdown('<div class="preset-sub">34M inward, SW monsoon, myalgia & headache, partial labs (ALT/vitals pending)</div>', unsafe_allow_html=True)

        st.button(
            "3. Low-Risk Dry-Season Fever — Jul",
            on_click=apply_preset,
            args=("low_risk",),
            width="stretch",
        )
        st.markdown('<div class="preset-sub">27F OPD, dry season, no exposure or hallmark signs, normal FBC & creatinine</div>', unsafe_allow_html=True)

        st.divider()
        st.markdown(
            '<div class="sidebar-spec">'
            '<strong>MODEL SPECIFICATION</strong><br/>'
            'EBM GA²M &bull; 24 Features<br/>'
            'Test ROC-AUC 0.724 &bull; PR-AUC 0.587<br/>'
            'Native Missing-Lab Support'
            '</div>',
            unsafe_allow_html=True,
        )

    # -------------------------------------------------------------------------
    # EDITORIAL MASTHEAD HEADER
    # -------------------------------------------------------------------------
    st.markdown(
        f"""
        <div class="masthead">
            <div>
                <div class="masthead-eyebrow">Sri Lanka Clinical Decision Support &bull; CM3720</div>
                <div class="masthead-title">Day-1 Leptospirosis Triage</div>
                <p class="masthead-sub">
                    Glass-box Explainable Boosting Machine risk stratification from routine admission context, symptoms, and blood panels.
                </p>
            </div>
            <div class="pill-group">
                <a class="editorial-pill" href="{HF_URL}" target="_blank">Hugging Face Dataset</a>
                <a class="editorial-pill" href="{DAGSHUB_URL}" target="_blank">MLflow (DagsHub)</a>
                <a class="editorial-pill" href="{GITHUB_URL}" target="_blank">GitHub</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Live Day-1 Triage",
            "XAI & Model Evolution",
            "Benchmarks & Fairness",
            "Dataset & MLOps",
        ]
    )

    # =========================================================================
    # TAB 1: LIVE DAY-1 TRIAGE (3 EDITORIAL CARDS + EXPLICIT SUBMIT)
    # =========================================================================
    with tab1:
        c_left, c_mid, c_right = st.columns([1.0, 1.18, 1.18], gap="medium")

        with c_left:
            with st.container(border=True):
                st.markdown('<div class="card-kicker">01 &middot; Patient &amp; Monsoon Context</div>', unsafe_allow_html=True)
                st.selectbox(
                    "Admission Month",
                    options=MONTH_OPTIONS,
                    index=None,
                    placeholder="Select month...",
                    key="Month",
                    help="Leptospirosis peaks during Sri Lanka's NE/SW monsoon & paddy seasons.",
                )
                st.number_input(
                    "Age (years)",
                    min_value=1,
                    max_value=110,
                    step=1,
                    value=None,
                    placeholder="e.g., 42",
                    key="Age",
                    help="Patient age in completed years.",
                )
                st.selectbox(
                    "Biological Sex",
                    options=["Male", "Female"],
                    index=None,
                    placeholder="Select...",
                    key="Sex",
                    help="Biological sex recorded at admission.",
                )
                st.selectbox(
                    "Hospital Care Setting",
                    options=list(CARE_SETTING_MAP.keys()),
                    index=None,
                    placeholder="Select...",
                    key="care_setting",
                    help="Inpatient hospital ward admission vs. outpatient clinic (OPD).",
                )

        with c_mid:
            with st.container(border=True):
                st.markdown('<div class="card-kicker">02 &middot; Exposures &amp; Day-1 Clinical Signs</div>', unsafe_allow_html=True)
                st.selectbox(
                    "Any Mud, Paddy, Flood, or Rodent Exposure?",
                    options=["Yes", "No", "Unknown"],
                    index=None,
                    placeholder="Select...",
                    key="Possibleexposure",
                    help="Suspected contact with paddy fields, floodwater, wet soil, or rodents within 2–3 weeks.",
                )

                with st.expander("Optional: Specific Sri Lankan Exposure Details", expanded=False):
                    st.selectbox("Worked in or Visited Paddy Field?", ["Yes", "No"], index=None, placeholder="Select...", key="Paddyfieldexposure")
                    st.selectbox("Floodwater Contact?", ["Yes", "No"], index=None, placeholder="Select...", key="Floodexposure")
                    st.selectbox("Wet Soil / Mud Contact?", ["Yes", "No"], index=None, placeholder="Select...", key="Wetsoilexposure")
                    st.selectbox("Stagnant Water Contact?", ["Yes", "No"], index=None, placeholder="Select...", key="Stagnantwaterexposure")
                    st.selectbox("Rodents / Rats Seen at Home?", list(RAT_OPTIONS_MAP.keys()), index=None, placeholder="Select...", key="rat_home_label")
                    st.selectbox("Walking Barefoot Outdoors?", list(BAREFOOT_OPTIONS_MAP.keys()), index=None, placeholder="Select...", key="barefoot_label")

                st.markdown("**Day-1 Clinical Signs & Symptoms** *(check all present)*:")
                s_a, s_b = st.columns(2)
                with s_a:
                    st.checkbox("Red Eyes Without Pus (Conjunctival Suffusion)", key="sym_conj", help="Non-purulent conjunctival redness.")
                    st.checkbox("Severe Calf / Muscle Pain (Myalgia)", key="sym_myalgia", help="Myalgia or calf tenderness.")
                    st.checkbox("Neck Stiffness (Meningeal Irritation)", key="sym_neck", help="Pain or stiffness on neck flexion.")
                    st.checkbox("Upper-Right Abdominal / Liver Tenderness", key="sym_hepatic", help="Right upper quadrant tenderness.")
                    st.checkbox("Yellowing of Eyes or Skin (Jaundice)", key="sym_jaundice", help="Scleral icterus or jaundice.")
                with s_b:
                    st.checkbox("Markedly Reduced Urine Output (Oliguria)", key="sym_oliguria", help="Oliguria or anuria.")
                    st.checkbox("Chills or Rigors", key="sym_rigors", help="Rigors or chills on Day 1.")
                    st.checkbox("Headache", key="sym_headache", help="Acute headache at presentation.")
                    st.checkbox("Nausea or Vomiting", key="sym_vomit", help="Nausea or vomiting on admission.")
                    st.checkbox("Any Bleeding (Gums, Nose, Skin)", key="sym_bleeding", help="Mucosal or cutaneous bleeding.")

        with c_right:
            with st.container(border=True):
                st.markdown('<div class="card-kicker">03 &middot; Optional Day-1 Blood &amp; Vital Labs &mdash; Leave Blank if Pending</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="mono-hint">EBM handles missing tests natively — enter available values and leave pending labs blank.</div>',
                    unsafe_allow_html=True,
                )
                r1a, r1b = st.columns(2)
                with r1a:
                    st.number_input("White Blood Cells (cells/µL)", min_value=500.0, max_value=100000.0, step=100.0, value=None, placeholder="e.g., 8500 (4k–11k)", key="WBCcount", help="Normal: 4,000–11,000 cells/µL")
                    st.number_input("Neutrophils (%)", min_value=0.0, max_value=100.0, step=1.0, value=None, placeholder="e.g., 74 (40–75%)", key="N", help="Normal: 40–75%")
                    st.number_input("Serum Creatinine (µmol/L)", min_value=5.0, max_value=1500.0, step=5.0, value=None, placeholder="e.g., 98 (60–110)", key="S.creatinine", help="Normal: 60–110 µmol/L")
                    st.number_input("ALT Liver Enzyme (U/L)", min_value=1.0, max_value=5000.0, step=5.0, value=None, placeholder="e.g., 48 (10–40)", key="ALT", help="Normal: 10–40 U/L")
                    st.number_input("Systolic BP (mmHg)", min_value=50.0, max_value=260.0, step=5.0, value=None, placeholder="e.g., 115 (90–120)", key="SBPadd", help="Normal: 90–120 mmHg")
                with r1b:
                    st.number_input("Platelet Count (cells/µL)", min_value=1000.0, max_value=1000000.0, step=1000.0, value=None, placeholder="e.g., 140000 (150k–450k)", key="Plateletcount", help="Normal: 150,000–450,000 cells/µL")
                    st.number_input("Lymphocytes (%)", min_value=0.0, max_value=100.0, step=1.0, value=None, placeholder="e.g., 18 (20–45%)", key="L", help="Normal: 20–45%")
                    st.number_input("AST Liver Enzyme (U/L)", min_value=1.0, max_value=5000.0, step=5.0, value=None, placeholder="e.g., 53 (10–40)", key="AST", help="Normal: 10–40 U/L")
                    st.number_input("Pulse Rate (bpm)", min_value=30.0, max_value=220.0, step=2.0, value=None, placeholder="e.g., 84 (60–100)", key="PRad", help="Normal: 60–100 bpm")

        # Action Row
        act1, act2, _ = st.columns([1.25, 0.9, 3.0])
        with act1:
            st.button("Assess Leptospirosis Risk", type="primary", on_click=submit_form, width="stretch")
        with act2:
            st.button("Reset Form", type="secondary", on_click=reset_form, width="stretch")

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        if not st.session_state["submitted"]:
            with st.container(border=True):
                st.markdown(
                    "**Awaiting Patient Intake** — Enter available Day-1 clinical details above and click **Assess Leptospirosis Risk**, "
                    "or load one of the **Sample Sri Lankan Cases** from the sidebar."
                )
        else:
            X_24, labs_provided = build_engineered_patient_df(fe)
            labs_missing = len(OPTIONAL_LAB_KEYS) - labs_provided
            prob_pos = float(ebm.predict_proba(X_24)[0, 1])
            unc = ebm.predict_with_uncertainty(X_24)[0]
            mean_logit, std_logit = float(unc[0]), float(unc[1])
            p_low = float(1.0 / (1.0 + np.exp(-(mean_logit - std_logit))))
            p_high = float(1.0 / (1.0 + np.exp(-(mean_logit + std_logit))))
            prob_sd = 0.5 * (p_high - p_low)

            if prob_pos >= active_threshold:
                v_class = "verdict-high"
                v_eyebrow = f"HIGH RISK TRIAGE ALERT  &bull;  THRESHOLD {active_threshold*100:.1f}%"
                v_eyebrow_col = TERRACOTTA
                v_title = "Prioritize Early Leptospirosis Management &amp; Confirmatory PCR / MAT"
                v_action = (
                    f"Estimated Day-1 risk of <strong>{prob_pos*100:.1f}%</strong> meets or exceeds the active operating threshold "
                    f"(<strong>{active_threshold*100:.1f}%</strong>). Consider early empiric antibiotic therapy per Sri Lankan clinical "
                    f"guidelines alongside renal/hepatic monitoring and confirmatory PCR/MAT testing."
                )
            elif prob_pos >= clin_thr:
                v_class = "verdict-mod"
                v_eyebrow = f"MODERATE / BORDERLINE RISK  &bull;  STANDARD THRESHOLD {active_threshold*100:.1f}%"
                v_eyebrow_col = OCHRE_MOD
                v_title = "Close Clinical Observation Recommended"
                v_action = (
                    f"Estimated risk of <strong>{prob_pos*100:.1f}%</strong> lies below Standard Confirmation (50.0%) but above "
                    f"Clinical Screening ({clin_thr*100:.1f}%). Repeat FBC/creatinine within 24 hours or switch to Clinical Screening Mode."
                )
            else:
                v_class = "verdict-low"
                v_eyebrow = f"LOW RISK ASSESSMENT  &bull;  THRESHOLD {active_threshold*100:.1f}%"
                v_eyebrow_col = PINE_SAGE
                v_title = "Routine Acute Febrile Illness Monitoring"
                v_action = (
                    f"Estimated Day-1 risk of <strong>{prob_pos*100:.1f}%</strong> is below the active operating threshold "
                    f"(<strong>{active_threshold*100:.1f}%</strong>). Continue standard febrile workup (e.g., dengue NS1/FBC) and "
                    f"reassess promptly if warning signs emerge."
                )

            st.markdown(
                f"""
                <div class="verdict-card {v_class}">
                    <div class="verdict-eyebrow" style="color:{v_eyebrow_col};">{v_eyebrow}</div>
                    <div class="verdict-title">{v_title}</div>
                    <p class="verdict-body">{v_action}</p>
                    <span class="mono-pill">{labs_provided} / {len(OPTIONAL_LAB_KEYS)} Optional Labs Entered &bull; {labs_missing} Natively Inferred by EBM</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Leptospirosis Probability", f"{prob_pos*100:.1f}%", delta=f"Cutoff {active_threshold*100:.1f}%")
            k2.metric("Model Uncertainty (±1 SD)", f"±{prob_sd*100:.1f}%", delta=f"1σ {p_low*100:.1f}%–{p_high*100:.1f}%")
            nlr_val = X_24["NLR"].iloc[0]
            k3.metric("Neutrophil/Lymphocyte (NLR)", "Pending" if pd.isna(nlr_val) else f"{nlr_val:.2f}")
            pw_val = X_24["Platelet_WBC_Ratio"].iloc[0]
            k4.metric("Platelet/WBC Ratio", "Pending" if pd.isna(pw_val) else f"{pw_val:.2f}")

            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
            local_exp = ebm.explain_local(X_24)
            loc_data = local_exp.data(0)
            df_loc = pd.DataFrame(
                {
                    "term": list(loc_data["names"]),
                    "label": [format_term_label(t, X_24) for t in loc_data["names"]],
                    "score": [float(s) for s in loc_data["scores"]],
                }
            )
            df_loc["abs_score"] = df_loc["score"].abs()

            ex_left, ex_right = st.columns([1.0, 1.38], gap="medium")
            with ex_left:
                with st.container(border=True):
                    st.markdown('<div class="card-kicker">Plain-English Clinical Drivers</div>', unsafe_allow_html=True)
                    pos_drivers = df_loc[df_loc["score"] > 0].sort_values("score", ascending=False).head(3)
                    neg_drivers = df_loc[df_loc["score"] < 0].sort_values("score", ascending=True).head(3)

                    st.markdown("**Risk-Increasing Factors**")
                    if pos_drivers.empty:
                        st.caption("No strong risk-increasing factors identified.")
                    else:
                        html_pos = "".join(
                            format_plain_driver(r["term"], r["score"], X_24, TERRACOTTA)
                            for _, r in pos_drivers.iterrows()
                        )
                        st.markdown(html_pos, unsafe_allow_html=True)

                    st.markdown("**Protective / Risk-Lowering Factors**")
                    if neg_drivers.empty:
                        st.caption("No strong protective factors identified.")
                    else:
                        html_neg = "".join(
                            format_plain_driver(r["term"], r["score"], X_24, PINE_SAGE)
                            for _, r in neg_drivers.iterrows()
                        )
                        st.markdown(html_neg, unsafe_allow_html=True)

                    with st.expander("Inspect Engineered 24-Feature Vector"):
                        st.dataframe(X_24.T.rename(columns={0: "Value"}).astype(str), width="stretch")

            with ex_right:
                with st.container(border=True):
                    st.plotly_chart(
                        render_local_explanation_chart(df_loc),
                        width="stretch",
                        config={"displayModeBar": False},
                    )

    # =========================================================================
    # TAB 2: XAI & MODEL EVOLUTION
    # =========================================================================
    with tab2:
        st.markdown("### Three-Stage XAI Diagnostic Progression")
        e1, e2, e3 = st.columns(3, gap="medium")
        with e1:
            st.markdown(
                """
                <div class="insight-card" style="border-top-color:#B5382A;">
                    <h4>01 &middot; Pruned 26+ Noise Columns</h4>
                    <p>Auditing raw 100-feature EBM v1 (AUC <strong>0.658</strong>) exposed 26/100 main terms and 290/400 total terms contributing &lt; 0.01 log-odds.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with e2:
            st.markdown(
                """
                <div class="insight-card" style="border-top-color:#9A6700;">
                    <h4>02 &middot; Removed Missingness Traps</h4>
                    <p>Sparse labs (<em>ESR</em> 76.5% missing) acted as hospital-protocol proxies via &lt;Missing&gt; bins. Consolidating to 24 clean clinical features lifted AUC to <strong>0.705</strong>.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with e3:
            st.markdown(
                """
                <div class="insight-card" style="border-top-color:#1B4332;">
                    <h4>03 &middot; Optuna + Seasonal Interactions</h4>
                    <p>35-trial 5-fold CV Optuna tuning discovered 5 monsoon interactions (e.g., <em>Exposure &times; Monsoon</em>), lifting held-out ROC-AUC to <strong>0.724</strong>.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="card-kicker">Interactive Global EBM Shape-Curve &amp; 2D Interaction Explorer</div>', unsafe_allow_html=True)
            global_exp = ebm.explain_global()
            g_data = global_exp.data()
            term_imp_df = pd.DataFrame(
                {"Term": list(g_data["names"]), "Importance": [float(v) for v in g_data["scores"]]}
            ).sort_values("Importance", ascending=False)

            sel_term = st.selectbox(
                "Select any of the 24 clinical features or 5 learned pairwise interactions:",
                options=term_imp_df["Term"].tolist(),
                index=0,
            )

            g_col1, g_col2 = st.columns([1.45, 1.0], gap="medium")
            with g_col1:
                st.plotly_chart(
                    render_global_shape_figure(ebm, sel_term),
                    width="stretch",
                    config={"displayModeBar": False},
                )
            with g_col2:
                top_imp = term_imp_df.head(15).iloc[::-1]
                imp_fig = go.Figure(
                    go.Bar(
                        x=top_imp["Importance"],
                        y=top_imp["Term"],
                        orientation="h",
                        marker_color=[TERRACOTTA if " & " in t else PINE_PRIMARY for t in top_imp["Term"]],
                    )
                )
                _editorial_plot_layout(
                    imp_fig,
                    title="Top 15 Global Terms (Pine = 1D, Terracotta = 2D)",
                    x_title="Mean |Log-Odds|",
                    y_title="",
                    height=420,
                )
                st.plotly_chart(imp_fig, width="stretch", config={"displayModeBar": False})

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        f1, f2 = st.columns(2, gap="medium")
        with f1:
            with st.container(border=True):
                st.image(str(FIGURES_DIR / "xai_v1_fn_error_analysis.png"), caption="EBM v1 Local Error Analysis (True Positives vs. Missed Cases)", width="stretch")
        with f2:
            with st.container(border=True):
                st.image(str(FIGURES_DIR / "xai_v3_global_and_interactions.png"), caption="EBM v3 Final Production Main Effects & 5 Pairwise Interactions", width="stretch")

    # =========================================================================
    # TAB 3: BENCHMARKS & FAIRNESS
    # =========================================================================
    with tab3:
        st.markdown("### Final Production Performance (Held-Out Test Set, n = 347)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Held-Out ROC-AUC", "0.724", "+0.066 vs EBM v1")
        m2.metric("Held-Out PR-AUC", "0.587", "+0.036 vs EBM v1")
        m3.metric("Brier Calibration Score", "0.194", "-0.014 vs EBM v1")
        m4.metric("Clinical Recall @ 0.289", "79.7%", "Spec 48.0% | NPV 82.1%")

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="card-kicker">6-Model Progression Benchmark (5-Fold CV &amp; Held-Out Test)</div>', unsafe_allow_html=True)
            display_cols = [
                "model",
                "cv_roc_auc_mean",
                "cv_pr_auc_mean",
                "test050_roc_auc",
                "test050_pr_auc",
                "test050_brier_score",
                "testclin_threshold",
                "testclin_sensitivity_recall",
                "testclin_specificity",
                "testclin_f1_score",
                "testclin_f2_score",
                "testclin_mcc",
            ]
            renamed = prog_df[display_cols].rename(
                columns={
                    "model": "Model",
                    "cv_roc_auc_mean": "CV ROC-AUC",
                    "cv_pr_auc_mean": "CV PR-AUC",
                    "test050_roc_auc": "Test ROC-AUC",
                    "test050_pr_auc": "Test PR-AUC",
                    "test050_brier_score": "Test Brier",
                    "testclin_threshold": "F2 Thr",
                    "testclin_sensitivity_recall": "Sens (F2)",
                    "testclin_specificity": "Spec (F2)",
                    "testclin_f1_score": "F1 (F2)",
                    "testclin_f2_score": "F2 (F2)",
                    "testclin_mcc": "MCC (F2)",
                }
            )
            st.dataframe(
                renamed.style.format(
                    {c: "{:.3f}" for c in renamed.columns if c != "Model"}
                ).highlight_max(
                    subset=["CV ROC-AUC", "CV PR-AUC", "Test ROC-AUC", "Test PR-AUC", "MCC (F2)"],
                    props="background-color: #E6F2EC; color: #1B4332; font-weight: 700;",
                ).highlight_min(
                    subset=["Test Brier"],
                    props="background-color: #E6F2EC; color: #1B4332; font-weight: 700;",
                ),
                width="stretch",
                hide_index=True,
            )

        with st.container(border=True):
            st.markdown('<div class="card-kicker">Cross-Hospital Generalization Audit (Hospital Held Out From Features)</div>', unsafe_allow_html=True)
            st.dataframe(
                fair_df.style.format(
                    {
                        "prevalence": "{:.3f}",
                        "sensitivity": "{:.3f}",
                        "specificity": "{:.3f}",
                        "roc_auc": "{:.3f}",
                        "brier_score": "{:.3f}",
                    },
                    na_rep="N/A (<2 classes)",
                ),
                width="stretch",
                hide_index=True,
            )

        g1a, g1b = st.columns(2, gap="medium")
        with g1a:
            with st.container(border=True):
                st.image(str(FIGURES_DIR / "eval_roc_pr_curves.png"), caption="ROC & Precision-Recall Curves", width="stretch")
        with g1b:
            with st.container(border=True):
                st.image(str(FIGURES_DIR / "eval_calibration_and_probs.png"), caption="Calibration Curves & Predicted Risk Distribution", width="stretch")

        g2a, g2b = st.columns(2, gap="medium")
        with g2a:
            with st.container(border=True):
                st.image(str(FIGURES_DIR / "eval_confusion_matrices.png"), caption="Confusion Matrices (Default 0.50 & Clinical F2)", width="stretch")
        with g2b:
            with st.container(border=True):
                st.image(str(FIGURES_DIR / "eval_subgroup_fairness.png"), caption="Hospital-by-Hospital Fairness Audit", width="stretch")

    # =========================================================================
    # TAB 4: DATASET & MLOPS
    # =========================================================================
    with tab4:
        col_d1, col_d2 = st.columns(2, gap="medium")
        with col_d1:
            with st.container(border=True):
                st.markdown('<div class="card-kicker">Sri Lankan Surveillance Cohort &amp; Leakage Firewall</div>', unsafe_allow_html=True)
                st.markdown(
                    "- **Cohort**: `1,734` acute febrile admissions (`591` Confirmed [`34.1%`], `1,143` Not detected [`65.9%`]) across 8 Sri Lankan hospitals (`2016–2019`).\n"
                    "- **Source**: Rajarata University of Sri Lanka, University of Peradeniya, and Yale University (*Elsevier Data in Brief*, 2022, DOI: `10.1016/j.dib.2022.108378`, Mendeley Data `zmxmp42g9p`).\n"
                    "- **Leakage Firewall**: Excluded all `83` confirmatory qPCR/MAT columns, `504` Days 2–10 longitudinal columns, and hospital/outcome identifiers (`Serial`, `Indexno`, `Year`, `ICU`, `WBC_first_day`, `WBCCount1`). `Hospital` and `Ethnicity` are retained strictly for fairness auditing."
                )
        with col_d2:
            with st.container(border=True):
                st.markdown('<div class="card-kicker">End-to-End MLOps Pipeline Architecture</div>', unsafe_allow_html=True)
                st.markdown(
                    "1. **Reproducible Pipeline (`DVC`)**: `dvc.yaml` orchestrates `preprocess` → `train_v1` → `xai_audit` → `train_v2`.\n"
                    "2. **Experiment Tracking (`MLflow` + `DagsHub`)**: Tracks all 6 model runs, Optuna trials, and artifacts.\n"
                    "3. **Automated CI (`pytest` + `GitHub Actions`)**: Validates 24-feature engineering, all-NaN & zero-division safety, EBM inference, zero leakage, and Streamlit UI flows.\n"
                    "4. **Glass-Box Serving (`Streamlit`)**: Native pending-lab handling, ±1 SD uncertainty intervals, and local log-odds explanations."
                )

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class="disclaimer-box">
                <strong>Clinical &amp; Ethical Disclaimer:</strong> This application is an academic machine learning research prototype
                for <strong>Day-1 triage decision support only</strong>. It is not a certified medical device and must not replace
                licensed clinician judgment or confirmatory laboratory testing (qPCR / paired MAT).
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
