"""Streamlit Clinical Decision-Support App: Sri Lanka Day-1 Leptospirosis Triage."""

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

st.set_page_config(
    page_title="Sri Lanka Leptospirosis Day-1 Clinical Triage",
    page_icon="🩺",
    layout="wide",
)

CUSTOM_CSS = """
<style>
.hero-banner {
    background: linear-gradient(135deg, #0F2942 0%, #0F766E 100%);
    color: #FFFFFF;
    padding: 1.35rem 1.6rem;
    border-radius: 12px;
    margin-bottom: 1.1rem;
    box-shadow: 0 4px 14px rgba(15, 41, 66, 0.14);
}
.hero-title {
    font-size: 1.65rem;
    font-weight: 700;
    margin: 0 0 0.35rem 0;
    color: #FFFFFF;
}
.hero-subtitle {
    font-size: 0.96rem;
    color: #E2E8F0;
    margin: 0 0 0.75rem 0;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
}
.pill-link {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    color: #FFFFFF !important;
    text-decoration: none !important;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    border: 1px solid rgba(255, 255, 255, 0.28);
}
.pill-link:hover {
    background: rgba(255, 255, 255, 0.28);
}
.step-card {
    background: rgba(20, 184, 166, 0.12);
    color: var(--text-color);
    border: 1px solid rgba(20, 184, 166, 0.35);
    border-left: 5px solid #14B8A6;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.85rem;
}
.step-card strong {
    color: var(--text-color);
    font-size: 1.02rem;
}
.verdict-high {
    background: rgba(220, 38, 38, 0.13);
    border: 1px solid rgba(220, 38, 38, 0.40);
    border-left: 6px solid #EF4444;
    border-radius: 10px;
    padding: 1.05rem 1.25rem;
    margin-bottom: 1rem;
    color: var(--text-color);
}
.verdict-mod {
    background: rgba(217, 119, 6, 0.14);
    border: 1px solid rgba(217, 119, 6, 0.42);
    border-left: 6px solid #F59E0B;
    border-radius: 10px;
    padding: 1.05rem 1.25rem;
    margin-bottom: 1rem;
    color: var(--text-color);
}
.verdict-low {
    background: rgba(16, 185, 129, 0.13);
    border: 1px solid rgba(16, 185, 129, 0.40);
    border-left: 6px solid #10B981;
    border-radius: 10px;
    padding: 1.05rem 1.25rem;
    margin-bottom: 1rem;
    color: var(--text-color);
}
.verdict-high h3, .verdict-mod h3, .verdict-low h3 {
    color: var(--text-color);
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

    # Step 1: Patient & Monsoon Context
    row["Month"] = st.session_state["Month"] if st.session_state["Month"] else np.nan
    row["Age"] = _to_float_or_nan(st.session_state["Age"])
    row["Sex"] = st.session_state["Sex"] if st.session_state["Sex"] else np.nan
    care_label = st.session_state["care_setting"]
    row["OPD"] = CARE_SETTING_MAP[care_label] if care_label in CARE_SETTING_MAP else np.nan

    # Step 2: Exposures
    poss = st.session_state["Possibleexposure"]
    row["Possibleexposure"] = poss if poss in {"Yes", "No"} else np.nan
    for exp_col in ("Paddyfieldexposure", "Floodexposure", "Wetsoilexposure", "Stagnantwaterexposure"):
        v = st.session_state[exp_col]
        row[exp_col] = v if v in {"Yes", "No"} else np.nan

    rat_lbl = st.session_state["rat_home_label"]
    row["Rathome"] = RAT_OPTIONS_MAP[rat_lbl] if rat_lbl in RAT_OPTIONS_MAP else np.nan
    bf_lbl = st.session_state["barefoot_label"]
    row["Walkingbarefootoutdoor"] = BAREFOOT_OPTIONS_MAP[bf_lbl] if bf_lbl in BAREFOOT_OPTIONS_MAP else np.nan

    # Day-1 Signs & Symptoms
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

    # Step 3: Optional Labs & Vitals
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
            return f"{label} [Not Provided]"
        if isinstance(val, (int, float, np.number)):
            if term_name in {"Conjunctival_Suffusion", "Myalgia_Tenderness", "Jaundice_Any", "Renal_Oliguria"}:
                return f"{label}: {'Present' if val == 1 else 'Absent'}"
            if term_name in {"WBCcount", "Plateletcount"}:
                return f"{label}: {val:,.0f}"
            return f"{label}: {val:.2f}"
        return f"{label}: {val}"
    return label


def format_plain_driver(term_name: str, score: float, X_24: pd.DataFrame) -> str:
    """Create concise plain-English explanation bullet for a single EBM term."""
    lbl = format_term_label(term_name, X_24)
    direction = "increases risk" if score >= 0 else "reduces risk"
    return f"**{lbl}** — {direction} (`{score:+.3f}` log-odds)"


def render_local_explanation_chart(df_loc: pd.DataFrame) -> go.Figure:
    """Render horizontal Plotly bar chart of top 12 log-odds contributions."""
    top = df_loc.sort_values("abs_score", ascending=False).head(12).sort_values("score", ascending=True)
    colors = ["#DC2626" if s >= 0 else "#0F766E" for s in top["score"]]

    fig = go.Figure(
        go.Bar(
            x=top["score"],
            y=top["label"],
            orientation="h",
            marker_color=colors,
            text=[f"{s:+.3f}" for s in top["score"]],
            textposition="outside",
            hovertemplate="%{y}<br>Log-Odds Impact: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_width=1.2, line_dash="dash", line_color="rgba(148, 163, 184, 0.75)")
    max_abs = max(0.2, float(top["abs_score"].max()) * 1.32)
    fig.update_layout(
        title="Patient-Specific Feature Contributions (Top 12)",
        xaxis_title="Log-Odds Impact (Red = Higher Risk | Teal = Lower Risk)",
        yaxis_title="",
        xaxis=dict(range=[-max_abs, max_abs], gridcolor="rgba(148, 163, 184, 0.22)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.16)"),
        height=430,
        margin=dict(l=10, r=35, t=45, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_global_shape_figure(ebm: Any, term_name: str) -> go.Figure:
    """Render interactive Plotly 1D shape curve or 2D interaction heatmap for selected EBM term."""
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
                colorscale="RdBu_r",
                zmid=0.0,
                colorbar=dict(title="Log-Odds"),
            )
        )
        left_t, right_t = term_name.split(" & ", 1)
        fig.update_layout(
            title=f"Learned 2D Interaction Surface: {term_name}",
            xaxis_title=CLINICAL_LABELS.get(right_t, right_t),
            yaxis_title=CLINICAL_LABELS.get(left_t, left_t),
            height=430,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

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
                fillcolor="rgba(220, 38, 38, 0.20)",
                line=dict(color="rgba(255,255,255,0)"),
                name="95% Bagging Band",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=scores,
                mode="lines",
                line_shape="hv",
                line=dict(color="#EF4444", width=2.5),
                name="Risk Score (Log-Odds)",
            )
        )
    else:
        cats = [str(c) for c in data["names"]]
        colors = ["#DC2626" if s >= 0 else "#14B8A6" for s in scores]
        fig.add_trace(
            go.Bar(
                x=cats,
                y=scores,
                marker_color=colors,
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=np.maximum(0.0, upper - scores),
                    arrayminus=np.maximum(0.0, scores - lower),
                ),
                name="Category Log-Odds",
            )
        )

    fig.add_hline(y=0.0, line_dash="dash", line_color="rgba(148, 163, 184, 0.75)", line_width=1.1)
    fig.update_layout(
        title=f"{CLINICAL_LABELS.get(term_name, term_name)} ({term_name}) | Missing bin = {miss_score:+.3f}",
        xaxis_title=term_name,
        yaxis_title="Log-Odds Contribution",
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.22)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.22)"),
        height=430,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()
    fe, ebm, metadata = load_artifacts()
    prog_df, fair_df = load_reports()
    clin_thr = float(metadata["clinical_f2_threshold"])

    # -------------------------------------------------------------------------
    # SIDEBAR CONTROLS
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🩺 CM3720 Clinical ML")
        st.caption("Day-1 Leptospirosis Triage Support — Sri Lanka Multi-Hospital Cohort")

        st.markdown("#### Decision Threshold Mode")
        mode = st.radio(
            "Threshold Mode",
            options=[
                f"Clinical Screening Mode (Threshold = {clin_thr*100:.1f}% — High Sensitivity, 79.7% Recall)",
                "Standard Mode (Threshold = 50.0% — High Specificity, 90.4%)",
            ],
            index=0,
            label_visibility="collapsed",
        )
        if "Clinical Screening Mode" in mode:
            active_threshold = clin_thr
            st.caption(
                f"Flags patients above **{clin_thr*100:.1f}%** risk to catch **~80%** of true leptospirosis cases early (F2-optimized triage)."
            )
        else:
            active_threshold = 0.50
            st.caption(
                "Flags only high-certainty cases above **50.0%** risk, minimizing false alarms (**90.4%** specificity) at the cost of missed early cases."
            )

        st.divider()
        st.markdown("#### Sample Sri Lankan Patient Cases")
        st.caption("Load a realistic patient profile to explore live predictions and local explanations:")
        st.button(
            "🌾 High-Risk Paddy Farmer (Nov)",
            on_click=apply_preset,
            args=("high_risk",),
            width="stretch",
        )
        st.button(
            "🏥 Ambiguous Febrile Admission (Jun)",
            on_click=apply_preset,
            args=("moderate",),
            width="stretch",
        )
        st.button(
            "🌿 Low-Risk Dry-Season Fever (Jul)",
            on_click=apply_preset,
            args=("low_risk",),
            width="stretch",
        )

        st.divider()
        st.markdown("#### Project Resources")
        st.markdown(
            f"- 🤗 [Hugging Face Dataset]({HF_URL})\n"
            f"- 📊 [DagsHub MLflow]({DAGSHUB_URL})\n"
            f"- 💻 [GitHub Repository]({GITHUB_URL})"
        )

    # -------------------------------------------------------------------------
    # HEADER BANNER
    # -------------------------------------------------------------------------
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🩺 Sri Lanka Day-1 Leptospirosis Clinical Triage</div>
            <div class="hero-subtitle">
                Glass-box Explainable Boosting Machine estimating Day-1 Leptospirosis risk from admission history, symptoms, and routine blood/biochem tests.
            </div>
            <div class="pill-row">
                <a class="pill-link" href="{HF_URL}" target="_blank">🤗 Dataset</a>
                <a class="pill-link" href="{DAGSHUB_URL}" target="_blank">📊 MLflow Experiments</a>
                <a class="pill-link" href="{GITHUB_URL}" target="_blank">💻 GitHub</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Live Day-1 Triage",
            "2. How XAI Improved the Model",
            "3. Model Benchmarks & Fairness",
            "4. Dataset, MLOps & Disclaimer",
        ]
    )

    # =========================================================================
    # TAB 1: LIVE DAY-1 TRIAGE (EMPTY BY DEFAULT + EXPLICIT SUBMIT)
    # =========================================================================
    with tab1:
        c_left, c_mid, c_right = st.columns([1.0, 1.15, 1.15], gap="medium")

        with c_left:
            st.markdown('<div class="step-card"><strong>Step 1 — Patient & Monsoon Context</strong></div>', unsafe_allow_html=True)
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
                help="Patient biological sex recorded at admission.",
            )
            st.selectbox(
                "Hospital Care Setting",
                options=list(CARE_SETTING_MAP.keys()),
                index=None,
                placeholder="Select...",
                key="care_setting",
                help="Whether the patient was admitted to an inpatient ward or evaluated in OPD.",
            )

        with c_mid:
            st.markdown('<div class="step-card"><strong>Step 2 — Exposures & Day-1 Symptoms</strong></div>', unsafe_allow_html=True)
            st.selectbox(
                "Any Mud, Paddy, Flood, or Rodent Exposure?",
                options=["Yes", "No", "Unknown"],
                index=None,
                placeholder="Select...",
                key="Possibleexposure",
                help="Any suspected contact with paddy fields, floodwater, wet soil, or rodents within 2–3 weeks.",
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
                st.checkbox(
                    "Red Eyes Without Pus (Conjunctival Suffusion)",
                    key="sym_conj",
                    help="Non-purulent conjunctival redness — classic early leptospirosis sign.",
                )
                st.checkbox(
                    "Severe Calf / Muscle Pain (Myalgia)",
                    key="sym_myalgia",
                    help="Myalgia or muscle tenderness, especially calves and lower back.",
                )
                st.checkbox(
                    "Neck Stiffness (Meningeal Irritation)",
                    key="sym_neck",
                    help="Pain or resistance on neck flexion at admission.",
                )
                st.checkbox(
                    "Upper-Right Abdominal / Liver Tenderness",
                    key="sym_hepatic",
                    help="Right upper quadrant / hepatic tenderness on palpation.",
                )
                st.checkbox(
                    "Yellowing of Eyes or Skin (Jaundice)",
                    key="sym_jaundice",
                    help="Scleral icterus or cutaneous jaundice.",
                )
            with s_b:
                st.checkbox(
                    "Markedly Reduced Urine Output (Oliguria)",
                    key="sym_oliguria",
                    help="Oliguria or anuria signaling acute kidney injury.",
                )
                st.checkbox(
                    "Chills or Rigors",
                    key="sym_rigors",
                    help="Shivering or rigors on Day 1.",
                )
                st.checkbox(
                    "Headache",
                    key="sym_headache",
                    help="Acute frontal or retro-orbital headache.",
                )
                st.checkbox(
                    "Nausea or Vomiting",
                    key="sym_vomit",
                    help="Nausea or vomiting present on admission.",
                )
                st.checkbox(
                    "Any Bleeding (Gums, Nose, Skin)",
                    key="sym_bleeding",
                    help="Epistaxis, gum bleeding, petechiae, or hemoptysis.",
                )

        with c_right:
            st.markdown('<div class="step-card"><strong>Step 3 — Optional Day-1 Blood & Vital Tests</strong></div>', unsafe_allow_html=True)
            st.caption("Our Explainable Boosting Machine handles missing tests natively — enter whatever results you have and leave pending tests blank.")

            r1a, r1b = st.columns(2)
            with r1a:
                st.number_input(
                    "White Blood Cells (cells/µL)",
                    min_value=500.0,
                    max_value=100000.0,
                    step=100.0,
                    value=None,
                    placeholder="e.g., 8500 (Normal: 4,000–11,000)",
                    key="WBCcount",
                    help="Total WBC count on admission.",
                )
                st.number_input(
                    "Neutrophils (%)",
                    min_value=0.0,
                    max_value=100.0,
                    step=1.0,
                    value=None,
                    placeholder="e.g., 74 (Normal: 40–75%)",
                    key="N",
                    help="Neutrophil percentage in differential count.",
                )
                st.number_input(
                    "Serum Creatinine (µmol/L)",
                    min_value=5.0,
                    max_value=1500.0,
                    step=5.0,
                    value=None,
                    placeholder="e.g., 98 (Normal: 60–110)",
                    key="S.creatinine",
                    help="Renal function marker; elevated in leptospiral AKI.",
                )
                st.number_input(
                    "ALT Liver Enzyme (U/L)",
                    min_value=1.0,
                    max_value=5000.0,
                    step=5.0,
                    value=None,
                    placeholder="e.g., 48 (Normal: 10–40)",
                    key="ALT",
                    help="Alanine aminotransferase.",
                )
                st.number_input(
                    "Systolic BP (mmHg)",
                    min_value=50.0,
                    max_value=260.0,
                    step=5.0,
                    value=None,
                    placeholder="e.g., 115 (Normal: 90–120)",
                    key="SBPadd",
                    help="Admission systolic blood pressure.",
                )
            with r1b:
                st.number_input(
                    "Platelet Count (cells/µL)",
                    min_value=1000.0,
                    max_value=1000000.0,
                    step=1000.0,
                    value=None,
                    placeholder="e.g., 140000 (Normal: 150k–450k)",
                    key="Plateletcount",
                    help="Platelet count; thrombocytopenia is common in leptospirosis.",
                )
                st.number_input(
                    "Lymphocytes (%)",
                    min_value=0.0,
                    max_value=100.0,
                    step=1.0,
                    value=None,
                    placeholder="e.g., 18 (Normal: 20–45%)",
                    key="L",
                    help="Lymphocyte percentage in differential count.",
                )
                st.number_input(
                    "AST Liver Enzyme (U/L)",
                    min_value=1.0,
                    max_value=5000.0,
                    step=5.0,
                    value=None,
                    placeholder="e.g., 53 (Normal: 10–40)",
                    key="AST",
                    help="Aspartate aminotransferase.",
                )
                st.number_input(
                    "Pulse Rate (bpm)",
                    min_value=30.0,
                    max_value=220.0,
                    step=2.0,
                    value=None,
                    placeholder="e.g., 84 (Normal: 60–100)",
                    key="PRad",
                    help="Admission pulse rate in beats per minute.",
                )

        # Action Row
        act1, act2, _ = st.columns([1.2, 1.0, 2.8])
        with act1:
            st.button(
                "🔍 Assess Leptospirosis Risk",
                type="primary",
                on_click=submit_form,
                width="stretch",
            )
        with act2:
            st.button(
                "🔄 Clear / Reset Form",
                on_click=reset_form,
                width="stretch",
            )

        # Post-Submit Results View (ONLY shown after explicit Submit or Preset load)
        st.divider()
        if not st.session_state["submitted"]:
            st.info(
                "Enter available patient details above and click **Assess Leptospirosis Risk**, "
                "or select a **Sample Sri Lankan Patient Case** in the sidebar to view live risk scoring and local explanations."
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
                st.markdown(
                    f"""
                    <div class="verdict-high">
                        <h3 style="margin:0 0 0.35rem 0;">⚠️ HIGH RISK — Prioritize Early Leptospirosis Workup & Empiric Management</h3>
                        <p style="margin:0;">
                            Estimated risk <strong>{prob_pos*100:.1f}%</strong> meets/exceeds active triage threshold (<strong>{active_threshold*100:.1f}%</strong>).
                            Recommended action: initiate early antibiotic/supportive consideration per Sri Lankan clinical guidelines and send confirmatory PCR/MAT.<br>
                            <small>Lab completeness: <strong>{labs_provided} of {len(OPTIONAL_LAB_KEYS)}</strong> optional lab/vital tests provided ({labs_missing} handled natively via EBM missing-value bins).</small>
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif prob_pos >= clin_thr:
                st.markdown(
                    f"""
                    <div class="verdict-mod">
                        <h3 style="margin:0 0 0.35rem 0;">🟡 MODERATE / BORDERLINE RISK — Close Clinical Observation</h3>
                        <p style="margin:0;">
                            Estimated risk <strong>{prob_pos*100:.1f}%</strong> is below Standard Mode (50.0%) but above Clinical Screening threshold ({clin_thr*100:.1f}%).
                            Recommended action: monitor renal/hepatic panels and consider Clinical Screening Mode for high-sensitivity triage.<br>
                            <small>Lab completeness: <strong>{labs_provided} of {len(OPTIONAL_LAB_KEYS)}</strong> optional lab/vital tests provided ({labs_missing} handled natively).</small>
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="verdict-low">
                        <h3 style="margin:0 0 0.35rem 0;">✅ LOW RISK — Routine Acute Febrile Monitoring</h3>
                        <p style="margin:0;">
                            Estimated risk <strong>{prob_pos*100:.1f}%</strong> is below active threshold (<strong>{active_threshold*100:.1f}%</strong>).
                            Recommended action: continue standard febrile workup (e.g., dengue NS1/FBC) and reassess if warning signs develop.<br>
                            <small>Lab completeness: <strong>{labs_provided} of {len(OPTIONAL_LAB_KEYS)}</strong> optional lab/vital tests provided ({labs_missing} handled natively).</small>
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Estimated Leptospirosis Risk", f"{prob_pos*100:.1f}%", delta=f"Threshold {active_threshold*100:.1f}%")
            k2.metric("Model Uncertainty (±1 SD)", f"±{prob_sd*100:.1f}%", delta=f"1σ Band {p_low*100:.1f}%–{p_high*100:.1f}%")
            nlr_val = X_24["NLR"].iloc[0]
            k3.metric("Neutrophil-to-Lymphocyte Ratio (NLR)", "Not provided" if pd.isna(nlr_val) else f"{nlr_val:.2f}")
            pw_val = X_24["Platelet_WBC_Ratio"].iloc[0]
            k4.metric("Platelet-to-WBC Ratio", "Not provided" if pd.isna(pw_val) else f"{pw_val:.2f}")

            # 2-Column Local Explainability Panel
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

            ex_left, ex_right = st.columns([1.0, 1.35], gap="large")
            with ex_left:
                st.markdown("#### Plain-English Key Drivers")
                pos_drivers = df_loc[df_loc["score"] > 0].sort_values("score", ascending=False).head(3)
                neg_drivers = df_loc[df_loc["score"] < 0].sort_values("score", ascending=True).head(3)

                st.markdown("**Factors Increasing Leptospirosis Risk:**")
                if pos_drivers.empty:
                    st.write("- No strong risk-increasing factors identified.")
                else:
                    for _, drow in pos_drivers.iterrows():
                        st.markdown(f"- {format_plain_driver(drow['term'], drow['score'], X_24)}")

                st.markdown("**Factors Decreasing Leptospirosis Risk:**")
                if neg_drivers.empty:
                    st.write("- No strong risk-reducing factors identified.")
                else:
                    for _, drow in neg_drivers.iterrows():
                        st.markdown(f"- {format_plain_driver(drow['term'], drow['score'], X_24)}")

                with st.expander("Inspect Engineered 24-Feature Vector"):
                    st.dataframe(X_24.T.rename(columns={0: "Value"}).astype(str), width="stretch")

            with ex_right:
                st.plotly_chart(render_local_explanation_chart(df_loc), width="stretch")

    # =========================================================================
    # TAB 2: HOW XAI IMPROVED THE MODEL
    # =========================================================================
    with tab2:
        st.markdown("### 3 Key Discoveries from the XAI Audit")
        d_col1, d_col2, d_col3 = st.columns(3)
        with d_col1:
            st.info(
                "**1. Pruned 26+ Zero-Signal Noise Columns**\n\n"
                "Auditing `EBM_v1_Raw100` revealed `26/100` main terms (`290/400` total) contributed `< 0.01` log-odds, diluting generalization."
            )
        with d_col2:
            st.warning(
                "**2. Fixed Hospital `<Missing>` Confounding**\n\n"
                "Sparse variables (`ESR` 76.5% missing, `WorkPlaceworkingpaddyfield` 76.1%) acted as hospital-protocol proxies rather than biology."
            )
        with d_col3:
            st.success(
                "**3. Engineered 24 Clinician-Ready Features**\n\n"
                "Composite ratios (`NLR`, `Shock_Index`, `Platelet_WBC_Ratio`), OR-consolidated signs, and Optuna seasonal interactions boosted test ROC-AUC from **0.658 → 0.724**."
            )

        st.divider()
        st.markdown("### Interactive Global EBM Shape-Curve & Interaction Explorer")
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

        g_col1, g_col2 = st.columns([1.45, 1.0])
        with g_col1:
            st.plotly_chart(render_global_shape_figure(ebm, sel_term), width="stretch")
        with g_col2:
            top_imp = term_imp_df.head(15).iloc[::-1]
            imp_fig = go.Figure(
                go.Bar(
                    x=top_imp["Importance"],
                    y=top_imp["Term"],
                    orientation="h",
                    marker_color=["#F58518" if " & " in t else "#DC2626" for t in top_imp["Term"]],
                )
            )
            imp_fig.update_layout(
                title="Top 15 Global Terms (Main + Interactions)",
                xaxis_title="Mean |Log-Odds|",
                xaxis=dict(gridcolor="rgba(148, 163, 184, 0.22)"),
                yaxis=dict(gridcolor="rgba(148, 163, 184, 0.16)"),
                height=430,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(imp_fig, width="stretch")

        st.divider()
        st.markdown("### XAI Audit & Final Production Figures")
        f1, f2 = st.columns(2)
        with f1:
            st.image(str(FIGURES_DIR / "xai_v1_fn_error_analysis.png"), caption="EBM v1 Error Analysis: True Positives vs. Missed Cases (FN)", width="stretch")
        with f2:
            st.image(str(FIGURES_DIR / "xai_v3_global_and_interactions.png"), caption="EBM v3 Final Production: All 24 Features & 5 Pairwise Interactions", width="stretch")

    # =========================================================================
    # TAB 3: MODEL BENCHMARKS & FAIRNESS
    # =========================================================================
    with tab3:
        st.markdown("### Final Production Highlight (`EBM_v3_XAI_Optuna_Tuned` on Held-Out Test, n = 347)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Held-Out ROC-AUC", "0.724", "+0.066 vs EBM v1")
        m2.metric("Held-Out PR-AUC", "0.587", "+0.036 vs EBM v1")
        m3.metric("Brier Calibration Score", "0.194", "-0.014 vs EBM v1")
        m4.metric("Clinical Recall @ 0.289", "79.7%", "Spec 48.0% | NPV 82.1%")

        st.markdown("### 6-Model Progression Comparison")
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
                props="background-color: rgba(16, 185, 129, 0.25); font-weight: 700;",
            ).highlight_min(
                subset=["Test Brier"],
                props="background-color: rgba(16, 185, 129, 0.25); font-weight: 700;",
            ),
            width="stretch",
            hide_index=True,
        )

        st.markdown("### Cross-Hospital Generalization & Fairness Audit (`Hospital` Excluded From Features)")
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

        st.divider()
        st.markdown("### Evaluation Plots & Confusion Matrices (300 DPI)")
        g1a, g1b = st.columns(2)
        with g1a:
            st.image(str(FIGURES_DIR / "eval_roc_pr_curves.png"), caption="ROC & Precision-Recall Curves", width="stretch")
        with g1b:
            st.image(str(FIGURES_DIR / "eval_calibration_and_probs.png"), caption="Calibration Curves & Risk Distribution", width="stretch")

        g2a, g2b = st.columns(2)
        with g2a:
            st.image(str(FIGURES_DIR / "eval_confusion_matrices.png"), caption="Confusion Matrices (Default 0.50 & Clinical F2)", width="stretch")
        with g2b:
            st.image(str(FIGURES_DIR / "eval_subgroup_fairness.png"), caption="Hospital-by-Hospital Fairness Audit", width="stretch")

    # =========================================================================
    # TAB 4: DATASET, MLOPS & DISCLAIMER
    # =========================================================================
    with tab4:
        st.markdown("### Dataset Summary & Academic Citation")
        st.markdown(
            "- **Cohort**: `1,734` acute febrile admissions (`591` Confirmed [`34.1%`], `1,143` Not detected [`65.9%`]) across 8 Sri Lankan hospitals (`2016–2019`).\n"
            "- **Source**: Curated by **Rajarata University of Sri Lanka**, **University of Peradeniya**, and **Yale University** (*Elsevier Data in Brief*, 2022, DOI: `10.1016/j.dib.2022.108378`, Mendeley Data `zmxmp42g9p`).\n"
            "- **Day-1 Leakage Firewall**: Strictly removed all `83` confirmatory qPCR/MAT columns, `504` Days 2–10 longitudinal columns, and administrative/outcome fields (`Serial`, `Indexno`, `Year`, `ICU`, `WBC_first_day`, `WBCCount1`). `Hospital` and `Ethnicity` are held out strictly for fairness auditing."
        )

        st.markdown("### End-to-End MLOps Architecture")
        st.markdown(
            "1. **Reproducible Pipeline (`DVC`)**: `dvc.yaml` orchestrates `preprocess` → `train_v1` → `xai_audit` → `train_v2`.\n"
            "2. **Experiment Tracking (`MLflow` + `DagsHub`)**: Tracks all 6 models, 5-fold CV distributions, Optuna hyperparameter trials, and artifacts.\n"
            "3. **Automated CI (`pytest` + `GitHub Actions`)**: Validates 24-feature transformations, zero-division & missing-lab safety, model inference, and zero leakage.\n"
            "4. **Glass-Box Deployment (`Streamlit`)**: Native missing-test handling, ±1 SD uncertainty intervals, and local log-odds explanations."
        )

        st.warning(
            "**Clinical & Ethical Disclaimer**: This tool is an academic machine learning research prototype for "
            "**Day-1 triage support only**. It is **not** a certified medical device and must **not** replace licensed "
            "clinical judgment or confirmatory laboratory testing (qPCR / paired MAT)."
        )


if __name__ == "__main__":
    main()
