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

st.set_page_config(
    page_title="Sri Lanka Leptospirosis Day-1 Clinical Triage",
    page_icon="🩺",
    layout="wide",
)

CLINICAL_LABELS: dict[str, str] = {
    "Month": "Admission Month",
    "Monsoon_Season": "Sri Lanka Monsoon Season",
    "Age": "Patient Age (years)",
    "Sex": "Sex",
    "OPD": "Admission Setting (Inward vs OPD)",
    "Possibleexposure": "Suspected Environmental Exposure",
    "Exposure_Risk_Score": "Composite Exposure Risk Score",
    "Neckstiffnessad": "Neck Stiffness on Admission",
    "Hepatictendernessad": "Hepatic Tenderness on Admission",
    "Conjunctival_Suffusion": "Conjunctival Suffusion",
    "Myalgia_Tenderness": "Myalgia / Muscle Tenderness",
    "Jaundice_Any": "Clinical Jaundice",
    "Renal_Oliguria": "Oliguria / Anuria",
    "Hallmark_Symptom_Count": "Hallmark Symptom Count",
    "WBCcount": "WBC Count (/uL)",
    "Plateletcount": "Platelet Count (/uL)",
    "N": "Neutrophils (%)",
    "L": "Lymphocytes (%)",
    "S.creatinine": "Serum Creatinine (umol/L)",
    "AST": "AST (U/L)",
    "NLR": "Neutrophil-to-Lymphocyte Ratio (NLR)",
    "Platelet_WBC_Ratio": "Platelet-to-WBC Ratio",
    "Shock_Index": "Shock Index (PR / SBP)",
    "AST_ALT_Ratio": "AST / ALT Ratio",
}

MONTH_OPTIONS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

PRESETS: dict[str, dict[str, Any]] = {
    "high_risk": {
        "Month": "November",
        "Age": 42,
        "Sex": "Male",
        "OPD": "Inward",
        "Possibleexposure": "Yes",
        "Paddyfieldexposure": "Yes",
        "Floodexposure": "Yes",
        "Wetsoilexposure": "Yes",
        "Stagnantwaterexposure": "Yes",
        "Rathome": "daily",
        "Walkingbarefootoutdoor": "often",
        "Neckstiffnessad": "Yes",
        "Hepatictendernessad": "Yes",
        "sym_fever": True,
        "sym_conj": True,
        "sym_myalgia": True,
        "sym_jaundice": False,
        "sym_oliguria": False,
        "sym_rigors": True,
        "sym_headache": True,
        "sym_vomit": False,
        "sym_bleeding": False,
        "wbc_pending": False,
        "WBCcount": 13800.0,
        "plt_pending": False,
        "Plateletcount": 68000.0,
        "n_pending": False,
        "N": 84.0,
        "l_pending": False,
        "L": 10.0,
        "cr_pending": False,
        "S.creatinine": 168.0,
        "ast_pending": False,
        "AST": 112.0,
        "alt_pending": False,
        "ALT": 72.0,
        "pr_pending": False,
        "PRad": 104.0,
        "sbp_pending": False,
        "SBPadd": 100.0,
    },
    "moderate": {
        "Month": "June",
        "Age": 34,
        "Sex": "Male",
        "OPD": "Inward",
        "Possibleexposure": "Yes",
        "Paddyfieldexposure": "No",
        "Floodexposure": "No",
        "Wetsoilexposure": "Yes",
        "Stagnantwaterexposure": "No",
        "Rathome": "once a week or less",
        "Walkingbarefootoutdoor": "rarely",
        "Neckstiffnessad": "No",
        "Hepatictendernessad": "No",
        "sym_fever": True,
        "sym_conj": False,
        "sym_myalgia": True,
        "sym_jaundice": False,
        "sym_oliguria": False,
        "sym_rigors": False,
        "sym_headache": True,
        "sym_vomit": False,
        "sym_bleeding": False,
        "wbc_pending": False,
        "WBCcount": 8900.0,
        "plt_pending": False,
        "Plateletcount": 128000.0,
        "n_pending": False,
        "N": 74.0,
        "l_pending": False,
        "L": 18.0,
        "cr_pending": False,
        "S.creatinine": 102.0,
        "ast_pending": False,
        "AST": 58.0,
        "alt_pending": True,
        "ALT": 48.0,
        "pr_pending": True,
        "PRad": 82.0,
        "sbp_pending": True,
        "SBPadd": 115.0,
    },
    "low_risk": {
        "Month": "July",
        "Age": 27,
        "Sex": "Female",
        "OPD": "OPD",
        "Possibleexposure": "No",
        "Paddyfieldexposure": "No",
        "Floodexposure": "No",
        "Wetsoilexposure": "No",
        "Stagnantwaterexposure": "No",
        "Rathome": "never",
        "Walkingbarefootoutdoor": "never",
        "Neckstiffnessad": "No",
        "Hepatictendernessad": "No",
        "sym_fever": True,
        "sym_conj": False,
        "sym_myalgia": False,
        "sym_jaundice": False,
        "sym_oliguria": False,
        "sym_rigors": False,
        "sym_headache": False,
        "sym_vomit": False,
        "sym_bleeding": False,
        "wbc_pending": False,
        "WBCcount": 6400.0,
        "plt_pending": False,
        "Plateletcount": 235000.0,
        "n_pending": False,
        "N": 60.0,
        "l_pending": False,
        "L": 31.0,
        "cr_pending": False,
        "S.creatinine": 74.0,
        "ast_pending": False,
        "AST": 26.0,
        "alt_pending": True,
        "ALT": 24.0,
        "pr_pending": True,
        "PRad": 76.0,
        "sbp_pending": True,
        "SBPadd": 115.0,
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


def apply_preset(preset_key: str) -> None:
    """Populate session_state widget values from a selected clinical preset."""
    for key, val in PRESETS[preset_key].items():
        st.session_state[key] = val


def init_session_state() -> None:
    """Initialize widget defaults on first page load."""
    if "Month" not in st.session_state:
        apply_preset("moderate")


def build_engineered_patient_df(fe: Any) -> pd.DataFrame:
    """Build a 1-row raw Day-1 DataFrame from UI inputs and apply ClinicalFeatureEngineer."""
    raw_cols = list(fe.feature_names_in_)
    row: dict[str, Any] = {col: np.nan for col in raw_cols}

    # Admission & Exposure Context
    row["Month"] = st.session_state["Month"]
    row["Age"] = float(st.session_state["Age"])
    row["Sex"] = st.session_state["Sex"]
    row["OPD"] = st.session_state["OPD"]
    row["Possibleexposure"] = st.session_state["Possibleexposure"]
    row["Paddyfieldexposure"] = st.session_state["Paddyfieldexposure"]
    row["Floodexposure"] = st.session_state["Floodexposure"]
    row["Wetsoilexposure"] = st.session_state["Wetsoilexposure"]
    row["Stagnantwaterexposure"] = st.session_state["Stagnantwaterexposure"]
    row["Rathome"] = st.session_state["Rathome"]
    row["Walkingbarefootoutdoor"] = st.session_state["Walkingbarefootoutdoor"]

    # Physical signs & symptoms
    row["Neckstiffnessad"] = st.session_state["Neckstiffnessad"]
    row["Hepatictendernessad"] = st.session_state["Hepatictendernessad"]
    row["Feverad"] = "Yes" if st.session_state["sym_fever"] else "No"
    row["Cnsuffusionad"] = "Yes" if st.session_state["sym_conj"] else "No"
    row["Musclepainad"] = "Yes" if st.session_state["sym_myalgia"] else "No"
    row["Jaundicead"] = "Yes" if st.session_state["sym_jaundice"] else "No"
    row["OliguriaAd"] = "Yes" if st.session_state["sym_oliguria"] else "No"
    row["Rigorsad"] = "Yes" if st.session_state["sym_rigors"] else "No"
    row["Headachead"] = "Yes" if st.session_state["sym_headache"] else "No"
    row["Vomitingadmission"] = "Yes" if st.session_state["sym_vomit"] else "No"
    row["Bleedingad"] = "Yes" if st.session_state["sym_bleeding"] else "No"

    # Labs & Vitals (pass np.nan when marked Pending / Not Done)
    row["WBCcount"] = np.nan if st.session_state["wbc_pending"] else float(st.session_state["WBCcount"])
    row["Plateletcount"] = np.nan if st.session_state["plt_pending"] else float(st.session_state["Plateletcount"])
    row["N"] = np.nan if st.session_state["n_pending"] else float(st.session_state["N"])
    row["L"] = np.nan if st.session_state["l_pending"] else float(st.session_state["L"])
    row["S.creatinine"] = np.nan if st.session_state["cr_pending"] else float(st.session_state["S.creatinine"])
    row["AST"] = np.nan if st.session_state["ast_pending"] else float(st.session_state["AST"])
    row["ALT"] = np.nan if st.session_state["alt_pending"] else float(st.session_state["ALT"])
    row["PRad"] = np.nan if st.session_state["pr_pending"] else float(st.session_state["PRad"])
    row["SBPadd"] = np.nan if st.session_state["sbp_pending"] else float(st.session_state["SBPadd"])

    raw_df = pd.DataFrame([row], columns=raw_cols)
    return fe.transform(raw_df)


def format_term_label(term_name: str, X_24: pd.DataFrame) -> str:
    """Format EBM main or interaction term into a readable clinical label with observed value."""
    if " & " in term_name:
        left, right = term_name.split(" & ", 1)
        l_lbl = CLINICAL_LABELS.get(left, left)
        r_lbl = CLINICAL_LABELS.get(right, right)
        return f"Interaction: {l_lbl} x {r_lbl}"

    label = CLINICAL_LABELS.get(term_name, term_name)
    if term_name in X_24.columns:
        val = X_24[term_name].iloc[0]
        if pd.isna(val):
            return f"{label} [Pending/Missing]"
        if isinstance(val, (int, float, np.number)):
            if term_name in {"Conjunctival_Suffusion", "Myalgia_Tenderness", "Jaundice_Any", "Renal_Oliguria"}:
                return f"{label} = {'Yes' if val == 1 else 'No'}"
            if term_name in {"WBCcount", "Plateletcount"}:
                return f"{label} = {val:,.0f}"
            return f"{label} = {val:.2f}"
        return f"{label} = {val}"
    return label


def render_local_explanation_chart(ebm: Any, X_24: pd.DataFrame) -> go.Figure:
    """Render top 12 local EBM log-odds contributions as a horizontal Plotly bar chart."""
    local_exp = ebm.explain_local(X_24)
    data = local_exp.data(0)
    names = list(data["names"])
    scores = [float(s) for s in data["scores"]]

    df_loc = pd.DataFrame(
        {
            "term": names,
            "label": [format_term_label(t, X_24) for t in names],
            "score": scores,
            "abs_score": [abs(s) for s in scores],
        }
    )
    top = df_loc.sort_values("abs_score", ascending=False).head(12).sort_values("score", ascending=True)
    colors = ["#E45756" if s >= 0 else "#2A9D8F" for s in top["score"]]

    fig = go.Figure(
        go.Bar(
            x=top["score"],
            y=top["label"],
            orientation="h",
            marker_color=colors,
            text=[f"{s:+.3f}" for s in top["score"]],
            textposition="outside",
            hovertemplate="%{y}<br>Log-Odds Contribution: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_width=1.2, line_dash="dash", line_color="#2C3E50")
    max_abs = max(0.2, float(top["abs_score"].max()) * 1.28)
    fig.update_layout(
        title="Top 12 Patient-Specific EBM Feature Contributions (Log-Odds Space)",
        xaxis_title="Contribution to Leptospirosis Log-Odds (Red = Increases Risk | Teal = Decreases Risk)",
        yaxis_title="",
        xaxis=dict(range=[-max_abs, max_abs]),
        height=440,
        margin=dict(l=20, r=40, t=50, b=40),
        template="plotly_white",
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
            template="plotly_white",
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
                fillcolor="rgba(228, 87, 86, 0.20)",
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
                line=dict(color="#C0392B", width=2.5),
                name="Risk Score (Log-Odds)",
            )
        )
    else:
        cats = [str(c) for c in data["names"]]
        colors = ["#E45756" if s >= 0 else "#4C78A8" for s in scores]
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

    fig.add_hline(y=0.0, line_dash="dash", line_color="#2C3E50", line_width=1.1)
    fig.update_layout(
        title=f"{CLINICAL_LABELS.get(term_name, term_name)} ({term_name}) | <Missing> bin = {miss_score:+.3f}",
        xaxis_title=term_name,
        yaxis_title="Log-Odds Contribution",
        height=430,
        template="plotly_white",
    )
    return fig


def main() -> None:
    init_session_state()
    fe, ebm, metadata = load_artifacts()
    prog_df, fair_df = load_reports()
    clin_thr = float(metadata["clinical_f2_threshold"])

    # -------------------------------------------------------------------------
    # SIDEBAR
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🩺 CM3720 Machine Learning")
        st.info("**Day-1 Leptospirosis Clinical Triage**\n\nSri Lankan Hospital Surveillance Cohort (Explainable Boosting Machine v3)")

        st.markdown("#### Decision Threshold Mode")
        mode = st.radio(
            "Operating Mode",
            options=[
                f"Clinical Triage Mode (F2-Optimized Threshold = {clin_thr:.3f} — High Sensitivity)",
                "Standard Mode (Threshold = 0.50)",
            ],
            index=0,
            label_visibility="collapsed",
        )
        active_threshold = clin_thr if "Clinical Triage Mode" in mode else 0.50

        st.markdown("#### Clinical Demo Presets")
        st.button(
            "🌾 High-Risk Paddy Farmer (Nov NE Monsoon)",
            on_click=apply_preset,
            args=("high_risk",),
            width="stretch",
        )
        st.button(
            "🏥 Moderate / Ambiguous Admission (Jun SW)",
            on_click=apply_preset,
            args=("moderate",),
            width="stretch",
        )
        st.button(
            "🌿 Low-Risk Dry-Season Mild Fever (Jul)",
            on_click=apply_preset,
            args=("low_risk",),
            width="stretch",
        )

        st.divider()
        st.markdown("#### Project Links")
        st.markdown(
            "- 🤗 [Hugging Face Dataset](https://huggingface.co/datasets/LahiruPramuditha2003/sl-leptospirosis-triage-app)\n"
            "- 📊 [DagsHub MLflow](https://dagshub.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml.mlflow)\n"
            "- 💻 [GitHub Repository](https://github.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml)"
        )

    # -------------------------------------------------------------------------
    # MAIN HEADER & TABS
    # -------------------------------------------------------------------------
    st.title("🩺 Sri Lanka Day-1 Leptospirosis Clinical Triage")
    st.caption(
        "Leakage-free Explainable AI decision support using **24 Day-1 admission features** "
        "(`EBM_v3_XAI_Optuna_Tuned` — Held-Out ROC-AUC **0.724**, PR-AUC **0.587**)."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Live Day-1 Triage & Local XAI",
            "2. Explainable AI & Improvement",
            "3. Evaluation Matrices & 6-Model Benchmark",
            "4. Dataset Card, MLOps & Disclaimer",
        ]
    )

    # =========================================================================
    # TAB 1: LIVE DAY-1 TRIAGE & LOCAL XAI
    # =========================================================================
    with tab1:
        st.markdown("#### Patient Day-1 Clinical Intake")
        col1, col2, col3 = st.columns([1.05, 1.05, 1.15], gap="large")

        with col1:
            st.markdown("**1. Admission & Exposure Context**")
            st.selectbox("Month of Admission", MONTH_OPTIONS, key="Month")
            st.number_input("Age (years)", min_value=0, max_value=110, step=1, key="Age")
            st.selectbox("Sex", ["Male", "Female"], key="Sex")
            st.selectbox("Admission Setting (OPD)", ["Inward", "OPD"], key="OPD")
            st.selectbox("Possible Environmental Exposure", ["Yes", "No"], key="Possibleexposure")

            with st.expander("Detailed Environmental & Animal Exposures", expanded=False):
                st.selectbox("Paddy Field Exposure", ["Yes", "No"], key="Paddyfieldexposure")
                st.selectbox("Floodwater Exposure", ["Yes", "No"], key="Floodexposure")
                st.selectbox("Wet Soil / Mud Exposure", ["Yes", "No"], key="Wetsoilexposure")
                st.selectbox("Stagnant Water Exposure", ["Yes", "No"], key="Stagnantwaterexposure")
                st.selectbox(
                    "Rats Seen at Home",
                    ["never", "once a week or less", ">once a week", "daily"],
                    key="Rathome",
                )
                st.selectbox(
                    "Walking Barefoot Outdoors",
                    ["never", "rarely", "often", "always"],
                    key="Walkingbarefootoutdoor",
                )

        with col2:
            st.markdown("**2. Day-1 Symptoms & Physical Signs**")
            st.selectbox("Neck Stiffness on Admission", ["No", "Yes"], key="Neckstiffnessad")
            st.selectbox("Hepatic Tenderness on Admission", ["No", "Yes"], key="Hepatictendernessad")
            st.markdown("Day-1 Hallmark Signs & Symptoms:")
            c2a, c2b = st.columns(2)
            with c2a:
                st.checkbox("Fever on Admission", key="sym_fever")
                st.checkbox("Conjunctival Suffusion", key="sym_conj")
                st.checkbox("Myalgia / Tenderness", key="sym_myalgia")
                st.checkbox("Jaundice", key="sym_jaundice")
                st.checkbox("Oliguria / Anuria", key="sym_oliguria")
            with c2b:
                st.checkbox("Rigors / Chills", key="sym_rigors")
                st.checkbox("Headache", key="sym_headache")
                st.checkbox("Vomiting / Nausea", key="sym_vomit")
                st.checkbox("Bleeding Manifestation", key="sym_bleeding")

        with col3:
            st.markdown("**3. Day-1 Routine Blood & Biochem Labs**")
            l_a, l_b = st.columns([2.2, 1.0])
            with l_a:
                st.number_input("WBC Count (/uL)", min_value=500.0, max_value=100000.0, step=100.0, key="WBCcount", disabled=st.session_state["wbc_pending"])
            with l_b:
                st.checkbox("Pending", key="wbc_pending")

            p_a, p_b = st.columns([2.2, 1.0])
            with p_a:
                st.number_input("Platelet Count (/uL)", min_value=1000.0, max_value=1000000.0, step=1000.0, key="Plateletcount", disabled=st.session_state["plt_pending"])
            with p_b:
                st.checkbox("Pending", key="plt_pending")

            n_a, n_b = st.columns([2.2, 1.0])
            with n_a:
                st.number_input("Neutrophils N (%)", min_value=0.0, max_value=100.0, step=1.0, key="N", disabled=st.session_state["n_pending"])
            with n_b:
                st.checkbox("Pending", key="n_pending")

            ly_a, ly_b = st.columns([2.2, 1.0])
            with ly_a:
                st.number_input("Lymphocytes L (%)", min_value=0.0, max_value=100.0, step=1.0, key="L", disabled=st.session_state["l_pending"])
            with ly_b:
                st.checkbox("Pending", key="l_pending")

            cr_a, cr_b = st.columns([2.2, 1.0])
            with cr_a:
                st.number_input("S. Creatinine (umol/L)", min_value=5.0, max_value=1500.0, step=5.0, key="S.creatinine", disabled=st.session_state["cr_pending"])
            with cr_b:
                st.checkbox("Pending", key="cr_pending")

            as_a, as_b = st.columns([2.2, 1.0])
            with as_a:
                st.number_input("AST (U/L)", min_value=1.0, max_value=5000.0, step=5.0, key="AST", disabled=st.session_state["ast_pending"])
            with as_b:
                st.checkbox("Pending", key="ast_pending")

            with st.expander("Optional ALT & Admission Vitals (PR / SBP)", expanded=False):
                al_a, al_b = st.columns([2.2, 1.0])
                with al_a:
                    st.number_input("ALT (U/L)", min_value=1.0, max_value=5000.0, step=5.0, key="ALT", disabled=st.session_state["alt_pending"])
                with al_b:
                    st.checkbox("Pending", key="alt_pending")

                pr_a, pr_b = st.columns([2.2, 1.0])
                with pr_a:
                    st.number_input("Pulse Rate (bpm)", min_value=30.0, max_value=220.0, step=2.0, key="PRad", disabled=st.session_state["pr_pending"])
                with pr_b:
                    st.checkbox("Pending", key="pr_pending")

                sb_a, sb_b = st.columns([2.2, 1.0])
                with sb_a:
                    st.number_input("Systolic BP (mmHg)", min_value=50.0, max_value=260.0, step=5.0, key="SBPadd", disabled=st.session_state["sbp_pending"])
                with sb_b:
                    st.checkbox("Pending", key="sbp_pending")

        # Run inference
        X_24 = build_engineered_patient_df(fe)
        prob_pos = float(ebm.predict_proba(X_24)[0, 1])
        unc = ebm.predict_with_uncertainty(X_24)[0]
        mean_logit, std_logit = float(unc[0]), float(unc[1])
        p_low = float(1.0 / (1.0 + np.exp(-(mean_logit - std_logit))))
        p_high = float(1.0 / (1.0 + np.exp(-(mean_logit + std_logit))))
        prob_sd = 0.5 * (p_high - p_low)

        is_high_risk = prob_pos >= active_threshold

        st.divider()
        st.markdown("#### Triage Assessment & Local XAI Explanation")
        if is_high_risk:
            st.error(
                f"### ⚠️ HIGH RISK — Prioritize Early Leptospirosis Management & Confirmatory PCR/MAT\n"
                f"Predicted probability **{prob_pos*100:.1f}%** meets/exceeds active threshold **{active_threshold:.3f}**."
            )
        else:
            st.success(
                f"### ✅ LOW RISK — Routine Febrile Monitoring\n"
                f"Predicted probability **{prob_pos*100:.1f}%** is below active threshold **{active_threshold:.3f}**."
            )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Confirmed Risk Probability", f"{prob_pos*100:.1f}%", delta=f"Threshold {active_threshold*100:.1f}%")
        k2.metric("Model Uncertainty (±1σ)", f"±{prob_sd*100:.1f}%", delta=f"Range {p_low*100:.1f}%–{p_high*100:.1f}%")
        nlr_val = X_24["NLR"].iloc[0]
        k3.metric("Computed NLR (N / L)", "Pending" if pd.isna(nlr_val) else f"{nlr_val:.2f}")
        pw_val = X_24["Platelet_WBC_Ratio"].iloc[0]
        k4.metric("Platelet / WBC Ratio", "Pending" if pd.isna(pw_val) else f"{pw_val:.2f}")

        st.plotly_chart(render_local_explanation_chart(ebm, X_24), width="stretch")

        with st.expander("View Engineered 24-Feature Vector Sent to EBM"):
            st.dataframe(X_24.T.rename(columns={0: "Value"}).astype(str), width="stretch")

    # =========================================================================
    # TAB 2: EXPLAINABLE AI & ITERATIVE IMPROVEMENT
    # =========================================================================
    with tab2:
        st.markdown("### 3-Stage XAI-Driven Improvement Loop")
        s1, s2, s3 = st.columns(3)
        s1.metric("Stage 1: EBM v1 (Raw 100 Features)", "ROC-AUC 0.658", "26 near-zero terms; <Missing> confounding")
        s2.metric("Stage 2: EBM v2 (24 XAI Features)", "ROC-AUC 0.705", "+0.047 AUC via ratio/symptom/exposure cleanup")
        s3.metric("Stage 3: EBM v3 (Optuna Tuned)", "ROC-AUC 0.724", "+0.066 total AUC; PR-AUC 0.587; Brier 0.194")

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
                    marker_color=["#F58518" if " & " in t else "#E45756" for t in top_imp["Term"]],
                )
            )
            imp_fig.update_layout(
                title="Top 15 Global Terms (Main + Interactions)",
                xaxis_title="Mean |Log-Odds|",
                height=430,
                template="plotly_white",
            )
            st.plotly_chart(imp_fig, width="stretch")

        st.divider()
        st.markdown("### XAI Diagnostic Figures")
        d1, d2 = st.columns(2)
        with d1:
            st.image(str(FIGURES_DIR / "xai_v1_fn_error_analysis.png"), caption="EBM v1 Local Error Analysis (True Positives vs Missed Cases)", width="stretch")
        with d2:
            st.image(str(FIGURES_DIR / "xai_v3_global_and_interactions.png"), caption="EBM v3 Final Production Main Effects & Pairwise Interactions", width="stretch")

    # =========================================================================
    # TAB 3: FULL EVALUATION MATRICES & 6-MODEL BENCHMARK
    # =========================================================================
    with tab3:
        st.markdown("### 6-Model Progression Benchmark (5-Fold CV + Held-Out Test, n = 347)")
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
            ).highlight_max(subset=["CV ROC-AUC", "CV PR-AUC", "Test ROC-AUC", "Test PR-AUC", "MCC (F2)"], color="#D5F5E3")
            .highlight_min(subset=["Test Brier"], color="#D5F5E3"),
            width="stretch",
            hide_index=True,
        )

        st.markdown("### Hospital Subgroup Fairness Audit (`EBM_v3_XAI_Optuna_Tuned` @ Clinical Threshold)")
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
            st.image(str(FIGURES_DIR / "eval_calibration_and_probs.png"), caption="Calibration Reliability & Predicted Risk Distribution", width="stretch")

        g2a, g2b = st.columns(2)
        with g2a:
            st.image(str(FIGURES_DIR / "eval_confusion_matrices.png"), caption="Confusion Matrices (Default 0.50 & Clinical F2 Thresholds)", width="stretch")
        with g2b:
            st.image(str(FIGURES_DIR / "eval_subgroup_fairness.png"), caption="Hospital-by-Hospital Fairness Audit", width="stretch")

    # =========================================================================
    # TAB 4: DATASET CARD, MLOPS PIPELINE & DISCLAIMER
    # =========================================================================
    with tab4:
        st.markdown("### Dataset & Source Citation")
        st.markdown(
            "- **Cohort**: `1,734` acute febrile admissions (`591` Confirmed leptospirosis [`34.1%`], `1,143` Not detected [`65.9%`]) across 8 Sri Lankan hospitals (`2016–2019`).\n"
            "- **Source**: Multi-center Sri Lankan surveillance dataset curated by **Rajarata University of Sri Lanka**, **University of Peradeniya**, and **Yale University** (*Elsevier Data in Brief*, 2022, DOI: `10.1016/j.dib.2022.108378`, Mendeley Data `zmxmp42g9p`).\n"
            "- **Leakage Firewall**: Strictly removes all `83` confirmatory qPCR/MAT columns, `504` Days 2–10 longitudinal columns, and hospital/outcome identifiers (`Serial`, `Indexno`, `Year`, `ICU`, `WBC_first_day`, `WBCCount1`). `Hospital` and `Ethnicity` are retained strictly as audit-only columns."
        )

        st.markdown("### End-to-End MLOps Architecture")
        st.markdown(
            "1. **Reproducible Data & Training Pipeline (`DVC`)**: `dvc.yaml` orchestrates `preprocess` → `train_v1` → `xai_audit` → `train_v2`.\n"
            "2. **Experiment Tracking (`MLflow` + `DagsHub`)**: All 6 model families, CV metrics, held-out test metrics, Optuna search params, and figures are logged to DagsHub MLflow.\n"
            "3. **Automated Quality Gate (`pytest` + `GitHub Actions`)**: CI validates feature engineering invariance, missing-lab tolerance, model prediction bounds, and zero target leakage.\n"
            "4. **Glass-Box Deployment (`Streamlit`)**: Real-time Day-1 risk scoring with native `<Missing>` handling, uncertainty bands, and local log-odds waterfall explanations."
        )

        st.warning(
            "**Clinical & Ethical Disclaimer**: This application is an academic machine learning research prototype "
            "for **Day-1 triage prioritization only**. It is **not** a certified medical device and must **not** be used as a "
            "standalone diagnostic tool. Always rely on licensed clinician judgment and confirmatory laboratory testing (PCR/MAT)."
        )


if __name__ == "__main__":
    main()
