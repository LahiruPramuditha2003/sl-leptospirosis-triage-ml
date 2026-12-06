# 🩺 Sri Lanka Day-1 Leptospirosis Clinical Triage (Explainable ML & MLOps)

[![CI Pipeline](https://github.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml/actions/workflows/ci.yml)

An end-to-end **Explainable AI (XAI) & MLOps** clinical decision-support system for **Day-1 hospital triage of Leptospirosis** across Sri Lankan hospitals, powered by a glass-box **Explainable Boosting Machine (EBM)**.

---

## 🔗 Project Links

- **Live Streamlit Triage App**: [https://sl-leptospirosis-triage-mlgit-gkogkj94kd8a6nty9dz2zh.streamlit.app/](https://sl-leptospirosis-triage-mlgit-gkogkj94kd8a6nty9dz2zh.streamlit.app/)
- **Hugging Face Processed Dataset**: [https://huggingface.co/datasets/LahiruPramuditha2003/sl-leptospirosis-triage-app](https://huggingface.co/datasets/LahiruPramuditha2003/sl-leptospirosis-triage-app)
- **DagsHub MLflow Experiments**: [https://dagshub.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml.mlflow](https://dagshub.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml.mlflow)
- **GitHub Repository**: [https://github.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml](https://github.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml)
- **Original Dataset**: [https://data.mendeley.com/datasets/zmxmp42g9p](https://data.mendeley.com/datasets/zmxmp42g9p)

---

## 📋 Project Overview

Leptospirosis is a high-mortality zoonotic infection endemic across Sri Lanka's agricultural and monsoon-affected regions. On Day 1 of admission, clinicians face severe diagnostic overlap with dengue and undifferentiated febrile illnesses while confirmatory qPCR and paired MAT tests are delayed or unavailable.

This project enforces a **strict Day-1 Leakage Firewall** on the 806-column multi-center surveillance dataset (`1,734` patients; `591` Confirmed / `1,143` Not detected) and applies an **iterative XAI diagnostic loop** to refine a raw 100-feature EBM into a lean, calibrated, clinician-ready **24-feature glass-box EBM** with native `<Missing>` handling for pending labs.

---

## 📊 6-Model Progression Results

Evaluated via **Stratified 5-Fold CV** (`train.csv`, `n = 1,387`) and on the **Held-Out Test Set** (`test.csv`, `n = 347`, thresholded both at default `0.50` and OOF clinical `F2` threshold subject to `Specificity >= 0.45`):

| Model | Features | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test Brier | Clinical F2 Thr | Sens (F2) | Spec (F2) | F1 (F2) | F2 (F2) | MCC (F2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_LogisticRegression` | 100 (OHE) | `0.642 ± 0.025` | `0.476 ± 0.018` | `0.643` | `0.487` | `0.220` | `0.234` | `0.771` | `0.437` | `0.538` | `0.658` | `0.204` |
| `Baseline_DecisionTree` | 100 (OHE) | `0.590 ± 0.024` | `0.411 ± 0.016` | `0.615` | `0.428` | `0.223` | `0.295` | `0.898` | `0.262` | `0.539` | `0.710` | `0.187` |
| `Challenger_FIGS` | 100 (OHE) | `0.603 ± 0.020` | `0.426 ± 0.016` | `0.631` | `0.455` | `0.219` | `0.396` | `0.780` | `0.345` | `0.511` | `0.644` | `0.129` |
| `EBM_v1_Raw100` | 100 | `0.653 ± 0.035` | `0.477 ± 0.040` | `0.658` | `0.551` | `0.208` | `0.244` | `0.797` | `0.424` | `0.547` | `0.673` | `0.219` |
| `EBM_v2_XAI_Features` | 24 | `0.676 ± 0.031` | `0.505 ± 0.056` | `0.705` | `0.565` | `0.199` | `0.274` | `0.805` | `0.459` | `0.564` | `0.687` | `0.259` |
| **`EBM_v3_XAI_Optuna_Tuned`** | **24** | **`0.684 ± 0.025`** | **`0.517 ± 0.035`** | **`0.724`** | **`0.587`** | **`0.194`** | **`0.289`** | **`0.797`** | **`0.480`** | **`0.568`** | **`0.686`** | **`0.269`** |

---

## 🔍 XAI Improvement Methodology

1. **Leakage Firewall & Sentinel Sanitization (`src/preprocess.py`)**:
   - Excluded all `83` confirmatory PCR/MAT columns, `504` Days 2–10 longitudinal columns, and hospital/outcome identifiers (`Serial`, `Indexno`, `Year`, `ICU`, `WBC_first_day`, `WBCCount1`).
   - Preserved `Hospital` and `Ethnicity` strictly as **audit-only** columns for cross-hospital fairness evaluation.
   - Cleaned `'99.0'` SPSS missingness sentinels (`Puscells`, `TertiaryEducation`), preserved `'None'` education levels (`1,217` rows), and nullified physiologically impossible outliers (`L > 100`, `PCV > 70`).
2. **XAI Diagnostic Audit on `EBM_v1_Raw100` (`src/xai_audit.py`)**:
   - Identified `26/100` near-zero main terms (`importance < 0.01`) and `290/400` near-zero total terms.
   - Audited `<Missing>` bin log-odds scores, uncovering hospital-protocol missingness confounding on sparse variables such as `ESR` (76.5% missing, all observed bins negative while `<Missing>` was `+0.045`), `WorkPlaceworkingpaddyfield` (76.1% missing), `Sex` (`-0.180`), and `Age` (`-0.135`).
   - Compared local contributions on True Positives vs. False Negatives to pinpoint features driving missed diagnoses.
3. **24-Feature Clinical Engineering (`src/features.py`)**:
   - Engineered 11 clinical composites/ratios (`NLR`, `Platelet_WBC_Ratio`, `Shock_Index`, `AST_ALT_Ratio`, OR-consolidated `Conjunctival_Suffusion`, `Myalgia_Tenderness`, `Jaundice_Any`, `Renal_Oliguria`, `Hallmark_Symptom_Count`, normalized `Exposure_Risk_Score`, and Sri Lankan `Monsoon_Season`) paired with 13 core admission predictors.
   - Eliminated sparse hospital-specific questionnaire artifacts, raising test ROC-AUC from `0.658` → `0.705` (`EBM_v2`).
4. **Optuna Bayesian Tuning (`src/train_v2.py`)**:
   - Tuned 35 trials (5-fold Stratified CV maximizing `0.6 * ROC_AUC + 0.4 * PR_AUC`), discovering 5 seasonal interaction surfaces (e.g., `Exposure_Risk_Score & Monsoon_Season`, `Plateletcount & Monsoon_Season`, `Shock_Index & Monsoon_Season`) and raising test ROC-AUC to **`0.724`** (`PR-AUC = 0.587`, `Brier = 0.194`).

---

## 📁 Repository Structure

```text
Assignment2/
├── .github/workflows/ci.yml      # GitHub Actions pytest CI workflow
├── config/params.yaml            # Dataset paths, plausibility bounds & training config
├── data/
│   ├── raw/                      # Local untouched raw CSV (gitignored)
│   └── processed/                # Leakage-free Day-1 CSV & stratified train/test splits
├── models/
│   ├── ebm_v1_raw.joblib
│   ├── feature_engineer.joblib
│   ├── ebm_final_production.joblib
│   └── production_metadata.json
├── reports/
│   ├── figures/                  # 300-DPI EDA, XAI audit, and evaluation plots
│   ├── final_model_progression.csv
│   └── v3_hospital_subgroup_fairness.csv
├── scripts/
│   ├── audit_day1_details.py
│   └── run_eda.py
├── src/
│   ├── preprocess.py
│   ├── features.py
│   ├── evaluate.py
│   ├── train_v1.py
│   ├── xai_audit.py
│   └── train_v2.py
├── tests/test_pipeline.py
├── app.py                        # 4-Tab Interactive Streamlit Clinical Triage App
├── dvc.yaml                      # Reproducible DVC pipeline stages
├── DATASET_CARD.md               # Hugging Face Datasets Data Card
└── requirements.txt
```

---

## 🚀 Local Setup & Execution

```bash
# 1. Create and activate Python 3.12 virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Run automated test suite
pytest -v

# 4. Launch Streamlit Clinical Triage App
streamlit run app.py
```

To reproduce the full DVC pipeline end-to-end (requires local `data/raw/leptospirosis_raw.csv`):

```bash
dvc repro
```

---

## ⚠️ Clinical & Ethical Disclaimer

This application is an academic machine learning prototype intended strictly for **Day-1 triage research and educational demonstration**. It is **not** a certified medical device and must **not** replace licensed clinician assessment or confirmatory diagnostic testing (qPCR / MAT).
