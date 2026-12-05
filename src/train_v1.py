"""Phase 2 training & benchmarking runner (Baselines, FIGS Challenger, Raw EBM v1).

Run as:
    python -m src.train_v1
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Callable

import joblib
import mlflow
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from imodels import FIGSClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.evaluate import (
    compute_all_metrics,
    compute_subgroup_fairness,
    find_optimal_clinical_threshold,
    plot_calibration_and_probs,
    plot_confusion_matrices,
    plot_roc_pr_curves,
    plot_subgroup_fairness,
)
from src.preprocess import load_config

ROOT_DIR = Path(__file__).resolve().parent.parent
NA_TOKENS = ["", "NA", "N/A", "nan", "NaN", "null", "NULL"]
CV_METRIC_KEYS = [
    "roc_auc",
    "pr_auc",
    "f1_score",
    "f2_score",
    "balanced_accuracy",
    "brier_score",
]


def load_processed_split(path: Path) -> pd.DataFrame:
    """Load processed train/test CSV while preserving 'None' category in TertiaryEducation."""
    return pd.read_csv(
        path,
        low_memory=False,
        keep_default_na=False,
        na_values=NA_TOKENS,
    )


def configure_mlflow(experiment_name: str) -> str:
    """Configure MLflow tracking with DagsHub credentials and local fallback."""
    load_dotenv(ROOT_DIR / ".env")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    dagshub_user = os.getenv("DAGSHUB_USERNAME", "").strip()
    dagshub_token = os.getenv("DAGSHUB_TOKEN", "").strip()

    if tracking_uri and dagshub_user and dagshub_token:
        os.environ["MLFLOW_TRACKING_USERNAME"] = dagshub_user
        os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
        try:
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)
            return tracking_uri
        except Exception as exc:  # pragma: no cover - network/auth fallback
            print(f"[MLflow] Remote tracking unavailable ({exc}); falling back to local ./mlruns.")

    local_uri = (ROOT_DIR / "mlruns").resolve().as_uri()
    mlflow.set_tracking_uri(local_uri)
    mlflow.set_experiment(experiment_name)
    return local_uri


def build_tabular_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """Standard median+scaled numeric and most-frequent+OHE categorical preprocessor."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )


def build_model_specs(
    numeric_cols: list[str],
    categorical_cols: list[str],
    random_state: int,
) -> list[tuple[str, Callable[[], Any], dict[str, Any]]]:
    """Return ordered list of (model_name, estimator_factory, params_dict)."""
    return [
        (
            "Baseline_LogisticRegression",
            lambda: Pipeline(
                steps=[
                    ("pre", build_tabular_preprocessor(numeric_cols, categorical_cols)),
                    ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
                ]
            ),
            {
                "model_family": "LogisticRegression",
                "preprocessing": "median_impute+standard_scale+ohe",
                "max_iter": 1000,
                "n_features": len(numeric_cols) + len(categorical_cols),
            },
        ),
        (
            "Baseline_DecisionTree",
            lambda: Pipeline(
                steps=[
                    ("pre", build_tabular_preprocessor(numeric_cols, categorical_cols)),
                    (
                        "clf",
                        DecisionTreeClassifier(
                            max_depth=5,
                            min_samples_leaf=10,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {
                "model_family": "DecisionTreeClassifier",
                "preprocessing": "median_impute+standard_scale+ohe",
                "max_depth": 5,
                "min_samples_leaf": 10,
                "n_features": len(numeric_cols) + len(categorical_cols),
            },
        ),
        (
            "Challenger_FIGS",
            lambda: Pipeline(
                steps=[
                    ("pre", build_tabular_preprocessor(numeric_cols, categorical_cols)),
                    (
                        "clf",
                        FIGSClassifier(
                            max_rules=15,
                            max_trees=5,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {
                "model_family": "FIGSClassifier",
                "preprocessing": "median_impute+standard_scale+ohe",
                "max_rules": 15,
                "max_trees": 5,
                "n_features": len(numeric_cols) + len(categorical_cols),
            },
        ),
        (
            "EBM_v1_Raw100",
            lambda: ExplainableBoostingClassifier(
                random_state=random_state,
                n_jobs=-1,
            ),
            {
                "model_family": "ExplainableBoostingClassifier",
                "preprocessing": "native_ebm_missing_and_categoricals",
                "interactions": "3x",
                "outer_bags": 14,
                "n_features": len(numeric_cols) + len(categorical_cols),
            },
        ),
    ]


def evaluate_cv_and_test(
    name: str,
    estimator_factory: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_folds: int,
    random_state: int,
) -> dict[str, Any]:
    """Run Stratified K-Fold CV, derive OOF clinical threshold, fit full train, evaluate test."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(X_train), dtype=float)
    fold_metrics: list[dict[str, float | int]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for train_idx, val_idx in skf.split(X_train, y_train):
            est = estimator_factory()
            est.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            val_prob = est.predict_proba(X_train.iloc[val_idx])[:, 1]
            oof_probs[val_idx] = val_prob
            fold_metrics.append(compute_all_metrics(y_train.iloc[val_idx], val_prob, threshold=0.50))

        # Fit on full training split
        full_est = estimator_factory()
        full_est.fit(X_train, y_train)
        test_prob = full_est.predict_proba(X_test)[:, 1]

    cv_summary: dict[str, float] = {}
    for key in CV_METRIC_KEYS:
        vals = [float(fm[key]) for fm in fold_metrics]
        cv_summary[f"cv_{key}_mean"] = float(np.mean(vals))
        cv_summary[f"cv_{key}_std"] = float(np.std(vals, ddof=1))

    # Derive clinical F2 threshold strictly on OOF train probabilities
    clin_thr, oof_clin_metrics = find_optimal_clinical_threshold(
        y_train, oof_probs, min_specificity=0.45
    )

    test_metrics_050 = compute_all_metrics(y_test, test_prob, threshold=0.50)
    test_metrics_clin = compute_all_metrics(y_test, test_prob, threshold=clin_thr)

    return {
        "name": name,
        "estimator": full_est,
        "cv_summary": cv_summary,
        "oof_probs": oof_probs,
        "oof_clinical_metrics": oof_clin_metrics,
        "clinical_threshold": clin_thr,
        "test_prob": test_prob,
        "test_050": test_metrics_050,
        "test_clinical": test_metrics_clin,
    }


def build_benchmark_dataframe(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Assemble combined 5-fold CV and Held-Out Test benchmark comparison table."""
    rows = []
    for name, res in results.items():
        row: dict[str, Any] = {"model": name, **res["cv_summary"]}
        for k, v in res["test_050"].items():
            row[f"test050_{k}"] = v
        for k, v in res["test_clinical"].items():
            row[f"testclin_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def log_runs_to_mlflow(
    results: dict[str, dict[str, Any]],
    model_params_map: dict[str, dict[str, Any]],
    ebm_model_path: Path,
    benchmark_csv_path: Path,
    figure_paths: list[Path],
    subgroup_csv_path: Path,
) -> None:
    """Log each evaluated model as a separate MLflow run with params, metrics, and artifacts."""
    for name, res in results.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params(model_params_map[name])
            mlflow.log_param("clinical_f2_threshold", round(res["clinical_threshold"], 4))

            metrics_to_log: dict[str, float] = {}
            for k, v in res["cv_summary"].items():
                metrics_to_log[k] = float(v)
            for k, v in res["test_050"].items():
                if isinstance(v, (int, float)) and not np.isnan(v):
                    metrics_to_log[f"test_050_{k}"] = float(v)
            for k, v in res["test_clinical"].items():
                if isinstance(v, (int, float)) and not np.isnan(v):
                    metrics_to_log[f"test_clin_{k}"] = float(v)

            mlflow.log_metrics(metrics_to_log)
            mlflow.log_artifact(str(benchmark_csv_path), artifact_path="reports")
            if name == "EBM_v1_Raw100":
                mlflow.log_artifact(str(ebm_model_path), artifact_path="models")
                mlflow.log_artifact(str(subgroup_csv_path), artifact_path="reports")
                for fig_p in figure_paths:
                    mlflow.log_artifact(str(fig_p), artifact_path="figures")


def print_results_summary(
    tracking_uri: str,
    results: dict[str, dict[str, Any]],
    subgroup_df: pd.DataFrame,
) -> None:
    """Print clean CV, Held-Out Test (0.50 and F2), and Hospital fairness tables."""
    print("\n" + "=" * 104)
    print(f"MLFLOW TRACKING URI: {tracking_uri}")
    print("=" * 104)

    print("\n--- 1. STRATIFIED 5-FOLD CV BENCHMARK (train.csv, n = 1,387) ---")
    cv_hdr = (
        f"{'Model':<28} | {'ROC-AUC':<13} | {'PR-AUC':<13} | "
        f"{'F1':<13} | {'F2':<13} | {'BalAcc':<13} | {'Brier':<13}"
    )
    print(cv_hdr)
    print("-" * len(cv_hdr))
    for name, res in results.items():
        c = res["cv_summary"]
        print(
            f"{name:<28} | "
            f"{c['cv_roc_auc_mean']:.3f}+/-{c['cv_roc_auc_std']:.3f} | "
            f"{c['cv_pr_auc_mean']:.3f}+/-{c['cv_pr_auc_std']:.3f} | "
            f"{c['cv_f1_score_mean']:.3f}+/-{c['cv_f1_score_std']:.3f} | "
            f"{c['cv_f2_score_mean']:.3f}+/-{c['cv_f2_score_std']:.3f} | "
            f"{c['cv_balanced_accuracy_mean']:.3f}+/-{c['cv_balanced_accuracy_std']:.3f} | "
            f"{c['cv_brier_score_mean']:.3f}+/-{c['cv_brier_score_std']:.3f}"
        )

    print("\n--- 2. HELD-OUT TEST BENCHMARK AT DEFAULT THRESHOLD = 0.50 (test.csv, n = 347) ---")
    t_hdr = (
        f"{'Model':<28} | {'Thr':>5} | {'AUC':>5} | {'AP':>5} | {'Sens':>5} | "
        f"{'Spec':>5} | {'PPV':>5} | {'NPV':>5} | {'F1':>5} | {'F2':>5} | {'MCC':>6} | {'Brier':>5}"
    )
    print(t_hdr)
    print("-" * len(t_hdr))
    for name, res in results.items():
        m = res["test_050"]
        print(
            f"{name:<28} | {m['threshold']:>5.2f} | {m['roc_auc']:>5.3f} | {m['pr_auc']:>5.3f} | "
            f"{m['sensitivity_recall']:>5.3f} | {m['specificity']:>5.3f} | {m['precision_ppv']:>5.3f} | "
            f"{m['npv']:>5.3f} | {m['f1_score']:>5.3f} | {m['f2_score']:>5.3f} | "
            f"{m['mcc']:>6.3f} | {m['brier_score']:>5.3f}"
        )

    print("\n--- 3. HELD-OUT TEST BENCHMARK AT OOF CLINICAL F2 THRESHOLD (Spec >= 0.45) ---")
    print(t_hdr)
    print("-" * len(t_hdr))
    for name, res in results.items():
        m = res["test_clinical"]
        print(
            f"{name:<28} | {m['threshold']:>5.3f} | {m['roc_auc']:>5.3f} | {m['pr_auc']:>5.3f} | "
            f"{m['sensitivity_recall']:>5.3f} | {m['specificity']:>5.3f} | {m['precision_ppv']:>5.3f} | "
            f"{m['npv']:>5.3f} | {m['f1_score']:>5.3f} | {m['f2_score']:>5.3f} | "
            f"{m['mcc']:>6.3f} | {m['brier_score']:>5.3f}"
        )

    print("\n--- 4. EBM_v1_Raw100 SUBGROUP FAIRNESS BY HOSPITAL (Held-Out Test, Clinical F2 Threshold) ---")
    print(subgroup_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def main() -> None:
    cfg = load_config()
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    random_state = int(data_cfg["random_state"])
    cv_folds = int(train_cfg["cv_folds"])
    target_col = data_cfg["target_col"]
    audit_cols = list(data_cfg["audit_only_cols"])

    tracking_uri = configure_mlflow("sl-leptospirosis-day1-triage")

    train_df = load_processed_split(ROOT_DIR / data_cfg["train_path"])
    test_df = load_processed_split(ROOT_DIR / data_cfg["test_path"])

    drop_cols = audit_cols + [target_col]
    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df[target_col].astype(int)
    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df[target_col].astype(int)

    assert X_train.shape == (1387, 100), f"Unexpected X_train shape: {X_train.shape}"
    assert X_test.shape == (347, 100), f"Unexpected X_test shape: {X_test.shape}"

    numeric_cols = X_train.select_dtypes(include="number").columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude="number").columns.tolist()

    specs = build_model_specs(numeric_cols, categorical_cols, random_state)
    results: dict[str, dict[str, Any]] = {}
    params_map: dict[str, dict[str, Any]] = {}

    for name, factory, params in specs:
        print(f"Training & cross-validating {name}...")
        results[name] = evaluate_cv_and_test(
            name=name,
            estimator_factory=factory,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            cv_folds=cv_folds,
            random_state=random_state,
        )
        params_map[name] = params

    # Save primary EBM v1 artifact & benchmark CSV
    models_dir = ROOT_DIR / "models"
    reports_dir = ROOT_DIR / "reports"
    fig_dir = reports_dir / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    ebm_path = models_dir / "ebm_v1_raw.joblib"
    joblib.dump(results["EBM_v1_Raw100"]["estimator"], ebm_path)

    benchmark_df = build_benchmark_dataframe(results)
    benchmark_csv_path = reports_dir / "v1_benchmark_comparison.csv"
    benchmark_df.to_csv(benchmark_csv_path, index=False)

    # Hospital subgroup fairness audit for EBM_v1_Raw100
    ebm_clin_thr = float(results["EBM_v1_Raw100"]["clinical_threshold"])
    ebm_test_prob = results["EBM_v1_Raw100"]["test_prob"]
    subgroup_df = compute_subgroup_fairness(
        df_audit=test_df[audit_cols],
        group_col="Hospital",
        y_true=y_test,
        y_prob=ebm_test_prob,
        threshold=ebm_clin_thr,
    )
    subgroup_csv_path = reports_dir / "v1_hospital_subgroup_fairness.csv"
    subgroup_df.to_csv(subgroup_csv_path, index=False)

    # Generate all 4 evaluation figures (300 DPI)
    fig_cm = fig_dir / "eval_confusion_matrices.png"
    fig_roc_pr = fig_dir / "eval_roc_pr_curves.png"
    fig_cal = fig_dir / "eval_calibration_and_probs.png"
    fig_fair = fig_dir / "eval_subgroup_fairness.png"

    plot_confusion_matrices(results, y_test, fig_cm)
    plot_roc_pr_curves(results, y_test, fig_roc_pr)
    plot_calibration_and_probs(results, y_test, "EBM_v1_Raw100", fig_cal)
    plot_subgroup_fairness(subgroup_df, "Hospital", "EBM_v1_Raw100", ebm_clin_thr, fig_fair)

    # Log to MLflow (DagsHub or local fallback)
    log_runs_to_mlflow(
        results=results,
        model_params_map=params_map,
        ebm_model_path=ebm_path,
        benchmark_csv_path=benchmark_csv_path,
        figure_paths=[fig_cm, fig_roc_pr, fig_cal, fig_fair],
        subgroup_csv_path=subgroup_csv_path,
    )

    print_results_summary(tracking_uri, results, subgroup_df)


if __name__ == "__main__":
    main()
