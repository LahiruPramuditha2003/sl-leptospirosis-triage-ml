"""Phase 3 training, Optuna tuning, MLflow logging, and 6-model progression benchmark.

Run as:
    python -m src.train_v2
"""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_cache"))

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
from interpret.glassbox import ExplainableBoostingClassifier
from matplotlib.patches import Patch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.evaluate import (
    compute_all_metrics,
    compute_subgroup_fairness,
    find_optimal_clinical_threshold,
    plot_calibration_and_probs,
    plot_confusion_matrices,
    plot_roc_pr_curves,
    plot_subgroup_fairness,
)
from src.features import FINAL_24_FEATURES, ClinicalFeatureEngineer
from src.preprocess import load_config
from src.train_v1 import (
    build_model_specs,
    configure_mlflow,
    evaluate_cv_and_test,
    load_processed_split,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def _configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
        }
    )


def build_production_metadata(
    X_train_24: pd.DataFrame,
    ebm_v3: ExplainableBoostingClassifier,
    best_params: dict[str, Any],
    v3_result: dict[str, Any],
) -> dict[str, Any]:
    """Build UI & serving metadata for the 24-feature production EBM model."""
    feature_specs: dict[str, dict[str, Any]] = {}
    for col in FINAL_24_FEATURES:
        s = X_train_24[col]
        if pd.api.types.is_numeric_dtype(s):
            feature_specs[col] = {
                "dtype": "numeric",
                "median": float(s.median()),
                "p05": float(s.quantile(0.05)),
                "p95": float(s.quantile(0.95)),
                "min": float(s.min()),
                "max": float(s.max()),
                "missing_pct": round(float(s.isna().mean() * 100.0), 2),
            }
        else:
            mode_val = str(s.mode(dropna=True).iloc[0]) if not s.dropna().empty else None
            categories = sorted([str(v) for v in s.dropna().unique().tolist()])
            feature_specs[col] = {
                "dtype": "categorical",
                "default": mode_val,
                "categories": categories,
                "missing_pct": round(float(s.isna().mean() * 100.0), 2),
            }

    return {
        "model_name": "EBM_v3_XAI_Optuna_Tuned",
        "n_features": len(FINAL_24_FEATURES),
        "feature_names": list(FINAL_24_FEATURES),
        "default_threshold": 0.50,
        "clinical_f2_threshold": round(float(v3_result["clinical_threshold"]), 4),
        "best_optuna_params": best_params,
        "cv_metrics": v3_result["cv_summary"],
        "test_metrics_050": v3_result["test_050"],
        "test_metrics_clinical": v3_result["test_clinical"],
        "feature_specs": feature_specs,
        "n_ebm_terms": len(ebm_v3.term_names_),
    }


def plot_v3_global_and_interactions(
    ebm_v3: ExplainableBoostingClassifier,
    out_path: Path,
) -> pd.DataFrame:
    """Plot final production EBM global main effects and pairwise interaction importances."""
    _configure_plot_style()
    global_exp = ebm_v3.explain_global()
    g_data = global_exp.data()
    name_to_idx = {tn: i for i, tn in enumerate(ebm_v3.term_names_)}

    records = []
    for tname, imp in zip(g_data["names"], g_data["scores"]):
        idx = name_to_idx[tname]
        is_inter = len(ebm_v3.term_features_[idx]) > 1
        records.append(
            {
                "term_name": tname,
                "term_type": "interaction" if is_inter else "main",
                "importance": float(imp),
            }
        )
    df_imp = pd.DataFrame(records).sort_values("importance", ascending=False).reset_index(drop=True)

    main_df = df_imp[df_imp["term_type"] == "main"].iloc[::-1]
    inter_df = df_imp[df_imp["term_type"] == "interaction"].iloc[::-1]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14.5, 7.2),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    # Left: All 24 main-effect features
    y1 = np.arange(len(main_df))
    axes[0].barh(y1, main_df["importance"], color="#E45756", edgecolor="black", linewidth=0.5, alpha=0.88)
    axes[0].set_yticks(y1)
    axes[0].set_yticklabels(main_df["term_name"], fontsize=8.8)
    axes[0].set_xlabel("Mean Absolute Log-Odds Contribution")
    axes[0].set_title(f"All {len(main_df)} Clinical Main Effects (1D Shape Terms)")
    axes[0].set_xlim(0, main_df["importance"].max() * 1.18)
    for yi, val in enumerate(main_df["importance"]):
        axes[0].text(val + main_df["importance"].max() * 0.015, yi, f"{val:.4f}", va="center", fontsize=7.8)

    # Right: Pairwise interactions
    if not inter_df.empty:
        y2 = np.arange(len(inter_df))
        axes[1].barh(y2, inter_df["importance"], color="#F58518", edgecolor="black", linewidth=0.5, alpha=0.88)
        axes[1].set_yticks(y2)
        axes[1].set_yticklabels(inter_df["term_name"], fontsize=8.5)
        axes[1].set_xlabel("Mean Absolute Log-Odds Contribution")
        axes[1].set_title(f"Selected Pairwise Interactions ({len(inter_df)} 2D Terms)")
        axes[1].set_xlim(0, inter_df["importance"].max() * 1.22)
        for yi, val in enumerate(inter_df["importance"]):
            axes[1].text(val + inter_df["importance"].max() * 0.015, yi, f"{val:.4f}", va="center", fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "No pairwise interactions selected\n(interactions = 0)", ha="center", va="center", fontsize=10)
        axes[1].set_axis_off()

    legend_handles = [
        Patch(facecolor="#E45756", edgecolor="black", label="1D Clinical Main Effect"),
        Patch(facecolor="#F58518", edgecolor="black", label="2D Pairwise Interaction"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "EBM_v3_XAI_Optuna_Tuned: Final Production Global Feature & Interaction Importances",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return df_imp


def reconstruct_v1_results(
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    X_test_raw: pd.DataFrame,
    y_test: pd.Series,
    v1_csv_path: Path,
    ebm_v1_path: Path,
    random_state: int,
) -> dict[str, dict[str, Any]]:
    """Reconstruct v1 model test predictions & CV metrics from Phase 2 benchmark without refitting EBM v1 CV."""
    v1_df = pd.read_csv(v1_csv_path)
    numeric_cols = X_train_raw.select_dtypes(include="number").columns.tolist()
    categorical_cols = X_train_raw.select_dtypes(exclude="number").columns.tolist()
    specs = build_model_specs(numeric_cols, categorical_cols, random_state)
    factory_map = {name: factory for name, factory, _ in specs}

    reconstructed: dict[str, dict[str, Any]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for _, row in v1_df.iterrows():
            name = str(row["model"])
            clin_thr = float(row["testclin_threshold"])
            if name == "EBM_v1_Raw100" and ebm_v1_path.exists():
                est = joblib.load(ebm_v1_path)
            else:
                est = factory_map[name]()
                est.fit(X_train_raw, y_train)
            test_prob = est.predict_proba(X_test_raw)[:, 1]
            cv_summary = {
                k: float(row[k])
                for k in v1_df.columns
                if k.startswith("cv_")
            }
            reconstructed[name] = {
                "name": name,
                "estimator": est,
                "cv_summary": cv_summary,
                "clinical_threshold": clin_thr,
                "test_prob": test_prob,
                "test_050": compute_all_metrics(y_test, test_prob, threshold=0.50),
                "test_clinical": compute_all_metrics(y_test, test_prob, threshold=clin_thr),
            }
    return reconstructed


def run_optuna_tuning(
    X_train_24: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int,
    cv_folds: int,
    random_state: int,
) -> tuple[dict[str, Any], float]:
    """Tune EBM hyperparameters via Stratified 5-Fold CV maximizing 0.6*ROC_AUC + 0.4*PR_AUC."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    splits = list(skf.split(X_train_24, y_train))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "interactions": trial.suggest_int("interactions", 0, 12),
            "max_bins": trial.suggest_categorical("max_bins", [32, 64, 128, 256]),
            "max_interaction_bins": trial.suggest_categorical("max_interaction_bins", [16, 32, 64]),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 30),
            "max_leaves": trial.suggest_int("max_leaves", 2, 5),
            "outer_bags": trial.suggest_categorical("outer_bags", [8, 16]),
            "smoothing_rounds": trial.suggest_int("smoothing_rounds", 100, 400),
        }

        rocs, prs = [], []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for tr_idx, val_idx in splits:
                clf = ExplainableBoostingClassifier(
                    **params,
                    random_state=random_state,
                    n_jobs=1,
                )
                clf.fit(X_train_24.iloc[tr_idx], y_train.iloc[tr_idx])
                probs = clf.predict_proba(X_train_24.iloc[val_idx])[:, 1]
                y_val = y_train.iloc[val_idx]
                rocs.append(float(roc_auc_score(y_val, probs)))
                prs.append(float(average_precision_score(y_val, probs)))

        score = 0.6 * float(np.mean(rocs)) + 0.4 * float(np.mean(prs))
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
        study_name="ebm_v3_xai_optuna",
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    print(f"Optuna completed {len(study.trials)} trials | Best CV composite (0.6*AUC + 0.4*AP): {study.best_value:.4f}")
    print(f"Best hyperparameters: {study.best_params}")
    return dict(study.best_params), float(study.best_value)


def log_v2_v3_to_mlflow(
    v2_res: dict[str, Any],
    v3_res: dict[str, Any],
    best_params: dict[str, Any],
    best_optuna_score: float,
    fe_path: Path,
    ebm_v3_path: Path,
    meta_path: Path,
    progression_csv: Path,
    subgroup_csv: Path,
    figure_paths: list[Path],
) -> None:
    """Log EBM_v2_XAI_Features and EBM_v3_XAI_Optuna_Tuned runs to MLflow."""
    runs = [
        (
            "EBM_v2_XAI_Features",
            v2_res,
            {
                "model_family": "ExplainableBoostingClassifier",
                "feature_set": "24_XAI_Engineered",
                "n_features": 24,
                "interactions": "3x",
                "outer_bags": 14,
            },
        ),
        (
            "EBM_v3_XAI_Optuna_Tuned",
            v3_res,
            {
                "model_family": "ExplainableBoostingClassifier",
                "feature_set": "24_XAI_Engineered",
                "n_features": 24,
                "optuna_trials": 35,
                "optuna_objective_06auc_04ap": round(best_optuna_score, 5),
                **best_params,
            },
        ),
    ]

    for run_name, res, params in runs:
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(params)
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
            mlflow.log_artifact(str(progression_csv), artifact_path="reports")
            if run_name == "EBM_v3_XAI_Optuna_Tuned":
                mlflow.log_artifact(str(fe_path), artifact_path="models")
                mlflow.log_artifact(str(ebm_v3_path), artifact_path="models")
                mlflow.log_artifact(str(meta_path), artifact_path="models")
                mlflow.log_artifact(str(subgroup_csv), artifact_path="reports")
                for fp in figure_paths:
                    mlflow.log_artifact(str(fp), artifact_path="figures")


def build_progression_dataframe(all_results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Assemble 6-model progression table across 5-fold CV and Held-Out Test metrics."""
    rows = []
    for name, res in all_results.items():
        row: dict[str, Any] = {"model": name, **res["cv_summary"]}
        for k, v in res["test_050"].items():
            row[f"test050_{k}"] = v
        for k, v in res["test_clinical"].items():
            row[f"testclin_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def print_progression_report(
    tracking_uri: str,
    all_results: dict[str, dict[str, Any]],
    subgroup_df: pd.DataFrame,
    best_params: dict[str, Any],
) -> None:
    """Print complete 6-model CV & Test progression and Hospital subgroup fairness audit."""
    print("\n" + "=" * 108)
    print(f"MLFLOW TRACKING URI: {tracking_uri}")
    print(f"OPTUNA BEST PARAMS : {best_params}")
    print("=" * 108)

    print("\n--- 1. 6-MODEL PROGRESSION: STRATIFIED 5-FOLD CV (train.csv, n = 1,387) ---")
    cv_hdr = (
        f"{'Model':<28} | {'ROC-AUC':<13} | {'PR-AUC':<13} | "
        f"{'F1':<13} | {'F2':<13} | {'BalAcc':<13} | {'Brier':<13}"
    )
    print(cv_hdr)
    print("-" * len(cv_hdr))
    for name, res in all_results.items():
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

    t_hdr = (
        f"{'Model':<28} | {'Thr':>5} | {'AUC':>5} | {'AP':>5} | {'Sens':>5} | "
        f"{'Spec':>5} | {'PPV':>5} | {'NPV':>5} | {'F1':>5} | {'F2':>5} | {'MCC':>6} | {'Brier':>5}"
    )
    print("\n--- 2. 6-MODEL PROGRESSION: HELD-OUT TEST @ 0.50 (test.csv, n = 347) ---")
    print(t_hdr)
    print("-" * len(t_hdr))
    for name, res in all_results.items():
        m = res["test_050"]
        print(
            f"{name:<28} | {m['threshold']:>5.2f} | {m['roc_auc']:>5.3f} | {m['pr_auc']:>5.3f} | "
            f"{m['sensitivity_recall']:>5.3f} | {m['specificity']:>5.3f} | {m['precision_ppv']:>5.3f} | "
            f"{m['npv']:>5.3f} | {m['f1_score']:>5.3f} | {m['f2_score']:>5.3f} | "
            f"{m['mcc']:>6.3f} | {m['brier_score']:>5.3f}"
        )

    print("\n--- 3. 6-MODEL PROGRESSION: HELD-OUT TEST @ CLINICAL F2 THRESHOLD (Spec >= 0.45) ---")
    print(t_hdr)
    print("-" * len(t_hdr))
    for name, res in all_results.items():
        m = res["test_clinical"]
        print(
            f"{name:<28} | {m['threshold']:>5.3f} | {m['roc_auc']:>5.3f} | {m['pr_auc']:>5.3f} | "
            f"{m['sensitivity_recall']:>5.3f} | {m['specificity']:>5.3f} | {m['precision_ppv']:>5.3f} | "
            f"{m['npv']:>5.3f} | {m['f1_score']:>5.3f} | {m['f2_score']:>5.3f} | "
            f"{m['mcc']:>6.3f} | {m['brier_score']:>5.3f}"
        )

    print("\n--- 4. EBM_v3_XAI_Optuna_Tuned SUBGROUP FAIRNESS BY HOSPITAL (Held-Out Test, Clinical F2) ---")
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
    X_train_raw = train_df.drop(columns=drop_cols)
    y_train = train_df[target_col].astype(int)
    X_test_raw = test_df.drop(columns=drop_cols)
    y_test = test_df[target_col].astype(int)

    # Fit ClinicalFeatureEngineer strictly on train without target leakage
    fe = ClinicalFeatureEngineer()
    X_train_24 = fe.fit_transform(X_train_raw, y_train)
    X_test_24 = fe.transform(X_test_raw)
    assert X_train_24.shape == (1387, 24) and X_test_24.shape == (347, 24)

    # Run A: EBM_v2_XAI_Features (default EBM on 24 features)
    print("Run A: Training & 5-fold cross-validating EBM_v2_XAI_Features (24 features)...")
    v2_res = evaluate_cv_and_test(
        name="EBM_v2_XAI_Features",
        estimator_factory=lambda: ExplainableBoostingClassifier(random_state=random_state, n_jobs=-1),
        X_train=X_train_24,
        y_train=y_train,
        X_test=X_test_24,
        y_test=y_test,
        cv_folds=cv_folds,
        random_state=random_state,
    )

    # Run B: EBM_v3_XAI_Optuna_Tuned (35 trials, 5-fold CV)
    print("Run B: Running Optuna hyperparameter search (35 trials x 5 folds)...")
    best_params, best_optuna_score = run_optuna_tuning(
        X_train_24=X_train_24,
        y_train=y_train,
        n_trials=35,
        cv_folds=cv_folds,
        random_state=random_state,
    )

    print("Evaluating best Optuna EBM_v3_XAI_Optuna_Tuned across 5-fold CV and Held-Out Test...")
    v3_res = evaluate_cv_and_test(
        name="EBM_v3_XAI_Optuna_Tuned",
        estimator_factory=lambda: ExplainableBoostingClassifier(
            **best_params,
            random_state=random_state,
            n_jobs=1,
        ),
        X_train=X_train_24,
        y_train=y_train,
        X_test=X_test_24,
        y_test=y_test,
        cv_folds=cv_folds,
        random_state=random_state,
    )

    # Save production artifacts
    models_dir = ROOT_DIR / "models"
    reports_dir = ROOT_DIR / "reports"
    fig_dir = reports_dir / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fe_path = models_dir / "feature_engineer.joblib"
    ebm_v3_path = models_dir / "ebm_final_production.joblib"
    meta_path = models_dir / "production_metadata.json"

    joblib.dump(fe, fe_path)
    joblib.dump(v3_res["estimator"], ebm_v3_path)

    metadata = build_production_metadata(X_train_24, v3_res["estimator"], best_params, v3_res)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Combine all 6 models into final progression table
    v1_results = reconstruct_v1_results(
        X_train_raw=X_train_raw,
        y_train=y_train,
        X_test_raw=X_test_raw,
        y_test=y_test,
        v1_csv_path=reports_dir / "v1_benchmark_comparison.csv",
        ebm_v1_path=models_dir / "ebm_v1_raw.joblib",
        random_state=random_state,
    )
    all_results = {
        **v1_results,
        "EBM_v2_XAI_Features": v2_res,
        "EBM_v3_XAI_Optuna_Tuned": v3_res,
    }

    progression_df = build_progression_dataframe(all_results)
    progression_csv = reports_dir / "final_model_progression.csv"
    progression_df.to_csv(progression_csv, index=False)

    # Hospital subgroup fairness audit for final production EBM v3
    v3_clin_thr = float(v3_res["clinical_threshold"])
    subgroup_df = compute_subgroup_fairness(
        df_audit=test_df[audit_cols],
        group_col="Hospital",
        y_true=y_test,
        y_prob=v3_res["test_prob"],
        threshold=v3_clin_thr,
    )
    subgroup_csv = reports_dir / "v3_hospital_subgroup_fairness.csv"
    subgroup_df.to_csv(subgroup_csv, index=False)

    # Generate updated evaluation & XAI figures (300 DPI)
    fig_cm = fig_dir / "eval_confusion_matrices.png"
    fig_roc_pr = fig_dir / "eval_roc_pr_curves.png"
    fig_cal = fig_dir / "eval_calibration_and_probs.png"
    fig_fair = fig_dir / "eval_subgroup_fairness.png"
    fig_xai_v3 = fig_dir / "xai_v3_global_and_interactions.png"

    plot_confusion_matrices(all_results, y_test, fig_cm)
    plot_roc_pr_curves(all_results, y_test, fig_roc_pr)
    plot_calibration_and_probs(all_results, y_test, "EBM_v3_XAI_Optuna_Tuned", fig_cal)
    plot_subgroup_fairness(subgroup_df, "Hospital", "EBM_v3_XAI_Optuna_Tuned", v3_clin_thr, fig_fair)
    plot_v3_global_and_interactions(v3_res["estimator"], fig_xai_v3)

    # Log EBM v2 and EBM v3 to MLflow
    log_v2_v3_to_mlflow(
        v2_res=v2_res,
        v3_res=v3_res,
        best_params=best_params,
        best_optuna_score=best_optuna_score,
        fe_path=fe_path,
        ebm_v3_path=ebm_v3_path,
        meta_path=meta_path,
        progression_csv=progression_csv,
        subgroup_csv=subgroup_csv,
        figure_paths=[fig_cm, fig_roc_pr, fig_cal, fig_fair, fig_xai_v3],
    )

    print_progression_report(tracking_uri, all_results, subgroup_df, best_params)


if __name__ == "__main__":
    main()
