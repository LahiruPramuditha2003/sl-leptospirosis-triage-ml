"""Comprehensive clinical classification metrics, threshold selection, and evaluation plots."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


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


def compute_all_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float = 0.50,
) -> dict[str, float | int]:
    """Compute full suite of discrimination, calibration, and clinical triage metrics."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-15, 1.0 - 1e-15)
    y_pred = (y_p >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    precision_ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    roc_auc = float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) == 2 else float("nan")
    pr_auc = float(average_precision_score(y_t, y_p)) if len(np.unique(y_t)) == 2 else float("nan")

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "accuracy": float(accuracy_score(y_t, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_t, y_pred)),
        "sensitivity_recall": sensitivity,
        "specificity": specificity,
        "precision_ppv": precision_ppv,
        "npv": npv,
        "f1_score": float(f1_score(y_t, y_pred, zero_division=0)),
        "f2_score": float(fbeta_score(y_t, y_pred, beta=2, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_t, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_t, y_pred)),
        "brier_score": float(brier_score_loss(y_t, y_p)),
        "log_loss": float(log_loss(y_t, y_p, labels=[0, 1])),
        "fpr": fpr,
        "fnr": fnr,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "threshold": float(threshold),
    }


def find_optimal_clinical_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    min_specificity: float = 0.45,
) -> tuple[float, dict[str, float | int]]:
    """Find probability threshold maximizing F2-score subject to specificity >= min_specificity."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)

    grid = np.linspace(0.05, 0.95, 181)
    quantiles = np.unique(np.clip(y_p, 0.05, 0.95))
    candidates = np.unique(np.round(np.concatenate([grid, quantiles]), 4))

    best_thr = 0.50
    best_metrics: dict[str, float | int] | None = None
    best_f2 = -1.0

    for thr in candidates:
        m = compute_all_metrics(y_t, y_p, threshold=float(thr))
        if m["specificity"] >= min_specificity:
            if (m["f2_score"] > best_f2) or (
                np.isclose(m["f2_score"], best_f2)
                and best_metrics is not None
                and m["sensitivity_recall"] > best_metrics["sensitivity_recall"]
            ):
                best_f2 = float(m["f2_score"])
                best_thr = float(thr)
                best_metrics = m

    if best_metrics is None:
        # Fallback if no threshold meets min_specificity
        for thr in candidates:
            m = compute_all_metrics(y_t, y_p, threshold=float(thr))
            if m["f2_score"] > best_f2:
                best_f2 = float(m["f2_score"])
                best_thr = float(thr)
                best_metrics = m

    assert best_metrics is not None
    return best_thr, best_metrics


def plot_confusion_matrices(
    model_results: dict[str, dict[str, Any]],
    y_true: np.ndarray | pd.Series,
    out_path: Path,
) -> None:
    """Plot side-by-side normalized + raw count confusion matrices at 0.50 and F2 thresholds."""
    _configure_plot_style()
    y_t = np.asarray(y_true, dtype=int)
    model_names = list(model_results.keys())
    n_models = len(model_names)

    fig, axes = plt.subplots(
        n_models,
        2,
        figsize=(9.5, 3.3 * n_models),
        squeeze=False,
    )

    class_labels = ["Not detected (0)", "Confirmed (1)"]

    for r, name in enumerate(model_names):
        res = model_results[name]
        y_prob = np.asarray(res["test_prob"], dtype=float)
        thresholds = [
            (0.50, "Default Threshold (0.50)"),
            (float(res["clinical_threshold"]), f"Clinical F2 Threshold ({res['clinical_threshold']:.3f})"),
        ]
        for c, (thr, thr_label) in enumerate(thresholds):
            ax = axes[r, c]
            y_pred = (y_prob >= thr).astype(int)
            cm = confusion_matrix(y_t, y_pred, labels=[0, 1])
            row_sums = cm.sum(axis=1, keepdims=True)
            cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

            annot = np.empty_like(cm, dtype=object)
            for i in range(2):
                for j in range(2):
                    annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

            sns.heatmap(
                cm_norm,
                annot=annot,
                fmt="",
                cmap="Blues",
                vmin=0.0,
                vmax=1.0,
                cbar=False,
                xticklabels=class_labels,
                yticklabels=class_labels if c == 0 else False,
                linewidths=0.8,
                linecolor="white",
                annot_kws={"size": 9.5, "weight": "bold"},
                ax=ax,
            )
            ax.set_title(f"{name}\n{thr_label}", fontsize=10)
            if r == n_models - 1:
                ax.set_xlabel("Predicted Label", fontsize=9)
            if c == 0:
                ax.set_ylabel("True Label", fontsize=9)

    fig.suptitle(
        "Held-Out Test Confusion Matrices (Raw Counts & Row-Normalized Rates)",
        fontsize=12.5,
        fontweight="bold",
        y=1.005,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(
    model_results: dict[str, dict[str, Any]],
    y_true: np.ndarray | pd.Series,
    out_path: Path,
) -> None:
    """Plot 2-panel ROC and Precision-Recall curves across all benchmark models."""
    _configure_plot_style()
    y_t = np.asarray(y_true, dtype=int)
    prevalence = float(np.mean(y_t))
    colors = ["#7B8A99", "#72B7B2", "#F58518", "#4C78A8", "#B279A2", "#E45756"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    for idx, (name, res) in enumerate(model_results.items()):
        y_p = np.asarray(res["test_prob"], dtype=float)
        color = colors[idx % len(colors)]
        lw = 2.6 if "v3" in name else (2.1 if "EBM" in name else 1.5)

        fpr, tpr, _ = roc_curve(y_t, y_p)
        auc_val = roc_auc_score(y_t, y_p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", color=color, linewidth=lw)

        prec, rec, _ = precision_recall_curve(y_t, y_p)
        ap_val = average_precision_score(y_t, y_p)
        axes[1].plot(rec, prec, label=f"{name} (AP = {ap_val:.3f})", color=color, linewidth=lw)

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.1, label="Random (AUC = 0.500)")
    axes[0].set_title("ROC Curves (Held-Out Test Set)")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)

    axes[1].axhline(prevalence, color="black", linestyle="--", linewidth=1.1, label=f"Prevalence baseline ({prevalence:.3f})")
    axes[1].set_title("Precision-Recall Curves (Held-Out Test Set)")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision (PPV)")
    axes[1].set_xlim(-0.02, 1.02)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_and_probs(
    model_results: dict[str, dict[str, Any]],
    y_true: np.ndarray | pd.Series,
    primary_model_name: str,
    out_path: Path,
) -> None:
    """Plot 2-panel reliability calibration curves and primary model probability histogram."""
    _configure_plot_style()
    y_t = np.asarray(y_true, dtype=int)
    colors = ["#7B8A99", "#72B7B2", "#F58518", "#4C78A8", "#B279A2", "#E45756"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Reliability diagram
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.1, label="Perfect calibration")
    for idx, (name, res) in enumerate(model_results.items()):
        y_p = np.asarray(res["test_prob"], dtype=float)
        brier = brier_score_loss(y_t, y_p)
        prob_true, prob_pred = calibration_curve(y_t, y_p, n_bins=8, strategy="quantile")
        lw = 2.3 if name == primary_model_name else 1.6
        axes[0].plot(
            prob_pred,
            prob_true,
            marker="o",
            markersize=5,
            linewidth=lw,
            color=colors[idx % len(colors)],
            label=f"{name} (Brier = {brier:.3f})",
        )
    axes[0].set_title("Reliability / Calibration Curves (8 Quantile Bins)")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Positivity Fraction")
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(loc="upper left", fontsize=8.2, frameon=True)

    # Right: Predicted probability distribution for primary model
    prim_res = model_results[primary_model_name]
    prim_probs = np.asarray(prim_res["test_prob"], dtype=float)
    clin_thr = float(prim_res["clinical_threshold"])

    neg_probs = prim_probs[y_t == 0]
    pos_probs = prim_probs[y_t == 1]
    bins = np.linspace(0, 1, 21)

    axes[1].hist(neg_probs, bins=bins, density=True, alpha=0.55, color="#4C78A8", edgecolor="white", label="Not detected (0)")
    axes[1].hist(pos_probs, bins=bins, density=True, alpha=0.55, color="#E45756", edgecolor="white", label="Confirmed (1)")
    axes[1].axvline(0.50, color="#2C3E50", linestyle="--", linewidth=1.4, label="Default threshold (0.50)")
    axes[1].axvline(clin_thr, color="#900C3F", linestyle="-.", linewidth=1.6, label=f"Clinical F2 threshold ({clin_thr:.3f})")
    axes[1].set_title(f"{primary_model_name}: Predicted Risk Distribution")
    axes[1].set_xlabel("Predicted Probability of Leptospirosis")
    axes[1].set_ylabel("Density")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].legend(loc="upper right", fontsize=8.2, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def compute_subgroup_fairness(
    df_audit: pd.DataFrame,
    group_col: str,
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float,
) -> pd.DataFrame:
    """Compute per-subgroup sample counts, prevalence, sensitivity, specificity, and ROC-AUC."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    groups = df_audit[group_col].fillna("<MISSING>").astype(str)

    rows = []
    for grp in sorted(groups.unique()):
        mask = (groups == grp).values
        n = int(mask.sum())
        y_sub = y_t[mask]
        p_sub = y_p[mask]
        n_pos = int((y_sub == 1).sum())
        n_neg = int((y_sub == 0).sum())

        pred_sub = (p_sub >= threshold).astype(int)
        sens = float(((pred_sub == 1) & (y_sub == 1)).sum() / n_pos) if n_pos > 0 else float("nan")
        spec = float(((pred_sub == 0) & (y_sub == 0)).sum() / n_neg) if n_neg > 0 else float("nan")
        auc_val = float(roc_auc_score(y_sub, p_sub)) if (n_pos > 0 and n_neg > 0) else float("nan")
        brier = float(brier_score_loss(y_sub, p_sub)) if n > 0 else float("nan")

        rows.append(
            {
                group_col: grp,
                "n": n,
                "pos": n_pos,
                "neg": n_neg,
                "prevalence": float(n_pos / n) if n > 0 else float("nan"),
                "sensitivity": sens,
                "specificity": spec,
                "roc_auc": auc_val,
                "brier_score": brier,
            }
        )
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def plot_subgroup_fairness(
    subgroup_df: pd.DataFrame,
    group_col: str,
    model_name: str,
    threshold: float,
    out_path: Path,
) -> None:
    """Plot hospital-by-hospital Sensitivity, Specificity, and ROC-AUC breakdown."""
    _configure_plot_style()
    plot_df = subgroup_df.sort_values("n", ascending=True).copy()
    labels = [
        f"{row[group_col]}\n(n={row['n']}, pos={row['pos']})"
        for _, row in plot_df.iterrows()
    ]
    y = np.arange(len(plot_df))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), sharey=True)
    specs = [
        ("sensitivity", "Sensitivity (Recall)", "#E45756"),
        ("specificity", "Specificity", "#4C78A8"),
        ("roc_auc", "ROC-AUC", "#54A24B"),
    ]

    for ax, (col, title, color) in zip(axes, specs):
        vals = plot_df[col].values
        valid_mask = ~np.isnan(vals)
        ax.barh(y[valid_mask], vals[valid_mask], color=color, alpha=0.85, edgecolor="black", linewidth=0.5)
        ax.set_xlim(0.0, 1.15)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Score")
        for yi, v in zip(y, vals):
            if np.isnan(v):
                ax.text(0.03, yi, "N/A (<2 classes)", va="center", fontsize=8, color="#666666", style="italic")
            else:
                ax.text(v + 0.02, yi, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.8)

    fig.suptitle(
        f"{model_name} Subgroup Fairness Audit by {group_col} "
        f"(Held-Out Test Set @ Clinical Threshold {threshold:.3f})",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
