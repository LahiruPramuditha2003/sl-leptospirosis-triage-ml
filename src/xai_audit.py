"""Phase 3 XAI Diagnostic Audit on EBM_v1_Raw100 using train.csv ONLY.

Run as:
    python -m src.xai_audit
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_cache"))

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.preprocess import load_config

ROOT_DIR = Path(__file__).resolve().parent.parent
NA_TOKENS = ["", "NA", "N/A", "nan", "NaN", "null", "NULL"]


def _configure_style() -> None:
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


def load_train_only(train_path: Path, target_col: str, audit_cols: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Load train.csv strictly without touching test.csv."""
    df = pd.read_csv(
        train_path,
        low_memory=False,
        keep_default_na=False,
        na_values=NA_TOKENS,
    )
    X = df.drop(columns=audit_cols + [target_col])
    y = df[target_col].astype(int)
    return X, y


def get_oof_f2_threshold(benchmark_csv: Path, model_name: str = "EBM_v1_Raw100") -> float:
    """Retrieve OOF-derived clinical F2 threshold from Phase 2 benchmark CSV."""
    if benchmark_csv.exists():
        bm = pd.read_csv(benchmark_csv)
        row = bm[bm["model"] == model_name]
        if not row.empty and "testclin_threshold" in row.columns:
            return float(row["testclin_threshold"].iloc[0])
    return 0.2437


def build_term_importance_table(ebm, X_train: pd.DataFrame) -> pd.DataFrame:
    """Extract global importances and <Missing> bin log-odds scores for all EBM terms."""
    global_exp = ebm.explain_global()
    g_data = global_exp.data()
    names = list(g_data["names"])
    scores = [float(s) for s in g_data["scores"]]

    term_names = list(ebm.term_names_)
    term_features = list(ebm.term_features_)
    # Map term name -> index in ebm.term_scores_
    name_to_idx = {tn: i for i, tn in enumerate(term_names)}

    records = []
    for tname, imp in zip(names, scores):
        idx = name_to_idx[tname]
        feats = term_features[idx]
        is_interaction = len(feats) > 1
        if not is_interaction:
            feat_name = X_train.columns[feats[0]]
            missing_pct = float(X_train[feat_name].isna().mean() * 100.0)
            missing_score = float(ebm.term_scores_[idx][0])
        else:
            missing_pct = float("nan")
            missing_score = float("nan")

        records.append(
            {
                "term_name": tname,
                "term_type": "interaction" if is_interaction else "main",
                "importance": imp,
                "missing_pct": missing_pct,
                "missing_bin_score": missing_score,
                "abs_missing_bin_score": abs(missing_score) if not np.isnan(missing_score) else float("nan"),
            }
        )

    df_imp = (
        pd.DataFrame(records)
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    df_imp.insert(0, "rank", np.arange(1, len(df_imp) + 1))
    return df_imp


def plot_global_importance(df_imp: pd.DataFrame, out_path: Path, top_k: int = 20) -> None:
    """Plot Top 20 global EBM terms."""
    _configure_style()
    top = df_imp.head(top_k).iloc[::-1]
    colors = ["#E45756" if t == "main" else "#F58518" for t in top["term_type"]]

    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    y = np.arange(len(top))
    ax.barh(y, top["importance"], color=colors, edgecolor="black", linewidth=0.5, alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels(top["term_name"], fontsize=9)
    ax.set_xlabel("Mean Absolute Log-Odds Contribution (Global Importance)")
    ax.set_title("EBM_v1_Raw100: Top 20 Global Terms (Train Split Only)")
    ax.set_xlim(0, top["importance"].max() * 1.16)

    for yi, val in enumerate(top["importance"]):
        ax.text(val + top["importance"].max() * 0.015, yi, f"{val:.4f}", va="center", fontsize=8)

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#E45756", edgecolor="black", label="Main Effect (1D)"),
        Patch(facecolor="#F58518", edgecolor="black", label="Pairwise Interaction (2D)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_shape_curves(ebm, df_imp: pd.DataFrame, out_path: Path) -> None:
    """Plot 2x3 grid of 1D EBM risk shape functions for top 6 clinical 1D predictors."""
    _configure_style()
    global_exp = ebm.explain_global()
    name_to_idx = {tn: i for i, tn in enumerate(ebm.term_names_)}

    top_main = df_imp[df_imp["term_type"] == "main"].head(6)["term_name"].tolist()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    axes_flat = axes.ravel()

    for ax, tname in zip(axes_flat, top_main):
        idx = name_to_idx[tname]
        data = global_exp.data(idx)
        scores = np.asarray(data["scores"], dtype=float)
        lower = np.asarray(data.get("lower_bounds", scores), dtype=float)
        upper = np.asarray(data.get("upper_bounds", scores), dtype=float)
        miss_score = float(ebm.term_scores_[idx][0])
        imp = float(df_imp.loc[df_imp["term_name"] == tname, "importance"].iloc[0])

        if data["type"] == "univariate" and len(data["names"]) == len(scores) + 1:
            edges = np.asarray(data["names"], dtype=float)
            x_mid = 0.5 * (edges[:-1] + edges[1:])
            ax.step(edges[:-1], scores, where="post", color="#C0392B", linewidth=2.0, label="Log-odds contribution")
            ax.fill_between(edges[:-1], lower, upper, step="post", color="#E45756", alpha=0.22)
            ax.set_xlabel(f"{tname} (Observed Range)", fontsize=9)
            if x_mid.max() > 5000:
                ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 3))
        else:
            cats = [str(c) for c in data["names"]]
            x = np.arange(len(cats))
            bar_colors = ["#E45756" if s >= 0 else "#4C78A8" for s in scores]
            yerr_low = np.maximum(0.0, scores - lower)
            yerr_high = np.maximum(0.0, upper - scores)
            ax.bar(
                x,
                scores,
                yerr=[yerr_low, yerr_high],
                color=bar_colors,
                alpha=0.85,
                edgecolor="black",
                linewidth=0.5,
                capsize=3,
            )
            ax.set_xticks(x)
            ax.set_xticklabels(cats, rotation=30 if len(cats) > 4 else 0, ha="right" if len(cats) > 4 else "center", fontsize=8)

        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_ylabel("Log-Odds Score", fontsize=9)
        ax.set_title(
            f"{tname}\n(Imp={imp:.3f} | <Missing> bin={miss_score:+.3f})",
            fontsize=9.8,
        )

    fig.suptitle(
        "EBM_v1_Raw100: Top 6 1D Clinical Risk Shape Functions (Train Split Only)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def analyze_tp_vs_fn(
    ebm,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    threshold: float,
) -> tuple[pd.DataFrame, int, int]:
    """Compare mean local EBM term contributions for True Positives vs False Negatives."""
    pos_mask = (y_train == 1).values
    X_pos = X_train.iloc[pos_mask].reset_index(drop=True)
    y_pos = y_train.iloc[pos_mask].reset_index(drop=True)
    probs_pos = ebm.predict_proba(X_pos)[:, 1]

    tp_mask = probs_pos >= threshold
    fn_mask = probs_pos < threshold
    n_tp = int(tp_mask.sum())
    n_fn = int(fn_mask.sum())

    local_exp = ebm.explain_local(X_pos, y_pos)
    term_names = list(local_exp.data(0)["names"])
    score_matrix = np.vstack([np.asarray(local_exp.data(i)["scores"], dtype=float) for i in range(len(X_pos))])

    tp_mean = score_matrix[tp_mask].mean(axis=0)
    fn_mean = score_matrix[fn_mask].mean(axis=0)
    diff = tp_mean - fn_mean

    df_fn = pd.DataFrame(
        {
            "term_name": term_names,
            "tp_mean_contrib": tp_mean,
            "fn_mean_contrib": fn_mean,
            "tp_minus_fn": diff,
            "abs_gap": np.abs(diff),
        }
    ).sort_values("abs_gap", ascending=False).reset_index(drop=True)
    return df_fn, n_tp, n_fn


def plot_fn_error_analysis(df_fn: pd.DataFrame, n_tp: int, n_fn: int, threshold: float, out_path: Path) -> None:
    """Plot TP vs FN mean local feature contributions for Top 15 diverging terms."""
    _configure_style()
    top = df_fn.head(15).iloc[::-1]
    y = np.arange(len(top))
    h = 0.36

    fig, ax = plt.subplots(figsize=(11.0, 6.8))
    ax.barh(y + h / 2, top["tp_mean_contrib"], height=h, color="#E45756", alpha=0.88, edgecolor="black", linewidth=0.4, label=f"True Positives (n={n_tp})")
    ax.barh(y - h / 2, top["fn_mean_contrib"], height=h, color="#4C78A8", alpha=0.88, edgecolor="black", linewidth=0.4, label=f"False Negatives (n={n_fn})")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(top["term_name"], fontsize=9)
    ax.set_xlabel("Mean Local Log-Odds Contribution on Confirmed Cases")
    ax.set_title(
        f"Local XAI Error Analysis: True Positives vs. Missed Leptospirosis Cases (FN)\n"
        f"(Train Split Confirmed Cases at Clinical F2 Threshold = {threshold:.3f})"
    )
    ax.legend(loc="lower right", frameon=True, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    data_cfg = cfg["data"]
    target_col = data_cfg["target_col"]
    audit_cols = list(data_cfg["audit_only_cols"])

    X_train, y_train = load_train_only(ROOT_DIR / data_cfg["train_path"], target_col, audit_cols)
    ebm = joblib.load(ROOT_DIR / "models" / "ebm_v1_raw.joblib")
    threshold = get_oof_f2_threshold(ROOT_DIR / "reports" / "v1_benchmark_comparison.csv")

    reports_dir = ROOT_DIR / "reports"
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Global importance ranking & near-zero count
    df_imp = build_term_importance_table(ebm, X_train)
    imp_csv = reports_dir / "xai_v1_term_importances.csv"
    df_imp.to_csv(imp_csv, index=False)

    main_imp = df_imp[df_imp["term_type"] == "main"]
    near_zero_main = int((main_imp["importance"] < 0.01).sum())
    near_zero_all = int((df_imp["importance"] < 0.01).sum())

    # 2. Missingness bin audit
    missing_audit = (
        main_imp.dropna(subset=["abs_missing_bin_score"])
        .sort_values("abs_missing_bin_score", ascending=False)
        .reset_index(drop=True)
    )

    # 3. Local TP vs FN error analysis
    df_fn, n_tp, n_fn = analyze_tp_vs_fn(ebm, X_train, y_train, threshold)
    fn_csv = reports_dir / "xai_v1_fn_error_analysis.csv"
    df_fn.to_csv(fn_csv, index=False)

    # 4. Generate 3 300-DPI XAI diagnostic figures
    p_glob = fig_dir / "xai_v1_global_importance.png"
    p_shape = fig_dir / "xai_v1_shape_curves.png"
    p_fn = fig_dir / "xai_v1_fn_error_analysis.png"

    plot_global_importance(df_imp, p_glob, top_k=20)
    plot_shape_curves(ebm, df_imp, p_shape)
    plot_fn_error_analysis(df_fn, n_tp, n_fn, threshold, p_fn)

    # Console summary
    print("=" * 96)
    print("PHASE 3 XAI DIAGNOSTIC AUDIT ON EBM_v1_Raw100 (train.csv ONLY, n = 1,387)")
    print("=" * 96)
    print(f"Total EBM terms: {len(df_imp)} (100 main effects + {len(df_imp) - len(main_imp)} interactions)")
    print(f"Near-zero main-effect terms (importance < 0.01): {near_zero_main} / {len(main_imp)}")
    print(f"Near-zero all terms (importance < 0.01)        : {near_zero_all} / {len(df_imp)}")
    print(f"Saved full ranking CSV: {imp_csv}")

    print("\n--- TOP 20 GLOBAL EBM TERMS ---")
    print(
        df_imp.head(20)[["rank", "term_name", "term_type", "importance", "missing_pct", "missing_bin_score"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\n--- TOP 15 FEATURES BY |<Missing> BIN LOG-ODDS SCORE| (Confounding / Missingness Trap Audit) ---")
    print(
        missing_audit.head(15)[["term_name", "importance", "missing_pct", "missing_bin_score", "abs_missing_bin_score"]]
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print(f"\n--- LOCAL ERROR ANALYSIS: TRUE POSITIVES (n={n_tp}) vs FALSE NEGATIVES (n={n_fn}) @ thr={threshold:.4f} ---")
    print(
        df_fn.head(15)[["term_name", "tp_mean_contrib", "fn_mean_contrib", "tp_minus_fn"]]
        .to_string(index=False, float_format=lambda x: f"{x:+.4f}")
    )

    print("\n--- SAVED 300-DPI XAI FIGURES ---")
    for p in (p_glob, p_shape, p_fn):
        print(f"  {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
