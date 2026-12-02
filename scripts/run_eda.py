"""Generate publication-quality EDA figures and print top univariate signals (train.csv only).

Run as:
    python scripts/run_eda.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.preprocess import (
    CONTEXT_DEMOGRAPHICS_COLS,
    EXPOSURE_COLS,
    LAB_COLS,
    VITAL_COLS,
    load_config,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
NA_TOKENS = ["", "NA", "N/A", "nan", "NaN", "null", "NULL"]

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

PALETTE = {0: "#4C78A8", 1: "#E45756"}


def read_clean_csv(path: Path) -> pd.DataFrame:
    """Read processed CSV preserving 'None' category in TertiaryEducation."""
    return pd.read_csv(
        path,
        low_memory=False,
        keep_default_na=False,
        na_values=NA_TOKENS,
    )


def configure_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
        }
    )


def plot_class_and_seasonality(df: pd.DataFrame, target_col: str, out_path: Path) -> None:
    """Plot overall class balance and monthly positivity rate across Sri Lanka's calendar."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.0, 2.2]})

    # Left: Class distribution
    counts = df[target_col].value_counts().reindex([0, 1])
    labels = ["Not detected (0)", "Confirmed (1)"]
    bars = axes[0].bar(labels, counts.values, color=[PALETTE[0], PALETTE[1]], width=0.55, edgecolor="black", linewidth=0.6)
    axes[0].set_title("Cohort Class Balance (n = 1,734)")
    axes[0].set_ylabel("Number of Patients")
    axes[0].set_ylim(0, counts.max() * 1.18)
    for bar, cnt in zip(bars, counts.values):
        pct = cnt / len(df) * 100.0
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 20,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    # Right: Monthly sample volume + positivity rate
    monthly = (
        df.groupby("Month")[target_col]
        .agg(total="count", pos="sum")
        .reindex(MONTH_ORDER)
    )
    monthly["pos_rate"] = monthly["pos"] / monthly["total"] * 100.0
    x = np.arange(len(MONTH_ORDER))

    ax_vol = axes[1]
    ax_vol.bar(x, monthly["total"], color="#D3DCE6", edgecolor="#7B8A99", linewidth=0.5, label="Total admissions")
    ax_vol.bar(x, monthly["pos"], color=PALETTE[1], alpha=0.85, label="Confirmed cases")
    ax_vol.set_xticks(x)
    ax_vol.set_xticklabels(MONTH_ABBR)
    ax_vol.set_ylabel("Patient Count")
    ax_vol.set_ylim(0, monthly["total"].max() * 1.38)

    # Highlight Sri Lankan monsoon peaks (SW Monsoon: May-Sep, NE Monsoon / Maha: Oct-Jan)
    ax_vol.axvspan(4 - 0.45, 8 + 0.45, color="#AED6F1", alpha=0.18, label="SW Monsoon (Yala: May-Sep)")
    ax_vol.axvspan(9 - 0.45, 11 + 0.45, color="#FAD7A0", alpha=0.22, label="NE Monsoon Peak (Maha: Oct-Dec)")

    ax_rate = ax_vol.twinx()
    ax_rate.spines["top"].set_visible(False)
    ax_rate.plot(x, monthly["pos_rate"], color="#900C3F", marker="o", linewidth=2.2, label="Positivity rate (%)")
    ax_rate.set_ylabel("Positivity Rate (%)", color="#900C3F")
    ax_rate.tick_params(axis="y", colors="#900C3F")
    ax_rate.set_ylim(0, 84)

    for xi, rate in zip(x, monthly["pos_rate"]):
        ax_rate.text(xi, rate + 2.2, f"{rate:.0f}%", ha="center", va="bottom", fontsize=8, color="#900C3F", fontweight="bold")

    ax_vol.set_title("Monthly Admissions & Leptospirosis Positivity Across Monsoon Calendar")
    h1, l1 = ax_vol.get_legend_handles_labels()
    h2, l2 = ax_rate.get_legend_handles_labels()
    ax_vol.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, frameon=True, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_hospital_prevalence(df: pd.DataFrame, target_col: str, out_path: Path) -> None:
    """Plot positivity rate and sample volume per hospital (fairness/shift justification)."""
    hosp = (
        df.groupby("Hospital")[target_col]
        .agg(total="count", pos="sum")
        .assign(pos_rate=lambda d: d["pos"] / d["total"] * 100.0)
        .sort_values("pos_rate", ascending=True)
    )
    overall_rate = df[target_col].mean() * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True, gridspec_kw={"width_ratios": [1.3, 1.0]})
    y = np.arange(len(hosp))

    # Left: Positivity rate with 95% Wilson-like binomial SE bars
    se = np.sqrt((hosp["pos_rate"] / 100.0) * (1 - hosp["pos_rate"] / 100.0) / hosp["total"]) * 100.0
    axes[0].barh(y, hosp["pos_rate"], xerr=1.96 * se, color="#E45756", alpha=0.85, edgecolor="black", linewidth=0.5, capsize=3)
    axes[0].axvline(overall_rate, color="#2C3E50", linestyle="--", linewidth=1.4, label=f"Cohort mean ({overall_rate:.1f}%)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(hosp.index, fontsize=9.5)
    axes[0].set_xlabel("Confirmed Positivity Rate (%) +/- 95% CI")
    axes[0].set_title("Positivity Rate Shift Across Hospitals")
    axes[0].set_xlim(0, 72)
    axes[0].legend(loc="lower right", fontsize=8.5)
    for yi, (rate, ci, pos, tot) in enumerate(zip(hosp["pos_rate"], 1.96 * se, hosp["total"] * 0 + hosp["pos"], hosp["total"])):
        text_x = min(rate + ci + 1.5, 56.0)
        axes[0].text(text_x, yi, f"{rate:.1f}% ({pos}/{tot})", va="center", fontsize=8.5, fontweight="bold")

    # Right: Total patient volume
    axes[1].barh(y, hosp["total"], color="#4C78A8", alpha=0.85, edgecolor="black", linewidth=0.5)
    axes[1].set_xlabel("Total Patients Screened")
    axes[1].set_title("Sample Volume per Hospital (n = 1,734)")
    axes[1].set_xlim(0, hosp["total"].max() * 1.18)
    for yi, tot in enumerate(hosp["total"]):
        axes[1].text(tot + 15, yi, f"{tot:,}", va="center", fontsize=8.5)

    fig.suptitle("Hospital Prevalence & Volume Heterogeneity (Held Out for Subgroup Fairness Auditing)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_missingness_profile(df: pd.DataFrame, out_path: Path) -> None:
    """Plot missingness across all cleaned Day-1 feature groups."""
    onset_cols = [c for c in df.columns if c.endswith("onset")]
    ad_cols = [c for c in df.columns if (c.endswith("ad") or c.endswith("add") or c == "Vomitingadmission") and c not in VITAL_COLS]

    groups = [
        ("Context & Demographics (11)", CONTEXT_DEMOGRAPHICS_COLS),
        ("Onset Symptoms (24)", onset_cols),
        ("Admission Symptoms (29)", ad_cols),
        ("Day-1 Vitals (3)", VITAL_COLS),
        ("Day-1 Routine Labs (18)", LAB_COLS),
        ("Exposure History (15)", EXPOSURE_COLS),
    ]

    records = []
    for grp_label, cols in groups:
        for col in cols:
            records.append(
                {
                    "group": grp_label,
                    "column": col,
                    "miss_pct": df[col].isna().mean() * 100.0,
                }
            )
    miss_df = pd.DataFrame(records)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.0), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Left: Boxplot + stripplot by feature group
    order = [g[0] for g in groups]
    sns.boxplot(data=miss_df, y="group", x="miss_pct", order=order, ax=axes[0], color="#D6EAF8", width=0.55)
    sns.stripplot(data=miss_df, y="group", x="miss_pct", order=order, ax=axes[0], color="#1F618D", size=4.5, alpha=0.8)
    axes[0].axvline(45, color="#D35400", linestyle="--", linewidth=1.1, label="45% threshold")
    axes[0].axvline(60, color="#C0392B", linestyle=":", linewidth=1.1, label="60% threshold")
    axes[0].set_xlim(-3, 100)
    axes[0].set_xlabel("Missingness (%)")
    axes[0].set_ylabel("")
    axes[0].set_title("Missingness Distribution by Day-1 Feature Group")
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Right: Individual labs, vitals, and key demographics > 10% missing
    focus_cols = [c for c in (VITAL_COLS + LAB_COLS + ["Income", "Education", "TertiaryEducation", "Possibleexposure", "Paddyfieldexposure"]) if c in df.columns]
    focus_df = (
        miss_df[miss_df["column"].isin(focus_cols)]
        .drop_duplicates(subset=["column"])
        .sort_values("miss_pct", ascending=True)
    )
    colors = ["#E45756" if m > 60 else "#F58518" if m >= 45 else "#4C78A8" for m in focus_df["miss_pct"]]
    axes[1].barh(focus_df["column"], focus_df["miss_pct"], color=colors, edgecolor="black", linewidth=0.4)
    axes[1].axvline(45, color="#D35400", linestyle="--", linewidth=1.0)
    axes[1].axvline(60, color="#C0392B", linestyle=":", linewidth=1.0)
    axes[1].set_xlim(0, 96)
    axes[1].set_xlabel("Missingness (%)")
    axes[1].set_title("Vitals, Labs & Key Baseline Missingness (n = 1,734)")
    axes[1].tick_params(axis="y", labelsize=8.5)
    for idx, val in enumerate(focus_df["miss_pct"]):
        axes[1].text(val + 1.0, idx, f"{val:.1f}%", va="center", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def compute_univariate_signals(train_df: pd.DataFrame, target_col: str, audit_cols: list[str]) -> pd.DataFrame:
    """Compute univariate association tests strictly on train.csv."""
    excluded = set(audit_cols) | {target_col}
    candidate_cols = [c for c in train_df.columns if c not in excluded]
    y = train_df[target_col]

    results = []
    for col in candidate_cols:
        s = train_df[col]
        valid = s.notna()
        n_valid = int(valid.sum())
        if n_valid < 20:
            continue

        s_v = s[valid]
        y_v = y[valid]
        pos = s_v[y_v == 1]
        neg = s_v[y_v == 0]
        if len(pos) < 5 or len(neg) < 5:
            continue

        if pd.api.types.is_numeric_dtype(s_v):
            stat, pval = stats.mannwhitneyu(pos, neg, alternative="two-sided")
            # Rank-biserial correlation / concordance
            auc_u = stat / (len(pos) * len(neg))
            results.append(
                {
                    "feature": col,
                    "type": "numeric",
                    "n_valid": n_valid,
                    "confirmed_summary": f"med={pos.median():.2f} (IQR {pos.quantile(0.25):.1f}-{pos.quantile(0.75):.1f})",
                    "not_det_summary": f"med={neg.median():.2f} (IQR {neg.quantile(0.25):.1f}-{neg.quantile(0.75):.1f})",
                    "effect": f"AUC_uni={auc_u:.3f}",
                    "odds_ratio": np.nan,
                    "or_ci_low": np.nan,
                    "or_ci_high": np.nan,
                    "p_value": float(pval),
                }
            )
        else:
            uniques = set(s_v.unique())
            if uniques <= {"Yes", "No"}:
                a = int(((s_v == "Yes") & (y_v == 1)).sum())
                b = int(((s_v == "No") & (y_v == 1)).sum())
                c = int(((s_v == "Yes") & (y_v == 0)).sum())
                d = int(((s_v == "No") & (y_v == 0)).sum())
                # Haldane-Anscombe correction for zero cells
                a_c, b_c, c_c, d_c = a + 0.5, b + 0.5, c + 0.5, d + 0.5
                or_val = (a_c * d_c) / (b_c * c_c)
                se_log_or = np.sqrt(1 / a_c + 1 / b_c + 1 / c_c + 1 / d_c)
                ci_low = np.exp(np.log(or_val) - 1.96 * se_log_or)
                ci_high = np.exp(np.log(or_val) + 1.96 * se_log_or)
                _, pval = stats.fisher_exact([[a, b], [c, d]])
                pos_pct = a / (a + b) * 100.0
                neg_pct = c / (c + d) * 100.0
                results.append(
                    {
                        "feature": col,
                        "type": "binary",
                        "n_valid": n_valid,
                        "confirmed_summary": f"{pos_pct:.1f}% Yes ({a}/{a+b})",
                        "not_det_summary": f"{neg_pct:.1f}% Yes ({c}/{c+d})",
                        "effect": f"OR={or_val:.2f}",
                        "odds_ratio": float(or_val),
                        "or_ci_low": float(ci_low),
                        "or_ci_high": float(ci_high),
                        "p_value": float(pval),
                    }
                )
            else:
                ct = pd.crosstab(s_v, y_v)
                if ct.shape[0] >= 2 and ct.shape[1] == 2:
                    chi2, pval, _, _ = stats.chi2_contingency(ct)
                    top_cat = ct[1].div(ct.sum(axis=1)).idxmax()
                    top_rate = ct.loc[top_cat, 1] / ct.loc[top_cat].sum() * 100.0
                    results.append(
                        {
                            "feature": col,
                            "type": "categorical",
                            "n_valid": n_valid,
                            "confirmed_summary": f"max_cat={top_cat} ({top_rate:.1f}% pos)",
                            "not_det_summary": f"{ct.shape[0]} levels",
                            "effect": f"chi2={chi2:.1f}",
                            "odds_ratio": np.nan,
                            "or_ci_low": np.nan,
                            "or_ci_high": np.nan,
                            "p_value": float(pval),
                        }
                    )

    res_df = pd.DataFrame(results).sort_values("p_value", ascending=True).reset_index(drop=True)
    return res_df


def plot_key_clinical_signals(
    train_df: pd.DataFrame, target_col: str, uni_df: pd.DataFrame, out_path: Path
) -> None:
    """Plot key Day-1 lab distributions and top binary symptom/exposure odds ratios (train.csv only)."""
    fig = plt.figure(figsize=(16.5, 9.2))
    outer = fig.add_gridspec(1, 2, width_ratios=[2.1, 1.35], wspace=0.48)
    left_gs = outer[0].subgridspec(2, 3, wspace=0.38, hspace=0.35)

    lab_specs = [
        ("WBCcount", "WBC Count (/uL)", True),
        ("Plateletcount", "Platelets (/uL)", True),
        ("N", "Neutrophils (%)", False),
        ("L", "Lymphocytes (%)", False),
        ("S.creatinine", "S. Creatinine (umol/L)", True),
        ("AST", "AST (U/L)", True),
    ]

    plot_df = train_df.copy()
    plot_df["Status"] = plot_df[target_col].map({0: "Not detected", 1: "Confirmed"})

    for idx, (col, label, use_log) in enumerate(lab_specs):
        r, c = divmod(idx, 3)
        ax = fig.add_subplot(left_gs[r, c])
        sub = plot_df[[col, "Status"]].dropna()
        sns.boxplot(
            data=sub,
            x="Status",
            y=col,
            hue="Status",
            order=["Not detected", "Confirmed"],
            palette={"Not detected": PALETTE[0], "Confirmed": PALETTE[1]},
            legend=False,
            width=0.55,
            fliersize=2.5,
            ax=ax,
        )
        if use_log:
            ax.set_yscale("log")
        ax.set_xlabel("")
        ax.set_ylabel(label, fontsize=9)
        ax.set_title(f"{col} (n={len(sub)})", fontsize=10)
        ax.tick_params(axis="x", labelsize=8.5)

    # Right panel: Top 12 binary symptom/exposure Odds Ratios
    ax_or = fig.add_subplot(outer[1])
    bin_df = uni_df[uni_df["type"] == "binary"].head(12).iloc[::-1]
    y_pos = np.arange(len(bin_df))
    ors = bin_df["odds_ratio"].values
    err_low = ors - bin_df["or_ci_low"].values
    err_high = bin_df["or_ci_high"].values - ors
    colors = ["#E45756" if o >= 1.0 else "#4C78A8" for o in ors]

    ax_or.errorbar(
        ors,
        y_pos,
        xerr=[err_low, err_high],
        fmt="o",
        color="#2C3E50",
        ecolor="#7F8C8D",
        elinewidth=1.4,
        capsize=3,
        markersize=5,
    )
    ax_or.scatter(ors, y_pos, color=colors, zorder=4, s=45)
    ax_or.axvline(1.0, color="black", linestyle="--", linewidth=1.1)
    ax_or.set_xscale("log")
    ax_or.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0])
    ax_or.set_xticklabels(["0.25", "0.5", "1.0", "2.0", "4.0"])
    ax_or.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_or.set_xlim(0.22, 6.2)
    ax_or.set_yticks(y_pos)
    ax_or.set_yticklabels(bin_df["feature"], fontsize=9)
    ax_or.set_xlabel("Univariate Odds Ratio (log scale, 95% CI)")
    ax_or.set_title("Top Binary Symptoms & Exposures\n(Train Split Odds Ratios)", fontsize=10.5)
    for yi, (or_v, p_v) in enumerate(zip(ors, bin_df["p_value"])):
        ax_or.text(or_v * 1.06, yi + 0.18, f"OR={or_v:.2f} (p={p_v:.1e})", fontsize=7.5, color="#2C3E50")

    fig.suptitle(
        "Day-1 Clinical Signals: Labs & Binary Symptoms/Exposures (Train Split Only, n = 1,387)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_style()
    cfg = load_config()
    data_cfg = cfg["data"]
    target_col = data_cfg["target_col"]
    audit_cols = list(data_cfg["audit_only_cols"])

    full_df = read_clean_csv(ROOT_DIR / data_cfg["processed_path"])
    train_df = read_clean_csv(ROOT_DIR / data_cfg["train_path"])
    fig_dir = ROOT_DIR / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    p1 = fig_dir / "eda_class_and_seasonality.png"
    p2 = fig_dir / "eda_hospital_prevalence.png"
    p3 = fig_dir / "eda_missingness_profile.png"
    p4 = fig_dir / "eda_key_clinical_signals.png"

    plot_class_and_seasonality(full_df, target_col, p1)
    plot_hospital_prevalence(full_df, target_col, p2)
    plot_missingness_profile(full_df, p3)

    uni_df = compute_univariate_signals(train_df, target_col, audit_cols)
    plot_key_clinical_signals(train_df, target_col, uni_df, p4)

    print("=" * 100)
    print("EDA COMPLETE - GENERATED FIGURES (300 DPI)")
    print("=" * 100)
    for p in (p1, p2, p3, p4):
        print(f"  Saved: {p} ({p.stat().st_size:,} bytes)")

    print("\n" + "=" * 100)
    print("TOP 15 UNIVARIATE SIGNALS ON TRAIN.CSV ONLY (n = 1,387; NO TEST DATA USED)")
    print("=" * 100)
    top15 = uni_df.head(15)
    print(
        f"{'Rank':>4} | {'Feature':<24} | {'Type':<11} | {'n':>4} | "
        f"{'Confirmed':<28} | {'Not detected':<28} | {'Effect':<14} | {'p-value'}"
    )
    print("-" * 100)
    for rank, (_, row) in enumerate(top15.iterrows(), start=1):
        print(
            f"{rank:>4} | {row['feature']:<24} | {row['type']:<11} | {row['n_valid']:>4} | "
            f"{row['confirmed_summary']:<28} | {row['not_det_summary']:<28} | "
            f"{row['effect']:<14} | {row['p_value']:.2e}"
        )


if __name__ == "__main__":
    main()
