"""Deep Day-1 audit for Leptospirosis clinical data.csv.

Inspects:
1. Key exposure columns [17-130] overall and conditioned on Possibleexposure.
2. Day-1 biochemistry/urine/vital labs [474-496] missingness, ranges/uniques,
   and Confirmed vs Not detected missingness rates.
3. WBC_first_day vs WBCCount1 vs WBCcount relationships, plus outlier/sentinel rows
   (L > 100, PCV > 70, Puscells == '99.0' / 'Fiel').
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_CANDIDATES = [
    ROOT / "data" / "raw" / "leptospirosis_raw.csv",
    ROOT / "data" / "Leptospirosis clinical data.csv",
]

EXPOSURE_COLS = [
    "Possibleexposure",
    "Paddyfieldexposure",
    "Floodexposure",
    "Marshlandexposure",
    "Wetsoilexposure",
    "Stagnantwaterexposure",
    "Naturalrunningwaterexposure",
    "Walkingbarefootoutdoor",
    "Rathome",
    "RatWorkplace",
    "RatNeighbourhood",
    "CattleHandle",
    "Doghandle",
    "Usualdrinkingwatersource",
    "Usualbathingwatersource",
    "Homeworkingpaddyfield",
    "WorkPlaceworkingpaddyfield",
]

LAB_COLS = [
    "CRP",
    "ESR",
    "Puscells",
    "Redcells",
    "Leucocytes",
    "Granularcast",
    "Albumin",
    "Na",
    "K",
    "AST",
    "ALT",
    "T.Bilirubin",
    "D.Bilirubin",
    "@GT",
    "S.creatinine",
    "B.urea",
    "Samylase",
    "Sphosphate",
    "ALP",
    "PulseRate",
    "WBC_first_day",
    "WBCCount1",
]


def resolve_data_path() -> Path:
    for path in RAW_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find dataset in {RAW_CANDIDATES}")


def section(title: str) -> None:
    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)


def main() -> None:
    data_path = resolve_data_path()
    df = pd.read_csv(data_path, low_memory=False)
    print(f"Loaded: {data_path} | Shape: {df.shape}")

    # -------------------------------------------------------------------------
    # 1. Exposure columns [17-130]
    # -------------------------------------------------------------------------
    section("1. EXPOSURE COLUMNS AUDIT (Conditioned on Possibleexposure)")
    print("Possibleexposure value counts (including NaN):")
    print(df["Possibleexposure"].value_counts(dropna=False).to_string())

    mask_yes = df["Possibleexposure"] == "Yes"
    mask_no = df["Possibleexposure"] == "No"
    mask_na = df["Possibleexposure"].isna()

    print(
        f"\n{'Column':<28} | {'All%':>6} | {'Yes%':>6} | {'No%':>6} | "
        f"{'NaN%':>6} | Unique values"
    )
    print("-" * 96)
    for col in EXPOSURE_COLS:
        s = df[col]
        all_m = s.isna().mean() * 100
        yes_m = s[mask_yes].isna().mean() * 100
        no_m = s[mask_no].isna().mean() * 100
        na_m = s[mask_na].isna().mean() * 100
        uniques = [repr(v) for v in s.dropna().unique().tolist()]
        uniq_str = ", ".join(uniques)
        if len(uniq_str) > 85:
            uniq_str = uniq_str[:82] + "..."
        print(
            f"{col:<28} | {all_m:5.1f}% | {yes_m:5.1f}% | {no_m:5.1f}% | "
            f"{na_m:5.1f}% | {uniq_str}"
        )

    # -------------------------------------------------------------------------
    # 2. Day-1 biochemistry / urine / vital labs [474-496]
    # -------------------------------------------------------------------------
    section("2. DAY-1 BIOCHEMISTRY / URINE LABS [474-496]")
    conf_mask = df["Final"] == "Confirmed"
    notdet_mask = df["Final"] == "Not detected"
    print(
        f"Final counts -> Confirmed: {conf_mask.sum()}, Not detected: {notdet_mask.sum()}"
    )
    print(
        f"\n{'Column':<15} | {'Dtype':<7} | {'Miss%':>6} | {'ConfMiss%':>9} | "
        f"{'NotDetMiss%':>11} | {'Uniq':>4} | Range / Unique values"
    )
    print("-" * 96)
    for col in LAB_COLS:
        s = df[col]
        miss = s.isna().mean() * 100
        c_miss = s[conf_mask].isna().mean() * 100
        nd_miss = s[notdet_mask].isna().mean() * 100
        uniq = s.nunique(dropna=True)
        if pd.api.types.is_numeric_dtype(s):
            info = (
                f"n={s.notna().sum()}, min={s.min():.2f}, "
                f"med={s.median():.2f}, max={s.max():.2f}"
            )
            if uniq <= 10:
                vals = sorted(s.dropna().unique().tolist())
                info += f" | vals={vals}"
        else:
            vc = s.dropna().value_counts().head(8).to_dict()
            info = f"n={s.notna().sum()}, top_counts={vc}"
        print(
            f"{col:<15} | {str(s.dtype):<7} | {miss:5.1f}% | {c_miss:8.1f}% | "
            f"{nd_miss:10.1f}% | {uniq:>4} | {info}"
        )

    # -------------------------------------------------------------------------
    # 3A. WBC_first_day vs WBCCount1 vs WBCcount
    # -------------------------------------------------------------------------
    section("3A. WBC_first_day vs WBCCount1 vs WBCcount")
    wbc_cols = ["WBCcount", "WBC_first_day", "WBCCount1", "WBCcount2", "WBCcount3"]
    print("Non-null counts:")
    for c in wbc_cols:
        print(f"  {c:<15}: {df[c].notna().sum():4d} ({df[c].isna().mean()*100:5.1f}% missing)")

    print("\nPairwise non-null overlap:")
    for a, b in [
        ("WBCcount", "WBC_first_day"),
        ("WBCcount", "WBCCount1"),
        ("WBC_first_day", "WBCCount1"),
        ("WBCCount1", "WBCcount2"),
    ]:
        both = df[a].notna() & df[b].notna()
        if (
            both.sum() > 1
            and df.loc[both, a].nunique() > 1
            and df.loc[both, b].nunique() > 1
        ):
            corr = df.loc[both, a].corr(df.loc[both, b])
        else:
            corr = float("nan")
        eq = (df.loc[both, a] == df.loc[both, b]).sum()
        print(
            f"  {a} & {b}: both_non_null={both.sum()}, exact_equal={eq}, corr={corr:.4f}"
        )

    print("\nWBC_first_day value_counts:")
    print(df["WBC_first_day"].value_counts(dropna=False).sort_index().to_string())

    print("\nWBC_first_day by Hospital (non-null count vs missing):")
    print(
        pd.crosstab(
            df["Hospital"],
            df["WBC_first_day"].notna(),
            rownames=["Hospital"],
            colnames=["WBC_first_day_present"],
        ).to_string()
    )

    print("\nWBCCount1 by Hospital (non-null count vs missing):")
    print(
        pd.crosstab(
            df["Hospital"],
            df["WBCCount1"].notna(),
            rownames=["Hospital"],
            colnames=["WBCCount1_present"],
        ).to_string()
    )

    print("\nSample rows where WBCCount1 is non-null (first 10):")
    sample_wbc1 = df.loc[
        df["WBCCount1"].notna(),
        ["Serial", "Year", "Hospital", "WBCcount", "WBC_first_day", "WBCCount1", "WBCcount2", "Final"],
    ].head(10)
    print(sample_wbc1.to_string(index=False))

    print("\nSample rows where WBCcount and WBC_first_day are both non-null (first 10):")
    sample_both = df.loc[
        df["WBCcount"].notna() & df["WBC_first_day"].notna(),
        ["Serial", "Year", "Hospital", "WBCcount", "WBC_first_day", "WBCCount1", "WBCcount2", "Final"],
    ].head(10)
    print(sample_both.to_string(index=False))

    # -------------------------------------------------------------------------
    # 3B. Outlier / Sentinel row inspections
    # -------------------------------------------------------------------------
    section("3B. OUTLIER & SENTINEL INSPECTIONS (L > 100, PCV > 70, Puscells == 99.0 / 'Fiel')")

    l_outliers = df[df["L"] > 100]
    print(f"\n--- Rows where L > 100 (count={len(l_outliers)}) ---")
    print(
        l_outliers[
            ["Serial", "Year", "Hospital", "WBCcount", "Ncount", "N", "Lcount", "L", "Final"]
        ].to_string(index=False)
    )

    pcv_outliers = df[df["PCV"] > 70]
    print(f"\n--- Rows where PCV > 70 (count={len(pcv_outliers)}) ---")
    print(
        pcv_outliers[
            ["Serial", "Year", "Hospital", "Sex", "PCV", "RBC", "Plateletcount", "PCV2", "Final"]
        ].to_string(index=False)
    )

    pus_99 = df[df["Puscells"] == "99.0"]
    print(f"\n--- Rows where Puscells == '99.0' (count={len(pus_99)}) ---")
    print("By Hospital:")
    print(pus_99["Hospital"].value_counts(dropna=False).to_string())
    print("By Year:")
    print(pus_99["Year"].value_counts(dropna=False).sort_index().to_string())
    print("By Final:")
    print(pus_99["Final"].value_counts(dropna=False).to_string())
    print("Sample 10 rows (Puscells == '99.0'):")
    print(
        pus_99[
            ["Serial", "Year", "Hospital", "Puscells", "Redcells", "Albumin", "Puscells2", "Final"]
        ]
        .head(10)
        .to_string(index=False)
    )

    pus_fiel = df[df["Puscells"] == "Fiel"]
    print(f"\n--- Rows where Puscells == 'Fiel' (count={len(pus_fiel)}) ---")
    print(
        pus_fiel[
            ["Serial", "Year", "Hospital", "Puscells", "Redcells", "Albumin", "Puscells2", "Final"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
