"""Generate 100% Black-and-White Academic Report (.docx) for CM3720 Moodle Submission.

Run as:
    python scripts/build_report_docx.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageEnhance

ROOT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT_DIR / "reports" / "figures"
FIG_BW_DIR = ROOT_DIR / "reports" / "figures_bw"
REPORTS_DIR = ROOT_DIR / "reports"
SUBMISSION_DIR = REPORTS_DIR / "submission"

GITHUB_URL = "https://github.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml"
HF_URL = "https://huggingface.co/datasets/LahiruPramuditha2003/sl-leptospirosis-triage-app"
APP_URL = "https://sl-leptospirosis-triage-mlgit-gkogkj94kd8a6nty9dz2zh.streamlit.app/"
MLFLOW_URL = "https://dagshub.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml.mlflow"

BLACK = RGBColor(0, 0, 0)
FONT_NAME = "Times New Roman"

FIGURES_TO_CONVERT = [
    "eda_class_and_seasonality.png",
    "eda_missingness_profile.png",
    "xai_v1_fn_error_analysis.png",
    "xai_v3_global_and_interactions.png",
    "eval_confusion_matrices.png",
    "eval_roc_pr_curves.png",
    "eval_calibration_and_probs.png",
    "eval_subgroup_fairness.png",
]


def convert_figures_to_bw() -> dict[str, Path]:
    """Convert original PNG figures to crisp, high-contrast pure grayscale PNGs in reports/figures_bw/."""
    FIG_BW_DIR.mkdir(parents=True, exist_ok=True)
    bw_paths: dict[str, Path] = {}
    for fname in FIGURES_TO_CONVERT:
        src = FIG_DIR / fname
        dst = FIG_BW_DIR / fname
        with Image.open(src) as im:
            # Composite transparent pixels onto pure white before grayscale conversion
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im.convert("RGBA"), mask=im.convert("RGBA").split()[3])
                gray = bg.convert("L")
            else:
                gray = im.convert("L")
            enhanced = ImageEnhance.Contrast(gray).enhance(1.18)
            enhanced.save(dst, format="PNG", dpi=(300, 300))
        bw_paths[fname] = dst
    return bw_paths


def _set_run_font(run, size: float = 11.0, bold: bool = False, italic: bool = False, underline: bool = False) -> None:
    run.font.name = FONT_NAME
    run.font.size = Pt(size)
    run.font.color.rgb = BLACK
    run.bold = bold
    run.italic = italic
    run.underline = underline
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), FONT_NAME)
    rFonts.set(qn("w:hAnsi"), FONT_NAME)
    rFonts.set(qn("w:cs"), FONT_NAME)


def add_hyperlink(paragraph, url: str, text: str | None = None, size: float = 10.5) -> None:
    """Insert a genuine clickable OOXML hyperlink styled strictly in black underlined text."""
    part = paragraph.part
    r_id = part.relate_to(url, RT.HYPERLINK, is_external=True)

    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), FONT_NAME)
    rFonts.set(qn("w:hAnsi"), FONT_NAME)
    rFonts.set(qn("w:cs"), FONT_NAME)
    rPr.append(rFonts)

    color = OxmlElement("w:color")
    color.set(qn("w:val"), "000000")
    rPr.append(color)

    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(size * 2)))
    szCs = OxmlElement("w:szCs")
    szCs.set(qn("w:val"), str(int(size * 2)))
    rPr.append(sz)
    rPr.append(szCs)

    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)

    new_run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text or url
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def add_field(paragraph, field_name: str, size: float = 9.0) -> None:
    """Append a Word field (PAGE or NUMPAGES) formatted in Times New Roman black."""
    run = paragraph.add_run()
    _set_run_font(run, size=size)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {field_name} "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)


def add_p_bottom_rule(paragraph) -> None:
    """Add a clean 0.5pt pure black bottom border under a paragraph."""
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        '  <w:bottom w:val="single" w:sz="4" w:space="4" w:color="000000"/>'
        "</w:pBdr>"
    )
    pPr.append(pBdr)


def add_body(doc: Document, segments: list[tuple[str, bool, bool]], space_after: float = 5.0) -> None:
    """Add justified 11pt body paragraph from (text, bold, italic) segments."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    for txt, is_b, is_i in segments:
        r = p.add_run(txt)
        _set_run_font(r, size=11.0, bold=is_b, italic=is_i)


def add_bullet(doc: Document, lead_bold: str, rest: str) -> None:
    """Add crisp hanging-indent bullet paragraph in 11pt Times New Roman."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.left_indent = Inches(0.28)
    p.paragraph_format.first_line_indent = Inches(-0.16)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3.5)

    r_bul = p.add_run("•  ")
    _set_run_font(r_bul, size=11.0, bold=False)
    if lead_bold:
        r_lead = p.add_run(lead_bold)
        _set_run_font(r_lead, size=11.0, bold=True)
    r_rest = p.add_run(rest)
    _set_run_font(r_rest, size=11.0, bold=False)


def add_h1(doc: Document, text: str) -> None:
    """Add numbered black bold Section H1 with thin black underline and keep_with_next."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    _set_run_font(r, size=13.0, bold=True)
    add_p_bottom_rule(p)


def add_h2(doc: Document, text: str) -> None:
    """Add black bold Subsection H2 with keep_with_next."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    _set_run_font(r, size=11.5, bold=True)


def add_bw_figure(doc: Document, img_path: Path, caption: str, max_w_in: float = 6.1, max_h_in: float = 4.2) -> None:
    """Add centered grayscale figure proportionally sized with keep_with_next caption."""
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = h_px / float(w_px)
    width_in = max_w_in
    height_in = width_in * aspect
    if height_in > max_h_in:
        height_in = max_h_in
        width_in = height_in / aspect

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in), height=Inches(height_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(7)
    r_cap = p_cap.add_run(caption)
    _set_run_font(r_cap, size=9.5, italic=True)


def style_plain_bw_table(
    table,
    col_widths_in: list[float],
    font_size: float = 9.0,
    center_cols: set[int] | None = None,
) -> None:
    """Apply strict 100% black-and-white academic table styling (no shading, 0.5pt borders, cantSplit, tblHeader)."""
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    center_cols = center_cols or set()

    tblPr = table._tbl.tblPr
    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        "</w:tblBorders>"
    )
    tblPr.append(tblBorders)

    for r_idx, row in enumerate(table.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))

        for c_idx, cell in enumerate(row.cells):
            cell.width = Inches(col_widths_in[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

            tcPr = cell._tc.get_or_add_tcPr()
            # Explicit pure white cell background
            shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="FFFFFF"/>')
            tcPr.append(shd)
            # Clean cell padding
            tcMar = parse_xml(
                f'<w:tcMar {nsdecls("w")}>'
                '  <w:top w:w="55" w:type="dxa"/>'
                '  <w:bottom w:w="55" w:type="dxa"/>'
                '  <w:left w:w="85" w:type="dxa"/>'
                '  <w:right w:w="85" w:type="dxa"/>'
                "</w:tcMar>"
            )
            tcPr.append(tcMar)

            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.08
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx in center_cols else WD_ALIGN_PARAGRAPH.LEFT
                for run in p.runs:
                    _set_run_font(run, size=font_size, bold=(r_idx == 0))


def build_report(out_path: Path) -> dict[str, int]:
    """Generate the 100% black-and-white CM3720 Word report and return element counts."""
    bw_figs = convert_figures_to_bw()
    prog_df = pd.read_csv(REPORTS_DIR / "final_model_progression.csv")
    fair_df = pd.read_csv(REPORTS_DIR / "v3_hospital_subgroup_fairness.csv")

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)
    sec.different_first_page_header_footer = True

    # Running Header (Pages 2+) & Footer (All Pages)
    hdr_p = sec.header.paragraphs[0]
    hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_hdr = hdr_p.add_run("CM3720 – Machine Learning | Day-1 Leptospirosis Clinical Triage (Lahiru Pramuditha)")
    _set_run_font(r_hdr, size=9.0, italic=True)

    for ftr in (sec.first_page_footer, sec.footer):
        ftr_p = ftr.paragraphs[0]
        ftr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r1 = ftr_p.add_run("Page ")
        _set_run_font(r1, size=9.0)
        add_field(ftr_p, "PAGE", size=9.0)
        r2 = ftr_p.add_run(" of ")
        _set_run_font(r2, size=9.0)
        add_field(ftr_p, "NUMPAGES", size=9.0)

    # -------------------------------------------------------------------------
    # TITLE BLOCK (Pure Black on Pure White, Thin Black Bottom Rule)
    # -------------------------------------------------------------------------
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(6)
    r_t = p_title.add_run(
        "Day-1 Clinical Triage of Leptospirosis in Sri Lankan Hospitals\n"
        "Using Explainable Boosting Machines and MLOps"
    )
    _set_run_font(r_t, size=15.0, bold=True)

    p_meta = doc.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.paragraph_format.space_before = Pt(0)
    p_meta.paragraph_format.space_after = Pt(10)
    r_m = p_meta.add_run(
        "Module: CM3720 – Machine Learning (Continuous Assessment)\n"
        "Author: Lahiru Pramuditha  |  BSc (Hons) in Artificial Intelligence, University of Moratuwa\n"
        "Submission Date: December 2026"
    )
    _set_run_font(r_m, size=10.5)
    add_p_bottom_rule(p_meta)

    # Project Links Table (Plain B&W)
    add_h2(doc, "Table 1: Published Project Repositories & Live Application Links")
    links = [
        ("Public GitHub Repository", GITHUB_URL),
        ("Published Cleaned Dataset (Hugging Face)", HF_URL),
        ("Live Deployed Application (Streamlit Cloud)", APP_URL),
        ("MLOps Experiment Tracking (DagsHub / MLflow)", MLFLOW_URL),
    ]
    t_links = doc.add_table(rows=1 + len(links), cols=2)
    t_links.cell(0, 0).text = "Resource"
    t_links.cell(0, 1).text = "Published URL"
    for i, (label, url) in enumerate(links, start=1):
        t_links.cell(i, 0).text = label
        p_u = t_links.cell(i, 1).paragraphs[0]
        add_hyperlink(p_u, url, url, size=9.0)
    style_plain_bw_table(t_links, [2.3, 3.97], font_size=9.0)

    # -------------------------------------------------------------------------
    # SECTION 1
    # -------------------------------------------------------------------------
    add_h1(doc, "1. Problem Statement & Relevance to Sri Lanka")
    add_body(
        doc,
        [
            ('Leptospirosis ("Rat Fever") is a major endemic zoonotic bacterial infection in Sri Lanka, driven by wet-zone and dry-zone paddy cultivation, seasonal Southwest (Yala) and Northeast (Maha) monsoons, and rural floodwater exposure. Early clinical presentation closely mimics dengue, viral fever, and other acute undifferentiated febrile illnesses. However, gold-standard confirmatory tests—Microscopic Agglutination Test (MAT), whole-blood qPCR, and bacterial culture—are unavailable at peripheral Sri Lankan hospitals or require several days to return, delaying life-saving antibiotic therapy (doxycycline or penicillin) and targeted renal/hepatic monitoring.', False, False),
        ],
    )
    add_body(
        doc,
        [
            ("This project frames a ", False, False),
            ("Day-1 Early Clinical Triage", True, False),
            (" binary classification task: predicting confirmed leptospirosis (", False, False),
            ("Confirmed", False, True),
            (" vs. ", False, False),
            ("Not detected", False, True),
            (") at initial hospital admission using strictly Day-1 patient demographics, Sri Lankan monsoon/exposure context, presenting clinical signs, and routine blood/vital parameters. Adhering strictly to non-deep-learning tabular methods (zero neural networks or LLMs), we deploy a glass-box Explainable Boosting Machine (EBM) inside a reproducible end-to-end MLOps pipeline with per-patient risk explanations.", False, False),
        ],
    )

    # -------------------------------------------------------------------------
    # SECTION 2
    # -------------------------------------------------------------------------
    add_h1(doc, "2. Local Dataset Description & Public Data Card")
    add_body(
        doc,
        [
            ("The dataset originates from the peer-reviewed multi-center Sri Lankan hospital clinical surveillance cohort collected between 2016 and 2019 by researchers from ", False, False),
            ("Rajarata University of Sri Lanka", True, False),
            (", the ", False, False),
            ("University of Peradeniya", True, False),
            (", and ", False, False),
            ("Yale University", True, False),
            (" (Elsevier ", False, False),
            ("Data in Brief", False, True),
            (", 2022, DOI: 10.1016/j.dib.2022.108378; Mendeley Data: zmxmp42g9p).", False, False),
        ],
    )
    add_bullet(
        doc,
        "Raw Cohort Dimensions: ",
        "1,734 unique acute febrile patients across 8 Sri Lankan hospitals (Teaching Hospitals Anuradhapura, Peradeniya, Rathnapura; Base Hospitals Awissawella and Karawanella; PGH; DGH Kegalle; SJGH) spanning 806 raw columns with 71.23% overall sparsity driven by Days 2–10 inpatient longitudinal tracking and conditional MAT serovar panels.",
    )
    add_bullet(
        doc,
        "Target Distribution (leptospirosis_confirmed): ",
        "591 Confirmed (34.08%) vs. 1,143 Not detected (65.92%), with 0% missing labels and 0 duplicate patient records.",
    )
    add_bullet(
        doc,
        "Published Cleaned Dataset & Data Card: ",
        f"The leakage-free Day-1 dataset (1,734 rows × 103 columns: 100 Day-1 clinical predictors, 2 held-out fairness audit columns [Hospital, Ethnicity], and 1 binary target) is published publicly on Hugging Face Datasets (LahiruPramuditha2003/sl-leptospirosis-triage-app) accompanied by a full DATASET_CARD.md documenting schema, preprocessing changelog, and ethical limitations.",
    )
    add_bw_figure(
        doc,
        bw_figs["eda_class_and_seasonality.png"],
        "Figure 1: Overall cohort class balance (591 Confirmed vs. 1,143 Not detected) and Sri Lankan monthly monsoon seasonality showing positivity surges in February (58.8%), November (52.9%), and October (49.2%) compared with dry-season July (16.2%).",
        max_w_in=6.15,
        max_h_in=2.45,
    )

    # -------------------------------------------------------------------------
    # SECTION 3
    # -------------------------------------------------------------------------
    add_h1(doc, "3. Data Preprocessing, Leakage Firewall & Clinical Sanitization")
    add_body(
        doc,
        [
            ("To guarantee clinical validity on Day 1 of admission and prevent target leakage, ", False, False),
            ("src/preprocess.py", True, False),
            (" enforces programmatic assertions prior to generating a deterministic 80/20 Stratified Train/Test Split (", False, False),
            ("train.csv", False, True),
            (": 1,387 rows [34.10% confirmed]; ", False, False),
            ("test.csv", False, True),
            (": 347 rows [34.01% confirmed]; random_state=42):", False, False),
        ],
    )
    add_bullet(
        doc,
        "Strict Day-1 Leakage Firewall (806 → 103 Columns): ",
        "Programmatically removed all 83 confirmatory diagnostic columns (WPqPCRDiagnosis through FU_Patoc and Isolate), all 504 Days 2–10 longitudinal follow-up columns, non-generalizable administrative/outcome fields (Serial, Indexno, Year, ICU), and hospital-confounded lab-day indices (WBC_first_day, WBCCount1).",
    )
    add_bullet(
        doc,
        "Subgroup Fairness Holdout: ",
        "Retained Hospital and Ethnicity strictly outside the model feature matrix so predictions rely solely on patient biology, symptoms, and exposures rather than memorizing referral-hospital prevalence, while enabling post-hoc fairness auditing.",
    )
    add_bullet(
        doc,
        "Puscells SPSS Sentinel Sanitization: ",
        "Auditing raw strings exposed '99.0' coded across 235 rows (100% of records at PGH, Karawanella, Kegalle, and SJGH). Converted '99.0' → NaN, 'Fiel' (11 rows, paired with proteinuria) → 'Field_full', 'occ' (1 row) → 'Occasional', and numeric counts into clinical bands (None (0), Low (1-3), Elevated (>3)).",
    )
    add_bullet(
        doc,
        "Education & Physiological Bounds Validation: ",
        "Converted TertiaryEducation sentinel '99.0' (1 row) → NaN while preserving 'None' (1,217 rows) as a valid category; nullified 5 physiologically impossible lab entry errors (Lymphocytes L > 100%: 3 rows up to 145.3%; PCV > 70%: 2 rows at 90.0%–90.6%).",
    )
    add_bw_figure(
        doc,
        bw_figs["eda_missingness_profile.png"],
        "Figure 2: Missingness profile across cleaned Day-1 feature groups, demonstrating structured site-level missingness in routine biochemistry (63%–78%) and detailed exposure sub-items (68%–77%).",
        max_w_in=6.15,
        max_h_in=2.75,
    )

    # -------------------------------------------------------------------------
    # SECTION 4
    # -------------------------------------------------------------------------
    add_h1(doc, "4. Model Selection, XAI Diagnostic Audit & Feature Engineering")
    add_body(
        doc,
        [
            ("Adhering strictly to interpretable tabular machine learning methods beyond standard lecture algorithms (no deep learning or LLMs), the study benchmarks two baselines, one pure-ML rule challenger, and three progressive iterations of our primary glass-box model:", False, False),
        ],
    )
    add_bullet(
        doc,
        "Baselines: ",
        "L2-regularized LogisticRegression and depth-constrained DecisionTreeClassifier (max_depth=5, min_samples_leaf=10) using median/mode imputation and one-hot encoding.",
    )
    add_bullet(
        doc,
        "Pure-ML Challenger (FIGSClassifier): ",
        "Fast Interpretable Greedy-Tree Sums (imodels, max_rules=15, max_trees=5), a clinical rule-sum learner designed for transparent medical triage.",
    )
    add_bullet(
        doc,
        "Primary Model — Explainable Boosting Machine (EBM): ",
        "ExplainableBoostingClassifier (interpret, Microsoft Research), a cyclic gradient-boosted Generalized Additive Model with pairwise interactions (GA²M): g(E[y]) = β0 + Σj fj(xj) + Σ(i,j) fij(xi, xj). EBM natively models missing clinical labs (NaN) in dedicated bins without imputation distortion, yields exact global shape curves and per-patient log-odds attributions, and provides outer-bag epistemic uncertainty (±1 SD via predict_with_uncertainty).",
    )

    add_h2(doc, "4.1 XAI Diagnostic Audit on EBM_v1_Raw100 (Train Split Only)")
    add_body(
        doc,
        [
            ("Auditing ", False, False),
            ("EBM_v1_Raw100", True, False),
            (" (trained on all 100 Day-1 features) strictly on ", False, False),
            ("train.csv", False, True),
            (" uncovered three structural failure modes:", False, False),
        ],
    )
    add_bullet(
        doc,
        "High-Dimensional Sparsity & Near-Zero Terms: ",
        "26 of 100 main terms and 290 of 400 total terms contributed < 0.01 mean absolute log-odds, adding variance without clinical signal.",
    )
    add_bullet(
        doc,
        "Missingness-Bin Confounding: ",
        "Sparse predictors accumulated large <Missing> bin log-odds shifts (Sex: -0.180, Age: -0.135, Prophylactics: +0.121, WorkPlaceworkingpaddyfield: -0.054, ESR: +0.045), causing EBM v1 to memorize hospital intake patterns and lose recall at smaller peripheral centers.",
    )
    add_bullet(
        doc,
        "False-Negative Error Analysis: ",
        "Comparing local feature attributions across True Positives (n = 440) vs. False Negatives (n = 33) at the OOF threshold showed missed confirmed cases were driven by dry-season admission penalties (Month: -0.315 FN vs. +0.150 TP) and fragmented onset-vs.-admission symptom coding.",
    )
    add_bw_figure(
        doc,
        bw_figs["xai_v1_fn_error_analysis.png"],
        "Figure 3: Local XAI error analysis comparing mean feature contributions between True Positives (n = 440) and False Negatives (n = 33) on train.csv at the OOF clinical threshold (0.244).",
        max_w_in=5.8,
        max_h_in=3.1,
    )

    add_h2(doc, "4.2 XAI-Guided 24-Feature Engineering & Optuna Tuning")
    add_body(
        doc,
        [
            ("Guided by the XAI audit, ", False, False),
            ("src/features.py", True, False),
            (" (", False, False),
            ("ClinicalFeatureEngineer", False, True),
            (") compressed the 100 sparse Day-1 columns into ", False, False),
            ("24 high-signal, clinician-enterable features", True, False),
            (": 13 retained core predictors (Month, Age, Sex, OPD, Possibleexposure, Neckstiffnessad, Hepatictendernessad, WBCcount, Plateletcount, N, L, S.creatinine, AST) plus 11 domain-engineered features—Neutrophil-to-Lymphocyte Ratio (NLR), Platelet_WBC_Ratio, Shock_Index, AST_ALT_Ratio, OR-consolidated Day-1 hallmark signs (Conjunctival_Suffusion, Myalgia_Tenderness, Jaundice_Any, Renal_Oliguria), Hallmark_Symptom_Count, normalized Exposure_Risk_Score, and Sri Lankan Monsoon_Season.", False, False),
        ],
    )
    add_body(
        doc,
        [
            ("On this 24-feature schema (", False, False),
            ("EBM_v2_XAI_Features", True, False),
            ("), Optuna executed 35 trials of 5-fold Stratified CV maximizing composite discrimination (0.6 × ROC-AUC + 0.4 × PR-AUC), reaching a best CV composite score of 0.6176 with optimal hyperparameters (", False, False),
            ("EBM_v3_XAI_Optuna_Tuned", True, False),
            ("): interactions=5, max_bins=256, max_interaction_bins=16, learning_rate=0.00521, min_samples_leaf=30, max_leaves=4, outer_bags=16, and smoothing_rounds=307. An out-of-fold ", False, False),
            ("Clinical F2 Threshold (0.289)", True, False),
            (" maximizing F2 subject to Specificity ≥ 0.45 was calibrated strictly on training OOF probabilities.", False, False),
        ],
    )
    add_bw_figure(
        doc,
        bw_figs["xai_v3_global_and_interactions.png"],
        "Figure 4: Global main-effect importances across all 24 engineered features and the 5 seasonal pairwise interactions selected by Optuna in EBM_v3_XAI_Optuna_Tuned.",
        max_w_in=6.15,
        max_h_in=2.9,
    )

    # -------------------------------------------------------------------------
    # SECTION 5
    # -------------------------------------------------------------------------
    add_h1(doc, "5. Comprehensive Evaluation Results & Subgroup Fairness")

    # Table 2: 5-Fold Stratified CV
    add_h2(doc, "Table 2: Stratified 5-Fold Cross-Validation Benchmark (train.csv, n = 1,387)")
    t_cv = doc.add_table(rows=1 + len(prog_df), cols=5)
    cv_headers = ["Model", "ROC-AUC", "PR-AUC", "Balanced Acc", "Brier Score"]
    for c_i, h in enumerate(cv_headers):
        t_cv.cell(0, c_i).text = h
    for r_i, (_, row) in enumerate(prog_df.iterrows(), start=1):
        t_cv.cell(r_i, 0).text = str(row["model"])
        t_cv.cell(r_i, 1).text = f"{row['cv_roc_auc_mean']:.3f} ± {row['cv_roc_auc_std']:.3f}"
        t_cv.cell(r_i, 2).text = f"{row['cv_pr_auc_mean']:.3f} ± {row['cv_pr_auc_std']:.3f}"
        t_cv.cell(r_i, 3).text = f"{row['cv_balanced_accuracy_mean']:.3f} ± {row['cv_balanced_accuracy_std']:.3f}"
        t_cv.cell(r_i, 4).text = f"{row['cv_brier_score_mean']:.3f} ± {row['cv_brier_score_std']:.3f}"
    style_plain_bw_table(t_cv, [2.27, 1.0, 1.0, 1.0, 1.0], font_size=8.8, center_cols={1, 2, 3, 4})

    # Table 3: Held-Out Test Progression
    add_h2(doc, "Table 3: Held-Out Test Set Progression (test.csv, n = 347; Prevalence = 34.0%)")
    t_test = doc.add_table(rows=1 + len(prog_df), cols=7)
    test_headers = [
        "Model",
        "ROC-AUC",
        "PR-AUC",
        "Brier",
        "Default (0.50)\nSpec / PPV / MCC",
        "F2 Thr",
        "Clinical F2 Point\nSens / Spec / NPV / F1 / F2 / MCC",
    ]
    for c_i, h in enumerate(test_headers):
        t_test.cell(0, c_i).text = h
    for r_i, (_, row) in enumerate(prog_df.iterrows(), start=1):
        t_test.cell(r_i, 0).text = str(row["model"])
        t_test.cell(r_i, 1).text = f"{row['test050_roc_auc']:.3f}"
        t_test.cell(r_i, 2).text = f"{row['test050_pr_auc']:.3f}"
        t_test.cell(r_i, 3).text = f"{row['test050_brier_score']:.3f}"
        t_test.cell(r_i, 4).text = f"{row['test050_specificity']:.3f} / {row['test050_precision_ppv']:.3f} / {row['test050_mcc']:.3f}"
        t_test.cell(r_i, 5).text = f"{row['testclin_threshold']:.3f}"
        t_test.cell(r_i, 6).text = (
            f"{row['testclin_sensitivity_recall']:.3f} / {row['testclin_specificity']:.3f} / "
            f"{row['testclin_npv']:.3f} / {row['testclin_f1_score']:.3f} / "
            f"{row['testclin_f2_score']:.3f} / {row['testclin_mcc']:.3f}"
        )
    style_plain_bw_table(t_test, [1.45, 0.56, 0.54, 0.46, 1.07, 0.46, 1.73], font_size=7.8, center_cols={1, 2, 3, 4, 5, 6})

    # Table 4: Hospital Subgroup Fairness
    add_h2(doc, "Table 4: Hospital-by-Hospital Subgroup Fairness (EBM_v3_XAI_Optuna_Tuned @ 0.289)")
    t_fair = doc.add_table(rows=1 + len(fair_df), cols=7)
    fair_headers = ["Hospital (Held Out From Model)", "n", "Pos", "Prev", "Sens", "Spec", "ROC-AUC"]
    for c_i, h in enumerate(fair_headers):
        t_fair.cell(0, c_i).text = h
    for r_i, (_, row) in enumerate(fair_df.iterrows(), start=1):
        t_fair.cell(r_i, 0).text = str(row["Hospital"])
        t_fair.cell(r_i, 1).text = str(int(row["n"]))
        t_fair.cell(r_i, 2).text = str(int(row["pos"]))
        t_fair.cell(r_i, 3).text = f"{row['prevalence']:.3f}"
        t_fair.cell(r_i, 4).text = "N/A" if pd.isna(row["sensitivity"]) else f"{row['sensitivity']:.3f}"
        t_fair.cell(r_i, 5).text = f"{row['specificity']:.3f}"
        t_fair.cell(r_i, 6).text = "N/A" if pd.isna(row["roc_auc"]) else f"{row['roc_auc']:.3f}"
    style_plain_bw_table(t_fair, [2.47, 0.45, 0.45, 0.65, 0.72, 0.72, 0.81], font_size=8.6, center_cols={1, 2, 3, 4, 5, 6})

    add_body(
        doc,
        [
            ("Key Quantitative Gains: ", True, False),
            ("XAI-guided pruning and feature engineering alone raised held-out ROC-AUC by +0.047 (0.658 → 0.705), and Optuna tuning added +0.019 to reach ", False, False),
            ("0.724 ROC-AUC", True, False),
            (" (+0.081 over Logistic Regression), ", False, False),
            ("0.587 PR-AUC", True, False),
            (" (+0.100 over Logistic Regression), and the lowest Brier score (", False, False),
            ("0.194", True, False),
            ("). At the 0.289 clinical F2 operating point, EBM v3 achieves 0.797 sensitivity, 0.480 specificity, 0.821 NPV, 0.568 F1, 0.686 F2, and 0.269 MCC. Across held-out hospital audits, Teaching Hospital Peradeniya ROC-AUC surged from 0.652 (v1) to ", False, False),
            ("0.830", True, False),
            (" (v3), Teaching Hospital Anuradhapura rose from 0.655 to 0.680, and PGH specificity doubled from 0.217 to 0.435.", False, False),
        ],
    )

    add_bw_figure(
        doc,
        bw_figs["eval_roc_pr_curves.png"],
        "Figure 5: Held-out test ROC curves (left) and Precision-Recall curves with 0.340 prevalence baseline (right) across all 6 models.",
        max_w_in=6.15,
        max_h_in=2.55,
    )
    add_bw_figure(
        doc,
        bw_figs["eval_calibration_and_probs.png"],
        "Figure 6: Calibration reliability curves (8 quantile bins, left) and EBM_v3_XAI_Optuna_Tuned predicted probability distribution (right).",
        max_w_in=6.15,
        max_h_in=2.55,
    )
    add_bw_figure(
        doc,
        bw_figs["eval_confusion_matrices.png"],
        "Figure 7: Side-by-side held-out confusion matrices (raw counts and row-normalized rates) at default 0.50 and OOF clinical F2 thresholds.",
        max_w_in=4.35,
        max_h_in=5.2,
    )
    add_bw_figure(
        doc,
        bw_figs["eval_subgroup_fairness.png"],
        "Figure 8: Hospital-by-hospital subgroup fairness audit on the held-out test set at clinical threshold 0.289 (Hospital excluded from features).",
        max_w_in=6.15,
        max_h_in=2.45,
    )

    # -------------------------------------------------------------------------
    # SECTION 6
    # -------------------------------------------------------------------------
    add_h1(doc, "6. Application Architecture & End-to-End MLOps Deployment")
    add_bullet(
        doc,
        "Redesigned Editorial Streamlit Interface (app.py): ",
        "Built with a calm, distraction-free editorial clinical layout (.streamlit/config.toml), featuring an empty-by-default intake form (value=None / index=None), plain-English clinical labels with normal reference ranges, explicit Assess Leptospirosis Risk submit workflow, native pending-lab support (blank fields pass NaN cleanly to EBM), Operating Threshold toggle (28.9% Clinical Screening vs. 50.0% Standard Confirmation), three Sri Lankan demo presets, ±1 SD uncertainty cards, plain-English top drivers with Plotly local contribution bars, and interactive global 1D/2D shape explorers.",
    )
    add_bullet(
        doc,
        "Reproducible DVC Pipeline (dvc.yaml): ",
        "4-stage automated DAG (preprocess → train_v1 → xai_audit → train_v2) parameterized via config/params.yaml.",
    )
    add_bullet(
        doc,
        "Experiment Tracking & CI/CD: ",
        "All 6 model runs, hyperparameters, CV/test metrics, and diagnostic plots are tracked in MLflow on DagsHub. GitHub Actions (.github/workflows/ci.yml) runs python -m pytest -v (5/5 passing tests validating 24-feature transformations, all-NaN & zero-division safety, EBM inference, zero-leakage assertions, and headless Streamlit AppTest) on every push to main, triggering continuous deployment to Streamlit Community Cloud.",
    )

    # -------------------------------------------------------------------------
    # SECTION 7
    # -------------------------------------------------------------------------
    add_h1(doc, "7. Limitations, Ethical Disclaimer & Future Improvements")
    add_bullet(
        doc,
        "Small-Hospital Subgroup Variance: ",
        "Test sample sizes at smaller regional centers (e.g., Base Hospital Awissawella, n = 4 positives; Rathnapura, n = 2 positives) remain too small for stable subgroup recall estimates and exhibited lower sensitivity under differing prevalence and missingness regimes.",
    )
    add_bullet(
        doc,
        "Retrospective Historical Cohort (2016–2019): ",
        "Extended environmental exposure items were missing in ~69% of records, and post-2019 climatic shifts may alter seasonal baseline incidence.",
    )
    add_bullet(
        doc,
        "Clinical & Ethical Disclaimer: ",
        "This application is an academic decision-support research prototype—never a certified medical device or standalone diagnostic tool. Clinical management must always be guided by licensed physicians and confirmatory laboratory diagnostics (qPCR / paired MAT).",
    )
    add_bullet(
        doc,
        "Future Roadmap: ",
        "Prospective multi-province validation across all 9 Sri Lankan provinces, integration of live Department of Meteorology district rainfall telemetry, and hospital-specific post-hoc probability recalibration.",
    )

    # -------------------------------------------------------------------------
    # SECTION 8
    # -------------------------------------------------------------------------
    add_h1(doc, "8. References")
    refs = [
        "1. Warnasekara, J., Agampodi, S., et al. (2022). A dataset of clinical, epidemiological and laboratory parameters of patients with acute febrile illness in Sri Lanka. Data in Brief, Elsevier. DOI: 10.1016/j.dib.2022.108378; Mendeley Data: zmxmp42g9p.",
        "2. Lou, Y., Caruana, R., Gehrke, J., & Hooker, G. (2013). Accurate Intelligible Models with Pairwise Interactions. Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD 2013) — InterpretML / EBM.",
        "3. Tan, Y. S., Singh, C., Nasseri, K., Agarwal, A., & Yu, B. (2022). Fast Interpretable Greedy-Tree Sums (FIGS). imodels.",
    ]
    for ref in refs:
        p_r = doc.add_paragraph()
        p_r.paragraph_format.left_indent = Inches(0.25)
        p_r.paragraph_format.first_line_indent = Inches(-0.25)
        p_r.paragraph_format.space_after = Pt(4)
        p_r.paragraph_format.line_spacing = 1.15
        rr = p_r.add_run(ref)
        _set_run_font(rr, size=10.5)

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))

    return {
        "paragraphs": len(doc.paragraphs),
        "tables": len(doc.tables),
        "inline_shapes": len(doc.inline_shapes),
        "bw_figures": len(bw_figs),
    }


def main() -> None:
    out_docx = SUBMISSION_DIR / "CM3720_Leptospirosis_Triage_Report.docx"
    stats = build_report(out_docx)
    print(
        f"Saved B&W Word Report: {out_docx} "
        f"({out_docx.stat().st_size:,} bytes) | "
        f"paragraphs={stats['paragraphs']}, tables={stats['tables']}, "
        f"images={stats['inline_shapes']}, bw_pngs={stats['bw_figures']}"
    )


if __name__ == "__main__":
    main()
