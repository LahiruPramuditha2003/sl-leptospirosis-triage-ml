"""Build the 8-slide Editorial Clinical PowerPoint deck (Ceylon Paper & Botanical theme).

Saves `reports/submission/CM3720_Leptospirosis_Triage_Slides.pptx` (16:9 widescreen,
13.333 x 7.5 inches) with high-DPI figures from `reports/figures/` and presenter
speaker notes embedded on every slide.
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
OUT_PATH = ROOT / "reports" / "submission" / "CM3720_Leptospirosis_Triage_Slides.pptx"

# Ceylon Paper & Botanical Palette
BG_PAPER = RGBColor(0xF7, 0xF5, 0xF0)       # Warm Alabaster
BG_WARM_ALT = RGBColor(0xEF, 0xEC, 0xE4)    # Secondary surface
FOREST = RGBColor(0x1B, 0x43, 0x32)         # Deep Botanical Forest Green
FOREST_SOFT = RGBColor(0xE8, 0xEF, 0xEB)    # Soft Sage fill
TERRACOTTA = RGBColor(0xB5, 0x38, 0x2A)     # Clinical Alert Terracotta
TERRA_SOFT = RGBColor(0xFA, 0xEB, 0xE9)     # Soft Alert tint
INK = RGBColor(0x1E, 0x1E, 0x1C)            # Primary Charcoal
MUTED = RGBColor(0x5C, 0x5A, 0x54)          # Secondary Slate
WHITE = RGBColor(0xFF, 0xFF, 0xFF)          # Card Surface
BORDER = RGBColor(0xDF, 0xD9, 0xCE)         # Hairline Card Border

FONT_SERIF = "Georgia"
FONT_SANS = "Calibri"
FONT_MONO = "Consolas"

URLS = {
    "github": "https://github.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml",
    "hf": "https://huggingface.co/datasets/LahiruPramuditha2003/sl-leptospirosis-triage-app",
    "app": "https://sl-leptospirosis-triage-mlgit-gkogkj94kd8a6nty9dz2zh.streamlit.app/",
    "mlflow": "https://dagshub.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml.mlflow",
}


def set_slide_bg(slide, color: RGBColor = BG_PAPER) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor | None = WHITE,
    line_color: RGBColor | None = BORDER,
    line_pt: float = 0.75,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded and hasattr(shp, "adjustments") and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.04
    if fill_color is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_color
    else:
        shp.fill.background()
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_name: str = FONT_SANS,
    font_size: float = 14,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = INK,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    line_spacing: float = 1.15,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = text
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return tb


def add_bullets(
    tf,
    items: list[tuple[str, str]],
    font_size: float = 14.5,
    lead_color: RGBColor = FOREST,
    body_color: RGBColor = INK,
    space_after: float = 7,
    line_spacing: float = 1.15,
) -> None:
    """Populate a text frame with bold-lead editorial bullets."""
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing

        r_mark = p.add_run()
        r_mark.text = "\u25A0  "
        r_mark.font.name = FONT_SANS
        r_mark.font.size = Pt(max(9, font_size - 4))
        r_mark.font.color.rgb = lead_color

        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT_SANS
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = body_color

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT_SANS
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = body_color


def add_header(slide, eyebrow: str, title: str, slide_num: int, total_slides: int = 8) -> None:
    """Add consistent editorial top header bar and slide footer."""
    # Top accent hairline
    add_rect(slide, 0.0, 0.0, 13.333, 0.07, fill_color=FOREST, line_color=None)
    # Eyebrow
    add_textbox(
        slide,
        left=0.55,
        top=0.22,
        width=10.5,
        height=0.26,
        text=eyebrow.upper(),
        font_name=FONT_SANS,
        font_size=10.5,
        bold=True,
        color=FOREST,
    )
    # Main Slide Title
    add_textbox(
        slide,
        left=0.55,
        top=0.45,
        width=12.2,
        height=0.52,
        text=title,
        font_name=FONT_SERIF,
        font_size=24,
        bold=True,
        color=INK,
    )
    # Thin divider
    add_rect(slide, 0.55, 1.03, 12.23, 0.018, fill_color=BORDER, line_color=None)

    # Bottom footer rule + labels
    add_rect(slide, 0.55, 7.06, 12.23, 0.012, fill_color=BORDER, line_color=None)
    add_textbox(
        slide,
        left=0.55,
        top=7.11,
        width=9.5,
        height=0.28,
        text="CM3720 Machine Learning  \u00B7  Sri Lanka Leptospirosis Day-1 Clinical Triage (Explainable Boosting Machine)",
        font_name=FONT_SANS,
        font_size=9.5,
        color=MUTED,
    )
    add_textbox(
        slide,
        left=11.3,
        top=7.11,
        width=1.48,
        height=0.28,
        text=f"{slide_num:02d} / {total_slides:02d}",
        font_name=FONT_MONO,
        font_size=10,
        bold=True,
        color=FOREST,
        align=PP_ALIGN.RIGHT,
    )


def add_image_fit(
    slide,
    img_path: Path,
    box_left: float,
    box_top: float,
    box_width: float,
    box_height: float,
    pad: float = 0.10,
    caption: str | None = None,
    card_bg: RGBColor = WHITE,
    border_color: RGBColor = BORDER,
):
    """Draw an editorial card and fit an image cleanly inside it preserving aspect ratio."""
    add_rect(slide, box_left, box_top, box_width, box_height, fill_color=card_bg, line_color=border_color, line_pt=0.8)

    cap_h = 0.30 if caption else 0.0
    avail_w = box_width - 2 * pad
    avail_h = box_height - 2 * pad - cap_h

    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    if avail_w / avail_h > ratio:
        draw_h = avail_h
        draw_w = draw_h * ratio
    else:
        draw_w = avail_w
        draw_h = draw_w / ratio

    x = box_left + (box_width - draw_w) / 2
    y = box_top + pad + (avail_h - draw_h) / 2
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(draw_w), height=Inches(draw_h))

    if caption:
        add_textbox(
            slide,
            left=box_left + 0.12,
            top=box_top + box_height - cap_h - 0.04,
            width=box_width - 0.24,
            height=cap_h,
            text=caption,
            font_name=FONT_SANS,
            font_size=10,
            italic=True,
            color=MUTED,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
        )


def add_kpi_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    value: str,
    label: str,
    sublabel: str = "",
    accent: RGBColor = FOREST,
    fill: RGBColor = WHITE,
) -> None:
    add_rect(slide, left, top, width, height, fill_color=fill, line_color=BORDER, line_pt=0.8)
    # Left accent bar
    add_rect(slide, left, top, 0.07, height, fill_color=accent, line_color=None)
    add_textbox(
        slide,
        left=left + 0.16,
        top=top + 0.08,
        width=width - 0.24,
        height=0.44,
        text=value,
        font_name=FONT_SERIF,
        font_size=22,
        bold=True,
        color=accent,
    )
    add_textbox(
        slide,
        left=left + 0.16,
        top=top + 0.50,
        width=width - 0.24,
        height=0.28,
        text=label,
        font_name=FONT_SANS,
        font_size=12,
        bold=True,
        color=INK,
    )
    if sublabel:
        add_textbox(
            slide,
            left=left + 0.16,
            top=top + 0.76,
            width=width - 0.24,
            height=0.24,
            text=sublabel,
            font_name=FONT_SANS,
            font_size=10,
            color=MUTED,
        )


def set_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


def style_table_cell(
    cell,
    text: str,
    font_name: str = FONT_SANS,
    font_size: float = 11.5,
    bold: bool = False,
    color: RGBColor = INK,
    bg_color: RGBColor | None = WHITE,
    align=PP_ALIGN.LEFT,
) -> None:
    if bg_color is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg_color
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.08)
    cell.margin_right = Inches(0.08)
    cell.margin_top = Inches(0.04)
    cell.margin_bottom = Inches(0.04)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font_name
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color
    # Crisp thin border
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for existing in tcPr.findall(qn(tag)):
            tcPr.remove(existing)
        ln = OxmlElement(tag)
        ln.set("w", "6350")  # 0.5pt
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solidFill = OxmlElement("a:solidFill")
        srgb = OxmlElement("a:srgbClr")
        srgb.set("val", "DFD9CE")
        solidFill.append(srgb)
        ln.append(solidFill)
        tcPr.append(ln)


# ---------------------------------------------------------------------------
# Slide Builders
# ---------------------------------------------------------------------------
def build_slide_1(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, BG_PAPER)

    # Top Botanical Banner Stripe & Left Editorial Margin Rule
    add_rect(slide, 0.0, 0.0, 13.333, 0.14, fill_color=FOREST, line_color=None)
    add_rect(slide, 0.55, 0.65, 0.08, 4.45, fill_color=FOREST, line_color=None)

    # Eyebrow badge
    badge = add_rect(slide, 0.80, 0.68, 5.45, 0.36, fill_color=FOREST_SOFT, line_color=FOREST, line_pt=0.75, rounded=True)
    tf_b = badge.text_frame
    tf_b.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_b = tf_b.paragraphs[0]
    p_b.alignment = PP_ALIGN.CENTER
    r_b = p_b.add_run()
    r_b.text = "CM3720 MACHINE LEARNING  \u00B7  CLINICAL XAI CAPSTONE"
    r_b.font.name = FONT_SANS
    r_b.font.size = Pt(10.5)
    r_b.font.bold = True
    r_b.font.color.rgb = FOREST

    # Main Title
    add_textbox(
        slide,
        left=0.80,
        top=1.22,
        width=7.55,
        height=1.75,
        text="Explainable Day-1 Clinical Triage\nfor Sri Lankan Leptospirosis",
        font_name=FONT_SERIF,
        font_size=34,
        bold=True,
        color=INK,
        line_spacing=1.12,
    )

    # Subtitle
    add_textbox(
        slide,
        left=0.80,
        top=2.92,
        width=7.45,
        height=0.95,
        text=(
            "Leakage-Free Glass-Box Modeling (Explainable Boosting Machine) Across\n"
            "1,734 Admissions from 6 Sri Lankan Hospitals with Clinical F2 Thresholding"
        ),
        font_name=FONT_SANS,
        font_size=16,
        color=MUTED,
        line_spacing=1.25,
    )

    # Author & Institution metadata box
    add_rect(slide, 0.80, 4.10, 7.35, 1.00, fill_color=WHITE, line_color=BORDER, line_pt=0.8)
    add_textbox(
        slide,
        left=1.00,
        top=4.20,
        width=7.0,
        height=0.35,
        text="Lahiru Pramuditha  \u00B7  CM3720 Machine Learning Assignment 2",
        font_name=FONT_SANS,
        font_size=14.5,
        bold=True,
        color=INK,
    )
    add_textbox(
        slide,
        left=1.00,
        top=4.56,
        width=7.0,
        height=0.44,
        text="Cohort: Mendeley Sri Lankan Leptospirosis Dataset (2016\u20132019, 6 Centers)  |  Model: EBM_v3_XAI_Optuna_Tuned",
        font_name=FONT_SANS,
        font_size=12,
        color=MUTED,
    )

    # Right column: 2x2 Editorial KPI Stack
    add_kpi_card(slide, 8.65, 0.72, 4.10, 1.02, "1,734 Patients", "Multi-Center Clinical Cohort", "591 Confirmed (34.1%)  |  1,143 Not Detected", FOREST, WHITE)
    add_kpi_card(slide, 8.65, 1.88, 4.10, 1.02, "24 -> 32 Inputs", "Strict Day-1 Leakage Firewall", "Zero post-admission labs or discharge outcomes", FOREST, WHITE)
    add_kpi_card(slide, 8.65, 3.04, 4.10, 1.02, "0.724 ROC-AUC", "Holdout Test Discrimination (n=347)", "+0.066 AUC over raw 100-feature baseline EBM", FOREST, WHITE)
    add_kpi_card(slide, 8.65, 4.20, 4.10, 1.02, "79.7% Sensitivity", "F2 Clinical Threshold (0.289)", "82.1% NPV  |  Native missing-lab tolerance", TERRACOTTA, TERRA_SOFT)

    # Bottom 4 Deliverable Hyperlink Cards
    cards = [
        ("Live Triage App", "Streamlit Cloud Deployment", URLS["app"]),
        ("GitHub Repository", "Source Code & CI Pipeline", URLS["github"]),
        ("Hugging Face Dataset", "Processed Cohort & Cards", URLS["hf"]),
        ("DagsHub MLflow", "Experiment Runs & Artifacts", URLS["mlflow"]),
    ]
    card_w = 2.93
    gap = 0.17
    start_x = 0.55
    for idx, (title_c, desc_c, url_c) in enumerate(cards):
        cx = start_x + idx * (card_w + gap)
        add_rect(slide, cx, 5.58, card_w, 1.18, fill_color=BG_WARM_ALT, line_color=BORDER, line_pt=0.8)
        add_rect(slide, cx, 5.58, card_w, 0.05, fill_color=FOREST, line_color=None)
        add_textbox(slide, cx + 0.14, 5.70, card_w - 0.28, 0.28, title_c, FONT_SANS, 12.5, bold=True, color=FOREST)
        add_textbox(slide, cx + 0.14, 5.98, card_w - 0.28, 0.24, desc_c, FONT_SANS, 10.5, color=MUTED)
        tb_link = add_textbox(slide, cx + 0.14, 6.26, card_w - 0.28, 0.42, "")
        p_l = tb_link.text_frame.paragraphs[0]
        r_l = p_l.add_run()
        r_l.text = "Open Resource \u2192"
        r_l.font.name = FONT_SANS
        r_l.font.size = Pt(11.5)
        r_l.font.bold = True
        r_l.font.color.rgb = FOREST
        r_l.hyperlink.address = url_c

    add_textbox(
        slide,
        left=0.55,
        top=6.98,
        width=12.23,
        height=0.30,
        text="Ceylon Paper & Botanical Clinical Edition  \u00B7  01 / 08",
        font_name=FONT_SANS,
        font_size=10,
        color=MUTED,
        align=PP_ALIGN.RIGHT,
    )

    set_notes(
        slide,
        """
Welcome everyone. Today I am presenting an end-to-end, explainable machine learning clinical triage system designed specifically for Day-1 hospital admission of suspected leptospirosis in Sri Lanka.

In rural and tertiary Sri Lankan hospitals, leptospirosis mimics dengue and other acute undifferentiated fevers on Day 1, while confirmatory PCR and MAT results take days to return. Using 1,734 curated multi-center admissions from 6 Sri Lankan hospitals, we enforced a strict Day-1 leakage firewall, trained an Explainable Boosting Machine refined through XAI error auditing and Optuna tuning, calibrated an F2-optimal clinical threshold of 0.289 achieving 79.7% sensitivity and 82.1% negative predictive value, and deployed the full solution as a live Streamlit clinical tool backed by DVC, MLflow on DagsHub, and GitHub Actions CI.
""",
    )


def build_slide_2(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, BG_PAPER)
    add_header(slide, "01 \u00B7 Clinical Motivation & Data Integrity", "Clinical Problem & Strict Day-1 Leakage Firewall", 2)

    # Left Upper Card: Problem Statement
    add_rect(slide, 0.55, 1.22, 5.45, 2.35, fill_color=WHITE, line_color=BORDER, line_pt=0.8)
    add_rect(slide, 0.55, 1.22, 5.45, 0.06, fill_color=TERRACOTTA, line_color=None)
    add_textbox(slide, 0.75, 1.36, 5.05, 0.30, "Why Day-1 Leptospirosis Triage Matters", FONT_SERIF, 15.5, bold=True, color=INK)
    tb1 = add_textbox(slide, 0.75, 1.72, 5.05, 1.75)
    add_bullets(
        tb1.text_frame,
        [
            ("High Mortality Window:", "Delayed antibiotic initiation increases renal failure, pulmonary hemorrhage, and ICU fatality."),
            ("Confirmatory Bottleneck:", "Gold-standard PCR and MAT diagnostics take days and are unavailable on Day 1 at rural wards."),
            ("Overlapping Presentation:", "Myalgia, fever, and thrombocytopenia overlap heavily with Dengue and viral fevers."),
        ],
        font_size=13.5,
        lead_color=TERRACOTTA,
        space_after=6,
    )

    # Left Lower Card: Leakage Firewall
    add_rect(slide, 0.55, 3.74, 5.45, 3.12, fill_color=WHITE, line_color=BORDER, line_pt=0.8)
    add_rect(slide, 0.55, 3.74, 5.45, 0.06, fill_color=FOREST, line_color=None)
    add_textbox(slide, 0.75, 3.88, 5.05, 0.30, "Strict Day-1 Leakage Firewall Architecture", FONT_SERIF, 15.5, bold=True, color=INK)
    tb2 = add_textbox(slide, 0.75, 4.24, 5.05, 2.50)
    add_bullets(
        tb2.text_frame,
        [
            ("Excluded (48+ Leaky Fields):", "Removed clinical diagnosis strings, ICU/recovery outcomes, and follow-up day labs."),
            ("Quarantined Audit Fields:", "Hospital ID and Ethnicity excluded from inference; retained solely for fairness evaluation."),
            ("Biological Plausibility:", "Out-of-range values (L/N [0,100], PCV [10,70], Age [0,110], vitals) set to NaN cleanly."),
            ("Leakage-Free Split:", "80/20 stratified train (1,387) and holdout test (347) split before all feature discovery."),
        ],
        font_size=13.2,
        lead_color=FOREST,
        space_after=6,
    )

    # Right Upper: EDA Figure
    add_image_fit(
        slide,
        FIG_DIR / "eda_class_and_seasonality.png",
        box_left=6.20,
        box_top=1.22,
        box_width=6.58,
        box_height=3.68,
        caption="Figure 1: Class balance (34.1% confirmed) and bimodal monsoon seasonality across 1,734 admissions.",
    )

    # Right Lower: 24 Validated Predictors Breakdown
    add_rect(slide, 6.20, 5.06, 6.58, 1.80, fill_color=FOREST_SOFT, line_color=FOREST, line_pt=0.8)
    add_textbox(slide, 6.40, 5.16, 6.20, 0.30, "24 Day-1 Clinical Predictors Passed to Model Pipeline", FONT_SERIF, 14.5, bold=True, color=FOREST)
    tb3 = add_textbox(slide, 6.40, 5.50, 6.20, 1.28)
    add_bullets(
        tb3.text_frame,
        [
            ("Context & Demographics (4):", "Month, Ward (OPD/Inward), Sex, Age."),
            ("Exposure History (4):", "Possibleexposure, Paddy/Agriculture, Flood/Water, Rat exposure."),
            ("Presenting Symptoms & Signs (8):", "DaysSinceOnset, Headache, Myalgia, Conjunctival suffusion, Hepatic tenderness, Cough, Dyspnea, Neck stiffness."),
            ("Day-1 Vitals & Baseline Labs (8):", "PRad, SBPadd, DBPadd, WBC, Platelets, Neutrophil %, Lymphocyte %, PCV, Creatinine, AST/ALT."),
        ],
        font_size=12.0,
        lead_color=FOREST,
        space_after=3.5,
        line_spacing=1.10,
    )

    set_notes(
        slide,
        """
A major pitfall in clinical machine learning is retrospective target leakage—accidentally training on final discharge diagnoses, length of hospital stay, or Day-5 laboratory results.

To prevent this, we built a strict Day-1 Leakage Firewall in `src/preprocess.py`. Out of the full clinical registry, more than 48 post-admission fields were dropped outright. Hospital site and Ethnicity were quarantined strictly for subgroup fairness auditing so the model relies solely on patient physiology and Day-1 history rather than hospital identity shortcuts.

Out-of-range numeric entries such as impossible pulse rates or percentage values above 100% were converted to missing (`NaN`) using biological plausibility rules before the 80/20 stratified train-test split, preserving 1,387 training patients and 347 untouched holdout test patients. As seen in the right chart, confirmed cases peak sharply during Sri Lanka's Northeast and Southwest monsoon seasons.
""",
    )


def build_slide_3(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, BG_PAPER)
    add_header(slide, "02 \u00B7 Multi-Center Cohort & Missing Data Reality", "Multi-Center Cohort & Real-World Missingness Profile", 3)

    # Top KPI Strip
    add_kpi_card(slide, 0.55, 1.22, 2.92, 1.05, "6 Hospitals", "Multi-Center Coverage", "Peradeniya, Anuradhapura, PGH, etc.", FOREST, WHITE)
    add_kpi_card(slide, 3.65, 1.22, 2.92, 1.05, "34.1% Pos", "591 Confirmed / 1,143 Neg", "Class imbalance handled natively", FOREST, WHITE)
    add_kpi_card(slide, 6.75, 1.22, 2.92, 1.05, "40%\u201352%", "Missing Day-1 Renal/Liver", "Creatinine ~40%, AST/ALT ~52% missing", TERRACOTTA, WHITE)
    add_kpi_card(slide, 9.85, 1.22, 2.93, 1.05, "Zero Drops", "Native EBM <Missing> Bins", "Safe predictions even without labs", FOREST, WHITE)

    # Left Panel: EDA Missingness Figure
    add_image_fit(
        slide,
        FIG_DIR / "eda_missingness_profile.png",
        box_left=0.55,
        box_top=2.45,
        box_width=7.15,
        box_height=4.42,
        caption="Figure 2: Day-1 laboratory and symptom missingness across training and test cohorts.",
    )

    # Right Panel: Clinical Insights Card
    add_rect(slide, 7.92, 2.45, 4.86, 4.42, fill_color=WHITE, line_color=BORDER, line_pt=0.8)
    add_rect(slide, 7.92, 2.45, 4.86, 0.06, fill_color=FOREST, line_color=None)
    add_textbox(slide, 8.14, 2.62, 4.45, 0.34, "Why Missingness Handling Is Critical", FONT_SERIF, 16, bold=True, color=INK)

    tb = add_textbox(slide, 8.14, 3.06, 4.45, 3.65)
    add_bullets(
        tb.text_frame,
        [
            ("Clinical Ordering Bias:", "Serum Creatinine and liver transaminases (AST/ALT) are ordered selectively when organ involvement is suspected."),
            ("OPD vs. Inward Gap:", "Outpatient admissions frequently lack baseline CBC or biochemistry on initial Day-1 triage."),
            ("No Mean Imputation Distortion:", "Mean/median imputation hides clinical uncertainty and causes false confidence in rural clinics."),
            ("Glass-Box Advantage:", "Explainable Boosting Machines learn explicit <Missing> bin log-odds shifts transparently."),
            ("Safe Production Inference:", "Our Streamlit app leaves optional labs blank by default and preserves true NaNs through inference."),
        ],
        font_size=13.5,
        lead_color=FOREST,
        space_after=8,
        line_spacing=1.16,
    )

    set_notes(
        slide,
        """
Real-world clinical data in resource-constrained hospital settings is naturally incomplete on Day 1. Across our 1,734 patients, platelets and white blood cell counts are missing in roughly 15 to 16 percent of records, serum creatinine is missing in about 40 percent, and AST/ALT liver enzymes are missing in over half of Day-1 encounters.

Rather than dropping incomplete rows—which would make the tool unusable in rural outpatient clinics—or blindly imputing population medians, our pipeline preserves missingness explicitly. Explainable Boosting Machines assign dedicated <Missing> bins inside each feature's additive risk curve, allowing clinicians and auditors to inspect exactly how an unmeasured lab alters the patient's risk score. In our deployed Streamlit interface, lab inputs default to blank so clinicians never accidentally submit synthetic default values.
""",
    )


def build_slide_4(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, BG_PAPER)
    add_header(slide, "03 \u00B7 Benchmarking & Glass-Box Model Progression", "Model Progression: Baselines, FIGS Challenger & Tuned EBM", 4)

    # Top Table comparing all 6 models
    rows_data = [
        ["Model Version", "Inputs", "CV ROC-AUC", "CV PR-AUC", "CV Brier", "Test ROC-AUC", "Key Takeaway"],
        ["Baseline_DecisionTree", "100 (OHE)", "0.590", "0.411", "0.234", "\u2014", "Severe overfitting on raw sparse categories"],
        ["Challenger_FIGS (imodels)", "100 (OHE)", "0.603", "0.426", "0.226", "\u2014", "Rule ensemble limited on mixed missing labs"],
        ["Baseline_LogisticRegression", "100 (OHE)", "0.642", "0.476", "0.222", "\u2014", "Linearity misses U-shaped WBC / lab risk"],
        ["EBM_v1_Raw100", "100 Raw", "0.653", "0.477", "0.216", "0.658", "Raw baseline hurt by 49 noisy terms (<0.01)"],
        ["EBM_v2_XAI_Features", "32 Curated", "0.676", "0.505", "0.207", "0.705", "+0.047 Test AUC via XAI pruning & clinical ratios"],
        ["EBM_v3_XAI_Optuna_Tuned", "32 Curated", "0.684", "0.517", "0.204", "0.724", "Production model: best calibration & Test AUC"],
    ]

    tbl_shape = slide.shapes.add_table(len(rows_data), 7, Inches(0.55), Inches(1.18), Inches(12.23), Inches(2.58))
    table = tbl_shape.table
    col_widths = [2.45, 1.15, 1.25, 1.20, 1.15, 1.35, 3.68]
    for c_idx, w in enumerate(col_widths):
        table.columns[c_idx].width = Inches(w)

    for r_idx, row in enumerate(rows_data):
        is_hdr = r_idx == 0
        is_best = r_idx == len(rows_data) - 1
        bg = FOREST if is_hdr else (FOREST_SOFT if is_best else (WHITE if r_idx % 2 == 1 else BG_WARM_ALT))
        fg = WHITE if is_hdr else (FOREST if is_best else INK)
        for c_idx, val in enumerate(row):
            align = PP_ALIGN.CENTER if 1 <= c_idx <= 5 else PP_ALIGN.LEFT
            f_name = FONT_MONO if (not is_hdr and 2 <= c_idx <= 5) else FONT_SANS
            style_table_cell(
                table.cell(r_idx, c_idx),
                val,
                font_name=f_name,
                font_size=11.0 if not is_hdr else 11.5,
                bold=(is_hdr or is_best or c_idx == 0),
                color=fg,
                bg_color=bg,
                align=align,
            )

    # Bottom Left: ROC & PR Curves figure
    add_image_fit(
        slide,
        FIG_DIR / "eval_roc_pr_curves.png",
        box_left=0.55,
        box_top=3.92,
        box_width=7.55,
        box_height=2.95,
        caption="Figure 3: Holdout test ROC-AUC (0.724) and PR-AUC (0.587) showing monotonic gains from v1 to v3.",
    )

    # Bottom Right: Why EBM Won Card
    add_rect(slide, 8.28, 3.92, 4.50, 2.95, fill_color=WHITE, line_color=BORDER, line_pt=0.8)
    add_rect(slide, 8.28, 3.92, 4.50, 0.06, fill_color=FOREST, line_color=None)
    add_textbox(slide, 8.48, 4.08, 4.10, 0.30, "Why EBM Outperformed All Baselines", FONT_SERIF, 15.5, bold=True, color=INK)
    tb = add_textbox(slide, 8.48, 4.46, 4.10, 2.32)
    add_bullets(
        tb.text_frame,
        [
            ("Non-Linear Shape Functions:", "Captures clinically authentic risk thresholds in Platelets, WBC, Creatinine, and Age without linear assumptions."),
            ("Exact Additive Decomposition:", "Every single prediction sums exact log-odds contributions from each term plus intercept."),
            ("+0.066 Test AUC Gain:", "Iterative XAI-guided refinement raised holdout Test ROC-AUC from 0.658 to 0.724 and PR-AUC to 0.587."),
        ],
        font_size=13.0,
        lead_color=FOREST,
        space_after=6,
        line_spacing=1.15,
    )

    set_notes(
        slide,
        """
We benchmarked six model families strictly on the 5-fold stratified training set before evaluating model progression on the holdout test set.

Single Decision Trees and the rule-based FIGS challenger suffered from high variance across the 100 sparse one-hot encoded raw inputs, achieving cross-validated ROC-AUCs of only 0.590 and 0.603. Logistic Regression improved discrimination to 0.642, while our initial 100-feature Explainable Boosting Machine baseline (`EBM_v1_Raw100`) reached 0.653 in CV and 0.658 on holdout test.

Rather than jumping to an opaque black-box ensemble, we audited `EBM_v1` with XAI tools on the training set, pruned noisy features, engineered physiological domain ratios (`EBM_v2`, jumping to 0.705 Test AUC), and finally ran 30-trial Optuna hyperparameter optimization (`EBM_v3`), reaching 0.724 Test ROC-AUC and 0.587 Test PR-AUC—while preserving complete mathematical transparency.
""",
    )


def build_slide_5(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, BG_PAPER)
    add_header(slide, "04 \u00B7 Interpretability-Driven Feature Engineering", "XAI Error Audit Guiding Iterative Refinement (v1 \u2192 v2 \u2192 v3)", 5)

    # Top Left Image: FN Error Analysis from v1
    add_image_fit(
        slide,
        FIG_DIR / "xai_v1_fn_error_analysis.png",
        box_left=0.55,
        box_top=1.20,
        box_width=5.85,
        box_height=3.70,
        caption="Figure 4: Local EBM_v1 True Positive vs. False Negative audit on train.csv.",
    )

    # Top Right Image: v3 Global & Interactions
    add_image_fit(
        slide,
        FIG_DIR / "xai_v3_global_and_interactions.png",
        box_left=6.58,
        box_top=1.20,
        box_width=6.20,
        box_height=3.70,
        caption="Figure 5: Pruned EBM_v3 top global predictors and pairwise clinical interactions.",
    )

    # Bottom 3-Step Engineering Strip
    steps = [
        (
            "Step 1 \u00B7 XAI Pruning (100 \u2192 24)",
            FOREST,
            "EBM_v1 audit exposed 49 near-zero terms (<0.01) and spurious <Missing> penalties; collapsed noisy one-hot flags into clean Day-1 inputs.",
        ),
        (
            "Step 2 \u00B7 8 Clinical Features (24 \u2192 32)",
            FOREST,
            "Added NLR (Neutrophil/Lymphocyte), ShockIndex (PRad/SBP), Thrombocytopenia, Leukocytosis, ExposureCount, RedFlagCount, Onset^2, RenalHepaticRisk.",
        ),
        (
            "Step 3 \u00B7 Optuna Tuning (30 Trials)",
            TERRACOTTA,
            "5-fold CV tuned learning_rate=0.0052, max_leaves=4, min_samples_leaf=30, outer_bags=16, smoothing_rounds=307, interactions=5.",
        ),
    ]
    sw = 3.94
    sgap = 0.205
    for idx, (st_title, st_col, st_desc) in enumerate(steps):
        sx = 0.55 + idx * (sw + sgap)
        add_rect(slide, sx, 5.08, sw, 1.78, fill_color=WHITE, line_color=BORDER, line_pt=0.8)
        add_rect(slide, sx, 5.08, sw, 0.06, fill_color=st_col, line_color=None)
        add_textbox(slide, sx + 0.14, 5.20, sw - 0.28, 0.30, st_title, FONT_SERIF, 13.5, bold=True, color=st_col)
        add_textbox(slide, sx + 0.14, 5.56, sw - 0.28, 1.20, st_desc, FONT_SANS, 12.2, color=INK, line_spacing=1.18)

    set_notes(
        slide,
        """
This slide captures the methodological centerpiece of the project: using explainable AI not merely as a post-hoc illustration, but as an engineering microscope—strictly on `train.csv` with zero test set exposure.

Our local explanation audit comparing True Positives against False Negatives in `EBM_v1` revealed why cases were being missed: 49 of the 100 raw features contributed less than 0.01 importance, while unmodeled interactions and sparse categorical splits diluted risk scores when key labs were unmeasured.

Guided by those findings, we compressed the input space to 24 clean Day-1 predictors, engineered 8 clinically grounded features inside a scikit-learn `ClinicalFeatureEngineer` transformer—including the Neutrophil-to-Lymphocyte Ratio, Shock Index, combined Exposure Count, and Renal-Hepatic Risk flag—and tuned `EBM_v3` with 30 Optuna trials allowing 5 pairwise interactions and 16 outer bags for smooth, stable risk curves shown on the top right.
""",
    )


def build_slide_6(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, BG_PAPER)
    add_header(slide, "05 \u00B7 Decision Thresholding & Holdout Evaluation", "Clinical F2 Thresholding, Calibration & Confusion Matrices", 6)

    # Top-Left: Clinical Threshold Narrative + Metrics Comparison Box
    add_rect(slide, 0.55, 1.20, 7.35, 2.32, fill_color=WHITE, line_color=BORDER, line_pt=0.8)
    add_rect(slide, 0.55, 1.20, 7.35, 0.06, fill_color=TERRACOTTA, line_color=None)
    add_textbox(slide, 0.75, 1.32, 6.95, 0.30, "Why Standard 0.50 Fails Emergency Triage \u2192 F2 Threshold 0.289", FONT_SERIF, 15.0, bold=True, color=INK)

    # Mini comparison table inside top-left card
    mini_rows = [
        ["Operating Mode", "Threshold", "Sensitivity", "Specificity", "NPV", "F2-Score", "Brier"],
        ["Standard Default", "0.500", "30.5%", "90.4%", "71.6%", "0.339", "0.194"],
        ["Clinical F2 Triage", "0.289", "79.7%", "48.0%", "82.1%", "0.686", "0.194"],
    ]
    mtbl = slide.shapes.add_table(3, 7, Inches(0.75), Inches(1.70), Inches(6.95), Inches(1.12)).table
    mw = [1.85, 0.85, 0.90, 0.90, 0.80, 0.85, 0.80]
    for ci, w in enumerate(mw):
        mtbl.columns[ci].width = Inches(w)
    for ri, row in enumerate(mini_rows):
        hdr = ri == 0
        cli = ri == 2
        bg = FOREST if hdr else (TERRA_SOFT if cli else WHITE)
        fg = WHITE if hdr else (TERRACOTTA if cli else INK)
        for ci, val in enumerate(row):
            style_table_cell(
                mtbl.cell(ri, ci),
                val,
                font_name=FONT_MONO if (not hdr and ci >= 1) else FONT_SANS,
                font_size=10.5,
                bold=(hdr or cli or ci == 0),
                color=fg,
                bg_color=bg,
                align=PP_ALIGN.CENTER if ci >= 1 else PP_ALIGN.LEFT,
            )

    add_textbox(
        slide,
        left=0.75,
        top=2.92,
        width=6.95,
        height=0.52,
        text=(
            "Clinical Impact: F2-optimization constrained to Specificity \u2265 45% more than doubles sensitivity "
            "(30.5% \u2192 79.7%) and lifts Negative Predictive Value to 82.1% for safe rule-out screening."
        ),
        font_name=FONT_SANS,
        font_size=11.8,
        bold=True,
        color=FOREST,
        line_spacing=1.15,
    )

    # Bottom-Left: Calibration & Predicted Probability figure (wide aspect ratio 2.63:1)
    add_image_fit(
        slide,
        FIG_DIR / "eval_calibration_and_probs.png",
        box_left=0.55,
        box_top=3.68,
        box_width=7.35,
        box_height=3.18,
        caption="Figure 6: Probability calibration (Brier = 0.194) and confirmed vs. negative score separation.",
    )

    # Right Tall Panel: Confusion Matrices (tall aspect ratio 0.47:1)
    add_image_fit(
        slide,
        FIG_DIR / "eval_confusion_matrices.png",
        box_left=8.10,
        box_top=1.20,
        box_width=4.68,
        box_height=5.66,
        caption="Figure 7: Confusion matrices at 0.50 vs. 0.289 F2 threshold.",
    )

    set_notes(
        slide,
        """
Choosing the right decision threshold is as important clinically as model accuracy. Because missing a true leptospirosis case carries far higher risk than ordering confirmatory diagnostics on a borderline fever patient, a standard 0.50 probability cutoff is dangerously conservative—catching only 30.5% of confirmed cases on our imbalanced Day-1 cohort.

We selected an out-of-fold F2-optimal clinical cutoff of 0.289 subject to maintaining specificity of at least 45%. On the untouched holdout test set of 347 patients, this raised sensitivity from 30.5% to 79.7% (F2-score 0.686), achieving 82.1% negative predictive value with 48.0% specificity. At the same time, probability calibration remains strong with a Brier score of 0.194, giving clinicians reliable continuous risk estimates alongside binary triage alerts.
""",
    )


def build_slide_7(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, BG_PAPER)
    add_header(slide, "06 \u00B7 Clinical Fairness & External Validity", "Subgroup Fairness Audit Across 6 Sri Lankan Hospitals", 7)

    # Top Wide Chart: Subgroup Fairness (aspect 2.80:1 -> 12.23 x 4.18 fits wonderfully)
    add_image_fit(
        slide,
        FIG_DIR / "eval_subgroup_fairness.png",
        box_left=0.55,
        box_top=1.18,
        box_width=12.23,
        box_height=3.86,
        caption="Figure 8: Hospital-level discrimination and sensitivity/specificity stability across centers (Hospital ID & Ethnicity excluded from features).",
    )

    # Bottom 3 Governance & Findings Cards
    cards = [
        (
            "Major Tertiary & Base Gains",
            FOREST,
            [
                ("Peradeniya (TH):", "Test ROC-AUC surged from 0.652 (v1) to 0.830 (v3), with 77.3% sensitivity & 63.2% specificity."),
                ("Anuradhapura (TH):", "ROC-AUC improved 0.655 \u2192 0.680 with 85.0% sensitivity in high-volume paddy-belt admissions."),
            ],
        ),
        (
            "Specificity & Regional Equity",
            FOREST,
            [
                ("PGH (Polonnaruwa):", "Doubled specificity from 21.7% (v1) to 43.5% (v3) while preserving 80.0% sensitivity."),
                ("Karawanella (BH):", "Maintained solid generalization (Test ROC-AUC = 0.714) without seeing site identifiers."),
            ],
        ),
        (
            "Low-Sample Governance Cautions",
            TERRACOTTA,
            [
                ("Small Holdout Subgroups:", "Awissawella (n=33, pos=4, AUC=0.254) & Rathnapura (n=13, pos=2, AUC=0.455) exhibit high statistical variance."),
                ("Privacy-by-Design:", "Excluding Hospital & Ethnicity prevented demographic shortcuts; local re-calibration advised before rural rollout."),
            ],
        ),
    ]
    cw = 3.94
    cgap = 0.205
    for idx, (title_c, col_c, bullets_c) in enumerate(cards):
        cx = 0.55 + idx * (cw + cgap)
        add_rect(slide, cx, 5.20, cw, 1.72, fill_color=WHITE, line_color=BORDER, line_pt=0.8)
        add_rect(slide, cx, 5.20, cw, 0.05, fill_color=col_c, line_color=None)
        add_textbox(slide, cx + 0.14, 5.30, cw - 0.28, 0.28, title_c, FONT_SERIF, 13.5, bold=True, color=col_c)
        tb = add_textbox(slide, cx + 0.14, 5.60, cw - 0.28, 1.24)
        add_bullets(tb.text_frame, bullets_c, font_size=11.3, lead_color=col_c, space_after=4, line_spacing=1.12)

    set_notes(
        slide,
        """
Because Sri Lankan tertiary hospitals differ markedly from base hospitals in lab ordering capacity and patient referral severity, evaluating fairness across hospitals is vital before clinical adoption. Crucially, `Hospital` and `Ethnicity` were quarantined from model inputs.

Comparing `EBM_v3` against `EBM_v1` shows dramatic generalization gains in major centers: Teaching Hospital Peradeniya improved from 0.652 to 0.830 Test ROC-AUC, Anuradhapura rose to 0.680 with 85% sensitivity, and PGH doubled specificity from 21.7% to 43.5% at 80% sensitivity. At the same time, transparent auditing highlights Awissawella (only 4 test positives) and Rathnapura (only 2 test positives), where small-sample variance warrants local prospective validation prior to automated triage deployment.
""",
    )


def build_slide_8(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, BG_PAPER)
    add_header(slide, "07 \u00B7 Production MLOps, UI & Deliverables", "End-to-End Architecture, Clinical App & Live Ecosystem", 8)

    # Top Architecture Flow: 4 connected pipeline stages
    stages = [
        ("1. DVC Pipeline", "dvc.yaml", "Reproducible stages: preprocess -> featurize -> train -> evaluate with SHA-locked lineage.", FOREST),
        ("2. MLflow + DagsHub", "6 Tracked Runs", "Parameters, 5-fold CV & test metrics, 30 Optuna trials, and artifacts logged remotely.", FOREST),
        ("3. GitHub Actions CI", "5 / 5 Tests Pass", "Automated pytest verification across leakage firewall, EBM schema, NaN safety, and UI flow.", FOREST),
        ("4. Streamlit Cloud UI", "app.py (4 Tabs)", "Editorial Clinical UI: Single-Patient Triage, Local XAI, Global Shapes & Batch Screening.", TERRACOTTA),
    ]
    sw = 2.86
    sgap = 0.26
    for idx, (st_h, st_sub, st_txt, st_col) in enumerate(stages):
        sx = 0.55 + idx * (sw + sgap)
        add_rect(slide, sx, 1.24, sw, 1.78, fill_color=WHITE, line_color=BORDER, line_pt=0.8)
        add_rect(slide, sx, 1.24, sw, 0.06, fill_color=st_col, line_color=None)
        add_textbox(slide, sx + 0.14, 1.36, sw - 0.28, 0.28, st_h, FONT_SERIF, 14, bold=True, color=st_col)
        add_textbox(slide, sx + 0.14, 1.66, sw - 0.28, 0.24, st_sub, FONT_MONO, 10.5, bold=True, color=MUTED)
        add_textbox(slide, sx + 0.14, 1.94, sw - 0.28, 0.98, st_txt, FONT_SANS, 12.0, color=INK, line_spacing=1.16)
        if idx < 3:
            add_textbox(slide, sx + sw + 0.02, 1.90, 0.22, 0.40, "\u2192", FONT_SANS, 18, bold=True, color=FOREST, align=PP_ALIGN.CENTER)

    # Middle Two Cards: Clinical Safety UI + Key Contributions
    add_rect(slide, 0.55, 3.22, 6.00, 2.02, fill_color=WHITE, line_color=BORDER, line_pt=0.8)
    add_rect(slide, 0.55, 3.22, 6.00, 0.06, fill_color=FOREST, line_color=None)
    add_textbox(slide, 0.75, 3.36, 5.60, 0.30, "Human-Centered Clinical UI Design", FONT_SERIF, 15, bold=True, color=INK)
    tb_ui = add_textbox(slide, 0.75, 3.70, 5.60, 1.46)
    add_bullets(
        tb_ui.text_frame,
        [
            ("Blank-by-Default Safe Form:", "No synthetic lab defaults pre-filled; explicit Assess Risk submit flow and Reset button."),
            ("Real-Time Local Waterfall:", "Explains every risk prediction using exact EBM additive log-odds terms for clinician trust."),
            ("3 Validated Clinical Presets:", "High-Risk Monsoon Paddy Farmer, Moderate Undifferentiated Fever, Low-Risk Non-Specific."),
        ],
        font_size=12.3,
        lead_color=FOREST,
        space_after=4,
    )

    add_rect(slide, 6.75, 3.22, 6.03, 2.02, fill_color=FOREST_SOFT, line_color=FOREST, line_pt=0.8)
    add_textbox(slide, 6.95, 3.36, 5.63, 0.30, "Summary of Verified Outcomes", FONT_SERIF, 15, bold=True, color=FOREST)
    tb_sum = add_textbox(slide, 6.95, 3.70, 5.63, 1.46)
    add_bullets(
        tb_sum.text_frame,
        [
            ("Glass-Box Beats Baselines:", "EBM_v3 (0.724 Test AUC) outperformed Decision Tree, FIGS, Logistic Regression, and Raw EBM."),
            ("Actionable Screening Power:", "Clinical F2 cutoff (0.289) achieved 79.7% sensitivity and 82.1% NPV on unseen patients."),
            ("Clinical Governance Ready:", "Strict Day-1 firewall, non-demographic inference, and full hospital-level fairness audit."),
        ],
        font_size=12.3,
        lead_color=FOREST,
        space_after=4,
    )

    # Bottom Deliverable Link Table
    link_rows = [
        ["Deliverable", "Description", "Verified URL"],
        ["Live Clinical App", "Streamlit Community Cloud Interactive Tool (4 Tabs)", URLS["app"]],
        ["GitHub Repository", "Full Source Code, DVC Pipeline, CI & Pytest Suite", URLS["github"]],
        ["Hugging Face Dataset", "Processed Sri Lankan Day-1 Cohort & Data Card", URLS["hf"]],
        ["DagsHub MLflow", "All 6 Tracked Runs, Optuna Trials & Diagnostics", URLS["mlflow"]],
    ]
    ltbl = slide.shapes.add_table(5, 3, Inches(0.55), Inches(5.40), Inches(12.23), Inches(1.52)).table
    lw = [2.10, 4.10, 6.03]
    for ci, w in enumerate(lw):
        ltbl.columns[ci].width = Inches(w)
    for ri, row in enumerate(link_rows):
        hdr = ri == 0
        bg = FOREST if hdr else (WHITE if ri % 2 == 1 else BG_WARM_ALT)
        fg = WHITE if hdr else INK
        for ci, val in enumerate(row):
            cell = ltbl.cell(ri, ci)
            if not hdr and ci == 2:
                cell.fill.solid()
                cell.fill.fore_color.rgb = bg
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.margin_left = Inches(0.08)
                tf = cell.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                r = p.add_run()
                r.text = val
                r.font.name = FONT_SANS
                r.font.size = Pt(9.8)
                r.font.bold = True
                r.font.color.rgb = FOREST
                r.hyperlink.address = val
            else:
                style_table_cell(
                    cell,
                    val,
                    font_name=FONT_SANS,
                    font_size=10.5 if not hdr else 11.0,
                    bold=(hdr or ci == 0),
                    color=fg,
                    bg_color=bg,
                )

    set_notes(
        slide,
        """
Finally, the entire workflow is engineered for reproducibility and clinical usability. Data cleaning, feature engineering, model training, and evaluation are codified as a reproducible DVC pipeline in `dvc.yaml`, tracked across six runs in MLflow on DagsHub, and protected by GitHub Actions CI running five automated pytest checks on every push.

The live Streamlit Cloud deployment (`app.py`) delivers this glass-box model in a calm, high-contrast Ceylon Paper & Botanical interface with blank-by-default safe inputs, real-time local additive explanations for individual triage decisions, global shape curves, and batch screening support. All live links to the app, GitHub repository, Hugging Face dataset, and DagsHub MLflow dashboard are included here for review. Thank you.
""",
    )


def build_deck(out_path: Path = OUT_PATH) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    build_slide_1(prs)
    build_slide_2(prs)
    build_slide_3(prs)
    build_slide_4(prs)
    build_slide_5(prs)
    build_slide_6(prs)
    build_slide_7(prs)
    build_slide_8(prs)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out_path)
    print(f"Saved Editorial Clinical PowerPoint Deck: {out_path} ({out_path.stat().st_size:,} bytes) | slides={len(prs.slides)}")


if __name__ == "__main__":
    build_deck()
