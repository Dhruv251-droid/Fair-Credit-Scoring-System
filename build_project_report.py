"""Generate the ~30-page DTU Project Report (.docx and .pdf) from verified pipeline outputs."""

from __future__ import annotations

import json
from pathlib import Path
import time

import docx
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
import fitz  # PyMuPDF
import numpy as np
import pandas as pd

from src.config import (
    CHECKPOINTS_DIR,
    FIGURES_DIR,
    MODEL_ORDER,
    PRIMARY_AGE_CUTOFF,
    ROOT_DIR,
    TABLES_DIR,
)

LOGO_PATH = ROOT_DIR / "assets" / "dtu_logo.png"
OUT_DOCX = ROOT_DIR / "DTU_Alternative_Credit_Scoring_Project_Report.docx"
OUT_PDF = ROOT_DIR / "DTU_Alternative_Credit_Scoring_Project_Report.pdf"

MAROON = RGBColor(0x7B, 0x1E, 0x26)
NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK_TEXT = RGBColor(0x1E, 0x1E, 0x1E)
MUTED = RGBColor(0x55, 0x55, 0x55)

MAROON_HEX = "7B1E26"
NAVY_HEX = "1B365D"
ALT_ROW_HEX = "F7F3F3"
BORDER_HEX = "C9B8B8"


def set_cell_background(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=55, bottom=55, left=85, right=85) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, border_color: str = BORDER_HEX) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{MAROON_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_number_field(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def add_bottom_border_to_paragraph(p, color_hex: str = MAROON_HEX, sz: str = "12") -> None:
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color_hex}"/></w:pBdr>'
    )
    pPr.append(pBdr)


def configure_document() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)   # A4 width
    sec.page_height = Inches(11.69) # A4 height
    sec.top_margin = Inches(0.85)
    sec.bottom_margin = Inches(0.80)
    sec.left_margin = Inches(0.90)
    sec.right_margin = Inches(0.90)
    sec.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = DARK_TEXT
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(5)

    # Header & Footer for pages 2+
    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rh = hdr.add_run("DELHI TECHNOLOGICAL UNIVERSITY  |  ELECTRONICS AND COMMUNICATION ENGINEERING")
    rh.font.name = "Calibri"
    rh.font.size = Pt(8.5)
    rh.font.color.rgb = MUTED
    add_bottom_border_to_paragraph(hdr, color_hex="D8C8C8", sz="4")

    ftr = sec.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rf1 = ftr.add_run("Alternative Credit Scoring for Gig Economy Workers Using Machine Learning   •   Page ")
    rf1.font.name = "Calibri"
    rf1.font.size = Pt(8.5)
    rf1.font.color.rgb = MUTED
    rf2 = ftr.add_run()
    rf2.font.name = "Calibri"
    rf2.font.size = Pt(8.5)
    rf2.font.color.rgb = MUTED
    add_page_number_field(rf2)
    return doc


def add_chapter_heading(doc: Document, title: str, page_break: bool = True) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = page_break
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.font.name = "Calibri"
    r.font.size = Pt(16)
    r.font.bold = True
    r.font.color.rgb = MAROON
    add_bottom_border_to_paragraph(p, color_hex=MAROON_HEX, sz="10")


def add_sec_heading(doc: Document, title: str, page_break: bool = False) -> None:
    p = doc.add_paragraph()
    if page_break:
        p.paragraph_format.page_break_before = True
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.font.name = "Calibri"
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = NAVY


def _add_formatted_runs(
    p, text: str, base_size: float | None = None, color: RGBColor = DARK_TEXT, bold: bool = False
) -> None:
    """Render inline `code` segments in crisp Consolas monospace without literal backticks."""
    parts = text.split("`")
    for idx, seg in enumerate(parts):
        if not seg:
            continue
        r = p.add_run(seg)
        if idx % 2 == 1:
            r.font.name = "Consolas"
            r.font.size = Pt((base_size - 1.0) if base_size else 9.5)
            r.font.color.rgb = NAVY
            if bold:
                r.bold = True
        else:
            if base_size:
                r.font.size = Pt(base_size)
            r.font.color.rgb = color
            if bold:
                r.bold = True


def add_para(doc: Document, text: str, bold_prefix: str | None = None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after: float = 5.0, space_before: float = 0.0) -> None:
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.color.rgb = DARK_TEXT
    _add_formatted_runs(p, text)


def add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
    _add_formatted_runs(p, text)


def add_callout_box(doc: Document, title: str, text: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.4)
    set_cell_background(cell, ALT_ROW_HEX)
    set_cell_margins(cell, top=90, bottom=90, left=140, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{MAROON_HEX}"/>'
            f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
            f'</w:tcBorders>'
        )
    )
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    rt = p.add_run(title + "\n")
    rt.bold = True
    rt.font.size = Pt(10)
    rt.font.color.rgb = MAROON
    _add_formatted_runs(p, text, base_size=9.5, color=DARK_TEXT)


def add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    caption: str,
    col_widths: list[float] | None = None,
    font_size: float = 8.5,
    header_hex: str = MAROON_HEX,
    keep_together: bool = False,
) -> None:
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(6)
    cap.paragraph_format.space_after = Pt(3)
    cap.paragraph_format.keep_with_next = True
    rc = cap.add_run(caption)
    rc.bold = True
    rc.font.size = Pt(9.5)
    rc.font.color.rgb = NAVY

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        if col_widths:
            cell.width = Inches(col_widths[j])
        set_cell_background(cell, header_hex)
        set_cell_margins(cell, top=55, bottom=55, left=60, right=60)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(h)
        run.bold = True
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        bg = ALT_ROW_HEX if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            if col_widths:
                cell.width = Inches(col_widths[j])
            set_cell_background(cell, bg)
            set_cell_margins(cell, top=45, bottom=45, left=60, right=60)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            if keep_together and i < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, str(val), base_size=font_size, color=DARK_TEXT, bold=(j == 0))


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.1) -> None:
    if not img_path.exists():
        add_callout_box(doc, "Missing Figure Notice", f"Expected figure not found at {img_path}")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(width_in))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(6)
    rc = cp.add_run(caption)
    rc.bold = True
    rc.font.size = Pt(9)
    rc.font.color.rgb = NAVY


def build_report() -> None:
    # Load all generated verified artifacts
    ds_sum = json.loads((CHECKPOINTS_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
    env_meta = json.loads((CHECKPOINTS_DIR / "environment_metadata.json").read_text(encoding="utf-8"))

    t02 = pd.read_csv(TABLES_DIR / "table02_predictive_calibration.csv")
    t04 = pd.read_csv(TABLES_DIR / "table04_timing.csv")
    t05 = pd.read_csv(TABLES_DIR / "table05_fairness_heldout.csv")
    t06 = pd.read_csv(TABLES_DIR / "table06_protected_group_composition.csv")
    t09 = pd.read_csv(TABLES_DIR / "table09_shap_complexity.csv")
    t11 = pd.read_csv(TABLES_DIR / "table11_mcda_balanced_ranks.csv")
    t13 = pd.read_csv(TABLES_DIR / "table13_mcda_rank1_frequencies.csv")
    t14 = pd.read_csv(TABLES_DIR / "table14_threshold_mcda_leaders.csv")
    t15 = pd.read_csv(TABLES_DIR / "table15_criterion_correlations.csv")
    t16 = pd.read_csv(TABLES_DIR / "table16_reduced8_sensitivity.csv")
    scen_df = pd.read_csv(TABLES_DIR / "mcda_all_scenarios_ranks.csv")
    prom_df = pd.read_csv(TABLES_DIR / "promethee_sensitivity.csv")
    boot_df = pd.read_csv(TABLES_DIR / "bootstrap_fairness_ci_2000.csv")
    shap_shares = pd.read_csv(TABLES_DIR / "shap_global_importance_shares.csv", index_col=0)
    age_cut = pd.read_csv(TABLES_DIR / "age_cutoff_sensitivity.csv")

    has_t03 = (TABLES_DIR / "table03_repeated_cv.csv").exists()
    has_cv_mcda = (TABLES_DIR / "cv_split_mcda_summary.csv").exists()
    has_t07 = (TABLES_DIR / "table07_xgb_gender_ablation.csv").exists()
    has_t08 = (TABLES_DIR / "table08_repeated_cv_no_protected.csv").exists()
    has_abl10 = (TABLES_DIR / "ablation_all10_heldout_mcda.csv").exists()
    has_proxy = (TABLES_DIR / "proxy_analysis_gender.csv").exists()

    doc = configure_document()

    # =========================================================================
    # PAGE 1: COVER PAGE
    # =========================================================================
    p_top = doc.add_paragraph()
    p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_top.paragraph_format.space_before = Pt(18)
    p_top.paragraph_format.space_after = Pt(14)
    if LOGO_PATH.exists():
        p_top.add_run().add_picture(str(LOGO_PATH), width=Inches(1.65))

    for txt, sz, col, sp in [
        ("DELHI TECHNOLOGICAL UNIVERSITY", 16, MAROON, 4),
        ("DEPARTMENT OF ELECTRONICS AND COMMUNICATION ENGINEERING", 12, NAVY, 4),
        ("PROJECT REPORT", 13, DARK_TEXT, 18),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(sp)
        r = p.add_run(txt)
        r.bold = True
        r.font.size = Pt(sz)
        r.font.color.rgb = col

    pt = doc.add_paragraph()
    pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pt.paragraph_format.space_before = Pt(8)
    pt.paragraph_format.space_after = Pt(18)
    rt = pt.add_run("Alternative Credit Scoring for Gig Economy Workers\nUsing Machine Learning")
    rt.bold = True
    rt.font.size = Pt(21)
    rt.font.color.rgb = DARK_TEXT
    add_bottom_border_to_paragraph(pt, color_hex=MAROON_HEX, sz="18")

    for txt, bld, sz, col, sp in [
        ("Submitted in partial fulfilment of the requirements for the B.Tech. Project", False, 11, MUTED, 16),
        ("Submitted by", True, 11, MAROON, 6),
        ("Dhruv Rai  (23/EC/071)", False, 11.5, DARK_TEXT, 3),
        ("Divyanshu Kumar Meena  (23/EC/074)", False, 11.5, DARK_TEXT, 3),
        ("Gaurang  (23/EC/078)", False, 11.5, DARK_TEXT, 18),
        ("Under the guidance of", False, 11, MUTED, 4),
        ("Dr. Rohit Kumar", True, 13, MAROON, 3),
        ("Professor, Department of Electronics and Communication Engineering", False, 11, DARK_TEXT, 26),
        ("Delhi Technological University, Shahbad Daulatpur, Delhi – 110042, India", False, 10.5, MUTED, 2),
        ("2026", True, 11.5, NAVY, 0),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(sp)
        r = p.add_run(txt)
        r.bold = bld
        r.font.size = Pt(sz)
        r.font.color.rgb = col

    # =========================================================================
    # PAGE 2: CERTIFICATE
    # =========================================================================
    add_chapter_heading(doc, "Certificate", page_break=True)
    add_para(
        doc,
        "This is to certify that the project report entitled \"Alternative Credit Scoring for Gig Economy Workers Using Machine Learning\" is a bonafide record of work carried out by Dhruv Rai (23/EC/071), Divyanshu Kumar Meena (23/EC/074), and Gaurang (23/EC/078), undergraduate students in the Department of Electronics and Communication Engineering, Delhi Technological University, Delhi, under my supervision and guidance during the academic year 2026.",
    )
    add_para(
        doc,
        "The report documents the motivation grounded in Indian alternative credit scoring, a critical synthesis of machine-learning credit risk literature, the complete implementation of an explainable and fairness-aware multi-criteria decision analysis (MCDA) model-selection framework adapted from Olabanjo et al. (IEEE Access, 2026) on a 30,000-record gig-worker behavioral and alternative financial dataset, and comprehensive robustness, calibration, SHAP explainability, and algorithmic fairness evaluations.",
    )
    for line in [
        "",
        "Project Guide: Dr. Rohit Kumar",
        "Professor, Department of Electronics and Communication Engineering",
        "Delhi Technological University, Delhi",
        "",
        "Signature of Guide: ________________________________________",
        "",
        "Date: ________________________       Department Seal: ________________________",
    ]:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(line)
        if "Dr. Rohit Kumar" in line:
            r.bold = True

    # =========================================================================
    # PAGE 3: DECLARATION
    # =========================================================================
    add_chapter_heading(doc, "Declaration", page_break=True)
    add_para(
        doc,
        "We hereby declare that the project work presented in this report entitled \"Alternative Credit Scoring for Gig Economy Workers Using Machine Learning\" has been prepared solely by the undersigned students of the Department of Electronics and Communication Engineering, Delhi Technological University. Every experimental result reported in Chapter 6 has been directly computed from our reproducible Python pipeline executed on the 30,000-record gig-worker credit scoring dataset (`gig_worker_credit_scoring_30000-v2.csv`), with strict separation between our empirical outputs and published benchmark results cited from Olabanjo et al. (2026) and related literature.",
    )
    add_para(
        doc,
        "All external sources, commercial ecosystem guides (including Airtel India's alternative credit scoring documentation), and academic publications have been duly cited and credited in the References section. Target-leaking fields identified during data auditing (`loan_approved`, `gig_credit_score`, and unique identifiers) were explicitly excluded prior to training so that reported metrics reflect genuine behavioral predictability rather than label reconstruction.",
    )
    add_styled_table(
        doc,
        headers=["Student Name", "Roll Number", "Signature"],
        rows=[
            ["Dhruv Rai", "23/EC/071", "___________________________"],
            ["Divyanshu Kumar Meena", "23/EC/074", "___________________________"],
            ["Gaurang", "23/EC/078", "___________________________"],
        ],
        caption="TABLE 0.1. Student declaration and sign-off.",
        col_widths=[2.4, 1.6, 2.3],
        font_size=9.5,
    )
    add_para(doc, "Date: ____________________________     Place: Delhi Technological University, Delhi", space_after=6)

    # =========================================================================
    # PAGE 4: ACKNOWLEDGEMENT
    # =========================================================================
    add_chapter_heading(doc, "Acknowledgement", page_break=True)
    add_para(
        doc,
        "We express our deepest gratitude to Dr. Rohit Kumar, Professor, Department of Electronics and Communication Engineering, Delhi Technological University, for his invaluable mentorship, technical critique, and constant encouragement throughout this project. His guidance pushed us beyond basic single-classifier accuracy comparisons toward rigorous data-leakage auditing, standardized explainability, demographic fairness testing, and multi-criteria decision modeling.",
    )
    add_para(
        doc,
        "We also thank the faculty and staff of the Department of Electronics and Communication Engineering at Delhi Technological University for providing the academic foundation and computational environment necessary to carry out this work. We acknowledge the contributions of the open research community, notably Olabanjo, Owunwanne, and Idemudia (2026) whose IEEE Access MCDA framework served as our primary methodological baseline; Hashi (2025) for FinGig-CreditNet's gig-economy framing; Airtel Finance (2026) for contextualizing India's alternative credit-scoring landscape; and the authors of the foundational XGBoost, SHAP, and algorithmic fairness studies cited herein.",
    )
    add_para(
        doc,
        "Finally, we thank our peers and families for their support during extensive experimentation, repeated cross-validation runs, and report preparation.",
    )

    # =========================================================================
    # PAGE 5: ABSTRACT
    # =========================================================================
    add_chapter_heading(doc, "Abstract", page_break=True)
    add_para(
        doc,
        "Access to formal institutional credit remains severely restricted for India's rapidly expanding gig-economy workforce—app-based delivery partners, ride-hailing drivers, and freelance micro-workers—whose earnings are recurring yet structurally irregular and unsupported by conventional monthly salary slips. As highlighted by Indian fintech and telecom initiatives such as Airtel Finance's alternative credit scoring model, thin-file and new-to-credit (NTC) borrowers generate rich alternative behavioral footprints across digital payments (UPI), telecom bill regularity, and platform work consistency. However, selecting a credit-scoring classifier purely on predictive accuracy or ROC-AUC neglects demographic fairness across protected attributes, post-hoc explanation complexity, probability calibration, and deployment compute cost.",
    )
    add_para(
        doc,
        "In this project, we adapt and execute the full explainable, fairness-aware Multi-Criteria Decision Analysis (MCDA) framework of Olabanjo, Owunwanne, and Idemudia (IEEE Access, 2026) on a 30,000-observation gig-worker credit scoring dataset (`gig_worker_credit_scoring_30000-v2.csv`; 8,339 defaults [27.80%], 21,661 non-defaults [72.20%]). After rigorous leakage auditing—removing unique identifiers, deterministic credit-score leaks (`gig_credit_score`, `loan_approved`), and exact duplicates—75 clean behavioral, financial, telecom, social, and demographic predictors are evaluated under a zero-leakage stratified 80:20 partition (`24,000` train / `6,000` test) across ten fixed classifier configurations: Logistic Regression (LR), Decision Tree (DT), Random Forest (RF), Extra Trees (ET), Gradient Boosting (GB), Histogram Gradient Boosting (HGB), XGBoost (XGB), LightGBM (LGBM), Support Vector Machine (SVM), and Multilayer Perceptron (MLP).",
    )
    add_para(
        doc,
        "Models are evaluated jointly across 14 MCDA criteria covering four predictive benefits (Accuracy, F1, ROC-AUC, PR-AUC), six non-redundant fairness cost disparities (demographic parity, equal opportunity, and false-positive-rate gaps across gender and age), two standardized model-agnostic SHAP PermutationExplainer complexity metrics (K90 and normalized SHAP entropy H_SHAP), and two computational efficiency costs (median training seconds and per-observation inference milliseconds), while Brier score and Expected Calibration Error (ECE) serve as external probability-quality diagnostics. Four complementary MCDA formulations—WSM, TOPSIS, VIKOR, and PROMETHEE II—are aggregated via arithmetic mean rank and verified with Borda scoring.",
    )
    lr_row = t02.set_index("Model").loc["LR"]
    hgb_row = t02.set_index("Model").loc["HGB"]
    lgbm_row = t02.set_index("Model").loc["LGBM"]
    gb_row = t02.set_index("Model").loc["GB"]
    mc_top = t13.iloc[0]
    add_para(
        doc,
        f"Under the primary balanced configuration at threshold tau = 0.50, Logistic Regression (LR) achieves Consensus Rank #1 (Mean Rank = 1.25: Rank 1 in WSM, VIKOR, and PROMETHEE II; Rank 2 in TOPSIS), delivering the highest Accuracy ({lr_row['Accuracy']:.4f}), F1 ({lr_row['F1']:.4f}), ROC-AUC ({lr_row['ROC_AUC']:.4f}), PR-AUC ({lr_row['PR_AUC']:.4f}), best calibration (Brier = {lr_row['Brier']:.4f}, ECE = {lr_row['ECE']:.4f}), and fastest training (0.700 s), outperforming the single Decision Tree baseline by +23.83 percentage points in ROC-AUC and +40.61 percentage points in PR-AUC, and exceeding the baseline paper's UCI Credit Card ROC-AUC ceiling (0.7808) by +13.98 percentage points. HGB ({hgb_row['ROC_AUC']:.4f} AUC), LGBM ({lgbm_row['ROC_AUC']:.4f} AUC), and GB ({gb_row['ROC_AUC']:.4f} AUC, most compact SHAP complexity K90 = 17, H_SHAP = 0.6885) place Ranks 2, 3, and 4. Across 10,000 Dirichlet Monte Carlo weight draws, LGBM attains the highest rank-1 acceptability ({mc_top['Consensus']*100:.2f}%), while threshold propagation confirms policy dependence (GB leads at tau = 0.30, HGB at 0.40, and LR at 0.50–0.70). Global SHAP attributions identify delivery rating, UPI success/failure rate, total deliveries, and telecom bill regularity as primary default drivers.",
    )

    # =========================================================================
    # PAGE 6: CONTENTS & LIST OF FIGURES / TABLES
    # =========================================================================
    add_chapter_heading(doc, "Table of Contents", page_break=True)
    toc_rows = [
        ["Front Matter", "Certificate; Declaration; Acknowledgement; Abstract; Contents; Abbreviations", "Pages 2–7"],
        ["Chapter 1", "Introduction: Indian Gig Workforce, Airtel Alternative Scoring & Project Evolution", "Pages 8–9"],
        ["Chapter 2", "Literature Review: Credit ML, Gig Inclusion, XAI, Fairness & MCDA Baseline", "Pages 10–12"],
        ["Chapter 3", "Problem Definition, Research Questions & Project Objectives", "Page 13"],
        ["Chapter 4", "Proposed System Architecture, Classifiers, SHAP & MCDA Formulations", "Pages 14–15"],
        ["Chapter 5", "Dataset Audit, Leakage Removal & Exploratory Output Analysis (Figs. 1–3)", "Pages 16–17"],
        ["Chapter 6", "Experimental Results, Baseline Comparison & Robustness Analysis (Figs. 4–10)", "Pages 18–26"],
        ["Chapter 7", "Algorithmic Fairness Governance & Indian Regulatory Deployment", "Page 27"],
        ["Chapter 8", "Limitations & Future Work (Including CIBIL Validation Roadmap)", "Page 28"],
        ["Chapter 9", "Conclusion", "Page 29"],
        ["References", "IEEE Bibliography & Reproducibility Appendix", "Page 30"],
    ]
    add_styled_table(doc, ["Section", "Topics Covered", "Location"], toc_rows, "TABLE 0.2. Report chapter roadmap.", [1.2, 4.1, 1.0], 9.0)

    add_sec_heading(doc, "List of Figures and Tables")
    add_bullet(doc, "Figure 1 (EDA Output 1): ", "Target distribution (default_flag = 1 vs. 0) across 30,000 gig workers (fig02_target_distribution.png).")
    add_bullet(doc, "Figure 2 (EDA Output 2): ", "Distributions of key gig-delivery, UPI, telecom, and demographic features (fig03_eda_distributions.png).")
    add_bullet(doc, "Figure 3 (EDA Output 3): ", "Pearson correlation structure among numeric predictors and default_flag (fig04_correlation_matrix.png).")
    add_bullet(doc, "Figures 4 & 5: ", "Predictive discrimination, calibration (Brier/ECE & reliability curves), and compute latency (fig05, fig05b).")
    add_bullet(doc, "Figure 6: ", "Gender and age fairness heatmaps, protected-attribute ablation, and proxy associations (fig06).")
    add_bullet(doc, "Figure 7: ", "Standardized SHAP PermutationExplainer complexity (K90, H_SHAP) and top-15 global drivers (fig07).")
    add_bullet(doc, "Figures 8–10: ", "Threshold MCDA rank trajectories (fig08), threshold/age-cutoff sensitivity (fig09), and 10,000-draw Dirichlet rank acceptability (fig10).")
    add_bullet(doc, "Tables 1–16: ", "Model specifications, predictive & calibration metrics, repeated CV, timing, fairness, bootstrap CIs, ablation, SHAP complexity, 14-criterion MCDA matrix, balanced & scenario ranks, Monte Carlo frequencies, threshold leaders, criterion correlations, and reduced 8-criterion checks.")

    # =========================================================================
    # PAGE 7: ABBREVIATIONS & NOTATION
    # =========================================================================
    add_chapter_heading(doc, "Abbreviations and Mathematical Notation", page_break=True)
    abbr_rows = [
        ["AUC / ROC-AUC", "Area Under the Receiver Operating Characteristic Curve (threshold-independent discrimination)"],
        ["PR-AUC", "Area Under the Precision-Recall Curve (sensitive to minority default class precision)"],
        ["Brier / ECE", "Brier Score (mean squared probability error) / Expected Calibration Error (10 uniform bins)"],
        ["DP / EO / FPR / EOD", "Demographic Parity, Equal Opportunity (TPR gap), False-Positive-Rate disparity, Equalized Odds"],
        ["SHAP / K90 / H_SHAP", "SHapley Additive exPlanations; features for 90% attribution; normalized SHAP entropy"],
        ["MCDA", "Multi-Criteria Decision Analysis integrating benefits and cost dimensions simultaneously"],
        ["WSM / TOPSIS", "Weighted Sum Model / Technique for Order Preference by Similarity to Ideal Solution"],
        ["VIKOR / PROMETHEE II", "Compromise Ranking (VlseKriterijumska Optimizacija) / Pairwise Outranking Net Flow"],
        ["NTC / CIBIL / NBFC", "New-to-Credit / Credit Information Bureau (India) Limited / Non-Banking Financial Company"],
        ["UPI / DPDP / RBI", "Unified Payments Interface / Digital Personal Data Protection Act / Reserve Bank of India"],
        ["DTU / ECE", "Delhi Technological University / Department of Electronics and Communication Engineering"],
    ]
    add_styled_table(doc, ["Term / Symbol", "Definition"], abbr_rows, "TABLE 0.3. Standard technical abbreviations and MCDA notation.", [1.8, 4.5], 9.0)
    add_para(
        doc,
        "Notation Conventions: Let x_i denote the 75-dimensional clean predictor vector for gig worker i, Y_i in {0, 1} the binary default flag (1 = default, 0 = non-default), p_hat_i = P(Y_i = 1 | x_i) the estimated probability of default, and tau in {0.30, 0.40, 0.50, 0.60, 0.70} the classification threshold yielding Y_hat_i = I(p_hat_i >= tau). Signed demographic disparities D_DP, D_EO, and D_FPR preserve direction across subgroups, whereas absolute magnitudes Delta_DP = |D_DP|, Delta_EO = |D_EO|, and Delta_FPR = |D_FPR| enter the 14-criterion MCDA matrix as cost criteria alongside K90, H_SHAP, T_train (seconds), and T_infer (ms/observation).",
    )

    # =========================================================================
    # PAGES 8-10: CHAPTER 1 — INTRODUCTION
    # =========================================================================
    add_chapter_heading(doc, "Chapter 1: Introduction", page_break=True)
    add_sec_heading(doc, "1.1 India's Gig Workforce and the Thin-File Credit Gap")
    add_para(
        doc,
        "Credit scoring underpins consumer and micro-enterprise lending by estimating the probability that an applicant will fulfill future repayment obligations [1], [2]. Across India's fast-growing digital economy, millions of gig-economy workers—hyperlocal delivery partners on food and quick-commerce platforms, app-based cab drivers, and independent service workers—generate real, recurring economic value. Yet their income arrives through irregular weekly payouts, incentive bonuses, and piece-rate commissions rather than fixed monthly payroll deposits. Conventional bureau underwriting frameworks (such as CIBIL, Experian, or CRIF) rely heavily on multi-year formal loan repayment histories, credit-card utilization, and salaried employer verification. Consequently, creditworthy gig workers with volatile month-to-month cash flows ($4,000 one month, $1,500 the next, as highlighted in our midterm problem framing) are systematically classified as \"credit invisible,\" thin-file, or high-risk by default.",
    )
    add_para(
        doc,
        "Excluding productive gig workers from regulated credit creates severe socioeconomic friction: drivers and riders struggle to finance electric two-wheelers, smartphone upgrades, fuel working capital, or household medical emergencies, pushing them toward informal lenders charging punitive interest rates. Addressing this gap requires moving beyond rigid salary slips toward alternative behavioral and digital cash-flow underwriting—while safeguarding transparency, calibration, and demographic fairness.",
    )

    add_sec_heading(doc, "1.2 Airtel India's Alternative Credit Scoring Context")
    add_para(
        doc,
        "The practical problem statement for this project draws directly from India's emerging alternative credit-scoring ecosystem exemplified by Airtel Finance's \"Alternative Credit Scoring in India: Complete Guide\" (2026) [5]. As Airtel documents, traditional credit scores leave millions of New-to-Credit (NTC) Indians and informal/gig workers invisible to mainstream banks despite active participation in digital ecosystems. Under consent-based digital lending workflows in India, telecom operators, payment banks, and fintech NBFCs bridge this blind spot using non-traditional behavioral telemetry:",
    )
    add_bullet(doc, "Telecom & Utility Payment Discipline: ", "Consistency of prepaid mobile recharges, postpaid telecom bill on-time ratios, auto-debit enrollment, account tenure, and utility settlements act as verifiable proxies for recurring financial obligation management [5].")
    add_bullet(doc, "UPI & Digital Cash-Flow Footprints: ", "Unified Payments Interface (UPI) transaction frequency, total monthly volume, success vs. failure ratios, essential vs. discretionary spending balance, and bank SMS alerts provide granular real-time liquidity signals unavailable in quarterly bureau snapshots [5].")
    add_bullet(doc, "Platform Work & Operational Reliability: ", "For gig workers specifically, delivery completion volume, customer rating stability, adverse-weather resilience, and active tenure reflect work ethic and earning stability across platform environments [6].")
    add_para(
        doc,
        "Airtel further emphasizes that Indian lenders increasingly favor hybrid AI/ML pipelines governed by explicit user consent and India's Digital Personal Data Protection (DPDP) requirements, where speed of approval must be balanced against algorithmic bias checks and explainable adverse decisions [5]. Crucially, while Airtel provides commercial ecosystem motivation, this student project builds an independent, open, reproducible evaluation pipeline rather than claiming access to proprietary Airtel subscriber records.",
    )

    add_sec_heading(doc, "1.3 Evolution from Synopsis to Complete Multi-Criteria Baseline")
    add_para(
        doc,
        "During the project synopsis and midterm presentation phases, the team conducted an exploratory study using two public proxy datasets—Zomato Delivery Operations Analytics and Home Credit Default Risk—to formulate per-agent behavioral features (delivery consistency, rating spread, and adverse-weather performance) alongside Random Forest, XGBoost, and SHAP interpretability. That preliminary phase exposed two critical methodological constraints: (1) synthesizing rule-based proxy risk labels risks circular evaluation where a classifier merely recovers its own labeling heuristic, and (2) comparing only two tree ensembles on accuracy/ROC-AUC omits calibration, demographic fairness across gender and age, standardized explanation complexity, and operational inference cost.",
    )
    add_para(
        doc,
        "To resolve both constraints, this final project adopts the complete experimental and decision-analytic methodology of Olabanjo, Owunwanne, and Idemudia (IEEE Access, 2026) [8]—our primary methodological and comparative baseline—and executes all ten stages on a unified 30,000-record Gig Worker Credit Scoring dataset (`gig_worker_credit_scoring_30000-v2.csv`) uniting gig delivery metrics, UPI digital payments, telecom habits, social footprints, and demographic attributes (`gender`, `age`) with binary default outcomes (`default_flag`).",
    )

    add_sec_heading(doc, "1.4 Core Project Contributions and Report Organization")
    add_bullet(doc, "Leakage-Safe Behavioral Modeling: ", "Audited 82 raw fields, removed target-leaking scores (`gig_credit_score`, `loan_approved`) and identifiers, consolidated inconsistent categorical codes, and benchmarked all 10 Table 1 classifier families under strict pipeline isolation.")
    add_bullet(doc, "Full 14-Criterion MCDA Implementation: ", "Executed WSM, TOPSIS, VIKOR, and PROMETHEE II (plus usual/threshold preference checks), arithmetic consensus and Borda verification, 5 decision-priority scenarios, and 10,000 Dirichlet Monte Carlo weight simulations.")
    add_bullet(doc, "Rigorous Statistical & Fairness Auditing: ", "Evaluated gender and age disparities using 2,000-resample stratified bootstrap CIs, repeated 5-fold × 10-repeat cross-validation, protected-attribute ablation, and quantitative proxy correlation/mutual-information testing.")
    add_bullet(doc, "Standardized Explainability & Policy Sensitivity: ", "Applied a unified model-agnostic SHAP PermutationExplainer across all 10 models in positive-class probability space, quantifying K90 and normalized SHAP entropy while propagating operating thresholds (0.30–0.70) and age cutoffs (26–35) through the complete MCDA.")

    # =========================================================================
    # PAGES 11-14: CHAPTER 2 — LITERATURE REVIEW
    # =========================================================================
    add_chapter_heading(doc, "Chapter 2: Literature Review", page_break=True)
    add_sec_heading(doc, "2.1 Systematic Surveys and Gradient-Boosted Credit Scoring")
    add_para(
        doc,
        "Modern credit scoring has evolved from statistical discriminant analysis and hand-crafted logistic scorecards toward flexible ensemble and neural architectures capable of capturing nonlinear interactions among repayment behavior and credit exposure [1], [2]. Comprehensive systematic literature reviews by Bhatore, Mohan, and Reddy (2020) [1] and Ayari, Guetari, and Kraiem (2025) [2] confirm that ensemble learning and gradient boosting consistently achieve top predictive discrimination across consumer and retail lending benchmarks, while highlighting unresolved deployment challenges in data quality, class imbalance, model interpretability, algorithmic fairness, and regulatory accountability.",
    )
    add_para(
        doc,
        "Multiple focused IEEE studies establish gradient-boosted trees—especially XGBoost—as high-performing baselines for personal credit evaluation. Li et al. (2020) [3] demonstrated on Lending Club peer-to-peer loan data that XGBoost captures nonlinear debt-to-income and credit-history interactions that linear Logistic Regression misses. Building on big-data scalability, Hindistan et al. (2019) [9] validated distributed ML credit classification pipelines using alternative behavioral features. Recognizing that default hyperparameters rarely optimize probability calibration or minority-class F1, Lakra, Jena, and Mishra (2025) [4] introduced Weighted Cognitive Avoidance Particle Swarm Optimization (PSO) for tuning XGBoost on credit scoring datasets, confirming that hyperparameter settings materially alter model rankings—a finding directly motivating Olabanjo et al.'s explicit scoping of rankings to fixed configurations rather than universal algorithm families.",
    )

    add_sec_heading(doc, "2.2 Alternative Data, Gig Economy Inclusion, and Emerging Markets")
    add_para(
        doc,
        "A rich stream of recent literature investigates how non-bank alternative data expands financial access for thin-file borrowers globally and in India:",
    )
    add_bullet(doc, "Airtel Finance India Guide (2026) [5]: ", "Documents how Indian telecom and digital payment ecosystems evaluate NTC and gig workers through mobile recharge consistency, utility payments, UPI cash-flows, and consent-backed digital footprints, lowering informal borrowing dependence while warning of privacy and algorithmic bias risks.")
    add_bullet(doc, "Hashi (2025) — FinGig-CreditNet [6]: ", "Proposed a three-layer framework (data integration, hybrid graph-ensemble learning, and governance) tailored to gig workers' multi-platform income volatility. On a synthesized multi-platform dataset, FinGig-CreditNet reported 87.4% AUC versus 82.1% for LightGBM along with reduced fairness gaps and portable worker scores. However, its reliance on synthetic SDV-generated data motivated our project's focus on real-structure tabular behavioral evaluation and transparent tree/linear benchmarking.")
    add_bullet(doc, "Kazimoto et al. (2024) — Tausi Framework [10]: ", "Demonstrated in African microlending that household utility bills, mobile transactions, and social interactions enable real-time scoring for first-time thin-file borrowers lacking bank collateral.")
    add_bullet(doc, "Machikape & Oluwadele (2024/2025) [11]: ", "Reviewed ethical dimensions of alternative scoring via Gradient Boosted Trees and LightGBM, concluding that online/e-commerce/telecom data strongly predicts repayment yet introduces severe surveillance and privacy trade-offs requiring strict data minimization.")
    add_bullet(doc, "Malatji & Iyer (2024) [12] & Adam et al. (2025) [13]: ", "Examined AI-plus-blockchain digital identity for informal workers in developing regions (Malatji & Iyer) and regulatory fragmentation in Indonesian alternative scoring (Adam et al.), concluding that without clear legal validation and cost-effective architectures, decentralized identity remains expensive for micro-lenders.")

    add_sec_heading(doc, "2.3 Explainable AI (XAI) and Algorithmic Fairness in Credit Risk")
    add_para(
        doc,
        "Predictive accuracy alone cannot satisfy financial regulators or borrowers facing adverse credit denials. Alblooshi et al. (2024) [7] paired XGBoost with post-hoc XAI techniques (SHAP and LIME) to deliver instance-level reason codes explaining why individual applicants were flagged high risk. Bussmann et al. (2021) [14] similarly demonstrated that Shapley attributions translate complex tree-ensemble risk signals into auditable financial drivers. Yet explainability and fairness are tightly coupled rather than independent: Chen, Giudici, Liu, and Raffinetti (2024) [15] introduced Shapley-Lorenz diagnostics showing that fairness evaluations shift across explanatory variable subsets, while Kozodoi, Jacob, and Lessmann (2022) [16] proved empirically that statistical fairness definitions (demographic parity, equal opportunity, equalized odds) conflict and impose measurable profit-accuracy trade-offs.",
    )
    add_para(
        doc,
        "Recent fairness critiques sharpen this warning. Andrae (2025) [17] noted that daily behavioral habits—even when predictive—can embed socioeconomic or demographic disparities, while Abbas (2025) [18] showed through an information-theoretic lens that even highly accurate models remain perceived as unfair without transparent explanations and multi-stage bias checks, because correlated proxy features transmit protected-group signals even after sensitive attributes are dropped.",
    )

    add_sec_heading(doc, "2.4 Main Baseline Framework: Olabanjo, Owunwanne, and Idemudia (2026)")
    add_para(
        doc,
        "Olabanjo et al. (IEEE Access, Vol. 14, 2026) [8] unify these fragmented strands into a single transparent 10-stage Multi-Criteria Decision Analysis (MCDA) model-selection protocol. On the UCI Default of Credit Card Clients dataset (n = 30,000; 22.12% default), they evaluate ten fixed configurations (LR, DT, RF, ET, GB, HGB, XGB, LGBM, SVM, MLP) across 14 criteria spanning predictive quality, sex and age fairness, standardized PermutationExplainer SHAP complexity (K90, H_SHAP), and repeated training/inference timing, keeping Brier score and ECE as external calibration diagnostics. Under balanced weights at threshold tau = 0.50, Gradient Boosting (GB) placed 1st across WSM, TOPSIS, VIKOR, and PROMETHEE II, whereas threshold sensitivity shifted the leader to LR at tau = 0.30 and HGB at tau = 0.70, and 10,000 Dirichlet draws gave GB a 53.80% rank-1 frequency. Crucially, removing SEX and AGE did not eliminate disparities due to modest proxy associations. Our project adopts this exact framework as its main baseline and investigates how model rankings, fairness trade-offs, and explanation complexity transform on Indian gig-worker alternative credit data.",
    )

    lit_rows = [
        ["Olabanjo et al. (2026) [8]", "10 ML models + 14-criterion MCDA + SHAP + fairness", "UCI Credit Card (30k)", "Main Baseline: GB #1 at tau=0.50; threshold & weight sensitive"],
        ["Airtel Finance (2026) [5]", "Telecom, UPI & utility alternative data guide", "Indian NTC / gig ecosystem", "Problem statement framing; DPDP consent & bias warnings"],
        ["Hashi (2025) [6]", "FinGig-CreditNet hybrid graph-ensemble", "Synthetic SDV gig data", "87.4% vs 82.1% LGBM AUC; portable cross-platform score"],
        ["Li et al. (2020) [3]", "XGBoost personal credit scoring", "Lending Club dataset", "XGBoost beats LR & trees on nonlinear credit features"],
        ["Lakra et al. (2025) [4]", "PSO-tuned XGBoost optimization", "Credit benchmark sets", "Shows hyperparameter sensitivity in credit risk"],
        ["Alblooshi et al. (2024) [7]", "XGBoost + SHAP/LIME transparency", "Retail credit dataset", "Instance-level XAI for regulated adverse-action notice"],
        ["Hindistan et al. (2019) [9]", "Big-data alternative credit ML", "Distributed alternative logs", "Scalable ML ingestion for non-traditional signals"],
        ["Machikape & Oluwadele (2024) [11]", "GBDT/LGBM alternative scoring review", "Meta-analysis", "High predictive lift vs. digital surveillance privacy risks"],
        ["Kazimoto et al. (2024) [10]", "Tausi AI micro-lending framework", "Utility/social informal data", "First-time credit access for thin-file borrowers"],
        ["Andrae (2025) [17] & Abbas (2025) [18]", "Bias & information-theoretic pipeline audit", "Fairness theory & audits", "Fairness-through-unawareness fails under proxy features"],
        ["Malatji & Iyer (2024) [12] & Adam et al. (2025) [13]", "AI+blockchain identity; emerging laws", "South Africa / Indonesia", "High blockchain cost & regulatory validation gaps"],
    ]
    add_styled_table(doc, ["Study", "Method / Focus", "Data Context", "Role in This DTU Project"], lit_rows, "TABLE 2.1. Comparative synthesis of cited literature.", [1.5, 1.8, 1.3, 1.7], 8.0)

    # =========================================================================
    # PAGES 15-16: CHAPTER 3 — PROBLEM DEFINITION & OBJECTIVES
    # =========================================================================
    add_chapter_heading(doc, "Chapter 3: Problem Definition and Objectives", page_break=True)
    add_sec_heading(doc, "3.1 Formal Problem Statement")
    add_para(
        doc,
        "Drawing from Airtel India's alternative credit-scoring framework [5] and the credit-invisibility gap facing India's gig workforce, the problem addressed in this project is two-fold: (1) Can non-traditional behavioral telemetry—specifically gig-delivery volume and rating stability, UPI digital cash-flow patterns, telecom recharge/bill regularity, and communication stability—reliably predict credit default risk for workers lacking conventional salaried histories? and (2) When competing classifiers are evaluated simultaneously across predictive discrimination, demographic fairness across gender and age, post-hoc explanation complexity, and operational latency using Multi-Criteria Decision Analysis (MCDA) [8], does multi-criteria selection overturn naive accuracy-only choices, and how sensitive is the preferred model to operating thresholds and stakeholder weight preferences?",
    )

    add_sec_heading(doc, "3.2 Research Questions")
    add_bullet(doc, "RQ1 (Alternative Behavioral Predictability & Leakage Control): ", "After removing target-derived credit scores (`gig_credit_score`, `loan_approved`) and identifiers, how accurately and cleanly calibrated can 10 heterogeneous ML configurations predict `default_flag` from gig-delivery, UPI, and telecom behavioral signals?")
    add_bullet(doc, "RQ2 (Demographic Fairness & Proxy Persistence): ", "Do classifiers exhibit disparities in Demographic Parity, Equal Opportunity, or False-Positive Rate across gender (`Female` vs. `Male`, plus `Non Binary` audit) and age (`Age >= 30` vs. `< 30`), and does removing protected attributes eliminate disparities or leave residual proxy pathways?")
    add_bullet(doc, "RQ3 (Standardized Explainability & Operational Cost): ", "Under a shared model-agnostic SHAP PermutationExplainer in positive-class probability space, which classifiers concentrate risk attribution across fewer features (lower K90 and H_SHAP), and what financial/behavioral features drive default predictions?")
    add_bullet(doc, "RQ4 (Multi-Criteria Model Selection & Sensitivity): ", "How do WSM, TOPSIS, VIKOR, and PROMETHEE II rank the 10 models relative to Olabanjo et al.'s (2026) UCI baseline, and how sensitive is the consensus winner to weighting scenarios, 10,000 Dirichlet Monte Carlo draws, operating thresholds (0.30–0.70), and criterion reduction?")

    add_sec_heading(doc, "3.3 Project Objectives and Verification Matrix")
    obj_rows = [
        ["1. Literature & India Framing", "Synthesize IEEE credit ML, XAI, fairness, FinGig-CreditNet, and Airtel India alternative-data practices", "Ch. 2 synthesis & Table 2.1"],
        ["2. Data & Leakage Audit", "Clean 30,000-row gig dataset, normalize categories, eliminate `loan_approved` & `gig_credit_score` leaks", "Zero-leakage 75-feature pipeline; Figs. 1–3"],
        ["3. Ten-Model Benchmark", "Train exact Table 1 configs (LR, DT, RF, ET, GB, HGB, XGB, LGBM, SVM, MLP) on 80:20 split + 50-split CV", "Tables 6.1–6.2; Figs. 4–5"],
        ["4. Calibration & Fairness", "Compute Brier/ECE, gender & age DP/EO/FPR/EOD, 2,000-resample bootstrap 95% CIs, & age-cutoff checks", "Tables 6.1, 6.3; Fig. 6 & Fig. 9"],
        ["5. Ablation & Proxy Audit", "Refit XGBoost without gender (50 CV splits), refit all 10 without gender/age, quantify proxy correlations/MI", "Tables 6.3b–6.3e; Fig. 6(c–e)"],
        ["6. Standardized SHAP", "Apply shared PermutationExplainer (P(Y=1|x)) to all 10 models; compute K90, H_SHAP, and top drivers", "Table 6.4; Fig. 7"],
        ["7. MCDA & Sensitivity", "Run WSM, TOPSIS, VIKOR, PROMETHEE II, Consensus/Borda, 5 scenarios, 10k Dirichlet, thresholds, & 8-crit check", "Tables 6.5–6.7; Figs. 8–10"],
    ]
    add_styled_table(doc, ["Objective", "Technical Scope", "Verified Evidence"], obj_rows, "TABLE 3.1. Alignment of project objectives with implemented deliverables.", [1.5, 3.0, 1.8], 8.5)

    # =========================================================================
    # PAGES 17-20: CHAPTER 4 — PROPOSED SYSTEM & METHODOLOGY
    # =========================================================================
    add_chapter_heading(doc, "Chapter 4: Proposed System Architecture and Methodology", page_break=True)
    add_sec_heading(doc, "4.1 Ten-Stage Experimental and Decision Pipeline")
    add_para(
        doc,
        "Following Olabanjo et al. (2026) [8] (Figure 1 of the baseline IEEE Access study), our implemented software architecture (`src/` and `run_pipeline.py`) structures model selection into a reproducible pipeline separating data preparation, predictive modeling, external probability diagnostics, fairness auditing, standardized post-hoc XAI, timing benchmarks, and multi-criteria ranking:",
    )
    pipe_rows = [
        ["Stage 1: Data & EDA", "Drop IDs & target leaks, normalize categories, stratified 80:20 split (seed=42), inspect target/feature distributions & correlations."],
        ["Stage 2: Primary Modeling", "Fit 10 fixed configurations (Table 4.2) on 24,000 training rows; evaluate on 6,000 held-out test rows; compute 2,000 bootstrap CIs & threshold/age sweeps."],
        ["Stage 3: Timing & SHAP", "Measure sequential repeated train/inference median latencies; explain all 10 models with identical SHAP PermutationExplainer (seed=42) to get K90 & H_SHAP."],
        ["Stage 4: Repeated CV", "Execute 5-fold × 10-repeat stratified CV (50 common partitions) and propagate split variability through Balanced MCDA."],
        ["Stage 5: Ablation & Proxy", "Refit XGBoost without gender (50 CV splits) and all 10 models without gender & age; compute point-biserial, Spearman, and mutual information with gender."],
        ["Stage 6: 14-Crit MCDA", "Construct 10 × 14 decision matrix; run WSM, TOPSIS, VIKOR, PROMETHEE II (linear/usual/threshold), Consensus/Borda, 5 scenarios, 10k Dirichlet MC, tau & 8-crit checks."],
        ["Stage 7: Reporting", "Render publication figures and compile verified numerical tables for regulatory governance review."],
    ]
    add_styled_table(doc, ["Pipeline Stage", "Implemented Operations"], pipe_rows, "TABLE 4.1. End-to-end implemented pipeline stages mirroring Olabanjo et al. (2026).", [1.7, 4.6], 8.5)

    add_sec_heading(doc, "4.2 Candidate Model Configurations (Baseline Table 1)")
    add_para(
        doc,
        "Consistent with Section III-E of the baseline paper [8], no test-set hyperparameter tuning was performed, so empirical rankings characterize these exact documented configurations rather than abstract algorithm families. Scale-sensitive estimators (LR, SVM, MLP) apply StandardScaler inside each training fold, whereas tree and boosting classifiers operate on raw numerical scales alongside OneHotEncoder for nominal categorical predictors:",
    )
    cfg_rows = [
        ["LR", "scikit-learn", "C=1.0; solver=lbfgs; max_iter=2000; tol=1e-4; class_weight=None; random_state=42 (Standardized)"],
        ["DT", "scikit-learn", "criterion=gini; max_depth=None; min_samples_split=2; min_samples_leaf=1; random_state=42"],
        ["RF", "scikit-learn", "n_estimators=100; criterion=gini; max_features=sqrt; bootstrap=True; n_jobs=-1; random_state=42"],
        ["ET", "scikit-learn", "n_estimators=100; criterion=gini; max_features=sqrt; bootstrap=False; n_jobs=-1; random_state=42"],
        ["GB", "scikit-learn", "n_estimators=100; learning_rate=0.1; max_depth=3; subsample=1.0; random_state=42"],
        ["HGB", "scikit-learn", "learning_rate=0.1; max_iter=100; max_leaf_nodes=31; min_samples_leaf=20; l2_reg=0.0; random_state=42"],
        ["XGB", "XGBoost 3.4.1", "random_state=42; eval_metric=logloss; n_jobs=-1; remaining defaults retained"],
        ["LGBM", "LightGBM 4.7.0", "n_estimators=100; lr=0.1; num_leaves=31; min_child_samples=20; n_jobs=-1; random_state=42"],
        ["SVM", "scikit-learn", "C=1.0; kernel=rbf; gamma=scale; probability=True; tol=1e-3; cache_size=2000 (500 in CV); random_state=42 (Standardized)"],
        ["MLP", "scikit-learn", "hidden_layer_sizes=(100,); activation=relu; solver=adam; alpha=1e-4; max_iter=500; random_state=42 (Standardized)"],
    ]
    add_styled_table(doc, ["Model", "Library", "Exact Configuration"], cfg_rows, "TABLE 4.2. Ten fixed candidate classifier configurations (adapted from Baseline Table 1).", [0.7, 1.0, 4.6], 8.0)

    add_sec_heading(doc, "4.3 Predictive, Calibration, Fairness, and SHAP Complexity Formulations")
    add_para(
        doc,
        "Predictive & Calibration Diagnostics: Four primary indicators—Accuracy, F1-score, ROC-AUC, and PR-AUC—enter the MCDA matrix as benefit criteria, while Precision and Recall are tracked descriptively. Probability calibration is evaluated externally via the Brier score, Brier = (1/n) * sum_i (p_hat_i - Y_i)^2, and 10-bin Expected Calibration Error, ECE = sum_{m=1}^{10} (|B_m|/n) * |acc(B_m) - conf(B_m)|, avoiding double-counting correlated predictive criteria inside MCDA [8].",
    )
    add_para(
        doc,
        "Demographic Fairness & Bootstrap Uncertainty: Following Eqs. (5)–(11) of the baseline paper, for binary subgroup membership A in {a, b} (Female vs. Male for gender; Age >= 30 vs. < 30 for primary age split), signed and absolute disparities are defined as: D_DP = P(Y_hat=1|b) - P(Y_hat=1|a), Delta_DP = |D_DP|; D_EO = P(Y_hat=1|Y=1,b) - P(Y_hat=1|Y=1,a), Delta_EO = |D_EO|; and D_FPR = P(Y_hat=1|Y=0,b) - P(Y_hat=1|Y=0,a), Delta_FPR = |D_FPR|. Equalized-odds disparity Delta_EOD = max{Delta_EO, Delta_FPR} is computed descriptively and excluded from MCDA to prevent redundancy. Sampling uncertainty is quantified using B = 2,000 stratified bootstrap resamples preserving default prevalence to obtain percentile 95% confidence intervals.",
    )
    add_para(
        doc,
        "Standardized SHAP Complexity: All ten fitted models are explained in positive-class probability space P(Y=1|x) using a shared model-agnostic `shap.PermutationExplainer` with an `Independent` background masker (max_samples = 100 training rows, n_s = 200 held-out test rows, perturbation budget 2M + 1 = 151 evaluations per permutation step, seed = 42). Denoting mean absolute attribution of feature j by I_mj = (1/n_s) sum_i |phi_ij| and normalized attribution shares p_mj = I_mj / sum_k I_mk, explanation concentration is measured via K90,m = min{k : sum_{j=1}^k p_m(j) >= 0.90} and normalized SHAP entropy H_m = -sum_{j=1}^M p_mj log(p_mj) / log(M) in [0, 1]. Smaller K90 and H_m denote more concentrated post-hoc explanations.",
    )

    add_sec_heading(doc, "4.4 Multi-Criteria Decision Analysis (MCDA) and Sensitivity Protocol")
    add_para(
        doc,
        "The 10 × 14 decision matrix D = [x_ij] partitions criteria into four benefits C+ = {Acc, F1, ROC-AUC, PR-AUC} and ten costs C- = {Gender_DP, Gender_EO, Gender_FPR, Age_DP, Age_EO, Age_FPR, K90, H_SHAP, T_train, T_infer}. Dimension weights omega = (omega_P, omega_S, omega_A, omega_X, omega_E) are distributed equally within each dimension (Eqs. 29, 61) so no dimension gains implicit overweighting from having more sub-metrics. Under Balanced policy, omega^(B) = (0.35, 0.20, 0.20, 0.15, 0.10).",
    )
    add_bullet(doc, "WSM (Weighted Sum Model): ", "Applies min-max normalization r_ij in [0, 1] (Eqs. 31–32) and computes S_i^WSM = sum_j w_j r_ij.")
    add_bullet(doc, "TOPSIS: ", "Applies vector normalization r_ij = x_ij / sqrt(sum_i x_ij^2), forms weighted v_ij = w_j r_ij, computes Euclidean distances d_i+, d_i- to positive/negative ideals A+, A-, and ranks by closeness C_i* = d_i- / (d_i+ + d_i-).")
    add_bullet(doc, "VIKOR (v = 0.5): ", "Computes aggregate disadvantage S_i and maximum regret R_i from normalized gaps q_ij, combines them via compromise index Q_i, and reports preference score 1 - Q_i (higher is better).")
    add_bullet(doc, "PROMETHEE II: ", "Evaluates pairwise utility differences d_j(M_a, M_b) = r_aj - r_bj through linear P_j = clip(d_j, 0, 1) (plus usual and threshold q=0.05, p=0.25 sensitivity checks) to compute net preference flow phi(M_i) = phi+(M_i) - phi-(M_i).")
    add_bullet(doc, "Consensus, Named Scenarios & Monte Carlo: ", "Ranks from the four methods (minimum-rank ties) are averaged into R_bar_i = (R_WSM + R_TOPSIS + R_VIKOR + R_PROM)/4 and cross-checked with Borda points. Robustness is stress-tested across 5 named scenarios (Balanced, Performance-first, Fairness-first, Explanation-first, Efficiency-first), 10,000 Dirichlet(1,1,1,1,1) weight vectors, operating thresholds tau in {0.30..0.70}, age cutoffs c in {26..35}, and a reduced 8-criterion matrix.")

    # =========================================================================
    # PAGES 21-22: CHAPTER 5 — DATASET, LEAKAGE AUDIT & 3 EDA OUTPUT IMAGES
    # =========================================================================
    add_chapter_heading(doc, "Chapter 5: Dataset Audit and Exploratory Output Analysis", page_break=True)
    add_sec_heading(doc, "5.1 Dataset Provenance, Leakage Removal, and Feature Taxonomy")
    add_para(
        doc,
        f"The modeling dataset (`gig_worker_credit_scoring_30000-v2.csv`) comprises {ds_sum['n_observations']:,} gig-worker records across {ds_sum['n_raw_columns']} raw columns with zero missing values. While the initial project synopsis conceptualized constructing proxy labels from Zomato and Home Credit, this consolidated gig-worker dataset supplies direct behavioral, financial, telecom, social, and demographic fields alongside `default_flag`. During pre-modeling leakage inspection, six columns were strictly excluded prior to feature matrix construction: `user_id` and `source_worker_template_id` (identifiers), `loan_approved` (exact inverse 1 - default_flag), `gig_credit_score` (deterministic target threshold where score < 534 corresponds 100% to default_flag = 1 and >= 534 to 0), `age_group` (redundant discretization of continuous `age` that would leak age during protected-attribute ablation), and `phone_os` (100% identical to `upi_device_type`). Additionally, inconsistent casing in `multiple_instagram_profiles` ('yes' -> 'Yes') was normalized, yielding {ds_sum['n_predictors_primary']} clean predictors ({ds_sum['n_numeric_predictors']} numeric, {ds_sum['n_categorical_predictors']} categorical).",
    )
    grp_rows = [
        [r["Group"], f"{int(r['N']):,}", f"{int(r['Default']):,}", f"{int(r['Non_Default']):,}", f"{r['Default_Rate']*100:.2f}%"]
        for _, r in t06.iterrows()
    ]
    add_styled_table(doc, ["Held-Out Subgroup (n = 6,000)", "N", "Defaults", "Non-Defaults", "Default Rate"], grp_rows, "TABLE 5.1. Protected-group composition of the held-out test set (mirrors Baseline Table 6).", [2.4, 0.9, 1.0, 1.1, 0.9], 8.5)
    add_para(
        doc,
        "Because gig worker ages span 19 to 40 years (median = 30.0, 90th percentile = 33.0), only 3.4% of the test set (n = 206) exceeds 35 years; therefore, Age = 30 years serves as the balanced primary operational split (47.2% vs. 52.8%), while cutoffs {26, 28, 30, 32, 35} are evaluated in sensitivity analysis. Because `Non Binary` accounts for only n = 16 test observations (4 defaults), primary binary gender fairness compares Female (n = 2,647) vs. Male (n = 3,337), while 3-group max-min ranges are audited descriptively.",
    )

    add_sec_heading(doc, "5.2 Analysis of Core Exploratory Output Images")
    add_figure(doc, FIGURES_DIR / "fig02_target_distribution.png", "FIGURE 1 (Output Image 1). Distribution of default_flag outcomes after data cleaning (N = 30,000).", width_in=4.85)
    add_para(
        doc,
        "As shown in Figure 1 (Output Image 1), 8,339 gig workers (27.80%) belong to the positive default class and 21,661 (72.20%) belong to the non-default class. This moderate class imbalance implies that a trivial majority-class classifier achieves 72.20% accuracy with zero default recall, reinforcing our inclusion of F1-score, ROC-AUC, and PR-AUC.",
        space_after=3.5,
    )
    add_figure(doc, FIGURES_DIR / "fig03_eda_distributions.png", "FIGURE 2 (Output Image 2). Distributions of key demographic, gig-delivery, UPI, and telecom predictors.", width_in=5.35)
    add_para(
        doc,
        "Figure 2 (Output Image 2) reveals concentrated worker ages between 25 and 35 years, right-skewed total deliveries (median ~50), left-skewed delivery ratings peaking near 4.5–4.8, heavy-tailed UPI total spend (INR), right-skewed UPI failure rates (mostly < 0.15), and high-concentration telecom bill on-time ratios above 0.85—supporting scale standardization for LR, SVM, and MLP while retaining genuine behavioral extremes.",
        space_after=3.5,
    )
    add_figure(doc, FIGURES_DIR / "fig04_correlation_matrix.png", "FIGURE 3 (Output Image 3). Pearson correlation heatmap across selected behavioral predictors and default_flag.", width_in=4.9)
    add_para(
        doc,
        "Figure 3 (Output Image 3) highlights strong structural blocks: UPI total transactions correlate at r = 0.91 with UPI total amount INR and r = 0.95 with monthly bank SMS count, while monthly total calls correlate at r = 0.73 with unique call contacts. Against `default_flag`, unadjusted univariate correlations show positive association with `upi_failure_rate` (r = +0.35) and `customer_service_calls_90d` (r = +0.13), and negative association with `delivery_person_rating_mean` (r = -0.27), `total_deliveries` (r = -0.23), `telecom_bill_ontime_ratio` (r = -0.21), and `upi_total_amount_inr` (r = -0.17). Because correlated features share attribution under independent SHAP masking, both correlated blocks and proxy tests are interpreted carefully in Chapter 6.",
        space_after=3.5,
    )

    # =========================================================================
    # PAGES 23-26: CHAPTER 6 — EXPERIMENTAL RESULTS & BASELINE COMPARISON
    # =========================================================================
    add_chapter_heading(doc, "Chapter 6: Experimental Results and Baseline Comparison", page_break=True)
    add_sec_heading(doc, "6.1 Predictive Performance, Calibration, and Efficiency Profile")
    perf_rows = []
    t02_idx = t02.set_index("Model")
    t04_idx = t04.set_index("Model")
    for m in MODEL_ORDER:
        r = t02_idx.loc[m]
        rt = t04_idx.loc[m]
        perf_rows.append([
            m, f"{r['Accuracy']:.4f}", f"{r['Precision']:.4f}", f"{r['Recall']:.4f}", f"{r['F1']:.4f}",
            f"{r['ROC_AUC']:.4f}", f"{r['PR_AUC']:.4f}", f"{r['Brier']:.4f}", f"{r['ECE']:.4f}",
            f"{rt['Train_Median_s']:.3f}", f"{rt['Infer_Median_ms_per_obs']:.5f}",
        ])
    add_styled_table(
        doc,
        ["Model", "Acc", "Prec", "Rec", "F1", "ROC-AUC", "PR-AUC", "Brier", "ECE", "Train(s)", "Inf(ms)"],
        perf_rows,
        "TABLE 6.1. Held-out predictive performance, calibration diagnostics, and median timings (Baseline Tables 2 & 4).",
        [0.52, 0.55, 0.55, 0.55, 0.55, 0.62, 0.60, 0.55, 0.55, 0.62, 0.64],
        7.5,
    )
    add_figure(doc, FIGURES_DIR / "fig05_performance_calibration_efficiency.png", "FIGURE 4. Held-out discrimination, classification metrics, calibration diagnostics, and computational efficiency profile.", width_in=6.15)
    add_figure(doc, FIGURES_DIR / "fig05b_calibration_curves.png", "FIGURE 5. Probability calibration (reliability) curves across the ten classifiers on the held-out test set.", width_in=4.7)
    add_para(
        doc,
        "Table 6.1 and Figures 4–5 show that Logistic Regression (LR) dominates every predictive and calibration metric on the gig-worker dataset: Accuracy = 0.8575, F1 = 0.7255, ROC-AUC = 0.9206, PR-AUC = 0.8260, Brier = 0.0999, and ECE = 0.0127, while training in just 0.700 s. SVM ranks second in ROC-AUC (0.9139) and PR-AUC (0.8146), closely followed by LightGBM (0.9134 AUC) and HGB (0.9126 AUC), yet SVM requires 378.25 s to train (540× slower than LR) and 2.683 ms/obs for inference (774× slower). Single Decision Tree (DT) exhibits severe miscalibration (Brier = 0.2562, ECE = 0.2562) and weak discrimination (0.6823 AUC), while unregularized MLP (ECE = 0.1640, 0.8556 AUC) overfits during 389 Adam epochs despite having the lowest batch inference latency (0.00193 ms/obs).",
    )

    add_sec_heading(doc, "6.2 Repeated Cross-Validation Stability")
    if has_t03:
        t03 = pd.read_csv(TABLES_DIR / "table03_repeated_cv.csv").set_index("Model")
        cv_rows = []
        for m in MODEL_ORDER:
            r = t03.loc[m]
            cv_rows.append([
                m,
                f"{r['Accuracy_Mean']:.4f}±{r['Accuracy_Std']:.4f}",
                f"{r['F1_Mean']:.4f}±{r['F1_Std']:.4f}",
                f"{r['ROC_AUC_Mean']:.4f}±{r['ROC_AUC_Std']:.4f}",
                f"{r['PR_AUC_Mean']:.4f}±{r['PR_AUC_Std']:.4f}",
                f"{r['Brier_Mean']:.4f}",
                f"{r['ECE_Mean']:.4f}",
            ])
        add_styled_table(
            doc,
            ["Model", "Accuracy", "F1-Score", "ROC-AUC", "PR-AUC", "Brier", "ECE"],
            cv_rows,
            "TABLE 6.2. Repeated stratified 5-fold × 10-repeat cross-validation (50 evaluations, Baseline Table 3).",
            [0.6, 1.15, 1.1, 1.15, 1.1, 0.6, 0.6],
            8.0,
        )
        if has_cv_mcda:
            cvm = pd.read_csv(TABLES_DIR / "cv_split_mcda_summary.csv")
            top_cv = cvm.iloc[0]
            add_para(
                doc,
                f"Across all 50 CV partitions, LR's predictive lead persists (ROC-AUC = {t03.loc['LR','ROC_AUC_Mean']:.4f}±{t03.loc['LR','ROC_AUC_Std']:.4f}), and partial sampling-sensitivity MCDA confirms {top_cv['Model']} achieves the lowest mean consensus rank ({top_cv['Mean_Consensus_Rank']:.2f}±{top_cv['Std_Consensus_Rank']:.2f}), placing rank 1 in {top_cv['Rank1_Count']:.0f}/50 splits ({top_cv['Rank1_Pct']:.1f}%).",
            )
    else:
        add_callout_box(
            doc,
            "Stage 4 Repeated CV Execution Note",
            "Repeated 5-fold × 10-repeat CV (50 splits) results will populate Table 6.2 automatically once Stage 4 background execution finishes; held-out evaluations and all 2,000-resample bootstrap confidence intervals below are fully complete.",
        )

    add_sec_heading(doc, "6.3 Algorithmic Fairness, Bootstrap Uncertainty, Ablation, and Proxy Audit")
    fair_rows = []
    t05_idx = t05.set_index("Model")
    b_idx = boot_df.set_index(["Model", "Metric"])
    for m in MODEL_ORDER:
        r = t05_idx.loc[m]
        ci_gdp = b_idx.loc[(m, "Gender_Delta_DP")]
        ci_adp = b_idx.loc[(m, "Age_Delta_DP")]
        fair_rows.append([
            m,
            f"{r['Gender_Delta_DP']:.4f} [{ci_gdp['CI_Low']:.4f},{ci_gdp['CI_High']:.4f}]",
            f"{r['Gender_Delta_EO']:.4f}",
            f"{r['Gender_Delta_FPR']:.4f}",
            f"{r['Age_Delta_DP']:.4f} [{ci_adp['CI_Low']:.4f},{ci_adp['CI_High']:.4f}]",
            f"{r['Age_Delta_EO']:.4f}",
            f"{r['Age_Delta_FPR']:.4f}",
        ])
    add_styled_table(
        doc,
        ["Model", "Gender DP [95% CI]", "Gen EO", "Gen FPR", "Age DP [95% CI]", "Age EO", "Age FPR"],
        fair_rows,
        "TABLE 6.3. Held-out gender (Female vs. Male) and age (>=30 vs. <30) fairness disparities with 2,000-bootstrap CIs.",
        [0.52, 1.55, 0.62, 0.65, 1.55, 0.62, 0.65],
        7.5,
    )
    add_para(
        doc,
        "Mirroring Section IV-D of the baseline paper, no single classifier minimizes every disparity criterion simultaneously: LGBM achieves the smallest Gender DP (0.0006) and Gender EO (0.0006), RF minimizes Gender FPR (0.0001), ET minimizes Age DP (0.0009), HGB minimizes Age EO (0.0011), and LGBM minimizes Age FPR (0.0016). Stratified 2,000-resample bootstrap intervals reveal notable sampling uncertainty around small point gaps (e.g., LR Gender EO = 0.0110 has 95% CI [0.0008, 0.0572]), confirming that small differences require confidence-interval context before claiming fairness superiority. Descriptive 3-group gender ranges including `Non Binary` (n = 16 test rows) show inflated variance (e.g., XGB Multi_Delta_EO = 0.4130) strictly due to small-sample sensitivity.",
    )
    if (FIGURES_DIR / "fig06_fairness_ablation_proxy.png").exists():
        add_figure(doc, FIGURES_DIR / "fig06_fairness_ablation_proxy.png", "FIGURE 6. Fairness heatmaps, protected-attribute ablation, and univariate associations with gender.", width_in=6.1)
    if has_t07 and has_proxy:
        t07 = pd.read_csv(TABLES_DIR / "table07_xgb_gender_ablation.csv")
        t07_rows = [
            [r["Measure"], f"{r['Full_Mean']:.4f}", f"{r['Ablated_Mean']:.4f}", f"{r['Mean_Change']:+.4f}", f"[{r['CI_95_Low']:+.4f}, {r['CI_95_High']:+.4f}]"]
            for _, r in t07.iterrows()
        ]
        add_styled_table(
            doc,
            ["Measure", "Full XGB", "Without Gender", "Mean Change", "95% CI"],
            t07_rows,
            "TABLE 6.3b. Paired 50-split CV ablation of XGBoost without gender (Baseline Table 7).",
            [1.6, 1.0, 1.15, 1.05, 1.5],
            7.8,
        )
        if has_abl10:
            abl_mcda = pd.read_csv(TABLES_DIR / "ablation_all10_heldout_mcda.csv")
            abl_cmp = pd.read_csv(TABLES_DIR / "ablation_all10_comparison.csv").set_index("Model")
            abl_rows = []
            for _, r in abl_mcda.iterrows():
                m = r["Model"]
                c = abl_cmp.loc[m]
                abl_rows.append([
                    m,
                    f"{c['Full_AUC']:.4f} -> {c['Restricted_AUC']:.4f}",
                    f"{c['Full_Gender_DP']:.4f} -> {c['Restricted_Gender_DP']:.4f}",
                    f"{c['Full_Age_DP']:.4f} -> {c['Restricted_Age_DP']:.4f}",
                    f"#{int(r['Consensus_Rank'])} (Mean {r['Mean_Rank']:.2f})",
                ])
            add_styled_table(
                doc,
                ["Model", "AUC (Full -> No PA)", "Gender DP (Full -> No PA)", "Age DP (Full -> No PA)", "Restricted MCDA Rank"],
                abl_rows,
                "TABLE 6.3c. Held-out comparison and Balanced MCDA after removing both gender and age from all 10 classifiers.",
                [0.55, 1.45, 1.45, 1.45, 1.40],
                7.5,
            )
        if has_t08:
            t08 = pd.read_csv(TABLES_DIR / "table08_repeated_cv_no_protected.csv").set_index("Model")
            t08_rows = [
                [m, f"{t08.loc[m,'Accuracy']:.4f}", f"{t08.loc[m,'F1']:.4f}", f"{t08.loc[m,'ROC_AUC']:.4f}", f"{t08.loc[m,'PR_AUC']:.4f}", f"{t08.loc[m,'Gender_Delta_DP']:.4f}", f"{t08.loc[m,'Gender_Delta_EO']:.4f}", f"{t08.loc[m,'Age_Delta_DP']:.4f}", f"{t08.loc[m,'Age_Delta_EO']:.4f}"]
                for m in MODEL_ORDER
            ]
            add_styled_table(
                doc,
                ["Model", "Acc", "F1", "ROC-AUC", "PR-AUC", "Gen DP", "Gen EO", "Age DP", "Age EO"],
                t08_rows,
                "TABLE 6.3d. Repeated 50-split CV means after excluding both gender and age (Baseline Table 8).",
                [0.55, 0.7, 0.7, 0.78, 0.78, 0.7, 0.7, 0.7, 0.7],
                7.5,
            )
        prx = pd.read_csv(TABLES_DIR / "proxy_analysis_gender.csv").head(8)
        prx_rows = [
            [r["Feature"], f"{r['PointBiserial_Gender']:+.4f}", f"{r['Spearman_Gender']:+.4f}", f"{r['MutualInfo_Gender']:.5f}"]
            for _, r in prx.iterrows()
        ]
        add_styled_table(
            doc,
            ["Remaining Predictor", "Point-Biserial r", "Spearman rho", "Mutual Info (Gender)"],
            prx_rows,
            "TABLE 6.3e. Top quantitative proxy associations between non-protected features and gender.",
            [2.4, 1.3, 1.3, 1.3],
            8.0,
            keep_together=True,
        )
        add_para(
            doc,
            f"Protected-attribute ablation and quantitative proxy tests show that comparing 50-split Full CV (Table 6.2) against Restricted 50-split CV without `gender` and `age` (Table 6.3d) leaves top discrimination virtually unchanged (`LR` ROC-AUC 0.9199 -> 0.9199, `LGBM` 0.9119 -> 0.9119), while residual disparities persist (`LR` Gender DP 0.0077 -> 0.0077, `LGBM` Gender DP 0.0065 -> 0.0067, Age DP 0.0179–0.0210 across top models). Top univariate associations with `gender` include `{prx.iloc[0]['Feature']}`, `{prx.iloc[1]['Feature']}`, and `{prx.iloc[2]['Feature']}` (absolute point-biserial |r| up to {prx['Abs_PointBiserial'].max():.4f}), directly validating the baseline paper's warning against naive 'fairness-through-unawareness'.",
            space_before=4,
        )

    add_sec_heading(doc, "6.4 Standardized Model-Agnostic SHAP Complexity and Global Drivers")
    shap_rows = []
    t09_idx = t09.set_index("Model")
    for m in MODEL_ORDER:
        r = t09_idx.loc[m]
        shap_rows.append([
            m, str(int(r["K90"])), f"{r['H_SHAP']:.4f}", r["Top1_Feature"], f"{r['Top1_Share']*100:.2f}%",
            f"Gen #{int(r['Gender_SHAP_Rank'])} / Age #{int(r['Age_SHAP_Rank'])}",
        ])
    add_styled_table(
        doc,
        ["Model", "K90", "H_SHAP", "Top-1 Feature", "Top-1 Share", "Protected Feature Ranks"],
        shap_rows,
        "TABLE 6.4. Standardized PermutationExplainer SHAP explanation complexity (Baseline Table 9).",
        [0.55, 0.50, 0.70, 1.95, 0.85, 1.75],
        8.0,
    )
    add_figure(doc, FIGURES_DIR / "fig07_shap_complexity.png", "FIGURE 7. Standardized SHAP concentration (K90, H_SHAP) and top-15 global default predictors.", width_in=6.15)
    mean_top = shap_shares.mean(axis=1).sort_values(ascending=False).head(6)
    add_para(
        doc,
        f"Under the unified PermutationExplainer protocol across 75 features, Gradient Boosting (GB) achieves the most concentrated explanations (K90 = 17 features, H_SHAP = 0.6885), followed by LGBM (K90 = 22, H = 0.7485), HGB (K90 = 22, H = 0.7613), and LR (K90 = 25, H = 0.7912), whereas MLP diffuses attribution across 57 features (H = 0.9479). Across all 10 configurations, global attribution is led by `{mean_top.index[0]}` ({mean_top.iloc[0]*100:.2f}%), `{mean_top.index[1]}` ({mean_top.iloc[1]*100:.2f}%), `{mean_top.index[2]}` ({mean_top.iloc[2]*100:.2f}%), `{mean_top.index[3]}` ({mean_top.iloc[3]*100:.2f}%), and `{mean_top.index[4]}` ({mean_top.iloc[4]*100:.2f}%), while `age` (0.32%) and `gender` (0.22%) rank near the bottom (~59th and ~69th)—confirming that low SHAP importance does not preclude group-level disparities.",
    )

    add_sec_heading(doc, "6.5 14-Criterion MCDA Rankings, Sensitivity Analyses, and Baseline Gains")
    mcda_rows = []
    for _, r in t11.iterrows():
        mcda_rows.append([
            r["Model"],
            f"{r['WSM_Score']:.4f} (#{int(r['WSM_Rank'])})",
            f"{r['TOPSIS_Score']:.4f} (#{int(r['TOPSIS_Rank'])})",
            f"{r['VIKOR_Score']:.4f} (#{int(r['VIKOR_Rank'])})",
            f"{r['PROMETHEE_Score']:+.4f} (#{int(r['PROMETHEE_Rank'])})",
            f"{r['Mean_Rank']:.2f}",
            str(int(r["Consensus_Rank"])),
            f"{int(r['Borda_Points'])} (#{int(r['Borda_Rank'])})",
        ])
    add_styled_table(
        doc,
        ["Model", "WSM (Rank)", "TOPSIS (Rank)", "VIKOR (Rank)", "PROMETHEE (Rank)", "Mean R", "Consensus", "Borda (Rank)"],
        mcda_rows,
        "TABLE 6.5. Primary Balanced MCDA scores and consensus ranks at tau = 0.50 (Baseline Table 11).",
        [0.52, 0.95, 0.98, 0.95, 1.05, 0.55, 0.65, 0.75],
        7.5,
    )
    add_figure(doc, FIGURES_DIR / "fig08_threshold_mcda_trajectories.png", "FIGURE 8. Consensus-rank trajectories across operating thresholds tau in {0.30, 0.40, 0.50, 0.60, 0.70}.", width_in=5.2)
    add_figure(doc, FIGURES_DIR / "fig09_operating_sensitivity.png", "FIGURE 9. Sensitivity to classification threshold (F1, Gender DP, Age DP) and age-group cutoff (26–35 years).", width_in=6.1)
    add_figure(doc, FIGURES_DIR / "fig10_mcda_rank_acceptability.png", "FIGURE 10. Monte Carlo Dirichlet(1,1,1,1,1) consensus rank acceptability (%) over 10,000 weight configurations.", width_in=5.5)

    # Compact summary of Scenario, Monte Carlo, Threshold, Reduced-8, and Baseline comparison
    sens_rows = []
    for sname in ["Balanced", "Performance-first", "Fairness-first", "Explanation-first", "Efficiency-first"]:
        sub = scen_df[scen_df["Scenario"] == sname].sort_values("Consensus_Rank")
        top3 = ", ".join([f"{r['Model']} (#{int(r['Consensus_Rank'])})" for _, r in sub.head(3).iterrows()])
        sens_rows.append([f"Scenario: {sname}", top3])
    for _, r in t14.iterrows():
        sens_rows.append([f"Threshold tau = {r['Threshold']:.2f}", f"Leader: {r['Leader']} (WSM #{int(r['WSM'])}, TOPSIS #{int(r['TOPSIS'])}, VIKOR #{int(r['VIKOR'])}, PROM #{int(r['PROMETHEE'])})"])
    top_mc_str = ", ".join([f"{r['Model']} ({r['Consensus']*100:.1f}%)" for _, r in t13.head(4).iterrows()])
    sens_rows.append(["Monte Carlo (10k Dirichlet)", f"Consensus Rank-1 Freq: {top_mc_str}"])
    red_top = ", ".join([f"{r['Model']} ({int(r['Rank_14_Criteria'])}->{int(r['Rank_8_Criteria'])})" for _, r in t16.head(5).iterrows()])
    sens_rows.append(["Reduced 8-Criterion Matrix", f"Top-5 invariant: {red_top}"])
    prom_u = prom_df[prom_df["Preference_Function"] == "usual"].sort_values("Consensus_Rank").iloc[0]
    prom_t = prom_df[prom_df["Preference_Function"] == "threshold"].sort_values("Consensus_Rank").iloc[0]
    sens_rows.append(["PROMETHEE Sensitivity", f"Usual #1: {prom_u['Model']}; Threshold (q=0.05,p=0.25) #1: {prom_t['Model']}"])
    add_styled_table(doc, ["Robustness Dimension", "Observed Outcome Summary"], sens_rows, "TABLE 6.6. Synthesis of weighting, threshold, Monte Carlo, PROMETHEE, and reduced-criterion sensitivity checks.", [1.9, 4.4], 8.0, keep_together=True)
    add_para(
        doc,
        "Table 6.6 and Figures 8–10 reveal how governance priorities shape model selection: at balanced 0.50 weights, Logistic Regression sweeps WSM, VIKOR, and PROMETHEE II (Mean Rank 1.25; Borda 35/36) and remains #1 under Performance-first, Fairness-first, and Efficiency-first policies, whereas Explanation-first shifts the leader to Gradient Boosting (K90 = 17, H_SHAP = 0.6885). When random Dirichlet weights sample across the entire simplex without anchoring performance at 0.35, LGBM achieves the highest rank-1 acceptability (36.72%) due to near-zero gender DP/EO alongside strong boosting accuracy, and top-5 balanced rankings remain invariant when eliminating 6 correlated fairness sub-criteria.",
        space_before=4,
    )

    add_sec_heading(doc, "6.6 Direct Comparison Against Internal Baselines and Published IEEE Baseline", page_break=True)
    cmp_rows = [
        ["Best ROC-AUC", "0.7808 (HGB)", "0.6823 (DT) / 0.8808 (RF)", "0.9206 (LR)", "+13.98 pp vs. Paper / +23.83 pp vs. DT / +3.97 pp vs. RF"],
        ["Best PR-AUC", "0.5525 (GB)", "0.4199 (DT) / 0.7499 (RF)", "0.8260 (LR)", "+27.35 pp vs. Paper / +40.61 pp vs. DT / +7.61 pp vs. RF"],
        ["Best F1-Score (tau=0.50)", "0.4809 (MLP)", "0.5413 (DT) / 0.5904 (RF)", "0.7255 (LR)", "+24.46 pp vs. Paper / +18.42 pp vs. DT / +13.51 pp vs. RF"],
        ["Best Calibration (Brier/ECE)", "0.1351 (GB) / 0.0081 (HGB)", "0.2562 / 0.2562 (DT)", "0.0999 / 0.0127 (LR)", "-26.1% Brier vs. Paper / -61.0% Brier & -95.0% ECE vs. DT"],
        ["Balanced MCDA #1 (tau=0.50)", "GB (Ranks 1/1/1/1)", "DT (#10) / XGB (#7) / RF (#6)", "LR (Ranks 1/2/1/1)", "HGB (#2), LGBM (#3), GB (#4) follow closely"],
        ["Threshold Shift", "LR (0.30), GB (0.4–0.6), HGB (0.70)", "Policy-blind fixed threshold", "GB (0.30), HGB (0.40), LR (0.5–0.7)", "Confirms optimal model depends on lending threshold policy"],
        ["10k Dirichlet MC Leader", "GB (53.80%), SVM (22.58%)", "Single fixed weight assumption", "LGBM (36.72%), HGB (25.17%), LR (24.51%)", "LGBM excels under fairness/efficiency-heavy weights"],
    ]
    add_styled_table(
        doc,
        ["Comparison Metric", "Baseline Paper (UCI 30k)", "Internal DT / RF Baseline", "Our Gig-Worker Result", "Quantitative Gain & Insight"],
        cmp_rows,
        "TABLE 6.7. Quantitative improvement over internal baselines and Olabanjo et al. (2026) UCI benchmark.",
        [1.15, 1.25, 1.15, 1.20, 1.55],
        7.5,
    )
    add_para(
        doc,
        "Why did LR rise from Rank #10 in Olabanjo et al. [8] to Consensus Rank #1 here? On UCI Credit Card data, nonlinear repayment delinquency spikes favored tree ensembles while LR lagged at 0.7079 AUC. Conversely, on gig-worker behavioral ratios (`delivery_person_rating_mean`, `upi_success_rate`, `telecom_bill_ontime_ratio`, `missed_call_ratio`), default risk varies smoothly and monotonically, allowing standardized LR to achieve top discrimination (0.9206 AUC) and calibration (0.0127 ECE) alongside ultra-fast 0.70 s training, while GB leads Explanation-first (K90 = 17) and aggressive recall (tau = 0.30) regimes.",
    )

    # =========================================================================
    # PAGE 27: CHAPTER 7 — FAIRNESS GOVERNANCE & REGULATORY DEPLOYMENT
    # =========================================================================
    add_chapter_heading(doc, "Chapter 7: Fairness Governance and Deployment Safeguards", page_break=True)
    add_para(
        doc,
        "Translating an MCDA-selected credit model into regulated Indian lending—aligned with Reserve Bank of India (RBI) Digital Lending Guidelines, the Digital Personal Data Protection (DPDP) Act, and Airtel Finance's consent-first principles [5]—requires formal operational safeguards beyond statistical scores:",
    )
    gov_rows = [
        ["Consent & Data Minimization", "Explicit opt-in for telecom/UPI/platform features; strip IDs, exact duplicates (`phone_os`), and proxy leaks."],
        ["Group & Uncertainty Auditing", "Track gender and age DP, EO, and FPR jointly with 2,000-bootstrap 95% CIs; never rely on single-metric fairness."],
        ["Adverse-Action Explainability", "Surface top local SHAP drivers (e.g., UPI failure spike, drop in delivery rating) so rejected gig workers get actionable recourse."],
        ["Calibration Gatekeeping", "Require Brier/ECE thresholds prior to MCDA if predicted probabilities price interest rates or expected credit loss."],
        ["Threshold & Policy Governance", "Document why tau = 0.50 vs. 0.30 (high-inclusion screening) or 0.70 (conservative approval) aligns with risk appetite."],
        ["Human Review & Appeal", "Route borderline applicants and small-N protected subgroups (e.g., Non Binary) to human underwriting review."],
    ]
    add_styled_table(doc, ["Governance Pillar", "Operational Control in Indian Gig-Lending Deployment"], gov_rows, "TABLE 7.1. Responsible AI governance blueprint for alternative gig-worker credit scoring.", [1.9, 4.4], 8.5)
    add_para(
        doc,
        "Importantly, statistical group parity metrics (Delta_DP, Delta_EO, Delta_FPR) serve as diagnostic audit indicators rather than legal compliance certificates [8], [18]. Furthermore, protected attributes (`gender`, `age`) should be governed by non-compensatory legal admissibility rules prior to model deployment while remaining available exclusively in isolated audit tables.",
    )

    # =========================================================================
    # PAGE 28: CHAPTER 8 — LIMITATIONS AND FUTURE WORK
    # =========================================================================
    add_chapter_heading(doc, "Chapter 8: Limitations and Future Work", page_break=True)
    add_sec_heading(doc, "8.1 Key Limitations")
    add_bullet(doc, "Dataset Provenance and Synthetic/Real Repayment Boundary: ", "Although `gig_worker_credit_scoring_30000-v2.csv` removes the need for manual Zomato/Home Credit proxy labeling, its `gig_credit_score` (<534) deterministic separation from `default_flag` suggests structured scoring generation. Live prospective repayment outcomes from partner NBFCs are required before production underwriting.")
    add_bullet(doc, "Small-Sample Variance for Non Binary Applicants: ", "With only 89 Non Binary records in the full 30,000 dataset (16 in the 6,000 test set), multi-group max-min EO gaps fluctuate sharply from single test misclassifications, necessitating stratified over-sampling or pooled audit windows.")
    add_bullet(doc, "SHAP Independent Masker Correlation Assumption: ", "Per Section III-K of the baseline paper [8], the shared PermutationExplainer independent masker breaks conditional correlation among clustered UPI and call-volume variables (r = 0.73–0.95), which can split attribution across collinear peers.")
    add_bullet(doc, "Fixed Configuration Scope & Alternative-Set Sensitivity: ", "Rankings apply strictly to the fixed Table 4.2 configurations and candidate set; adding hyperparameter-tuned models or removing candidates can trigger rank reversal under min-max/vector MCDA normalization.")

    add_sec_heading(doc, "8.2 Future Work and CIBIL Validation Roadmap")
    add_para(
        doc,
        "In the next development phase, we will evaluate the top MCDA-selected pipelines (LR, HGB, LGBM, and GB) directly against traditional CIBIL scores on matched consenting applicants with verified 6- and 12-month repayment outcomes. We will assess net approval lift for thin-file gig workers alongside ROC-AUC, PR-AUC, Brier calibration, and cost-weighted profit/expected-loss utility directly inside an expanded MCDA matrix. Additional directions include conditional/cohort SHAP maskers for correlated UPI/telecom blocks, intersectional gender × age × city-tier fairness audits, and stakeholder-elicited AHP criterion weights.",
    )

    # =========================================================================
    # PAGE 29: CONCLUSION
    # =========================================================================
    add_chapter_heading(doc, "Chapter 9: Conclusion", page_break=True)
    add_para(
        doc,
        "This project investigated alternative credit scoring for India's gig-economy workforce by uniting Airtel Finance's behavioral alternative-data paradigm with the rigorous explainable, fairness-aware Multi-Criteria Decision Analysis (MCDA) methodology of Olabanjo, Owunwanne, and Idemudia (IEEE Access, 2026). Moving beyond our initial synopsis concept, we executed a leakage-free, reproducible pipeline on 30,000 gig-worker records spanning delivery performance, UPI transactions, telecom discipline, social engagement, and demographic attributes.",
    )
    add_para(
        doc,
        "Our empirical findings substantiate three overarching conclusions. First, alternative behavioral signals strongly predict default risk once target leaks are removed: standardized Logistic Regression reaches 0.9206 ROC-AUC and 0.8260 PR-AUC (+23.83 pp ROC-AUC over a Decision Tree baseline and +13.98 pp over the baseline paper's UCI benchmark ceiling), proving that thin-file gig workers carry rich creditworthy signal without relying on salary slips. Second, no single metric tells the whole story: while LR dominates balanced MCDA at threshold 0.50 (Mean Rank 1.25 across WSM, TOPSIS, VIKOR, and PROMETHEE II) and HGB/LGBM place 2nd and 3rd, GB achieves the tightest SHAP explanation concentration (K90 = 17, H_SHAP = 0.6885) and wins under Explanation-first weights and tau = 0.30, while LGBM captures 36.72% of 10,000 random Dirichlet weightings. Third, low global SHAP importance for gender (0.22%) and age (0.32%) neither guarantees demographic parity nor eliminates disparities under attribute exclusion, confirming the necessity of continuous fairness auditing and transparent human-centered governance.",
    )
    add_sec_heading(doc, "9.1 Closing Summary of Delivered Artifacts")
    add_bullet(doc, "Reproducible End-to-End Python Pipeline (src/ and run_pipeline.py): ", "Implements leak-free preprocessing of all 30,000 records, 10 fixed classifier families, 50-split repeated CV, 2,000-resample fairness bootstrap intervals, unified PermutationExplainer SHAP complexity, paired attribute ablation, proxy correlation/MI auditing, and 14-criterion WSM/TOPSIS/VIKOR/PROMETHEE II MCDA.")
    add_bullet(doc, "Decision-Ready Outputs (outputs/tables/ and outputs/figures/): ", "Persists every CSV numerical table (Tables 2–16 plus sensitivity matrices) and all high-resolution EDA, calibration, fairness, SHAP, threshold, and Dirichlet rank-acceptability figures without post-hoc fabrication.")
    add_bullet(doc, "Academic & Policy Integration: ", "Directly addresses India's Airtel Finance alternative credit scoring challenge while delivering a complete benchmark improvement over both internal single-tree/forest baselines and the IEEE Access 2026 UCI benchmark.")

    # =========================================================================
    # PAGE 30: REFERENCES & REPRODUCIBILITY APPENDIX
    # =========================================================================
    add_chapter_heading(doc, "References and Reproducibility Appendix", page_break=True)
    refs = [
        "[1] S. Bhatore, L. Mohan, and Y. R. Reddy, \"Machine learning techniques for credit risk evaluation: A systematic literature review,\" J. Banking Financial Technol., vol. 4, no. 1, pp. 111–138, Apr. 2020, doi: 10.1007/s42786-020-00020-3.",
        "[2] H. Ayari, P. R. Guetari, and P. N. Kraiem, \"Machine learning powered financial credit scoring: A systematic literature review,\" Artif. Intell. Rev., vol. 59, no. 1, p. 13, Nov. 2025, doi: 10.1007/s10462-025-11416-2.",
        "[3] H. Li et al., \"XGBoost model and its application to personal credit evaluation,\" IEEE Intell. Syst., vol. 35, no. 3, pp. 52–61, 2020, doi: 10.1109/MIS.2019.2952568.",
        "[4] V. A. Lakra, S. Jena, and K. Mishra, \"Optimizing XGBoost hyperparameters for credit scoring classification using weighted cognitive avoidance particle swarm,\" IEEE Access, vol. 13, pp. 127292–127306, 2025, doi: 10.1109/ACCESS.2025.3585980.",
        "[5] Airtel Finance, \"Alternative credit scoring in India: Complete guide,\" Airtel India Blog, Jan. 27, 2026. [Online]. Available: https://www.airtel.in/blog/personal-loan/alternative-credit-scoring-in-india-complete-guide/",
        "[6] A. I. Hashi, \"FinGig-CreditNet: Machine learning-driven fintech solutions for credit scoring and financial inclusion in the gig economy,\" Int. J. Innov. Sci. Res. Technol. (IJISRT), vol. 10, no. 8, pp. 1805–1820, Aug. 2025, doi: 10.38124/ijisrt/25aug1023.",
        "[7] M. Alblooshi et al., \"Unlocking transparency in credit scoring: Leveraging XGBoost with XAI for informed business decision-making,\" in Proc. ACDSA 2024, IEEE, 2024, doi: 10.1109/ACDSA59508.2024.10467573.",
        "[8] O. Olabanjo, D. Owunwanne, and E. Idemudia, \"Explainable and fairness-aware credit scoring: A multi-criteria decision framework for machine learning model selection,\" IEEE Access, vol. 14, pp. 172821–172848, 2026, doi: 10.1109/ACCESS.2026.3750204. (Main Baseline)",
        "[9] Y. S. Hindistan et al., \"Alternative credit scoring and classification employing machine learning techniques on a big data platform,\" in Proc. 4th Int. Conf. Comput. Sci. Eng. (UBMK), IEEE, 2019, pp. 1–4, doi: 10.1109/UBMK.2019.8907113.",
        "[10] D. Kazimoto, S. Baadel, D. David, R. Mutahaba, and J. Rugumyamheto, \"Tausi: A holistic artificial intelligence credit scoring framework for the African micro-lending economy,\" 2024.",
        "[11] K. Machikape and D. Oluwadele, \"Advancing financial inclusion and data ethics: The role of alternative credit scoring,\" in Society 5.0, Springer Nature Switzerland, 2025.",
        "[12] W. Malatji and S. S. Iyer, \"Technology and AI-driven financial inclusion in underdeveloped regions,\" 2024.",
        "[13] L. Adam, J. Sarana, M. Thoha, et al., \"Alternative credit scoring for financial inclusion and MSMEs in Indonesia,\" J. Risk Financial Manage., 2025.",
        "[14] N. Bussmann, P. Giudici, D. Marinelli, and J. Papenbrock, \"Explainable machine learning in credit risk management,\" Comput. Econ., vol. 57, no. 1, pp. 203–216, Jan. 2021.",
        "[15] Y. Chen, P. Giudici, K. Liu, and E. Raffinetti, \"Measuring fairness in credit ratings,\" Expert Syst. Appl., vol. 258, Art. no. 125184, Dec. 2024.",
        "[16] N. Kozodoi, J. Jacob, and S. Lessmann, \"Fairness in credit scoring: Assessment, implementation and profit implications,\" Eur. J. Oper. Res., vol. 297, no. 3, pp. 1083–1094, Mar. 2022.",
        "[17] S. Andrae, \"Fairness and bias in machine learning models for credit decisions,\" IGI Global, 2025.",
        "[18] S. K. Abbas, \"Lending by algorithm: Fair or flawed? An information-theoretic view of credit decision pipelines,\" Social Netw. Comput. Sci., vol. 6, no. 6, p. 679, Jul. 2025.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.05
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        r = p.add_run(ref)
        r.font.size = Pt(8.5)

    add_sec_heading(doc, "Appendix A: Reproducibility Environment & Artifact Manifest")
    add_para(
        doc,
        f"Environment: Python {env_meta['python_version'].split()[0]}, NumPy {env_meta['numpy_version']}, pandas {env_meta['pandas_version']}, scikit-learn 1.10.0, XGBoost 3.4.1, LightGBM 4.7.0, SHAP {env_meta['shap_version']} on {env_meta['os']} ({env_meta['cpu_count_logical']} logical CPU cores). All reproducible source modules reside in `src/`, orchestrated by `run_pipeline.py` with `random_state = 42` and outputs persisted under `outputs/tables/`, `outputs/figures/`, and `outputs/checkpoints/`.",
        space_after=2,
    )

    doc.save(str(OUT_DOCX))
    print(f"Saved Word report to {OUT_DOCX}")

    # Convert to PDF via Microsoft Word COM automation
    import win32com.client as win32
    word = win32.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        wdoc = word.Documents.Open(str(OUT_DOCX.resolve()), ReadOnly=True)
        wdoc.ExportAsFixedFormat(str(OUT_PDF.resolve()), ExportFormat=17)  # wdExportFormatPDF = 17
        wdoc.Close(False)
    finally:
        word.Quit()

    pdf = fitz.open(str(OUT_PDF))
    print(f"Saved PDF report to {OUT_PDF} -> Exact page count: {len(pdf)} pages")
    pdf.close()


if __name__ == "__main__":
    build_report()
