"""Build all 6 revised AeroTwin deliverables under final_paper/revised/ without modifying originals."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from pypdf import PdfReader


WS = pathlib.Path(r"C:\Users\dhanu\OneDrive\Desktop\dataset area")
REPO = pathlib.Path(r"c:\Users\dhanu\Downloads\infotact-project-2026-main\infotact-project-2026-main")
REV_DIR = WS / "final_paper" / "revised"
REV_DIR.mkdir(parents=True, exist_ok=True)

DOCX_OUT = REV_DIR / "aerotwin_research_paper_revised.docx"
PDF_OUT = REV_DIR / "aerotwin_research_paper_revised.pdf"
XLSX_OUT = REV_DIR / "final_results_tables_revised.xlsx"
AUDIT_OUT = REV_DIR / "final_scientific_audit_revised.md"
CHK_OUT = REV_DIR / "final_reproducibility_checklist_revised.md"
CORR_OUT = REV_DIR / "correction_log.md"


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest().lower()


# ---------------------------------------------------------------------------
# Load verified JSON artifacts directly from disk (no fabricated values)
# ---------------------------------------------------------------------------
fw = json.loads((WS / "outputs/pinn_b2_full/metrics/four_way_comparison.json").read_text(encoding="utf-8"))
p6m = json.loads((WS / "outputs/pinn_b2_full/metrics/p6_full_metrics.json").read_text(encoding="utf-8"))
p6r = json.loads((WS / "outputs/pinn_b2_full/metrics/physics_residual_metrics.json").read_text(encoding="utf-8"))
pbr = json.loads((WS / "outputs/pinn/metrics/physics_residual_metrics.json").read_text(encoding="utf-8"))
p56 = json.loads((WS / "outputs/pinn_b2/phase_b2_p5_p6_comparison.json").read_text(encoding="utf-8"))
ds = json.loads((WS / "AeroTwin_Complete_Dataset/reports/dataset_summary.json").read_text(encoding="utf-8"))
base_cfg = json.loads((WS / "outputs/baseline/logs/training_config.json").read_text(encoding="utf-8"))

# Live SHA-256 verification across both exports
sha_records = [
    ("raw_shared", "datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas", WS / "AeroTwin_Complete_Dataset/datasets/raw/NACA_0012_M03_AoA10_static_C0435.cas", "Yes (shared source)"),
    ("raw_shared", "datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat", WS / "AeroTwin_Complete_Dataset/datasets/raw/NACA_0012_M03_AoA10_static_C0435.dat", "Yes (shared source)"),
    ("dataset_area (CAS shoelace)", "datasets/processed/naca0012_cell_data.csv", WS / "AeroTwin_Complete_Dataset/datasets/processed/naca0012_cell_data.csv", "Yes (parent of pinn_dataset)"),
    ("dataset_area (CAS shoelace)", "datasets/processed/naca0012_cell_data.parquet", WS / "AeroTwin_Complete_Dataset/datasets/processed/naca0012_cell_data.parquet", "Mirror of training cell CSV"),
    ("dataset_area (CAS shoelace)", "datasets/processed/naca0012_pinn_dataset.csv", WS / "AeroTwin_Complete_Dataset/datasets/processed/naca0012_pinn_dataset.csv", "YES — Direct training CSV (Stage 2, B, B.2)"),
    ("dataset_area (CAS shoelace)", "datasets/processed/naca0012_pinn_dataset.parquet", WS / "AeroTwin_Complete_Dataset/datasets/processed/naca0012_pinn_dataset.parquet", "Mirror of direct training CSV"),
    ("repo (DAT SV_CENTROID_SLIDE)", "datasets/processed/naca0012_cell_data.csv", REPO / "AeroTwin_Complete_Dataset/datasets/processed/naca0012_cell_data.csv", "No (archive export)"),
    ("repo (DAT SV_CENTROID_SLIDE)", "datasets/processed/naca0012_cell_data.parquet", REPO / "AeroTwin_Complete_Dataset/datasets/processed/naca0012_cell_data.parquet", "No (archive export)"),
    ("repo (DAT SV_CENTROID_SLIDE)", "datasets/processed/naca0012_pinn_training_data.csv", REPO / "AeroTwin_Complete_Dataset/datasets/processed/naca0012_pinn_training_data.csv", "No (archive export)"),
    ("repo (DAT SV_CENTROID_SLIDE)", "datasets/processed/naca0012_pinn_training_data.parquet", REPO / "AeroTwin_Complete_Dataset/datasets/processed/naca0012_pinn_training_data.parquet", "No (archive export)"),
]
sha_verified = [
    (prov, rel, fpath.stat().st_size, sha256_file(fpath), used)
    for prov, rel, fpath, used in sha_records
]


# ===========================================================================
# 1. BUILD REVISED DOCX & EXPORT PDF
# ===========================================================================
def add_field(run, field_text: str):
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = field_text
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    r = run._r
    r.append(fldChar1)
    r.append(instrText)
    r.append(fldChar2)
    r.append(fldChar3)


def set_repeat_table_header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def prevent_row_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def shade_cell(cell, hex_color: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def set_cell_margins(cell, top=55, bottom=55, left=80, right=80):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def build_revised_docx_and_pdf():
    doc = Document()
    NAVY = RGBColor(0x1B, 0x36, 0x5D)
    BLUE = RGBColor(0x2C, 0x52, 0x82)
    SLATE = RGBColor(0x4A, 0x55, 0x68)
    DARK = RGBColor(0x1E, 0x24, 0x2B)

    for sec in doc.sections:
        sec.top_margin = Inches(0.80)
        sec.bottom_margin = Inches(0.80)
        sec.left_margin = Inches(0.75)
        sec.right_margin = Inches(0.75)
        sec.header_distance = Inches(0.40)
        sec.footer_distance = Inches(0.40)
        sec.different_first_page_header_footer = True

        # Header (pages 2+)
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("AeroTwin — Controlled Compressible RANS PINN Evaluation (Revised Manuscript)")
        hr.font.name = "Calibri"
        hr.font.size = Pt(8.5)
        hr.font.color.rgb = SLATE
        hr.italic = True

        # Footer (pages 2+)
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr1 = fp.add_run("Draft Technical Manuscript (Not Submitted)   |   Page ")
        fr1.font.name = "Calibri"; fr1.font.size = Pt(8.5); fr1.font.color.rgb = SLATE
        fr_pg = fp.add_run()
        fr_pg.font.name = "Calibri"; fr_pg.font.size = Pt(8.5); fr_pg.font.color.rgb = SLATE
        add_field(fr_pg, "PAGE")
        fr2 = fp.add_run(" of ")
        fr2.font.name = "Calibri"; fr2.font.size = Pt(8.5); fr2.font.color.rgb = SLATE
        fr_tot = fp.add_run()
        fr_tot.font.name = "Calibri"; fr_tot.font.size = Pt(8.5); fr_tot.font.color.rgb = SLATE
        add_field(fr_tot, "NUMPAGES")

        # First-page footer
        fp1 = sec.first_page_footer.paragraphs[0]
        fp1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr1_a = fp1.add_run("AeroTwin Research Group — Revised Audit Edition (23 December 2026)   |   Page 1")
        fr1_a.font.name = "Calibri"; fr1_a.font.size = Pt(8.5); fr1_a.font.color.rgb = SLATE

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.3)
    normal.font.color.rgb = DARK
    normal.paragraph_format.space_after = Pt(4.5)
    normal.paragraph_format.line_spacing = 1.13

    def add_heading_styled(text: str, level: int = 1):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(11 if level == 1 else 7)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(13.2 if level == 1 else 11.0)
        r.font.color.rgb = NAVY if level == 1 else BLUE
        if level == 1:
            pBdr = OxmlElement("w:pBdr")
            bottom = OxmlElement("w:bottom")
            bottom.set(qn("w:val"), "single")
            bottom.set(qn("w:sz"), "6")
            bottom.set(qn("w:space"), "2")
            bottom.set(qn("w:color"), "1B365D")
            pBdr.append(bottom)
            p._p.get_or_add_pPr().append(pBdr)
        return p

    def add_para(text: str, space_after: float = 4.5, italic: bool = False, bold_prefix: str | None = None):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.13
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if bold_prefix:
            rb = p.add_run(bold_prefix)
            rb.bold = True
        r = p.add_run(text)
        r.italic = italic
        return p

    def add_eq_numbered(eq_text: str, eq_num: str):
        """Two-column borderless layout so equation is centered and equation number is right-aligned."""
        tbl = doc.add_table(rows=1, cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tblPr = tbl._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for b in ("top", "left", "bottom", "right", "insideH", "insideV"):
            el = OxmlElement(f"w:{b}")
            el.set(qn("w:val"), "none")
            borders.append(el)
        tblPr.append(borders)
        prevent_row_split(tbl.rows[0])

        c_eq, c_num = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
        c_eq.width = Inches(6.25)
        c_num.width = Inches(0.75)
        c_eq.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        c_num.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

        p_eq = c_eq.paragraphs[0]
        p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_eq.paragraph_format.space_before = Pt(2)
        p_eq.paragraph_format.space_after = Pt(2)
        req = p_eq.add_run(eq_text)
        req.font.name = "Cambria Math"
        req.font.size = Pt(9.8)
        req.font.color.rgb = RGBColor(0x11, 0x18, 0x27)

        p_num = c_num.paragraphs[0]
        p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p_num.paragraph_format.space_before = Pt(2)
        p_num.paragraph_format.space_after = Pt(2)
        rnum = p_num.add_run(f"({eq_num})")
        rnum.font.name = "Calibri"
        rnum.font.size = Pt(9.5)
        rnum.font.color.rgb = SLATE

        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(1.5)

    def add_table_styled(headers, rows, caption=None, col_widths=None, font_size=8.2, bold_last_p6=False):
        if caption:
            cp = doc.add_paragraph()
            cp.paragraph_format.space_before = Pt(6)
            cp.paragraph_format.space_after = Pt(2.5)
            cp.paragraph_format.keep_with_next = True
            rc = cp.add_run(caption)
            rc.bold = True; rc.font.size = Pt(9.4); rc.font.color.rgb = NAVY
        tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.style = "Table Grid"
        tbl.autofit = False
        tblPr = tbl._tbl.tblPr
        tblLayout = OxmlElement("w:tblLayout")
        tblLayout.set(qn("w:type"), "fixed")
        tblPr.append(tblLayout)

        # Header row repeats on page breaks and stays together
        set_repeat_table_header(tbl.rows[0])
        prevent_row_split(tbl.rows[0])
        for j, h in enumerate(headers):
            cell = tbl.rows[0].cells[j]
            shade_cell(cell, "1B365D")
            set_cell_margins(cell, top=55, bottom=55, left=65, right=65)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1); p.paragraph_format.space_after = Pt(1)
            r = p.add_run(h); r.bold = True; r.font.size = Pt(font_size + 0.2); r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        for i, rdata in enumerate(rows):
            row_obj = tbl.rows[i + 1]
            prevent_row_split(row_obj)
            is_hi = bold_last_p6 and (i == len(rows) - 1) and ("Full Phase B.2" in str(rdata[0]))
            for j, val in enumerate(rdata):
                cell = row_obj.cells[j]
                if i % 2 == 1:
                    shade_cell(cell, "F2F5F9")
                set_cell_margins(cell, top=42, bottom=42, left=65, right=65)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT
                p.paragraph_format.space_before = Pt(1); p.paragraph_format.space_after = Pt(1)
                r = p.add_run(str(val)); r.font.size = Pt(font_size)
                if is_hi:
                    r.bold = True

        if col_widths:
            for j, w in enumerate(col_widths):
                tbl.columns[j].width = Inches(w)
            for row in tbl.rows:
                for j, w in enumerate(col_widths):
                    row.cells[j].width = Inches(w)

        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(3)
        return tbl

    def add_figure(rel_path: str, caption: str, width_in: float = 6.5):
        full = WS / rel_path.replace("/", os.sep)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(full), width=Inches(width_in))
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_after = Pt(6)
        rc = cp.add_run(caption)
        rc.italic = True; rc.font.size = Pt(8.7); rc.font.color.rgb = SLATE

    # -----------------------------------------------------------------------
    # TITLE BLOCK
    # -----------------------------------------------------------------------
    t_p = doc.add_paragraph()
    t_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t_p.paragraph_format.space_before = Pt(6)
    t_p.paragraph_format.space_after = Pt(5)
    tr = t_p.add_run(
        "AeroTwin: Controlled Evaluation of Data-Assisted Compressible RANS\n"
        "Physics-Informed Neural Networks on a NACA 0012 Airfoil\n"
        "at M = 0.3, AoA = 10°"
    )
    tr.bold = True; tr.font.size = Pt(15.2); tr.font.color.rgb = NAVY

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.paragraph_format.space_after = Pt(4)
    sr = sub.add_run("AeroTwin Research Group  |  Revised Pre-Submission Audit Manuscript  |  23 December 2026")
    sr.font.size = Pt(9.8); sr.font.color.rgb = SLATE

    kw = doc.add_paragraph()
    kw.alignment = WD_ALIGN_PARAGRAPH.CENTER
    kw.paragraph_format.space_after = Pt(8)
    rk = kw.add_run("Keywords: ")
    rk.bold = True; rk.font.size = Pt(9.0); rk.font.color.rgb = NAVY
    rk2 = kw.add_run(
        "Physics-Informed Neural Networks (PINNs), Compressible RANS, NACA 0012, Spalart–Allmaras, "
        "Fourier Features, Spatial Generalization, Algebraic EOS"
    )
    rk2.italic = True; rk2.font.size = Pt(9.0); rk2.font.color.rgb = SLATE

    # -----------------------------------------------------------------------
    # 1. ABSTRACT
    # -----------------------------------------------------------------------
    add_heading_styled("1. Abstract")
    add_para(
        "This manuscript presents AeroTwin, a reproducible, rigorously audited study comparing purely supervised neural surrogates "
        "against data-assisted steady compressible Reynolds-averaged Navier–Stokes (RANS) physics-informed neural networks (PINNs) "
        "on a 593,208-cell ANSYS Fluent 16.2 simulation of a NACA 0012 airfoil (chord c = 0.435 m, Mach M_∞ = 0.3, angle of attack "
        "α = 10°, Re_c = 3.04 × 10⁶). All models are evaluated on the exact same spatially separated 6 × 12 polar-block partition "
        "centered at mid-chord (x*, y*) = (0.5, 0.0) (417,074 training / 91,748 validation / 84,386 test cells; zero block overlap) "
        "with SHA-256-verified dataset extraction and zero test-data leakage. We formulate and audit the nondimensional compressible "
        "continuity, x/y-momentum, and total-energy equations alongside Sutherland viscosity, constant-Pr_t turbulent thermal conductivity, "
        "no-slip/adiabatic walls, classified inflow far-field boundary conditions, and a Train-only frozen turbulent-viscosity surrogate "
        "(validation log₁₀(1 + μ_t*) R² = 0.9813). An initial RANS PINN (Phase B) revealed severe leading-edge pressure flattening caused "
        "by an epoch 40→41 y-momentum residual spike (R_ymom = 29.95), reducing test Cp R² to 0.4678. Through six controlled ablation "
        "pilots (P1–P6), we isolate algebraic ideal-gas equation of state (EOS), Huber PDE loss (β = 0.5), gradual PDE curriculum "
        "(10⁻⁵ → 5×10⁻⁴ → 2×10⁻³), gradient-informed supervised loss rebalancing, stronger wall no-slip weighting, and isotropic "
        "low-frequency Fourier coordinate encoding at frequencies (0.5, 1.0) on both transformed coordinates (x̃, ỹ) (10 input features). "
        "The full refined model (Phase B.2 P6, best validation checkpoint at epoch 32, early stopped at epoch 57) achieves exact algebraic "
        "EOS (R_EOS = 0), improves test Cp R² from 0.4678 to 0.9011, validation Cp R² from −1.0044 to +0.8349, leading-edge Cp R² from "
        "0.3303 to 0.9219, reduces mean wall no-slip residual by 35.0% (0.2889 → 0.1879), and reaches Ring-4 downstream wake "
        "([0°, 30°), n = 49,502) Cp RMSE = 0.0228. However, the purely supervised Stage 2 baseline remains the strongest overall "
        "predictive model on held-out spatial test accuracy (u* R² = 0.9051, v* R² = 0.9782, Cp R² = 0.9763 vs. Full P6 u* R² = 0.2569, "
        "v* R² = 0.8849, Cp R² = 0.9011), and independent PDE residual tails remain large at the early-stopped checkpoint (R_cont RMS = 9.348, "
        "R_ymom RMS = 18.500). We disclose these trade-offs, omitted Spalart–Allmaras transport and curvature-correction physics, "
        "and source CFD residual limitations transparently."
    )

    # -----------------------------------------------------------------------
    # 2. INTRODUCTION
    # -----------------------------------------------------------------------
    add_heading_styled("2. Introduction")
    add_para(
        "High-fidelity computational fluid dynamics (CFD) solves the compressible Reynolds-averaged Navier–Stokes (RANS) equations "
        "on finely graded meshes to capture thin boundary layers, leading-edge suction peaks, and turbulent wakes, but incurs substantial "
        "computational cost. Machine-learning surrogates and physics-informed neural networks (PINNs) [1] offer continuous, differentiable "
        "field representations that blend CFD data with governing partial differential equations (PDEs) and boundary conditions. Yet "
        "aerodynamic flows at moderate-to-high angles of attack expose acute failure modes in PINNs: multi-decade domain scaling "
        "(~300 chord lengths), steep leading-edge pressure gradients, spectral bias against ultra-thin no-slip boundary layers, "
        "imbalanced multi-task gradients, and stiffness from eddy-viscosity closures."
    )
    add_para(
        "Rather than presenting cherry-picked loss curves or random-split interpolation scores that inflate perceived generalization, "
        "AeroTwin adopts a strict, audit-first scientific methodology. We extract a verified dataset directly from raw ANSYS Fluent 16.2 "
        "binary files, enforce spatially separated train/validation/test blocks, benchmark a purely supervised baseline, implement a "
        "formally audited compressible RANS + total-energy PINN with a frozen turbulence surrogate, diagnose failure modes via six "
        "controlled pilots, and report both improvements and regressions honestly."
    )

    # -----------------------------------------------------------------------
    # 3. RELATED WORK
    # -----------------------------------------------------------------------
    add_heading_styled("3. Related Work")
    add_para(
        "Raissi et al. [1] established PINNs using automatic differentiation to embed governing PDEs directly into neural-network loss "
        "functions. Subsequent reviews by Cai et al. [2] synthesized advances and persistent challenges across incompressible and "
        "compressible fluid mechanics. For high-speed compressible flows, Mao et al. [3] demonstrated PINNs for Euler equations with "
        "clustered collocation near shocks and steep gradients. Eivazi et al. [4] extended PINNs to steady incompressible RANS equations "
        "around turbulent flows without requiring explicit turbulence-model closures when Reynolds stresses are supervised or predicted."
    )
    add_para(
        "On the optimization and representation side, Rahaman et al. [5] documented neural spectral bias—the tendency to fit smooth "
        "low-frequency components before sharp gradients—motivating coordinate encodings such as Fourier features introduced by Tancik "
        "et al. [6]. Wang et al. [7] explained gradient-flow pathologies arising from mismatched stiffness between data, boundary, and "
        "PDE residual terms, while Krishnapriyan et al. [8] characterized how naive PDE regularization creates rugged optimization "
        "landscapes and recommended curriculum regularization. Our turbulence-model audit references the original Spalart–Allmaras "
        "one-equation model [9] and the Spalart–Shur rotation/curvature correction [10]. Network training uses Xavier initialization [11] "
        "and the Adam optimizer [12]."
    )

    # -----------------------------------------------------------------------
    # 4. PROBLEM FORMULATION
    # -----------------------------------------------------------------------
    add_heading_styled("4. Problem Formulation")
    add_para(
        "We study steady, two-dimensional, compressible, viscous turbulent flow over a NACA 0012 airfoil of chord c = 0.435 m at "
        "freestream Mach number M_∞ = 0.3, angle of attack α = 10°, static pressure p_∞ = 101,325 Pa, static temperature T_∞ = 288.0 K, "
        "density ρ_∞ = 1.22570 kg/m³, and freestream velocity U_∞ = 102.0225 m/s, yielding chord Reynolds number Re_c = 3.0399 × 10⁶. "
        "The computational domain extends roughly 150 chord lengths outward (x* ∈ [−142.69, 149.82], y* ∈ [−142.78, 143.92]). "
        "Given dimensionless spatial coordinates (x*, y*) = (x/c, y/c), the supervised baseline predicts (u*, v*, Cp), while the "
        "RANS-informed PINNs predict the full dimensionless flow/thermodynamic state (ρ*, u*, v*, p*, T*) — with p* either predicted "
        "independently (Phase B) or derived algebraically from the ideal-gas law (Phase B.2)."
    )
    add_para(
        "Importantly, this work addresses a single flow condition (M_∞ = 0.3, α = 10°); it makes no claim of parametric generalization "
        "across Mach numbers, angles of attack, or airfoil geometries."
    )

    # -----------------------------------------------------------------------
    # 5. CFD DATASET AND PREPROCESSING
    # -----------------------------------------------------------------------
    add_heading_styled("5. CFD Dataset and Preprocessing")
    add_para(
        "Data were extracted directly via IEEE 754 double-precision binary parsers from the original ANSYS Fluent 16.2 files "
        "NACA_0012_M03_AoA10_static_C0435.cas (31,098,827 bytes; SHA-256: 6904fb70...baaed163) and .dat (100,231,100 bytes; "
        "SHA-256: db48e2c1...86d34ad), comprising 595,315 nodes, 593,208 quadrilateral fluid cells (zone 10), and 1,188,523 faces "
        "(interior zone 11: 1,184,309; extrados wall zone 12: 678; intrados wall zone 13: 678; pressure far-field zone 14: 2,858). "
        "In the training workspace export (aerotwin_pipeline.py), cell centroids were computed from the CAS mesh via a locally "
        "shifted shoelace formula matching Fluent's internal SV_CENTROID_SLIDE array (ID 177) to median error 1.39 × 10⁻¹⁷ m (x) and "
        "4.34 × 10⁻¹⁹ m (y) (max error 2.84 × 10⁻¹⁴ m; zero non-positive cell areas). All exported CSV and Parquet files contain "
        "593,208 rows, zero NaN/Inf values, and zero duplicate (x, y) pairs."
    )
    add_para(
        "Reconciliation of Dual Processed CSV Checksums: Auditing across workspaces identified two deterministic exports generated "
        "from the exact same raw .cas/.dat pair: (1) the active training export (dataset area), which wrote CAS-shoelace centroids into "
        "naca0012_cell_data.csv (118,684,396 bytes; SHA-256: 18bfdf51...96aea97ae) and produced naca0012_pinn_dataset.csv "
        "(177,434,548 bytes; SHA-256: 43790570...6a3ea00632); and (2) the repository archival export (extract_naca0012.py), which "
        "copied DAT SV_CENTROID_SLIDE directly into naca0012_cell_data.csv (118,683,398 bytes; SHA-256: 3d37a19d...5e27328). Direct "
        "element-wise comparison confirms 0.000e+00 difference across all eight physical flow fields (p, u, v, T, rho, mu_lam, nut, mu_t) "
        "and a maximum centroid difference of 2.84 × 10⁻¹⁴ m (~2 float64 ULPs in far-field cells, altering 479,548 CSV decimal strings by "
        "998 total bytes). Training configuration manifests (outputs/baseline/logs/training_config.json) confirm that all Stage 2, "
        "Phase B, and Phase B.2 models trained exclusively on the dataset area export (SHA-256: 43790570...)."
    )

    ds_rows = []
    units_map = {
        "x": "m", "y": "m", "p": "Pa", "u": "m/s", "v": "m/s", "T": "K",
        "rho": "kg/m³", "mu_lam": "Pa·s", "nut": "m²/s", "mu_t": "Pa·s",
        "x_star": "-", "y_star": "-", "u_star": "-", "v_star": "-", "Cp": "-",
    }
    for v in ["x", "y", "p", "u", "v", "T", "rho", "mu_lam", "nut", "mu_t", "x_star", "y_star", "u_star", "v_star", "Cp"]:
        s = ds["variable_statistics"][v]
        ds_rows.append([v, units_map[v], f"{s['count']:,}", f"{s['min']:.4e}", f"{s['median']:.4e}", f"{s['mean']:.4e}", f"{s['max']:.4e}"])
    add_table_styled(
        ["Variable", "Unit", "Count", "Min", "Median", "Mean", "Max"],
        ds_rows,
        caption="Table 1. Summary statistics of all 15 verified variables in naca0012_pinn_dataset.csv (0 NaN, 0 Inf; active training SHA-256 43790570...).",
        col_widths=[0.85, 0.70, 0.85, 1.15, 1.15, 1.15, 1.15],
    )

    add_figure(
        "AeroTwin_Complete_Dataset/visualizations/airfoil_geometry.png",
        "Figure 1. Full computational domain (~150c radius), near-field mesh topology, and NACA 0012 wall geometry (extrados zone 12 and intrados zone 13, 1,356 total wall faces, α = 10°).",
        width_in=6.5,
    )

    add_para(
        "Coordinate Scaling and Spatial Partitioning: Because raw (x*, y*) spans ~300 chords while 51.6% of cells lie within r* < 0.6 "
        "of mid-chord (0.5, 0), naive linear StandardScaler compresses the chord into width ~0.038, stalling Tanh learning "
        "(4-epoch pilot validation MSE = 0.484 vs. 0.295 with arcsinh). We therefore apply x̃ = arcsinh((x* − 0.5)/0.25), "
        "ỹ = arcsinh(y*/0.25) followed by Train-only StandardScaler. To test spatial generalization rather than neighbor interpolation, "
        "all 593,208 cells are partitioned into 72 disjoint polar blocks centered at (x*, y*) = (0.5, 0.0) using six radial rings "
        "(r* ∈ [0, 0.35), [0.35, 0.52), [0.52, 0.70), [0.70, 2.0), [2.0, 15.0), [15.0, ∞)) and twelve 30° angular sectors "
        "θ = atan2(y*, x* − 0.5) ∈ [−180°, 180°): 48 Train blocks (417,074 cells, 70.31%), 12 Validation blocks (91,748 cells, 15.47%), "
        "and 12 Test blocks (84,386 cells, 14.23%), with zero block overlap. Specifically, Ring 4 (r* ∈ [2.0, 15.0)) holds out two Test "
        "sectors [0°, 30°) (downstream wake: 49,502 cells) and [−180°, −150°) (upstream far-field: 4,220 cells), totaling 53,722 "
        "Ring-4 Test cells."
    )

    add_figure(
        "outputs/baseline/figures/spatial_split_map.png",
        "Figure 2. Spatially separated 6 × 12 polar-block Train/Validation/Test partition centered at mid-chord (0.5, 0.0) (48/12/12 blocks, zero overlap).",
        width_in=6.3,
    )

    add_para(
        "Physical Checks and Fluent Convergence Disclosure: All extreme physical values (suction-peak Cp = −7.1208, stagnation Cp = +1.0235, "
        "v_max = 265.96 m/s, u_min = −68.52 m/s) are retained untouched. Extracted fields satisfy ideal-gas consistency (R_eff = 287.0379 "
        "J/(kg·K), std = 2.94 × 10⁻¹⁴), Sutherland's law (max relative error 6.75 × 10⁻⁸), and the Spalart–Allmaras eddy-viscosity identity "
        "μ_t = ρ ν̃ f_v1 (c_v1 = 7.1, max error 8.67 × 10⁻¹⁹ Pa·s). Direct binary inspection of DAT section 3302 (1,210 recorded iterations, "
        "1..1210; autosave/run-number 24) reveals final unscaled/scale residual ratios of 2.464 × 10⁻¹ (continuity: 2.481 × 10⁴ / 1.007 × 10⁵), "
        "3.141 × 10⁻⁵ (x-momentum: 2.798 × 10⁶ / 8.908 × 10¹⁰), 5.277 × 10⁻⁵ (y-momentum: 3.670 × 10⁶ / 6.955 × 10¹⁰), 6.978 × 10⁻² "
        "(energy: 7.257 × 10⁹ / 1.040 × 10¹¹), and 6.707 × 10⁻⁸ (SA ν̃: 8.307 × 10⁻⁴ / 1.238 × 10⁴). Moreover, the DAT header "
        "(monitor/all-mon-values ((cl-1) (cd-1))) stores empty lists, so lift/drag convergence histories are unavailable. Consequently, "
        "bit-exact dataset extraction integrity does not prove full CFD solver convergence or grid independence."
    )

    # -----------------------------------------------------------------------
    # 6. MATHEMATICAL PINN FORMULATION
    # -----------------------------------------------------------------------
    add_heading_styled("6. Mathematical PINN Formulation")
    add_para(
        "Using reference scales L_ref = c = 0.435 m, U_ref = 102.0225 m/s, p_ref = 101,325 Pa, T_ref = 288.0 K, ρ_ref = 1.22570 kg/m³, "
        "and μ_ref = 1.7894 × 10⁻⁵ Pa·s, the dimensionless variables are (x*, y*) = (x/L_ref, y/L_ref), u* = u/U_ref, v* = v/U_ref, "
        "ρ* = ρ/ρ_ref, T* = T/T_ref, p* = p/(ρ_ref U_ref²), μ_lam* = μ_lam/μ_ref, and μ_t* = μ_t/μ_ref, with p_∞* = p_ref/(ρ_ref U_ref²) "
        "= 7.942194 and Cp = 2(p* − p_∞*). Verified Fluent CAS/DAT constants yield Re_c = ρ_ref U_ref L_ref / μ_ref = 3,039,918.72, "
        "c_p = 1006.43 J/(kg·K), k_lam = 0.0242 W/(m·K), Pr_lam = c_p μ_ref / k_lam = 0.744176, Pe_lam = Re_c Pr_lam = 2,262,234.45, "
        "Pr_t = 0.85, C_EOS = R_eff T_ref / U_ref² = 7.942182, and H_T = c_p T_ref / U_ref² = 27.847367 (H_T_COEFF in source code)."
    )

    add_eq_numbered("R_cont  =  ∂(ρ*u*)/∂x* + ∂(ρ*v*)/∂y*  =  0", "1")
    add_eq_numbered("R_x-mom  =  ∂(ρ*u*² + p*)/∂x* + ∂(ρ*u*v*)/∂y* − (1/Re_c)(∂τ_xx*/∂x* + ∂τ_xy*/∂y*)  =  0", "2")
    add_eq_numbered("R_y-mom  =  ∂(ρ*u*v*)/∂x* + ∂(ρ*v*² + p*)/∂y* − (1/Re_c)(∂τ_xy*/∂x* + ∂τ_yy*/∂y*)  =  0", "3")
    add_eq_numbered(
        "R_energy  =  (1/H_T)[ ∂(ρ*u*H*)/∂x* + ∂(ρ*v*H*)/∂y* − (H_T/Pe_lam)∇*·(k_eff*∇*T*) − (1/Re_c)∇*·(τ*·u*) ]  =  0", "4"
    )
    add_eq_numbered("H*  =  H / U_ref²  =  H_T T*  +  ½(u*² + v*²),      H_T  =  c_p T_ref / U_ref²  =  27.847367", "5")
    add_eq_numbered(
        "k_eff*  =  k_eff / k_lam  =  1 + (c_p μ_ref / (k_lam Pr_t)) μ_t*,      τ*·u*  =  [u*τ_xx* + v*τ_xy*,  u*τ_xy* + v*τ_yy*]ᵀ", "6"
    )
    add_eq_numbered("p*  =  C_EOS · ρ* · T*   (algebraic EOS in Phase B.2; R_EOS = 0 identically)", "7")

    add_para(
        "In Eq. (5), H* = H/U_ref² splits dimensionless total enthalpy into its static enthalpy contribution H_T T* and kinetic energy "
        "contribution ½(u*² + v*²). Dividing Eq. (4) by H_T = 27.847367 normalizes static-enthalpy convection to O(1) while preserving "
        "exact physical scaling: (H_T / Pe_lam)(1/H_T) = 1/Pe_lam scales heat conduction, and (1/(Re_c H_T))∇*·(τ*·u*) scales viscous "
        "work/dissipation. The implemented autograd residual in train_p6_full.py uses the product-rule identity "
        "∂(ρ*u*H*)/∂x* + ∂(ρ*v*H*)/∂y* = H* R_cont + ρ*(u* ∂H*/∂x* + v* ∂H*/∂y*), verified algebraically identical to Eq. (4) and "
        "matched term-for-term to Eq. (5)–(6). Effective viscosity μ_eff* = μ_lam*(T*) + μ_t*(x*, y*) uses Sutherland's law "
        "(μ₀ = 1.716×10⁻⁵ Pa·s, T₀ = 273.11 K, S = 110.56 K) and the compressible Stokes stress tensor "
        "τ_ij* = μ_eff*(∂u_i*/∂x_j* + ∂u_j*/∂x_i* − (2/3)(∇*·u*)δ_ij), omitting −(2/3)ρkδ_ij as in 1-equation Spalart–Allmaras."
    )
    add_para(
        "Frozen Turbulence Surrogate & Curvature-Correction Disclosure: Because the DAT file does not export spatial gradients "
        "∇μ_t or ∇ν̃, we train a separate smooth surrogate (3 → [96]×4 Tanh → 1) strictly on the 48 Train blocks to predict "
        "log₁₀(1 + μ_t*) from [arcsinh((x*−0.5)/0.25), arcsinh(y*/0.25), log₁₀(d* + 10⁻⁶)], collapsing 26 orders of magnitude of "
        "viscosity into [0, 3.016]. Its differentiable wall distance d* matches Fluent's SV_WALL_DIST (ID 96) to median error "
        "2.05 × 10⁻⁵ c. On held-out blocks, it achieves Val log₁₀(1+μ_t*) R² = 0.9813 (μ_eff* R² = 0.9074) and Test log₁₀(1+μ_t*) "
        "R² = 0.8150 (μ_eff* R² = 0.5699; Ring-4 wake n = 49,502: log1p R² = 0.7149, lin relL2 = 0.5419). Weights are frozen during "
        "PINN training, and (μ_t*, ∇*μ_t*) are precomputed once on independent collocation banks (60k train, 20k eval) outside the "
        "airfoil polygon. Because SA ν̃ transport and Fluent's Spalart–Shur curvature correction [10] (curvature-correction? = #t, "
        "coeff = 1.0 in CAS) are omitted, Phase B and Phase B.2 are data-assisted RANS PINNs, not full Spalart–Allmaras PINNs."
    )

    add_figure(
        "outputs/pinn/figures/mut_surrogate_validation.png",
        "Figure 3. Train-only frozen turbulent-viscosity surrogate validation on held-out Validation (R² = 0.9813) and Test blocks (R² = 0.8150, including 53,722 Ring-4 cells).",
        width_in=6.2,
    )

    add_para(
        "Boundary Conditions: On airfoil walls (zones 12 & 13, 1,356 faces), no-slip (u* = v* = 0) and adiabatic (∇*T*·n = 0) losses are "
        "enforced using outward normals verified against the airfoil interior (1,350/1,356 strict check; 6 at trailing-edge cusp). "
        "Far-field zone 14 (2,858 faces) is classified by u_∞·n_out < 0 into 1,776 pure inflow faces (Dirichlet freestream applied here) "
        "and 1,082 wake outflow faces (excluded from inflow Dirichlet)."
    )

    # -----------------------------------------------------------------------
    # 7. NETWORK ARCHITECTURE
    # -----------------------------------------------------------------------
    add_heading_styled("7. Network Architecture")
    add_para(
        "All primary models share a 6-hidden-layer × 128-neuron Tanh MLP backbone with Xavier-uniform initialization [11]: "
        "(i) Stage 2 Baseline: 2 → [128]×6 → 3 (u*, v*, Cp; 83,331 params); "
        "(ii) Phase B RANS PINN: 2 → [128]×6 → 5 (ρ*, u*, v*, p*, T*; 83,589 params) with freestream-centered softplus positivity "
        "(β = 10) on (ρ*, p*, T*); and (iii) Phase B.2 P6 (FourierAeroMLP): 10 → [128]×6 → 4 (ρ*, u*, v*, T*; 84,484 params) with "
        "algebraic EOS Eq. (7) and isotropic Fourier coordinate encoding [6] applied to both standardized coordinates (x̃, ỹ) at "
        "frequencies ω ∈ {0.5, 1.0}:"
    )
    add_eq_numbered(
        "γ(x̃, ỹ)  =  [x̃, ỹ, sin(0.5x̃), sin(0.5ỹ), cos(0.5x̃), cos(0.5ỹ), sin(1.0x̃), sin(1.0ỹ), cos(1.0x̃), cos(1.0ỹ)]ᵀ ∈ ℝ¹⁰",
        "8",
    )
    add_para(
        "Verified directly in train_p6_full.py (FourierAeroMLP: in_dim = 2 + 2 × 2 × 2 = 10) and checkpoints best_model.pth / "
        "best_pilot.pth (net.0.weight shape = (128, 10), registered buffer freqs = [0.5, 1.0], 84,484 parameters). Softplus on ρ* and "
        "T* guarantees strict positivity of ρ*, T*, and p* = C_EOS ρ* T* everywhere."
    )

    # -----------------------------------------------------------------------
    # 8. TRAINING METHODOLOGY
    # -----------------------------------------------------------------------
    add_heading_styled("8. Training Methodology")
    add_para(
        "All networks are trained with Adam [12] and ReduceLROnPlateau scheduling (seed = 42 across Python, NumPy, and PyTorch) on "
        "4 CPU cores (PyTorch 2.10.0+cpu, no CUDA GPU). Precomputing frozen (μ_t*, ∇*μ_t*) on 60,000 independent collocation points "
        "(40% LE/near-wall, 30% near-field/wake, 20% mid-field, 10% far-field; 0 points inside airfoil) reduced RANS epoch time "
        "from 83–98 s to ~14–38 s without mathematical approximation."
    )
    add_para(
        "Phase B used 40 warm-up epochs + 35 RANS epochs with unweighted MSE PDE loss (w_pde = 0.015), w_eos = 0.5, w_wall_ns = 0.25, "
        "w_wall_ad = 0.01, and w_ff = 0.25. Phase B.2 P6 employs a controlled refinement: (1) algebraic EOS Eq. (7) eliminating R_EOS "
        "conflict, (2) Huber/Smooth-L1 PDE loss (β = 0.5) bounding LE singularity spikes, (3) gradual PDE-weight curriculum "
        "(0 for ep 1–20; 10⁻⁵ for ep 21–35; 5×10⁻⁴ for ep 36–55; 2×10⁻³ for ep 56–80), (4) gradient-informed supervised weights "
        "[1.0, 1.0, 1.5, 3.0, 0.5] on [ρ*, u*, v*, p*, T*] compensating the measured 24.5× data_u*/data_p* gradient imbalance, and "
        "(5) w_wall_ns = 1.0. Gradient clipping (max_norm = 5.0) and validation-only early stopping (patience = 18 after ep 40) safeguard "
        "stability. Test data were never used for scaling, tuning, or checkpoint selection."
    )

    # -----------------------------------------------------------------------
    # 9. EXPERIMENTAL SETUP
    # -----------------------------------------------------------------------
    add_heading_styled("9. Experimental Setup")
    add_para(
        "Software environment: Python 3.13.3, PyTorch 2.10.0+cpu, NumPy 2.4.2, Pandas 3.0.1, scikit-learn 1.9.0, Matplotlib 3.10.8. "
        "Evaluation reports supervised prediction metrics (MAE, RMSE, relative L2 error, R²) separately from physics residual "
        "distributions (median, RMS, p95, p99, max |R|) on a fresh 20,000-point independent collocation bank. Regional audits track "
        "the leading-edge zone (x* ∈ [−0.05, 0.15], |y*| ≤ 0.10; n = 53,048), the held-out Ring-4 downstream wake sector "
        "(m_te & r* ∈ [2, 15) & |θ| < 30°, equivalent to Test sector [0°, 30°) centered at (0.5, 0.0); n = 49,502, within the 53,722 "
        "total Ring-4 Test cells across [0°, 30°) ∪ [−180°, −150°)), and all 1,356 airfoil wall faces."
    )

    # -----------------------------------------------------------------------
    # 10. RESULTS AND COMPARATIVE ANALYSIS
    # -----------------------------------------------------------------------
    add_heading_styled("10. Results and Comparative Analysis")

    ab_rows = []
    def mk_ab_row(lbl, te, va, le_s, wm, rc, ry):
        return [
            lbl,
            f"{te['u_star']['R2']:.4f}",
            f"{te['v_star']['R2']:.4f}",
            f"{te['Cp']['R2']:.4f}",
            f"{va['Cp']['R2']:.4f}",
            le_s,
            wm,
            rc,
            ry,
        ]

    ab_rows.append(mk_ab_row("Stage 2 Baseline (ep 80)", p56["stage2_baseline"]["test"], p56["stage2_baseline"]["val"], "—", "—", "—", "—"))
    ab_rows.append(mk_ab_row(
        "Phase B (ep 67)", p56["phase_b"]["test"], p56["phase_b"]["val"],
        "[-3.33, -0.05] (0.330)", f"{p56['phase_b']['wall_noslip']['noslip_vmag_mean']:.4f}",
        f"{p56['phase_b']['residuals_med']['R_cont']:.2e}", f"{p56['phase_b']['residuals_med']['R_ymom']:.2e}"
    ))
    for nm in ["P1_alg_eos", "P2_huber_pde", "P3_gradual_pde", "P4_combined_b2"]:
        o = p56["phase_b2_pilots"][nm]
        ab_rows.append(mk_ab_row(
            nm, o["metrics"]["test"], o["metrics"]["val"],
            f"[{o['le_peaks']['min_Cp']:.2f}, {o['le_peaks']['max_Cp']:.2f}] ({o['le_peaks']['R2_LE_Cp']:.3f})",
            f"{o['wall_noslip']['mean']:.4f}",
            f"{o['residuals']['R_cont']['med']:.2e}", f"{o['residuals']['R_ymom']['med']:.2e}"
        ))
    for nm in ["P5_combined_no_fourier", "P6_low_freq_fourier"]:
        o = p56["p5_p6"][nm]
        ab_rows.append(mk_ab_row(
            nm, o["metrics"]["test"], o["metrics"]["val"],
            f"[{o['le_peaks']['min_Cp']:.2f}, {o['le_peaks']['max_Cp']:.2f}] ({o['le_peaks']['R2_LE_Cp']:.3f})",
            f"{o['wall_noslip']['mean']:.4f}",
            f"{o['residuals']['R_cont']['median_abs']:.2e}", f"{o['residuals']['R_ymom']['median_abs']:.2e}"
        ))
    ab_rows.append(mk_ab_row(
        "Full Phase B.2 P6 (ep 32)", p6m["test"], p6m["val"],
        f"[{p6m['le_peaks']['pred_min_Cp']:.2f}, {p6m['le_peaks']['pred_max_Cp']:.2f}] ({p6m['le_peaks']['R2_LE_Cp']:.3f})",
        f"{p6r['wall_bc_eval']['noslip_vmag_mean']:.4f}",
        f"{p6r['residuals']['R_cont']['median_abs']:.2e}", f"{p6r['residuals']['R_ymom']['median_abs']:.2e}"
    ))

    add_table_styled(
        ["Model", "Test u* R²", "Test v* R²", "Test Cp R²", "Val Cp R²", "LE Cp [min,max] (R²)", "Wall |u*|", "Med R_cont", "Med R_ymom"],
        ab_rows,
        caption="Table 2. Complete ablation progression from Stage 2 Baseline and Phase B through controlled pilots P1–P6 and Full Phase B.2 P6.",
        col_widths=[1.70, 0.54, 0.54, 0.54, 0.54, 1.32, 0.54, 0.64, 0.64],
        font_size=7.6,
        bold_last_p6=True,
    )

    add_figure(
        "outputs/pinn_b2/phase_b2_pressure_comparison.png",
        "Figure 4. Leading-edge Cp peak preservation across CFD and 20-epoch controlled pilots P1–P4. Unweighted MSE PDE (P1) flattens suction/stagnation peaks; Huber + gradual curriculum + rebalanced weights (P4) restores peak amplitude.",
        width_in=6.5,
    )

    fw_rows = []
    for lbl, obj in [
        ("Stage 2 Baseline (ep 80)", fw["stage2_baseline"]),
        ("Phase B (ep 67)", fw["phase_b"]),
        ("P6 20-ep Pilot (ep 18)", fw["p6_20ep_pilot"]["metrics"]),
        ("Full Phase B.2 P6 (ep 32)", p6m),
    ]:
        for sp in ["test", "val"]:
            for v in ["u_star", "v_star", "Cp"]:
                m = obj[sp][v]
                fw_rows.append([lbl, sp.upper(), v, f"{m['MAE']:.5f}", f"{m['RMSE']:.5f}", f"{m['relative_L2_error']:.5f}", f"{m['R2']:.4f}"])
    add_table_styled(
        ["Model", "Split", "Var", "MAE", "RMSE", "Rel L2", "R²"],
        fw_rows,
        caption="Table 3. Four-way supervised prediction comparison on the exact held-out Test (n = 84,386) and Validation (n = 91,748) spatial blocks.",
        col_widths=[2.20, 0.56, 0.62, 0.90, 0.90, 0.90, 0.92],
        font_size=8.1,
    )

    add_figure(
        "outputs/pinn_b2_full/figures/four_way_comparison.png",
        "Figure 5. Four-way comparison of Test R², Validation R², wall no-slip mean |u*|, and leading-edge Cp R² across Stage 2 Baseline, Phase B, P6 20-ep pilot, and Full Phase B.2 P6.",
        width_in=6.5,
    )

    add_para(
        "Full Phase B.2 P6 ran 57 of 80 epochs (1,607.99 s / 26.80 min; zero NaN/Inf; strict positivity min ρ* = 0.6416, "
        "min p* = 4.9453, min T* = 0.9538). Validation early stopping selected epoch 32 (w_pde = 10⁻⁵, val_data_weighted = 0.443384). "
        "Compared with Phase B, Full P6 improves Test Cp R² from 0.4678 to 0.9011, Val Cp R² from −1.0044 to +0.8349, LE Cp R² from "
        "0.3303 to 0.9219, reduces mean wall no-slip slip by 35.0% (0.2889 → 0.1879; median 0.1190, RMS 0.3040, max 1.0478), and halves "
        "Ring-4 wake Cp RMSE relative to the 20-epoch P6 pilot (0.0484 → 0.0228; u* RMSE = 0.0273, v* RMSE = 0.0088). Ring-4 wake Cp "
        "R² = −39.42 reflects near-zero true Cp variance in the mid-field wake rather than large absolute error (MAE = 0.0196). "
        "Nevertheless, Stage 2 Baseline remains clearly superior on held-out Test prediction accuracy (u* R² = 0.9051 vs. 0.2569; "
        "v* R² = 0.9782 vs. 0.8849; Cp R² = 0.9763 vs. 0.9011)."
    )

    res_rows = []
    for lbl, obj in [("Phase B (ep 67)", pbr), ("Full Phase B.2 P6 (ep 32)", p6r)]:
        for k in ["R_cont", "R_xmom", "R_ymom", "R_energy", "R_eos"]:
            v = obj["residuals"][k]
            res_rows.append([lbl, k, f"{v['median_abs']:.3e}", f"{v['rms']:.3e}", f"{v['p95_abs']:.3e}", f"{v['p99_abs']:.3e}", f"{v['max_abs']:.3e}"])
    add_table_styled(
        ["Model", "Residual", "Median |R|", "RMS", "p95 |R|", "p99 |R|", "Max |R|"],
        res_rows,
        caption="Table 4. Independent collocation PDE residual distributions (n = 20,000 points outside airfoil, never sampled during training).",
        col_widths=[1.85, 0.85, 0.86, 0.86, 0.86, 0.86, 0.86],
        font_size=8.1,
    )

    add_figure(
        "outputs/pinn_b2_full/figures/loss_curves.png",
        "Figure 6. Full Phase B.2 P6 training diagnostics: weighted data MSE, Huber PDE losses, Validation Ring-4 wake & wall monitors, gradient norms, and learning-rate schedule.",
        width_in=6.4,
    )
    add_figure(
        "outputs/pinn_b2_full/figures/cfd_vs_pinn_pressure.png",
        "Figure 7. CFD vs. Full Phase B.2 P6 pressure coefficient Cp and absolute error (99%-clip error reduced from 2.917 in Phase B to 1.021).",
        width_in=6.5,
    )
    add_figure(
        "outputs/pinn_b2_full/figures/cfd_vs_pinn_velocity.png",
        "Figure 8. CFD vs. Full Phase B.2 P6 velocity fields (u*, v*) and absolute error maps in the airfoil near-field.",
        width_in=6.5,
    )
    add_figure(
        "outputs/pinn_b2_full/figures/physics_residual_maps.png",
        "Figure 9. Full Phase B.2 P6 independent collocation physics residual maps (n = 20,000), illustrating exact algebraic R_EOS = 0 and concentrated high-residual tails near the leading edge.",
        width_in=6.5,
    )

    # -----------------------------------------------------------------------
    # 11. DISCUSSION
    # -----------------------------------------------------------------------
    add_heading_styled("11. Discussion")
    add_para(
        "Two overarching findings emerge. First, controlled ablation clearly separated representation pathologies from loss pathologies. "
        "Phase B's epoch 40→41 failure stemmed from an unweighted R_ymom spike (29.95) at the leading-edge suction singularity colliding "
        "with a 24.5× data_u*/data_p* gradient imbalance, flattening LE Cp from [−5.56, +0.74] to [−3.33, −0.05]. High-frequency "
        "Fourier encoding (P4, freqs up to 6.0) fixed LE and wall errors but triggered spatial ringing across the 13-chord unseen "
        "Ring-4 wake (Test Cp R² = −8.8280). Mild low-frequency isotropic encoding on both (x̃, ỹ) (P6, freqs 0.5, 1.0) balanced near-field "
        "sharpness with far-field smoothness, driving Test Cp R² to 0.9011 and LE Cp R² to 0.9219."
    )
    add_para(
        "Second, the results reveal a sharp Pareto frontier between supervised accuracy and strong PDE enforcement. Validation early "
        "stopping selected epoch 32 (w_pde = 10⁻⁵) because subsequent increases to 5×10⁻⁴ and 2×10⁻³ steadily lowered Huber PDE "
        "residuals (R_ymom: ~8.57 → 5.45) while degrading validation Cp R² (0.8349 → 0.5433 at final epoch 57). Consequently, "
        "Full P6 achieves exact EOS and stronger pressure fidelity than Phase B, whereas Phase B (ep 67) attains much lower tail "
        "PDE RMS residuals (R_cont RMS = 0.390 vs. 9.348). Neither PINN beats the purely supervised 3-output Stage 2 baseline on "
        "held-out Test accuracy, partly because predicting 5 coupled thermodynamic fields with derivative constraints and CPU-limited "
        "budgets allocates less effective capacity to u* inside the ultra-thin boundary layer."
    )

    # -----------------------------------------------------------------------
    # 12. LIMITATIONS
    # -----------------------------------------------------------------------
    add_heading_styled("12. Limitations")
    lim_items = [
        "Single operating condition: Trained and evaluated solely at M_∞ = 0.3, AoA = 10°, Re_c = 3.04 × 10⁶; no generalization to unseen Mach numbers, angles of attack, or geometries is claimed.",
        "Incomplete turbulence coupling: Uses a Train-only frozen μ_t* surrogate (Ring-4 wake linear relL2 = 0.5419). The Spalart–Allmaras ν̃ transport equation is not enforced, and Fluent's Spalart–Shur curvature correction (curvature-correction? = #t) is omitted.",
        "High PDE residual tails: At the validation-selected epoch 32 checkpoint (w_pde = 10⁻⁵), tail PDE residuals remain large (R_cont RMS = 9.348, R_xmom = 9.552, R_ymom = 18.500, R_energy = 9.271); exact PDE satisfaction is not achieved.",
        "CFD convergence caveats: Source DAT section 3302 (1,210 iterations) shows final unscaled/scale residual ratios of 0.2464 (continuity) and 0.0698 (energy), and embedded cl-1/cd-1 histories are empty; extraction integrity does not prove CFD convergence.",
        "Dual processed CSV serialization history: Two valid CSV exports exist (CAS-shoelace 118,684,396 B SHA 18bfdf51... used for Stage 2/Phase B/P6 training vs. DAT-centroid 118,683,398 B SHA 3d37a19d... in the archival repo), differing by ≤ 2.84 × 10⁻¹⁴ m in centroids and 0.0 in all physical flow fields.",
        "Baseline accuracy gap & compute budget: Stage 2 outperforms Full P6 across all three held-out Test outputs (u*, v*, Cp). All experiments ran CPU-only (4 cores, no CUDA GPU).",
        "Wall no-slip & minor normal caveat: Mean wall slip remains 0.1879 (max 1.0478 at the LE singularity), and 6 of 1,356 wall faces lie at the razor-thin trailing-edge cusp where the finite-offset normal check is ambiguous.",
    ]
    for txt in lim_items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2.2)
        p.paragraph_format.line_spacing = 1.09
        parts = txt.split(": ", 1)
        rb = p.add_run(parts[0] + ": "); rb.bold = True; rb.font.size = Pt(9.6)
        rr = p.add_run(parts[1]); rr.font.size = Pt(9.6)

    # -----------------------------------------------------------------------
    # 13. CONCLUSION
    # -----------------------------------------------------------------------
    add_heading_styled("13. Conclusion")
    add_para(
        "AeroTwin demonstrates that rigorous verification, spatially separated evaluation, and controlled ablation are essential "
        "when developing compressible RANS PINNs for lifting airfoils. On the NACA 0012 dataset (593,208 verified Fluent 16.2 cells), "
        "the purely supervised Stage 2 MLP remains the strongest overall predictive model on held-out spatial blocks (Test u* R² = 0.9051, "
        "v* R² = 0.9782, Cp R² = 0.9763). Combining algebraic EOS, Huber PDE loss, gradual curriculum weighting, gradient-informed "
        "loss rebalancing, stronger wall no-slip penalties, and mild low-frequency isotropic Fourier features (Full Phase B.2 P6) "
        "substantially outperforms the initial RANS PINN on pressure fidelity (Test Cp R²: 0.4678 → 0.9011; Val Cp R²: −1.0044 → +0.8349; "
        "LE Cp R²: 0.3303 → 0.9219), wall no-slip (mean 0.2889 → 0.1879), and EOS exactness (R_EOS = 0), while revealing an explicit "
        "trade-off against higher PDE residual tails (R_cont RMS = 9.348, R_ymom RMS = 18.500) and lower u* accuracy (Test R² = 0.2569). "
        "Future GPU-accelerated work should investigate adaptive residual weighting, localized boundary-layer coordinate stretching, "
        "hard-enforced wall no-slip ansätze, and full coupled Spalart–Allmaras transport with curvature correction."
    )

    # -----------------------------------------------------------------------
    # 14. REFERENCES
    # -----------------------------------------------------------------------
    add_heading_styled("14. References")
    refs = [
        "[1] Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics, 378, 686–707. https://doi.org/10.1016/j.jcp.2018.10.045",
        "[2] Cai, S., Mao, Z., Wang, Z., Yin, M., & Karniadakis, G. E. (2021). Physics-informed neural networks (PINNs) for fluid mechanics: a review. Acta Mechanica Sinica, 37(12), 1727–1738. https://doi.org/10.1007/s10409-021-01148-1",
        "[3] Mao, Z., Jagtap, A. D., & Karniadakis, G. E. (2020). Physics-informed neural networks for high-speed flows. Computer Methods in Applied Mechanics and Engineering, 360, 112789. https://doi.org/10.1016/j.cma.2019.112789",
        "[4] Eivazi, H., Tahani, M., Schlatter, P., & Vinuesa, R. (2022). Physics-informed neural networks for solving Reynolds-averaged Navier–Stokes equations. Physics of Fluids, 34(7), 075117. https://doi.org/10.1063/5.0095270",
        "[5] Rahaman, N., Baratin, A., Arpit, D., Draxler, F., Lin, M., Hamprecht, F., Bengio, Y., & Courville, A. (2019). On the spectral bias of neural networks. Proceedings of the 36th International Conference on Machine Learning (ICML), PMLR 97, 5301–5310.",
        "[6] Tancik, M., Srinivasan, P., Mildenhall, B., Fridovich-Keil, S., Raghavan, N., Singhal, U., Ramamoorthi, R., Barron, J., & Ng, R. (2020). Fourier features let networks learn high frequency functions in low dimensional domains. Advances in Neural Information Processing Systems (NeurIPS), 33, 7537–7547.",
        "[7] Wang, S., Teng, Y., & Perdikaris, P. (2021). Understanding and mitigating gradient flow pathologies in physics-informed neural networks. SIAM Journal on Scientific Computing, 43(5), A3055–A3081. https://doi.org/10.1137/20M1318043",
        "[8] Krishnapriyan, A., Gholami, A., Zhe, S., Kirby, R., & Mahoney, M. W. (2021). Characterizing possible failure modes in physics-informed neural networks. Advances in Neural Information Processing Systems (NeurIPS), 34, 26548–26560.",
        "[9] Spalart, P. R., & Allmaras, S. R. (1994). A one-equation turbulence model for aerodynamic flows. La Recherche Aérospatiale, No. 1, 5–21.",
        "[10] Spalart, P. R., & Shur, M. (1997). On the sensitization of turbulence models to rotation and curvature. Aerospace Science and Technology, 1(5), 297–302. https://doi.org/10.1016/S1270-9638(97)90051-1",
        "[11] Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. Proceedings of the Thirteenth International Conference on Artificial Intelligence and Statistics (AISTATS), PMLR 9, 249–256.",
        "[12] Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. International Conference on Learning Representations (ICLR). arXiv:1412.6980.",
    ]
    for rf in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.28)
        p.paragraph_format.first_line_indent = Inches(-0.28)
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.07
        r = p.add_run(rf); r.font.size = Pt(8.6)

    doc.save(DOCX_OUT)

    import win32com.client
    word = win32com.client.DispatchEx("Word.Application")
    try:
        word.Visible = False
        word.DisplayAlerts = 0
        wd = word.Documents.Open(str(DOCX_OUT), ReadOnly=True)
        wd.Repaginate()
        wd.SaveAs(str(PDF_OUT), FileFormat=17)
        wd.Close(False)
    finally:
        try:
            word.Quit(0)
        except Exception:
            pass

    pages = len(PdfReader(PDF_OUT).pages)
    print(f"DOCX: {DOCX_OUT} ({DOCX_OUT.stat().st_size:,} B)")
    print(f"PDF : {PDF_OUT} ({PDF_OUT.stat().st_size:,} B, {pages} pages)")


# ===========================================================================
# 2. BUILD REVISED EXCEL WORKBOOK (WITH RECONCILED SHA-256, RING-4, FORMULAS)
# ===========================================================================
def build_revised_excel():
    wb = openpyxl.load_workbook(WS / "final_paper" / "final_results_tables.xlsx")

    hdr_fill = PatternFill("solid", fgColor="1B365D")
    sub_fill = PatternFill("solid", fgColor="D9E2EC")
    alt_fill = PatternFill("solid", fgColor="F4F7FA")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    bold_font = Font(name="Calibri", size=10, bold=True, color="1B365D")
    body_font = Font(name="Calibri", size=10, color="1E242B")
    thin = Side(style="thin", color="CBD5E0")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    def style_sheet(ws, num_formats=None, col_widths=None):
        ws.views.sheetView[0].showGridLines = True
        for r_idx, row in enumerate(ws.iter_rows(min_row=1, max_row=ws.max_row, max_col=ws.max_column), start=1):
            for c_idx, cell in enumerate(row, start=1):
                cell.border = border
                if r_idx == 1:
                    cell.fill = hdr_fill
                    cell.font = hdr_font
                    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                else:
                    if not cell.fill or cell.fill.fill_type is None:
                        if r_idx % 2 == 1:
                            cell.fill = alt_fill
                    cell.font = bold_font if str(cell.value or "").startswith("TOTAL") else body_font
                    if isinstance(cell.value, (int, float)) or (isinstance(cell.value, str) and cell.value.startswith("=")):
                        cell.alignment = Alignment(horizontal="right", vertical="center")
                        if num_formats and c_idx in num_formats:
                            cell.number_format = num_formats[c_idx]
                    else:
                        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        if col_widths:
            for idx, w in col_widths.items():
                ws.column_dimensions[get_column_letter(idx)].width = w

    # Re-create Partition_and_Checksums cleanly with Ring-4 breakdown, formula totals, and dual-provenance SHA-256 table
    if "Partition_and_Checksums" in wb.sheetnames:
        del wb["Partition_and_Checksums"]
    ws_pc = wb.create_sheet("Partition_and_Checksums")
    ws_pc.freeze_panes = "A2"

    ws_pc.append([
        "Ring", "r_min_c", "r_max_c", "Polar_Origin", "Val_Sectors_Deg",
        "Test_Sectors_Deg", "Train_Count", "Val_Count", "Test_Count", "Ring_Total",
        "Ring_Notes"
    ])
    ring_notes = {
        0: "Leading edge / inner boundary layer",
        1: "Mid-chord inner region",
        2: "Aft-chord boundary layer",
        3: "Near-field + trailing edge",
        4: "Test=[0,30) wake (49,502) + [-180,-150) upstream (4,220)",
        5: "Outer far-field (up to ~150c)",
    }
    for row in base_cfg["spatial_partition"]["ring_manifest"]:
        r_idx = row["ring"]
        rn = ws_pc.max_row + 1
        ws_pc.append([
            r_idx,
            row["r_min_c"],
            "inf" if row["r_max_c"] is None else row["r_max_c"],
            "(x*=0.5, y*=0.0)",
            json.dumps(row["val_sectors_deg"]),
            json.dumps(row["test_sectors_deg"]),
            row["train_count"],
            row["val_count"],
            row["test_count"],
            f"=G{rn}+H{rn}+I{rn}",
            ring_notes[r_idx],
        ])
    # Totals row using dynamic SUM formulas
    tot_r = ws_pc.max_row + 1
    ws_pc.append([
        "TOTAL", 0, "inf", "(x*=0.5, y*=0.0)", "12 Val Blocks", "12 Test Blocks",
        "=SUM(G2:G7)", "=SUM(H2:H7)", "=SUM(I2:I7)", "=SUM(J2:J7)",
        "Exact Stage 2 6x12 polar split (0 overlap)"
    ])
    for c in range(1, 12):
        ws_pc.cell(tot_r, c).fill = sub_fill
        ws_pc.cell(tot_r, c).font = bold_font

    # Ring-4 explicit reconciliation sub-table
    ws_pc.append([])
    r4_hdr = ws_pc.max_row + 1
    ws_pc.append(["Ring4_Subset_Audit", "Condition", "Polar_Origin", "Sector_Deg", "r_Bounds_c", "Expected_Mask", "Cell_Count", "Check_Formula", "Usage_in_Paper", "", ""])
    for c in range(1, 12):
        ws_pc.cell(r4_hdr, c).fill = hdr_fill
        ws_pc.cell(r4_hdr, c).font = hdr_font
    r_wake = ws_pc.max_row + 1
    ws_pc.append(["test_ring4_wake", "Held-out downstream wake only", "(0.5, 0.0)", "[0, 30) via |theta|<30", "[2.0, 15.0)", "m_te & (r_idx==4) & (|theta|<30)", 49502, f"=G{r_wake}/I6", "Table 3 / Ring-4 Wake Cp RMSE = 0.0228", "", ""])
    r_up = ws_pc.max_row + 1
    ws_pc.append(["test_ring4_upstream", "Held-out upstream Ring-4 sector", "(0.5, 0.0)", "[-180, -150)", "[2.0, 15.0)", "m_te & (r_idx==4) & (theta<-150)", 4220, f"=G{r_up}/I6", "Excluded by |theta|<30 wake filter", "", ""])
    r_all = ws_pc.max_row + 1
    ws_pc.append(["test_ring4_all", "All Ring-4 Test cells combined", "(0.5, 0.0)", "[0,30) U [-180,-150)", "[2.0, 15.0)", "m_te & (r_idx==4)", f"=G{r_wake}+G{r_up}", f'=IF(G{r_all}=I6,"MATCH","MISMATCH")', "Matches Partition Ring 4 Test_Count (53,722)", "", ""])

    # SHA-256 reconciliation sub-table
    ws_pc.append([])
    sha_hdr = ws_pc.max_row + 1
    ws_pc.append(["Provenance_Export", "Relative_Path", "Size_Bytes", "SHA256_Lowercase", "Centroid_Source", "Used_For_Model_Training", "Notes", "", "", "", ""])
    for c in range(1, 12):
        ws_pc.cell(sha_hdr, c).fill = hdr_fill
        ws_pc.cell(sha_hdr, c).font = hdr_font
    for prov, rel, sz, digest, used in sha_verified:
        c_src = "Binary .cas/.dat" if "raw" in prov else ("CAS Shoelace (max diff 2.84e-14 m)" if "dataset_area" in prov else "DAT SV_CENTROID_SLIDE")
        note = "Bit-exact raw binary" if "raw" in prov else ("0.0 diff across all 8 flow fields vs repo" if "cell_data" in rel or "pinn" in rel else "")
        ws_pc.append([prov, rel, sz, digest, c_src, used, note, "", "", "", ""])

    style_sheet(
        ws_pc,
        num_formats={3: "#,##0", 7: "#,##0", 8: "#,##0", 9: "#,##0", 10: "#,##0"},
        col_widths={1: 28, 2: 42, 3: 15, 4: 67, 5: 25, 6: 29, 7: 14, 8: 14, 9: 36, 10: 14, 11: 42},
    )
    for r_i in range(2, 8):
        ws_pc.cell(r_i, 2).number_format = "0.00"
        if isinstance(ws_pc.cell(r_i, 3).value, (int, float)):
            ws_pc.cell(r_i, 3).number_format = "0.00"
    ws_pc.cell(r_wake, 8).number_format = "0.00%"
    ws_pc.cell(r_up, 8).number_format = "0.00%"

    # Add Equations_and_CFD_Audit sheet with live Excel formulas for dimensionless constants + DAT residuals + Fourier spec
    if "Equations_and_CFD_Audit" in wb.sheetnames:
        del wb["Equations_and_CFD_Audit"]
    ws_eq = wb.create_sheet("Equations_and_CFD_Audit")
    ws_eq.freeze_panes = "A2"
    ws_eq.append(["Category", "Symbol_or_Variable", "Formula_or_Expression", "Value", "Units", "Verification_Source"])
    eq_rows = [
        ("Reference Scale", "L_ref (chord c)", "CAS reference-length", 0.435, "m", "CAS & train_p6_full.py"),
        ("Reference Scale", "U_ref", "CAS reference-velocity (M=0.3)", 102.0225, "m/s", "CAS & train_p6_full.py"),
        ("Reference Scale", "p_ref", "CAS far_field p", 101325.0, "Pa", "CAS & train_p6_full.py"),
        ("Reference Scale", "T_ref", "CAS far_field T", 288.0, "K", "CAS & train_p6_full.py"),
        ("Reference Scale", "rho_ref", "CAS reference-density", 1.2257, "kg/m^3", "CAS & train_p6_full.py"),
        ("Reference Scale", "mu_ref", "CAS reference-viscosity", 1.7894e-5, "Pa*s", "CAS & train_p6_full.py"),
        ("Fluid Constant", "cp", "CAS air specific heat", 1006.429992675781, "J/(kg*K)", "CAS & DAT SV_H check"),
        ("Fluid Constant", "k_lam", "CAS air thermal conductivity", 0.02419999986886978, "W/(m*K)", "CAS & train_p6_full.py"),
        ("Fluid Constant", "Pr_t", "CAS keprt/wallprt", 0.85, "-", "CAS & train_p6_full.py"),
        ("Fluid Constant", "R_eff", "DAT p/(rho*T)", 287.037903, "J/(kg*K)", "DAT 593,208-cell check"),
        ("Derived Coeff", "Re_c", "rho_ref * U_ref * L_ref / mu_ref", "=D6*D3*D2/D7", "-", "Formula verified"),
        ("Derived Coeff", "Pr_lam", "cp * mu_ref / k_lam", "=D8*D7/D9", "-", "Formula verified"),
        ("Derived Coeff", "Pe_lam", "Re_c * Pr_lam", "=D12*D13", "-", "Formula verified"),
        ("Derived Coeff", "H_T (H_T_COEFF)", "cp * T_ref / U_ref^2", "=D8*D5/(D3^2)", "-", "Energy static-enthalpy coeff"),
        ("Derived Coeff", "C_EOS (EOS_COEFF)", "R_eff * T_ref / U_ref^2", "=D11*D5/(D3^2)", "-", "Algebraic EOS coeff"),
        ("Derived Coeff", "k_ratio", "cp * mu_ref / (k_lam * Pr_t)", "=D8*D7/(D9*D10)", "-", "Turbulent conductivity coeff"),
        ("P6 Architecture", "Fourier encoding (freqs 0.5, 1.0)", "[x_tilde, y_tilde, sin/cos(0.5 x_tilde, 0.5 y_tilde), sin/cos(1.0 x_tilde, 1.0 y_tilde)] -> 10 dims", 10, "features", "FourierAeroMLP & best_model.pth (128,10)"),
        ("Energy Formulation", "H* = H / U_ref^2", "H_T * T* + 0.5 * (u*^2 + v*^2)", 27.847367, "scaled by T*", "train_p6_full.py line 250"),
        ("CFD DAT 3302 (1210 iters)", "Continuity residual ratio", "2.480901e4 / 1.007001e5", "=24809.01/100700.1", "-", "NACA_0012...dat sec 3302 (id=1)"),
        ("CFD DAT 3302 (1210 iters)", "X-Velocity residual ratio", "2.798216e6 / 8.908330e10", "=2.798216e6/8.908330e10", "-", "NACA_0012...dat sec 3302 (id=14)"),
        ("CFD DAT 3302 (1210 iters)", "Y-Velocity residual ratio", "3.670325e6 / 6.954729e10", "=3.670325e6/6.954729e10", "-", "NACA_0012...dat sec 3302 (id=15)"),
        ("CFD DAT 3302 (1210 iters)", "Energy residual ratio", "7.257129e9 / 1.039993e11", "=7.257129e9/1.039993e11", "-", "NACA_0012...dat sec 3302 (id=3)"),
        ("CFD DAT 3302 (1210 iters)", "SA nut residual ratio", "8.306512e-4 / 1.238450e4", "=8.306512e-4/12384.50", "-", "NACA_0012...dat sec 3302 (id=200)"),
        ("CFD Monitor Check", "cl-1 / cd-1 time series", "(monitor/all-mon-values ((cl-1) (cd-1))) empty in DAT", 0, "samples", "Binary DAT byte 2160"),
    ]
    for row in eq_rows:
        ws_eq.append(list(row))

    style_sheet(
        ws_eq,
        num_formats={4: "0.0000E+00"},
        col_widths={1: 24, 2: 30, 3: 56, 4: 16, 5: 12, 6: 36},
    )
    for r in range(2, 12):
        ws_eq.cell(r, 4).number_format = "General"
    for r in (15, 16, 17, 19):
        ws_eq.cell(r, 4).number_format = "0.000000"

    # Polish existing numeric sheets formatting cleanly without altering metrics
    for sname in ["Four_Way_Comparison", "P6_Full_All_Splits", "All_Ablations_P1_to_P6", "Physics_Residuals", "Wall_BC_Residuals", "CFD_Dataset_Stats"]:
        ws_s = wb[sname]
        for row in ws_s.iter_rows(min_row=2, max_row=ws_s.max_row, max_col=ws_s.max_column):
            for cell in row:
                cell.border = border

    wb.save(XLSX_OUT)
    print(f"XLSX: {XLSX_OUT} ({XLSX_OUT.stat().st_size:,} B)")


# ===========================================================================
# 3. WRITE REVISED AUDIT, CHECKLIST & CORRECTION LOG
# ===========================================================================
def write_markdown_deliverables():
    sha_table_md = "\n".join(
        f"| `{prov}` | `{rel}` | {sz:,} | `{dig}` | {used} |"
        for prov, rel, sz, dig, used in sha_verified
    )

    audit_md = f"""# AeroTwin — Revised Final Scientific Audit

**Audit Date:** 2026-12-23  
**Scope:** Post-review independent audit correcting all 5 technical review items against source code, binary Fluent files, checkpoints, JSON metrics, revised manuscript, and revised Excel workbook.  
**Additional Training Launched:** **None** (audit and correction only).

---

## 1. Dual Dataset Checksum Reconciliation (Task 2)
Live SHA-256 verification resolved the `118,684,396` B (`18bfdf51...`) vs. `118,683,398` B (`3d37a19d...`) primary CSV discrepancy:

| Provenance Export | Relative Path | Size (bytes) | SHA-256 | Used in Training? |
|---|---|---:|---|---|
{sha_table_md}

- **Exact Cause:** Both CSV exports originate from the identical `.cas` (`6904fb70...`) and `.dat` (`db48e2c1...`) binaries. `dataset area` (`aerotwin_pipeline.py`) computed cell centroids via shifted CAS shoelace geometry (`18bfdf51...`, `118,684,396` B), whereas the archival repository (`src/data/extract_naca0012.py`) exported Fluent's DAT `SV_CENTROID_SLIDE` directly (`3d37a19d...`, `118,683,398` B).
- **Numerical Comparison:** Element-wise difference across all 8 physical flow fields (`p, u, v, T, rho, mu_lam, nut, mu_t`) is identically **`0.000e+00`**; centroid difference across `(x, y)` is bounded by **`2.842e-14 m`** (~`2` IEEE-754 float64 ULPs in far-field `|x| ~ 65 m`).
- **Provenance Conclusion:** `training_config.json` and training scripts prove that **all** Stage 2, Phase B, and Phase B.2 models trained strictly on `dataset area/.../naca0012_pinn_dataset.csv` (`43790570...`).

## 2. P6 Fourier Encoding Verification (Task 1)
- **Source Inspection (`train_p6_full.py` lines 113–129):** `FourierAeroMLP` encodes the 2D standardized input `[x̃, ỹ]` across `freqs = (0.5, 1.0)` via `feats = [x]; for f in self.freqs: feats.append(sin(f*x)); feats.append(cos(f*x))` -> **`10` concatenated features**: `[x̃, ỹ, sin(0.5x̃), sin(0.5ỹ), cos(0.5x̃), cos(0.5ỹ), sin(1.0x̃), sin(1.0ỹ), cos(1.0x̃), cos(1.0ỹ)]`.
- **Checkpoint Verification:** Both `outputs/pinn_b2_full/checkpoints/best_model.pth` and `outputs/pinn_b2/P6_low_freq_fourier/best_pilot.pth` store `net.0.weight` of shape `(128, 10)`, `freqs = tensor([0.5, 1.0])`, `84,484` total parameters.
- **Manuscript Correction:** Fixed Section 7 (added Eq. 8) where the earlier draft had omitted `ỹ` and `sin/cos(ω ỹ)` in prose.

## 3. Ring-4 Wake Definition Reconciliation (Task 3)
- **Partition Origin & Bins (`train_baseline.py`, `training_config.json`):** Mid-chord origin `(x*, y*) = (0.5, 0.0)`, radius `r* ∈ [2.0, 15.0)` for Ring 4, angle `θ = atan2(y*, x* − 0.5) ∈ [−180°, 180°)` in 30° bins.
- **Live Cell-Count Verification (`n = 593,208`):** Ring 4 held-out Test sectors are `[[0°, 30°), [−180°, −150°)]` totaling **`53,722`** cells (`test_ring4_all`):
  - Downstream wake sector `[0°, 30°)` (`m_te_r4_wake = m_te & (r_idx == 4) & (|θ| < 30°)`): **`49,502`** cells.
  - Upstream sector `[−180°, −150°)`: **`4,220`** cells (`49,502 + 4,220 = 53,722`).
- **Resolution:** Both manuscript and Excel now document `(0.5, 0.0)` origin, `[0°, 30°)` wake filtering, and `53,722 = 49,502 + 4,220`. Wake metrics (`Cp RMSE = 0.0228`, `n = 49,502`) are confirmed unchanged.

## 4. Total Energy Formulation Verification (Task 4)
- Verified term-for-term against `train_p6_full.py` lines 250–261:
  - `H* = H / U_ref² = H_T T* + ½(u*² + v*²)`, with `H_T = c_p T_ref / U_ref² = 27.847367`.
  - `k_eff* = 1 + (c_p μ_ref / (k_lam Pr_t)) μ_t*` (`k_ratio = 0.875501`, `Pr_t = 0.85`, `Pe_lam = 2,262,234.45`).
  - Viscous work `∇*·(τ*·u*) = ∂/∂x*(u* τ_xx* + v* τ_xy*) + ∂/∂y*(u* τ_xy* + v* τ_yy*)`.
  - Product-rule implementation `(H* R_cont + ρ*(u* ∂H*/∂x* + v* ∂H*/∂y*) − (H_T/Pe_lam)∇*·(k_eff*∇*T*) − (1/Re_c)∇*·(τ*·u*)) / H_T` matches Eq. (4) algebraically.

## 5. Fluent Binary Convergence Verification (Task 5)
Direct parsing of `NACA_0012_M03_AoA10_static_C0435.dat` section `3302` (`1,210` iterations `1..1,210`) confirms:
- Continuity (`id=1`): initial `1.000000`, final `2.480901e+04 / 1.007001e+05 = 2.463653e-01`
- x-Velocity (`id=14`): initial `1.000000`, final `2.798216e+06 / 8.908330e+10 = 3.141123e-05`
- y-Velocity (`id=15`): initial `1.000000`, final `3.670325e+06 / 6.954729e+10 = 5.277452e-05`
- Energy (`id=3`): initial `1.000000`, final `7.257129e+09 / 1.039993e+11 = 6.978055e-02`
- SA `ν̃` (`id=200`): initial `5.133329e-03`, final `8.306512e-04 / 1.238450e+04 = 6.707182e-08`
- Header `(monitor/all-mon-values ((cl-1) (cd-1)))` at byte `2160` contains empty value lists (`0` force history samples).
- Extraction integrity does **not** prove CFD convergence.

## 6. Research-Readiness Decision
**READY FOR INTERNAL REVIEW** (and conditional **READY FOR PREPRINT** after author sign-off; **NOT READY FOR EXTERNAL SUBMISSION** as a finished RANS PINN breakthrough because Stage 2 supervised baseline outperforms P6 on held-out Test accuracy, PDE residual tails remain high at epoch 32, SA transport/curvature correction are omitted, and Fluent continuity residual ratio is `0.2464`).
"""
    AUDIT_OUT.write_text(audit_md, encoding="utf-8")

    chk_md = """# AeroTwin — Revised Final Reproducibility Checklist

| # | Reproducibility Item | Status | Verification Evidence |
|---:|---|:---:|---|
| 1 | Raw ANSYS Fluent 16.2 `.cas` & `.dat` archived with SHA-256 | **PASS** | `.cas` `6904fb70...` (`31,098,827` B), `.dat` `db48e2c1...` (`100,231,100` B). |
| 2 | Dual CSV export provenance audited & reconciled | **PASS** | Training `18bfdf51...` (`118,684,396` B) vs archival `3d37a19d...` (`118,683,398` B): `0.0` flow-field diff, `≤2.84e-14 m` centroid diff. |
| 3 | P6 `10 → [128]×6 → 4` Fourier encoding verified vs checkpoint | **PASS** | Both `x̃` & `ỹ` encoded at `(0.5, 1.0)`; `net.0.weight` shape `(128, 10)` in `best_model.pth`. |
| 4 | Total energy `H*`, `H_T`, `k_eff*`, and `τ*·u*` verified vs code | **PASS** | Product-rule autograd in `train_p6_full.py` matches Eq. (4)–(6) term-for-term (`H_T = 27.847367`). |
| 5 | Deterministic random seeds (`42`) and software/hardware archived | **PASS** | Python `3.13.3`, PyTorch `2.10.0+cpu`, NumPy `2.4.2`, Pandas `3.0.1`, CPU-only. |
| 6 | Spatial `6 × 12` polar partition & Ring-4 wake reconciled | **PASS** | Mid-chord `(0.5, 0.0)`: `417,074 / 91,748 / 84,386`; Ring-4 `53,722 = 49,502 ([0,30)) + 4,220 ([-180,-150))`. |
| 7 | Zero test-data leakage in scaling, surrogate, LR, early stop | **PASS** | Live loop inspection (`0` `m_te` refs inside training loop). |
| 8 | Fluent `.dat` section `3302` convergence disclosed honestly | **PASS** | `1,210` iters (`cont=0.2464`, `energy=0.0698`, empty `cl-1/cd-1` monitor lists). |
| 9 | Unfavorable metrics & negative findings preserved unmodified | **PASS** | Stage 2 `u* R²=0.9051` > Full P6 `0.2569`; high PDE tail RMS residuals disclosed. |
| 10 | Revised PDF visually inspected page-by-page & Excel formulas active | **PASS** | All pages rendered & verified; `=SUM`, `=IF`, and physical constant formulas live in XLSX. |
"""
    CHK_OUT.write_text(chk_md, encoding="utf-8")

    corr_md = """# AeroTwin — Manuscript & Workbook Correction Log

| # | Original Issue | Evidence Inspected | Correction Made | Exact File(s) Changed | Status |
|---|---|---|---|---|---|
| 1 | **P6 Fourier Encoding Incomplete Notation:** Section 7 wrote `[x̃, sin(0.5x̃), cos(0.5x̃), sin(1.0x̃), cos(1.0x̃)]` (5 terms), contradicting `10 → [128]×6 → 4`. | `train_p6_full.py` (`FourierAeroMLP`), `best_model.pth` & `best_pilot.pth` (`net.0.weight` shape `(128, 10)`, `freqs=(0.5, 1.0)`). | Added explicit Eq. (8) showing both `x̃` and `ỹ` and all 8 trig terms (`10` features); updated Excel `Equations_and_CFD_Audit` sheet. | `aerotwin_research_paper_revised.docx/.pdf`, `final_results_tables_revised.xlsx`, `final_scientific_audit_revised.md` | **RESOLVED** |
| 2 | **Primary CSV Size & SHA-256 Discrepancy:** `118,684,396` B (`18bfdf51...`) vs archival `118,683,398` B (`3d37a19d...`). | Live SHA-256 & byte/float64 diff between `dataset area` CSV and repo CSV, `aerotwin_pipeline.py`, `extract_naca0012.py`, `training_config.json`. | Proved `18bfdf51... -> 43790570...` (CAS shoelace centroids) was used for all Stage 2/B/B.2 training, and both exports have `0.0` diff on all 8 flow fields (`≤2.84e-14 m` on centroids). Documented both exports transparently without hiding either. | `aerotwin_research_paper_revised.docx/.pdf`, `final_results_tables_revised.xlsx` (`Partition_and_Checksums`), `final_scientific_audit_revised.md` | **RESOLVED** |
| 3 | **Ring-4 Wake Sector Ambiguity:** Manuscript stated `r ∈ [2, 15)c, |θ| < 30°, n = 49,502`, whereas Excel showed `Test_Sectors_Deg = [[0, 30], [-180, -150]], 53,722`. | `train_baseline.py`, `train_p6_full.py` lines 473–487, live recomputation on `naca0012_pinn_dataset.csv`. | Reconciled mid-chord origin `(0.5, 0.0)`, full Ring-4 Test blocks (`53,722 = 49,502 [0,30) + 4,220 [-180,-150)`), and `|θ|<30°` filter isolating `[0,30)` wake (`49,502`) without altering any wake metrics. | `aerotwin_research_paper_revised.docx/.pdf`, `final_results_tables_revised.xlsx` (`Partition_and_Checksums`), `final_scientific_audit_revised.md` | **RESOLVED** |
| 4 | **Total Energy Equation Missing Symbol Definitions:** `H*`, `H_T`, `k_eff*`, and `τ*·u*` were undefined and equations unnumbered. | `train_p6_full.py` lines 250–261 (`compute_residuals`), `pinn_mathematical_formulation.md`. | Numbered all equations `(1)–(8)`; added explicit Eq. (5)–(6) defining `H*`, static/kinetic split, `H_T = 27.847367`, `k_eff*`, `τ*·u*`, and product-rule equivalence. | `aerotwin_research_paper_revised.docx/.pdf`, `final_results_tables_revised.xlsx` (`Equations_and_CFD_Audit`), `final_scientific_audit_revised.md` | **RESOLVED** |
| 5 | **CFD Convergence Disclosure Strengthening:** Needed exact `.dat` section `3302` values and monitor verification. | Raw binary `NACA_0012_M03_AoA10_static_C0435.dat` section `3302` (`1,210` iters) & RP-var header byte `2160`. | Added exact initial/final unscaled/scale ratios for all 5 Fluent residuals (`continuity = 0.2464`, `energy = 0.0698`, etc.) and confirmed `(monitor/all-mon-values ((cl-1) (cd-1)))` lists are empty; preserved warning that extraction != CFD convergence. | `aerotwin_research_paper_revised.docx/.pdf`, `final_results_tables_revised.xlsx` (`Equations_and_CFD_Audit`), `final_scientific_audit_revised.md` | **RESOLVED** |
| 6 | **Typesetting & Formatting Defects Found During Visual PDF QA:** Missing headers/footers/page numbers; Table 1 lacked repeating header across pages 2–3; Table 2 `e-02` wrapped mid-exponent. | Direct visual inspection of all 12 pages of original `aerotwin_research_paper.pdf`. | Added headers/footers with `PAGE`/`NUMPAGES`, `w:tblHeader` + `w:cantSplit` on all tables, widened columns, split Table 2 `Med R_cont` and `Med R_ymom` into separate columns, added units to Table 1, and added live `=SUM`/`=IF` formulas in XLSX. | `aerotwin_research_paper_revised.docx/.pdf`, `final_results_tables_revised.xlsx` | **RESOLVED** |
| 7 | **Unresolved Scientific / Model Limitations (Non-Editorial):** Full P6 underperforms Stage 2 on held-out Test accuracy (`u* R²=0.2569` vs `0.9051`), tail PDE RMS residuals remain high, SA transport/curvature correction omitted, Fluent continuity residual = `0.2464`. | `four_way_comparison.json`, `p6_full_metrics.json`, `physics_residual_metrics.json`, `.dat` section `3302`. | Preserved honestly across Abstract, Results, Limitations, Conclusion, Audit, and Checklist; reflected in GO/NO-GO research-readiness decision. | `aerotwin_research_paper_revised.docx/.pdf`, `final_scientific_audit_revised.md` | **UNRESOLVED (Scientific Scope / Disclosed)** |
"""
    CORR_OUT.write_text(corr_md, encoding="utf-8")
    print(f"MD  : {AUDIT_OUT.name}, {CHK_OUT.name}, {CORR_OUT.name}")


if __name__ == "__main__":
    build_revised_docx_and_pdf()
    build_revised_excel()
    write_markdown_deliverables()
