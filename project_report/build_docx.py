"""
Builds a formal, publication-grade Microsoft Word (.docx) technical report:
Proactive_Thermal_Runaway_Early_Detection_Report.docx
"""

from pathlib import Path
from docx import Document
from docx.shared import Mm, Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

BASE_DIR = Path(__file__).resolve().parent
ASSETS = BASE_DIR / "assets"
OUT_DOCX = BASE_DIR / "Proactive_Thermal_Runaway_Early_Detection_Report.docx"

NAVY = RGBColor(0x0F, 0x29, 0x42)
SLATE = RGBColor(0x33, 0x41, 0x55)
DARK = RGBColor(0x11, 0x18, 0x27)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)

BODY_FONT = "Cambria"
UI_FONT = "Segoe UI"
MONO_FONT = "Consolas"


def set_cell_margins(cell, top=80, bottom=80, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_cell_shading(cell, hex_color):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for side, spec in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        el = OxmlElement(f"w:{side}")
        if spec is None:
            el.set(qn("w:val"), "none")
        else:
            val, sz, color = spec
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        tcBorders.append(el)
    tcPr.append(tcBorders)


def set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def add_bottom_border(paragraph, color="0F2942", sz=12):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(sz))
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), color)
    pBdr.append(bottom)
    pPr.append(pBdr)


def add_top_border(paragraph, color="CBD5E1", sz=6):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    top = OxmlElement("w:top")
    top.set(qn("w:val"), "single")
    top.set(qn("w:sz"), str(sz))
    top.set(qn("w:space"), "4")
    top.set(qn("w:color"), color)
    pBdr.append(top)
    pPr.append(pBdr)


def add_field(run, field_name):
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> %s </w:instrText>' % (nsdecls("w"), field_name))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def style_run(run, font=BODY_FONT, size=10, bold=False, italic=False, color=DARK):
    run.font.name = font
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    return run


def add_section_heading(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    add_bottom_border(p, color="0F2942", sz=8)
    r = p.add_run(text)
    style_run(r, font=UI_FONT, size=12, bold=True, color=NAVY)
    return p


def add_sub_heading(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    style_run(r, font=UI_FONT, size=10, bold=True, color=RGBColor(0x1E, 0x3A, 0x5F))
    return p


def add_body_p(doc, text, space_after=6, justify=True):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(text)
    style_run(r, font=BODY_FONT, size=10, color=DARK)
    return p


def add_figure(doc, img_name, width_mm, fig_num, caption_text):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(ASSETS / img_name), width=Mm(width_mm))

    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    p_cap.paragraph_format.line_spacing = 1.12
    r1 = p_cap.add_run(f"Fig. {fig_num}. ")
    style_run(r1, font=UI_FONT, size=8.5, bold=True, color=NAVY)
    r2 = p_cap.add_run(caption_text)
    style_run(r2, font=UI_FONT, size=8.5, color=SLATE)


def add_side_by_side_figures(doc, left_img, left_num, left_cap, right_img, right_num, right_cap):
    tbl = doc.add_table(rows=2, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    col_w = Mm(85)
    for r in tbl.rows:
        set_row_cant_split(r)
        for c in r.cells:
            c.width = col_w
            set_cell_borders(c)
            set_cell_margins(c, top=30, bottom=30, left=50, right=50)

    for idx, (img, num, cap) in enumerate([(left_img, left_num, left_cap), (right_img, right_num, right_cap)]):
        p_img = tbl.cell(0, idx).paragraphs[0]
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(2)
        p_img.paragraph_format.space_after = Pt(2)
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(str(ASSETS / img), width=Mm(81))

        p_cap = tbl.cell(1, idx).paragraphs[0]
        p_cap.paragraph_format.space_before = Pt(0)
        p_cap.paragraph_format.space_after = Pt(4)
        p_cap.paragraph_format.line_spacing = 1.12
        r1 = p_cap.add_run(f"Fig. {num}. ")
        style_run(r1, font=UI_FONT, size=8.2, bold=True, color=NAVY)
        r2 = p_cap.add_run(cap)
        style_run(r2, font=UI_FONT, size=8.2, color=SLATE)


def add_booktabs_table(doc, caption, headers, rows, col_widths_mm, highlight_row=None):
    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(8)
    p_cap.paragraph_format.space_after = Pt(3)
    p_cap.paragraph_format.keep_with_next = True
    rc = p_cap.add_run(caption)
    style_run(rc, font=UI_FONT, size=8.8, bold=True, color=NAVY)

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Header row
    hdr_row = tbl.rows[0]
    set_row_cant_split(hdr_row)
    set_row_header(hdr_row)
    for j, h_text in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Mm(col_widths_mm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
        set_cell_margins(cell, top=70, bottom=70, left=80, right=80)
        set_cell_borders(cell, top=("single", 12, "0F2942"), bottom=("single", 8, "0F2942"))
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        style_run(r, font=UI_FONT, size=8.2, bold=True, color=NAVY)

    # Data rows
    n_rows = len(rows)
    for i, row_data in enumerate(rows):
        row = tbl.rows[i + 1]
        set_row_cant_split(row)
        is_last = (i == n_rows - 1)
        is_hl = (highlight_row == i)
        bottom_bdr = ("single", 12, "0F2942") if is_last else ("single", 4, "E2E8F0")

        for j, val in enumerate(row_data):
            cell = row.cells[j]
            cell.width = Mm(col_widths_mm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            set_cell_margins(cell, top=65, bottom=65, left=80, right=80)
            set_cell_borders(cell, bottom=bottom_bdr)
            if is_hl:
                set_cell_shading(cell, "F1F5F9")
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            is_bold = is_hl or (j == 0)
            r = p.add_run(val)
            style_run(r, font=UI_FONT, size=8.3, bold=is_bold, color=DARK)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def configure_headers_and_footers(section):
    section.different_first_page_header_footer = True

    # Running Header (pages 2+)
    hdr = section.header
    hp = hdr.paragraphs[0]
    hp.paragraph_format.space_after = Pt(4)
    add_bottom_border(hp, color="CBD5E1", sz=4)
    r_left = hp.add_run("Proactive Battery Thermal Runaway Early Detection\t\tTRL 4 Technical Report (2026)")
    style_run(r_left, font=UI_FONT, size=8, color=MUTED)

    # First page footer
    f1 = section.first_page_footer.paragraphs[0]
    add_top_border(f1, color="CBD5E1", sz=4)
    f1.paragraph_format.space_before = Pt(4)
    r_f1 = f1.add_run("Department of ECE • PSG Institute of Technology and Applied Research\t\tPage ")
    style_run(r_f1, font=UI_FONT, size=8, color=MUTED)
    r_pg1 = f1.add_run()
    style_run(r_pg1, font=UI_FONT, size=8, bold=True, color=SLATE)
    add_field(r_pg1, "PAGE")
    r_of1 = f1.add_run(" of ")
    style_run(r_of1, font=UI_FONT, size=8, color=MUTED)
    r_tot1 = f1.add_run()
    style_run(r_tot1, font=UI_FONT, size=8, bold=True, color=SLATE)
    add_field(r_tot1, "NUMPAGES")

    # Running Footer (pages 2+)
    fp = section.footer.paragraphs[0]
    add_top_border(fp, color="CBD5E1", sz=4)
    fp.paragraph_format.space_before = Pt(4)
    r_fl = fp.add_run("Department of ECE • PSG Institute of Technology and Applied Research\t\tPage ")
    style_run(r_fl, font=UI_FONT, size=8, color=MUTED)
    r_pg = fp.add_run()
    style_run(r_pg, font=UI_FONT, size=8, bold=True, color=SLATE)
    add_field(r_pg, "PAGE")
    r_of = fp.add_run(" of ")
    style_run(r_of, font=UI_FONT, size=8, color=MUTED)
    r_tot = fp.add_run()
    style_run(r_tot, font=UI_FONT, size=8, bold=True, color=SLATE)
    add_field(r_tot, "NUMPAGES")


def build():
    doc = Document()

    # Page Setup: A4 Portrait, 18mm margins
    sec = doc.sections[0]
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.top_margin = Mm(17)
    sec.bottom_margin = Mm(18)
    sec.left_margin = Mm(18)
    sec.right_margin = Mm(18)
    configure_headers_and_footers(sec)

    # ---- FORMAL DOCUMENT TITLE BLOCK ----
    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_inst.paragraph_format.space_after = Pt(4)
    style_run(p_inst.add_run("PSG INSTITUTE OF TECHNOLOGY AND APPLIED RESEARCH • DEPARTMENT OF ECE"),
              font=UI_FONT, size=8.5, bold=True, color=SLATE)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(4)
    style_run(p_title.add_run("Proactive Battery Thermal Runaway Early Detection"),
              font=UI_FONT, size=18.5, bold=True, color=NAVY)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(10)
    add_bottom_border(p_sub, color="0F2942", sz=14)
    style_run(p_sub.add_run("Edge-Deployable Multi-Sensor Precursor Sensing, Dynamic Time Warping & Lightweight ML Framework"),
              font=BODY_FONT, size=10.5, italic=True, color=SLATE)

    # ---- PROJECT METADATA TABLE ----
    meta_rows = [
        ("YEAR & READINESS", "2026  |  TRL 4 (Component & Breadboard Validation in Laboratory Bench Environment)"),
        ("TARGETED INDUSTRY", "Electric two- and three-wheelers (e-2W/3W), battery pack makers, battery swapping operators, and stationary energy storage systems (ESS)."),
        ("PROJECT TEAM", "Naren.V (715525106075) • Pratyush.S (715525106087) • Prithiv. SJ (715525106088) • Niranjan B (715525106077)"),
        ("FACULTY GUIDES", "Dr. M. Sowmiya, Assistant Professor (Senior Grade) — sowmiya@psgitech.ac.in (ML Guide)\nMs. N. Susithra, Assistant Professor (Senior Grade) — susithra@psgitech.ac.in"),
    ]
    mt = doc.add_table(rows=len(meta_rows), cols=2)
    mt.alignment = WD_TABLE_ALIGNMENT.CENTER
    mt.autofit = False
    for idx, (k, v) in enumerate(meta_rows):
        row = mt.rows[idx]
        set_row_cant_split(row)
        bdr_bot = ("single", 10, "0F2942") if idx == len(meta_rows) - 1 else ("single", 4, "E2E8F0")
        c0, c1 = row.cells[0], row.cells[1]
        c0.width, c1.width = Mm(42), Mm(132)
        for c in (c0, c1):
            set_cell_margins(c, top=55, bottom=55, left=70, right=70)
            set_cell_borders(c, bottom=bdr_bot)
        style_run(c0.paragraphs[0].add_run(k), font=UI_FONT, size=8.2, bold=True, color=NAVY)
        style_run(c1.paragraphs[0].add_run(v), font=BODY_FONT, size=9.2, color=DARK)

    # ---- EXECUTIVE SUMMARY CALLOUT ----
    es_tbl = doc.add_table(rows=1, cols=1)
    es_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    es_tbl.autofit = False
    es_cell = es_tbl.cell(0, 0)
    es_cell.width = Mm(174)
    set_cell_shading(es_cell, "F8FAFC")
    set_cell_margins(es_cell, top=90, bottom=90, left=140, right=120)
    set_cell_borders(es_cell, left=("single", 18, "0F2942"))
    p_es_hdr = es_cell.paragraphs[0]
    p_es_hdr.paragraph_format.space_before = Pt(0)
    p_es_hdr.paragraph_format.space_after = Pt(3)
    style_run(p_es_hdr.add_run("EXECUTIVE SUMMARY"), font=UI_FONT, size=8.5, bold=True, color=NAVY)

    p_es = es_cell.add_paragraph()
    p_es.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_es.paragraph_format.space_after = Pt(0)
    p_es.paragraph_format.line_spacing = 1.15
    style_run(
        p_es.add_run(
            "Conventional Battery Management Systems (BMS) rely on fixed temperature or voltage cutoffs (e.g., T > 65 °C) "
            "that trigger only seconds before irreversible venting. Cloud-based analytics and gas-sensor suites bridge this "
            "gap for premium systems but remain cost- and connectivity-prohibitive for mass-market e-2W/3W packs and swapping "
            "fleets. This work presents a ~$18 TRL-4 edge early-warning architecture combining 16-bit multi-cell voltage/NTC "
            "acquisition (3× ADS1115 + calibrated 330 kΩ/10 kΩ dividers), sensor-fault separation, Dynamic Time Warping (DTW) "
            "trajectory alignment, and lightweight on-device classification running in under 50 ms with zero cloud dependency."
        ),
        font=BODY_FONT, size=9.5, color=DARK
    )

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)

    # ---- KEY METRICS STRIP ----
    specs = [
        ("5–8 min", "PRECURSOR LEAD-TIME"),
        ("~$18", "TRL-4 PROTOTYPE BOM"),
        ("< 50 ms", "ON-DEVICE LATENCY"),
        ("6S – 12S", "CELL COVERAGE"),
        ("0%", "CLOUD DEPENDENCY"),
    ]
    st = doc.add_table(rows=1, cols=5)
    st.alignment = WD_TABLE_ALIGNMENT.CENTER
    st.autofit = False
    set_row_cant_split(st.rows[0])
    for idx, (val, lbl) in enumerate(specs):
        c = st.cell(0, idx)
        c.width = Mm(34.8)
        set_cell_margins(c, top=70, bottom=70, left=40, right=40)
        right_bdr = ("single", 4, "CBD5E1") if idx < 4 else None
        set_cell_borders(c, top=("single", 8, "CBD5E1"), bottom=("single", 8, "CBD5E1"), right=right_bdr)
        p1 = c.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.space_after = Pt(1)
        style_run(p1.add_run(val), font=MONO_FONT, size=12, bold=True, color=NAVY)
        p2 = c.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p2.paragraph_format.space_after = Pt(0)
        style_run(p2.add_run(lbl), font=UI_FONT, size=7.2, color=SLATE)

    # ---- SECTION 1 ----
    add_section_heading(doc, "1. Problem Statement & Safety Need")
    add_body_p(
        doc,
        "Thermal runaway in lithium-ion packs is a self-accelerating exothermic chain reaction initiated by internal "
        "micro-shorts, overcharging, contact heating, or mechanical abuse [1]. Because external casing temperature lags "
        "behind internal core self-heating, static BMS thresholds react too late to prevent venting and cell-to-cell propagation."
    )

    add_figure(
        doc, "fig1_leadtime.png", 160, 1,
        "Illustrative LCO/NMC thermal runaway trajectory comparing fixed-threshold BMS cutoffs against our Edge DTW + ΔT "
        "precursor detector, demonstrating ~6 minutes of gained intervention margin before 150 °C runaway onset."
    )

    add_side_by_side_figures(
        doc,
        "fig2_fire_triggers.png", 2,
        "Primary failure triggers behind field EV battery thermal events. Internal shorts, overcharge, and localized heating emit detectable V/T precursors prior to venting.",
        "fig3_method_compare.png", 3,
        "Warning lead time and usable evacuation margin across detection approaches. Edge DTW matches cloud/lab lead times without connectivity overhead or gas-sensor cost."
    )

    add_booktabs_table(
        doc,
        "Table 1. Four-Stage Thermal Runaway Progression and Targeted Early-Detection Window",
        ["Stage", "Thermal / Rate Regime", "Physical Mechanism", "System Response"],
        [
            ["0. Normal", "25–45 °C | dT/dt < 0.2 °C/s", "Balanced cell voltages, tight cell-to-pack ΔT, stable R_int.", "Baseline health logging"],
            ["1. Thermal Stress", "45–65 °C | ΔT & ΔV diverge", "Micro-short or contact resistance heats one cell above pack mean.", "DTW precursor alert triggered"],
            ["2. Pre-Runaway", "65–120 °C | dT/dt ≥ 1.0 °C/s", "SEI layer decomposition and accelerating self-heating.", "Load shedding & urgent alarm"],
            ["3. Runaway", "> 150 °C | dT/dt ≥ 3.0 °C/s", "Separator melt, flammable off-gas venting, cascading fire.", "Contactor trip / evacuation"],
        ],
        [32, 42, 62, 38],
        highlight_row=1
    )

    # ---- SECTION 2 ----
    add_section_heading(doc, "2. Field Incident Evidence, Standards & Competitive Gap")
    add_body_p(
        doc,
        "Investigation reports across India's e-2W sector and global stationary energy storage installations confirm that "
        "measurable electrical and thermal precursors frequently exist in pack logs prior to ignition, yet low-cost packs "
        "lack autonomous mechanisms to detect cell divergence and isolate faults."
    )

    add_booktabs_table(
        doc,
        "Table 2. Documented Real-World Incidents Highlighting Precursor Signals and BMS Gaps",
        ["Incident", "Domain", "Documented Investigation Finding", "Engineering Takeaway"],
        [
            ["Indian e-2W Fires (2022)\nDRDO / Govt. Panel", "e-2W India", "Committee cited lack of cell-overheating identification/isolation, weak BMS logic, and lower-grade cells.", "Direct justification for low-cost e-2W/3W anomaly monitoring."],
            ["Gimhae ESS Fire\nSouth Korea", "BESS", "Investigation panel found cell-voltage deviation trending upward for 6 months prior to ignition.", "Strongest match for relative cell-to-pack drift detection (ΔV / DTW)."],
            ["Chevy Bolt Recall\n~141,000 EVs", "4W EV", "Torn anode tab + folded separator defects; OEM deployed continuous on-board diagnostic software to warn drivers.", "Confirms viability of V/I/T software anomaly detection."],
            ["McMicken BESS (2019)\nDNV GL Report [8]", "BESS", "0.24 V cell-pair drop preceded rapid voltage collapse & heating within seconds; clean agent failed to stop off-gassing.", "Honest boundary case: fast shorts buy response time, not cell saves."],
            ["Victorian Big Battery\nAustralia (2021)", "BESS", "Short circuits escalated while the main unit was switched off and primary fault protections were inactive.", "Supports an independent, always-powered low-drain edge monitor."],
        ],
        [38, 22, 68, 46]
    )

    add_sub_heading(doc, "Regulatory Alignment & Competitive Differentiation")
    for title_b, text_b in [
        ("India AIS-156 (Amendment 3) & IS 17855 [9]: ", "Mandates microprocessor BMS, ≥4 distributed thermal sensors, audio-visual thermal warning (≥60 °C), and persistent data logging for L-category e-2W/3W vehicles."),
        ("India Battery Aadhaar (BPAN): ", "Introduces a 21-character digital battery passport requiring lifetime thermal-event traceability — our on-board flash log serves as a native data feed."),
        ("China GB 38031-2025 [10]: ", "Raises traction battery requirements to 2-hour \"No Fire, No Explosion\" containment and post-300 fast-charge safety validation, reinforcing software diagnostics atop passive barriers."),
    ]:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.14
        style_run(p.add_run(title_b), font=BODY_FONT, size=9.6, bold=True, color=NAVY)
        style_run(p.add_run(text_b), font=BODY_FONT, size=9.6, color=DARK)

    add_booktabs_table(
        doc,
        "Table 3. Comparison of Existing Thermal Safety Approaches vs. Proposed Edge System",
        ["Category", "Representative Systems", "Sensing & Compute", "Key Limitation", "Our Advantage"],
        [
            ["Threshold BMS", "Standard e-2W BMS", "Fixed V/T limits on MCU", "Late warning (~1–2 min)", "Trajectory + relative ΔT/ΔV early warning"],
            ["Cloud Analytics", "ACCURE, TWAICE", "4G telemetry + Cloud ML", "Connectivity & SaaS fees", "100% offline edge execution (<50 ms)"],
            ["Off-Gas Sensors", "Honeywell Li-ion Tamer", "Dedicated H2/VOC sensors", "Added BOM & enclosure", "Uses standard V/I/T signals already in packs"],
            ["Proposed (TRL 4)", "Edge DTW + ML Layer", "ESP32 + 3× ADS1115 + NTC", "Bench-scale validation", "~$18 BOM, health-aware, sensor-fault filter"],
        ],
        [28, 34, 38, 32, 42],
        highlight_row=3
    )

    # ---- SECTION 3 ----
    add_section_heading(doc, "3. System Architecture & Precision Calibration")
    add_body_p(
        doc,
        "The TRL-4 architecture integrates a 12-channel 16-bit I²C acquisition matrix (three ADS1115 ADCs at addresses "
        "0x48, 0x49, 0x4A), calibrated 330 kΩ/10 kΩ voltage dividers, a TL431-referenced NTC thermal array, and a layered "
        "edge firmware pipeline that separates sensor hardware faults from genuine electrochemical anomalies."
    )

    add_figure(
        doc, "fig4_architecture.png", 172, 4,
        "End-to-end hardware acquisition and on-device edge diagnostic block diagram. Deterministic safety thresholds "
        "execute in parallel with ML advisory scoring to guarantee fail-safe operation."
    )

    add_sub_heading(doc, "Per-Channel Divider Calibration & Sensor-Fault Separation")
    add_body_p(
        doc,
        "Resistor tolerance (5% parts yield ±7–10% ratio variance) and ADS1115 input-impedance loading (~6 MΩ at ±2.048 V PGA) "
        "introduce systematic errors across high-voltage series taps. Our firmware performs an automated two-point per-channel "
        "linear fit (0 V idle baseline + multimeter DC reference stored in NVS flash), suppressing channel ratio error below 0.25% "
        "while flagging open NTCs, shorted lines, and floating ADC pins before classification."
    )

    add_figure(
        doc, "fig4_calibration.png", 165, 5,
        "Per-channel calibration impact across the assembled 12-channel 330 kΩ / 10 kΩ divider matrix, reducing worst-case "
        "divider tolerance and ADC loading error from ±5–7% down to <0.25%."
    )

    # ---- SECTION 4 ----
    add_section_heading(doc, "4. Multi-Modal Precursor Detection & DTW Analysis")
    add_body_p(
        doc,
        "Because real thermal runaway datasets are scarce and span diverse cell chemistries (NMC, LFP, LCO), the training "
        "pipeline ingests public abuse repositories (NREL Battery Failure Databank [2], NASA PCoE [7], and CALCE), applies "
        "3×–5× Dynamic Time Warping (DTW) non-linear time-series expansion, and extracts both physical derivatives and DTW "
        "template alignment distances for Random Forest classification."
    )

    add_figure(
        doc, "fig5_multimodal.png", 162, 6,
        "Simulated 12S bench soft-short fault on Cell 4 (CH4). Localized voltage depression (ΔV) and thermal divergence (ΔT) "
        "trigger an early Pre-Runaway Warning while pack-average temperature remains near baseline."
    )

    add_figure(
        doc, "fig6_dtw_states.png", 162, 7,
        "DTW trajectory alignment distances against Normal, Stress, and Runaway reference templates across all four "
        "classification states (lower distance indicates closer temporal trajectory match)."
    )

    add_booktabs_table(
        doc,
        "Table 4. Engineered Feature Vector and Physical Safety Thresholds (Unified Software Specification)",
        ["Feature / Parameter", "Variables / Threshold Limits", "Diagnostic Function"],
        [
            ["Core Physics Features (6)", "voltage, current, temperature, dT_dt, dV_dt, internal_resistance", "Captures instantaneous electro-thermal state"],
            ["DTW Alignment Features (5)", "dtw_runaway_dist, dtw_stress_dist, dtw_normal_dist, warp_cost, path_ratio", "Quantifies temporal trajectory similarity"],
            ["Thermal & Rate Thresholds", "T_safe = 55.0 °C | T_stress = 65.0 °C | dT/dt_warn = 1.0 °C/s | dT/dt_crit = 3.0 °C/s", "Deterministic fail-safe escalation rules"],
            ["Voltage Safety Bounds", "V_min = 2.50 V (over-discharge) | V_max = 4.35 V (overcharge breakdown)", "Cell-level voltage boundary protection"],
        ],
        [42, 84, 48]
    )

    # ---- SECTION 5 ----
    add_section_heading(doc, "5. Industry Reach, Edge Footprint & Scaling Roadmap")
    add_body_p(
        doc,
        "Eliminating cloud dependence and expensive off-gas hardware reduces the per-pack sensing BOM to ~$18 at prototype "
        "scale, unlocking proactive safety monitoring for cost-sensitive electric two- and three-wheelers, battery swapping "
        "stations, pack assemblers, and stationary energy storage systems."
    )

    add_side_by_side_figures(
        doc,
        "fig7_reach_sectors.png", 8,
        "Deployment suitability across targeted EV and storage segments, led by high-volume e-2W/3W fleets and battery swapping packs.",
        "fig8_bom_cost.png", 9,
        "Unit monitoring BOM comparison illustrating >10× cost reduction vs. cloud/GPU stacks and >45× vs. lab gas/IR instrumentation."
    )

    add_figure(
        doc, "fig9_mcu_footprint.png", 165, 10,
        "On-device resource utilization on an ESP32-class microcontroller confirming deterministic real-time execution "
        "(<20 ms inference within a 50 ms budget) and 0% cloud dependency."
    )

    add_booktabs_table(
        doc,
        "Table 5. Hardware Migration Path from TRL-4 Bench Prototype to Commercial Pilot (TRL 7)",
        ["Subsystem", "Current TRL-4 Prototype", "Target Rev-B Product / Pilot", "Commercial & Safety Benefit"],
        [
            ["Microcontroller", "ESP32 DevKit (Serial / Wi-Fi)", "STM32G474 + ATECC608B Secure Element", "Automotive FDCAN + signed firmware integrity"],
            ["Voltage Front End", "3× ADS1115 + calibrated 330k/10k", "TI BQ76952 Battery Monitor AFE (3–16S)", "Direct level-shifted mV accuracy, zero divider drain"],
            ["Thermal & Current", "10 kΩ NTC + TL431 / ACS712", "6–8 NTCs (0.1% ref) + TI INA228 Shunt", "Sub-0.2 °C thermal stability & fast overcurrent pin"],
            ["Bus & Traceability", "USB Serial + Web Dashboard", "Listen-Only CAN + QSPI Black-Box Flash", "Zero BMS interference + Battery Aadhaar (BPAN) ready"],
        ],
        [32, 44, 48, 50]
    )

    add_sub_heading(doc, "Phased Go-To-Market Plan (Paid Pilots → BMS Firmware SDK)")
    for idx, (lbl, desc) in enumerate([
        ("TRL 4 (Completed — 2026): ", "12S calibrated acquisition bench, NVS calibration firmware, NREL/NASA/CALCE DTW+ML pipeline, and live telemetry dashboard."),
        ("TRL 5–6 (Rev B PCB & Soak Validation): ", "Custom STM32G4 + BQ76952 PCB, potted IP-rated enclosure, FMEA safety analysis, and injected sensor-fault / mild-thermal bench verification."),
        ("TRL 7 (Fleet Pilots & Licensing): ", "Deploy 10–20 listen-only units with e-2W/3W pack assemblers or swapping operators to log false-alarm rate per 1,000 operating hours before scaling via OEM SDK licensing."),
    ], start=1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Mm(6)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.14
        style_run(p.add_run(f"{idx}. {lbl}"), font=BODY_FONT, size=9.6, bold=True, color=NAVY)
        style_run(p.add_run(desc), font=BODY_FONT, size=9.6, color=DARK)

    # ---- SECTION 6 ----
    add_section_heading(doc, "6. References, Benchmark Datasets & Standards")
    add_body_p(
        doc,
        "The precursor physics, DTW anomaly alignment methodology, experimental failure benchmarks, and regulatory "
        "requirements cited in this technical report are grounded in the following verified sources:"
    )

    refs = [
        ("Peer-Reviewed Research Literature", [
            ('X. Feng, M. Ouyang, X. Liu, L. Lu, Y. Xia, and X. He, "Thermal runaway mechanism of lithium ion battery for electric vehicles: A review," ', "Energy Storage Materials", ', vol. 10, pp. 246–267, Jan. 2018. DOI: 10.1016/j.ensm.2017.05.013'),
            ('D. P. Finegan et al., "The battery failure databank: Insights from an open-access database of thermal runaway behaviors of Li-ion cells and a resource for benchmarking risks," ', "Journal of Power Sources", ', vol. 597, Art. no. 234106, 2024. DOI: 10.1016/j.jpowsour.2024.234106'),
            ('W. Du, J. Chen, Z. Xing, F. Zhang, and M. Wu, "Battery fault diagnosis and thermal runaway warning based on the Feature-Exponential-Function and Dynamic Time Warping method," ', "Journal of Power Sources / MDPI Power Systems Literature", ' (DTW multi-signal voltage and temperature discrepancy tracking).'),
            ('Journal of Power Sources, "Temperature enhanced early detection of internal short circuits in lithium-ion batteries using an extended Kalman filter," ', "vol. 591", ', Art. no. 233874, 2024. DOI: 10.1016/j.jpowsour.2023.233874'),
            ('Applied Energy, "Early warning of thermal runaway for larger-format lithium iron-phosphate battery by coupling internal pressure and temperature," ', "vol. 383", ', Art. no. 125396, 2025. DOI: 10.1016/j.apenergy.2025.125396'),
            ('Journal of Power Sources, "Internal short circuit early detection of lithium-ion batteries from impedance spectroscopy using deep learning," ', "vol. 563", ', Art. no. 232791, 2023. DOI: 10.1016/j.jpowsour.2023.232791'),
        ]),
        ("Open Benchmark Datasets & Technical Incident Reports", [
            ('B. Saha and K. Goebel, "Battery Data Set," ', "NASA Ames Prognostics Data Repository", ', NASA Ames Research Center, Moffett Field, CA, 2007.'),
            ('D. Hill (DNV GL), "McMicken Battery Energy Storage System Event: Technical Analysis and Recommendations," ', "Technical Report for Arizona Public Service (APS)", ', July 2020.'),
        ]),
        ("National & International Safety Standards", [
            ('Ministry of Road Transport and Highways (MoRTH) / ARAI, India, ', "AIS-156 (Amendment 3): Specific Requirements for L-Category Electric Power Train Vehicles", ', and BIS IS 17855:2022.'),
            ('Ministry of Industry and Information Technology (MIIT), China, ', "GB 38031-2025: Electric Vehicles Traction Battery Safety Requirements", ' (2-hour "No Fire, No Explosion" thermal propagation containment and post-300 fast-charge verification).'),
        ]),
    ]

    ref_num = 1
    for group_title, items in refs:
        add_sub_heading(doc, group_title)
        for pre, emph, post in items:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Mm(6)
            p.paragraph_format.first_line_indent = Mm(-6)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.15
            style_run(p.add_run(f"[{ref_num}]  "), font=UI_FONT, size=8.5, bold=True, color=NAVY)
            style_run(p.add_run(pre), font=BODY_FONT, size=8.8, color=DARK)
            style_run(p.add_run(emph), font=BODY_FONT, size=8.8, italic=True, color=DARK)
            style_run(p.add_run(post), font=BODY_FONT, size=8.8, color=DARK)
            ref_num += 1

    # ---- SIGN-OFF ----
    p_sign = doc.add_paragraph()
    p_sign.paragraph_format.space_before = Pt(14)
    p_sign.paragraph_format.space_after = Pt(0)
    p_sign.paragraph_format.line_spacing = 1.18
    add_top_border(p_sign, color="0F2942", sz=8)
    style_run(p_sign.add_run("Prepared by: "), font=UI_FONT, size=8.5, bold=True, color=NAVY)
    style_run(p_sign.add_run("Naren.V (715525106075), Pratyush.S (715525106087), Prithiv. SJ (715525106088), Niranjan B (715525106077) — ECE, PSG iTech (2026).\n"),
              font=UI_FONT, size=8.5, color=SLATE)
    style_run(p_sign.add_run("Mentored by: "), font=UI_FONT, size=8.5, bold=True, color=NAVY)
    style_run(p_sign.add_run("Dr. M. Sowmiya (sowmiya@psgitech.ac.in, ML) & Ms. N. Susithra (susithra@psgitech.ac.in)."),
              font=UI_FONT, size=8.5, color=SLATE)

    doc.save(OUT_DOCX)
    print(f"Saved {OUT_DOCX} ({OUT_DOCX.stat().st_size} bytes)")


if __name__ == "__main__":
    build()
