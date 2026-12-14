"""Build rubric-formatted DesignQC_Final_Report.docx from docs/FINAL_REPORT_DRAFT.md."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MD = REPO_ROOT / "docs" / "FINAL_REPORT_DRAFT.md"
DEFAULT_DOCX = REPO_ROOT / "docs" / "DesignQC_Final_Report.docx"

BODY_FONT = "Times New Roman"
CODE_FONT = "Consolas"

# Match **bold**, *italic*, or `code` spans without nested ambiguity
INLINE_TOKEN_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")
IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")
CAPTION_RE = re.compile(r"^\*(Fig\.\s*\d+\.)\s*(.+)\*\s*$")
BULLET_RE = re.compile(r"^-\s+(.+)$")
NUMBERED_RE = re.compile(r"^(\d+)\.\s+(.+)$")


def _set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top: int = 55, bottom: int = 55, left: int = 90, right: int = 90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for name, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, border_color: str = "94A3B8") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="334155"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="334155"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _set_row_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def _add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    r_pre = p.add_run("Page ")
    r_pre.font.name = BODY_FONT
    r_pre.font.size = Pt(9.5)
    r_pre.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")

    r_pg = p.add_run()
    r_pg.font.name = BODY_FONT
    r_pg.font.size = Pt(9.5)
    r_pg.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
    r_pg._r.append(fld_begin)
    r_pg._r.append(instr)
    r_pg._r.append(fld_sep)
    r_pg._r.append(fld_end)


def _add_formatted_runs(
    p,
    text: str,
    *,
    font_size: float = 11.0,
    base_bold: bool = False,
    base_italic: bool = False,
    base_color: RGBColor | None = None,
) -> None:
    def _emit_plain(txt: str, bold: bool, italic: bool) -> None:
        if not txt:
            return
        r = p.add_run(txt)
        r.font.name = BODY_FONT
        r.font.size = Pt(font_size)
        r.bold = bold
        r.italic = italic
        if base_color is not None:
            r.font.color.rgb = base_color

    def _emit_code(txt: str, bold: bool, italic: bool) -> None:
        if not txt:
            return
        r = p.add_run(txt)
        r.font.name = CODE_FONT
        r.font.size = Pt(max(8.5, font_size - 1.5))
        r.bold = bold
        r.italic = italic
        r.font.color.rgb = base_color or RGBColor(0x1E, 0x29, 0x3B)

    def _parse_inner(txt: str, bold: bool, italic: bool) -> None:
        pos = 0
        for m in re.finditer(r"(`[^`]+`|\*[^*]+\*)", txt):
            if m.start() > pos:
                _emit_plain(txt[pos : m.start()], bold, italic)
            tok = m.group(0)
            if tok.startswith("`"):
                _emit_code(tok[1:-1], bold, italic)
            else:
                _emit_plain(tok[1:-1], bold, True)
            pos = m.end()
        if pos < len(txt):
            _emit_plain(txt[pos:], bold, italic)

    pos = 0
    for m in INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            _emit_plain(text[pos : m.start()], base_bold, base_italic)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            _parse_inner(tok[2:-2], True, base_italic)
        elif tok.startswith("`") and tok.endswith("`"):
            _emit_code(tok[1:-1], base_bold, base_italic)
        elif tok.startswith("*") and tok.endswith("*"):
            _parse_inner(tok[1:-1], base_bold, True)
        pos = m.end()

    if pos < len(text):
        _emit_plain(text[pos:], base_bold, base_italic)


def _add_body_paragraph(doc: Document, text: str, *, space_after: float = 2.2) -> None:
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.15
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    _add_formatted_runs(p, text, font_size=11.0)


def _add_table(doc: Document, table_lines: list[str]) -> None:
    rows_raw: list[list[str]] = []
    alignments: list[str] = []
    for idx, line in enumerate(table_lines):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if idx == 1 and all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            for c in cells:
                if c.endswith(":") and not c.startswith(":"):
                    alignments.append("right")
                elif c.startswith(":") and c.endswith(":"):
                    alignments.append("center")
                else:
                    alignments.append("left")
            continue
        rows_raw.append(cells)

    if not rows_raw:
        return

    n_cols = len(rows_raw[0])
    tbl = doc.add_table(rows=len(rows_raw), cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    _set_table_borders(tbl)

    # Proportional column widths summing to 6.50 in (US Letter minus 2x1.0 in margins)
    if n_cols == 6:
        col_widths = [1.55, 0.92, 0.92, 0.98, 1.03, 1.10]
    elif n_cols == 5:
        col_widths = [2.10, 1.15, 1.08, 1.08, 1.09]
    else:
        col_widths = [6.50 / n_cols] * n_cols

    for c_idx, cw in enumerate(col_widths):
        tbl.columns[c_idx].width = Inches(cw)

    for r_idx, row_cells in enumerate(rows_raw):
        row = tbl.rows[r_idx]
        _set_row_cant_split(row)
        if r_idx == 0:
            _set_row_header(row)
        for c_idx in range(n_cols):
            cell_txt = row_cells[c_idx] if c_idx < len(row_cells) else ""
            cell = row.cells[c_idx]
            cell.width = Inches(col_widths[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(cell, top=32, bottom=32, left=60, right=60)
            if r_idx == 0:
                _set_cell_shading(cell, "E2E8F0")
            elif r_idx % 2 == 0:
                _set_cell_shading(cell, "F8FAFC")

            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            align = alignments[c_idx] if c_idx < len(alignments) else "left"
            if align == "right":
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            elif align == "center":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT

            _add_formatted_runs(
                p,
                cell_txt,
                font_size=8.8,
                base_bold=(r_idx == 0),
                base_color=RGBColor(0x0F, 0x17, 0x2A) if r_idx == 0 else RGBColor(0x1E, 0x29, 0x3B),
            )

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(2)
    spacer.paragraph_format.line_spacing = 1.0


def _compute_image_size(img_path: Path, max_w: float, max_h: float) -> tuple[float, float]:
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    aspect = px_h / max(1, px_w)
    w = min(max_w, 6.2)
    h = w * aspect
    if h > max_h:
        h = max_h
        w = h / aspect
    return w, h


def build_docx(
    md_path: Path,
    out_docx: Path,
    *,
    max_img_width: float = 5.75,
    max_img_height: float = 1.98,
) -> Path:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()

    # Configure Normal style: 11pt Times New Roman, 1.15 line spacing
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(4)

    # Normal 1.0-inch margins on US Letter (8.5 x 11.0 in)
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)
    _add_page_number_footer(sec)

    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        stripped = raw.strip()

        # Skip horizontal rules or blank lines
        if not stripped or stripped == "---":
            i += 1
            continue

        # Display equation block $$...$$
        if stripped.startswith("$$") and stripped.endswith("$$"):
            eq = stripped[2:-2].strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2.5)
            if "w_{V" in eq:
                eq_parts = [
                    ("S = w", False), ("Q", True), (" \u00b7 Q + w", False), ("V,eff", True),
                    (" \u00b7 V + w", False), ("C", True), (" \u00b7 C + w", False), ("L", True),
                    (" \u00b7 L + w", False), ("P,eff", True), (" \u00b7 P + w", False), ("A", True),
                    (" \u2212 w", False), ("D", True), (" \u00b7 D", False),
                ]
                for txt_part, is_sub in eq_parts:
                    r = p.add_run(txt_part)
                    r.font.name = BODY_FONT
                    r.font.size = Pt(11.0)
                    r.italic = True
                    if is_sub:
                        r.font.subscript = True
            else:
                r = p.add_run(eq)
                r.font.name = BODY_FONT
                r.font.size = Pt(11.0)
                r.italic = True
            i += 1
            continue

        # Title (# ...)
        if stripped.startswith("# "):
            title_txt = stripped[2:].strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(title_txt)
            r.font.name = BODY_FONT
            r.font.size = Pt(14.5)
            r.bold = True
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
            i += 1
            continue

        # Metadata header block (**CSC 434...** / **Authors:...** / **Repository:...**)
        if stripped.startswith("**CSC 434") or stripped.startswith("**Authors:") or stripped.startswith("**Repository:"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2 if not stripped.startswith("**Repository:") else 6)
            _add_formatted_runs(p, stripped, font_size=10.5, base_color=RGBColor(0x33, 0x41, 0x55))
            i += 1
            continue

        # H2 (## ...)
        if stripped.startswith("## "):
            h2_txt = stripped[3:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, h2_txt, font_size=12.0, base_bold=True, base_color=RGBColor(0x0F, 0x17, 0x2A))
            i += 1
            continue

        # H3 (### ...)
        if stripped.startswith("### "):
            h3_txt = stripped[4:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(3.5)
            p.paragraph_format.space_after = Pt(1.0)
            p.paragraph_format.keep_with_next = True
            _add_formatted_runs(p, h3_txt, font_size=11.0, base_bold=True, base_color=RGBColor(0x1E, 0x3A, 0x5F))
            i += 1
            continue

        # Markdown Table
        if stripped.startswith("|") and "|" in stripped[1:]:
            tbl_lines: list[str] = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            _add_table(doc, tbl_lines)
            continue

        # Image + IEEE Caption
        m_img = IMAGE_RE.match(stripped)
        if m_img:
            rel_img = m_img.group(2).strip()
            img_path = (md_path.parent / rel_img).resolve()
            if img_path.is_file():
                # Allow tall side-by-side / grid figures slightly more height
                h_cap = max_img_height
                if "fig6" in img_path.name or "fig5" in img_path.name:
                    h_cap = max(max_img_height, 2.38)
                w_in, h_in = _compute_image_size(img_path, max_img_width, h_cap)
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(2)
                p_img.paragraph_format.space_after = Pt(1.5)
                p_img.paragraph_format.line_spacing = 1.0
                p_img.paragraph_format.keep_with_next = True
                p_img.add_run().add_picture(str(img_path), width=Inches(w_in), height=Inches(h_in))

            # Consume immediately following IEEE caption if present
            if i + 1 < n:
                cap_line = lines[i + 1].strip()
                m_cap = CAPTION_RE.match(cap_line)
                if m_cap:
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_cap.paragraph_format.line_spacing = 1.08
                    p_cap.paragraph_format.space_before = Pt(0)
                    p_cap.paragraph_format.space_after = Pt(3)
                    r_fig = p_cap.add_run(m_cap.group(1) + " ")
                    r_fig.font.name = BODY_FONT
                    r_fig.font.size = Pt(9.8)
                    r_fig.bold = True
                    r_fig.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
                    _add_formatted_runs(
                        p_cap,
                        m_cap.group(2),
                        font_size=9.8,
                        base_italic=True,
                        base_color=RGBColor(0x33, 0x41, 0x55),
                    )
                    i += 2
                    continue
            i += 1
            continue

        # Bullet item (- ...)
        m_bul = BULLET_RE.match(stripped)
        if m_bul:
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.line_spacing = 1.15
            pf.left_indent = Inches(0.22)
            pf.first_line_indent = Inches(-0.14)
            pf.space_before = Pt(0)
            pf.space_after = Pt(1.6)
            r_dot = p.add_run("\u2022  ")
            r_dot.font.name = BODY_FONT
            r_dot.font.size = Pt(11.0)
            _add_formatted_runs(p, m_bul.group(1), font_size=11.0)
            i += 1
            continue

        # Numbered item (1. ...)
        m_num = NUMBERED_RE.match(stripped)
        if m_num:
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.line_spacing = 1.15
            pf.left_indent = Inches(0.25)
            pf.first_line_indent = Inches(-0.20)
            pf.space_before = Pt(0)
            pf.space_after = Pt(1.6)
            r_num = p.add_run(f"{m_num.group(1)}. ")
            r_num.font.name = BODY_FONT
            r_num.font.size = Pt(11.0)
            r_num.bold = True
            _add_formatted_runs(p, m_num.group(2), font_size=11.0)
            i += 1
            continue

        # IEEE Reference entry ([1] ...)
        if re.match(r"^\[\d+\]\s+", stripped):
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.line_spacing = 1.08
            pf.left_indent = Inches(0.28)
            pf.first_line_indent = Inches(-0.28)
            pf.space_before = Pt(0)
            pf.space_after = Pt(1.2)
            _add_formatted_runs(p, stripped, font_size=9.5)
            i += 1
            continue

        # Collect contiguous prose lines into one paragraph
        para_lines = [stripped]
        j = i + 1
        while j < n:
            nxt = lines[j].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith("$$")
                or IMAGE_RE.match(nxt)
                or BULLET_RE.match(nxt)
                or NUMBERED_RE.match(nxt)
                or re.match(r"^\[\d+\]\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            j += 1

        _add_body_paragraph(doc, " ".join(para_lines))
        i = j

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    return out_docx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--out", type=Path, default=DEFAULT_DOCX)
    parser.add_argument("--max-width", type=float, default=5.75)
    parser.add_argument("--max-height", type=float, default=1.98)
    args = parser.parse_args()

    out = build_docx(
        args.md,
        args.out,
        max_img_width=args.max_width,
        max_img_height=args.max_height,
    )
    print(f"Built {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
