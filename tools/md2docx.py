"""Convert the project markdown documents to styled .docx files.

Supports the subset of markdown used in docs/: headings, bullets, tables,
fenced code blocks, blockquotes, bold / inline-code spans.

Usage: python tools/md2docx.py docs/a.md docs/b.md ...
       python tools/md2docx.py --preview docs/a.md      # also writes an .html preview
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

NAVY = RGBColor(0x12, 0x26, 0x3A)
TEAL = RGBColor(0x1B, 0x7F, 0x79)
GRAY = RGBColor(0x55, 0x5F, 0x6B)
CODE_BG = "F1F4F6"
HEAD_BG = "12263A"
LATIN = "Calibri"
CJK = "微软雅黑"


# --------------------------------------------------------------------------- md
def parse(md_text):
    """Return a list of blocks: (kind, payload)."""
    lines = md_text.replace("\r\n", "\n").split("\n")
    blocks, i = [], 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            i += 1
            code = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            blocks.append(("code", code))
            continue

        if stripped.startswith("|") and stripped.count("|") >= 2:
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            if len(rows) >= 2 and all(re.fullmatch(r":?-{2,}:?", c) for c in rows[1] if c):
                rows = [rows[0]] + rows[2:]
            blocks.append(("table", rows))
            continue

        if stripped in ("---", "***", "___"):
            blocks.append(("hr", None))
            i += 1
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            blocks.append((f"h{min(level, 4)}", stripped.lstrip("#").strip()))
            i += 1
            continue

        if stripped.startswith("> "):
            quote = [stripped[2:]]
            i += 1
            while i < len(lines) and lines[i].strip().startswith("> "):
                quote.append(lines[i].strip()[2:])
                i += 1
            blocks.append(("quote", " ".join(quote)))
            continue

        m = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        if m:
            indent = len(m.group(1))
            blocks.append(("bullet", (indent, m.group(2))))
            i += 1
            continue

        m = re.match(r"^(\s*)\d+\.\s+(.*)$", line)
        if m:
            blocks.append(("num", (len(m.group(1)), m.group(2))))
            i += 1
            continue

        if stripped.startswith("□"):
            blocks.append(("check", stripped))
            i += 1
            continue

        if not stripped:
            blocks.append(("blank", None))
            i += 1
            continue

        blocks.append(("p", stripped))
        i += 1
    return blocks


# ------------------------------------------------------------------------ docx
def set_run_font(run, size=10.5, bold=False, italic=False, color=None, mono=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color
    name = "Consolas" if mono else LATIN
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), CJK)


def add_inline(paragraph, text, size=10.5, color=None, bold=False):
    """Handle **bold**, `code`, *italic*."""
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            r = paragraph.add_run(part[2:-2])
            set_run_font(r, size, True, color=color)
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            r = paragraph.add_run(part[1:-1])
            set_run_font(r, size - 0.5, bold, color=RGBColor(0x1B, 0x5E, 0x74), mono=True)
            shade_run(r, CODE_BG)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = paragraph.add_run(part[1:-1])
            set_run_font(r, size, bold, italic=True, color=color)
        else:
            r = paragraph.add_run(part)
            set_run_font(r, size, bold, color=color)


def shade_run(run, hex_fill):
    rpr = run._element.get_or_add_rPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hex_fill)
    rpr.append(shd)


def shade_cell(cell, hex_fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hex_fill)
    tcpr.append(shd)



def disp_width(text):
    return sum(2 if ord(ch) > 127 else 1 for ch in text)


def fit_columns(table, rows, total_cm=17.4, min_cm=1.7):
    ncol = len(table.columns)
    weights = []
    for ci in range(ncol):
        w = max((disp_width(r[ci]) for r in rows if ci < len(r)), default=6)
        weights.append(max(w, 8) ** 0.75)
    scale = total_cm / sum(weights)
    widths = [max(min_cm, w * scale) for w in weights]
    scale = total_cm / sum(widths)
    widths = [w * scale for w in widths]
    table.autofit = False
    for row in table.rows:
        for ci, cell in enumerate(row.cells):
            cell.width = Cm(widths[ci])

def add_page_number(paragraph):
    run = paragraph.add_run()
    for tag, text in (("w:fldChar", None), ("w:instrText", "PAGE"), ("w:fldChar", None)):
        el = OxmlElement(tag)
        if tag == "w:fldChar":
            el.set(qn("w:fldCharType"), "begin" if text is None else "end")
        else:
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)
    set_run_font(run, 8.5, color=GRAY)


def build(md_path, out_path):
    md = Path(md_path).read_text(encoding="utf-8")
    blocks = parse(md)
    doc = Document()

    sec = doc.sections[0]
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(1.9)
    sec.left_margin = Cm(2.1)
    sec.right_margin = Cm(2.1)

    normal = doc.styles["Normal"]
    normal.font.name = LATIN
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), CJK)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.32

    # footer: page number
    footer_p = sec.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number(footer_p)

    first_title_done = False
    for kind, payload in blocks:
        if kind == "blank":
            continue

        if kind in ("h1", "h2", "h3", "h4"):
            p = doc.add_paragraph()
            size = {"h1": 17, "h2": 13, "h3": 11.5, "h4": 10.5}[kind]
            p.paragraph_format.space_before = Pt(12 if kind != "h1" else 0)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.keep_with_next = True
            add_inline(p, payload, size=size,
                       color=NAVY if kind != "h2" else TEAL, bold=True)
            if kind == "h1" and not first_title_done:
                first_title_done = True
            continue

        if kind == "p":
            p = doc.add_paragraph()
            add_inline(p, payload)
            continue

        if kind == "bullet":
            indent, text = payload
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.left_indent = Cm(0.6 + 0.5 * (indent // 2))
            p.paragraph_format.space_after = Pt(3)
            add_inline(p, text, size=10.5)
            continue

        if kind == "num":
            indent, text = payload
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.6 + 0.5 * (indent // 2))
            p.paragraph_format.first_line_indent = Cm(-0.6)
            p.paragraph_format.space_after = Pt(3)
            add_inline(p, text, size=10.5)
            continue

        if kind == "check":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, payload, size=10)
            continue

        if kind == "quote":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            add_inline(p, payload, size=9.5, color=GRAY)
            continue

        if kind == "code":
            for line in payload:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.5)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.05
                r = p.add_run(line if line else " ")
                set_run_font(r, 8.8, mono=True, color=RGBColor(0x2B, 0x3A, 0x45))
                shade_run(r, CODE_BG)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
            continue

        if kind == "table":
            rows = payload
            ncol = max(len(r) for r in rows)
            table = doc.add_table(rows=0, cols=ncol)
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = True
            for ri, row in enumerate(rows):
                cells = table.add_row().cells
                for ci in range(ncol):
                    cell = cells[ci]
                    text = row[ci] if ci < len(row) else ""
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_after = Pt(1)
                    p.paragraph_format.line_spacing = 1.1
                    if ri == 0:
                        add_inline(p, text, size=8.8, color=RGBColor(0xFF, 0xFF, 0xFF), bold=True)
                        shade_cell(cell, HEAD_BG)
                    else:
                        add_inline(p, text, size=8.8)
                        if ri % 2 == 0:
                            shade_cell(cell, "F4F7F9")
            fit_columns(table, rows)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
            continue

    doc.save(out_path)
    return blocks


# ---------------------------------------------------------------------- preview
def html_preview(blocks, out_html, title):
    parts = []
    for kind, payload in blocks:
        if kind == "blank":
            continue
        if kind.startswith("h") and kind != "hr":
            lvl = kind[1]
            parts.append(f"<h{lvl}>{payload}</h{lvl}>")
        elif kind == "p":
            parts.append(f"<p>{payload}</p>")
        elif kind == "bullet":
            parts.append(f"<li>{payload[1]}</li>")
        elif kind == "num":
            parts.append(f"<li>{payload[1]}</li>")
        elif kind == "check":
            parts.append(f"<p class='chk'>{payload}</p>")
        elif kind == "quote":
            parts.append(f"<blockquote>{payload}</blockquote>")
        elif kind == "code":
            parts.append("<pre>" + "\n".join(payload) + "</pre>")
        elif kind == "table":
            rowsh = "".join(
                "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in payload)
            parts.append(f"<table>{rowsh}</table>")
    css = """
    body{font-family:Calibri,'Microsoft YaHei';width:760px;margin:20px auto;color:#12263A;line-height:1.32;font-size:10.5pt}
    h1{font-size:17pt;margin:4px 0 8px} h2{font-size:13pt;color:#1B7F79;margin:14px 0 6px}
    h3{font-size:11.5pt;margin:10px 0 4px}
    table{border-collapse:collapse;width:100%;font-size:8.8pt;margin:4px 0}
    td{border:1px solid #b9c3cc;padding:3px 5px}
    tr:first-child td{background:#12263A;color:#fff;font-weight:bold}
    tr:nth-child(even) td{background:#f4f7f9}
    pre{background:#f1f4f6;padding:6px;font-family:Consolas;font-size:8.8pt}
    blockquote{margin-left:16px;color:#555F6B;font-size:9.5pt}
    li{margin:2px 0}
    """
    Path(out_html).write_text(
        f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>"
        + "".join(parts) + "</body></html>", encoding="utf-8")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    preview = "--preview" in sys.argv
    for md in args:
        src = Path(md)
        dst = src.with_suffix(".docx")
        blocks = build(src, dst)
        print("docx:", dst.name, f"{len(blocks)} blocks")
        if preview:
            html_preview(blocks, src.with_suffix(".preview.html"), src.stem)
