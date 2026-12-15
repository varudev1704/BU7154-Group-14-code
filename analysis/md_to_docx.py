# Converts a report markdown file to .docx: headings, paragraphs, bullet/numbered lists, tables, bold/italic,
# blockquotes, and figures inserted above each "Figure N." caption.  Usage: md_to_docx.py in.md out.docx
import re, sys
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

SRC, DST = sys.argv[1], sys.argv[2]
FIG = {"1": "outputs/revision/fig1_vote_distribution.png", "2": "outputs/revision/fig2_cell8_first_look.png", "3": "outputs/revision/fig3_irr_forest.png",
       "4": "outputs/revision/fig4_roc.png", "5": "outputs/revision/fig5_pooled_by_category.png", "6": "outputs/revision/fig6_arousal_curve.png"}
doc = Document()
sec = doc.sections[0]; sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"): setattr(sec, m, Cm(2.2))
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.15

def runs(p, text, size=None, italic=False):
    for part in re.split(r"(\[[^\[\]]*(?:PENDING|TO FILL)[^\[\]]*\]|\*\*[^*]+\*\*|\*[^*\s][^*]*\*)", text):
        if not part: continue
        if part.startswith("**") and part.endswith("**"): r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2: r = p.add_run(part[1:-1]); r.italic = True
        else: r = p.add_run(part.replace("\\|", "|"))
        if size: r.font.size = Pt(size)
        if italic: r.italic = True
        if part.startswith("[") and ("PENDING" in part or "TO FILL" in part): r.font.highlight_color = 7  # yellow highlight for pending human checks
def shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd"); s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), hexcol); tcPr.append(s)

lines = open(SRC).read().splitlines(); i = 0; first_h1 = True
while i < len(lines):
    l = lines[i]
    if not l.strip(): i += 1; continue
    if l.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            if not re.match(r"^\|\s*-", lines[i]):
                cells = [c.strip() for c in re.split(r"(?<!\\)\|", lines[i].strip())[1:-1]]
                rows.append(cells)
            i += 1
        n = max(len(r) for r in rows); t = doc.add_table(rows=len(rows), cols=n); t.style = "Table Grid"
        for ri, r in enumerate(rows):
            for ci in range(n):
                c = t.cell(ri, ci); c.text = ""; p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0)
                runs(p, r[ci] if ci < len(r) else "", size=9)
                if ri == 0:
                    for rr in p.runs: rr.bold = True
                    shade(c, "F0EFEC")
        doc.add_paragraph()
        continue
    m = re.match(r"^(#{1,3}) (.*)", l)
    if m:
        lvl = len(m.group(1)); txt = m.group(2)
        if lvl == 1 and first_h1: first_h1 = False; h = doc.add_heading(txt, 0)
        else:
            if txt in ("Executive Summary", "References", "Appendices"): doc.add_page_break()
            h = doc.add_heading(txt, lvl)
        i += 1; continue
    if l.startswith("> "):
        p = doc.add_paragraph(); runs(p, l[2:], italic=True); p.paragraph_format.left_indent = Cm(0.8); i += 1; continue
    mb = re.match(r"^(\s*)- (.*)", l); mn = re.match(r"^(\s*)(\d+)\. (.*)", l)
    if mb:
        p = doc.add_paragraph(style="List Bullet"); runs(p, mb.group(2)); i += 1; continue
    if mn:
        p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(0.9); p.paragraph_format.first_line_indent = Cm(-0.6)
        p.add_run(f"{mn.group(2)}.  "); runs(p, mn.group(3)); i += 1; continue
    fm = re.match(r"^Figure (\d)\. (.*)", l)
    if fm and fm.group(1) in FIG:
        pi = doc.add_paragraph(); pi.alignment = WD_ALIGN_PARAGRAPH.CENTER; pi.add_run().add_picture(FIG[fm.group(1)], width=Cm(15.5))
        p = doc.add_paragraph(); r = p.add_run(f"Figure {fm.group(1)}. "); r.bold = True; r.font.size = Pt(9.5)
        runs(p, fm.group(2), size=9.5, italic=True); i += 1; continue
    p = doc.add_paragraph(); runs(p, l); i += 1
doc.save(DST); print("saved", DST)
