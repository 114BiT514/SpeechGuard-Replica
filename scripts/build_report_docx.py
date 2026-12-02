# -*- coding: utf-8 -*-
"""[M8] 生成正式项目报告 Word 版：docs/SpeechGuard复现项目报告.docx

版式规范（docx 技能 · 学术场景）：
- A4，上下 2.54cm、左 3.0cm、右 2.5cm；正文宋体小四 1.5 倍行距、首行缩进 2 字符、两端对齐；
- 标题黑体（H1 三号居中 / H2 小三 / H3 四号），全部走 Heading 样式（目录可索引）；
- 三线表（表题在上，keepNext，表头跨页重复 + 行禁拆），图题在下（五号宋体居中）；
- 三节页码：封面无页码 → 摘要+目录罗马数字 i,ii → 正文阿拉伯数字从 1；
- TOC 域 + updateFields，打开 Word 提示更新目录。

用法：E:/Miniconda/envs/speechguard/python.exe scripts/build_report_docx.py
"""
import os
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "scripts"))

from docx import Document
from docx.shared import Pt, Inches, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.section import WD_SECTION_START
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

from report_content import ABSTRACT, KEYWORDS, CONTENT, COVER

OUT = os.path.join(PROJ, "docs", "SpeechGuard复现项目报告.docx")
HEADER_TITLE = "SpeechGuard 复现与探索：可恢复、可定制的语音隐私保护系统"
TOC_MARKER = "⟦TOC_ENTRIES⟧"
TOC_BOOKMARKS = []  # [(bookmark_name, level, text)] 按出现顺序，供注入器使用
BLACK = RGBColor(0, 0, 0)
GREY = RGBColor(0x33, 0x33, 0x33)


def add_bookmark(p, bid, name):
    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(bid))
    start.set(qn("w:name"), name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(bid))
    ppr = p._p.find(qn("w:pPr"))
    p._p.insert(list(p._p).index(ppr) + 1 if ppr is not None else 0, start)
    p._p.append(end)


# ───────────────────────────── 底层工具 ─────────────────────────────

def set_ea(obj_rpr_owner, east):
    """给 style 或 run 的 rPr 设置中文字体。"""
    rpr = obj_rpr_owner.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    fonts.set(qn("w:eastAsia"), east)


def style_font(style, cn, en, size_pt, bold=None, color=BLACK):
    style.font.name = en
    set_ea(style.element, cn)
    style.font.size = Pt(size_pt)
    if bold is not None:
        style.font.bold = bold
    style.font.color.rgb = color


def run_font(run, cn="宋体", en="Times New Roman", size=12, bold=False,
             color=BLACK, italic=False):
    run.font.name = en
    set_ea(run._r, cn)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color


def para(doc_or_cell, text=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True,
         size=12, cn="宋体", en="Times New Roman", bold=False, color=BLACK,
         before=0, after=0, line=1.5, keep_next=False, italic=False):
    p = doc_or_cell.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = align
    if indent:
        pf.first_line_indent = Pt(size * 2)
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if line:
        pf.line_spacing = line
    pf.keep_with_next = keep_next
    if text is not None:
        r = p.add_run(text)
        run_font(r, cn, en, size, bold, color, italic)
    return p


def field_run(p, instr, placeholder=None, close=True):
    """插入一个域：begin + instrText + [separate + 占位文本] + [end]。
    close=False 时不追加 end（域结果跨段落时由后续段落补 end）。"""
    r1 = p.add_run()
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), "begin")
    r1._r.append(fc)
    r2 = p.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = instr
    r2._r.append(it)
    if placeholder is not None:
        r3 = p.add_run()
        sp = OxmlElement("w:fldChar")
        sp.set(qn("w:fldCharType"), "separate")
        r3._r.append(sp)
        p.add_run(placeholder)
    elif not close:
        r3 = p.add_run()
        sp = OxmlElement("w:fldChar")
        sp.set(qn("w:fldCharType"), "separate")
        r3._r.append(sp)
    if close:
        r4 = p.add_run()
        fe = OxmlElement("w:fldChar")
        fe.set(qn("w:fldCharType"), "end")
        r4._r.append(fe)


def set_pgnum(section, fmt=None, start=None):
    sect_pr = section._sectPr
    for el in sect_pr.findall(qn("w:pgNumType")):
        sect_pr.remove(el)
    pg = OxmlElement("w:pgNumType")
    if fmt:
        pg.set(qn("w:fmt"), fmt)
    if start is not None:
        pg.set(qn("w:start"), str(start))
    cols = sect_pr.find(qn("w:cols"))
    if cols is not None:
        cols.addprevious(pg)
    else:
        sect_pr.append(pg)


def page_header(section):
    section.header.is_linked_to_previous = False
    hdr = section.header
    p = hdr.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ppr = p._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "000000")
    pbdr.append(bottom)
    ppr.append(pbdr)
    r = p.add_run(HEADER_TITLE)
    run_font(r, "宋体", "Times New Roman", 9, color=GREY)


def page_footer(section, fmt):
    """fmt: 'ROMAN' 或 'arabic'（显式格式开关，WPS 兼容）。"""
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("- ")
    run_font(r1, "宋体", "Times New Roman", 10.5)
    fr = p.add_run()
    run_font(fr, "宋体", "Times New Roman", 10.5)
    fc = OxmlElement("w:fldChar")
    fc.set(qn("w:fldCharType"), "begin")
    fr._r.append(fc)
    ir = p.add_run()
    run_font(ir, "宋体", "Times New Roman", 10.5)
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" PAGE \\* {fmt} \\* MERGEFORMAT "
    ir._r.append(it)
    er = p.add_run()
    run_font(er, "宋体", "Times New Roman", 10.5)
    fe = OxmlElement("w:fldChar")
    fe.set(qn("w:fldCharType"), "end")
    er._r.append(fe)
    r2 = p.add_run(" -")
    run_font(r2, "宋体", "Times New Roman", 10.5)


# ───────────────────────────── 封面 ─────────────────────────────

def build_cover(doc):
    para(doc, COVER["school"], align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
         size=22, cn="黑体", bold=True, before=70, after=0, line=None)
    para(doc, COVER["doc_type"], align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
         size=18, cn="黑体", before=30, after=0)
    para(doc, COVER["title_lines"][0], align=WD_ALIGN_PARAGRAPH.CENTER,
         indent=False, size=18, cn="黑体", bold=True, before=80, after=0)
    para(doc, COVER["title_lines"][1], align=WD_ALIGN_PARAGRAPH.CENTER,
         indent=False, size=18, cn="黑体", bold=True, before=4, after=0)
    para(doc, COVER["title_en"], align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
         size=12, before=12, after=14)

    tbl = doc.add_table(rows=len(COVER["meta"]), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = tbl._tbl.tblPr
    for tag in ("w:tblBorders",):
        borders = OxmlElement(tag)
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "none")
            e.set(qn("w:sz"), "0")
            e.set(qn("w:space"), "0")
            borders.append(e)
        tblPr.append(borders)
    NB = OxmlElement("w:tblCellMar")
    for edge, w in (("top", 60), ("bottom", 60), ("left", 120), ("right", 120)):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:w"), str(w))
        e.set(qn("w:type"), "dxa")
        NB.append(e)
    tblPr.append(NB)
    for i, (label, value) in enumerate(COVER["meta"]):
        row = tbl.rows[i]
        row.height = Pt(21)
        for j, txt in enumerate((label + "：", value)):
            cell = row.cells[j]
            cell.width = Emu(int(Inches(5.6) * (0.32 if j == 0 else 0.68)))
            if j == 1:
                tcPr = cell._tc.get_or_add_tcPr()
                borders = OxmlElement("w:tcBorders")
                b = OxmlElement("w:bottom")
                b.set(qn("w:val"), "single")
                b.set(qn("w:sz"), "4")
                b.set(qn("w:space"), "0")
                b.set(qn("w:color"), "000000")
                borders.append(b)
                tcPr.append(borders)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf = p.paragraph_format
            pf.space_before = Pt(2)
            pf.space_after = Pt(2)
            pf.line_spacing = 1.15
            r = p.add_run(txt)
            run_font(r, "宋体", "Times New Roman", 14)


# ───────────────────────────── 摘要 / 目录 ─────────────────────────────

def build_front_matter(doc):
    para(doc, "摘　要", align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
         size=16, cn="黑体", bold=True, before=6, after=12, keep_next=True)
    for t in ABSTRACT:
        para(doc, t)
    p = para(doc, "", indent=False, before=10)
    r = p.add_run("关键词：")
    run_font(r, "黑体", "Times New Roman", 12, bold=True)
    r2 = p.add_run(KEYWORDS)
    run_font(r2, "宋体", "Times New Roman", 12)
    br = p.add_run()
    from docx.enum.text import WD_BREAK
    br.add_break(WD_BREAK.PAGE)

    para(doc, "目　录", align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
         size=16, cn="黑体", bold=True, before=6, after=12, keep_next=True)
    # TOC 域三段式：begin+instr+separate → 占位标记段（由 inject_toc_entries.py
    # 替换为目录条目，保持在域结果内，Word 更新域时整体替换、不会出现两份目录）→ end
    p_begin = doc.add_paragraph()
    field_run(p_begin, ' TOC \\o "1-3" \\h \\z \\u ', placeholder=None, close=False)
    para(doc, TOC_MARKER, align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, size=10.5)
    p_end = doc.add_paragraph()
    r = p_end.add_run()
    fe = OxmlElement("w:fldChar")
    fe.set(qn("w:fldCharType"), "end")
    r._r.append(fe)
    para(doc, "注：本目录由域代码生成。编辑正文后请在目录上右键选择\u201c更新域→更新整个目录\u201d"
              "以刷新页码。", align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, size=9,
         color=RGBColor(0x88, 0x88, 0x88), italic=True, before=8)


# ───────────────────────────── 表格 ─────────────────────────────

def three_line_table(doc, header, rows, widths_pct, first_col_left=False):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(header))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr

    # 表总宽 100% + 固定布局（列宽百分比才生效）
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), "5000")
    tblW.set(qn("w:type"), "pct")
    tblPr.append(tblW)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)

    borders = OxmlElement("w:tblBorders")
    for edge, sz in (("top", "8"), ("bottom", "8")):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), sz)
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "000000")
        borders.append(e)
    for edge in ("left", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "none")
        e.set(qn("w:sz"), "0")
        e.set(qn("w:space"), "0")
        borders.append(e)
    tblPr.append(borders)

    mar = OxmlElement("w:tblCellMar")
    for edge, w in (("top", 40), ("bottom", 40), ("left", 80), ("right", 80)):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:w"), str(w))
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    tblPr.append(mar)

    def fill(cell, text, bold=False, shade=None, align=None):
        tcPr = cell._tc.get_or_add_tcPr()
        va = OxmlElement("w:vAlign")
        va.set(qn("w:val"), "center")
        tcPr.append(va)
        if shade:
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), shade)
            tcPr.append(shd)
        p = cell.paragraphs[0]
        pf = p.paragraph_format
        pf.alignment = align or WD_ALIGN_PARAGRAPH.CENTER
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.line_spacing = 1.25
        if text:
            r = p.add_run(text)
            run_font(r, "宋体", "Times New Roman", 10.5, bold=bold)

    # 列宽（百分比，WPS 安全）
    for j, w in enumerate(widths_pct):
        for i in range(len(rows) + 1):
            tcPr = tbl.rows[i].cells[j]._tc.get_or_add_tcPr()
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None:
                tcW = OxmlElement("w:tcW")
                tcPr.append(tcW)
            tcW.set(qn("w:w"), str(w * 50))
            tcW.set(qn("w:type"), "pct")

    # 表头行
    hrow = tbl.rows[0]
    trPr = hrow._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    trPr.append(th)
    cs = OxmlElement("w:cantSplit")
    trPr.append(cs)
    for j, text in enumerate(header):
        cell = hrow.cells[j]
        tcPr = cell._tc.get_or_add_tcPr()
        tb = OxmlElement("w:tcBorders")
        b = OxmlElement("w:bottom")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), "000000")
        tb.append(b)
        tcPr.append(tb)
        fill(cell, text, bold=True, shade="F5F7FA")

    for i, row_data in enumerate(rows):
        row = tbl.rows[i + 1]
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        trPr.append(cs)
        for j, text in enumerate(row_data):
            cell = row.cells[j]
            long_text = len(str(text)) > 22
            align = (WD_ALIGN_PARAGRAPH.LEFT
                     if (long_text or (first_col_left and j == 0))
                     else WD_ALIGN_PARAGRAPH.CENTER)
            fill(cell, str(text), align=align)
    return tbl


# ───────────────────────────── 正文渲染 ─────────────────────────────

def render_content(doc):
    global TOC_BOOKMARKS
    for item in CONTENT:
        kind = item[0]
        if kind in ("h1", "h1x"):
            text = item[1]
            level = 1
        elif kind == "h2":
            text, level = item[1], 2
        elif kind == "h3":
            text, level = item[1], 3
        else:
            text, level = None, None
        if text is not None:
            sizes = {1: 16, 2: 15, 3: 14}
            para(doc, text,
                 align=WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT,
                 indent=False, size=sizes[level], cn="黑体", bold=True,
                 before={1: 18, 2: 14, 3: 10}[level],
                 after={1: 12, 2: 8, 3: 6}[level],
                 keep_next=True, line=None)
            doc.paragraphs[-1].style = doc.styles[f"Heading {level}"]
            name = f"_Toc9{len(TOC_BOOKMARKS):05d}"
            add_bookmark(doc.paragraphs[-1], 900000 + len(TOC_BOOKMARKS), name)
            TOC_BOOKMARKS.append((name, level, text))
            continue
        if kind == "p":
            para(doc, item[1])
        elif kind == "pc":
            para(doc, item[1], align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
                 before=6, after=6)
        elif kind == "fig":
            path, caption, width_in = item[1], item[2], item[3]
            doc.add_picture(os.path.join(PROJ, path), width=Inches(width_in))
            pic_p = doc.paragraphs[-1]
            pic_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pic_p.paragraph_format.keep_with_next = True
            pic_p.paragraph_format.space_before = Pt(8)
            para(doc, caption, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
                 size=10.5, before=4, after=10)
        elif kind == "tcap":
            para(doc, item[1], align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
                 size=10.5, before=10, after=4, keep_next=True)
        elif kind == "table":
            header, rows, widths = item[1], item[2], item[3]
            first_left = item[4] if len(item) > 4 else False
            three_line_table(doc, header, rows, widths, first_left)
            para(doc, "", indent=False, size=6, after=4, line=1.0)
        elif kind == "code":
            for line_text in item[1]:
                p = para(doc, line_text if line_text else " ",
                         align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, size=9,
                         cn="宋体", en="Consolas", after=0, line=1.15)
        elif kind == "ref":
            p = para(doc, item[1], align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                     indent=False, size=10.5, after=4)
            pf = p.paragraph_format
            pf.left_indent = Pt(21)
            pf.first_line_indent = Pt(-21)


# ───────────────────────────── 主流程 ─────────────────────────────

def main():
    doc = Document()

    # 全局默认样式：正文宋体小四 1.5 倍行距
    normal = doc.styles["Normal"]
    style_font(normal, "宋体", "Times New Roman", 12, color=BLACK)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)

    # Heading 样式（黑体、黑色；H1 居中）
    h1 = doc.styles["Heading 1"]
    style_font(h1, "黑体", "Times New Roman", 16, bold=True)
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.space_before = Pt(18)
    h1.paragraph_format.space_after = Pt(12)
    h1.paragraph_format.line_spacing = 1.3
    h2 = doc.styles["Heading 2"]
    style_font(h2, "黑体", "Times New Roman", 15, bold=True)
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2.paragraph_format.space_before = Pt(14)
    h2.paragraph_format.space_after = Pt(8)
    h2.paragraph_format.line_spacing = 1.3
    h3 = doc.styles["Heading 3"]
    style_font(h3, "黑体", "Times New Roman", 14, bold=True)
    h3.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h3.paragraph_format.space_before = Pt(10)
    h3.paragraph_format.space_after = Pt(6)
    h3.paragraph_format.line_spacing = 1.3

    # TOC 条目样式（Word 更新目录时按名称 "toc 1/2/3" 套用）
    from docx.enum.style import WD_STYLE_TYPE
    for name, sid, left_pt, bold in (("toc 1", "TOC1", 0, True),
                                     ("toc 2", "TOC2", 15, False),
                                     ("toc 3", "TOC3", 30, False)):
        st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        st.element.set(qn("w:styleId"), sid)
        style_font(st, "宋体", "Times New Roman", 10.5, bold=bold)
        pf = st.paragraph_format
        pf.line_spacing = 1.25
        pf.space_before = Pt(1)
        pf.space_after = Pt(1)
        pf.left_indent = Pt(left_pt)

    # ── 节 1：封面（无页眉页脚页码）──
    sec1 = doc.sections[0]
    sec1.page_width = Emu(11906 * 635)
    sec1.page_height = Emu(16838 * 635)
    sec1.top_margin = Emu(1440 * 635)
    sec1.bottom_margin = Emu(1440 * 635)
    sec1.left_margin = Emu(1701 * 635)
    sec1.right_margin = Emu(1417 * 635)
    build_cover(doc)

    # ── 节 2：摘要 + 目录（罗马页码）──
    sec2 = doc.add_section(WD_SECTION_START.NEW_PAGE)
    sec2.top_margin = Emu(1440 * 635)
    sec2.bottom_margin = Emu(1440 * 635)
    sec2.left_margin = Emu(1701 * 635)
    sec2.right_margin = Emu(1417 * 635)
    sec2.header_distance = Emu(850 * 635)
    sec2.footer_distance = Emu(992 * 635)
    set_pgnum(sec2, fmt="upperRoman", start=1)
    page_header(sec2)
    page_footer(sec2, "ROMAN")
    build_front_matter(doc)

    # ── 节 3：正文 + 参考文献 + 附录（阿拉伯页码，从 1 起）──
    sec3 = doc.add_section(WD_SECTION_START.NEW_PAGE)
    sec3.top_margin = Emu(1440 * 635)
    sec3.bottom_margin = Emu(1440 * 635)
    sec3.left_margin = Emu(1701 * 635)
    sec3.right_margin = Emu(1417 * 635)
    sec3.header_distance = Emu(850 * 635)
    sec3.footer_distance = Emu(992 * 635)
    set_pgnum(sec3, fmt="decimal", start=1)
    page_header(sec3)
    page_footer(sec3, "arabic")
    render_content(doc)

    # 打开时提示更新域（目录页码）
    settings = doc.settings.element
    uf = OxmlElement("w:updateFields")
    uf.set(qn("w:val"), "true")
    settings.append(uf)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    doc.save(OUT)
    print("saved:", OUT)


if __name__ == "__main__":
    main()
