# -*- coding: utf-8 -*-
"""[M8] 把目录条目注入 TOC 域内（替换占位标记段）。

前置：build_report_docx.py 已生成 docx（TOC 域 = begin+instr+separate → ⟦TOC_ENTRIES⟧ 标记段 → end），
且 Word COM 已导出一份"更新域后"的预览 PDF（其正文页码即真实页码）。

本脚本：
1. 从预览 PDF 提取每个标题的真实正文页码（正文页 = 页脚为阿拉伯数字 "- N -" 的页）；
2. 在 docx 的 TOC 域结果内（标记段位置）插入 40 条目录条目：标题 + 点线制表位 + PAGEREF 域；
3. 条目使用 toc 1/2/3 段落样式与 _Toc9xxxxx 书签，Word/WPS 更新域时整体替换，不会产生重复目录。

用法：python inject_toc_entries.py <docx> <preview_pdf>
"""
import os
import re
import shutil
import sys
import zipfile

import pymupdf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_content import CONTENT  # noqa: E402

MARKER = "\u27e6TOC_ENTRIES\u27e7"


def headings():
    out = []
    for item in CONTENT:
        if item[0] in ("h1", "h1x"):
            out.append((1, item[1]))
        elif item[0] == "h2":
            out.append((2, item[1]))
        elif item[0] == "h3":
            out.append((3, item[1]))
    return out


def norm(s):
    return re.sub(r"\s+", "", s)


def page_map(pdf_path, heads):
    pdf = pymupdf.open(pdf_path)
    raws = [p.get_text() for p in pdf]
    pages = [norm(t) for t in raws]
    # 每页页脚取第一个 "- N -" 匹配（正文文本中极少出现该形态）
    footers = []
    for raw in raws:
        m = re.search(r"-\s*([0-9IVX]+)\s*-", raw)
        footers.append(m.group(1) if m else None)
    body_start = None
    for i, f in enumerate(footers):
        if f and f.isdigit():
            body_start = i
            break
    if body_start is None:
        raise SystemExit("未找到正文页（阿拉伯页码）")
    print("正文起始 PDF 页:", body_start + 1, "（页脚 1）")
    mapping = []
    pos = body_start
    for lvl, text in heads:
        key = norm(text)
        found = None
        for i in range(pos, len(pages)):
            if i >= body_start and key in pages[i]:
                found = i
                break
        if found is None:
            found = pos
            print("WARN: 未定位标题页码:", text)
        mapping.append((lvl, text, found - body_start + 1))
        pos = found
    return mapping


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def entry_xml(name, lvl, text, page):
    bold = "<w:b/>" if lvl == 1 else ""
    rpr = ('<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
           'w:eastAsia="宋体"/>' + bold + '<w:color w:val="000000"/>'
           '<w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr>')
    return (
        '<w:p><w:pPr><w:pStyle w:val="TOC%d"/>'
        '<w:tabs><w:tab w:val="right" w:leader="dot" w:pos="9026"/></w:tabs>'
        '<w:spacing w:before="40" w:after="40" w:line="300" w:lineRule="auto"/></w:pPr>'
        '<w:r>%s<w:t xml:space="preserve">%s</w:t></w:r>'
        '<w:r><w:tab/></w:r>'
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        '<w:r><w:instrText xml:space="preserve"> PAGEREF %s \\h </w:instrText></w:r>'
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        '<w:r>%s<w:t>%s</w:t></w:r>'
        '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
        '</w:p>' % (lvl, rpr, esc(text), name, rpr, page)
    )


def main(docx_path, pdf_path):
    heads = headings()
    mapping = page_map(pdf_path, heads)
    assert len(mapping) == 40, f"标题数 {len(mapping)} != 40"

    x = zipfile.ZipFile(docx_path)
    names = x.namelist()
    doc = x.read("word/document.xml").decode("utf-8")

    pos = doc.find(MARKER)
    assert pos >= 0, "未找到 TOC 占位标记"
    p_start = max(doc.rfind("<w:p>", 0, pos), doc.rfind("<w:p ", 0, pos))
    p_end = doc.find("</w:p>", pos) + len("</w:p>")

    entries = "".join(
        entry_xml(f"_Toc9{i:05d}", lvl, text, page)
        for i, (lvl, text, page) in enumerate(mapping))
    doc = doc[:p_start] + entries + doc[p_end:]

    tmp = docx_path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for name in names:
            data = doc.encode("utf-8") if name == "word/document.xml" else x.read(name)
            zout.writestr(name, data)
    x.close()
    shutil.move(tmp, docx_path)
    print(f"注入 {len(mapping)} 条目录条目:", docx_path)
    for lvl, text, page in mapping[:6]:
        print("  ", " " * (lvl - 1) * 2, text, "->", page)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
