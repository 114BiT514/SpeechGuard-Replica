# -*- coding: utf-8 -*-
"""[一次性] 用 Word COM 把报告 docx 导出 PDF，并用 PyMuPDF 渲染每页 PNG 供视觉验收。
若本机无 Word，则尝试 WPS（KWPS.Application）。"""
import os
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCX = os.path.join(PROJ, "docs", "SpeechGuard复现项目报告.docx")
PDF = os.path.join(PROJ, "data", "probe", "report_preview.pdf")
PAGES_DIR = os.path.join(PROJ, "data", "probe", "report_pages")

import pythoncom

def export_pdf():
    pythoncom.CoInitialize()
    import win32com.client
    for prog in ("Word.Application", "KWPS.Application", "wps.Application"):
        try:
            app = win32com.client.DispatchEx(prog)
        except Exception:
            continue
        try:
            app.Visible = False
            app.DisplayAlerts = 0
            doc = app.Documents.Open(DOCX, ReadOnly=1)
            # 打开时更新域（目录页码）
            try:
                doc.Fields.Update()
                for toc in doc.TablesOfContents:
                    toc.Update()
            except Exception as e:
                print("field update warn:", e)
            doc.SaveAs2(PDF, FileFormat=17)  # wdFormatPDF
            doc.Close(False)
            print("exported via", prog, "->", PDF)
            return True
        finally:
            app.Quit()
    return False

if __name__ == "__main__":
    ok = export_pdf()
    if not ok:
        print("NO_WORD")
        sys.exit(1)
    os.makedirs(PAGES_DIR, exist_ok=True)
    import pymupdf
    pdf = pymupdf.open(PDF)
    paths = []
    for i, page in enumerate(pdf, 1):
        pix = page.get_pixmap(dpi=110)
        p = os.path.join(PAGES_DIR, f"page_{i:02d}.png")
        pix.save(p)
        paths.append(p)
    print("pages:", len(paths))
    print("\n".join(paths))
