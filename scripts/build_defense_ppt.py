"""构建答辩 PPT（14 页，对齐 docs/验收PPT大纲.md）。
运行: E:/Miniconda/envs/speechguard/python.exe scripts/build_defense_ppt.py
输出: docs/答辩PPT.pptx
"""
import math, random, struct
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION

EMU = 914400
def IN(v): return Emu(int(v * EMU))
W, H, M = 13.333, 7.5, 0.55
DARK = RGBColor(0x1C, 0x2B, 0x33); BG = RGBColor(0xF7, 0xF9, 0xF8)
PRI = RGBColor(0x2F, 0x6D, 0x6A); PRI_L = RGBColor(0x6B, 0xA8, 0xA3); PRI_D = RGBColor(0x1F, 0x45, 0x43)
ACC = RGBColor(0xE0, 0x7E, 0x2A); TXT = RGBColor(0x24, 0x32, 0x38); MUT = RGBColor(0x64, 0x74, 0x7C)
LINE = RGBColor(0xD3, 0xDC, 0xD9); TINT = RGBColor(0xE9, 0xF1, 0xEF); WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT = RGBColor(0xA9, 0xBC, 0xC2)
FONT = "Microsoft YaHei"

prs = Presentation(); prs.slide_width, prs.slide_height = IN(W), IN(H)
BLANK = prs.slide_layouts[6]

def slide(dark=False):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = DARK if dark else BG
    return s

def _style(r, size, color, bold):
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, FONT
    rPr = r._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        e = rPr.find(qn(tag))
        if e is None:
            e = rPr.makeelement(qn(tag), {}); rPr.append(e)
        e.set("typeface", FONT)

def txt(s, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, wrap=True):
    tb = s.shapes.add_textbox(IN(x), IN(y), IN(w), IN(h))
    tf = tb.text_frame
    tf.word_wrap, tf.vertical_anchor = wrap, anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = p.get("align", PP_ALIGN.LEFT)
        if p.get("after") is not None: para.space_after = Pt(p["after"])
        if p.get("before") is not None: para.space_before = Pt(p["before"])
        for t, sz, c, b in p["runs"]:
            r = para.add_run(); r.text = t; _style(r, sz, c, b)
    return tb

def rect(s, x, y, w, h, fill=None, line=None, lw=1.0, rad=None):
    shp = s.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rad is not None else MSO_SHAPE.RECTANGLE,
        IN(x), IN(y), IN(w), IN(h))
    if rad is not None:
        try: shp.adjustments[0] = rad
        except Exception: pass
    if fill is None: shp.fill.background()
    else: shp.fill.solid(); shp.fill.fore_color.rgb = fill
    if line is None: shp.line.fill.background()
    else: shp.line.color.rgb = line; shp.line.width = Pt(lw)
    shp.shadow.inherit = False
    return shp

def png_size(p):
    with open(p, "rb") as f: h = f.read(26)
    return struct.unpack(">II", h[16:24])

def pic(s, path, x, y, w, h):
    iw, ih = png_size(path)
    k = min(w / iw, h / ih)
    dw, dh = iw * k, ih * k
    s.shapes.add_picture(path, IN(x + (w - dw) / 2), IN(y + (h - dh) / 2), IN(dw), IN(dh))
    return dw, dh

def wave(s, x, y, w, hmax, n=26, seed=3, base=PRI_L, hi=ACC):
    rnd = random.Random(seed)
    gap = 0.07; bw = (w - (n - 1) * gap) / n
    for i in range(n):
        hh = hmax * (0.22 + 0.78 * abs(math.sin(i * 0.52 + seed) + rnd.uniform(-0.3, 0.3)))
        rect(s, x + i * (bw + gap), y + (hmax - hh) / 2, bw, hh,
             fill=(hi if i % 7 == 3 else base), rad=0.5)

def chrome(s, idx, kicker, title, sub=None):
    txt(s, M, 0.42, 8, 0.3, [{"runs": [(kicker, 13, PRI, True)]}])
    txt(s, M, 0.72, W - 2 * M, 0.62, [{"runs": [(title, 27, TXT, True)]}])
    if sub:
        txt(s, M, 1.28, W - 2 * M, 0.34, [{"runs": [(sub, 14, MUT, False)]}])
    txt(s, W - 1.5, H - 0.42, 1.0, 0.3,
        [{"runs": [(f"{idx:02d} / 14", 12, MUT, False)], "align": PP_ALIGN.RIGHT}])

def src(s, text):
    txt(s, M, H - 0.42, 9, 0.3, [{"runs": [("来源: " + text, 12, MUT, False)]}])

def notes(s, text):
    s.notes_slide.notes_text_frame.text = text

def col_chart(s, x, y, w, h, cats, a_name, a_vals, b_name, b_vals, vmax, title):
    cd = CategoryChartData(); cd.categories = cats
    cd.add_series(a_name, a_vals); cd.add_series(b_name, b_vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, IN(x), IN(y), IN(w), IN(h), cd)
    ch = gf.chart
    ch.font.size, ch.font.name = Pt(12), FONT
    ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    pl = ch.plots[0]; pl.gap_width = 80
    pl.has_data_labels = True
    dl = pl.data_labels; dl.font.size = Pt(12); dl.number_format = "0.0"
    dl.number_format_is_linked = False
    for ser, col in zip(ch.series, (PRI, ACC)):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = col
    va = ch.value_axis
    va.maximum_scale, va.minimum_scale = vmax, 0
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LINE
    va.tick_labels.font.size = Pt(12)
    ch.category_axis.tick_labels.font.size = Pt(12)
    ch.has_title = True; ch.chart_title.text_frame.text = title
    r = ch.chart_title.text_frame.paragraphs[0].runs[0]
    r.font.size, r.font.name = Pt(13), FONT
    return ch

# ---------------------------------------------------------------- 1 封面
s = slide(dark=True)
wave(s, 0.9, 1.15, W - 1.8, 0.95)
txt(s, 0.9, 2.55, W - 1.8, 1.0, [{"runs": [("SpeechGuard 复现与探索", 46, WHITE, True)]}])
txt(s, 0.9, 3.55, W - 1.8, 0.5,
    [{"runs": [("可恢复、可定制的语音隐私保护 · USENIX Security 2025 论文复现", 18, PRI_L, False)]}])
for i, (num, lab) in enumerate([("3 数据集", "LibriSpeech / VCTK / 自录 11 人"),
                                 ("66 项", "单元测试全绿"),
                                 ("910B4", "华为云昇腾 NPU 全链路"),
                                 ("15 分", "加分项四层闭环")]):
    x = 0.9 + i * 2.95
    txt(s, x, 4.75, 2.7, 0.6, [{"runs": [(num, 26, ACC if i == 3 else WHITE, True)]}])
    txt(s, x, 5.35, 2.7, 0.5, [{"runs": [(lab, 13, SOFT, False)]}])
rect(s, 0.9, 6.15, W - 1.8, 0.012, fill=RGBColor(0x3A, 0x4E, 0x58))
txt(s, 0.9, 6.45, W - 1.8, 0.4,
    [{"runs": [("语音识别与合成课程大作业 · 2026 年 12 月验收 · 汇报：成员 A / 成员 B", 13, SOFT, False)]}])
notes(s, "开场 30 秒：一句话电梯陈述——免训练的语音隐私保护系统，抹声纹、藏敏感词、持密钥可精确恢复；我们完成全量复现、上云部署，并做了论文没有的真实信道探索。")

# ---------------------------------------------------------------- 2 背景与方案
s = slide(); chrome(s, 2, "背景", "云上语音会泄露两次：你是谁，你说了什么")
txt(s, M, 1.55, 5.7, 0.35, [{"runs": [("现有方法的三个死胡同", 15, PRI_D, True)]}])
rows = [("变声 / 加噪", "身份和内容一起毁，且永远不可恢复"),
        ("传统加密", "安全，但密文无法播放，更无法\u201c部分可听\u201d"),
        ("可逆匿名化", "只管声纹，敏感内容（说了什么）无人负责")]
for i, (lead, d) in enumerate(rows):
    y = 2.0 + i * 0.92
    rect(s, M, y, 5.7, 0.78, fill=TINT, rad=0.12)
    txt(s, M + 0.2, y + 0.1, 1.6, 0.5, [{"runs": [(lead, 14.5, PRI_D, True)]}])
    txt(s, M + 1.85, y + 0.1, 3.7, 0.6, [{"runs": [(d, 12.5, TXT, False)]}])
txt(s, 6.75, 1.55, 6.0, 0.35, [{"runs": [("SpeechGuard 的三件套（全程免训练）", 15, PRI_D, True)]}])
steps = [("1", "抹声纹 · 多参数频率扭曲", "EER 1.6% → 40.0%：声纹系统接近失明"),
         ("2", "藏内容 · 敏感词帧级加密", "FNR 98.6%：加密词几乎无法被识别"),
         ("3", "分权限 · 属性化密钥分发", "同一音频，三类听众恢复到不同程度")]
for i, (n_, t1, t2) in enumerate(steps):
    y = 2.0 + i * 1.12
    rect(s, 6.75, y, 6.03, 0.95, fill=WHITE, line=LINE, rad=0.1)
    ov = s.shapes.add_shape(MSO_SHAPE.OVAL, IN(6.95), IN(y + 0.28), IN(0.42), IN(0.42))
    ov.fill.solid(); ov.fill.fore_color.rgb = PRI; ov.line.fill.background(); ov.shadow.inherit = False
    tf = ov.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = n_; _style(r, 16, WHITE, True)
    txt(s, 7.55, y + 0.12, 5.1, 0.4, [{"runs": [(t1, 14.5, TXT, True)]}])
    txt(s, 7.55, y + 0.5, 5.1, 0.4, [{"runs": [(t2, 12.5, ACC, False)]}])
rect(s, M, 6.05, W - 2 * M, 0.72, fill=PRI_D, rad=0.1)
txt(s, M, 6.05, W - 2 * M, 0.72,
    [{"runs": [("信号处理 + 密码学组合 · 不训练任何模型 · 持密钥可精确恢复", 15, WHITE, True)],
      "align": PP_ALIGN.CENTER}], anchor=MSO_ANCHOR.MIDDLE)
src(s, "论文 §4 · docs/report.md")
notes(s, "先讲痛点：语音同时泄露身份和内容，现有手段三选一都残缺。论文的卖点是一次满足三个要求：匿名、可懂、可恢复、可分级——而且全程免训练。")

# ---------------------------------------------------------------- 3 方法一 warping
s = slide(); chrome(s, 3, "方法一 · 声音匿名化", "分段线性频率扭曲：两组参数互换，就是逆变换")
dw, dh = pic(s, "assets/fig_m6_warp.png", M, 1.62, 6.1, 2.65)
txt(s, M, 4.35, 6.1, 0.35,
    [{"runs": [("一条随机折线把每个频率搬到新位置；α/β 互换得到它的逆曲线", 12.5, MUT, False)],
      "align": PP_ALIGN.CENTER}])
rect(s, M, 4.95, 6.1, 0.85, fill=TINT, rad=0.12)
txt(s, M, 4.95, 6.1, 0.85,
    [{"runs": [("m⁻¹(ω, α, β)  =  m(ω, β, α)", 24, PRI_D, True)], "align": PP_ALIGN.CENTER}],
    anchor=MSO_ANCHOR.MIDDLE)
pts = [("双射折线", "过 (0,0)→(αᵢ,βᵢ)→(π,π) 严格单调：每个频率被唯一搬移，内容形状整体\u201c移调\u201d但不撕裂"),
       ("每句换曲线", "同一人 60 句被 60 条不同曲线扭曲 → 声纹向量四散 → EER 1.6%→40.0%（机器认不出是谁）"),
       ("恢复零成本", "同一套代码把 α/β 对调再跑一遍，不存原始音频、不做优化：恢复 WER 2.23%（论文 9.90%）")]
txt(s, 7.0, 1.55, 5.8, 0.4, [{"runs": [("算法三步走", 15, PRI_D, True)]}])
for i, (lead, d) in enumerate(pts):
    y = 2.05 + i * 1.28
    rect(s, 7.0, y + 0.08, 0.14, 0.14, fill=ACC, rad=0.5)
    txt(s, 7.3, y, 5.5, 0.35, [{"runs": [(lead, 14.5, TXT, True)]}])
    txt(s, 7.3, y + 0.38, 5.5, 0.85, [{"runs": [(d, 12.5, MUT, False)]}])
src(s, "src/acoustic/warping.py · main_table.md")
notes(s, "核心机制：扭曲曲线是单调折线所以是双射，逆函数恰好等于 α/β 互换——这是\u201c可恢复\u201d的全部数学来源。匿名靠\u201c每句一条随机曲线\u201d打散同人一致性；可懂靠\u201c句内曲线平滑\u201d保住共振峰轨迹。")

# ---------------------------------------------------------------- 4 方法二 内容保护
s = slide(); chrome(s, 4, "方法二 · 敏感词掩盖", "定位精确到词，加密逐帧进行，音频照常播放")
flow = ["CTC 词时间戳\n（文本与时间同源）", "三路检测\n词表+正则+NER", "帧区间换算\n±8 帧余量",
        "AES-CTR 加密\n每对象独立密钥", "MP3 帧体加密\n公式(5)+quiet 版"]
bw = (W - 2 * M - 4 * 0.18) / 5
for i, t in enumerate(flow):
    x = M + i * (bw + 0.18)
    rect(s, x, 1.6, bw, 1.0, fill=(PRI_D if i == 3 else TINT), rad=0.14)
    l1, l2 = t.split("\n")
    txt(s, x + 0.08, 1.72, bw - 0.16, 0.4,
        [{"runs": [(l1, 13.5, WHITE if i == 3 else PRI_D, True)], "align": PP_ALIGN.CENTER}])
    txt(s, x + 0.08, 2.14, bw - 0.16, 0.4,
        [{"runs": [(l2, 12, SOFT if i == 3 else MUT, False)], "align": PP_ALIGN.CENTER}])
    if i < 4:
        txt(s, x + bw - 0.02, 1.85, 0.24, 0.4, [{"runs": [("→", 16, MUT, True)], "align": PP_ALIGN.CENTER}])
pic(s, "assets/fig_m6_timeline.png", M, 3.0, 6.4, 1.5)
txt(s, M, 4.55, 6.4, 0.3, [{"runs": [("敏感词时间轴：红条 = 被加密区间（Part C 敏感句实测）", 12, MUT, False)],
                            "align": PP_ALIGN.CENTER}])
bullets = [("流密码等长", "密文与明文逐字节等长 → 帧结构、时长、采样率全部不变"),
           ("只动帧体", "MP3 帧头与 ID3 标签不碰 → 任何播放器都能正常解析"),
           ("quiet 分发", "公开版把加密段替换为纯静音：无权限者连\u201c这里有内容\u201d都不知道")]
txt(s, 7.25, 2.98, 5.5, 0.35, [{"runs": [("为什么还能正常播放", 14.5, PRI_D, True)]}])
for i, (lead, d) in enumerate(bullets):
    y = 3.4 + i * 0.78
    txt(s, 7.25, y, 1.55, 0.35, [{"runs": [(lead, 13.5, TXT, True)]}])
    txt(s, 8.85, y, 4.0, 0.7, [{"runs": [(d, 12, MUT, False)]}])
rect(s, 7.25, 5.75, 5.53, 1.0, fill=TINT, rad=0.1)
txt(s, 7.45, 5.88, 2.9, 0.75, [{"runs": [("98.57%", 28, ACC, True)], },
                               {"runs": [("FNR：超论文 95.88%", 12, MUT, False)]}])
txt(s, 10.35, 5.88, 2.3, 0.75, [{"runs": [("100%", 28, PRI_D, True)]},
                                {"runs": [("MP3 层 enc FNR", 12, MUT, False)]}])
src(s, "src/content/* · eval_fnr.py · M4 findings")
notes(s, "内容链路三步：先精确到词（CTC 时间戳同源，修掉了论文流程里插值定位的坑），再换算成帧区间加密（每对象独立密钥），最后 MP3 层只加密帧体——等长密文是\u201c照常能播\u201d的物理前提。")

# ---------------------------------------------------------------- 5 主表
s = slide(); chrome(s, 5, "复现结果", "Table 5 · 三数据集：身份被抹掉，内容留下来")
col_chart(s, M, 1.55, 6.0, 3.5, ["LS test-clean", "VCTK", "Volunteers"],
          "我们 EER-Pro", (40.01, 39.27, 35.10), "论文 EER-Pro", (34.50, 35.66, 30.29), 50,
          "保护后 EER %（越高越匿名）")
col_chart(s, 6.85, 1.55, 6.0, 3.5, ["LS test-clean", "VCTK", "Volunteers"],
          "我们 WER-Pro", (5.44, 10.09, 33.56), "论文 WER-Pro", (4.80, 14.81, 10.97), 40,
          "保护后 WER %（越低越可懂）")
stats = [("2.95 / 2.23", "恢复态 EER/WER %（论文 7.07/9.90）", PRI_D),
         ("+0.33pp", "选参工作点命中：80.51% vs 论文 80.18%", ACC),
         ("0.063", "RTC：比论文 0.32 快约 5 倍", PRI_D),
         ("98.57 / 99.78", "FNR %：LS 与自录集口径均超论文", ACC)]
bw2 = (W - 2 * M - 3 * 0.25) / 4
for i, (num, lab, c) in enumerate(stats):
    x = M + i * (bw2 + 0.25)
    rect(s, x, 5.35, bw2, 1.25, fill=WHITE, line=LINE, rad=0.1)
    txt(s, x + 0.15, 5.5, bw2 - 0.3, 0.5, [{"runs": [(num, 21, c, True)]}])
    txt(s, x + 0.15, 6.05, bw2 - 0.3, 0.5, [{"runs": [(lab, 11.5, MUT, False)]}])
src(s, "experiments/results/main_table.md（唯一权威口径）")
notes(s, "两个图一句话：EER 全部从 1-2% 跳到 35-40%（比论文还高），WER 保持在个位数到 10%（LS 5.44%）——匿名与可懂同时成立。Volunteers 行 WER 偏高是自录集口音构成，母语子组增量与论文吻合（后面加分项同款归因思路）。")

# ---------------------------------------------------------------- 6 规模敏感性
s = slide(); chrome(s, 6, "方法论教训", "24 句话，差点让我们写下\u201c论文不可复现\u201d")
txt(s, M, 1.6, 4.6, 1.0, [{"runs": [("3.3%", 40, ACC, True), ("  →  ", 26, MUT, False),
                                    ("40.0%", 40, PRI_D, True)]}])
txt(s, M, 2.6, 4.6, 0.6, [{"runs": [("同一方法、同一代码，只差评估规模", 14, MUT, False)]}])
nodes = [("① 小样本疑云", "8人×3句子集：保护后 EER 仅 3.3%，剧烈波动"),
         ("② 四个证伪实验", "声码器重合成 / TitaNet / 斜率 / OLA：\u201c干净扭曲无效\u201d"),
         ("③ 换成全集协议", "2620 句 · 人均 65 句 · 全对配对"),
         ("④ 论文完全复现", "EER 40.01% · TitaNet 38.66% ≈ ECAPA")]
lx = 5.6
rect(s, lx + 0.3, 2.02, 7.0, 0.02, fill=LINE)
for i, (t1, t2) in enumerate(nodes):
    x = lx + i * 1.85
    rect(s, x + 0.72, 1.94, 0.18, 0.18, fill=(ACC if i == 0 else PRI), rad=0.5)
    rect(s, x, 2.45, 1.72, 2.3, fill=WHITE, line=LINE, rad=0.1)
    txt(s, x + 0.12, 2.6, 1.5, 0.7, [{"runs": [(t1, 13, TXT, True)]}])
    txt(s, x + 0.12, 3.35, 1.5, 1.3, [{"runs": [(t2, 11.5, MUT, False)]}])
rect(s, M, 5.35, W - 2 * M, 1.15, fill=TINT, rad=0.1)
txt(s, M + 0.3, 5.5, W - 2 * M - 0.6, 0.9,
    [{"runs": [("教训：EER 是规模敏感量。", 15, PRI_D, True),
               ("每句随机扭曲 → 同人异句在嵌入空间四散，该效应需要人均几十句 + 全对配对才显现。",
                14, TXT, False)], "after": 4},
     {"runs": [("匿名化评估必须对齐论文的实验协议规模——只看实现会得出完全错误的结论（这条也进了提问预案）。",
                13, MUT, False)]}])
src(s, "docs/M3_reproduction_findings.md")
notes(s, "讲真实弯路：小样本得出假阴性结论，靠四个证伪实验+全集重跑才翻案。这页展示的是科研过程的质量，不只是结果。")

# ---------------------------------------------------------------- 7 选参与攻击
s = slide(); chrome(s, 7, "复现结果", "工作点命中 + 抗攻击：论文最硬的两组数字")
pic(s, "experiments/results/fig_exp1_fig7_single.png", M, 1.6, 6.0, 3.3)
pic(s, "experiments/results/fig_exp4_fig10.png", 6.85, 1.6, 6.0, 3.3)
txt(s, M, 5.0, 6.0, 0.35, [{"runs": [("Fig.7：dist 扫描——ASV 错误率陡升饱和，ASR 平缓", 12.5, MUT, False)],
                            "align": PP_ALIGN.CENTER}])
txt(s, 6.85, 5.0, 6.0, 0.35, [{"runs": [("Fig.10：五方法 reducing 攻击成功率对比", 12.5, MUT, False)],
                               "align": PP_ALIGN.CENTER}])
rect(s, M, 5.55, 6.0, 1.15, fill=WHITE, line=LINE, rad=0.1)
txt(s, M + 0.2, 5.66, 5.6, 1.0,
    [{"runs": [("80.51%", 22, ACC, True), ("  vs 论文 80.18%", 13.5, TXT, False)]},
     {"runs": [("+0.33pp 命中：2×EER 口径自洽复算", 12, MUT, False)], "before": 4}])
rect(s, 6.85, 5.55, 6.0, 1.15, fill=WHITE, line=LINE, rad=0.1)
txt(s, 7.05, 5.66, 5.6, 1.0,
    [{"runs": [("14.7%", 22, PRI_D, True), ("  五方法最低（论文 15.87%）", 13.5, TXT, False)]},
     {"runs": [("排序：SG < McAdams < Overo < single < VoiceMask", 12, MUT, False)], "before": 4}])
src(s, "exp1 / exp2 / exp4 / exp5 · selpoint_*")
notes(s, "Fig.7 复现了\u201c为什么论文选 dist(0.5,0.6)\u201d；80.18 这个工作点数字我们反推出它是 2×EER 口径并命中到 0.33 个百分点。攻击成功率 14.7% 是五方法最低——参数空间维度就是抗攻击的本钱。")

# ---------------------------------------------------------------- 8 权限组
s = slide(); chrome(s, 8, "方法三 · 权限定制", "同一份音频，三类听众三种恢复")
groups = [("admin 管理员", "S + 全部 W", "完整恢复：声纹 + 敏感词原文", PRI_D, TINT),
          ("collab 合作者", "仅 S（扭曲档案）", "声纹还原；敏感词仍是噪声", PRI, TINT),
          ("public 公众", "无资产", "只有 quiet 静音分发版", MUT, WHITE)]
txt(s, M, 1.6, 6.2, 0.35, [{"runs": [("三组典型权限（实测语义）", 15, PRI_D, True)]}])
for i, (g, asset, eff, c, bg) in enumerate(groups):
    y = 2.05 + i * 1.05
    rect(s, M, y, 6.2, 0.9, fill=bg, line=LINE, rad=0.1)
    txt(s, M + 0.2, y + 0.12, 1.9, 0.4, [{"runs": [(g, 14, c, True)]}])
    txt(s, M + 0.2, y + 0.5, 1.75, 0.35, [{"runs": [(asset, 12, MUT, False)]}])
    txt(s, M + 2.6, y + 0.12, 3.5, 0.7, [{"runs": [(eff, 13, TXT, False)]}], anchor=MSO_ANCHOR.MIDDLE)
txt(s, 7.1, 1.6, 5.7, 0.35, [{"runs": [("属性加密怎么做到\u201c缺一个属性就打不开\u201d", 15, PRI_D, True)]}])
mech = [("属性秘密派生", "x_a = HKDF(主密钥, 属性名)——单向，推不出未持有的属性"),
        ("DNF 策略封装", "每个\u201c且项\u201d用属性秘密异或派生的 KEK 封装一份会话密钥"),
        ("密码学级拒绝", "属性不全 → 算不出 KEK → AES-GCM 校验失败，不是 if 判断")]
for i, (lead, d) in enumerate(mech):
    y = 2.05 + i * 0.88
    rect(s, 7.1, y + 0.06, 0.13, 0.13, fill=ACC, rad=0.5)
    txt(s, 7.35, y, 1.9, 0.35, [{"runs": [(lead, 13, TXT, True)]}])
    txt(s, 9.3, y, 3.5, 0.8, [{"runs": [(d, 11.5, MUT, False)]}])
rect(s, M, 5.5, W - 2 * M, 1.05, fill=TINT, rad=0.1)
txt(s, M + 0.25, 5.62, W - 2 * M - 0.5, 0.85,
    [{"runs": [("如实说明：", 13.5, PRI_D, True),
               ("charm-crypto 编译失败，按执行计划预案降级为 KD-ABE 对称属性加密——四算法 API、单调访问语义、", 13, TXT, False)], "after": 3},
     {"runs": [("密码学级拒绝全部保留；与配对 CP-ABE 的三条差异（短密文/门限/撤销）写进报告 §2.5 与代码注释。",
                13, TXT, False)]}])
src(s, "src/auth/cp_abe.py · permission.py · tests/test_auth.py")
notes(s, "权限的语义用三行讲完；右侧讲机制：属性秘密单向派生 + 且项封装 + GCM 校验，拒绝是密码学层面的。CP-ABE 的降级是预案内的，差异主动写明——这是加分的诚实，不是扣分。")

# ---------------------------------------------------------------- 9 前端
s = slide(); chrome(s, 9, "系统演示", "Gradio 双角色：主人发布，听众按权限恢复")
pic(s, "assets/fig_m6_spectrogram.png", M, 1.55, W - 2 * M, 2.5)
txt(s, M, 4.1, W - 2 * M, 0.32,
    [{"runs": [("四联频谱：原始 → 保护后（匿名+加密）→ reducing 攻击 → 持密钥恢复", 12.5, MUT, False)],
      "align": PP_ALIGN.CENTER}])
txt(s, M, 4.65, 6.1, 0.35, [{"runs": [("操作流程（浏览器实测走通）", 14.5, PRI_D, True)]}])
txt(s, M, 5.05, 6.1, 1.5,
    [{"runs": [("主人：", 13, TXT, True), ("录音/上传 → ① 保护+自动检测 → ② 敏感项人工增删 → ③ 发布三态 MP3 + 权限保险库", 12.5, MUT, False)], "after": 5},
     {"runs": [("听众：", 13, TXT, True), ("选角色试听 → 按权限恢复下载 → 发布态 vs 恢复态对比频谱", 12.5, MUT, False)]}])
txt(s, 7.0, 4.65, 5.8, 0.35, [{"runs": [("验证与质量", 14.5, PRI_D, True)]}])
txt(s, 7.0, 5.05, 5.8, 1.6,
    [{"runs": [("· 浏览器端到端全流程验证（主人发布 → 三角色各得其所）", 12.5, TXT, False)], "after": 4},
     {"runs": [("· 过程中定位并修复 2 个真实音频电平 bug（int16 域幅度 / OLA 超界饱和）", 12.5, TXT, False)], "after": 4},
     {"runs": [("· 前端 handler 有直达单测；云端 gradio 4.44 与本地 6.30 双版本兼容", 12.5, TXT, False)]}])
src(s, "app/main.py · docs/M6_frontend_findings.md")
notes(s, "演示页：现场走一遍或放录屏。强调浏览器验证不是走过场——它抓出了两个单测抓不到的电平 bug。")

# ---------------------------------------------------------------- 10 华为云
s = slide(); chrome(s, 10, "华为云部署", "昇腾 910B4：主链路全绿，外加一条运维铁律")
txt(s, M, 1.6, 6.3, 0.35, [{"runs": [("已在云端实测通过", 15, PRI_D, True)]}])
checks = ["66 项单元测试在 npu:0 环境全部通过",
          "pipeline 四阶段端到端（三态 MP3 / 保险库 / 恢复产物齐全）",
          "四个深度模型 NPU 原生推理，未观察到需 CPU 回退的算子",
          "Gradio 前端 0.0.0.0 启动，API 冒烟 200，设备自动选 npu:0"]
for i, c in enumerate(checks):
    y = 2.05 + i * 0.62
    rect(s, M, y + 0.05, 0.3, 0.3, fill=PRI, rad=0.15)
    txt(s, M, y + 0.045, 0.3, 0.3, [{"runs": [("✓", 14, WHITE, True)], "align": PP_ALIGN.CENTER}])
    txt(s, M + 0.45, y, 5.9, 0.5, [{"runs": [(c, 13, TXT, False)]}])
txt(s, M, 4.7, 6.3, 0.35, [{"runs": [("公网入口现状", 15, PRI_D, True)]}])
txt(s, M, 5.1, 6.3, 1.3,
    [{"runs": [("· SSH 本地转发 / Pinggy 临时隧道可用；gradio share=True 被平台代理拦截（frp 403）", 12.5, TXT, False)], "after": 4},
     {"runs": [("· 长期在线服务是否必须，已列入向课程方确认的口径清单（D0）", 12.5, TXT, False)]}])
rect(s, 7.15, 1.6, 5.65, 3.3, fill=WHITE, line=LINE, rad=0.08)
txt(s, 7.4, 1.8, 5.2, 0.4, [{"runs": [("一次真实事故 → 一条运维铁律", 15, ACC, True)]}])
txt(s, 7.4, 2.3, 5.2, 2.5,
    [{"runs": [("现象：", 13, TXT, True), ("实例重启后系统盘重置，11-02 安装的 gradio/speechbrain 等全部消失", 12.5, MUT, False)], "after": 6},
     {"runs": [("处置：", 13, TXT, True), ("cloud_ops/setup_env.sh 一键重建环境；运维修复脚本全部迁往 EVS 持久盘；11-13 重建后 66 项复验全绿", 12.5, MUT, False)], "after": 6},
     {"runs": [("铁律：", 13, ACC, True), ("云端一切可复现——EVS 之外的一律不可信", 13, TXT, True)]}])
rect(s, 7.15, 5.15, 5.65, 1.25, fill=TINT, rad=0.1)
txt(s, 7.4, 5.3, 5.2, 1.0,
    [{"runs": [("版本硬约束链（实测钉死）", 13, PRI_D, True)], "after": 4},
     {"runs": [("gradio 4.44 ↔ hub 0.29 ↔ pydantic 2.9 ↔ urllib3<2 ↔ speechbrain 1.0.3", 12, TXT, False)]}])
src(s, "docs/M7_华为云部署验收报告.md · deploy/README.md")
notes(s, "部署页讲两件事：主链路全绿（四模型 NPU 表是硬证据），以及系统盘重置事故和一键重建机制——展示的是工程成熟度。")

# ---------------------------------------------------------------- 11 加分项①②
s = slide(); chrome(s, 11, "加分项 · 问题发现与验证", "论文假设音频原样送达——真实信道不会")
pic(s, "experiments/results/fig_exp9_curves.png", M, 1.6, 8.6, 2.9)
txt(s, M, 4.55, 8.6, 0.45,
    [{"runs": [("三维扫描（码率 × SNR × 带宽）：恢复 WER / EER / 相似度 / FNR 四条曲线",
                12, MUT, False)], "align": PP_ALIGN.CENTER}])
mini = [("0.90 → 0.66", "声纹相似度：8k/噪声/翻录信道后，持密钥也只能部分恢复身份", PRI_D),
        ("9% → 96.7%", "管理员解密可用性：有损信道打乱密文，连合法方都解不回内容", ACC),
        ("97.5–100%", "攻击者不解密 FNR：保密性全信道成立（密文窗与明文相关≈0）", PRI_D)]
txt(s, 9.45, 1.55, 3.4, 0.35, [{"runs": [("三个关键读数", 14.5, PRI_D, True)]}])
for i, (num, d, c) in enumerate(mini):
    y = 2.0 + i * 1.12
    rect(s, 9.45, y, 3.38, 1.0, fill=WHITE, line=LINE, rad=0.1)
    txt(s, 9.6, y + 0.08, 3.1, 0.4, [{"runs": [(num, 17, c, True)]}])
    txt(s, 9.6, y + 0.47, 3.1, 0.55, [{"runs": [(d, 10.5, MUT, False)]}])
rect(s, M, 5.2, W - 2 * M, 1.35, fill=TINT, rad=0.1)
txt(s, M + 0.25, 5.35, W - 2 * M - 0.5, 1.1,
    [{"runs": [("反直觉发现 F7：信噪比越高，静默完整性失效越危险。", 15, PRI_D, True),
               ("高 SNR 劣化轻 → 管理员解密输出\u201c以假乱真\u201d（整句 WER 28%、94% 字节已错、窗相关 0.45），无从察觉内容被篡改；", 13.5, TXT, False)], "after": 4},
     {"runs": [("低 SNR 全乱码反而失效显式。这不是隐私泄漏——攻击者不解密视角 FNR 97.5–100%、保密性全信道成立；失效的是完整性与可用性。", 13.5, TXT, False)]}])
src(s, "exp8 / exp9 / exp13 · docs/M7加分项_channel_findings.md")
notes(s, "加分项开场：检验论文两条承诺在真实信道下的边界。三个读数按\u201c声纹退化、管理员解不开、保密性成立\u201d讲。关键澄清：管理员解密后认出词是授权恢复不是泄漏；反直觉点是高SNR劣化更隐蔽（完整性问题），下一页MAC解决。落到\u201c保密稳、完整性与可用性脆\u201d。")

# ---------------------------------------------------------------- 12 加分项③④
s = slide(); chrome(s, 12, "加分项 · 机理与改进", "机理把现象讲透，改进把洞堵上")
txt(s, M, 1.55, 6.1, 0.35, [{"runs": [("M1 · 400ms 时移后的恢复 WER（同一批音频）", 14.5, PRI_D, True)]}])
m1 = [("single（本系统默认）", "3.6%", PRI_D, "整句一条曲线：任何帧用同一逆参数都正确 → 天然免疫"),
      ("ola 逐段映射", "36.2%", ACC, "帧位置 ↔ 参数段错配，逆扭曲作用在错误内容上"),
      ("block 逐段矩形块", "56.4%", ACC, "同上 + 块边界伪影")]
for i, (m, v, c, d) in enumerate(m1):
    y = 2.0 + i * 0.98
    rect(s, M, y, 6.1, 0.86, fill=(TINT if i == 0 else WHITE), line=LINE, rad=0.1)
    txt(s, M + 0.18, y + 0.1, 2.3, 0.35, [{"runs": [(m, 12.5, TXT, True)]}])
    txt(s, M + 0.18, y + 0.44, 4.6, 0.4, [{"runs": [(d, 11, MUT, False)]}])
    txt(s, M + 4.9, y + 0.12, 1.1, 0.5, [{"runs": [(v, 20, c, True)], "align": PP_ALIGN.RIGHT}])
txt(s, M, 5.05, 6.1, 0.9,
    [{"runs": [("M2 · 频带证据：", 13.5, PRI_D, True),
               ("8k 信道把 4-8kHz 带物理清零（-60dB、谱相关 0.09）→ 声纹退化量 ≈ 2-8kHz 带破坏量",
                12.5, TXT, False)], "after": 4},
     {"runs": [("I1 · 预对齐为诚实负结果：噪声下锚点误检反而变差——恰好反证 M1。", 12.5, MUT, False)]}])
txt(s, 7.05, 1.55, 5.8, 0.35, [{"runs": [("I3 · 主改进：加密对象完整性标签（MAC）", 14.5, PRI_D, True)]}])
rect(s, 7.05, 2.0, 5.75, 1.5, fill=WHITE, line=LINE, rad=0.1)
txt(s, 7.25, 2.14, 5.4, 1.3,
    [{"runs": [("机制：", 12.5, TXT, True), ("密钥包为每个加密对象存 4 字节明文哈希；解密校验失败 → 该区间回退静音", 12.5, MUT, False)], "after": 5},
     {"runs": [("语义：", 12.5, TXT, True), ("把\u201c静默劣化（以假乱真）\u201d变成\u201c可检测的干净失败\u201d——给管理员真实性判据", 12.5, MUT, False)]}])
for i, (num, lab) in enumerate([("14 → 2", "20dB 劣化片段"), ("3 → 0", "10dB 劣化片段"),
                                 ("零代价", "clean 下合法解密不变")]):
    x = 7.05 + i * 1.95
    rect(s, x, 3.7, 1.83, 1.15, fill=(TINT if i == 2 else WHITE), line=LINE, rad=0.1)
    txt(s, x + 0.1, 3.82, 1.65, 0.5, [{"runs": [(num, 18, (PRI_D if i == 2 else ACC), True)]}])
    txt(s, x + 0.1, 4.32, 1.65, 0.5, [{"runs": [(lab, 11, TXT, False)]}])
rect(s, 7.05, 5.05, 5.75, 1.35, fill=TINT, rad=0.1)
txt(s, 7.25, 5.2, 5.4, 1.1,
    [{"runs": [("I2 · quiet 分发版 = 信道鲁棒的正确形态：", 12.5, PRI_D, True)], "after": 4},
     {"runs": [("二次转码后敏感窗核心 6/6 句 -240dB（纯数字零），窗外内容相关度 0.98——\u201c公开静音版 + 密钥旁路原文\u201d", 12.5, TXT, False)]}])
src(s, "exp10 / exp11 · M7加分项_channel_findings.md")
notes(s, "机理页用 M1 三行数字讲\u201c为什么 single 免疫\u201d；改进页重点 MAC：劣化片段 14→2、clean 零代价，闭环叙事（原方法在信道 C 静默劣化 → MAC 在 C 干净失败）。讲清 MAC 解决完整性不是保密性（保密性已证明成立）。负结果 I1 主动讲。")

# ---------------------------------------------------------------- 13 分工
s = slide(); chrome(s, 13, "分工与贡献", "两人分工互补，互相 review 全流程")
for i, (who, items) in enumerate([
    ("成员 A · 声学线", ["M2/M3：warping 核心与三模式实验、评估基建（EER/WER）",
                        "EER 规模敏感性修正与 TitaNet 全集重验",
                        "基线对比与攻击仿真（Fig.8/10/11）",
                        "加分项机理层（M1/M2）· 报告①③④主笔"]),
    ("成员 B · 工程线", ["M4：检测流水线 / AES-CTR / MP3 公式(5) / FNR 定稿",
                        "M6：Gradio 双角色前端与浏览器端到端验证",
                        "M7：华为云昇腾部署、环境重建与验收文档",
                        "加分项改进层（MAC/quiet）· 报告②与 PPT 主笔"]),
]):
    x = M + i * 6.3
    rect(s, x, 1.6, 6.05, 3.6, fill=WHITE, line=LINE, rad=0.08)
    txt(s, x + 0.25, 1.8, 5.5, 0.45, [{"runs": [(who, 16, PRI_D, True)]}])
    paras = []
    for j, it in enumerate(items):
        paras.append({"runs": [("· " + it, 12.5, TXT, False)], "after": 7})
    txt(s, x + 0.25, 2.35, 5.55, 2.7, paras)
rect(s, M, 5.5, W - 2 * M, 1.05, fill=TINT, rad=0.1)
txt(s, M + 0.25, 5.62, W - 2 * M - 0.5, 0.85,
    [{"runs": [("共同：", 14, PRI_D, True),
               ("66 项单测 · 12 个实验脚本 · 13 份文档 · 自录集 11 人 96 分钟（含预审与逐句切分） · 两轮审计修复 · 两人都能独立跑通全流程并答全流程问题", 13.5, TXT, False)],
      "align": PP_ALIGN.CENTER}], anchor=MSO_ANCHOR.MIDDLE)
src(s, "A104 执行计划 §0 · git 提交记录")
notes(s, "分工页 20 秒带过，重点落\u201c互相 review\u201d：提问不分模块。")

# ---------------------------------------------------------------- 14 总结
s = slide(dark=True)
wave(s, 0.9, 0.85, W - 1.8, 0.7, n=22, seed=11)
txt(s, 0.9, 2.0, W - 1.8, 0.9, [{"runs": [("声明全部复现，偏差全部归因", 40, WHITE, True)]}])
lines = [("复现", "三数据集 Table 5/6/7 全部达标：EER 1.6→40.0 · FNR 98.57% · 恢复 2.23% · 工作点 +0.33pp 命中"),
         ("探索", "加分项四层闭环：发现真实问题（信道静默完整性失效 F7）→ MAC 创新解决（劣化片段 14→2，零代价）+ single 时移免疫；保密性全信道证明成立"),
         ("诚实", "所有偏差给出定量归因（实现差异 / 语料构成 / 口径勘误）；降级、负结果与局限全部成文")]
for i, (tag, d) in enumerate(lines):
    y = 3.25 + i * 0.95
    rect(s, 0.9, y, 1.15, 0.62, fill=(ACC if i == 1 else PRI), rad=0.16)
    txt(s, 0.9, y, 1.15, 0.62, [{"runs": [(tag, 15, WHITE, True)], "align": PP_ALIGN.CENTER}],
        anchor=MSO_ANCHOR.MIDDLE)
    txt(s, 2.3, y + 0.02, 10.1, 0.62, [{"runs": [(d, 13.5, RGBColor(0xE8, 0xEF, 0xEC), False)]}],
        anchor=MSO_ANCHOR.MIDDLE)
rect(s, 0.9, 6.25, W - 1.8, 0.012, fill=RGBColor(0x3A, 0x4E, 0x58))
txt(s, 0.9, 6.5, W - 1.8, 0.5,
    [{"runs": [("github.com/114BiT514/SpeechGuard-Replica · 谢谢，请各位老师提问", 14, SOFT, False)],
      "align": PP_ALIGN.CENTER}])
notes(s, "收尾 20 秒：三个词——复现、探索、诚实。留 GitHub 地址，进问答环节。")

prs.save("docs/答辩PPT.pptx")
print("OK docs/答辩PPT.pptx, slides =", len(prs.slides._sldIdLst))
