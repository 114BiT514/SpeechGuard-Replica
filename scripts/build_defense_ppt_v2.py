"""构建答辩 PPT v2：按"三大任务(原理→实验) + 前端/云 + 加分项(不足→发现→改进)"组织。
运行: E:/Miniconda/envs/speechguard/python.exe scripts/build_defense_ppt_v2.py
输出: docs/答辩PPT_v2.pptx （旧版 docs/答辩PPT.pptx 保留）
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
TOTAL = 15

prs = Presentation(); prs.slide_width, prs.slide_height = IN(W), IN(H)
BLANK = prs.slide_layouts[6]

def slide(dark=False):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = DARK if dark else BG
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
    tf = tb.text_frame; tf.word_wrap, tf.vertical_anchor = wrap, anchor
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
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rad is not None else MSO_SHAPE.RECTANGLE,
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
    iw, ih = png_size(path); k = min(w / iw, h / ih)
    dw, dh = iw * k, ih * k
    s.shapes.add_picture(path, IN(x + (w - dw) / 2), IN(y + (h - dh) / 2), IN(dw), IN(dh))

def wave(s, x, y, w, hmax, n=26, seed=3, base=PRI_L, hi=ACC):
    rnd = random.Random(seed); gap = 0.07; bw = (w - (n - 1) * gap) / n
    for i in range(n):
        hh = hmax * (0.22 + 0.78 * abs(math.sin(i * 0.52 + seed) + rnd.uniform(-0.3, 0.3)))
        rect(s, x + i * (bw + gap), y + (hmax - hh) / 2, bw, hh,
             fill=(hi if i % 7 == 3 else base), rad=0.5)

def chrome(s, idx, kicker, title, sub=None):
    txt(s, M, 0.42, 9, 0.3, [{"runs": [(kicker, 13, PRI, True)]}])
    txt(s, M, 0.72, W - 2 * M, 0.62, [{"runs": [(title, 27, TXT, True)]}])
    if sub: txt(s, M, 1.28, W - 2 * M, 0.34, [{"runs": [(sub, 14, MUT, False)]}])
    txt(s, W - 1.5, H - 0.42, 1.0, 0.3,
        [{"runs": [(f"{idx:02d} / {TOTAL}", 12, MUT, False)], "align": PP_ALIGN.RIGHT}])

def src(s, text): txt(s, M, H - 0.42, 9, 0.3, [{"runs": [("来源: " + text, 12, MUT, False)]}])
def notes(s, text): s.notes_slide.notes_text_frame.text = text

def col_chart(s, x, y, w, h, cats, a_name, a_vals, b_name, b_vals, vmax, vmin, title):
    cd = CategoryChartData(); cd.categories = cats
    cd.add_series(a_name, a_vals)
    if b_name: cd.add_series(b_name, b_vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, IN(x), IN(y), IN(w), IN(h), cd)
    ch = gf.chart
    ch.font.size, ch.font.name = Pt(12), FONT
    ch.has_legend = bool(b_name); ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    pl = ch.plots[0]; pl.gap_width = 80; pl.has_data_labels = True
    dl = pl.data_labels; dl.font.size = Pt(12); dl.number_format = "0.0"
    dl.number_format_is_linked = False
    cols = [PRI, ACC] if b_name else [PRI]
    for ser, col in zip(ch.series, cols):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = col
    va = ch.value_axis; va.maximum_scale, va.minimum_scale = vmax, vmin
    va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = LINE
    va.tick_labels.font.size = Pt(12); ch.category_axis.tick_labels.font.size = Pt(12)
    ch.has_title = True; ch.chart_title.text_frame.text = title
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)

def badge(s, x, y, d, label, fill=PRI, fg=WHITE, size=15):
    ov = s.shapes.add_shape(MSO_SHAPE.OVAL, IN(x), IN(y), IN(d), IN(d))
    ov.fill.solid(); ov.fill.fore_color.rgb = fill; ov.line.fill.background(); ov.shadow.inherit = False
    tf = ov.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label; _style(r, size, fg, True)

# ================================================================ 1 封面
s = slide(dark=True)
wave(s, 0.9, 1.1, W - 1.8, 0.9)
txt(s, 0.9, 2.45, W - 1.8, 1.0, [{"runs": [("SpeechGuard 复现与探索", 46, WHITE, True)]}])
txt(s, 0.9, 3.45, W - 1.8, 0.5,
    [{"runs": [("可恢复、可定制的语音隐私保护 · USENIX Security 2025 复现", 18, PRI_L, False)]}])
pills = [("任务一", "听不出是谁", "多参数频率扭曲 · EER 1.6→40.0"),
         ("任务二", "敏感词掩盖", "帧级 AES-CTR · FNR 98.6"),
         ("任务三", "密钥恢复", "互换即逆+属性分发 · 恢复 2.23")]
for i, (t1, t2, t3) in enumerate(pills):
    x = 0.9 + i * 3.95
    rect(s, x, 4.35, 3.7, 1.35, fill=RGBColor(0x24, 0x37, 0x41), rad=0.12)
    txt(s, x + 0.2, 4.5, 3.3, 0.35, [{"runs": [(t1 + " · " + t2, 15, WHITE, True)]}])
    txt(s, x + 0.2, 4.95, 3.3, 0.6, [{"runs": [(t3, 12, SOFT, False)]}])
txt(s, 0.9, 6.2, W - 1.8, 0.4,
    [{"runs": [("最后重点：加分项——论文的不足 · 我们的发现与改进 · 改进的结果", 14, ACC, True)]}])
txt(s, 0.9, 6.7, W - 1.8, 0.4,
    [{"runs": [("语音识别与合成课程大作业 · 2026 年 12 月验收 · 成员 A / 成员 B", 13, SOFT, False)]}])
notes(s, "开场：三个任务三页原理三页实验，然后前端与云，最后加分项三页——这是今天的路线。")

# ================================================================ 2 总览
s = slide(); chrome(s, 2, "总览", "免训练的三件套 + 四把尺子")
steps = [("1", "抹声纹", "多参数分段线性频率扭曲：每句一条随机曲线，身份特征整体搬移"),
         ("2", "藏内容", "敏感词检测定位 → 帧级 AES-CTR 加密，其余部分照常播放"),
         ("3", "可恢复可分级", "扭曲参数互换即逆 + 每对象密钥；属性加密按听众分发恢复程度")]
for i, (n_, t1, t2) in enumerate(steps):
    y = 1.62 + i * 1.02
    rect(s, M, y, 7.4, 0.9, fill=WHITE, line=LINE, rad=0.1)
    badge(s, M + 0.18, y + 0.25, 0.4, n_)
    txt(s, M + 0.75, y + 0.1, 1.85, 0.4, [{"runs": [(t1, 14.5, PRI_D, True)]}])
    txt(s, M + 0.75, y + 0.48, 6.5, 0.4, [{"runs": [(t2, 11.5, MUT, False)]}])
txt(s, 8.35, 1.55, 4.4, 0.35, [{"runs": [("评估四把尺子（方向别记反）", 14.5, PRI_D, True)]}])
meters = [("EER 高好", "声纹系统猜错率——匿名化后逼近 50%"),
          ("WER 低好", "机器转写词错率——内容可懂度"),
          ("FNR 高好", "加密敏感词仍认不出的比例——私密性"),
          ("RTC 小好", "处理耗时/音频时长——实时性")]
for i, (lead, d) in enumerate(meters):
    y = 2.0 + i * 0.78
    rect(s, 8.35, y + 0.05, 0.13, 0.13, fill=ACC, rad=0.5)
    txt(s, 8.6, y, 1.6, 0.35, [{"runs": [(lead, 13, TXT, True)]}])
    txt(s, 10.25, y, 2.6, 0.7, [{"runs": [(d, 11, MUT, False)]}])
rect(s, M, 4.95, W - 2 * M, 1.6, fill=TINT, rad=0.1)
txt(s, M + 0.25, 5.12, W - 2 * M - 0.5, 1.3,
    [{"runs": [("复现规模：", 14, PRI_D, True),
               ("LibriSpeech test-clean 2620 句 · VCTK 全集 108 人 8100 句 · 自录集 11 人 660 句（4 母语+6 清晰+1 口语，双模型预审筛出）",
                13.5, TXT, False)], "after": 6},
     {"runs": [("工程规模：", 14, PRI_D, True),
               ("66 项单元测试 · 12 个实验脚本 · 华为云昇腾 910B4 全链路 · Gradio 双角色前端 · 两轮审计修复",
                13.5, TXT, False)]}])
src(s, "docs/report.md · experiments/results/main_table.md")
notes(s, "一页给全景：三任务三件套 + 四把尺子 + 数据与工程规模。强调全程免训练。")

# ================================================================ 3 任务一·原理
s = slide(); chrome(s, 3, "任务一 · 原理", "听不出是谁：每句一条随机频率扭曲曲线")
pic(s, "assets/fig_m6_warp.png", M, 1.55, 6.15, 2.6)
txt(s, M, 4.2, 6.15, 0.35, [{"runs": [("折线过 (0,0)→(αᵢ,βᵢ)→(π,π)：严格单调 = 双射", 12, MUT, False)],
                            "align": PP_ALIGN.CENTER}])
rect(s, M, 4.7, 6.15, 0.8, fill=TINT, rad=0.12)
txt(s, M, 4.7, 6.15, 0.8, [{"runs": [("dist = ∫₀^π |m(ω)−ω| dω ∈ (0.5, 0.6)", 18, PRI_D, True)],
                           "align": PP_ALIGN.CENTER}], anchor=MSO_ANCHOR.MIDDLE)
txt(s, M, 5.7, 6.15, 0.7, [{"runs": [("dist 是曲线到恒等的面积=扭曲强度；工作点由论文 Fig.7 选参实验确定，我们复算命中（下页）",
                                      11.5, MUT, False)]}])
pts = [("为什么机器认不出", "同一人 60 句被 60 条不同随机曲线扭曲 → 共振峰位置逐句漂移 → 声纹向量在 192 维空间四散 → 鉴定系统接近瞎猜（EER→40%）"),
       ("为什么人还能听懂", "句内曲线平滑单调：频谱整体\u201c移调\u201d但相对结构完整，内容形状没被撕裂（WER 只 +3pp）"),
       ("为什么能恢复", "双射折线的逆 = x/y 轴互换 = 同族曲线 α/β 对调：m⁻¹(ω,α,β)=m(ω,β,α)，零额外存储")]
txt(s, 7.1, 1.5, 5.7, 0.4, [{"runs": [("三个\u201c为什么\u201d", 15, PRI_D, True)]}])
for i, (lead, d) in enumerate(pts):
    y = 2.0 + i * 1.5
    rect(s, 7.1, y, 0.14, 0.14, fill=ACC, rad=0.5)
    txt(s, 7.38, y - 0.04, 5.3, 0.35, [{"runs": [(lead, 14.5, TXT, True)]}])
    txt(s, 7.38, y + 0.33, 5.3, 1.1, [{"runs": [(d, 12, MUT, False)]}])
src(s, "src/acoustic/warping.py · 论文 §4.2 公式(3)(4)")
notes(s, "任务一原理就讲三个为什么：认不出（逐句随机曲线打散同人一致性）、听得懂（句内平滑）、能恢复（双射+互换即逆）。dist 工作点 (0.5,0.6) 留给下一页的实验证据。")

# ================================================================ 4 任务一·实验A 选参
s = slide(); chrome(s, 4, "任务一 · 实验 ①", "选参复现：Fig.7 曲线 + 工作点 +0.33pp 命中")
pic(s, "experiments/results/fig_exp1_fig7_single.png", M, 1.55, 6.3, 3.5)
txt(s, M, 5.15, 6.3, 0.35, [{"runs": [("dev-clean 1000 句 · n=1 · dist 十档扫描：ASV 陡升饱和，ASR 平缓",
                                      12, MUT, False)], "align": PP_ALIGN.CENTER}])
txt(s, 7.25, 1.55, 5.55, 0.4, [{"runs": [("论文最硬的两个工作点数字", 15, PRI_D, True)]}])
rect(s, 7.25, 2.05, 5.55, 1.5, fill=WHITE, line=LINE, rad=0.1)
txt(s, 7.45, 2.2, 5.15, 1.3,
    [{"runs": [("80.51%", 26, ACC, True), ("  vs 论文 80.18%", 14, TXT, False)]},
     {"runs": [("反推口径：论文\u201cASV 错误率\u201d=2×EER（40.09×2=80.18 自洽）；我们 ECAPA 全对配对复算命中 +0.33pp",
                11.5, MUT, False)], "before": 5}])
rect(s, 7.25, 3.7, 5.55, 1.45, fill=WHITE, line=LINE, rad=0.1)
txt(s, 7.45, 3.82, 5.15, 1.28,
    [{"runs": [("40.89 / 4.88", 22, PRI_D, True), ("  %（EER/WER @ 0.5-0.6 档）", 12.5, TXT, False)]},
     {"runs": [("论文 40.09 / 3.58——工作点几乎重合；Fig.9 五 n 矩阵、Table 2 同步复现", 11.5, MUT, False)], "before": 4}])
rect(s, 7.25, 5.35, 5.55, 1.2, fill=TINT, rad=0.1)
txt(s, 7.45, 5.48, 5.15, 1.0,
    [{"runs": [("方法论教训：", 13, PRI_D, True), ("24 句子集曾误判\u201c不可复现\u201d——EER 是规模敏感量，必须对齐论文协议（2620 句全对配对）",
                12, TXT, False)]}])
src(s, "exp1 / exp5 / selpoint_* · M3 findings")
notes(s, "选参实验复现了\u201c为什么论文选 dist(0.5,0.6)\u201d；80.18 这个数我们反推出它是 2×EER 口径并命中到 0.33 个百分点。规模教训一句话带过，细节在提问预案。")

# ================================================================ 5 任务一·实验B 主表+攻击
s = slide(); chrome(s, 5, "任务一 · 实验 ②", "三数据集 EER：1.6% → 40%，攻击也解不回")
col_chart(s, M, 1.55, 6.55, 3.7, ["LS test-clean", "VCTK", "Volunteers"],
          "我们 EER-Pro", (40.01, 39.27, 35.10), "论文 EER-Pro", (34.50, 35.66, 30.29), 50, 0,
          "保护后 EER %（越高越匿名；Ori 态我们 1.61/1.22/0.39）")
txt(s, 7.4, 1.55, 5.4, 0.35, [{"runs": [("抗攻击（reducing，万次仿真）", 14.5, PRI_D, True)]}])
rect(s, 7.4, 1.95, 5.4, 1.5, fill=WHITE, line=LINE, rad=0.1)
txt(s, 7.6, 2.05, 5.0, 1.35,
    [{"runs": [("14.7%", 24, PRI_D, True), ("  SG 攻击成功率（论文 15.87%）", 12.5, TXT, False)]},
     {"runs": [("五方法最低：McAdams 40.2 < Overo 49.7 < single 57.3 < VoiceMask 62.2", 11.5, MUT, False)], "before": 4}])
txt(s, 7.4, 3.62, 5.4, 0.35, [{"runs": [("EER-Att：攻击后仍不回身份", 14.5, PRI_D, True)]}])
txt(s, 7.4, 4.02, 5.4, 0.9,
    [{"runs": [("LS 40.01 → 40.29（攻击无效）；成功率随 n 增大单调下降（Fig.8 复现）——参数空间维度就是抗攻击本钱",
               12.5, TXT, False)]}])
rect(s, M, 5.55, W - 2 * M, 1.15, fill=TINT, rad=0.1)
txt(s, M + 0.25, 5.68, W - 2 * M - 0.5, 0.95,
    [{"runs": [("诚实注脚：", 13.5, PRI_D, True),
               ("我们给参数加了斜率约束 [0.5,2]（防刺耳），代价是攻击率 14.7%→46.2%；换来恢复 WER 2.23%（论文 9.90%）。",
                13, TXT, False)], "after": 4},
     {"runs": [("两个方向的数字我们都给了全——这是一条可测量的\u201c可逆性 ↔ 抗攻击性\u201d权衡曲线（论文未量化）", 12.5, MUT, False)]}])
src(s, "main_table.md · exp2 / exp4")
notes(s, "左图一句话：三个数据集 EER 全部冲到 35-40%，比论文还高，且攻击者瞎猜一万次也拉不回来。底部权衡是主动交代：我们为了恢复质量加了约束、代价是攻击率——两边数字都有。")

# ================================================================ 6 任务二·原理
s = slide(); chrome(s, 6, "任务二 · 原理", "敏感词掩盖：定位到词，加密到帧，照常能播")
flow = ["CTC 词时间戳\n文本时间同源", "三路检测\n词表+正则+NER", "帧区间换算\n±8 帧余量",
        "AES-CTR\n每对象独立密钥", "发布三态\nMP3帧体+quiet"]
bw = (W - 2 * M - 4 * 0.18) / 5
for i, t in enumerate(flow):
    x = M + i * (bw + 0.18)
    rect(s, x, 1.55, bw, 0.95, fill=(PRI_D if i == 3 else TINT), rad=0.14)
    l1, l2 = t.split("\n")
    txt(s, x + 0.08, 1.66, bw - 0.16, 0.4,
        [{"runs": [(l1, 13, WHITE if i == 3 else PRI_D, True)], "align": PP_ALIGN.CENTER}])
    txt(s, x + 0.08, 2.06, bw - 0.16, 0.4,
        [{"runs": [(l2, 11.5, SOFT if i == 3 else MUT, False)], "align": PP_ALIGN.CENTER}])
    if i < 4:
        txt(s, x + bw - 0.03, 1.8, 0.26, 0.4, [{"runs": [("→", 15, MUT, True)], "align": PP_ALIGN.CENTER}])
pic(s, "assets/fig_m6_timeline.png", M, 2.85, 6.55, 1.45)
txt(s, M, 4.35, 6.55, 0.35, [{"runs": [("敏感词时间轴：红条 = 被加密区间（Part C 敏感句实测）", 12, MUT, False)],
                             "align": PP_ALIGN.CENTER}])
txt(s, 7.35, 2.85, 5.45, 0.35, [{"runs": [("为什么还能正常播放 / 为什么定位可靠", 14.5, PRI_D, True)]}])
bullets = [("流密码等长", "CTR 密文与明文逐字节等长 → 帧结构时长不变"),
           ("只动帧体", "MP3 帧头与 ID3 不碰（公式5）→ 播放器正常解析"),
           ("同源定位", "时间戳与转写同源 + 8 帧余量：盖得住真实发音"),
           ("人工兜底", "标注层增删（软删除留痕）——论文的 4-10% 错误闸门")]
for i, (lead, d) in enumerate(bullets):
    y = 3.25 + i * 0.62
    rect(s, 7.35, y + 0.04, 0.12, 0.12, fill=ACC, rad=0.5)
    txt(s, 7.58, y, 1.7, 0.35, [{"runs": [(lead, 12.5, TXT, True)]}])
    txt(s, 9.35, y, 3.5, 0.55, [{"runs": [(d, 11, MUT, False)]}])
rect(s, M, 4.95, 6.55, 1.6, fill=WHITE, line=LINE, rad=0.1)
txt(s, M + 0.2, 5.1, 6.15, 1.35,
    [{"runs": [("nonce = 对象序号 ‖ 计数器", 14, PRI_D, True)], "after": 4},
     {"runs": [("每个加密对象独立密钥 wⱼ；序号进 nonce → 密钥流跨对象零重复；解密只需 (spans, keys)，无 IV 传输问题。",
               12, TXT, False)]}])
src(s, "src/content/* · 论文 §4.3 公式(5)")
notes(s, "任务二原理走五步流程，重点两个\u201c为什么\u201d：为什么能播（等长流密码+只动帧体）、为什么盖得准（同源时间戳+余量+人工兜底）。")

# ================================================================ 7 任务二·实验
s = slide(); chrome(s, 7, "任务二 · 实验", "FNR 98.57%：超论文，两个数据集口径都验证")
col_chart(s, M, 1.55, 6.4, 3.6, ["margin=4", "margin=8", "margin=12", "margin=16"],
          "FNR %", (96.43, 98.57, 97.86, 98.57), "论文参考 95.88", (95.88, 95.88, 95.88, 95.88),
          100, 90, "余量扫描（LS 60 句/142 敏感词，Conformer 评估）")
txt(s, M, 5.25, 6.4, 0.75, [{"runs": [("定稿 margin=8（288ms）：4 帧盖不全，12/16 帧无收益且整句 WER 36→45%——8 是拐点",
                                       12, MUT, False)]}])
txt(s, 7.35, 1.55, 5.45, 0.35, [{"runs": [("四个口径的 FNR", 15, PRI_D, True)]}])
rows = [("WAV 层（LS）", "98.57%", "论文 95.88%；幸存 2 词均为 NER 误标普通名词，真敏感实体零泄漏"),
        ("MP3 层 enc", "100%", "公式(5) 单变量隔离：62 词无一复原"),
        ("MP3 层 quiet", "98.39%", "静音分发版，仅 1 词上下文脑补"),
        ("自录集 Volunteers", "99.78%", "C/D 段 330 句 447 词；母语/清晰/口语三组均 ≥99.6%")]
for i, (lab, num, d) in enumerate(rows):
    y = 2.0 + i * 1.02
    rect(s, 7.35, y, 5.45, 0.9, fill=(TINT if i == 3 else WHITE), line=LINE, rad=0.1)
    txt(s, 7.55, y + 0.1, 1.85, 0.35, [{"runs": [(lab, 12, TXT, True)]}])
    txt(s, 9.45, y + 0.06, 1.35, 0.5, [{"runs": [(num, 19, ACC if i != 3 else PRI_D, True)]}])
    txt(s, 7.55, y + 0.5, 5.1, 0.4, [{"runs": [(d, 10.5, MUT, False)]}])
rect(s, M, 6.1, W - 2 * M, 0.72, fill=PRI_D, rad=0.1)
txt(s, M, 6.1, W - 2 * M, 0.72,
    [{"runs": [("Dec 态逐字节还原断言每次发布必过（= 论文 Table 7 的 Dec=Ori）· 加密覆盖均值 33.5%", 13.5, WHITE, True)],
      "align": PP_ALIGN.CENTER}], anchor=MSO_ANCHOR.MIDDLE)
src(s, "eval_fnr / eval_fnr_mp3 / exp12 · M4 findings")
notes(s, "左图讲余量扫描的拐点逻辑；右表讲四个口径全部达标或超论文；底部一句话钉住\u201c解密无损\u201d。")

# ================================================================ 8 任务三·原理
s = slide(); chrome(s, 8, "任务三 · 原理", "密钥恢复与权限分级：两类资产，三种听众")
txt(s, M, 1.5, 6.3, 0.35, [{"runs": [("两条恢复通道（可独立授权）", 14.5, PRI_D, True)]}])
rect(s, M, 1.9, 6.3, 1.25, fill=WHITE, line=LINE, rad=0.1)
txt(s, M + 0.2, 2.02, 5.9, 1.05,
    [{"runs": [("声纹恢复 · 资产 S（扭曲档案）", 13.5, TXT, True)], "after": 3},
     {"runs": [("同一套扭曲代码，α/β 互换再跑一遍：m⁻¹(ω,α,β)=m(ω,β,α)，不存原始音频、不做优化", 11.5, MUT, False)]}])
rect(s, M, 3.3, 6.3, 1.25, fill=WHITE, line=LINE, rad=0.1)
txt(s, M + 0.2, 3.42, 5.9, 1.05,
    [{"runs": [("内容恢复 · 资产 W（每对象密钥）", 13.5, TXT, True)], "after": 3},
     {"runs": [("CTR 对称异或：同 spans 同密钥再 XOR 一次 → 逐字节还原（断言保证）", 11.5, MUT, False)]}])
txt(s, M, 4.85, 6.3, 0.35, [{"runs": [("三组典型权限", 14.5, PRI_D, True)]}])
for i, (g, asset, eff) in enumerate([("admin", "S + 全部 W", "完整恢复"),
                                      ("collab", "仅 S", "声纹还原，敏感词仍是噪声"),
                                      ("public", "无", "只有 quiet 静音版")]):
    y = 5.25 + i * 0.55
    txt(s, M, y, 1.2, 0.35, [{"runs": [(g, 12.5, PRI_D, True)]}])
    txt(s, M + 1.3, y, 1.9, 0.35, [{"runs": [(asset, 12, MUT, False)]}])
    txt(s, M + 3.3, y, 3.0, 0.35, [{"runs": [(eff, 12, TXT, False)]}])
txt(s, 7.15, 1.5, 5.65, 0.35, [{"runs": [("密钥怎么\u201c按人发、缺属性打不开\u201d", 14.5, PRI_D, True)]}])
mech = [("属性秘密单向派生", "x_a = HKDF(主密钥, 属性名)——未持有的属性秘密推不出"),
        ("DNF 策略封装", "每个\u201c且项\u201d用属性秘密异或派生 KEK，封装一份会话密钥"),
        ("密码学级拒绝", "属性不全 → 算不出 KEK → GCM 校验失败，不是 if 判断"),
        ("如实降级说明", "charm-crypto 编译失败 → KD-ABE 等价实现：四算法 API 与单调语义保留，三条差异成文")]
for i, (lead, d) in enumerate(mech):
    y = 1.95 + i * 0.98
    rect(s, 7.15, y + 0.04, 0.13, 0.13, fill=(ACC if i == 3 else PRI), rad=0.5)
    txt(s, 7.4, y, 2.15, 0.6, [{"runs": [(lead, 12.5, TXT, True)]}])
    txt(s, 9.6, y, 3.25, 0.85, [{"runs": [(d, 11, MUT, False)]}])
src(s, "src/auth/* · pipeline.py · 论文 §4.4")
notes(s, "任务三原理：两条恢复通道各自独立（所以能分级授权），属性加密三行机制 + 降级说明主动讲。")

# ================================================================ 9 任务三·实验
s = slide(); chrome(s, 9, "任务三 · 实验", "恢复质量优于论文，权限语义实测成立")
col_chart(s, M, 1.55, 6.3, 3.55, ["恢复后 EER %", "恢复后 WER %"],
          "我们（LS 全集）", (2.95, 2.23), "论文", (7.07, 9.90), 12, 0,
          "持密钥恢复态：越低越好，我们全面优于论文")
txt(s, M, 5.25, 6.3, 0.85, [{"runs": [("三数据集恢复 EER/WER：LS 2.95/2.23 · VCTK 2.58/4.74 · Volunteers 2.16/21.06",
                                      12, MUT, False)]}])
txt(s, 7.2, 1.55, 5.6, 0.35, [{"runs": [("权限语义端到端实测", 14.5, PRI_D, True)]}])
for i, (g, res) in enumerate([
    ("admin", "内容解密 + 声纹逆扭曲，恢复音频可播可转写"),
    ("collab", "声纹还原成功；敏感词区间仍为噪声（无 W 解不开）"),
    ("public", "恢复请求被密码学校验拒绝；仅得静音分发版")]):
    y = 2.0 + i * 0.72
    rect(s, 7.2, y, 5.6, 0.62, fill=WHITE, line=LINE, rad=0.1)
    txt(s, 7.38, y + 0.08, 1.15, 0.4, [{"runs": [(g, 12, PRI_D, True)]}])
    txt(s, 8.6, y + 0.08, 4.1, 0.5, [{"runs": [(res, 11, TXT, False)]}])
rect(s, 7.2, 4.35, 5.6, 1.5, fill=TINT, rad=0.1)
txt(s, 7.4, 4.5, 5.2, 1.25,
    [{"runs": [("同等质量下匿名最高（Fig.11 复现）：", 12.5, PRI_D, True)], "after": 4},
     {"runs": [("SG 以 WER 2.4% 达 EER 39.6%；基线方法要付出 WER 50-62% 才换到同等匿名度", 12, TXT, False)]}])
src(s, "exp3 / exp4 / exp12 · tests/test_auth.py")
notes(s, "左图是恢复质量（比论文好 4 倍，归因：single 平稳映射+完美重构框架）；右侧权限三组语义 + Fig.11 权衡结论。")

# ================================================================ 10 前端
s = slide(); chrome(s, 10, "系统演示", "Gradio 双角色：主人发布，听众按权限恢复")
pic(s, "assets/fig_m6_spectrogram.png", M, 1.5, W - 2 * M, 2.45)
txt(s, M, 4.0, W - 2 * M, 0.32,
    [{"runs": [("四联频谱：原始 → 保护后（匿名+加密）→ reducing 攻击 → 持密钥恢复", 12.5, MUT, False)],
      "align": PP_ALIGN.CENTER}])
txt(s, M, 4.55, 6.1, 0.35, [{"runs": [("操作流程（浏览器端到端实测走通）", 14, PRI_D, True)]}])
txt(s, M, 4.95, 6.1, 1.5,
    [{"runs": [("主人：", 12.5, TXT, True), ("录音/上传 → ① 保护+自动检测 → ② 敏感项增删 → ③ 发布三态 MP3 + 保险库", 12, MUT, False)], "after": 5},
     {"runs": [("听众：", 12.5, TXT, True), ("选角色试听 → 按权限恢复下载 → 发布态 vs 恢复态对比频谱", 12, MUT, False)]}])
txt(s, 7.0, 4.55, 5.8, 0.35, [{"runs": [("验证与质量", 14, PRI_D, True)]}])
txt(s, 7.0, 4.95, 5.8, 1.5,
    [{"runs": [("· 浏览器全流程：主人发布 → 三角色各得其所 → 管理员完整恢复", 12, TXT, False)], "after": 4},
     {"runs": [("· 实测抓出并修复 2 个音频电平 bug（int16 幅度域 / OLA 超界饱和）", 12, TXT, False)], "after": 4},
     {"runs": [("· 云端 gradio 4.44 与本地 6.30 双版本兼容，handler 有直达单测", 12, TXT, False)]}])
src(s, "app/main.py · M6 findings")
notes(s, "演示环节：现场走一遍或放录屏。强调浏览器验证抓出过两个单测抓不到的 bug。")

# ================================================================ 11 华为云
s = slide(); chrome(s, 11, "华为云部署", "昇腾 910B4：主链路全绿 + 一条运维铁律")
txt(s, M, 1.55, 6.3, 0.35, [{"runs": [("云端实测通过", 14.5, PRI_D, True)]}])
checks = ["66 项单元测试 npu:0 全绿", "pipeline 四阶段端到端（三态 MP3/保险库/恢复齐全）",
          "四深度模型 NPU 原生推理，无算子回退", "Gradio 前端 API 冒烟 200，设备自动选 npu:0"]
for i, c in enumerate(checks):
    y = 1.95 + i * 0.58
    rect(s, M, y + 0.04, 0.28, 0.28, fill=PRI, rad=0.15)
    txt(s, M, y + 0.035, 0.28, 0.28, [{"runs": [("✓", 13, WHITE, True)], "align": PP_ALIGN.CENTER}])
    txt(s, M + 0.42, y, 5.9, 0.45, [{"runs": [(c, 12.5, TXT, False)]}])
txt(s, M, 4.4, 6.3, 0.35, [{"runs": [("公网入口现状", 14.5, PRI_D, True)]}])
txt(s, M, 4.8, 6.3, 1.6,
    [{"runs": [("· SSH 转发 / Pinggy 临时隧道可用；share=True 被平台代理拦截（frp 403）", 12, TXT, False)], "after": 4},
     {"runs": [("· 长期在线服务是否必须，已列入向课程方确认的口径清单", 12, TXT, False)], "after": 4},
     {"runs": [("· 验收 SOP：演示前一天必跑 setup_env.sh + 冒烟（不假设环境还在）", 12, TXT, False)]}])
rect(s, 7.15, 1.55, 5.65, 3.15, fill=WHITE, line=LINE, rad=0.08)
txt(s, 7.35, 1.72, 5.25, 0.4, [{"runs": [("一次真实事故 → 一条运维铁律", 14.5, ACC, True)]}])
txt(s, 7.35, 2.2, 5.25, 2.4,
    [{"runs": [("现象：", 12.5, TXT, True), ("实例重启后系统盘重置，11-02 安装的包全部丢失", 12, MUT, False)], "after": 6},
     {"runs": [("处置：", 12.5, TXT, True), ("cloud_ops/setup_env.sh 一键重建；运维脚本全部迁 EVS；11-13 重建复验 66 全绿", 12, MUT, False)], "after": 6},
     {"runs": [("铁律：", 12.5, ACC, True), ("云端一切可复现——EVS 之外一律不可信", 12.5, TXT, True)]}])
rect(s, 7.15, 4.95, 5.65, 1.35, fill=TINT, rad=0.1)
txt(s, 7.35, 5.1, 5.25, 1.1,
    [{"runs": [("版本硬约束链（实测钉死）", 12.5, PRI_D, True)], "after": 4},
     {"runs": [("gradio 4.44 ↔ hub 0.29 ↔ pydantic 2.9 ↔ urllib3<2 ↔ speechbrain 1.0.3", 11.5, TXT, False)]}])
src(s, "M7 验收报告 §3.6/§3.7 · deploy/README")
notes(s, "部署讲两块：主链路全绿（四模型 NPU 是硬证据），系统盘重置事故与一键重建——展示工程成熟度。")

# ================================================================ 12 加分项·论文的不足
s = slide(); chrome(s, 12, "加分项 ① · 论文的不足", "两条承诺都隐含一个假设：音频原样送达")
rect(s, M, 1.6, 6.0, 2.5, fill=WHITE, line=LINE, rad=0.1)
txt(s, M + 0.2, 1.75, 5.6, 2.2,
    [{"runs": [("隐含假设 A：逆扭曲可抵消一切", 13.5, PRI_D, True)], "after": 3},
     {"runs": [("恢复只撤销 warping——但信道损伤（带宽/噪声/转码）是叠加在扭曲之后的不可逆破坏", 12, MUT, False)], "after": 8},
     {"runs": [("隐含假设 B：密文送达时字节不变", 13.5, PRI_D, True)], "after": 3},
     {"runs": [("CTR 解密要求密文逐字节原样——任何有损转码都会破坏它；且 CTR 无完整性校验", 12, MUT, False)]}])
rect(s, 6.95, 1.6, 5.85, 2.5, fill=TINT, rad=0.1)
txt(s, 7.15, 1.75, 5.45, 2.2,
    [{"runs": [("我们造了 7 种真实信道去压这两条假设", 13.5, PRI_D, True)], "after": 5},
     {"runs": [("MP3 128k / 64k（微信语音代理）· 8k 重采样（电话带宽）· 加性噪声 0-20dB · 翻录仿真（合成房间回声+喇叭带宽）· VAD 掐头 400ms",
               12, TXT, False)], "after": 5},
     {"runs": [("两条链路各测一遍：声学恢复链（protect→信道→recover）· 内容加密链（encrypt→信道→decrypt）", 12, TXT, False)]}])
rect(s, M, 4.35, W - 2 * M, 2.25, fill=WHITE, line=LINE, rad=0.08)
txt(s, M + 0.25, 4.5, W - 2 * M - 0.5, 2.0,
    [{"runs": [("压出来的三个后果（下一页给数据）：", 14, ACC, True)], "after": 6},
     {"runs": [("① 声纹恢复退化——\u201c可恢复\u201d在真实信道下要改写为：内容可恢复、声纹部分可恢复", 13, TXT, False)], "after": 5},
     {"runs": [("② 管理员解密崩坏——隐私反而更稳（密文平移不变明文），失效的是\u201c合法方拿回原文\u201d", 13, TXT, False)], "after": 5},
     {"runs": [("③ 静默完整性失效——CTR 只保密不保完整，劣化后的解密输出\u201c以假乱真\u201d，管理员无从分辨真伪", 13, TXT, False)]}])
src(s, "exp8 / exp13 · docs/M7加分项_channel_findings.md")
notes(s, "加分项开场：先立靶——论文两条承诺的隐含假设（字节保真+结果可信），然后说我们怎么压它们。三个后果预告下一页数据。强调③是完整性问题不是隐私泄漏——保密性下一页用攻击者视角证明成立。")

# ================================================================ 13 加分项·发现与机理
s = slide(); chrome(s, 13, "加分项 ② · 发现与机理", "数据把假设钉碎，机理把现象讲透")
pic(s, "experiments/results/fig_exp9_curves.png", M, 1.5, 8.3, 2.6)
txt(s, M, 4.15, 8.3, 0.4, [{"runs": [("三维扫描（码率 × SNR × 带宽）：恢复 WER / EER / 相似度 / FNR 曲线族——问题普遍存在，非偶发",
                                     11.5, MUT, False)], "align": PP_ALIGN.CENTER}])
mini = [("0.90 → 0.66", "声纹相似度：8k/噪声/翻录信道后持密钥也只能部分恢复身份"),
        ("9% → 96.7%", "管理员解密可用性：有损信道打乱密文字节，合法方也解不回"),
        ("97.5–100%", "攻击者不解密 FNR：保密性全信道成立（密文窗相关≈0）")]
txt(s, 9.15, 1.45, 3.7, 0.35, [{"runs": [("三个关键读数", 13.5, PRI_D, True)]}])
for i, (num, d) in enumerate(mini):
    y = 1.85 + i * 1.05
    rect(s, 9.15, y, 3.65, 0.95, fill=WHITE, line=LINE, rad=0.1)
    txt(s, 9.3, y + 0.07, 3.4, 0.4, [{"runs": [(num, 16, ACC, True)]}])
    txt(s, 9.3, y + 0.45, 3.4, 0.5, [{"runs": [(d, 10, MUT, False)]}])
rect(s, M, 4.75, 8.3, 1.8, fill=TINT, rad=0.1)
txt(s, M + 0.2, 4.9, 7.9, 1.55,
    [{"runs": [("机理 M1 · 时移错配矩阵（400ms 平移后恢复 WER）：", 12.5, PRI_D, True),
               ("single 3.6% ｜ ola 36.2% ｜ block 56.4%", 13, TXT, True)], "after": 5},
     {"runs": [("整句统一映射对全局时移天然免疫（任何帧用同一逆参数都正确）——反证我们的模式选择，也解释声纹/可用性为何随信道类型分化",
               11.5, TXT, False)], "after": 5},
     {"runs": [("机理 M2 · 频带证据：", 12.5, PRI_D, True),
               ("8k 信道把 4-8kHz 带物理清零（-60dB、谱相关 0.09）→ 声纹退化量 ≈ 2-8kHz 带破坏量", 11.5, TXT, False)]}])
txt(s, 9.15, 4.85, 3.65, 1.7,
    [{"runs": [("反直觉点：", 12.5, ACC, True), ("SNR 越高静默失效越危险——劣化轻、解密输出\u201c以假乱真\u201d（整句 WER 28%、94% 字节已错），管理员察觉不到；低 SNR 全乱码反而显式。",
                11.5, TXT, False)]}])
src(s, "exp8 / exp9 / exp10 A·B / exp13")
notes(s, "讲法：三个读数（声纹退化/可用性崩坏/保密性成立）→ 两条机理（M1时移、M2频带）。关键澄清：管理员解密后认出词是授权恢复不是泄漏，攻击者视角不可读。反直觉点是高SNR劣化更隐蔽——这是完整性问题，下一页MAC解决。M1三个数字放慢念。")

# ================================================================ 14 加分项·改进与结果
s = slide(); chrome(s, 14, "加分项 ③ · 创新解决", "把\u201c静默劣化\u201d变成\u201c可检测的干净失败\u201d，把\u201c解不开\u201d交给正确交付形态")
rect(s, M, 1.55, 6.35, 2.5, fill=WHITE, line=LINE, rad=0.08)
txt(s, M + 0.2, 1.7, 5.95, 2.2,
    [{"runs": [("I3 · 主改进：加密对象完整性标签（MAC）", 14, PRI_D, True)], "after": 5},
     {"runs": [("机制：", 12.5, TXT, True), ("密钥包为每对象存 4 字节明文哈希；解密校验失败 → 该区间回退静音（真实性判据）", 12, MUT, False)], "after": 5},
     {"runs": [("结果：", 12.5, TXT, True), ("20dB 以假乱真片段 14→2 · 10dB 3→0 · clean 合法解密零代价（FNR 分毫不动）", 12, TXT, False)]}])
stats = [("14 → 2", "20dB 劣化片段", ACC), ("3 → 0", "10dB 劣化片段", ACC), ("零代价", "clean 合法路径", PRI_D)]
for i, (num, lab, c) in enumerate(stats):
    x = M + i * 2.15
    rect(s, x, 4.2, 2.0, 1.05, fill=(TINT if i == 2 else WHITE), line=LINE, rad=0.1)
    txt(s, x + 0.12, 4.32, 1.8, 0.5, [{"runs": [(num, 19, c, True)]}])
    txt(s, x + 0.12, 4.8, 1.8, 0.4, [{"runs": [(lab, 11, TXT, False)]}])
rect(s, 7.15, 1.55, 5.65, 1.85, fill=WHITE, line=LINE, rad=0.08)
txt(s, 7.35, 1.7, 5.25, 1.6,
    [{"runs": [("I2 · quiet 分发版 = 信道鲁棒的交付形态", 13.5, PRI_D, True)], "after": 4},
     {"runs": [("二次转码后：敏感窗核心 6/6 句 -240dB（纯数字零），窗外相关 0.98 → \u201c公开静音版 + 原文走密钥旁路\u201d",
               11.5, MUT, False)]}])
rect(s, 7.15, 3.6, 5.65, 1.65, fill=TINT, rad=0.1)
txt(s, 7.35, 3.75, 5.25, 1.4,
    [{"runs": [("I1 · 预对齐：诚实的负结果", 13.5, PRI_D, True)], "after": 4},
     {"runs": [("噪声下锚点误检反而变差——恰好反证 M1（single 已消化时移）。负结果也进报告。", 11.5, TXT, False)]}])
rect(s, M, 5.55, W - 2 * M, 1.15, fill=PRI_D, rad=0.1)
txt(s, M + 0.25, 5.68, W - 2 * M - 0.5, 0.95,
    [{"runs": [("真实问题→创新解决闭环：", 13.5, WHITE, True),
               ("原方法在轻噪声信道下输出以假乱真的劣化内容（静默完整性失效）→ MAC 在同等条件下输出可检测的干净失败；", 13.5, WHITE, False)], "after": 4},
     {"runs": [("边界讲清：MAC 解决完整性（结果可信），不改变保密性（攻击者视角本就成立），未做\u201c信道后仍可解密\u201d（可用性，需前向纠错）；信道为代理模拟",
               12, SOFT, False)]}])
src(s, "exp10 C·D / exp11 / exp13")
notes(s, "改进页三块：MAC 数字（14→2/3→0/零代价）、quiet 兜底、负结果 I1。底部蓝带收口：这是\u201c发现真实问题→创新手段→验证解决\u201d的完整闭环。务必讲清 MAC 解决的是完整性不是保密性——保密性上一页已证明成立，这是抵御评委追问的关键。")

# ================================================================ 15 收尾
s = slide(dark=True)
wave(s, 0.9, 0.8, W - 1.8, 0.65, n=22, seed=11)
txt(s, 0.9, 1.9, W - 1.8, 0.8, [{"runs": [("三个任务全部复现，偏差全部归因，边界全部探明", 34, WHITE, True)]}])
rows = [("任务一", "EER 1.6→40.0（三数据集），攻击 14.7% 最低，工作点 +0.33pp 命中"),
        ("任务二", "FNR 98.57%（LS）/ 99.78%（自录集），MP3 照常播放，Dec 逐字节还原"),
        ("任务三", "恢复 EER/WER 2.95/2.23 优于论文 4 倍，三组权限语义密码学级实测"),
        ("加分项", "发现真实问题（信道静默完整性失效）→ 创新 MAC 解决：劣化片段 14→2、零代价；保密性全信道证明成立")]
for i, (tag, d) in enumerate(rows):
    y = 2.95 + i * 0.78
    rect(s, 0.9, y, 1.35, 0.58, fill=(ACC if i == 3 else PRI), rad=0.16)
    txt(s, 0.9, y, 1.35, 0.58, [{"runs": [(tag, 13.5, WHITE, True)], "align": PP_ALIGN.CENTER}],
        anchor=MSO_ANCHOR.MIDDLE)
    txt(s, 2.45, y + 0.02, 10.0, 0.58, [{"runs": [(d, 13.5, RGBColor(0xE8, 0xEF, 0xEC), False)]}],
        anchor=MSO_ANCHOR.MIDDLE)
rect(s, 0.9, 6.25, W - 1.8, 0.012, fill=RGBColor(0x3A, 0x4E, 0x58))
txt(s, 0.9, 6.5, W - 1.8, 0.5,
    [{"runs": [("github.com/114BiT514/SpeechGuard-Replica · 谢谢，请各位老师提问", 14, SOFT, False)],
      "align": PP_ALIGN.CENTER}])
notes(s, "收尾 20 秒：四行各一句话。留 GitHub，进问答。")

prs.save("docs/答辩PPT_v2.pptx")
print("OK docs/答辩PPT_v2.pptx, slides =", len(prs.slides._sldIdLst))
