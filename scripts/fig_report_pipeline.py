"""[M8] 报告用系统总览图：四阶段数据流（protect → publish → listen → recover）。
纯 matplotlib 绘制，无模型依赖。输出 assets/fig_report_pipeline.png。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJ, "assets", "fig_report_pipeline.png")

STAGES = [
    ("① protect 录音保护", "#2b6777", [
        "预处理：36ms 分帧 + 动态阈值 VAD + STFT(√Hann)",
        "声学匿名化：多参数分段线性频域扭曲 m(ω,α,β)",
        "   （参数档案 S = 恢复密钥，dist∈(0.5,0.6)）",
        "内容检测：CTC 词时间戳 → 词表/正则/NER 三路命中",
        "内容加密：敏感帧区间 AES-CTR（密钥集 W）",
    ]),
    ("② publish 发布", "#31749b" if False else "#4c8bbd", [
        "人工增删敏感项（标注 JSON，软删除留痕）",
        "重加密 → MP3 三态：完整版 / 帧体加密版 / 静音版",
        "权限保险库：属性加密分发 Mi = {Si, Wi}",
        "   admin / collab / public 三组可见性不同",
    ]),
    ("③ listen 按权限试听", "#6aa5c9", [
        "public → 静音分发版（时长不变、窗外逐样本一致）",
        "collab → 加密版（敏感处噪声、其余可听）",
        "admin → 解密帧体得完整 MP3",
    ]),
    ("④ recover 持密钥恢复", "#2f6690", [
        "属性解密 → 取回各自的 {Si, Wi}",
        "内容恢复：AES-CTR 解密（逐字节还原）",
        "声纹恢复：逆扭曲 m(ω,β,α)（α/β 互换即密钥）",
    ]),
]

fig, ax = plt.subplots(figsize=(9.2, 7.6), dpi=150)
ax.set_xlim(0, 10)
ax.set_ylim(0, 10.6)
ax.axis("off")

y_top = 9.9
h = 2.05
gap = 0.45
for i, (title, color, lines) in enumerate(STAGES):
    y0 = y_top - (i + 1) * (h + gap) + gap
    box = FancyBboxPatch((0.7, y0), 8.6, h,
                         boxstyle="round,pad=0.12,rounding_size=0.18",
                         fc="white", ec=color, lw=2.0)
    ax.add_patch(box)
    head = FancyBboxPatch((0.7, y0 + h - 0.52), 8.6, 0.52,
                          boxstyle="round,pad=0.12,rounding_size=0.18",
                          fc=color, ec=color, lw=2.0)
    ax.add_patch(head)
    ax.text(1.0, y0 + h - 0.26, title, color="white", fontsize=11.5,
            weight="bold", va="center")
    body = "\n".join(lines)
    ax.text(1.0, y0 + (h - 0.62) / 2, body, fontsize=8.8, va="center",
            color="#1d2b35", linespacing=1.55)
    if i < len(STAGES) - 1:
        ax.add_patch(FancyArrowPatch((5.0, y0 - 0.03), (5.0, y0 - gap + 0.03),
                                     arrowstyle="-|>", mutation_scale=22,
                                     color="#38576b", lw=2.0))

ax.text(5.0, 10.25, "SpeechGuard 端到端四阶段数据流（本复现实现）",
        ha="center", fontsize=13, weight="bold", color="#1d2b35")
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
print("saved", OUT)
