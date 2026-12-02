# -*- coding: utf-8 -*-
"""[一次性] 报告用图 2-4：敏感项时间轴（大字号重绘）。
数据与 assets/fig_m6_timeline.png 同一条语句（词表命中 POLITICS/RELIGION + 人工补充 DISPUTE），
仅放大排版字号以便版面阅读。输出 assets/fig_report_timeline.png。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJ, "assets", "fig_report_timeline.png")

ITEMS = [
    ("DISPUTE", "manual", 1.02, 1.50),
    ("POLITICS RELIGION", "vocab:politics", 1.66, 3.18),
]

ycats = {}
for text, cat, t0, t1 in ITEMS:
    ycats.setdefault(cat, len(ycats))

fig, ax = plt.subplots(figsize=(8.6, 2.1), dpi=150)
for text, cat, t0, t1 in ITEMS:
    y = ycats[cat]
    ax.barh(y, t1 - t0, left=t0, height=0.55, color="#b45536", alpha=0.85)
    ax.text(t0, y + 0.42, text, fontsize=13, va="bottom")
ax.set_yticks(range(len(ycats)))
ax.set_yticklabels(list(ycats), fontsize=13)
ax.set_xlim(0, 3.3)
ax.set_xlabel("时间 (s)", fontsize=13)
ax.set_ylim(-0.55, max(len(ycats), 1) + 0.45)
ax.tick_params(axis="x", labelsize=12)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT)
print("saved", OUT)
