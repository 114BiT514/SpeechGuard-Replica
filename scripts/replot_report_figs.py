"""[一次性] 报告用图重绘：fig_exp4_fig10.png（去 † 缺字）+ fig_m6_warp.png（去上标缺字）。
只做纯绘图/纯信号计算，不加载任何神经模型。用法：
  E:/Miniconda/envs/speechguard/python.exe scripts/replot_report_figs.py
"""
import json
import os
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = os.path.join(PROJ, "experiments", "results")
ASSETS = os.path.join(PROJ, "assets")
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# ── 1. Fig.10（六柱含 VoiceMask）──
from experiments.exp6_voicemask import _redraw_fig10  # noqa: E402

ar = json.load(open(os.path.join(RES, "exp4_attack_rates.json"), encoding="utf-8"))
cmpd = json.load(open(os.path.join(RES, "exp4_compare.json"), encoding="utf-8"))
_redraw_fig10(ar, cmpd)

# ── 2. warping 映射曲线（与 m6_visuals 同款式，参数为固定种子示例段）──
from src.acoustic.warping import PI, gen_params, multi_warp  # noqa: E402

grid = np.linspace(0.0, PI, 2001)
rng = np.random.default_rng(2)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), dpi=150)
ax = axes[0]
for i in range(4):
    a, b, d = gen_params(rng=rng)
    ax.plot(grid, multi_warp(grid, a, b), lw=1.2,
            label=f"段{i} (n={len(a)}, dist={d:.3f})")
ax.plot(grid, grid, "k--", lw=1, label="恒等")
ax.set_xlabel("ω (rad)"); ax.set_ylabel("m(ω)")
ax.set_title("多参数分段线性扭曲 m(ω,α,β)（保护）", fontsize=10)
ax.legend(fontsize=7); ax.grid(alpha=0.3)
ax = axes[1]
a, b, d = gen_params(rng=rng)
ax.plot(grid, multi_warp(grid, b, a), lw=1.5, color="#b45536",
        label="逆映射 m(ω,β,α)（α/β 互换）")
ax.plot(grid, grid, "k--", lw=1, label="恒等")
ax.set_xlabel("ω (rad)"); ax.set_ylabel("逆映射值")
ax.set_title("逆扭曲（α/β 互换即恢复密钥）", fontsize=10)
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(ASSETS, "fig_m6_warp.png"))
plt.close(fig)
print("fig_m6_warp.png redrawn")
