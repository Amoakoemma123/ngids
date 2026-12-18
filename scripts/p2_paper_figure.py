"""Figure for the P2 manuscript: per-seed memory effects at 1% benign FPR.
(a) TON_IoT identity reliance R = detection(placebo) - detection(attack swap);
(b) IoT-23 carry effect = detection(carried) - detection(reset).
Input: papers/P2/values.json (written by scripts/p2_paper_values.py). Output: papers/P2/figures/fig_effects.{pdf,png}
Usage: .venv/Scripts/python.exe -I scripts/p2_paper_figure.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "papers" / "P2"
V = json.loads((P2 / "values.json").read_text())
MODELS = [("M0_flow", "M0 flow RF"), ("M1_flow+history", "M1 flow + history"), ("M3_tgn", "M3 TGN"),
          ("M4_memory", "M4 memorisation")]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#d9d9d9"
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "xtick.color": MUTED, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.size": 0})


def seeds(panel, m):
    if panel == "ton":
        return V[f"ton_{m}_R_seeds_0.01"]
    return V[f"iot_{m}_carry_seeds_0.01"]


fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True)
titles = {"ton": r"(a) TON_IoT: reliance $R$", "iot": "(b) IoT-23: carry effect"}
rng = np.random.default_rng(0)
for ax, panel in zip(axes, ("ton", "iot")):
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
    for i, (m, lab) in enumerate(MODELS):
        x = seeds(panel, m)
        y = len(MODELS) - 1 - i
        x = np.asarray(x)
        jit = (rng.random(len(x)) - 0.5) * 0.28
        ax.scatter(x, y + jit, s=10, facecolor="white", edgecolor=INK, linewidth=0.7, zorder=3)
        ax.plot([x.mean()] * 2, [y - 0.3, y + 0.3], color=INK, lw=1.6, zorder=4, solid_capstyle="butt")
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([lab for _, lab in MODELS][::-1])
    ax.set_title(titles[panel], fontsize=7, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("detection difference", fontsize=7, color=MUTED)
axes[0].set_xlim(-0.1, 0.55)
axes[1].set_xlim(-0.32, 0.95)
fig.tight_layout(pad=0.3, w_pad=0.8)
out = P2 / "figures"
out.mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(out / f"fig_effects.{ext}", dpi=300)
print("wrote", out / "fig_effects.pdf")
