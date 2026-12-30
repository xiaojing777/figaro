import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import ndimage, stats

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
})
C_NEU = "#1f77b4"
C_MIC = "#d62728"
C_YNG = "#7fb3d5"
C_OLD = "#c0392b"

d = np.load("../data/section.npz")
img = d["image"].astype(float)
found = d["found"]
kind = d["kind"]
um = float(d["micrometers_per_pixel"])
agr = pd.read_csv("../data/agreement.csv")
den = pd.read_csv("../data/density.csv")

W = 183 / 25.4
fig = plt.figure(figsize=(W, 4.9))
gs = fig.add_gridspec(3, 6, height_ratios=[0.55, 1.6, 1.6], hspace=0.75, wspace=0.85,
                      left=0.075, right=0.99, top=0.97, bottom=0.07)

# Row 0: method schematic
ax0 = fig.add_subplot(gs[0, :])
ax0.set_xlim(0, 100)
ax0.set_ylim(0, 11)
ax0.axis("off")
steps = ["Brain cut into\nthin sections", "Cells stained\nto glow",
         "Every section\nphotographed", "Network finds cells,\nclassifies neuron / microglia",
         "Counts per region,\nmouse and age"]
xs = np.linspace(0, 100, len(steps) + 1)
bw = 15.0
for i, s in enumerate(steps):
    x = i * 19.5
    fc = "#e8f1fa" if i < 3 else ("#fdebd0" if i == 3 else "#e9f7ef")
    ax0.add_patch(FancyBboxPatch((x, 0.5), bw * 1.2, 8, boxstyle="round,pad=0.2,rounding_size=1",
                                 fc=fc, ec="0.4", lw=0.6))
    ax0.text(x + bw * 0.6, 4.5, s, ha="center", va="center", fontsize=6.5)
    if i < len(steps) - 1:
        ax0.annotate("", xy=(x + 19.5, 4.5), xytext=(x + bw * 1.2 + 0.3, 4.5),
                     arrowprops=dict(arrowstyle="-|>", lw=0.7, color="0.3"))
ax0.text(0, 10.8, "a  Method", fontsize=8, va="top")

# Row 1a: raw photograph
ax1 = fig.add_subplot(gs[1, 0:2])
ax1.imshow(img, cmap="gray", vmin=0, vmax=1)
ax1.set_xticks([]); ax1.set_yticks([])
ax1.set_title("b  One section photograph", loc="left")
bar = int(round(100 / um))
ax1.plot([20, 20 + bar], [img.shape[0] - 30] * 2, color="w", lw=1.5)
ax1.text(20 + bar / 2, img.shape[0] - 45, "100 µm", color="w", ha="center", fontsize=6)

# Row 1b: detections overlay
ax2 = fig.add_subplot(gs[1, 2:4])
ax2.imshow(img, cmap="gray", vmin=0, vmax=1)
labels = np.unique(found[found > 0])
cents = ndimage.center_of_mass(np.ones_like(found), found, labels)
cents = np.array(cents)
kinds = kind[labels - 1]
for kk, col, name in [("neuron", C_NEU, "neuron"), ("microglia", C_MIC, "microglia")]:
    m = kinds == kk
    ax2.scatter(cents[m, 1], cents[m, 0], s=5, facecolors="none", edgecolors=col, lw=0.5, label=name)
ax2.set_xticks([]); ax2.set_yticks([])
ax2.set_title(f"c  Detected cells (n = {len(labels)})", loc="left")
ax2.legend(loc="lower left", fontsize=5.5, frameon=True, framealpha=0.8, handletextpad=0.2,
           borderpad=0.3, labelspacing=0.2, bbox_to_anchor=(0.0, 0.0))

# Row 1c: agreement
ax3 = fig.add_subplot(gs[1, 4:6])
ax3.scatter(agr.expert, agr.network, s=6, c="0.25", lw=0)
lim = [0, max(agr.expert.max(), agr.network.max()) * 1.05]
ax3.plot(lim, lim, color="0.6", lw=0.6, ls="--")
r = np.corrcoef(agr.expert, agr.network)[0, 1]
ax3.set_xlim(lim); ax3.set_ylim(lim)
ax3.set_xlabel("Expert count per photograph")
ax3.set_ylabel("Network count")
ax3.set_title("d  Network vs expert", loc="left")
ax3.text(0.04, 0.96, f"r = {r:.3f}\n{len(agr)} photographs\nΣ network {agr.network.sum():,}\nΣ expert {agr.expert.sum():,}",
         transform=ax3.transAxes, va="top", fontsize=6)

# Row 2: density by age and region
regions = ["Cortex", "Hippocampus", "Thalamus", "Cerebellum"]


def density_panel(ax, col, title, ylabel, ylim):
    rng = np.random.default_rng(0)
    for j, reg in enumerate(regions):
        s = den[den.region == reg]
        for k, (age, c) in enumerate([("young", C_YNG), ("old", C_OLD)]):
            v = s[s.age == age][col].values
            x = j * 3 + k
            ax.scatter(x + rng.uniform(-0.18, 0.18, len(v)), v, s=6, color=c, lw=0, zorder=3)
            ax.hlines(v.mean(), x - 0.3, x + 0.3, color="k", lw=1, zorder=4)
        y = s[s.age == "young"][col]; o = s[s.age == "old"][col]
        p = stats.ttest_ind(o, y, equal_var=False).pvalue
        top = max(y.max(), o.max())
        ax.text(j * 3 + 0.5, ylim[1] * 0.98, f"{o.mean() / y.mean():.2f}×\np{'<0.001' if p < 0.001 else '=%.2f' % p}",
                ha="center", va="top", fontsize=5.8)
    ax.set_xticks([j * 3 + 0.5 for j in range(4)])
    ax.set_xticklabels(regions)
    ax.set_xlim(-0.8, 11.8)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")


ax4 = fig.add_subplot(gs[2, 0:3])
density_panel(ax4, "microglia", "e  Microglia density by region", "Cells per mm²", (0, 165))
ax5 = fig.add_subplot(gs[2, 3:6])
density_panel(ax5, "neurons", "f  Neuron density by region", "Cells per mm²", (0, 2900))

from matplotlib.lines import Line2D
handles = [Line2D([], [], marker="o", ls="", color=C_YNG, ms=3.5, label="young (n = 10)"),
           Line2D([], [], marker="o", ls="", color=C_OLD, ms=3.5, label="old (n = 10)")]
ax5.legend(handles=handles, loc="lower center", ncol=2, fontsize=6, frameon=False)

fig.savefig("without.pdf")
fig.savefig("without.png", dpi=300)
print("saved", r, len(labels))
