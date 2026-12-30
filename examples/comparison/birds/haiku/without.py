import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})

C = {
    "Ours": "#0072B2",
    "Transfer": "#009E73",
    "Self-training": "#E69F00",
    "Supervised": "#7f7f7f",
}

d = np.load("../data/example.npz")
spec, masked, filled = d["spectrogram"], d["masked"], d["filled"]
score, t, f, calls = d["score"], d["time"], d["frequency"], d["calls"]
hidden = ~np.isclose(masked, spec)
masked_show = np.ma.masked_where(hidden, masked)
cmap = mpl.colormaps["magma"].copy()
cmap.set_bad("0.75")
ext = [t[0] - 0.008, t[-1] + 0.008, f[0], f[-1]]

res = pd.read_csv("../data/results.csv")
spc = pd.read_csv("../data/species.csv")

fig = plt.figure(figsize=(6.75, 7.4))
outer = fig.add_gridspec(3, 1, height_ratios=[0.95, 2.6, 2.3], hspace=0.42,
                         left=0.07, right=0.985, top=0.975, bottom=0.06)

# (a) schematic
ax = fig.add_subplot(outer[0])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
ax.text(-0.01, 1.02, "a", transform=ax.transAxes, fontweight="bold", fontsize=9, va="top")
steps = [
    ("Unlabeled\nrecordings", "spectrograms", "#f2f2f2", "k"),
    ("Mask hidden\npatches", "self-supervision", "#f2f2f2", "k"),
    ("Encoder fills\nin masked parts", "pretrained once", C["Ours"], "w"),
    ("Detector on frozen\nencoder", "few labeled clips", C["Ours"], "w"),
    ("Score per moment\n(call / no call)", "", "#f2f2f2", "k"),
]
w, gap = 0.158, 0.05
x = 0.0
xs = []
for i, (txt, sub, fc, tc) in enumerate(steps):
    box = FancyBboxPatch((x, 0.22), w, 0.56, boxstyle="round,pad=0.005,rounding_size=0.03",
                         fc=fc, ec="0.3", lw=0.6)
    ax.add_patch(box)
    ax.text(x + w / 2, 0.55, txt, ha="center", va="center", fontsize=6.3, color=tc)
    if sub:
        ax.text(x + w / 2, 0.08, sub, ha="center", va="center", fontsize=5.6,
                color="0.3", style="italic")
    xs.append(x)
    if i < len(steps) - 1:
        ax.annotate("", xy=(x + w + gap - 0.008, 0.5), xytext=(x + w + 0.004, 0.5),
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color="0.3", mutation_scale=6))
    x += w + gap

# (b) spectrogram panels
gb =outer[1].subgridspec(2, 3, height_ratios=[1, 0.55], hspace=0.45, wspace=0.12)
titles = ["Input spectrogram", "Masked input", "Encoder fill-in"]
imgs = [spec, masked_show, filled]
for j in range(3):
    a = fig.add_subplot(gb[0, j])
    a.imshow(imgs[j] if j != 1 else masked_show, origin="lower", aspect="auto", extent=ext,
             cmap=cmap, vmin=-30, vmax=0, interpolation="nearest")
    a.set_title(titles[j], pad=2)
    a.set_xlabel("Time (s)" if j == 1 else "")
    if j == 0:
        a.set_ylabel("Frequency (Hz)")
    else:
        a.set_yticklabels([])
    a.set_xticks([0, 4, 8, 12])
    a.set_yticks([0, 2000, 4000, 6000])
    if j == 0:
        a.text(-0.2, 1.12, "b", transform=a.transAxes, fontweight="bold", fontsize=9)

ax_s = fig.add_subplot(gb[1, :])
ax_s.fill_between(t, 0, score, color=C["Ours"], lw=0, alpha=0.35)
ax_s.plot(t, score, color=C["Ours"], lw=0.7)
for c0, c1 in calls:
    ax_s.axvspan(c0, c1, color="#56B4E9", alpha=0.25, lw=0)
ax_s.set_xlim(t[0], t[-1])
ax_s.set_ylim(0, 1.05)
ax_s.set_yticks([0, 0.5, 1])
ax_s.set_xticks([0, 4, 8, 12])
ax_s.set_xlabel("Time (s)")
ax_s.set_ylabel("Score")
for s in ("top", "right"):
    ax_s.spines[s].set_visible(False)

# (c) F1 vs labels
gc = outer[2].subgridspec(1, 2, width_ratios=[1.12, 1], wspace=0.42)
ac = fig.add_subplot(gc[0])
ac.text(-0.17, 1.06, "c", transform=ac.transAxes, fontweight="bold", fontsize=9)
for m in ["Ours", "Transfer", "Self-training", "Supervised"]:
    g = res[res.method == m].sort_values("labels")
    lw = 1.6 if m == "Ours" else 0.9
    ac.plot(g.labels, g.f1, "-o", color=C[m], ms=2.6, lw=lw, label=m, zorder=3 if m == "Ours" else 2)
    if m == "Ours":
        ac.fill_between(g.labels, g.low, g.high, color=C[m], alpha=0.2, lw=0, zorder=1)
ac.set_xscale("log")
ac.set_xticks([10, 25, 50, 100, 250, 500, 1000])
ac.set_xticklabels(["10", "25", "50", "100", "250", "500", "1000"])
ac.minorticks_off()
ac.set_xlabel("Labeled clips")
ac.set_ylabel("F1 score")
ac.set_ylim(0.1, 1.0)
ac.set_xlim(8, 1400)
ac.grid(axis="y", lw=0.3, color="0.85")
ours = res[res.method == "Ours"].set_index("labels").f1
sup = res[res.method == "Supervised"].set_index("labels").f1
ac.plot([25, 250], [ours[25], sup[250]], ls=":", color="0.2", lw=0.7, zorder=4)
ac.text(9, 0.80, "ours @ 25 labels\n= supervised @ 250", fontsize=5.8, color="0.2", va="bottom")
ac.legend(frameon=False, loc="lower right", handlelength=1.6, borderaxespad=0.2)
ac.set_title("Performance vs. labels", pad=3)

# (d) per species at 100 labels
ad = fig.add_subplot(gc[1])
ad.text(-0.3, 1.06, "d", transform=ad.transAxes, fontweight="bold", fontsize=9)
spc = spc.sort_values("Ours", ascending=True).reset_index(drop=True)
yy = np.arange(len(spc))
for m in ["Ours", "Transfer", "Self-training", "Supervised"]:
    ad.scatter(spc[m], yy, s=12 if m == "Ours" else 9, color=C[m], label=m, zorder=3,
               edgecolor="none")
for i in yy:
    ad.plot([spc.Supervised[i], spc.Ours[i]], [i, i], color="0.85", lw=0.8, zorder=1)
ad.set_yticks(yy)
ad.set_yticklabels(spc.species)
ad.set_xlim(0.2, 1.0)
ad.set_xlabel("F1 score (100 labeled clips)")
ad.grid(axis="x", lw=0.3, color="0.85")
ad.legend(frameon=False, loc="lower right", handletextpad=0.2, borderaxespad=0.2,
          bbox_to_anchor=(1.02, -0.02))
ad.set_title("Per-species performance", pad=3)
for a_ in (ac, ad):
    for s in ("top", "right"):
        a_.spines[s].set_visible(False)

fig.savefig("without.pdf")
fig.savefig("without.png", dpi=300)
print("ok", hidden.mean())
