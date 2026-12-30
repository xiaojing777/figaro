"""Draws figure1.pdf and figure1.png from data/."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})
W, H = 6.75, 3.3
INK, OURS = "#222222", "#C43C1B"
STYLE = {"Ours": (OURS, "o"), "Transfer": ("#2B6CA3", "s"),
         "Self-training": ("#4B9A8D", "^"), "Supervised": ("#8A8A8A", "D")}
T_END = 6.5  # seconds shown: one example of each type of call

d = np.load("../data/example.npz")
t, f = d["time"], d["frequency"] / 1000
keep = t <= T_END

fig = plt.figure(figsize=(W, H))
bg = fig.add_axes([0, 0, 1, 1])  # canvas in inches
bg.set(xlim=(0, W), ylim=(0, H))
bg.axis("off")


def panel(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def title(x, y, letter, text):
    bg.text(x, y, letter, fontsize=9, weight="bold", color=INK)
    bg.text(x + 0.14, y, text, fontsize=8, weight="bold", color=INK)


def arrow(p, q):
    bg.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", mutation_scale=7, lw=0.9,
                                         color=INK, shrinkA=0, shrinkB=0))


def box(xc, yc, text, fill, edge, h=0.5, w=0.50):
    bg.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fill, ec=edge, lw=0.9))
    bg.text(xc, yc, text, ha="center", va="center", fontsize=7.5, color=INK)


def spectrogram(x, y, key, label, yaxis):
    ax = panel(x, y, IW, IH)
    cmap = plt.get_cmap("magma").with_extremes(bad="#D9DCE1")
    dt, df = t[1] - t[0], f[1] - f[0]
    ax.imshow(np.ma.masked_invalid(d[key][:, keep]), origin="lower", aspect="auto",
              cmap=cmap, vmin=-26, vmax=0, interpolation="none",
              extent=[t[0] - dt / 2, t[keep][-1] + dt / 2, f[0] - df / 2, f[-1] + df / 2])
    ax.set(xlim=(0, T_END), ylim=(0, f[-1]), xticks=[0, 2, 4, 6], xticklabels=[])
    ax.set_yticks([0, 3, 6] if yaxis else [])
    if yaxis:
        ax.set_ylabel("Frequency (kHz)", labelpad=2)
    bg.text(x + IW / 2, y + IH + 0.05, label, ha="center", color=INK)
    return ax


IW, IH = 1.20, 0.93
X1, X2 = 0.36, 3.02
YA, YB = 1.97, 0.30
ENC, DET = 1.965, 2.62
ma, mb = YA + IH / 2, YB + IH / 2

# a: pretraining
title(0.04, 3.15, "a", "Learn from unlabeled recordings")
spectrogram(X1, YA, "masked", "Parts hidden", True)
spectrogram(X2, YA, "filled", "Hidden parts filled in", False)
box(ENC, ma, "Encoder", "#E4E0F0", "#6A5A9C")
arrow((X1 + IW + 0.03, ma), (ENC - 0.26, ma))
arrow((ENC + 0.26, ma), (X2 - 0.03, ma))

# b: detection
title(0.04, 1.48, "b", "Detect bird calls")
ax = spectrogram(X1, YB, "spectrogram", "Recording", True)
ax.set_xticklabels([0, 2, 4, 6])
ax.set_xlabel("Time (s)", labelpad=1)
box(ENC, mb, "Encoder", "#E4E0F0", "#6A5A9C")
box(DET, mb, "Detector", "#FBE3DB", OURS, h=0.34)
arrow((X1 + IW + 0.03, mb), (ENC - 0.26, mb))
arrow((ENC + 0.26, mb), (DET - 0.26, mb))
arrow((DET + 0.26, mb), (X2 - 0.01, mb))
arrow((ENC, ma - 0.27), (ENC, mb + 0.27))
bg.text(ENC + 0.06, (ma + mb) / 2, "reused", va="center", color=INK)
arrow((DET, 0.40), (DET, mb - 0.19))
bg.text(DET, 0.37, "A few\nlabeled clips", ha="center", va="top", color=INK, linespacing=1.05)

ax = panel(X2, YB, IW, IH)
for a, b in d["calls"]:
    if a < T_END:
        ax.axvspan(a, b, color="#D9DCE1", lw=0)
ax.plot(t[keep], d["score"][keep], color=OURS, lw=1.1)
ax.set(xlim=(0, T_END), ylim=(0, 1.05), xticks=[0, 2, 4, 6], yticks=[0, 0.5, 1])
ax.set_yticklabels(["0", "0.5", "1"])
ax.yaxis.tick_right()
ax.spines["right"].set_visible(True)
ax.spines["left"].set_visible(False)
ax.set_xlabel("Time (s)", labelpad=1)
lx = X2 + 0.10
ly = YB + IH + 0.05
bg.text(lx, ly, "Score", color=OURS)
bg.add_patch(plt.Rectangle((lx + 0.47, ly - 0.01), 0.12, 0.09, fc="#D9DCE1", ec="none"))
bg.text(lx + 0.63, ly, "True call", color=INK)

# c: label efficiency
RX, RW = 5.12, 1.55
rows = list(csv.DictReader(open("../data/results.csv")))
title(4.60, 3.15, "c", "Fewer labels needed")
ax = panel(RX, YA, RW, 1.09)
for m, (c, mk) in STYLE.items():
    r = [x for x in rows if x["method"] == m]
    n, y, lo, hi = (np.array([float(x[k]) for x in r]) for k in ("labels", "f1", "low", "high"))
    top = m == "Ours"
    ax.fill_between(n, lo, hi, color=c, alpha=0.16, lw=0)
    ax.plot(n, y, color=c, marker=mk, ms=3, lw=1.6 if top else 1, label=m, zorder=4 if top else 3)
ax.set_xscale("log")
ax.set(xlim=(8.5, 1200), ylim=(0, 1), xticks=[10, 100, 1000], yticks=[0, 0.5, 1])
ax.set_xticklabels(["10", "100", "1000"])
ax.set_yticklabels(["0", "0.5", "1"])
ax.minorticks_off()
ax.set_xlabel("Labeled clips", labelpad=1)
ax.set_ylabel("F1", labelpad=2)
ax.legend(loc="lower right", bbox_to_anchor=(1.03, -0.04), frameon=False, fontsize=7,
          handlelength=1.3, handletextpad=0.4, labelspacing=0.15, borderpad=0.1)

# d: species
sp = list(csv.DictReader(open("../data/species.csv")))
title(4.60, 1.48, "d", "Better on every species")
ax = panel(RX, YB, RW, 1.11)
for i, s in enumerate(sp):
    v = [float(s[m]) for m in STYLE]
    ax.plot([min(v), max(v)], [i, i], color="#D9DCE1", lw=1, zorder=1)
    for m, (c, mk) in STYLE.items():
        ax.plot(float(s[m]), i, color=c, marker=mk, ms=4 if m == "Ours" else 3, zorder=3)
ax.set(xlim=(0, 1), ylim=(len(sp) - 0.5, -0.5), xticks=[0, 0.5, 1], yticks=range(len(sp)))
ax.set_xticklabels(["0", "0.5", "1"])
ax.set_yticklabels([s["species"] for s in sp])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("F1 with 100 labeled clips", labelpad=1)

fig.savefig("without.pdf", dpi=600)
fig.savefig("without.png", dpi=400)
