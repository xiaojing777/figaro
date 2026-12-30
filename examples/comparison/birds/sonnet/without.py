import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

W, H = 6.75, 4.3
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 7, "pdf.fonttype": 42,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
})

d = np.load("../data/example.npz")
t, khz, calls = d["time"], d["frequency"] / 1000, d["calls"]
extent = [0, 12, khz[0], khz[-1]]

fig = plt.figure(figsize=(W, H))
over = fig.add_axes([0, 0, 1, 1], zorder=-1)
over.set(xlim=(0, W), ylim=(0, H))
over.axis("off")


def axes(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def text(x, y, s, **kw):
    fig.text(x / W, y / H, s, **{"va": "center", "ha": "left", **kw})


def arrow(x0, y0, x1, y1):
    over.annotate("", (x1, y1), (x0, y0), arrowprops=dict(
        arrowstyle="-|>", lw=0.8, color="black", shrinkA=0, shrinkB=0))


def box(x, y, w, h, label, color):
    over.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                  fc=color, ec="black", lw=0.7))
    over.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=7)


def spec(ax, data, ylabel=True, xlabel=False):
    cmap = plt.get_cmap("magma").with_extremes(bad="#d9d9d9")
    ax.imshow(np.ma.masked_invalid(data), origin="lower", aspect="auto", extent=extent,
              cmap=cmap, vmin=-30, vmax=0, interpolation="antialiased",
              interpolation_stage="rgba")
    ax.set_xticks([0, 4, 8, 12])
    ax.set_yticks([0, 3, 6])
    if ylabel:
        ax.set_ylabel("kHz", labelpad=1)
    else:
        ax.set_yticklabels([])
    if xlabel:
        ax.set_xlabel("Time (s)", labelpad=1)
    else:
        ax.set_xticklabels([])


BLUE, GREY = "#cfe0f3", "#eeeeee"

# (a) pretraining on unlabeled audio
text(0.02, 4.19, "(a) Learn from unlabeled recordings", fontsize=8, weight="bold")
ya, hs, ws = 3.14, 0.68, 1.98
spec(axes(0.33, ya, ws, hs), d["masked"])
text(0.33, ya + hs + 0.08, "Spectrogram with hidden parts (grey)")
arrow(2.37, ya + hs / 2, 2.67, ya + hs / 2)
box(2.70, ya + 0.14, 0.72, 0.40, "Encoder", BLUE)
arrow(3.45, ya + hs / 2, 3.75, ya + hs / 2)
spec(axes(3.80, ya, ws, hs), d["filled"], ylabel=False)
text(3.80, ya + hs + 0.08, "Hidden parts filled in")

# (b) detection with few labels
text(0.02, 2.93, "(b) Detect calls after training on a few labeled clips", fontsize=8, weight="bold")
yb = 2.02
spec(axes(0.33, yb, ws, hs), d["spectrogram"], xlabel=True)
text(0.33, yb + hs + 0.08, "Recording")
arrow(2.37, yb + hs / 2, 2.67, yb + hs / 2)
box(2.70, yb + 0.14, 0.72, 0.40, "Encoder", BLUE)
arrow(3.06, ya + 0.11, 3.06, yb + 0.57)
text(3.12, (ya + yb + 0.68) / 2, "reused")
arrow(3.45, yb + hs / 2, 3.60, yb + hs / 2)
box(3.63, yb + 0.14, 0.60, 0.40, "Small\ndetector", GREY)
arrow(4.26, yb + hs / 2, 4.49, yb + hs / 2)
ax = axes(4.72, yb, 1.98, hs)
for a, b in calls:
    ax.axvspan(a, b, color="#f2c14e", alpha=0.45, lw=0)
ax.plot(t, d["score"], color="black", lw=0.8)
ax.set(xlim=(0, 12), ylim=(0, 1.04), xticks=[0, 4, 8, 12], yticks=[0, 0.5, 1])
ax.set_xlabel("Time (s)", labelpad=1)
ax.spines[["top", "right"]].set_visible(False)
text(4.72, yb + hs + 0.08, "Score at every moment (shaded: true calls)")

# (c), (d) results
STYLE = {  # color, marker
    "Ours": ("#0062b1", "o"), "Transfer": ("#d55e00", "s"),
    "Self-training": ("#009e73", "^"), "Supervised": ("#777777", "D"),
}
with open("../data/results.csv") as fh:
    results = list(csv.DictReader(fh))
with open("../data/species.csv") as fh:
    species = list(csv.DictReader(fh))

text(0.02, 1.56, "(c) F1 by number of labeled clips", fontsize=8, weight="bold")
text(3.80, 1.56, "(d) F1 by species, 100 labeled clips", fontsize=8, weight="bold")

ax = axes(0.33, 0.30, 3.05, 1.13)
curves = {}
for name, (c, m) in STYLE.items():
    rows = [r for r in results if r["method"] == name]
    n, f1, lo, hi = (np.array([float(r[k]) for r in rows]) for k in ("labels", "f1", "low", "high"))
    curves[name] = n, f1
    ax.fill_between(n, lo, hi, color=c, alpha=0.18, lw=0)
    ax.plot(n, f1, color=c, marker=m, ms=3, lw=1.6 if name == "Ours" else 0.9, label=name)

# labels each method needs to match Ours at 100 (interpolated in log(labels))
n, f1 = curves["Ours"]
target = f1[n == 100][0]
need = 10 ** np.interp(target, curves["Transfer"][1], np.log10(curves["Transfer"][0]))
ax.plot([100, need], [target, target], color="black", lw=0.7, ls=":")
ax.plot(need, target, marker="|", color="black", ms=6)
ax.annotate(f"Transfer needs ≈{need / 100:.1f}× the labels", (np.sqrt(100 * need), target),
            (75, 0.98), ha="center", va="center", fontsize=6.5,
            arrowprops=dict(arrowstyle="-", lw=0.5, shrinkA=0, shrinkB=1))
ax.set_xscale("log")
ax.set_xticks(n, [f"{int(v)}" for v in n])
ax.minorticks_off()
ax.set(xlim=(8.8, 1150), ylim=(0.1, 1.03), yticks=[0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel("Labeled clips (log scale)", labelpad=1)
ax.set_ylabel("F1", labelpad=1)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", frameon=False, handlelength=1.8, labelspacing=0.15,
          borderaxespad=0.1)

ax = axes(4.40, 0.30, 2.30, 1.13)
y = np.arange(len(species))
for yi in y:
    ax.axhline(yi, color="#dddddd", lw=0.5, zorder=0)
for name, (c, m) in reversed(STYLE.items()):
    ax.plot([float(r[name]) for r in species], y, m, color=c,
            ms=4 if name == "Ours" else 3, ls="none", zorder=3 if name == "Ours" else 2)
ax.set_yticks(y, [r["species"] for r in species])
ax.set(xlim=(0.2, 1.0), ylim=(len(species) - 0.5, -0.5), xticks=[0.2, 0.4, 0.6, 0.8, 1.0])
ax.tick_params(axis="y", length=0, pad=2)
ax.set_xlabel("F1", labelpad=1)
ax.spines[["top", "right", "left"]].set_visible(False)

fig.savefig("without.pdf")
fig.savefig("without.png", dpi=300)
