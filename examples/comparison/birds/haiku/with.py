# A self-supervised encoder, pretrained by filling in hidden spectrogram patches on unlabeled recordings, and a small
# detector trained on a few labeled clips give a score for every moment, and need far fewer labels than other methods.
# a  how it works: recording (spectrogram) > hidden patches (masked) > encoder (plates) > filled in (reconstruction)
#    and, below, labeled clips (spectrogram, calls as bars) > detector (plates) > score over time (calls shaded)
# b  the main result: F1 by number of labeled clips, with intervals; ours with 100 clips reaches what supervised needs 1000 for
# c  the result per species at 100 labeled clips: one dot per method, the same colors as in b
import csv
import sys
from pathlib import Path

import numpy as np
import pymupdf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from figaro import DEEP, GRAY, GRAY_DARK, GRAY_LIGHT, OURS, SLOPE, Canvas, filled, pale  # noqa: E402

d = np.load(HERE.parent / "data" / "example.npz")
time, score, calls = d["time"], d["score"], d["calls"]
spec, masked, recon = (d[k][::-1] for k in ("spectrogram", "masked", "filled"))  # the first row is the top: high frequency
show = dict(cmap=DEEP, vmin=-30, vmax=-8)
rows = list(csv.DictReader(open(HERE.parent / "data" / "results.csv")))
species = list(csv.DictReader(open(HERE.parent / "data" / "species.csv")))
methods = ["Ours", "Transfer", "Self-training", "Supervised"]
colors = dict(zip(methods, [OURS, GRAY_DARK, GRAY, GRAY_LIGHT]))

c = Canvas(486, 324)
W, H = 90, 40
RISE = SLOPE * W

# a. How it works. Top row: pretraining on unlabeled recordings. Bottom row: detection with few labels.
c.title(0, 0, "a", "How it works")
top, bottom = 14, 110
c.sheet(0, top, W, H, spec, rise=RISE, **show)
c.text(W / 2, top + RISE + H + 14, "Unlabeled recording", align="center")
c.sheet(120, top, W, H, masked, rise=RISE, **show)
c.text(120 + W / 2, top + RISE + H + 14, "Hidden patches", align="center")
enc = c.model(240, top, 70, RISE + H, n=3, end=0.6)
c.text(240 + 35, top + RISE + H + 14, "Encoder", align="center")
c.sheet(340, top, W, H, recon, rise=RISE, **show)
c.text(340 + W / 2, top + RISE + H + 14, "Filled in", align="center")
mid = top + RISE / 2 + H / 2
c.arrow([(W + 6, mid), (116, mid)])
c.arrow([(120 + W + 6, mid), (236, mid)])
c.arrow([(240 + 70 + 6, mid), (336, mid)])
c.arrow([(248, top + RISE + H + 2), (248, bottom - 4)])

clip = slice(*np.searchsorted(time, [0.0, 4.8]))
t0, t1 = time[clip][0], time[clip][-1]
at = c.sheet(0, bottom, W, H, spec[:, clip], rise=RISE, **show)
for start, end in calls:
    if start < t1:
        c.line(*at((start - t0) / (t1 - t0), -0.12), *at((end - t0) / (t1 - t0), -0.12), color=GRAY_DARK, lw=2)
c.text(W / 2, bottom + RISE + H + 14, "Labeled clips", align="center")
det = c.model(240, bottom, 70, RISE + H, n=2, end=0.5)
c.text(240 + 35, bottom + RISE + H + 14, "Detector", align="center")
mid = bottom + RISE / 2 + H / 2
c.arrow([(W + 6, mid), (236, mid)])
c.arrow([(240 + 70 + 6, mid), (390, mid)])
ax = c.axes(414, bottom + 4, 66, 62)
ax.set_xlim(0, 12)
ax.set_ylim(0, 1)
for start, end in calls:
    ax.axvspan(start, end, color=pale(GRAY, 0.3), lw=0)
ax.plot(time, score, color=OURS, lw=0.8)
c.ticks(ax, x=[0, 6, 12], y=[0, 0.5, 1], xlabel="Time (s)", ylabel="Score")

# b. The main result: F1 by number of labeled clips, with the interval of each run.
ax = c.panel(0, 206, 262, 112, "b", "Labels needed", xscale="log", xlim=(8, 1000), xticks=[10, 100, 1000],
             ylim=(0.1, 1.0), yticks=[0.2, 0.5, 0.8], xlabel="Labeled clips", ylabel="F1 score", right=62)
ends = {}
for m in methods:
    r = [x for x in rows if x["method"] == m]
    n = np.array([float(x["labels"]) for x in r])
    f1, lo, hi = (np.array([float(x[k]) for x in r]) for k in ("f1", "low", "high"))
    ax.fill_between(n, lo, hi, color=pale(colors[m]), lw=0)
    ax.plot(n, f1, color=colors[m], lw=1.8 if m == "Ours" else 1.2)
    ends[m] = f1[-1]
c.ends(ax, ends)
ax.axhline(0.831, color=GRAY_DARK, lw=0.5, ls=(0, (3, 2)))
ax.scatter([100], [0.831], s=17, zorder=5, **filled(OURS))
ax.scatter([1000], [0.837], s=17, zorder=5, **filled(GRAY_DARK))
c.label(ax, 100, 0.831, "100", dx=0, dy=-8, align="center")
c.label(ax, 1000, 0.837, "1000", dx=-4, dy=9, align="right")

# c. F1 by species at 100 labeled clips.
names = [s["species"] for s in species]
ax = c.panel(290, 206, 196, 112, "c", "Species at 100 clips", xticks=[0.2, 0.5, 0.8], xlim=(0.1, 1.0),
             yticks=list(enumerate(names)), ylim=(len(names) - 0.5, -0.5), xlabel="F1 score")
ax.tick_params(left=False)
for y, s in enumerate(species):
    vals = [float(s[m]) for m in methods]
    ax.plot([min(vals), max(vals)], [y, y], color=GRAY_LIGHT, lw=0.8, zorder=1)
    for m, v in zip(methods[::-1], vals[::-1]):
        ax.scatter(v, y, s=18, zorder=3, **filled(colors[m]))
c.save(HERE / "with.pdf")
pymupdf.open(HERE / "with.pdf")[0].get_pixmap(dpi=300).save(HERE / "with.png")
