# An encoder that learned from unlabeled recordings lets a small detector reach with 100 labeled clips
# the F1 for which the next best method needs 500.
# a  how it works: bird (drawing) > unlabeled recordings (data) > parts hidden (data) > encoder (plates) > filled in,
#    next to the original (data); labeled clips (data) > the same encoder > detector (plate) > score (data)
# b  the main result: F1 by number of labeled clips, with the line from 100 clips (ours) to 500 (transfer)
# c  a comparison: F1 by species with 100 labeled clips, ours is best for all, most for the hard ones
import csv
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from figaro import DEEP, GRAY, GRAY_DARK, GRAY_LIGHT, OURS, SLOPE, Canvas, filled, pale

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
d = np.load(DATA / "example.npz")
t, f = d["time"], d["frequency"]
look = dict(cmap=DEEP, vmin=-28, vmax=-2)
color = {"Ours": OURS, "Transfer": GRAY_DARK, "Self-training": GRAY, "Supervised": GRAY_LIGHT}


def cut(key, start, end):
    """A part of the recording, with high frequencies at the top."""
    return d[key][::-1, (t >= start) & (t < end)]


c = Canvas(486, 306, size=7.5, preamble=r"\usepackage{times,amsmath,amssymb}")

# a. Upper lane: learning without labels. Lower lane: learning from a few labels. The arrow down is the trained encoder.
c.title(0, 0, "a", "Learning from unlabeled recordings, then from a few labeled clips")
c.icon(HERE / "icons" / "nannus_troglodytes.svg", 0, 36, h=42, color=GRAY_DARK)
W, H = 74, 40
R = SLOPE * W
for i, start in enumerate((8, 4, 0)):
    c.sheet(50 + 9 * i, 20, 56, H + R - SLOPE * 56, cut("spectrogram", start, start + 4), rise=SLOPE * 56, **look)
c.text(87, 95, "Unlabeled recordings", align="center")
c.arrow([(127, 51), (138, 51)])
c.sheet(143, 20, W, H, cut("masked", 0, 4), rise=R, **look)
c.text(180, 95, "Parts hidden", align="center")
c.arrow([(220, 51), (231, 51)])
for y, below in ((25, 95), (106, 173)):
    c.model(236, y, 66, 52, n=4, end=0.55)
    c.text(269, below, "Encoder", align="center")
c.arrow([(269, 98), (269, 107.5)])
c.arrow([(305, 51), (318, 51)])
c.sheet(323, 20, W, H, cut("filled", 0, 4), rise=R, **look)
c.text(360, 95, "Filled in", align="center")
c.sheet(409, 20, W, H, cut("spectrogram", 0, 4), rise=R, **look)
c.text(446, 95, "Original", align="center")

calls = d["calls"]
w = 62
for i, (a, b) in enumerate(calls[:3]):
    start = (a + b) / 2 - 0.8
    at = c.sheet(2 + 72 * i, 106, w, 34, cut("spectrogram", start, start + 1.6), rise=SLOPE * w, **look)
    (x0, y0), (x1, y1) = at((a - start) / 1.6, 1), at((b - start) / 1.6, 1)
    c.line(x0, y0 + 4, x1, y1 + 4, color=OURS, lw=1.8)
c.text(105, 173, "Labeled clips", align="center")
c.arrow([(214, 132), (231, 132)])
c.arrow([(305, 132), (318, 132)])
c.model(322, 114, 17, 36, n=1)
c.text(331, 173, "Detector", align="center")
c.arrow([(343, 132), (354, 132)])
X, WO = 372, 113
c.axes(X, 106, WO, 27, frame=True).imshow(d["spectrogram"][::-1], aspect="auto", interpolation="bilinear", **look)
ax = c.axes(X, 137, WO, 23)
ax.set(xlim=(0, 12), ylim=(0, 1.08))
ax.fill_between(t, d["score"], color=pale(OURS), lw=0)
ax.plot(t, d["score"], color=OURS, lw=1)
c.ticks(ax, y=[0, 1])
c.text(X + WO / 2, 173, "Score for every moment", align="center")

# b. F1 by number of labeled clips
TOP, HIGH = 186, 120
rows = list(csv.DictReader(open(DATA / "results.csv")))
ax = c.panel(0, TOP, 246, HIGH, "b", "F1 by number of labeled clips", xscale="log", xlim=(9, 1080), ylim=(0.1, 0.95),
             xticks=[10, 25, 50, 100, 250, 500, 1000], yticks=[0.2, 0.4, 0.6, 0.8], xlabel="Labeled clips", ylabel="F1",
             right=44)
end = {}
for m in reversed(color):
    n, y, lo, hi = np.array([[float(r[k]) for k in ("labels", "f1", "low", "high")] for r in rows if r["method"] == m]).T
    ax.fill_between(n, lo, hi, color=pale(color[m], 0.22), lw=0)
    ax.plot(n, y, color=color[m], lw=1.8 if m == "Ours" else 1.2)
    end[m] = y[-1]
ax.plot([100, 500], [0.831, 0.831], color=GRAY_DARK, lw=0.5, ls=(0, (3, 2)))
for n, y, m in ((100, 0.831, "Ours"), (500, 0.836, "Transfer")):
    ax.plot([n, n], [0.1, y], color=GRAY_DARK, lw=0.5, ls=(0, (3, 2)))
for n, y, m in ((100, 0.831, "Ours"), (500, 0.836, "Transfer")):
    ax.scatter(n, y, s=17, zorder=5, **filled(color[m]))
c.ends(ax, {m: end[m] for m in color})

# c. F1 by species with 100 labeled clips
rows = list(csv.DictReader(open(DATA / "species.csv")))
birds = ["corvus_corax", "pica_pica", "tyto_alba", "upupa_epops", "hirundo_rustica", "alcedo_atthis",
         "erithacus_rubecula", "nannus_troglodytes"]
ax = c.panel(266, TOP, 220, HIGH, "c", "F1 by species, 100 labeled clips", xticks=[0.2, 0.4, 0.6, 0.8, 1],
             xlim=(0.2, 1), xlabel="F1", yticks=[(i, r["species"]) for i, r in enumerate(rows)], ylim=(7.5, -0.5),
             drawings=[HERE / "icons" / f"{b}.svg" for b in birds])
ax.tick_params(left=False)
for i, r in enumerate(rows):
    v = {m: float(r[m]) for m in color}
    ax.plot([min(v.values()), max(v.values())], [i, i], color=GRAY_LIGHT, lw=0.8, zorder=1)
    for m in color:
        ax.scatter(v[m], i, s=17, zorder=3, **filled(color[m]))

c.save(HERE / "with.pdf")
shutil.copy(HERE / "src" / "with.png", HERE)
