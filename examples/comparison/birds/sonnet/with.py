# A detector on an encoder pretrained on unlabeled recordings needs far fewer labels to find bird calls.
# a  how it works: bird (drawing) > spectrogram (data) > hidden patches (data) > encoder (plates) > filled (data)
#                  few labeled clips (data) > same encoder (plates) > small detector (plates) > score in time (data)
# b  the main result: F1 by labeled clips, with the number of clips at which each method reaches F1 = 0.8
# c  by species at 100 clips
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
rows = list(csv.DictReader(open(DATA / "results.csv")))
species = list(csv.DictReader(open(DATA / "species.csv")))
methods = ["Ours", "Transfer", "Self-training", "Supervised"]
colors = [OURS, GRAY_DARK, GRAY, GRAY_LIGHT]

time, freq = d["time"], d["frequency"]
spec, masked, full = (d[k][::-1] for k in ("spectrogram", "masked", "filled"))   # low frequencies at the bottom
cmap = DEEP.copy()
cmap.set_bad("#D9DCE0")                                                          # hidden patches
look = dict(cmap=cmap, vmin=-24, vmax=-9)

c = Canvas(486, 330)


HALF = 650                                                                      # columns, the first 6.5 s


def card(x, y, w, h, image, line=GRAY_DARK):
    c.sheet(x, y, w, h, image, rise=SLOPE * w, line=line, **look)


def crop(call, width=1.6):
    mid = d["calls"][call].mean()
    keep = (time >= mid - width / 2) & (time < mid + width / 2)
    return spec[:, keep]


# a. Row 1 learns from unlabeled recordings, row 2 from a few labeled clips.
c.title(0, 0, "a", "Learning from unlabeled and labeled audio")
c.icon(HERE / "icons" / "nannus_troglodytes.svg", 2, 45, h=24, color=GRAY_DARK)
for i in range(3):                                                               # a stack: many recordings
    part = spec[:, (2 - i) * 300:(2 - i) * 300 + HALF]   # half of the time, so that the calls show
    card(34 + 4 * i, 14 + 2 * (2 - i), 86, 45, part)
c.text(81, 99, "Unlabeled recordings", align="center")
c.arrow([(134, 50), (162, 50)])
c.text(148, 45, "Hide", align="center")
card(166, 16, 90, 45, masked[:, :HALF])
c.text(211, 99, "Hidden patches", align="center")
c.arrow([(261, 50), (281, 50)])
left, right = c.model(286, 17, 34, 66, n=4, end=0.5, color=OURS)
c.text(303, 99, "Encoder", align="center")
c.arrow([(right[0] + 3, 50), (362, 50)])
c.text((right[0] + 362) / 2, 45, "Fill in", align="center")
card(368, 16, 90, 45, full[:, :HALF], line=OURS)
c.text(413, 99, "Filled spectrogram", align="center")

# Row 2
for i, call in enumerate((4, 2, 0)):
    x, y, w = 34 + 26 * i, 130, 34
    card(x + 4, y, w, 30, crop(call))
    start, end = d["calls"][call]                                            # the label: where the call is
    u0, u1 = (0.5 + (t - (start + end) / 2) / 1.6 for t in (start, end))
    c.line(x + 4 + w * u0, y - 3 + SLOPE * w * (1 - u0), x + 4 + w * u1, y - 3 + SLOPE * w * (1 - u1), color=OURS, lw=2)
c.text(81, 185, "Few labeled clips", align="center")
c.arrow([(134, 151), (281, 151)])
l2, r2 = c.model(286, 126, 34, 52, n=4, end=0.5, color=OURS)
c.text(303, 191, "Same encoder", align="center")
c.arrow([(303, 104), (303, 123)])
c.arrow([(r2[0] + 3, 151), (342, 151)])
d1, d2 = c.model(346, 139, 13, 24, n=2, end=0.6, color=OURS)
c.text(352, 191, "Detector", align="center")
c.arrow([(d2[0] + 3, 151), (380, 151)])

ax = c.axes(388, 132, 94, 36)
ax.set_xlim(0, 12)
ax.set_ylim(0, 1.04)
for start, end in d["calls"]:
    ax.axvspan(start, end, color=pale(OURS, 0.18), lw=0)
ax.plot(time, d["score"], color=OURS, lw=1.2)
c.ticks(ax, x=[0, 6, 12], y=[0, 1])
c.text(435, 124, "Score at every moment", align="center")
c.text(435, 191, "Time (s)", align="center")

# b. F1 by number of labeled clips.
TOP = 205
ax = c.panel(0, TOP, 254, 330 - TOP, "b", "F1 by number of labeled clips", xscale="log", xlim=(9, 1100),
             xticks=[10, 25, 50, 100, 250, 500, 1000], yticks=[0.2, 0.4, 0.6, 0.8, 1.0], ylim=(0.1, 1.0),
             xlabel="Labeled clips", ylabel="F1", right=58)
ax.axhline(0.8, color=GRAY_DARK, lw=0.5, ls=(0, (3, 2)))
last, reach = {}, {}
for m, color in zip(methods, colors):
    n, f, lo, hi = (np.array([float(r[k]) for r in rows if r["method"] == m]) for k in ("labels", "f1", "low", "high"))
    ax.fill_between(n, lo, hi, color=pale(color, 0.2), lw=0, zorder=2 if m == "Ours" else 1)
    ax.plot(n, f, color=color, lw=1.8 if m == "Ours" else 1.2, zorder=4 if m == "Ours" else 3)
    last[m] = f[-1]
    reach[m] = float(np.exp(np.interp(0.8, f, np.log(n))))                       # interpolated on the log axis
print(reach)
for m, color in (("Ours", OURS), ("Transfer", GRAY_DARK)):
    ax.plot([reach[m]] * 2, [0.1, 0.8], color=color, lw=0.5, zorder=3)
    ax.scatter(reach[m], 0.8, s=17, zorder=5, **filled(color))
    c.label(ax, reach[m], 0.15, f"{reach[m]:.0f}", dx=3)
c.ends(ax, last)

# c. F1 by species with 100 labeled clips.
files = ["corvus_corax", "pica_pica", "tyto_alba", "upupa_epops", "hirundo_rustica", "alcedo_atthis",
         "erithacus_rubecula", "nannus_troglodytes"]
ax = c.panel(270, TOP, 216, 330 - TOP, "c", "F1 by species, 100 clips", xlim=(0.2, 1.0),
             xticks=[0.2, 0.4, 0.6, 0.8, 1.0], xlabel="F1", ylim=(7.6, -0.6),
             yticks=list(enumerate(r["species"] for r in species)),
             drawings=[HERE / "icons" / f"{f}.svg" for f in files])
ax.tick_params(left=False)
for y, r in enumerate(species):
    values = [float(r[m]) for m in methods]
    ax.plot([min(values), max(values)], [y, y], color=GRAY_LIGHT, lw=0.6, zorder=1)
    for v, color in zip(values[::-1], colors[::-1]):
        ax.scatter(v, y, s=13, zorder=3, **filled(color))

c.save(HERE / "with.pdf")
shutil.copy(HERE / "src" / "with.png", HERE)
