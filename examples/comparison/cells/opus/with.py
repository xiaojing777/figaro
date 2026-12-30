"""Figure 1. Counting every cell in sections of the mouse brain shows that microglia, not neurons, increase with age.

a  how it works: mouse (drawing) > brain (computed from the Allen atlas) > sections (atlas) > microscope (drawing)
   > photograph (data) > network (plates) > cells found, neurons and microglia (data), both enlarged below
b  the network agrees with the expert: counts of 80 photographs around the line of equality
c  the main result: microglia per area, young and old mice, in every region, one dot per mouse
d  the control: neurons per area, the same mice and regions, no change
"""
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from skimage.measure import find_contours
from matplotlib.collections import PolyCollection
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from figaro import GRAY, GRAY_DARK, INK, NATURE, OCHRE, OURS, SLOPE, Canvas, dark, filled, pale

d = np.load("../data/section.npz")
image, found, kind, um = d["image"].astype(float), d["found"], d["kind"], float(d["micrometers_per_pixel"])
agree = list(csv.DictReader(open("../data/agreement.csv")))
density = list(csv.DictReader(open("../data/density.csv")))
atlas = np.load("sections.npz")["image"]
COLOR = {"neuron": OCHRE, "microglia": OURS}                          # a color stands for a kind of cell, in every panel

shapes = []                                                           # the outline of every cell that the network found
for i, box in enumerate(nd.find_objects(found), 1):
    y, x = box[0].start - 3, box[1].start - 3
    mask = np.pad(found[box] == i, 3).astype(float)
    line = max(find_contours(nd.gaussian_filter(mask, 0.6), 0.5), key=len)
    shapes.append((line[:, ::-1] + (x, y), COLOR[str(kind[i - 1])]))

H = 372
c = Canvas(519, H, **NATURE)

# a. The method, from the mouse to the cells.
c.title(0, 0, "a", "From the brain to the cells")
LOW = 184                                                    # the baseline of the names below
c.icon("icons/mouse_thin.svg", 0, 20, w=68, calm=0.2)
c.arrow([(34, 80), (34, 110)])
c.icon("brain.png", 0, 116, w=68, calm=0.1)
c.text(34, LOW, "Brain", align="center")
c.arrow([(71, 139), (84, 139)])
for i, s in enumerate(atlas[:4]):                                     # from the front of the brain, on the left, to the back
    c.sheet(87 + 16 * i, 112, 50, 38, np.clip(s, 0, 1), rise=SLOPE * 50, cmap="gray", vmin=0, vmax=1,
            line=OURS if i == 3 else GRAY_DARK)
c.text(136, LOW, "Stained sections", align="center")
c.icon("icons/microscope.svg", 116, 24, h=58, calm=0.2)
c.arrow([(136, 108), (136, 86)])
c.arrow([(160, 55), (194, 55)])

WIDE = 134
PX, MX, TOP = 200, 519 - WIDE, 17
TALL = WIDE * 600 / 900
CROP = (140, 480, 270, 118)                                           # x, y, width, height in pixels
ZT = TOP + TALL + 9
ZH = WIDE * CROP[3] / CROP[2]
for x, cells in ((PX, False), (MX, True)):
    for y, h, (u, v, uw, vh) in ((TOP, TALL, (0, 0, 900, 600)), (ZT, ZH, CROP)):
        ax = c.axes(x, y, WIDE, h, frame=True)
        if cells:
            ax.add_collection(PolyCollection([p for p, _ in shapes], facecolors=[k for _, k in shapes],
                                             edgecolors=[dark(k) for _, k in shapes], linewidths=0.2 if uw == 900 else 0.45))
        else:
            ax.imshow(image, cmap="gray", vmin=0, vmax=0.95, interpolation="bilinear", aspect="auto")
        ax.set_xlim(u, u + uw), ax.set_ylim(v + vh, v)
    k = WIDE / 900
    c.zoom((x + CROP[0] * k, TOP + CROP[1] * k, CROP[2] * k, CROP[3] * k), (x, ZT, WIDE, ZH))
c.text(PX, LOW, "Photograph")
c.line(PX + WIDE - 50 * WIDE / CROP[2] / um, LOW - 6, PX + WIDE, LOW - 6, lw=1.2)
c.text(PX + WIDE - 28, LOW, r"50 \textmu m", align="right")
left, right_ = c.model(PX + WIDE + 9, TOP + 14, 33, TALL - 28, n=4, end=0.5, color=GRAY_DARK)
c.arrow([(PX + WIDE + 2, left[1]), (left[0] - 1, left[1])])
c.arrow([(right_[0] + 1, right_[1]), (MX - 2, right_[1])])
c.text(PX + WIDE + 25.5, TOP + TALL + 6, "Network", align="center")
for x, k, name in ((MX + 4, "neuron", "Neurons"), (MX + 50, "microglia", "Microglia")):
    c.dot(x, LOW - 2.5, r=2.2, fill=COLOR[k], line=dark(COLOR[k]))
    c.text(x + 5, LOW, name)

# b. The counts of the network against those of the expert.
Y, HB = 200, H - 200
e, n = (np.array([float(r[k]) for r in agree]) for k in ("expert", "network"))
ax = c.panel(0, Y, 150, HB, "b", "Agreement with an expert", xticks=[0, 150, 300, 450], yticks=[0, 150, 300, 450],
             xlim=(0, 450), ylim=(0, 450), xlabel="Cells by the expert", ylabel="Cells by the network")
ax.plot([0, 450], [0, 450], color=GRAY_DARK, lw=0.5, ls=(0, (3, 2)), zorder=1)
ax.scatter(e, n, s=11, zorder=3, **filled(GRAY))
c.label(ax, 330, 330, "Equal", dx=8, dy=12)

# c, d. Cells per area by region, young beside old, with the mean of each group.
regions = ["Cortex", "Hippocampus", "Thalamus", "Cerebellum"]
for x, wide, letter, what, top, ticks in ((160, 194, "c", "microglia", (22, 132), [40, 80, 120]),
                                          (370, 149, "d", "neurons", (900, 2750), [1000, 1500, 2000, 2500])):
    color = COLOR[what.removesuffix("s")]
    ax = c.panel(x, Y, wide, HB, letter, what.capitalize() + " by region", xticks=ticks, xlim=top, ylim=(3.5, -0.5),
                 yticks=list(enumerate(regions)) if letter == "c" else [],
                 xlabel=what.capitalize() + r" per mm\textsuperscript{2}")
    ax.tick_params(axis="y", length=0)
    for i, region in enumerate(regions):
        for age, side, tone in (("young", -0.2, pale(color, 0.35)), ("old", 0.2, color)):
            v = np.array([float(r[what]) for r in density if r["region"] == region and r["age"] == age])
            assert len(v) == 10
            c.swarm(ax, v, i + side, color=tone, r=1.3)
            ax.plot([v.mean()] * 2, [i + side - 0.19, i + side + 0.19], color=INK, lw=1, zorder=6)
    if letter == "c":
        c.label(ax, 45.5, -0.2, "Young", align="right")
        c.label(ax, 98, 0.2, "Old")
c.save("with.pdf", dpi=600)
shutil.copy("src/with.png", "with.png")
