# Old mice have more microglia than young mice in every region, their neurons stay the same, counted by a network.
# a  how it works: mouse (drawing) > brain (Allen atlas) > thin sections, stained (atlas slices) > microscope (drawing)
#    > photograph (data) > network (plates, schematic) > every cell found and typed (data), with an enlarged part
# b  the network's counts agree with the expert's: 80 photographs on the line of equality
# c  main result: microglia per mm2, every mouse, young against old, by region
# d  the control: neurons per mm2, the same way
# Run atlas.py first.
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from figaro import GRAY_DARK, GRAY_LIGHT, GRAY, INK, NATURE, OCHRE, Canvas, filled

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
NEURON = "#3D9BE9"
COLORS = {"neuron": NEURON, "microglia": OCHRE}

z = np.load(DATA / "section.npz")
image, found, kind = z["image"].astype(float), z["found"], z["kind"]
um = float(z["micrometers_per_pixel"])
top = np.percentile(image, 99.3)
H, W = image.shape

# the enlarged part: the window with the most cells of the rarer kind
cw, ch = 210, 121
centers = np.array([np.argwhere(found == i + 1).mean(0) for i in range(len(kind))])


def score(y, x):
    inside = (centers[:, 0] > y + 8) & (centers[:, 0] < y + ch - 8) & (centers[:, 1] > x + 8) & (centers[:, 1] < x + cw - 8)
    return min((kind[inside] == "neuron").sum(), 4 * (kind[inside] == "microglia").sum())




def free(y, x):
    """No cell under the scale bar."""
    return not found[y + ch - 16:y + ch, x:x + 75].any()


# low in the photograph, so that the lines to the enlarged view stay short, and with room for the scale bar
y0, x0 = max(((y, x) for y in range(H // 2, H - ch, 5) for x in range(0, W - cw, 5) if free(y, x)),
             key=lambda p: (score(*p), p[0]))

c = Canvas(519, 424, **NATURE)


def picture(x, y, w, h, crop, outlines, bar, lw):
    ax = c.axes(x, y, w, h, frame=True)
    ys, xs = crop
    ax.imshow(image[crop], cmap="gray", vmin=0, vmax=top, aspect="auto",
              extent=(xs.start, xs.stop, ys.stop, ys.start), interpolation="antialiased")
    if outlines:
        for i, k in enumerate(kind):
            rows, cols = np.nonzero(found == i + 1)
            a, b = max(rows.min() - 2, 0), max(cols.min() - 2, 0)
            mask = np.pad(found[a:rows.max() + 3, b:cols.max() + 3] == i + 1, 1)
            ax.contour(np.arange(mask.shape[1]) + b - 0.5, np.arange(mask.shape[0]) + a - 0.5, mask, [0.5],
                       colors=COLORS[str(k)], linewidths=lw)
    ax.set(xlim=(xs.start, xs.stop), ylim=(ys.stop, ys.start))
    wide = xs.stop - xs.start
    ax.plot([xs.start + 0.04 * wide, xs.start + 0.04 * wide + bar / um], [ys.stop - 0.06 * (ys.stop - ys.start)] * 2,
            color="white", lw=1.6, solid_capstyle="butt")
    return ax


# a ---------------------------------------------------------------------------------------------------------------
c.title(0, 0, "a")
MID = 48
c.icon(HERE / "icons" / "mouse_gray.svg", 16, 4, w=60, h=32, calm=0.2)
c.text(46, 45, "Mouse", "center")
c.arrow([(46, 49), (46, 57)])
c.icon(HERE / "icons" / "brain.png", 16, 59, w=60, h=46, calm=0)
c.text(46, 114, "Brain", "center")
c.arrow([(46, 118), (46, 126)])
sections = np.load(HERE / "atlas.npz")["sections"]
for i, s in enumerate(sections):
    c.sheet(5 + 21 * i, 127, 43, 43 * s.shape[0] / s.shape[1], s, rise=9, line=GRAY_DARK, thick=1)
c.text(46, 181, "Thin sections,\nstained", "center")
c.arrow([(46, 193), (46, 201)])
c.icon(HERE / "icons" / "microscope.svg", 16, 203, w=60, h=33, calm=0.3)
c.text(46, 245, "Microscope", "center")

LEFT, RIGHT, IW, IH, IY, ZY, ZH = 108, 345, 174, 116, 14, 147, 100
c.arrow([(70, 220), (98, 220), (98, IY + IH / 2), (LEFT - 2, IY + IH / 2)])
full = (slice(0, H), slice(0, W))
part = (slice(y0, y0 + ch), slice(x0, x0 + cw))
for x, outlines, name in ((LEFT, False, "Photograph"), (RIGHT, True, "Cells found and typed")):
    c.text(x + IW / 2, 9, name, "center")
    picture(x, IY, IW, IH, full, outlines, 200, 0.45)
    picture(x, ZY, IW, ZH, part, outlines, 50, 0.9)
    small = (x + x0 / W * IW, IY + y0 / H * IH, cw / W * IW, ch / H * IH)
    c.zoom(small, (x, ZY, IW, ZH), color=GRAY, lw=0.5)
c.text(LEFT, ZY + ZH + 9, r"Scale bars, 200 \textmu m (top), 50 \textmu m (bottom)")
for x, color, name in ((RIGHT + 30, NEURON, "Neurons"), (RIGHT + 103, OCHRE, "Microglia")):
    c.line(x, ZY + ZH + 6.5, x + 11, ZY + ZH + 6.5, color=color, lw=1.8)
    c.text(x + 15, ZY + ZH + 9, name)
mid = IY + IH / 2
c.arrow([(LEFT + IW + 2, mid), (LEFT + IW + 9, mid)])
c.model(LEFT + IW + 11, mid - 26, 39, 52, n=4, end=1, color=GRAY)
c.text(LEFT + IW + 31, mid + 40, "Network", "center")
c.arrow([(RIGHT - 11, mid), (RIGHT - 2, mid)])

# b ---------------------------------------------------------------------------------------------------------------
Y, PH = 268, 156
a = pd.read_csv(DATA / "agreement.csv")
ax = c.panel(0, Y, 137, PH, "b", "Cells per photograph", xticks=[0, 200, 400], yticks=[0, 200, 400],
             xlim=(0, 450), ylim=(0, 450), xlabel="Expert", ylabel="Network", foot=22)
ax.plot([0, 450], [0, 450], color=GRAY_DARK, lw=0.5, ls=(0, (3, 2)))
ax.scatter(a.expert, a.network, s=7, zorder=3, **filled(GRAY_DARK, 0.35))
r = np.corrcoef(a.expert, a.network)[0, 1]
c.label(ax, 450, 90, rf"$r = {r:.3f}$", align="right")
c.label(ax, 450, 40, rf"$n = {len(a)}$", align="right")

# c, d ------------------------------------------------------------------------------------------------------------
d = pd.read_csv(DATA / "density.csv")
regions = ["Cortex", "Hippocampus", "Thalamus", "Cerebellum"]
names = [(0, "Cortex"), (1, "Hippo-\ncampus"), (2, "Thalamus"), (3, "Cere-\nbellum")]
AGE = {"young": GRAY_LIGHT, "old": GRAY_DARK}
for x, letter, column, title, ticks, lim in (
        (146, "c", "microglia", r"Microglia per mm\textsuperscript{2}", [0, 50, 100, 150], (0, 150)),
        (336, "d", "neurons", r"Neurons per mm\textsuperscript{2}", [0, 1000, 2000, 3000], (0, 3000))):
    ax = c.panel(x, Y, 183, PH, letter, title, xticks=names, yticks=ticks, xlim=(-0.5, 3.5), ylim=lim, foot=22)
    ax.tick_params(axis="x", length=0)
    for i, region in enumerate(regions):
        for shift, age in ((-0.21, "young"), (0.21, "old")):
            v = d[(d.region == region) & (d.age == age)][column].to_numpy()
            assert len(v) == 10
            c.swarm(ax, v, i + shift, color=AGE[age], r=1.25, upright=True)
            ax.plot([i + shift - 0.15, i + shift + 0.15], [v.mean()] * 2, color=INK, lw=1, zorder=20)
for x, age, name in ((272, "young", "Young"), (304, "old", "Old")):
    c.dot(x, Y + 4.5, 1.8, AGE[age])
    c.text(x + 5, Y + 7, name)

c.save(HERE / "with.pdf")
