"""The worked example: a slice of the chest from few X-ray views, by three textbook methods.

The sentence of the figure: total variation needs 12 views where least squares needs 48. All numbers are computed.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from figaro import GRAY, GRAY_DARK, GRAY_LIGHT, OURS, SLOPE, Canvas, filled, pale  # noqa: E402

d = np.load(HERE / "tomography.npz")
names = ["Back projection", "Least squares", "Total variation"]
colors = [GRAY, GRAY_DARK, OURS]                                      # a color stands for a method, in every panel
crop, gray = (slice(9, 87), slice(1, 95)), dict(cmap="gray", vmin=0, vmax=1)
c = Canvas(486, 172)

# a. The object, its views and the three images. The data themselves are the illustration.
c.title(0, 0, "a", "One slice from 16 views")
c.icon(HERE / "icons" / "lung.svg", 1, 27, h=48)
for i, image in enumerate(d["stack"][::-1]):                          # cards that lie, from the lowest to the highest
    chosen = i == 2
    c.sheet(60, 57 - 10 * i, 58, 17, image[crop] / 255, lean=16, line=OURS if chosen else GRAY_DARK, **gray)
c.arrow([(139, 48), (156, 48)])
c.sheet(162, 17, 46, 45, d["sino"] / d["sino"].max(), rise=SLOPE * 46, **gray)
c.text(186, 85, "16 views", align="center")
W, H, X, LOW = 68, 56, [0, 76, 152], 104
for x, key, name in zip(X, ("fbp", "sirt", "tv"), names):             # what is compared stays flat
    c.axes(x, LOW, W, H, frame=True).imshow(d[key][crop], interpolation="bilinear", aspect="auto", **gray)
    c.text(x + W / 2, LOW + H + 9, name, align="center")
    c.arrow([(186, 94), (x + W / 2, 94), (x + W / 2, LOW - 2)] if x < 152 else [(186, 89), (186, LOW - 2)])

# b. The error of each method over five noise draws. The dashed line carries the message.
views, error = d["views"], d["error"]
ax = c.panel(240, 0, 144, 172, "b", "Error by number of views", xscale="log", yscale="log", xticks=[8, 16, 32, 64],
             xlim=(7.4, 100), yticks=[10, 20, 50, 100], ylim=(9, 112), xlabel="Views", ylabel=r"Error (\%)")
ax.axhline(15, color=GRAY_DARK, lw=0.5, ls=(0, (3, 2)))
for e, color in zip(error, colors):
    ax.fill_between(views, e.min(1), e.max(1), color=pale(color), lw=0)
    ax.plot(views, e.mean(1), color=color, lw=1.8 if color == OURS else 1.2)
c.label(ax, 16, 56, names[0], dx=5, dy=-3)
c.label(ax, 8, 27, names[1], dx=2, dy=-7)
c.label(ax, 8, 12, names[2], dx=2, dy=6)
for n, color in ((12, OURS), (48, GRAY_DARK)):
    ax.scatter(n, 15, s=17, zorder=5, **filled(color))
    c.label(ax, n, 15, str(n), dy=-7, align="center")

# c. The same error for each tissue.
tissue = [str(t) for t in d["tissue"]]
ax = c.panel(396, 0, 90, 172, "c", "Error by tissue", xticks=[0, 40, 80], xlim=(0, 90), xlabel=r"Error (\%)",
             yticks=list(enumerate(tissue)), ylim=(4.5, -0.5))
ax.tick_params(left=False)
for y, row in enumerate(d["by_tissue"].T):
    ax.plot([row.min(), row.max()], [y, y], color=GRAY_LIGHT, lw=0.8, zorder=1)
    for value, color in zip(row, colors):
        ax.scatter(value, y, s=18, zorder=3, **filled(color))
c.save(HERE / "tomography.pdf", ai="--ai" in sys.argv)                # --ai: src/tomography.ai too, on a Mac
