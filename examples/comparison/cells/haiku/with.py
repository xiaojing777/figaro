# Figure 1 of the paper: how the counts are made, how well they agree with the expert, and the main result.
# The sentence: the network counts the cells of a section as the expert does, and old mice have more microglia
# than young mice in every region, while their neurons stay the same.
# a  how it works: mouse (drawing) > stained section (data) > found and typed cells (data) > counts (data)
# b  agreement: the count per photograph by the expert and by the network, with the identity line
# c  the main result: microglia density per region, young and old, every mouse as a dot, the ratio of the means
# d  the control: neuron density per region, young and old, every mouse as a dot, the ratio of the means
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from figaro import DEEP, GRAY, GRAY_DARK, INK, NATURE, OCHRE, OURS, Canvas, filled

HERE = Path(__file__).resolve().parent
d = np.load(HERE.parent / "data/section.npz")
im, found, kind = d["image"].astype(float), d["found"], d["kind"]
crop = (slice(80, 380), slice(180, 540))                       # 360 x 300 pixels, 1 micrometer each

lut = np.ones((found.max() + 1, 3))                            # white floor, neurons gray, microglia in our color
for cell, k in enumerate(kind, start=1):
    lut[cell] = to_rgb(GRAY if k == "neuron" else OURS)
n_neurons, n_microglia = int((kind == "neuron").sum()), int((kind == "microglia").sum())

agree = np.genfromtxt(HERE.parent / "data/agreement.csv", delimiter=",", names=True)
expert, network = agree["expert"], agree["network"]
r = np.corrcoef(expert, network)[0, 1]
error = np.mean(np.abs(network - expert) / expert) * 100

dens = np.genfromtxt(HERE.parent / "data/density.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
regions = ["Cortex", "Hippocampus", "Thalamus", "Cerebellum"]


def group(what, age, region):
    return dens[what][(dens["age"] == age) & (dens["region"] == region)]


c = Canvas(183 / 25.4 * 72, 370, **NATURE)                      # 183 mm, the width of a Nature Methods figure

# a. How it works: the animal, one real section, the cells found in it, and their count.
c.title(0, 0, "a", "How it works")
c.icon(HERE / "icons/mus_musculus_domesticus.svg", 0, 26, w=60, h=60, color=GRAY_DARK)
c.text(30, 92, "Mouse", align="center")
c.arrow([(66, 56), (86, 56)])
photo = c.axes(92, 22, 150, 125, frame=True)
photo.imshow(im[crop], cmap=DEEP, vmin=0, vmax=1, interpolation="bilinear", aspect="auto")
c.text(167, 156, "Stained, photographed section", align="center")
c.line(92, 166, 92 + 41.7, 166, color=INK, lw=1.2)              # 100 micrometers
c.text(138, 166, r"100\,$\mu$m", valign="middle")
c.arrow([(246, 56), (266, 56)])
found_map = c.axes(272, 22, 150, 125, frame=True)
found_map.imshow(lut[found[crop]], interpolation="nearest", aspect="auto")
c.text(347, 156, "Found and typed", align="center")
c.key(272, 160, [(GRAY, "Neurons"), (OURS, "Microglia")])
c.arrow([(428, 56), (446, 56)])
c.table(452, 40, 67, [["Cells", "Count"], ["Neurons", f"{n_neurons}"], ["Microglia", f"{n_microglia}"]], align="lr")
c.text(485, 84, r"0.54\,mm$^2$", align="center")

# b, c, d. Agreement, and the two results.
top = 190
(x0, w), (x1, _), (x2, _) = c.columns(1, 1, 1)

ax = c.panel(x0, top, w, 175, "b", "Agreement", xticks=[0, 150, 300, 450], yticks=[0, 150, 300, 450],
             xlim=(0, 450), ylim=(0, 450), xlabel="Expert (cells)", ylabel="Network (cells)")
ax.plot([0, 450], [0, 450], color=GRAY_DARK, lw=0.5, ls=(0, (3, 2)))
ax.scatter(expert, network, s=9, zorder=3, **filled(OURS))
c.label(ax, 20, 440, f"$r$ = {r:.3f}\nMean error {error:.1f}\\%", valign="top")


def density(x, letter, title, what, xlim, ticks, label):
    ax = c.panel(x, top, w, 175, letter, title, xticks=ticks, yticks=list(enumerate(regions)), xlim=xlim,
                 ylim=(3.5, -0.5), xlabel=label)
    ax.tick_params(left=False)
    for i, region in enumerate(regions):
        young, old = group(what, "young", region), group(what, "old", region)
        c.swarm(ax, young, i - 0.2, color=GRAY, r=1.0)
        c.swarm(ax, old, i + 0.2, color=OCHRE, r=1.0)
        c.label(ax, xlim[1], i, rf"$\times${old.mean() / young.mean():.1f}", align="right")
    return ax


density(x1, "c", "Microglia", "microglia", (0, 180), [0, 50, 100, 150], r"Cells per mm$^2$")
density(x2, "d", "Neurons", "neurons", (0, 3600), [0, 1000, 2000, 3000], r"Cells per mm$^2$")

# the key of the two ages, in the title line of c
ty = top + 2 + c.cap / 2
c.dot(x1 + 100, ty, 2.3, GRAY)
c.text(x1 + 105, ty, "Young", valign="middle")
c.dot(x1 + 131, ty, 2.3, OCHRE)
c.text(x1 + 136, ty, "Old", valign="middle")

c.save(HERE / "with.pdf")
print(f"r={r:.4f} error={error:.2f}% neurons={n_neurons} microglia={n_microglia}")
