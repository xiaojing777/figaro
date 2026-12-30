import numpy as np
import pandas as pd
from scipy import ndimage, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle, FancyArrowPatch, Polygon, Circle
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"],
    "font.size": 6, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})
W, H = 183, 160  # mm
NEURON, MICRO = "#00C8E6", "#FF3FD0"
AGE = {"young": "#8C8C8C", "old": "#D55E00"}
INK = "#333333"

fig = plt.figure(figsize=(W / 25.4, H / 25.4))


def axes(x, y, w, h):
    """Position in mm, measured from the top left."""
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def label(letter, x, y):
    fig.text(x / W, 1 - y / H, letter, fontsize=8, fontweight="bold", va="top")


# a: workflow
ax = axes(0, 0, W, 29)
ax.set_xlim(0, W)
ax.set_ylim(29, 0)
ax.axis("off")
line = dict(ec=INK, lw=0.6)

# brain, seen from above
ax.add_patch(Ellipse((16, 9), 9, 14, fc="#EAD9D3", **line))
ax.add_patch(Ellipse((16, 17), 8, 5, fc="#DCC5BE", **line))
ax.plot([16, 16], [2.3, 14.3], color=INK, lw=0.5)
# sections
for i in range(4):
    ax.add_patch(Ellipse((48 + 2.6 * i, 8 + 1.4 * i), 11, 9, fc="#EAD9D3", **line))
# stained section
ax.add_patch(Ellipse((87, 11), 18, 14, fc="black", **line))
rng = np.random.default_rng(0)
for px, py in rng.uniform(-1, 1, (90, 2)):
    if px**2 + py**2 < 0.85:
        ax.add_patch(Circle((87 + 8.5 * px, 11 + 6.5 * py), 0.33, fc="#EEEEEE", lw=0))
# microscope
ax.add_patch(Rectangle((117, 17), 14, 2, fc=INK, lw=0))
ax.add_patch(Polygon([(128, 17), (130.5, 17), (129, 4), (126.5, 4)], fc=INK, lw=0))
ax.add_patch(Polygon([(119.5, 2), (122.5, 1), (127, 10), (124, 11.5)], fc="#777777", lw=0))
ax.add_patch(Rectangle((117.5, 13.5), 10, 1.2, fc=INK, lw=0))
# network
layers = [(151, [5, 9, 13, 17]), (158, [7, 11, 15]), (165, [8, 14])]
for (x0, ys0), (x1, ys1) in zip(layers, layers[1:]):
    for y0 in ys0:
        for y1 in ys1:
            ax.plot([x0, x1], [y0, y1], color="#999999", lw=0.35, zorder=1)
for x, ys in layers:
    for i, y in enumerate(ys):
        fc = [NEURON, MICRO][i] if x == 165 else "white"
        ax.add_patch(Circle((x, y), 1.2, fc=fc, zorder=2, **line))

for x0, x1 in [(27, 38), (65, 74), (101, 112), (136, 146)]:
    ax.add_patch(FancyArrowPatch((x0, 11), (x1, 11), arrowstyle="-|>",
                                 mutation_scale=7, color=INK, lw=0.7))
for x, t in [(16, "Mouse brain"), (52, "Thin sections"), (87, "Cell staining"),
             (124, "Microscopy of\nevery section"),
             (158, "Network finds cells:\nneuron or microglia")]:
    ax.text(x, 22, t, ha="center", va="top", fontsize=6.5, linespacing=1.2)
label("a", 1, 1)

# b, c: photograph and network result
d = np.load("../data/section.npz")
img, found, kind = d["image"].astype(float), d["found"], d["kind"]
um = float(d["micrometers_per_pixel"])
ny, nx = img.shape
pw, ph = 88.5, 88.5 * ny / nx


def scalebar(ax):
    n = 100 / um
    ax.add_patch(Rectangle((nx - n - 25, ny - 30), n, 7, fc="white", lw=0))
    ax.text(nx - 25 - n / 2, ny - 37, "100 µm", color="white", ha="center", va="bottom")


for i, (letter, title, x) in enumerate([("b", "Photograph of a stained section", 1),
                                        ("c", "Cells found by the network", 93.5)]):
    ax = axes(x, 34, pw, ph)
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="none")
    ax.axis("off")
    scalebar(ax)
    label(letter, x, 30.3)
    fig.text((x + 3.5) / W, 1 - 30.5 / H, title, fontsize=6.5, va="top")
    if i == 1:
        for cell, box in enumerate(ndimage.find_objects(found), 1):
            r, c = box
            mask = np.pad(found[box] == cell, 1)
            ax.contour(np.arange(c.start - 1, c.stop + 1), np.arange(r.start - 1, r.stop + 1),
                       mask, [0.5], linewidths=0.45,
                       colors=[MICRO if kind[cell - 1] == "microglia" else NEURON])
        ax.set_xlim(-0.5, nx - 0.5)
        ax.set_ylim(ny - 0.5, -0.5)
handles = [Line2D([], [], marker="o", ls="", mfc="none", mec=col, ms=4,
                  label=f"{name} (n = {(kind == key).sum()})")
           for key, name, col in [("neuron", "Neurons", NEURON),
                                  ("microglia", "Microglia", MICRO)]]
fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(182.5 / W, 1 - 29.3 / H),
           ncol=2, frameon=False, handletextpad=0.2, columnspacing=0.8, borderaxespad=0)

# d, e: agreement with expert
a = pd.read_csv("../data/agreement.csv")
diff = a.network - a.expert
r = stats.pearsonr(a.expert, a.network).statistic
bias, sd = diff.mean(), diff.std()
dot = dict(s=7, fc=INK, ec="none", alpha=0.6)
y0 = 99

ax = axes(11, y0, 30, 21)
ax.plot([0, 450], [0, 450], color="#999999", lw=0.6, ls="--")
ax.scatter(a.expert, a.network, **dot)
ax.set(xlim=(0, 450), ylim=(0, 450), xticks=[0, 200, 400], yticks=[0, 200, 400],
       xlabel="Expert (cells per photograph)", ylabel="Network count")
ax.text(0.04, 0.98, f"r = {r:.3f}\nn = {len(a)} photographs", transform=ax.transAxes, va="top")
label("d", 1, y0 - 4)

ax = axes(11, y0 + 33, 30, 19)
mean = (a.expert + a.network) / 2
ax.scatter(mean, diff, **dot)
for v, ls in [(bias, "-"), (bias - 1.96 * sd, "--"), (bias + 1.96 * sd, "--")]:
    ax.axhline(v, color="#999999", lw=0.6, ls=ls)
    ax.text(460, v, f"{v:.1f}".replace("-", "−"), va="center", fontsize=5.5)
lim = np.ceil(diff.abs().max() / 10) * 10 + 5
ax.set(xlim=(0, 450), ylim=(-lim, lim), xticks=[0, 200, 400], yticks=[-20, 0, 20],
       xlabel="Mean of both counts", ylabel="Network − expert")
label("e", 1, y0 + 29.5)

# f, g: densities by age and region
df = pd.read_csv("../data/density.csv")
regions = list(df.region.unique())
tests = []
for col in ["microglia", "neurons"]:
    for reg in regions:
        g = df[df.region == reg]
        y, o = g[g.age == "young"][col], g[g.age == "old"][col]
        res = stats.ttest_ind(o, y, equal_var=False)
        ci = res.confidence_interval()
        tests.append(dict(cell=col, region=reg, n_young=len(y), n_old=len(o),
                          young_mean=y.mean(), old_mean=o.mean(),
                          change_percent=100 * (o.mean() / y.mean() - 1),
                          ci_low_percent=100 * ci.low / y.mean(),
                          ci_high_percent=100 * ci.high / y.mean(), p=res.pvalue))
tests = pd.DataFrame(tests)
# Holm correction over all eight comparisons
order = np.argsort(tests.p.values)
adj = np.maximum.accumulate(tests.p.values[order] * np.arange(len(tests), 0, -1))
tests.loc[order, "p_holm"] = np.minimum(adj, 1)
tests.to_csv("figure1_statistics.csv", index=False, float_format="%.4g")


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "NS"


for letter, col, title, top, yy, h in [
        ("f", "microglia", "Microglia per mm²", 150, y0, 22),
        ("g", "neurons", "Neurons per mm²", 3200, y0 + 29, 22)]:
    ax = axes(63, yy, 118, h)
    for i, reg in enumerate(regions):
        peak = df[df.region == reg][col].max()
        for age, off in [("young", -0.19), ("old", 0.19)]:
            v = df[(df.region == reg) & (df.age == age)][col].values
            jitter = np.linspace(-0.09, 0.09, len(v))[rng.permutation(len(v))]
            ax.scatter(i + off + jitter, v, s=7, fc=AGE[age], ec="none", alpha=0.85)
            ax.errorbar(i + off, v.mean(), v.std(ddof=1), color="black", lw=0.6, capsize=1.5,
                        capthick=0.6, zorder=3)
            ax.plot([i + off - 0.13, i + off + 0.13], [v.mean()] * 2, color="black", lw=1, zorder=3)
        t = tests[(tests.cell == col) & (tests.region == reg)].iloc[0]
        yb = peak + 0.05 * top
        ax.plot([i - 0.19, i - 0.19, i + 0.19, i + 0.19],
                [yb, yb + 0.025 * top, yb + 0.025 * top, yb], color="black", lw=0.5)
        ax.text(i, yb + 0.035 * top, f"{stars(t.p_holm)}  {t.change_percent:+.0f}%".replace("-", "−"),
                ha="center", va="bottom", fontsize=5.5)
    ax.set(xlim=(-0.5, len(regions) - 0.5), ylim=(0, top), xticks=range(len(regions)))
    ax.set_xticklabels(regions)
    ax.set_ylabel(title)
    label(letter, 52, yy - 4)
fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc=c, mec="none", ms=3.5,
                           label=f"{k.capitalize()} (n = {df[df.age == k].mouse.nunique()} mice)")
                    for k, c in AGE.items()],
           loc="upper right", bbox_to_anchor=(181 / W, 1 - (y0 - 5) / H), ncol=2,
           frameon=False, handletextpad=0.2, borderaxespad=0)

fig.savefig("without.pdf", dpi=600)
fig.savefig("without.png", dpi=600)
print(tests.to_string())
print(r, bias, bias - 1.96 * sd, bias + 1.96 * sd)
