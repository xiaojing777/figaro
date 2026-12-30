"""Figures in three layers. matplotlib draws the data and the shapes, LaTeX sets every word in the fonts of the paper,
and Adobe Illustrator, if you have it, keeps a copy that can be edited by hand.

    from figaro import Canvas, OURS, GRAY

    c = Canvas(486, 140)                                     # the text width of an ICML paper, in points (1/72 in)
    ax = c.panel(0, 0, 230, 140, "a", "Error by budget", xticks=[0, 50, 100], yticks=[0, 5, 10],
                 xlabel="Labels", ylabel=r"Error (\\%)", right=36)
    ax.plot(n, ours, color=OURS, lw=1.8)
    ax.plot(n, random, color=GRAY, lw=1.2)
    c.ends(ax, {"Ours": ours[-1], "Random": random[-1]})     # names next to the curves instead of a legend
    c.save("figures/fig1.pdf")

Every length is in points. The origin is the top left corner of the page and y grows downwards. Words are LaTeX.
Copy the files of this folder next to the figure scripts of a paper, so that its figures can always be rebuilt.
"""
from __future__ import annotations

import colorsys
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pymupdf  # noqa: E402
from matplotlib.collections import PathCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb  # noqa: E402
from matplotlib.container import BarContainer  # noqa: E402
from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as Curve  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent))
from illustrator import export, plain  # noqa: E402

# One color, one meaning, the same in every figure and table of a paper.
INK, SOFT_INK = "#1A1A1A", "#4A5058"                                               # words and axes, arrows
OURS, OURS_MID, OURS_PALE = "#1F5AA0", "#7FA9D8", "#EDF3FA"                        # the method of the paper
GRAY_DARK, GRAY, GRAY_LIGHT, GRAY_PALE = "#5C636B", "#959CA5", "#CBD0D6", "#F1F3F5"  # everything it is compared with
GOOD, GOOD_MID, BAD, BAD_MID = "#1B8A6B", "#74C0A8", "#C2443A", "#DF9188"          # pass and fail, nothing else
OCHRE, PLUM = "#D39A35", "#7A5AA6"                                                 # a further meaning, if there is one
# Maps: BLUES for matrices and densities on white, DEEP for signals on a dark floor, such as spectrograms or microscopy
BLUES = LinearSegmentedColormap.from_list("blues", ["#F6F9FC", "#D3E2F2", "#93B8DF", "#3F7BBD", "#123F78"])
DEEP = LinearSegmentedColormap.from_list("deep", ["#0B1629", "#1B3A68", "#5B8EC6", "#EFDDAF", "#FFFCF0"])
for m in (BLUES, DEEP):
    m.set_bad("#E4E8EC")                                                           # missing values
EDGE = 0.45                                                                        # outline of a filled mark
SLOPE = 0.3                                                                        # of everything that stands in space

STYLE = {
    "axes.linewidth": 0.55, "xtick.major.width": 0.55, "ytick.major.width": 0.55, "xtick.major.size": 1.8,
    "ytick.major.size": 1.8, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.facecolor": "none",
    "figure.facecolor": "none", "savefig.facecolor": "none", "lines.scale_dashes": False,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "axes.grid": False, "hatch.linewidth": 0.4,
}
# Canvas(519, 200, **NATURE): Helvetica at 7 pt, and 8 pt bold letters without parentheses
NATURE = dict(size=7, letter=r"{\fontsize{8}{8}\selectfont\textbf{%s}}\,", ai_font="Helvetica",
              preamble=r"\usepackage{amsmath,amssymb,helvet,sansmath}\renewcommand{\familydefault}{\sfdefault}"
                       r"\DeclareSymbolFont{signs}{TS1}{phv}{m}{n}\DeclareMathSymbol{-}{\mathbin}{signs}{61}\sansmath")


def dark(color, f=0.62):
    """The outline of a fill: the same hue, darker."""
    h, lum, s = colorsys.rgb_to_hls(*to_rgb(color))
    return to_hex(colorsys.hls_to_rgb(h, lum * f, min(1.0, s * 1.05)))


def pale(color, f=0.3):
    """The color at strength f on white. Opaque, so nothing shines through and no viewer changes it."""
    return to_hex([1 - f * (1 - v) for v in to_rgb(color)])


def filled(color, lw=EDGE):
    """The look of a filled mark, for ax.bar(..., **filled(OURS)) or ax.scatter(..., **filled(GRAY))."""
    return dict(facecolor=color, edgecolor=dark(color), linewidth=lw)


def spread(y, gap):
    """Positions as close to y as they can be with at least `gap` between neighbors."""
    y = np.asarray(y, float)
    order, blocks = np.argsort(y), []
    for v in y[order]:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-1][0] / blocks[-1][1] - blocks[-2][0] / blocks[-2][1] \
                < gap * (blocks[-1][1] + blocks[-2][1]) / 2:
            s, n = blocks.pop()
            blocks[-1] = [blocks[-1][0] + s, blocks[-1][1] + n]
    out = np.empty_like(y)
    out[order] = np.concatenate([s / n + gap * (np.arange(n) - (n - 1) / 2) for s, n in blocks])
    return out


def beeswarm(v, d):
    """Offsets that keep dots of diameter d at the positions v from covering each other."""
    v, out, done = np.asarray(v, float), np.zeros(len(v)), []
    for i in np.argsort(v, kind="stable"):
        near = [j for j in done if v[i] - v[j] < d]
        reach = [np.sqrt(max(d * d - (v[i] - v[j]) ** 2, 0)) for j in near]
        tries = sorted([0.0, *(out[j] + s * r for j, r in zip(near, reach) for s in (1, -1))], key=abs)
        out[i] = next(t for t in tries if all(abs(t - out[j]) >= r - 1e-6 for j, r in zip(near, reach)))
        done.append(i)
    return out


class Canvas:
    """One figure at its printed size. Never scale it in the paper: a word of 7.5 pt here is 7.5 pt on the page."""

    def __init__(self, width, height, size=7.5, preamble=r"\usepackage{times,amsmath,amssymb}",
                 letter=r"\textbf{(%s)}", engine="pdflatex", ai_font="TimesNewRomanPS"):
        """size: the one size of all words. preamble: the font packages and the macros of the paper.
        letter: how the letter of a panel is set."""
        plt.rcParams.update(STYLE)
        self.W, self.H, self.size, self.preamble, self.letter = width, height, size, preamble, letter
        self.engine, self.ai_font = engine, ai_font
        self.lead, self.cap = 1.17 * size, 0.66 * size                  # distance of two lines, height of a capital
        self.fig = plt.figure(figsize=(width / 72, height / 72))
        self.behind, self.front = self._page(-10), self._page(10)
        self.words, self.icons, self.later = [], [], []
        self.plots, self.rows, self.tight, self.askew = [], {}, [], []
        self.metrics = "helv" if re.search("helvet|arial|sfdefault", preamble, re.I) else "tiro"

    def _page(self, z):
        ax = self.fig.add_axes([0, 0, 1, 1], zorder=z)
        ax.set(xlim=(0, self.W), ylim=(self.H, 0))
        ax.axis("off")
        return ax

    # plots ----------------------------------------------------------------------------------------------------------
    def columns(self, *shares, gap=16):
        """Left edge and width of panels side by side, with widths in these shares."""
        w = [(self.W - gap * (len(shares) - 1)) * s / sum(shares) for s in shares]
        return [(sum(w[:i]) + gap * i, w[i]) for i in range(len(w))]

    def axes(self, x, y, w, h, frame=False):
        """Bare matplotlib axes. Plots have a left and a bottom line. frame=True closes the box, for images and maps."""
        ax = self.fig.add_axes([x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H])
        ax.spines[["top", "right"]].set_visible(frame)
        ax.set(xticks=[], yticks=[])
        self.plots.append(ax)
        return ax

    def panel(self, x, y, w, h, letter=None, title="", xticks=(), yticks=(), xlabel=None, ylabel=None, xlim=None,
              ylim=None, xscale="linear", yscale="linear", right=0, foot=None, frame=False, drawings=()):
        """A plot with all its words inside the box x, y, w, h. The panel letter and the y label start at x, so panels
        line up, and panels of one height share their top and bottom lines. right: room for names of curves.
        foot: room below the axes, about 11 if no panel of the row has an x label. Ticks are values or (value, label)
        pairs. drawings: a file for each y tick, such as the silhouettes of the species that are the rows of the plot."""
        s = self.size
        xticks, yticks = self._pairs(xticks), self._pairs(yticks)
        left = (self.cap + self._rise(ylabel) + 0.55 * s if ylabel else 0) + 0.5 * s
        left += max([self._width(t) for _, t in yticks] or [0])
        left += 2.6 * s if drawings else 0
        top, foot = 2.2 * s if letter or title else self.cap, 2.75 * s if foot is None else foot
        if letter or title:
            self.title(x, y, letter, title)
        lims = []
        for ticks, lim, scale in ((xticks, xlim, xscale), (yticks, ylim, yscale)):
            v = [t for t, _ in ticks]
            if lim is None and v:
                lim = (min(v), max(v)) if scale == "log" else (min(v) - 0.03 * np.ptp(v), max(v) + 0.03 * np.ptp(v))
            lims.append(lim)
        if xticks and lims[0]:                                          # the last tick label stays inside the box
            a, b, last = (np.log(t) if xscale == "log" else t for t in (*lims[0], xticks[-1][0]))
            right = max(right, self._width(xticks[-1][1]) / 2 - (b - last) / (b - a) * (w - left))
        ax = self.axes(x + left, y + top, w - left - right - 1, h - top - foot, frame)
        ax.set(xscale=xscale, yscale=yscale)
        ax.set(**{k: v for k, v in zip(("xlim", "ylim"), lims) if v is not None})
        self.ticks(ax, xticks, yticks, xlabel, ylabel, x + 0.3, drawings)
        return ax

    def ticks(self, ax, x=(), y=(), xlabel=None, ylabel=None, ylabel_x=None, drawings=()):
        """Ticks and axis labels of any axes. ylabel_x: where the capitals of the y label start. drawings: see panel."""
        x, y, s = self._pairs(x), self._pairs(y), self.size
        ax.set(xticks=[v for v, _ in x], yticks=[v for v, _ in y])
        ax.minorticks_off()

        def place():
            x0, y0, x1, y1 = self._box(ax)
            for v, t in x:
                self.text(self.at(ax, v, None)[0], y1 + 0.47 * s, t, "center", "top")
            rows, room = [self.at(ax, None, v)[1] for v, _ in y], 2.6 * s if drawings else 0
            for m, (_, t) in zip(rows, y):
                self.text(x0 - 0.47 * s - room, m, t, "right", "middle")
            for m, file in zip(rows, drawings):
                h = min([2 * s, *(0.88 * np.abs(np.diff(rows)))])
                self.icon(file, x0 - room, m - h / 2, 2 * s, h, color=GRAY_DARK)
            if xlabel:
                self.text((x0 + x1) / 2, y1 + 1.65 * s, xlabel, "center", "top")
            if ylabel:
                wide = max([self._width(t) for _, t in y] or [0])
                self.text(x0 - s - room - wide - self.cap - self._rise(ylabel) if ylabel_x is None else ylabel_x,
                          (y0 + y1) / 2, ylabel, rotate=True)
        self.later.append(place)

    def ends(self, ax, names, gap=4, x=None):
        """The names of the curves at their right ends. names: {name: last y value}. Names that would touch move apart,
        and then all of them get a thin line to their curve. x: where the curves end, if they are not lines of the axes."""
        def tip(v):
            curves = [np.asarray(one.get_xydata(), float) for one in ax.lines]
            last = [p[-1, 0] for p in curves if len(p) > 1 and np.isclose(p[-1, 1], v)]
            return x if x is not None else max(last) if last else ax.get_xlim()[1]

        def place():
            y = np.array([self.at(ax, None, v)[1] for v in names.values()])
            xs = [self.at(ax, tip(v), None)[0] for v in names.values()]
            to, x0 = spread(y, self.lead), max(xs)
            moved = np.abs(to - y).max() > 1.5
            for name, x1, a, b in zip(names, xs, y, to):
                if moved:
                    self.line(x1 + 3, a, x0 + gap + 6, b, color=INK, lw=0.4)
                self.text(x0 + gap + (8 if moved else 0), b, name, valign="middle")
        self.later.append(place)

    def label(self, ax, u, v, s, dx=0, dy=0, align="left", valign="middle", **kw):
        """A word at the data point (u, v), moved by dx and dy points."""
        def place():
            x, y = self.at(ax, u, v)
            self.text(x + dx, y + dy, s, align, valign, **kw)
        self.later.append(place)

    def swarm(self, ax, values, row, color=OURS, r=1.7, upright=False):
        """Every value as a dot, side by side where they would cover each other, on the line y = row of the axes, or on
        x = row with upright=True. Swarms on neighboring lines stay apart."""
        rows = self.rows.setdefault((ax, upright), set())
        rows.add(row)

        def place():
            i = 0 if upright else 1                                     # the direction across the swarm
            on = {q: self.at(ax, *((q, None) if upright else (None, q)))[i] for q in rows}
            v = np.array([self.at(ax, *((None, v) if upright else (v, None)))[1 - i] for v in values])
            off = beeswarm(v, 2 * r + EDGE)
            room = min([abs(on[q] - on[row]) / 2 - r - EDGE for q in rows if q != row] or [np.inf])
            need = np.abs(off).max(initial=0)
            if need > 1.6 * max(room, 0.1):
                self.tight.append([2 * (v + r + EDGE) for v in (room, need)])
            off *= min(1, max(room, 0) / max(need, 1e-9))
            for a, b in zip(v, off):
                self.dot(*((on[row] + b, a) if upright else (a, on[row] + b)), r, color)
        self.later.append(place)

    # words ----------------------------------------------------------------------------------------------------------
    def text(self, x, y, s, align="left", valign="base", rotate=False, color=INK):
        """A label in LaTeX, "\\n" starts a new line. align: left, center or right of x. valign: y is the baseline
        (base), the middle or the top of the capitals. rotate=True reads upwards, its capitals start at x and its
        middle is at y."""
        lines = s.split("\n")
        y -= (len(lines) - 1) * self.lead / 2 if valign == "middle" else 0
        for i, one in enumerate(lines):
            if rotate:
                self.words.append((x + i * self.lead, y, one, "center", "top", True, color))
            else:
                self.words.append((x, y + i * self.lead, one, align, valign, False, color))

    def title(self, x, y, letter, s=""):
        """The bold letter and the short name of a panel whose top left corner is (x, y)."""
        self.text(x, y + 2 + self.cap, (self.letter % letter + "~" if letter else "") + s)

    def key(self, x, y, items, step=None):
        """A key, one line for each (color, name), for what cannot be labeled in place. (x, y) is its top left corner."""
        for i, (color, name) in enumerate(items):
            m = y + i * (step or 1.35 * self.size) + 0.4 * self.size
            self.rect(x, m - 0.38 * self.size, 0.85 * self.size, 0.76 * self.size, color, dark(color))
            self.text(x + 1.25 * self.size, m, name, valign="middle")

    def table(self, x, y, w, rows, align=None, ours=None):
        """A small ruled table of width w, for the numbers that belong to a plot. rows: lists of words, the first is the
        heading. align: a letter for each column, such as "lrr". ours: the row on a pale band. Returns its lower end."""
        s, n = self.size, len(rows[0])
        align, step, pad = align or "l" + "r" * (n - 1), 1.55 * s, 0.4 * s
        wide = [max(self._width(r[i]) for r in rows) for i in range(n)]
        gap = (w - 2 * pad - sum(wide)) / max(n - 1, 1)
        if ours is not None:
            self.rect(x, y + ours * step, w, step, OURS_PALE, back=True)
        for i, row in enumerate(rows):
            for j, word in enumerate(row):
                a = x + pad + sum(wide[:j]) + gap * j
                a += {"l": 0, "c": wide[j] / 2, "r": wide[j]}[align[j]]
                self.text(a, y + (i + 0.5) * step, word, dict(l="left", c="center", r="right")[align[j]], "middle")
        for i, lw in ((0, 0.7), (1, 0.4), (len(rows), 0.7)):
            self.line(x, y + i * step, x + w, y + i * step, lw=lw)
        return y + len(rows) * step

    # shapes ---------------------------------------------------------------------------------------------------------
    def _add(self, patch, back):
        patch.set_clip_on(False)
        (self.behind if back else self.front).add_patch(patch)

    def rect(self, x, y, w, h, fill=None, line=None, lw=EDGE, back=False):
        self._add(Rectangle((x, y), w, h, facecolor=fill or "none", edgecolor=line or "none", linewidth=lw,
                            joinstyle="miter"), back)

    def dot(self, x, y, r=1.7, fill=OURS, line=None, lw=EDGE, back=False):
        self._add(Circle((x, y), r, facecolor=fill, edgecolor=line or dark(fill), linewidth=lw), back)

    def line(self, x0, y0, x1, y1, color=INK, lw=0.5, dash=None, back=False):
        """dash: (on, off) in points."""
        self.path([(x0, y0), (x1, y1)], color, lw, dash, back=back)

    def path(self, points, color=SOFT_INK, lw=0.75, dash=None, corner=0, back=False):
        """A line through points, with corners rounded by `corner`."""
        p = np.asarray(points, float)
        v, codes = [p[0]], [Curve.MOVETO]
        for a, b, c in zip(p, p[1:], p[2:]):
            into, out = np.linalg.norm(b - a), np.linalg.norm(c - b)
            r = min(corner, into / 2, out / 2)
            v += [b - (b - a) / into * r, b, b + (c - b) / out * r]
            codes += [Curve.LINETO, Curve.CURVE3, Curve.CURVE3]
        self._add(PathPatch(Curve([*v, p[-1]], [*codes, Curve.LINETO]), facecolor="none", edgecolor=color, linewidth=lw,
                            linestyle=(0, dash) if dash else "-", capstyle="butt" if dash else "round",
                            joinstyle="round"), back)

    def arrow(self, points, color=SOFT_INK, lw=0.75, head=4, corner=3.5, slant=False, back=False):
        """A line through points that ends in a small filled head. Its parts are level or upright, `save` finds one that
        is a little out of line. slant=True: it is meant to lean."""
        p = np.array(points, float)
        if not slant:                                                   # what the eye sees, up to 30 degrees
            self.askew += [(*a, *b) for a, b in zip(p, p[1:]) if 0.4 < min(abs(b - a)) < 0.58 * max(abs(b - a))]
        tip, u = p[-1].copy(), (p[-1] - p[-2]) / np.linalg.norm(p[-1] - p[-2])
        n = np.array([-u[1], u[0]]) * 0.44 * head
        p[-1] = tip - 0.7 * head * u
        self.path(p, color, lw, corner=corner, back=back)
        self._add(Polygon([tip, tip - head * u + n, tip - 0.78 * head * u, tip - head * u - n], facecolor=color,
                          edgecolor="none"), back)

    def sheet(self, x, y, w, h, image=None, lean=0, rise=0, line=GRAY_DARK, fill="#FFFFFF", thick=1.2, back=False, **kw):
        """A card in space with an image on it, so that a schematic shows the data themselves. The first row of the image
        is its top, so a spectrogram needs image[::-1]. lean: how far the top edge is moved to the right, for a card that
        lies on a table. rise: how far the right edge is moved up, for a card that stands. rise = SLOPE * w puts it in
        one space with the plates of `model`. (x, y) is the top left corner of the box around the card. In a stack the
        last card is in front: draw lying cards upwards, standing ones to the right. kw: cmap, vmin and vmax of the image.
        Returns at(u, v), the place on the page of a point of the card, with u to the right and v down, both from 0 to 1,
        for dots and lines on the card. An arrow between standing cards runs at the height of their middle,
        at(0.5, 0.5)[1]."""
        x0, y0 = x + max(lean, 0) + (thick if rise > 0 else 0), y + max(rise, 0)

        def at(u, v):
            return x0 + w * u - lean * v, y0 - rise * u + h * v
        corners = np.array([at(0, 0), at(1, 0), at(1, 1), at(0, 1)])
        if thick:
            side = [-np.sign(rise) * thick, 0] if rise else [0, thick]
            self._add(Polygon(corners + side, facecolor=line, edgecolor=line, linewidth=EDGE, joinstyle="round"), back)
        self._add(Polygon(corners, facecolor=fill, edgecolor="none"), back)
        page = self.behind if back else self.front
        if image is not None:
            place = Affine2D(np.array([[w, -lean, x0], [-rise, h, y0], [0, 0, 1.0]])) + page.transData
            page.add_image(im := matplotlib.image.AxesImage(
                page, extent=(0, 1, 1, 0), origin="upper", interpolation="none", cmap=kw.pop("cmap", BLUES),
                transform=place, zorder=1))
            im.set_data(image)
            im.set_clim(kw.pop("vmin", None), kw.pop("vmax", None))
        self._add(Polygon(corners, facecolor="none", edgecolor=line, linewidth=EDGE, joinstyle="round"), back)
        return at

    def model(self, x, y, w, h, n=4, end=0.5, color=OURS, images=None, back=False, **kw):
        """A network as n plates in space instead of a box with its name. The plates go from the full height to `end`
        times it, so an encoder has end < 1 and a decoder end > 1. All are smaller if the box is too narrow for them.
        images: a feature map for each plate, the real ones. Returns the middle of the left and of the right side of the
        box, for arrows."""
        tall = np.linspace(1, end, n) / max(1, end) * h / (1 + 0.42 * SLOPE)
        thick, deep = np.linspace(0.05, 0.1 if n > 1 else 0.05, n) * h, 0.42 * tall
        for fit in np.linspace(1, 0.02, 99):                            # the largest network that the box can hold
            gap = (w - fit * (thick.sum() + deep[-1])) / max(n - 1, 1)
            start = fit * (np.cumsum(thick) - thick) + gap * np.arange(n)
            if gap >= 0 and max(start + fit * (thick + deep)) < w + 0.01:
                break
        for i, (x0, a, t, d, u) in enumerate(zip(x + start, *(fit * v for v in (tall, thick, deep, SLOPE * deep)))):
            y0 = y + h / 2 - (a - u) / 2
            for f, corners in ((0.12, [(x0, y0), (x0 + t, y0), (x0 + t + d, y0 - u), (x0 + d, y0 - u)]),
                               (0.8, [(x0, y0), (x0 + t, y0), (x0 + t, y0 + a), (x0, y0 + a)])):
                self._add(Polygon(corners, facecolor=pale(color, f), edgecolor=dark(color), linewidth=EDGE,
                                  joinstyle="round"), back)
            self.sheet(x0 + t, y0 - u, d, a, None if images is None else images[i], rise=u, line=dark(color),
                       fill=pale(color, 0.36), thick=0, back=back, **kw)
        return (x, y + h / 2), (x + w, y + h / 2)

    def zoom(self, small, large, color=GRAY_DARK, lw=0.4):
        """Two thin lines from a box (x, y, w, h) to its enlarged view, and a frame around the box."""
        (a, b, c, d), (e, f, g, h) = small, large
        self.rect(a, b, c, d, line=color, lw=2 * lw)
        if f >= b + d or b >= f + h:                                    # the view is below or above
            y0, y1 = (b + d, f) if f >= b + d else (b, f + h)
            ends = ((a, y0, e, y1), (a + c, y0, e + g, y1))
        else:
            x0, x1 = (a + c, e) if e >= a + c else (a, e + g)
            ends = ((x0, b, x1, f), (x0, b + d, x1, f + h))
        for one in ends:
            self.line(*one, color=color, lw=lw)

    def icon(self, file, x, y, w=None, h=None, color=None, calm=0.15, flip=False, back=False):
        """A drawing (.svg, .pdf or .png) with the top left corner of its ink at (x, y), w wide or h high, or centered in
        the box w times h with both. color: an SVG in tones of one color. calm: from 0 to 1, how far its colors move
        towards gray. flip: mirrored, so that an animal or a person looks into the figure."""
        self.icons.append((Path(file), x, y, w, h, color, calm, flip, back))

    def scale(self, x, y, w, cmap=BLUES, low="0", high="1", h=5):
        """The color scale of a map: a bar of width w at (x, y) with its two ends."""
        ax = self.axes(x, y, w, h, frame=True)
        ax.pcolormesh(np.linspace(0, 1, 65), [0, 1], np.linspace(0, 1, 64)[None], cmap=cmap)
        self.text(x - 0.4 * self.size, y + h / 2, low, "right", "middle")
        self.text(x + w + 0.4 * self.size, y + h / 2, high, "left", "middle")

    # places ---------------------------------------------------------------------------------------------------------
    def at(self, ax, u, v):
        """The place on the page of a data point, for shapes and drawings, once the limits of the axes are set. None
        stands for the corner of the axes."""
        u, v = ax.get_xlim()[0] if u is None else u, ax.get_ylim()[0] if v is None else v
        a, b = self.fig.transFigure.inverted().transform(ax.transData.transform((u, v)))
        return a * self.W, (1 - b) * self.H

    def _box(self, ax):
        p = ax.get_position()
        return p.x0 * self.W, (1 - p.y1) * self.H, p.x1 * self.W, (1 - p.y0) * self.H

    @staticmethod
    def _pairs(ticks):
        return [t if isinstance(t, tuple) else (t, f"{t:g}".replace("-", "\u2212")) for t in ticks]

    def _width(self, s):
        """How wide a word is, by the metrics of Helvetica or Times, to keep the words around it clear."""
        return pymupdf.get_text_length("".join(r[0] for r in plain(s)).replace("\u2212", "+"), self.metrics, self.size)

    def _rise(self, s):
        """How far a superscript rises above the capitals."""
        return 0.3 * self.size if re.search(r"\^|textsuperscript", s) else 0

    # output ---------------------------------------------------------------------------------------------------------
    def tex(self, art):
        """The page that LaTeX sets: the art, and every word on top of it."""
        s = self.size
        out = [r"\RequirePackage{fix-cm}", r"\documentclass{article}",
               r"\ifdefined\pdftrailerid\pdftrailerid{}\pdfinfoomitdate=1 \pdfsuppressptexinfo=-1 \fi",
               rf"\DeclareMathSizes{{{s}}}{{{s}}}{{{0.73 * s:.2f}}}{{{0.65 * s:.2f}}}",
               rf"\usepackage[paperwidth={self.W}bp,paperheight={self.H}bp,margin=0bp]{{geometry}}",
               r"\usepackage{graphicx,xcolor}", self.preamble,
               r"\pagestyle{empty}\setlength{\parindent}{0pt}\setlength{\topskip}{0pt}\setlength{\unitlength}{1bp}",
               r"\newlength{\capital}\newlength{\tall}", rf"\begin{{document}}\fontsize{{{s}}}{{{self.lead:.2f}}}\selectfont",
               r"\makeatletter\def\cmr{cmr}\ifx\f@family\cmr\def\minus{$-$}\else\def\minus{\textminus}\fi\makeatother",
               r"\settoheight{\capital}{H}%", rf"\begin{{picture}}({self.W},{self.H})",
               rf"\put(0,0){{\includegraphics[width={self.W}bp,height={self.H}bp]{{{art}}}}}"]
        for x, y, word, align, valign, rotate, color in self.words:
            word = word.replace("\u2212", r"\minus{}")
            drop = {"base": "0pt", "middle": r"-.5\capital", "top": r"-\capital"}[valign]
            box = rf"\makebox[0pt][{align[0]}]{{\raisebox{{{drop}}}[0pt][0pt]{{{word}}}}}"
            if rotate:                                                  # brackets and superscripts rise above a capital
                box = (rf"\rotatebox{{90}}{{\settoheight{{\tall}}{{{word}}}\ifdim\tall<\capital\tall=\capital\fi"
                       rf"\makebox[0pt][c]{{\raisebox{{-\tall}}[0pt][0pt]{{{word}}}}}}}")
            out.append(rf"\put({x:.3f},{self.H - y:.3f}){{\color[HTML]{{{to_hex(color)[1:].upper()}}}{box}}}")
        return "\n".join([*out, r"\end{picture}", r"\end{document}", ""])

    def save(self, path, art=None, ai=False, dpi=300):
        """Write the PDF, its parts in src/ beside it, and a preview, and print what check.py finds.
        art: a PDF finished by hand that takes the place of the drawn shapes. ai=True: src/NAME.ai as well."""
        path = Path(path)
        src = path.parent / "src"
        src.mkdir(parents=True, exist_ok=True)
        for place in self.later:
            place()
        self.later = []
        self._refuse_words()
        found = self._data()
        drawn = src / f"{path.stem}_art.pdf"
        self.fig.savefig(drawn, dpi=600, metadata={"CreationDate": None})      # the resolution of images
        plt.close(self.fig)
        self._add_icons(drawn)
        used = src / Path(art).name if art else drawn
        if art and Path(art).resolve() != used.resolve():
            shutil.copy2(art, used)
        (src / f"{path.stem}.tex").write_text(self.tex(used.name), encoding="utf-8")
        if not shutil.which(self.engine):
            raise RuntimeError(f"{self.engine} is not installed. TeX Live, MacTeX, MiKTeX or TinyTeX have it.")
        with tempfile.TemporaryDirectory() as d:
            for f in (used, src / f"{path.stem}.tex"):
                shutil.copy2(f, d)
            r = subprocess.run([self.engine, "-interaction=nonstopmode", "-halt-on-error", f"{path.stem}.tex"], cwd=d,
                               capture_output=True, text=True, errors="replace")
            if r.returncode:
                raise RuntimeError("LaTeX: " + "\n".join(re.findall(r"^!.*(?:\n.*){0,6}", r.stdout, re.M))[:1500])
            shutil.copy2(Path(d) / f"{path.stem}.pdf", path)
        if ai:
            half = {"base": 0, "middle": self.cap / 2, "top": self.cap}
            words = [(x, y if r else y + half[v], s, a, r, to_hex(c)) for x, y, s, a, v, r, c in self.words]
            export(used, words, src / f"{path.stem}.ai", self.size, self.ai_font)
        import check
        check.preview(path, src / f"{path.stem}.png", dpi)
        bad = check.report(path, [self._box(ax) for ax in self.plots], found)
        print(f"    preview: {src / path.stem}.png" + ("" if bad else check.QUESTIONS))
        return path

    def _data(self):
        """Dots that cover each other, dots and bars that the limits of their plots hide, and arrows out of line. A dot
        on the edge of its plot is drawn whole."""
        found = []
        if self.askew:
            n, (a, b, c, d) = len(self.askew), self.askew[0]
            found.append(f"out of line: {n} arrow{'s, the first' if n > 1 else ','} from ({a:.0f}, {b:.0f}) to "
                         f"({c:.0f}, {d:.0f}). Give both ends one height, or turn a corner")
        if self.tight:
            (has, _), (_, need) = min(self.tight), max(self.tight, key=lambda t: t[1])
            found.append(f"crowded: the dots of {len(self.tight)} swarm{'s' * (len(self.tight) != 1)} cover each other. "
                         f"They have {has:.0f} pt and need {need:.0f}: a larger plot, smaller dots or fewer rows")
        for ax in self.plots:
            box = ax.bbox.padded(1)
            dots = [(one, one.get_offsets(), one.get_offset_transform()) for one in ax.collections
                    if isinstance(one, PathCollection)]
            dots += [(one, one.get_xydata(), one.get_transform()) for one in ax.lines
                     if str(one.get_marker()) not in ("None", "none", "", " ")]
            for one, places, turn in dots:
                places = np.ma.filled(np.ma.asarray(places, float), np.nan)
                places = places[np.isfinite(places).all(1)]
                hidden = [not box.contains(*p) for p in turn.transform(places)]
                if not any(hidden):
                    one.set_clip_on(False)
                elif one.get_clip_on():
                    u, v = places[hidden.index(True)]
                    found.append(f"cut off by its plot: {sum(hidden)} of {len(places)} dots, the first at ({u:g}, {v:g}). "
                                 "Widen the limits, or give an enlarged view only the dots in it")
            for bars in ax.containers:
                if isinstance(bars, BarContainer) and (ax.get_xscale(), ax.get_yscale()) == ("linear", "linear"):
                    ends = [b.get_window_extent() for b in bars]
                    hidden = [min(b.x0 - box.x0, box.x1 - b.x1, b.y0 - box.y0, box.y1 - b.y1) < 0 for b in ends]
                    if any(hidden):
                        found.append(f"cut off by its plot: {sum(hidden)} of {len(hidden)} bars. Their lengths mislead")
        return found

    def _refuse_words(self):
        """Hide the tick labels of matplotlib, and stop if it would set any other word."""
        ticks = set()
        for ax in self.fig.axes:
            ax.tick_params(which="both", labelleft=False, labelright=False, labeltop=False, labelbottom=False)
            for axis in (ax.xaxis, ax.yaxis):
                axis.offsetText.set_visible(False)
                ticks |= {id(t) for k in axis.get_major_ticks() + axis.get_minor_ticks() for t in (k.label1, k.label2)}
                ticks.add(id(axis.offsetText))
        stray = [t.get_text() for t in self.fig.findobj(Text)
                 if t.get_visible() and t.get_text().strip() and id(t) not in ticks]
        if stray:
            raise ValueError(f"words set by matplotlib: {stray}. Use text, label, ends or key, so that LaTeX sets them.")

    def _add_icons(self, art):
        if not self.icons:
            return
        from icons import restyle
        doc = pymupdf.open(art)
        for file, x, y, w, h, color, calm, flip, back in self.icons:
            data = file.read_bytes()
            if file.suffix.lower() == ".svg":
                data = pymupdf.open(stream=restyle(data, color, calm), filetype="svg").convert_to_pdf()
            elif file.suffix.lower() != ".pdf":
                data = _calm(file, calm)
            drawing = pymupdf.open("pdf", data)
            if flip:
                drawing[0].clean_contents()
                box, stream = drawing[0].mediabox, drawing[0].get_contents()[0]
                turn = b"q -1 0 0 1 %f 0 cm\n" % (box.x0 + box.x1)
                drawing.update_stream(stream, turn + drawing.xref_stream(stream) + b"\nQ")
            ink = _ink(drawing[0])
            k = min(w / ink.width, h / ink.height) if w and h else w / ink.width if w else (h or 40) / ink.height
            if w and h:
                x, y = x + (w - k * ink.width) / 2, y + (h - k * ink.height) / 2
            doc[0].show_pdf_page(pymupdf.Rect(x, y, x + k * ink.width, y + k * ink.height), drawing, 0, clip=ink,
                                 overlay=not back)
        data = doc.tobytes(garbage=3, deflate=True)
        doc.close()
        Path(art).write_bytes(data)


def _calm(file, calm):
    """A raster drawing as a PDF page, with its colors moved towards gray and its transparency kept."""
    import io

    from PIL import Image
    im = np.asarray(Image.open(file).convert("RGBA"), float)
    gray = im[..., :3] @ [0.299, 0.587, 0.114]
    im[..., :3] += calm * (gray[..., None] - im[..., :3])
    buffer = io.BytesIO()
    Image.fromarray(im.round().astype(np.uint8)).save(buffer, "PNG")
    doc = pymupdf.open()
    doc.new_page(width=im.shape[1], height=im.shape[0]).insert_image((0, 0, im.shape[1], im.shape[0]), stream=buffer.getvalue())
    return doc.tobytes()


def _ink(page):
    """The box around everything that is drawn on a page."""
    z = 600 / max(page.rect.width, page.rect.height)
    p = page.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=True)
    a = np.frombuffer(p.samples, np.uint8).reshape(p.height, p.width, p.n)[..., -1] > 8
    if not a.any():
        raise ValueError("the drawing is empty. Open it in a browser, and take another one if it is not.")
    ys, xs = np.flatnonzero(a.any(1)), np.flatnonzero(a.any(0))
    return pymupdf.Rect(xs[0], ys[0], xs[-1] + 1, ys[-1] + 1) / z + (page.rect.x0, page.rect.y0) * 2


if __name__ == "__main__":                                              # what there is, at a glance
    import inspect
    print("colors:", ", ".join(k for k, v in list(globals().items()) if k.isupper() and isinstance(v, str)))
    for name, f in [("Canvas", Canvas.__init__), *((k, v) for k, v in vars(Canvas).items() if k[0] != "_"),
                    ("filled", filled), ("dark", dark), ("pale", pale)]:
        call = re.sub("<[^>]*>", "BLUES", str(inspect.signature(f)).replace("(self, ", "("))
        print(f"\n{name}{call}\n    " + " ".join((f.__doc__ or "").split()))
