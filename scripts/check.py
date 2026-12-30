"""What the eye misses in a figure, and the sizes of a paper.

    python check.py fig1.pdf fig2.pdf        words on the art, words that touch, cut words, mixed sizes and fonts
                                             (Canvas.save also finds empty places, and data that a plot cuts off)
    python check.py --paper paper.pdf        size and font of text and captions, widths, size of the words in each figure

Works on any PDF with live text, whatever drew it. Needs PyMuPDF. The exit code is 1 if there is a problem.
"""
from __future__ import annotations

import re
import sys
from collections import Counter

import numpy as np
import pymupdf

FLAGS = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_MEDIABOX_CLIP & ~pymupdf.TEXT_PRESERVE_IMAGES
MATH = re.compile(r"^(CM|MSAM|MSBM|EUFM|STIX|rsfs|(New)?[TP]X(sy|mi|ex)|NewPX|Symbol|StandardSym)|math", re.I)


def words(page):
    """Every word of a page: text, size (of its largest character), font, line, does it read upwards, and the box of its
    capitals."""
    out, line_number = [], 0
    for block in page.get_text("rawdict", flags=FLAGS)["blocks"]:
        for line in block.get("lines", []):
            line_number += 1
            up, group = line["dir"][1] < -0.9, []
            for c, s in [*((c, s) for s in line["spans"] for c in s["chars"]), (dict(c=" "), None)]:
                if c["c"].strip():
                    group.append((c, s))
                elif group:
                    first, span = max(group, key=lambda g: g[1]["size"])
                    size, (ox, oy), box = span["size"], first["origin"], pymupdf.Rect(group[0][0]["bbox"])
                    for g, _ in group:
                        box |= g["bbox"]
                    box = (ox - 0.66 * size, box.y0, ox, box.y1) if up else (box.x0, oy - 0.66 * size, box.x1, oy)
                    out.append(dict(text="".join(g["c"] for g, _ in group), size=size, box=pymupdf.Rect(box),
                                    font=span["font"].split("+")[-1], line=line_number, up=up))
                    group = []
    return out


def family(font):
    return re.sub(r"(PSMT|PS|MT|\d+)$", "", re.split(r"[-,]", font)[0])


def pixels(page, dpi):
    p = page.get_pixmap(dpi=dpi, alpha=False)
    return np.frombuffer(p.samples, np.uint8).reshape(p.height, p.width, 3).astype(int)


def taken(page, plots, step=2):
    """Which squares of `step` points hold something. The inside of a plot counts as taken."""
    full = pixels(page, 72 // step).min(axis=2) < 245
    for x0, y0, x1, y1 in plots:
        full[max(int(y0 / step), 0):int(np.ceil(y1 / step)), max(int(x0 / step), 0):int(np.ceil(x1 / step))] = True
    return full


def strips(full, most=10, step=2):
    """The edges of the page with an empty strip wider than `most` points, and its width."""
    if not full.any():
        return {}
    ys, xs = np.flatnonzero(full.any(1)), np.flatnonzero(full.any(0))
    wide = dict(top=ys[0], bottom=full.shape[0] - 1 - ys[-1], left=xs[0], right=full.shape[1] - 1 - xs[-1])
    return {edge: int(n) * step for edge, n in wide.items() if n * step > most}


def hole(full, least=36, share=0.07, step=2):
    """The largest empty rectangle, as x, y, w, h in points. None if one side is shorter than `least` or it is smaller
    than this share of the page."""
    best, tall = (share * full.size, None), np.zeros(full.shape[1] + 1, int)
    for i, row in enumerate(full):                                 # the largest rectangle under a histogram, row by row
        tall[:-1] = np.where(row, 0, tall[:-1] + 1)
        open_ = []
        for j, h in enumerate(tall.tolist()):
            start = j
            while open_ and open_[-1][1] >= h:
                start, was = open_.pop()
                if min(was, j - start) * step >= least and was * (j - start) > best[0]:
                    best = was * (j - start), [step * v for v in (start, i + 1 - was, j - start, was)]
            open_.append((start, h))
    return best[1]


def figure(pdf, plots=None, dpi=300, gap=0.4):
    """The problems of a figure. plots: the boxes x0, y0, x1, y1 of its plots, to look for empty places between them.
    gap: the clear space, in points, wanted around the ink of a word."""
    doc, k, bad = pymupdf.open(pdf), dpi / 72, []
    page = doc[0]
    full = None if plots is None else taken(page, plots)
    empty, edges = (None, {}) if full is None else (hole(full), strips(full))
    fonts, width, height = page.get_fonts(full=True), page.rect.width, page.rect.height
    top, crop, m = page.mediabox.y1, page.cropbox, 12             # a wider page shows what hangs over its edge
    page.set_mediabox(pymupdf.Rect(crop.x0 - m, top - crop.y1 - m, crop.x1 + m, top - crop.y0 + m))
    page = doc[0]
    every, full = words(page), pixels(page, dpi)
    page.add_redact_annot(page.rect, fill=False)
    page.apply_redactions(images=0, graphics=0, text=0)
    art = pixels(page, dpi)
    ink = np.abs(full - art).max(axis=2) > 60
    outside = np.ones_like(ink)
    outside[round(m * k):int(np.ceil((m + height) * k)), round(m * k):int(np.ceil((m + width) * k))] = False
    said = {}
    for w in every:
        said[w["line"]] = f"{said[w['line']]} {w['text']}" if w["line"] in said else w["text"]

    def lines(found):
        return [repr(said[n]) for n in dict.fromkeys(w["line"] for w in found)]

    # 1. behind the ink of a word, and close to it, the art has one color
    on_art, cut, r = [], [], max(1, round(gap * k))
    for w in every:
        x0, y0, x1, y1 = w["box"]
        part = tuple(slice(max(int(a * k), 0), max(int(b * k), 0))
                     for a, b in ((y0 - 1.5, y1 + 0.3 * w["size"]), (x0 - 1, x1 + 1)))
        near = np.pad(ink[part], r)
        for _ in range(r):
            near = near | np.roll(near, 1, 0) | np.roll(near, -1, 0) | np.roll(near, 1, 1) | np.roll(near, -1, 1)
        behind = np.pad(art, ((r, r), (r, r), (0, 0)), constant_values=255)[
            part[0].start:part[0].stop + 2 * r, part[1].start:part[1].stop + 2 * r]
        near = near[:behind.shape[0], :behind.shape[1]]
        if near.any() and np.ptp(behind[near], axis=0).max() > 24:
            on_art.append(w)
        if (ink[part] & outside[part]).any():
            cut.append(w)
    bad += [f"on the art: {t}" for t in lines(on_art)]
    # 2. words that touch
    touching = {}
    for i, a in enumerate(every):
        for b in every[i + 1:]:
            near = 0.3 * a["size"] if a["up"] != b["up"] else 0            # an axis label and the tick labels beside it
            both = pymupdf.Rect(a["box"]) + (-near, -near, near, near) & b["box"]
            if not both.is_empty and both.width > 0.3 and both.height > 0.3:
                touching[" and ".join(lines([a, b]))] = 1
    bad += [f"touching: {t}" for t in touching]
    bad += [f"cut at the edge of the page: {t}" for t in lines(cut)]
    if empty:
        bad.append("empty: {2} x {3} pt at ({0}, {1})".format(*empty))
    bad += [f"empty: {n} pt along the {edge} edge" for edge, n in edges.items()]
    # 3. one size and one typeface, but for the letters of the panels
    sizes, faces = Counter(), Counter()
    for w in every:
        if re.fullmatch(r"\(?[A-Za-z]\)?", w["text"]) and re.search("bold|medi", w["font"], re.I):
            continue
        sizes[round(w["size"], 1)] += len(w["text"])
        if not MATH.search(w["font"]):
            faces[family(w["font"])] += len(w["text"])
    for s in sorted(sizes):
        main = sizes.most_common(1)[0][0]
        if abs(s / main - 1) > 0.04:
            bad.append(f"{s} pt beside {main} pt: " + lines(w for w in every if round(w["size"], 1) == s)[0])
    for f, _ in faces.most_common()[1:]:
        bad.append(f"{f} beside {faces.most_common(1)[0][0]}: " + lines(w for w in every if family(w["font"]) == f)[0])
    # 4. fonts that a publisher refuses
    for f in fonts:
        if f[2] == "Type3":
            bad.append(f"Type 3 font {f[3]}: set pdf.fonttype to 42")
        elif f[1] == "n/a":
            bad.append(f"font {f[3]} is not embedded")
    return dict(problems=bad, sizes=dict(sizes.most_common()), width=width, height=height)


def paper(pdf):
    """The sizes of a compiled paper, and the printed size of the words in each of its figures."""
    pages = [words(p) for p in pymupdf.open(pdf)]
    size, font = Counter(), Counter()
    for w in (w for p in pages for w in p if not MATH.search(w["font"])):
        size[round(w["size"], 1)] += len(w["text"])
    text = size.most_common(1)[0][0]
    rows, heads = [], []
    for n, p in enumerate(pages, 1):
        for key in dict.fromkeys(w["line"] for w in p):
            line = [w for w in p if w["line"] == key]
            box = pymupdf.Rect(line[0]["box"])
            for w in line:
                box |= w["box"]
            r = dict(page=n, box=box, size=Counter(round(w["size"], 1) for w in line).most_common(1)[0][0], words=line,
                     text=" ".join(w["text"] for w in line))
            rows.append(r)
            if r["size"] == text:
                font[line[0]["font"]] += len(line)
            if re.match(r"(Figure|Fig\.|Table)\s?\d+\s?[.:|]", r["text"]):
                heads.append(r)
    body = [r["box"] for r in rows if r["size"] == text and len(r["words"]) > 3]
    x0, x1 = np.percentile([b.x0 for b in body], 5), np.percentile([b.x1 for b in body], 95)
    column = float(np.median([b.width for b in body if b.width > 0.3 * (x1 - x0)]))
    figures = {}
    for h in heads:
        name = re.match(r"\w+\.?\s?\d+", h["text"]).group()
        if name.startswith("T") or name in figures:
            continue
        above = sorted((r for r in rows if r["page"] == h["page"] and r["box"].y1 < h["box"].y0
                        and r["box"].x1 > h["box"].x0 and r["box"].x0 < h["box"].x1), key=lambda r: -r["box"].y1)
        inside = Counter()
        for r in above:                              # upwards from the caption to the first line of running text
            if r["size"] in (text, h["size"]) and r["box"].width > 0.75 * column:
                break
            for w in r["words"]:
                inside[round(w["size"], 1)] += len(w["text"])
        if inside:
            figures[name] = dict(page=h["page"], words=inside.most_common(1)[0][0], sizes=dict(inside.most_common(4)))
    caption = Counter(h["size"] for h in heads).most_common(1)[0][0] if heads else None
    return dict(text=(text, font.most_common(1)[0][0]), caption=caption, width=float(x1 - x0),
                column=column if column < 0.7 * (x1 - x0) else float(x1 - x0), figures=figures)


def preview(pdf, png, dpi=300):
    pymupdf.open(pdf)[0].get_pixmap(dpi=dpi, alpha=False).save(png)


QUESTIONS = """
    A program cannot see the rest. Open the preview, write down the answers, and repair what is not right:
    - Which steps of the method does the text name, one by one? Is each of them in the figure, also those without data?
    - Is every drawing true, and every image the right way up? Experts see the wrong species or organ first.
    - Is the sentence of each panel visible in three seconds, without the caption?
    - Does any word, arrow or gap look too large, too close to the wrong thing, or out of line?
    - Could any word, line or color go without a loss?
    - Would it look at home in the best paper you know, or like a template? What could only come from this study? Show more of that."""


def report(pdf, plots=None, found=()):
    """Print the problems of a figure, those that are already found first, and return their number."""
    r = figure(pdf, plots)
    r["problems"][:0] = found
    main = next(iter(r["sizes"]), 0)
    sizes = ", ".join(f"{s} pt" for s in r["sizes"] if s == main or abs(s / main - 1) > 0.02)
    print(f"{pdf}: {r['width']:.0f} x {r['height']:.0f} pt ({r['width'] / 72:.2f} x {r['height'] / 72:.2f} in), words "
          f"{sizes or 'none'}, {len(r['problems'])} problem{'s' * (len(r['problems']) != 1)}")
    for b in r["problems"]:
        print("   ", b)
    return len(r["problems"])


def main(args):
    if args[:1] == ["--paper"] and len(args) == 2:
        m = paper(args[1])
        print(f"text      {m['text'][0]} pt  {m['text'][1]}\ncaptions  {m['caption']} pt\n"
              f"widths    {m['width']:.0f} pt ({m['width'] / 72:.2f} in) for the page, {m['column']:.0f} pt "
              f"({m['column'] / 72:.2f} in) for a column")
        if m["caption"]:
            print(f"words in figures should be {round(m['caption'] / 1.2 * 2) / 2:g} pt, five sixths of a caption")
        for name, f in m["figures"].items():
            print(f"{name} on page {f['page']}: words of " + ", ".join(f"{s} pt" for s in f["sizes"]))
        return 0
    if not args or args[0].startswith("-"):
        print(__doc__)
        return 2
    bad = sum(report(a) for a in args)
    if not bad:
        print(QUESTIONS[1:])
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
