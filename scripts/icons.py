"""Drawings of real things for schematics, from two open libraries, with their licenses.

    python icons.py find lung                      list the drawings, and show them in found.png
    python icons.py find "corvus corax, pica pica"   several at once, a line of the picture for each
    python icons.py get ID [ID ...] --to icons     take some of them, and write icons/CREDITS.md

Bioicons has 2,800 drawings from biology, medicine and the lab. PhyloPic has 12,000 silhouettes of living things and
wants a scientific name, such as "mus musculus". Drawings under a non-commercial license are left out.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

BIOICONS, PHYLOPIC = "https://bioicons.com/icons/", "https://api.phylopic.org"
SVG, XLINK = "{http://www.w3.org/2000/svg}", "{http://www.w3.org/1999/xlink}href"
PROPS = ("fill", "stroke", "stroke-width", "stroke-linejoin", "stroke-linecap", "stroke-miterlimit", "stroke-dasharray",
         "opacity", "fill-opacity", "stroke-opacity", "fill-rule", "stop-color", "display", "clip-path")
ET.register_namespace("", SVG[1:-1])
NAMED = dict(black="#000000", white="#ffffff", red="#ff0000", green="#008000", blue="#0000ff", gray="#808080",
             grey="#808080", yellow="#ffff00", orange="#ffa500", silver="#c0c0c0")


# the look -----------------------------------------------------------------------------------------------------------
def rgb(value):
    """A color of an SVG file as three numbers from 0 to 1, or None for none, currentColor and the like."""
    value = NAMED.get(value.strip().lower(), value.strip())
    if m := re.fullmatch(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", value):
        h = m[1] if len(m[1]) == 6 else "".join(c * 2 for c in m[1])
        return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    if m := re.fullmatch(r"rgba?\(([^)]*)\)", value):
        v = [float(x.strip("% ")) / (100 if "%" in x else 255) for x in re.split(r"[ ,/]+", m[1].strip())[:3]]
        return tuple(v) if len(v) == 3 else None
    return None


def light(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def restyle(svg, color=None, calm=0.0):
    """An SVG drawing with plain attributes, flat colors, and one look for drawings of different origin.
    color: the whole drawing in tones of one color. calm: from 0 to 1, how far the colors move towards gray."""
    root = ET.fromstring(svg)
    rules = {}
    for style in root.iter(SVG + "style"):
        for names, body in re.findall(r"([^{}]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", style.text or "", flags=re.S)):
            for name in names.split(","):
                rules.setdefault(name.strip(), {}).update(_props(body))
    parts = [e for e in root.iter() if isinstance(e.tag, str)]
    for e in parts:
        tag, own = e.tag.replace(SVG, ""), {}
        for key in (tag, *(f".{c}" for c in e.get("class", "").split()), f"#{e.get('id')}"):
            own.update(rules.get(key, {}))
        own.update(_props(e.get("style", "")))
        for k, v in own.items():
            if k in PROPS:
                e.set(k, v)
        e.attrib.pop("style", None)
        e.attrib.pop("class", None)
    # a gradient becomes the mean of its colors
    ids = {e.get("id"): e for e in parts if e.get("id")}
    mean = {}
    for name, e in ids.items():
        if e.tag in (SVG + "linearGradient", SVG + "radialGradient"):
            seen = e
            while len(seen) == 0 and seen.get(XLINK, seen.get("href", ""))[1:] in ids:
                seen = ids[seen.get(XLINK, seen.get("href", ""))[1:]]
            stops = [c for s in seen.iter(SVG + "stop") if (c := rgb(s.get("stop-color", "black")))]
            mean[name] = tuple(sum(c[i] for c in stops) / len(stops) for i in range(3)) if stops else (0.5,) * 3
    used = []
    for e in parts:
        for k in ("fill", "stroke"):
            if m := re.match(r"url\([\"']?#([^\"')]+)", e.get(k, "")):
                e.set(k, _hex(mean.get(m[1], (0.8,) * 3)))
            if (c := rgb(e.get(k, ""))) and e.tag != SVG + "stop":
                used.append(c)
    if not root.get("fill"):
        root.set("fill", "#000000")
        used += [(0, 0, 0)] if any(e.tag in (SVG + "path", SVG + "circle", SVG + "polygon") and not e.get("fill")
                                   for e in parts) and not any(e.get("fill") for e in root.iter(SVG + "g")) else []
    inks = [light(c) for c in used if min(c) < 0.98]
    lo, hi = (min(inks), max(inks)) if inks else (0, 1)
    for e in parts:
        for k in ("fill", "stroke"):
            if c := rgb(e.get(k, "")):
                if color:
                    c = _tone(rgb(color), (light(c) - lo) / (hi - lo) if hi - lo > 0.05 else 0.35, min(c) >= 0.98)
                c = tuple(v + calm * (light(c) - v) for v in c)
                e.set(k, _hex(c))
    for parent in parts:                                           # what PyMuPDF does not read, or stumbles over
        if parent.tag == SVG + "switch":
            parent.tag = SVG + "g"
        for e in [e for e in parent if e.tag in (SVG + "style", SVG + "foreignObject")]:
            parent.remove(e)
    return ET.tostring(root)


def _props(body):
    return {k.strip(): v.replace("!important", "").strip() for k, _, v in (p.partition(":") for p in body.split(";")) if v}


def _hex(c):
    return "#" + "".join(f"{round(255 * min(max(v, 0), 1)):02x}" for v in c)


def _tone(c, t, white):
    """The tone of c at lightness t: 0 is dark, 0.35 is c itself, 1 is pale."""
    if white:
        return (1, 1, 1)
    dark, pale = tuple(v * 0.5 for v in c), tuple(1 - 0.22 * (1 - v) for v in c)
    a, b, s = (dark, c, t / 0.35) if t < 0.35 else (c, pale, (t - 0.35) / 0.65)
    return tuple(p + s * (q - p) for p, q in zip(a, b))


# the libraries ------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _get(url):
    agent = {"User-Agent": "Mozilla/5.0 (figaro icon search)"}
    return urllib.request.urlopen(urllib.request.Request(url, headers=agent), timeout=30).read()


def find(query, limit=24):
    """Drawings for a query, each with id, name, author, license, page and the address of its SVG file."""
    out, terms = [], query.lower().split()
    for x in json.loads(_get(BIOICONS + "icons.json")):
        name = f"{x['name']} {x['category']}".replace("_", " ").replace("-", " ").lower()
        if all(re.search(rf"\b{re.escape(t)}", name) for t in terms) and "nc" not in x["license"]:
            path = "/".join((x["license"], x["category"], x["author"], x["name"]))
            out.append(dict(id="bioicons:" + path, name=x["name"], author=x["author"], license=x["license"],
                            page="https://bioicons.com/?query=" + urllib.parse.quote(x["name"]), svg=path))
    out.sort(key=lambda x: (x["name"].lower() != query.lower(), len(x["name"])))
    for name in (query, query + "s", query + "es"):                # PhyloPic knows wren, but birds and finches
        items = _ask("images", filter_name=name.lower(), page=0, embed_items="true").get("_embedded", {}).get("items", [])
        out += [_phylopic(x) for x in items if "/by-nc" not in x["_links"]["license"]["href"]]
        if items:
            break
    return out[:limit]


def _ask(what, **query):
    """An answer of PhyloPic, empty if it does not know the name."""
    try:
        build = json.loads(_get(PHYLOPIC + "/"))["build"]
        return json.loads(_get(f"{PHYLOPIC}/{what}?" + urllib.parse.urlencode(dict(build=build, **query))))
    except urllib.error.URLError:
        return {}


def _phylopic(x):
    link, uuid = x["_links"], x["_links"]["self"]["href"].split("/")[-1].split("?")[0]
    kind = link["license"]["href"].split(".org/")[1].strip("/")
    kind = {"publicdomain/zero/1.0": "cc-0", "publicdomain/mark/1.0": "public domain"}.get(
        kind, "cc-" + kind.replace("licenses/", "").replace("/", "-"))
    return dict(id="phylopic:" + uuid, name=link["specificNode"]["title"], license=kind,
                author=x.get("attribution") or link["contributor"]["title"],
                page="https://www.phylopic.org/images/" + uuid, svg=link["vectorFile"]["href"])


def one(ident):
    """A drawing by its id."""
    source, _, path = ident.partition(":")
    if source == "phylopic":
        x = _ask("images/" + path)
        if not x:
            raise FileNotFoundError(ident)
        return _phylopic(x)
    lic, _, author, name = path.split("/")
    return dict(id=ident, name=name, author=author, license=lic, svg=path,
                page="https://bioicons.com/?query=" + urllib.parse.quote(name))


def fetch(x):
    """The SVG file of a drawing."""
    if x["svg"].startswith("http"):
        return _get(x["svg"])
    lic, category, author, name = x["svg"].split("/")
    for a in (author, author.replace(" ", "_"), author.replace(" ", "-")):
        try:
            svg = _get(BIOICONS + "/".join(urllib.parse.quote(p) for p in (lic, category, a, name)) + ".svg")
            if b"<svg" in svg:
                return svg
        except urllib.error.HTTPError:
            continue
    raise FileNotFoundError(x["id"])


def show(rows, path):
    """A picture of the drawings that were found, numbered as in the list. rows: the drawings of each query."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pymupdf

    def image(x):
        if x is None:
            return np.full((2, 2, 3), 255, np.uint8)
        try:
            page = pymupdf.open(stream=restyle(fetch(x)), filetype="svg")[0]
            z = 320 / max(page.rect.width, page.rect.height)
            p = page.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False)
            return np.frombuffer(p.samples, np.uint8).reshape(p.height, p.width, 3)
        except Exception:                                          # one broken file must not hide the others
            return np.full((2, 2, 3), 230, np.uint8)

    cells = [x for found in rows for x in found + [None] * (-len(found) % 6)]
    with ThreadPoolExecutor(8) as pool:
        images = list(pool.map(image, cells))
    fig, axes = plt.subplots(len(cells) // 6, 6, figsize=(12, 2.2 * len(cells) // 6), squeeze=False)
    n = 0
    for ax, x, im in zip(axes.flat, cells, images):
        ax.axis("off")
        ax.imshow(im)
        if x:
            ax.set_title(f"{(n := n + 1)}", fontsize=10)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def take(ident, folder):
    """Save a drawing and add its credit to CREDITS.md."""
    x, folder = one(ident), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / (re.sub(r"\W+", "_", x["name"]).strip("_").lower() + ".svg")
    file.write_bytes(fetch(x))
    credits = folder / "CREDITS.md"
    text = credits.read_text(encoding="utf-8") if credits.exists() else \
        "# Drawings\n\nEverything but cc-0 and public domain needs this credit in the paper, for example in the caption.\n\n"
    if f"| {file.name} |" not in text:
        text += "" if "| file |" in text else "| file | drawing | by | license | source |\n|---|---|---|---|---|\n"
        text += f"| {file.name} | {x['name']} | {x['author']} | {x['license']} | {x['page']} |\n"
        credits.write_text(text, encoding="utf-8")
    return file


def main(args):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="do", required=True)
    f = sub.add_parser("find")
    f.add_argument("query", nargs="+")
    f.add_argument("--show", default="found.png")
    g = sub.add_parser("get")
    g.add_argument("id", nargs="+")
    g.add_argument("--to", default="icons")
    a = p.parse_args(args)
    if a.do == "get":
        for i in a.id:
            print(take(i, a.to))
        return 0
    queries = [q.strip() for q in " ".join(a.query).split(",") if q.strip()]
    limit, n = 24 if len(queries) == 1 else 6, 0
    with ThreadPoolExecutor(4) as pool:                             # the first alone, it loads the index for the others
        rows = [find(queries[0], limit), *pool.map(lambda q: find(q, limit), queries[1:])]
    for q, found in zip(queries, rows):
        for x in found:
            print(f"{(n := n + 1):2d}  {x['license']:14s} {x['name']} by {x['author']}\n    {x['id']}")
        if not found:
            print(f"nothing found for {q}. Try a simpler word, or the scientific name of an animal or a plant")
            names = _ask("autocomplete", query=q.lower()).get("matches", [])
            if names:
                print("    PhyloPic knows " + ", ".join(names[:8]))
    if n:
        show(rows, a.show)
        print(f"see {a.show}")
    return 0 if all(rows) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
