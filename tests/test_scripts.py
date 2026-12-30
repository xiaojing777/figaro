"""python -m pytest tests     (needs pdflatex, matplotlib, PyMuPDF and pytest)"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pymupdf
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check  # noqa: E402
import figaro as T  # noqa: E402
import icons  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("pdflatex"), reason="pdflatex is not installed")


def spans(pdf, page=0):
    """text -> (baseline x, baseline y, size, font)"""
    out = {}
    for b in pymupdf.open(pdf)[page].get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            text = "".join(s["text"] for s in line["spans"]).strip()
            s = line["spans"][0]
            out[text] = (*s["origin"], s["size"], s["font"])
    return out


def latex(folder, body, preamble=""):
    (folder / "doc.tex").write_text(
        r"\documentclass{article}\usepackage{times,graphicx}" + preamble + r"\begin{document}" + body + r"\end{document}")
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "doc.tex"], cwd=folder,
                       capture_output=True, text=True, errors="replace")
    assert r.returncode == 0, r.stdout[-1500:]
    return folder / "doc.pdf"


# the canvas ---------------------------------------------------------------------------------------------------------
def test_words_are_set_by_latex_at_the_given_place_and_size(tmp_path):
    c = T.Canvas(200, 60, size=7.5)
    c.text(20, 30, "Baseline")
    c.text(100, 30, "Middle", align="center", valign="middle")
    c.text(190, 30, "Top", align="right", valign="top")
    s = spans(c.save(tmp_path / "f.pdf"))
    assert pymupdf.open(tmp_path / "f.pdf")[0].rect.width == pytest.approx(200, abs=0.1)
    x, y, size, font = s["Baseline"]
    assert (x, y, size) == (pytest.approx(20, abs=0.1), pytest.approx(30, abs=0.1), pytest.approx(7.5, abs=0.05))
    assert "NimbusRomNo9L" in font
    assert s["Middle"][1] == pytest.approx(30 + 0.33 * 7.5, abs=0.2)          # half a capital below the line
    assert s["Top"][1] == pytest.approx(30 + 0.66 * 7.5, abs=0.3)             # the top of the capitals is on the line


def test_words_of_matplotlib_are_refused(tmp_path):
    c = T.Canvas(200, 100)
    c.axes(20, 10, 100, 60).set_title("Set by matplotlib")
    with pytest.raises(ValueError, match="Set by matplotlib"):
        c.save(tmp_path / "f.pdf")


def test_panels_of_a_row_share_their_lines_and_start_under_their_letters(tmp_path):
    c = T.Canvas(400, 130)
    a = c.panel(0, 0, 180, 130, "a", "First", xticks=[0, 1], yticks=[0, 1000], xlabel="Time", ylabel="Error")
    b = c.panel(210, 0, 180, 130, "b", "Second", xticks=[0, 1], yticks=[0, 1])
    assert a.get_position().y0 == pytest.approx(b.get_position().y0)
    assert a.get_position().y1 == pytest.approx(b.get_position().y1)
    s = spans(c.save(tmp_path / "f.pdf"))
    assert s["Error"][0] == pytest.approx(0.66 * 7.5, abs=0.4)                # its capitals start at the panel's edge
    assert s["1000"][0] > s["Error"][0] + 2                                   # and stay clear of the tick labels


@pytest.mark.parametrize("style", [{}, T.NATURE])
def test_an_axis_label_with_a_superscript_stays_clear_of_long_tick_labels(tmp_path, style):
    c = T.Canvas(200, 110, **style)
    c.panel(0, 0, 200, 110, "a", "Cells", xticks=[0, 1], yticks=[0, 1000, 3000], ylabel="Cells per mm$^2$")
    f = c.save(tmp_path / "f.pdf")
    s = spans(f)
    label = next(v for k, v in s.items() if k.startswith("Cells per"))
    assert s["3000"][0] - label[0] > 2                                        # the base line of the label, read upwards
    assert problems(f) == ""


def test_a_label_in_data_coordinates_follows_the_final_limits(tmp_path):
    c = T.Canvas(200, 100)
    ax = c.axes(50, 10, 100, 80)
    c.label(ax, 5, 5, "Here", align="center", valign="middle")
    ax.set(xlim=(0, 10), ylim=(0, 10))
    x, y, *_ = spans(c.save(tmp_path / "f.pdf"))["Here"]
    assert 90 < x < 100 and y == pytest.approx(50 + 0.33 * 7.5, abs=0.3)


@pytest.mark.parametrize("style", [{}, T.NATURE, {"preamble": r"\usepackage{amsmath}"}])
def test_a_negative_tick_is_set_in_one_font(tmp_path, style, capsys):
    c = T.Canvas(200, 100, **style)
    c.panel(0, 0, 200, 100, "a", "Change", xticks=[0, 1], yticks=[-20, 0, 20], xlabel="Time", ylabel="Change")
    pdf = c.save(tmp_path / "f.pdf")
    fonts = {s["font"] for b in pymupdf.open(pdf)[0].get_text("dict")["blocks"] for line in b.get("lines", [])
             for s in line["spans"] if re.fullmatch(r"\W?20", "".join(t["text"] for t in line["spans"]).strip())}
    families = {check.family(f) for f in fonts}
    assert len(families) == 1 or families == {"CMR", "CMSY"} and "amsmath}" in style["preamble"]
    assert "0 problems" in capsys.readouterr().out


def test_images_keep_their_resolution(tmp_path):
    c = T.Canvas(200, 100)
    c.axes(50, 20, 100, 60, frame=True).imshow(np.indices((600, 1000)).sum(0) % 2, aspect="auto", interpolation="nearest")
    assert max(i["width"] for i in pymupdf.open(c.save(tmp_path / "f.pdf"))[0].get_image_info()) > 800


def test_names_at_the_ends_of_curves_keep_their_distance_and_order():
    y = T.spread([10, 11, 12, 40], 8)
    assert np.all(np.diff(y) >= 8 - 1e-9) and y[1] == pytest.approx(11) and y[3] == pytest.approx(40)
    assert list(np.argsort(T.spread([12, 10, 11], 8))) == [1, 2, 0]


def test_names_start_where_their_curves_end(tmp_path):
    c = T.Canvas(200, 100)
    ax = c.panel(0, 0, 200, 100, xticks=[0, 10], yticks=[0, 1], xlim=(0, 13), right=20)
    for v in (0.5, 0.52):
        ax.plot([0, 10], [0, v])
    c.ends(ax, {"One": 0.5, "Two": 0.52})
    s = spans(c.save(tmp_path / "f.pdf"))
    assert s["One"][0] - c.at(ax, 10, None)[0] == pytest.approx(12, abs=0.5)


def test_a_panel_in_the_style_of_nature(tmp_path):
    c = T.Canvas(252, 120, **T.NATURE)
    c.panel(0, 0, 200, 120, "a", "Response", xticks=[-2, 0, 2], yticks=[0, 10], xlabel="Time $t$ (h)", ylabel="Rate (s$^{-1}$)")
    s = spans(c.save(tmp_path / "f.pdf"))
    assert problems(tmp_path / "f.pdf") == ""
    letter = next(v for k, v in s.items() if k.startswith("a"))
    assert letter[2] == pytest.approx(8, abs=0.05) and "Bol" in letter[3] and "Nimbus" in s["10"][3]


@pytest.mark.parametrize("package", ["lmodern", "newtxtext,newtxmath"])
def test_the_fonts_of_other_papers_fit_as_well(tmp_path, package):
    """Their brackets rise higher, and their math comes from a font with another name."""
    if any(subprocess.run(["kpsewhich", f"{n}.sty"], capture_output=True).returncode for n in package.split(",")):
        pytest.skip(f"{package} is not installed")
    c = T.Canvas(200, 80, preamble=rf"\usepackage[T1]{{fontenc}}\usepackage{{{package}}}")
    c.panel(0, 0, 200, 80, "a", "Error $x^2$", xticks=[0, 1], yticks=[0, 1], xlabel="Views", ylabel=r"Error (\%)")
    assert check.figure(c.save(tmp_path / "f.pdf"))["problems"] == []


def test_a_card_in_space_carries_its_image_and_its_points(tmp_path):
    c = T.Canvas(120, 60)
    at = c.sheet(10, 10, 60, 30, np.zeros((4, 4)), lean=20, cmap="gray", thick=0)
    assert at(0, 0) == (30, 10) and at(1, 0) == (90, 10) and at(0, 1) == (10, 40)
    pix = pymupdf.open(c.save(tmp_path / "f.pdf"))[0].get_pixmap(dpi=72)
    assert pix.pixel(40, 25) == (0, 0, 0) and pix.pixel(13, 13) == (255, 255, 255)          # a leaning card, not a box


def test_cards_and_plates_stand_in_one_space(tmp_path):
    c = T.Canvas(200, 100)
    at = c.sheet(0, 10, 50, 40, np.random.rand(8, 8), rise=T.SLOPE * 50)
    left, right = c.model(70, 10, 60, 60, n=3, end=0.5)
    assert left == (70, 40) and right == (130, 40)
    everything = np.concatenate([p.get_xy() for p in c.front.patches[-12:]])       # three plates of four polygons
    assert everything[:, 0].min() == pytest.approx(70, abs=0.1) and everything[:, 0].max() == pytest.approx(130, abs=0.1)
    assert everything[:, 1].min() == pytest.approx(10, abs=0.1) and everything[:, 1].max() == pytest.approx(70, abs=0.1)
    (x0, y0), (x1, y1) = at(0, 0), at(1, 0)
    assert (y0 - y1) / (x1 - x0) == pytest.approx(T.SLOPE)
    assert check.figure(c.save(tmp_path / "f.pdf"))["problems"] == []


@pytest.mark.parametrize("w, h, n, end", [(42, 120, 4, 0.5), (26, 120, 2, 1), (40, 90, 3, 2), (12, 60, 1, 1), (60, 40, 4, 0.5)])
def test_a_network_stays_in_its_box(tmp_path, w, h, n, end):
    c = T.Canvas(200, 160)
    assert c.model(60, 20, w, h, n=n, end=end) == ((60, 20 + h / 2), (60 + w, 20 + h / 2))
    starts = [p.get_xy()[:, 0].min() for p in c.front.patches]
    assert starts == sorted(starts)                                           # no plate runs back into the one before it
    y, x = np.nonzero(check.pixels(pymupdf.open(c.save(tmp_path / "f.pdf"))[0], 288).min(2) < 200)
    assert 59 < x.min() / 4 and x.max() / 4 < 61 + w and 19 < y.min() / 4 and y.max() / 4 < 21 + h


def test_a_drawing_can_look_the_other_way(tmp_path):
    svg = tmp_path / "flag.svg"
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 10"><rect width="20" height="10" fill="#ccc"/>'
                   '<rect width="5" height="10" fill="#000"/></svg>')
    dark = []
    for flip in (False, True):
        c = T.Canvas(60, 30)
        c.icon(svg, 0, 0, w=60, calm=0, flip=flip)
        p = check.pixels(pymupdf.open(c.save(tmp_path / "f.pdf"))[0], 72)[:, :, 0] < 60
        dark.append(np.flatnonzero(p.any(0)).mean())
    assert dark[0] < 15 and dark[1] > 45


def test_a_drawing_fits_into_its_box(tmp_path):
    svg = tmp_path / "bar.svg"
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 10"><rect width="20" height="10" fill="#000"/></svg>')
    c = T.Canvas(60, 30)
    c.icon(svg, 10, 0, w=40, h=30, calm=0)
    p = check.pixels(pymupdf.open(c.save(tmp_path / "f.pdf"))[0], 72)[:, :, 0] < 128
    ys, xs = np.flatnonzero(p.any(1)), np.flatnonzero(p.any(0))
    assert (xs[0], xs[-1] + 1, ys[0], ys[-1] + 1) == pytest.approx((10, 50, 5, 25), abs=1)


def test_the_rows_of_a_plot_get_their_drawings(tmp_path):
    svg = tmp_path / "bird.svg"
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20"><circle cx="10" cy="10" r="9"/></svg>')
    c = T.Canvas(200, 90)
    ax = c.panel(0, 0, 200, 90, "a", "Species", xticks=[0, 1], yticks=[(0, "Wren"), (1, "Barn owl")], ylim=(1.5, -0.5),
                 xlabel="F1", drawings=[svg, svg])
    ax.scatter([0.5, 0.7], [0, 1], **T.filled(T.OURS))
    f = c.save(tmp_path / "f.pdf")
    names = pymupdf.open(f)[0].search_for("Barn owl")[0]
    for (_, x, y, w, h, *_), row in zip(c.icons, (0, 1)):
        assert names.x1 < x and x + w < c._box(ax)[0]
        assert y + h / 2 == pytest.approx(c.at(ax, None, row)[1], abs=0.1)
    assert names.x0 > 0 and check.figure(f)["problems"] == []


def test_several_drawings_are_searched_at_once(monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr(icons, "find", lambda q, limit: [dict(id="x:" + q, name=q, author="A", license="cc-0")] * 2)
    monkeypatch.setattr(icons, "show", lambda rows, path: seen.update(rows=rows))
    assert icons.main(["find", "corvus", "corax,", "pica", "pica"]) == 0
    assert [r[0]["name"] for r in seen["rows"]] == ["corvus corax", "pica pica"]
    assert " 3  cc-0           pica pica by A" in capsys.readouterr().out


def test_the_kit_lists_its_methods():
    r = subprocess.run([sys.executable, ROOT / "scripts" / "figaro.py"], capture_output=True, text=True)
    assert "panel(x, y, w, h, letter=None" in r.stdout and "_page" not in r.stdout and " object at " not in r.stdout


def test_dots_of_a_swarm_do_not_cover_each_other():
    v = np.random.default_rng(0).normal(0, 6, 60)
    y = T.beeswarm(v, 3)
    d = np.hypot(np.subtract.outer(v, v), np.subtract.outer(y, y))[~np.eye(60, dtype=bool)]
    assert d.min() >= 3 - 1e-6 and np.abs(y).max() < 25


def test_swarms_of_neighboring_rows_stay_apart(tmp_path):
    c = T.Canvas(200, 60)
    ax = c.axes(0, 0, 200, 60)
    ax.set(xlim=(0, 100), ylim=(0, 60))
    for row in (25, 35):                                                      # ten points apart
        c.swarm(ax, np.full(9, 50.0), row, T.OURS)
    c.save(tmp_path / "f.pdf")
    y = np.array([p.center[1] for p in c.front.patches])
    upper, lower = np.sort(y[:9]), np.sort(y[9:])
    assert abs(upper.mean() - lower.mean()) == pytest.approx(10, abs=0.1)
    assert max(upper.max(), lower.max()) - min(upper.min(), lower.min()) < 20 and np.ptp(upper) + 2 * 1.7 < 10


def test_a_swarm_without_room_is_found(tmp_path, capsys):
    for height in (60, 200):
        c = T.Canvas(200, height)
        ax = c.panel(0, 0, 200, height, xticks=[0, 1], yticks=[0, 1, 2, 3], xlabel="Views")
        for row in range(4):
            c.swarm(ax, [0.5, 0.5, 0.5, 0.5, 0.5, 0.51, 0.52], row, r=2)
        c.save(tmp_path / "f.pdf")
    low, high = capsys.readouterr().out.split("f.pdf:")[1:]
    assert re.search(r"crowded: the dots of 4 swarms cover each other. They have \d+ pt and need \d\d", low)
    assert "crowded" not in high


def test_a_swarm_can_stand_upright(tmp_path):
    c = T.Canvas(100, 100)
    ax = c.axes(0, 0, 100, 100)
    ax.set(xlim=(0, 2), ylim=(0, 10))
    c.swarm(ax, [5, 5, 9], 1, T.OURS, upright=True)
    c.save(tmp_path / "f.pdf")
    x, y = np.array([p.center for p in c.front.patches]).T
    assert sorted(y.round(3)) == [10, 50, 50] and x[2] == pytest.approx(50) and abs(x[0] - x[1]) > 3


def test_a_small_table_keeps_to_its_width(tmp_path):
    c = T.Canvas(200, 60)
    end = c.table(10, 5, 150, [["Method", "Error", "Time"], ["Ours", "1.2", "3"], ["Other", "2.4", "5"]], ours=1)
    s = spans(c.save(tmp_path / "f.pdf"))
    assert problems(tmp_path / "f.pdf") == "" and end == pytest.approx(5 + 3 * 1.55 * 7.5)
    assert s["Ours"][0] == pytest.approx(13, abs=0.1) and 150 < s["Time"][0] + 15 < 160


SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><style>.a{fill:#cc0000}</style>
<linearGradient id="g"><stop offset="0" stop-color="#000"/><stop offset="1" style="stop-color:#00f"/></linearGradient>
<switch><g><rect class="a" x="20" y="20" width="30" height="60"/><rect x="50" y="20" width="30" height="60" fill="url(#g)"/>
</g></switch></svg>"""


def test_a_drawing_is_placed_by_its_ink_and_takes_the_color_of_the_figure(tmp_path):
    (tmp_path / "d.svg").write_text(SVG)
    c = T.Canvas(120, 60)
    c.icon(tmp_path / "d.svg", 10, 10, h=30, calm=0)
    c.icon(tmp_path / "d.svg", 60, 10, h=30, calm=0, color=T.OURS)
    pix = pymupdf.open(c.save(tmp_path / "f.pdf"))[0].get_pixmap(dpi=72)
    assert pix.pixel(14, 25) == (204, 0, 0) and pix.pixel(32, 25) == (0, 0, 128) and pix.pixel(45, 25) == (255,) * 3
    for x in (64, 82):
        r, g, b = pix.pixel(x, 25)
        assert b > g > r                                                      # tones of one blue


def test_calm_colors_and_silhouettes():
    gray = icons.restyle(SVG, calm=1).decode()
    assert all(v[:2] == v[2:4] == v[4:] for v in re.findall(r'fill="#(\w{6})"', gray))
    plain = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><path d="M0 0h9v9z"/></svg>'
    assert T.OURS.lower() in icons.restyle(plain, T.OURS).decode()            # a silhouette takes the color itself


def test_hand_finished_art_replaces_the_drawn_art(tmp_path):
    hand = plt.figure(figsize=(1, 0.5))
    hand.add_artist(plt.Rectangle((0, 0), 1, 1, color="#FF0000"))
    hand.savefig(tmp_path / "hand.pdf")
    c = T.Canvas(72, 36)
    c.text(10, 20, "Word", color="#000000")
    pix = pymupdf.open(c.save(tmp_path / "f.pdf", art=tmp_path / "hand.pdf"))[0].get_pixmap(dpi=72)
    assert pix.pixel(60, 5) == (255, 0, 0)


def test_labels_become_live_text_for_illustrator():
    assert T.plain(r"\textbf{(a)} Error (\%)") == [("(a)", "bold", None), (" Error (%)", None, None)]
    assert T.plain(r"$\tau_{\mathrm{dec}}$") == [("\u03c4", "italic", None), ("dec", None, "sub")]
    assert T.plain(r"$-3$") == [("\u22123", None, None)]


# the checks ---------------------------------------------------------------------------------------------------------
def problems(pdf):
    return " | ".join(check.figure(pdf)["problems"])


def test_a_clean_figure_passes(tmp_path):
    c = T.Canvas(300, 130)
    ax = c.panel(0, 0, 280, 130, "a", "Error by budget", xticks=[0, 50, 100], yticks=[0, 10], xlabel="Labels",
                 ylabel=r"Error (\%)", right=40)
    ax.plot([0, 50, 100], [9, 5, 2], color=T.OURS)
    c.ends(ax, {"Ours": 2})
    assert problems(c.save(tmp_path / "f.pdf")) == ""


def test_a_word_on_a_line_is_found_and_one_on_a_flat_tint_is_not(tmp_path):
    c = T.Canvas(200, 60)
    c.rect(0, 0, 90, 60, fill=T.OURS_PALE, back=True)
    c.text(10, 30, "On a tint")
    c.text(110, 30, "On a line")
    c.line(100, 28, 190, 28)
    found = problems(c.save(tmp_path / "f.pdf"))
    assert "On a line" in found and "On a tint" not in found


def test_words_that_touch_or_leave_the_page_are_found(tmp_path):
    c = T.Canvas(200, 60)
    c.text(20, 30, "One word")
    c.text(30, 32, "Another")
    c.text(185, 50, "Cut off")
    c.text(0, 50, "At the edge, not cut")
    found = problems(c.save(tmp_path / "f.pdf"))
    assert "touching: 'One word' and 'Another'" in found and "edge of the page: 'Cut off'" in found


def test_an_axis_label_that_crowds_the_tick_labels_is_found(tmp_path):
    found = []
    for gap in (0.4, 3):
        c = T.Canvas(100, 100)
        c.text(20, 50, "Upwards", rotate=True)                                # its base line is at 20 + 0.66 * 7.5
        c.text(20 + 0.66 * 7.5 + gap, 50, "2000", valign="middle")
        found.append(problems(c.save(tmp_path / "f.pdf")))
    assert "touching" in found[0] and found[1] == ""


def test_an_empty_part_of_the_page_is_found_when_the_figure_is_saved(tmp_path, capsys):
    for width in (200, 400):
        c = T.Canvas(400, 100)
        c.panel(0, 0, width, 100, "a", "Error", xticks=[0, 1], yticks=[0, 1], xlabel="Views", ylabel="Error")
        c.save(tmp_path / "f.pdf")                                            # the inside of a plot is not empty
    half, full = capsys.readouterr().out.split("f.pdf:")[1:]
    assert re.search(r"empty: (19\d|200) x (9\d|100) pt at \(20\d, \d\)", half) and "empty:" not in full
    assert "0 problems" in full and "f.png" in full                           # then it sends the eye to the preview


def test_an_empty_strip_at_an_edge_is_found(tmp_path, capsys):
    for height in (100, 82):
        c = T.Canvas(200, height)
        c.panel(0, 0, 200, 80, "a", "Error", xticks=[0, 1], yticks=[0, 1], xlabel="Views", ylabel="Error")
        c.save(tmp_path / "f.pdf")
    low, full = capsys.readouterr().out.split("f.pdf:")[1:]
    assert re.search(r"empty: 2\d pt along the bottom edge", low) and "empty:" not in full


def test_dots_and_bars_that_a_plot_cuts_off_are_found(tmp_path, capsys):
    c = T.Canvas(420, 100)
    a = c.panel(0, 0, 200, 100, "a", "Dots", xticks=[0, 1], yticks=[0, 1], ylim=(0, 1.1), xlabel="Views")
    a.scatter([0.2, 0.5, 0.7], [0.3, 1.4, 0], s=30, **T.filled(T.OURS))
    a.plot([-5, 5], [-5, 5], color=T.GRAY)                                    # a guide may run through the whole plot
    a.axhline(0.5)
    a.fill_between([0, 1], [0, 0], [2, 2], color=T.GRAY_PALE)
    b = c.panel(220, 0, 200, 100, "b", "Bars", xticks=[0, 1], yticks=[0.5, 1], ylim=(0.4, 1.1), xlim=(-0.5, 1.5),
                xlabel="Views")
    b.bar([0, 1], [0.7, 0.9], **T.filled(T.OURS))                             # they start at 0, so their lengths mislead
    c.save(tmp_path / "f.pdf")
    found = capsys.readouterr().out
    assert "cut off by its plot: 1 of 3 dots, the first at (0.5, 1.4)" in found
    assert "cut off by its plot: 2 of 2 bars" in found and "2 problems" in found


def test_a_dot_on_the_edge_of_a_plot_is_drawn_whole(tmp_path):
    c = T.Canvas(200, 100)
    ax = c.panel(0, 0, 200, 100, xticks=[0, 1], yticks=[0, 1], xlim=(0, 1), ylim=(0, 1))
    ax.scatter([0.5], [0], s=60, color=T.OURS)
    pdf = c.save(tmp_path / "f.pdf")
    x, y = c.at(ax, 0.5, 0)
    assert np.abs(check.pixels(pymupdf.open(pdf)[0], 72)[int(y) + 2, int(x)] - (31, 90, 160)).max() < 30


def test_an_arrow_out_of_line_is_found(tmp_path, capsys):
    ends = np.array([(20, 40), (100, 41.0)])
    for points, kw, found in ((ends, {}, True), (ends, {"slant": True}, False), ([(20, 40), (100, 40)], {}, False)):
        c = T.Canvas(200, 100)
        c.arrow(points, **kw)
        c.arrow([(120, 20), (160, 20), (160, 60)])                            # turns a corner
        c.arrow([(150, 90), (170, 72)])                                       # points at something
        c.save(tmp_path / "f.pdf")
        assert ("out of line: 1 arrow, from (20, 40) to (100, 41)" in capsys.readouterr().out) == found
    assert ends[1].tolist() == [100, 41]                                      # the points of the caller stay


def test_questions_follow_when_a_program_finds_nothing(tmp_path, capsys):
    for x in (20, 195):                                                       # the second word leaves the page
        c = T.Canvas(200, 12)
        c.rect(0, 0, 200, 12, T.GRAY_PALE)
        c.text(x, 9, "Encoder")
        c.save(tmp_path / "f.pdf")
    good, bad = capsys.readouterr().out.split("f.pdf:")[1:]
    assert "0 problems" in good and "f.png" in good and good.count("?") >= 4
    assert "1 problem\n" in bad and "f.png" in bad and "?" not in bad


def test_mixed_sizes_fonts_and_type_3_are_found(tmp_path):
    with plt.rc_context({"pdf.fonttype": 3, "font.family": "DejaVu Sans"}):
        fig = plt.figure(figsize=(3, 1))
        fig.text(0.1, 0.5, "Large title", size=12)
        fig.text(0.1, 0.1, "many small words of a figure", size=6)
        fig.text(0.6, 0.8, "serif", size=6, family="DejaVu Serif")
        fig.savefig(tmp_path / "f.pdf")
    found = problems(tmp_path / "f.pdf")
    assert "12" in found and "Type 3" in found and "Serif" in found


def test_a_paper_is_measured(tmp_path):
    c = T.Canvas(300, 60)
    c.text(20, 30, "A word of the figure and some more of them")
    c.save(tmp_path / "f.pdf")
    line = "These words only fill the page so that the size of the text can be read from it. " * 12
    pdf = latex(tmp_path, line + r"\begin{figure}[h]\centering\includegraphics[width=200bp]{f.pdf}"
                r"\caption{\small The caption of the figure in smaller type.}\end{figure}" + line)
    m = check.paper(pdf)
    assert m["text"][0] == pytest.approx(10, abs=0.1) and m["width"] == pytest.approx(345 * 72 / 72.27, abs=3)
    assert m["figures"]["Figure 1"]["words"] == pytest.approx(5.0, abs=0.1)       # 7.5 pt, scaled by 200/300


# the tables ---------------------------------------------------------------------------------------------------------
def test_a_fitted_table_is_as_wide_as_the_line(tmp_path):
    shutil.copy(ROOT / "assets" / "tables.tex", tmp_path)
    pdf = latex(tmp_path, r"\noindent\fitline{4}{\begin{tabular}{lccc}\toprule Method & Valid & Passed & "
                r"\multicolumn{1}{c}{A long heading} \\ \grouprow{4}{Group} \\ Ours & \yes & \strip{2}{5}{2/5} & 0.91 \\"
                r"Other & \no & \strip{5}{5}{5/5} & 0.40 \\ \bottomrule\end{tabular}}", r"\input{tables}")
    page = pymupdf.open(pdf)[0]
    rules = [d["rect"] for d in page.get_drawings() if d["rect"].width > 200 and d["rect"].height < 1.5]
    width = 345 * 72 / 72.27
    assert rules and all(r.width == pytest.approx(width, abs=0.3) for r in rules)
