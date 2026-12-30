---
name: figaro
description: Make or restyle the figures and tables of a paper so that they look like a leading journal set them and not like an AI drew them. matplotlib draws the data, LaTeX sets every word in the fonts of the paper, open drawings of real things are found on the web and brought into one style, Adobe Illustrator (optional) keeps an editable copy, and a script finds covered words, overlaps, wrong sizes and wrong fonts. Use it whenever someone makes, redraws, polishes or reviews a figure, plot, schematic, method overview, Figure 1, graphical abstract or table for a paper, thesis, preprint or LaTeX document, needs icons or illustrations for one, or says that a figure looks ugly, cheap, flat, cluttered, empty, generic or AI-made, that its words are too big, too small or in another font than the text, that a legend covers the data, or that it should look like Nature, PNAS, ICML or NeurIPS, even if they do not name this skill. Not for dashboards, web charts or slides.
license: MIT
compatibility: Python 3.10+ with numpy, matplotlib and PyMuPDF, and a LaTeX installation. The web for drawings, and Adobe Illustrator on macOS, are optional.
metadata:
  version: "1.0.0"
---

# Figaro

A figure looks expensive when it looks like a part of the page: the letters of the text, the edges of the text, real data in every corner, and nothing that is only decoration.

## Steps

1. **Measure the page.** `python scripts/check.py --paper paper.pdf` prints the sizes of text and captions, the widths, and the size of the words in every figure. Without a PDF, see `references/venues.md`.
2. **Write the plan as a comment at the top of the script**, before any code: one sentence for the figure, one for each panel, and every step of the method with what shows it.

   ```python
   # Total variation needs 12 X-ray views where least squares needs 48.
   # a  how it works: patient (drawing) > X-ray source (drawing) > views (data) > network (plates) > slice (data)
   # b  the main result: error by number of views, with the line below which doctors accept a slice
   ```

   Take the steps from the text about the method, not from the data files, which hold only the end of it. Every animal, organ, cut, stain, instrument and network that the text names is a step. What has no data gets a drawing or is computed, and none is left out.

   Each panel has its own job: how it works, the main result, a comparison, a limit. Drop a panel that repeats another. Choose the axes that make its sentence visible at a glance, and draw the comparison itself: the reference line, the point where a goal is reached, the region that matters.
3. **Plan the page.** One panel leads and gets half of the room or more. A method takes the full width as one flow from left to right, see "Schematics". Fetch the drawings of the plan now with `scripts/icons.py`: the animals, the organs, the instruments. Sketch the boxes in points and fill the width.
4. **Draw** with `scripts/figaro.py`. Copy the files of `scripts/` next to the figure scripts of the paper. `python figaro.py` lists every method with its arguments. Before the first figure, look at `examples/src/tomography.png` and read `examples/tomography.py`.
5. **Check, look, repair.** `save` prints what a program can find: covered, crowded and cut words, empty places, data that a plot cuts off, mixed sizes and fonts. Repair all of it. With 0 problems it prints the questions that only eyes can answer, and the other half of the work begins: open the preview `src/NAME.png`, zoom into each panel, hold it against the plan, answer them, and repair again. The first version is never the last. Expect three or four rounds.
6. **Include it** with `\includegraphics{NAME.pdf}` and no width, so that nothing is scaled. Compile, and look at the page at 100%, next to its caption.

## Drawing

```python
from figaro import Canvas, OURS, GRAY, filled

c = Canvas(486, 140, size=7.5, preamble=r"\usepackage{times,amsmath,amssymb}")  # points, and the fonts of the paper
ax = c.panel(0, 0, 230, 140, "a", "Error by budget", xticks=[0, 50, 100], yticks=[0, 5, 10],
             xlabel="Labels", ylabel=r"Error (\%)", right=36)                   # matplotlib axes, words by LaTeX
ax.plot(n, ours, color=OURS, lw=1.8)
ax.plot(n, other, color=GRAY, lw=1.2)
c.ends(ax, {"Ours": ours[-1], "Other": other[-1]})                              # names at the ends of the curves
c.save("figures/fig1.pdf")
```

| | |
|---|---|
| `panel`, `columns` | a plot with all its words inside the box x, y, w, h, and the boxes of a row |
| `axes`, `ticks`, `title` | the parts of a panel, for images and layouts of your own |
| `text`, `label`, `ends`, `key` | words on the page, at a data point, at the ends of curves, a key |
| `sheet`, `model` | data on a card in space, alone or in a stack, and a network as plates in the same space |
| `icon` | a drawing from the web, in the colors of the figure |
| `zoom`, `at` | thin lines from a part to its enlarged view, and the place on the page of a data point |
| `swarm`, `table`, `scale` | every run as a dot, in rows or `upright=True`, a small ruled table, a color scale |
| `rect`, `dot`, `line`, `path`, `arrow` | shapes, `back=True` puts them behind the plots |
| `filled`, `dark`, `pale` | the style of a filled mark, its outline, a tint |

Lengths are points from the top left corner. Words are LaTeX, so math works and `%` is `\%`. For Nature and its family: `Canvas(519, 200, **NATURE)`.

## Schematics

A row of boxes with words in them is the mark of a generated figure. Show the thing itself:

- **Real data at every step.** The input, what each step does to it, and the output, as images, signals or samples from the actual run. If there are none, compute them. They carry the richness of the figure, so show them large and sharp, a signal on an empty floor (spectrogram, microscopy, sky) in the dark map `DEEP`. The first row of an image is drawn at its top, so turn a spectrogram around, `image[::-1]`. Text is data too: every word gets its cell, and the fill says what happened to it.
- **One space.** Stand the data on cards, `sheet(..., rise=SLOPE * w)`, and draw a network as plates, `model(...)`, with its real activations if you can run it. They share one slope, so the whole method happens in one space. A stack says "many", an outline in the strong color says "this one". What the reader compares, such as the outputs of several methods, stays flat.
- **Drawings only for things that exist**: the animal, the organ, the instrument, the patient. `python scripts/icons.py find "mus musculus, tyto alba"` searches two open libraries and shows the hits in `found.png`, `get` downloads them and records their credits. Rows of a plot that are such things, like species or organs, get their drawings too, `panel(..., drawings=[...])`. Take all drawings of a figure from one library, and let `icon` bring them together with `calm=0.2`, or with `color=OURS` for tones of one color. Never an icon for an idea, such as a brain for a model, a gear for a step or a target for a goal.
- **Every drawing is true.** A human organ in a study of animals is an error, however nice it looks. If the libraries have only the wrong species, compute the thing from open data: an organ from an atlas, a protein from the PDB, a coast from Natural Earth. Write the source and its terms into `CREDITS.md`. Never build it from ellipses, leave it out instead.
- **Few thin arrows** of one kind, level or with a corner, each a real flow, with a word of what is done where it is not obvious.

## Rules

**Words.** One size in all figures, five sixths of the caption: 7.5 pt for a 9 pt caption. A single word with white around it looks larger than the same size in a paragraph, so equal sizes look too big. The typeface of the paper. Only panel letters are bold. Sentence case, black. One to four words per label, for words name and the caption explains. No sentences and no claims as titles. A name stands next to its curve, `ends` or `label` do it. A method is named in one panel, and its color speaks for it in the others. A key is the last resort and never covers data. Three to five ticks, with units and percent signs in the axis label. No words on a photograph: the length of its scale bar goes below it or into the caption.

**Color.** One color, one meaning, in the whole paper. One strong color for your method, grays for the rest, green and red only for pass and fail and with a second cue. Flat and opaque. `BLUES` for matrices and densities, never a rainbow.

**Marks.** Every filled mark has a thin outline in a darker tone of its own color, `filled` does it. This is most of what people call finish. Your method 1.8 pt, the others 1.2 pt, guides 0.5 pt. A left and a bottom axis, no grid. Show the spread or every run, and say in the caption what it is and how many runs there are.

**Layout.** The figure is as wide as the text. Panels in a row share their top and bottom lines. No empty corners: enlarge the plot or show more of the data, never enlarge the words.

**What looks generated.** Pastel boxes with round corners, a network of circles and lines, an animal or an instrument put together from ellipses and rectangles, emoji and stock icons, numbered circles, gradients and shadows, big floating numbers, a title that praises the result, a legend box, default colors, a sans serif font beside a serif text, many bold words.

## Tables

`\input{assets/tables.tex}` in the preamble. `\fitline{7}{\begin{tabular}...}` makes a table of 7 columns as wide as the text, `\grouprow` names a group on a pale band, `\oursrow` tints your row, `\yes` and `\no` are the one check and the one cross, `\strip{2}{15}{2/15}` draws a count. Center numbers under centered headings, use only horizontal rules, set only the best value in bold.

## Illustrator

`c.save(..., ai=True)` also writes `src/NAME.ai`, with the shapes on one layer and live text on another. It is for changes by hand, the look does not come from it. To bring such changes back, hide the layer "words", save a PDF, and call `c.save(..., art="finished.pdf")`: LaTeX sets the words again.

## Restyling

Never change a number, an order, a name or a caption, and compare the numbers of the old and the new file with a script. Keep the height, so that the page breaks stay. Restyle all figures of a paper together, they must look like one hand.
