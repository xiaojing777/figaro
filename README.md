# Figaro

Figaro is the barber of Seville, and everyone comes to him to look good. This one takes care of the figures and tables of your paper, so that they look like a journal set them, not like an AI drew them.

A skill for Claude Code, Codex, Cursor and other agents, and a Python kit that also works on its own. [Install](#install) · [Use](#use)

**Without Figaro**

![A method figure made without Figaro](examples/comparison/birds/opus/without.png)

**With Figaro**

![The same figure made with Figaro](examples/comparison/birds/opus/with.png)

Same request, same data, same model (Claude Opus 5.6), each in a new session. A second study, by Claude Sonnet 5.6:

**Without Figaro**

![An overview of a study made without Figaro](examples/comparison/cells/sonnet/without.png)

**With Figaro**

![The same overview made with Figaro](examples/comparison/cells/sonnet/with.png)

<sub>Image credit: the brain and its sections from the [Allen Institute](https://atlas.brain-map.org), the mouse and the microscope from [Servier](https://smart.servier.com), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), colors changed.</sub>

[All six pairs, with their requests, data and scripts](examples/comparison)

## Install

Claude Code:

```
/plugin marketplace add xiaojing777/figaro
/plugin install figaro@figaro
```

Codex, Cursor and many others:

```
npx skills add xiaojing777/figaro
```

Or clone the repository into the skills folder of your agent, such as `~/.claude/skills/figaro`.

You need Python 3.10 or newer, `pip install -r requirements.txt`, and LaTeX. Illustrator is optional. Tested on macOS and Linux.

## Use

Ask in plain words:

- "Make Figure 1 from results.csv, as wide as the text of paper.pdf."
- "Redraw fig2.py. It looks generated."
- "Check the words in all figures of paper.pdf."

## What makes the difference

1. **LaTeX sets every word**, in the typeface of the paper. One size in all figures, five sixths of the caption, because a word with white around it looks larger than the same word in a paragraph.
2. **The data are the illustration.** A method is drawn with its real inputs and outputs on cards in space, and a network as plates, not as boxes with words.
3. **Drawings only for things that exist**, found in open libraries or computed from open data, brought into one look, with their credits.
4. **One color, one meaning.** A strong color for your method, grays for the rest, a thin darker outline around every filled mark.
5. **Names stand next to the curves.** No legend covers the data, and no corner is empty.
6. **A script finds what the eye misses**: covered, crowded and cut words, empty places, data that a plot cuts off, mixed sizes, foreign fonts. Then it asks what only the eye can answer.
7. **Illustrator keeps an editable copy.** Change it by hand, and LaTeX sets the words again.

## Without an agent

```python
from figaro import Canvas, OURS, GRAY            # copy scripts/ next to your figure scripts

c = Canvas(486, 140)                             # the text width of an ICML paper, in points
ax = c.panel(0, 0, 230, 140, "a", "Error by budget", xticks=[0, 50, 100], yticks=[0, 5, 10],
             xlabel="Labels", ylabel=r"Error (\%)", right=36)
ax.plot(n, ours, color=OURS, lw=1.8)             # the axes are plain matplotlib
ax.plot(n, other, color=GRAY, lw=1.2)
c.ends(ax, {"Ours": ours[-1], "Other": other[-1]})
c.save("figures/fig1.pdf")
```

```
python scripts/check.py fig1.pdf                 # what is wrong with a figure
python scripts/check.py --paper paper.pdf        # sizes and fonts of a paper and its figures
python scripts/icons.py find lung                # drawings with open licenses
```

[examples/tomography.py](examples/tomography.py) makes this figure in 59 lines:

![A computed tomography figure](examples/src/tomography.png)

The rules are in [SKILL.md](SKILL.md), the sizes of ICML, NeurIPS, ICLR, Nature and PNAS in [references/venues.md](references/venues.md).

## Credits

- Drawings come from [Bioicons](https://bioicons.com) and [PhyloPic](https://www.phylopic.org). Each keeps its own license, see the `CREDITS.md` next to it. The lung is from Servier, CC BY 3.0. The mouse brain is free for noncommercial use, see its [credits](examples/comparison/cells/sonnet/CREDITS.md).
- The habit of writing the claim of a figure and the job of each panel first is also taught by [nature-skills](https://github.com/Yuan1z0825/nature-skills), a good companion for papers in Nature style.

MIT License, for everything but the drawings and the brain.
