# Sizes by venue

A PDF of your own paper is the better source: `python scripts/check.py --paper paper.pdf`. The numbers below are from the official templates and art guides, read in December 2026. One inch is 72 points.

| venue | full width | one column | captions | words in figures | typeface |
|---|---|---|---|---|---|
| ICML 2026 | 486 pt (6.75 in) | 234 pt (3.25 in) | 9 pt | 7.5 pt | Times |
| NeurIPS 2025, ICLR 2026 | 396 pt (5.5 in) | | 10 pt | 8.5 pt | Times |
| Nature | 519 pt (183 mm) | 252 pt (89 mm) | | 5 to 7 pt | Helvetica or Arial |
| PNAS | 505 pt (178 mm) | 247 pt (87 mm) or 323 pt (114 mm) | | 6 to 8 pt or more | one standard font, such as Helvetica or Times |

- **Conferences** have no rule for the words in figures. Five sixths of the caption is what looks equal to it.
- **Nature** wants panel letters of 8 pt, bold, upright and lowercase, all other words between 5 and 7 pt, live text and vector lines. `Canvas(519, 200, **NATURE)` does it. ([artwork guide](https://www.nature.com/documents/nature-final-artwork.pdf))
- **PNAS** wants one font in all figures, embedded, and at most 22.5 cm of height. ([art guide](https://www.pnas.org/pb-assets/authors/digitalart-1675347574760.pdf))

## Preambles

| the paper uses | `preamble=` |
|---|---|
| Times (ICML, NeurIPS, ICLR) | `r"\usepackage{times,amsmath,amssymb}"` |
| Computer Modern (plain `article`) | `r"\usepackage[T1]{fontenc}\usepackage{lmodern,amsmath,amssymb}"` |
| Times with matching math | `r"\usepackage{newtxtext,newtxmath}"` |
| any font on your computer | `r"\usepackage{fontspec}\setmainfont{Source Serif 4}"` with `engine="xelatex"` |

Take the lines that set the fonts from the preamble of the paper itself when it has them.
