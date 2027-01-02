# The paper: GVirtuS, middleware and applications

*A document of some pages for those who ask whether their application would work with a remote GPU, and how fast. The
result is [GVirtuS_Middleware_and_Applications.pdf](../GVirtuS_Middleware_and_Applications.pdf).*

| File | Content |
| --- | --- |
| `main.tex` | the text, and the description of the charts |
| `references.bib` | the publications cited, with metadata from Crossref and arXiv. Look up a new one by its DOI, never write it from memory |
| `measurements.py` | writes `data/` from the measurements of [`examples`](../../examples) and [`docs/data`](../data) |
| `data/` | written by the script: do not edit. It is kept here so that the directory can be given to Overleaf as it is |
| `build.py` | `data/`, then the PDF, if something changed |

```bash
python3 docs/GVirtuS_Middleware_and_Applications/build.py
```

It needs Python 3, and `latexmk` with pdfLaTeX. `--check` changes nothing, and fails if the data or the PDF are older
than their sources; `--force` makes the PDF again.

## The authors are hidden for now

In `main.tex`, `\authorsfalse` leaves the authors and their affiliations out of the title, the header and the properties of
the PDF. `\authorstrue` shows them. The names stay in the source, and in the references.

## When to update it

With each change of features, performance or behaviour, in the same commit. The charts, the tables and most of the numbers
in the text follow the measurements. What does not follow by itself is the text: read the sections that the change
concerns, the questions and the limitations, and the few numbers written in `main.tex`, which come from
[`docs`](../README.md) and from the README of the examples.

## The PDF follows its sources

The workflow [`paper.yml`](../../.github/workflows/paper.yml) runs when a push to `development` changes this directory or
the measurements. If the PDF was not made from the sources that are there, it makes it and commits it. The PDF contains
a digest of `main.tex`, `references.bib` and `data/`, which says so, whatever the version of TeX. After such a commit, `git pull` before
you go on.
