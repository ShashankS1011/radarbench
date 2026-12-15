#!/usr/bin/env python3
"""Build the Colab notebooks from the tutorial pages (docs/tutorials/*.md).

The tutorial markdown is the single source of truth. Each page becomes one
notebook, notebooks/<same name>.ipynb:

* prose          -> markdown cells (relative links rewritten to the docs site,
                    so they work on Colab);
* ```python      -> code cells, in the same order;
* ```text        -> a short "Expected output" markdown cell under its code cell
                    (what the page shows), so a reader can compare;
* hidden plots   -> code cells. A page may carry notebook-only plotting code
                    in an HTML comment, which the docs site does not show
                    (no code fence inside, so the site's Markdown leaves it alone):

                        <!-- notebook-code
                        import matplotlib.pyplot as plt
                        ...
                        -->

Two cells are added at the top: a short "how to use this notebook" cell, and
a cell that installs the package when it is not already importable (Colab
starts with an empty environment). Notebooks are written with no outputs, to
keep the repository light; run them to see results.

Usage (from the repository folder):

    python notebooks/build_notebooks.py           # (re)write every notebook
    python notebooks/build_notebooks.py --check   # exit 1 if any notebook is out of date

Run it again after editing a tutorial, and after the package rename (the
install/import lines are taken from the tutorials' own ``import ... as orad``
line, so they follow the rename automatically).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "docs" / "tutorials"
OUT = ROOT / "notebooks"
REPO = "fahmeddd/radarbench"
SITE = "https://fahmeddd.github.io/radarbench/"
RAW = f"https://raw.githubusercontent.com/{REPO}/main/docs/"
INSTALL_SPEC = f"radarbench[plot] @ git+https://github.com/{REPO}"

# Either a fenced block (info string, body) or a hidden notebook-only code comment (body).
FENCE = re.compile(r"```([^\n]*)\n(.*?)```|<!-- notebook-code\n(.*?)\n-->", re.S)
BADGE = re.compile(r"^\[!\[Open in Colab\]\([^)]*\)\]\([^)]*\)\s*\n", re.M)
LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)")


def colab_url(stem: str) -> str:
    return f"https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{stem}.ipynb"


def badge(stem: str) -> str:
    """The markdown badge line used in the tutorial pages and the README."""
    return f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url(stem)})"


def _site_link(target: str, image: bool) -> str:
    """Rewrite a link relative to docs/tutorials/ into an absolute URL that works on Colab."""
    if "://" in target or target.startswith(("#", "mailto:")):
        return target
    path, _, anchor = target.partition("#")
    rel = (TUTORIALS / path).resolve().relative_to((ROOT / "docs").resolve()).as_posix()
    if image:
        return RAW + rel
    if rel.endswith(".md"):
        rel = rel[:-3] + "/"
        rel = "" if rel == "index/" else rel
    return SITE + rel + (f"#{anchor}" if anchor else "")


def _fix_links(text: str) -> str:
    return LINK.sub(lambda m: f"{m.group(1)}[{m.group(2)}]({_site_link(m.group(3), bool(m.group(1)))})", text)


def package_name(md: str) -> str:
    m = re.search(r"^import (\w+) as (?:orad|rb)\b", md, re.M)
    if not m:
        raise SystemExit("tutorial has no 'import <package> as orad' (or 'as rb') line")
    return m.group(1)


def build(md_path: Path) -> nbformat.NotebookNode:
    md = md_path.read_text(encoding="utf-8")
    pkg = package_name(md)
    stem = md_path.stem
    md = BADGE.sub("", md)

    cells = []

    def add_markdown(text: str) -> None:
        text = text.strip()
        if text and text != "---":
            cells.append(nbformat.v4.new_markdown_cell(_fix_links(text)))

    title, _, body = md.partition("\n")
    cells.append(nbformat.v4.new_markdown_cell(
        f"{title}\n\n"
        f"*This notebook is generated from the RadarBench tutorial page "
        f"[{stem}]({SITE}tutorials/{stem}/). Same text, same code, same checks.*\n\n"
        "**How to use it.** A notebook mixes text with *cells* of Python code. Click a code cell and "
        "press **Shift + Enter** to run it; run them **in order, top to bottom**, because each cell "
        "uses results from the ones before. The first code cell installs RadarBench (about a minute on "
        "Colab); nothing needs installing on your own computer.\n\n"
        "**How to read the results.** Every radar result is checked against the *truth* of the simulation "
        "with `assert` lines: range **and velocity** (Doppler vs truth). If a check fails, the cell stops with "
        "an `AssertionError` that says which one. Under many cells you will also see an *Expected output* "
        "box: what the tutorial page shows, for comparison. The last digit may differ between versions."))
    cells.append(nbformat.v4.new_code_cell(
        "# Install RadarBench if it is not already available (Colab starts empty).\n"
        "import importlib.util, subprocess, sys\n"
        f"if importlib.util.find_spec({pkg!r}) is None:\n"
        f"    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', {INSTALL_SPEC!r}])\n"
        f"import {pkg}\n"
        f"print('RadarBench', {pkg}.__version__, 'is ready')"))

    pos = 0
    for m in FENCE.finditer(body):
        add_markdown(body[pos:m.start()])
        if m.group(3) is not None:  # hidden notebook-only code
            info, code = "python", m.group(3).rstrip("\n")
        else:
            info, code = m.group(1).strip(), m.group(2).rstrip("\n")
        if info == "python":
            cells.append(nbformat.v4.new_code_cell(code))
        elif info == "text":
            cells.append(nbformat.v4.new_markdown_cell("*Expected output (from the tutorial page):*\n\n"
                                                       "```text\n" + code + "\n```"))
        else:  # bash, bibtex, plain diagrams: show as text
            cells.append(nbformat.v4.new_markdown_cell(f"```{info}\n{code}\n```"))
        pos = m.end()
    add_markdown(body[pos:])

    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["colab"] = {"provenance": [], "name": f"{stem}.ipynb"}
    for i, c in enumerate(nb.cells):  # stable ids, so rebuilding an unchanged page changes nothing
        c["id"] = f"{stem[:2]}-{i:03d}"
    return nb


def render(nb) -> str:
    return nbformat.writes(nb) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="only report out-of-date notebooks")
    args = ap.parse_args(argv)
    stale = []
    for md_path in sorted(TUTORIALS.glob("[0-9][0-9]_*.md")):
        target = OUT / f"{md_path.stem}.ipynb"
        text = render(build(md_path))
        if target.exists() and target.read_text(encoding="utf-8") == text:
            continue
        stale.append(target.name)
        if not args.check:
            target.write_text(text, encoding="utf-8")
    if args.check:
        if stale:
            print("out of date (run python notebooks/build_notebooks.py):", ", ".join(stale))
            return 1
        print("all notebooks up to date")
        return 0
    print("wrote:", ", ".join(stale) if stale else "nothing (all up to date)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
