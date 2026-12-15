"""Blip, the RadarBench robot, guides every tutorial: on the docs site and in the Colab notebooks.

Why: the tips are written once, in the tutorial pages, as a standard admonition
(``!!! tip blip "Blip's ..."``) that the docs site renders as a tip box, and
notebooks/build_notebooks.py turns each one into an HTML markdown cell (Blip's
head beside a speech bubble). These tests check that

* every tutorial has at least 3 tips, each short (1-3 sentences), and every
  notebook carries them all plus Blip's welcome cell at the top;
* the notebook HTML is well formed, uses no scripts or event handlers (Colab
  and Jupyter strip those), and has no blank line inside (a blank line would
  end the HTML block and break the cell);
* every image URL points at a file that exists in this repository;
* a tip that talks about accuracy against the truth mentions velocity next to range;
* the notebooks are rebuilt (``build_notebooks.py --check``).

Whether the notebooks still execute is checked by tests/test_notebooks.py.
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
TUTORIALS = sorted((DOCS / "tutorials").glob("[0-9][0-9]_*.md"))
NOTEBOOKS = ROOT / "notebooks"

nbformat = pytest.importorskip("nbformat")
sys.path.insert(0, str(NOTEBOOKS))
import build_notebooks as bn  # noqa: E402

TIP_LINE = re.compile(r'^!!! tip blip "[^"]+"$', re.M)


def tips(md_path: Path) -> list[tuple[str, str]]:
    md = md_path.read_text(encoding="utf-8")
    return [(t, b) for kind, t, b in bn.split_blip_tips(md) if kind == "blip"]


def html_ok(fragment: str) -> ET.Element:
    """Parse as XML: catches unclosed tags, bad nesting and stray '&' or '<'."""
    assert "\n\n" not in fragment, "a blank line inside the HTML ends the block in Jupyter/Colab"
    assert not re.search(r"<\s*(script|iframe|style|object|embed)\b", fragment, re.I), "no active content"
    assert not re.search(r"\son\w+\s*=", fragment, re.I), "no event-handler attributes"
    assert "javascript:" not in fragment.lower()
    return ET.fromstring(f"<root>{fragment}</root>")


def image_paths(root: ET.Element) -> list[str]:
    srcs = [img.get("src") for img in root.iter("img")]
    assert srcs, "Blip's picture is missing"
    rel = []
    for src in srcs:
        assert src.startswith(bn.RAW), f"{src} is not a raw GitHub URL of this repository's docs/"
        rel.append(src[len(bn.RAW):])
    return rel


def test_blip_images_exist_and_are_crisp_pixel_art():
    from PIL import Image

    for rel in (bn.BLIP_HEAD, bn.BLIP_BODY):
        assert (DOCS / rel).is_file(), f"docs/{rel} is missing"
    head = Image.open(DOCS / bn.BLIP_HEAD)
    assert head.size == (104, 104) and head.mode == "RGBA"   # 26 x 26 sprite pixels at 4x
    # nearest-neighbour scaling: every 4 x 4 block is one flat colour
    px = head.load()
    for y in range(0, 104, 4):
        for x in range(0, 104, 4):
            assert len({px[x + i, y + j] for i in range(4) for j in range(4)}) == 1


@pytest.mark.parametrize("md", TUTORIALS, ids=lambda p: p.stem)
def test_tutorial_has_three_to_six_short_blip_tips(md):
    found = tips(md)
    assert len(found) >= 3, f"{md.name}: Blip needs at least 3 tips"
    assert len(found) <= 6, f"{md.name}: too many Blip tips; one idea each, used sparingly"
    assert len(TIP_LINE.findall(md.read_text(encoding="utf-8"))) == len(found)
    for title, body in found:
        assert title.startswith("Blip"), title
        assert 15 <= len(body.split()) <= 70, f"{md.name}: tip too long or empty: {body[:60]}"
        sentences = re.findall(r"[.!?](?:\s|$)", body.replace("...", ""))
        assert 1 <= len(sentences) <= 4, f"{md.name}: keep a tip to 1-3 sentences: {body[:60]}"
        assert "$" not in body, "no TeX in tips: notebooks show them as HTML"


@pytest.mark.parametrize("md", TUTORIALS, ids=lambda p: p.stem)
def test_accuracy_tips_mention_velocity_next_to_range(md):
    for _, body in tips(md):
        low = body.lower()
        if re.search(r"\brange\b", low) and re.search(r"truth|error|matched|accura", low):
            assert "velocity" in low, f"{md.name}: an accuracy tip must mention velocity: {body[:70]}"


def test_tips_avoid_private_terms():
    terms_file = ROOT / ".team" / "separation_terms.txt"
    if not terms_file.exists():
        pytest.skip("separation list is private and not in every checkout")
    terms = [t.strip().lower() for t in terms_file.read_text().splitlines()
             if t.strip() and not t.startswith("#")]
    text = " ".join(b.lower() for md in TUTORIALS for _, b in tips(md))
    text += " " + bn.welcome_cell("# T", "00_x", "").lower()
    for term in terms:
        assert not re.search(rf"\b{re.escape(term)}\b", text), term


@pytest.mark.parametrize("md", TUTORIALS, ids=lambda p: p.stem)
def test_notebook_opens_with_blip_welcome(md):
    nb = nbformat.read(NOTEBOOKS / f"{md.stem}.ipynb", as_version=4)
    first = nb.cells[0]
    assert first.cell_type == "markdown" and first.source.startswith("# Tutorial")
    html = first.source[first.source.index("<table"):]
    root = html_ok(html)
    assert image_paths(root) == [bn.BLIP_BODY]
    for must in ("Ping! I'm <b>Blip</b>", "<b>Scope</b>", "In this tutorial you will learn",
                 "Shift + Enter", "in order, top to bottom", "installs RadarBench",
                 "range <b>and velocity</b>"):
        assert must in html, f"welcome lacks {must!r}"
    # the tutorial's own "What you will learn" text is in the welcome (and not repeated below)
    learn = bn.LEARN.search(md.read_text(encoding="utf-8"))
    assert learn, f"{md.name} has no **What you will learn:** paragraph"
    assert bn.inline_html(learn.group(1)) in html
    assert not any("**What you will learn:**" in c.source for c in nb.cells)


@pytest.mark.parametrize("md", TUTORIALS, ids=lambda p: p.stem)
def test_notebook_has_every_tip_as_valid_html(md):
    nb = nbformat.read(NOTEBOOKS / f"{md.stem}.ipynb", as_version=4)
    cells = [c for c in nb.cells if c.cell_type == "markdown" and bn.BLIP_HEAD_URL in c.source]
    expected = tips(md)
    assert len(cells) == len(expected) >= 3
    for cell, (title, body) in zip(cells, expected):
        root = html_ok(cell.source)
        assert image_paths(root) == [bn.BLIP_HEAD]
        img = next(root.iter("img"))
        assert img.get("alt") and "pixelated" in img.get("style", "")
        assert int(img.get("width")) % 26 == 0, "a whole number of screen pixels per sprite pixel"
        text = "".join(root.itertext())
        assert title in text
        first_words = re.sub(r"[`*]", "", body).split()[:4]
        assert " ".join(first_words) in " ".join(text.split())
    # no admonition syntax leaks into the notebook as raw text
    assert not any("!!! tip" in c.source for c in nb.cells if c.cell_type == "markdown")


def test_inline_markdown_to_html():
    out = bn.inline_html('Use `a<b & *c*` with **care**, *bleep*, and [theory](../theory.md#19-x) 3 < 4.')
    assert out == ('Use <code>a&lt;b &amp; *c*</code> with <b>care</b>, <i>bleep</i>, and '
                   f'<a href="{bn.SITE}theory/#19-x">theory</a> 3 &lt; 4.')
    html_ok(bn.blip_tip_cell("Blip's tip", 'A "quoted" word & 2 × 3 = 6.'))


def test_tip_parser_keeps_surrounding_text():
    md = 'before\n\n!!! tip blip "Blip\'s tip"\n    Ping! one\n    two.\n\nafter\n!!! note\n    not Blip\n'
    parts = bn.split_blip_tips(md)
    assert [p[0] for p in parts] == ["md", "blip", "md"]
    assert parts[1][1:] == ("Blip's tip", "Ping! one two.")
    assert parts[0][1].strip() == "before" and "after" in parts[2][1] and "!!! note" in parts[2][1]


def test_notebooks_are_rebuilt():
    assert bn.main(["--check"]) == 0, "run: python notebooks/build_notebooks.py"
