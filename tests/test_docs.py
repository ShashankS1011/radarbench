"""The tutorials are executable: run every ```python block of every tutorial.

Why: a tutorial whose code no longer runs teaches the wrong thing. Each
tutorial's blocks run in order, in one namespace (as a reader would type them
into one Python session), inside a temporary directory so the files they write
(WAV recordings, captures, point clouds) do not litter the repository. The
blocks contain their own physics checks (``assert``s comparing range and
velocity against the simulated truth), so a passing test also means the
numbers the tutorial promises still hold.

The ```text blocks under the code are the output captured when the docs were
written; they are not compared here, because the last digit of a printed
float may legitimately change between NumPy versions.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = sorted((ROOT / "docs" / "tutorials").glob("*.md"))
CODE = re.compile(r"```python\n(.*?)```", re.S)
LINK = re.compile(r"\]\(([^)#\s]+)(#[^)]*)?\)")


def _blocks(path: Path) -> list[str]:
    return CODE.findall(path.read_text(encoding="utf-8"))


def test_core_tutorials_present_and_numbered_without_gaps():
    """Tutorials 01-08 must exist; more may follow (09_sar.md ...), numbered 01, 02, ... with no gaps."""
    numbers = [int(p.name[:2]) for p in TUTORIALS]
    assert numbers[:8] == list(range(1, 9)), numbers
    assert numbers == list(range(1, len(numbers) + 1)), f"gap or duplicate in tutorial numbers: {numbers}"


def test_every_tutorial_is_listed_in_index_and_mkdocs_nav():
    """A tutorial a reader cannot find is wasted: docs/index.md and the mkdocs nav must list each file."""
    index = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for p in TUTORIALS:
        assert f"tutorials/{p.name}" in index, f"docs/index.md does not link tutorials/{p.name}"
        assert f"tutorials/{p.name}" in nav, f"mkdocs.yml nav does not list tutorials/{p.name}"


@pytest.mark.parametrize("path", TUTORIALS, ids=lambda p: p.stem)
def test_tutorial_runs(path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    ns: dict = {"__name__": "__tutorial__"}
    for i, code in enumerate(_blocks(path), 1):
        try:
            exec(compile(code, f"{path.name} [block {i}]", "exec"), ns)
        except Exception as exc:  # pragma: no cover - the message is the point
            raise AssertionError(f"{path.name}, code block {i} failed: {type(exc).__name__}: {exc}") from exc


@pytest.mark.parametrize("path", TUTORIALS, ids=lambda p: p.stem)
def test_tutorial_checks_velocity_against_truth(path):
    """House rule: wherever results are checked, velocity is checked too (not just range)."""
    code = "\n".join(_blocks(path))
    asserts = [line for line in code.splitlines() if line.strip().startswith("assert")]
    assert any("velocity" in a or "rate" in a for a in asserts), \
        f"{path.name} has no assert on velocity vs truth"


@pytest.mark.parametrize("path", TUTORIALS + [ROOT / "docs" / "theory.md", ROOT / "docs" / "index.md"],
                         ids=lambda p: p.stem)
def test_relative_links_resolve(path):
    """mkdocs --strict fails on broken links; catch them here first, with a clear message."""
    if not path.exists():
        pytest.skip(f"{path.name} not written yet")
    for target, _anchor in LINK.findall(path.read_text(encoding="utf-8")):
        if "://" in target or target.startswith(("mailto:", "api/")):  # api/ is generated at build time
            continue
        assert (path.parent / target).resolve().exists(), f"{path.name}: broken link {target}"


def test_readme_quickstart_runs(tmp_path, monkeypatch):
    """The README's first code block is the 30-second quickstart: it must run as printed."""
    monkeypatch.chdir(tmp_path)
    blocks = CODE.findall((ROOT / "README.md").read_text(encoding="utf-8"))
    assert blocks, "README has no python block"
    exec(compile(blocks[0], "README.md [quickstart]", "exec"), {"__name__": "__readme__"})


def test_centre_frequency_claim_in_theory():
    """theory.md section 19: using the start frequency reads (fc + B/2)/fc fast, ~3 % for 4 GHz at 60 GHz."""
    import radarbench as orad

    wide = orad.FMCW(fc=60e9, bandwidth=4e9, chirp_duration=64e-6, idle_time=36e-6,
                     sample_rate=4e6, n_samples=256, n_chirps=64)
    assert wide.centre_frequency == pytest.approx(62e9)
    assert wide.centre_frequency / wide.fc - 1 == pytest.approx(1 / 30)
    assert "## 19. Which frequency sets the velocity in FMCW?" in (ROOT / "docs" / "theory.md").read_text("utf-8")


if os.environ.get("RADARBENCH_DOCS_SKIP"):  # escape hatch for very slow machines
    pytestmark = pytest.mark.skip("RADARBENCH_DOCS_SKIP set")
