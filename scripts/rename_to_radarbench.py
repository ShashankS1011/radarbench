#!/usr/bin/env python3
"""Rename the project from ``openrad`` to ``radarbench`` (package, imports, docs, tests...).

Usage (from anywhere; ROOT defaults to the repository this script lives in)::

    python scripts/rename_to_radarbench.py --dry-run     # show what would change, touch nothing
    python scripts/rename_to_radarbench.py               # do it
    python scripts/rename_to_radarbench.py --check       # exit 1 if any old name is left

What it changes, and why it is safe
-----------------------------------
1. Moves the package folder ``openrad/`` to ``radarbench/`` (so ``import radarbench`` works).
2. Rewrites every text file in the project (all folders except ``SKIP_DIRS``): the word
   ``openrad`` becomes ``radarbench`` with its case kept (``openrad`` -> ``radarbench``,
   ``OPENRAD`` -> ``RADARBENCH``, ``Openrad``/``OpenRad`` -> ``RadarBench``), and the prose
   name ``openrad Studio`` becomes ``RadarBench Studio``. That covers ``import openrad``,
   ``python -m openrad.studio``, ``pip install "openrad[studio]"``, ``openrad-studio``,
   ``~/.openrad/plugins``, ``frame="openrad"``, ``x_openrad`` and so on, everywhere at once,
   so code and tests stay consistent with each other.
3. Leaves third-party names alone: a match followed by ``ar`` (``openradar``,
   ``OpenRadar`` - the PreSense OpenRadar project) is never touched. ``radarbench``
   does not contain ``openrad``, so running the script twice changes nothing the
   second time (idempotent).
4. Deletes stale build leftovers (``openrad.egg-info/``, ``__pycache__/``) that would
   otherwise let Python import the old name by accident.

Not rewritten on purpose: ``CHANGELOG.md`` (its history says "formerly openrad"),
``LICENSE``, ``.team/`` (internal notes), ``.git/``, and this script itself.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

OLD, NEW = "openrad", "radarbench"
ROOT_DEFAULT = Path(__file__).resolve().parent.parent

# The WHOLE project tree is rewritten except these folders (a skip list, not an include
# list, so a new top-level folder such as notebooks/ or validation/ can never be missed).
SKIP_DIRS = {"__pycache__", ".git", ".ruff_cache", ".pytest_cache", ".mypy_cache", "build", "dist", "site",
             ".team", "node_modules", ".venv", "venv", "env", ".ipynb_checkpoints", f"{OLD}.egg-info"}
SKIP_FILES = {"CHANGELOG.md", "LICENSE"}
TEXT_SUFFIXES = {".py", ".pyi", ".md", ".rst", ".txt", ".toml", ".yml", ".yaml", ".cfg", ".ini",
                 ".spec", ".json", ".ipynb", ".csv", ".in", ".sh", ".ps1", ".bat", ".html", ".css", ".js", ""}

# "openrad" in any case, but NOT when followed by "ar" (openradar / OpenRadar are other projects).
PATTERN = re.compile(r"openrad(?!ar)", re.IGNORECASE)
PROSE = re.compile(r"\bopenrad Studio\b")
# Same, plus any run of 2+ spaces right after it. Such a run is column padding (tables in
# docs, aligned comments, printed-output examples), so it is shortened by the 3 characters
# the new name adds and the next column stays where it was.
_PADDED = re.compile(r"openrad(?!ar)(?P<pad> {2,})?", re.IGNORECASE)
_GROWTH = len(NEW) - len(OLD)


def _case_like(match: re.Match) -> str:
    s = match.group(0)[:len(OLD)]       # the name itself, in its original case
    pad = match.groupdict().get("pad") or ""
    if len(pad) >= _GROWTH + 2:          # keep at least 2 spaces between columns
        pad = pad[:-_GROWTH]
    return _name_like(s) + pad


def _name_like(s: str) -> str:
    if s == OLD:
        return NEW
    if s.isupper():
        return NEW.upper()
    if s[0].isupper():
        return "RadarBench"
    return NEW


def convert(text: str) -> str:
    """Return ``text`` with the old project name replaced (third-party names untouched)."""
    text = PROSE.sub("RadarBench Studio", text)
    return _PADDED.sub(_case_like, text)


def walk(root: Path):
    """Every path under ``root`` outside SKIP_DIRS, deepest first (safe order for renames)."""
    paths = [p for p in root.rglob("*") if not any(part in SKIP_DIRS for part in p.relative_to(root).parts)]
    return sorted(paths, key=lambda q: len(q.parts), reverse=True)


def iter_files(root: Path, self_path: Path):
    for p in walk(root):
        if not p.is_file() or p.name in SKIP_FILES or p.resolve() == self_path:
            continue
        if p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        yield p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT, help="project root (default: this repo)")
    ap.add_argument("--dry-run", action="store_true", help="report changes without writing")
    ap.add_argument("--check", action="store_true", help="exit 1 if any old name remains; change nothing")
    args = ap.parse_args(argv)
    root = args.root.resolve()
    self_path = Path(__file__).resolve()
    write = not (args.dry_run or args.check)

    if not (root / "pyproject.toml").exists():
        print(f"error: {root} has no pyproject.toml; is it the project root?", file=sys.stderr)
        return 2

    old_pkg, new_pkg = root / OLD, root / NEW
    if old_pkg.is_dir() and new_pkg.exists():
        print(f"error: both {old_pkg} and {new_pkg} exist; resolve by hand", file=sys.stderr)
        return 2

    actions = 0
    # 1. stale build leftovers
    stale = [p for p in [root / f"{OLD}.egg-info"] if p.exists()]
    stale += [p for p in root.rglob("__pycache__") if ".git" not in p.parts]
    for p in stale:
        if p.name != "__pycache__":
            actions += 1  # caches are harmless leftovers, not "old name remains" for --check
        print(f"remove  {p.relative_to(root)}")
        if write:
            shutil.rmtree(p, ignore_errors=True)

    # 2. move the package folder
    if old_pkg.is_dir():
        actions += 1
        print(f"move    {OLD}/ -> {NEW}/")
        if write:
            old_pkg.rename(new_pkg)

    # 3. rewrite file contents (iter_files scans radarbench/ once the folder has moved)
    n_files = n_subs = 0
    for p in iter_files(root, self_path):
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # binary file with a text-like name: leave it alone
        new_text = convert(text)
        if new_text != text:
            subs = len(PATTERN.findall(text))
            n_files += 1
            n_subs += subs
            print(f"edit    {p.relative_to(root)}  ({subs} replacement{'s' if subs != 1 else ''})")
            if write:
                p.write_bytes(new_text.encode("utf-8"))  # bytes: keep original line endings

    # 4. file and folder NAMES containing the old name (other than the package folder)
    renames = [p for p in walk(root) if PATTERN.search(p.name) and not (p == old_pkg and not write)]
    for p in renames:
        target = p.with_name(convert(p.name))
        print(f"rename  {p.relative_to(root)} -> {target.relative_to(root)}")
        if write:
            p.rename(target)

    actions += n_files + len(renames)
    print(f"\n{n_subs} replacements in {n_files} files, {len(renames)} renamed paths"
          f"{' (dry run: nothing written)' if args.dry_run else ''}"
          f"{' (check only)' if args.check else ''}")
    if args.check:
        return 1 if actions else 0
    if actions == 0:
        print("nothing to do: already renamed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
