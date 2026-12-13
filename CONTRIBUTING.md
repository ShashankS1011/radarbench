# Contributing to RadarBench

Thank you for helping. This page explains how to set up a development copy, what a good
change looks like, and how releases are made. No prior open-source experience is assumed.

## 1. Set up a development copy

```bash
git clone https://github.com/fahmeddd/radarbench.git
cd radarbench
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
```

`-e` ("editable") means Python imports the package straight from your folder, so your edits
take effect without reinstalling. The `dev` extra installs everything: Studio, plotting,
HDF5, test, lint and docs tools.

## 2. Run the checks CI will run

```bash
python -m pytest -q -p no:cacheprovider tests   # the test suite
ruff check .                                     # lint (style and likely bugs)
mkdocs build --strict                            # the docs site; broken links fail
```

GitHub runs the same tests on Linux, Windows and macOS with Python 3.10 to 3.13 for every
pull request, so a change that passes here will almost always pass there.

## 3. What a good change looks like

- **Every change comes with a test that checks physics against a prediction**, not just that
  the code runs. Example: a new CFAR detector should be tested by feeding it pure noise and
  checking the measured false-alarm rate matches the requested `pfa`; a range estimate should
  land within a fraction of a range bin of the true target. Where results are checked, check
  **velocity (Doppler vs truth) as well as range**.
- **Explain from first principles.** Docstrings, error messages and docs are read by
  beginners. Say *why*, from the physics up, in plain words: what the quantity means, where a
  formula comes from, what goes wrong if a setting is wrong.
- **Generic, published methods only.** Cite the textbook or paper in `docs/references.md`.
- **Keep the conventions** (see the README "Conventions" section): phase `exp(-j2*pi*fc*tau)`,
  positive velocity = moving away, axes x right / y boresight / z up.
- Keep pull requests focused: one feature or fix per pull request is easiest to review.

## 4. Pull requests

1. Fork the repository on GitHub and create a branch: `git checkout -b my-change`.
2. Make the change with its test; run the checks above.
3. Add a line under `## [Unreleased]` in `CHANGELOG.md`.
4. Push and open a pull request. Describe what changed and how you tested it.

## 5. Releasing (maintainers)

### One-time setup

**PyPI trusted publishing** lets GitHub upload to PyPI without any stored password or token:
PyPI checks a signed statement from GitHub saying which repository and workflow is asking.

1. Sign in at <https://pypi.org> (create an account and turn on two-factor authentication).
2. Go to **Your account -> Publishing -> Add a new pending publisher** and fill in:
   - PyPI Project Name: `radarbench`
   - Owner: `fahmeddd`
   - Repository name: `radarbench`
   - Workflow name: `release.yml`
   - Environment name: `pypi`
3. On GitHub, open the repository **Settings -> Environments -> New environment**, name it
   `pypi`. Optionally add yourself under "Required reviewers" so each upload waits for your
   approval click.
4. Before the first real release you can rehearse without publishing: on GitHub open
   **Actions -> Release -> Run workflow**. A manual run builds and tests everything but
   skips the PyPI upload and the GitHub release (those only run for a pushed `v*` tag).

**GitHub Pages** for the docs: **Settings -> Pages -> Build and deployment -> Source:
GitHub Actions**. The site appears at <https://fahmeddd.github.io/radarbench/> after the
next push to `main`.

### Each release

1. Set the version in **one place**: `__version__` in `radarbench/__init__.py`
   (packaging reads it from there).
2. Move the `## [Unreleased]` notes in `CHANGELOG.md` under a new version heading.
3. Commit, then tag and push:
   ```bash
   git tag v0.3.1
   git push origin main v0.3.1
   ```
4. The **Release** workflow then checks the tag matches `__version__`, builds the sdist and
   wheel, smoke-tests the wheel, builds and smoke-tests the Studio apps (Windows, macOS
   Apple-silicon and Intel, Linux), publishes to PyPI, and creates the GitHub release with
   all files attached.

The Studio apps are not code-signed (signing certificates cost money). First launch:
Windows shows "Windows protected your PC" (click **More info -> Run anyway**); macOS says the
app "cannot be opened" (right-click the app -> **Open** -> **Open**).

## 6. Building the Studio app yourself

```bash
python -m pip install ".[studio,hdf5]" pyinstaller
pyinstaller packaging/studio.spec --noconfirm --clean
# run: dist/RadarBenchStudio/RadarBenchStudio   (Windows: RadarBenchStudio.exe)
```

## Code of conduct

Everyone taking part agrees to the [Code of Conduct](CODE_OF_CONDUCT.md).
