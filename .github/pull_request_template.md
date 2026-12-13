## What does this change?

<!-- One or two sentences. Link the issue it fixes, e.g. "Fixes #12". -->

## How was it tested?

<!-- Which test checks the physics against a prediction? Where results are checked,
include velocity (Doppler vs truth) as well as range. -->

## Checklist

- [ ] `python -m pytest -q -p no:cacheprovider tests` passes
- [ ] New behaviour has a test that compares against a predicted value
- [ ] Docstrings explain *why*, from first principles
- [ ] New methods are cited in `docs/references.md`
- [ ] A line was added under `## [Unreleased]` in `CHANGELOG.md`
