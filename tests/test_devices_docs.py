"""docs/devices.md: the "add your own radar" tutorial must run and give the right physics.

The two code blocks are executed exactly as printed in the doc, so the doc
cannot drift from working code. The second block checks range AND velocity
(Doppler vs truth) of a simulated target written in the tutorial's format.
"""

from __future__ import annotations

import re
from pathlib import Path

from radarforge import devices

DOC = Path(__file__).resolve().parents[1] / "docs" / "devices.md"


def _block(tag):
    text = DOC.read_text(encoding="utf-8")
    m = re.search(r"```python\n# tutorial: " + re.escape(tag) + r"\n(.*?)```", text, re.S)
    assert m, f"tutorial block {tag!r} missing from docs/devices.md"
    return m.group(1)


def test_tutorial_adapter_runs_and_measures(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the blocks run exactly as printed (they write test.myr here)
    ns = {}
    try:
        exec(compile(_block("add-your-radar"), "devices.md:adapter", "exec"), ns)
        exec(compile(_block("add-your-radar-test"), "devices.md:test", "exec"), ns)  # asserts inside
        assert ns["path"] == "test.myr" and devices.guess_device("test.myr") == ["myradar"]
        # matches() is asked about every file: with myradar registered, auto-detection must not
        # raise for a missing file, a folder (VoD / npy_maps accept folders) or an unreadable path
        (tmp_path / "radar" / "x.myr").mkdir(parents=True)
        assert devices.guess_device(tmp_path / "missing.bin") == []
        assert devices.guess_device(tmp_path / "missing.myr") == []
        assert devices.guess_device(tmp_path / "radar" / "x.myr") == []
        assert devices.guess_device(tmp_path / "radar") == []
        (tmp_path / "bad.myr").write_bytes(b"XXXXXXXX")
        import pytest
        with pytest.raises(ValueError, match="not a MyRadar file"):
            list(devices.get_device("myradar").open(tmp_path / "bad.myr"))
        (tmp_path / "other.myr").write_bytes(b"NOTMINE!" + bytes(64))
        assert devices.guess_device(tmp_path / "other.myr") == []  # matches() sniffs the magic
        flipped = next(devices.open_recording("test.myr", doppler_sign=-1))
        res = ns["RadarPipeline"](flipped.waveform).process(flipped.raw)
        det = max(res.detections, key=lambda d: d.snr_db)
        assert abs(det.velocity + 1.5) < flipped.waveform.velocity_resolution / 2
    finally:
        devices._REGISTRY.pop("myradar", None)  # keep the registry as other tests expect


def test_tutorial_is_about_fifty_lines():
    n = len([ln for ln in _block("add-your-radar").splitlines() if ln.strip()])
    assert n <= 50, n
