"""Checks for radarbench.ml: labels match the physics, seeds and splits are
deterministic with no leakage, files round-trip, and a classifier trained on the
data beats the trivial baseline. PyTorch tests are skipped when torch is absent."""

from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import radarbench as orad
from radarbench import ml
from radarbench.microdoppler import extract_features, spectrogram  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
HAVE_TORCH = ml.have_torch()
needs_torch = pytest.mark.skipif(not HAVE_TORCH, reason="PyTorch not installed (optional [ml] extra)")

CW = orad.CWDoppler(fc=24.125e9, sample_rate=40e3, n_samples=4096)


def fmcw77(n_rx=8, positions=None):
    return orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                     n_samples=256, n_chirps=64, n_rx=n_rx, rx_positions=positions)


@pytest.fixture(scope="module")
def spec_ds():
    return ml.make_spectrogram_dataset(CW, n_per_class=25, seed=11)


# ----------------------------------------------------------------------------- determinism & splits


def test_same_seed_same_data_and_prefix_stability():
    a = ml.make_spectrogram_dataset(CW, 2, seed=3)
    b = ml.make_spectrogram_dataset(CW, 2, seed=3)
    c = ml.make_spectrogram_dataset(CW, 3, seed=3)  # more samples: the first ones must not change
    assert np.array_equal(a.X, b.X) and np.array_equal(a.targets, b.targets)
    assert np.array_equal(a.X, c.X[: len(a)]) and np.array_equal(a.targets, c.targets[: len(a)])
    d = ml.make_spectrogram_dataset(CW, 2, seed=4)
    assert not np.array_equal(a.X, d.X)


def test_split_is_deterministic_disjoint_and_stratified(spec_ds):
    p1, p2 = spec_ds.split(seed=5), spec_ds.split(seed=5)
    idx = ml.split_indices(spec_ds.y, (0.6, 0.2, 0.2), seed=5)
    tr, va, te = (set(idx[k].tolist()) for k in ("train", "val", "test"))
    assert not (tr & va or tr & te or va & te)  # no sample in two parts
    assert tr | va | te == set(range(len(spec_ds)))
    for k in ("train", "val", "test"):
        assert np.array_equal(p1[k].X, p2[k].X)
        counts = np.bincount(p1[k].y, minlength=4)
        assert counts.max() - counts.min() <= 1  # every class equally represented
    assert not np.array_equal(ml.split_indices(spec_ds.y, seed=6)["test"], idx["test"])
    with pytest.raises(ValueError):
        ml.split_indices(spec_ds.y, (0.5, 0.5, 0.5))


def test_npz_round_trip_without_pickle(spec_ds, tmp_path):
    path = tmp_path / "md.npz"
    spec_ds.save_npz(path)
    with np.load(path, allow_pickle=False) as d:  # plain arrays only
        assert set(d["label_fields"].tolist()) == set(ml.LABEL_FIELDS)
    back = ml.MLDataset.load_npz(path)
    assert np.array_equal(back.X, spec_ds.X) and np.array_equal(back.y, spec_ds.y)
    assert np.array_equal(back.targets, spec_ds.targets) and back.class_names == spec_ds.class_names
    assert np.array_equal(back.extra["features"], spec_ds.extra["features"])
    assert back.meta["seed"] == 11 and back.kind == "spectrogram"


# ----------------------------------------------------------------------------- labels vs physics


def test_spectrogram_velocity_label_matches_the_body_line(spec_ds):
    """The strongest line in each time slice is the body: its median velocity must equal the
    velocity label (sign included: positive = receding) to within one pooled bin."""
    v_axis = spec_ds.axes["velocity"]
    dv = v_axis[1] - v_axis[0]
    body = np.array([np.median(v_axis[np.argmax(img, axis=1)]) for img in spec_ds.X])
    err = body - spec_ds.label("velocity")
    assert np.all(np.abs(err) <= 1.0 * dv + CW.wavelength / (2 * 256 * CW.pri)), err
    # range label: start range + v * T/2 lies inside the radar's stated reach
    assert np.all((spec_ds.label("range") > 0) & (spec_ds.label("range") < 400))
    assert np.all(np.abs(spec_ds.label("angle")) <= 60)


def test_features_view_matches_microdoppler_features(spec_ds):
    f = ml.features_dataset(spec_ds)
    assert f.X.shape == (len(spec_ds), 11) and np.array_equal(f.y, spec_ds.y)
    # recompute sample 0's features from scratch with the same seed path
    rng = np.random.default_rng(np.random.SeedSequence(11).spawn(1)[0])
    from radarbench.microdoppler import random_model, simulate_micro_doppler
    r0 = float(rng.uniform(0.1, 0.9) * 300.0)
    model = random_model(spec_ds.class_names[0], rng, range0=r0)
    x = simulate_micro_doppler(model, CW, 1.0, float(rng.uniform(5, 25)), rng)
    sp = spectrogram(x, CW.pri, CW.wavelength, 256, spec_ds.meta["hop"])
    assert np.allclose(f.X[0], extract_features(sp))
    assert spec_ds.label("velocity")[0] == pytest.approx(model.body_velocity)


def test_range_doppler_labels_sit_on_the_peaks():
    wf = fmcw77()
    ds = ml.make_range_doppler_dataset(wf, 12, seed=2, snr_db_range=(0, 10))
    ra, va = ds.axes["range"], ds.axes["velocity"]
    for img, tg, k in zip(ds.X, ds.targets, ds.n_targets):
        for c, r, v, *_ in tg[:k]:
            i, j = int(np.argmin(np.abs(va - v))), int(np.argmin(np.abs(ra - r)))
            win = img[max(i - 1, 0): i + 2, max(j - 1, 0): j + 2]
            assert win.max() > 15  # a target blob well above the noise at the labelled (velocity, range)
            i0, j0 = max(i - 3, 0), max(j - 3, 0)
            ii, jj = np.unravel_index(np.argmax(img[i0: i + 4, j0: j + 4]), img[i0: i + 4, j0: j + 4].shape)
            assert abs(va[i0 + ii] - v) <= 1.0 * wf.velocity_resolution  # Doppler vs truth
            assert abs(ra[j0 + jj] - r) <= 1.0 * wf.range_resolution


def test_pointcloud_points_match_their_targets():
    """Each point labelled with a class lies at its target's range, velocity and azimuth."""
    wf = fmcw77()
    ds = ml.make_pointcloud_dataset(wf, 12, seed=4, snr_db_range=(0, 10))
    n_checked = 0
    for pts, m, lab, tg, k in zip(ds.X, ds.extra["point_mask"], ds.extra["point_label"], ds.targets, ds.n_targets):
        for p, ok, cl in zip(pts, m, lab):
            if not ok or cl < 0:
                continue
            x, y, z, vel, _ = p
            rng_p, az = math.sqrt(x * x + y * y + z * z), math.degrees(math.atan2(x, y))
            match = [t for t in tg[:k] if t[0] == cl and abs(t[1] - rng_p) < 1.5 * wf.range_resolution
                     and abs(t[2] - vel) < 1.5 * wf.velocity_resolution]
            assert match
            t = match[0]
            if abs(t[1] - rng_p) < 0.2 * wf.range_resolution and abs(t[2] - vel) < 0.2 * wf.velocity_resolution:
                assert abs(az - t[3]) < 3.0  # the main point of a target: azimuth vs truth
                n_checked += 1
    assert n_checked >= 12  # at least one well-measured point per scene on average
    # every scene's strongest target was detected
    assert all((lab[m] == tg[0, 0]).any() for m, lab, tg in zip(ds.extra["point_mask"], ds.extra["point_label"],
                                                                ds.targets))


# ----------------------------------------------------------------------------- learning


def test_numpy_classifier_beats_trivial_baseline(spec_ds):
    parts = spec_ds.split((0.6, 0.2, 0.2), seed=1)
    model = ml.train_numpy_classifier(parts["train"])
    acc = np.mean(model.predict(ml.features_dataset(parts["test"]).X) == parts["test"].y)
    majority = np.bincount(parts["test"].y).max() / len(parts["test"])  # always guess the commonest class
    assert acc > majority + 0.3, (acc, majority)
    bayes = ml.train_numpy_classifier(parts["train"], "bayes")
    assert np.mean(bayes.predict(ml.features_dataset(parts["test"]).X) == parts["test"].y) > majority + 0.2


def test_importing_ml_does_not_import_torch():
    code = "import sys, radarbench, radarbench.ml; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert out.stdout.strip() == "False"


def test_helpful_error_without_torch(monkeypatch, spec_ds):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **kw):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("no torch here")
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake)
    assert not ml.have_torch()
    with pytest.raises(ImportError, match=r"radarbench\[ml\]"):
        spec_ds.to_torch()


@needs_torch
def test_torch_dataset_shapes_and_targets(spec_ds):
    import torch
    td = spec_ds.to_torch()
    x, y = td[0]
    assert x.shape == (1, 64, 64) and x.dtype == torch.float32 and y.dtype == torch.long and len(td) == len(spec_ds)
    reg = spec_ds.to_torch("regression")
    assert np.allclose(reg[3][1].numpy(), spec_ds.targets[3, 0, [1, 2, 3]], atol=1e-4)
    v = spec_ds.to_torch("velocity")
    assert float(v[5][1]) == pytest.approx(spec_ds.label("velocity")[5], abs=1e-4)
    pc = ml.make_pointcloud_dataset(fmcw77(), 3, seed=1).to_torch("all")
    assert pc[0][0].shape == (32, 5) and pc[0][1].shape == (3, 6)


@needs_torch
def test_tiny_cnn_trains_deterministically_and_beats_chance(spec_ds):
    parts = spec_ds.split((0.6, 0.2, 0.2), seed=1)
    m1, h1 = ml.train_tiny_classifier(parts["train"], parts["val"], epochs=25, seed=0)
    _, h2 = ml.train_tiny_classifier(parts["train"], parts["val"], epochs=25, seed=0)
    assert h1 == h2  # same seed, same training run
    assert h1["train_loss"][-1] < h1["train_loss"][0]
    acc = np.mean(ml.predict_torch(m1, parts["test"]) == parts["test"].y)
    assert acc > 0.25 + 0.2, acc  # chance is 0.25 for four balanced classes


# ----------------------------------------------------------------------------- docs


def test_ml_doc_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = (ROOT / "docs" / "ml.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    assert blocks and "velocity" in "\n".join(blocks)
    ns: dict = {"__name__": "__doc__"}
    for i, b in enumerate(blocks, 1):
        exec(compile(b, f"ml.md [block {i}]", "exec"), ns)
