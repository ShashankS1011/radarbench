"""Physics checks for the v2 angle-finding methods (angle.py, docs/angle_finding.md).

Every test compares an estimator with a prediction: the true angles of a
simulation, the closed-form Cramer-Rao bound (CRB), or a known property of the
method, e.g. "beamscan cannot split two sources half a beamwidth apart". The
pipeline tests check range and velocity as well as angle against truth.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

import radarbench as orad
from radarbench import angle, registry
from radarbench.metrics import match_detections

ROOT = Path(__file__).resolve().parents[1]


def fmcw77(n_rx=8, positions=None):
    """A 77 GHz automotive-style FMCW radar with a lambda/2 receive array."""
    return orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                     n_samples=256, n_chirps=64, n_rx=n_rx, rx_positions=positions)


def snapshots(wf, th, snr_db, m, rng, coherent=False):
    """``m`` snapshots of sources at ``th`` (deg) with per-element SNR ``snr_db``; unit noise."""
    k = len(th)
    s = (rng.standard_normal((m, 1 if coherent else k)) + 1j * rng.standard_normal((m, 1 if coherent else k))) / math.sqrt(2)
    if coherent:
        s = s * np.exp(1j * np.arange(k) * 1.1)[None, :]
    s = s * math.sqrt(10 ** (snr_db / 10))
    n = (rng.standard_normal((m, wf.n_rx)) + 1j * rng.standard_normal((m, wf.n_rx))) / math.sqrt(2)
    return s @ angle.cfg_steering(wf, th) + n


WF = fmcw77()
BW = WF.angle_resolution_deg  # lambda / aperture, ~14.3 deg for 8 elements


# ----------------------------------------------------------------------------- closed-form methods


@pytest.mark.parametrize("n", [7, 8])
def test_root_music_and_unitary_esprit_find_two_sources(n):
    """Odd and even array sizes (unitary ESPRIT's transform differs) at high SNR."""
    wf = fmcw77(n)
    x = snapshots(wf, [-10.0, 7.0], 30, 200, np.random.default_rng(1))
    for m in ("root_music", "esprit", "unitary_esprit", "music"):
        assert np.allclose(angle.estimate_angles(x, wf, 2, m), [-10, 7], atol=0.15), m


def test_element_order_does_not_matter():
    """The same ULA listed in scrambled order gives the same root-MUSIC answer."""
    perm = np.random.default_rng(0).permutation(8)
    pos = np.column_stack([np.arange(8) * WF.wavelength / 2, np.zeros(8)])[perm]
    wf2 = fmcw77(8, tuple(map(tuple, pos)))
    x = snapshots(wf2, [-20.0, 15.0], 25, 100, np.random.default_rng(2))
    assert np.allclose(angle.estimate_angles(x, wf2, 2, "root_music"), [-20, 15], atol=0.2)


def test_unitary_esprit_2d_pairs_azimuth_and_elevation():
    """On a 4x4 grid, each source's azimuth comes out paired with its own elevation."""
    ura = fmcw77(16, orad.ura(4, 4, WF.wavelength / 2))
    rng = np.random.default_rng(3)
    a = angle.cfg_steering(ura, [10.0, -20.0], [5.0, 15.0])
    s = (rng.standard_normal((100, 2)) + 1j * rng.standard_normal((100, 2))) * 10
    x = s @ a + (rng.standard_normal((100, 16)) + 1j * rng.standard_normal((100, 16))) / math.sqrt(2)
    out = angle.unitary_esprit_2d(angle.covariance(x), 2, ura.positions, ura.wavelength)
    assert np.allclose(out, [[-20, 15], [10, 5]], atol=0.2)


# ----------------------------------------------------------------------------- Cramer-Rao bound


def test_crb_matches_single_source_closed_form():
    """Deterministic CRB, one source, ULA: 6 / (M SNR N (N^2-1) (k d cos theta)^2)."""
    n, m, snr_db, th = 8, 16, 10.0, 20.0
    k_d = 2 * math.pi * 0.5  # k d for d = lambda/2
    var = 6 / (m * 10 ** (snr_db / 10) * n * (n * n - 1) * (k_d * math.cos(math.radians(th))) ** 2)
    crb = angle.crb_angle_deg_wf(WF, th, snr_db, m)[0]
    assert crb == pytest.approx(math.degrees(math.sqrt(var)), rel=1e-9)
    # stochastic model: larger by (1 + 1/(N SNR)) in variance
    sto = angle.crb_angle_deg_wf(WF, th, snr_db, m, model="stochastic")[0]
    assert (sto / crb) ** 2 == pytest.approx(1 + 1 / (n * 10 ** (snr_db / 10)), rel=1e-9)
    # and the pipeline's per-detection angle_std uses the same physics (M = 1)
    assert orad.detection.angle_std_deg(WF, 10 ** (snr_db / 10), th) == pytest.approx(
        angle.crb_angle_deg_wf(WF, th, snr_db, 1)[0], rel=1e-9)


def test_crb_grows_as_sources_approach():
    """A neighbour 'explains away' part of the phase slope: the bound rises as separation shrinks."""
    crbs = [angle.crb_angle_deg_wf(WF, [-s / 2, s / 2], 20, 50)[0] for s in (20, 10, 5, 2)]
    assert all(b > a for a, b in zip(crbs, crbs[1:]))
    single = angle.crb_angle_deg_wf(WF, 0.0, 20, 50)[0]
    assert crbs[0] == pytest.approx(single, rel=0.05)  # well separated: as if alone


@pytest.mark.parametrize("method", ["root_music", "music", "iaa"])
def test_rmse_approaches_crb_at_high_snr(method):
    """Monte Carlo: RMSE / CRB -> 1 at high SNR; far above it below the threshold SNR."""
    g = np.arange(-90, 90.01, 0.5)

    def est(x):
        return angle.estimate_angles(x, WF, 1, method, grid_deg=g, refine=method != "root_music")

    hi, crb_hi, _ = angle.rmse_vs_crb(est, WF, [20.0], 20, 16, 150, rng=1)
    assert hi[0] / crb_hi[0] < 1.12
    lo, crb_lo, _ = angle.rmse_vs_crb(est, WF, [20.0], -10, 16, 150, rng=1)
    assert lo[0] / crb_lo[0] > 3  # threshold region: outliers dominate


def test_two_source_rmse_near_crb():
    """Two uncorrelated sources a beamwidth apart: root-MUSIC within 25 % of the CRB at 25 dB."""
    est = lambda x: angle.estimate_angles(x, WF, 2, "root_music")  # noqa: E731
    rmse, crb, p = angle.rmse_vs_crb(est, WF, [-5.0, 9.0], 25, 50, 150, rng=4)
    assert p == 1.0 and np.all(rmse / crb < 1.25)


def test_esprit_is_consistent_but_less_efficient():
    """LS-ESPRIT uses only the one-element shift: unbiased, but ~1.3x the CRB for one source."""
    est = lambda x: angle.estimate_angles(x, WF, 1, "unitary_esprit")  # noqa: E731
    rmse, crb, _ = angle.rmse_vs_crb(est, WF, [20.0], 20, 16, 150, rng=1)
    assert 1.1 < rmse[0] / crb[0] < 1.5


# ----------------------------------------------------------------------------- resolution


def resolved(method, sep_bw, snr_db, trials=50, **kw):
    g = np.arange(-60, 60.01, 0.25)
    est = lambda x: angle.estimate_angles(x, WF, 2, method, grid_deg=g, **kw)  # noqa: E731
    th = [5 - sep_bw * BW / 2, 5 + sep_bw * BW / 2]
    return angle.rmse_vs_crb(est, WF, th, snr_db, 50, trials, rng=2)[2]


def test_resolution_vs_separation():
    """Beamscan needs about one beamwidth; subspace methods split half a beamwidth easily."""
    assert resolved("beamscan", 0.5, 20) == 0.0
    assert resolved("beamscan", 1.5, 20) == 1.0
    for m in ("root_music", "unitary_esprit"):
        assert resolved(m, 0.5, 20) == 1.0
    # MVDR sits in between: needs SNR to split half a beamwidth
    assert resolved("mvdr", 0.5, 0) < 0.2 < 0.9 < resolved("mvdr", 0.5, 20)


def test_resolution_vs_snr_has_a_threshold():
    """Super-resolution is bought with SNR: at 0.3 beamwidth root-MUSIC fails at low SNR."""
    p = [resolved("root_music", 0.3, s) for s in (-5, 0, 10)]
    assert p[0] < p[1] < p[2] and p[0] < 0.5 and p[2] == 1.0


# ----------------------------------------------------------------------------- coherent sources


def test_spatial_smoothing_restores_rank_for_coherent_sources():
    """Coherent sources give a rank-1 covariance; smoothing makes it rank 2 again."""
    a = angle.cfg_steering(WF, [-4.0, 3.0]).T
    s = np.array([1.0, np.exp(1j * 0.7)])
    r = np.outer(a @ s, (a @ s).conj())  # one waveform for both: fully coherent, noiseless
    assert np.linalg.matrix_rank(r, tol=1e-9) == 1
    for fb in (False, True):
        rs = angle.spatial_smoothing(r, 6, forward_backward=fb)
        assert rs.shape == (6, 6) and np.linalg.matrix_rank(rs, tol=1e-9) == 2


def test_coherent_sources_resolved_with_smoothing():
    rng = np.random.default_rng(5)
    x = snapshots(WF, [-4.0, 3.0], 20, 100, rng, coherent=True)
    bad = angle.estimate_angles(x, WF, 2, "root_music")
    assert np.max(np.abs(bad - [-4, 3])) > 1.0  # fails without smoothing
    for m in ("root_music", "music", "esprit"):
        assert np.allclose(angle.estimate_angles(x, WF, 2, m, smoothing=True), [-4, 3], atol=0.5), m
    # unitary ESPRIT has forward-backward averaging built in: two coherent sources work as-is
    assert np.allclose(angle.estimate_angles(x, WF, 2, "unitary_esprit"), [-4, 3], atol=0.5)


def test_coherent_rmse_against_conditional_crb():
    est = lambda x: angle.estimate_angles(x, WF, 2, "root_music", smoothing=True)  # noqa: E731
    rmse, crb, p = angle.rmse_vs_crb(est, WF, [-8.0, 8.0], 25, 50, 100, rng=6, coherent=True)
    assert p == 1.0 and np.all(rmse / crb < 2.0)  # smoothing shrinks the aperture: some loss


# ----------------------------------------------------------------------------- IAA, single snapshot


def test_iaa_single_snapshot_resolves_below_a_beamwidth():
    """One snapshot, two equal sources half a beamwidth apart: IAA splits them, beamscan cannot.
    IAA + ML refinement then reaches the (conditional) CRB."""
    th = [-0.25 * BW, 0.25 * BW]
    g = np.arange(-90, 90.01, 0.25)
    ok_iaa = ok_bs = 0
    for refine in (False, True):
        est = lambda x, r=refine: angle.estimate_angles(x, WF, 2, "iaa", grid_deg=g, refine=r)  # noqa: E731
        rmse, crb, p = angle.rmse_vs_crb(est, WF, th, 35, 1, 80, rng=7, random_amplitude=False)
        if refine:
            assert p >= 0.95 and np.all(rmse / crb < 1.3)
        else:
            ok_iaa = p
    est = lambda x: angle.estimate_angles(x, WF, 2, "beamscan", grid_deg=g)  # noqa: E731
    ok_bs = angle.rmse_vs_crb(est, WF, th, 35, 1, 80, rng=7, random_amplitude=False)[2]
    assert ok_iaa >= 0.95 and ok_bs <= 0.1


def test_iaa_power_estimate_is_calibrated():
    """IAA returns power per direction: a lone 20 dB source reads ~100 (unit noise) at its angle."""
    rng = np.random.default_rng(8)
    x = 10 * angle.cfg_steering(WF, 12.0)[0] + (rng.standard_normal(8) + 1j * rng.standard_normal(8)) / math.sqrt(2)
    g = np.arange(-90, 90.01, 0.5)
    p = angle.iaa_spectrum(x, angle.cfg_steering(WF, g))
    assert g[np.argmax(p)] == 12.0 and p.max() == pytest.approx(100, rel=0.15)


# ----------------------------------------------------------------------------- MVDR loading, beamscan


def test_beamscan_equals_bartlett_for_one_snapshot():
    x = snapshots(WF, [10.0], 10, 1, np.random.default_rng(9))[0]
    st = angle.cfg_steering(WF, np.arange(-60, 61, 1.0))
    assert np.allclose(angle.beamscan_spectrum(angle.covariance(x), st), angle.bartlett_spectrum(x, st))


def test_mvdr_heavy_loading_becomes_beamscan():
    """(R + delta I)^-1 -> I/delta: the Capon spectrum takes the beamscan shape."""
    x = snapshots(WF, [-4.0, 3.0], 20, 50, np.random.default_rng(10))
    r = angle.covariance(x)
    st = angle.cfg_steering(WF, np.arange(-60, 61, 1.0))
    mv = angle.mvdr_spectrum(r, st, loading=1e6)
    bs = angle.beamscan_spectrum(r, st)
    # MVDR(heavy) ~ delta/N - (a^H R a)/N^2 ...: compare shapes after removing the constant
    d = 1e6 * np.trace(r).real / 8
    approx = d / 8 + bs / 8  # first-order expansion of 1 / (a^H (R + d I)^-1 a)
    assert np.allclose(mv, approx, rtol=1e-4)


def test_auto_loading_handles_fewer_snapshots_than_channels():
    """With M < N the covariance is singular; unloaded MVDR breaks, 'auto' loading still finds the source."""
    x = snapshots(WF, [15.0], 20, 4, np.random.default_rng(11))
    r = angle.covariance(x)
    assert np.linalg.matrix_rank(r) == 4
    g = np.arange(-60, 60.01, 0.25)
    spec = angle.mvdr_spectrum(r, angle.cfg_steering(WF, g), loading="auto", n_snapshots=4)
    assert abs(angle.peak_angle(g, spec) - 15) < 0.5
    # with a known noise power, 'auto' loads at exactly 10x it
    r2 = angle.diagonal_loading(r, "auto", noise_power=1.0)
    assert np.allclose(r2 - r, 10 * np.eye(8))
    assert np.allclose(angle.diagonal_loading(r, ("noise", 3.0), noise_power=2.0) - r, 6 * np.eye(8))


def test_auto_loading_estimates_noise_from_eigenvalues():
    x = snapshots(WF, [-20.0, 25.0], 20, 400, np.random.default_rng(12))
    r = angle.covariance(x)
    delta = np.real(np.trace(angle.diagonal_loading(r, "auto", n_snapshots=400) - r)) / 8
    assert delta == pytest.approx(10.0, rel=0.15)  # 10 x unit noise


# ----------------------------------------------------------------------------- estimate_angle / pipeline


@pytest.mark.parametrize("method", angle.ANGLE_METHODS)
def test_estimate_angle_every_method_single_source(method):
    rng = np.random.default_rng(13)
    snaps = snapshots(WF, [-23.0], 20, 9, rng)
    ang, grid, spec = angle.estimate_angle(snaps[0], WF, method, snapshots=snaps)
    assert len(grid) == len(spec)
    assert abs(ang + 23) < 0.6, (method, ang)


def test_new_methods_registered_as_pipeline_stages():
    names = dict(registry.available("angle"))
    for m in ("beamscan", "iaa", "root_music", "esprit", "unitary_esprit"):
        assert m in names and names[m] and registry.source_of("angle", m) == "builtin"
    assert {"bartlett", "mvdr", "music", "fft"} <= set(names)  # the originals are untouched


PIPE_METHODS = ["bartlett", "beamscan", "mvdr", "music", "fft", "iaa", "root_music", "esprit", "unitary_esprit"]


@pytest.mark.parametrize("method", PIPE_METHODS + ["mvdr_auto"])
def test_pipeline_end_to_end_range_velocity_angle(method):
    """Full FMCW chain: every method gives range, velocity AND angle within its error bars."""
    wf = WF
    tg = [orad.Target(12.0, 4.0, 17.0, snr_db=0), orad.Target(25.0, -6.0, -31.0, snr_db=-3)]
    raw = orad.simulate_frame(wf, tg, rng=5)
    truth = [t.at(wf.dwell_time / 2) for t in tg]
    stage = angle.angle_stage("mvdr", loading="auto") if method == "mvdr_auto" else method
    res = orad.RadarPipeline(wf, orad.PipelineSettings(angle_method=stage)).process(raw)
    mr = match_detections(res.detections, truth, wf.range_resolution, wf.velocity_resolution)
    assert all(r.matched for r in mr)
    for r in mr:
        det = min(res.detections, key=lambda d: abs(d.range - r.truth.range) + abs(d.velocity - r.truth.velocity))
        assert abs(r.range_error) < 0.1 * wf.range_resolution
        assert abs(r.velocity_error) < 0.1 * wf.velocity_resolution  # Doppler vs truth
        # angle: within 6 sigma of the CRB-based std (ESPRIT is ~1.3x CRB) plus a small grid allowance
        assert abs(r.angle_error_deg) < 6 * det.angle_std_deg + 0.1, (method, r.angle_error_deg)


@pytest.mark.parametrize("method", ["bartlett", "iaa", "music", "unitary_esprit", "root_music"])
def test_pipeline_2d_array_azimuth_elevation(method):
    """4x4 grid: azimuth and elevation (plus range and velocity) vs truth."""
    ura = fmcw77(16, orad.ura(4, 4, WF.wavelength / 2))
    tg = [orad.Target(12.0, 4.0, 17.0, snr_db=-5, elevation_deg=8),
          orad.Target(25.0, -6.0, -21.0, snr_db=-5, elevation_deg=-12)]
    raw = orad.simulate_frame(ura, tg, rng=5)
    truth = [t.at(ura.dwell_time / 2) for t in tg]
    res = orad.RadarPipeline(ura, orad.PipelineSettings(angle_method=method)).process(raw)
    mr = match_detections(res.detections, truth, ura.range_resolution, ura.velocity_resolution)
    for r in mr:
        assert r.matched
        det = min(res.detections, key=lambda d: abs(d.range - r.truth.range) + abs(d.velocity - r.truth.velocity))
        assert abs(r.range_error) < 0.1 * ura.range_resolution
        assert abs(r.velocity_error) < 0.1 * ura.velocity_resolution
        assert abs(r.angle_error_deg) < 0.5
        assert abs(det.elevation_deg - r.truth.elevation_deg) < 0.5


def test_angle_stage_rejects_unknown_method():
    with pytest.raises(ValueError):
        angle.angle_stage("magic")


def test_gridless_methods_need_a_ula():
    ura = fmcw77(16, orad.ura(4, 4, WF.wavelength / 2))
    x = snapshots(ura, [10.0], 20, 10, np.random.default_rng(1))
    with pytest.raises(ValueError):
        angle.estimate_angles(x, ura, 1, "root_music")


# ----------------------------------------------------------------------------- docs


def test_angle_finding_doc_runs():
    """docs/angle_finding.md is executable; its asserts check angle, range and velocity."""
    text = (ROOT / "docs" / "angle_finding.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    assert blocks
    code = "\n".join(blocks)
    assert "velocity" in code and "assert" in code
    ns: dict = {"__name__": "__doc__"}
    for i, b in enumerate(blocks, 1):
        exec(compile(b, f"angle_finding.md [block {i}]", "exec"), ns)


# ----------------------------------------------------------------------------- review follow-ups


@pytest.mark.parametrize("method", ["bartlett", "beamscan", "mvdr", "iaa", "root_music"])
def test_pipeline_angle_has_no_grid_bias_off_grid(method):
    """Sweep the truth between grid points with the same noise: the error must not ramp with
    the sub-grid position (golden-section peak refinement, not a parabola on a coarse grid)."""
    errs = []
    for th in np.linspace(10.0, 10.25, 6):
        tg = [orad.Target(20.3, 2.2, th, snr_db=10)]
        res = orad.RadarPipeline(WF, orad.PipelineSettings(angle_method=method)).process(
            orad.simulate_frame(WF, tg, rng=1))
        r = match_detections(res.detections, [t.at(WF.dwell_time / 2) for t in tg],
                             WF.range_resolution, WF.velocity_resolution)[0]
        assert abs(r.range_error) < 0.1 * WF.range_resolution and abs(r.velocity_error) < 0.1 * WF.velocity_resolution
        errs.append(r.angle_error_deg)
    det_std = res.detections[0].angle_std_deg
    assert np.ptp(errs) < 0.2 * det_std, errs  # no dependence on where the truth sits between grid points
    assert np.max(np.abs(errs)) < 4 * det_std


def test_refine_applies_to_gridless_methods():
    """ESPRIT alone is ~1.3x the CRB; ML refinement started from it reaches the bound."""
    est = lambda x: angle.estimate_angles(x, WF, 1, "unitary_esprit", refine=True)  # noqa: E731
    rmse, crb, _ = angle.rmse_vs_crb(est, WF, [20.0], 20, 16, 150, rng=1)
    assert rmse[0] / crb[0] < 1.1


def test_beamscan_unresolved_pair_gives_one_peak():
    """Two sources half a beamwidth apart: beamscan shows one lobe; its sidelobes are not reported."""
    x = snapshots(WF, [-3.5, 3.5], 27, 100, np.random.default_rng(14))
    est = angle.estimate_angles(x, WF, 2, "beamscan", grid_deg=np.arange(-60, 60.01, 0.25))
    assert len(est) == 1 and abs(est[0]) < 1.0


def test_golden_max_finds_a_narrow_peak():
    f = lambda t: 1.0 / (1e-6 + (t - 0.123456) ** 2)  # noqa: E731  far narrower than the bracket
    assert angle.golden_max(f, 0.0, 0.25, 1e-7) == pytest.approx(0.123456, abs=1e-6)
