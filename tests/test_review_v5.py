"""Reviewer checks for round 4 (timing fix, effects hook, clutter, multipath).

Written independently of the code under test: every reference here is a
textbook closed form or a hand-written estimator, not a library helper.

* Timing: my own FMCW estimator (per-chirp FFT, then a fine DTFT search in slow
  time and fast time) measures raw Doppler and range of a crossing or
  accelerating target and compares them with the exact geometry at mid-dwell.
  Before the fix the echo held the dwell-start range rate, so raw Doppler was
  biased by -a_r T / 2 (a_r = radial acceleration, T = dwell).
* Hook: one Scatterers point must equal the equivalent Target, for every family,
  with the canonical phase convention (delay -> exp(-j 2 pi f tau) after range
  compression), and noise must be added exactly once.
* Clutter: clutter-to-noise vs the radar equation; Gaussian Doppler width; MTI
  improvement factor vs the exact closed form for a Gaussian spectrum
  (I1 = 1/(1-rho1), I2 = 6/(6-8 rho1+2 rho2)); a moving target in clutter after
  MTI, with range AND velocity errors vs truth; reproducible scenarios.
* Multipath: two-ray F^4 lobing (nulls where R_r - R_d = n lambda), complex
  Fresnel coefficients (sea, V-pol) on FMCW and pulsed radars, image-path range
  and Doppler vs geometry (range AND velocity), low-angle elevation bias vs a
  noise-free beamformer on direct + image plane waves, roughness and Brewster.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import radarbench as rb
from radarbench.budget import RadarHardware
from radarbench.simulate import CartesianTarget, Scatterers, Target, simulate_frame
from radarbench.waveforms import FMCW, PMCW, TDMMIMO, CWDoppler, LFMPulse, Pulsed, RectPulse, SteppedFrequency, mls

C = 299_792_458.0
KB = 1.380649e-23

clutter = pytest.importorskip("radarbench.clutter")
multipath = pytest.importorskip("radarbench.multipath")


# --------------------------------------------------------------------------
# reviewer's references
# --------------------------------------------------------------------------

def _golden(f, a, b, n=60):
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(n):
        if f(c) > f(d):
            b = d
        else:
            a = c
        c, d = b - g * (b - a), a + g * (b - a)
    return 0.5 * (a + b)


def _estimate_fmcw(wf, raw):
    """(range, velocity) of the strongest echo in raw (1, M, N), my own processing."""
    x = raw[0]
    M, N = x.shape
    lam = C / (wf.fc + 0.5 * wf.slope * N / wf.sample_rate)
    rp = np.fft.fft(x * np.hanning(N)[None, :], axis=1)
    k = int(np.argmax(np.sum(np.abs(rp) ** 2, axis=0)))
    s = rp[:, k] * np.hanning(M)
    m = np.arange(M)
    spec = np.abs(np.fft.fft(s, 16 * M)) ** 2
    f0 = np.fft.fftfreq(16 * M, wf.pri)[np.argmax(spec)]
    df = 1 / (M * wf.pri)
    fd = _golden(lambda f: abs(np.sum(s * np.exp(-2j * np.pi * f * m * wf.pri))) ** 2, f0 - df / 8, f0 + df / 8)
    v = fd * lam / 2
    n = np.arange(N)
    xc = (x * np.exp(-2j * np.pi * fd * m * wf.pri)[:, None]).sum(0) * np.hanning(N)
    fb0 = k * wf.sample_rate / N
    fb = _golden(lambda f: abs(np.sum(xc * np.exp(-2j * np.pi * f * n / wf.sample_rate))) ** 2,
                 fb0 - wf.sample_rate / N, fb0 + wf.sample_rate / N)
    fb -= 2 * v * wf.fc / C  # Doppler shift of the beat tone
    return fb * C / (2 * wf.slope), v


def _wf77(n_chirps=256):
    return FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, sample_rate=10e6, n_samples=256,
                n_chirps=n_chirps, idle_time=20e-6, n_rx=1)


def _fresnel(eps, psi, pol):
    s, c2 = math.sin(psi), math.cos(psi) ** 2
    root = np.sqrt(complex(eps) - c2)
    if pol == "H":
        return (s - root) / (s + root)
    return (eps * s - root) / (eps * s + root)


def _two_ray(hr, ht, d):
    rd = math.hypot(d, ht - hr)
    ri = math.hypot(d, ht + hr)
    return rd, ri, math.atan2(ht + hr, d)


def _families():
    f = FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, sample_rate=10e6, n_samples=128, n_chirps=32,
             idle_time=10e-6, n_rx=4)
    return {
        "fmcw": f,
        "fmcw_real": FMCW(fc=24e9, bandwidth=250e6, chirp_duration=100e-6, sample_rate=2e6, n_samples=128,
                          n_chirps=32, n_rx=2, complex_adc=False),
        "mimo": TDMMIMO(FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, sample_rate=10e6, n_samples=128,
                             n_chirps=48, idle_time=10e-6, n_rx=4), n_tx=3),
        "pulsed_lfm": Pulsed(fc=3e9, pulse=LFMPulse(width=5e-6, bandwidth_hz=10e6), pri=50e-6, n_pulses=16,
                             sample_rate=20e6, n_rx=2),
        "pulsed_rect": Pulsed(fc=9.4e9, pulse=RectPulse(width=1e-6), pri=50e-6, n_pulses=16, sample_rate=10e6),
        "cw": CWDoppler(fc=24.125e9, sample_rate=40e3, n_samples=512, n_rx=2),
        "pmcw": PMCW(fc=79e9, code=tuple(mls(7)), chip_rate=500e6, n_periods=32, n_receivers=2),
        "stepped": SteppedFrequency(fc=9e9, n_steps=64, freq_step=2e6, step_interval=20e-6, n_bursts=16),
    }


def _r_for(wf):
    return min(30.0, 0.4 * wf.max_range) if wf.measures_range else 30.0


class _FX:
    def __init__(self, sc=None, cube=None):
        self.sc, self.cube = sc, cube

    def scatterers(self, wf, t0, targets, hardware, rng):
        return self.sc

    def echo(self, wf, t0, targets, hardware, rng):
        return np.zeros(wf.raw_shape, complex) if self.cube is None else self.cube


# --------------------------------------------------------------------------
# goal 8a: timing
# --------------------------------------------------------------------------

@pytest.mark.parametrize("x,y,vx", [(-10.0, 10.0, 20.0), (0.0, 12.0, 15.0), (5.0, 8.0, -12.0)])
def test_crossing_target_raw_doppler_unbiased_vs_mid_dwell(x, y, vx):
    wf = _wf77()
    T = wf.n_chirps * wf.pri
    tgt = CartesianTarget(x=x, y=y, vx=vx, snr_db=20.0)
    r, v = _estimate_fmcw(wf, simulate_frame(wf, [tgt], noise=False))
    xm = x + vx * T / 2
    rt = math.hypot(xm, y)
    vt = xm * vx / rt
    r0 = math.hypot(x, y)
    a_r = (vx * vx - (x * vx) ** 2 / r0 ** 2) / r0
    old_bias = -a_r * T / 2  # what holding the dwell-start range rate gave (measured 0.084-0.144 m/s)
    print(f"crossing ({x},{y},{vx}): dv={v - vt:+.5f} m/s (old {old_bias:+.4f}), dr={r - rt:+.5f} m")
    assert abs(v - vt) < 0.005 and abs(v - vt) < 0.05 * abs(old_bias)
    assert abs(r - rt) < 0.002  # range: < 1 % of a 0.23 m bin


@pytest.mark.parametrize("a,t0", [(30.0, 0.0), (-50.0, 0.2), (9.81, 1.0)])
def test_accelerating_target_raw_doppler_unbiased(a, t0):
    wf = _wf77()
    T = wf.n_chirps * wf.pri
    tgt = Target(range=20.0, velocity=-3.0, snr_db=20.0, acceleration=a)
    r, v = _estimate_fmcw(wf, simulate_frame(wf, [tgt], t0=t0, noise=False))
    tm = t0 + T / 2
    rt, vt = 20 - 3 * tm + 0.5 * a * tm * tm, -3 + a * tm
    print(f"accel {a}: dv={v - vt:+.5f} m/s (old {-a * T / 2:+.4f}), dr={r - rt:+.5f} m")
    assert abs(v - vt) < 0.006 and abs(r - rt) < 0.003
    s = tgt.at(tm)
    assert s.range == pytest.approx(rt) and s.velocity == pytest.approx(vt)


@pytest.mark.parametrize("name", ["fmcw", "mimo", "pulsed", "cw", "pmcw", "stepped"])
def test_every_family_crossing_target_unbiased_through_pipeline(name):
    fams = {
        "fmcw": (FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, sample_rate=10e6, n_samples=256, n_chirps=256,
                      idle_time=20e-6), 12.0),
        "mimo": (TDMMIMO(FMCW(fc=77e9, bandwidth=1e9, chirp_duration=40e-6, sample_rate=10e6, n_samples=256,
                              n_chirps=384, idle_time=10e-6, n_rx=4), n_tx=3), 12.0),
        "pulsed": (Pulsed(fc=3e9, pulse=LFMPulse(width=5e-6, bandwidth_hz=10e6), pri=100e-6, n_pulses=256,
                          sample_rate=20e6), 3000.0),
        "cw": (CWDoppler(fc=24.125e9, sample_rate=20e3, n_samples=4096), 30.0),
        "pmcw": (PMCW(fc=79e9, code=tuple(mls(7)), chip_rate=500e6, n_periods=512, n_receivers=1), 20.0),
        "stepped": (SteppedFrequency(fc=9e9, n_steps=64, freq_step=2e6, step_interval=20e-6, n_bursts=256), 30.0),
    }
    wf, r0 = fams[name]
    T = wf.dwell_time
    y = r0 * 0.7071
    vx = min(0.5 * wf.max_velocity, math.sqrt(2 * y * wf.velocity_resolution / T))  # old bias = 0.5 bin
    tgt = CartesianTarget(x=-y - vx * T / 2, y=y, vx=vx, snr_db=10)
    raw = simulate_frame(wf, [tgt], noise=False)
    g = np.random.default_rng(0)
    raw = raw + 1e-3 * (g.standard_normal(raw.shape) + 1j * g.standard_normal(raw.shape))
    nfft = None if name == "cw" else wf.raw_shape[1] * 4
    res = rb.RadarPipeline(wf, rb.PipelineSettings(clutter="none", doppler_fft_size=nfft, max_detections=3)).process(raw)
    d = max(res.detections, key=lambda d: d.snr_db)
    truth = tgt.at(T / 2)
    dv = (d.velocity - truth.velocity) / wf.velocity_resolution
    dr = (d.range - truth.range) if wf.measures_range else 0.0
    print(f"{name}: dv={dv:+.4f} bin, dr={dr:+.4f} m")
    assert abs(dv) < 0.03  # before the fix: up to 0.36 bin here
    if wf.measures_range:
        assert abs(dr) < 0.25 * wf.range_resolution


# --------------------------------------------------------------------------
# goal 8b: effects hook
# --------------------------------------------------------------------------

def _my_fmcw_echo(wf, targets):
    """Old (pre-round-4) physics, written by hand, for steady polar targets."""
    t_f = wf.fast_time()
    m = np.arange(wf.n_chirps)
    t = (m * wf.pri)[:, None] + t_f[None, :]
    out = np.zeros(wf.raw_shape, complex)
    for tg in targets:
        tau = 2 * (tg.range + tg.velocity * t) / C
        az = math.radians(tg.angle_deg)
        for n, p in enumerate(wf.positions):
            tn = tau - p[0] * math.sin(az) / C
            out[n] += 10 ** (tg.snr_db / 20) * np.exp(2j * np.pi * (wf.fc * tn + wf.slope * tn * t_f - 0.5 * wf.slope * tn ** 2))
    return out


def test_no_effects_matches_hand_written_echo():
    wf = _families()["fmcw"]
    tg = [Target(range=20.0, velocity=2.0, angle_deg=10, snr_db=10), Target(range=12.0, velocity=-1.0, angle_deg=-20, snr_db=5)]
    np.testing.assert_allclose(simulate_frame(wf, tg, noise=False), _my_fmcw_echo(wf, tg), rtol=0, atol=1e-9)


@pytest.mark.parametrize("name", list(_families()))
def test_scatterer_equals_target_and_has_canonical_phase(name):
    wf = _families()[name]
    r, v, T = _r_for(wf), 1.5, wf.dwell_time
    ref = simulate_frame(wf, [Target(range=r - v * T / 2, velocity=v, angle_deg=12.0, snr_db=10)], noise=False)
    got = simulate_frame(wf, [], noise=False, effects=[_FX(Scatterers.from_snr_db(r, 10, velocity=v, azimuth_deg=12.0))])
    assert np.max(np.abs(got - ref)) / np.max(np.abs(ref)) < 1e-6
    # canonical phase: after range compression a scatterer with phase phi sits at +phi vs a target
    a = wf.range_compress(simulate_frame(wf, [Target(range=r, snr_db=10)], noise=False))
    b = wf.range_compress(simulate_frame(wf, [], noise=False, effects=[_FX(Scatterers.from_snr_db(r, 10, phase=1.0))]))
    i = np.unravel_index(np.argmax(np.abs(a)), a.shape)
    assert np.angle(b[i] / a[i]) == pytest.approx(1.0, abs=1e-6)
    # noise is added once
    n = simulate_frame(wf, [], noise=True, rng=1, effects=[_FX()])
    mask = wf.receive_mask()
    p = np.mean(np.abs(n) ** 2) / (1.0 if mask is None else np.mean(mask ** 2))
    assert 0.9 < p < 1.1


# --------------------------------------------------------------------------
# goal 10: multipath
# --------------------------------------------------------------------------

def test_fresnel_brewster_roughness_divergence_vs_textbook():
    for eps in (15 - 0.5j, 80 - 30j, 4.0):
        for pol in "HV":
            for psi in (0.001, 0.05, 0.3, 1.2):
                assert complex(multipath.fresnel(psi, eps, pol)) == pytest.approx(_fresnel(eps, psi, pol), abs=1e-12)
    for e in (4.0, 15.0, 81.0):  # loss-free Brewster: tan(psi_B) = 1/sqrt(eps)
        assert math.degrees(multipath.brewster_angle(e)) == pytest.approx(math.degrees(math.atan(1 / math.sqrt(e))), abs=1e-3)
    lam = C / 10e9
    from scipy.special import i0e
    for sh in (0.0, 0.05, 0.3, 1.0, 3.0):
        for psi in (0.01, 0.1, 0.5):
            g = 2 * math.pi * sh * math.sin(psi) / lam
            assert float(multipath.roughness_factor(psi, sh, lam, "ament")) == pytest.approx(math.exp(-2 * g * g), abs=1e-12)
            mb = float(multipath.roughness_factor(psi, sh, lam, "miller_brown"))
            assert math.isfinite(mb) and mb == pytest.approx(float(i0e(2 * g * g)), rel=1e-6, abs=1e-12)
    ae = 4 / 3 * 6371e3
    assert float(multipath.divergence_factor(10e3, 20e3, 0.002)) == pytest.approx(
        (1 + 2 * 10e3 * 20e3 / (ae * 30e3 * math.sin(0.002))) ** -0.5)


@pytest.mark.parametrize("h1,h2,d", [(10, 5, 5000), (10, 100, 15000), (100, 10, 20000), (10, 1000, 60000)])
def test_spherical_reflection_point_vs_brute_force_law_of_reflection(h1, h2, d):
    from scipy import optimize
    ae = 4 / 3 * 6371e3
    A = np.array([0, ae + h1])
    th = d / ae
    B = (ae + h2) * np.array([math.sin(th), math.cos(th)])

    def graz(a):
        P = ae * np.array([math.sin(a), math.cos(a)])
        n = P / ae
        ua, ub = (A - P) / np.linalg.norm(A - P), (B - P) / np.linalg.norm(B - P)
        return math.asin(ua @ n) - math.asin(ub @ n), P, ua @ n
    a = optimize.brentq(lambda a: graz(a)[0], 1e-12, th - 1e-12)
    _, P, s = graz(a)
    dR = np.linalg.norm(A - P) + np.linalg.norm(B - P) - np.linalg.norm(A - B)
    g = multipath.two_ray_geometry(h1, (0, (ae + h2) * math.sin(th), (ae + h2) * math.cos(th) - ae - h1), "spherical")
    assert g.d1 == pytest.approx(a * ae, abs=0.5)
    assert g.psi == pytest.approx(math.asin(s), abs=1e-5)
    assert g.path_difference == pytest.approx(dR, abs=2e-4)


def _xband(**kw):
    b = dict(fc=10e9, bandwidth=150e6, chirp_duration=100e-6, sample_rate=5.12e6, n_samples=512, n_chirps=8,
             idle_time=10e-6, n_rx=1)
    b.update(kw)
    return FMCW(**b)


def _cell_power(wf, raw, idx=None):
    rd = np.abs(np.fft.fft(wf.range_compress(raw[0], window="hann"), axis=0)) ** 2
    if idx is None:
        idx = np.unravel_index(np.argmax(rd), rd.shape)
    return rd[idx], idx


def test_two_ray_nulls_at_exact_ranges_on_a_perfect_mirror():
    wf = _xband()
    lam = wf.wavelength
    hr, ht = 3.0, 5.0
    eff = multipath.Multipath(radar_height=hr, surface=multipath.Surface(eps=1e9))
    d = np.arange(300.0, 1100.0, 1.0)
    ratio = []
    for dd in d:
        tg = CartesianTarget(x=0.0, y=dd, z=ht - hr, snr_db=0.0)
        p0, idx = _cell_power(wf, simulate_frame(wf, [tg], noise=False))
        p1, _ = _cell_power(wf, simulate_frame(wf, [tg], noise=False, effects=[eff]), idx)
        ratio.append(p1 / p0)
    ratio = np.array(ratio)
    # exact nulls: R_r - R_d = n lambda
    from scipy import optimize
    exact = []
    for n in range(1, 10):
        f = lambda x, n=n: _two_ray(hr, ht, x)[1] - _two_ray(hr, ht, x)[0] - n * lam  # noqa: E731
        x = optimize.brentq(f, 10, 1e6)
        if 300 < x < 1100:
            exact.append(x)
    for x in exact:
        w = (d > x - 40) & (d < x + 40)
        found = d[w][np.argmin(ratio[w])]
        print(f"null exact {x:.1f} m found {found:.1f} m depth {10 * np.log10(ratio[w].min()):.1f} dB")
        assert abs(found - x) <= 2.0 and ratio[w].min() < 1e-3
    assert ratio.max() == pytest.approx(16.0, rel=0.06)  # peaks: (1+1)^4 = +12 dB


@pytest.mark.parametrize("kind", ["fmcw", "pulsed"])
@pytest.mark.parametrize("pol", ["H", "V"])
def test_lossy_sea_lobing_matches_F4_on_fmcw_and_pulsed(kind, pol):
    """Complex Gamma: catches a phase-convention error (FMCW records the conjugate phase)."""
    eps = complex(multipath.permittivity("sea", 10e9))
    wf = _xband() if kind == "fmcw" else Pulsed(fc=10e9, pulse=LFMPulse(width=2e-6, bandwidth_hz=150e6), pri=20e-6,
                                                n_pulses=8, sample_rate=300e6)
    lam = wf.wavelength
    hr, ht = 3.0, 5.0
    eff = multipath.Multipath(radar_height=hr, surface=multipath.Surface(eps=eps), polarization=pol)
    errs = []
    for dd in np.linspace(300, 420, 25):
        tg = CartesianTarget(x=0.0, y=dd, z=ht - hr, snr_db=0.0)
        p0, idx = _cell_power(wf, simulate_frame(wf, [tg], noise=False))
        p1, _ = _cell_power(wf, simulate_frame(wf, [tg], noise=False, effects=[eff]), idx)
        rd, ri, gz = _two_ray(hr, ht, dd)
        F4 = abs(1 + _fresnel(eps, gz, pol) * rd / ri * np.exp(-2j * math.pi * (ri - rd) / lam)) ** 4
        if F4 > 0.25:
            errs.append(10 * np.log10(p1 / p0 / F4))
    print(kind, pol, "max |err| %.2f dB" % np.max(np.abs(errs)))
    assert np.max(np.abs(errs)) < 0.6  # measured 0.10-0.42 dB (3.8 dB before the phase fix, FMCW V)


def test_image_paths_range_and_doppler_vs_geometry():
    wf = _xband(n_chirps=256)
    hr, ht, d0, vy, vz = 10.0, 60.0, 200.0, -15.0, 5.0
    tm = wf.dwell_time / 2
    tg = CartesianTarget(x=0, y=d0 - vy * tm, z=ht - hr - vz * tm, vy=vy, vz=vz, snr_db=-5)
    eff = multipath.Multipath(radar_height=hr, surface=multipath.Surface(eps=1e9))
    raw = simulate_frame(wf, [tg], rng=3, effects=[eff])
    res = rb.RadarPipeline(wf, rb.PipelineSettings(static_clutter_removal=False, max_detections=10)).process(raw)
    Rd, Ri = math.hypot(d0, ht - hr), math.hypot(d0, ht + hr)
    vd, vi = (d0 * vy + (ht - hr) * vz) / Rd, (d0 * vy + (ht + hr) * vz) / Ri
    snr = {}
    for name, r, v in [("dd", Rd, vd), ("dr+rd", (Rd + Ri) / 2, (vd + vi) / 2), ("rr", Ri, vi)]:
        m = min(res.detections, key=lambda x: abs(x.range - r))
        print(f"{name}: dR={m.range - r:+.4f} m dv={m.velocity - v:+.4f} m/s")
        assert abs(m.range - r) < 0.1 * wf.range_resolution
        assert abs(m.velocity - v) < 0.1 * wf.velocity_resolution
        snr[name] = m.snr_db
    assert snr["dr+rd"] - snr["dd"] == pytest.approx(6.0, abs=1.0)  # two coherent bounces, |Gamma| = 1
    assert snr["rr"] - snr["dd"] == pytest.approx(20 * math.log10(Rd / Ri), abs=1.0)


@pytest.mark.parametrize("ht,dd", [(8, 300), (8, 330), (6, 500)])
def test_low_angle_elevation_bias_vs_two_wave_beamformer(ht, dd):
    """Unresolved paths, away from a propagation null: the array sees a(el_t) + G e^{-jk dR} a(-psi)."""
    N, hr = 8, 4.0
    dz = C / 10.075e9 / 2
    z = np.arange(N) * dz
    wf = _xband(n_chirps=16, n_rx=N, rx_positions=tuple((0.0, zz) for zz in z))
    lam = wf.wavelength
    grid = np.radians(np.linspace(-15, 15, 30001))
    A = np.exp(2j * math.pi / lam * np.outer(np.sin(grid), z))

    def est(raw):
        rc = wf.range_compress(raw, window="hann")
        rd = np.fft.fft(rc, axis=1)
        P = np.sum(np.abs(rd) ** 2, 0)
        i = np.unravel_index(np.argmax(P), P.shape)
        x = rd[:, i[0], i[1]]
        return math.degrees(grid[np.argmax(np.abs(A.conj() @ x) ** 2)])
    tg = CartesianTarget(x=0, y=dd, z=ht - hr, snr_db=0)
    eff = multipath.Multipath(radar_height=hr, surface=multipath.Surface(eps=1e9))
    meas = est(simulate_frame(wf, [tg], noise=False, effects=[eff]))
    rd, ri, gz = _two_ray(hr, ht, dd)
    el_t = math.degrees(math.atan2(ht - hr, dd))
    x = np.exp(2j * math.pi / lam * z * math.sin(math.radians(el_t))) + \
        (-rd / ri) * np.exp(-2j * math.pi * (ri - rd) / lam) * np.exp(2j * math.pi / lam * z * math.sin(-gz))
    theory = math.degrees(grid[np.argmax(np.abs(A.conj() @ x) ** 2)])
    print(f"ht={ht} d={dd}: true {el_t:.3f}, measured {meas:.3f}, theory {theory:.3f} deg")
    assert abs(meas - theory) < 0.15 and abs(theory - el_t) > 0.5  # bias is real and reproduced


def test_roughness_reduces_lobe_peaks_as_predicted():
    wf = _xband()
    lam = wf.wavelength
    hr, ht = 1.5, 2.0
    d_peak = 4 * hr * ht / lam  # first lobe peak (Gamma = -1), ~400 m; refine on a grid
    for model in ("ament", "miller_brown"):
        for sh in (0.0, 0.2, 0.4):
            eff = multipath.Multipath(radar_height=hr, surface=multipath.Surface(eps=1e9, rms_height=sh,
                                                                                   roughness_model=model))
            from scipy.special import i0e
            best, pred = 0.0, 0.0
            for dd in np.linspace(0.9 * d_peak, 1.1 * d_peak, 41):
                tg = CartesianTarget(x=0.0, y=dd, z=ht - hr, snr_db=0.0)
                p0, idx = _cell_power(wf, simulate_frame(wf, [tg], noise=False))
                p1, _ = _cell_power(wf, simulate_frame(wf, [tg], noise=False, effects=[eff]), idx)
                best = max(best, p1 / p0)
                rd, ri, gz = _two_ray(hr, ht, dd)
                g = 2 * math.pi * sh * math.sin(gz) / lam
                rho = math.exp(-2 * g * g) if model == "ament" else float(i0e(2 * g * g))
                pred = max(pred, abs(1 - rho * rd / ri * np.exp(-2j * math.pi * (ri - rd) / lam)) ** 4)
            print(model, sh, "peak meas %.3f pred %.3f" % (best, pred))
            assert best == pytest.approx(pred, rel=0.05)


# --------------------------------------------------------------------------
# goal 9: clutter
# --------------------------------------------------------------------------

HW = RadarHardware(tx_power_w=1.0, tx_gain_db=20, rx_gain_db=20, noise_figure_db=6, system_loss_db=2)


def _wf24(n_chirps=128, n_rx=1):
    return FMCW(fc=24e9, bandwidth=250e6, chirp_duration=100e-6, sample_rate=2e6, n_samples=128,
                n_chirps=n_chirps, idle_time=20e-6, n_rx=n_rx)


def test_clutter_to_noise_vs_radar_equation():
    wf = _wf24()
    h, bw, g_db = 8.0, 20.0, -12.0
    eff = clutter.SurfaceClutter(radar_height=h, surface="land", gamma_db=g_db, azimuth_beamwidth_deg=bw, sigma_v=1.0,
                                 hardware=HW, n_azimuth=64, rings_per_cell=4)
    w = np.blackman(wf.n_samples)
    P = np.mean([np.mean(np.abs(np.fft.fft(simulate_frame(wf, [], HW, noise=False, rng=s, effects=[eff])[0] * w,
                                           axis=-1)) ** 2, axis=0) / np.sum(w ** 2) for s in range(10)], axis=0)
    rbin = np.arange(wf.n_samples) * wf.sample_rate / wf.n_samples * C / (2 * wf.slope)
    for rr in (25, 50, 80, 105):
        k = int(round(rr / wf.range_resolution))
        rr = rbin[k]
        psi = math.asin(h / rr)
        area = rr * math.radians(bw) * math.sqrt(math.pi / (8 * math.log(2))) * wf.range_resolution / math.cos(psi)
        sigma = 10 ** (g_db / 10) * math.sin(psi) * area
        snr = (1.0 * 10 ** 4 * wf.wavelength ** 2 * sigma / ((4 * math.pi) ** 3 * rr ** 4 * KB * 290 * 10 ** 0.6
                                                            * wf.sample_rate * 10 ** 0.2))
        pred = 10 * np.log10(snr * wf.n_samples)
        meas = 10 * np.log10(np.mean(P[k - 1:k + 2]))
        print(f"CNR {rr:.1f} m: measured {meas:.2f} dB, radar equation {pred:.2f} dB")
        assert meas == pytest.approx(pred, abs=1.0)  # measured within 0.6 dB


def _slow_time(eff, wf, nf=4, bins=range(20, 60)):
    S = []
    for f in range(nf):
        raw = simulate_frame(wf, [], HW, t0=f * 1.0, noise=False, rng=7 + f, effects=[eff])
        rp = np.fft.fft(raw[0] * np.hanning(wf.n_samples)[None, :], axis=-1)
        S.append(rp[:, list(bins)].T)
    return np.concatenate(S)


@pytest.mark.parametrize("sv", [0.3, 1.0])
def test_clutter_doppler_width_and_mti_improvement_vs_closed_form(sv):
    wf = _wf24(n_chirps=512)
    eff = clutter.SurfaceClutter(radar_height=5.0, sigma0_db=-20, sigma_v=sv, azimuth_beamwidth_deg=20, hardware=HW)
    s = _slow_time(eff, wf)
    M = s.shape[-1]
    P = np.mean(np.abs(np.fft.fftshift(np.fft.fft(s * np.hanning(M), 8 * M, axis=-1), axes=-1)) ** 2, axis=0)
    v = np.fft.fftshift(np.fft.fftfreq(8 * M, wf.pri)) * wf.wavelength / 2
    mu = np.sum(P * v) / np.sum(P)
    width = math.sqrt(np.sum(P * (v - mu) ** 2) / np.sum(P))
    print(f"sigma_v {sv}: measured {width:.4f} m/s, mean {mu:+.4f}")
    assert width == pytest.approx(sv, rel=0.08) and abs(mu) < 0.05
    sf = 2 * sv / wf.wavelength
    rho = [math.exp(-2 * math.pi ** 2 * sf ** 2 * (k * wf.pri) ** 2) for k in (1, 2)]
    for w, theory in (([1, -1], 1 / (1 - rho[0])), ([1, -2, 1], 6 / (6 - 8 * rho[0] + 2 * rho[1]))):
        y = np.apply_along_axis(lambda x: np.convolve(x, w, "valid"), 1, s)
        meas = np.sum(np.square(w)) * np.mean(np.abs(s) ** 2) / np.mean(np.abs(y) ** 2)
        print(f"  MTI {len(w)}-pulse: measured {10 * np.log10(meas):.2f} dB, closed form {10 * np.log10(theory):.2f} dB")
        assert 10 * np.log10(meas) == pytest.approx(10 * np.log10(theory), abs=0.8)  # measured 0.05-0.42 dB


def _bins_one_cell_each(dist, shape, n_frames, seed0, window="rect", corr=0.0, sigma_v=1.0):
    """Clutter-only range profiles with one ring per FFT bin; each bin normalised by a smooth mean fit."""
    wf = _wf24(n_chirps=2)
    res = wf.range_resolution
    kw = dict(texture_range_corr=corr) if dist == "k" else {}
    eff = clutter.SurfaceClutter(radar_height=5.0, sigma0_db=-20, distribution=dist, shape=shape, azimuth_beamwidth_deg=20,
                                 sigma_v=sigma_v, hardware=HW, r_min=9.5 * res, r_max=110.5 * res, rings_per_cell=1,
                                 jitter=False, texture_time_corr=0.0, **kw)
    k = np.arange(12, 108)
    w = np.ones(wf.n_samples) if window == "rect" else np.hanning(wf.n_samples)
    X = np.array([np.fft.fft(simulate_frame(wf, [], HW, t0=float(f), noise=False, rng=seed0 + f, effects=[eff])[0, 0] * w)[k]
                  for f in range(n_frames)])
    I = np.abs(X) ** 2
    x = np.log(k * 1.0)
    c = np.polyfit(x, np.log(I.mean(0)), 3)
    return I / np.exp(np.polyval(c, x))[None, :]


def test_clutter_amplitude_statistics_recovered_in_processed_bins():
    from scipy import stats
    I = _bins_one_cell_each("k", 0.5, 120, 500).ravel()
    r = np.mean(I ** 2) / np.mean(I) ** 2  # K intensity: 2 (1 + 1/nu)
    assert 1 / (r / 2 - 1) == pytest.approx(0.5, rel=0.15)
    A = np.sqrt(_bins_one_cell_each("weibull", 1.2, 120, 500).ravel())
    assert stats.weibull_min.fit(A, floc=0)[0] == pytest.approx(1.2, rel=0.05)
    A = np.sqrt(_bins_one_cell_each("lognormal", 0.8, 120, 500).ravel())
    assert np.std(np.log(A)) == pytest.approx(0.8, rel=0.05)
    # Accepted limitation (documented in docs/clutter.md): a Hann window mixes ~3 cells. With the
    # default texture correlation K stays close (measured 0.58 for 0.5); Weibull reads less spiky (1.57 for 1.2).
    I = _bins_one_cell_each("k", 0.5, 120, 500, window="hann", corr=20 * _wf24().range_resolution).ravel()
    r = np.mean(I ** 2) / np.mean(I) ** 2
    assert 1 / (r / 2 - 1) == pytest.approx(0.5, rel=0.35)


@pytest.mark.parametrize("dist,shape", [("rayleigh", None), ("k", 0.5), ("k", 2.0)])
def test_ca_cfar_pfa_on_simulated_k_clutter_vs_quadrature(dist, shape):
    """Range CA-CFAR (8+8 cells, guard 1, design Pfa 1e-3) on the effect's own range profiles.

    Theory (independent textures): Pfa = E_t0[(E_t[1/(1 + a t/(N t0))])^N], by Gauss-Legendre in the
    gamma quantile. Measured 0.0008/0.0010, 0.0293/0.0292, 0.0090/0.0092."""
    from scipy import stats
    I = _bins_one_cell_each(dist, shape, 400, 900)
    n_side, gd, pfa = 8, 1, 1e-3
    N = 2 * n_side
    alpha = N * (pfa ** (-1 / N) - 1)
    hits = tot = 0
    for j in range(n_side + gd, I.shape[1] - n_side - gd):
        tr = np.concatenate([I[:, j - gd - n_side:j - gd], I[:, j + gd + 1:j + gd + 1 + n_side]], 1)
        hits += int(np.sum(I[:, j] > alpha / N * tr.sum(1)))
        tot += I.shape[0]
    if shape is None:
        theory = (1 + alpha / N) ** (-N)
    else:
        g = stats.gamma(shape, scale=1 / shape)
        u, w = np.polynomial.legendre.leggauss(400)
        u, w = 0.5 * (u + 1), 0.5 * w
        t = g.ppf(u)
        inner = (w[None, :] / (1 + alpha * t[None, :] / (N * t[:, None]))).sum(1)
        theory = float(np.sum(w * inner ** N))
    meas = hits / tot
    print(f"{dist} {shape}: Pfa measured {meas:.4f}, theory {theory:.4f}")
    assert meas == pytest.approx(theory, rel=0.25, abs=3e-4)


NEW_PRESETS = ["ground_clutter_street_77ghz", "sea_clutter_harbour_9ghz", "rain_77ghz", "low_boat_multipath_10ghz"]


@pytest.mark.parametrize("name", NEW_PRESETS)
def test_new_presets_reproducible_and_scored_on_range_and_velocity(name):
    from radarbench.bench import SCENARIOS, run_chain
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = [r for _, r, _ in SCENARIOS[name].with_(n_frames=2).frames()]
        sc = SCENARIOS[name].with_(n_frames=2)
        b = [r for _, r, _ in sc.frames()]
        c = [r for _, r, _ in sc.frames()]  # same object twice: clutter state must not leak
        assert all(np.array_equal(x, y) and np.array_equal(x, z) for x, y, z in zip(a, b, c))
        s = run_chain(SCENARIOS[name].with_(n_frames=4), rb.PipelineSettings(clutter="mti2")).summary
    print(name, s["pd"], s["range_rmse"], s["velocity_rmse"])
    wf = SCENARIOS[name].waveform
    assert s["pd"] >= 0.5
    assert s["range_rmse"] < 0.25 * wf.range_resolution and s["velocity_rmse"] < 0.25 * wf.velocity_resolution


def test_multipath_preset_fades_follow_F4():
    from radarbench.bench import SCENARIOS
    sc = SCENARIOS["low_boat_multipath_10ghz"]
    eff, boat = sc.effects[0], sc.targets[0]
    pipe = rb.RadarPipeline(sc.waveform, rb.PipelineSettings())
    f4, snr = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t, raw, truth in sc.frames():
            tr = next(x for x in truth if x.label == "small boat")
            d = [x for x in pipe.process(raw).detections if abs(x.range - tr.range) < 5]
            if d:
                f4.append(40 * math.log10(abs(eff.propagation_factor(boat, t, C / sc.waveform.wavelength))))
                snr.append(max(x.snr_db for x in d))
    f4, snr = np.array(f4), np.array(snr)
    assert np.corrcoef(f4, snr)[0, 1] > 0.9  # measured: SNR swings 7.8-35 dB with F^4 -18..+8 dB
