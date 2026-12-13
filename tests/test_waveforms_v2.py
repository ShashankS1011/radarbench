"""Waveforms v2: phase codes, NLFM, stepped frequency, PMCW and mismatched filters.

Every test compares against a prediction: a published value (Barker-13 PSL,
the proven minimum-PSL table), a closed form derived in the module docstrings
(P3/P4 sidelobes, compression gain, range-Doppler coupling), or a Monte Carlo
measurement. End-to-end tests run simulated targets through RadarPipeline and
check range AND velocity (Doppler) against truth.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import radarbench as orad
from radarbench import ambiguity as amb
from radarbench.waveforms import PMCW, MismatchedFilter, NLFMPulse, SteppedFrequency, codes
from radarbench.waveforms.pmcw import hadamard

C = orad.C


def _db(x):
    return 10 * np.log10(x)


def _psl_of_profile(y):
    """PSL (dB) of a compressed range profile: largest peak outside the main lobe."""
    p = np.abs(y) ** 2
    i = int(np.argmax(p))
    lo, hi = i, i
    while lo > 0 and p[lo - 1] < p[lo]:
        lo -= 1
    while hi < len(p) - 1 and p[hi + 1] < p[hi]:
        hi += 1
    side = np.concatenate([p[:lo], p[hi + 1:]])
    return _db(side.max() / p[i])


def _best(res):
    return max(res.detections, key=lambda d: d.snr_db)


# ---------------------------------------------------------------------------
# Published / closed-form sidelobe levels
# ---------------------------------------------------------------------------

def test_barker13_psl_published():
    assert codes.psl_db(codes.barker(13)) == pytest.approx(20 * math.log10(1 / 13), abs=1e-9)  # -22.28 dB
    assert codes.psl_db(codes.barker(13)) == pytest.approx(-22.28, abs=0.01)


@pytest.mark.parametrize("m,expected", [(4, -21.07), (8, -27.78), (16, -33.97)])
def test_frank_p1_p2_psl(m, expected):
    """Frank, P1 and P2 share the same |autocorrelation| peak; values from the definitions
    (Levanon & Mozeson ch. 6) and -> 1/(pi sqrt N) for large N."""
    for code in (codes.frank(m), codes.p1(m), codes.p2(m)):
        assert codes.psl_db(code) == pytest.approx(expected, abs=0.01)
    if m >= 8:
        assert codes.psl_db(codes.frank(m)) == pytest.approx(20 * math.log10(1 / (math.pi * m)), abs=0.3)


@pytest.mark.parametrize("n", [16, 64, 100, 257, 1024])
def test_p3_p4_sidelobes_match_closed_form(n):
    """|r[k]| = |sin(pi k (N-k)/N) / sin(pi k/N)| exactly (derived in codes.py), for P3 and P4."""
    k = np.arange(1, n)
    exact = np.abs(np.sin(np.pi * k * (n - k) / n) / np.sin(np.pi * k / n))
    for code in (codes.p3(n), codes.p4(n)):
        r = np.abs(codes.autocorrelation(code))[n:]
        np.testing.assert_allclose(r, exact, atol=1e-8 * n)
    if n >= 257:  # asymptote 0.8512 / sqrt(pi N) = 0.480 / sqrt(N)
        assert codes.psl_db(codes.p4(n)) == pytest.approx(20 * math.log10(0.8512 / math.sqrt(math.pi * n)), abs=0.15)


@pytest.mark.parametrize("n,expected", [(16, -18.75), (64, -24.36), (100, -26.32)])
def test_p4_psl_values(n, expected):
    assert codes.psl_db(codes.p4(n)) == pytest.approx(expected, abs=0.01)


def test_mps_table_reproduces_published_minimum_psl():
    """Every tabulated code has exactly the proven minimum PSL for its length."""
    published = {}
    for n in range(2, 69):
        published[n] = (1 if n in (2, 3, 4, 5, 7, 11, 13) else
                        2 if n in (6, 8, 9, 10, 12, 14, 15, 16, 17, 18, 19, 20, 21, 25, 28) else
                        3 if n <= 48 or n == 51 else 4)
    assert codes.MPS_PSL == published
    for n in range(2, 69):
        c = codes.mps_binary(n)
        assert len(c) == n and set(np.unique(c)) <= {-1.0, 1.0}
        assert int(round(np.max(np.abs(np.delete(codes.autocorrelation(c), n - 1))))) == published[n]


def test_perfect_periodic_codes_and_m_sequences():
    for code in (codes.frank(8), codes.p1(7), codes.p3(64), codes.p4(61), codes.zadoff_chu(63, 5),
                 codes.zadoff_chu(64, 3)):
        assert codes.periodic_psl_db(code) < -250  # zero periodic sidelobes
    assert codes.periodic_psl_db(codes.p3(61)) > -20  # P3 is perfect only for even N
    for nb in range(3, 11):
        m = codes.mls(nb)
        n = 2**nb - 1
        r = codes.periodic_autocorrelation(m).real
        assert r[0] == pytest.approx(n) and np.allclose(r[1:], -1.0)  # two-valued: N, -1
        assert m.sum() == pytest.approx(-1.0) or m.sum() == pytest.approx(1.0)  # balanced


def test_zadoff_chu_cazac_properties():
    n = 127
    z1, z2 = codes.zadoff_chu(n, 1), codes.zadoff_chu(n, 6)
    np.testing.assert_allclose(np.abs(z1), 1.0)  # constant amplitude
    np.testing.assert_allclose(np.abs(np.fft.fft(z1)), math.sqrt(n), rtol=1e-9)  # flat spectrum
    xc = np.fft.ifft(np.fft.fft(z1) * np.conj(np.fft.fft(z2)))
    np.testing.assert_allclose(np.abs(xc), math.sqrt(n), rtol=1e-9)  # gcd(1-6, 127) = 1
    with pytest.raises(ValueError):
        codes.zadoff_chu(64, 2)
    with pytest.raises(ValueError):
        codes.p2(5)


# ---------------------------------------------------------------------------
# Ambiguity function: shape, invariants, Doppler tolerance, coupling sign
# ---------------------------------------------------------------------------

AF_CODES = {"barker13": codes.barker(13), "mps31": codes.mps_binary(31), "frank": codes.frank(6),
            "p1": codes.p1(6), "p2": codes.p2(6), "p3": codes.p3(36), "p4": codes.p4(36),
            "zc": codes.zadoff_chu(37, 1), "mls": codes.mls(5)}


@pytest.mark.parametrize("name", list(AF_CODES))
def test_ambiguity_peak_symmetry_and_volume(name):
    c = AF_CODES[name]
    n = len(c)
    m = 4 * n
    dop = np.arange(m) / m - 0.5  # one full period of Doppler (fs = 1)
    d, f, a = amb.ambiguity_function(c, 1.0, max_delay=n - 1, dopplers=dop, n_delay=2 * n - 1)
    i0, j0 = np.argmin(np.abs(f)), np.argmin(np.abs(d))
    assert a[i0, j0] == pytest.approx(1.0) and a.max() <= 1.0 + 1e-12  # peak at the origin
    # |chi(-tau, -nu)| = |chi(tau, nu)|: flip both axes (Doppler grid symmetric except -0.5)
    np.testing.assert_allclose(a[1:, :], a[1:, :][::-1, ::-1], atol=1e-9)
    # volume: sum |chi|^2 over all lags and a full Doppler period = m (energy^2, normalised)
    assert np.sum(a**2) == pytest.approx(m, rel=1e-9)


def test_doppler_tolerance_polyphase_vs_binary():
    """At f_d = 1/T the chirp-like codes keep >95 % of the peak (shifted 1 chip); binary codes collapse."""
    peaks = {}
    for name, c in AF_CODES.items():
        n = len(c)
        _, _, a = amb.ambiguity_function(c, 1.0, max_delay=n - 1, dopplers=np.array([0.0, 1.0 / n]),
                                         n_delay=2 * n - 1)
        peaks[name] = a[1].max()
    for name in ("p3", "p4", "zc"):
        assert peaks[name] > 0.97
    for name in ("frank", "p1", "p2"):
        assert peaks[name] > 0.93
    for name in ("barker13", "mps31", "mls"):
        assert peaks[name] < 0.5


def test_lfm_coupling_slope_and_sign_physical():
    """Receding target, up-chirp: matched-filter peak reads FARTHER by v fc / k (k = B/T);
    down-chirp reads nearer. Follows from the echo phase exp(-j 2 pi fc tau(t))."""
    fc, T, B, fs = 3e9, 20e-6, 5e6, 40e6
    v = 900.0  # large so the shift is many samples
    for sign in (+1, -1):
        wf = orad.Pulsed(fc, orad.LFMPulse(T, sign * B), 200e-6, 1, fs, blank_during_tx=False)
        raw = orad.simulate_frame(wf, [orad.Target(6000.0, v, snr_db=0)], noise=False)[0]
        y = np.abs(wf.range_compress(raw, "rect"))[0]
        i = int(np.argmax(y))
        off = 0.5 * (y[i - 1] - y[i + 1]) / (y[i - 1] - 2 * y[i] + y[i + 1])
        r_meas = wf.range_axis()[i] + off * C / (2 * fs)
        r_true = 6000.0 + v * T / 2  # range at mid-pulse
        assert r_meas - r_true == pytest.approx(sign * v * fc / (B / T), abs=0.8)  # 108 m


# ---------------------------------------------------------------------------
# Compression gain (Monte Carlo) for every new receive chain
# ---------------------------------------------------------------------------

def _measured_gain(wf, window, n_trials=200, rng=0):
    """Output peak SNR / input per-sample SNR, target on a sample (no straddle)."""
    w1 = type(wf)(**{**wf.__dict__})
    rng = np.random.default_rng(rng)
    r0 = 0.4 * w1.max_range
    r0 = round(r0 / (C / (2 * w1.sample_rate))) * C / (2 * w1.sample_rate)
    sig = orad.simulate_frame(w1, [orad.Target(r0, 0.0, snr_db=0)], noise=False)[0]
    ys = np.abs(w1.range_compress(sig, window))[0]
    noise = (rng.standard_normal((n_trials, sig.shape[-1])) + 1j * rng.standard_normal((n_trials, sig.shape[-1]))) / math.sqrt(2)
    yn = w1.range_compress(noise, window)
    n, edge = sig.shape[-1], 3 * len(w1.reference())  # avoid partly-filled correlator ends
    pn = np.mean(np.abs(yn[:, edge: n - edge]) ** 2)
    return ys.max() ** 2 / pn


@pytest.mark.parametrize("pulse,window", [
    (orad.PhaseCodedPulse(tuple(codes.p3(64)), 1e-7), "rect"),
    (orad.PhaseCodedPulse(tuple(codes.mps_binary(48)), 1e-7), "rect"),
    (NLFMPulse(8e-6, 10e6), "rect"),
    (orad.LFMPulse(8e-6, 10e6), ("taylor", 6, 40)),
])
def test_pulse_compression_gain_monte_carlo(pulse, window):
    fs = 10e6 if isinstance(pulse, orad.PhaseCodedPulse) else 20e6
    wf = orad.Pulsed(3e9, pulse, 60e-6, 1, fs, blank_during_tx=False)
    assert _db(_measured_gain(wf, window)) == pytest.approx(_db(wf.compression_gain(window)), abs=0.35)


def test_nlfm_gets_low_sidelobes_without_window_loss():
    T, B, fs = 10e-6, 10e6, 40e6  # TB = 100
    nl = orad.Pulsed(3e9, NLFMPulse(T, B), 50e-6, 1, fs)
    lf = orad.Pulsed(3e9, orad.LFMPulse(T, B), 50e-6, 1, fs)
    s_nl, s_lf = nl.reference(), lf.reference()
    psl_nl = _psl_of_profile(np.correlate(s_nl, s_nl, "full"))
    psl_lf = _psl_of_profile(np.correlate(s_lf, s_lf, "full"))
    assert psl_lf == pytest.approx(-13.3, abs=0.4)  # sinc sidelobe of plain LFM
    assert psl_nl < -34.0  # Taylor-40 target spectrum, TB = 100
    # NLFM's matched filter has no window loss; LFM needs a taper costing > 1 dB for similar sidelobes
    assert nl.compression_gain() == pytest.approx(len(s_nl))
    taylor_loss = _db(len(s_lf) / lf.compression_gain(("taylor", 6, 40)))
    assert taylor_loss > 1.0
    # its spectrum follows the target window: centre / edge power ratio well above 1
    spec = np.abs(np.fft.fftshift(np.fft.fft(s_nl, 8192))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(8192, 1 / fs))
    centre = spec[np.abs(f) < 0.1 * B].mean()
    edge = spec[(np.abs(f) > 0.4 * B) & (np.abs(f) < 0.48 * B)].mean()
    assert _db(centre / edge) > 6.0


def test_nlfm_is_less_doppler_tolerant_than_lfm():
    """Documented cost: NLFM's peak drops faster with Doppler than LFM's (ridge is not straight)."""
    T, B, fs = 10e-6, 10e6, 40e6
    out = {}
    for name, p in (("nlfm", NLFMPulse(T, B)), ("lfm", orad.LFMPulse(T, B))):
        s = orad.Pulsed(3e9, p, 50e-6, 1, fs).reference()
        _, _, a = amb.ambiguity_function(s, fs, max_delay=T, dopplers=np.array([0.0, 5 / T]), n_delay=801)
        out[name] = a[1].max()
    assert out["lfm"] == pytest.approx(1 - 5 / (T * B), abs=0.02)  # ridge peak 1 - |fd|/B
    assert out["nlfm"] < out["lfm"] - 0.15


# ---------------------------------------------------------------------------
# Mismatched filter
# ---------------------------------------------------------------------------

def test_ls_mismatched_filter_barker13():
    c = codes.barker(13)
    h, off = codes.ls_mismatched_filter(c, 39)
    y = np.correlate(np.concatenate([np.zeros(39), c, np.zeros(39)]), h, "valid")
    assert int(np.argmax(np.abs(y))) == 39 - off  # padded-correlation index K - offset = lag 0
    i0 = 39 - off
    psl = _db(np.max(np.abs(np.delete(y, i0))) ** 2 / np.abs(y[i0]) ** 2)
    loss = codes.mismatch_loss_db(c, h, off)
    assert psl < -38.0  # vs -22.3 dB for the matched filter
    assert 0.1 < loss < 0.3
    # loss formula = 1 - (output SNR / matched-filter SNR), computed independently
    g = abs(np.vdot(h[off:off + 13], c)) ** 2 / np.vdot(h, h).real
    assert loss == pytest.approx(-_db(g / 13), abs=1e-9)
    # longer filter: lower sidelobes, loss barely changes
    h2, off2 = codes.ls_mismatched_filter(c, 52)
    y2 = np.correlate(np.concatenate([np.zeros(52), c, np.zeros(52)]), h2, "valid")
    i2 = 52 - off2
    assert _db(np.max(np.abs(np.delete(y2, i2))) ** 2 / np.abs(y2[i2]) ** 2) < psl - 5


def test_mismatched_filter_in_pulsed_chain_gain_and_range():
    wf = orad.Pulsed(3e9, orad.PhaseCodedPulse(tuple(codes.barker(13)), 1e-7), 40e-6, 1, 10e6,
                     blank_during_tx=False)
    mf = MismatchedFilter.least_squares(wf.reference(), 39)
    expected_gain = 13 * 10 ** (-mf.loss_db(wf.reference()) / 10)
    assert wf.compression_gain(mf) == pytest.approx(expected_gain)
    assert _db(_measured_gain(wf, mf)) == pytest.approx(_db(expected_gain), abs=0.35)
    r0 = 100 * C / (2 * wf.sample_rate)  # on the sample grid (see the straddle note in the next test)
    raw = orad.simulate_frame(wf, [orad.Target(r0, snr_db=0)], noise=False)[0]
    y = wf.range_compress(raw, mf)[0]
    assert wf.range_axis()[np.argmax(np.abs(y))] == pytest.approx(r0, abs=1e-6)  # offset keeps the true range
    assert _psl_of_profile(y) < -38.0


def test_mismatched_filter_removes_sidelobe_false_alarms_in_pipeline():
    """A strong Barker-13 target's -22 dB range sidelobes cross CFAR; the LS filter's do not.
    A second, 15 dB weaker target at another range and velocity is found in both cases.

    Targets sit on the range-sample grid: at one sample per chip, a target between
    samples straddles two of them and the *sampled* sidelobes look higher for any
    filter (matched included); docs/waveforms.md explains this."""
    wf = orad.Pulsed(3e9, orad.PhaseCodedPulse(tuple(codes.barker(13)), 1e-7), 20e-6, 64, 10e6)
    dr = C / (2 * wf.sample_rate)
    strong = orad.Target(80 * dr, 300.0, snr_db=10)  # 37 dB after 13 x 64 integration; moves 2.6 % of a sample
    weak = orad.Target(140 * dr, -200.0, snr_db=-5)
    raw = orad.simulate_frame(wf, [strong, weak], rng=4)
    truth = [t.at(wf.dwell_time / 2) for t in (strong, weak)]
    counts = {}
    for name, rw in (("matched", "rect"), ("ls", MismatchedFilter.least_squares(wf.reference(), 39))):
        res = orad.RadarPipeline(wf, orad.PipelineSettings(range_window=rw, static_clutter_removal=False)).process(raw)
        for t in truth:
            d = min(res.detections, key=lambda d: abs(d.range - t.range) + abs(d.velocity - t.velocity))
            assert abs(d.range - t.range) < 0.3 * wf.range_resolution
            assert abs(d.velocity - t.velocity) < 0.25 * wf.velocity_resolution  # Doppler vs truth
        counts[name] = sum(abs(d.velocity - truth[0].velocity) < 2 * wf.velocity_resolution
                           and abs(d.range - truth[0].range) > 2 * wf.range_resolution for d in res.detections)
    assert counts["matched"] >= 2  # sidelobe "targets" at the strong target's velocity
    assert counts["ls"] == 0


# ---------------------------------------------------------------------------
# New codes end-to-end through the pulsed pipeline
# ---------------------------------------------------------------------------

PULSES = {
    "p1": orad.PhaseCodedPulse(tuple(codes.p1(5)), 0.1e-6),
    "p3": orad.PhaseCodedPulse(tuple(codes.p3(25)), 0.1e-6),
    "zc": orad.PhaseCodedPulse(tuple(codes.zadoff_chu(23, 3)), 0.1e-6),
    "mps": orad.PhaseCodedPulse(tuple(codes.mps_binary(28)), 0.1e-6),
    "nlfm": NLFMPulse(2e-6, 10e6),
}


@pytest.mark.parametrize("name", list(PULSES))
def test_new_pulses_end_to_end(name):
    wf = orad.Pulsed(fc=3.05e9, pulse=PULSES[name], pri=40e-6, n_pulses=64, sample_rate=20e6, n_rx=4)
    tgt = orad.Target(0.55 * wf.max_range, 0.41 * wf.max_velocity, 12.0, snr_db=-3)
    res = orad.RadarPipeline(wf, orad.PipelineSettings(static_clutter_removal=False)).process(
        orad.simulate_frame(wf, [tgt], rng=1))
    truth = tgt.at(wf.dwell_time / 2)
    d = _best(res)
    assert abs(d.range - truth.range) < 0.3 * wf.range_resolution
    assert abs(d.velocity - truth.velocity) < 0.25 * wf.velocity_resolution  # Doppler vs truth
    assert abs(d.angle_deg - truth.angle_deg) < 2.0


# ---------------------------------------------------------------------------
# Stepped frequency
# ---------------------------------------------------------------------------

def _sfw(**kw):
    base = dict(fc=9.4e9, n_steps=64, freq_step=2e6, step_interval=20e-6, n_bursts=64, n_rx=4)
    base.update(kw)
    return SteppedFrequency(**base)


def test_stepped_frequency_resolution_window_and_canonical_phase():
    wf = _sfw(n_rx=1, n_bursts=1)
    assert wf.range_resolution == pytest.approx(C / (2 * 64 * 2e6))  # 1.17 m from 128 MHz
    assert wf.unambiguous_window == pytest.approx(C / (2 * 2e6))  # 74.9 m
    r0 = 0.5 * wf.unambiguous_window + 3 * wf.range_resolution  # on a bin
    raw = orad.simulate_frame(wf, [orad.Target(r0, snr_db=0)], noise=False)[0]
    y = wf.range_compress(raw, "rect")[0]
    i = int(np.argmax(np.abs(y)))
    assert wf.range_axis()[i] == pytest.approx(r0, abs=1e-6)
    assert abs(y[i]) == pytest.approx(64 * wf.gate_weight(r0), rel=1e-9)  # coherent sum of N steps
    assert np.angle(y[i] / np.exp(-2j * np.pi * wf.fc * 2 * r0 / C)) == pytest.approx(0, abs=1e-9)
    assert _psl_of_profile(y) < -100  # on-bin target: rect taper gives a clean Kronecker delta


def test_stepped_frequency_range_ambiguity_and_grating_lobes():
    """A target R_u beyond the window folds onto it (the profile repeats every c/(2 df)), weighted by
    the gate triangle 1 - |R - R_gate| / (c tau_p / 2). tau_p = 1/(2 df) receives nothing from outside
    the window; the default tau_p = 1/df lets close-in out-of-window targets fold in, attenuated."""
    for width in (0.5 / 2e6, 1 / 2e6, 2 / 2e6):
        wf = _sfw(n_rx=1, n_bursts=1, pulse_width=width, step_interval=40e-6)
        r_in = wf.gate - 10 * wf.range_resolution
        far = orad.Target(r_in + wf.unambiguous_window, snr_db=0)  # 0.84 R_u from the gate
        with pytest.warns(UserWarning):
            raw = orad.simulate_frame(wf, [far], noise=False)[0]
        y = np.abs(wf.range_compress(raw, "rect")[0])
        expected = 64 * max(0.0, 1 - abs(far.range - wf.gate) / (C * width / 2))
        assert y.max() == pytest.approx(expected, abs=1e-6)
        if expected > 0:
            assert wf.range_axis()[np.argmax(y)] == pytest.approx(r_in, abs=1e-6)  # appears at R - R_u


def test_stepped_frequency_coupling_and_end_to_end():
    """Range-Doppler coupling is v fc / S (S = df / T_step): the pipeline removes it."""
    wf = _sfw()
    tgt = orad.Target(30.0, 4.0, 10.0, snr_db=0)
    res = orad.RadarPipeline(wf, orad.PipelineSettings(static_clutter_removal=False)).process(
        orad.simulate_frame(wf, [tgt], rng=0))
    truth = tgt.at(wf.dwell_time / 2)
    d = _best(res)
    coupling = truth.velocity * wf.fc / wf.slope  # 0.38 m
    assert coupling > 0.3 * wf.range_resolution
    assert abs(d.range - truth.range) < 0.1 * wf.range_resolution
    assert abs(d.velocity - truth.velocity) < 0.25 * wf.velocity_resolution  # Doppler vs truth
    assert abs(d.angle_deg - truth.angle_deg) < 2.0
    # without the correction the profile peak sits at truth + coupling
    rc = wf.range_compress(orad.simulate_frame(wf, [tgt], noise=False)[0], "hann", 1024)
    peak = wf.range_axis(1024)[np.argmax(np.abs(rc).sum(0))]
    assert peak - truth.range == pytest.approx(coupling, abs=0.1)


# ---------------------------------------------------------------------------
# PMCW
# ---------------------------------------------------------------------------

def _pmcw(code, n_tx=1, **kw):
    base = dict(fc=79e9, code=tuple(code), chip_rate=500e6, n_periods=64 * n_tx, n_receivers=4, n_tx=n_tx,
                accumulate=max(1, 32 // n_tx))
    base.update(kw)
    return PMCW(**base)


def test_hadamard_orthogonal():
    for n in (1, 2, 4, 8):
        h = hadamard(n)
        np.testing.assert_array_equal(h @ h.T, n * np.eye(n))


@pytest.mark.parametrize("code,expected_db", [(codes.mls(8), -20 * math.log10(255)), (codes.zadoff_chu(127, 3), None)])
def test_pmcw_range_profile_is_periodic_autocorrelation(code, expected_db):
    wf = _pmcw(code, n_receivers=1, n_periods=1, accumulate=2)
    r0 = 37 * wf.range_resolution  # integer chip delay
    raw = orad.simulate_frame(wf, [orad.Target(r0, snr_db=0)], noise=False)
    y = np.abs(wf.range_compress(raw[0], "rect"))[0]  # plain circular matched filter
    assert np.argmax(y) == 37 and y.max() == pytest.approx(2 * len(code), rel=1e-9)
    side = _db(np.max(np.delete(y, 37)) ** 2 / y.max() ** 2)
    if expected_db is None:
        assert side < -200
    else:
        assert side == pytest.approx(expected_db, abs=1e-6)
    assert wf.compression_gain("rect") == pytest.approx(2 * len(code))


def test_pmcw_compression_gain_monte_carlo():
    """Default (Hann across the correlation spectrum) gain: L / 1.76 dB per repetition for a perfect code."""
    wf = _pmcw(codes.zadoff_chu(127, 1), n_receivers=1, n_periods=1, accumulate=1)
    from radarbench.processing import get_window, window_loss
    assert _db(wf.compression_gain()) == pytest.approx(_db(127 / window_loss(get_window("hann", 127))), abs=1e-9)
    assert _db(127) - _db(wf.compression_gain()) == pytest.approx(1.76, abs=0.05)  # Hann loss
    sig = orad.simulate_frame(wf, [orad.Target(20 * wf.range_resolution, snr_db=0)], noise=False)[0]
    peak = np.abs(wf.range_compress(sig)).max() ** 2
    rng = np.random.default_rng(0)
    noise = (rng.standard_normal((400, 127)) + 1j * rng.standard_normal((400, 127))) / math.sqrt(2)
    pn = np.mean(np.abs(wf.range_compress(noise)) ** 2)
    assert _db(peak / pn) == pytest.approx(_db(wf.compression_gain()), abs=0.15)


@pytest.mark.parametrize("n_tx", [1, 2, 4])
def test_pmcw_off_grid_target_gives_one_detection(n_tx):
    """Echoes between chip instants (band-limited delay) must not leave sinc-tail ghosts, and range,
    velocity (Doppler) and angle must agree with truth at every fraction of a chip, for every n_tx."""
    wf = _pmcw(codes.zadoff_chu(127, 1), n_tx, chip_rate=200e6, n_periods=128, accumulate=8)
    vres = []
    for k, frac in enumerate(np.arange(8) / 8):
        tgt = orad.Target((40.3 + frac) * wf.range_resolution, -3.21, 10.0, snr_db=0)
        res = orad.RadarPipeline(wf, orad.PipelineSettings(static_clutter_removal=False)).process(
            orad.simulate_frame(wf, [tgt], rng=k))
        truth = tgt.at(wf.dwell_time / 2)
        assert len(res.detections) == 1, f"fraction {frac}: {len(res.detections)} detections"
        d = res.detections[0]
        assert abs(d.range - truth.range) < 0.05 * wf.range_resolution
        assert abs(d.velocity - truth.velocity) < 0.02 * wf.velocity_resolution  # Doppler vs truth
        assert abs(d.angle_deg - truth.angle_deg) < 1.0
        vres.append(d.velocity - truth.velocity)
    # no systematic velocity error that depends on the number of transmitters (MIMO timing)
    assert abs(np.mean(vres)) < 0.012 * wf.velocity_resolution


@pytest.mark.parametrize("n_tx,code", [(1, codes.mls(8)), (2, codes.mls(8)), (4, codes.zadoff_chu(127, 3))])
@pytest.mark.parametrize("r_frac,v_frac,ang", [(0.3, 0.37, 12.0), (0.71, -0.6, -25.0)])
def test_pmcw_end_to_end(n_tx, code, r_frac, v_frac, ang):
    wf = _pmcw(code, n_tx)
    tgt = orad.Target(r_frac * wf.max_range, v_frac * wf.max_velocity, ang, snr_db=-20)
    res = orad.RadarPipeline(wf, orad.PipelineSettings(static_clutter_removal=False)).process(
        orad.simulate_frame(wf, [tgt], rng=1))
    truth = tgt.at(wf.dwell_time / 2)
    d = _best(res)
    assert len(res.detections) == 1  # no MIMO cross-talk ghosts, no range sidelobes
    assert abs(d.range - truth.range) < 0.3 * wf.range_resolution
    assert abs(d.velocity - truth.velocity) < 0.25 * wf.velocity_resolution  # Doppler vs truth
    assert abs(d.angle_deg - truth.angle_deg) < 1.0


@pytest.mark.parametrize("n_tx", [1, 2, 4])
def test_pmcw_velocity_vs_truth_independent_of_angle_with_default_settings(n_tx):
    """Default settings (zero-velocity notch on, so slow targets go through the notch refinement):
    velocity must match truth at every angle. Before the fix, n_tx > 1 read +-6..9 cm/s off, with the
    sign set by the target's angle (Doppler-angle coupling through the decode)."""
    wf = _pmcw(codes.zadoff_chu(127, 1), n_tx, chip_rate=200e6, n_periods=128, accumulate=8)
    for ang in (-30.0, -10.0, 0.0, 10.0, 30.0):
        tgt = orad.Target(20.3 * wf.range_resolution, -3.21, ang, snr_db=0)  # ~1.1 velocity bins: refined
        res = orad.RadarPipeline(wf).process(orad.simulate_frame(wf, [tgt], noise=False))
        truth = tgt.at(wf.dwell_time / 2)
        d = min(res.detections, key=lambda d: abs(d.range - truth.range) + abs(d.velocity - truth.velocity))
        assert abs(d.range - truth.range) < 0.05 * wf.range_resolution
        assert abs(d.velocity - truth.velocity) < 0.005 * wf.velocity_resolution, f"angle {ang}"  # Doppler vs truth
        assert abs(d.angle_deg - truth.angle_deg) < 0.5


def test_pmcw_mimo_doppler_compensation_and_cyclic_prefix_matter():
    """Without per-bin motion compensation the Hadamard decode leaks and the angle is wrong;
    without the cyclic prefix the previous period's tail makes range ghosts."""
    wf = _pmcw(codes.zadoff_chu(127, 3), 4, accumulate=8, n_periods=256)
    tgt = orad.Target(0.3 * wf.max_range, 0.37 * wf.max_velocity, 12.0, snr_db=-20)
    raw = orad.simulate_frame(wf, [tgt], rng=1)
    pipe = orad.RadarPipeline(wf, orad.PipelineSettings(static_clutter_removal=False))
    good = _best(pipe.process(raw))
    va = pipe.velocity_axis
    from radarbench.processing import doppler_process
    rd = doppler_process(wf.range_compress(wf.to_virtual(raw)), "hann", wf.n_pulses)
    no_comp = np.einsum("mq,qrdn->mrdn", wf.outer_code, rd.reshape(4, 4, *rd.shape[1:])) / 2
    with_comp = wf.compensate_doppler(rd, va).reshape(4, 4, *rd.shape[1:])
    di, ri = good.doppler_bin, good.range_bin
    leak = lambda x: np.abs(x[:, :, di, ri]).std() / np.abs(x[:, :, di, ri]).mean()  # equal |gain| per channel ideally
    assert leak(with_comp) < 0.1 < leak(no_comp)
    assert abs(good.angle_deg - 12.0) < 1.0
    ghosts = orad.RadarPipeline(_pmcw(codes.zadoff_chu(127, 3), 4, accumulate=8, n_periods=256, cyclic_prefix=False),
                                orad.PipelineSettings(static_clutter_removal=False)).process(raw)
    assert len(ghosts.detections) > 1


# ---------------------------------------------------------------------------
# docs/waveforms.md is runnable (its blocks assert range and velocity vs truth)
# ---------------------------------------------------------------------------

def test_waveforms_doc_examples_run(tmp_path, monkeypatch):
    import re
    from pathlib import Path

    doc = Path(__file__).resolve().parents[1] / "docs" / "waveforms.md"
    blocks = re.findall(r"```python\n(.*?)```", doc.read_text(encoding="utf-8"), re.S)
    assert len(blocks) >= 5
    code = "\n".join(blocks)
    assert "truth.velocity" in code  # house rule: velocity checked against truth
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    ns: dict = {"__name__": "__doc__"}
    for i, b in enumerate(blocks, 1):
        exec(compile(b, f"waveforms.md [block {i}]", "exec"), ns)
    for img in re.findall(r"\(img/waveforms/([^)]+)\)", doc.read_text(encoding="utf-8")):
        assert (doc.parent / "img" / "waveforms" / img).exists()
