"""Physics checks that every radar family must pass through the shared chain."""

import math

import numpy as np
import pytest

import radarforge as orad
from radarforge import budget, cfar
from radarforge.processing import clutter_notch_bins, doppler_process, get_window, remove_static_clutter

LAM = orad.C / 77e9


def fmcw(n_rx=8, **kw):
    """77 GHz short-range (automotive-style) FMCW: 0.2 m bins, 50 m max range."""
    return orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                     n_samples=256, n_chirps=64, n_rx=n_rx, **kw)


def pulsed(pulse=None, n_rx=8, **kw):
    """3 GHz (S-band) pulse-Doppler radar."""
    pulse = pulse or orad.LFMPulse(1e-6, 15e6)
    return orad.Pulsed(fc=3.05e9, pulse=pulse, pri=40e-6, n_pulses=64, sample_rate=20e6, n_rx=n_rx, **kw)


RADARS = {
    "fmcw": fmcw(),
    "fmcw_real_adc": fmcw(complex_adc=False),
    "pulsed_lfm": pulsed(),
    "pulsed_rect": pulsed(orad.RectPulse(0.2e-6)),
    "pulsed_barker": pulsed(orad.PhaseCodedPulse(orad.barker(13), 0.1e-6)),
    "pulsed_p4": pulsed(orad.PhaseCodedPulse(orad.p4(16), 0.1e-6)),
}


@pytest.mark.parametrize("name", list(RADARS))
@pytest.mark.parametrize("r_frac,v_frac,ang", [(0.27, 0.37, 15.0), (0.62, -0.75, -30.0)])
def test_range_velocity_angle_every_radar(name, r_frac, v_frac, ang):
    """Targets placed at fractions of each radar's own max range / max velocity."""
    wf = RADARS[name]
    tgt = orad.Target(r_frac * wf.max_range, v_frac * wf.max_velocity, ang, snr_db=0)
    res = orad.RadarPipeline(wf, orad.PipelineSettings(static_clutter_removal=False)).process(
        orad.simulate_frame(wf, [tgt], rng=0))
    truth = tgt.at(wf.dwell_time / 2)
    best = max(res.detections, key=lambda d: d.snr_db)
    assert abs(best.range - truth.range) < 0.3 * wf.range_resolution
    assert abs(best.velocity - truth.velocity) < 0.25 * wf.velocity_resolution  # Doppler vs truth
    assert abs(best.angle_deg - truth.angle_deg) < 1.0


def test_velocity_sign_is_the_same_for_every_radar():
    """Receding target -> positive velocity, whatever the receiver's native phase sign."""
    for wf in [fmcw(1), pulsed(n_rx=1), orad.CWDoppler(24e9, 20e3, 1024)]:
        r = 0.5 * wf.max_range if wf.measures_range else 30.0
        res = orad.RadarPipeline(wf, orad.PipelineSettings(static_clutter_removal=False)).process(
            orad.simulate_frame(wf, [orad.Target(r, 9.0, snr_db=10)], rng=1))
        assert max(res.detections, key=lambda d: d.snr_db).velocity == pytest.approx(9.0, abs=0.5)


def test_cw_measures_velocity_and_angle_but_not_range():
    wf = orad.CWDoppler(fc=24e9, sample_rate=10e3, n_samples=2048, n_rx=4)
    res = orad.RadarPipeline(wf).process(orad.simulate_frame(
        wf, [orad.Target(40, -12.0, 20, snr_db=-5), orad.Target(20, 0, 0, snr_db=10)], rng=2))
    assert len(res.detections) == 1  # the stationary wall is removed
    d = res.detections[0]
    assert math.isnan(d.range)
    assert d.velocity == pytest.approx(-12.0, abs=0.05)
    assert d.angle_deg == pytest.approx(20, abs=2)


def test_pulsed_range_folding_and_blind_range():
    wf = pulsed(orad.RectPulse(1e-6), n_rx=1)
    far = wf.max_range + 150.0  # beyond the unambiguous range
    with pytest.warns(UserWarning):
        raw = orad.simulate_frame(wf, [orad.Target(far, 0, snr_db=10)], noise=False)
    y = np.abs(wf.range_compress(raw[0]))[-1]
    assert wf.range_axis()[np.argmax(y)] == pytest.approx(150.0, abs=wf.range_resolution)
    assert np.abs(wf.range_compress(raw[0]))[0].max() < 1e-9  # no echo before the first pulse
    # Inside the blind range the receiver is still off when the echo starts, so
    # only the echo's tail is recorded ("eclipsing"): at half the blind range,
    # half the pulse is lost and the compressed peak drops to ~half amplitude.
    near = orad.Target(0.5 * wf.min_range, 0, snr_db=10)
    blank = np.abs(wf.range_compress(orad.simulate_frame(wf, [near], noise=False)[0]))[-1].max()
    open_rx = orad.Pulsed(**{**wf.__dict__, "blank_during_tx": False})
    full = np.abs(open_rx.range_compress(orad.simulate_frame(open_rx, [near], noise=False)[0]))[-1].max()
    assert blank / full == pytest.approx(0.5, abs=0.08)


def test_barker_sidelobes():
    wf = pulsed(orad.PhaseCodedPulse(orad.barker(13), 0.1e-6), n_rx=1)
    raw = orad.simulate_frame(wf, [orad.Target(300.0, snr_db=0)], noise=False)
    y = np.abs(wf.range_compress(raw[0]))[0] ** 2
    i = int(np.argmax(y))
    side = np.delete(y, np.arange(i - 2, i + 3))
    assert 10 * np.log10(side.max() / y[i]) == pytest.approx(-22.3, abs=0.6)  # 20log10(1/13)


@pytest.mark.parametrize("name", ["fmcw", "pulsed_lfm", "pulsed_barker"])
def test_processing_gain_matches_theory(name):
    wf = RADARS[name]
    w1 = orad.FMCW(**{**wf.__dict__, "n_rx": 1}) if name == "fmcw" else orad.Pulsed(**{**wf.__dict__, "n_rx": 1})
    sig = orad.simulate_frame(w1, [orad.Target(0.41 * w1.max_range, 0.0, snr_db=-20)], noise=False)
    noise = orad.simulate_frame(w1, [], rng=3)
    from radarforge.processing import noncoherent_power, range_doppler

    ps = np.max(noncoherent_power(range_doppler(sig, w1, "default", static_clutter_removal=False)))
    pn = np.mean(noncoherent_power(range_doppler(noise, w1, "default", static_clutter_removal=False))[:, 60:])
    measured = 10 * np.log10(ps / pn)
    expected = -20 + budget.processing_gain_db(w1, coherent_rx=False)
    assert expected - 1.8 < measured < expected + 0.3  # straddle loss when between bins


def test_static_clutter_removed_without_ghost():
    wf = RADARS["fmcw"]
    res = orad.RadarPipeline(wf).process(orad.simulate_frame(
        wf, [orad.Target(20.0, 0.0, snr_db=30), orad.Target(25.0, 9.0, 5.0, snr_db=20)], rng=2))
    assert not any(abs(d.range - 20) < 0.5 for d in res.detections)  # parked car / wall gone
    assert any(abs(d.range - 25) < 0.2 and abs(d.velocity - 9) < 0.3 for d in res.detections)
    assert not any(abs(d.range - 25) < 0.5 and abs(d.velocity) < 1 for d in res.detections)


def test_clutter_notch_closed_form_matches_brute_force():
    n = 64
    w = get_window("hann", n)
    k = np.arange(n) - n // 2
    tones = np.exp(2j * np.pi * np.outer(np.arange(n), k) / n)
    a = np.abs(doppler_process(remove_static_clutter(tones, 0, w), "hann")) ** 2
    b = np.abs(doppler_process(tones, "hann")) ** 2
    pk = b.argmax(0)
    resp = a[pk, np.arange(n)] / b[pk, np.arange(n)]
    brute = np.zeros(n, bool)
    brute[pk[10 * np.log10(np.maximum(resp, 1e-30)) < -1]] = True
    assert np.array_equal(brute, clutter_notch_bins("hann", n))


# ---- 2-D arrays and point clouds --------------------------------------------

def test_elevation_with_rectangular_array():
    wf = fmcw(16, rx_positions=orad.ura(4, 4, LAM / 2))
    assert wf.has_elevation
    tgt = orad.CartesianTarget(x=-3, y=20, z=4, vx=1.5, vy=-1, snr_db=0)  # e.g. object on a balcony
    res = orad.RadarPipeline(wf).process(orad.simulate_frame(wf, [tgt], rng=4))
    truth = tgt.at(wf.dwell_time / 2)
    d = max(res.detections, key=lambda d: d.snr_db)
    assert d.angle_deg == pytest.approx(truth.angle_deg, abs=1.0)
    assert d.elevation_deg == pytest.approx(truth.elevation_deg, abs=1.0)
    assert np.allclose([d.x, d.y, d.z], [-3, 20, 4], atol=0.5)


def test_pointcloud_clustering_and_export(tmp_path):
    from radarforge.pointcloud import PointCloud, dbscan

    rng = np.random.default_rng(0)
    a = rng.normal([0, 100, 0, 5], 0.5, size=(20, 4))
    b = rng.normal([3, 100, 0, -5], 0.5, size=(20, 4))  # close in space, opposite velocity
    noise = rng.uniform([-50, 50, -10, -20], [50, 150, 10, 20], size=(5, 4))
    pts = np.vstack([a, b, noise])
    pc = PointCloud(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], range=np.hypot(pts[:, 0], pts[:, 1]),
                    velocity=pts[:, 3], azimuth_deg=np.zeros(45), elevation_deg=np.zeros(45),
                    snr_db=np.full(45, 20.0), frame=np.zeros(45, int), time=np.zeros(45))
    labels = pc.cluster(eps=2.5, min_samples=4)
    assert len(set(labels[:20])) == 1 and len(set(labels[20:40])) == 1 and labels[0] != labels[20]
    cl = pc.clusters(labels)
    assert len(cl) == 2 and {round(c.velocity) for c in cl} == {5, -5}
    pc.to_pcd(tmp_path / "c.pcd")
    pc.to_csv(tmp_path / "c.csv")
    text = (tmp_path / "c.pcd").read_text()
    assert "POINTS 45" in text and text.count("\n") == 45 + 11
    from radarforge.datasets import read_pointcloud_csv

    back = read_pointcloud_csv(tmp_path / "c.csv")
    assert np.allclose(back.x, pc.x, atol=1e-4) and np.allclose(back.velocity, pc.velocity, atol=1e-4)
    assert np.array_equal(dbscan(np.zeros((0, 2)), 1.0), np.zeros(0, int))


# ---- micro-Doppler ---------------------------------------------------------

def test_rotor_micro_doppler_reaches_blade_tip_speed():
    """Blade-tip speed 2*pi*f*L and blade-flash cadence n_blades * f, at 24 GHz."""
    from radarforge import microdoppler as md

    wf = orad.CWDoppler(fc=24e9, sample_rate=40e3, n_samples=4096)  # +/-125 m/s unambiguous
    drone = md.drone_from_preset("DJI Phantom 4", body_velocity=3.0)
    tip = 2 * np.pi * 70.0 * 0.12  # ~53 m/s
    x = md.simulate_micro_doppler(drone, wf, 0.5, snr_db=30, rng=0)
    spec = md.spectrogram(x, wf.pri, wf.wavelength, 512, 64)
    mean = spec.power.mean(0)
    occupied = spec.velocities[mean > 10 * np.median(mean)]
    assert occupied.max() - 3.0 == pytest.approx(tip, rel=0.15)
    assert 3.0 - occupied.min() == pytest.approx(tip, rel=0.15)
    cadence = dict(zip(md.FEATURE_NAMES, md.extract_features(spec)))["cadence_hz"]
    assert cadence == pytest.approx(2 * 70.0, rel=0.06)  # 2 blades x ~70 rev/s (+/-5 % rotor spread)


def test_pennycuick_wingbeat():
    from radarforge.microdoppler import bird_from_mass

    _, _, f = bird_from_mass(0.35)  # pigeon-sized
    assert 4.0 < f < 7.0


def test_classifier_separates_classes():
    from radarforge import microdoppler as md

    wf = orad.CWDoppler(fc=24e9, sample_rate=40e3, n_samples=4096)
    X, y, names = md.make_dataset(wf, 40, 0.6, window_len=512, hop=64, rng=1)
    Xtr, Xte, ytr, yte = md.train_test_split(X, y, 0.3, rng=2)
    acc = np.mean(md.SoftmaxClassifier().fit(Xtr, ytr, names).predict(Xte) == yte)
    assert acc > 0.7  # 0.25 would be chance


def test_feature_set_round_trip(tmp_path):
    from radarforge.datasets import FeatureSet
    from radarforge.microdoppler import FEATURE_NAMES

    fs = FeatureSet()
    fs.add(np.arange(len(FEATURE_NAMES), dtype=float), "drone", "rec1.bin t=12s")
    fs.add(np.ones(len(FEATURE_NAMES)), "bird")
    fs.to_csv(tmp_path / "f.csv")
    back = FeatureSet.from_csv(tmp_path / "f.csv")
    assert np.allclose(back.X, fs.X) and back.labels == ["drone", "bird"] and back.class_names == ("bird", "drone")


# ---- real-data readers -------------------------------------------------------

def test_dca1000_round_trip(tmp_path):
    from radarforge.datasets import read_ti_dca1000, write_ti_dca1000

    rng = np.random.default_rng(5)
    frames = [np.round(rng.normal(0, 500, (8, 16, 64)) + 1j * rng.normal(0, 500, (8, 16, 64)))
              for _ in range(2)]
    write_ti_dca1000(tmp_path / "adc.bin", frames, n_tx=2)
    back = list(read_ti_dca1000(tmp_path / "adc.bin", n_samples=64, n_chirps=16, n_rx=4, n_tx=2))
    assert len(back) == 2 and all(np.allclose(a, b) for a, b in zip(frames, back))


def test_read_raw_cube_layouts(tmp_path):
    from radarforge.datasets import read_raw_cube

    cube = (np.arange(4 * 8 * 16) + 1j).reshape(4, 8, 16).astype(np.complex64)  # (rx, pulse, fast)
    np.transpose(cube, (1, 0, 2)).tofile(tmp_path / "a.bin")  # stored pulse, rx, fast
    back = next(read_raw_cube(tmp_path / "a.bin", 4, 8, 16, "complex64", "pulse,rx,fast"))
    assert np.array_equal(back, cube)


# ---- carried over: CFAR, budget, tracking -----------------------------------

@pytest.mark.parametrize("method", ["ca", "os"])
def test_cfar_2d_false_alarm_rate(method):
    rng = np.random.default_rng(4)
    k, pfa, fa, cells = 4, 1e-3, 0, 0
    for _ in range(3):
        power = rng.gamma(k, 1.0, size=(128, 512))
        fn = cfar.ca_cfar_2d if method == "ca" else cfar.os_cfar_2d
        m = fn(power, pfa=pfa, n_integrated=k).mask[:, 12:-12]
        fa, cells = fa + m.sum(), cells + m.size
    assert 0.7 * pfa < fa / cells < 1.3 * pfa


def test_alpha_closed_forms():
    assert cfar.alpha_ca(32, 1e-4) == pytest.approx(32 * (1e-4 ** (-1 / 32) - 1))
    assert cfar.pfa_ca(cfar.alpha_ca(32, 1e-4, 4), 32, 4) == pytest.approx(1e-4, rel=1e-6)


def test_radar_equation_and_albersheim():
    assert budget.received_power(1.0, 0, 0, 0.03, 1.0, 100.0) == pytest.approx(
        0.03**2 / ((4 * math.pi) ** 3 * 100.0**4))
    snr = budget.albersheim_snr_db(0.9, 1e-6)
    assert 13.0 < snr < 13.3 and budget.pd_from_snr(snr, 1e-6) == pytest.approx(0.9, abs=1e-3)


def test_tracker_recovers_2d_velocity():
    rng = np.random.default_rng(8)
    tgt = orad.CartesianTarget(x=-100, y=500, vx=6, vy=-4)
    trk = orad.Tracker(range_std=0.5, angle_std_deg=0.5, velocity_std=0.1)
    for k in range(60):
        s = tgt.at(0.1 * k)
        det = orad.Detection(s.range + rng.normal(0, 0.5), s.velocity + rng.normal(0, 0.1),
                             s.angle_deg + rng.normal(0, 0.5), 20, 1, 0, 0)
        tracks = trk.update([det], 0.1 * k)
    vx, vy = tracks[0].state[2:]
    assert abs(vx - 6) < 0.5 and abs(vy + 4) < 0.5
