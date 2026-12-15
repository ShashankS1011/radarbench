"""Timing model of simulate_frame: echoes follow the target's true motion through the dwell.

First principles: Doppler measures how fast the echo's phase turns from chirp to
chirp, i.e. the range rate *averaged over the dwell*. For smooth motion that average
is the range rate at mid-dwell, which is what simulate_scene reports as truth. The
old model froze radial velocity and angle at the dwell start, so a crossing or
accelerating target came out biased by (rate of change of velocity) x (half a dwell).
Each test reports range AND velocity error vs truth.
"""

import math

import numpy as np
import pytest

import radarbench as rb
from radarbench.simulate import CartesianTarget, Target, simulate_frame

RADAR = rb.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)


def _bias(tg, frozen: bool, n=8, spacing=0.02):
    """Mean range and velocity error (detected - mid-dwell truth) over n frames."""
    pipe = rb.RadarPipeline(RADAR)
    dr, dv = [], []
    for k in range(n):
        t0 = k * spacing
        if frozen:  # the old model: state at dwell start, extrapolated in a straight line
            s = tg.at(t0)
            raw = simulate_frame(RADAR, [Target(s.range, s.velocity, s.angle_deg, snr_db=s.snr_db)], rng=k)
        else:
            raw = simulate_frame(RADAR, [tg], t0=t0, rng=k)
        truth = tg.at(t0 + RADAR.dwell_time / 2)
        m = rb.match_detections(pipe.process(raw).detections, [truth])[0]
        dr.append(m.range_error)
        dv.append(m.velocity_error)
    return float(np.nanmean(dr)), float(np.nanmean(dv))


CASES = {
    # 15 m/s sideways, 6 m off the line of sight: radial speed changes ~ -5.6 m/s^2 ... strongly
    "crossing": CartesianTarget(x=-12, y=6, vx=15, snr_db=10, label="crossing car"),
    "accelerating": CartesianTarget(x=2, y=30, vy=-10, ay=8, snr_db=10, label="braking car"),
    "polar_accel": Target(range=25, velocity=5, angle_deg=10, acceleration=-6, snr_db=10, label="speeding up"),
}


@pytest.mark.parametrize("name", list(CASES))
def test_doppler_unbiased_vs_mid_dwell_truth(name):
    tg = CASES[name]
    r_new, v_new = _bias(tg, frozen=False)
    r_old, v_old = _bias(tg, frozen=True)
    print(f"{name}: before range bias {r_old * 1e3:+.2f} mm, velocity bias {v_old * 1e3:+.2f} mm/s | "
          f"after range bias {r_new * 1e3:+.2f} mm, velocity bias {v_new * 1e3:+.2f} mm/s")
    # predicted old bias: -(dv/dt) * T/2 (velocity frozen at the dwell start)
    T = RADAR.dwell_time
    a_r = (tg.at(T * 0.75).velocity - tg.at(T * 0.25).velocity) / (T / 2)
    assert abs(v_old - (-a_r * T / 2)) < 0.006
    assert abs(v_new) < 0.003  # noise-limited (~3.5 mm/s per frame, 8 frames)
    assert abs(v_old) > 0.012
    assert abs(r_new) < 0.006  # range was never the problem: a few mm out of a 19.5 cm bin


def test_steady_polar_target_path_is_unchanged():
    """A steady polar target uses the original delay formula, bit for bit."""
    tg = Target(range=20.0, velocity=-3.0, angle_deg=15, snr_db=0.0)
    t0 = 0.37
    raw = simulate_frame(RADAR, [tg], t0=t0, noise=False)
    s = tg.at(t0)
    m = np.arange(RADAR.n_pulses)
    t = (m * RADAR.pri)[:, None] + RADAR.fast_time()[None, :]
    tau0 = 2 * (s.range + s.velocity * t) / rb.waveforms.C
    path = RADAR.positions[:, 0] * math.sin(math.radians(15)) / rb.waveforms.C
    ref = np.stack([RADAR.echo(tau0 - p, RADAR.fast_time(), m) for p in path])
    assert np.array_equal(raw, ref)


def test_state_and_trajectory_agree():
    tg = CartesianTarget(x=-4, y=10, z=1, vx=6, vy=-2, vz=0.5, ax=1, ay=-3, az=0.2)
    t = np.array([0.0, 0.1, 0.33])
    r, ux, uz = tg.trajectory(t)
    for i, ti in enumerate(t):
        s = tg.at(ti)
        assert r[i] == pytest.approx(s.range, rel=1e-12)
        az, el = math.radians(s.angle_deg), math.radians(s.elevation_deg)
        assert ux[i] == pytest.approx(math.sin(az) * math.cos(el), abs=1e-12)
        assert uz[i] == pytest.approx(math.sin(el), abs=1e-12)
    # radial velocity from at() is the derivative of range
    h = 1e-6
    assert tg.at(0.2).velocity == pytest.approx((tg.at(0.2 + h).range - tg.at(0.2 - h).range) / (2 * h), rel=1e-6)
    p = Target(range=10, velocity=2, acceleration=-4)
    assert p.at(0.5).range == pytest.approx(10 + 1 - 0.5) and p.at(0.5).velocity == pytest.approx(0.0)
    assert Target(range=10, velocity=2).at(0.5) == Target(range=11.0, velocity=2)
