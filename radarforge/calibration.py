"""Receive-channel calibration from a reference target.

First principles
----------------
Angle finding assumes every receive channel differs *only* by the geometric
phase ``2 pi (h sin(az) + ...) / lambda``. Real hardware adds its own gain and
phase per channel (cable lengths, LNA and mixer differences). Those errors look
exactly like a different angle, so uncalibrated arrays point wrongly and have
high sidelobes.

The fix: observe one strong target at a *known* direction (a corner reflector
on boresight is ideal). Its channel vector should equal the steering vector
``a(az0, el0)``. The ratio ``c_n = a_n / x_n`` (normalised to channel 0) is each
channel's correction; multiplying all later data by ``c`` removes the errors.
Average over several frames or cells to beat down noise.

Where to apply it: on range-compressed or range-Doppler data (what
:class:`~radarforge.pipeline.RadarPipeline` produces), never on raw ADC samples.
Some receivers conjugate during range compression (an FMCW mixer outputs
Tx x conj(Rx)), so a correction measured after processing would be applied
with the wrong sign before it. The easiest route is
``PipelineSettings(channel_calibration=cal)``.
"""

from __future__ import annotations

import numpy as np

from .angle import cfg_steering


def estimate_calibration(snapshot: np.ndarray, wf, az_deg: float = 0.0, el_deg: float = 0.0,
                         amplitude: bool = True) -> np.ndarray:
    """Per-channel complex correction from reference-target channel vector(s).

    ``snapshot`` is ``(n_rx,)`` or ``(n_snapshots, n_rx)`` taken at the
    reference target's range-Doppler cell. With ``amplitude=False`` only phase
    is corrected.
    """
    x = np.atleast_2d(snapshot)
    a = cfg_steering(wf, az_deg, el_deg)[0]
    # least-squares per channel across snapshots, aligned to channel 0's phase
    ratio = (a[None, :] / x)
    ref = np.exp(-1j * np.angle(x[:, :1]))  # remove each snapshot's common phase
    c = np.mean(ratio * np.conj(ref) / np.abs(ref), axis=0) if len(x) > 1 else ratio[0]
    c = c / c[0]
    if not amplitude:
        c = np.exp(1j * np.angle(c))
    return c


def apply_calibration(data: np.ndarray, cal: np.ndarray, channel_axis: int = 0) -> np.ndarray:
    """Multiply each channel of range-compressed / range-Doppler ``data`` by its correction."""
    shape = [1] * data.ndim
    shape[channel_axis] = -1
    return data * cal.reshape(shape)


def channel_errors(n_rx: int, phase_std_deg: float = 20.0, gain_std_db: float = 1.0, rng=None) -> np.ndarray:
    """Random per-channel complex errors, for testing calibration in simulation."""
    rng = np.random.default_rng(rng)
    g = 10 ** (rng.normal(0, gain_std_db, n_rx) / 20)
    p = np.radians(rng.normal(0, phase_std_deg, n_rx))
    e = g * np.exp(1j * p)
    return e / e[0]
