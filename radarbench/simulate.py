"""Synthetic radar data for any waveform: point targets, clutter and noise.

First principles
----------------
Whatever the waveform, an echo is a delayed copy of what was transmitted. The
round-trip delay to receive element n is

    tau_n(t) = 2 R(t) / c  -  (h_n sin(az) cos(el) + v_n sin(el)) / c,    R(t) = R0 + v t

The first term is the out-and-back path; the second is how much earlier the
wavefront reaches element n (at horizontal/vertical position h_n, v_n) when the
target sits at azimuth az and elevation el. Each waveform's
``echo(tau, ...)`` method turns those delays into received samples (a delayed
pulse, a dechirped beat tone, or a Doppler-shifted CW tone). Because ``tau``
is evaluated at every sample instant, target motion during a pulse or a dwell,
range migration and pulsed range folding all come out of the simulation
naturally rather than being bolted on.

Units: noise has unit power per recorded sample, so a target's amplitude encodes
its per-sample SNR. Give each target ``snr_db`` directly, or a radar cross
section plus a :class:`~radarbench.budget.RadarHardware` so the radar equation sets
it.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np

from .budget import RadarHardware, per_sample_snr
from .waveforms.base import C, Waveform


@dataclass
class Target:
    """Point target in radar (polar) coordinates.

    ``range`` is at time zero; ``velocity`` is radial (positive = moving away);
    ``angle_deg`` is azimuth and ``elevation_deg`` is elevation above boresight.
    """

    range: float
    velocity: float = 0.0
    angle_deg: float = 0.0
    rcs: float = 1.0
    snr_db: float | None = None
    label: str = ""
    elevation_deg: float = 0.0

    def at(self, t: float) -> "Target":
        """State at time ``t`` (radial motion only, angles held constant)."""
        return Target(self.range + self.velocity * t, self.velocity, self.angle_deg,
                      self.rcs, self.snr_db, self.label, self.elevation_deg)


@dataclass
class CartesianTarget:
    """Point target moving in a straight line
    (``y`` along boresight, ``x`` to the side, ``z`` up)."""

    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    rcs: float = 1.0
    snr_db: float | None = None
    label: str = ""
    z: float = 0.0
    vz: float = 0.0

    def at(self, t: float) -> Target:
        x, y, z = self.x + self.vx * t, self.y + self.vy * t, self.z + self.vz * t
        r = math.sqrt(x * x + y * y + z * z)
        vr = (x * self.vx + y * self.vy + z * self.vz) / r
        return Target(r, vr, math.degrees(math.atan2(x, y)), self.rcs, self.snr_db, self.label,
                      math.degrees(math.atan2(z, math.hypot(x, y))))


def _snr_linear(wf: Waveform, tgt: Target, hardware: RadarHardware | None) -> float:
    if tgt.snr_db is not None:
        return 10 ** (tgt.snr_db / 10)
    if hardware is None:
        raise ValueError("each target needs snr_db, or pass hardware= so SNR can be computed from rcs")
    return float(per_sample_snr(wf, hardware, tgt.rcs, tgt.range))


def simulate_frame(
    wf: Waveform,
    targets: Sequence[Target | CartesianTarget],
    hardware: RadarHardware | None = None,
    t0: float = 0.0,
    noise: bool = True,
    rng=None,
) -> np.ndarray:
    """Simulate one coherent dwell of raw receiver data.

    Returns ``(n_rx, n_pulses, n_fast)``: complex, or real for an FMCW radar
    with ``complex_adc=False``. ``t0`` is when the dwell starts.
    """
    rng = np.random.default_rng(rng)
    if hasattr(wf, "simulate"):  # e.g. TDM-MIMO: transmitters take turns
        moved = [raw.at(t0) for raw in targets]
        return wf.simulate(moved, [_snr_linear(wf, tg, hardware) for tg in moved], t0, noise, rng)
    t_fast = wf.fast_time()
    m = np.arange(wf.n_pulses)
    # stored row m was recorded at chirp m, or at chirp N-1-m if the reader stored them backwards
    rec = m[::-1] if getattr(wf, "chirps_reversed", False) else m
    t = (rec * wf.pri)[:, None] + t_fast[None, :]
    shape = wf.raw_shape
    sig = np.zeros(shape, dtype=np.complex128)
    pos = wf.positions

    for raw in targets:
        tgt = raw.at(t0)
        if wf.measures_range and tgt.range > wf.max_range:
            warnings.warn(f"target at {tgt.range:.1f} m is beyond the unambiguous range "
                          f"{wf.max_range:.1f} m and will appear folded/aliased", stacklevel=2)
        snr = _snr_linear(wf, tgt, hardware)
        amp = math.sqrt(snr) if wf.complex_adc else math.sqrt(2 * snr)
        tau0 = 2 * (tgt.range + tgt.velocity * t) / C
        az, el = math.radians(tgt.angle_deg), math.radians(tgt.elevation_deg)
        path = (pos[:, 0] * math.sin(az) * math.cos(el) + pos[:, 1] * math.sin(el)) / C
        for n in range(wf.n_rx):
            sig[n] += amp * wf.echo(tau0 - path[n], t_fast, m)

    if wf.complex_adc:
        out = sig
        if noise:
            out = out + (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / math.sqrt(2)
    else:
        out = sig.real
        if noise:
            out = out + rng.standard_normal(shape)
    mask = wf.receive_mask()
    if mask is not None:
        out = out * mask[None, None, :]
    return out


def simulate_scene(
    wf: Waveform,
    targets: Sequence[Target | CartesianTarget],
    n_frames: int,
    frame_period: float,
    hardware: RadarHardware | None = None,
    rng=None,
) -> Iterator[tuple[float, np.ndarray, list[Target]]]:
    """Yield ``(t_center, raw, truth)`` for consecutive dwells.

    ``truth`` holds each target's polar state at the centre of the dwell, the
    moment the range/Doppler estimate best represents.
    """
    if frame_period < wf.dwell_time:
        raise ValueError("frame_period is shorter than one dwell")
    rng = np.random.default_rng(rng)
    for k in range(n_frames):
        t_start = k * frame_period
        t_center = t_start + wf.dwell_time / 2
        raw = simulate_frame(wf, targets, hardware, t0=t_start, rng=rng)
        yield t_center, raw, [tgt.at(t_center) for tgt in targets]
