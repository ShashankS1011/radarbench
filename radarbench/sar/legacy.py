"""The original (v0.3) straight-rail helpers, kept so existing code keeps working."""

from __future__ import annotations

import math

import numpy as np

from ..simulate import Target, simulate_frame


def simulate_rail_sar(wf, scatterers, positions_x, hardware=None, noise: bool = True, rng=None) -> np.ndarray:
    """Raw data (one chirp/pulse per position) for a radar stopping at each x along a rail.

    ``scatterers`` is a list of ``(x, y, snr_db)`` point targets (y = distance
    in front of the rail). ``wf`` should have one repetition and one receiver.
    Returns ``(n_positions, n_fast)``. For moving platforms, 3-D tracks, beams
    and moving targets use :func:`radarbench.sar.simulate_sar`.
    """
    rng = np.random.default_rng(rng)
    out = []
    for xp in positions_x:
        tg = [Target(range=math.hypot(x - xp, y), snr_db=s) for x, y, s in scatterers]
        out.append(simulate_frame(wf, tg, hardware, noise=noise, rng=rng)[0, 0])
    return np.array(out)


def cross_range_resolution(wavelength: float, range_m: float, aperture_m: float) -> float:
    """Theoretical cross-range resolution ``lambda R / (2 L)``, m.

    Why: a synthetic aperture of length L, used two-way (out and back), has a
    beam ``lambda / (2 L)`` radians wide; at range R that is ``lambda R / (2 L)``
    metres. (The -3 dB width of an unweighted aperture is 0.886 times this.)
    """
    return wavelength * range_m / (2 * aperture_m)


def image_db(img: np.ndarray, dynamic_range_db: float = 40.0) -> np.ndarray:
    """|image| in dB relative to its peak, clipped at ``-dynamic_range_db``."""
    m = np.abs(img)
    return np.maximum(20 * np.log10(np.maximum(m / max(m.max(), 1e-300), 1e-30)), -dynamic_range_db)
