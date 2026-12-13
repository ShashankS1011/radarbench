"""Ambiguities: resolving folded velocity / range with staggered PRFs, and the
ambiguity function of a waveform.

First principles
----------------
A radar samples the world periodically, so it can only measure velocity and
range *modulo* a span:

* velocity wraps every ``2 v_max = lambda / (2 T)`` (Doppler is sampled once per
  repetition T);
* pulsed range wraps every ``R_u = c T / 2`` (an echo from an earlier pulse
  arrives during a later listening window).

Measuring with two or more different repetition intervals breaks the tie: the
true value must be consistent with every folded measurement, and the spans are
different, so only one candidate (within a stated limit) fits them all. This is
the idea behind the Chinese remainder theorem; :func:`unwrap` solves it by
searching the candidates directly, which tolerates measurement noise.

The **ambiguity function** ``|chi(tau, f_d)|`` shows how a waveform's matched
filter responds to an echo with delay offset tau and Doppler offset f_d. Its
peak width along tau is the range resolution, along f_d the Doppler resolution;
ridges reveal couplings (an LFM pulse's diagonal ridge = range-Doppler coupling),
and side peaks reveal ambiguities.
"""

from __future__ import annotations

import itertools

import numpy as np


def unwrap(measured: list, spans: list, limit: float, tolerance: float | None = None) -> tuple[float, float]:
    """Find the true value from folded measurements taken with different spans.

    ``measured[i]`` is known only modulo ``spans[i]`` (it lies in
    ``[-spans[i]/2, spans[i]/2)``). Every candidate ``measured[0] + k * spans[0]``
    within ``+/-limit`` is folded into each other span and scored by the total
    squared mismatch. Returns ``(estimate, rms_mismatch)``; the estimate is the
    mean of the matching unfolded values. A large mismatch means the spans or
    the limit cannot resolve this case.

    For velocity use ``spans = [2 * wf.max_velocity for wf in radars]``; for
    pulsed range use ``spans = [c * pri / 2 ...]`` with measurements in
    ``[0, span)`` shifted accordingly.
    """
    m = np.asarray(measured, float)
    sp = np.asarray(spans, float)
    kmax = int(np.ceil(limit / sp[0])) + 1
    best = (np.inf, 0.0)
    for k in range(-kmax, kmax + 1):
        cand = m[0] + k * sp[0]
        if abs(cand) > limit:
            continue
        unf = [cand]
        err = 0.0
        for mi, si in zip(m[1:], sp[1:]):
            n = np.round((cand - mi) / si)
            u = mi + n * si
            unf.append(u)
            err += (u - cand) ** 2
        if err < best[0]:
            best = (err, float(np.mean(unf)))
    rms = float(np.sqrt(best[0] / max(len(m) - 1, 1)))
    if tolerance is not None and rms > tolerance:
        raise ValueError(f"no consistent unwrapping within tolerance (rms mismatch {rms:.3g})")
    return best[1], rms


def fold(value, span):
    """Fold a value into ``[-span/2, span/2)`` (what a radar with that span measures)."""
    return (np.asarray(value) + span / 2) % span - span / 2


def max_unambiguous(spans: list) -> float:
    """Largest |value| two or more spans can resolve in principle (half their LCM).

    Spans are compared on a fine grid, so this is an estimate for real-valued spans.
    """
    q = 1e-3 * min(spans)
    ints = [int(round(s / q)) for s in spans]
    lcm = ints[0]
    for v in ints[1:]:
        lcm = lcm * v // np.gcd(lcm, v)
    return lcm * q / 2


def ambiguity_function(signal: np.ndarray, fs: float, max_delay: float | None = None,
                       dopplers: np.ndarray | None = None, n_delay: int = 201):
    """Narrowband ambiguity function |chi(tau, f_d)| of a sampled complex pulse.

    Returns ``(delays_s, dopplers_hz, magnitude)`` with magnitude normalised to 1
    at the origin; shape ``(n_doppler, n_delay)``.
    """
    s = np.asarray(signal, complex)
    n = len(s)
    t = np.arange(n) / fs
    if max_delay is None:
        max_delay = n / fs
    if dopplers is None:
        bw = fs / 2
        dopplers = np.linspace(-bw / 4, bw / 4, 201)
    lags = np.unique(np.round(np.linspace(-max_delay, max_delay, n_delay) * fs).astype(int))
    out = np.zeros((len(dopplers), len(lags)))
    e = np.exp(2j * np.pi * np.outer(dopplers, t))  # (n_dop, n)
    for j, lag in enumerate(lags):
        if abs(lag) >= n:
            continue
        if lag >= 0:
            a, b, ee = s[lag:], s[: n - lag], e[:, lag:]
        else:
            a, b, ee = s[: n + lag], s[-lag:], e[:, : n + lag]
        out[:, j] = np.abs((ee * a[None, :] * np.conj(b)[None, :]).sum(1))
    return lags / fs, np.asarray(dopplers), out / np.max(out)
