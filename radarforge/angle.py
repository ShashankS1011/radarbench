"""Angle of arrival: steering vectors, Bartlett (delay-and-sum), MVDR and FFT,
for linear arrays (azimuth) and 2-D arrays (azimuth + elevation).

First principles
----------------
A plane wave arriving from azimuth ``az`` and elevation ``el`` reaches an
element at horizontal/vertical position ``(h, v)`` earlier than one at the
origin by the extra path ``h sin(az) cos(el) + v sin(el)``. That is a phase

    psi = 2 pi (h sin(az) cos(el) + v sin(el)) / lambda

The vector of those phases across all elements is the **steering vector**
``a(az, el)``. Finding the angle means asking "which ``a`` best matches the
phases I measured?" A horizontal line of elements only senses azimuth; adding
vertical extent (a 2-D array) also senses elevation, which is what places a
detection in 3-D space.

* **Bartlett / delay-and-sum** (``bartlett``): undo each candidate's phases and
  add the channels: ``P = |a^H x|^2 / N``. This *is* beamforming. Robust; its
  resolution is about ``lambda / aperture`` radians.
* **MVDR / Capon** (``mvdr``): for each direction, find the weights that keep
  gain 1 toward it while minimising all other received power:
  ``P = 1 / (a^H R^-1 a)``. Sharper peaks and deeper nulls, but needs a
  covariance ``R`` from several snapshots and is sensitive to calibration errors.
* **FFT** (``fft``, linear arrays only): with equal spacing, Bartlett on a uniform
  grid of ``sin(az)`` is exactly an FFT across channels.

Spacing wider than lambda/2 makes several angles produce the same phases
(grating lobes); angles beyond ``wf.unambiguous_angle_deg`` fold back.
"""

from __future__ import annotations

import numpy as np


def steering_vector(angles_deg, n_rx: int, spacing: float, wavelength: float) -> np.ndarray:
    """ULA steering vectors, shape ``(n_angles, n_rx)``."""
    pos = np.column_stack([np.arange(n_rx) * spacing, np.zeros(n_rx)])
    return array_steering(pos, wavelength, angles_deg)


def array_steering(positions: np.ndarray, wavelength: float, az_deg, el_deg=0.0) -> np.ndarray:
    """Steering vectors for arbitrary element positions ``(n_rx, 2)`` (h, v in metres).

    ``az_deg`` and ``el_deg`` broadcast together; result shape ``(n_dirs, n_rx)``.
    """
    az, el = np.broadcast_arrays(np.radians(np.atleast_1d(az_deg)), np.radians(np.atleast_1d(el_deg)))
    az, el = az.ravel(), el.ravel()
    path = np.outer(np.sin(az) * np.cos(el), positions[:, 0]) + np.outer(np.sin(el), positions[:, 1])
    return np.exp(1j * 2 * np.pi * path / wavelength)


def cfg_steering(wf, az_deg, el_deg=0.0) -> np.ndarray:
    """Steering vectors for the array described by waveform ``wf``."""
    return array_steering(wf.positions, wf.wavelength, az_deg, el_deg)


def covariance(snapshots: np.ndarray) -> np.ndarray:
    """Sample covariance from snapshots shaped ``(n_snapshots, n_rx)``."""
    x = np.atleast_2d(snapshots)
    return x.T @ x.conj() / x.shape[0]


def bartlett_spectrum(x: np.ndarray, steering: np.ndarray) -> np.ndarray:
    """Delay-and-sum power for channel vector(s) ``x`` (..., n_rx) -> (..., n_dirs)."""
    y = np.tensordot(x, steering.conj(), axes=([-1], [1]))
    return np.abs(y) ** 2 / steering.shape[1]


def mvdr_spectrum(cov: np.ndarray, steering: np.ndarray, loading: float = 1e-2) -> np.ndarray:
    """Capon/MVDR spectrum. ``loading`` adds that fraction of the average channel
    power to the diagonal (diagonal loading) so the inverse stays well behaved."""
    n = cov.shape[0]
    r = cov + loading * np.real(np.trace(cov)) / n * np.eye(n)
    r_inv = np.linalg.inv(r)
    denom = np.einsum("an,nm,am->a", steering.conj(), r_inv, steering)
    return 1.0 / np.maximum(np.real(denom), 1e-30)


def fft_angle(x: np.ndarray, wf, n_fft: int = 64, window="rect"):
    """Azimuth spectrum by FFT across channels (uniform linear arrays only).

    Returns ``(angles_deg, power)`` restricted to physically valid angles.
    """
    from .processing import get_window

    w = get_window(window, wf.n_rx)
    spec = np.fft.fftshift(np.fft.fft(x * w, n=n_fft, axis=-1), axes=-1)
    u = (np.arange(n_fft) - n_fft // 2) / n_fft  # cycles per element
    s = u * wf.wavelength / wf.element_spacing  # sin(theta)
    valid = np.abs(s) <= 1
    return np.degrees(np.arcsin(s[valid])), np.abs(spec[..., valid]) ** 2


def _parabolic(y_m, y_0, y_p) -> float:
    den = y_m - 2 * y_0 + y_p
    if den >= 0:
        return 0.0
    return float(np.clip(0.5 * (y_m - y_p) / den, -0.5, 0.5))


def peak_angle(angles_deg: np.ndarray, spectrum: np.ndarray) -> float:
    """Peak of an angle spectrum with parabolic (sub-grid) interpolation in dB."""
    i = int(np.argmax(spectrum))
    if 0 < i < len(spectrum) - 1:
        s = 10 * np.log10(np.maximum(spectrum[i - 1: i + 2], 1e-30))
        step = angles_deg[i + 1] - angles_deg[i]
        return float(angles_deg[i] + _parabolic(*s) * step)
    return float(angles_deg[i])


def _spectrum(x, steering, method, snapshots, loading):
    if method == "bartlett":
        return bartlett_spectrum(x, steering)
    if method == "mvdr":
        snaps = x[None, :] if snapshots is None else snapshots
        return mvdr_spectrum(covariance(snaps), steering, loading)
    raise ValueError("method must be 'bartlett', 'mvdr' or 'fft'")


def estimate_angle(x, wf, method="bartlett", grid_deg=None, snapshots=None, loading=1e-2):
    """Estimate azimuth from a channel vector ``x`` (n_rx,), assuming elevation 0.

    Returns ``(angle_deg, grid_deg, spectrum)``. For MVDR, pass ``snapshots``
    (n_snap, n_rx) from neighbouring cells; otherwise x alone is used.
    """
    if np.ptp(wf.positions[:, 0]) == 0:
        return 0.0, np.array([0.0]), np.array([1.0])
    if method == "fft":
        grid, spec = fft_angle(x, wf, n_fft=max(64, 8 * wf.n_rx))
        return peak_angle(grid, spec), grid, spec
    if grid_deg is None:
        lim = wf.unambiguous_angle_deg
        grid_deg = np.arange(-lim, lim + 1e-9, 0.5)
    spec = _spectrum(x, cfg_steering(wf, grid_deg), method, snapshots, loading)
    return peak_angle(grid_deg, spec), grid_deg, spec


def estimate_az_el(x, wf, method="bartlett", az_grid=None, el_grid=None, snapshots=None,
                   loading=1e-2, refine: bool = True) -> tuple[float, float]:
    """Estimate (azimuth, elevation) in degrees with a 2-D array.

    Searches a coarse 2-D grid, then refines each angle with a fine 1-D search
    through the peak (with parabolic interpolation). Falls back to azimuth-only
    when the array has no vertical extent.
    """
    if not wf.has_elevation:
        az, _, _ = estimate_angle(x, wf, "bartlett" if method == "fft" else method,
                                  az_grid, snapshots, loading)
        return az, 0.0
    if method == "fft":
        method = "bartlett"
    lim_a, lim_e = wf.unambiguous_angle_deg, wf.unambiguous_elevation_deg
    az_grid = np.arange(-lim_a, lim_a + 1e-9, 2.0) if az_grid is None else az_grid
    el_grid = np.arange(-lim_e, lim_e + 1e-9, 2.0) if el_grid is None else el_grid
    A, E = np.meshgrid(az_grid, el_grid, indexing="ij")
    spec = _spectrum(x, cfg_steering(wf, A.ravel(), E.ravel()), method, snapshots, loading)
    i = int(np.argmax(spec))
    az, el = float(A.ravel()[i]), float(E.ravel()[i])
    if refine:
        fa = np.clip(np.arange(az - 3, az + 3.01, 0.25), -lim_a, lim_a)
        az = peak_angle(fa, _spectrum(x, cfg_steering(wf, fa, el), method, snapshots, loading))
        fe = np.clip(np.arange(el - 3, el + 3.01, 0.25), -lim_e, lim_e)
        el = peak_angle(fe, _spectrum(x, cfg_steering(wf, az, fe), method, snapshots, loading))
    return az, el


def range_angle_map(rd_cube, wf, grid_deg=None, doppler_bins=None):
    """Delay-and-sum range-azimuth power map (elevation 0), summed over Doppler bins.

    ``rd_cube`` is ``(n_rx, n_doppler, n_range)``. Returns ``(grid_deg, power)``
    with power shaped ``(n_angles, n_range)``.
    """
    if grid_deg is None:
        lim = wf.unambiguous_angle_deg
        grid_deg = np.arange(-lim, lim + 1e-9, 1.0)
    a = cfg_steering(wf, grid_deg)
    bins = range(rd_cube.shape[1]) if doppler_bins is None else doppler_bins
    out = np.zeros((len(grid_deg), rd_cube.shape[2]))
    for d in bins:
        out += np.abs(a.conj() @ rd_cube[:, d, :]) ** 2
    return grid_deg, out / wf.n_rx


# --------------------------------------------------------------------------
# subspace methods: MUSIC, ESPRIT, and how many sources there are
# --------------------------------------------------------------------------
#
# First principles: with K sources and N > K elements, the covariance matrix R
# has K large eigenvalues (signal + noise) and N - K small ones equal to the
# noise power. Their eigenvectors split space in two: the *signal subspace* is
# spanned by the sources' steering vectors, and the *noise subspace* is exactly
# perpendicular to every source steering vector. That geometric fact, not the
# beamwidth, sets the resolution — so subspace methods can separate sources
# much closer than lambda / aperture, given enough SNR and snapshots.


def forward_backward(cov: np.ndarray) -> np.ndarray:
    """Forward-backward averaging ``(R + J R* J) / 2`` for a ULA.

    Doubles the effective snapshots and partly decorrelates coherent sources
    (e.g. a target and its ground-bounce multipath).
    """
    j = np.eye(cov.shape[0])[::-1]
    return 0.5 * (cov + j @ cov.conj() @ j)


def estimate_n_sources(cov: np.ndarray, n_snapshots: int) -> int:
    """Number of sources by the MDL (minimum description length) criterion.

    For each candidate K it compares how "flat" (noise-like) the N - K smallest
    eigenvalues are, against a penalty that grows with K, and picks the minimum.
    """
    lam = np.sort(np.maximum(np.real(np.linalg.eigvalsh(cov)), 1e-30))[::-1]
    n = len(lam)
    best, best_k = np.inf, 0
    for k in range(n):
        tail = lam[k:]
        ratio = np.exp(np.mean(np.log(tail))) / np.mean(tail)  # geometric / arithmetic mean
        mdl = -n_snapshots * (n - k) * np.log(ratio) + 0.5 * k * (2 * n - k) * np.log(n_snapshots)
        if mdl < best:
            best, best_k = mdl, k
    return best_k


def music_spectrum(cov: np.ndarray, steering: np.ndarray, n_sources: int) -> np.ndarray:
    """MUSIC pseudo-spectrum ``1 / ||E_n^H a||^2`` (peaks where a is perpendicular to noise space)."""
    _, vecs = np.linalg.eigh(cov)  # ascending eigenvalues
    en = vecs[:, : cov.shape[0] - n_sources]
    proj = np.abs(steering.conj() @ en) ** 2
    return 1.0 / np.maximum(proj.sum(axis=1), 1e-30)


def find_peaks_1d(grid: np.ndarray, spectrum: np.ndarray, n: int) -> np.ndarray:
    """The ``n`` largest local maxima of a spectrum, sub-grid interpolated, sorted by angle."""
    s = np.asarray(spectrum)
    idx = [i for i in range(1, len(s) - 1) if s[i] >= s[i - 1] and s[i] > s[i + 1]]
    idx = sorted(idx, key=lambda i: s[i], reverse=True)[:n]
    out = []
    for i in idx:
        y = 10 * np.log10(np.maximum(s[i - 1: i + 2], 1e-30))
        out.append(grid[i] + _parabolic(*y) * (grid[1] - grid[0]))
    return np.sort(np.array(out))


def esprit(cov: np.ndarray, n_sources: int, wf) -> np.ndarray:
    """ESPRIT angles (deg) for a uniform linear array — no grid search.

    The array is split into two overlapping sub-arrays shifted by one element.
    Their signal subspaces differ only by a rotation whose eigenvalues are
    ``exp(j 2 pi d sin(theta) / lambda)``, so the angles come out in closed form.
    """
    _, vecs = np.linalg.eigh(cov)
    es = vecs[:, -n_sources:]
    e1, e2 = es[:-1], es[1:]
    phi = np.linalg.lstsq(e1, e2, rcond=None)[0]
    psi = np.angle(np.linalg.eigvals(phi))
    s = np.clip(psi * wf.wavelength / (2 * np.pi * wf.element_spacing), -1, 1)
    return np.sort(np.degrees(np.arcsin(s)))


def array_pattern(wf, az_deg, weights=None, steer_deg: float = 0.0, el_deg: float = 0.0) -> np.ndarray:
    """Normalised beam pattern (dB) of the receive array steered to ``steer_deg``.

    ``weights`` is a taper (name such as 'taylor' or an array) applied across
    elements; it lowers sidelobes and widens the main beam, exactly as a window
    does for an FFT.
    """
    from .processing import get_window

    n = wf.n_rx
    w = get_window(weights, n) if weights is None or isinstance(weights, (str, tuple)) else np.asarray(weights)
    a0 = cfg_steering(wf, steer_deg, el_deg)[0] * w
    a = cfg_steering(wf, az_deg, el_deg)
    p = np.abs(a.conj() @ a0) ** 2
    return 10 * np.log10(np.maximum(p / p.max(), 1e-30))
