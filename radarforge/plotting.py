"""Optional matplotlib helpers (``pip install radarforge[plot]``)."""

from __future__ import annotations

import numpy as np

from .angle import range_angle_map
from .processing import to_db


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install radarforge[plot]") from exc
    return plt


def plot_range_doppler(result, ax=None, dynamic_range_db: float = 60.0, show_detections: bool = True):
    """Range-Doppler map in dB with detections circled.

    For a radar without range (CW) this draws the Doppler (velocity) spectrum.
    """
    plt = _plt()
    ax = ax or plt.subplots(figsize=(8, 5))[1]
    img = to_db(result.power)
    vmax = img.max()
    r, v = result.range_axis, result.velocity_axis
    if img.shape[1] == 1:
        ax.plot(v, img[:, 0], lw=1)
        ax.plot(v, to_db(result.threshold[:, 0]), "--", lw=1, label="CFAR threshold")
        for d in result.detections if show_detections else []:
            ax.plot(d.velocity, to_db(np.array([d.power]))[0], "o", mfc="none", mec="r", ms=10)
        ax.set_xlabel("Radial velocity (m/s, + = away)")
        ax.set_ylabel("Power (dB)")
        ax.set_ylim(vmax - dynamic_range_db, vmax + 3)
        ax.set_title("Doppler spectrum")
        ax.legend(fontsize=8)
        return ax
    im = ax.imshow(img, aspect="auto", origin="lower", extent=[r[0], r[-1], v[0], v[-1]],
                   vmin=vmax - dynamic_range_db, vmax=vmax, cmap="viridis")
    if show_detections:
        for d in result.detections:
            ax.plot(d.range, d.velocity, "o", mfc="none", mec="r", ms=10)
    ax.set_xlabel("Range (m)")
    ax.set_ylabel("Radial velocity (m/s, + = away)")
    ax.set_title("Range-Doppler map")
    plt.colorbar(im, ax=ax, label="Power (dB)")
    return ax


def plot_range_angle(result, wf, ax=None, dynamic_range_db: float = 40.0):
    """Range-azimuth map (delay-and-sum, summed over Doppler) in dB."""
    plt = _plt()
    ax = ax or plt.subplots(figsize=(8, 5))[1]
    grid, p = range_angle_map(result.rd_cube, wf)
    img = to_db(p)
    vmax = img.max()
    r = result.range_axis
    im = ax.imshow(img, aspect="auto", origin="lower", extent=[r[0], r[-1], grid[0], grid[-1]],
                   vmin=vmax - dynamic_range_db, vmax=vmax, cmap="magma")
    ax.set_xlabel("Range (m)")
    ax.set_ylabel("Azimuth (deg)")
    ax.set_title("Range-angle map")
    plt.colorbar(im, ax=ax, label="Power (dB)")
    return ax


def plot_tracks(tracks, ax=None, detections_history=None):
    """Top-down x-y view of track histories (and optional raw detections)."""
    plt = _plt()
    ax = ax or plt.subplots(figsize=(6, 6))[1]
    if detections_history:
        pts = [(d.x, d.y) for frame in detections_history for d in frame if np.isfinite(d.range)]
        if pts:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, ".", color="0.7", ms=3, label="detections")
    for tr in tracks:
        h = np.array([s for _, s in tr.history])
        ax.plot(h[:, 0], h[:, 1], "-", lw=2, label=f"track {tr.id}")
    ax.plot(0, 0, "k^", ms=10, label="radar")
    ax.set_xlabel("x (m, cross-range)")
    ax.set_ylabel("y (m, boresight)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best", fontsize=8)
    ax.set_title("Tracks (top-down)")
    return ax


def plot_spectrogram(spec, ax=None, dynamic_range_db: float = 50.0, title: str = "Micro-Doppler spectrogram",
                     v_limits: tuple | None = None):
    """Velocity vs time spectrogram in dB; ``v_limits`` zooms the velocity axis."""
    plt = _plt()
    ax = ax or plt.subplots(figsize=(8, 4))[1]
    img = spec.db.T
    vmax = img.max()
    im = ax.imshow(img, aspect="auto", origin="lower",
                   extent=[spec.times[0], spec.times[-1], spec.velocities[0], spec.velocities[-1]],
                   vmin=vmax - dynamic_range_db, vmax=vmax, cmap="jet")
    if v_limits is not None:
        ax.set_ylim(*v_limits)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Radial velocity (m/s)")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="Power (dB)")
    return ax


def plot_pointcloud(cloud, labels=None, ax=None, color_by: str = "velocity"):
    """3-D scatter of a point cloud, coloured by velocity, SNR or cluster label."""
    plt = _plt()
    if ax is None:
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection="3d")
    if labels is not None:
        c, cmap = labels, "tab10"
    else:
        c, cmap = getattr(cloud, color_by), "coolwarm" if color_by == "velocity" else "viridis"
    sc = ax.scatter(cloud.x, cloud.y, cloud.z, c=c, cmap=cmap, s=12)
    ax.scatter([0], [0], [0], marker="^", c="k", s=60)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m, boresight)")
    ax.set_zlabel("z (m, up)")
    ax.set_title("Radar point cloud")
    if labels is None:
        plt.colorbar(sc, ax=ax, label=color_by, shrink=0.6)
    return ax


def plot_rti(times, ranges, db, ax=None, dynamic_range_db: float = 40.0, max_range: float | None = None):
    """Range-time-intensity image (e.g. from ``coffeecan.range_time_intensity``)."""
    plt = _plt()
    ax = ax or plt.subplots(figsize=(8, 5))[1]
    r_hi = ranges[-1] if max_range is None else max_range
    keep = ranges <= r_hi
    im = ax.imshow(db[:, keep], aspect="auto", origin="lower", cmap="jet",
                   extent=[ranges[0], ranges[keep][-1], times[0], times[-1]], vmin=-dynamic_range_db, vmax=0)
    ax.set_xlabel("Range (m)")
    ax.set_ylabel("Time (s)")
    ax.set_title("Range-time intensity")
    plt.colorbar(im, ax=ax, label="dB")
    return ax


def plot_sar(img, x_grid, y_grid, ax=None, dynamic_range_db: float = 40.0):
    """SAR image in dB (e.g. from ``sar.backproject``)."""
    from .sar import image_db

    plt = _plt()
    ax = ax or plt.subplots(figsize=(7, 6))[1]
    im = ax.imshow(image_db(img, dynamic_range_db), origin="lower", cmap="gray", aspect="equal",
                   extent=[x_grid[0], x_grid[-1], y_grid[0], y_grid[-1]], vmin=-dynamic_range_db, vmax=0)
    ax.set_xlabel("Cross-range x (m)")
    ax.set_ylabel("Down-range y (m)")
    ax.set_title("SAR image")
    plt.colorbar(im, ax=ax, label="dB")
    return ax
