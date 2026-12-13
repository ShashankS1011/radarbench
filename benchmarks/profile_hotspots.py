"""Where does the time go? cProfile over the realistic workloads.

Run:  python benchmarks/profile_hotspots.py [--backend numpy|numba] [--top 8]

Workloads: the street_77ghz and crowded_street_77ghz scenes through the full
pipeline (CA and OS CFAR; steady state, after the first frame), 2-D CFAR on a
256 x 1024 map, MUSIC angle scans (pipeline with angle_method="music" plus 200
stand-alone scans of 1201 angles), the multi-target tracker (40 targets x 50
frames), a micro-Doppler spectrogram of 400 000 slow-time samples, and SAR
backprojection on 500 positions x 400 x 400 pixels. For each, the functions with
the largest *own* time (``tottime``, time spent in the function itself, not in
what it calls) are listed: that is where an optimisation can bite.
"""

from __future__ import annotations

import argparse
import cProfile
import os
import pstats
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import radarbench as orad  # noqa: E402
from radarbench import accel  # noqa: E402


def workloads():
    from radarbench.bench import SCENARIOS
    from radarbench.pipeline import RadarPipeline

    w = {}
    for scene in ("street_77ghz", "crowded_street_77ghz"):
        sc = SCENARIOS[scene]
        frames = [raw for _, raw, _ in sc.frames()]
        for method in ("ca", "os"):
            pipe = RadarPipeline(sc.waveform, orad.PipelineSettings(cfar_method=method))
            pipe.process(frames[0])
            w[f"pipeline {scene} {method}"] = (lambda p=pipe, f=frames: [p.process(x) for x in f])
    rng = np.random.default_rng(0)
    p = rng.exponential(size=(256, 1024))
    w["ca_cfar_2d 256x1024"] = lambda: orad.ca_cfar_2d(p)
    w["os_cfar_2d 256x1024"] = lambda: orad.os_cfar_2d(p)

    sc = SCENARIOS["crowded_street_77ghz"]
    frames = [raw for _, raw, _ in sc.frames()]
    pm = RadarPipeline(sc.waveform, orad.PipelineSettings(angle_method="music"))
    pm.process(frames[0])
    w["pipeline crowded music angle"] = lambda: [pm.process(x) for x in frames]
    from radarbench.angle import cfg_steering, covariance, music_spectrum

    wf = SCENARIOS["mimo_77ghz"].waveform
    snaps = rng.standard_normal((9, wf.positions.shape[0])) + 1j * rng.standard_normal((9, wf.positions.shape[0]))
    grid = np.arange(-60, 60.01, 0.1)
    w["MUSIC 200 scans x 1201 angles"] = lambda: [music_spectrum(covariance(snaps), cfg_steering(wf, grid), 1)
                                                  for _ in range(200)]

    from radarbench.detection import Detection

    def track():
        tk = orad.Tracker()
        r = np.random.default_rng(1)
        rr, aa, vv = r.uniform(5, 80, 40), r.uniform(-50, 50, 40), r.uniform(-10, 10, 40)
        for f in range(50):
            dets = [Detection(float(rr[i] + vv[i] * 0.1 * f + r.normal(0, 0.1)), float(vv[i]), float(aa[i]),
                              20.0, 1.0, 0, 0) for i in range(40)]
            tk.update(dets, f * 0.1)

    w["tracker 40 targets x 50 frames"] = track
    x = rng.standard_normal(400_000) + 1j * rng.standard_normal(400_000)
    w["spectrogram 400k samples"] = lambda: orad.spectrogram(x, 50e-6, 3.9e-3)

    from radarbench.sar import Track, backproject, simulate_sar
    from radarbench.waveforms import FMCW

    swf = FMCW(fc=76.5e9, bandwidth=1e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6, n_samples=400,
               n_chirps=1)
    v = swf.wavelength / 4 / swf.pri
    tr = Track.linear([-(499) * v * swf.pri / 2, 0, 0], [v, 0, 0], 500, swf.pri)
    raw = simulate_sar(swf, tr, [(-0.5, 12.0, 0.0), (0.4, 14.0, 0.0), (0.0, 16.0, 0.0)], rng=13)
    xg, yg = np.linspace(-1.5, 1.5, 400), np.linspace(11, 17, 400)
    w["SAR backprojection 500 x 400x400"] = lambda: backproject(raw, swf, track=tr, x_grid=xg, y_grid=yg)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="numpy")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--only", default=None, help="substring: profile only matching workloads")
    a = ap.parse_args()
    print("backend:", accel.set_backend(a.backend))
    for name, fn in workloads().items():
        if a.only and a.only not in name:
            continue
        fn()  # warm-up
        pr = cProfile.Profile()
        t0 = time.perf_counter()
        pr.enable()
        fn()
        pr.disable()
        print(f"\n=== {name}: {time.perf_counter() - t0:.3f} s (under the profiler)")
        st = pstats.Stats(pr)
        st.sort_stats("tottime").print_stats(a.top)


if __name__ == "__main__":
    main()
