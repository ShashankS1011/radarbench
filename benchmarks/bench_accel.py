"""Before/after timings for the radarbench.accel speed-ups.

Run:   python benchmarks/bench_accel.py            (all workloads, ~3-6 minutes)
       python benchmarks/bench_accel.py --cpu      (CPU time on one core: robust on a busy machine)
       python benchmarks/bench_accel.py --quick    (smaller SAR image, fewer repeats)
       python benchmarks/bench_accel.py --markdown (print the table for docs/performance.md)

Columns
-------
before   the code as it was before the speed-ups (reproduced in ``benchmarks/reference.py``
         and swapped in for the duration of the measurement)
numpy    the current default (pure NumPy, no optional dependency)
numba    ``radarbench.accel.set_backend("numba")`` (``pip install "radarbench[fast]"``), if installed

Every row also checks the result against "before": masks/noise must be identical,
SAR images within 1e-9 of the peak. Times are the *minimum* of several runs, the
usual way to measure code speed on a shared machine: other programs can only make a
run slower, never faster, so the minimum is the best estimate of the code's own cost.
JIT compile time is excluded (one warm-up call first) and reported separately.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import reference  # noqa: E402

import radarbench as orad  # noqa: E402
from radarbench import accel, cfar  # noqa: E402

CLOCK = time.perf_counter  # --cpu switches to time.process_time (see main)


def best_of(fn, repeats):
    out = fn()  # warm-up (JIT compile, caches)
    times = []
    for _ in range(repeats):
        t0 = CLOCK()
        fn()
        times.append(CLOCK() - t0)
    return min(times), out


def cfar_rows(repeats):
    rng = np.random.default_rng(0)
    p = rng.exponential(size=(256, 1024))
    notch = np.zeros(p.shape, bool)
    notch[126:131] = True  # five zero-velocity rows emptied by clutter removal
    work = {
        "OS-CFAR 2-D, 256x1024": lambda: cfar.os_cfar_2d(p).noise,
        "OS-CFAR 2-D + notch exclusion, 256x1024": lambda: cfar.os_cfar_2d(p, exclude=notch).noise,
        "CA-CFAR 2-D, 256x1024": lambda: cfar.ca_cfar_2d(p).noise,
        "CA-CFAR 2-D + notch exclusion, 256x1024": lambda: cfar.ca_cfar_2d(p, exclude=notch).noise,
    }
    rows = []
    for name, fn in work.items():
        with reference.before():
            t_before, ref = best_of(fn, repeats)
        row = {"name": name, "before": t_before}
        for b in ("numpy", "numba"):
            with accel.use_backend(b) as active:
                if active != b:
                    row[b] = None
                    continue
                row[b], got = best_of(fn, repeats)
                assert np.array_equal(got, ref), f"{name} [{b}] differs from before"
        rows.append(row)
    return rows


def first_os_frame_row():
    """The one-off cost of the first OS-CFAR frame: Pfa calibration on simulated noise."""
    from radarbench.bench import SCENARIOS
    from radarbench.pipeline import _OS_EFF_CACHE, RadarPipeline

    sc = SCENARIOS["street_77ghz"]
    raw = next(iter(sc.frames(1)))[1]

    def first():
        _OS_EFF_CACHE.clear()
        cfar._os_grid.cache_clear()
        cfar.alpha_os.cache_clear()
        return RadarPipeline(sc.waveform, orad.PipelineSettings(cfar_method="os")).process(raw).mask

    with reference.before():
        t0 = CLOCK()
        ref = first()
        tb = CLOCK() - t0
    row = {"name": "first OS frame (Pfa calibration), street_77ghz", "before": tb}
    for b in ("numpy", "numba"):
        with accel.use_backend(b) as active:
            if active != b:
                row[b] = None
                continue
            first()  # JIT warm-up for numba
            t0 = CLOCK()
            got = first()
            row[b] = CLOCK() - t0
            assert np.array_equal(got, ref)
    return row


def pipeline_rows(repeats):
    from radarbench.bench import SCENARIOS
    from radarbench.pipeline import RadarPipeline

    rows = []
    for scene in ("street_77ghz", "crowded_street_77ghz"):
        sc = SCENARIOS[scene]
        frames = [raw for _, raw, _ in sc.frames()]
        for method in ("ca", "os"):
            pipe = RadarPipeline(sc.waveform, orad.PipelineSettings(cfar_method=method))
            pipe.process(frames[0])  # one-off set-up (noise correlation, OS calibration)

            def run(pipe=pipe, frames=frames):
                return [pipe.process(f) for f in frames]

            def key(res):
                return [(d.range, d.velocity, d.angle_deg) for fr in res for d in fr.detections]

            with reference.before():
                tb, ref = best_of(run, repeats)
            row = {"name": f"pipeline {scene}, {method.upper()}-CFAR, per frame", "before": tb / len(frames)}
            for b in ("numpy", "numba"):
                with accel.use_backend(b) as active:
                    if active != b:
                        row[b] = None
                        continue
                    t, got = best_of(run, repeats)
                    row[b] = t / len(frames)
                    assert key(got) == key(ref), f"{scene} {method} [{b}]: detections changed"
            rows.append(row)
    return rows


def sar_row(n_pos, n_pix, repeats):
    from radarbench.sar import Track, simulate_sar
    from radarbench.sar.compress import range_profiles
    from radarbench.waveforms import FMCW

    wf = FMCW(fc=76.5e9, bandwidth=1e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
              n_samples=400, n_chirps=1)
    v = wf.wavelength / 4 / wf.pri
    tr = Track.linear([-(n_pos - 1) * v * wf.pri / 2, 0, 0], [v, 0, 0], n_pos, wf.pri)
    raw = simulate_sar(wf, tr, [(-0.5, 12.0, 0.0), (0.4, 14.0, 0.0), (0.0, 16.0, 0.0)], rng=13)
    X, Y = np.meshgrid(np.linspace(-1.5, 1.5, n_pix), np.linspace(11, 17, n_pix))
    pts = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
    rc, ra = range_profiles(raw, wf, "hann", 8)

    def run():
        return accel.backproject_sum(rc, float(ra[0]), float(ra[1] - ra[0]), tr.positions, pts, np.ones(n_pos),
                                     fc=wf.fc, slope=wf.slope, phase_kind="fmcw")

    with accel.use_backend("numpy"):
        t0 = CLOCK()
        ref = run()  # the numpy backend *is* the original loop: before == numpy
        tn = CLOCK() - t0
    row = {"name": f"SAR backprojection, {n_pos} positions x {n_pix}x{n_pix} px", "before": tn, "numpy": tn}
    with accel.use_backend("numba") as active:
        if active == "numba":
            t0 = CLOCK()
            run()
            row["compile"] = CLOCK() - t0
            row["numba"], got = best_of(run, max(1, repeats - 1))
            err = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
            assert err < 1e-9, err
            row["note"] = f"max diff {err:.1e} of peak"
        else:
            row["numba"] = None
    return row


def fmt(t):
    if t is None:
        return "n/a"
    return f"{t * 1e3:.1f} ms" if t < 10 else f"{t:.1f} s"


def speedup(a, b):
    return "" if (a is None or b is None or b == 0) else f"{a / b:.1f}x"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--cpu", action="store_true",
                    help="measure CPU time on ONE core (Numba limited to 1 thread): the per-core cost of the code, "
                         "insensitive to other programs sharing the machine")
    args = ap.parse_args()
    global CLOCK
    if args.cpu:
        CLOCK = time.process_time
        try:
            import numba

            numba.set_num_threads(1)
        except ImportError:
            pass
    reps = 2 if args.quick else 4
    print(f"radarbench accel benchmark | backends available: {accel.available_backends()} | "
          f"CPU threads: {os.cpu_count()} | load average: {os.getloadavg()[0]:.1f} | "
          f"clock: {'CPU time, 1 thread' if args.cpu else 'wall time, all threads'}", flush=True)
    rows = cfar_rows(reps)
    rows.append(first_os_frame_row())
    rows += pipeline_rows(max(2, reps - 1))
    rows.append(sar_row(200 if args.quick else 500, 200 if args.quick else 400, 2))
    if args.markdown:
        print("\n| workload | before | numpy (now) | numba | speed-up numpy | speed-up numba |")
        print("|---|---:|---:|---:|---:|---:|")
        for r in rows:
            print(f"| {r['name']} | {fmt(r['before'])} | {fmt(r.get('numpy'))} | {fmt(r.get('numba'))} | "
                  f"{speedup(r['before'], r.get('numpy'))} | {speedup(r['before'], r.get('numba'))} |")
    else:
        print(f"\n{'workload':58s} {'before':>10s} {'numpy':>10s} {'numba':>10s} {'x numpy':>8s} {'x numba':>8s}")
        for r in rows:
            print(f"{r['name']:58s} {fmt(r['before']):>10s} {fmt(r.get('numpy')):>10s} {fmt(r.get('numba')):>10s} "
                  f"{speedup(r['before'], r.get('numpy')):>8s} {speedup(r['before'], r.get('numba')):>8s}"
                  + (f"   ({r['note']}; JIT compile {r['compile']:.1f} s)" if "note" in r else ""))
    print("\nAll accelerated results matched 'before' (identical CFAR noise/detections, SAR within 1e-9).")


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        main()
