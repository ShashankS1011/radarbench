"""trimmed_mean_cfar.py -- a CFAR that ignores the loudest neighbours.

Drop this file into your plugins folder (``~/.radarbench/plugins``) or load it
with **Open plugin...** in RadarBench Studio, choose ``trimmed_mean`` as chain B's
CFAR, keep ``ca`` on chain A, and compare them on the ``crowded_street_77ghz``
scenario. Batch mode does the same without a window::

    radarbench-studio --batch --scenario crowded_street_77ghz \\
        --plugin examples/plugins/trimmed_mean_cfar.py --b cfar=trimmed_mean

The problem it solves (first principles)
----------------------------------------
A CFAR detector decides "target or noise" for one cell -- the *cell under
test* (CUT) -- by comparing its power with an estimate of the local noise
level, taken from a ring of *training cells* around it (a few *guard cells*
right next to the CUT are skipped, because a target's energy leaks into them):

    threshold = alpha x (noise estimate),     detect if  power(CUT) > threshold

``alpha`` is chosen so that, on pure noise, the threshold is crossed with a
chosen small probability Pfa (probability of false alarm), e.g. 1e-6.

The stock **cell-averaging** CFAR (``ca``) uses the *mean* of all training
cells. That is the best possible estimate when the training cells hold only
noise -- but on a busy street a second target often sits inside the training
ring. Its power is hundreds of times the noise, so it inflates the mean, lifts
the threshold, and the *first* target can disappear ("target masking").

The **ordered-statistic** CFAR (``os``) fixes masking by using one sorted value
(e.g. the 75th percentile) instead of the mean, at the price of a noisier
estimate (one value carries less information than an average of many).

The idea here: **trimmed mean**
-------------------------------
Sort the training cells, throw away the strongest fraction ``TRIM`` (those
are the likely interfering targets), and average the rest. With TRIM = 0.25
a quarter of the ring can be filled by other targets without lifting the
threshold, yet we still average ~75 % of the cells, so the estimate is almost
as steady as the plain mean. It sits between CA (TRIM = 0) and OS.

The flip side (worth seeing in the Studio): because strong neighbours no longer
lift the threshold, the Doppler/range *sidelobes* of a very strong target --
leakage of its energy into nearby cells, set by the FFT window -- can now cross
it and show up as extra detections. CA hides them by the same masking effect
that hides weak targets. On small maps (e.g. 16 Doppler bins) use fewer
training cells so the ring does not wrap around onto the target itself.

Getting alpha right (the honest part)
-------------------------------------
Throwing away the largest cells makes the estimate *smaller* than the true
noise mean, so the CA formula for alpha would give far too many false
alarms. We need alpha such that, on noise alone,

    Pfa = P( power(CUT) > alpha * T ),   T = mean of the kept training cells.

Noise power summed over K receive channels follows a Gamma(K) distribution,
for which P(power > x) = Q(K, x) is known exactly (``_gamma_q`` below). So if
we draw many example values of T by simulation, then

    Pfa(alpha) = average over the T samples of Q(K, alpha * T)

-- we average exact probabilities instead of counting rare events, so even a
Pfa of 1e-6 is accurate with only ~8 000 samples. A bisection search then
finds the alpha that gives the requested Pfa. Results are cached, so this runs
once per distinct number of training cells (the first frame takes a
second or two longer while this happens).
"""

from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from radarbench.cfar import CFARResult
from radarbench.registry import register

TRIM = 0.25  # fraction of the strongest training cells to throw away (0 = plain CA-CFAR)
N_MC = 8_000  # simulated noise rings used to calibrate alpha


def _gamma_q(k, x):
    """P(Gamma(k, 1) > x) for whole-number k: exp(-x) * sum_{j<k} x^j / j!."""
    x = np.asarray(x, dtype=float)
    term = np.ones_like(x)
    total = np.ones_like(x)
    for j in range(1, k):
        term = term * x / j
        total = total + term
    return np.exp(-x) * total


@lru_cache(maxsize=512)
def _calibrate(n_valid, n_keep, k, pfa):
    """Return (alpha, bias) for a ring of ``n_valid`` cells keeping the ``n_keep`` weakest.

    ``bias`` = E[T] / (true noise mean), used to report an unbiased noise level.
    """
    rng = np.random.default_rng(1234)
    ring = rng.gamma(k, 1.0, size=(N_MC, n_valid))  # N_MC simulated rings of pure noise
    t = np.partition(ring, n_keep - 1, axis=1)[:, :n_keep].mean(axis=1)  # trimmed mean, in units where the noise mean is k
    lo, hi = 0.0, 1.0
    while np.mean(_gamma_q(k, hi * t)) > pfa:  # bracket the answer
        hi *= 2.0
    for _ in range(60):  # bisection: Pfa(alpha) decreases as alpha grows
        mid = 0.5 * (lo + hi)
        if np.mean(_gamma_q(k, mid * t)) > pfa:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), float(t.mean() / k)


@register("cfar", "trimmed_mean", replace=True,
          description=f"Trimmed-mean CFAR: drops the strongest {TRIM:.0%} of training cells "
                      "(resists masking by nearby targets), alpha calibrated for exact Pfa")
def trimmed_mean_cfar(power, ctx):
    s = ctx.settings
    power = np.asarray(power, dtype=float)
    n_d, n_r = power.shape
    # ctx.guard / ctx.train = cells (doppler, range) on each side. They equal the
    # Studio settings, except for a CW radar (one range bin) where the pipeline
    # already turned them into (g, 0) / (t, 0): slide along Doppler only.
    (gd, gr), (td, tr) = ctx.guard, ctx.train
    od, orr = gd + td, gr + tr

    # Window shape: training cells = outer box minus guard box (and minus the CUT).
    tmask = np.ones((2 * od + 1, 2 * orr + 1), dtype=bool)
    tmask[td: td + 2 * gd + 1, tr: tr + 2 * gr + 1] = False

    # Cells that must not train: Doppler rows emptied by clutter removal (they are
    # artificially quiet). Mark them +inf: "not a training cell".
    work = power.copy()
    if ctx.exclude is not None:
        work[np.asarray(ctx.exclude, dtype=bool)] = np.inf
    # Doppler is circular (velocities alias), range is not: pad range with "missing".
    work = np.pad(work, ((od, od), (0, 0)), mode="wrap")
    work = np.pad(work, ((0, 0), (orr, orr)), mode="constant", constant_values=np.inf)
    windows = sliding_window_view(work, tmask.shape)  # (n_d, n_r, wd, wr)

    k = int(ctx.n_integrated or 1)
    noise = np.empty_like(power)
    thr = np.empty_like(power)
    alpha_map = np.empty_like(power)
    n_full = int(tmask.sum())
    keep_full = max(n_full - int(np.floor(TRIM * n_full)), 1)
    for i in range(n_d):
        cells = windows[i][:, tmask]  # each row: the training ring of one CUT
        n_valid = np.isfinite(cells).sum(axis=1)
        n_keep = np.maximum(n_valid - np.floor(TRIM * n_valid).astype(int), 1)
        t = np.empty(n_r)
        full = n_valid == n_full
        if full.any():
            # Usual case (complete ring): np.partition moves the keep_full weakest cells
            # to the front without fully sorting -- faster than np.sort.
            t[full] = np.partition(cells[full], keep_full - 1, axis=1)[:, :keep_full].mean(axis=1)
        part = ~full
        if part.any():
            # Ring cut short by the map edge or the clutter notch: sort, "missing"
            # (+inf) cells go to the end, then average the n_keep weakest.
            srt = np.sort(cells[part], axis=1)
            csum = np.cumsum(np.where(np.isfinite(srt), srt, 0.0), axis=1)
            t[part] = csum[np.arange(srt.shape[0]), n_keep[part] - 1] / n_keep[part]
        for nv, nk in set(zip(n_valid.tolist(), n_keep.tolist())):
            sel = (n_valid == nv) & (n_keep == nk)
            alpha, bias = _calibrate(max(nv, 1), nk, k, float(s.pfa))
            thr[i, sel] = alpha * t[sel]
            noise[i, sel] = t[sel] / bias  # unbiased mean-noise estimate (for SNR display)
            alpha_map[i, sel] = alpha * bias
    return CFARResult(mask=power > thr, threshold=thr, noise=noise, alpha=alpha_map,
                      n_train=int(tmask.sum()))
