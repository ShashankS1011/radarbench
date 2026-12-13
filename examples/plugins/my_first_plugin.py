"""my_first_plugin.py -- the smallest possible RadarForge Studio plugin.

Copy this file into your plugins folder (``~/.radarforge/plugins`` -- on Windows
that is ``C:\\Users\\<you>\\.radarforge\\plugins``), press **Reload** in radarforge
Studio, and "fixed_threshold" appears in the CFAR dropdown of chain A and B.

What a CFAR stage does (first principles)
-----------------------------------------
After the range and Doppler FFTs the radar has a 2-D map of *power*: one
number per (velocity, range) cell. Most cells hold only receiver noise; a few
hold a target echo on top of the noise. The detector's job is to say, for every
cell, "target" or "no target".

The simplest possible rule: call a cell a target when its power is more than
some fixed factor above the *typical* noise level of the whole map. That is
what this plugin does. It is deliberately naive -- a real CFAR ("Constant False
Alarm Rate") detector estimates the noise *locally* around each cell, so it
copes when the noise floor is uneven (clutter, strong targets, near ranges).
Compare this plugin (chain B) against the stock ``ca`` CFAR (chain A) in the
Studio and you will see why: fewer detections of weak targets and more false
alarms where the noise is higher than average.

The plugin contract
-------------------
* Decorate a function with ``@register(kind, name, description=...)``.
* A ``cfar`` stage receives ``power`` -- a NumPy array shaped
  ``(n_doppler, n_range)`` -- and ``ctx``, a :class:`~radarforge.registry.StageContext`
  with useful extras (``ctx.settings.pfa``, ``ctx.velocity_axis``, ...).
* Return either a boolean mask (same shape, True = detection) or a
  :class:`~radarforge.cfar.CFARResult` (mask + threshold + noise), which lets the
  Studio draw your threshold in the "CFAR cut" view.
"""

import numpy as np

from radarforge.cfar import CFARResult
from radarforge.registry import register


@register("cfar", "fixed_threshold", replace=True,
          description="Beginner template: one global threshold = factor x median power of the whole map")
def fixed_threshold(power, ctx):
    power = np.asarray(power, dtype=float)

    # 1) Estimate "typical noise" once for the whole map. The median is used
    #    instead of the mean because a few very strong targets barely move it.
    #    For exponentially distributed noise power, median = ln(2) x mean.
    noise_mean = np.median(power) / np.log(2)

    # 2) Pick the threshold factor from the requested false-alarm probability.
    #    If one channel's noise power is exponential with mean m, then
    #    P(power > a*m) = exp(-a)  ->  a = -ln(Pfa).
    #    (With several receive channels summed this is only approximate --
    #    another reason a real CFAR is better. Good homework: fix it!)
    factor = -np.log(ctx.settings.pfa)

    threshold = np.full_like(power, factor * noise_mean)
    noise = np.full_like(power, noise_mean)
    mask = power > threshold
    return CFARResult(mask=mask, threshold=threshold, noise=noise, alpha=factor, n_train=power.size)
