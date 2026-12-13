"""Plain-language, first-principles help text used for tooltips and the Help window.

Kept in one GUI-free module so it can be tested and reused (README, docs).
Assume the reader has never processed radar data before.
"""

from __future__ import annotations

STAGE_HELP = {
    "clutter": (
        "Clutter removal - runs first, on the raw echoes.\n\n"
        "Walls, the ground and parked cars reflect strongly but do not move, so their echo is the "
        "same in every chirp/pulse. Subtracting what all repetitions have in common removes them and "
        "leaves moving targets.\n"
        "- none: keep everything (use for stationary targets).\n"
        "- notch: subtract the (window-weighted) average over the dwell; empties the zero-velocity rows.\n"
        "- mti1 / mti2: 'moving target indicator' - subtract each repetition from the next "
        "(once or twice); cheaper but also weakens slow targets."
    ),
    "cfar": (
        "CFAR detector - decides 'target' or 'noise' for every range-velocity cell.\n\n"
        "CFAR = Constant False Alarm Rate. For each cell it estimates the local noise level from "
        "neighbouring 'training' cells, multiplies it by a factor alpha and calls the cell a target "
        "if its power is above that threshold. alpha is chosen so that pure noise crosses the "
        "threshold with probability Pfa.\n"
        "- ca: cell-averaging - noise = mean of training cells (best in plain noise; a nearby strong "
        "target can hide a weak one).\n"
        "- os: ordered-statistic - noise = a sorted percentile of training cells (robust to nearby "
        "targets, slightly less sensitive).\n"
        "Plugins (e.g. trimmed_mean) appear here after Reload."
    ),
    "angle": (
        "Angle estimator - finds the direction of each detection.\n\n"
        "An echo from angle theta reaches neighbouring antennas with a phase step 2*pi*d*sin(theta)/lambda. "
        "Each method tests candidate angles and picks the one whose phase pattern fits the data best.\n"
        "- bartlett: classic beamforming (steer and sum); robust, beamwidth-limited.\n"
        "- mvdr: adaptive (Capon) beamformer; sharper, needs good data.\n"
        "- music: subspace method for one source; very sharp, sensitive to errors.\n"
        "- fft: one FFT across antennas; fastest."
    ),
    "detections": (
        "Detection filter - last stage, works on the list of detections.\n\n"
        "Use it to drop or merge detections after the fact (e.g. remove anything below a minimum SNR). "
        "'none' passes everything through. Plugins can add their own filters."
    ),
    "pfa": (
        "Pfa - probability of false alarm per cell.\n\n"
        "The chance that a cell holding only noise is (wrongly) called a target. A range-Doppler map "
        "has tens of thousands of cells, so Pfa = 1e-6 means roughly one false alarm every few dozen "
        "frames. Larger Pfa (e.g. 1e-4) lowers the threshold: weaker targets are found but more false "
        "alarms appear. Enter as e.g. 1e-6."
    ),
    "guard": (
        "Guard cells (velocity, range) on each side of the cell under test.\n\n"
        "A real target spreads into its neighbours (window sidelobes, range migration). Guard cells are "
        "skipped so this leakage does not count as 'noise' and raise the threshold."
    ),
    "train": (
        "Training cells (velocity, range) on each side, beyond the guard cells.\n\n"
        "These cells are averaged to estimate the local noise. More cells = steadier estimate, but the "
        "window then reaches further and is more likely to include other targets or clutter edges."
    ),
    "range_window": (
        "Range window - a taper applied to each chirp before the range FFT.\n\n"
        "An FFT of an abruptly cut signal leaks energy into far-away bins (sidelobes), which can bury "
        "weak targets next to strong ones. Tapering the ends (Hann, Blackman, ...) lowers the sidelobes "
        "but widens the main peak a little. 'default' uses the radar type's usual choice."
    ),
    "doppler_window": (
        "Doppler window - a taper across chirps before the velocity FFT.\n\n"
        "Same trade-off as the range window, but along velocity: lower sidelobes (a fast car does not "
        "smear over a slow pedestrian) versus slightly coarser velocity resolution."
    ),
    "os_k": (
        "OS-CFAR rank (fraction).\n\n"
        "Only used by the 'os' CFAR: the training cells are sorted and the one at this fraction is used "
        "as the noise estimate (0.75 = 75th percentile). Higher = more robust to nearby targets."
    ),
}

VIEW_HELP = {
    "sar_image": (
        "SAR image: brightness = echo strength (dB below this image's own peak) at each point in front of the rail. "
        "x = position along the rail (cross-range), y = distance in front of it (range). Cyan crosses = true "
        "reflector positions (simulated scenes only). A sharp, round spot with dark surroundings is a good image; "
        "smearing along x means poor cross-range focus, along y poor range resolution; faint copies around a bright "
        "spot are sidelobes."
    ),
    "sar_cut": (
        "Cuts through the chosen reflector: brightness along x (left) and along y (right) for both chains, in dB "
        "below each image's own peak. Where a curve crosses the dotted -3 dB line gives its resolution; the dashed "
        "cyan lines show the theoretical -3 dB width. The bumps beside the main peak are sidelobes: rect windows give "
        "-13 dB, Hann about -31 dB but a wider peak."
    ),
    "sar_metrics": (
        "Image quality over all reflectors: how many were found, peak position errors, measured -3 dB resolution "
        "(range and cross-range, vs theory below the table), peak and integrated sidelobe ratios, and run time. "
        "A SAR image is of a stationary scene, so there is no velocity row. Green = better beyond noise."
    ),
    "rd": (
        "Range-Doppler map: horizontal = range (distance, m), vertical = radial velocity (m/s, + = moving "
        "away). Colour = echo power in dB. Circles = detections of this chain; white crosses = true "
        "target positions (only for simulated scenarios)."
    ),
    "cut": (
        "CFAR cut: power along velocity at one range bin (choose it with the spin box). The dashed lines "
        "are the thresholds of chain A and chain B. Wherever the power crosses a threshold, that chain "
        "declares a detection - so you can see exactly why one chain found a target and the other did not."
    ),
    "topdown": (
        "Top-down view: the radar sits at (0, 0) looking up the y axis. Points are detections placed at "
        "their measured range and angle; white crosses are the true targets, grey crosses real but unscored "
        "objects (e.g. parked cars). For detection-only recordings: '+' = radarforge tracker output per chain, "
        "magenta diamonds = tracks reported by the radar itself, grey dots = the radar's raw detections. "
        "Tracks: trail of past positions, arrow = where the object will be in 1 s, dotted ellipse = 2-sigma "
        "position uncertainty, #n = track number. The view fits the scene, so x and y may have different scales: "
        "read distances from the axes."
    ),
    "metrics": (
        "Metrics over all processed frames.\n"
        "pd = fraction of true targets detected; false_per_frame = detections not matching any true target; "
        "range_rmse / velocity_rmse / angle_rmse = typical error (root-mean-square) of matched detections "
        "against truth - velocity is the Doppler measurement vs the true radial speed; mean_ms = processing "
        "time per frame. Green marks the better chain for each row (only when the difference is bigger than "
        "noise: any change in pd or false alarms, >5 % and >1/20 of a resolution bin for errors, >20 % for time).\n"
        "If the two chains found different targets, their error RMSEs are not like for like: the text below the "
        "table then also compares the errors on the targets BOTH chains found.\n"
        "Recordings have no truth: the truth-based rows read n/a, and only detection counts and time are shown."
    ),
    "perframe": (
        "Per-frame plot: number of detections (solid) and false alarms (dashed) in each frame for both "
        "chains. A good chain keeps detections at the number of true targets and false alarms near zero. "
        "For recordings (no truth) only the detection counts are drawn: false alarms are unknown there."
    ),
}

ABOUT_HTML = """
<h2>RadarForge Studio</h2>
<p>A workbench for testing changes to a radar signal-processing chain.</p>

<h3>What is A/B testing?</h3>
<p>You run the <b>same data</b> through two processing chains: <b>A</b> (the baseline, usually the
stock settings) and <b>B</b> (the candidate, e.g. your new CFAR plugin). Because the input is
identical, any difference in the results comes from the processing change alone.</p>
<p>With a simulated <b>scenario</b> the true target positions and speeds are known, so each chain is
scored objectively:</p>
<ul>
<li><b>pd</b> - probability of detection: of all true targets in all frames, what fraction was found.</li>
<li><b>false_per_frame</b> - detections that do not match any real target, per frame.</li>
<li><b>range_rmse</b>, <b>velocity_rmse</b>, <b>angle_rmse</b> - how far the measured range,
radial velocity (Doppler) and angle are from the truth (root-mean-square).</li>
<li><b>mean_ms</b> - processing time per frame.</li>
</ul>
<p>Better is: higher pd, fewer false alarms, smaller errors - and not much slower. One frame can be
luck; look at the totals over many frames.</p>
<p>A <b>recording</b> has no truth: nobody knows where the real targets were, so pd, false alarms and
errors cannot be measured - only detection counts and time. More detections is not automatically better.</p>
<p>If the chains found different targets, their errors are averaged over different sets; Studio then also
compares the errors on the targets <b>both</b> found (like for like).</p>

<h3>The processing chain (first principles)</h3>
<ol>
<li><b>Clutter removal</b> - subtract the part of the echo that is the same in every chirp (things that
do not move).</li>
<li><b>Range FFT</b> - each chirp's echo becomes a profile of power versus distance.</li>
<li><b>Doppler FFT</b> - the phase change of each range cell from chirp to chirp gives velocity.</li>
<li><b>CFAR</b> - decide which cells are targets by comparing with a local noise estimate.</li>
<li><b>Angle</b> - compare the phase across antennas to find direction.</li>
<li><b>Detection filter</b> - optional clean-up of the detection list.</li>
</ol>

<h3>Writing your own stage</h3>
<p>Write a Python file with a function decorated by
<code>@register("cfar", "my_name", description="...")</code>, put it in your plugins folder
(<code>~/.radarforge/plugins</code>) or use <i>Open plugin...</i>, then press <b>Reload</b> (with <i>Auto-reload</i> ticked, simply
saving the file reloads it). Errors are explained in plain words in the log panel (file, line, what the
error usually means) and summarised in a red box; the app keeps running. See <code>examples/plugins/my_first_plugin.py</code> and
<code>docs/studio.md</code>.</p>
"""
