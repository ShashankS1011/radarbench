# Synthetic aperture radar (SAR): a beginner's guide

This guide builds SAR up from one idea: **an echo's phase tells you its
distance to a fraction of a wavelength.** Everything else (resolution,
sampling, range migration, autofocus, moving targets) follows from that. Each
claim here is checked by a test in `tests/test_sar.py`; the test names are in
the [checks table](#what-is-checked-and-how-well) at the end.
For runnable code, see [Tutorial 9](tutorials/09_sar.md).

## 1. The problem: small antennas see blurry

A radar measures *range* (how far) very well: with a sweep of bandwidth B, two
objects separated by more than `c / 2B` in range show up as separate peaks
(1.6 m for the coffee-can radar's 93 MHz, 15 cm for a 1 GHz automotive radar).

*Cross-range* (sideways) is the problem. An antenna of width D has a beam about
`lambda / D` radians wide. Everything inside the beam at the same range lands in
the same range bin. The coffee-can antenna is about 10 cm wide at a 12 cm
wavelength, so its beam is roughly 70 degrees wide: at 30 m it cannot tell apart
two objects 30 m apart sideways. A sharp image would need an antenna many metres
long.

## 2. The idea: move a small antenna and add the echoes with the right phases

Put the radar on a rail (or a car, or an aircraft) and record one pulse at each
of many positions along a line of length L. For a point scatterer at P, the
distance from rail position n is `R_n = |P - A_n|`, and the echo arrives with phase

    phi_n = -4 pi R_n / lambda        (4 pi: the path is out and back)

If we knew P we could predict every `phi_n`, undo it, and add the echoes: they
would add *in phase*, N echoes giving N times the amplitude. A point somewhere
else has different `R_n`, so after undoing P's phases its echoes point in
scattered directions and mostly cancel. So "try every pixel P; undo P's phases;
add" produces an image whose bright spots are exactly where scatterers are.
That is **backprojection**, the most direct form of SAR.

**How sharp?** Two points at the same range R, a distance dx apart sideways: as
the antenna moves along the rail, the difference of their two-way paths
changes by about `2 L dx / R` from one end to the other. Once that difference
spans a whole wavelength, their phase patterns are distinguishable. So

    cross-range resolution  ~  lambda R / (2 L)

just like a real antenna of length 2L. The factor 2 is the out-and-back path.
More generally, what matters is the *range of look angles* Delta-theta the
target is seen from: `lambda / (4 sin(Delta-theta / 2))`, which is the same thing
for a straight rail and also covers circular or curved paths.

Those are "Rayleigh" (peak-to-first-null) values. The -3 dB width of the peak is
0.886 times that for an untapered aperture. Tapering (windowing) the aperture or
the sweep lowers the sidelobes and widens the peak by a factor the window sets:
`sar.window_irf(window)` computes it for any window (Hann: 1.44 x, sidelobes at
-31.5 dB instead of -13.3 dB).

## 3. Sampling: why positions should be lambda/4 apart

Between two neighbouring positions d apart, the two-way phase of a scatterer at
angle theta (from broadside) changes by `4 pi d sin(theta) / lambda`. If that step
exceeds pi, it is indistinguishable from a smaller step in the other direction,
and the scatterer also appears at a wrong angle: a **grating lobe** (a ghost).
The pattern repeats every

    Delta sin(theta) = lambda / (2 d)

so to keep every ghost outside the visible region (|sin theta| <= 1) for any
target and any pixel, `lambda / (2d) >= 2`, i.e. **d <= lambda / 4**.

The coffee-can course uses 2-inch steps at 2.4 GHz, `d = lambda / 2.4`. The
repeat is then `Delta sin = 1.2`: fine for a scene within about plus or minus 37
degrees of broadside (where `|sin theta| < 0.6`), which the coffee cans' beam
mostly covers. Steps of 4 inches would put full-strength ghosts at
`sin theta = +/-0.6` for a broadside target; `sar.grating_lobe_offsets` predicts
them and a test checks they appear exactly there.

## 4. Range migration: why simple "FFT across positions" is not enough

As the antenna passes a scatterer, its distance traces a hyperbola,
`R_n = sqrt(R0^2 + (x_n - x0)^2)`. If that change is larger than a range
resolution cell, the scatterer's echo moves between range bins during the
aperture ("range cell migration"), so you cannot just take one range bin and
Fourier-transform it across positions. Backprojection handles this
automatically (it reads each pulse at its own exact range). The frequency-domain
algorithms have to handle it explicitly:

* **Omega-k (range-migration algorithm)** treats the recorded data as samples of
  the scene's 2-D Fourier transform on a *curved* grid. A Fourier transform along
  the track turns each hyperbola into `exp(-j (kx x0 + ky R0))` with
  `ky = sqrt(4k^2 - kx^2)`. **Stolt interpolation** resamples each row onto
  uniform ky, which straightens every scatterer's migration at once; a 2-D inverse
  transform gives the image. It is exact for a straight, evenly spaced track.
* **Polar format** (spotlight): after removing the scene centre's own phase from
  every pulse, each pulse fills one radial line of the scene's 2-D Fourier
  transform, at the angle it looked from. Resampling that polar grid onto a
  rectangle and one 2-D FFT give the image. It assumes plane waves, so points away
  from the scene centre move by roughly `q^2 / (2R)` (wavefront curvature) and
  eventually defocus.

## 5. Choosing an algorithm

| Situation | Use | Why |
|---|---|---|
| Any track: curved, circular, noisy, 3-D; near field | `sar.backproject` | exact; cost = pulses x pixels (chunked so memory stays bounded) |
| Straight, evenly spaced rail or flight (coffee can) | `sar.omega_k` | FFT speed, exact for that geometry, corrects migration for all ranges at once |
| Spotlight on a small scene | `sar.polar_format` | the textbook spotlight method; its cross-range axis is the aperture's Fourier pair, which is what autofocus needs |
| Not sure | backprojection | it is the reference the others are checked against |

All three use each waveform's own range compression: FMCW (dechirp + FFT, with
the residual video phase removed exactly), pulsed (matched filter) and the
coffee-can radar's sound-card recordings.

**FMCW details.** After range compression, the echo at its exact delay tau has
phase `-2 pi (fc tau - S tau^2 / 2)` where fc is the frequency at the *first* ADC
sample and S the chirp slope; the second term is the *residual video phase*.
Backprojection undoes both per pixel. For a long chirp on a fast platform the
range also changes *during* the chirp, which shifts the beat frequency and
displaces the echo by `fc * Rdot / S` metres (Rdot = range rate);
`motion="within_chirp"` (in both `simulate_sar` and `backproject`) models and
removes it. If the platform moves at most lambda/4 per chirp (the sampling rule
above), this shift is at most half a range cell, small but enough to blur.

## 6. Why autofocus is needed

SAR predicts every echo's phase from where the antenna was. A line-of-sight
error of lambda/8 already shifts the two-way phase by 90 degrees: 3.7 mm at
10 GHz, 0.5 mm at 77 GHz. GPS cannot do that, and a hand-pushed cart certainly
cannot. A smooth error (a slow bow) smears every point into a blob; a random
error (vibration) raises a haze around every point.

**Phase gradient autofocus (PGA)** measures the error from the image itself. In a
small spotlight scene every point is blurred by the *same* pattern (the error
belongs to the pulse, not the target). Take the brightest point in each range
line, shift it to the centre, window it, and Fourier-transform: what is left is
the common phase error, plus each point's own unknown phase. The phase
*difference* between neighbouring aperture samples, averaged over many lines,
cancels the unknown phases and leaves the error's gradient. Integrate, remove
it, repeat. No model of the error (quadratic, random, ...) is needed.

Two practical rules the tests confirmed:

* PGA works directly on polar-format images. For a backprojected image, use
  `sar.pga_backprojection`, which first removes each pixel's own look-direction
  carrier and rescales rows by range so that all points share one blur pattern.
* The image must be several times wider than the blur. A row W metres wide only
  pins its spectrum down every `2 pi / W`, too coarse to describe an error that
  smears points over a large fraction of W. Form the image for autofocus on a
  generous grid and crop afterwards.

## 7. Moving targets and velocity

A target moving *radially* at v_r (positive = receding) adds `v_r t` to its
range history. Over the aperture that is the same linear range change a
stationary target a distance `R v_r / V` further back along the track would
have (V = platform velocity along +x). So the image shows it displaced in cross-range by

    delta_x = - R v_r / V

(the famous "train off the track"). Turned round, a measured shift gives the
target's radial velocity: `v_r = -delta_x V / R`
(`sar.radial_velocity_from_shift`).

Why the minus sign, and why V has a sign: the image puts every scatterer where
its range stops changing (zero Doppler). For a still scatterer that is the point
of the track closest to it. A receding target's range keeps growing by v_r every
second, so its range only stops changing while the platform is still moving
*towards* it fast enough to cancel that: `R v_r / V` *before* the closest point,
i.e. behind it in the direction of travel. A platform driving towards -x
(V < 0) therefore shifts the same target the other way. Use the *signed*
velocity `Track.velocity_x` (positive for +x travel), not the unsigned
`Track.speed`, and check it against the platform's true velocity as well. For the walker in tutorial 9 the predicted and measured shifts agree to
the millimetre and the recovered velocity is 0.500 m/s against 0.5 truth.

## 8. Checking an image against theory

`sar.point_target_metrics` (and the lower-level `sar.impulse_response`,
`sar.radial_cuts`, `sar.measure_irf`) measure, for each known point:

* **-3 dB widths** in range and cross-range, against `0.886 c / 2B` and
  `0.886 lambda R / 2L` (times the window factor);
* **PSLR**, the highest sidelobe relative to the peak (-13.26 dB for a sinc);
* **ISLR**, sidelobe energy over main-lobe energy (about -9.7 dB for a sinc);
* **position error** against truth.

A target only counts as found at its own local maximum, so two points merged
into one blob count once. Note that two reflectors at the same range return
*in phase*, and in-phase points need about 1.5 x `lambda R / 2L` to show a dip
between them (the scene `coffee_can_close_pair` shows this).

## Real data: MIT's warehouse

MIT's course published a coffee-can SAR recording made outside a warehouse
(MIT OpenCourseWare, *Build a Small Radar System Capable of Sensing Range,
Doppler, and Synthetic Aperture Radar Imaging*, Gregory L. Charvat, 2011,
licensed CC BY-NC-SA). RadarBench does not include the data or any of MIT's
code; MIT's scripts were read only for the radar's parameters. To try it,
download the SAR files from MIT OCW and run
`sar.load_coffeecan_sar("towardswarehouse.wav", preset="mit_example", rail_direction="-x")`
(tutorial 9, section 5). The test
`test_mit_warehouse_recording_matches_mits_published_image` runs when the
environment variable `RADARBENCH_MIT_COFFEECAN_DIR` points at the files.

What RadarBench's own processing gives (backprojection and omega-k, Hann window
across the sweep, mean over positions removed as MIT does):

* **Parsing.** 55 rail positions, the same number MIT's script finds; sweep
  2260-2590 MHz (B = 330 MHz), so `c / 2B` = 0.45 m and, with the Hann window,
  a predicted range width of 0.66 m. The rail is 55 x 2 in = 2.79 m.
* **Same scatterers as MIT's published image.** Of the ten brightest blobs in
  MIT's `final_image.jpg` (read off the figure, in feet), seven lie within 4 ft of
  one of the 15 brightest peaks in our image, and the strongest ones (MIT's
  (47, 90), (47, 159), (-42, 143), (-21, 216) and (-37, 186) ft) within 2 ft. Of the
  three that do not match, two are a pair near the centre at about 240 ft where our
  image has a bright cluster too, but not among its 15 brightest peaks, and one
  lies 10 ft from a matched cluster.
* **Left and right.** With `rail_direction="-x"` our image lines up with MIT's
  figure as plotted (7 of MIT's 8 brightest blobs within 2 ft of one of our 15
  brightest peaks, both algorithms); with the default `"+x"` it is the exact
  mirror image (0 of 8 match until x is flipped). Why, and which one is "right",
  is explained in the next section.
* **Omega-k agrees with backprojection**: the same 15 brightest peaks, at the
  same places. Omega-k leaves the corners near the radar dark, the "cone" also
  visible in MIT's image: with 2-inch steps the unaliased look angles stop at
  `sin(theta) = lambda / (4d) = 0.61` (38 degrees), and omega-k's wavenumber grid
  cannot represent steeper angles. Backprojection paints aliased energy there
  instead, a direct view of the sampling rule of section 3.
* **Resolution on real scatterers.** Among the 25 brightest peaks the sharpest
  measure 1.0-1.2 x the predicted range width and 0.83-0.87 x the predicted
  cross-range width (`lambda R / 2L` at each peak's range); the median peak is
  1.7 x wider in range and 1.0-1.2 x in cross-range. Real objects (building
  corners, vehicles, posts) are not single points, so most are wider than the
  point-target theory; widths slightly *below* the cross-range theory come from
  several scatterers interfering inside one blob.

## Which way is left? The rail direction

**The axes.** RadarBench images use x to the *right* as seen from behind the
radar looking down-range, y *down-range* (away from the radar) and z up. A
target at +x is to the right of the rail's centre.

**What decides left and right.** A scatterer at cross-range x0 is closest to the
radar when the radar is at x0. Image formation (backprojection or omega-k) puts
it wherever the antenna *positions you supply* say the radar was when it was
closest. So the image is only as right as those positions. That has been checked
from first principles: a real beat signal written out by hand from the physics
(`cos(2 pi (f0 tau + S tau t - S tau^2 / 2))`, not the library's simulator), a
target 3 m to the right and one 2 m to the left, and the cart moving either way.
Given the true positions, both algorithms put both targets on their own side,
within 1 cm of truth (a cross-range cell is 63 cm there) and within 1 cm of each
other (`tests/test_sar_direction.py`).

**What a recording cannot tell you.** A coffee-can WAV stores the stops in the
order they were recorded, not where they were. The loader has to assume which
way the cart went: `rail_direction="+x"` (the default: first stop at the left
end, cart pushed left to right) or `"-x"` (first stop at the right end). If the
assumption is wrong, every scatterer appears at -x0 instead of x0: a perfect
left-right mirror image that is still sharp, so nothing *looks* wrong. Only the
person who pushed the cart knows; pick the direction you actually used.

**Why MIT's figure is the mirror of the default.** MIT's script numbers the
stops with increasing cross-range `Xa` in recording order, exactly as our
default does, and its processing puts a target at +`Xa`. The mirror comes in the
last plotting step: the image is turned with `rot90` and then flipped with
`fliplr` before it is drawn, and that flip reverses the cross-range columns.
Simulated targets at +9 m and -4 m along `Xa`, put through the same steps,
appear at -29 ft and +13 ft on MIT's "Crossrange (ft)" axis. So MIT's axis points
*against* the direction of travel. Neither processing is wrong; they differ in
which way the plot is drawn, which is the same as saying MIT's figure is
correct if the cart was pushed right to left. Choosing `rail_direction="-x"`
reproduces the figure as MIT published it.

**Direction also matters for moving targets.** For still scatterers only the
positions matter. A moving target's shift `-R v_r / V` flips sign with the
direction of travel (section 7), which `tests/test_sar_direction.py` checks for
both directions (shift within 0.1 mm of the prediction, radial velocity within
0.001 m/s of truth, backprojection and omega-k within 0.1 mm of each other).

## What is checked, and how well

Every row is a test in `tests/test_sar.py` or `tests/test_sar_direction.py` (fixed seeds).

| Claim | Prediction | Measured (tolerance) |
|---|---|---|
| range resolution | 0.886 c/2B | within 3 % (77 GHz FMCW, pulsed LFM, coffee can within 8 %) |
| cross-range resolution, straight track | 0.886 lambda R / 2L | within 3 % |
| cross-range resolution, circular arc | 0.886 lambda / (4 sin(dtheta/2)) | within 3 % |
| sidelobes, no taper | PSLR -13.26 dB, ISLR about -10 dB | within 0.6 dB; ISLR -10.8 to -9.0 dB |
| sidelobes, Hann | PSLR -31.5 dB, width x1.44 | within 1.5-2 dB; widths within 4 % |
| positions | truth | within 5 % of a cell (backprojection) |
| backprojection vs omega-k | identical images | peaks within 0.1 cell, levels and PSLR within 1 dB |
| squinted stripmap beam (20 degrees) | omega-k = backprojection | within 1 cm, widths within 5 % |
| polar format | = backprojection plus distortion q^2/2R | within that bound |
| FMCW within-chirp motion | shift fc Rdot / S | within 15 %; removed to < 1 mm |
| far-field model vs exact | displacement about x^2 / 2R | within 35 % |
| 4-inch rail at 2.45 GHz | ghosts at sin theta = +/-0.60 | within 0.01 |
| moving target | delta_x = -R v_r / V | within 2 %; v_r recovered within 2 %; platform speed within 0.1 % |
| moving target, either travel direction | delta_x = -R v_r / V, V signed | within 1 % (BP and omega-k); v_r within 0.005 m/s; V exact |
| left/right, hand-written beat signal | target at +x stays at +x | within 5 % of a cell, BP and omega-k, cart moving +x or -x |
| wrong rail direction | exact mirror x -> -x | within 5 % of a cell |
| PGA, injected error (18 rad quadratic + cubic + 0.3 rad random) | residual 0 | < 0.1 rad RMS |
| PGA after track errors | true-track image | width within 5 %, PSLR within 1.5 dB (polar format); width within 10 % (backprojection) |
| extended patch | speckle: std/mean of intensity = 1 | within 0.25 |
| coffee-can WAV, 2-inch rail | truth, theory widths | both algorithms, errors < 10-25 cm, widths within 8 % |
| v0.3 API | unchanged | same signatures and results |

## References

* M. Soumekh, *Synthetic Aperture Radar Signal Processing with MATLAB Algorithms*, Wiley, 1999: backprojection, omega-k, sampling.
* W. G. Carrara, R. S. Goodman, R. M. Majewski, *Spotlight Synthetic Aperture Radar: Signal Processing Algorithms*, Artech House, 1995: polar format, range-migration algorithm (ch. 10), deskew of the residual video phase.
* I. G. Cumming, F. H. Wong, *Digital Processing of Synthetic Aperture Radar Data*, Artech House, 2005: omega-k and Stolt interpolation, interpolation kernels, squint.
* C. V. Jakowatz Jr. et al., *Spotlight-Mode Synthetic Aperture Radar: A Signal Processing Approach*, Kluwer, 1996: polar format and its validity limit, phase gradient autofocus.
* D. E. Wahl, P. H. Eichel, D. C. Ghiglia, C. V. Jakowatz Jr., "Phase gradient autofocus: a robust tool for high resolution SAR phase correction", *IEEE Trans. AES* 30(3), 1994.
* M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014: SAR basics, resolution, moving-target effects.
* R. K. Raney, "Synthetic aperture imaging radar and moving targets", *IEEE Trans. AES* 7(3), 1971: the cross-range displacement of moving targets.
* F. J. Harris, "On the use of windows for harmonic analysis with the discrete Fourier transform", *Proc. IEEE* 66(1), 1978: window widths and sidelobes.
* J. W. Goodman, "Some fundamental properties of speckle", *JOSA* 66(11), 1976.
* G. L. Charvat, *Build a Small Radar System Capable of Sensing Range, Doppler, and Synthetic Aperture Radar Imaging*, MIT OpenCourseWare, 2011 (CC BY-NC-SA): the coffee-can radar and its example recordings.
