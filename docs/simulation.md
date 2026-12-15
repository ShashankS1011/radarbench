# How the simulator works

RadarBench can make raw radar data from scratch: the same `(antennas, pulses, samples)`
block of numbers a real radar's ADC would record. This page explains, from the ground up,
what `radarbench.simulate` models, how it handles time inside one frame, and how extra
echoes such as clutter or multipath plug into it.

## 1. One idea: an echo is a delayed copy

A radar sends out a wave and listens. Anything that reflects the wave sends a weak copy
back. That copy arrives later by the **round-trip delay**

    tau(t) = 2 R(t) / c

where `R(t)` is the distance to the object at time `t` and `c` is the speed of light
(about 3 x 10^8 m/s). Everything a radar measures comes from this delay:

- **Range** comes from how big `tau` is.
- **Velocity** comes from how fast `tau` changes. If the object moves, `R(t)` changes, so
  the phase of the echo turns a little from one pulse to the next. That is the Doppler
  effect. A radar measures *radial* velocity: how fast the distance changes.
- **Angle** comes from the small difference in arrival time across the antennas. A wave
  from the side reaches one antenna slightly before its neighbour. For an antenna at
  horizontal position `h` and vertical position `v`, the head start is
  `(h sin(az) cos(el) + v sin(el)) / c`.

Each waveform family (FMCW, pulsed, CW, stepped frequency, TDM-MIMO, PMCW) knows how to turn
a delay into received samples. A pulsed radar sees a delayed pulse. An FMCW radar sees a
"beat" tone whose frequency is proportional to the delay. A CW radar sees a tone whose
frequency is the Doppler shift. The simulator works out `tau` at **every sample instant**
and hands it to the waveform, so the same code serves every radar.

## 2. Signal strength and noise

Noise has power 1 in every recorded sample. A target's echo amplitude is then just the
square root of its per-sample signal-to-noise ratio (SNR). You can give a target `snr_db`
directly, or give its radar cross section `rcs` plus a `RadarHardware`; the radar equation
then works out the SNR. Noise is added **once**, after every echo has been summed.

## 3. Time inside one frame (the timing model)

A frame (a "dwell") lasts a few milliseconds: for example, 128 chirps of 50 µs = 6.4 ms.
Things move during that time. The simulator now follows each target's **true** motion
through the whole dwell:

- A `Target` (polar: range, radial velocity, angles) moves along the line of sight, and can
  have a constant radial `acceleration`.
- A `CartesianTarget` (x to the side, y ahead, z up) moves in a straight line, and can
  have a constant acceleration `ax, ay, az` (`az` here means acceleration in z, not
  azimuth). Its range, radial velocity **and** angles are recomputed at every sample.
  A car crossing in front of the radar really does change its radial speed during one
  frame.

**Why it matters.** Doppler measures how fast the echo phase turns *on average over the
dwell*. For smooth motion, that average equals the radial velocity at the **middle** of the
dwell. That is why `simulate_scene` and `Scenario` report truth at mid-dwell. Older
versions froze each target's radial velocity and angle at the *start* of the dwell. The
simulated Doppler was then off by about (rate of change of velocity) x (half a dwell).

Measured on a 77 GHz FMCW radar (128 chirps, 6.4 ms dwell, 8 receivers), averaged over
16 frames at 10 dB per-sample SNR. Errors are detection minus mid-dwell truth:

| target | range bias before | range bias after | velocity bias before | velocity bias after |
|---|---|---|---|---|
| car crossing 6 m in front, 15 m/s sideways | +3.2 mm | +3.2 mm | -17.9 mm/s | -0.8 mm/s |
| street car (x = -15 m, y = 35 m, 8 m/s across) | +1.4 mm | +1.4 mm | -3.9 mm/s | -0.7 mm/s |
| car closing at 10 m/s, braking at 8 m/s² | -0.8 mm | -0.7 mm | -24.9 mm/s | +0.8 mm/s |
| polar target speeding up at 6 m/s² | -0.5 mm | -0.5 mm | +18.7 mm/s | -0.2 mm/s |

Range was never the problem: a few millimetres out of a 19.5 cm range bin. Velocity
was. The old bias was several percent of a 0.3 m/s velocity bin, which is easy for a good
estimator to see. After the fix, what's left is within the frame-to-frame noise
(about 3.5 mm/s RMS per frame). A steady polar `Target` still produces exactly the same
numbers as before, bit for bit.

## 4. Adding clutter, multipath and other echoes: `effects`

Real scenes contain more than a few point targets: the ground, the sea, rain, and the
mirror image of a target bouncing off water. These plug in through `effects`:

```python
raw = rb.simulate_frame(radar, targets, hardware, t0=0.0, rng=0, effects=[my_clutter, my_multipath])
```

`simulate_scene(..., effects=...)` and `Scenario(..., effects=...)` accept the same list.
An effect is any object with one or both of these methods:

- `scatterers(wf, t0, targets, hardware, rng)` returns a `Scatterers` batch: many point
  reflectors at once, as arrays. The simulator renders them for every waveform family,
  using the same physics as targets.
- `echo(wf, t0, targets, hardware, rng)` returns a ready noiseless echo block of shape
  `wf.raw_shape`, which is added before the noise.

`t0` is when the dwell starts. `targets` lets an effect look at the scene (a multipath
effect needs each target's position). `rng` is the frame's random generator; drawing from
it means the same seed always gives the same data.

### The `Scatterers` batch

| field | meaning |
|---|---|
| `range` | half of the total path length, m (for a normal echo, simply the distance) |
| `velocity` | how fast `range` changes, m/s (positive = moving away) |
| `azimuth_deg`, `elevation_deg` | the direction the echo arrives from |
| `amplitude` | complex: `abs(amplitude)**2` is the per-sample SNR; its angle is the phase |
| `pulse_gain` | optional, one complex factor per recorded pulse: flicker, or internal motion such as wind-blown trees and waves |
| `acceleration` | optional, m/s² |
| `narrowband` | `True` = faster rendering for big clutter grids (see below) |

The state is given at the **middle of the dwell**, the same instant as truth. During the
dwell, range follows `range + velocity (t - t_mid) + acceleration (t - t_mid)^2 / 2`.
"Half the path length" lets a bounced (bistatic) path fit the same picture. A path that
goes out directly and comes back off the water has length `R_direct + R_image`, so its
echo looks like a reflector at `(R_direct + R_image) / 2`.

`sample_times(wf, t0)` gives the time of every recorded sample. Effects use it to build
`pulse_gain` sequences, for example a Gaussian Doppler spectrum for sea clutter.

### Speed

Clutter can mean thousands of reflectors per frame, so rendering is vectorised:

- **FMCW and TDM-MIMO FMCW** use a matrix-product renderer. The dechirped echo phase
  `fc tau + s tau t - s tau^2 / 2` (with `s` the chirp slope and `t` the time within the
  chirp) splits into a per-chirp part (the Doppler ramp), a per-sample part (the beat tone
  that encodes range), and a tiny cross term (range migration). The cross term is expanded
  in a short Taylor series. Each antenna's data then becomes a few
  `(chirps x K) @ (K x samples)` matrix products. This is exact (it matches the per-sample
  renderer to better than 1e-4) and needs no `narrowband` flag. 3000 stationary
  reflectors on an 8-antenna, 128 x 256 radar take about 0.5 s on two CPU cores. Moving
  reflectors need a few more Taylor terms (about 1 s at up to 1 m/s).
- **Other families** stack all reflectors into one tall delay array and call the
  waveform's own echo model once per block. With `narrowband=True`, each reflector is
  computed once and every antenna gets the plane-wave phase `exp(-/+ j 2 pi delta / lambda)`.
  That is `n_rx` times faster and within 0.5 % of the exact result: it ignores only the
  tiny change of the echo's envelope across the array. Leave it off for anything whose
  angle you will measure precisely, such as a multipath image.

## 5. Limits worth knowing

- Targets and reflectors are points: no shape, no shadowing, no polarisation change
  (multipath reflection coefficients are applied by the multipath effect itself).
- On TDM-MIMO and PMCW radars, each reflector's transmit direction is taken to equal its
  arrival direction.
- Stepped-frequency echoes from earlier pulses are not modelled (see the waveform's notes).

## References

- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014:
  ch. 2 (signal model) and ch. 8 (Doppler processing).
- M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001: ch. 2 (radar
  equation), ch. 3 (Doppler).
