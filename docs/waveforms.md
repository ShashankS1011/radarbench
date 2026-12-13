# Waveforms and pulse compression, from first principles

This guide explains *why* radars shape what they transmit, and how to choose a
waveform. It starts from one fact, **range resolution needs bandwidth, and
detection needs energy**, and builds up to phase codes, nonlinear FM,
stepped-frequency trains, PMCW and mismatched filters. Every number quoted here
is checked by a test in `tests/test_waveforms_v2.py` (the
[checks table](#what-is-checked) at the end lists them), and every code block
runs as written (a test runs them too). The examples check range **and
velocity** against the simulated truth.

New in this release:

| What | Where |
|---|---|
| P1, P2, P3, Zadoff-Chu, minimum-peak-sidelobe binary codes (lengths 2-68), m-sequences | `radarbench.waveforms.codes` |
| PSL / ISL / periodic sidelobe metrics | `codes.psl_db`, `codes.isl_db`, `codes.periodic_psl_db` |
| Least-squares mismatched filter, with its SNR loss | `codes.ls_mismatched_filter`, `MismatchedFilter` |
| Nonlinear-FM pulse (window-shaped spectrum) | `NLFMPulse` |
| Stepped-frequency pulse train | `SteppedFrequency` |
| PMCW radar with Hadamard code-division MIMO | `PMCW` |

## 1. Why compress pulses?

A pulsed radar times its echo: `R = c tau / 2`. Two targets are resolved when
their echoes do not overlap, so a pulse of length `T` resolves `c T / 2`: a 1 us
pulse resolves 150 m. For 1.5 m you need a 10 ns pulse.

But detection depends on **energy** (power x time), not power. A receiver adds
noise at every instant; what matters is how much signal energy you collect
compared with the noise. A 10 ns pulse carries 100 times less energy than a
1 us pulse at the same peak power, and transmitters are limited by *peak*
power. Short pulse = good resolution, poor detection. Long pulse = the reverse.

**Pulse compression breaks the tie.** Transmit a *long* pulse whose content
changes inside it (its frequency sweeps, or its phase jumps between chips), so
that it occupies a wide bandwidth `B`. At the receiver, correlate the echo with a
copy of what was sent: the **matched filter**. When the copy lines up with the
echo every part adds in phase; one sample off, the parts add with scrambled
phases and cancel. The output is a peak about `1/B` wide:

    range resolution = c / (2 B)        compression gain = (pulse samples) ~ T B

The gain is just coherent addition: N samples of amplitude A add to N A (power
N^2 A^2), while N independent noise samples add to power N sigma^2, so the SNR
rises by N. No other linear filter does better (Cauchy-Schwarz): that is what
"matched" means.

```python
import numpy as np
import radarbench as rf
from radarbench.waveforms import codes

# A 3 GHz radar with a Barker-13 pulse: 13 chips of 0.1 us = 1.3 us long,
# but it resolves one chip: c * 0.1 us / 2 = 15 m.
wf = rf.Pulsed(fc=3e9, pulse=rf.PhaseCodedPulse(tuple(codes.barker(13)), 0.1e-6),
               pri=20e-6, n_pulses=64, sample_rate=10e6)
print(f"pulse {wf.pulse.width*1e6:.1f} us, resolution {wf.range_resolution:.1f} m, "
      f"compression gain {10*np.log10(wf.compression_gain()):.1f} dB")

tgt = rf.Target(range=1200.0, velocity=150.0, snr_db=-5)
res = rf.RadarPipeline(wf, rf.PipelineSettings(static_clutter_removal=False)).process(
    rf.simulate_frame(wf, [tgt], rng=1))
truth = tgt.at(wf.dwell_time / 2)
d = max(res.detections, key=lambda d: d.snr_db)
print(f"range {d.range:.1f} m (truth {truth.range:.1f}), velocity {d.velocity:.1f} m/s (truth {truth.velocity:.1f})")
assert abs(d.range - truth.range) < 0.3 * wf.range_resolution
assert abs(d.velocity - truth.velocity) < 0.25 * wf.velocity_resolution
```

```text
pulse 1.3 us, resolution 15.0 m, compression gain 11.1 dB
range 1199.3 m (truth 1200.1), velocity 148.0 m/s (truth 150.0)
```

## 2. Sidelobes, and why they hide weak targets

Away from the peak the cancellation is never perfect. What is left is the
**range sidelobe** pattern: for a phase code with chips `c[n]` it is the
*autocorrelation*

    r[k] = sum_n c[n + k] conj(c[n])

and its largest off-peak value relative to the peak is the **peak sidelobe
level (PSL)**. Barker-13's sidelobes are all 0 or 1 against a peak of 13:
`20 log10(1/13) = -22.3 dB`. A plain linear-FM chirp's are a sinc: -13.3 dB.

Why care? Sidelobes appear **at other ranges**. A big ship at 1200 m paints
fake echoes 22 dB weaker at 1215 m, 1230 m, ... A small boat 30 dB weaker at
1230 m is buried under them, and a CFAR detector may report the sidelobes
themselves as targets. So PSL is the brightness ratio between neighbours the
radar can handle. The **integrated sidelobe level** (ISL, total sidelobe energy)
matters when many scatterers (sea, rain, ground) add their sidelobes into one
floor.

There are three ways to lower sidelobes, each with a price:

1. **Taper the reference (a window).** Costs SNR (1-2 dB) and widens the peak.
2. **Shape the transmitted spectrum (nonlinear FM, section 4).** No SNR loss;
   costs some Doppler tolerance.
3. **A mismatched filter (section 6).** A longer receive filter designed to
   cancel the sidelobes; costs a fraction of a dB.

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from radarbench.waveforms import MismatchedFilter

wf1 = rf.Pulsed(3e9, rf.PhaseCodedPulse(tuple(codes.barker(13)), 0.1e-6), 40e-6, 1, 10e6,
                blank_during_tx=False)
dr = rf.C / (2 * wf1.sample_rate)
raw = rf.simulate_frame(wf1, [rf.Target(100 * dr, snr_db=0)], noise=False)[0]
mmf = MismatchedFilter.least_squares(wf1.reference(), n_taps=39)
fig, ax = plt.subplots(figsize=(7, 3.2))
for label, filt, colour in [("matched filter", "rect", "#257de0"), ("LS mismatched, 39 taps", mmf, "#f47230")]:
    y = np.abs(wf1.range_compress(raw, filt))[0]
    ydb = 20 * np.log10(np.maximum(y / y.max(), 1e-4))
    ax.plot(wf1.range_axis() - 100 * dr, ydb, lw=2, color=colour, label=label)
ax.set(xlim=(-600, 600), ylim=(-70, 3), xlabel="range offset from target (m)", ylabel="dB")
ax.grid(alpha=0.25); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("waveforms_barker_mmf.png", dpi=110)
print(f"mismatched-filter SNR loss: {mmf.loss_db(wf1.reference()):.2f} dB")
```

```text
mismatched-filter SNR loss: 0.20 dB
```

![Barker-13 range profile: matched filter sidelobes at -22 dB, mismatched filter at -38 dB](img/waveforms/waveforms_barker_mmf.png)

## 3. Doppler tolerance and the ambiguity function

A moving target's echo is shifted in frequency by `f_D = -2 v / lambda` (our
convention: receding = negative `f_D`, positive velocity). The matched filter
was built for `f_D = 0`. How badly does a Doppler shift hurt?

The **ambiguity function** `|chi(tau, f_D)|` answers this for every delay and
Doppler at once: it is the matched filter's output for an echo offset by `tau`
in delay and `f_D` in frequency. Three facts hold for *every* waveform (tested):

* the peak is at (0, 0) and equals the pulse energy;
* `|chi(-tau, -f_D)| = |chi(tau, f_D)|`;
* the **volume** under `|chi|^2` is fixed (= energy^2). You cannot remove
  ambiguity, only move it around. That is why there is no perfect waveform.

What differs is *where* the volume goes:

* **LFM** (and the chirp-like P3, P4, Zadoff-Chu, Frank, P1): a diagonal
  ridge. A Doppler shift moves the peak along the ridge instead of destroying
  it: the waveform is **Doppler tolerant**, at the price of **range-Doppler
  coupling**: the peak appears at the wrong range. For an up-chirp of slope
  `k = B/T`, a receding target reads **farther** by `v fc / k`; a down-chirp reads
  nearer (both checked against the simulator). At `f_D = 1/T` these codes keep
  more than 95 % of their peak.
* **Binary codes** (Barker, minimum-peak-sidelobe, m-sequences): a thumbtack. The
  peak is sharp in both directions, so there is no coupling, but at `f_D = 1/T`
  the peak has collapsed below 50 %: they need the Doppler to be small compared
  with `1/T` (or a bank of Doppler-shifted filters).

```python
from radarbench import ambiguity as amb

fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, (name, c) in zip(axes, [("Barker-13", codes.barker(13)), ("P4, N=36", codes.p4(36)),
                                ("Zadoff-Chu, N=37", codes.zadoff_chu(37))]):
    n = len(c)
    d, f, a = amb.ambiguity_function(c, 1.0, max_delay=n - 1, n_delay=2 * n - 1,
                                     dopplers=np.linspace(-3 / n, 3 / n, 121))
    ax.contourf(d / n, f * n, 20 * np.log10(np.maximum(a, 1e-3)), levels=np.arange(-30, 1, 3), cmap="Blues")
    ax.set(title=name, xlabel="delay / pulse length")
axes[0].set_ylabel("Doppler x pulse length")
fig.tight_layout(); fig.savefig("waveforms_ambiguity.png", dpi=110)

# Doppler tolerance in one number: the peak left at f_D = 1/T
for name, c in [("Barker-13", codes.barker(13)), ("P4 36", codes.p4(36))]:
    n = len(c)
    _, _, a = amb.ambiguity_function(c, 1.0, max_delay=n - 1, n_delay=2 * n - 1, dopplers=np.array([0.0, 1 / n]))
    print(f"{name}: peak at f_D = 1/T is {a[1].max():.2f} of the zero-Doppler peak")
```

```text
Barker-13: peak at f_D = 1/T is 0.45 of the zero-Doppler peak
P4 36: peak at f_D = 1/T is 0.97 of the zero-Doppler peak
```

![Ambiguity functions: Barker thumbtack, P4 and Zadoff-Chu ridges](img/waveforms/waveforms_ambiguity.png)

(`ambiguity_function` normalises to 1 at the origin; its Doppler axis is the
frequency the function multiplies by, so the plotted ridge slope is `-1/k`
in that convention.)

## 4. The waveform catalogue

### Phase codes

| Code | Length | PSL | Notes |
|---|---|---|---|
| Barker (`barker`) | 2-13 | 1/N (-22.3 dB at 13) | Best possible binary; no longer ones exist |
| Minimum peak sidelobe (`mps_binary`) | 2-68 | 1/N ... 4/N, proven optimal | e.g. 48 chips at 3/48 = -24.1 dB |
| Frank (`frank`), P1 (`p1`), P2 (`p2`) | M^2 | -> 1/(pi sqrt N): -21.07 / -27.78 / -33.97 dB at 16 / 64 / 256 | Polyphase staircase chirp; P1/P2 tolerate receiver band-limiting better |
| P3 (`p3`), P4 (`p4`) | any | -> 0.48/sqrt N: -18.75 / -24.36 / -26.32 dB at 16 / 64 / 100 | Sampled LFM; most Doppler tolerant |
| Zadoff-Chu (`zadoff_chu`) | any | P3-like | Constant amplitude, zero *periodic* sidelobes, flat spectrum |
| m-sequence (`mls`) | 2^n - 1 | ~1/sqrt N aperiodic | Periodic sidelobes exactly -1/N: the PMCW workhorse |

Where the P3/P4 number comes from: for `c[n] = exp(j pi n^2 / N)` the
autocorrelation is a geometric series, `|r[k]| = |sin(pi k (N-k)/N) / sin(pi k/N)|`.
Its largest value (near `k = sqrt(1.17 N / pi)`) gives `0.8512 / sqrt(pi N)`,
about 3.5 dB worse than Frank. The test checks every lag of that formula.

*Periodic* sidelobes matter when the code repeats without gaps (PMCW below):
the echo is then a *circular* shift of the code. Frank, P1, P4 and Zadoff-Chu
(and P3 for even N) have **zero** periodic sidelobes.

Polyphase Barker codes (published by Nunn & Coxson and others) are not included:
we had no verified machine-readable table of their phases, and every code here
is recomputed by the tests against its published property.

### Nonlinear FM (`NLFMPulse`)

The autocorrelation is the inverse Fourier transform of the **power spectrum**.
A window lowers sidelobes because it tapers the spectrum; but tapering the
*receive* filter wastes SNR. NLFM tapers the *transmitted* spectrum instead: it
sweeps slowly through the middle of the band (spending more time, hence more
energy, there) and quickly through the edges. The design rule is stationary
phase: the energy at frequency f is proportional to the time spent near f, so
`t(f) = T x (cumulative window up to f) / (total window)`. RadarBench then
measures the actual spectrum and corrects the design a few times (the edges
of a finite pulse add ripple the simple rule ignores); that gains about 4 dB
of PSL at TB = 100.

Result at TB = 100 with a Taylor -40 dB target: **PSL below -34 dB with the plain
matched filter** (0 dB window loss), against -13.3 dB for LFM, or about -35 dB
for LFM with a Taylor window that costs over 1 dB of SNR. The costs: the main
lobe is as wide as the window's, the sidelobes approach the window's only for
TB of about 100 or more, and the peak falls faster with Doppler than LFM's
(0.67 vs 0.95 at `f_D = 5/T`, TB = 100).

```python
from radarbench.waveforms import NLFMPulse

T, B, fs = 10e-6, 10e6, 40e6
fig, ax = plt.subplots(figsize=(7, 3.2))
for label, pulse, window, colour in [("LFM", rf.LFMPulse(T, B), "rect", "#257de0"),
                                     ("LFM + Taylor window", rf.LFMPulse(T, B), ("taylor", 6, 40), "#00b894"),
                                     ("NLFM (matched)", NLFMPulse(T, B), "rect", "#f47230")]:
    w = rf.Pulsed(3e9, pulse, 50e-6, 1, fs, blank_during_tx=False)
    raw = rf.simulate_frame(w, [rf.Target(1500.0, snr_db=0)], noise=False)[0]
    y = np.abs(w.range_compress(raw, window))[0]
    loss = 10 * np.log10(len(w.reference()) / w.compression_gain(window))
    ax.plot(w.range_axis() - 1500.0, 20 * np.log10(np.maximum(y / y.max(), 1e-4)), lw=2, color=colour,
            label=f"{label} (SNR loss {loss:.1f} dB)")
ax.set(xlim=(-300, 300), ylim=(-60, 3), xlabel="range offset (m)", ylabel="dB")
ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("waveforms_nlfm.png", dpi=110)
```

![LFM, windowed LFM and NLFM range profiles](img/waveforms/waveforms_nlfm.png)

### Stepped frequency (`SteppedFrequency`)

Instead of one wideband pulse, send N narrowband pulses on carriers `df` apart
and take **one** sample per pulse at a fixed delay (the range gate). Step k's
sample has phase `-2 pi f_k tau`: a straight line across the steps whose slope
is proportional to the delay. An inverse DFT across the steps turns that slope
into a peak, a **synthetic range profile**:

* resolution `c / (2 N df)` from the total span (64 steps x 2 MHz = 128 MHz: 1.17 m),
  with only a 2 MHz-wide receiver;
* the profile **repeats** every `c / (2 df)` (75 m here): a target one window
  further away lands on top of one inside it (range ambiguity);
* the pulse width sets how far from the gate echoes are received (a triangle
  of half-width `c tau_p / 2`). With `tau_p = 1/df` (the default) the window
  edges are received at -6 dB and targets just outside the window fold in at
  reduced amplitude (the "grating lobes"); `tau_p <= 1/(2 df)` receives nothing
  from outside but loses the edges.
* a target moving during the burst adds a phase ramp across the steps that looks
  like extra range: it reads farther by `v fc / S`, `S = df / T_step`, the
  same coupling as an FMCW chirp. The pipeline removes it using the measured
  velocity.

```python
from radarbench.waveforms import SteppedFrequency

sf = SteppedFrequency(fc=9.4e9, n_steps=64, freq_step=2e6, step_interval=20e-6, n_bursts=64, n_rx=4)
print(sf.summary())
tgt = rf.Target(30.0, 4.0, angle_deg=10.0, snr_db=0)
res = rf.RadarPipeline(sf, rf.PipelineSettings(static_clutter_removal=False)).process(
    rf.simulate_frame(sf, [tgt], rng=0))
truth = tgt.at(sf.dwell_time / 2)
d = max(res.detections, key=lambda d: d.snr_db)
print(f"coupling that was removed: {truth.velocity * sf.fc / sf.slope:.2f} m")
print(f"range {d.range:.2f} m (truth {truth.range:.2f}), velocity {d.velocity:.2f} m/s (truth {truth.velocity:.2f})")
assert abs(d.range - truth.range) < 0.1 * sf.range_resolution
assert abs(d.velocity - truth.velocity) < 0.25 * sf.velocity_resolution
```

```text
Radar type          : Stepped frequency
Wavelength          : 31.89 mm
Steps x step        : 64 x 2.000 MHz
Synthetic bandwidth : 128.0 MHz
Profile window      : 0.0 ... 74.9 m
Pulse width         : 0.500 us
Burst time          : 1280.0 us
Range resolution    : 1.171 m
Unambiguous range   : 74.9 m
Velocity resolution : 0.195 m/s
Max |velocity|      : 6.23 m/s
Dwell time          : 81.92 ms
Rx channels         : 4
Unambiguous FOV     : +/-90.0 deg
Angle resolution    : 28.6 deg (boresight)
coupling that was removed: 0.38 m
range 30.15 m (truth 30.16), velocity 4.00 m/s (truth 4.00)
```

### PMCW (`PMCW`)

A phase-modulated continuous-wave radar transmits all the time, flipping the
carrier phase by a code (an m-sequence or Zadoff-Chu) repeated back to back,
and samples once per chip. Because the code repeats with no gap, the echo of
one code period is a *circular* shift of the code, so range compression is a
circular correlation and the sidelobes are the **periodic** autocorrelation:
-48 dB for a 255-chip m-sequence, zero for Zadoff-Chu, *for an echo that
arrives exactly on a chip instant*. Each period (or a group of `accumulate`
periods summed together) is one Doppler sample.

**Echoes between chips.** A real receiver is band-limited, so an echo that
arrives a fraction of a chip late is a smoothly interpolated (sinc) shift of the
code. Its circular correlation with a perfect code is then a periodic sinc
centred on the true delay, whose tails are only -14 dB down at half a chip:
a CFAR reports them as a row of ghost targets at the target's velocity. The
correlation is a product of spectra, and a perfect code's spectrum is flat, so
RadarBench tapers that product with a window across frequency (Hann by default):
the tails fall to -31 dB at half a chip and -39 dB at a quarter chip, for the
window's usual 1.8 dB SNR loss and a twice-wider peak (exactly like windowing an
FMCW range FFT). `range_window="rect"` gives the plain matched filter.

**Code-division MIMO.** All transmitters send at once; transmitter m multiplies
period q by a Hadamard row `H[m, q]`. Combining periods with each row separates
the transmitters, but only if the echo does not change between periods, and a
moving target's phase does change. So the slots are kept apart through the
Doppler FFT, and per Doppler bin (where the velocity is known) the motion phase
is removed *before* the Hadamard decode. The first code repetition of each period
still carries the previous period's echo with the other sign pattern; it is
discarded (a cyclic prefix), otherwise it shows up as range ghosts.

```python
from radarbench.waveforms import PMCW

pm = PMCW(fc=79e9, code=tuple(codes.mls(8)), chip_rate=500e6, n_periods=128, n_receivers=4,
          n_tx=2, accumulate=16)
print(f"{pm.n_rx} virtual channels, {pm.range_resolution:.2f} m bins, max range {pm.max_range:.1f} m, "
      f"velocity resolution {pm.velocity_resolution:.2f} m/s")
tgt = rf.Target(25.0, -12.0, angle_deg=-20.0, snr_db=-20)
res = rf.RadarPipeline(pm, rf.PipelineSettings(static_clutter_removal=False)).process(
    rf.simulate_frame(pm, [tgt], rng=3))
truth = tgt.at(pm.dwell_time / 2)
d = max(res.detections, key=lambda d: d.snr_db)
print(f"range {d.range:.2f} m (truth {truth.range:.2f}), velocity {d.velocity:.2f} m/s "
      f"(truth {truth.velocity:.2f}), angle {d.angle_deg:.1f} deg")
assert abs(d.range - truth.range) < 0.3 * pm.range_resolution
assert abs(d.velocity - truth.velocity) < 0.25 * pm.velocity_resolution
assert abs(d.angle_deg - truth.angle_deg) < 1.0
```

```text
8 virtual channels, 0.30 m bins, max range 76.4 m, velocity resolution 1.82 m/s
range 25.00 m (truth 24.99), velocity -11.98 m/s (truth -12.00), angle -19.9 deg
```

## 5. Mismatched filters

The matched filter maximises SNR; nothing forces us to use it. The
**least-squares mismatched filter** picks K taps `h` so that the filter's
response to the code is as close as possible to a perfect spike (minimise
`||C h - d||^2`, C = the code's convolution matrix). Its SNR loss against the
matched filter is

    loss = |h^H c|^2 / (||h||^2 ||c||^2)     (<= 1 by Cauchy-Schwarz)

reported by `codes.mismatch_loss_db` and `MismatchedFilter.loss_db`, and
included in `Pulsed.compression_gain(filter)`. For Barker-13: 39 taps give
-38.5 dB PSL for 0.20 dB, and 52 taps give -48 dB for 0.21 dB. Pass the filter
where a range window goes:
`PipelineSettings(range_window=MismatchedFilter.least_squares(wf.reference()))`.

**Caveat: straddle.** At one sample per chip, a target between two range samples
is seen through a sampled, shifted copy of the code, and the *sampled* output
looks worse for every filter: Barker-13's matched-filter peak-to-sidelobe drops
from 22.3 dB (on a sample) to 11.8 dB at half a sample, the LS filter's from
38.5 to 14 dB. The continuous response has not changed; the samples just miss
the peak. Sample at two per chip, or interpolate, when this matters.

## 6. How to choose a waveform

| You need | Choose | Why |
|---|---|---|
| Simple, Doppler tolerant, high TB | LFM (+ window) | Tolerant of any Doppler; coupling is predictable and correctable |
| Low sidelobes without SNR loss | NLFM | Spectrum shaped at the transmitter; TB >~ 100 |
| Short binary code, small Doppler | Barker / MPS (+ mismatched filter) | Lowest binary PSL; mismatched filter adds ~16 dB for 0.2 dB |
| Polyphase, fast targets | P4, P3, Zadoff-Chu | Chirp-like ridge; P1/P2 if the receiver band-limits |
| Wide bandwidth from a cheap narrowband receiver | Stepped frequency | Slow (N pulses per profile); watch range ambiguity and coupling |
| Continuous transmission, many radars or transmitters sharing a band | PMCW | Zero/flat periodic sidelobes; easy orthogonal codes for MIMO |
| Unambiguous velocity, no range | CW | See `CWDoppler` |

Questions to ask, in order: How much **Doppler** relative to `1/T`? (Large: chirp-like.)
How bright are the brightest neighbours relative to the weakest target? (That is
the PSL you need.) Is **peak power** the limit? (Then avoid amplitude tapers on
transmit, and prefer NLFM or a mismatched filter over a window.) Must several
emitters share the band? (Codes.)

## What is checked

| Claim | Test (`tests/test_waveforms_v2.py`) |
|---|---|
| Barker-13 PSL -22.28 dB | `test_barker13_psl_published` |
| Frank/P1/P2 PSL at 16/64/256; -> 1/(pi sqrt N) | `test_frank_p1_p2_psl` |
| P3/P4 autocorrelation = closed form at every lag; 0.48/sqrt N | `test_p3_p4_sidelobes_match_closed_form`, `test_p4_psl_values` |
| MPS table: every code has the proven minimum PSL | `test_mps_table_reproduces_published_minimum_psl` |
| Perfect periodic codes; m-sequence two-valued | `test_perfect_periodic_codes_and_m_sequences` |
| Zadoff-Chu CAZAC, flat DFT, sqrt N cross-correlation | `test_zadoff_chu_cazac_properties` |
| Ambiguity peak, symmetry, volume | `test_ambiguity_peak_symmetry_and_volume` |
| Doppler tolerance at f_D = 1/T | `test_doppler_tolerance_polyphase_vs_binary` |
| LFM coupling `v fc / k`, sign by chirp direction | `test_lfm_coupling_slope_and_sign_physical` |
| Compression gain (Monte Carlo) | `test_pulse_compression_gain_monte_carlo` |
| NLFM sidelobes without window loss; Doppler cost | `test_nlfm_gets_low_sidelobes_without_window_loss`, `test_nlfm_is_less_doppler_tolerant_than_lfm` |
| LS mismatched filter PSL and loss; pipeline sidelobe false alarms removed | `test_ls_mismatched_filter_barker13`, `test_mismatched_filter_*` |
| Stepped frequency: resolution, canonical phase, folding, coupling | `test_stepped_frequency_*` |
| PMCW: periodic sidelobes, gain, one detection for off-chip echoes, end-to-end range/velocity/angle for 1, 2, 4 Tx; compensation and cyclic prefix needed | `test_pmcw_*` |
| New pulses end-to-end (range and velocity vs truth) | `test_new_pulses_end_to_end` |
| This page's code runs and its asserts hold | `test_waveforms_doc_examples_run` |

References: see [References](references.md#radar-waveforms-and-pulse-compression).
