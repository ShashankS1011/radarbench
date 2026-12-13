<p align="center">
  <img src="docs/img/brand/radarbench_logo.png" alt="RadarBench logo: Blip the pixel robot at a lab bench with a wrench and an oscilloscope" width="720">
</p>

# RadarBench — OpenCV for radar

RadarBench is an open-source radar signal-processing toolkit in pure Python and
NumPy. Like OpenCV does for images, it gives you a large set of small,
independent, tested building blocks behind one consistent function-style API
— waveforms, FFT processing, CFAR detection, angle finding, point clouds,
tracking, micro-Doppler, SAR — plus ready-made pipelines, readers for real
radars, and **RadarBench Studio**, a desktop app for A/B testing a new
algorithm against the stock one.

It is written to be learned from: every function's docstring and every
tutorial explains *why* from the physics up, assuming no radar background.

**Created by [Fahim Ahmed](https://github.com/fahmeddd)**, an RF and microwave
engineer. Fahim conceived RadarBench, set its scope and physics conventions,
chose the radars it supports and the checks it must pass, and directed and
reviewed its development. Developed with AI-assisted coding.

- **Radar types:** FMCW, TDM-MIMO FMCW, pulsed (plain, LFM, Barker / Frank / P4
  codes), CW Doppler
- **Dependency:** NumPy only (matplotlib for plots, PySide6 + pyqtgraph for Studio)
- **License:** MIT · **Python:** 3.10+ · **Version:** 0.3.0
- **Documentation site:** <https://fahmeddd.github.io/radarbench/>
- **Docs in the repository:** [tutorials](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/01_first_frame.md), [theory](https://github.com/fahmeddd/radarbench/blob/main/docs/theory.md),
  [supported radars](https://github.com/fahmeddd/radarbench/blob/main/docs/devices.md), [Studio guide](https://github.com/fahmeddd/radarbench/blob/main/docs/studio.md),
  [SAR guide](https://github.com/fahmeddd/radarbench/blob/main/docs/sar.md),
  [references](https://github.com/fahmeddd/radarbench/blob/main/docs/references.md)

---

## 30-second quickstart

```bash
pip install radarbench                 # the toolkit (NumPy only)
pip install "radarbench[plot]"         # + matplotlib plots
pip install "radarbench[studio]"       # + RadarBench Studio (PySide6, pyqtgraph)
```

From source (to follow the tutorials or contribute): clone the repository and
run `pip install -e ".[dev]"` in its folder.

```python
import radarbench as orad

# A 77 GHz car radar with 8 receive antennas
radar = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                  sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)

# A pedestrian 12 m away, walking away at 1.4 m/s, 10 degrees to the left
person = orad.Target(range=12, velocity=1.4, angle_deg=-10, snr_db=0, label="pedestrian")
raw = orad.simulate_frame(radar, [person], rng=0)   # or a real recording: same array shape

result = orad.RadarPipeline(radar).process(raw)     # clutter removal, FFTs, CFAR, angle
for d in result.detections:
    print(f"range {d.range:.2f} m   velocity {d.velocity:+.2f} m/s   angle {d.angle_deg:+.1f} deg")

truth = person.at(radar.dwell_time / 2)              # where it was mid-frame
print(orad.report([orad.match_detections(result.detections, [truth])]))   # range AND velocity error
```

```text
range 12.01 m   velocity +1.40 m/s   angle -10.0 deg
target            Pd  range bias  range rms  vel bias  vel rms  ang rms
pedestrian      1.00       0.00m      0.00m   -0.00m/s  0.00    0.02°
```

Every stage is also a function you can call on its own, cv2-style:

```text
rd    = orad.range_doppler(raw, radar)                 # two FFTs
power = orad.noncoherent_power(rd)                     # sum over antennas
hits  = orad.ca_cfar_2d(power, pfa=1e-6, n_integrated=radar.n_rx)
print(orad.functions())                                # the curated top-level API
```

**New to radar?** Start with [Tutorial 1: your first radar frame](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/01_first_frame.md).

---

## Tutorials

All nine are runnable; `tests/test_docs.py` executes every code block and its
checks of range and velocity against the truth. **Open in Colab** runs a
tutorial in your browser with nothing to install (the notebooks in
`notebooks/` are generated from the tutorial pages and add plots).

| # | Tutorial | You learn | Run it |
|---|---|---|---|
| 1 | [Your first radar frame](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/01_first_frame.md) | range from beat frequency, velocity from phase steps, checking against truth | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/01_first_frame.ipynb) |
| 2 | [Range-Doppler and CFAR](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/02_range_doppler_cfar.md) | noise statistics, CA/OS-CFAR, clutter removal, masking | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/02_range_doppler_cfar.ipynb) |
| 3 | [Angle finding and point clouds](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/03_angle_point_clouds.md) | phase across antennas, beamforming, MUSIC, 3-D clouds, DBSCAN | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/03_angle_point_clouds.ipynb) |
| 4 | [Tracking](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/04_tracking.md) | alpha–beta and Kalman filters, recovering 2-D velocity | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/04_tracking.ipynb) |
| 5 | [Micro-Doppler classification](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/05_micro_doppler.md) | rotor blade-tip speed and flashes, spectrograms, a classifier | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/05_micro_doppler.ipynb) |
| 6 | [The MIT coffee-can radar](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/06_coffee_can.md) | Doppler, ranging and SAR modes from sound-card WAV files | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/06_coffee_can.ipynb) |
| 7 | [Reading a real recording](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/07_real_recordings.md) | AERIS-10, TI DCA1000 and CW-module WAV files, known-target checks | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/07_real_recordings.ipynb) |
| 8 | [Writing a Studio plug-in](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/08_studio_plugin.md) | A/B testing a new CFAR against the stock one | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/08_studio_plugin.ipynb) |
| 9 | [Synthetic aperture radar (SAR)](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/09_sar.md) | images from a moving radar: backprojection vs omega-k, moving targets, autofocus | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahmeddd/radarbench/blob/main/notebooks/09_sar.ipynb) |

---

## Module map

| Module | What's in it | OpenCV analogue |
|---|---|---|
| `waveforms` | `FMCW`, `TDMMIMO`, `Pulsed` (+ `RectPulse`, `LFMPulse`, `NLFMPulse`, `PhaseCodedPulse`, `barker`, `frank`, `p4`), `SteppedFrequency`, `PMCW` (Hadamard code-division MIMO), `CWDoppler`; `codes` (P1/P2/P3, Zadoff-Chu, minimum-sidelobe binary, m-sequences), least-squares `MismatchedFilter`; arrays `ula`, `ura` | core |
| `processing` | windows (Hann … Taylor, Chebyshev, Kaiser), static-clutter notch, MTI cancellers, Doppler, range–Doppler | imgproc |
| `cfar` | CA, OS, GO, SO detectors, 1-D and 2-D, thresholds from exact Pfa maths | features2d |
| `angle` | steering vectors for any array, beamscan, MVDR with diagonal-loading control, MUSIC, root-MUSIC, ESPRIT, unitary ESPRIT (1-D and 2-D), IAA single-snapshot super-resolution, spatial smoothing, ML refinement, Cramér–Rao bound, MDL source counting, beam patterns | — |
| `ml` | labelled datasets (micro-Doppler spectrograms/features, range-Doppler maps, point clouds) with class/range/velocity/angle labels, seeded splits, .npz export, optional PyTorch Dataset + tiny CNN | `[ml]` for PyTorch |
| `detection` | peak grouping, sub-bin interpolation, `Detection` (x, y, z) | features2d |
| `pointcloud` | `PointCloud`, multi-frame accumulation, DBSCAN on position + velocity, PCD/CSV export | — |
| `tracking` | EKF multi-target tracker using Doppler, alpha–beta filter | video (tracking) |
| `microdoppler` | spectrograms, drone/bird/person/vehicle models with measured parameters, features, classifiers | ml |
| `sar` | synthetic-aperture imaging by backprojection | — |
| `ambiguity` | staggered-PRF unwrapping, ambiguity function | — |
| `calibration` | receive-channel calibration from a reference target | calib3d |
| `budget` | radar equation, noise, processing gain, Albersheim, detectability factor, max range per target type | — |
| `detection_theory` | exact Pd vs SNR for Swerling 0–4 (coherent/non-coherent), ROC, required SNR (exact + Shnidman), integration and fluctuation loss, M-of-N | — |
| `simulate` | raw data for every radar type (motion, folding, blind range, 3-D, MIMO) | — |
| `pipeline` | `RadarPipeline`: raw frame → detections, with pluggable stages | — |
| `registry` | register your own clutter / CFAR / angle / detection-filter stage | — |
| `bench` | score a chain against truth (Pd, false alarms, range / velocity / angle RMSE), A/B compare | — |
| `metrics` | match detections and tracks to truth; range, velocity and angle errors | — |
| `devices` | adapters for real radars and datasets (see below) | videoio / imgcodecs |
| `datasets`, `coffeecan`, `aeris10`, `live` | raw-file readers, MIT coffee-can radar, AERIS-10 stream, live DCA1000 capture | videoio |
| `plotting` | range–Doppler, range–angle, spectrograms, RTI, SAR, point clouds, tracks | highgui |
| `studio` | RadarBench Studio desktop app (A/B testing) | — |

---

## Supported radars

Device adapters read files (and some live streams) from: **TI mmWave** boards
(DCA1000 raw ADC and the UART demo output), **Infineon BGT60**, **Acconeer
A121**, the **Analog Devices CN0566 Phaser**, **AERIS-10**, **OmniPreSense
OPS24x**, CW Doppler modules through a sound card (HB100, CDM324), the **MIT
coffee-can radar**, SDR recordings in **SigMF**, ROS 2 bags, and public
datasets (nuScenes, View-of-Delft, RadarScenes, CARRADA / RADDet maps).

The full list, file formats, settings and what to check first on real
hardware: **[Supported radars](https://github.com/fahmeddd/radarbench/blob/main/docs/devices.md)**.

> **Hardware status:** every adapter was written from vendor documentation and
> tested with files built in that format, but **none has yet been checked
> against a real device's recording** (`hardware_verified = False`). Check
> range *and* velocity (including its sign) on a known target before trusting
> a new radar — [Tutorial 7](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/07_real_recordings.md) shows how.

---

## RadarBench Studio

![RadarBench Studio: chain A (cell-averaging CFAR) against chain B (trimmed-mean CFAR plug-in) on a crowded street](https://raw.githubusercontent.com/fahmeddd/radarbench/main/docs/img/studio/01_scenario_ab.png)

Studio runs two processing chains on exactly the same frames and scores both
against the truth: probability of detection, false alarms, range error,
**velocity error (Doppler vs truth)**, angle error and time per frame. Above:
a trimmed-mean CFAR plug-in (chain B) finds all 11 movers on a crowded street,
where the stock cell-averaging CFAR (chain A) loses two weak targets to
stronger neighbours, with the same false-alarm rate.

```bash
pip install "radarbench[studio]"
# from a source checkout (the plug-in file lives in examples/plugins/):
radarbench-studio --scenario crowded_street_77ghz --plugin examples/plugins/trimmed_mean_cfar.py --b cfar=trimmed_mean
radarbench-studio --batch ...        # same comparison without a window (CI)
```

Write your own stage as a small Python file: [Tutorial 8](https://github.com/fahmeddd/radarbench/blob/main/docs/tutorials/08_studio_plugin.md)
and the [Studio guide](https://github.com/fahmeddd/radarbench/blob/main/docs/studio.md).

---

## Verified behaviour

What the test suite and tutorials check, on simulated data with an ideal,
calibrated array unless stated. Velocity is always checked next to range.

| Check | Range | Velocity (Doppler vs truth) | Other |
|---|---|---|---|
| FMCW, pulsed and CW radars, single target | error < 0.3 range bin | error < ¼ Doppler bin, same sign for every radar type (+ = moving away) | angle < 1° |
| 77 GHz FMCW pedestrian (tutorial 1) | 0.7 cm (bin 19.5 cm) | 0.2 cm/s (bin 30 cm/s) | — |
| Wide sweep, 60 GHz + 4 GHz (tutorial 1, theory §19) | — | exact with the centre-of-sweep wavelength; using the start frequency would read 3.3 % fast | — |
| CFAR (tutorial 2) | cyclist, car and a masked child all within 0.03 m | within 0.04 m/s | measured Pfa 1.1 × 10⁻³ for 10⁻³ requested |
| 3-D point cloud, 8 × 4 array on a pole (tutorial 3) | pedestrian centroid 3 cm, car 1.1 m (corners seen unequally) | cluster velocity within 1 cm/s | MUSIC splits sources 7° apart that beamforming merges |
| EKF tracker, crossing car + pedestrian (tutorial 4) | tracks within a few cm | radial velocity rms ≈ 1 cm/s; **full 2-D velocity within 4 cm/s** although Doppler sees only the radial part | — |
| TDM-MIMO, 3 TX × 4 RX | — | Doppler-induced phase compensated (else a 5 m/s target's angle is ~3.5° off) | 12 virtual channels |
| Micro-Doppler, 24 GHz CW (tutorial 5) | — | drone body within one 0.49 m/s bin; rotor band reaches the 52 m/s blade-tip speed (within 2–3 m/s) | blade flash 138 Hz vs 140 Hz predicted |
| Coffee-can radar via WAV (tutorial 6) | SAR peaks at the true positions; two targets 1.5 m apart at 40 m separated (theory 1.0 m) | Doppler speed 12.00 vs 12 m/s; walker range rate 1.003 vs 1.000 m/s | wall removed by 2-pulse canceller |
| AERIS-10 stream (tutorial 7) | reported at the 24 m bin centre | 55.00 vs 55 m/s, unwrapped from two staggered PRFs (each alone folds above 43 m/s) | hardware Doppler sign unconfirmed (`doppler_sign`) |
| TI DCA1000 file (tutorial 7) | 6.012 vs 6.000 m | +0.899 vs +0.900 m/s | angle −10.0° vs −10° |
| CW module I/Q WAV (tutorial 7) | — | +1.500 vs +1.500 m/s, sign correct | — |
| Toolbox | — | staggered PRFs unwrap 63 m/s from readings that each fold below 20 m/s | Taylor/Chebyshev windows hit −35/−60 dB; calibration removes 30° channel phase errors |
| Classifier (tutorial 5) | — | — | ~90 % on simulated drone/bird/person/vehicle (chance 25 %) — **a simulated benchmark, not a real-world accuracy** |

---

## Known limitations

- **Simulated targets are point scatterers** in white noise: good for checking
  structure and formulas, not for RCS fluctuation, multipath or real clutter.
- **No adapter is hardware-verified yet** (see above).
- **Zero-velocity blind zone:** static-clutter removal also deletes anything
  at zero radial velocity — a hovering drone's body, a person crossing exactly
  sideways. Rotor micro-Doppler survives; turn clutter removal off when needed.
- **Flat antenna element pattern;** MIMO is TDM only (no DDMA / BPM).
- **Tracker** works in the range–azimuth plane, does not unwrap aliased
  velocity, and skips detections without range (CW).
- **Range sidelobes:** strong targets show matched-filter or window sidelobes
  (Barker −22 dB, Hann-tapered LFM ≈ −30 dB) that a CFAR can detect as extra
  targets at the target's own speed.
- **Coffee-can sweep band is a parameter** (default 2.402–2.495 GHz, from the course's scripts): measure
  your unit's sweep; it sets the range scale.
- **Speed:** pure NumPy. OS-CFAR calibrates its threshold once per process
  (seconds to tens of seconds), then runs ~0.1 s per 128 × 256 frame; CA-CFAR
  is faster. SAR uses backprojection (exact, slower than omega-k).
- **Classifier accuracy** is measured on simulated data only.

---

## Conventions

Positive radial velocity = moving **away**. Right-handed frame: `x` right,
`y` along boresight, `z` up; azimuth from boresight, elevation up. Echo phase
`exp(−j2π·fc·τ)`. For FMCW, `fc` is the frequency at the first ADC sample;
velocity and angle use the wavelength at the centre of the sampled sweep
(`FMCW.centre_frequency`, [theory §19](https://github.com/fahmeddd/radarbench/blob/main/docs/theory.md#19-which-frequency-sets-the-velocity-in-fmcw)).
Simulated noise has unit power per sample.

---

## Development

```bash
pip install -e ".[dev]"
python -m pytest -q tests          # every test checks a physics prediction
pip install -e ".[docs]" && mkdocs build --strict   # the documentation site
```

Examples in `examples/` (run from the repository folder): `toolbox_tour.py`,
`coffee_can.py`, `all_radars.py`, `point_cloud_3d.py`,
`micro_doppler_classify.py`, `track_targets.py`, `real_data.py`, and Studio
plug-ins in `examples/plugins/`. See [CONTRIBUTING.md](https://github.com/fahmeddd/radarbench/blob/main/CONTRIBUTING.md).

---

## How it was made

RadarBench is Fahim Ahmed's project. He defined what it should be ("OpenCV for
radar"), which radars and recordings it must work with, the conventions it
follows, and the standard it is held to: every result checked against physics,
with velocity verified alongside range. Development was AI-assisted.

The test suite and the "verified behaviour" table above say exactly what has
been checked; nothing has yet been tested on real radar hardware. Bug reports
and reviews are very welcome.

## Meet Blip

<img src="docs/img/brand/radarbench_mascot.png" alt="Blip, the RadarBench mascot" width="128" align="right">

Blip is RadarBench's mascot: a little lab robot with a radar dish for a head
and a screen for a face, working at a test bench with a wrench in hand and an
oscilloscope showing a radar return. That's what RadarBench is for: putting
radar processing on the bench to build, measure and test it. The logo, icon
and social card are in [docs/img/brand](docs/img/brand) and are covered by the
same MIT license as the code.

## Acknowledgements

RadarBench builds on other people's work, credited in detail in
[docs/references.md](https://github.com/fahmeddd/radarbench/blob/main/docs/references.md):

- **The MIT coffee-can radar** course by Gregory L. Charvat and colleagues
  (MIT Lincoln Laboratory, MIT OpenCourseWare RES.LL-003, CC BY-NC-SA). No
  course files are included in this repository.
- **AERIS-10**, the open-source pulsed-LFM phased-array radar by Nawfal Motii
  (MIT license), for its documented data format.
- **OpenRadar** by PreSense, whose TI DCA1000 data format we studied; our
  reader is an independent implementation.
- **Published measurements** used by the simulators (Barbosa et al.,
  Semkin et al., Ritchie et al. / UCL NetRAD, Pennycuick, MITRE gait studies)
  and the **textbooks** behind the standard methods (Richards, Skolnik,
  Rohling, Schmidt, Roy & Kailath, Carrara/Goodman/Majewski, Bar-Shalom and
  others).
- **Manufacturer documentation** from Texas Instruments, Infineon, Acconeer,
  OmniPreSense and Analog Devices for the device readers.

## How to cite

If RadarBench helps your work, please cite it:

```bibtex
@software{radarbench,
  author  = {Ahmed, Fahim},
  title   = {{RadarBench}: an open-source radar signal-processing toolkit in Python},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/fahmeddd/radarbench},
  license = {MIT},
  note    = {AI-assisted development}
}
```

GitHub's "Cite this repository" button uses [CITATION.cff](https://github.com/fahmeddd/radarbench/blob/main/CITATION.cff).

The methods are textbook and published ones; please also cite the original
sources listed in [docs/references.md](https://github.com/fahmeddd/radarbench/blob/main/docs/references.md) for the specific
methods and measured parameters you rely on.
