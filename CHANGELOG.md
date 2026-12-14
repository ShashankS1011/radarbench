# Changelog

All notable changes to this project are written down here, newest first.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and version
numbers follow [Semantic Versioning](https://semver.org/): while the version starts with
`0.`, any minor release (0.3 -> 0.4) may change the API; patch releases (0.3.0 -> 0.3.1)
only fix bugs.

## [Unreleased]

### Changed
- **Renamed from RadarForge to RadarBench** (package `radarbench`, repo `fahmeddd/radarbench`). Recordings
  saved under the previous names still open.

### Added
- **Studio window icon: Blip.** RadarBench Studio shows Blip in its title bar and taskbar
  (`radarbench/studio/icon.png`, plus a multi-size `icon.ico` for Windows shortcuts; the 16-32 px sizes
  are a close-up of Blip so he stays recognisable when small).
- **Studio fits the screen it opens on.** If the preferred 1600 x 1000 window doesn't fit (e.g. a
  laptop with 1440 x 852 usable at 200 % scaling), Studio opens maximized; otherwise centred.
- `detection_theory`: exact detection probability for Swerling 0–4 targets
  (coherent and non-coherent integration), ROC curves, required SNR (exact and
  Shnidman), integration and fluctuation loss, binary M-of-N integration.
- `budget`: maximum detection range per target type from the detectability factor.
- `angle`: beamscan, diagonal-loading control, root-MUSIC, unitary ESPRIT (1-D/2-D), IAA, spatial smoothing,
  ML refinement, Cramér–Rao bound; new pipeline angle stages; golden-section peak refinement.
- `ml`: labelled datasets with seeded splits, .npz export and optional PyTorch support (`[ml]` extra).
- New waveforms (phase codes, stepped frequency, NLFM, PMCW, mismatched filters); native and SigMF
  recordings can store them.
- `FMCW.chirps_reversed`: keeps range-Doppler coupling correct when an adapter reverses chirp order.

### Fixed
- Recordings written under the project's previous package name open again (native and SigMF).
- Flipping the Doppler sign no longer shifts range by the range-Doppler coupling term.
- Velocity uncertainty inside the clutter notch now uses the true correlated-noise covariance
  (it was 15–20 % too large).

### Changed
- `budget.albersheim_snr_db` docstring now states its measured error against the exact result.

## [0.3.0] - first public release

The project was developed privately under the name **openrad** and is published as
**RadarBench** (`pip install radarbench`, `import radarbench`). There is no separate
`openrad` package on PyPI; if you used a private copy, replace `openrad` with `radarbench`
in your imports.

### Added
- Radar types: FMCW, TDM-MIMO, pulsed (rectangular, LFM and phase-coded pulses: Barker,
  Frank, P4) and CW Doppler, with uniform linear / rectangular arrays.
- Simulation of raw data for every radar type, with targets defined in polar or Cartesian
  coordinates.
- Processing: range compression, windows, static-clutter removal, MTI, Doppler processing.
- CFAR detectors (CA, OS, GO, SO) with thresholds computed exactly from the noise statistics.
- Angle finding: Bartlett, MVDR, MUSIC, ESPRIT, source counting, azimuth + elevation.
- Detections, 3-D point clouds, DBSCAN clustering, PCD/CSV export.
- Micro-Doppler spectrograms, features and classifiers.
- Multi-target EKF tracker and alpha-beta filter.
- SAR backprojection, staggered-PRF unwrapping, ambiguity function, receiver calibration,
  radar-equation link budgets.
- `RadarPipeline` with a stage registry for plugging in your own clutter filter, CFAR,
  angle estimator or post-filter; `bench` for scoring a chain against truth (detection
  probability, false alarms, range, velocity and angle errors).
- Device and file readers: TI mmWave (DCA1000 and UART), Infineon, Acconeer, ADI Phaser,
  OmniPreSense, AERIS-10, SigMF, CW audio, ROS 2 messages / rosbag2 / MCAP, public datasets,
  and a native recording format.
- The MIT coffee-can radar: WAV reader, Doppler, range-time-intensity and SAR modes.
- **Studio**: a desktop app (PySide6 + pyqtgraph) for A/B testing two processing chains on
  the same data, with plug-ins, batch mode and offscreen screenshots. Command:
  `radarbench-studio`. Ready-to-run apps for Windows, macOS and Linux are attached to each
  GitHub release.
- Documentation site with tutorials and an API reference generated from the docstrings.
- Continuous integration on Linux, Windows and macOS with Python 3.10 to 3.13.

[Unreleased]: https://github.com/fahmeddd/radarbench/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/fahmeddd/radarbench/releases/tag/v0.3.0
