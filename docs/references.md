# Where the numbers come from

RadarForge's simulators use parameters taken from published measurements wherever
one was available. This page lists each source, what it is used for, and where
the library uses it. Values are paraphrased; see the originals for details.
The processing methods are textbook ones; the last sections list standard
references for them and for the devices used in the tutorials.

## Drone rotors and micro-Doppler

**Barbosa et al., "Use of the Micro-Doppler Effect in Classifying and
Differentiating Drones from Birds", *Journal of Microwaves, Optoelectronics and
Electromagnetic Applications* (SciELO).**
<https://www.scielo.br/j/jmoea/a/bKyX54S8ZjFSX3vYVkgDqdf/>

- Measured rotor rates of 70 rev/s (DJI Phantom 4), 80 rev/s (FIMI X8 SE),
  up to 100 rev/s on a large enterprise quadcopter, and 70 / 140 rev/s (Hercules 500).
- Blade lengths from 10.5 cm (FIMI X8 SE) to 26.6 cm (a large enterprise quadcopter).
- Used for: `microdoppler.DRONE_PRESETS`, and the 70–140 rev/s and 10–27 cm
  ranges in `microdoppler.REAL_RANGES`.
- The Phantom 4 blade radius (0.12 m) comes from its 9.4-inch propeller.

**Ritchie et al., multistatic micro-Doppler measurements of birds and a drone
with the NetRAD S-band radar (UCL).**
<https://discovery.ucl.ac.uk/id/eprint/1492763/1/Radar_2016_Birds_Paper_Final_Draft.pdf>

- Rotor-blade peaks about 10 dB below the drone body return.
- Used for: the default `DroneModel.blade_amplitude` (−10 dB) and the
  −16 to −6 dB blade-level range.

**DST Group TR-3481 (helicopter rotor detection at 9.5 GHz).**
<https://www.dst.defence.gov.au/sites/default/files/publications/documents/DST-Group-TR-3481.pdf>

- Blade flashes last well under a millisecond, so seeing individual flashes
  needs STFT windows of ~0.5–1 ms; longer windows show the averaged rotor band.
- Used for: guidance on `spectrogram(window_len=...)`.

## Drone radar cross section

**Semkin et al., "Compact-Range RCS Measurements and Modeling of Small Drones at
15 GHz and 25 GHz" (arXiv:1911.05926 / 2102.11954).**
<https://arxiv.org/pdf/2102.11954>

- Mean RCS between about −17 dBsm (DJI Mavic Pro) and −7 dBsm (a large
  hexacopter at 25 GHz); DJI Phantom 4 Pro about −15 dBsm at 15 GHz.
- Used for: `rcs_dbsm` in `DRONE_PRESETS`, the RCS range in `REAL_RANGES`, and
  `DroneModel` examples. These were measured at 15/25 GHz; at other frequencies
  treat them as the right order of magnitude only.

## Birds

**Pennycuick, "Wingbeat frequency of birds in steady cruising flight: new data
and improved predictions", *Journal of Experimental Biology* 199 (1996).**
<https://cob.silverchair.com/jeb/article/150/1/171/5695/Predicting-Wingbeat-Frequency-and-Wavelength-of>

- Wingbeat frequency f = 1.08 m^(1/3) g^(1/2) b^(−1) S^(−1/4) ρ^(−1/3), fitted to
  32 species from about 20 g to 5 kg.
- Used for: `microdoppler.pennycuick_wingbeat_hz` and the bird draws in
  `random_model`. The span and wing-area allometry in `bird_from_mass` is an
  approximate textbook scaling, not from this paper; replace it with species
  data for your site.

## People

**Otero, "Application of a continuous wave radar for human gait recognition"
(MITRE, 10.525 GHz CW radar).** <https://mitre.org/sites/default/files/pdf/05_0330.pdf>

- Leg-swing cadence of about 1.8–2 Hz and a walking speed of about 1.4 m/s.
- Used for: `REAL_RANGES["human_step_rate_hz"]` and `["human_speed_mps"]`.

## Public datasets to test against

The simulators are a starting point. These open datasets contain real
measurements of drones and birds:

- Millimetre-wave 60 GHz radar measurements of UAS and birds (IEEE DataPort):
  <https://ieee-dataport.org/open-access/millimeter-wave-60-ghz-radar-measurements-uas-and-birds>
- Zenodo record of radar micro-Doppler data: <https://zenodo.org/records/5511912>

Their formats vary; load them with `datasets.read_raw_cube` (raw ADC) or build
features from their spectrograms with `microdoppler.extract_features`, then
train with `datasets.FeatureSet`.

## MIT coffee-can radar

**MIT OpenCourseWare RES.LL-003, "Build a Small Radar System Capable of Sensing
Range, Doppler, and Synthetic Aperture Radar Imaging" (MIT Lincoln Laboratory,
IAP 2011).**
<https://ocw.mit.edu/courses/res-ll-003-build-a-small-radar-system-capable-of-sensing-range-doppler-and-synthetic-aperture-radar-imaging-january-iap-2011/pages/projects>
and the project notes
<https://ocw.mit.edu/courses/res-ll-003-build-a-small-radar-system-capable-of-sensing-range-doppler-and-synthetic-aperture-radar-imaging-january-iap-2011/12391162c1f8fe2b3e2844a8c5794fde_MITRES_LL_003IAP11_proj_in.pdf>

- 2.4 GHz ISM band, about 10 mW, about 1 km range for a 10 dBsm target.
- XR-2206 triangle modulation with a 20 ms up-ramp (40 ms period) and a sync
  output; laptop sound card records left = sync, right = video; 15 kHz
  anti-alias low-pass.
- Doppler mode: Vtune at DC, sync inhibited, 4410-sample blocks.
- Ranging mode: ramp starts from rising sync edges; 2-pulse canceller; RTI plot.
- SAR mode: 2-inch steps over an 8–10 ft rail, sync blanked while moving.
- Used for: `radarforge.coffeecan` presets, reader and all three modes. The course
  uses the range-migration algorithm for SAR; radarforge uses backprojection
  (`radarforge.sar`), which forms the same image without its approximations.
- Default sweep 2402–2495 MHz (ranging/SAR) and 2495 MHz (Doppler mode), from
  the course's MATLAB processing scripts by Gregory L. Charvat (MIT OCW
  RES.LL-003, CC BY-NC-SA): `read_data_RTI.m` (ISM sweep 2402–2495 MHz, 20 ms
  ramp; its example recording used 2260–2590 MHz) and `read_data_doppler.m`
  (ISM carrier 2495 MHz with Vtune at 3.2 V; example 2590 MHz at +5 V;
  0.25 s blocks). Both scripts note that the recorded input "appears to be
  inverted". RadarForge only reads these parameters; no code was copied.
  Every unit differs, so `f_start`/`f_stop` remain parameters.

Also: Charvat's write-up of the original Lincoln Lab laptop radar,
<https://web.stanford.edu/~kimth/www-mit/radar> (a student's build notes: 44.1 kHz
audio, about 9 ft rail), and IEEE Spectrum's overview,
<https://spectrum.ieee.org/coffeecan-radar>.

## Textbook processing methods

These are the standard references for the methods the library implements and
the tutorials explain. Every method in RadarForge is a generic, published one.

- **Radar signal processing in general** (range/Doppler FFTs, windows, MTI,
  CFAR, pulse compression, ambiguity function): M. A. Richards,
  *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014;
  M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001.
  Used in: `processing`, `cfar`, `waveforms`, tutorials 1–2.
- **FMCW principles** (beat frequency, range resolution, range–Doppler
  coupling): S. Rao, *Introduction to mmWave Sensing: FMCW Radars*, Texas
  Instruments mmWave training series, 2017. Used in: `waveforms.fmcw`, tutorial 1.
  The centre-of-sweep wavelength for velocity (theory §19) is derived from first
  principles in the theory notes.
- **Ordered-statistic CFAR:** H. Rohling, "Radar CFAR thresholding in clutter
  and multiple target situations", *IEEE Trans. Aerospace and Electronic
  Systems* 19(4), 1983. Used in: `cfar.os_cfar_2d`, tutorial 2.
- **Greatest-of / smallest-of CFAR:** G. V. Trunk, "Range resolution of
  targets using automatic detectors", *IEEE Trans. AES* 14(5), 1978; see also
  Richards (above), ch. 7. Used in: `cfar.cfar_1d(method="go"/"so")`,
  tutorial 8.
- **Albersheim's equation:** W. J. Albersheim, "A closed-form approximation to
  Robertson's detection characteristics", *Proc. IEEE* 69(7), 1981. Used in:
  `budget.albersheim_snr_db`.
- **MUSIC:** R. O. Schmidt, "Multiple emitter location and signal parameter
  estimation", *IEEE Trans. Antennas and Propagation* 34(3), 1986. Used in:
  `angle.music_spectrum`, tutorial 3.
- **ESPRIT:** R. Roy and T. Kailath, "ESPRIT — estimation of signal parameters
  via rotational invariance techniques", *IEEE Trans. ASSP* 37(7), 1989. Used
  in: `angle.esprit`.
- **MVDR (Capon) beamformer:** J. Capon, "High-resolution frequency-wavenumber
  spectrum analysis", *Proc. IEEE* 57(8), 1969. Used in: `angle.mvdr_spectrum`.
- **MDL source counting:** M. Wax and T. Kailath, "Detection of signals by
  information theoretic criteria", *IEEE Trans. ASSP* 33(2), 1985. Used in:
  `angle.estimate_n_sources`, tutorial 3.
- **DBSCAN:** M. Ester, H.-P. Kriegel, J. Sander and X. Xu, "A density-based
  algorithm for discovering clusters in large spatial databases with noise",
  *Proc. KDD-96*, 1996. Used in: `pointcloud.dbscan`, tutorial 3.
- **Kalman / extended Kalman filter tracking:** Y. Bar-Shalom, X. R. Li and
  T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*,
  Wiley, 2001. Used in: `tracking.Tracker` (EKF, second-order EKF for
  Doppler, coordinated turn, IMM, NEES/NIS consistency checks), tutorial 4,
  [tracking guide](tracking.md).
- **Alpha–beta filter gains:** P. R. Kalata, "The tracking index: a
  generalized parameter for α-β and α-β-γ target trackers", *IEEE Trans. AES*
  20(2), 1984. Used in: `tracking.AlphaBetaFilter`, tutorial 4.
- **Micro-Doppler:** V. C. Chen, *The Micro-Doppler Effect in Radar*, Artech
  House, 2011 (rotor and gait signatures). Used in: `microdoppler`, tutorial 5,
  alongside the measurements listed above.
- **Windows for the DFT** (Hann, Hamming, Blackman, Kaiser; sidelobes and
  losses): F. J. Harris, "On the use of windows for harmonic analysis with the
  discrete Fourier transform", *Proc. IEEE* 66(1), 51–83, 1978. Used in:
  `processing.get_window`, `sar`.

## Devices used in the tutorials

- **AERIS-10 / PLFM_RADAR** (open-source 10.5 GHz pulsed radar; USB packet
  format, staggered PRF): <https://github.com/NawfalMotii79/PLFM_RADAR>.
  Used in: `radarforge.aeris10`, tutorial 7.
- **TI mmWave** `.cfg` commands and DCA1000 raw data format: TI's mmWave SDK
  user guide and DCA1000 documentation (links in `radarforge.devices.ti_mmwave`
  and [Supported radars](devices.md)). Used in: tutorial 7.
- **HB100 CW Doppler module** datasheet (10.525 GHz carrier):
  <https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/6360/HB100.pdf>.
  Used in: `radarforge.devices.cw_audio`, tutorial 7.

## Synthetic aperture radar

Cited in the [SAR guide](sar.md), tutorial 9 and the `radarforge.sar` docstrings.

- M. Soumekh, *Synthetic Aperture Radar Signal Processing with MATLAB
  Algorithms*, Wiley, 1999. Backprojection and the wavenumber (omega-k)
  algorithm. Used in: `sar.backproject`, `sar.omega_k`, tutorials 6 and 9.
- W. G. Carrara, R. S. Goodman and R. M. Majewski, *Spotlight Synthetic
  Aperture Radar: Signal Processing Algorithms*, Artech House, 1995.
- I. G. Cumming and F. H. Wong, *Digital Processing of Synthetic Aperture
  Radar Data: Algorithms and Implementation*, Artech House, 2005.
- C. V. Jakowatz Jr., D. E. Wahl, P. H. Eichel, D. C. Ghiglia and
  P. A. Thompson, *Spotlight-Mode Synthetic Aperture Radar: A Signal Processing
  Approach*, Kluwer, 1996.
- D. E. Wahl, P. H. Eichel, D. C. Ghiglia and C. V. Jakowatz Jr., "Phase
  gradient autofocus — a robust tool for high resolution SAR phase
  correction", *IEEE Trans. Aerospace and Electronic Systems* 30(3), 827–835,
  1994. Used in: `sar` autofocus (`pga`), tutorial 9.
- R. K. Raney, "Synthetic aperture imaging radar and moving targets",
  *IEEE Trans. AES* 7(3), 499–505, 1971. The cross-range shift of a moving
  target used to measure its radial velocity in tutorial 9.
- J. W. Goodman, "Some fundamental properties of speckle", *J. Opt. Soc. Am.*
  66(11), 1145–1150, 1976.
- M. A. Richards, *Fundamentals of Radar Signal Processing* (listed above), and
  F. J. Harris on windows (listed above).
- G. L. Charvat, *Build a Small Radar System Capable of Sensing Range, Doppler,
  and Synthetic Aperture Radar Imaging*, MIT OpenCourseWare RES.LL-003, 2011
  (CC BY-NC-SA); see [MIT coffee-can radar](#mit-coffee-can-radar) above. Its
  example recordings are not bundled with RadarForge.

## Multi-target tracking

Used in: `tracking.Tracker` / `TrackScorer`, the [tracking guide](tracking.md).

- S. Blackman and R. Popoli, *Design and Analysis of Modern Tracking Systems*,
  Artech House, 1999. Track score, M-of-N confirmation, GNN assignment.
- H. A. P. Blom and Y. Bar-Shalom, "The interacting multiple model algorithm
  for systems with Markovian switching coefficients", *IEEE Trans. Automatic
  Control* 33(8), 1988.
- T. E. Fortmann, Y. Bar-Shalom and M. Scheffe, "Sonar tracking of multiple
  targets using joint probabilistic data association", *IEEE J. Oceanic
  Engineering* 8(3), 1983.
- R. J. Fitzgerald, "Development of practical PDA logic for multitarget
  tracking by microprocessor", 1985 (inexpensive approximate JPDA).
- H. A. P. Blom and E. A. Bloem, "Probabilistic data association avoiding
  track coalescence", *IEEE Trans. Automatic Control* 45(2), 2000.
- D. Schuhmacher, B.-T. Vo and B.-N. Vo, "A consistent metric for performance
  evaluation of multi-object filters", *IEEE Trans. Signal Processing* 56(8),
  2008 (OSPA).
- A. S. Rahmathullah, Á. F. García-Fernández and L. Svensson, "Generalized
  optimal sub-pattern assignment metric", *FUSION* 2017 (GOSPA).
- K. Bernardin and R. Stiefelhagen, "Evaluating multiple object tracking
  performance: the CLEAR MOT metrics", *EURASIP J. Image and Video Processing*,
  2008.

## Performance / algorithms

Used in: `radarforge.accel` and the [performance guide](performance.md). The
optional backends give results identical to the pure-NumPy code.

- C. A. R. Hoare, "Algorithm 65: Find", *Communications of the ACM* 4(7),
  321–322, 1961. Quickselect: the k-th smallest of N values in O(N) average
  time; used for OS-CFAR's ordered statistic.
- T. S. Huang, G. J. Yang and G. Y. Tang, "A fast two-dimensional median
  filtering algorithm", *IEEE Trans. ASSP* 27(1), 13–18, 1979. Sliding-window
  order statistics that update only the cells entering and leaving the window,
  as the Numba OS-CFAR kernel does with a sorted rank window.
- S. K. Lam, A. Pitrou and S. Seibert, "Numba: a LLVM-based Python JIT
  compiler", *Proc. LLVM-HPC*, 2015. The optional JIT (compiled CPU) backend.
- R. Okuta, Y. Unno, D. Nishino, S. Hido and C. Loomis, "CuPy: a
  NumPy-compatible library for NVIDIA GPU calculations", *LearningSys workshop,
  NIPS* 2017. The optional GPU backend.

