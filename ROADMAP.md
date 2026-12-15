# RadarBench roadmap

Where RadarBench is heading, roughly in order. Dates are deliberately left off: this is a
side project, and quality comes before speed. Every item ships with tests that check its
results against the truth, reporting **velocity next to range**, the same as the rest of the
toolkit.

Want to help with something here? Open an issue or a Discussion first so we can agree on the
approach, then see [CONTRIBUTING.md](CONTRIBUTING.md).

## Now

- **`pip install radarbench`.** Publish releases to PyPI so installing no longer needs a
  GitHub link.
- **Tracker accuracy.** A tracker smooths a target's measurements over time. It should never
  make a speed estimate worse than the raw Doppler measurement, and it should improve noisy
  ones.
- **Synthetic target injection.** Add a simulated target with exactly known range, speed and
  angle into a real recording, then score detectors against that known truth.

## Next

- **First real-hardware results.** Recordings from an off-the-shelf mmWave evaluation board,
  with a corner reflector at measured distances and a target moving at a known speed. Results
  go in the README.
- **Live streaming in RadarBench Studio** from boards the library can already receive data
  from.
- **A browser demo with nothing to install.** Drag a target around a web page and watch the
  range-Doppler map, detections and measured-vs-true range and velocity update live.
- **A "MATLAB to RadarBench" guide** that pairs common MATLAB radar tasks with their
  RadarBench equivalent.
- **More realistic simulation for testing processing:** ground and sea clutter, multipath,
  phase noise, channel mismatch, and interference from other radars.

## Later

- **Antenna array design:** element patterns, tapering for low sidelobes, null steering and
  mutual coupling.
- **More detection and tracking methods:** monopulse, interference mitigation for car radars,
  space-time adaptive processing (STAP) for moving platforms, and multi-target tracking with
  track scoring in Studio.
- **Vital signs:** breathing and heartbeat from the tiny phase changes in the echo.
- **A public benchmark:** fixed scenarios where anyone can submit a detector or tracker and
  compare scores for detections, false alarms, and range and velocity error.
- **Faster backends,** tested on real GPUs, for large data and live use.
- **1.0:** a stable API with a promise not to break existing code.

## Not planned

- **Detailed 3-D target simulation with ray tracing.** Dedicated simulators already do this
  well. RadarBench reads their output arrays and processes them instead.
- **Code generation for C or FPGAs.**
