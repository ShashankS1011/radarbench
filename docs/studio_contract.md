# RadarBench Studio — interface contract (v1)

Shared agreement between the core engine (`radarbench.registry`, `radarbench.bench`,
`radarbench.pipeline`) and the desktop app (`radarbench.studio`). Change it only by
agreement; note every change in the changelog at the bottom.

## Goal
Let someone implement a *novel* version of a processing stage (e.g. a new CFAR)
as a small Python plugin, run it side by side with the stock chain on the same
data, and see objectively whether it is better: detection rate, false alarms,
range / **velocity (Doppler vs truth)** / angle errors, and run time.

## 1. Stage registry — `radarbench/registry.py` (owner: core engineer)

```python
from radarbench.registry import register, get, available, StageContext

@register("cfar", "my_cfar", description="one line shown in the app")
def my_cfar(power, ctx):              # power: (n_doppler, n_range) float
    ...                               # return CFARResult, or a bool mask (same shape)
```

Stage kinds and signatures (all take `ctx: StageContext` last):

| kind | input | output | built-ins (names) |
|---|---|---|---|
| `clutter` | raw cube `(n_rx, n_pulses, n_fast)` (native, before range compression) | cube, same n_rx and n_fast (n_pulses may shrink) | `none`, `notch` (window-weighted mean, default), `mti1`, `mti2` |
| `cfar` | power map `(n_doppler, n_range)` | `CFARResult` or bool mask | `ca`, `os` |
| `angle` | channel vector `(n_rx,)` | `(az_deg, el_deg)` | `bartlett`, `mvdr`, `music` (1 source), `fft` |
| `detections` | `list[Detection]` | `list[Detection]` (post-filter) | `none` |

`StageContext` (dataclass): `wf`, `settings`, `range_axis`, `velocity_axis`,
`n_integrated` (= number of channels summed non-coherently), `notch_bins`
(bool per Doppler bin or None), `rd_cube` (complex, set before cfar/angle
stages; None for clutter), `frame_index`.

`available(kind) -> list[(name, description)]`; `get(kind, name) -> callable`;
`register(..., replace=True)` allowed so hot-reloaded plugins overwrite.
`load_plugin(path) -> list[(kind, name)]` imports a .py file (fresh each call)
and returns what it registered.

## 2. Pipeline — `radarbench/pipeline.py` (owner: core engineer)

`PipelineSettings` gains: `clutter: str | callable = "notch"` (the existing
`static_clutter_removal` bool stays and maps True->"notch", False->"none");
`cfar_method`, `angle_method`: `str | callable` (registry name or function);
`detection_filter: str | callable | None = None`. Existing behaviour and
defaults must not change (all current tests keep passing). The CW
single-range-bin case and TDM-MIMO must keep working with custom stages.

## 3. Benchmark engine — `radarbench/bench.py` (owner: core engineer)

```python
from radarbench.bench import SCENARIOS, Scenario, FileSource, run_chain, compare

sc = SCENARIOS["street_77ghz"]          # Scenario
run = run_chain(sc, settings)           # ChainRun
run.frames      # list[FrameResult]
run.scores      # list[FrameScore]
run.summary     # dict, keys below
cmp = compare(sc, settings_a, settings_b)   # {"a": summary, "b": summary, "table": str}
```

- `Scenario(name, description, waveform, targets, hardware, n_frames,
  frame_period, seed, score_labels=None)` with `.frames()` ->
  iterator of `(t, raw, truth_list)`; truth is mid-dwell, only labels in
  `score_labels` (default: all moving targets) are scored.
- `SCENARIOS` (at least): `street_77ghz`, `crowded_street_77ghz` (many
  targets incl. close pairs), `mimo_77ghz`, `marine_3ghz`, `traffic_cw_24ghz`,
  `weak_target_77ghz` (low SNR, near the detection limit). No content related
  to any employer or its products.
- `FileSource(reader_iterable, waveform)` -> same `.frames()` but truth `None`
  (scores then report detections and timing only).
- `FrameScore`: `n_detections`, `n_matched`, `n_false`, per-target errors
  (range, velocity, angle; NaN when missed), `ms`.
- `summary` keys: `pd` (overall), `pd_per_target` (dict), `false_per_frame`,
  `range_rmse`, `velocity_rmse`, `angle_rmse`, `mean_ms`, `n_frames`.
- Matching tolerance scales with the waveform (about 3 range bins / 2 velocity bins).
- GUI-free and fully tested (`tests/test_bench.py`).

## 4. Desktop app — `radarbench/studio/` (owner: studio engineer)

- PySide6 + pyqtgraph, optional install `pip install -e ".[studio]"`, entry point
  `radarbench-studio`. Must run on Windows, macOS and Linux (pathlib, no POSIX-only calls).
- Source panel: scenario picker (from `SCENARIOS`), or open a file (raw binary,
  TI DCA1000 .bin, coffee-can .wav) with its waveform parameters.
- Two chains side by side, **A (baseline)** and **B (candidate)**, each a set
  of dropdowns per stage populated from `registry.available(kind)` plus key
  parameters (Pfa, guard/train cells, windows).
- Plugins: a plugins folder (default `~/.radarbench/plugins`, plus "Open
  plugin..."), **Reload** button re-imports them; errors shown in a log panel,
  never crash the app.
- Views: range-Doppler maps A and B with detections and truth markers; a CFAR
  cut (power vs velocity at a chosen range bin, with both thresholds); top-down
  point view with truth; metrics table A vs B (summary keys above, velocity
  included); per-frame plot of detections/false alarms; playback (play, pause,
  step, frame slider).
- Every stage control has a plain-language tooltip explaining what the stage
  does from first principles (users may be beginners).
- Headless batch mode: `radarbench-studio --batch --scenario NAME [--plugin FILE]
  --b cfar=NAME[,angle=NAME,...]` prints the compare table (usable in CI).
- `--screenshot PATH` renders the window offscreen to a PNG and exits (for checks).

## 5. Example plugins — `examples/plugins/` (owner: studio engineer)

At least one genuinely different idea, e.g. a CFAR that excludes the strongest
training cells (trimmed-mean CFAR) or a multi-frame (temporal) CFAR, written
as a beginner-friendly template with first-principles comments.

## Rules for everyone
- Do not edit files owned by someone else; send the owner a message instead.
- First-principles docstrings; assume the reader is a beginner.
- Report velocity accuracy (Doppler vs truth) alongside range everywhere.
- No references to any employer or its products.
- Keep `python -m pytest -q tests` green.

## Changelog
- v1: initial contract.
- v1.1 (agreed core-engineer <-> studio-engineer): `run_chain`/`compare` take
  `progress`, `stop`, `max_frames`, `keep_frames`; `ChainRun.truth` and
  `.all_truth` per frame; a mask-only CFAR yields `FrameResult.threshold` = NaN
  array; `load_plugin` raises `PluginError`; `StageContext` adds `guard`,
  `train`, `exclude`, `cell`. Studio runs A and B in one pass via
  `compare(progress=...)` in a QThread.
- v1.2 (studio): extra file sources — AERIS-10 captures and any adapter from
  `radarbench.devices` (docs/devices_contract.md). Routing by adapter kind: raw ->
  full chains; rd -> CFAR + detection filter on the ready-made map
  (`studio.core.MapSource`, `run_map_compare`); points/speed/tracks ->
  detection filter + radarbench tracker, display only. Studio builds
  `bench.FrameScore` positionally and calls `bench.summarize(scores)` for these.
  Metrics table adds `detections_per_frame`; truth-based rows read n/a without truth.

- v1.3 (core): additions, all backward compatible. `StageContext` gains `guard`,
  `train` (the CFAR cells actually used; for CW `(g, 0)`, `(max(t, 8), 0)`),
  `exclude` (`notch_bins` expanded to the map) and `cell` (`(doppler_bin,
  range_bin)` during the angle stage). The clutter stage sees the *virtual* cube
  for TDM-MIMO. If a clutter stage shortens n_pulses, the Doppler FFT is zero-padded
  back so `velocity_axis` is unchanged. A mask-only CFAR gives a NaN `threshold`.
  Built-in ca/os fall back to the full training ring for cells left with <25 %
  training cells by the notch exclusion, so thresholds are never NaN. `run_chain` /
  `compare` take `max_frames`, `keep_frames`, `progress`, `stop` and `warmup` (one
  untimed dwell first). `ChainRun` has `truth`, `all_truth`, `times` and `stopped`.
  Summary adds `median_ms`, `range_bias`, `velocity_bias`, `unscored_hits_per_frame`,
  `has_truth`, `range_bin` and `velocity_bin`. Detections on real but unscored objects
  are neither hits nor false alarms (`FrameScore.n_unscored_hits`). Matching is
  global nearest-first. Extra scenario: `slow_walkers_77ghz`.
- v1.4 (core, agreed with studio-engineer; all backward compatible):
  - Matching is now optimal one-to-one assignment (`bench.match_detections`; SciPy
    `linear_sum_assignment` if installed, else an exact pure-Python Hungarian): it
    first explains as many targets as possible, then minimises total distance.
  - Summary adds `warmup_ms` (first-call time, one-off set-up included; excluded
    from `mean_ms`/`median_ms`). OS/GO/SO alphas use exact quadrature (milliseconds).
  - `StageContext` gains two last fields with defaults: `invalid_bins` (Doppler bins
    the waveform leaves empty, from `Waveform.invalid_doppler_bins(n_fft, doppler_window)`;
    real-ADC CW only) and `train_efficiency` (N_eff/N of the CFAR ring for
    window-correlated bins). `exclude` now covers notch and invalid rows; the pipeline
    drops detections in invalid rows.
  - `cfar.ca_cfar_2d` / `os_cfar_2d` gain keywords `min_train_fraction` (starved-ring
    fallback, also for direct calls), `cell_efficiency` and `dequantise_mode`
    (integer-valued FPGA maps are dithered by default, see `cfar.dequantise`).
  - `Detection` gains a last field `cfar_snr_db` (default None); `snr_db` from the pipeline
    is power over a per-range-column median noise floor (`pipeline.noise_floor`).
  - Slow targets next to the `notch` get their velocity re-fitted against the notch's exact
    response (no outward bias, no wrong-sign mirror); `FrameResult.extras["notch_refined"]`.
    Those detections carry `Detection.velocity_std` (new last field, default None): the
    1-sigma Cramer-Rao velocity uncertainty, large inside the notch.
  - New built-in detection filter `sidelobes` (optional): drops detections explainable as a
    stronger target's measured range/Doppler sidelobes (`registry.point_spread_envelope`).
  - New stage kind `sar_image` (`f(raw, ctx_dict) -> complex image`), built-ins registered by
    `radarbench.sar`; not part of `RadarPipeline`.
- v1.5 (studio): FileParams.doppler_sign and make_device_source(..., doppler_sign=±1)
  pass the devices-contract doppler_sign to adapters that accept it (raw =
  pulse-order reversal, AERIS-10 = axis flip). Batch adds --doppler-sign, plus a
  quality gate (--max-regression PCT default 5 / off, --fa-margin, --max-slowdown)
  with exit code 3 = chain B regressed. Its error rows compare A and B on the
  (frame, target) pairs both found (studio.core.paired_errors). The better/gate
  error rows ignore differences below 1/20 of range_bin / velocity_bin.
- v1.6 (core, requested by tracking-engineer; backward compatible): `run_chain` / `compare`
  take `track=False | True | {Tracker kwargs, "scorer": {TrackScorer kwargs}}`. Each chain
  then runs its own `radarbench.tracking.Tracker` on the detections (untimed) and a
  `TrackScorer` against `all_truth` (the scenario's own CartesianTarget objects when it has
  them, so 2-D velocity error is measured). `summary["tracking"]` = TrackScorer summary
  without `per_track` / `per_truth`; `ChainRun.tracks` (per-frame copies) and
  `ChainRun.track_summary` (full). `summarize(..., tracking=None)`. `compare_table` adds track
  rows (OSPA, GOSPA, ID switches, fragmentations, purity, false tracks/frame, time to
  confirm, track position / radial-velocity / 2-D velocity RMSE) when both sides tracked.
  `bench.assign_min_cost` is the public name of the Hungarian solver (`_assign` kept).
  `metrics` re-exports `TrackScorer`, `ospa`, `gospa`, `score_tracks`.
