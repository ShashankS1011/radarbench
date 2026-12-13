# Multi-target tracking, from first principles

This guide explains what `radarbench.tracking` does and *why*, starting from
nothing. If you have done [Tutorial 4](tutorials/04_tracking.md) you have
already used the tracker; this page opens the box. Every idea here is a
textbook method: Bar-Shalom, Li & Kirubarajan, *Estimation with Applications
to Tracking and Navigation* (2001) and Blackman & Popoli, *Design and Analysis
of Modern Tracking Systems* (1999). Full references are at the end.

---

## 1. The problem

A radar gives you, every frame, a list of **detections**: "something at
range r, azimuth θ, moving toward or away from me at radial velocity v_r".
Three things are wrong with that list:

- **It is noisy.** Range wobbles by centimetres to metres, angle by a degree
  or so, from frame to frame.
- **It is incomplete.** Doppler measures only the part of the velocity *along
  the line of sight*. A car crossing in front of the radar can have zero radial
  velocity while driving at 50 km/h.
- **It lies sometimes.** Noise occasionally crosses the detection threshold
  (a *false alarm*), and a real target is sometimes missed.

What we want instead is a list of **tracks**: one per real object, each with a
best estimate of position *and* full 2-D velocity, a stable ID, and an honest
statement of how uncertain that estimate is.

The key physical fact a tracker exploits: **real objects have inertia.** They
cannot jump 20 m between frames 0.1 s apart. Noise and false alarms do not
obey that rule. Every frame, the tracker repeats four steps:

```
 predict  ->  gate  ->  associate  ->  update (+ start / confirm / delete tracks)
```

## 2. Predict: where should each object be now?

Each track holds a **state** — for a radar with range and angle,
`[x, y, vx, vy, ω]` (x to the right, y along boresight, ω the turn rate) —
plus a **covariance matrix P**. P is the tracker's honesty: its diagonal says
"I think x is right to within ±√P[0,0] metres", and its off-diagonal entries
say how errors are linked (if my position estimate is too far right, my
velocity estimate is probably too far right as well).

Prediction uses a **motion model**:

- **Constant velocity (CV):** `x ← x + vx·dt`, same for y. Nobody told us how
  the object accelerated, so we treat acceleration as random with standard
  deviation `sigma_a` (m/s²). That randomness makes P *grow* during
  prediction: the further ahead you guess, the less sure you are.
- **Constant turn (CT):** the object keeps its speed but its velocity vector
  rotates at ω rad/s, so it moves along a circle. ω is part of the state and is
  estimated from the data.

Both are in `radarbench.tracking`: `ConstantVelocity(sigma_a)` and
`ConstantTurn(sigma_a, sigma_omega)`.

## 3. Measure: what would the radar see from that prediction?

The radar does not measure x and y. From a predicted state it would see

```
r   = sqrt(x² + y²)                 range
θ   = atan2(x, y)                   azimuth
v_r = (x·vx + y·vy) / r             radial velocity (Doppler)
```

These are curved (non-linear) functions of the state. The **extended Kalman
filter (EKF)** handles them by approximating each curve with its tangent
(the *Jacobian* H) around the current estimate.

The Doppler equation is the clever part. It mixes position and velocity: as an
object crosses the field of view, its bearing changes, the line of sight
rotates, and successive Doppler measurements see *different components* of
the same velocity vector. Combined over a few frames they reveal the full 2-D
velocity — something no single detection contains.

**A subtlety we fixed (second-order EKF).** Right after a track starts, its
cross-range velocity is unknown by ±15 m/s or so. The product of that
uncertainty and the cross-range position uncertainty, divided by range, is
often *larger than the Doppler noise itself*. The tangent approximation ignores
that, and the plain EKF becomes **overconfident** — its P says ±0.3 m/s while
the real error is twice that. `radarbench` uses the textbook second-order
correction (Bar-Shalom et al. 2001, §10.3.3): it adds the curvature's average
to the prediction and its spread to the expected miss distance. A test
(`test_second_order_terms_fix_early_overconfidence`) shows the difference.

## 4. Gate: which detections could belong to this track?

Take a track's predicted measurement `ẑ` and a real detection `z`. Their
difference `y = z − ẑ` is the **innovation** (the surprise). How big a surprise
is acceptable? It depends on direction: 1 m in range may be normal while 1 m/s
in Doppler is outrageous. The tracker knows the expected spread of the
innovation, `S = H P Hᵀ + R` (prediction uncertainty mapped into measurement
space, plus the radar's own noise R). The **Mahalanobis distance**

```
d² = yᵀ S⁻¹ y
```

measures the surprise in units of that spread, in every direction at once.

Why it is the right yardstick: if the track is right and the noise is
Gaussian, d² follows a **chi-square distribution** with as many degrees of
freedom as the measurement has components (3 for range + angle + Doppler). So
we can pick a threshold that keeps a chosen fraction of true detections: the
default `gate = 11.34` is the 99 % point of a chi-square with 3 degrees of
freedom. Detections outside a track's gate are not even considered for it.

**Why gate at all?** Without a gate every detection — including a false alarm
on the other side of the scene — could be assigned to every track. Gating
throws out the impossible pairings before the harder decisions, which is both
faster and safer.

## 5. Associate: who gets which detection?

Several tracks, several detections, overlapping gates. Two textbook answers:

**GNN — global nearest neighbour** (`association="gnn"`, the default). Each
detection may explain at most one track and vice versa. Among all such one-to-one
assignments, choose the one with the smallest total cost, where pairing a
track with a detection costs `d² − gate` and leaving a track empty costs 0
(so a pairing is only worth making if it is inside the gate). This is the
classic *assignment problem*, solved exactly by the Hungarian algorithm.
Why not just "closest pair first"? Because a greedy rule can let track A take
the detection that only track B could have used, leaving B with nothing — a
test (`test_gnn_beats_greedy_when_greedy_steals_a_detection`) builds exactly
that case. The old greedy rule is still available as `association="nn"`.

**JPDA — joint probabilistic data association** (`association="jpda"`).
When two targets pass closer together than the measurement noise, GNN must
bet, and a wrong bet can swap their IDs. JPDA refuses to bet. It lists every
*joint event* (every way the detections in a cluster of overlapping gates
could be shared out, including "this track was missed" and "this detection was
clutter"), scores each one by how likely it is, and gives each detection a
weight β = the probability it came from this track. The track then moves
toward the β-weighted average detection, and its covariance grows to reflect
the doubt. The scoring uses:

- `pd`: the probability that a real target is detected in a frame;
- `clutter_density`: how many false alarms to expect per unit of measurement
  space (per m × rad × m/s). `Tracker.clutter_density_from(false_alarms_per_frame,
  max_range, fov_deg, max_velocity)` converts a false-alarm count into this.

A test shows the behaviour: far apart, the "wrong" detection gets β ≈ 0;
at the crossing point it gets β ≈ ½ — JPDA is honestly 50/50. JPDA's known
weakness: two targets that *stay* close for many frames are pulled toward
each other ("coalescence").

## 6. Update: blend prediction and measurement

The **Kalman gain** `K = P Hᵀ S⁻¹` decides how far the state moves toward the
detection. If the prediction is vague (large P) and the radar precise (small
R), K is large: trust the measurement. If the prediction is sharp and the
measurement noisy, K is small: trust the prediction. After the update P
shrinks, because we have learnt something.

## 7. Manoeuvres and the IMM

A single motion model is always a compromise. A quiet CV model (small
`sigma_a`) smooths noise beautifully on straight legs but lags badly in a turn.
An agile one (large `sigma_a`) follows turns but is jittery when the target
goes straight.

The **Interacting Multiple Model (IMM)** filter runs several models at once
(here CV and CT) and keeps the probability μ that each one is currently right.
Every frame it:

1. **mixes** — each model's filter restarts from a blend of all filters,
   weighted by the chance the target switched behaviour since the last frame
   (`transition` matrix, default 95 % "stay");
2. **predicts and updates** each filter;
3. **re-weights** μ by how well each filter predicted the detection;
4. **reports** the μ-weighted combination.

One more practical detail: a detection is accepted into the gate if *any*
model's prediction accepts it. Gating on the combined (still mostly
straight-line) estimate would reject the first detections of a turn, and the
turn model would never get the evidence it needs to take over.

```python
import math
import numpy as np
import radarbench as orad
from radarbench.tracking import IMM, ConstantTurn, ConstantVelocity, TrackScorer, TruthPoint

def truth_at(t, v=15.0, w=0.4):
    """Straight along +x for 4 s, then a 0.4 rad/s left turn."""
    if t < 4:
        return TruthPoint("plane", -40 + v * t, 60.0, v, 0.0)
    tt = t - 4
    return TruthPoint("plane", 20 + v * math.sin(w * tt) / w, 60 + v * (1 - math.cos(w * tt)) / w,
                      v * math.cos(w * tt), v * math.sin(w * tt))

def detect(p, rng):
    """Noisy range (0.3 m), azimuth (0.5 deg) and radial velocity (0.1 m/s)."""
    r = math.hypot(p.x, p.y)
    return orad.Detection(r + rng.normal(0, 0.3), p.radial_velocity + rng.normal(0, 0.1),
                          math.degrees(math.atan2(p.x, p.y)) + rng.normal(0, 0.5), 20, 1, 0, 0)

for name, motion in [("CV  ", ConstantVelocity(0.5)),
                     ("IMM ", IMM([ConstantVelocity(0.5), ConstantTurn(0.5, 0.1)]))]:
    rng = np.random.default_rng(0)
    tracker = orad.Tracker(range_std=0.3, angle_std_deg=0.5, velocity_std=0.1, motion=motion)
    scorer = TrackScorer(max_distance=5.0)
    for k in range(100):
        t = 0.1 * k
        truth = truth_at(t)
        tracks = tracker.update([detect(truth, rng)], t)
        scorer.add(t, tracks, [truth])
    s = scorer.summary()
    print(f"{name} position rms {s['position_rmse']:.2f} m, radial-velocity rms "
          f"{s['radial_velocity_rmse']:.2f} m/s, 2-D velocity rms {s['velocity_rmse_2d']:.2f} m/s, "
          f"tracks used {s['n_tracks']}, ID switches {s['id_switches']}")
```

```text
CV   position rms 1.50 m, radial-velocity rms 0.57 m/s, 2-D velocity rms 5.56 m/s, tracks used 11, ID switches 10
IMM  position rms 0.31 m, radial-velocity rms 0.07 m/s, 2-D velocity rms 0.50 m/s, tracks used 1, ID switches 0
```

The 2.4 m/s² turn is about five times the quiet CV model's assumed
acceleration, so CV keeps losing the target and restarting it (11 tracks, 10
ID switches) and its velocity is off by 5.6 m/s. The IMM switches to its turn
model within a few frames and keeps one track, with velocity right to
0.07 m/s radially and 0.5 m/s in 2-D. (`Track.model_probs` shows the
switch; `Track.turn_rate` the estimated ω.)

## 8. Track management: birth, confirmation, death

- **Birth.** A detection that no track took starts a **tentative** track.
  (Exception: a detection just outside the gate of a track that got nothing
  this frame is far more likely to be that track's own unlucky detection —
  1 % of true detections fall outside a 99 % gate — than a new object, so it
  does not start a duplicate.)
- **Confirmation (M-of-N).** A tentative track is reported only after
  `confirm_hits` (M) detections within its first `confirm_window` (N) frames.
  A false alarm rarely lands in the same small gate again, so this rule
  filters out most of them. Defaults 3-of-5, plus deletion after 2
  consecutive misses while tentative (the old behaviour).
- **Deletion.** A confirmed track is dropped after more than `max_misses`
  consecutive frames with no detection. Until then it **coasts** on its
  prediction, with P growing — so a target that is missed for a frame or two
  keeps its ID.
- **IDs** count up and are never reused.
- **Quality.** `Track.score` is the sequential log-likelihood ratio of
  Blackman & Popoli: each hit adds `ln(Pd · N(y; 0, S) / clutter_density)` —
  how much better "a real object" explains the detection than "clutter" — and
  each miss adds `ln(1 − Pd·Pg)`. `Track.quality = 1 / (1 + e^(−score))` is the
  resulting probability that the track is real.

**How many false tracks should I expect?** If false alarms arrive at density
λ, a tentative track's gate of volume V catches at least one with probability
`1 − exp(−λV)`. Following that through the M-of-N rule gives the expected
false-track rate; `test_false_track_rate_in_clutter_matches_the_poisson_gate_prediction`
checks the tracker against it.

## 9. Radars that measure less

- **No range (CW Doppler radar, `range = nan`):** the tracker keeps a 1-D
  **Doppler track** of radial velocity only (`kind == "doppler"`). Position
  and 2-D velocity are NaN, because a CW radar simply does not contain them.
- **No angle (a single receive channel, `angle_deg = nan`, or
  `use_angle=False`):** a **range track** of `[r, v_r]` (`kind == "range"`).
  Radial velocity *is* the rate of change of range, so Doppler and range
  reinforce each other.
- A 2-D track that receives one detection without an angle still updates with
  the range and Doppler it does have.

## 10. Is the filter honest? NEES and NIS

A tracker that is precise but *claims* the wrong precision is dangerous: its
gates are too small and it loses targets. Two textbook checks:

- **NEES** (normalised estimation error squared): `eᵀ P⁻¹ e`, with `e` the true
  error. If P is honest, NEES is chi-square with 4 degrees of freedom (mean 4).
  `radarbench.tracking.nees(track, truth_state)`.
- **NIS** (normalised innovation squared): `yᵀ S⁻¹ y`, which needs no truth.
  Chi-square with 3 degrees of freedom. `Track.last_nis`.

Averaged over many Monte-Carlo runs, both must stay inside the chi-square
bounds from `chi2_interval(dof, n_runs)`. The test suite checks this for a
target that truly follows the filter's motion model. Known result: for the first
~10 frames after a track starts, NEES runs about 25 % high while the
cross-range velocity is still being learnt.

## 11. Scoring a tracker against truth

`TrackScorer` pairs tracks with true objects every frame (Hungarian algorithm,
keeping last frame's pairs while they stay valid, as in CLEAR-MOT) and reports:

| metric | meaning | good value |
|---|---|---|
| OSPA | mean distance between the track set and the truth set, with a penalty `c` per missing or extra object (Schuhmacher 2008) | 0 |
| GOSPA | like OSPA but not averaged, and splits into localisation + missed + false (Rahmathullah 2017) | 0 |
| ID switches | an object followed by a different track ID than before | 0 |
| fragmentations | an object's coverage stops and later resumes | 0 |
| track purity | share of a track's life spent on its main object | 1 |
| false tracks | tracks on a real object less than half their life | 0 |
| time to confirm | first followed minus first present | (M−1)·dt |
| position / range error | RMS, per object and per track | small |
| **radial-velocity error** | track Doppler minus true Doppler | ≲ Doppler noise |
| **2-D velocity error** | magnitude of track velocity minus true velocity | small |

Velocity is always reported. A track can sit on exactly the right spot while
its velocity is wrong — and the velocity is what predicts where the object
will be next.

Truth can be given as `CartesianTarget` (a straight-line trajectory, evaluated
at each frame's time), as the polar `Target` snapshots that
`radarbench.simulate_scene` yields (radial velocity only, so the 2-D velocity
error is NaN), or as `TruthPoint(label, x, y, vx, vy)`.

## 12. Parameter cheat sheet

| parameter | what it means physically | default |
|---|---|---|
| `sigma_a` | how hard targets accelerate, m/s² | 3.0 |
| `range_std`, `angle_std_deg`, `velocity_std` | radar measurement noise | 1.0 m, 1.5°, 0.3 m/s |
| `gate` | d² threshold (99 % of true detections) | 11.34 |
| `confirm_hits`, `confirm_window` | M-of-N confirmation | 3, 5 |
| `max_misses` | coasting frames before deletion | 3 |
| `association` | `"gnn"`, `"jpda"` or `"nn"` | `"gnn"` |
| `motion` | `"cv"`, `"ct"`, `"imm"`, a model or an `IMM` | `"cv"` |
| `pd`, `clutter_density` | detection probability, false alarms per m·rad·m/s | 0.9, 1e-3 |

## References

- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to
  Tracking and Navigation*, Wiley, 2001 (EKF and second-order EKF §10.3,
  coordinated turn §11.7, IMM §11.6, NEES/NIS §5.4, PDA/JPDA).
- S. Blackman, R. Popoli, *Design and Analysis of Modern Tracking Systems*,
  Artech House, 1999 (track score, M-of-N, GNN).
- H. A. P. Blom, Y. Bar-Shalom, "The interacting multiple model algorithm for
  systems with Markovian switching coefficients", IEEE TAC 33(8), 1988.
- T. E. Fortmann, Y. Bar-Shalom, M. Scheffe, "Sonar tracking of multiple
  targets using joint probabilistic data association", IEEE JOE 8(3), 1983.
- R. J. Fitzgerald, "Development of practical PDA logic for multitarget
  tracking by microprocessor", 1985 ("cheap JPDA").
- H. A. P. Blom, E. A. Bloem, "Probabilistic data association avoiding track
  coalescence", IEEE TAC 45(2), 2000.
- D. Schuhmacher, B.-T. Vo, B.-N. Vo, "A consistent metric for performance
  evaluation of multi-object filters", IEEE TSP 56(8), 2008 (OSPA).
- A. S. Rahmathullah, Á. F. García-Fernández, L. Svensson, "Generalized
  optimal sub-pattern assignment metric", FUSION 2017 (GOSPA).
- K. Bernardin, R. Stiefelhagen, "Evaluating multiple object tracking
  performance: the CLEAR MOT metrics", EURASIP JIVP, 2008.
- H. W. Kuhn, "The Hungarian method for the assignment problem", 1955.
