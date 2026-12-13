"""Track a crossing car and a pedestrian with a 77 GHz radar; report range AND velocity accuracy.

Run:  python examples/track_targets.py
"""

import radarforge as orad

radar = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                  sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8)
hw = orad.RadarHardware(tx_power_w=0.016, tx_gain_db=10, rx_gain_db=10, noise_figure_db=14, system_loss_db=3)

car = orad.CartesianTarget(x=-15, y=35, vx=8, vy=-2, rcs=10, label="car")            # crossing the road
person = orad.CartesianTarget(x=5, y=12, vx=-0.5, vy=1.2, rcs=1.0, label="pedestrian")
parked = orad.Target(range=22, velocity=0, angle_deg=-20, rcs=10, label="parked car")

pipe = orad.RadarPipeline(radar)
tracker = orad.Tracker(sigma_a=2.0, range_std=0.1, angle_std_deg=1.0, velocity_std=0.1)

det_scores, trk_scores, history = [], [], []
for t, raw, truth in orad.simulate_scene(radar, [car, person, parked], n_frames=40, frame_period=0.1,
                                         hardware=hw, rng=3):
    frame = pipe.process(raw)
    tracks = tracker.update(frame.detections, t)
    movers = [x for x in truth if x.label != "parked car"]
    det_scores.append(orad.match_detections(frame.detections, movers, max_range_error=1.0))
    if t > 0.5:
        trk_scores.append(orad.match_tracks(tracks, movers, max_range_error=2.0))
    history.append(frame.detections)

print(orad.report(det_scores, "Single-frame detections vs truth"))
print()
print(orad.report(trk_scores, "Confirmed tracks vs truth"))
print("\nFinal confirmed tracks (x, y, vx, vy):")
for tr in tracker.tracks:
    if tr.confirmed:
        x, y, vx, vy = tr.state
        print(f"  track {tr.id}: ({x:6.1f}, {y:6.1f}) m  ({vx:5.2f}, {vy:5.2f}) m/s")
print(f"  truth: car ({car.vx}, {car.vy}) m/s, pedestrian ({person.vx}, {person.vy}) m/s")
print("The tracker recovers full 2-D velocity although each detection measures only the radial part.")

try:
    from radarforge.plotting import plot_tracks

    ax = plot_tracks([tr for tr in tracker.tracks if tr.confirmed], detections_history=history)
    ax.figure.savefig("tracks.png", dpi=120)
    print("\nSaved tracks.png")
except ImportError:
    pass
