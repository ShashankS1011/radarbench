"""Three kinds of radar, each in a typical setting, through one shared processing chain.

  * 77 GHz FMCW      - short-range automotive-style sensor watching a street
  * 3 GHz pulsed     - S-band marine radar watching boats (LFM and Barker-13 pulses)
  * 24 GHz CW        - traffic / motion sensor (speed only, no range)

Run:  python examples/all_radars.py
"""

import warnings

import radarforge as orad

setups = {
    "77 GHz FMCW (street)": dict(
        radar=orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                        sample_rate=10e6, n_samples=256, n_chirps=128, n_rx=8),
        hw=orad.RadarHardware(tx_power_w=0.016, tx_gain_db=10, rx_gain_db=10, noise_figure_db=14,
                              system_loss_db=3),
        scene=[orad.Target(range=12, velocity=1.4, angle_deg=-10, rcs=1.0, label="pedestrian"),
               orad.Target(range=30, velocity=-11, angle_deg=5, rcs=10, label="car"),
               orad.Target(range=22, velocity=4.5, angle_deg=20, rcs=2.0, label="cyclist"),
               orad.Target(range=18, velocity=0, angle_deg=-25, rcs=10, label="parked car")]),
    "3 GHz pulsed, LFM pulse (marine)": dict(
        radar=orad.Pulsed(fc=3.05e9, pulse=orad.LFMPulse(width=10e-6, bandwidth_hz=5e6), pri=100e-6,
                          n_pulses=128, sample_rate=5e6, n_rx=8),
        hw=orad.RadarHardware(tx_power_w=20, tx_gain_db=25, rx_gain_db=25, noise_figure_db=4,
                              system_loss_db=4),
        scene=[orad.Target(range=4000, velocity=-8, angle_deg=10, rcs=10, label="small boat"),
               orad.Target(range=9000, velocity=6, angle_deg=-20, rcs=300, label="ship"),
               orad.Target(range=3000, velocity=0, angle_deg=0, rcs=100, label="buoy/rock")]),
    "3 GHz pulsed, Barker-13 (marine)": dict(
        radar=orad.Pulsed(fc=3.05e9, pulse=orad.PhaseCodedPulse(orad.barker(13), chip_width=0.2e-6),
                          pri=100e-6, n_pulses=128, sample_rate=5e6, n_rx=8),
        hw=orad.RadarHardware(tx_power_w=20, tx_gain_db=25, rx_gain_db=25, noise_figure_db=4,
                              system_loss_db=4),
        scene=[orad.Target(range=4000, velocity=-8, angle_deg=10, rcs=10, label="small boat"),
               orad.Target(range=9000, velocity=6, angle_deg=-20, rcs=300, label="ship"),
               orad.Target(range=3000, velocity=0, angle_deg=0, rcs=100, label="buoy/rock")]),
    "24 GHz CW (traffic)": dict(
        radar=orad.CWDoppler(fc=24.125e9, sample_rate=40e3, n_samples=4096, n_rx=4),
        hw=orad.RadarHardware(tx_power_w=0.02, tx_gain_db=15, rx_gain_db=15, noise_figure_db=10,
                              system_loss_db=3),
        scene=[orad.Target(range=60, velocity=-25, angle_deg=5, rcs=10, label="car"),
               orad.Target(range=30, velocity=6, angle_deg=-15, rcs=1, label="cyclist"),
               orad.Target(range=20, velocity=0, angle_deg=0, rcs=10, label="pole")]),
}

for name, s in setups.items():
    radar = s["radar"]
    print("=" * 72)
    print(name)
    print(radar.summary())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = orad.simulate_frame(radar, s["scene"], s["hw"], rng=2)
    result = orad.RadarPipeline(radar).process(raw)
    truth = [t.at(radar.dwell_time / 2) for t in s["scene"]]
    tol = 3 * radar.range_resolution if radar.measures_range else 1.0
    matches = orad.match_detections(result.detections, truth, max_range_error=tol,
                                    max_velocity_error=max(3.0, 2 * radar.velocity_resolution))
    print()
    print(orad.report([matches]))
    print(f"other detections: {len(result.detections) - sum(m.matched for m in matches)}"
          "  (range sidelobes of strong targets, or false alarms)\n")

print("Notes:")
print("- Stationary objects (parked car, buoy, pole) are missing on purpose: static-clutter")
print("  removal deletes zero-velocity returns.")
print("- CW reports speed and angle but no range (n/a).")
print("- The marine radar's coarse velocity bins (3.8 m/s) come from its short 12.8 ms dwell.")
print("- The marine radar's extra detections are range sidelobes: each sits at the speed of the")
print("  boat or ship that caused it, spread over +/- one pulse length (1.5 km for 10 us).")
print("  A short chirp (time x bandwidth = 50) has sidelobes ~30 dB down even with a Hann")
print("  taper; Barker-13's are 22 dB down. Longer pulses or better tapers lower them.")
