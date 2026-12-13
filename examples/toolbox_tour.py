"""A tour of the building blocks, cv2-style: call what you need, nothing more.

Run:  python examples/toolbox_tour.py
"""

import numpy as np

import radarforge as orad

print(f"{len(orad.functions())} top-level functions and classes, e.g.:")
print("  ", ", ".join(orad.functions()[:12]), "...\n")

radar = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                  n_samples=256, n_chirps=64, n_rx=8)
raw = orad.simulate_frame(radar, [orad.Target(15, 4.0, -12, snr_db=0), orad.Target(15, 4.0, -4, snr_db=0)], rng=0)

# 1. Range-Doppler map by hand, with a Taylor window in range
rd = orad.range_doppler(raw, radar, range_window=("taylor", 4, 35), static_clutter_removal=False)
power = orad.noncoherent_power(rd)
hits = orad.ca_cfar_2d(power, pfa=1e-6, n_integrated=radar.n_rx)
d, r = np.unravel_index(np.argmax(np.where(hits.mask, power, 0)), power.shape)
print(f"1. CFAR peak at {radar.range_axis()[r]:.2f} m, {radar.velocity_axis()[d]:.2f} m/s")

# 2. Two targets 8 deg apart in the same range-Doppler cell: beamforming vs MUSIC
snaps = rd[:, (d - 1) % rd.shape[1]: d + 2, r - 1: r + 2].reshape(radar.n_rx, -1).T
cov = orad.forward_backward(orad.covariance(snaps))
grid = np.arange(-40, 40.01, 0.1)
a = orad.angle.cfg_steering(radar, grid)
k = orad.estimate_n_sources(cov, len(snaps))
print(f"2. sources counted (MDL): {k}")
print("   beamforming peaks:", np.round(orad.angle.find_peaks_1d(grid, orad.bartlett_spectrum(rd[:, d, r], a), 2), 1),
      "(beam too wide to split them)")
print("   MUSIC peaks:      ", np.round(orad.angle.find_peaks_1d(grid, orad.music_spectrum(cov, a, 2), 2), 1),
      "  ESPRIT:", np.round(orad.esprit(cov, 2, radar), 1), " truth: [-12, -4]")

# 3. TDM-MIMO: 3 TX x 4 RX -> 12 virtual channels
mimo = orad.TDMMIMO(orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6,
                              sample_rate=10e6, n_samples=256, n_chirps=192, n_rx=4), n_tx=3)
res = orad.RadarPipeline(mimo, orad.PipelineSettings(static_clutter_removal=False)).process(
    orad.simulate_frame(mimo, [orad.Target(20, 5.0, 23.0, snr_db=0)], rng=1))
best = max(res.detections, key=lambda x: x.snr_db)
print(f"3. MIMO ({mimo.n_rx} virtual ch): angle {best.angle_deg:.2f} deg (truth 23), "
      f"velocity {best.velocity:.2f} m/s (truth 5)")

# 4. Velocity beyond the unambiguous limit, recovered with two chirp periods
spans = [2 * 19.47, 2 * 16.2]
measured = [float(orad.fold(31.0, s)) for s in spans]
print(f"4. folded readings {np.round(measured, 2)} -> unwrapped {orad.unwrap(measured, spans, 100)[0]:.2f} m/s (truth 31)")

# 5. Beam pattern with and without a taper
pat_u = orad.array_pattern(radar, grid)
pat_t = orad.array_pattern(radar, grid, ("chebyshev", 30))
print(f"5. peak sidelobe: uniform {pat_u[np.abs(grid) > 18].max():.1f} dB, "
      f"Chebyshev taper {pat_t[np.abs(grid) > 25].max():.1f} dB")

# 6. Link budget: how far could this radar see a pedestrian (1 m^2)?
hw = orad.RadarHardware(tx_power_w=0.016, tx_gain_db=10, rx_gain_db=10, noise_figure_db=14, system_loss_db=3)
need = orad.albersheim_snr_db(0.9, 1e-6)
print(f"6. Pd 0.9 / Pfa 1e-6 needs {need:.1f} dB; pedestrian detectable to "
      f"{orad.max_detection_range(radar, hw, 1.0, need):.0f} m (waveform max range {radar.max_range:.0f} m)")
