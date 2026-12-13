"""3-D point cloud of a street from a 77 GHz radar on a 3 m pole: accumulate, cluster, export.

The 8 x 4 receive grid measures elevation as well as azimuth, so every
detection becomes a point in 3-D. Objects on the road sit about 3 m below the
radar (negative z).

Run:  python examples/point_cloud_3d.py
"""

import radarforge as orad
from radarforge.pointcloud import PointCloud, PointCloudAccumulator

lam = orad.C / 77e9
radar = orad.FMCW(fc=77e9, bandwidth=1.2e9, chirp_duration=40e-6, idle_time=10e-6, sample_rate=10e6,
                  n_samples=256, n_chirps=128, n_rx=32,
                  rx_positions=orad.ura(n_h=8, n_v=4, spacing_h=lam / 2))  # 2-D grid -> elevation
hw = orad.RadarHardware(tx_power_w=0.016, tx_gain_db=10, rx_gain_db=10, noise_figure_db=14, system_loss_db=3)
print(radar.summary(), "\n")

# A car approaching (four corners of a 4.5 x 1.8 m body) and a pedestrian walking away.
car = [orad.CartesianTarget(x=-2 + dx, y=30 + dy, z=-2.5, vx=0, vy=-10, rcs=5, label="car")
       for dx, dy in [(0, 0), (0, 4.5), (1.8, 0), (1.8, 4.5)]]
person = [orad.CartesianTarget(x=4, y=12, z=z, vx=0.3, vy=1.3, rcs=0.5, label="pedestrian")
          for z in (-1.4, -2.2)]  # torso and legs

pipe = orad.RadarPipeline(radar)
acc = PointCloudAccumulator(n_frames=3)  # keep the last 3 frames
for k, (t, raw, truth) in enumerate(orad.simulate_scene(radar, car + person, n_frames=6,
                                                        frame_period=0.05, hardware=hw, rng=1)):
    cloud = acc.push(PointCloud.from_frame(pipe.process(raw), t, frame=k))

print(f"{len(cloud)} points in the last 3 frames")
labels = cloud.cluster(eps=5.0, min_samples=2, velocity_weight=1.0)  # position + velocity; a car is ~4.5 m long
for c in cloud.clusters(labels):
    x, y, z = c.centroid
    print(f"cluster {c.label}: {c.n_points:2d} pts  centroid ({x:5.1f}, {y:5.1f}, {z:5.1f}) m  "
          f"v {c.velocity:6.2f} m/s  size {c.extent.round(1)} m")
print(f"truth now: car centre ({-2 + 0.9:.1f}, {30 + 2.25 - 10 * t:.1f}, -2.5), "
      f"pedestrian ({4 + 0.3 * t:.1f}, {12 + 1.3 * t:.1f}, -1.8)")

cloud.to_pcd("cloud.pcd")  # opens in PCL, Open3D, CloudCompare, ROS tools
cloud.to_csv("cloud.csv")
print("\nWrote cloud.pcd and cloud.csv")

try:
    from radarforge.plotting import plot_pointcloud

    ax = plot_pointcloud(cloud, labels=labels)
    ax.figure.savefig("pointcloud.png", dpi=120)
    print("Saved pointcloud.png")
except ImportError:
    pass
