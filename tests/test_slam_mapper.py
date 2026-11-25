import math
import time

import numpy as np
import pytest

from track_and_physics import AckermannVehicle, LiDAR2D, RaceTrack
from slam_mapper import (
    OccupancyGridMapper,
    ParticleFilterLocalizer,
    optimize_raceline_and_speed,
)


def _map_full_racetrack(track: RaceTrack, lidar: LiDAR2D) -> OccupancyGridMapper:
    """Helper to build a full-lap occupancy map of `RaceTrack` from centerline scans."""
    mapper = OccupancyGridMapper(
        resolution_m=0.10,
        width_m=40.0,
        height_m=40.0,
        origin_xy=(-5.0, -5.0),
    )
    cl = track.cl_arr
    for i in range(len(cl)):
        px, py = float(cl[i, 0]), float(cl[i, 1])
        hdg = math.atan2(float(track.tangents[i, 1]), float(track.tangents[i, 0]))
        ranges, _, _ = lidar.scan(px, py, hdg, track, [])
        mapper.update_scan(px, py, hdg, ranges, lidar.relative_angles, max_range_m=lidar.max_range)
    return mapper


def test_occupancy_grid_coordinate_transforms_and_bounds():
    mapper = OccupancyGridMapper(resolution_m=0.10, width_m=20.0, height_m=10.0, origin_xy=(-2.0, -1.0))
    assert mapper.log_odds.shape == (100, 200)

    gx, gy = mapper.world_to_grid(0.05, 0.15)
    assert (gx, gy) == (20, 11)
    wx, wy = mapper.grid_to_world(gx, gy)
    assert wx == pytest.approx(0.05, abs=1e-9)
    assert wy == pytest.approx(0.15, abs=1e-9)
    assert mapper.world_to_grid(wx, wy) == (gx, gy)

    xs = np.array([-2.0, 0.05, 17.95, 25.0])
    ys = np.array([-1.0, 0.15, 8.95, 15.0])
    gxs, gys = mapper._world_to_grid_batch(xs, ys)
    assert gxs.tolist() == [0, 20, 199, 270]
    assert gys.tolist() == [0, 11, 99, 160]


def test_occupancy_grid_unvisited_and_max_range_rays():
    mapper = OccupancyGridMapper(resolution_m=0.10, width_m=20.0, height_m=20.0, origin_xy=(-5.0, -5.0))
    # Initially unvisited: all probabilities 0.5 and free mask empty even for thresh=0.60
    probs0 = mapper.occupancy_probabilities()
    assert np.allclose(probs0, 0.5)
    assert not np.any(mapper.extract_free_mask(thresh=0.60))

    # Single ray at max_range marks free cells along ray, NOT occupied at endpoint
    angles = np.array([0.0], dtype=np.float64)
    ranges = np.array([12.0], dtype=np.float32)
    mapper.update_scan(0.0, 0.0, 0.0, ranges, angles, max_range_m=12.0)

    probs = mapper.occupancy_probabilities()
    gx_mid, gy_mid = mapper.world_to_grid(5.0, 0.0)
    gx_end, gy_end = mapper.world_to_grid(11.95, 0.0)
    assert probs[gy_mid, gx_mid] < 0.40
    assert probs[gy_end, gx_end] < 0.50

    # Hit ray at 4.0m marks endpoint occupied, keeps behind-wall cell (5.0m) untouched,
    # and clips free cells before 4.0m (e.g. 2.0m) and hit cell (4.0m) to [l_min, l_max]
    hit_ranges = np.array([4.0], dtype=np.float32)
    for _ in range(20):
        mapper.update_scan(0.0, 0.0, 0.0, hit_ranges, angles, max_range_m=12.0)
    gx_free, gy_free = mapper.world_to_grid(2.0, 0.0)
    gx_hit, gy_hit = mapper.world_to_grid(4.0, 0.0)
    assert mapper.log_odds[gy_hit, gx_hit] == pytest.approx(mapper.l_max)
    assert mapper.log_odds[gy_free, gx_free] == pytest.approx(mapper.l_min)
    assert mapper.log_odds[gy_mid, gx_mid] == pytest.approx(mapper.l_free)
    assert mapper.occupancy_probabilities()[gy_hit, gx_hit] > 0.95


def test_occupancy_grid_maps_racetrack_walls_and_free_interior_and_speed():
    track = RaceTrack()
    lidar = LiDAR2D()
    mapper = _map_full_racetrack(track, lidar)

    probs = mapper.occupancy_probabilities()
    assert float(np.min(probs)) >= 0.0 and float(np.max(probs)) <= 1.0

    # Centerline path cells must be confident free (< 0.35)
    free_mask = mapper.extract_free_mask(thresh=0.35)
    cl = track.cl_arr
    path_probs = []
    for i in range(len(cl)):
        gx, gy = mapper.world_to_grid(float(cl[i, 0]), float(cl[i, 1]))
        path_probs.append(float(probs[gy, gx]))
        assert free_mask[gy, gx]
    assert max(path_probs) < 0.35

    # Wall segment midpoints must map to occupied cells (> 0.65)
    wall_hits = 0
    for p1, p2 in track.wall_segments:
        mx = 0.5 * (p1[0] + p2[0])
        my = 0.5 * (p1[1] + p2[1])
        gx, gy = mapper.world_to_grid(mx, my)
        # Allow 1-cell discretization tolerance around exact segment midpoint
        local_max = float(np.max(probs[max(0, gy - 1) : gy + 2, max(0, gx - 1) : gx + 2]))
        if local_max > 0.65:
            wall_hits += 1
    assert wall_hits == len(track.wall_segments)

    # Single scan speed requirement (< 5 ms per scan)
    ranges, _, _ = lidar.scan(float(cl[0, 0]), float(cl[0, 1]), 0.0, track, [])
    # Warmup once
    mapper.update_scan(float(cl[0, 0]), float(cl[0, 1]), 0.0, ranges, lidar.relative_angles, lidar.max_range)
    t0 = time.perf_counter()
    n_bench = 40
    for _ in range(n_bench):
        mapper.update_scan(float(cl[0, 0]), float(cl[0, 1]), 0.0, ranges, lidar.relative_angles, lidar.max_range)
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / n_bench
    assert avg_ms < 5.0, f"update_scan too slow: {avg_ms:.2f} ms"


def test_particle_filter_circular_mean_and_resampling():
    mapper = OccupancyGridMapper(resolution_m=0.10, width_m=20.0, height_m=20.0, origin_xy=(-5.0, -5.0))
    pf = ParticleFilterLocalizer(mapper, num_particles=100, seed=7)

    # Circular mean across +-pi wraparound
    pf.particles[:, 0] = 2.0
    pf.particles[:, 1] = 3.0
    pf.particles[:50, 2] = math.pi - 0.05
    pf.particles[50:, 2] = -math.pi + 0.05
    pf.weights.fill(1.0 / 100.0)
    mx, my, mth = pf.estimate_pose()
    assert mx == pytest.approx(2.0)
    assert my == pytest.approx(3.0)
    assert abs(abs(mth) - math.pi) < 1e-6

    # Systematic resampling triggers when n_eff < 0.65 * N and clones high-likelihood pose
    angles = np.linspace(-math.pi / 2.0, math.pi / 2.0, 36)
    ranges = np.full(36, 3.0, dtype=np.float32)
    mapper.update_scan(2.0, 2.0, 0.0, ranges, angles, max_range_m=12.0)

    pf.particles[0] = [2.0, 2.0, 0.0]
    pf.particles[1:, 0] = 9.0
    pf.particles[1:, 1] = 9.0
    pf.particles[1:, 2] = 0.0
    pf.weights.fill(1.0 / 100.0)
    pf.update(ranges, angles, max_range_m=12.0, subsample=2)
    # Weights must have reset to uniform 1/N after systematic resampling
    assert np.allclose(pf.weights, 1.0 / 100.0)
    est_x, est_y, _ = pf.estimate_pose()
    assert math.hypot(est_x - 2.0, est_y - 2.0) < 0.25


def test_particle_filter_localizes_on_racetrack_within_12_steps():
    track = RaceTrack()
    lidar = LiDAR2D()
    mapper = _map_full_racetrack(track, lidar)

    # Start entering Turn 1 / corner region so longitudinal & lateral features are visible
    start_idx = 30
    cl = track.cl_arr
    n_cl = len(cl)
    x_true = float(cl[start_idx, 0])
    y_true = float(cl[start_idx, 1])
    h_true = math.atan2(float(track.tangents[start_idx, 1]), float(track.tangents[start_idx, 0]))

    pf = ParticleFilterLocalizer(mapper, num_particles=150, seed=42)
    pf.initialize_around(x_true, y_true, h_true, std_xy=0.45, std_theta=0.20)

    dt = 0.10
    prev_x, prev_y, prev_h = x_true, y_true, h_true
    for step in range(1, 13):
        idx = (start_idx + step * 2) % n_cl
        nx_p = float(cl[idx, 0])
        ny_p = float(cl[idx, 1])
        nh_p = math.atan2(float(track.tangents[idx, 1]), float(track.tangents[idx, 0]))

        ds = math.hypot(nx_p - prev_x, ny_p - prev_y)
        dh = (nh_p - prev_h + math.pi) % (2.0 * math.pi) - math.pi
        v_mps = ds / dt
        yaw_rate = dh / dt
        prev_x, prev_y, prev_h = nx_p, ny_p, nh_p

        pf.predict(v_mps=v_mps, yaw_rate_rad_s=yaw_rate, dt=dt)
        ranges, _, _ = lidar.scan(nx_p, ny_p, nh_p, track, [])
        pf.update(ranges, lidar.relative_angles, max_range_m=lidar.max_range, subsample=18)

    est_x, est_y, est_theta = pf.estimate_pose()
    pos_err = math.hypot(est_x - prev_x, est_y - prev_y)
    ang_err = abs((est_theta - prev_h + math.pi) % (2.0 * math.pi) - math.pi)
    assert pos_err < 0.35, f"Position error too high: {pos_err:.3f} m"
    assert ang_err < 0.15, f"Heading error too high: {ang_err:.3f} rad"


def test_particle_filter_localizes_with_ackermann_and_realistic_lidar():
    track = RaceTrack()
    lidar_clean = LiDAR2D()
    mapper = _map_full_racetrack(track, lidar_clean)

    lidar_noisy = LiDAR2D(realism={"mode": "realistic"})
    rng = np.random.default_rng(123)

    start_idx = 62
    x0 = float(track.cl_arr[start_idx, 0])
    y0 = float(track.cl_arr[start_idx, 1])
    h0 = math.atan2(float(track.tangents[start_idx, 1]), float(track.tangents[start_idx, 0]))
    car = AckermannVehicle(x=x0, y=y0, heading=h0)
    car.speed = 3.5
    car.target_speed = 3.5
    car.target_steer = 0.25

    pf = ParticleFilterLocalizer(mapper, num_particles=150, seed=42)
    pf.initialize_around(x0, y0, h0, std_xy=0.45, std_theta=0.20)

    dt = 0.05
    for _ in range(12):
        prev_x, prev_y, prev_h = car.x, car.y, car.heading
        car.update(dt, track=track)
        ds = math.hypot(car.x - prev_x, car.y - prev_y)
        dh = (car.heading - prev_h + math.pi) % (2.0 * math.pi) - math.pi
        pf.predict(v_mps=ds / dt, yaw_rate_rad_s=dh / dt, dt=dt)
        ranges, _, _ = lidar_noisy.scan(car.x, car.y, car.heading, track, [], rng=rng)
        pf.update(ranges, lidar_noisy.relative_angles, max_range_m=lidar_noisy.max_range, subsample=18)

    est_x, est_y, est_theta = pf.estimate_pose()
    pos_err = math.hypot(est_x - car.x, est_y - car.y)
    ang_err = abs((est_theta - car.heading + math.pi) % (2.0 * math.pi) - math.pi)
    assert pos_err < 0.35, f"Ackermann+noisy position error too high: {pos_err:.3f} m"
    assert ang_err < 0.15, f"Ackermann+noisy heading error too high: {ang_err:.3f} rad"


def _build_tight_corner_circuit() -> np.ndarray:
    """Closed circuit with long straights, two hairpins, and a chicane."""
    pts = []
    for x in np.linspace(0.0, 12.0, 26, endpoint=False):
        pts.append((x, 0.0))
    for a in np.linspace(-math.pi / 2.0, math.pi / 2.0, 20, endpoint=False):
        pts.append((12.0 + 1.8 * math.cos(a), 1.8 + 1.8 * math.sin(a)))
    for x in np.linspace(12.0, 0.0, 26, endpoint=False):
        y = 3.6 - 1.1 * math.exp(-((x - 6.0) / 1.6) ** 2)
        pts.append((x, y))
    for a in np.linspace(math.pi / 2.0, 3.0 * math.pi / 2.0, 20, endpoint=False):
        pts.append((1.8 * math.cos(a), 1.8 + 1.8 * math.sin(a)))
    return np.asarray(pts, dtype=np.float64)


def test_optimize_raceline_and_speed_tight_circuit_and_racetrack():
    circuit = _build_tight_corner_circuit()
    half_w, margin = 1.15, 0.28
    max_off = half_w - margin
    res = optimize_raceline_and_speed(
        circuit,
        half_width_m=half_w,
        margin_m=margin,
        mu_lat=0.85,
        a_brake=5.0,
        a_accel=4.5,
        v_max=8.0,
        iters=25,
    )

    assert set(res.keys()) == {
        "offsets",
        "raceline",
        "speeds",
        "curvature",
        "orig_mean_curv",
        "opt_mean_curv",
    }
    assert res["offsets"].shape == (len(circuit),)
    assert res["raceline"].shape == circuit.shape
    assert res["speeds"].shape == (len(circuit),)
    assert res["curvature"].shape == (len(circuit),)

    assert np.all(np.abs(res["offsets"]) <= max_off + 1e-9)
    assert res["opt_mean_curv"] < res["orig_mean_curv"]
    assert np.all(res["speeds"] > 0.0)
    assert np.all(res["speeds"] <= 8.0 + 1e-9)

    # Speeds before/at tight corners must be strictly lower than straightaway speeds
    curv = res["curvature"]
    speeds = res["speeds"]
    straight_mask = curv < 0.08
    corner_idx = int(np.argmax(curv))
    before_corner_idx = (corner_idx - 2) % len(curv)
    assert np.any(straight_mask)
    max_straight_speed = float(np.max(speeds[straight_mask]))
    assert speeds[corner_idx] < max_straight_speed
    assert speeds[before_corner_idx] < max_straight_speed

    # Verify closed-loop kinematic braking and acceleration limits
    rl = res["raceline"]
    n = len(rl)
    for i in range(n):
        nxt = (i + 1) % n
        ds = float(np.linalg.norm(rl[nxt] - rl[i]))
        assert speeds[nxt] ** 2 <= speeds[i] ** 2 + 2.0 * 4.5 * ds + 1e-6
        assert speeds[i] ** 2 <= speeds[nxt] ** 2 + 2.0 * 5.0 * ds + 1e-6

    # Also test on RaceTrack centerline
    rt = RaceTrack()
    rt_res = optimize_raceline_and_speed(rt.cl_arr, half_width_m=1.15, margin_m=0.28, iters=25)
    assert rt_res["opt_mean_curv"] < rt_res["orig_mean_curv"]
    assert float(np.max(rt_res["curvature"])) < float(np.max(rt.curvatures))
    assert np.all(np.abs(rt_res["offsets"]) <= max_off + 1e-9)


def test_optimize_raceline_edge_cases():
    circuit = _build_tight_corner_circuit()
    res_zero = optimize_raceline_and_speed(circuit, half_width_m=0.5, margin_m=0.5)
    assert np.allclose(res_zero["offsets"], 0.0)
    assert np.allclose(res_zero["raceline"], circuit)

    # Orientation invariance: reversed (clockwise) centerline also reduces curvature
    res_ccw = optimize_raceline_and_speed(circuit)
    res_cw = optimize_raceline_and_speed(circuit[::-1])
    assert res_cw["opt_mean_curv"] < res_cw["orig_mean_curv"]
    assert res_cw["opt_mean_curv"] == pytest.approx(res_ccw["opt_mean_curv"], rel=1e-5)

    with pytest.raises(ValueError):
        optimize_raceline_and_speed(np.zeros((2, 2)))
