import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import f1tenth_gym_runner
from telemetry_recorder import load_telemetry_log, summarize_telemetry_log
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
    limit_ms = 15.0 if os.environ.get("CI") else 5.0
    assert avg_ms < limit_ms, f"update_scan too slow: {avg_ms:.2f} ms (limit {limit_ms:.1f} ms)"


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


def test_occupancy_grid_version_increments_on_mutation():
    mapper = OccupancyGridMapper(resolution_m=0.10, width_m=20.0, height_m=20.0, origin_xy=(-5.0, -5.0))
    assert mapper._version == 0
    assert mapper.version == 0

    # Empty or all-NaN scans must not mutate map or advance version
    mapper.update_scan(0.0, 0.0, 0.0, np.array([], dtype=np.float32), np.array([], dtype=np.float64))
    mapper.update_scan(0.0, 0.0, 0.0, np.array([np.nan], dtype=np.float32), np.array([0.0], dtype=np.float64))
    assert mapper._version == 0
    assert mapper.version == 0

    angles = np.linspace(-math.pi / 4.0, math.pi / 4.0, 9)
    ranges = np.full(9, 3.0, dtype=np.float32)
    mapper.update_scan(0.0, 0.0, 0.0, ranges, angles, max_range_m=12.0)
    assert mapper._version == 1
    assert mapper.version == 1

    mapper.update_scan(0.0, 0.0, 0.0, ranges, angles, max_range_m=12.0)
    assert mapper._version == 2
    assert mapper.version == 2

    mapper.reset()
    assert mapper._version == 3
    assert mapper.version == 3
    assert np.allclose(mapper.log_odds, 0.0)
    assert not np.any(mapper.visited)


def test_particle_filter_likelihood_cache_hit_miss_and_numerical_parity():
    track = RaceTrack()
    lidar = LiDAR2D()
    mapper = _map_full_racetrack(track, lidar)

    cl = track.cl_arr
    start_idx = 30
    x0, y0 = float(cl[start_idx, 0]), float(cl[start_idx, 1])
    h0 = math.atan2(float(track.tangents[start_idx, 1]), float(track.tangents[start_idx, 0]))

    pf_cached = ParticleFilterLocalizer(mapper, num_particles=150, seed=42)
    pf_uncached = ParticleFilterLocalizer(mapper, num_particles=150, seed=42)
    pf_cached.initialize_around(x0, y0, h0, std_xy=0.40, std_theta=0.15)
    pf_uncached.initialize_around(x0, y0, h0, std_xy=0.40, std_theta=0.15)

    build_calls = 0
    orig_build = ParticleFilterLocalizer._build_likelihood_field

    def _counting_build(probs):
        nonlocal build_calls
        build_calls += 1
        return orig_build(probs)

    pf_cached._build_likelihood_field = _counting_build

    dt = 0.10
    prev_x, prev_y, prev_h = x0, y0, h0
    for step in range(1, 7):
        idx = (start_idx + step * 2) % len(cl)
        nx_p, ny_p = float(cl[idx, 0]), float(cl[idx, 1])
        nh_p = math.atan2(float(track.tangents[idx, 1]), float(track.tangents[idx, 0]))
        ds = math.hypot(nx_p - prev_x, ny_p - prev_y)
        dh = (nh_p - prev_h + math.pi) % (2.0 * math.pi) - math.pi
        prev_x, prev_y, prev_h = nx_p, ny_p, nh_p

        pf_cached.predict(v_mps=ds / dt, yaw_rate_rad_s=dh / dt, dt=dt)
        pf_uncached.predict(v_mps=ds / dt, yaw_rate_rad_s=dh / dt, dt=dt)
        ranges, _, _ = lidar.scan(nx_p, ny_p, nh_p, track, [])

        # Force fresh rebuild on reference localizer every step
        pf_uncached._likelihood_cache_key = None
        pf_cached.update(ranges, lidar.relative_angles, max_range_m=lidar.max_range, subsample=18)
        pf_uncached.update(ranges, lidar.relative_angles, max_range_m=lidar.max_range, subsample=18)

        assert np.array_equal(pf_cached.particles, pf_uncached.particles)
        assert np.array_equal(pf_cached.weights, pf_uncached.weights)
        assert pf_cached.estimate_pose() == pf_uncached.estimate_pose()

    assert build_calls == 1
    assert pf_cached._cache_misses == 1
    assert pf_cached._cache_hits == 5

    # Mutate map -> version advances -> cache miss and exact parity preserved
    ranges_mut, _, _ = lidar.scan(prev_x, prev_y, prev_h, track, [])
    ver_before = mapper.version
    mapper.update_scan(prev_x, prev_y, prev_h, ranges_mut, lidar.relative_angles, max_range_m=lidar.max_range)
    assert mapper.version == ver_before + 1

    pf_uncached._likelihood_cache_key = None
    pf_cached.update(ranges_mut, lidar.relative_angles, max_range_m=lidar.max_range, subsample=18)
    pf_uncached.update(ranges_mut, lidar.relative_angles, max_range_m=lidar.max_range, subsample=18)

    assert build_calls == 2
    assert pf_cached._cache_misses == 2
    assert np.array_equal(pf_cached.particles, pf_uncached.particles)
    assert np.array_equal(pf_cached.weights, pf_uncached.weights)
    assert pf_cached.estimate_pose() == pf_uncached.estimate_pose()


def test_particle_filter_cached_update_latency_150_particles_1080_rays():
    track = RaceTrack()
    lidar = LiDAR2D()
    mapper = _map_full_racetrack(track, lidar)

    cl = track.cl_arr
    x0, y0 = float(cl[30, 0]), float(cl[30, 1])
    h0 = math.atan2(float(track.tangents[30, 1]), float(track.tangents[30, 0]))
    ranges_base, _, _ = lidar.scan(x0, y0, h0, track, [])

    angles_1080 = np.linspace(float(lidar.relative_angles[0]), float(lidar.relative_angles[-1]), 1080, dtype=np.float64)
    ranges_1080 = np.interp(angles_1080, lidar.relative_angles, ranges_base)

    pf = ParticleFilterLocalizer(mapper, num_particles=150, seed=42)
    pf.initialize_around(x0, y0, h0, std_xy=0.30, std_theta=0.10)

    # Warmup builds cached likelihood field once
    pf.update(ranges_1080, angles_1080, max_range_m=lidar.max_range, subsample=18)
    assert pf._cache_misses == 1

    n_bench = 50
    t0 = time.perf_counter()
    for _ in range(n_bench):
        pf.update(ranges_1080, angles_1080, max_range_m=lidar.max_range, subsample=18)
    mean_ms = ((time.perf_counter() - t0) * 1000.0) / n_bench
    assert pf._cache_hits == n_bench
    limit_ms = 8.0 if os.environ.get("CI") else 2.5
    assert mean_ms < limit_ms, f"Cached ParticleFilterLocalizer.update() too slow: {mean_ms:.3f} ms (limit {limit_ms:.1f} ms)"


def test_f1tenth_runner_cli_parsing_slam_and_telemetry(monkeypatch, tmp_path: Path):
    captured = {}

    def _fake_run_f1tenth_race(**kwargs):
        captured.update(kwargs)
        return {
            "ok": True,
            "map": kwargs.get("map_name", "Spielberg"),
            "rivals": kwargs.get("rivals", 0),
            "target_laps": kwargs.get("target_laps", 2),
            "laps_completed": kwargs.get("target_laps", 2),
            "lap_times_sec": [58.0, 54.0],
            "best_lap_sec": 54.0,
            "collisions": 0,
            "steps": 11200,
            "sim_time_sec": 112.0,
            "avg_speed_mps": 5.8,
            "max_speed_mps": 6.5,
            "wall_time_sec": 1.0,
            "headless": True,
            "slam_racing": bool(kwargs.get("slam_racing", False)),
        }

    monkeypatch.setattr(f1tenth_gym_runner, "run_f1tenth_race", _fake_run_f1tenth_race)

    telem_out = str(tmp_path / "logs" / "f1tenth.jsonl")
    rc = f1tenth_gym_runner.main(
        [
            "--map",
            "Spielberg",
            "--laps",
            "2",
            "--headless",
            "--slam-racing",
            "--record-telemetry",
            telem_out,
            "--json",
        ]
    )
    assert rc == 0
    assert captured["map_name"] == "Spielberg"
    assert captured["target_laps"] == 2
    assert captured["headless"] is True
    assert captured["slam_racing"] is True
    assert captured["record_telemetry"] == telem_out

    captured.clear()
    rc_default = f1tenth_gym_runner.main(["--headless", "--json"])
    assert rc_default == 0
    assert captured["slam_racing"] is False
    assert captured["record_telemetry"] is None


def test_extract_closed_centerline_and_raceline_from_trajectory():
    track = RaceTrack()
    lidar = LiDAR2D()
    mapper = _map_full_racetrack(track, lidar)

    cl = np.asarray(track.cl_arr, dtype=np.float64)
    tangents = np.asarray(track.tangents, dtype=np.float64)
    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
    perturbed = cl + 0.22 * normals

    extracted_cl, half_w = f1tenth_gym_runner._extract_closed_centerline_from_trajectory(
        perturbed, mapper, max_points=120
    )
    assert extracted_cl.ndim == 2 and extracted_cl.shape[1] == 2
    assert len(extracted_cl) >= 32
    assert 0.80 <= half_w <= 2.50

    opt = optimize_raceline_and_speed(
        extracted_cl,
        half_width_m=half_w,
        margin_m=0.38,
        mu_lat=0.85,
        a_brake=5.0,
        a_accel=4.5,
        v_max=6.5,
        iters=25,
    )
    assert float(opt["opt_mean_curv"]) < float(opt["orig_mean_curv"])
    assert np.all(opt["speeds"] > 0.0)


def test_f1tenth_runner_slam_racing_and_telemetry_integration(monkeypatch, tmp_path: Path):
    fallback_mapper = f1tenth_gym_runner._create_slam_mapper(SimpleNamespace(track=None), 1.0, 2.0)
    assert fallback_mapper.width_m == pytest.approx(160.0)
    assert fallback_mapper.origin_xy == pytest.approx((-79.0, -78.0))

    track = RaceTrack()
    lidar = LiDAR2D()

    class _FakeF1TenthEnv:
        def __init__(self):
            self.params = {
                "s_min": -0.4189,
                "s_max": 0.4189,
                "v_min": -5.0,
                "v_max": 10.0,
                "lf": 0.15875,
                "lr": 0.17145,
            }
            self.track = SimpleNamespace(
                raceline=None,
                centerline=None,
                spec=SimpleNamespace(resolution=0.10, origin=(-2.0, -2.0)),
                occupancy_map=np.empty((160, 320), dtype=np.uint8),
            )
            self.sim = SimpleNamespace(
                agents=[
                    SimpleNamespace(
                        scan_simulator=SimpleNamespace(
                            fov=float(lidar.fov_rad),
                            max_range=float(lidar.max_range),
                        )
                    )
                ]
            )
            self.unwrapped = self
            self.lap_counts = [0]
            self.lap_times = [0.0]
            self.current_time = 0.0
            self.car = None
            self._prev_idx = 0
            self._crossed_half = False
            self.closed = False

        def _make_obs(self):
            ranges, _, _ = lidar.scan(self.car.x, self.car.y, self.car.heading, track, [])
            return {
                "scans": [ranges],
                "poses_x": np.array([self.car.x], dtype=np.float32),
                "poses_y": np.array([self.car.y], dtype=np.float32),
                "poses_theta": np.array([self.car.heading], dtype=np.float32),
                "linear_vels_x": np.array([self.car.speed], dtype=np.float32),
                "ang_vels_z": np.array([self.car.yaw_rate_rps], dtype=np.float32),
                "lap_counts": np.array(self.lap_counts, dtype=np.float32),
                "lap_times": np.array(self.lap_times, dtype=np.float32),
                "collisions": np.array([1.0 if self.car.collided else 0.0], dtype=np.float32),
            }

        def reset(self, seed=None):
            x0, y0 = float(track.cl_arr[0, 0]), float(track.cl_arr[0, 1])
            h0 = math.atan2(float(track.tangents[0, 1]), float(track.tangents[0, 0]))
            self.car = AckermannVehicle(x=x0, y=y0, heading=h0)
            self.lap_counts = [0]
            self.lap_times = [0.0]
            self.current_time = 0.0
            self._prev_idx = 0
            self._crossed_half = False
            return self._make_obs(), {}

        def step(self, actions):
            dt = 0.01
            self.car.target_steer = float(actions[0, 0])
            self.car.target_speed = float(actions[0, 1])
            self.car.update(dt, track=track)
            self.current_time += dt

            info = track.get_closest_centerline_info(
                self.car.x, self.car.y, lookahead_m=1.5, car_heading=self.car.heading
            )
            idx = int(info["closest_idx"])
            n_cl = len(track.cl_arr)
            if idx > n_cl // 2:
                self._crossed_half = True
            if self._crossed_half and self._prev_idx > (n_cl * 3) // 4 and idx < n_cl // 4:
                self.lap_counts[0] += 1
                self.lap_times[0] = self.current_time
                self._crossed_half = False
            self._prev_idx = idx

            obs = self._make_obs()
            done = bool(self.car.collided or self.lap_counts[0] >= 2)
            return obs, dt, done, False, {}

        def close(self):
            self.closed = True

    fake_env = _FakeF1TenthEnv()
    monkeypatch.setitem(sys.modules, "f1tenth_gym", SimpleNamespace())
    monkeypatch.setattr(f1tenth_gym_runner, "gym", SimpleNamespace(make=lambda *a, **kw: fake_env))
    monkeypatch.setattr(f1tenth_gym_runner, "_ensure_f1tenth_map_compat", lambda *a, **kw: None)

    telem_path = tmp_path / "slam_race_telemetry.jsonl"
    report = f1tenth_gym_runner.run_f1tenth_race(
        map_name="Spielberg",
        rivals=0,
        target_laps=2,
        max_steps=4000,
        max_speed=5.5,
        headless=True,
        seed=42,
        verbose=False,
        slam_racing=True,
        record_telemetry=str(telem_path),
    )

    assert fake_env.closed is True
    assert report["ok"] is True
    assert report["slam_racing"] is True
    assert report["laps_completed"] == 2
    assert len(report["lap_times_sec"]) == 2
    assert report["collisions"] == 0
    assert "slam_info" in report
    assert report["slam_info"]["opt_mean_curv"] < report["slam_info"]["orig_mean_curv"]
    assert report["telemetry_records"] == report["steps"]
    assert telem_path.exists()

    records = load_telemetry_log(telem_path)
    assert len(records) == report["steps"]
    phases = {rec["extra"]["slam_phase"] for rec in records}
    assert phases == {1, 2}
    assert any("pf_x" in rec["extra"] and "pf_y" in rec["extra"] for rec in records if rec["extra"]["slam_phase"] == 2)
    summary = summarize_telemetry_log(records)
    assert summary["count"] == report["steps"]
    assert summary["avg_speed_mps"] > 1.0


def test_f1tenth_runner_closes_telemetry_recorder_on_error(monkeypatch, tmp_path: Path):
    closed_flags = []
    orig_cls = f1tenth_gym_runner.TelemetryRecorder

    class _TrackedRecorder(orig_cls):
        def close(self) -> None:
            closed_flags.append(self._closed)
            super().close()

    class _ExplodingEnv:
        def __init__(self):
            self.params = {"s_min": -0.4189, "s_max": 0.4189, "v_min": -5.0, "v_max": 10.0}
            self.track = None
            self.sim = SimpleNamespace(
                agents=[SimpleNamespace(scan_simulator=SimpleNamespace(fov=4.7, max_range=12.0))]
            )
            self.unwrapped = self
            self.closed = False

        def reset(self, seed=None):
            return {
                "scans": [np.full(270, 5.0, dtype=np.float32)],
                "poses_x": np.array([0.0], dtype=np.float32),
                "poses_y": np.array([0.0], dtype=np.float32),
                "poses_theta": np.array([0.0], dtype=np.float32),
                "linear_vels_x": np.array([1.0], dtype=np.float32),
                "ang_vels_z": np.array([0.0], dtype=np.float32),
                "lap_counts": np.array([0.0], dtype=np.float32),
                "lap_times": np.array([0.0], dtype=np.float32),
                "collisions": np.array([0.0], dtype=np.float32),
            }, {}

        def step(self, actions):
            raise RuntimeError("injected step failure")

        def close(self):
            self.closed = True

    fake_env = _ExplodingEnv()
    monkeypatch.setattr(f1tenth_gym_runner, "TelemetryRecorder", _TrackedRecorder)
    monkeypatch.setitem(sys.modules, "f1tenth_gym", SimpleNamespace())
    monkeypatch.setattr(f1tenth_gym_runner, "gym", SimpleNamespace(make=lambda *a, **kw: fake_env))
    monkeypatch.setattr(f1tenth_gym_runner, "_ensure_f1tenth_map_compat", lambda *a, **kw: None)

    telem_path = tmp_path / "err_telemetry.jsonl"
    with pytest.raises(RuntimeError, match="injected step failure"):
        f1tenth_gym_runner.run_f1tenth_race(
            map_name="Spielberg",
            target_laps=1,
            headless=True,
            verbose=False,
            record_telemetry=str(telem_path),
        )

    assert fake_env.closed is True
    assert closed_flags == [False]
    assert len(load_telemetry_log(telem_path)) == 1


def test_deskew_lidar_scan_recovers_straight_wall_under_turn():
    from slam_mapper import OccupancyGridMapper, deskew_lidar_scan

    # True wall at x_mid = 3.0 m in scan-midpoint frame; robot moving at vx=4.0 m/s, yr=1.2 rad/s
    n_rays = 121
    dur = 0.08
    vx = 4.0
    yr = 1.2
    tau = np.linspace(-0.5, 0.5, n_rays) * dur
    mid_angles = np.linspace(-0.6, 0.6, n_rays)

    # Generate distorted measurements acquired from each beam's moving pose
    skewed_r = np.empty(n_rays, dtype=np.float64)
    skewed_a = np.empty(n_rays, dtype=np.float64)
    for i in range(n_rays):
        t = tau[i]
        dth = yr * t
        dx = vx * t * math.cos(0.5 * dth)
        dy = vx * t * math.sin(0.5 * dth)
        wx = 3.0
        wy = 3.0 * math.tan(mid_angles[i])
        rx = (wx - dx) * math.cos(dth) + (wy - dy) * math.sin(dth)
        ry = -(wx - dx) * math.sin(dth) + (wy - dy) * math.cos(dth)
        skewed_r[i] = math.hypot(rx, ry)
        skewed_a[i] = math.atan2(ry, rx)

    raw_x = skewed_r * np.cos(skewed_a)
    raw_std = float(np.std(raw_x))

    # Deskewing uses linspace(-0.5, 0.5, n_rays)*dur matching tau above
    dr, da = deskew_lidar_scan(skewed_r, skewed_a, vx_mps=vx, yaw_rate_rad_s=yr, scan_duration_sec=dur)
    deskewed_x = dr * np.cos(da)
    deskewed_std = float(np.std(deskewed_x))
    assert deskewed_std < 0.02 * raw_std
    assert np.allclose(deskewed_x, 3.0, atol=0.015)

    # Invalid/max-range beams remain untouched
    r_inv = np.array([12.0, 2.0, float("nan")], dtype=np.float64)
    a_inv = np.array([-0.2, 0.0, 0.2], dtype=np.float64)
    dr_inv, _ = deskew_lidar_scan(r_inv, a_inv, vx_mps=4.0, yaw_rate_rad_s=1.0, scan_duration_sec=0.05)
    assert dr_inv[0] == 12.0 and math.isnan(dr_inv[2])

    # OccupancyGridMapper.update_scan accepts deskew kwargs cleanly
    mapper = OccupancyGridMapper(resolution_m=0.10, width_m=12.0, height_m=12.0, origin_xy=(-2.0, -6.0))
    mapper.update_scan(0.0, 0.0, 0.0, skewed_r, skewed_a, max_range_m=12.0, vx_mps=vx, yaw_rate_rad_s=yr, scan_duration_sec=dur)
    assert mapper.version > 0
