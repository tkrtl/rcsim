"""Phase 2 unit & live F1TENTH tests: 2D ICP scan-matching, SE(2) Pose-Graph SLAM, noisy odom."""

import math

import numpy as np
import pytest

import f1tenth_gym_runner
from slam_graph import (
    PoseGraphSLAM,
    ScanMatcher2D,
    align_trajectory_se2_ate,
    se2_compose,
    se2_relative,
)
from slam_mapper import OccupancyGridMapper, ParticleFilterLocalizer
from track_and_physics import LiDAR2D, RaceTrack


def _make_l_shaped_room(n_per_wall: int = 45) -> np.ndarray:
    """Create a 2D cornered room cloud with strong longitudinal & lateral geometry."""
    s1 = np.linspace(-3.0, 4.0, n_per_wall)
    s2 = np.linspace(-2.5, 3.5, n_per_wall)
    w_bot = np.column_stack([s1, np.full_like(s1, -2.5)])
    w_top = np.column_stack([s1, np.full_like(s1, 3.5)])
    w_left = np.column_stack([np.full_like(s2, -3.0), s2])
    w_right = np.column_stack([np.full_like(s2, 4.0), s2])
    return np.vstack([w_bot, w_top, w_left, w_right])


def test_scan_matcher_2d_recovers_rigid_transform_and_nan_safety():
    dst = _make_l_shaped_room(45)
    true_pose = (0.32, -0.21, 0.14)
    c, s = math.cos(true_pose[2]), math.sin(true_pose[2])
    # Express dst points in local frame of true_pose
    dx = dst[:, 0] - true_pose[0]
    dy = dst[:, 1] - true_pose[1]
    src = np.column_stack([c * dx + s * dy, -s * dx + c * dy])

    matcher = ScanMatcher2D()
    res = matcher.match(src, dst, init_pose=(0.0, 0.0, 0.0))
    assert res["fitness_ok"] is True
    assert res["rmse"] < 0.03
    assert res["inlier_ratio"] > 0.90
    est_x, est_y, est_th = res["pose"]
    assert est_x == pytest.approx(true_pose[0], abs=0.04)
    assert est_y == pytest.approx(true_pose[1], abs=0.04)
    assert est_th == pytest.approx(true_pose[2], abs=0.025)

    # NaN / short / empty safe fallbacks
    bad = matcher.match(np.full((25, 2), np.nan), dst, init_pose=(1.0, 2.0, 0.3))
    assert bad["fitness_ok"] is False
    assert bad["pose"] == pytest.approx((1.0, 2.0, 0.3))
    empty = matcher.match(np.zeros((0, 2)), dst, init_pose=(0.5, -0.5, 0.1))
    assert empty["fitness_ok"] is False
    assert empty["pose"] == pytest.approx((0.5, -0.5, 0.1))


def test_scan_matcher_2d_corridor_prior_prevents_longitudinal_sliding():
    # Pure featureless parallel corridor along X axis (weak longitudinal observability)
    xs = np.linspace(-8.0, 8.0, 80)
    dst = np.vstack([
        np.column_stack([xs, np.full_like(xs, -1.2)]),
        np.column_stack([xs, np.full_like(xs, 1.2)]),
    ])
    # Source shifted laterally by +0.18 m, longitudinally 0 m
    src = np.vstack([
        np.column_stack([np.linspace(-5.0, 5.0, 50), np.full(50, -1.38)]),
        np.column_stack([np.linspace(-5.0, 5.0, 50), np.full(50, 1.02)]),
    ])
    matcher = ScanMatcher2D(prior_weight_xy=0.35, prior_weight_th=1.2)
    res = matcher.match(src, dst, init_pose=(0.0, 0.0, 0.0))
    assert res["fitness_ok"] is True
    est_x, est_y, est_th = res["pose"]
    # Lateral wall error corrected, longitudinal X anchored safely near 0
    assert est_y == pytest.approx(0.18, abs=0.05)
    assert abs(est_x) < 0.15
    assert abs(est_th) < 0.03


def test_pose_graph_se2_optimizer_closes_drifted_loop():
    n = 40
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    radius = 6.0
    true_poses = [
        (radius * math.cos(a), radius * math.sin(a), a + 0.5 * math.pi)
        for a in angles
    ]
    mapper = OccupancyGridMapper(resolution_m=0.15, width_m=30.0, height_m=30.0, origin_xy=(-15.0, -15.0))
    pg = PoseGraphSLAM(mapper, init_pose=true_poses[0])

    # Build drifted chain with systematic yaw bias on each step
    drift_pose = true_poses[0]
    for i in range(n):
        pg.nodes.append(
            {
                "id": i,
                "pose": drift_pose,
                "odom_pose": drift_pose,
                "scan_pts": np.zeros((0, 2), dtype=np.float64),
                "scan_normals": np.zeros((0, 2), dtype=np.float64),
                "scan_has_normal": np.zeros(0, dtype=bool),
                "ranges": np.zeros(0, dtype=np.float32),
                "angles": np.zeros(0, dtype=np.float32),
                "travel_m": float(i),
            }
        )
        if i + 1 < n:
            rel_true = se2_relative(true_poses[i], true_poses[i + 1])
            rel_noisy = (rel_true[0], rel_true[1], rel_true[2] + 0.028)
            pg.odom_edges.append((i, i + 1, rel_noisy, (20.0, 20.0, 40.0)))
            drift_pose = se2_compose(drift_pose, rel_noisy)

    # Exact loop-closure edge connecting last node back to node 0
    rel_loop = se2_relative(true_poses[0], true_poses[-1])
    pg.loop_edges.append((0, n - 1, rel_loop, (80.0, 80.0, 160.0)))

    gt_xy = np.array([[p[0], p[1]] for p in true_poses], dtype=np.float64)
    ate_before = align_trajectory_se2_ate(pg.get_trajectory_xy(), gt_xy)

    stats = pg.optimize_pose_graph(max_iters=25)
    assert stats["ok"] is True
    assert stats["final_cost"] < stats["initial_cost"]

    ate_after = align_trajectory_se2_ate(pg.get_trajectory_xy(), gt_xy)
    assert ate_after < 0.35 * ate_before
    assert ate_after < 0.6


def test_pose_graph_slam_full_lap_noisy_odometry_and_amcl_on_racetrack():
    track = RaceTrack()
    lidar = LiDAR2D()
    cl = track.cl_arr
    n = len(cl)
    rng = np.random.default_rng(123)

    mapper = OccupancyGridMapper(resolution_m=0.12, width_m=40.0, height_m=40.0, origin_xy=(-20.0, -20.0))
    pg = PoseGraphSLAM(mapper, init_pose=(0.0, 0.0, 0.0))
    gt_kf_xy = []
    dt = 0.08
    prev_x, prev_y = float(cl[0, 0]), float(cl[0, 1])
    prev_th = math.atan2(float(track.tangents[0, 1]), float(track.tangents[0, 0]))

    for i in range(n):
        px, py = float(cl[i, 0]), float(cl[i, 1])
        hdg = math.atan2(float(track.tangents[i, 1]), float(track.tangents[i, 0]))
        ds = math.hypot(px - prev_x, py - prev_y)
        dth = (hdg - prev_th + math.pi) % (2.0 * math.pi) - math.pi
        v_true = ds / dt if i > 0 else 0.0
        yr_true = dth / dt if i > 0 else 0.0
        v_noisy = v_true + float(rng.normal(0.0, 0.05))
        yr_noisy = yr_true + 0.035 + float(rng.normal(0.0, 0.015))
        prev_x, prev_y, prev_th = px, py, hdg

        ranges, _, _ = lidar.scan(px, py, hdg, track, [])
        prev_n = len(pg.nodes)
        pg.step(v_noisy, yr_noisy, dt, ranges, lidar.relative_angles, max_range_m=lidar.max_range)
        if len(pg.nodes) > prev_n:
            gt_kf_xy.append((px, py))

    # Add one final scan back at start line to close the lap
    r_end, _, _ = lidar.scan(float(cl[0, 0]), float(cl[0, 1]), math.atan2(float(track.tangents[0, 1]), float(track.tangents[0, 0])), track, [])
    prev_n = len(pg.nodes)
    pg.step(0.0, 0.0, 0.01, r_end, lidar.relative_angles, max_range_m=lidar.max_range)
    if len(pg.nodes) > prev_n:
        gt_kf_xy.append((float(cl[0, 0]), float(cl[0, 1])))

    stats = pg.finalize_loop_closure_and_rebuild(max_range_m=lidar.max_range)
    gt_arr = np.asarray(gt_kf_xy, dtype=np.float64)
    odom_ate = align_trajectory_se2_ate(pg.get_odom_trajectory_xy(), gt_arr)
    slam_ate = align_trajectory_se2_ate(pg.get_trajectory_xy(), gt_arr)

    assert stats["keyframes"] >= 20
    assert stats["icp_accepted"] >= 10
    assert slam_ate < odom_ate
    assert slam_ate < 0.80

    # AMCL initializes and tracks cleanly on rebuilt occupancy grid
    pf = ParticleFilterLocalizer(mapper, num_particles=150, seed=42)
    pf.initialize_around(*pg.current_pose, std_xy=0.20, std_theta=0.06)
    pf.update(r_end, lidar.relative_angles, max_range_m=lidar.max_range, subsample=12)
    ex, ey, eth = pf.estimate_pose()
    assert all(math.isfinite(v) for v in (ex, ey, eth))
    assert math.hypot(ex - pg.current_pose[0], ey - pg.current_pose[1]) < 1.0


def test_f1tenth_runner_cli_accepts_icp_slam_and_odom_noise_flags(monkeypatch):
    captured = {}

    def _fake_run(**kwargs):
        captured.update(kwargs)
        return {
            "ok": True,
            "map": kwargs["map_name"],
            "laps_completed": kwargs["target_laps"],
            "target_laps": kwargs["target_laps"],
            "collisions": 0,
            "best_lap_sec": 38.0,
            "avg_speed_mps": 6.5,
            "wall_time_sec": 0.1,
            "icp_slam": True,
        }

    monkeypatch.setattr(f1tenth_gym_runner, "run_f1tenth_race", _fake_run)
    rc = f1tenth_gym_runner.main(
        [
            "--map", "Spielberg",
            "--headless",
            "--slam-racing",
            "--icp-slam",
            "--odom-v-noise", "0.06",
            "--odom-yaw-noise", "0.02",
            "--odom-yaw-bias", "0.012",
            "--json",
        ]
    )
    assert rc == 0
    assert captured["use_icp_slam"] is True
    assert captured["odom_v_noise_std"] == pytest.approx(0.06)
    assert captured["odom_yaw_noise_std"] == pytest.approx(0.02)
    assert captured["odom_yaw_bias_rps"] == pytest.approx(0.012)


@pytest.mark.slow
def test_f1tenth_live_noisy_odom_icp_slam_loop_closure_and_lap2_racing():
    pytest.importorskip("f1tenth_gym")
    rep = f1tenth_gym_runner.run_f1tenth_race(
        map_name="Spielberg",
        rivals=0,
        target_laps=2,
        max_speed=11.5,
        headless=True,
        seed=42,
        verbose=False,
        slam_racing=True,
        use_icp_slam=True,
        odom_v_noise_std=0.06,
        odom_yaw_noise_std=0.02,
        odom_yaw_bias_rps=0.012,
        race_profile="championship",
        controller="map",
    )
    print(f"\n[Phase2 Live ICP-SLAM Spielberg] {rep}")
    assert rep["ok"] is True
    assert rep["collisions"] == 0
    assert rep["laps_completed"] >= 2
    assert rep["icp_slam"] is True
    icp_info = rep["slam_info"]["icp_slam"]
    assert icp_info["loop_closures"] >= 1
    assert icp_info["slam_ate_rmse_m"] < icp_info["odom_ate_rmse_m"]
    assert icp_info["slam_ate_rmse_m"] < 1.2
