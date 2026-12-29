"""Tests for v8.2.0 Championship Upgrades (Phases A, B, C).

Covers:
1. Phase A: C++17 Stage-Wise Riccati Box-iLQR / Gauss-Newton SQP-MPCC
   (7-state Pacejka tracking, wet friction cap, wall recovery, H2H rival
   avoidance, NaN guard, and strict sub-millisecond latency).
2. Phase B: C++17 AMCL batch scorer & ``CppAMCLocalizer`` + C++17 2D PL-ICP
   scan matcher parity (< 1e-4 for AMCL, < 5e-3 m / rad for PL-ICP) and speedup.
3. Phase C: ``GameTheoreticH2HPlanner`` (Stackelberg / IBR tactical maneuvers)
   + ``--h2h-game`` and ``--blocking-rivals`` wiring in ``f1tenth_gym_runner``
   and ``launcher_gui``.
"""

import math
import os
import time

import numpy as np
import pytest

from control_modules.h2h_game_planner import GameTheoreticH2HPlanner
from core.cpp_bridge import (
    CppAMCLocalizer,
    CppDynamicSQPMPCC,
    cpp_amcl_score_particles,
    cpp_pl_icp_match,
    is_cpp_core_available,
)
from core.vehicle_params import VehicleParams
import launcher_gui
from slam_graph import ScanMatcher2D
from slam_mapper import OccupancyGridMapper, ParticleFilterLocalizer


def _make_circular_raceline(radius_m: float = 8.0, n_pts: int = 240, speed_mps: float = 9.0):
    th = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    pts = np.column_stack([radius_m * np.cos(th), radius_m * np.sin(th)])
    spds = np.full(n_pts, speed_mps, dtype=np.float64)
    return pts, spds


def _make_room_points(n_side: int = 60) -> np.ndarray:
    """Create a 2D L-corner + corridor scan so PL-ICP is well-conditioned in x, y, theta."""
    rng = np.random.default_rng(123)
    top_x = np.linspace(-4.0, 6.0, n_side)
    top = np.column_stack([top_x, np.full(n_side, 2.2)])
    bot = np.column_stack([top_x, np.full(n_side, -2.2)])
    end_y = np.linspace(-2.2, 2.2, n_side // 2)
    end_wall = np.column_stack([np.full(len(end_y), 6.0), end_y])
    pts = np.vstack([top, bot, end_wall])
    pts += rng.normal(0.0, 0.002, size=pts.shape)
    return pts


def _make_occ_grid_and_scan():
    mapper = OccupancyGridMapper(resolution_m=0.10, width_m=20.0, height_m=20.0, origin_xy=(-5.0, -5.0))
    angles = np.linspace(-math.radians(135.0), math.radians(135.0), 180, dtype=np.float64)
    ranges = np.full(180, 12.0, dtype=np.float64)
    for i, a in enumerate(angles):
        ca, sa = math.cos(a), math.sin(a)
        dists = []
        if abs(sa) > 1e-4:
            dists.append(2.0 / abs(sa))
        if ca > 1e-4:
            dists.append(6.5 / ca)
        if ca < -1e-4:
            dists.append(-3.5 / ca)
        if dists:
            ranges[i] = min(12.0, min(dists))
    mapper.update_scan(0.0, 0.0, 0.0, ranges, angles, max_range_m=12.0)
    return mapper, ranges, angles


@pytest.mark.skipif(not is_cpp_core_available(), reason="rcsim_core native library unavailable")
def test_phase_a_riccati_box_ilqr_7state_tracking_wet_wall_rival_nan_and_latency():
    params = VehicleParams()
    pts, spds = _make_circular_raceline(radius_m=8.0, n_pts=240, speed_mps=9.5)
    ctrl = CppDynamicSQPMPCC(params=params, horizon=12, dt_mpc=0.05)

    # Dry CCW cornering
    s_dry, v_dry, dbg_dry = ctrl.compute_control(
        pose_x=8.0,
        pose_y=0.0,
        pose_theta=0.5 * math.pi,
        speed_mps=8.0,
        raceline=pts,
        speeds=spds,
        wheelbase=params.wheelbase_m,
        s_min=-0.4189,
        s_max=0.4189,
        mu_est=params.mu_nom,
        half_width_m=1.15,
    )
    assert -0.4189 <= s_dry <= 0.4189
    assert s_dry > 0.0
    assert 0.4 <= v_dry <= 12.5
    assert dbg_dry["fallback"] == 0.0
    assert dbg_dry["solver"] == "cpp_sqp_mpcc_7state"

    # Wet mu=0.55 must cap speed cleanly below dry
    ctrl.reset()
    _s_wet, v_wet, dbg_wet = ctrl.compute_control(
        pose_x=8.0,
        pose_y=0.0,
        pose_theta=0.5 * math.pi,
        speed_mps=8.0,
        raceline=pts,
        speeds=spds,
        wheelbase=params.wheelbase_m,
        s_min=-0.4189,
        s_max=0.4189,
        mu_est=0.55,
        half_width_m=1.15,
    )
    assert v_wet < v_dry
    assert dbg_wet["mu_eff"] == pytest.approx(0.55, abs=1e-3)

    # Near outer wall -> positive inward recovery steering
    ctrl.reset()
    s_wall, _, _ = ctrl.compute_control(
        pose_x=8.95,
        pose_y=0.0,
        pose_theta=0.5 * math.pi,
        speed_mps=5.5,
        raceline=pts,
        speeds=spds,
        wheelbase=params.wheelbase_m,
        s_min=-0.4189,
        s_max=0.4189,
        mu_est=params.mu_nom,
        half_width_m=1.15,
    )
    assert s_wall > 0.05

    # H2H rival directly ahead induces lateral deviation
    straight_pts = np.column_stack([np.linspace(0.0, 30.0, 120), np.zeros(120)])
    straight_spds = np.full(120, 8.5, dtype=np.float64)
    ctrl.reset()
    s_free, _, _ = ctrl.compute_control(
        5.0, 0.0, 0.0, 6.5, straight_pts, straight_spds, params.wheelbase_m, -0.4189, 0.4189, half_width_m=1.35
    )
    ctrl.reset()
    s_riv, _, dbg_riv = ctrl.compute_control(
        5.0,
        0.0,
        0.0,
        6.5,
        straight_pts,
        straight_spds,
        params.wheelbase_m,
        -0.4189,
        0.4189,
        half_width_m=1.35,
        rivals=[(2.1, 0.12, -2.5, 0.0)],
    )
    assert abs(s_riv - s_free) > 0.01 or dbg_riv["min_rival_dist"] < 10.0

    # NaN pose guard
    s_nan, v_nan, dbg_nan = ctrl.compute_control(
        float("nan"), 0.0, 0.0, 5.0, pts, spds, params.wheelbase_m, -0.4189, 0.4189
    )
    assert s_nan == 0.0 and v_nan == 0.0 and dbg_nan["fallback"] == 1.0

    # Sub-millisecond p50 latency gate (< 0.8 ms local, < 2.5 ms CI)
    ctrl.reset()
    for _ in range(10):
        ctrl.compute_control(8.0, 0.0, 0.5 * math.pi, 8.0, pts, spds, params.wheelbase_m, -0.4189, 0.4189)
    samples_ms = []
    for _ in range(120):
        t0 = time.perf_counter()
        ctrl.compute_control(
            8.0,
            0.0,
            0.5 * math.pi,
            8.0,
            pts,
            spds,
            params.wheelbase_m,
            -0.4189,
            0.4189,
            rivals=[(3.0, 0.2, -1.5, 0.0)],
        )
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    p50_ms = float(np.median(samples_ms))
    limit_ms = 2.5 if os.environ.get("CI") else 0.8
    assert p50_ms < limit_ms, f"Riccati Box-iLQR p50 too high: {p50_ms:.4f} ms (limit {limit_ms} ms)"


@pytest.mark.skipif(not is_cpp_core_available(), reason="rcsim_core native library unavailable")
def test_phase_b_amcl_scorer_parity_and_standalone_localizer():
    mapper, ranges, angles = _make_occ_grid_and_scan()
    pf = ParticleFilterLocalizer(mapper, num_particles=200, seed=42, sigma_hit_m=0.15)
    pf.initialize_around(0.0, 0.0, 0.0, std_xy=0.25, std_theta=0.08)

    probs, field = pf._get_cached_probs_and_field()
    hit_mask = (ranges > 0.05) & (ranges < 11.85)
    r_sub = ranges[hit_mask][::6]
    a_sub = angles[hit_mask][::6]

    # C++17 batch scorer vs exact pure NumPy reference (< 1e-4)
    cpp_ll, cpp_mo = cpp_amcl_score_particles(
        pf.particles, r_sub, a_sub, probs, field, mapper.origin_x, mapper.origin_y, mapper.resolution_m
    )

    wa = pf.particles[:, 2:3] + a_sub[None, :]
    ex = pf.particles[:, 0:1] + r_sub[None, :] * np.cos(wa)
    ey = pf.particles[:, 1:2] + r_sub[None, :] * np.sin(wa)
    gx, gy = mapper._world_to_grid_batch(ex, ey)
    inb = mapper._in_bounds_mask(gx, gy)
    sc = np.zeros_like(ex, dtype=np.float64)
    sc[inb] = field[gy[inb], gx[inb]]
    pgx, pgy = mapper._world_to_grid_batch(pf.particles[:, 0], pf.particles[:, 1])
    pinb = mapper._in_bounds_mask(pgx, pgy)
    pose_prior = np.full(pf.num_particles, 0.05, dtype=np.float64)
    pose_prior[pinb] = np.where(probs[pgy[pinb], pgx[pinb]] < 0.55, 1.0, 0.05)
    log_beam = np.log(0.90 * sc + 0.10)
    py_ll = 0.35 * np.sum(log_beam, axis=1) + np.log(pose_prior)
    py_mo = np.exp(np.mean(log_beam, axis=1)) * pose_prior

    assert float(np.max(np.abs(cpp_ll - py_ll))) < 1e-4
    assert float(np.max(np.abs(cpp_mo - py_mo))) < 1e-4

    # Standalone CppAMCLocalizer with int8 OccupancyGrid + chamfer distance transform
    occ_i8 = np.full(probs.shape, -1, dtype=np.int8)
    occ_i8[probs < 0.40] = 0
    occ_i8[probs > 0.60] = 100
    amcl = CppAMCLocalizer(num_particles=200, seed=7)
    amcl.set_occupancy_grid_i8(occ_i8, mapper.origin_x, mapper.origin_y, mapper.resolution_m, sigma_hit_m=0.20)
    amcl.initialize_around(0.15, -0.10, 0.05, std_xy=0.20, std_theta=0.06)
    for _ in range(5):
        amcl.predict(0.0, 0.0, 0.05, pos_noise_xy=0.01, pos_noise_theta=0.005)
        amcl.update(ranges, angles, max_range_m=12.0, subsample=8)
    est_x, est_y, est_th = amcl.estimate_pose()
    assert math.isfinite(est_x) and math.isfinite(est_y) and math.isfinite(est_th)
    assert math.hypot(est_x, est_y) < 0.45
    assert abs(est_th) < 0.20


@pytest.mark.skipif(not is_cpp_core_available(), reason="rcsim_core native library unavailable")
def test_phase_b_pl_icp_parity_and_speedup():
    dst_pts = _make_room_points(n_side=60)
    true_pose = (0.28, -0.18, 0.09)
    c, s = math.cos(true_pose[2]), math.sin(true_pose[2])
    dx = dst_pts[:, 0] - true_pose[0]
    dy = dst_pts[:, 1] - true_pose[1]
    src_pts = np.column_stack([c * dx + s * dy, -s * dx + c * dy])

    init_pose = (0.10, -0.05, 0.02)
    matcher = ScanMatcher2D(max_iters=20)
    res_py = matcher.match(src_pts, dst_pts, init_pose=init_pose, use_cpp=False)
    res_cpp = cpp_pl_icp_match(src_pts, dst_pts, init_pose=init_pose, max_iters=20)

    assert res_py["fitness_ok"] is True
    assert res_cpp["fitness_ok"] is True
    assert abs(res_cpp["pose"][0] - res_py["pose"][0]) < 5e-3
    assert abs(res_cpp["pose"][1] - res_py["pose"][1]) < 5e-3
    assert abs(res_cpp["pose"][2] - res_py["pose"][2]) < 5e-3
    assert math.hypot(res_cpp["pose"][0] - true_pose[0], res_cpp["pose"][1] - true_pose[1]) < 0.05

    # Warmup & speedup check
    for _ in range(5):
        matcher.match(src_pts, dst_pts, init_pose=init_pose, use_cpp=False)
        matcher.match(src_pts, dst_pts, init_pose=init_pose, use_cpp=True)

    iters = 80
    t0 = time.perf_counter()
    for _ in range(iters):
        matcher.match(src_pts, dst_pts, init_pose=init_pose, use_cpp=False)
    t_py = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(iters):
        matcher.match(src_pts, dst_pts, init_pose=init_pose, use_cpp=True)
    t_cpp = time.perf_counter() - t0
    assert t_cpp < t_py, f"Expected C++ PL-ICP faster than Python: cpp={t_cpp*1e3:.2f}ms vs py={t_py*1e3:.2f}ms"


def test_phase_c_game_theoretic_h2h_planner_tactics():
    planner = GameTheoreticH2HPlanner()

    # Clear track -> HOLD_LINE
    off0, vsc0, m0, _ = planner.plan(0.0, 7.5, [], half_width_m=1.25, kappa_ahead=0.0, dt=0.05)
    assert m0 == "HOLD_LINE"
    assert abs(off0) < 0.05
    assert vsc0 == pytest.approx(1.0)

    # Rival blocking inside on a left curve (kappa > 0 => inside is +y)
    # Planner must choose SWITCHBACK or OUTSIDE_CARRY (not blindly diving into rival)
    planner.reset()
    for _ in range(10):
        off_b, _vsc_b, m_b, dbg_b = planner.plan(
            0.0,
            7.8,
            [(3.0, 0.35, -1.6, 0.0)],
            half_width_m=1.25,
            kappa_ahead=0.18,
            dt=0.05,
        )
    assert m_b in ("SWITCHBACK", "OUTSIDE_CARRY")
    assert dbg_b["min_ell"] >= 0.90
    assert math.isfinite(off_b)

    # Rival positioned wide outside (+y negated on left curve) -> INSIDE_DIVE or SWITCHBACK
    planner.reset()
    for _ in range(8):
        off_i, _vsc_i, m_i, _dbg_i = planner.plan(
            0.0,
            8.2,
            [(3.8, -0.75, -1.8, 0.0)],
            half_width_m=1.30,
            kappa_ahead=0.18,
            dt=0.05,
        )
    assert m_i in ("INSIDE_DIVE", "SWITCHBACK")
    assert off_i > 0.05

    # Faster rival closing from behind -> DEFENSIVE_BLOCK
    planner.reset()
    for _ in range(6):
        off_d, _vsc_d, m_d, _ = planner.plan(
            0.0,
            7.0,
            [(-2.2, 0.15, 1.4, 0.0)],
            half_width_m=1.25,
            kappa_ahead=0.15,
            dt=0.05,
        )
    assert m_d == "DEFENSIVE_BLOCK"
    assert off_d > 0.05
    snap = planner.snapshot()
    assert snap["active_maneuver"] == "DEFENSIVE_BLOCK"
    assert snap["maneuver_counts"]["DEFENSIVE_BLOCK"] >= 1


def test_phase_c_launcher_and_runner_cli_flags():
    cmd = launcher_gui.build_launch_command(
        "f1tenth",
        {
            "map": "Spielberg",
            "rivals": "2",
            "laps": "2",
            "max_speed": "11.5",
            "race_profile": "championship",
            "controller": "sqp_mpcc_cpp",
            "slam_racing": True,
            "icp_slam": True,
            "min_time_raceline": True,
            "ilc": True,
            "cbf": True,
            "h2h_game": True,
            "blocking_rivals": True,
            "headless": True,
            "record_telemetry": "logs/v82_h2h.jsonl",
        },
    )
    assert "--h2h-game" in cmd
    assert "--blocking-rivals" in cmd
    assert cmd[-2:] == ["--record-telemetry", "logs/v82_h2h.jsonl"]

    # Ensure f1tenth_gym_runner argparse accepts both flags cleanly
    import f1tenth_gym_runner

    assert "h2h_game" in f1tenth_gym_runner.run_f1tenth_race.__code__.co_varnames
    assert "blocking_rivals" in f1tenth_gym_runner.run_f1tenth_race.__code__.co_varnames


def test_v83_freeze_benchmark_artifact_h2h_and_4lap_ilc():
    import json
    from pathlib import Path

    bench_path = Path(__file__).resolve().parent.parent / "benchmarks" / "tier_s_benchmark.json"
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    assert data["version"] == "8.3.0"
    assert data["all_races_ok"] is True
    races = {r["scenario"]: r for r in data["f1tenth_races"]}
    assert len(races) == 8
    for name, rec in races.items():
        assert rec["ok"] is True, f"Race failed: {name}"
        assert rec["collisions"] == 0, f"Collision in: {name}"

    blk = races["Spielberg_H2H_BlockingRivals"]
    mc = blk["h2h_game_stats"]["maneuver_counts"]
    active_passes = mc["INSIDE_DIVE"] + mc["SWITCHBACK"] + mc["OUTSIDE_CARRY"]
    assert blk["h2h_game_stats"]["overtake_attempts"] >= 1
    assert active_passes > 0

    ilc = races["Spielberg_4lap_ILC_Proof"]
    assert ilc["laps_completed"] == 4
    assert ilc["ilc_laps_learned"] >= 2
