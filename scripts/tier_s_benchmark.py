#!/usr/bin/env python3
"""
Tier S Autonomy & C++17 Native Control Stack Benchmark Suite (v8.2.0).

Measures:
1. 1,000-iteration C++17 vs Python microbenchmarks across all 7 hot kernels:
   - 6-state EKF predict
   - 4-state DARE-LQR
   - 270-ray LiDAR Safety Shield
   - 7-state Dynamic Pacejka Riccati Box-iLQR / SQP-MPCC (vs Python OSQP SQP-MPCC)
   - 2D QP Control Barrier Function (CBF) Safety Filter
   - 200-particle Augmented-MCL Likelihood-Field Scorer (C++17 vs NumPy)
   - 2D Hybrid PL-ICP Scan Matcher (C++17 vs Python ``use_cpp=False``)
2. Live official F1TENTH Gym championship races using ``sqp_mpcc_cpp`` +
   live ``mu_est`` EKF + GGV minimum-time late-apex raceline + Sector ILC +
   Frenet IMM rival predictor + 2D QP CBF safety filter (+ Game-Theoretic H2H):
   - Spielberg dry (2 laps, ILC active; f1tenth_gym v1.0.0 caps episodes at 2 laps)
   - Monza dry (2 laps)
   - Austin dry (2 laps)
   - Budapest dry (2 laps)
   - Spielberg wet (mu=0.65, 2 laps)
   - Spielberg H2H (2 rivals, 2 laps)
   - Spielberg H2H Blocking Rivals (2 reactive blocking rivals + Stackelberg H2H planner)
"""

import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import configure_windows_console_utf8
from control_modules.cbf_safety_filter import CBFSafetyFilter
from control_modules.four_state_dare_lqr import FourStateDARELQRController
from control_modules.sqp_mpcc_controller import SQPMPCCController
from core.cpp_bridge import (
    CppCBFSafetyFilter,
    CppDynamicSQPMPCC,
    CppFourStateDARELQR,
    CppLidarSafetyShield,
    CppSixStateEKF,
    cpp_amcl_score_particles,
    is_cpp_core_available,
)
from core.safety_shield import LidarSafetyShield
from core.state_estimator import SixStateVehicleEKF
from core.vehicle_params import VehicleParams
from f1tenth_gym_runner import run_f1tenth_race
from slam_graph import ScanMatcher2D
from slam_mapper import OccupancyGridMapper, ParticleFilterLocalizer


def _make_corridor_scan(n: int = 270) -> np.ndarray:
    angles = np.linspace(-math.radians(135.0), math.radians(135.0), n, dtype=np.float32)
    sin_a = np.abs(np.sin(angles))
    ranges = np.minimum(8.0, np.where(sin_a > 0.08, 1.25 / np.maximum(sin_a, 0.08), 10.0)).astype(np.float32)
    left_mask = (angles > 0.15) & (angles < 0.70)
    ranges[left_mask] = np.minimum(ranges[left_mask] + 1.8, 9.0)
    return ranges


def _make_circle(radius_m: float = 8.0, n_pts: int = 240, speed_mps: float = 9.0):
    th = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    pts = np.column_stack([radius_m * np.cos(th), radius_m * np.sin(th)])
    spds = np.full(n_pts, speed_mps, dtype=np.float64)
    return pts, spds


def _make_amcl_fixture():
    mapper = OccupancyGridMapper(resolution_m=0.10, width_m=20.0, height_m=20.0, origin_xy=(-5.0, -5.0))
    angles = np.linspace(-math.radians(135.0), math.radians(135.0), 180, dtype=np.float64)
    ranges = _make_corridor_scan(180).astype(np.float64)
    mapper.update_scan(0.0, 0.0, 0.0, ranges, angles, max_range_m=12.0)
    pf = ParticleFilterLocalizer(mapper, num_particles=200, seed=42, sigma_hit_m=0.15)
    pf.initialize_around(0.0, 0.0, 0.0, std_xy=0.25, std_theta=0.08)
    probs, field = pf._get_cached_probs_and_field()
    r_sub = ranges[::6]
    a_sub = angles[::6]
    return mapper, pf.particles.copy(), r_sub, a_sub, probs, field


def _make_pl_icp_fixture():
    rng = np.random.default_rng(7)
    x = np.linspace(-4.0, 6.0, 60)
    top = np.column_stack([x, np.full_like(x, 2.2)])
    bot = np.column_stack([x, np.full_like(x, -2.2)])
    ey = np.linspace(-2.2, 2.2, 30)
    end_wall = np.column_stack([np.full_like(ey, 6.0), ey])
    dst = np.vstack([top, bot, end_wall]) + rng.normal(0.0, 0.002, size=(150, 2))
    tx, ty, th = 0.25, -0.15, 0.08
    c, s = math.cos(th), math.sin(th)
    dx, dy = dst[:, 0] - tx, dst[:, 1] - ty
    src = np.column_stack([c * dx + s * dy, -s * dx + c * dy])
    return src, dst, (0.08, -0.04, 0.02)


def run_microbenchmarks(iters: int = 1000) -> Dict[str, Any]:
    params = VehicleParams.from_yaml()
    scan = _make_corridor_scan(270)
    a_min, a_max = -math.radians(135.0), math.radians(135.0)
    pts, spds = _make_circle()

    # 1. EKF predict
    py_ekf = SixStateVehicleEKF(params)
    cpp_ekf = CppSixStateEKF(params)
    py_ekf.update_sensors({"enc": 3.0}, {"imu": 0.1}, steer_rad=0.05)
    cpp_ekf.update_sensors({"enc": 3.0}, {"imu": 0.1}, steer_rad=0.05)
    t0 = time.perf_counter()
    for _ in range(iters):
        py_ekf.predict(0.02, 0.08, 0.2)
    ekf_py = (time.perf_counter() - t0) * 1e6 / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        cpp_ekf.predict(0.02, 0.08, 0.2)
    ekf_cpp = (time.perf_counter() - t0) * 1e6 / iters

    # 2. 4-state DARE-LQR
    py_lqr = FourStateDARELQRController(wheelbase_m=0.32)
    cpp_lqr = CppFourStateDARELQR(wheelbase_m=0.32)
    t0 = time.perf_counter()
    for _ in range(iters):
        py_lqr.compute(0.12, 0.08, 0.25, 2.5, 0.025, yaw_rate_rad_s=0.4, far_heading_err_rad=0.18)
    lqr_py = (time.perf_counter() - t0) * 1e6 / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        cpp_lqr.compute(0.12, 0.08, 0.25, 2.5, 0.025, yaw_rate_rad_s=0.4, far_heading_err_rad=0.18)
    lqr_cpp = (time.perf_counter() - t0) * 1e6 / iters

    # 3. 270-ray Safety Shield
    py_sh = LidarSafetyShield(params=params, v_max_mps=6.5)
    cpp_sh = CppLidarSafetyShield(params=params, v_max_mps=6.5)
    t0 = time.perf_counter()
    for _ in range(iters):
        py_sh.compute_reactive_control(scan, a_min, a_max, 3.0, dt=0.02)
    sh_py = (time.perf_counter() - t0) * 1e6 / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        cpp_sh.compute_reactive_control(scan, a_min, a_max, 3.0, dt=0.02)
    sh_cpp = (time.perf_counter() - t0) * 1e6 / iters

    # 4. SQP-MPCC (Python OSQP vs C++17 7-state Pacejka Riccati Box-iLQR)
    py_sqp = SQPMPCCController(mu_nom=params.mu_nom)
    cpp_sqp = CppDynamicSQPMPCC(params=params, horizon=12, dt_mpc=0.05)
    for _ in range(5):
        py_sqp.compute_control(8.0, 0.0, 0.5 * math.pi, 7.5, pts, spds, params.wheelbase_m, -0.4189, 0.4189)
        cpp_sqp.compute_control(8.0, 0.0, 0.5 * math.pi, 7.5, pts, spds, params.wheelbase_m, -0.4189, 0.4189)

    sqp_py_samples: List[float] = []
    for _ in range(200):
        t0 = time.perf_counter()
        py_sqp.compute_control(
            8.0, 0.0, 0.5 * math.pi, 7.5, pts, spds, params.wheelbase_m, -0.4189, 0.4189,
            rivals=[(3.0, 0.2, -1.5, 0.0)],
        )
        sqp_py_samples.append((time.perf_counter() - t0) * 1e6)

    sqp_cpp_samples: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        cpp_sqp.compute_control(
            8.0, 0.0, 0.5 * math.pi, 7.5, pts, spds, params.wheelbase_m, -0.4189, 0.4189,
            rivals=[(3.0, 0.2, -1.5, 0.0)],
        )
        sqp_cpp_samples.append((time.perf_counter() - t0) * 1e6)

    # 5. 2D QP CBF Safety Filter
    py_cbf = CBFSafetyFilter()
    cpp_cbf = CppCBFSafetyFilter()
    t0 = time.perf_counter()
    for _ in range(iters):
        py_cbf.filter(0.30, 2.0, 6.0, d_left_wall=0.35, d_right_wall=2.0, d_front_obs=1.5, rival_state=(1.4, 0.2, -1.5))
    cbf_py = (time.perf_counter() - t0) * 1e6 / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        cpp_cbf.filter(0.30, 2.0, 6.0, d_left_wall=0.35, d_right_wall=2.0, d_front_obs=1.5, rival_state=(1.4, 0.2, -1.5))
    cbf_cpp = (time.perf_counter() - t0) * 1e6 / iters

    # 6. 200-particle AMCL Likelihood-Field Scorer (C++17 vs NumPy)
    mapper, particles, r_sub, a_sub, probs, field = _make_amcl_fixture()
    t0 = time.perf_counter()
    for _ in range(iters):
        wa = particles[:, 2:3] + a_sub[None, :]
        ex = particles[:, 0:1] + r_sub[None, :] * np.cos(wa)
        ey = particles[:, 1:2] + r_sub[None, :] * np.sin(wa)
        gx, gy = mapper._world_to_grid_batch(ex, ey)
        inb = mapper._in_bounds_mask(gx, gy)
        sc = np.zeros_like(ex, dtype=np.float64)
        sc[inb] = field[gy[inb], gx[inb]]
        pgx, pgy = mapper._world_to_grid_batch(particles[:, 0], particles[:, 1])
        pinb = mapper._in_bounds_mask(pgx, pgy)
        pose_prior = np.full(len(particles), 0.05, dtype=np.float64)
        pose_prior[pinb] = np.where(probs[pgy[pinb], pgx[pinb]] < 0.55, 1.0, 0.05)
        log_beam = np.log(0.90 * sc + 0.10)
        _ = 0.35 * np.sum(log_beam, axis=1) + np.log(pose_prior)
        _ = np.exp(np.mean(log_beam, axis=1)) * pose_prior
    amcl_py = (time.perf_counter() - t0) * 1e6 / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        cpp_amcl_score_particles(
            particles, r_sub, a_sub, probs, field, mapper.origin_x, mapper.origin_y, mapper.resolution_m
        )
    amcl_cpp = (time.perf_counter() - t0) * 1e6 / iters

    # 7. 2D Hybrid PL-ICP Scan Matcher (C++17 vs Python use_cpp=False)
    src_icp, dst_icp, init_icp = _make_pl_icp_fixture()
    matcher = ScanMatcher2D(max_iters=20)
    icp_iters = min(iters, 200)
    t0 = time.perf_counter()
    for _ in range(icp_iters):
        matcher.match(src_icp, dst_icp, init_pose=init_icp, use_cpp=False)
    icp_py = (time.perf_counter() - t0) * 1e6 / icp_iters
    t0 = time.perf_counter()
    for _ in range(iters):
        matcher.match(src_icp, dst_icp, init_pose=init_icp, use_cpp=True)
    icp_cpp = (time.perf_counter() - t0) * 1e6 / iters

    sqp_py_p50 = float(np.median(sqp_py_samples))
    sqp_cpp_p50 = float(np.median(sqp_cpp_samples))
    sqp_py_p95 = float(np.percentile(sqp_py_samples, 95))
    sqp_cpp_p95 = float(np.percentile(sqp_cpp_samples, 95))

    return {
        "iterations": iters,
        "ekf_predict": {"python_us": round(ekf_py, 2), "cpp17_us": round(ekf_cpp, 2), "speedup_x": round(ekf_py / max(1e-6, ekf_cpp), 2)},
        "dare_lqr_4state": {"python_us": round(lqr_py, 2), "cpp17_us": round(lqr_cpp, 2), "speedup_x": round(lqr_py / max(1e-6, lqr_cpp), 2)},
        "safety_shield_270rays": {"python_us": round(sh_py, 2), "cpp17_us": round(sh_cpp, 2), "speedup_x": round(sh_py / max(1e-6, sh_cpp), 2)},
        "sqp_mpcc_7state": {
            "python_osqp_p50_us": round(sqp_py_p50, 2),
            "python_osqp_p95_us": round(sqp_py_p95, 2),
            "cpp17_p50_us": round(sqp_cpp_p50, 2),
            "cpp17_p95_us": round(sqp_cpp_p95, 2),
            "cpp17_p50_ms": round(sqp_cpp_p50 / 1000.0, 4),
            "speedup_x": round(sqp_py_p50 / max(1e-6, sqp_cpp_p50), 2),
        },
        "cbf_safety_filter": {"python_us": round(cbf_py, 2), "cpp17_us": round(cbf_cpp, 2), "speedup_x": round(cbf_py / max(1e-6, cbf_cpp), 2)},
        "amcl_200particles": {"python_us": round(amcl_py, 2), "cpp17_us": round(amcl_cpp, 2), "speedup_x": round(amcl_py / max(1e-6, amcl_cpp), 2)},
        "pl_icp_scan_match": {"python_us": round(icp_py, 2), "cpp17_us": round(icp_cpp, 2), "speedup_x": round(icp_py / max(1e-6, icp_cpp), 2)},
    }


def run_f1tenth_suite() -> List[Dict[str, Any]]:
    scenarios = [
        {"name": "Spielberg_dry_2lap_ILC", "map_name": "Spielberg", "rivals": 0, "target_laps": 2, "track_mu_override": None},
        {"name": "Monza_dry_2lap", "map_name": "Monza", "rivals": 0, "target_laps": 2, "track_mu_override": None},
        {"name": "Austin_dry_2lap", "map_name": "Austin", "rivals": 0, "target_laps": 2, "track_mu_override": None},
        {"name": "Budapest_dry_2lap", "map_name": "Budapest", "rivals": 0, "target_laps": 2, "track_mu_override": None},
        {"name": "Spielberg_wet_mu065", "map_name": "Spielberg", "rivals": 0, "target_laps": 2, "track_mu_override": 0.65},
        {"name": "Spielberg_H2H_2rivals", "map_name": "Spielberg", "rivals": 2, "target_laps": 2, "track_mu_override": None},
        {
            "name": "Spielberg_H2H_BlockingRivals",
            "map_name": "Spielberg",
            "rivals": 2,
            "target_laps": 3,
            "track_mu_override": None,
            "rival_speed_scale": 0.68,
            "blocking_rivals": True,
            "h2h_game": True,
        },
        {
            "name": "Spielberg_4lap_ILC_Proof",
            "map_name": "Spielberg",
            "rivals": 0,
            "target_laps": 4,
            "track_mu_override": None,
        },
    ]
    results: List[Dict[str, Any]] = []
    for sc in scenarios:
        print(f"[Tier-S Bench] Running {sc['name']} ...", flush=True)
        rep = run_f1tenth_race(
            map_name=sc["map_name"],
            rivals=sc["rivals"],
            target_laps=sc["target_laps"],
            max_speed=11.5,
            headless=True,
            seed=42,
            verbose=False,
            slam_racing=True,
            controller="sqp_mpcc_cpp",
            race_profile="championship",
            adaptive_grip=True,
            track_mu_override=sc["track_mu_override"],
            min_time_raceline=True,
            use_ilc=True,
            use_cbf=True,
            rival_speed_scale=sc.get("rival_speed_scale", 0.68),
            blocking_rivals=sc.get("blocking_rivals", False),
            h2h_game=sc.get("h2h_game", False),
        )
        entry = {
            "scenario": sc["name"],
            "map": rep["map"],
            "rivals": rep["rivals"],
            "track_mu_override": sc["track_mu_override"],
            "blocking_rivals": bool(sc.get("blocking_rivals", False)),
            "h2h_game": bool(sc.get("h2h_game", False)),
            "ok": rep["ok"],
            "laps_completed": rep["laps_completed"],
            "target_laps": rep["target_laps"],
            "collisions": rep["collisions"],
            "lap_times_sec": rep["lap_times_sec"],
            "best_lap_sec": rep["best_lap_sec"],
            "avg_speed_mps": rep["avg_speed_mps"],
            "max_speed_mps": rep["max_speed_mps"],
            "cpp_backend_active": rep.get("cpp_backend_active", False),
            "min_time_raceline": (rep.get("slam_info") or {}).get("min_time_raceline"),
            "ilc_laps_learned": (rep.get("ilc") or {}).get("laps_learned", 0),
            "adaptive_mu_hat": (rep.get("adaptive_grip") or {}).get("mu_hat"),
        }
        if rep.get("h2h_game") is not None:
            entry["h2h_game_stats"] = rep["h2h_game"]
        print(
            f"  -> ok={entry['ok']} laps={entry['laps_completed']}/{entry['target_laps']} "
            f"col={entry['collisions']} lap_times={entry['lap_times_sec']} best={entry['best_lap_sec']}s",
            flush=True,
        )
        results.append(entry)
    return results


def main() -> int:
    configure_windows_console_utf8()
    if not is_cpp_core_available():
        print("ERROR: cpp_core native library not built. Run cpp_core/build_native.py first.")
        return 1
    micro = run_microbenchmarks(iters=1000)
    print("[Tier-S Bench] Microbenchmarks:", json.dumps(micro, indent=2), flush=True)
    races = run_f1tenth_suite()
    all_ok = all(r["ok"] and r["collisions"] == 0 for r in races)
    payload = {
        "version": "8.3.0",
        "controller": "sqp_mpcc_cpp",
        "solver": "stage_wise_riccati_box_ilqr_7state",
        "all_races_ok": all_ok,
        "microbenchmarks": micro,
        "f1tenth_races": races,
    }
    out_path = ROOT / "benchmarks" / "tier_s_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Tier-S Bench] Saved -> {out_path} | all_ok={all_ok}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
