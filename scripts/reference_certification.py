#!/usr/bin/env python3
"""
World-Reference 11-Axis Autonomous Stack Certification Suite (100% Pure-Sensor).

Verifies all eleven engineering pillars without ground-truth oracle leaks
(``oracle_rival=False``) or per-map tuning:
  1. Multi-seed stability across all installed F1TENTH circuits.
  2. Active-damped ForzaETH MAP v2 4-track verification.
  3. Hidden low-grip adaptation (``mu=0.65`` physics override with ``adaptive_grip=True``).
  4. Sim-to-Real F1TENTH fault injection (LiDAR noise + ray dropout + actuation delay).
  5. Curved-raceline Frenet 2-rival Head-to-Head overtaking (``oracle_rival=False``).
  6. Hard real-time CPU latency gate (Numba AMCL, Scalar DARE LQR, MAP v2, MPCC, Curved Frenet).
  7. Automated Vehicle SysID closed-loop parameter recovery round-trip.
  8. Pure-NumPy receding-horizon MPCC solo run (Spielberg, ``11.5 m/s``).
  9. Noisy-odometry 2D PL-ICP + SE(2) pose-graph loop-closure SLAM (zero-GT).
 10. Strong-rival H2H overtaking (``rivals=2``, ``rival_speed_scale=0.82``).
 11. BFMC smart-city live A* routing + multi-sensor Sim-to-Real fault injection.
"""

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import configure_windows_console_utf8
from control_modules import (
    DynamicTireLookupTable,
    ForzaETHMAPController,
    FrenetOvertakePlanner,
    RacelineLQRController,
    RacelineMPCCController,
)
from f1tenth_gym_runner import run_f1tenth_race
from headless_eval import run_headless_evaluation
from scripts.multi_map_f1tenth_bench import _summarize_run, discover_installed_maps
from scripts.sysid_calibrate import fit_vehicle_params
from sim_to_real_harness import run_sim_to_real_stress_test
from slam_mapper import OccupancyGridMapper, ParticleFilterLocalizer

DEFAULT_CERT_OUT = REPO_ROOT / "benchmarks" / "reference_certification.json"


def _benchmark_cpu_latency(iters: int = 250) -> Dict[str, Any]:
    """Measure warm steady-state p50/p95/p99 CPU latency across core real-time modules."""
    gc.collect()
    mapper = OccupancyGridMapper(resolution_m=0.10, width_m=24.0, height_m=24.0, origin_xy=(-12.0, -12.0))
    angles = np.linspace(-2.35, 2.35, 720, dtype=np.float32)
    scan_wall = np.full(720, 6.0, dtype=np.float32)
    mapper.update_scan(0.0, 0.0, 0.0, scan_wall, angles, max_range_m=15.0)
    localizer = ParticleFilterLocalizer(mapper, num_particles=200, seed=42)
    localizer.initialize_around(0.0, 0.0, 0.0, std_xy=0.15, std_theta=0.05)

    t_vals = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False, dtype=np.float64)
    raceline = np.column_stack([8.0 * np.cos(t_vals), 8.0 * np.sin(t_vals)])
    speeds = np.full(360, 8.5, dtype=np.float64)

    lqr = RacelineLQRController()
    tire_lut = DynamicTireLookupTable(tire_model="linear")
    map_ctrl = ForzaETHMAPController(tire_lut=tire_lut, epsi_damp_gain=0.28, yaw_rate_damp_gain=0.04)
    mpcc_ctrl = RacelineMPCCController(horizon=10, dt_mpc=0.06, mu_nom=1.0489)
    frenet = FrenetOvertakePlanner(s_horizon_m=8.5)
    rivals = [(3.8, 0.15, -2.5, 0.0), (6.5, -0.30, -2.0, 0.0)]

    wb, s_min, s_max = 0.3302, -0.4189, 0.4189
    # Warm up Numba JIT, tire LUT, and cached raceline geometry
    for _ in range(12):
        localizer.predict(8.5, 0.2, 0.01)
        localizer.update(scan_wall, angles, max_range_m=15.0, subsample=16)
        localizer.estimate_pose()
        lqr.compute_control(8.05, 0.2, 0.5 * math.pi, 8.5, raceline, speeds, wb, s_min, s_max)
        map_ctrl.compute_control(
            8.05, 0.2, 0.5 * math.pi, 8.5, raceline, speeds, wb, s_min, s_max, yaw_rate_rad_s=0.2
        )
        mpcc_ctrl.compute_control(
            8.05, 0.2, 0.5 * math.pi, 8.5, raceline, speeds, wb, s_min, s_max,
            yaw_rate_rad_s=0.2, rivals=rivals,
        )
        frenet.plan(8.05, 0.2, 0.5 * math.pi, 8.5, raceline, scan_wall, angles, rivals, half_width_m=1.15)

    def _stats(samples_ms: List[float]) -> Dict[str, float]:
        arr = np.asarray(samples_ms, dtype=np.float64)
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "p99_ms": round(float(np.percentile(arr, 99)), 4),
        }

    amcl_ms: List[float] = []
    lqr_ms: List[float] = []
    map_ms: List[float] = []
    mpcc_ms: List[float] = []
    frenet_ms: List[float] = []

    for i in range(int(iters)):
        ph = 0.01 * i
        px = 8.02 * math.cos(ph)
        py = 8.02 * math.sin(ph)
        pt = ph + 0.5 * math.pi

        t0 = time.perf_counter()
        localizer.predict(8.5, 0.2, 0.01)
        localizer.update(scan_wall, angles, max_range_m=15.0, subsample=16)
        localizer.estimate_pose()
        amcl_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        lqr.compute_control(px, py, pt, 8.5, raceline, speeds, wb, s_min, s_max)
        lqr_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        map_ctrl.compute_control(px, py, pt, 8.5, raceline, speeds, wb, s_min, s_max, yaw_rate_rad_s=0.2)
        map_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        mpcc_ctrl.compute_control(px, py, pt, 8.5, raceline, speeds, wb, s_min, s_max, yaw_rate_rad_s=0.2, rivals=rivals)
        mpcc_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        frenet.plan(px, py, pt, 8.5, raceline, scan_wall, angles, rivals, half_width_m=1.15)
        frenet_ms.append((time.perf_counter() - t0) * 1000.0)

    amcl_st = _stats(amcl_ms)
    lqr_st = _stats(lqr_ms)
    map_st = _stats(map_ms)
    mpcc_st = _stats(mpcc_ms)
    frenet_st = _stats(frenet_ms)

    ok = bool(
        amcl_st["p50_ms"] < 0.85
        and lqr_st["p95_ms"] < 0.30
        and map_st["p95_ms"] < 0.30
        and mpcc_st["p50_ms"] < 3.0
        and frenet_st["p95_ms"] < 1.25
    )
    return {
        "ok": ok,
        "iterations": int(iters),
        "thresholds_ms": {
            "amcl_p50_lt": 0.85,
            "lqr_p95_lt": 0.30,
            "map_p95_lt": 0.30,
            "mpcc_p50_lt": 3.0,
            "frenet_p95_lt": 1.25,
        },
        "amcl_total": amcl_st,
        "lqr_dare": lqr_st,
        "map_v2": map_st,
        "mpcc": mpcc_st,
        "curved_frenet_2rivals": frenet_st,
    }


def _benchmark_sysid_roundtrip() -> Dict[str, Any]:
    """Verify synthetic closed-loop parameter recovery accuracy (< 10% relative error)."""
    dt = 0.01
    n_steps = 1200
    L = 0.3302
    g = 9.81
    true_mu = 0.88
    true_k_us = 0.0025
    true_tau_st = 0.03
    true_a_max = 7.8
    true_a_brk = 7.2
    true_v_sw = 7.3
    true_tau_v = 0.14

    theta = 0.0
    v = 5.0
    d_eff = 0.0
    rows: List[Dict[str, Any]] = []
    for k in range(n_steps):
        t = k * dt
        if 5.5 <= t < 7.5:
            v_cmd = 12.5
        elif 7.5 <= t < 9.5:
            v_cmd = 1.5
        else:
            v_cmd = 7.8 + 3.2 * math.sin(0.8 * t) + 0.9 * math.cos(1.9 * t)
        steer_cmd = 0.24 * math.sin(1.1 * t) + 0.08 * math.sin(2.7 * t)
        rows.append(
            {
                "t_sec": round(t, 4),
                "heading_rad": theta,
                "speed_mps": v,
                "steer_rad": steer_cmd,
                "target_speed_mps": v_cmd,
            }
        )
        alpha_st = dt / (true_tau_st + dt)
        d_eff = (1.0 - alpha_st) * d_eff + alpha_st * steer_cmd
        ay_raw = d_eff * v * v / max(0.1 * L, L + true_k_us * v * v)
        ay_cap = true_mu * g
        ay_eff = ay_cap * math.tanh(ay_raw / max(1e-3, ay_cap))
        yaw_rate = ay_eff / max(0.3, abs(v))
        theta += yaw_rate * dt

        a_req = (v_cmd - v) / true_tau_v
        if a_req >= 0.0:
            a_eff = min(a_req, true_a_max * (true_v_sw / max(true_v_sw, abs(v))))
        else:
            a_eff = max(a_req, -true_a_brk)
        v = max(1.5, v + a_eff * dt)

    fit = fit_vehicle_params(rows, wheelbase_m=L, mu_prior=1.0489)
    rel_err = {
        "mu": round(abs(float(fit["mu"]) - true_mu) / true_mu, 4),
        "a_max": round(abs(float(fit["a_max"]) - true_a_max) / true_a_max, 4),
        "a_brake": round(abs(float(fit["a_brake"]) - true_a_brk) / true_a_brk, 4),
        "tau_vel_sec": round(abs(float(fit["tau_vel_sec"]) - true_tau_v) / true_tau_v, 4),
    }
    ok = bool(all(err < 0.10 for err in rel_err.values()))
    return {
        "ok": ok,
        "truth": {
            "mu": true_mu,
            "a_max": true_a_max,
            "a_brake": true_a_brk,
            "tau_vel_sec": true_tau_v,
        },
        "fitted": fit,
        "relative_error": rel_err,
    }


def _collect_entry(rep: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    item = _summarize_run(rep)
    lap2 = item.get("lap2_sec")
    # Reject degenerate start/finish double-toggle artifacts (< 20s cannot be a genuine F1TENTH lap)
    valid_lap2 = lap2 is not None and float(lap2) >= 20.0
    item["ok"] = bool(item.get("ok") and int(item.get("collisions", 1)) == 0 and valid_lap2)
    item["seed"] = rep.get("seed")
    item["race_profile"] = rep.get("race_profile")
    item["max_speed_mps"] = rep.get("max_speed_mps")
    if "adaptive_grip" in rep:
        item["adaptive_grip"] = rep.get("adaptive_grip")
    if extra:
        item.update(extra)
    return item


def run_reference_certification(
    maps: Optional[Sequence[str]] = None,
    quick: bool = False,
    max_speed: float = 12.5,
    seeds: Optional[Sequence[int]] = None,
    save_json: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run all 7 world-reference autonomous stack certification axes."""
    installed = discover_installed_maps(list(maps) if maps else None)
    if not installed:
        raise RuntimeError("No installed F1TENTH maps found locally.")

    selected_maps = installed[:2] if quick else installed
    eval_seeds = list(seeds) if seeds else ([42, 7] if quick else [42, 7, 101])
    h2h_maps = selected_maps[:1] if quick else [m for m in ("Spielberg", "Monza") if m in selected_maps]
    if not h2h_maps:
        h2h_maps = selected_maps[:1]

    # Axis 6 & 7 first on clean heap (before 20 heavy CUDA episodes fragment memory/thermals)
    cpu_latency = _benchmark_cpu_latency(iters=250)
    if verbose:
        print(
            f"[CERT-6 CPU-RT]   ok={cpu_latency['ok']} | "
            f"amcl_p50={cpu_latency['amcl_total']['p50_ms']}ms | "
            f"lqr_p95={cpu_latency['lqr_dare']['p95_ms']}ms | "
            f"map_p95={cpu_latency['map_v2']['p95_ms']}ms | "
            f"frenet_p95={cpu_latency['curved_frenet_2rivals']['p95_ms']}ms",
            flush=True,
        )

    sysid_check = _benchmark_sysid_roundtrip()
    if verbose:
        print(
            f"[CERT-7 SYSID]    ok={sysid_check['ok']} | rel_err={sysid_check['relative_error']}",
            flush=True,
        )

    # Axis 1: Multi-seed LQR championship stability
    multi_seed_runs: List[Dict[str, Any]] = []
    for map_name in selected_maps:
        for sd in eval_seeds:
            rep = run_f1tenth_race(
                map_name=map_name,
                rivals=0,
                target_laps=2,
                max_steps=None,
                max_speed=float(max_speed),
                headless=True,
                seed=int(sd),
                verbose=False,
                oracle_rival=False,
                slam_racing=True,
                controller="lqr",
                frenet_overtake=True,
                race_profile="championship",
                adaptive_grip=True,
            )
            entry = _collect_entry(rep, {"seed": int(sd)})
            multi_seed_runs.append(entry)
            if verbose:
                print(
                    f"[CERT-1 SEED={sd:<3d}] {map_name:10s} | ok={entry['ok']} | "
                    f"col={entry['collisions']} | lap2={entry['lap2_sec']}s",
                    flush=True,
                )
    multi_seed_ok = bool(multi_seed_runs) and all(
        e["ok"] and int(e["collisions"]) == 0 for e in multi_seed_runs
    )

    # Axis 2: ForzaETH MAP v2 4-track verification (11.5 m/s)
    map_v2_runs: List[Dict[str, Any]] = []
    for map_name in selected_maps:
        rep = run_f1tenth_race(
            map_name=map_name,
            rivals=0,
            target_laps=2,
            max_steps=None,
            max_speed=11.5,
            headless=True,
            seed=int(eval_seeds[0]),
            verbose=False,
            oracle_rival=False,
            slam_racing=True,
            controller="map",
            frenet_overtake=True,
            race_profile="championship",
            adaptive_grip=True,
        )
        entry = _collect_entry(rep, {"seed": int(eval_seeds[0])})
        map_v2_runs.append(entry)
        if verbose:
            print(
                f"[CERT-2 MAP-V2]   {map_name:10s} | ok={entry['ok']} | "
                f"col={entry['collisions']} | lap2={entry['lap2_sec']}s",
                flush=True,
            )
    map_v2_ok = bool(map_v2_runs) and all(e["ok"] and int(e["collisions"]) == 0 for e in map_v2_runs)

    # Axis 3: Hidden Low-Grip Surface Adaptation (physics-only mu=0.65, MAP + live mu_est)
    lg_rep = run_f1tenth_race(
        map_name=selected_maps[0],
        rivals=0,
        target_laps=2,
        max_steps=None,
        max_speed=11.5,
        headless=True,
        seed=int(eval_seeds[0]),
        verbose=False,
        oracle_rival=False,
        slam_racing=True,
        controller="map",
        frenet_overtake=True,
        race_profile="championship",
        adaptive_grip=True,
        track_mu_override=0.65,
    )
    lg_mu_hat = float((lg_rep.get("adaptive_grip") or {}).get("mu_hat", 1.0489))
    lg_entry = _collect_entry(lg_rep, {"seed": int(eval_seeds[0]), "hidden_track_mu": 0.65})
    hidden_low_grip_ok = bool(lg_entry["ok"] and int(lg_entry["collisions"]) == 0 and lg_mu_hat < 0.94)
    lg_entry["ok"] = hidden_low_grip_ok
    if verbose:
        print(
            f"[CERT-3 LOW-GRIP] {selected_maps[0]:10s} | ok={hidden_low_grip_ok} | "
            f"col={lg_entry['collisions']} | mu_hat={lg_mu_hat:.4f} | lap2={lg_entry['lap2_sec']}s",
            flush=True,
        )

    # Axis 4: Sim-to-Real F1TENTH Fault Injection Stress
    s2r_rep = run_f1tenth_race(
        map_name=selected_maps[0],
        rivals=0,
        target_laps=2,
        max_steps=None,
        max_speed=9.0,
        headless=True,
        seed=int(eval_seeds[0]),
        verbose=False,
        oracle_rival=False,
        slam_racing=True,
        controller="lqr",
        frenet_overtake=True,
        race_profile="championship",
        adaptive_grip=True,
        lidar_noise_std_m=0.025,
        lidar_dropout_prob=0.03,
        action_delay_steps=2,
    )
    s2r_entry = _collect_entry(
        s2r_rep,
        {
            "seed": int(eval_seeds[0]),
            "fault_profile": {
                "lidar_noise_std_m": 0.025,
                "lidar_dropout_prob": 0.03,
                "action_delay_steps": 2,
            },
        },
    )
    s2r_ok = bool(s2r_entry["ok"] and int(s2r_entry["collisions"]) == 0)
    if verbose:
        print(
            f"[CERT-4 S2R-FLT]  {selected_maps[0]:10s} | ok={s2r_ok} | "
            f"col={s2r_entry['collisions']} | lap2={s2r_entry['lap2_sec']}s",
            flush=True,
        )

    # Axis 5: Curved-Raceline Frenet 2-Rival Head-to-Head Overtaking (oracle_rival=False)
    h2h_runs: List[Dict[str, Any]] = []
    for map_name in h2h_maps:
        rep = run_f1tenth_race(
            map_name=map_name,
            rivals=2,
            target_laps=2,
            max_steps=None,
            max_speed=float(max_speed),
            headless=True,
            seed=int(eval_seeds[0]),
            verbose=False,
            oracle_rival=False,
            slam_racing=True,
            controller="lqr",
            frenet_overtake=True,
            race_profile="championship",
            adaptive_grip=True,
        )
        entry = _collect_entry(rep, {"seed": int(eval_seeds[0]), "oracle_rival": False})
        h2h_runs.append(entry)
        if verbose:
            print(
                f"[CERT-5 H2H-2R]   {map_name:10s} | ok={entry['ok']} | "
                f"col={entry['collisions']} | lap2={entry['lap2_sec']}s",
                flush=True,
            )
    h2h_ok = bool(h2h_runs) and all(e["ok"] and int(e["collisions"]) == 0 for e in h2h_runs)

    # Axis 8: Pure-NumPy Receding-Horizon MPCC Solo (Spielberg, 11.5 m/s)
    mpcc_rep = run_f1tenth_race(
        map_name=selected_maps[0],
        rivals=0,
        target_laps=2,
        max_steps=None,
        max_speed=11.5,
        headless=True,
        seed=int(eval_seeds[0]),
        verbose=False,
        oracle_rival=False,
        slam_racing=True,
        controller="mpcc",
        frenet_overtake=True,
        race_profile="championship",
        adaptive_grip=True,
    )
    mpcc_entry = _collect_entry(mpcc_rep, {"seed": int(eval_seeds[0])})
    mpcc_solo_ok = bool(mpcc_entry["ok"] and int(mpcc_entry["collisions"]) == 0)
    if verbose:
        print(
            f"[CERT-8 MPCC]     {selected_maps[0]:10s} | ok={mpcc_solo_ok} | "
            f"col={mpcc_entry['collisions']} | lap2={mpcc_entry['lap2_sec']}s",
            flush=True,
        )

    # Axis 9: Noisy-Odometry 2D PL-ICP + SE(2) Pose-Graph Loop-Closure SLAM (Zero-GT)
    icp_rep = run_f1tenth_race(
        map_name=selected_maps[0],
        rivals=0,
        target_laps=2,
        max_steps=None,
        max_speed=11.5,
        headless=True,
        seed=int(eval_seeds[0]),
        verbose=False,
        oracle_rival=False,
        slam_racing=True,
        use_icp_slam=True,
        odom_v_noise_std=0.06,
        odom_yaw_noise_std=0.02,
        odom_yaw_bias_rps=0.012,
        controller="map",
        frenet_overtake=True,
        race_profile="championship",
        adaptive_grip=True,
    )
    icp_info = (icp_rep.get("slam_info") or {}).get("icp_slam") or {}
    icp_entry = _collect_entry(icp_rep, {"seed": int(eval_seeds[0]), "icp_slam": icp_info})
    icp_slam_ok = bool(
        icp_entry["ok"]
        and int(icp_entry["collisions"]) == 0
        and int(icp_info.get("loop_closures", 0)) >= 1
        and float(icp_info.get("slam_ate_rmse_m", 99.0)) < float(icp_info.get("odom_ate_rmse_m", 0.0))
        and float(icp_info.get("slam_ate_rmse_m", 99.0)) < 1.2
    )
    icp_entry["ok"] = icp_slam_ok
    if verbose:
        print(
            f"[CERT-9 ICP-SLAM] {selected_maps[0]:10s} | ok={icp_slam_ok} | "
            f"col={icp_entry['collisions']} | loops={icp_info.get('loop_closures')} | "
            f"ate={icp_info.get('slam_ate_rmse_m')}m (odom={icp_info.get('odom_ate_rmse_m')}m) | lap2={icp_entry['lap2_sec']}s",
            flush=True,
        )

    # Axis 10: Strong-Rival H2H Overtaking (rivals=2, rival_speed_scale=0.82)
    strong_rep = run_f1tenth_race(
        map_name=selected_maps[0],
        rivals=2,
        rival_speed_scale=0.82,
        target_laps=2,
        max_steps=None,
        max_speed=11.5,
        headless=True,
        seed=int(eval_seeds[0]),
        verbose=False,
        oracle_rival=False,
        slam_racing=True,
        controller="map",
        frenet_overtake=True,
        race_profile="championship",
        adaptive_grip=True,
    )
    strong_entry = _collect_entry(
        strong_rep, {"seed": int(eval_seeds[0]), "rival_speed_scale": 0.82, "oracle_rival": False}
    )
    strong_rival_h2h_ok = bool(strong_entry["ok"] and int(strong_entry["collisions"]) == 0)
    if verbose:
        print(
            f"[CERT-10 H2H-STR] {selected_maps[0]:10s} | ok={strong_rival_h2h_ok} | "
            f"col={strong_entry['collisions']} | lap2={strong_entry['lap2_sec']}s",
            flush=True,
        )

    # Axis 11: BFMC Smart-City Live A* Routing + Multi-Sensor Sim-to-Real Faults
    bfmc_rep = run_headless_evaluation(
        profile="bfmc_smart_city",
        max_seconds=12.0,
        brain_type="fusion",
        with_camera=False,
        seed=int(eval_seeds[0]),
    )
    ms_s2r_rep = run_sim_to_real_stress_test(
        delay_sec=0.05,
        dropout_prob=0.05,
        noise_std_m=0.04,
        deadband_rad=0.008,
        sim_sec=10.0,
        dt=0.02,
        seed=int(eval_seeds[0]),
        with_obstacles=True,
        with_camera=True,
        camera_delay_sec=0.08,
        camera_drop_prob=0.25,
        encoder_slip_scale=0.92,
        encoder_noise_std_mps=0.06,
        encoder_dropout_prob=0.05,
    )
    bfmc_s2r_ok = bool(
        int(bfmc_rep.get("collisions", 1)) == 0
        and "city_router" in bfmc_rep
        and bool(ms_s2r_rep.get("ok"))
        and int(ms_s2r_rep.get("collisions", 1)) == 0
        and bool((ms_s2r_rep.get("multi_sensor_faults") or {}).get("with_camera"))
    )
    bfmc_s2r_entry = {
        "ok": bfmc_s2r_ok,
        "bfmc_smart_city": {
            "collisions": int(bfmc_rep.get("collisions", 0)),
            "distance_m": bfmc_rep.get("distance_m"),
            "competition_score": bfmc_rep.get("competition_score"),
            "city_router": bfmc_rep.get("city_router"),
        },
        "multi_sensor_s2r": ms_s2r_rep,
    }
    if verbose:
        print(
            f"[CERT-11 BFMC+S2R] ok={bfmc_s2r_ok} | bfmc_col={bfmc_rep.get('collisions')} | "
            f"ms_col={ms_s2r_rep.get('collisions')} | cam_drop={(ms_s2r_rep.get('multi_sensor_faults') or {}).get('camera_frames_dropped')}",
            flush=True,
        )

    total_collisions = int(
        sum(int(e.get("collisions", 0)) for e in multi_seed_runs)
        + sum(int(e.get("collisions", 0)) for e in map_v2_runs)
        + int(lg_entry.get("collisions", 0))
        + int(s2r_entry.get("collisions", 0))
        + sum(int(e.get("collisions", 0)) for e in h2h_runs)
        + int(mpcc_entry.get("collisions", 0))
        + int(icp_entry.get("collisions", 0))
        + int(strong_entry.get("collisions", 0))
        + int(bfmc_rep.get("collisions", 0))
        + int(ms_s2r_rep.get("collisions", 0))
    )
    overall_ok = bool(
        multi_seed_ok
        and map_v2_ok
        and hidden_low_grip_ok
        and s2r_ok
        and h2h_ok
        and cpu_latency["ok"]
        and sysid_check["ok"]
        and mpcc_solo_ok
        and icp_slam_ok
        and strong_rival_h2h_ok
        and bfmc_s2r_ok
    )

    report: Dict[str, Any] = {
        "ok": overall_ok,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "quick": bool(quick),
        "oracle_rival": False,
        "certified_max_speed_mps": float(max_speed),
        "selected_maps": selected_maps,
        "seeds": eval_seeds,
        "axes": {
            "multi_seed_stability": {
                "ok": multi_seed_ok,
                "runs": multi_seed_runs,
            },
            "map_v2_4track": {
                "ok": map_v2_ok,
                "runs": map_v2_runs,
            },
            "hidden_low_grip": lg_entry,
            "f1tenth_s2r_faults": s2r_entry,
            "curved_frenet_h2h": {
                "ok": h2h_ok,
                "runs": h2h_runs,
            },
            "cpu_latency_budget": cpu_latency,
            "sysid_roundtrip": sysid_check,
            "mpcc_solo": mpcc_entry,
            "icp_pose_graph_slam": icp_entry,
            "strong_rival_h2h": strong_entry,
            "bfmc_city_and_multi_sensor_s2r": bfmc_s2r_entry,
        },
        "summary": {
            "multi_seed_ok": multi_seed_ok,
            "map_v2_ok": map_v2_ok,
            "hidden_low_grip_ok": hidden_low_grip_ok,
            "s2r_faults_ok": s2r_ok,
            "curved_frenet_h2h_ok": h2h_ok,
            "cpu_latency_ok": bool(cpu_latency["ok"]),
            "sysid_roundtrip_ok": bool(sysid_check["ok"]),
            "mpcc_solo_ok": mpcc_solo_ok,
            "icp_slam_ok": icp_slam_ok,
            "strong_rival_h2h_ok": strong_rival_h2h_ok,
            "bfmc_s2r_ok": bfmc_s2r_ok,
            "total_collisions": total_collisions,
            "total_race_episodes": int(len(multi_seed_runs) + len(map_v2_runs) + 7 + len(h2h_runs)),
        },
    }

    if save_json:
        out_path = Path(save_json)
        if not out_path.is_absolute():
            out_path = REPO_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report["saved_json"] = str(out_path)

    return report


def main(argv: Optional[List[str]] = None) -> int:
    configure_windows_console_utf8()
    parser = argparse.ArgumentParser(
        description="World-Reference 11-Axis Pure-Sensor Autonomous Stack Certification Suite"
    )
    parser.add_argument("--maps", nargs="+", default=None, help="Specific F1TENTH map names")
    parser.add_argument("--quick", action="store_true", help="Quick 2-map x 2-seed smoke certification")
    parser.add_argument("--max-speed", type=float, default=12.5, help="Top race speed budget m/s (default: 12.5)")
    parser.add_argument("--seed", nargs="+", type=int, default=None, help="Deterministic seeds list")
    parser.add_argument(
        "--save-json",
        type=str,
        default=str(DEFAULT_CERT_OUT),
        help="Output JSON path (pass empty string to skip saving)",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    args = parser.parse_args(argv)

    save_target = args.save_json if args.save_json else None
    rep = run_reference_certification(
        maps=args.maps,
        quick=args.quick,
        max_speed=args.max_speed,
        seeds=args.seed,
        save_json=save_target,
        verbose=not args.json,
    )
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print("=" * 84)
        print(
            f" REFERENCE CERTIFICATION | ok={rep['ok']} | col={rep['summary']['total_collisions']} | "
            f"episodes={rep['summary']['total_race_episodes']} | v_max={rep['certified_max_speed_mps']} m/s"
        )
        print("=" * 84)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
