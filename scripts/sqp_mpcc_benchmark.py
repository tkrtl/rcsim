#!/usr/bin/env python3
"""
Multi-map F1TENTH Gym benchmark comparing:
  - ForzaETH MAP (``map``)
  - Sampling-based 7-state AMZ/Liniger MPCC (``mpcc``)
  - Real C-core OSQP SQP-RTI MPCC (``sqp_mpcc``)

Discovers locally installed F1TENTH Gym maps (Spielberg, Monza, Austin,
Budapest) and runs Dry, Spielberg Wet (mu=0.65), and Spielberg H2H (2 rivals),
plus standalone OSQP SQP-RTI latency profiling. Saves JSON output to
``benchmarks/f1tenth_sqp_benchmark.json``.
"""

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import configure_windows_console_utf8
from control_modules.sqp_mpcc_controller import SQPMPCCController
from f1tenth_gym_runner import run_f1tenth_race
from scripts.multi_map_f1tenth_bench import discover_installed_maps

OUT_PATH = REPO_ROOT / "benchmarks" / "f1tenth_sqp_benchmark.json"


def _profile_sqp_latency(n_iters: int = 200) -> Dict[str, float]:
    th = np.linspace(0.0, 2.0 * math.pi, 240, endpoint=False)
    pts = np.column_stack([8.0 * np.cos(th), 8.0 * np.sin(th)])
    spds = np.full(240, 9.0, dtype=np.float64)
    ctrl = SQPMPCCController(horizon=12, dt_mpc=0.05)
    for _ in range(10):
        ctrl.compute_control(8.0, 0.0, 0.5 * math.pi, 7.5, pts, spds, 0.3302, -0.4189, 0.4189, dt=0.01)
    times_ms: List[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        ctrl.compute_control(
            8.0, 0.0, 0.5 * math.pi, 7.5, pts, spds, 0.3302, -0.4189, 0.4189, dt=0.01,
            rivals=[(3.0, 0.2, -1.5, 0.0)],
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "iters": n_iters,
        "p50_ms": round(float(np.percentile(times_ms, 50)), 3),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
        "p99_ms": round(float(np.percentile(times_ms, 99)), 3),
        "fallback_count": int(ctrl.fallback_count),
    }


def _row(label: str, rep: Dict[str, Any]) -> Dict[str, Any]:
    laps = list(rep.get("lap_times_sec", []))
    return {
        "scenario": label,
        "map": rep.get("map"),
        "controller": rep.get("controller"),
        "rivals": int(rep.get("rivals", 0)),
        "ok": bool(rep.get("ok", False)),
        "laps_completed": int(rep.get("laps_completed", 0)),
        "collisions": int(rep.get("collisions", 0)),
        "lap1_sec": laps[0] if len(laps) >= 1 else None,
        "lap2_sec": laps[1] if len(laps) >= 2 else None,
        "best_lap_sec": rep.get("best_lap_sec"),
        "avg_speed_mps": rep.get("avg_speed_mps"),
        "ekf_faults_rejected": int(rep.get("ekf_faults_rejected", 0)),
    }


def main() -> int:
    configure_windows_console_utf8()
    maps = discover_installed_maps()
    if not maps:
        maps = ["Spielberg"]
    print(f"[SQP-Bench] Discovered maps: {maps}", flush=True)

    latency = _profile_sqp_latency(200)
    print(f"[SQP-Bench] Latency: {latency}", flush=True)

    rows: List[Dict[str, Any]] = []
    for map_name in maps[:4]:
        for ctrl in ("map", "mpcc", "sqp_mpcc"):
            rep = run_f1tenth_race(
                map_name=map_name,
                rivals=0,
                target_laps=2,
                max_speed=12.5,
                slam_racing=True,
                controller=ctrl,
                race_profile="championship",
                headless=True,
                verbose=False,
            )
            row = _row(f"{map_name}_dry_{ctrl}", rep)
            rows.append(row)
            print(f"[SQP-Bench] {json.dumps(row)}", flush=True)

    if "Spielberg" in maps:
        for ctrl in ("map", "mpcc", "sqp_mpcc"):
            rep_w = run_f1tenth_race(
                map_name="Spielberg",
                rivals=0,
                target_laps=2,
                max_speed=12.5,
                slam_racing=True,
                controller=ctrl,
                race_profile="championship",
                track_mu_override=0.65,
                headless=True,
                verbose=False,
            )
            row_w = _row(f"Spielberg_wet_{ctrl}", rep_w)
            rows.append(row_w)
            print(f"[SQP-Bench] {json.dumps(row_w)}", flush=True)

            rep_h = run_f1tenth_race(
                map_name="Spielberg",
                rivals=2,
                target_laps=2,
                max_speed=12.5,
                slam_racing=True,
                controller=ctrl,
                race_profile="championship",
                headless=True,
                verbose=False,
            )
            row_h = _row(f"Spielberg_h2h_{ctrl}", rep_h)
            rows.append(row_h)
            print(f"[SQP-Bench] {json.dumps(row_h)}", flush=True)

    payload = {"latency_osqp_sqp_mpcc": latency, "maps": maps[:4], "results": rows}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[SQP-Bench] Saved to {OUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
