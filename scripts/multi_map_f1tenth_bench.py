#!/usr/bin/env python3
"""
Multi-map F1TENTH Gym Phase-2 SLAM-racing benchmark comparing LQR vs Pure-Pursuit,
2-rival Frenet overtaking, and deterministic zero-collision LQR parameter tuning.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import configure_windows_console_utf8
from f1tenth_gym_runner import run_f1tenth_race

DEFAULT_PRIORITY_MAPS = ("Spielberg", "Monza", "Austin", "Budapest")


def discover_installed_maps(candidates: Optional[List[str]] = None) -> List[str]:
    """Discover locally installed F1TENTH Gym maps without triggering remote downloads."""
    try:
        from f1tenth_gym.envs.track import utils as track_utils
    except ImportError:
        return []

    map_dir = Path(track_utils.__file__).resolve().parent.parent.parent.parent / "maps"
    if not map_dir.is_dir():
        return []

    installed_by_key = {
        d.name.replace(" ", "").lower(): d.name
        for d in sorted(map_dir.iterdir())
        if d.is_dir()
    }
    ordered_candidates = candidates if candidates else list(DEFAULT_PRIORITY_MAPS)
    found: List[str] = []
    for name in ordered_candidates:
        key = str(name).replace(" ", "").lower()
        if key in installed_by_key:
            found.append(installed_by_key[key])
    return found


def _summarize_run(rep: Dict[str, Any]) -> Dict[str, Any]:
    laps = list(rep.get("lap_times_sec", []))
    return {
        "ok": bool(rep.get("ok", False)),
        "map": rep.get("map"),
        "controller": rep.get("controller"),
        "rivals": int(rep.get("rivals", 0)),
        "frenet_overtake": bool(rep.get("frenet_overtake", False)),
        "laps_completed": int(rep.get("laps_completed", 0)),
        "collisions": int(rep.get("collisions", 0)),
        "lap1_sec": laps[0] if len(laps) >= 1 else None,
        "lap2_sec": laps[1] if len(laps) >= 2 else None,
        "best_lap_sec": rep.get("best_lap_sec"),
        "avg_speed_mps": rep.get("avg_speed_mps"),
        "sim_time_sec": rep.get("sim_time_sec"),
        "wall_time_sec": rep.get("wall_time_sec"),
    }


def run_tune_sweep(
    map_name: str = "Spielberg",
    max_speed: float = 6.5,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Deterministic zero-collision sweep over LQR weights and lateral grip/speed margin."""
    candidates: List[Dict[str, Any]] = [
        {"name": "conservative", "q_ey": 1.2, "q_epsi": 1.2, "r_steer": 1.10, "mu_lat": 0.80, "speed_scale": 0.95},
        {"name": "balanced", "q_ey": 1.6, "q_epsi": 1.4, "r_steer": 1.00, "mu_lat": 0.85, "speed_scale": 1.00},
        {"name": "responsive", "q_ey": 2.2, "q_epsi": 1.6, "r_steer": 0.85, "mu_lat": 0.90, "speed_scale": 1.00},
        {"name": "attack", "q_ey": 2.8, "q_epsi": 1.8, "r_steer": 0.75, "mu_lat": 0.95, "speed_scale": 1.04},
    ]
    results: List[Dict[str, Any]] = []
    best_cfg: Optional[Dict[str, Any]] = None
    best_lap2 = float("inf")

    for cand in candidates:
        name = cand["name"]
        params = {k: v for k, v in cand.items() if k != "name"}
        rep = run_f1tenth_race(
            map_name=map_name,
            rivals=0,
            target_laps=2,
            max_steps=None,
            max_speed=max_speed,
            headless=True,
            seed=seed,
            verbose=False,
            slam_racing=True,
            controller="lqr",
            frenet_overtake=True,
            controller_params=params,
        )
        summary = _summarize_run(rep)
        summary["preset"] = name
        summary["params"] = params
        results.append(summary)

        if summary["ok"] and summary["collisions"] == 0 and summary["lap2_sec"] is not None:
            if float(summary["lap2_sec"]) < best_lap2:
                best_lap2 = float(summary["lap2_sec"])
                best_cfg = summary

        if verbose:
            print(
                f"[TUNE] {name:12s} | ok={summary['ok']} | col={summary['collisions']} | "
                f"lap1={summary['lap1_sec']}s | lap2={summary['lap2_sec']}s"
            )

    return {
        "map": map_name,
        "candidates": results,
        "best": best_cfg,
    }


def run_benchmark(
    maps: Optional[List[str]] = None,
    quick: bool = False,
    max_speed: float = 6.5,
    seed: int = 42,
    tune: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run multi-map Phase-2 LQR vs Pure-Pursuit and 2-rival Frenet overtaking benchmark."""
    installed = discover_installed_maps(maps)
    if not installed:
        raise RuntimeError("No installed F1TENTH maps found locally.")

    if quick:
        selected_maps = installed[:2]
    else:
        selected_maps = installed

    report: Dict[str, Any] = {
        "quick": bool(quick),
        "installed_maps": installed,
        "selected_maps": selected_maps,
        "comparisons": [],
        "frenet_rivals": [],
    }

    best_params: Optional[Dict[str, Any]] = None
    if tune:
        tune_res = run_tune_sweep(
            map_name=selected_maps[0],
            max_speed=max_speed,
            seed=seed,
            verbose=verbose,
        )
        report["tune"] = tune_res
        if tune_res.get("best") is not None:
            best_params = dict(tune_res["best"]["params"])

    for map_name in selected_maps:
        lqr_rep = run_f1tenth_race(
            map_name=map_name,
            rivals=0,
            target_laps=2,
            max_steps=None,
            max_speed=max_speed,
            headless=True,
            seed=seed,
            verbose=False,
            slam_racing=True,
            controller="lqr",
            frenet_overtake=True,
            controller_params=best_params,
        )
        pp_rep = run_f1tenth_race(
            map_name=map_name,
            rivals=0,
            target_laps=2,
            max_steps=None,
            max_speed=max_speed,
            headless=True,
            seed=seed,
            verbose=False,
            slam_racing=True,
            controller="pure_pursuit",
            frenet_overtake=True,
        )
        map_rep = run_f1tenth_race(
            map_name=map_name,
            rivals=0,
            target_laps=2,
            max_steps=None,
            max_speed=max_speed,
            headless=True,
            seed=seed,
            verbose=False,
            slam_racing=True,
            controller="map",
            frenet_overtake=True,
        )
        lqr_sum = _summarize_run(lqr_rep)
        pp_sum = _summarize_run(pp_rep)
        map_sum = _summarize_run(map_rep)
        delta_lap2 = None
        if lqr_sum["lap2_sec"] is not None and pp_sum["lap2_sec"] is not None:
            delta_lap2 = round(float(lqr_sum["lap2_sec"]) - float(pp_sum["lap2_sec"]), 3)
        map_minus_pp_lap2 = None
        if map_sum["lap2_sec"] is not None and pp_sum["lap2_sec"] is not None:
            map_minus_pp_lap2 = round(float(map_sum["lap2_sec"]) - float(pp_sum["lap2_sec"]), 3)

        entry = {
            "map": map_name,
            "lqr": lqr_sum,
            "pure_pursuit": pp_sum,
            "map_controller": map_sum,
            "lqr_minus_pp_lap2_sec": delta_lap2,
            "map_minus_pp_lap2_sec": map_minus_pp_lap2,
        }
        report["comparisons"].append(entry)

        if verbose:
            print(
                f"[BENCH] {map_name:10s} | MAP lap2={map_sum['lap2_sec']}s col={map_sum['collisions']} | "
                f"LQR lap2={lqr_sum['lap2_sec']}s col={lqr_sum['collisions']} | "
                f"PP lap2={pp_sum['lap2_sec']}s col={pp_sum['collisions']} | "
                f"dLQR={delta_lap2}s | dMAP={map_minus_pp_lap2}s"
            )

    rival_maps = [selected_maps[0]] if quick else selected_maps
    for map_name in rival_maps:
        rival_rep = run_f1tenth_race(
            map_name=map_name,
            rivals=2,
            target_laps=2,
            max_steps=None,
            max_speed=max_speed,
            headless=True,
            seed=seed,
            verbose=False,
            slam_racing=True,
            controller="lqr",
            frenet_overtake=True,
            controller_params=best_params,
        )
        rival_sum = _summarize_run(rival_rep)
        report["frenet_rivals"].append(rival_sum)
        if verbose:
            print(
                f"[RIVALS] {map_name:10s} | 2-rival LQR+Frenet | ok={rival_sum['ok']} | "
                f"col={rival_sum['collisions']} | lap1={rival_sum['lap1_sec']}s | lap2={rival_sum['lap2_sec']}s"
            )

    return report


def main(argv: Optional[List[str]] = None) -> int:
    configure_windows_console_utf8()
    parser = argparse.ArgumentParser(description="Multi-map F1TENTH Gym LQR vs Pure-Pursuit & Frenet benchmark")
    parser.add_argument("--maps", nargs="+", default=None, help="Specific map names to evaluate")
    parser.add_argument("--quick", action="store_true", help="Fast smoke benchmark on first 2 installed maps")
    parser.add_argument("--max-speed", type=float, default=6.5, help="Maximum target speed m/s")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tune", action="store_true", help="Run deterministic zero-collision LQR parameter sweep")
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    args = parser.parse_args(argv)

    rep = run_benchmark(
        maps=args.maps,
        quick=args.quick,
        max_speed=args.max_speed,
        seed=args.seed,
        tune=args.tune,
        verbose=not args.json,
    )
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
