#!/usr/bin/env python3
"""
Championship Autonomous Racing Stack Benchmark (100% Pure-Sensor, Zero-Oracle).

Evaluates:
1. Controller Showdown (6.5 m/s standard budget on Spielberg & Monza):
   Pure-Pursuit vs DARE LQR vs MAP (all on Min-Curvature QP + GGV + AMCL).
2. 4-Track Championship Time-Trial (11.5 m/s championship profile on
   Spielberg, Monza, Austin, Budapest; pure-sensor SLAM + AMCL + Min-Curvature QP + GGV + LQR).
3. 2-Rival Head-to-Head Overtaking (Spielberg & Monza with Predictive Spliner,
   oracle_rival=False).
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import configure_windows_console_utf8
from f1tenth_gym_runner import _ensure_f1tenth_map_compat, run_f1tenth_race
from scripts.multi_map_f1tenth_bench import _summarize_run, discover_installed_maps

DEFAULT_CHAMPIONSHIP_OUT = REPO_ROOT / "benchmarks" / "championship_results.json"


def _compute_gym_ref_lap_sec(map_name: str) -> Optional[float]:
    """
    Compute official f1tenth_gym reference raceline lap time strictly offline
    for post-hoc leaderboard comparison only (never shared with any controller).
    """
    try:
        import gymnasium as gym

        _ensure_f1tenth_map_compat(map_name)
        env = gym.make(
            "f1tenth_gym:f1tenth-v0",
            config={"map": map_name, "num_agents": 1, "model": "st"},
            render_mode=None,
        )
        try:
            track = getattr(env.unwrapped, "track", None)
            rl = getattr(track, "raceline", None) if track is not None else None
            if rl is None or getattr(rl, "vxs", None) is None:
                return None
            pts = np.column_stack([np.asarray(rl.xs, dtype=np.float64), np.asarray(rl.ys, dtype=np.float64)])
            vxs = np.asarray(rl.vxs, dtype=np.float64)
            ds = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
            v_avg = 0.5 * (vxs + np.roll(vxs, -1))
            return round(float(np.sum(ds / np.maximum(v_avg, 1e-6))), 3)
        finally:
            env.close()
    except Exception:
        return None


def _all_entries_ok(entries: List[Dict[str, Any]]) -> bool:
    return bool(entries) and all(
        bool(item.get("ok")) and int(item.get("collisions", 1)) == 0 for item in entries
    )


def run_championship_benchmark(
    maps: Optional[List[str]] = None,
    quick: bool = False,
    max_speed: float = 11.5,
    laps: int = 2,
    seed: int = 42,
    save_json: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run the 3-stage Championship Stack benchmark across official F1TENTH circuits."""
    installed = discover_installed_maps(maps)
    if not installed:
        raise RuntimeError("No installed F1TENTH maps found locally.")

    selected_maps = installed[:2] if quick else installed
    showdown_maps = selected_maps[:2]
    h2h_maps = selected_maps[:1] if quick else [m for m in ("Spielberg", "Monza") if m in selected_maps]
    if not h2h_maps:
        h2h_maps = selected_maps[:1]

    # 1. Controller Showdown at same 6.5 m/s standard budget
    controller_showdown: List[Dict[str, Any]] = []
    showdown_ok = True
    for map_name in showdown_maps:
        row: Dict[str, Any] = {"map": map_name, "controllers": {}}
        best_ctrl = None
        best_lap2 = float("inf")
        for ctrl_name in ("pure_pursuit", "lqr", "map", "mpcc"):
            rep = run_f1tenth_race(
                map_name=map_name,
                rivals=0,
                target_laps=int(laps),
                max_steps=None,
                max_speed=6.5,
                headless=True,
                seed=int(seed),
                verbose=False,
                oracle_rival=False,
                slam_racing=True,
                controller=ctrl_name,
                frenet_overtake=True,
                race_profile="standard",
            )
            summary = _summarize_run(rep)
            summary["slam_info"] = rep.get("slam_info")
            row["controllers"][ctrl_name] = summary
            if not (summary["ok"] and summary["collisions"] == 0):
                showdown_ok = False
            if summary["lap2_sec"] is not None and float(summary["lap2_sec"]) < best_lap2:
                best_lap2 = float(summary["lap2_sec"])
                best_ctrl = ctrl_name
        row["fastest_controller"] = best_ctrl
        row["fastest_lap2_sec"] = round(best_lap2, 3) if best_ctrl is not None else None
        controller_showdown.append(row)
        if verbose:
            c = row["controllers"]
            print(
                f"[SHOWDOWN 6.5 m/s] {map_name:10s} | "
                f"MAP={c['map']['lap2_sec']}s | MPCC={c['mpcc']['lap2_sec']}s | "
                f"LQR={c['lqr']['lap2_sec']}s | PP={c['pure_pursuit']['lap2_sec']}s | winner={best_ctrl}"
            )

    # 2. 4-Track Championship Time-Trial (100% pure-sensor SLAM, 11.5 m/s)
    championship_time_trial: List[Dict[str, Any]] = []
    for map_name in selected_maps:
        rep = run_f1tenth_race(
            map_name=map_name,
            rivals=0,
            target_laps=int(laps),
            max_steps=None,
            max_speed=float(max_speed),
            headless=True,
            seed=int(seed),
            verbose=False,
            oracle_rival=False,
            slam_racing=True,
            controller="lqr",
            frenet_overtake=True,
            race_profile="championship",
        )
        entry = _summarize_run(rep)
        entry["race_profile"] = rep.get("race_profile", "championship")
        entry["max_speed_mps"] = rep.get("max_speed_mps")
        entry["slam_info"] = rep.get("slam_info")
        ref_sec = _compute_gym_ref_lap_sec(map_name)
        entry["gym_ref_lap_sec"] = ref_sec
        if ref_sec is not None and entry["lap2_sec"] is not None:
            entry["delta_vs_gym_ref_sec"] = round(float(entry["lap2_sec"]) - ref_sec, 3)
        else:
            entry["delta_vs_gym_ref_sec"] = None
        if entry["lap1_sec"] is not None and entry["lap2_sec"] is not None:
            l1 = float(entry["lap1_sec"])
            l2 = float(entry["lap2_sec"])
            entry["slam_improvement_sec"] = round(l1 - l2, 3)
            entry["slam_improvement_pct"] = round(100.0 * (l1 - l2) / max(1e-6, l1), 2)
        championship_time_trial.append(entry)
        if verbose:
            print(
                f"[CHAMPIONSHIP]     {map_name:10s} | ok={entry['ok']} | col={entry['collisions']} | "
                f"lap1={entry['lap1_sec']}s -> lap2={entry['lap2_sec']}s | "
                f"max_v={entry['max_speed_mps']} m/s | gym_ref={ref_sec}s"
            )

    # 3. 2-Rival Head-to-Head with Predictive Spliner (oracle_rival=False)
    head_to_head_rivals: List[Dict[str, Any]] = []
    for map_name in h2h_maps:
        rep = run_f1tenth_race(
            map_name=map_name,
            rivals=2,
            target_laps=int(laps),
            max_steps=None,
            max_speed=float(max_speed),
            headless=True,
            seed=int(seed),
            verbose=False,
            oracle_rival=False,
            slam_racing=True,
            controller="lqr",
            frenet_overtake=True,
            race_profile="championship",
        )
        entry = _summarize_run(rep)
        entry["race_profile"] = rep.get("race_profile", "championship")
        entry["max_speed_mps"] = rep.get("max_speed_mps")
        entry["oracle_rival"] = False
        head_to_head_rivals.append(entry)
        if verbose:
            print(
                f"[H2H 2-RIVALS]     {map_name:10s} | ok={entry['ok']} | col={entry['collisions']} | "
                f"lap1={entry['lap1_sec']}s -> lap2={entry['lap2_sec']}s | max_v={entry['max_speed_mps']} m/s"
            )

    time_trial_ok = _all_entries_ok(championship_time_trial)
    h2h_ok = _all_entries_ok(head_to_head_rivals)
    overall_ok = bool(showdown_ok and time_trial_ok and h2h_ok)

    report: Dict[str, Any] = {
        "ok": overall_ok,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "quick": bool(quick),
        "laps": int(laps),
        "championship_max_speed_mps": float(max_speed),
        "seed": int(seed),
        "oracle_rival": False,
        "installed_maps": installed,
        "selected_maps": selected_maps,
        "controller_showdown": controller_showdown,
        "championship_time_trial": championship_time_trial,
        "head_to_head_rivals": head_to_head_rivals,
        "summary": {
            "showdown_ok": bool(showdown_ok),
            "time_trial_ok": bool(time_trial_ok),
            "h2h_ok": bool(h2h_ok),
            "total_collisions": int(
                sum(
                    sum(int(c.get("collisions", 0)) for c in row["controllers"].values())
                    for row in controller_showdown
                )
                + sum(int(e.get("collisions", 0)) for e in championship_time_trial)
                + sum(int(e.get("collisions", 0)) for e in head_to_head_rivals)
            ),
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
        description="Championship Autonomous Racing Stack 4-Track + 2-Rival Pure-Sensor Benchmark"
    )
    parser.add_argument("--maps", nargs="+", default=None, help="Specific F1TENTH map names")
    parser.add_argument("--quick", action="store_true", help="Fast smoke sweep (Spielberg + Monza)")
    parser.add_argument("--max-speed", type=float, default=11.5, help="Championship max speed m/s (default: 11.5)")
    parser.add_argument("--laps", type=int, default=2, help="Laps per evaluation (default: 2, f1tenth_gym episode limit)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42)")
    parser.add_argument(
        "--save-json",
        type=str,
        default=str(DEFAULT_CHAMPIONSHIP_OUT),
        help="Output JSON path (pass empty string to skip saving)",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    args = parser.parse_args(argv)

    save_target = args.save_json if args.save_json else None
    rep = run_championship_benchmark(
        maps=args.maps,
        quick=args.quick,
        max_speed=args.max_speed,
        laps=args.laps,
        seed=args.seed,
        save_json=save_target,
        verbose=not args.json,
    )
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print("=" * 80)
        print(
            f" CHAMPIONSHIP BENCHMARK | ok={rep['ok']} | total_col={rep['summary']['total_collisions']} | "
            f"maps={rep['selected_maps']}"
        )
        print("=" * 80)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
