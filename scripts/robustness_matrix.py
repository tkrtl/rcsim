#!/usr/bin/env python3
"""
Domain Randomization Robustness Matrix Sweep for 1:10 Autonomous RC Simulator.

Sweeps lighting presets ("daylight_hall", "glare", "dim_indoor", "fog") x
tire grip coefficients (0.55, 0.75, 0.90) across both "fusion" (camera + LiDAR)
and "core" (pure LiDAR / optional camera) under realistic physics/sensor noise.

Supports:
  --quick        Fast 4x1x2 sweep across all 4 lighting presets (~25-30s for CI)
  --json         Emit pure JSON report to stdout
  --json-out     Write JSON report to disk
  --html <path>  Generate standalone dark-theme HTML heatmap report + summary KPIs
"""

from __future__ import annotations

import argparse
import contextlib
import copy
from datetime import datetime, timezone
import html as html_lib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import configure_windows_console_utf8, load_config
from headless_eval import run_headless_evaluation

LIGHTING_PRESETS: Tuple[str, ...] = ("daylight_hall", "glare", "dim_indoor", "fog")
TIRE_GRIP_MUS: Tuple[float, ...] = (0.55, 0.75, 0.90)
QUICK_TIRE_GRIP_MUS: Tuple[float, ...] = (0.55,)
BRAIN_TYPES: Tuple[str, ...] = ("fusion", "core")


def _atomic_write_text(path: Path, text: str) -> str:
    abs_path = path.resolve()
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = abs_path.with_name(f"{abs_path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, abs_path)
    return str(abs_path)


def _evaluate_cell(
    base_cfg: Dict[str, Any],
    brain: str,
    lighting_preset: str,
    tire_grip_mu: float,
    with_obstacles: bool,
    core_with_camera: bool,
    white_line_mode: Optional[bool],
    target_laps: int,
    max_seconds: Optional[float],
    seed: int,
) -> Dict[str, Any]:
    cell_cfg = copy.deepcopy(base_cfg)
    realism_section = dict(cell_cfg.get("realism") or {})
    realism_section["tire_grip_mu"] = float(tire_grip_mu)
    realism_section["lighting_preset"] = str(lighting_preset)
    realism_section["mode"] = "realistic"
    cell_cfg["realism"] = realism_section

    use_camera = True if brain == "fusion" else bool(core_with_camera)
    use_white_line = (brain == "fusion") if white_line_mode is None else bool(white_line_mode)
    if use_camera:
        dt_val = 0.05 if not with_obstacles else 0.04
        default_max_s = 42.0 if with_obstacles else 25.0
    else:
        dt_val = 0.02
        default_max_s = 35.0 if with_obstacles else 25.0
    resolved_max_s = float(default_max_s if max_seconds is None else max_seconds)

    t0 = time.perf_counter()
    rep = run_headless_evaluation(
        max_seconds=resolved_max_s,
        dt=dt_val,
        target_laps=int(target_laps),
        cfg=cell_cfg,
        verbose=False,
        with_obstacles=bool(with_obstacles),
        with_camera=use_camera,
        white_line_mode=use_white_line,
        brain_type=brain,
        realism="realistic",
        seed=int(seed),
    )
    wall_sec = round(time.perf_counter() - t0, 3)

    finished = bool(rep.get("finished") is True)
    laps_completed = int(rep.get("laps_completed", 0))
    collisions = int(rep.get("collisions", -1))
    cell_ok = bool(finished and collisions == 0 and laps_completed >= int(target_laps))

    return {
        "brain": brain,
        "lighting_preset": lighting_preset,
        "tire_grip_mu": round(float(tire_grip_mu), 3),
        "with_camera": use_camera,
        "white_line_mode": use_white_line,
        "with_obstacles": bool(with_obstacles),
        "realism": "realistic",
        "dt": dt_val,
        "finished": finished,
        "laps_completed": laps_completed,
        "best_lap_sec": rep.get("best_lap_sec"),
        "average_speed_mps": float(rep.get("average_speed_mps", 0.0)),
        "collisions": collisions,
        "wall_collisions": int(rep.get("wall_collisions", 0)),
        "obstacle_collisions": int(rep.get("obstacle_collisions", 0)),
        "competition_score": float(rep.get("competition_score", 0.0)),
        "grade": str(rep.get("grade", "F")),
        "steer_rms_rate_deg_s": float(rep.get("steer_rms_rate_deg_s", 0.0)),
        "wall_time_sec": wall_sec,
        "ok": cell_ok,
    }


def _compute_summary(cells: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(cells)
    if total == 0:
        return {
            "total_cells": 0,
            "passed_cells": 0,
            "failed_cells": 0,
            "pass_rate_pct": 0.0,
            "zero_collision_cells": 0,
            "total_collisions": 0,
            "avg_score": 0.0,
            "avg_speed_mps": 0.0,
            "min_best_lap_sec": None,
        }

    passed = sum(1 for c in cells if c.get("ok"))
    zero_col = sum(1 for c in cells if int(c.get("collisions", 1)) == 0)
    total_col = sum(int(c.get("collisions", 0)) for c in cells)
    avg_score = round(sum(float(c.get("competition_score", 0.0)) for c in cells) / total, 2)
    avg_speed = round(sum(float(c.get("average_speed_mps", 0.0)) for c in cells) / total, 3)
    best_laps = [float(c["best_lap_sec"]) for c in cells if c.get("best_lap_sec") is not None]

    return {
        "total_cells": total,
        "passed_cells": passed,
        "failed_cells": total - passed,
        "pass_rate_pct": round((passed / total) * 100.0, 1),
        "zero_collision_cells": zero_col,
        "total_collisions": total_col,
        "avg_score": avg_score,
        "avg_speed_mps": avg_speed,
        "min_best_lap_sec": round(min(best_laps), 3) if best_laps else None,
    }


def run_robustness_matrix(
    quick: bool = False,
    lighting_presets: Optional[Sequence[str]] = None,
    tire_grip_mus: Optional[Sequence[float]] = None,
    brains: Optional[Sequence[str]] = None,
    with_obstacles: bool = False,
    core_with_camera: bool = False,
    white_line_mode: Optional[bool] = None,
    seed: int = 42,
    target_laps: int = 1,
    max_seconds: Optional[float] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run the Domain Randomization lighting x tire_grip_mu x brain robustness matrix."""
    presets = list(lighting_presets) if lighting_presets else list(LIGHTING_PRESETS)
    for lp in presets:
        if lp not in LIGHTING_PRESETS:
            raise ValueError(f"Unsupported lighting_preset '{lp}'. Valid: {LIGHTING_PRESETS}")

    if tire_grip_mus is not None:
        mus = [float(m) for m in tire_grip_mus]
    else:
        mus = list(QUICK_TIRE_GRIP_MUS if quick else TIRE_GRIP_MUS)
    if not mus or any(m <= 0.0 for m in mus):
        raise ValueError("tire_grip_mus must contain positive values")

    brain_list = [str(b).strip().lower() for b in (brains or BRAIN_TYPES)]
    for b in brain_list:
        if b not in BRAIN_TYPES:
            raise ValueError(f"Unsupported brain '{b}'. Valid: {BRAIN_TYPES}")

    base_cfg = load_config()
    cells: List[Dict[str, Any]] = []
    started = time.perf_counter()

    redirect_ctx = contextlib.redirect_stdout(sys.stderr) if quiet else contextlib.nullcontext()
    with redirect_ctx:
        for brain in brain_list:
            for lp in presets:
                for mu in mus:
                    cell = _evaluate_cell(
                        base_cfg=base_cfg,
                        brain=brain,
                        lighting_preset=lp,
                        tire_grip_mu=mu,
                        with_obstacles=with_obstacles,
                        core_with_camera=core_with_camera,
                        white_line_mode=white_line_mode,
                        target_laps=target_laps,
                        max_seconds=max_seconds,
                        seed=seed,
                    )
                    cells.append(cell)

    summary = _compute_summary(cells)
    overall_ok = bool(cells) and all(bool(c["ok"]) for c in cells)
    return {
        "ok": overall_ok,
        "quick": bool(quick),
        "realism": "realistic",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "lighting_presets": presets,
        "tire_grip_mus": [round(m, 3) for m in mus],
        "brains": brain_list,
        "with_obstacles": bool(with_obstacles),
        "core_with_camera": bool(core_with_camera),
        "white_line_mode": white_line_mode,
        "duration_sec": round(time.perf_counter() - started, 3),
        "summary": summary,
        "cells": cells,
    }


def _cell_heat_style(cell: Optional[Dict[str, Any]]) -> str:
    if cell is None:
        return "background:#1e293b;color:#94a3b8;border-color:#334155;"
    if not cell.get("ok") or int(cell.get("collisions", 0)) > 0:
        return "background:rgba(225,29,72,0.22);color:#fecdd3;border-color:rgba(244,63,94,0.55);"
    score = float(cell.get("competition_score", 0.0))
    if score >= 95.0:
        return "background:rgba(16,185,129,0.22);color:#d1fae5;border-color:rgba(52,211,153,0.55);"
    if score >= 80.0:
        return "background:rgba(14,165,233,0.22);color:#e0f2fe;border-color:rgba(56,189,248,0.55);"
    return "background:rgba(245,158,11,0.22);color:#fef3c7;border-color:rgba(251,191,36,0.55);"


def render_robustness_html(report: Dict[str, Any]) -> str:
    """Render a standalone dark-theme HTML heatmap report from a robustness matrix result."""
    summary = report.get("summary") or {}
    presets = list(report.get("lighting_presets") or [])
    mus = [round(float(m), 3) for m in (report.get("tire_grip_mus") or [])]
    brains = list(report.get("brains") or [])
    cells = list(report.get("cells") or [])
    cell_lookup: Dict[Tuple[str, str, float], Dict[str, Any]] = {
        (str(c["brain"]), str(c["lighting_preset"]), round(float(c["tire_grip_mu"]), 3)): c
        for c in cells
    }

    overall_badge = (
        '<span class="badge pass">PASS</span>'
        if report.get("ok")
        else '<span class="badge fail">FAIL</span>'
    )
    mode_tag = "QUICK (CI)" if report.get("quick") else "FULL 4x3x2 MATRIX"
    min_lap = summary.get("min_best_lap_sec")
    min_lap_str = f"{float(min_lap):.2f}s" if min_lap is not None else "N/A"

    kpis = [
        ("Cells Passed", f"{summary.get('passed_cells', 0)} / {summary.get('total_cells', 0)}"),
        ("Pass Rate", f"{summary.get('pass_rate_pct', 0.0):.1f}%"),
        ("Zero-Collision Cells", f"{summary.get('zero_collision_cells', 0)} / {summary.get('total_cells', 0)}"),
        ("Avg Score", f"{summary.get('avg_score', 0.0):.1f}"),
        ("Avg Speed", f"{summary.get('avg_speed_mps', 0.0):.2f} m/s"),
        ("Fastest Lap", min_lap_str),
        ("Total Collisions", str(summary.get("total_collisions", 0))),
        ("Wall Time", f"{float(report.get('duration_sec', 0.0)):.2f}s"),
    ]
    kpi_html = "\n".join(
        f'<div class="kpi"><div class="kpi-label">{html_lib.escape(label)}</div>'
        f'<div class="kpi-val">{html_lib.escape(val)}</div></div>'
        for label, val in kpis
    )

    heatmap_sections: List[str] = []
    for brain in brains:
        header_cols = "".join(f"<th>mu = {mu:.2f}</th>" for mu in mus)
        rows_html: List[str] = []
        for lp in presets:
            tds: List[str] = []
            for mu in mus:
                cell = cell_lookup.get((brain, lp, mu))
                style = _cell_heat_style(cell)
                if cell is None:
                    inner = "<div class='cell-main'>N/A</div>"
                else:
                    lap_s = (
                        f"{float(cell['best_lap_sec']):.2f}s"
                        if cell.get("best_lap_sec") is not None
                        else "DNF"
                    )
                    status_txt = "PASS" if cell.get("ok") else "FAIL"
                    inner = (
                        f"<div class='cell-top'>"
                        f"<span>{html_lib.escape(status_txt)}</span>"
                        f"<span>{html_lib.escape(str(cell.get('grade', 'F')))} "
                        f"({float(cell.get('competition_score', 0.0)):.0f})</span>"
                        f"</div>"
                        f"<div class='cell-meta'>laps={int(cell.get('laps_completed', 0))} "
                        f"col={int(cell.get('collisions', 0))}</div>"
                        f"<div class='cell-meta'>lap={lap_s} | "
                        f"v={float(cell.get('average_speed_mps', 0.0)):.2f} m/s</div>"
                    )
                tds.append(f'<td class="heat-cell" style="{style}">{inner}</td>')
            rows_html.append(
                f"<tr><th>{html_lib.escape(lp)}</th>{''.join(tds)}</tr>"
            )
        sensor_note = "Camera + LiDAR Fusion" if brain == "fusion" else (
            "Core (LiDAR + Camera)" if report.get("core_with_camera") else "Core (Pure LiDAR)"
        )
        heatmap_sections.append(
            f'<section class="card">'
            f'<h2>Brain: {html_lib.escape(brain.upper())} '
            f'<span class="sub">({html_lib.escape(sensor_note)})</span></h2>'
            f'<table class="heatmap"><thead><tr><th>Lighting \\ Grip</th>{header_cols}</tr></thead>'
            f'<tbody>{"".join(rows_html)}</tbody></table></section>'
        )

    detail_rows: List[str] = []
    for c in cells:
        lap_s = f"{float(c['best_lap_sec']):.3f}" if c.get("best_lap_sec") is not None else "None"
        badge_cls = "pass" if c.get("ok") else "fail"
        badge_txt = "PASS" if c.get("ok") else "FAIL"
        detail_rows.append(
            "<tr>"
            f"<td>{html_lib.escape(str(c['brain']))}</td>"
            f"<td>{html_lib.escape(str(c['lighting_preset']))}</td>"
            f"<td>{float(c['tire_grip_mu']):.2f}</td>"
            f"<td><span class='badge {badge_cls}'>{badge_txt}</span></td>"
            f"<td>{int(c['laps_completed'])}</td>"
            f"<td>{lap_s}</td>"
            f"<td>{float(c['average_speed_mps']):.3f}</td>"
            f"<td>{int(c['collisions'])}</td>"
            f"<td>{float(c['competition_score']):.1f} ({html_lib.escape(str(c['grade']))})</td>"
            f"<td>{float(c['wall_time_sec']):.2f}s</td>"
            "</tr>"
        )

    generated_at = html_lib.escape(str(report.get("generated_at", "")))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RC Autonomous Sim - Domain Randomization Robustness Matrix</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{
    margin: 0; padding: 24px;
    background: #0b1120; color: #e2e8f0;
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 20px; padding-bottom: 16px; border-bottom: 1px solid #1e293b;
  }}
  h1 {{ margin: 0; font-size: 1.45rem; color: #f8fafc; }}
  .meta {{ font-size: 0.85rem; color: #94a3b8; margin-top: 4px; }}
  .badge {{
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    font-size: 0.78rem; font-weight: 700; letter-spacing: 0.04em;
  }}
  .badge.pass {{ background: rgba(16,185,129,0.22); color: #6ee7b7; border: 1px solid rgba(52,211,153,0.5); }}
  .badge.fail {{ background: rgba(244,63,94,0.22); color: #fda4af; border: 1px solid rgba(251,113,133,0.5); }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px; margin-bottom: 20px;
  }}
  .kpi {{
    background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 12px 14px;
  }}
  .kpi-label {{ font-size: 0.75rem; text-transform: uppercase; color: #94a3b8; letter-spacing: 0.05em; }}
  .kpi-val {{ font-size: 1.2rem; font-weight: 700; color: #38bdf8; margin-top: 4px; }}
  .card {{
    background: #111827; border: 1px solid #1f2937; border-radius: 12px;
    padding: 16px; margin-bottom: 20px; overflow-x: auto;
  }}
  h2 {{ margin: 0 0 12px 0; font-size: 1.05rem; color: #f1f5f9; }}
  .sub {{ color: #94a3b8; font-weight: 400; font-size: 0.88rem; }}
  table {{ width: 100%; border-collapse: separate; border-spacing: 8px; }}
  th, td {{ text-align: left; padding: 8px 10px; font-size: 0.86rem; }}
  thead th {{ color: #94a3b8; font-weight: 600; border-bottom: 1px solid #1f2937; }}
  tbody th {{ color: #cbd5e1; font-family: ui-monospace, monospace; }}
  .heat-cell {{
    border: 1px solid #334155; border-radius: 8px; min-width: 155px;
    font-family: ui-monospace, monospace;
  }}
  .cell-top {{ display: flex; justify-content: space-between; font-weight: 700; margin-bottom: 4px; }}
  .cell-meta {{ font-size: 0.78rem; opacity: 0.92; }}
  table.details {{ border-collapse: collapse; border-spacing: 0; }}
  table.details th, table.details td {{
    border-bottom: 1px solid #1e293b; padding: 7px 10px; font-family: ui-monospace, monospace;
  }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>Domain Randomization Robustness Matrix</h1>
      <div class="meta">Mode: {html_lib.escape(mode_tag)} | Realism: realistic | Generated: {generated_at}</div>
    </div>
    <div>{overall_badge}</div>
  </header>
  <section class="kpi-grid">{kpi_html}</section>
  {"".join(heatmap_sections)}
  <section class="card">
    <h2>Detailed Cell Metrics</h2>
    <table class="details">
      <thead>
        <tr>
          <th>Brain</th><th>Lighting</th><th>Grip mu</th><th>Status</th>
          <th>Laps</th><th>Best Lap (s)</th><th>Avg Speed (m/s)</th>
          <th>Collisions</th><th>Score</th><th>Wall Time</th>
        </tr>
      </thead>
      <tbody>{"".join(detail_rows)}</tbody>
    </table>
  </section>
</div>
</body>
</html>
"""


def write_robustness_html(report: Dict[str, Any], out_path: str) -> str:
    """Write standalone dark-theme HTML heatmap report atomically."""
    return _atomic_write_text(Path(out_path), render_robustness_html(report))


def print_robustness_summary(report: Dict[str, Any]) -> None:
    """Print concise human-readable robustness matrix summary table."""
    summary = report["summary"]
    print("=" * 92)
    print(
        f" ROBUSTNESS MATRIX | ok={report['ok']} | quick={report['quick']} "
        f"| passed={summary['passed_cells']}/{summary['total_cells']} "
        f"({summary['pass_rate_pct']}%) | avg_score={summary['avg_score']} "
        f"| {report['duration_sec']}s"
    )
    print("-" * 92)
    for c in report["cells"]:
        status = "PASS" if c["ok"] else "FAIL"
        lap_s = f"{c['best_lap_sec']:.2f}s" if c["best_lap_sec"] is not None else "None"
        print(
            f" [{status}] {c['brain']:<6s} {c['lighting_preset']:<13s} mu={c['tire_grip_mu']:.2f} "
            f"laps={c['laps_completed']} best={lap_s:<6s} v={c['average_speed_mps']:.2f}m/s "
            f"col={c['collisions']} score={c['competition_score']:>5.1f} ({c['grade']}) "
            f"wall={c['wall_time_sec']:.2f}s"
        )
    print("=" * 92)


def main(argv: Optional[Sequence[str]] = None) -> int:
    configure_windows_console_utf8()
    parser = argparse.ArgumentParser(
        description="Domain Randomization lighting x tire_grip_mu x brain robustness matrix"
    )
    parser.add_argument("--quick", action="store_true", help="Fast 4x1x2 CI smoke sweep")
    parser.add_argument("--lighting", nargs="+", default=None, choices=LIGHTING_PRESETS, help="Lighting presets")
    parser.add_argument("--mu", nargs="+", type=float, default=None, help="Tire grip mu values")
    parser.add_argument("--brains", nargs="+", default=None, choices=BRAIN_TYPES, help="Brains to evaluate")
    parser.add_argument("--with-obstacles", action="store_true", help="Include obstacles and signs")
    parser.add_argument("--core-with-camera", action="store_true", help="Enable camera on CoreRacingBrain cells")
    parser.add_argument("--white-line-mode", action="store_true", default=None, help="Force BEV white-line mode for all cells")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--json", action="store_true", help="Print JSON report to stdout")
    parser.add_argument("--json-out", default=None, help="Write JSON report to file")
    parser.add_argument("--html", default=None, help="Write dark-theme HTML heatmap report to file")
    args = parser.parse_args(argv)

    report = run_robustness_matrix(
        quick=args.quick,
        lighting_presets=args.lighting,
        tire_grip_mus=args.mu,
        brains=args.brains,
        with_obstacles=args.with_obstacles,
        core_with_camera=args.core_with_camera,
        white_line_mode=args.white_line_mode,
        seed=args.seed,
        quiet=bool(args.json),
    )

    if args.json_out:
        _atomic_write_text(
            Path(args.json_out), json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
    if args.html:
        written_html = write_robustness_html(report, args.html)
        report["html_path"] = written_html

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_robustness_summary(report)
        if args.html:
            print(f" HTML Heatmap: {report['html_path']}")

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
