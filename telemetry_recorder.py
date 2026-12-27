"""
Timestamped JSONL Telemetry Recorder, Schema Normalizer, Anomaly Detector & HTML Report Generator.

Provides a lightweight context-managed telemetry logger (`TelemetryRecorder`),
seamless Python + Web JSONL schema normalization inside `iter_telemetry_replay`,
`load_telemetry_log`, and `summarize_telemetry_log`, anomaly detection
(`detect_telemetry_anomalies`), self-contained HTML5/Canvas report generation
(`generate_html_report`), and a CLI entrypoint (`--html`, `--fail-on-anomaly`, `--json`).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union


PathLike = Union[str, Path]

ANOMALY_TYPES: Tuple[str, ...] = (
    "non_finite",
    "timestamp_regression",
    "timestamp_gap",
    "steer_rate_spike",
    "speed_stall",
    "near_collision",
    "collision_dip",
)

_NUMERIC_FIELDS: Tuple[str, ...] = (
    "t_sec",
    "x",
    "y",
    "heading_rad",
    "speed_mps",
    "steer_rad",
    "target_speed_mps",
    "min_front_dist_m",
)


def _json_default(obj: Any) -> Any:
    """Convert numpy-like scalar/array objects into standard JSON-serializable values."""
    if hasattr(obj, "item") and callable(obj.item):
        return obj.item()
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _coerce_float(value: Any, default: float = 0.0) -> float:
    """Coerce a raw telemetry field to float while preserving NaN/Inf for anomaly detection."""
    if value is None:
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def normalize_telemetry_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize a Python or Web-exported telemetry record to canonical Python keys.

    Supports Python schema (`t_sec`, `x`, `y`, `heading_rad`, `speed_mps`, `steer_rad`,
    `target_speed_mps`, `min_front_dist_m`, `status`) and Web UI schema (`t`, `x`, `y`,
    `heading`, `speed`, `steer`, `targetSpeed`, `minFront`, `status`) without mutating
    already-canonical records or dropping optional fields such as `extra`.
    """
    if not isinstance(record, dict):
        raise TypeError(f"Telemetry record must be a dict, got {type(record).__name__}")

    out = dict(record)

    t_raw = record["t_sec"] if "t_sec" in record else record.get("t", 0.0)
    x_raw = record.get("x", 0.0)
    y_raw = record.get("y", 0.0)
    hdg_raw = record["heading_rad"] if "heading_rad" in record else record.get("heading", 0.0)
    spd_raw = record["speed_mps"] if "speed_mps" in record else record.get("speed", 0.0)
    str_raw = record["steer_rad"] if "steer_rad" in record else record.get("steer", 0.0)
    tspd_raw = (
        record["target_speed_mps"]
        if "target_speed_mps" in record
        else record.get("targetSpeed", record.get("target_speed", 0.0))
    )
    if "min_front_dist_m" in record:
        mfd_raw = record["min_front_dist_m"]
    elif "minFront" in record:
        mfd_raw = record["minFront"]
    else:
        mfd_raw = record.get("min_front_dist", 0.0)

    out["t_sec"] = _coerce_float(t_raw, 0.0)
    out["x"] = _coerce_float(x_raw, 0.0)
    out["y"] = _coerce_float(y_raw, 0.0)
    out["heading_rad"] = _coerce_float(hdg_raw, 0.0)
    out["speed_mps"] = _coerce_float(spd_raw, 0.0)
    out["steer_rad"] = _coerce_float(str_raw, 0.0)
    out["target_speed_mps"] = _coerce_float(tspd_raw, 0.0)
    out["min_front_dist_m"] = _coerce_float(mfd_raw, 0.0)
    out["status"] = "" if record.get("status") is None else str(record.get("status"))
    return out


class TelemetryRecorder:
    """Context-managed newline-delimited JSON (JSONL) telemetry recorder."""

    def __init__(self, path: PathLike) -> None:
        self.path: Path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", encoding="utf-8")
        self._lock = threading.Lock()
        self._closed: bool = False
        self.record_count: int = 0

    def __enter__(self) -> "TelemetryRecorder":
        if self._closed or self._handle is None:
            raise ValueError("TelemetryRecorder cannot re-enter after being closed.")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False

    @staticmethod
    def _safe_float(val: float, default: float = 0.0) -> float:
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return default
        return fv if math.isfinite(fv) else default

    def record(
        self,
        t_sec: float,
        x: float,
        y: float,
        heading_rad: float,
        speed_mps: float,
        steer_rad: float,
        target_speed_mps: float,
        min_front_dist_m: float,
        status: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append a single timestamped telemetry record as one JSONL line."""
        entry: Dict[str, Any] = {
            "t_sec": self._safe_float(t_sec, 0.0),
            "x": self._safe_float(x, 0.0),
            "y": self._safe_float(y, 0.0),
            "heading_rad": self._safe_float(heading_rad, 0.0),
            "speed_mps": self._safe_float(speed_mps, 0.0),
            "steer_rad": self._safe_float(steer_rad, 0.0),
            "target_speed_mps": self._safe_float(target_speed_mps, 0.0),
            "min_front_dist_m": self._safe_float(min_front_dist_m, 0.0),
            "status": str(status),
        }
        if extra is not None:
            if isinstance(extra, dict):
                entry["extra"] = {
                    k: (self._safe_float(v, 0.0) if isinstance(v, float) and not math.isfinite(v) else v)
                    for k, v in extra.items()
                }
            else:
                entry["extra"] = extra

        line = json.dumps(entry, ensure_ascii=False, allow_nan=False, default=_json_default) + "\n"
        with self._lock:
            if self._closed or self._handle is None:
                raise ValueError("Cannot record to a closed TelemetryRecorder.")
            self._handle.write(line)
            self.record_count += 1

    def flush(self) -> None:
        """Flush buffered telemetry lines to disk if the stream is open."""
        with self._lock:
            if not self._closed and self._handle is not None:
                self._handle.flush()

    def close(self) -> None:
        """Flush and close the underlying file stream idempotently."""
        with self._lock:
            if not self._closed and self._handle is not None:
                try:
                    self._handle.flush()
                finally:
                    self._handle.close()
                    self._handle = None
                    self._closed = True


def iter_telemetry_replay(path: PathLike) -> Iterator[Dict[str, Any]]:
    """Yield normalized telemetry record dicts sequentially from a JSONL log file."""
    log_path = Path(path)
    with log_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"Telemetry line {line_no} in {log_path} must decode to a JSON object."
                )
            yield normalize_telemetry_record(parsed)


def load_telemetry_log(path: PathLike) -> List[Dict[str, Any]]:
    """Load and normalize all non-blank JSONL telemetry records from disk into a list."""
    return list(iter_telemetry_replay(path))


def summarize_telemetry_log(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute aggregate kinematic and safety metrics across Python or Web telemetry records."""
    items = [normalize_telemetry_record(rec) for rec in records]
    if not items:
        return {
            "count": 0,
            "duration_sec": 0.0,
            "avg_speed_mps": 0.0,
            "max_speed_mps": 0.0,
            "steer_rms_rate_deg_s": 0.0,
            "min_front_dist_m": 0.0,
        }

    timestamps = [float(rec["t_sec"]) for rec in items]
    speeds = [float(rec["speed_mps"]) for rec in items]
    steers = [float(rec["steer_rad"]) for rec in items]
    front_dists = [float(rec["min_front_dist_m"]) for rec in items]

    finite_ts = [t for t in timestamps if math.isfinite(t)]
    finite_speeds = [v for v in speeds if math.isfinite(v)]
    finite_dists = [d for d in front_dists if math.isfinite(d)]

    duration_sec = max(0.0, finite_ts[-1] - finite_ts[0]) if len(finite_ts) >= 2 else 0.0
    avg_speed_mps = (sum(finite_speeds) / len(finite_speeds)) if finite_speeds else 0.0
    max_speed_mps = max(finite_speeds) if finite_speeds else 0.0
    min_front_dist_m = min(finite_dists) if finite_dists else 0.0

    rates_deg_s: List[float] = []
    for idx in range(len(items) - 1):
        t0, t1 = timestamps[idx], timestamps[idx + 1]
        s0, s1 = steers[idx], steers[idx + 1]
        if not (math.isfinite(t0) and math.isfinite(t1) and math.isfinite(s0) and math.isfinite(s1)):
            continue
        dt = t1 - t0
        if dt > 1e-9:
            rates_deg_s.append(math.degrees((s1 - s0) / dt))

    if rates_deg_s:
        steer_rms_rate_deg_s = math.sqrt(sum(r * r for r in rates_deg_s) / len(rates_deg_s))
    else:
        steer_rms_rate_deg_s = 0.0

    return {
        "count": len(items),
        "duration_sec": float(duration_sec),
        "avg_speed_mps": float(avg_speed_mps),
        "max_speed_mps": float(max_speed_mps),
        "steer_rms_rate_deg_s": float(steer_rms_rate_deg_s),
        "min_front_dist_m": float(min_front_dist_m),
    }


def detect_telemetry_anomalies(
    records: Sequence[Dict[str, Any]],
    steer_rate_thresh_deg_s: float = 180.0,
    stall_speed_thresh_mps: float = 0.15,
    stall_target_speed_mps: float = 0.5,
    stall_min_duration_sec: float = 0.25,
    near_collision_dist_m: float = 0.25,
    collision_dist_m: float = 0.10,
    max_dt_gap_sec: float = 0.25,
) -> Dict[str, Any]:
    """
    Detect kinematic, timing, safety, and numerical anomalies in telemetry records.

    Detects:
      - `non_finite`: NaN / Inf in numeric fields
      - `timestamp_regression`: non-increasing timestamps (`dt <= 0`)
      - `timestamp_gap`: step gaps larger than `max_dt_gap_sec`
      - `steer_rate_spike`: steering rate magnitude exceeding `steer_rate_thresh_deg_s`
      - `speed_stall`: sustained near-zero speed while `target_speed_mps > stall_target_speed_mps`
      - `near_collision` / `collision_dip`: `min_front_dist_m` dips below safety thresholds
    """
    raw_items = list(records)
    items = [normalize_telemetry_record(rec) for rec in raw_items]
    counts: Dict[str, int] = {kind: 0 for kind in ANOMALY_TYPES}
    anomalies: List[Dict[str, Any]] = []

    def _add(
        kind: str,
        index: int,
        t_sec: float,
        severity: str,
        detail: str,
        value: Optional[float] = None,
    ) -> None:
        counts[kind] = counts.get(kind, 0) + 1
        entry: Dict[str, Any] = {
            "index": int(index),
            "t_sec": round(float(t_sec), 4) if math.isfinite(t_sec) else None,
            "type": kind,
            "severity": severity,
            "detail": detail,
        }
        if value is not None:
            entry["value"] = float(value) if math.isfinite(value) else str(value)
        anomalies.append(entry)

    # 1. Non-finite values, timestamp order/gaps, and steering-rate spikes
    for idx, rec in enumerate(items):
        t_val = float(rec["t_sec"])
        bad_fields = [k for k in _NUMERIC_FIELDS if not math.isfinite(float(rec[k]))]
        if bad_fields:
            _add(
                "non_finite",
                idx,
                t_val,
                "critical",
                f"Non-finite values in fields: {', '.join(bad_fields)}",
            )

        if idx > 0:
            prev = items[idx - 1]
            t_prev = float(prev["t_sec"])
            if math.isfinite(t_prev) and math.isfinite(t_val):
                dt = t_val - t_prev
                if dt <= 0.0:
                    _add(
                        "timestamp_regression",
                        idx,
                        t_val,
                        "warning",
                        f"Non-monotonic timestamp dt={dt:.4f}s (prev={t_prev:.4f}s -> curr={t_val:.4f}s)",
                        value=dt,
                    )
                elif dt > float(max_dt_gap_sec):
                    _add(
                        "timestamp_gap",
                        idx,
                        t_val,
                        "warning",
                        f"Timestamp gap dt={dt:.4f}s exceeded {max_dt_gap_sec:.2f}s",
                        value=dt,
                    )
                else:
                    s_prev = float(prev["steer_rad"])
                    s_curr = float(rec["steer_rad"])
                    if math.isfinite(s_prev) and math.isfinite(s_curr):
                        rate_deg_s = abs(math.degrees((s_curr - s_prev) / dt))
                        if rate_deg_s > float(steer_rate_thresh_deg_s):
                            _add(
                                "steer_rate_spike",
                                idx,
                                t_val,
                                "warning",
                                f"Steering rate spike {rate_deg_s:.1f} deg/s > {steer_rate_thresh_deg_s:.1f} deg/s",
                                value=rate_deg_s,
                            )

    # 2. Sustained speed stalls when target speed demands forward motion
    stall_start_idx: Optional[int] = None
    stall_start_t: float = 0.0
    for idx, rec in enumerate(items):
        t_val = float(rec["t_sec"])
        spd = float(rec["speed_mps"])
        tspd = float(rec["target_speed_mps"])
        is_stalled = (
            math.isfinite(t_val)
            and math.isfinite(spd)
            and math.isfinite(tspd)
            and tspd > float(stall_target_speed_mps)
            and abs(spd) < float(stall_speed_thresh_mps)
        )
        if is_stalled:
            if stall_start_idx is None:
                stall_start_idx = idx
                stall_start_t = t_val
        elif stall_start_idx is not None:
            prev_t = float(items[idx - 1]["t_sec"])
            dur = (prev_t - stall_start_t) if math.isfinite(prev_t) else 0.0
            if dur >= float(stall_min_duration_sec):
                _add(
                    "speed_stall",
                    stall_start_idx,
                    stall_start_t,
                    "warning",
                    f"Speed stalled (<{stall_speed_thresh_mps:.2f} m/s) for {dur:.2f}s while target > {stall_target_speed_mps:.2f} m/s",
                    value=dur,
                )
            stall_start_idx = None

    if stall_start_idx is not None and items:
        end_t = float(items[-1]["t_sec"])
        dur = (end_t - stall_start_t) if math.isfinite(end_t) else 0.0
        if dur >= float(stall_min_duration_sec):
            _add(
                "speed_stall",
                stall_start_idx,
                stall_start_t,
                "warning",
                f"Speed stalled (<{stall_speed_thresh_mps:.2f} m/s) for {dur:.2f}s while target > {stall_target_speed_mps:.2f} m/s",
                value=dur,
            )

    # 3. Collision and near-collision front-clearance dip episodes
    active_dip_kind: Optional[str] = None
    dip_start_idx = 0
    dip_start_t = 0.0
    dip_min_val = float("inf")

    def _flush_dip() -> None:
        nonlocal active_dip_kind, dip_min_val
        if active_dip_kind is None:
            return
        severity = "critical" if active_dip_kind == "collision_dip" else "warning"
        _add(
            active_dip_kind,
            dip_start_idx,
            dip_start_t,
            severity,
            f"Front clearance dipped to {dip_min_val:.3f}m",
            value=dip_min_val,
        )
        active_dip_kind = None
        dip_min_val = float("inf")

    for idx, (raw, rec) in enumerate(zip(raw_items, items)):
        has_dist_key = isinstance(raw, dict) and (
            raw.get("min_front_dist_m") is not None
            or raw.get("minFront") is not None
            or raw.get("min_front_dist") is not None
        )
        if not has_dist_key:
            _flush_dip()
            continue
        dist = float(rec["min_front_dist_m"])
        t_val = float(rec["t_sec"])
        if not math.isfinite(dist):
            _flush_dip()
            continue

        if dist <= float(collision_dist_m):
            kind: Optional[str] = "collision_dip"
        elif dist <= float(near_collision_dist_m):
            kind = "near_collision"
        else:
            kind = None

        if kind is None:
            _flush_dip()
        elif active_dip_kind is None:
            active_dip_kind = kind
            dip_start_idx = idx
            dip_start_t = t_val
            dip_min_val = dist
        elif kind == "collision_dip" and active_dip_kind == "near_collision":
            active_dip_kind = "collision_dip"
            dip_min_val = min(dip_min_val, dist)
        else:
            dip_min_val = min(dip_min_val, dist)

    _flush_dip()

    return {
        "ok": len(anomalies) == 0,
        "has_anomalies": len(anomalies) > 0,
        "anomaly_count": len(anomalies),
        "counts": counts,
        "anomalies": anomalies,
    }


def generate_html_report(jsonl_path: PathLike, out_html_path: PathLike) -> str:
    """Generate a self-contained HTML5/Canvas trajectory, time-series, and anomaly report."""
    records = load_telemetry_log(jsonl_path)
    summary = summarize_telemetry_log(records)
    anomaly_report = detect_telemetry_anomalies(records)

    out_path = Path(out_html_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    compact_points = [
        {
            "t": round(r["t_sec"], 4) if math.isfinite(r["t_sec"]) else None,
            "x": round(r["x"], 4) if math.isfinite(r["x"]) else None,
            "y": round(r["y"], 4) if math.isfinite(r["y"]) else None,
            "v": round(r["speed_mps"], 3) if math.isfinite(r["speed_mps"]) else None,
            "tv": round(r["target_speed_mps"], 3) if math.isfinite(r["target_speed_mps"]) else None,
            "sd": round(math.degrees(r["steer_rad"]), 2) if math.isfinite(r["steer_rad"]) else None,
            "mf": round(r["min_front_dist_m"], 3) if math.isfinite(r["min_front_dist_m"]) else None,
            "st": r["status"],
        }
        for r in records
    ]

    payload_json = json.dumps(
        {
            "source": str(Path(jsonl_path).name),
            "summary": summary,
            "anomaly_report": anomaly_report,
            "points": compact_points,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    anomaly_rows_html = []
    for item in anomaly_report["anomalies"]:
        sev = html.escape(str(item["severity"]))
        sev_cls = "badge-crit" if item["severity"] == "critical" else "badge-warn"
        t_str = "-" if item["t_sec"] is None else f"{item['t_sec']:.2f}s"
        anomaly_rows_html.append(
            "<tr>"
            f"<td>{item['index']}</td>"
            f"<td>{t_str}</td>"
            f"<td><code>{html.escape(str(item['type']))}</code></td>"
            f"<td><span class='badge {sev_cls}'>{sev.upper()}</span></td>"
            f"<td>{html.escape(str(item['detail']))}</td>"
            "</tr>"
        )
    if not anomaly_rows_html:
        anomaly_rows_html.append(
            "<tr><td colspan='5' class='empty'>No telemetry anomalies detected.</td></tr>"
        )

    status_badge = (
        "<span class='badge badge-ok'>CLEAN</span>"
        if anomaly_report["ok"]
        else f"<span class='badge badge-crit'>{anomaly_report['anomaly_count']} ANOMALIES</span>"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>RC Autonomous Sim Telemetry Report - {html.escape(Path(jsonl_path).name)}</title>
  <style>
    :root {{
      --bg: #0b101b;
      --panel: #121a2b;
      --border: #25344f;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --crit: #ef4444;
      --accent: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 24px;
      background: var(--bg); color: var(--text);
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }}
    h1, h2 {{ margin: 0 0 12px 0; font-weight: 700; }}
    .header {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 18px; }}
    .sub {{ color: var(--muted); font-size: 13px; }}
    .kpis {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 12px; margin-bottom: 18px;
    }}
    .card {{
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 10px; padding: 14px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-val {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: var(--accent); }}
    .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; margin-bottom: 18px; }}
    canvas {{ width: 100%; height: 320px; background: #090d16; border: 1px solid var(--border); border-radius: 8px; display: block; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--muted); font-size: 12px; text-transform: uppercase; }}
    .empty {{ text-align: center; color: var(--ok); padding: 16px; }}
    .badge {{ display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
    .badge-ok {{ background: rgba(34, 197, 94, 0.18); color: var(--ok); border: 1px solid var(--ok); }}
    .badge-warn {{ background: rgba(245, 158, 11, 0.18); color: var(--warn); border: 1px solid var(--warn); }}
    .badge-crit {{ background: rgba(239, 68, 68, 0.18); color: var(--crit); border: 1px solid var(--crit); }}
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Telemetry &amp; Safety Report</h1>
      <div class="sub">Source: <code>{html.escape(str(jsonl_path))}</code></div>
    </div>
    <div>{status_badge}</div>
  </div>

  <div class="kpis">
    <div class="card"><div class="kpi-label">Records</div><div class="kpi-val">{summary["count"]}</div></div>
    <div class="card"><div class="kpi-label">Duration</div><div class="kpi-val">{summary["duration_sec"]:.2f} s</div></div>
    <div class="card"><div class="kpi-label">Avg / Max Speed</div><div class="kpi-val">{summary["avg_speed_mps"]:.2f} / {summary["max_speed_mps"]:.2f} m/s</div></div>
    <div class="card"><div class="kpi-label">Steer RMS Rate</div><div class="kpi-val">{summary["steer_rms_rate_deg_s"]:.1f} deg/s</div></div>
    <div class="card"><div class="kpi-label">Min Front Dist</div><div class="kpi-val">{summary["min_front_dist_m"]:.2f} m</div></div>
    <div class="card"><div class="kpi-label">Anomalies</div><div class="kpi-val">{anomaly_report["anomaly_count"]}</div></div>
  </div>

  <div class="charts">
    <div class="card">
      <h2>2D Trajectory (Speed Colored)</h2>
      <canvas id="trajCanvas" width="760" height="360"></canvas>
    </div>
    <div class="card">
      <h2>Time Series: Speed, Target Speed &amp; Front Clearance</h2>
      <canvas id="tsCanvas" width="760" height="360"></canvas>
    </div>
  </div>

  <div class="card">
    <h2>Anomaly Summary</h2>
    <table>
      <thead><tr><th>Index</th><th>Time</th><th>Type</th><th>Severity</th><th>Detail</th></tr></thead>
      <tbody>
        {"".join(anomaly_rows_html)}
      </tbody>
    </table>
  </div>

  <script>
    const REPORT_DATA = {payload_json};
    (function renderCharts() {{
      const pts = REPORT_DATA.points.filter(p => p.x !== null && p.y !== null);
      const trajCanvas = document.getElementById("trajCanvas");
      const tctx = trajCanvas.getContext("2d");
      if (!pts.length) {{
        tctx.fillStyle = "#94a3b8";
        tctx.font = "14px sans-serif";
        tctx.fillText("No valid trajectory points.", 24, 40);
      }} else {{
        let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
        for (const p of pts) {{
          if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
          if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
        }}
        const pad = 28;
        const spanX = Math.max(1e-3, maxX - minX);
        const spanY = Math.max(1e-3, maxY - minY);
        const scale = Math.min((trajCanvas.width - 2 * pad) / spanX, (trajCanvas.height - 2 * pad) / spanY);
        const ox = (trajCanvas.width - spanX * scale) * 0.5;
        const oy = (trajCanvas.height - spanY * scale) * 0.5;
        const toPx = (p) => [ox + (p.x - minX) * scale, trajCanvas.height - (oy + (p.y - minY) * scale)];
        tctx.lineWidth = 2.5;
        for (let i = 1; i < pts.length; i++) {{
          const [x0, y0] = toPx(pts[i - 1]);
          const [x1, y1] = toPx(pts[i]);
          const ratio = Math.max(0, Math.min(1, (pts[i].v || 0) / 6.5));
          const r = Math.round(56 + 195 * ratio);
          const g = Math.round(189 + 40 * (1 - Math.abs(ratio - 0.5)));
          const b = Math.round(248 * (1 - ratio));
          tctx.strokeStyle = `rgb(${{r}},${{g}},${{b}})`;
          tctx.beginPath(); tctx.moveTo(x0, y0); tctx.lineTo(x1, y1); tctx.stroke();
        }}
        const [sx, sy] = toPx(pts[0]);
        const [ex, ey] = toPx(pts[pts.length - 1]);
        tctx.fillStyle = "#22c55e"; tctx.beginPath(); tctx.arc(sx, sy, 5, 0, Math.PI * 2); tctx.fill();
        tctx.fillStyle = "#f8fafc"; tctx.beginPath(); tctx.arc(ex, ey, 5, 0, Math.PI * 2); tctx.fill();
      }}

      const tsCanvas = document.getElementById("tsCanvas");
      const sctx = tsCanvas.getContext("2d");
      const validTs = REPORT_DATA.points.filter(p => p.t !== null);
      if (validTs.length < 2) {{
        sctx.fillStyle = "#94a3b8";
        sctx.font = "14px sans-serif";
        sctx.fillText("Not enough samples for time-series plot.", 24, 40);
      }} else {{
        const padL = 44, padR = 16, padT = 20, padB = 28;
        const gw = tsCanvas.width - padL - padR;
        const gh = tsCanvas.height - padT - padB;
        const tMin = validTs[0].t, tMax = Math.max(tMin + 1e-3, validTs[validTs.length - 1].t);
        const dataPeak = validTs.reduce((m, p) => Math.max(m, p.v || 0, p.tv || 0, p.mf || 0), 12.0);
        const maxVal = Math.max(12.0, Math.ceil(dataPeak / 3.0) * 3.0);
        sctx.strokeStyle = "#1e293b"; sctx.lineWidth = 1;
        for (let i = 0; i <= 4; i++) {{
          const tick = Math.round((maxVal * i) / 4);
          const py = padT + gh - (tick / maxVal) * gh;
          sctx.beginPath(); sctx.moveTo(padL, py); sctx.lineTo(padL + gw, py); sctx.stroke();
          sctx.fillStyle = "#94a3b8"; sctx.font = "11px monospace"; sctx.fillText(String(tick), 10, py + 4);
        }}
        function drawLine(getter, color) {{
          sctx.strokeStyle = color; sctx.lineWidth = 2; sctx.beginPath();
          let started = false;
          for (const p of validTs) {{
            const val = getter(p);
            if (val === null || val === undefined) continue;
            const px = padL + ((p.t - tMin) / (tMax - tMin)) * gw;
            const py = padT + gh - (Math.max(0, Math.min(maxVal, val)) / maxVal) * gh;
            if (!started) {{ sctx.moveTo(px, py); started = true; }} else {{ sctx.lineTo(px, py); }}
          }}
          sctx.stroke();
        }}
        drawLine(p => p.tv, "#64748b");
        drawLine(p => p.v, "#22c55e");
        drawLine(p => p.mf, "#f59e0b");
        sctx.font = "11px sans-serif";
        sctx.fillStyle = "#22c55e"; sctx.fillText("Speed (m/s)", padL + 8, padT + 14);
        sctx.fillStyle = "#94a3b8"; sctx.fillText("Target Speed", padL + 100, padT + 14);
        sctx.fillStyle = "#f59e0b"; sctx.fillText("Min Front (m)", padL + 195, padT + 14);
      }}
    }})();
  </script>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    return str(out_path)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for telemetry analysis and HTML reporting."""
    parser = argparse.ArgumentParser(description="Analyze Python/Web JSONL telemetry logs.")
    parser.add_argument("jsonl_path", help="Path to telemetry JSONL log file")
    parser.add_argument("--html", default=None, help="Output path for self-contained HTML report")
    parser.add_argument(
        "--fail-on-anomaly",
        action="store_true",
        help="Exit with code 1 if any telemetry anomaly is detected",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON summary and anomaly report")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run telemetry inspection, optional HTML report generation, and anomaly checks."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    records = load_telemetry_log(args.jsonl_path)
    summary = summarize_telemetry_log(records)
    anomalies = detect_telemetry_anomalies(records)

    html_path: Optional[str] = None
    if args.html:
        html_path = generate_html_report(args.jsonl_path, args.html)

    payload: Dict[str, Any] = {
        "jsonl_path": str(args.jsonl_path),
        "summary": summary,
        "anomalies": anomalies,
    }
    if html_path is not None:
        payload["html_path"] = html_path

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[telemetry] records={summary['count']} duration={summary['duration_sec']:.2f}s "
            f"avg_v={summary['avg_speed_mps']:.2f}m/s max_v={summary['max_speed_mps']:.2f}m/s "
            f"steer_rms={summary['steer_rms_rate_deg_s']:.1f}deg/s min_front={summary['min_front_dist_m']:.2f}m "
            f"anomalies={anomalies['anomaly_count']}"
        )
        if html_path is not None:
            print(f"[telemetry] HTML report written to {html_path}")

    if args.fail_on_anomaly and anomalies["anomaly_count"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
