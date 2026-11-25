"""
Timestamped JSONL Telemetry Recorder & Replay Utilities.

Provides a lightweight context-managed telemetry logger (`TelemetryRecorder`)
along with JSONL loading, sequential replay iteration, and summary metrics.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union


PathLike = Union[str, Path]


def _json_default(obj: Any) -> Any:
    """Convert numpy-like scalar/array objects into standard JSON-serializable values."""
    if hasattr(obj, "item") and callable(obj.item):
        return obj.item()
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class TelemetryRecorder:
    """Context-managed newline-delimited JSON (JSONL) telemetry recorder."""

    def __init__(self, path: PathLike) -> None:
        self.path: Path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", encoding="utf-8")
        self._closed: bool = False
        self.record_count: int = 0

    def __enter__(self) -> "TelemetryRecorder":
        if self._closed or self._handle is None:
            raise ValueError("TelemetryRecorder cannot re-enter after being closed.")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False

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
        if self._closed or self._handle is None:
            raise ValueError("Cannot record to a closed TelemetryRecorder.")

        entry: Dict[str, Any] = {
            "t_sec": float(t_sec),
            "x": float(x),
            "y": float(y),
            "heading_rad": float(heading_rad),
            "speed_mps": float(speed_mps),
            "steer_rad": float(steer_rad),
            "target_speed_mps": float(target_speed_mps),
            "min_front_dist_m": float(min_front_dist_m),
            "status": str(status),
        }
        if extra is not None:
            entry["extra"] = dict(extra) if isinstance(extra, dict) else extra

        self._handle.write(json.dumps(entry, ensure_ascii=False, default=_json_default) + "\n")
        self.record_count += 1

    def flush(self) -> None:
        """Flush buffered telemetry lines to disk if the stream is open."""
        if not self._closed and self._handle is not None:
            self._handle.flush()

    def close(self) -> None:
        """Flush and close the underlying file stream idempotently."""
        if not self._closed and self._handle is not None:
            try:
                self._handle.flush()
            finally:
                self._handle.close()
                self._handle = None
                self._closed = True


def iter_telemetry_replay(path: PathLike) -> Iterator[Dict[str, Any]]:
    """Yield parsed telemetry record dicts sequentially from a JSONL log file."""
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
            yield parsed


def load_telemetry_log(path: PathLike) -> List[Dict[str, Any]]:
    """Load all non-blank JSONL telemetry records from disk into a list."""
    return list(iter_telemetry_replay(path))


def summarize_telemetry_log(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute aggregate kinematic and safety metrics across telemetry records."""
    items = list(records)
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

    duration_sec = max(0.0, timestamps[-1] - timestamps[0])
    avg_speed_mps = sum(speeds) / len(speeds)
    max_speed_mps = max(speeds)
    min_front_dist_m = min(front_dists)

    rates_deg_s: List[float] = []
    for idx in range(len(items) - 1):
        dt = timestamps[idx + 1] - timestamps[idx]
        if dt > 1e-9:
            rates_deg_s.append(math.degrees((steers[idx + 1] - steers[idx]) / dt))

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
