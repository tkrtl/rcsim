#!/usr/bin/env python3
"""
AutoDRIVE RoboRacer Unity simülatörüne ROS 2 olmadan doğrudan bağlanan köprü modülü.

İki çalışma modu destekler:
  1. `server` (Varsayılan — Resmi AutoDRIVE RoboRacer 2026-IROS Unity Binary ile uyumlu):
     Python saf RFC 6455 WebSocket + Engine.IO v3 / Socket.IO v2 sunucusu olarak 4567 portunda
     dinler; Unity simülatöründen gelen `"Bridge"` olayındaki Base64 JPEG kamera,
     Base64+GZIP 1080 ışınlı LiDAR ve hız/konum telemetrisini çözer; `CoreRacingBrain` ile
     komut hesaplayıp `"Bridge"` üzerinden `"V1 Throttle"`, `"V1 Steering"`, `"V1 Reset"` yanıtlar.
  2. `client` (Eski/Özel Socket.IO v4 sunucu uyumluluğu):
     Dış bir Socket.IO sunucusuna `python-socketio` istemcisi olarak bağlanır (`front_camera_image`,
     `lidar_range_array`, `speed`, `ips`).
"""

import argparse
import base64
import glob
import gzip
import hashlib
import json
import math
import os
import socket
import struct
import subprocess
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from config import BASE_DIR, configure_windows_console_utf8, has_gui_display, load_config
from core_racing_brain import ControlOutput, CoreRacingBrain
from ros2_online_race_node import (
    DeadmanSafetyWatchdog,
    SCAN_WATCHDOG_TIMEOUT_SEC,
    VALID_RACE_PHASES,
    apply_race_phase_profile,
    is_valid_lidar_scan,
    make_safe_stop_control,
    normalize_race_phase,
)
from sim_hud import OpenCVHUD
from telemetry_recorder import TelemetryRecorder

try:
    import socketio
except ImportError:
    socketio = None

STEER_TOPIC = "autodrive/roboracer_1/steering_command"
THROTTLE_TOPIC = "autodrive/roboracer_1/throttle_command"
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _extract_value(data: Any, keys) -> Any:
    if isinstance(data, dict):
        for key in keys:
            if key in data and data[key] is not None:
                return data[key]
        if len(data) == 1:
            return next(iter(data.values()))
    if isinstance(data, (list, tuple)) and len(data) == 1:
        return data[0]
    return data


def _safe_float_token(tok: Any, default: float = 0.0) -> float:
    if tok is None:
        return float(default)
    if isinstance(tok, (int, float)):
        val = float(tok)
        return val if math.isfinite(val) else float(default)
    text = str(tok).strip().replace(",", ".")
    try:
        val = float(text)
        return val if math.isfinite(val) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _parse_float_vector(raw: Any, min_len: int = 1) -> np.ndarray:
    """Boşlukla ayrılmış Unity vektör dizgesini (örn. '1.2 0.3 0.0' veya Türkçe virgüllü) çözer."""
    if raw is None:
        return np.zeros(min_len, dtype=np.float32)
    if isinstance(raw, np.ndarray):
        arr = raw.astype(np.float32).ravel()
    elif isinstance(raw, (list, tuple)):
        arr = np.array([_safe_float_token(x, 0.0) for x in raw], dtype=np.float32)
    elif isinstance(raw, str):
        text = raw.strip().replace(",", ".")
        if not text:
            arr = np.zeros(0, dtype=np.float32)
        else:
            arr = np.fromstring(text, dtype=np.float32, sep=" ")
    else:
        arr = np.zeros(0, dtype=np.float32)

    if arr.size < min_len:
        padded = np.zeros(min_len, dtype=np.float32)
        if arr.size > 0:
            padded[: arr.size] = arr
        return padded
    return arr


def decode_base64_image(data: Any) -> Optional[np.ndarray]:
    """Base64 string, data URL, bytes veya {'image': ...} paketini BGR görüntüye çevirir."""
    payload = _extract_value(
        data,
        ("V1 Front Camera Image", "front_camera_image", "image", "camera", "data", "frame"),
    )
    if isinstance(payload, np.ndarray):
        return payload
    if isinstance(payload, list) and payload:
        payload = payload[0]

    raw = None
    if isinstance(payload, bytes):
        raw = payload
        if raw[:2] == b"\xff\xd8" or raw[:8] == b"\x89PNG\r\n\x1a\n":
            return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    elif isinstance(payload, str):
        text = payload.strip()
        if "," in text and text.lower().startswith("data:"):
            text = text.split(",", 1)[1]
        try:
            raw = base64.b64decode(text, validate=False)
        except Exception:
            return None
    if not raw:
        return None
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)


def parse_lidar_ranges(data: Any, max_range: float = 12.0) -> Optional[np.ndarray]:
    """1080 noktalı LiDAR dizisini veya {'d': ...} sözlüklerini güvenli float dizisine çevirir."""
    payload = _extract_value(
        data, ("lidar_range_array", "ranges", "lidar", "scan", "data")
    )
    if payload is None:
        return None
    if isinstance(payload, np.ndarray):
        values = payload.astype(np.float32).ravel()
    elif isinstance(payload, (list, tuple)):
        if payload and isinstance(payload[0], dict):
            values = np.array(
                [float(item.get("d", max_range)) for item in payload if isinstance(item, dict)],
                dtype=np.float32,
            )
        else:
            try:
                values = np.asarray(payload, dtype=np.float32).ravel()
            except (TypeError, ValueError):
                return None
    else:
        return None

    if values.size < 10:
        return None
    values = np.where(np.isfinite(values) & (values > 0.02), values, max_range)
    return np.clip(values, 0.05, float(max_range))


def decode_autodrive_gzip_lidar(data: Any, max_range: float = 10.0) -> Optional[np.ndarray]:
    """
    Resmi AutoDRIVE Unity 'V1 LIDAR Range Array' paketini (Base64 + GZIP -> '\n' ayrılmış float)
    çözer. Liste/ndarray biçimi gelirse `parse_lidar_ranges` yedeğine düşer.
    """
    if data is None:
        return None
    if isinstance(data, (list, tuple, np.ndarray)):
        return parse_lidar_ranges(data, max_range=max_range)

    raw_bytes: Optional[bytes] = None
    if isinstance(data, bytes):
        raw_bytes = data
    elif isinstance(data, str):
        text = data.strip()
        if not text:
            return None
        try:
            raw_bytes = base64.b64decode(text, validate=False)
        except Exception:
            raw_bytes = None
    if not raw_bytes:
        return None

    try:
        if raw_bytes[:2] == b"\x1f\x8b":
            decoded_txt = gzip.decompress(raw_bytes).decode("utf-8", errors="ignore")
        else:
            try:
                decoded_txt = gzip.decompress(raw_bytes).decode("utf-8", errors="ignore")
            except Exception:
                decoded_txt = raw_bytes.decode("utf-8", errors="ignore")
    except Exception:
        return None

    decoded_txt = decoded_txt.replace(",", ".").strip()
    if not decoded_txt:
        return None
    if "\n" in decoded_txt:
        values = np.fromstring(decoded_txt, dtype=np.float32, sep="\n")
    else:
        values = np.fromstring(decoded_txt, dtype=np.float32, sep=" ")
    if values.size < 10:
        return None
    values = np.where(np.isfinite(values) & (values > 0.03), values, float(max_range))
    return np.clip(values, 0.05, float(max_range))


def parse_imu_yaw_rate(data: Any) -> Optional[float]:
    """IMU / açısal hız paketlerinden Z-ekseni (yaw rate, rad/s) bilgisini çözer; yoksa None döner."""
    if data is None:
        return None
    if isinstance(data, dict):
        for nested_key in ("angular_velocity", "imu", "data", "value"):
            if nested_key in data and data[nested_key] is not None:
                parsed = parse_imu_yaw_rate(data[nested_key])
                if parsed is not None:
                    return parsed
        for scalar_key in ("yaw_rate_rad_s", "yaw_rate_rps", "yaw_rate", "gyro_z", "wz", "z"):
            if scalar_key in data and data[scalar_key] is not None:
                val = _safe_float_token(data[scalar_key], float("nan"))
                if math.isfinite(val):
                    return float(val)
        return None
    if isinstance(data, (int, float)):
        val = float(data)
        return val if math.isfinite(val) else None
    if isinstance(data, str):
        text = data.strip().replace(",", ".")
        if not text:
            return None
        arr = np.fromstring(text, dtype=np.float32, sep=" ")
        if arr.size >= 3 and math.isfinite(float(arr[2])):
            return float(arr[2])
        if arr.size == 1 and math.isfinite(float(arr[0])):
            return float(arr[0])
        return None
    if isinstance(data, (list, tuple, np.ndarray)):
        arr = _parse_float_vector(data, min_len=0)
        if arr.size >= 3 and math.isfinite(float(arr[2])):
            return float(arr[2])
        if arr.size == 1 and math.isfinite(float(arr[0])):
            return float(arr[0])
    return None


def parse_imu_lat_accel(data: Any) -> Optional[float]:
    """IMU / doğrusal ivme paketlerinden Y-ekseni (lat_accel, m/s^2) bilgisini çözer; yoksa None döner."""
    if data is None:
        return None
    if isinstance(data, dict):
        for nested_key in ("linear_acceleration", "imu", "data", "value"):
            if nested_key in data and data[nested_key] is not None:
                parsed = parse_imu_lat_accel(data[nested_key])
                if parsed is not None:
                    return parsed
        for scalar_key in ("lat_accel_mps2", "ay", "y"):
            if scalar_key in data and data[scalar_key] is not None:
                val = _safe_float_token(data[scalar_key], float("nan"))
                if math.isfinite(val):
                    return float(val)
        return None
    if isinstance(data, str):
        text = data.strip().replace(",", ".")
        if not text:
            return None
        arr = np.fromstring(text, dtype=np.float32, sep=" ")
        if arr.size >= 2 and math.isfinite(float(arr[1])):
            return float(arr[1])
        return None
    if isinstance(data, (list, tuple, np.ndarray)):
        arr = _parse_float_vector(data, min_len=0)
        if arr.size >= 2 and math.isfinite(float(arr[1])):
            return float(arr[1])
    return None


def _quaternion_to_yaw(quat: Any) -> float:
    """Kuaterniyon [qx, qy, qz, qw] bileşenlerinden düzlemsel Z-ekseni yaw açısını (radyan) döndürür."""
    try:
        qx, qy, qz, qw = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    except (TypeError, ValueError, IndexError):
        return 0.0
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return float(yaw) if math.isfinite(yaw) else 0.0


def _write_telemetry_record(
    bridge_obj: Any,
    now_monotonic: float,
    x: float,
    y: float,
    heading_rad: float,
    speed_mps: float,
    ctrl: ControlOutput,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Thread-safe helper that writes a bridge control frame to an optional TelemetryRecorder."""
    recorder = getattr(bridge_obj, "telemetry_recorder", None)
    if recorder is None:
        return
    if getattr(recorder, "_closed", False):
        return
    t0 = getattr(bridge_obj, "_telemetry_t0", None)
    if t0 is None:
        t0 = float(now_monotonic)
        bridge_obj._telemetry_t0 = t0
    recorder.record(
        t_sec=max(0.0, float(now_monotonic) - float(t0)),
        x=float(x),
        y=float(y),
        heading_rad=float(heading_rad),
        speed_mps=float(speed_mps),
        steer_rad=float(ctrl.steering_rad),
        target_speed_mps=float(ctrl.target_speed_mps),
        min_front_dist_m=float(ctrl.min_front_dist_m),
        status=str(ctrl.status_text),
        extra=extra,
    )


def _record_bridge_telemetry(
    bridge_obj: Any,
    now_monotonic: float,
    x: float,
    y: float,
    heading_rad: float,
    speed_mps: float,
    ctrl: ControlOutput,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    lock = getattr(bridge_obj, "_telemetry_lock", None)
    if lock is not None:
        with lock:
            _write_telemetry_record(bridge_obj, now_monotonic, x, y, heading_rad, speed_mps, ctrl, extra)
    else:
        _write_telemetry_record(bridge_obj, now_monotonic, x, y, heading_rad, speed_mps, ctrl, extra)


def _close_bridge_telemetry(bridge_obj: Any) -> None:
    """Thread-safely close an attached TelemetryRecorder if present."""
    recorder = getattr(bridge_obj, "telemetry_recorder", None)
    if recorder is None:
        return
    lock = getattr(bridge_obj, "_telemetry_lock", None)
    if lock is not None:
        with lock:
            try:
                recorder.close()
            except Exception:
                pass
    else:
        try:
            recorder.close()
        except Exception:
            pass


def parse_autodrive_bridge_packet(
    data: Dict[str, Any],
    max_range: float = 10.0,
    decode_sensors: bool = True,
) -> Dict[str, Any]:
    """Resmi AutoDRIVE RoboRacer 2026-IROS `'Bridge'` Socket.IO telemetri sözlüğünü çözer."""
    if not isinstance(data, dict):
        return {
            "frame": None,
            "ranges": None,
            "speed_mps": 0.0,
            "position": [0.0, 0.0, 0.0],
            "quaternion": [0.0, 0.0, 0.0, 1.0],
            "angular_velocity": [0.0, 0.0, 0.0],
            "linear_acceleration": [0.0, 0.0, 0.0],
            "yaw_rate_rad_s": None,
            "lat_accel_mps2": 0.0,
            "throttle": 0.0,
            "steering": 0.0,
            "lidar_scan_rate": 40.0,
            "lap_count": 0,
            "lap_time": 0.0,
            "last_lap_time": 0.0,
            "best_lap_time": 0.0,
            "collisions": 0,
        }

    frame = (
        decode_base64_image(data["V1 Front Camera Image"])
        if decode_sensors and data.get("V1 Front Camera Image")
        else None
    )
    ranges = (
        decode_autodrive_gzip_lidar(data["V1 LIDAR Range Array"], max_range=max_range)
        if decode_sensors and data.get("V1 LIDAR Range Array") is not None
        else None
    )
    lin_vel = _parse_float_vector(data.get("V1 Linear Velocity"), min_len=3)
    speed_mps = float(math.hypot(float(lin_vel[0]), float(lin_vel[1])))
    lin_acc = _parse_float_vector(data.get("V1 Linear Acceleration"), min_len=3)
    lat_accel_mps2 = float(lin_acc[1]) if math.isfinite(float(lin_acc[1])) else 0.0
    pos = _parse_float_vector(data.get("V1 Position"), min_len=3)
    quat = _parse_float_vector(data.get("V1 Orientation Quaternion"), min_len=4)
    raw_ang_vel = data.get("V1 Angular Velocity")
    ang_vel = _parse_float_vector(raw_ang_vel, min_len=3)
    yaw_rate_rad_s = parse_imu_yaw_rate(raw_ang_vel)
    if yaw_rate_rad_s is None:
        for fallback_key in ("V1 IMU", "yaw_rate_rad_s", "imu", "angular_velocity"):
            if data.get(fallback_key) is not None:
                yaw_rate_rad_s = parse_imu_yaw_rate(data.get(fallback_key))
                if yaw_rate_rad_s is not None:
                    break

    return {
        "frame": frame,
        "ranges": ranges,
        "speed_mps": speed_mps,
        "position": [float(pos[0]), float(pos[1]), float(pos[2])],
        "quaternion": [float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])],
        "angular_velocity": [float(ang_vel[0]), float(ang_vel[1]), float(ang_vel[2])],
        "linear_acceleration": [float(lin_acc[0]), float(lin_acc[1]), float(lin_acc[2])],
        "yaw_rate_rad_s": yaw_rate_rad_s,
        "lat_accel_mps2": lat_accel_mps2,
        "throttle": _safe_float_token(data.get("V1 Throttle"), 0.0),
        "steering": _safe_float_token(data.get("V1 Steering"), 0.0),
        "lidar_scan_rate": _safe_float_token(data.get("V1 LIDAR Scan Rate"), 40.0),
        "lap_count": int(round(_safe_float_token(data.get("V1 Lap Count"), 0.0))),
        "lap_time": _safe_float_token(data.get("V1 Lap Time"), 0.0),
        "last_lap_time": _safe_float_token(data.get("V1 Last Lap Time"), 0.0),
        "best_lap_time": _safe_float_token(data.get("V1 Best Lap Time"), 0.0),
        "collisions": int(round(_safe_float_token(data.get("V1 Collisions"), 0.0))),
    }


def parse_scalar(data: Any, keys, default: float = 0.0) -> float:
    value = _extract_value(data, keys)
    try:
        if isinstance(value, dict):
            raise TypeError
        return _safe_float_token(value, default)
    except (TypeError, ValueError):
        return float(default)


def parse_ips(data: Any) -> Dict[str, float]:
    payload = _extract_value(data, ("ips", "position", "pose", "data"))
    if isinstance(payload, dict):
        return {
            "x": parse_scalar(payload, ("x", "pos_x"), 0.0),
            "y": parse_scalar(payload, ("y", "pos_y"), 0.0),
            "yaw": parse_scalar(payload, ("yaw", "theta", "heading"), 0.0),
        }
    if isinstance(payload, (list, tuple)) and len(payload) >= 2:
        try:
            return {
                "x": float(payload[0]),
                "y": float(payload[1]),
                "yaw": float(payload[2]) if len(payload) >= 3 else 0.0,
            }
        except (TypeError, ValueError):
            return {"x": 0.0, "y": 0.0, "yaw": 0.0}
    return {"x": 0.0, "y": 0.0, "yaw": 0.0}


def build_command_payload(steering_norm: Any, throttle_norm: Any = None) -> Dict[str, str]:
    """ControlOutput veya skaler değerlerden Socket.IO istemci köprüsü komut sözlüğü üretir."""
    if isinstance(steering_norm, ControlOutput):
        steer = steering_norm.steering_norm
        throttle = steering_norm.throttle_norm
    else:
        steer = steering_norm
        throttle = 0.0 if throttle_norm is None else throttle_norm
    steer = max(-1.0, min(1.0, float(steer)))
    throttle = max(-1.0, min(1.0, float(throttle)))
    return {STEER_TOPIC: f"{steer:.4f}", THROTTLE_TOPIC: f"{throttle:.4f}"}


def build_unity_bridge_command(
    ctrl: ControlOutput,
    current_speed_mps: float = 0.0,
    reset: bool = False,
) -> Dict[str, str]:
    """Resmi AutoDRIVE Unity `'Bridge'` çıkış sözlüğünü ('V1 Throttle', 'V1 Steering', 'V1 Reset') üretir."""
    steer = max(-1.0, min(1.0, float(ctrl.steering_norm)))
    throttle = max(-1.0, min(1.0, float(ctrl.throttle_norm)))
    brake = max(0.0, min(1.0, float(ctrl.brake_norm)))
    if ctrl.emergency_brake or (brake > 0.15 and throttle <= 0.0 and float(current_speed_mps) > 0.4):
        throttle = -min(0.85, max(brake, 0.35 if ctrl.emergency_brake else brake))
    return {
        "V1 Throttle": f"{throttle:.4f}",
        "V1 Steering": f"{steer:.4f}",
        "V1 Reset": "True" if reset else "False",
    }


def find_autodrive_unity_binary(variant: str = "practice") -> Optional[str]:
    """`AutoDRIVESimWin/<variant>` altında kurulu resmi Unity binary'sini bulur."""
    base_dir = os.path.join(BASE_DIR, "AutoDRIVESimWin")
    candidates: List[str] = []
    if variant in ("practice", "compete"):
        candidates.append(os.path.join(base_dir, variant))
    candidates.append(base_dir)

    exe_patterns = ("AutoDRIVE*.exe", os.path.join("**", "AutoDRIVE*.exe")) if os.name == "nt" else ("AutoDRIVE*.x86_64", os.path.join("**", "AutoDRIVE*.x86_64"))
    for root in candidates:
        if not os.path.isdir(root):
            continue
        for pat in exe_patterns:
            for hit in sorted(glob.glob(os.path.join(root, pat), recursive=True)):
                if os.path.isfile(hit) and "UnityCrashHandler" not in os.path.basename(hit):
                    return os.path.abspath(hit)
    return None


class AutoDriveUnityBridgeServer:
    """
    Resmi AutoDRIVE RoboRacer Unity simülatörü için saf Python RFC 6455 WebSocket +
    Engine.IO v3/v4 + Socket.IO `'Bridge'` sunucusu (varsayılan port 4567).
    Ek `gevent`/`eventlet` veya eski `python-socketio` v4 bağımlılığı gerektirmez.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 4567,
        show_hud: bool = False,
        model_path: Optional[str] = None,
        cls_model_path: Optional[str] = None,
        max_speed: Optional[float] = None,
        compute_hz: float = 30.0,
        lidar_fov_deg: Optional[float] = None,
        cfg: Optional[Dict[str, Any]] = None,
        launch_sim: bool = False,
        headless_sim: bool = False,
        no_graphics: bool = False,
        variant: str = "practice",
        record_telemetry_path: Optional[str] = None,
        race_phase: str = "qualification",
        arena: str = "urban",
    ):
        self.cfg = cfg or load_config()
        self.host = host
        self.port = int(port)
        self.compute_hz = max(10.0, float(compute_hz))
        self.race_phase = normalize_race_phase(race_phase)
        self.arena = str(arena or "urban").strip().lower()
        if self.arena not in ("urban", "open_track"):
            raise ValueError(f"Unsupported AutoDRIVE arena '{arena}'. Expected 'urban' or 'open_track'.")
        self.lidar_fov_deg = float(
            self.cfg.get("lidar", {}).get("fov_deg", 270.0)
            if lidar_fov_deg is None
            else lidar_fov_deg
        )
        self.max_range_m = min(10.0, float(self.cfg.get("lidar", {}).get("max_range_m", 12.0)))
        self.launch_sim = bool(launch_sim)
        self.headless_sim = bool(headless_sim)
        self.no_graphics = bool(no_graphics)
        self.variant = str(variant or "practice")

        if self.arena == "open_track":
            from arenas.open_track import OpenTrackBlindBrain

            self.brain: Any = OpenTrackBlindBrain(
                v_max_mps=max_speed,
                max_lidar_range_m=self.max_range_m,
                cfg=self.cfg,
                control_delay_sec=0.06,
            )
        else:
            self.brain = CoreRacingBrain(
                model_path=model_path,
                cls_model_path=cls_model_path,
                v_max_mps=max_speed,
                max_lidar_range_m=self.max_range_m,
                cfg=self.cfg,
            )
            self.brain.control_delay_sec = 0.06
            apply_race_phase_profile(self.brain, self.race_phase, max_speed=max_speed)
        self.watchdog = DeadmanSafetyWatchdog(timeout_sec=SCAN_WATCHDOG_TIMEOUT_SEC)
        self._last_lidar_ts: Optional[float] = None
        self.hud = OpenCVHUD(
            enabled=bool(show_hud),
            window_name="AutoDRIVE RoboRacer 2026-IROS (Port 4567) - YOLO11 / BEV / LiDAR HUD",
        )
        self._telemetry_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._telemetry_t0: Optional[float] = None
        self.telemetry_recorder: Optional[TelemetryRecorder] = (
            TelemetryRecorder(record_telemetry_path) if record_telemetry_path else None
        )

        self._server_sock: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self._watchdog_thread: Optional[threading.Thread] = None
        self._client_threads: List[threading.Thread] = []
        self._active_clients: List[Tuple[socket.socket, threading.Lock]] = []
        self._unity_proc: Optional[subprocess.Popen] = None
        self.running = False
        self._stop_event = threading.Event()
        self._ui_lock = threading.Lock()
        self._pending_hud_sample: Optional[Tuple[Optional[np.ndarray], ControlOutput, float, np.ndarray]] = None

        self.connected_clients = 0
        self.total_frames = 0
        self._fps_frames = 0
        self._fps = 0.0
        self._fps_ts = time.monotonic()
        self._last_log_ts = time.monotonic()
        self.max_speed_seen = 0.0
        self.positions_seen: List[Tuple[float, float]] = []
        self.last_telemetry: Optional[Dict[str, Any]] = None
        self.last_ctrl: Optional[ControlOutput] = None
        self.last_payload: Optional[Dict[str, str]] = None
        self.last_send_ts = 0.0
        self._last_compute_ts: float = 0.0
        self.max_frames_limit: Optional[int] = None

    @staticmethod
    def _recv_exact(conn: socket.socket, size: int) -> Optional[bytes]:
        buf = bytearray()
        while len(buf) < size:
            try:
                chunk = conn.recv(size - len(buf))
            except socket.timeout:
                return None
            except OSError:
                return None
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    @staticmethod
    def _recv_http_request(conn: socket.socket) -> Optional[Tuple[str, str, Dict[str, str], bytes]]:
        raw = bytearray()
        conn.settimeout(5.0)
        while b"\r\n\r\n" not in raw:
            try:
                chunk = conn.recv(8192)
            except (socket.timeout, OSError):
                return None
            if not chunk:
                return None
            raw.extend(chunk)
            if len(raw) > 65536:
                return None

        sep_idx = raw.find(b"\r\n\r\n")
        header_bytes = bytes(raw[:sep_idx])
        body_rest = bytearray(raw[sep_idx + 4 :])
        lines = header_bytes.decode("latin-1", errors="ignore").split("\r\n")
        if not lines or " " not in lines[0]:
            return None
        parts = lines[0].split(" ", 2)
        method = parts[0].upper()
        target = parts[1] if len(parts) > 1 else "/"
        headers: Dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        content_len = 0
        if "content-length" in headers:
            try:
                content_len = max(0, int(headers["content-length"]))
            except ValueError:
                content_len = 0
        while len(body_rest) < content_len:
            try:
                chunk = conn.recv(min(65536, content_len - len(body_rest)))
            except (socket.timeout, OSError):
                break
            if not chunk:
                break
            body_rest.extend(chunk)
        return method, target, headers, bytes(body_rest[:content_len])

    @staticmethod
    def _send_ws_frame(conn: socket.socket, send_lock: threading.Lock, opcode: int, payload: bytes) -> None:
        n = len(payload)
        header = bytearray()
        header.append(0x80 | (opcode & 0x0F))
        if n < 126:
            header.append(n)
        elif n < 65536:
            header.append(126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(127)
            header.extend(struct.pack("!Q", n))
        with send_lock:
            conn.sendall(bytes(header) + payload)

    @classmethod
    def _read_ws_message(cls, conn: socket.socket, send_lock: threading.Lock) -> Optional[Tuple[int, bytes]]:
        """RFC 6455 çerçevesini okur; parçalanmış mesajları birleştirir ve Ping/Close kontrol çerçevelerini yönetir."""
        max_msg_bytes = 8 * 1024 * 1024
        frag_opcode: Optional[int] = None
        frag_chunks: List[bytes] = []
        frag_total = 0

        while True:
            hdr = cls._recv_exact(conn, 2)
            if hdr is None:
                return None
            b0, b1 = hdr[0], hdr[1]
            fin = (b0 & 0x80) != 0
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F

            if length == 126:
                ext = cls._recv_exact(conn, 2)
                if ext is None:
                    return None
                length = struct.unpack("!H", ext)[0]
            elif length == 127:
                ext = cls._recv_exact(conn, 8)
                if ext is None:
                    return None
                length = struct.unpack("!Q", ext)[0]

            if length > max_msg_bytes:
                return None

            mask_key = cls._recv_exact(conn, 4) if masked else None
            if masked and mask_key is None:
                return None

            payload = cls._recv_exact(conn, length) if length > 0 else b""
            if payload is None:
                return None

            if masked and mask_key is not None and length > 0:
                arr = np.frombuffer(payload, dtype=np.uint8).copy()
                for i in range(4):
                    arr[i::4] ^= mask_key[i]
                payload = arr.tobytes()

            if opcode == 0x8:  # Close
                try:
                    cls._send_ws_frame(conn, send_lock, 0x8, b"")
                except OSError:
                    pass
                return None
            if opcode == 0x9:  # Ping
                try:
                    cls._send_ws_frame(conn, send_lock, 0xA, payload)
                except OSError:
                    return None
                continue
            if opcode == 0xA:  # Pong
                continue

            if opcode != 0x0:
                frag_opcode = opcode
                frag_chunks = [payload]
                frag_total = len(payload)
            else:
                frag_total += len(payload)
                if frag_total > max_msg_bytes:
                    return None
                frag_chunks.append(payload)

            if fin:
                full_payload = b"".join(frag_chunks) if len(frag_chunks) > 1 else (frag_chunks[0] if frag_chunks else b"")
                return (frag_opcode if frag_opcode is not None else 0x1), full_payload

    def _process_bridge_event(self, payload: Dict[str, Any]) -> Dict[str, str]:
        now = time.monotonic()
        with self._state_lock:
            rate_limited = (
                self.last_payload is not None
                and self._last_compute_ts > 0.0
                and (now - self._last_compute_ts) < (1.0 / max(10.0, self.compute_hz))
            )
            cached_payload = dict(self.last_payload) if (rate_limited and self.last_payload is not None) else None

        if rate_limited and cached_payload is not None:
            tel = parse_autodrive_bridge_packet(payload, max_range=self.max_range_m, decode_sensors=False)
            speed = float(tel["speed_mps"])
            pos = tel["position"]
            with self._state_lock:
                self.last_telemetry = tel
                self.total_frames += 1
                self._fps_frames += 1
                self.max_speed_seen = max(self.max_speed_seen, speed)
                self.positions_seen.append((float(pos[0]), float(pos[1])))
                if len(self.positions_seen) > 2000:
                    self.positions_seen = self.positions_seen[-1000:]
                if self.max_frames_limit is not None and self.total_frames >= self.max_frames_limit:
                    self.running = False
                    self._stop_event.set()
            return cached_payload

        tel = parse_autodrive_bridge_packet(payload, max_range=self.max_range_m, decode_sensors=True)
        frame = tel["frame"]
        ranges = tel["ranges"]
        speed = float(tel["speed_mps"])
        angle_min = -math.radians(self.lidar_fov_deg) / 2.0
        angle_max = math.radians(self.lidar_fov_deg) / 2.0

        if not is_valid_lidar_scan(ranges, angle_min=angle_min, angle_max=angle_max):
            self.watchdog.check(now=now)
            safe_ctrl = make_safe_stop_control("WATCHDOG SAFE STOP (INVALID/MISSING LIDAR)")
            cmd_dict = build_unity_bridge_command(safe_ctrl, current_speed_mps=speed, reset=False)
            pos = tel["position"]
            with self._state_lock:
                self.last_telemetry = tel
                self.last_ctrl = safe_ctrl
                self.last_payload = cmd_dict
                self.last_send_ts = now
                self.total_frames += 1
                self._fps_frames += 1
                self.max_speed_seen = max(self.max_speed_seen, speed)
                self.positions_seen.append((float(pos[0]), float(pos[1])))
                if len(self.positions_seen) > 2000:
                    self.positions_seen = self.positions_seen[-1000:]
                if self.max_frames_limit is not None and self.total_frames >= self.max_frames_limit:
                    self.running = False
                    self._stop_event.set()
            return cmd_dict

        self.watchdog.record_valid_scan(now=now)
        with self._state_lock:
            self._last_lidar_ts = now
            dt_eff = (now - self._last_compute_ts) if self._last_compute_ts > 0.0 else (1.0 / max(10.0, self.compute_hz))
            dt_eff = max(0.005, min(0.15, dt_eff))
            self._last_compute_ts = now

        yaw_rate_rad_s = tel.get("yaw_rate_rad_s")
        lat_accel_mps2 = float(tel.get("lat_accel_mps2", 0.0) or 0.0)
        ctrl = self.brain.compute_lidar_camera_control(
            ranges=ranges,
            angle_min=angle_min,
            angle_max=angle_max,
            current_speed_mps=speed,
            camera_frame_bgr=frame,
            dt=dt_eff,
            yaw_rate_rad_s=yaw_rate_rad_s,
        )
        if abs(lat_accel_mps2) > 6.5 and not ctrl.in_recovery and not ctrl.emergency_brake:
            ctrl.throttle_norm *= 0.80
            ctrl.target_speed_mps *= 0.85
        cmd_dict = build_unity_bridge_command(ctrl, current_speed_mps=speed, reset=False)

        now = time.monotonic()
        self.watchdog.record_valid_scan(now=now)
        pos = tel["position"]
        should_log = False
        fps_snapshot = 0.0
        with self._state_lock:
            self.last_telemetry = tel
            self.last_ctrl = ctrl
            self.last_payload = cmd_dict
            self.last_send_ts = now
            self.total_frames += 1
            self._fps_frames += 1
            self.max_speed_seen = max(self.max_speed_seen, speed)
            self.positions_seen.append((float(pos[0]), float(pos[1])))
            if len(self.positions_seen) > 2000:
                self.positions_seen = self.positions_seen[-1000:]
            elapsed = max(1e-6, now - self._fps_ts)
            if elapsed >= 1.0:
                self._fps = self._fps_frames / elapsed
                self._fps_frames = 0
                self._fps_ts = now
            fps_snapshot = self._fps
            if now - self._last_log_ts >= 1.0:
                self._last_log_ts = now
                should_log = True
            if self.max_frames_limit is not None and self.total_frames >= self.max_frames_limit:
                self.running = False
                self._stop_event.set()

        _record_bridge_telemetry(
            self,
            now_monotonic=now,
            x=float(pos[0]),
            y=float(pos[1]),
            heading_rad=_quaternion_to_yaw(tel.get("quaternion")),
            speed_mps=speed,
            ctrl=ctrl,
            extra={
                "yaw_rate_rad_s": yaw_rate_rad_s,
                "lat_accel_mps2": lat_accel_mps2,
                "throttle_norm": float(ctrl.throttle_norm),
                "brake_norm": float(ctrl.brake_norm),
                "lap_count": int(tel.get("lap_count", 0)),
                "collisions": int(tel.get("collisions", 0)),
            },
        )

        if should_log:
            print(
                f"[AutoDRIVE-Bridge] {fps_snapshot:.1f} Hz | Hiz: {speed:.2f} m/s | "
                f"Steer: {ctrl.steering_norm:+.3f} | Throttle: {cmd_dict['V1 Throttle']} | "
                f"MinOn: {ctrl.min_front_dist_m:.2f}m | Tur: {tel['lap_count']} ({tel['lap_time']:.1f}s) | "
                f"Carpisma: {tel['collisions']} | GPU: {self.brain.detector.last_infer_ms:.1f}ms | {ctrl.status_text}"
            )

        if self.hud.enabled:
            with self._ui_lock:
                self._pending_hud_sample = (frame, ctrl, speed, ranges)

        return cmd_dict

    def _watchdog_loop(self) -> None:
        """20 Hz background watchdog emitting WebSocket safe-stop when LiDAR times out."""
        while self.running and not self._stop_event.is_set():
            time.sleep(0.05)
            if not self.running or self._stop_event.is_set():
                break
            with self._state_lock:
                if not self.running or self._stop_event.is_set():
                    break
                clients = list(self._active_clients)
                total_frames = int(self.total_frames)
                last_speed = float(self.last_telemetry["speed_mps"]) if isinstance(self.last_telemetry, dict) else 0.0
            if not clients or total_frames <= 0:
                continue
            now = time.monotonic()
            was_tripped = self.watchdog.watchdog_tripped
            if self.watchdog.check(now=now):
                safe_ctrl = make_safe_stop_control()
                cmd = build_unity_bridge_command(safe_ctrl, current_speed_mps=last_speed, reset=False)
                with self._state_lock:
                    self.last_ctrl = safe_ctrl
                    self.last_payload = cmd
                    self.last_send_ts = now
                if not was_tripped:
                    print("[AutoDRIVE-Bridge] WATCHDOG: LiDAR zaman asimi (>0.30s) -> Guvenli durus komutu gonderiliyor.")
                out_pkt = ("42" + json.dumps(["Bridge", cmd], separators=(",", ":"))).encode("utf-8")
                for c_sock, c_lock in clients:
                    try:
                        self._send_ws_frame(c_sock, c_lock, 0x1, out_pkt)
                    except OSError:
                        pass

    def _handle_client(self, conn: socket.socket, addr: Any) -> None:
        send_lock = threading.Lock()
        client_entry = (conn, send_lock)
        registered = False
        with self._state_lock:
            self.connected_clients += 1
        try:
            req = self._recv_http_request(conn)
            if req is None:
                return
            method, target, headers, _body = req
            parsed = urlparse(target)
            qs = parse_qs(parsed.query)
            eio_ver = int(qs.get("EIO", ["3"])[0] or "3")
            sid = qs.get("sid", [None])[0] or uuid.uuid4().hex[:16]

            upgrade = headers.get("upgrade", "").lower()
            ws_key = headers.get("sec-websocket-key", "")

            if upgrade != "websocket" or not ws_key:
                # HTTP Polling fallback (bazı Socket.IO istemcileri upgrade öncesi polling GET/POST atabilir)
                if method == "GET":
                    open_pkt = json.dumps(
                        {
                            "sid": sid,
                            "upgrades": ["websocket"],
                            "pingInterval": 25000,
                            "pingTimeout": 60000,
                        },
                        separators=(",", ":"),
                    )
                    if eio_ver >= 4:
                        body_bytes = f"0{open_pkt}".encode("utf-8")
                    else:
                        p0 = f"0{open_pkt}"
                        p1 = "40"
                        body_bytes = f"{len(p0)}:{p0}{len(p1)}:{p1}".encode("utf-8")
                    resp = (
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/plain; charset=UTF-8\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        f"Content-Length: {len(body_bytes)}\r\n"
                        "Connection: close\r\n\r\n"
                    ).encode("ascii") + body_bytes
                    conn.sendall(resp)
                else:
                    body_bytes = b"ok"
                    resp = (
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/html\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        f"Content-Length: {len(body_bytes)}\r\n"
                        "Connection: close\r\n\r\n"
                    ).encode("ascii") + body_bytes
                    conn.sendall(resp)
                return

            accept_digest = hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()
            ws_accept = base64.b64encode(accept_digest).decode("ascii")
            handshake = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {ws_accept}\r\n\r\n"
            ).encode("ascii")
            conn.sendall(handshake)
            conn.settimeout(30.0)
            print(f"[AutoDRIVE-Bridge] Unity/İstemci WebSocket bağlandı -> {addr} (EIO={eio_ver})")

            open_payload = json.dumps(
                {
                    "sid": sid,
                    "upgrades": [],
                    "pingInterval": 25000,
                    "pingTimeout": 60000,
                },
                separators=(",", ":"),
            )
            self._send_ws_frame(conn, send_lock, 0x1, f"0{open_payload}".encode("utf-8"))
            if eio_ver <= 3:
                self._send_ws_frame(conn, send_lock, 0x1, b"40")

            self.watchdog.reset(now=time.monotonic())
            with self._state_lock:
                self._active_clients.append(client_entry)
                registered = True

            while self.running and not self._stop_event.is_set():
                msg = self._read_ws_message(conn, send_lock)
                if msg is None:
                    break
                opcode, raw_data = msg
                if opcode != 0x1:
                    continue
                text = raw_data.decode("utf-8", errors="ignore")
                if not text:
                    continue

                if text == "2":
                    self._send_ws_frame(conn, send_lock, 0x1, b"3")
                    continue
                if text.startswith("2"):
                    self._send_ws_frame(conn, send_lock, 0x1, ("3" + text[1:]).encode("utf-8"))
                    continue
                if text == "5":
                    continue
                if text.startswith("40"):
                    if eio_ver >= 4:
                        conn_ack = f'40{{"sid":"{sid}"}}'.encode("utf-8")
                        self._send_ws_frame(conn, send_lock, 0x1, conn_ack)
                    continue
                if text.startswith("42"):
                    json_part = text[2:]
                    if json_part.startswith("/"):
                        comma_idx = json_part.find(",")
                        if comma_idx != -1:
                            json_part = json_part[comma_idx + 1 :]
                    try:
                        parsed_evt = json.loads(json_part)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(parsed_evt, list) or not parsed_evt:
                        continue
                    evt_name = parsed_evt[0]
                    evt_data = parsed_evt[1] if len(parsed_evt) > 1 else {}
                    if evt_name == "Bridge" and isinstance(evt_data, dict):
                        cmd = self._process_bridge_event(evt_data)
                        out_pkt = "42" + json.dumps(["Bridge", cmd], separators=(",", ":"))
                        self._send_ws_frame(conn, send_lock, 0x1, out_pkt.encode("utf-8"))
        except OSError:
            pass
        finally:
            if registered:
                with self._state_lock:
                    self._active_clients = [c for c in self._active_clients if c[0] is not conn]
            with self._state_lock:
                self.connected_clients = max(0, self.connected_clients - 1)
            try:
                conn.close()
            except OSError:
                pass

    def start_background(self, max_frames: Optional[int] = None) -> int:
        self.max_frames_limit = int(max_frames) if max_frames is not None else None
        self._stop_event.clear()
        self.running = True
        self.watchdog.reset(now=time.monotonic())
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(8)
        srv.settimeout(0.3)
        self.port = int(srv.getsockname()[1])
        self._server_sock = srv

        def _accept_loop():
            while self.running and not self._stop_event.is_set():
                try:
                    conn, addr = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                th = threading.Thread(target=self._handle_client, args=(conn, addr), daemon=True)
                with self._state_lock:
                    self._client_threads = [t for t in self._client_threads if t.is_alive()]
                    self._client_threads.append(th)
                th.start()

        self._accept_thread = threading.Thread(target=_accept_loop, daemon=True)
        self._accept_thread.start()
        self._watchdog_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
        self._watchdog_thread.start()
        print(f"[AutoDRIVE-Bridge] WebSocket Sunucusu dinlemede -> ws://{self.host}:{self.port}/socket.io/")

        if self.launch_sim:
            self._launch_unity_simulator()
        return self.port

    def _launch_unity_simulator(self) -> None:
        exe = find_autodrive_unity_binary(self.variant)
        if not exe:
            print(
                f"[AutoDRIVE-Bridge] Uyarı: AutoDRIVESimWin ({self.variant}) bulunamadı. "
                "Kurulum için: .\\.venv\\Scripts\\python.exe scripts\\install_official_sims.py --autodrive"
            )
            return
        if not self.headless_sim and not has_gui_display():
            print("[AutoDRIVE-Bridge] Uyarı: GUI ekranı yok; Unity penceresi başlatılmadı.")
            return

        connect_ip = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        cmd = [exe, "-ip", connect_ip, "-port", str(self.port)]
        if self.headless_sim:
            cmd.append("-batchmode")
        if self.no_graphics:
            cmd.append("-nographics")

        env = os.environ.copy()
        env["LC_ALL"] = "C"
        env["LANG"] = "C"
        env["LC_NUMERIC"] = "C"
        print(f"[AutoDRIVE-Bridge] Resmi Unity AutoDRIVE Simulator başlatılıyor: {exe}")
        print(f"[AutoDRIVE-Bridge] Parametreler: {' '.join(cmd[1:])}")
        if not self.headless_sim:
            print(
                f"[AutoDRIVE-Bridge] Not: GUI penceresinde açıldığında Bridge panelinden "
                f"({connect_ip}:{self.port}) Connect'e tıklayın; tam otomatik bağlantı için --headless-sim kullanın."
            )
        self._unity_proc = subprocess.Popen(
            cmd,
            cwd=os.path.dirname(exe),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def run(self, max_frames: Optional[int] = None) -> None:
        if self._server_sock is None:
            self.start_background(max_frames=max_frames)
        else:
            self.max_frames_limit = int(max_frames) if max_frames is not None else self.max_frames_limit

        try:
            while self.running and not self._stop_event.is_set():
                if self.hud.enabled:
                    sample = None
                    with self._ui_lock:
                        if self._pending_hud_sample is not None:
                            sample = self._pending_hud_sample
                            self._pending_hud_sample = None
                    if sample is not None:
                        frame, ctrl, speed, ranges = sample
                        if not self.hud.render(
                            frame_bgr=frame,
                            ctrl=ctrl,
                            mode_name="AUTODRIVE 2026-IROS BRIDGE 4567",
                            speed_mps=speed,
                            infer_ms=self.brain.detector.last_infer_ms,
                            fps=self._fps,
                            lidar_ranges=ranges,
                            bev_info=self.brain.last_bev_info,
                            lidar_fov_deg=self.lidar_fov_deg,
                        ):
                            break
                if self._unity_proc is not None and self._unity_proc.poll() is not None:
                    print(f"[AutoDRIVE-Bridge] Unity süreci kapandı (kod={self._unity_proc.returncode}).")
                    break
                time.sleep(0.01)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self.running = False
        self._stop_event.set()
        with self._state_lock:
            clients = list(self._active_clients)
            last_speed = float(self.last_telemetry["speed_mps"]) if isinstance(self.last_telemetry, dict) else 0.0
        if clients:
            safe_ctrl = make_safe_stop_control("SERVER SHUTDOWN")
            cmd = build_unity_bridge_command(safe_ctrl, current_speed_mps=last_speed, reset=False)
            out_pkt = ("42" + json.dumps(["Bridge", cmd], separators=(",", ":"))).encode("utf-8")
            for c_sock, c_lock in clients:
                try:
                    self._send_ws_frame(c_sock, c_lock, 0x1, out_pkt)
                except OSError:
                    pass
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        if self._accept_thread is not None and self._accept_thread.is_alive():
            self._accept_thread.join(timeout=1.5)
        if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
            self._watchdog_thread.join(timeout=1.0)
        with self._state_lock:
            threads = [t for t in self._client_threads if t.is_alive()]
            self._client_threads = []
        for th in threads:
            th.join(timeout=0.5)
        self.hud.close()
        _close_bridge_telemetry(self)
        if getattr(self, "brain", None) is not None:
            try:
                self.brain.close()
            except Exception:
                pass
        if self._unity_proc is not None:
            try:
                self._unity_proc.terminate()
                self._unity_proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._unity_proc.kill()
                except Exception:
                    pass
            self._unity_proc = None


class AutoDriveDirectBridge:
    """Eski/Özel Socket.IO v4 sunucularına istemci olarak bağlanan uyumluluk köprüsü."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 4567,
        show_hud: bool = False,
        model_path: Optional[str] = None,
        cls_model_path: Optional[str] = None,
        max_speed: Optional[float] = None,
        compute_hz: float = 30.0,
        lidar_fov_deg: Optional[float] = None,
        cfg: Optional[Dict[str, Any]] = None,
        record_telemetry_path: Optional[str] = None,
        race_phase: str = "qualification",
        arena: str = "urban",
    ):
        self.cfg = cfg or load_config()
        self.host = host
        self.port = int(port)
        self.compute_hz = max(1.0, float(compute_hz))
        self.race_phase = normalize_race_phase(race_phase)
        self.arena = str(arena or "urban").strip().lower()
        if self.arena not in ("urban", "open_track"):
            raise ValueError(f"Unsupported AutoDRIVE arena '{arena}'. Expected 'urban' or 'open_track'.")
        self.lidar_fov_deg = float(
            self.cfg.get("lidar", {}).get("fov_deg", 270.0)
            if lidar_fov_deg is None
            else lidar_fov_deg
        )
        self.max_range_m = float(self.cfg.get("lidar", {}).get("max_range_m", 12.0))
        if self.arena == "open_track":
            from arenas.open_track import OpenTrackBlindBrain

            self.brain: Any = OpenTrackBlindBrain(
                v_max_mps=max_speed,
                max_lidar_range_m=self.max_range_m,
                cfg=self.cfg,
                control_delay_sec=0.06,
            )
        else:
            self.brain = CoreRacingBrain(
                model_path=model_path,
                cls_model_path=cls_model_path,
                v_max_mps=max_speed,
                max_lidar_range_m=self.max_range_m,
                cfg=self.cfg,
            )
            self.brain.control_delay_sec = 0.06
            apply_race_phase_profile(self.brain, self.race_phase, max_speed=max_speed)
        self.watchdog = DeadmanSafetyWatchdog(timeout_sec=SCAN_WATCHDOG_TIMEOUT_SEC)
        self.hud = OpenCVHUD(
            enabled=bool(show_hud),
            window_name="AutoDRIVE RoboRacer 4567 - 14 Sinif YOLO / BEV / LiDAR HUD",
        )
        self._telemetry_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._telemetry_t0: Optional[float] = None
        self.telemetry_recorder: Optional[TelemetryRecorder] = (
            TelemetryRecorder(record_telemetry_path) if record_telemetry_path else None
        )
        self.sio = None
        self.running = False
        self._lock = threading.Lock()
        self._frame = None
        self._ranges = None
        self._speed = 0.0
        self._ips = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self._yaw_rate_rad_s: Optional[float] = None
        self._lat_accel_mps2: float = 0.0
        self._last_lidar_ts: Optional[float] = None
        self._sensor_seq = 0
        self._last_processed_seq = 0
        self._lidar_warned = False
        self._last_compute_ts = 0.0
        self._frames = 0
        self.total_frames = 0
        self._fps = 0.0
        self._fps_ts = time.monotonic()
        self.last_ctrl: Optional[ControlOutput] = None
        self.last_payload: Optional[Dict[str, str]] = None
        self.last_send_ts = 0.0

    def _on_connect(self):
        print(f"[AutoDRIVE] Socket.IO bağlantısı kuruldu -> {self.host}:{self.port}")
        with self._lock:
            self.running = True
            self.watchdog.reset(now=time.monotonic())

    def _on_disconnect(self):
        print("[AutoDRIVE] Socket.IO bağlantısı kapandı; yeniden bağlanma bekleniyor.")
        with self._lock:
            self._frame = None
            self._ranges = None
            self._speed = 0.0
            self._ips = {"x": 0.0, "y": 0.0, "yaw": 0.0}
            self._yaw_rate_rad_s = None
            self._lat_accel_mps2 = 0.0
            self._last_lidar_ts = None
            self._sensor_seq = 0
            self._last_processed_seq = 0
            self._lidar_warned = False
            self.watchdog.reset(now=time.monotonic())

    def _on_camera(self, data):
        frame = decode_base64_image(data)
        if frame is None:
            return
        with self._lock:
            self._frame = frame
            self._sensor_seq += 1

    def _on_lidar(self, data):
        ranges = parse_lidar_ranges(data, self.max_range_m)
        angle_min = -math.radians(self.lidar_fov_deg) / 2.0
        angle_max = math.radians(self.lidar_fov_deg) / 2.0
        if ranges is None or not is_valid_lidar_scan(ranges, angle_min=angle_min, angle_max=angle_max):
            return
        now = time.monotonic()
        with self._lock:
            self._ranges = ranges
            self._last_lidar_ts = now
            self._sensor_seq += 1
            self._lidar_warned = False
            self.watchdog.record_valid_scan(now=now)

    def _on_speed(self, data):
        with self._lock:
            self._speed = parse_scalar(data, ("speed", "data", "value"), 0.0)

    def _on_ips(self, data):
        with self._lock:
            self._ips = parse_ips(data)

    def _on_imu(self, data):
        yaw_rate = parse_imu_yaw_rate(data)
        lat_accel = parse_imu_lat_accel(data)
        if yaw_rate is not None or lat_accel is not None:
            with self._lock:
                if yaw_rate is not None:
                    self._yaw_rate_rad_s = yaw_rate
                if lat_accel is not None:
                    self._lat_accel_mps2 = lat_accel

    def _process_latest(self):
        now = time.monotonic()
        if now - self._last_compute_ts < (1.0 / self.compute_hz):
            return
        angle_min = -math.radians(self.lidar_fov_deg) / 2.0
        angle_max = math.radians(self.lidar_fov_deg) / 2.0
        with self._lock:
            seq = self._sensor_seq
            frame = self._frame
            ranges = self._ranges
            speed = self._speed
            ips = dict(self._ips)
            yaw_rate_rad_s = self._yaw_rate_rad_s
            lat_accel_mps2 = self._lat_accel_mps2
            last_lidar_ts = self._last_lidar_ts
            watchdog_tripped = self.watchdog.check(now=now)

        lidar_invalid = ranges is None or not is_valid_lidar_scan(ranges, angle_min=angle_min, angle_max=angle_max)
        if watchdog_tripped or (last_lidar_ts is not None and (now - last_lidar_ts) > self.watchdog.timeout_sec):
            safe_ctrl = make_safe_stop_control("WATCHDOG SAFE STOP (LIDAR TIMEOUT)")
            payload = build_command_payload(safe_ctrl)
            self._send_commands(payload)
            with self._lock:
                self._last_compute_ts = now
                self.last_ctrl = safe_ctrl
                self.last_payload = payload
            return

        if seq == self._last_processed_seq:
            return

        if lidar_invalid:
            if not self._lidar_warned:
                print("[AutoDRIVE] Uyarı: Geçerli LiDAR verisi yok; sahte açık tarama yerine güvenli duruş uygulanıyor.")
                self._lidar_warned = True
            safe_ctrl = make_safe_stop_control("INVALID/MISSING LIDAR -> SAFE STOP")
            payload = build_command_payload(safe_ctrl)
            self._send_commands(payload)
            with self._lock:
                self._last_processed_seq = seq
                self._last_compute_ts = now
                self.last_ctrl = safe_ctrl
                self.last_payload = payload
            return

        dt_eff = (now - self._last_compute_ts) if self._last_compute_ts > 0.0 else (1.0 / max(10.0, self.compute_hz))
        dt_eff = max(0.005, min(0.15, dt_eff))
        self._last_processed_seq = seq
        self._last_compute_ts = now
        ctrl = self.brain.compute_lidar_camera_control(
            ranges=ranges,
            angle_min=angle_min,
            angle_max=angle_max,
            current_speed_mps=speed,
            camera_frame_bgr=frame,
            dt=dt_eff,
            yaw_rate_rad_s=yaw_rate_rad_s,
        )
        if abs(lat_accel_mps2) > 6.5 and not ctrl.in_recovery and not ctrl.emergency_brake:
            ctrl.throttle_norm *= 0.80
            ctrl.target_speed_mps *= 0.85
        payload = build_command_payload(ctrl)
        self._send_commands(payload)
        with self._lock:
            self.last_ctrl = ctrl
            self.last_payload = payload
            self._frames += 1
            self.total_frames += 1
            elapsed = max(1e-6, now - self._fps_ts)
            if elapsed >= 1.0:
                self._fps = self._frames / elapsed
                self._frames = 0
                self._fps_ts = now
            fps_snapshot = self._fps
        _record_bridge_telemetry(
            self,
            now_monotonic=now,
            x=float(ips.get("x", 0.0)),
            y=float(ips.get("y", 0.0)),
            heading_rad=float(ips.get("yaw", 0.0)),
            speed_mps=speed,
            ctrl=ctrl,
            extra={
                "yaw_rate_rad_s": yaw_rate_rad_s,
                "lat_accel_mps2": lat_accel_mps2,
                "throttle_norm": float(ctrl.throttle_norm),
                "brake_norm": float(ctrl.brake_norm),
            },
        )

        if self.hud.enabled:
            if not self.hud.render(
                frame_bgr=frame,
                ctrl=ctrl,
                mode_name="AUTODRIVE SOCKET.IO 4567",
                speed_mps=speed,
                infer_ms=self.brain.detector.last_infer_ms,
                fps=fps_snapshot,
                lidar_ranges=ranges,
                bev_info=self.brain.last_bev_info,
                lidar_fov_deg=self.lidar_fov_deg,
            ):
                self.stop()

    def _send_commands(self, payload: Dict[str, str]):
        with self._send_lock:
            if self.sio is None or not getattr(self.sio, "connected", False):
                return
            try:
                self.sio.emit("control_command", payload)
                self.sio.emit("steering_command", payload[STEER_TOPIC])
                self.sio.emit("throttle_command", payload[THROTTLE_TOPIC])
                self.last_send_ts = time.monotonic()
            except Exception as exc:
                print(f"[AutoDRIVE] Komut gönderilemedi: {exc}")

    def connect(self, timeout_sec: float = 10.0, transports=None):
        if socketio is None:
            raise RuntimeError(
                "python-socketio kurulu değil. Kurulum: pip install python-socketio websocket-client"
            )
        self.sio = socketio.Client(reconnection=True, logger=False, engineio_logger=False)
        for event in ("front_camera_image", "camera_image", "image"):
            self.sio.on(event, self._on_camera)
        for event in ("lidar_range_array", "lidar", "scan"):
            self.sio.on(event, self._on_lidar)
        for event in ("speed", "vehicle_speed"):
            self.sio.on(event, self._on_speed)
        for event in ("ips", "position"):
            self.sio.on(event, self._on_ips)
        for event in ("imu", "imu_data", "roboracer_1/imu", "angular_velocity"):
            self.sio.on(event, self._on_imu)
        self.sio.on("connect", self._on_connect)
        self.sio.on("disconnect", self._on_disconnect)
        options = {"wait_timeout": timeout_sec}
        if transports:
            options["transports"] = transports
        self.sio.connect(f"http://{self.host}:{self.port}", **options)
        self.running = True
        return self

    def run(self, max_frames: Optional[int] = None, timeout_sec: Optional[float] = None):
        if self.sio is None:
            self.connect()
        deadline = (time.monotonic() + float(timeout_sec)) if timeout_sec is not None else None
        try:
            while self.running:
                self._process_latest()
                if max_frames is not None and self.total_frames >= int(max_frames):
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    break
                time.sleep(0.005)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self):
        self.running = False
        if self.sio is not None:
            if getattr(self.sio, "connected", False):
                try:
                    self._send_commands(build_command_payload(make_safe_stop_control("BRIDGE SHUTDOWN")))
                except Exception:
                    pass
            try:
                self.sio.disconnect()
            except Exception:
                pass
        _close_bridge_telemetry(self)
        if getattr(self, "brain", None) is not None:
            try:
                self.brain.close()
            except Exception:
                pass
        self.hud.close()


def build_arg_parser(cfg: Optional[Dict[str, Any]] = None) -> argparse.ArgumentParser:
    """Build the AutoDRIVE bridge CLI argument parser."""
    cfg = cfg or load_config()
    parser = argparse.ArgumentParser(description="AutoDRIVE RoboRacer Unity Socket.IO 4567 köprüsü")
    parser.add_argument(
        "--mode",
        choices=("server", "client"),
        default="server",
        help="server: Resmi AutoDRIVE 2026-IROS Unity WebSocket sunucusu (varsayılan), client: Dış Socket.IO sunucusuna bağlan",
    )
    parser.add_argument("--host", default=os.environ.get("AUTODRIVE_HOST") or "127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("AUTODRIVE_PORT") or "4567"))
    parser.add_argument("--show-hud", action="store_true")
    parser.add_argument("--launch-sim", action="store_true", help="AutoDRIVESimWin Unity binary'sini otomatik başlat")
    parser.add_argument("--headless-sim", action="store_true", help="Unity simülatörünü -batchmode ile başlat")
    parser.add_argument("--no-graphics", action="store_true", help="Unity simülatörüne -nographics ekle (kamera kapanır)")
    parser.add_argument("--variant", choices=("practice", "compete"), default="practice")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--model", default=cfg["models"]["detector"], help="models/best_detector.onnx"
    )
    parser.add_argument(
        "--classifier", default=cfg["models"]["classifier"], help="models/best_sign_cls.onnx"
    )
    max_speed_env = os.environ.get("MAX_SPEED_MPS")
    max_speed_default = float(max_speed_env) if max_speed_env else None
    parser.add_argument("--max-speed", type=float, default=max_speed_default)
    parser.add_argument(
        "--race-phase",
        choices=list(VALID_RACE_PHASES),
        default=os.environ.get("RACE_PHASE", "qualification"),
        help="AutoDRIVE yarışma fazı: 'qualification' veya 'time_attack'",
    )
    parser.add_argument("--compute-hz", type=float, default=30.0)
    parser.add_argument("--lidar-fov", type=float, default=None)
    parser.add_argument(
        "--arena",
        choices=("urban", "open_track"),
        default=os.environ.get("RC_ARENA", "urban"),
        help="Beyin mimarisi seçimi: 'urban' (CoreRacingBrain) veya 'open_track' (OpenTrackBlindBrain, YOLO/ONNX yok)",
    )
    parser.add_argument(
        "--record-telemetry",
        type=str,
        default=None,
        help="Opsiyonel JSONL telemetri kayıt dosya yolu (.jsonl)",
    )
    return parser


def main():
    configure_windows_console_utf8()
    cfg = load_config()
    parser = build_arg_parser(cfg)
    args = parser.parse_args()
    race_phase = normalize_race_phase(args.race_phase)

    if args.mode == "server":
        server = AutoDriveUnityBridgeServer(
            host=args.host,
            port=args.port,
            show_hud=args.show_hud,
            model_path=args.model,
            cls_model_path=args.classifier,
            max_speed=args.max_speed,
            compute_hz=args.compute_hz,
            lidar_fov_deg=args.lidar_fov,
            launch_sim=args.launch_sim,
            headless_sim=args.headless_sim,
            no_graphics=args.no_graphics,
            variant=args.variant,
            record_telemetry_path=args.record_telemetry,
            race_phase=race_phase,
            arena=args.arena,
        )
        print(f"[AutoDRIVE-Bridge] {args.host}:{args.port} üzerinden Unity bağlantısı bekleniyor (Arena: {args.arena}, Faz: {race_phase})...")
        try:
            server.run(max_frames=args.max_frames)
        finally:
            server.stop()
        return

    bridge = AutoDriveDirectBridge(
        host=args.host,
        port=args.port,
        show_hud=args.show_hud,
        model_path=args.model,
        cls_model_path=args.classifier,
        max_speed=args.max_speed,
        compute_hz=args.compute_hz,
        lidar_fov_deg=args.lidar_fov,
        record_telemetry_path=args.record_telemetry,
        race_phase=race_phase,
        arena=args.arena,
    )
    print(f"[AutoDRIVE] {args.host}:{args.port} bekleniyor...")
    try:
        bridge.connect()
        bridge.run(max_frames=args.max_frames)
    finally:
        bridge.stop()


if __name__ == "__main__":
    main()
