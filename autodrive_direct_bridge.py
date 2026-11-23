#!/usr/bin/env python3
"""
AutoDRIVE RoboRacer Unity simülatörüne ROS 2 olmadan doğrudan Socket.IO
(WebSocket, varsayılan port 4567) üzerinden bağlanan köprü.

Gelen sensörler:
  - front_camera_image: Base64 JPEG/PNG -> BGR NumPy
  - lidar_range_array : 1080 noktalı 2D LiDAR mesafe dizisi
  - speed             : araç hızı (m/s)
  - ips               : konum / yaw (telemetri)

Giden komutlar:
  - {"autodrive/roboracer_1/steering_command": "<str>",
     "autodrive/roboracer_1/throttle_command": "<str>"}
"""

import argparse
import base64
import math
import os
import threading
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

from config import configure_windows_console_utf8, load_config
from core_racing_brain import CoreRacingBrain, ControlOutput
from sim_hud import OpenCVHUD

try:
    import socketio
except ImportError:
    socketio = None

STEER_TOPIC = "autodrive/roboracer_1/steering_command"
THROTTLE_TOPIC = "autodrive/roboracer_1/throttle_command"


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


def decode_base64_image(data: Any) -> Optional[np.ndarray]:
    """Base64 string, data URL, bytes veya {'image': ...} paketini BGR görüntüye çevirir."""
    payload = _extract_value(data, ("front_camera_image", "image", "camera", "data", "frame"))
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


def parse_scalar(data: Any, keys, default: float = 0.0) -> float:
    value = _extract_value(data, keys)
    try:
        if isinstance(value, dict):
            raise TypeError
        return float(value)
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
    """ControlOutput veya skaler değerlerden AutoDRIVE komut sözlüğü üretir."""
    if isinstance(steering_norm, ControlOutput):
        steer = steering_norm.steering_norm
        throttle = steering_norm.throttle_norm
    else:
        steer = steering_norm
        throttle = 0.0 if throttle_norm is None else throttle_norm
    steer = max(-1.0, min(1.0, float(steer)))
    throttle = max(-1.0, min(1.0, float(throttle)))
    return {STEER_TOPIC: f"{steer:.4f}", THROTTLE_TOPIC: f"{throttle:.4f}"}


class AutoDriveDirectBridge:
    """AutoDRIVE Unity Socket.IO telemetrisini core_racing_brain'e bağlayan canlı köprü."""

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
    ):
        self.cfg = cfg or load_config()
        self.host = host
        self.port = int(port)
        self.compute_hz = max(1.0, float(compute_hz))
        self.lidar_fov_deg = float(
            self.cfg.get("lidar", {}).get("fov_deg", 270.0)
            if lidar_fov_deg is None
            else lidar_fov_deg
        )
        self.max_range_m = float(self.cfg.get("lidar", {}).get("max_range_m", 12.0))
        self.brain = CoreRacingBrain(
            model_path=model_path,
            cls_model_path=cls_model_path,
            v_max_mps=max_speed,
            cfg=self.cfg,
        )
        self.hud = OpenCVHUD(
            enabled=bool(show_hud),
            window_name="AutoDRIVE RoboRacer 4567 - 14 Sinif YOLO / BEV / LiDAR HUD",
        )
        self.sio = None
        self.running = False
        self._lock = threading.Lock()
        self._frame = None
        self._ranges = None
        self._speed = 0.0
        self._ips = {"x": 0.0, "y": 0.0, "yaw": 0.0}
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
        self.running = True

    def _on_disconnect(self):
        print("[AutoDRIVE] Socket.IO bağlantısı kapandı; yeniden bağlanma bekleniyor.")
        with self._lock:
            self._frame = None
            self._ranges = None
            self._speed = 0.0
            self._ips = {"x": 0.0, "y": 0.0, "yaw": 0.0}
            self._sensor_seq = 0
            self._last_processed_seq = 0
            self._lidar_warned = False

    def _on_camera(self, data):
        frame = decode_base64_image(data)
        if frame is None:
            return
        with self._lock:
            self._frame = frame
            self._sensor_seq += 1

    def _on_lidar(self, data):
        ranges = parse_lidar_ranges(data, self.max_range_m)
        if ranges is None:
            return
        with self._lock:
            self._ranges = ranges
            self._sensor_seq += 1
            self._lidar_warned = False

    def _on_speed(self, data):
        with self._lock:
            self._speed = parse_scalar(data, ("speed", "data", "value"), 0.0)

    def _on_ips(self, data):
        with self._lock:
            self._ips = parse_ips(data)

    def _process_latest(self):
        now = time.monotonic()
        if now - self._last_compute_ts < (1.0 / self.compute_hz):
            return
        with self._lock:
            seq = self._sensor_seq
            if seq == self._last_processed_seq:
                return
            frame = self._frame
            ranges = self._ranges
            speed = self._speed
        if frame is None and ranges is None:
            return
        lidar_missing = ranges is None
        if lidar_missing:
            ranges = np.full(1080, self.max_range_m, dtype=np.float32)
            if not self._lidar_warned:
                print("[AutoDRIVE] Uyarı: LiDAR verisi henüz gelmedi; temkinli düşük hız modu aktif.")
                self._lidar_warned = True

        self._last_processed_seq = seq
        self._last_compute_ts = now
        ctrl = self.brain.compute_lidar_camera_control(
            ranges=ranges,
            angle_min=-math.radians(self.lidar_fov_deg) / 2.0,
            angle_max=math.radians(self.lidar_fov_deg) / 2.0,
            current_speed_mps=speed,
            camera_frame_bgr=frame,
        )
        if lidar_missing:
            ctrl.throttle_norm = min(float(ctrl.throttle_norm), 0.25)
            ctrl.target_speed_mps = min(float(ctrl.target_speed_mps), 1.5)
        payload = build_command_payload(ctrl)
        self._send_commands(payload)
        self.last_ctrl = ctrl
        self.last_payload = payload
        self._frames += 1
        self.total_frames += 1

        elapsed = max(1e-6, now - self._fps_ts)
        if elapsed >= 1.0:
            self._fps = self._frames / elapsed
            self._frames = 0
            self._fps_ts = now

        if self.hud.enabled:
            if not self.hud.render(
                frame_bgr=frame,
                ctrl=ctrl,
                mode_name="AUTODRIVE SOCKET.IO 4567",
                speed_mps=speed,
                infer_ms=self.brain.detector.last_infer_ms,
                fps=self._fps,
                lidar_ranges=ranges,
                bev_info=self.brain.last_bev_info,
                lidar_fov_deg=self.lidar_fov_deg,
            ):
                self.stop()

    def _send_commands(self, payload: Dict[str, str]):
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
        self.sio.on("connect", self._on_connect)
        self.sio.on("disconnect", self._on_disconnect)
        options = {"wait_timeout": timeout_sec}
        if transports:
            options["transports"] = transports
        self.sio.connect(f"http://{self.host}:{self.port}", **options)
        self.running = True
        return self

    def run(self, max_frames: Optional[int] = None):
        if self.sio is None:
            self.connect()
        try:
            while self.running:
                self._process_latest()
                if max_frames is not None and self.total_frames >= int(max_frames):
                    break
                time.sleep(0.005)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self):
        self.running = False
        if getattr(self, "brain", None) is not None:
            try:
                self.brain.close()
            except Exception:
                pass
        self.hud.close()
        if self.sio is not None and getattr(self.sio, "connected", False):
            try:
                self.sio.disconnect()
            except Exception:
                pass


def main():
    configure_windows_console_utf8()
    cfg = load_config()
    parser = argparse.ArgumentParser(description="AutoDRIVE Unity Socket.IO 4567 doğrudan köprüsü")
    parser.add_argument("--host", default=os.environ.get("AUTODRIVE_HOST") or "127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("AUTODRIVE_PORT") or "4567"))
    parser.add_argument("--show-hud", action="store_true")
    parser.add_argument(
        "--model", default=cfg["models"]["detector"], help="models/best_detector.onnx"
    )
    parser.add_argument(
        "--classifier", default=cfg["models"]["classifier"], help="models/best_sign_cls.onnx"
    )
    parser.add_argument("--max-speed", type=float, default=None)
    parser.add_argument("--compute-hz", type=float, default=30.0)
    parser.add_argument("--lidar-fov", type=float, default=None)
    args = parser.parse_args()

    bridge = AutoDriveDirectBridge(
        host=args.host,
        port=args.port,
        show_hud=args.show_hud,
        model_path=args.model,
        cls_model_path=args.classifier,
        max_speed=args.max_speed,
        compute_hz=args.compute_hz,
        lidar_fov_deg=args.lidar_fov,
    )
    print(f"[AutoDRIVE] {args.host}:{args.port} bekleniyor...")
    try:
        bridge.connect()
        bridge.run()
    finally:
        bridge.stop()


if __name__ == "__main__":
    main()
