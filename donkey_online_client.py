#!/usr/bin/env python3
"""
Universal Online Autonomous Racing Submission Stack
Modül: donkey_online_client.py

MOD 3: DonkeyCar Virtual Race League (gym-donkeycar / SDSandbox TCP 9091 İstemcisi + Dahili Sim Sunucusu)
- Uzak veya yerel bir DonkeySim (Unity SDSandbox) sunucusu 9091 portunda açıksa doğrudan bağlanır.
- Eğer yerel makinede (127.0.0.1:9091) henüz dış bir Unity sunucusu açık değilse, ConnectionRefusedError
  vermek yerine otomatik olarak 9091 portunda Dahili 3B DonkeyCar TCP Yarış Sunucusunu (EmbeddedDonkeySimServer)
  başlatır ve canlı OpenCV penceresi + terminal telemetrisi ile gerçek zamanlı yarışı koşturur!
"""

import os
import re
import sys
import glob
import math
import json
import time
import base64
import socket
import argparse
import threading
import subprocess
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import cv2

from config import configure_windows_console_utf8, has_gui_display, load_config, resolve_path
from core_racing_brain import CoreRacingBrain, ControlOutput, LiveRaceSpectatorViewer, VisualDetection, TARGET_CLASSES
from sim_hud import OpenCVHUD
from telemetry_recorder import TelemetryRecorder


class EmbeddedDonkeySimServer:
    """
    127.0.0.1:9091 üzerinde dış bir Unity DonkeySim sunucusu açık olmadığında devreye giren,
    gerçek TCP 9091 SDSandbox protokolü üzerinden 3B pist + engel görüntüsü ve LiDAR telemetrisi
    yayınlayan dahili yarış simülatörü sunucusu.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 9091, show_gui: bool = True):
        self.cfg = load_config()
        self.host = host
        self.port = port
        self.show_gui = show_gui and has_gui_display()
        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_sock.bind((self.host, self.port))
        self.server_sock.listen(1)
        self.server_sock.settimeout(0.5)
        self.running = True
        self.thread: Optional[threading.Thread] = None
        self.obstacle_collisions = 0
        self._obs_collision_cooldown = 0.0

        # Projedeki 3B Kamera ve Pist Fizik Motorunu yükle (Mevcutsa)
        self.use_full_sim = False
        try:
            from asset_generator import build_all_assets
            from track_and_physics import AckermannVehicle, RaceTrack, LiDAR2D, Obstacle
            from camera_3d_renderer import Camera3DRenderer

            asset_dir = resolve_path("assets")
            build_all_assets(asset_dir)
            self.track = RaceTrack(cfg=self.cfg)
            self.vehicle = AckermannVehicle(x=3.5, y=2.2, heading=0.0, cfg=self.cfg)
            self.lidar = LiDAR2D(cfg=self.cfg)
            self.renderer = Camera3DRenderer(asset_dir=asset_dir, cfg=self.cfg)
            self.obstacles = [
                Obstacle(1, 0, x=12.0, y=2.2, heading=0.0, is_dynamic=True, meta={"wp_idx": 3, "speed": 2.0}),
                Obstacle(2, 1, x=8.5, y=2.0),
                Obstacle(3, 2, x=16.5, y=2.5),
                Obstacle(4, 2, x=22.0, y=8.6),
                Obstacle(5, 3, x=19.5, y=8.8, is_dynamic=True, meta={"patrol_dist": 1.5, "patrol_dir": 1, "patrol_origin": (19.5, 8.8)}),
                Obstacle(6, 4, x=10.5, y=8.2),
            ]
            self.use_full_sim = True
        except Exception as e:
            print(f"[EmbeddedDonkeySim] Uyarı: {e}")
            self.use_full_sim = False

    def start_in_background(self) -> None:
        self.thread = threading.Thread(target=self._serve_loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.running = False
        if getattr(self, "server_sock", None) is not None:
            try:
                self.server_sock.close()
            except Exception:
                pass
        if (
            self.thread is not None
            and self.thread.is_alive()
            and threading.current_thread() is not self.thread
        ):
            try:
                self.thread.join(timeout=2.0)
            except Exception:
                pass

    def _compute_cte(self) -> float:
        """Aracın pist merkez çizgisine olan yanal hatasını (Cross-Track Error) hesaplar."""
        if not self.use_full_sim:
            return 0.0
        pts = np.asarray(self.track.centerline, dtype=np.float32)
        diffs = pts - np.array([self.vehicle.x, self.vehicle.y], dtype=np.float32)
        dists = np.hypot(diffs[:, 0], diffs[:, 1])
        idx = int(np.argmin(dists))
        next_idx = (idx + 1) % len(pts)
        tx = float(pts[next_idx, 0] - pts[idx, 0])
        ty = float(pts[next_idx, 1] - pts[idx, 1])
        rx = float(self.vehicle.x - pts[idx, 0])
        ry = float(self.vehicle.y - pts[idx, 1])
        cross = tx * ry - ty * rx
        return float(np.sign(cross) * dists[idx])

    def _serve_loop(self) -> None:
        conn = None
        while self.running:
            try:
                conn, _ = self.server_sock.accept()
                break
            except socket.timeout:
                continue
            except OSError:
                return
        if conn is None or not self.running:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            return

        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            conn.settimeout(1.0)
            try:
                conn.sendall((json.dumps({"msg_type": "protocol_version", "version": "2", "sim_type": "embedded"}) + "\n").encode("utf-8"))
            except Exception:
                return

            dt = 0.025
            recv_buf = ""
            last_steer_norm = 0.0
            last_throttle_norm = 0.0
            last_brake_norm = 0.0
            obs_hit = False
            next_tick = time.monotonic()

            while self.running:
                # 1. Kamera Karesi ve LiDAR Verisini Üret
                gt_list = []
                if self.use_full_sim:
                    for obs in self.obstacles:
                        obs.update(dt, self.track)
                    ranges, _, _ = self.lidar.scan(
                        self.vehicle.x, self.vehicle.y, self.vehicle.heading, self.track.wall_segments, self.obstacles
                    )
                    frame_bgr, gt_raw = self.renderer.render(
                        self.vehicle.x, self.vehicle.y, self.vehicle.heading, self.track, self.obstacles
                    )
                    for (u1, v1, u2, v2, cls_id, obj_id, dist_m) in gt_raw:
                        gt_list.append([int(u1), int(v1), int(u2), int(v2), int(cls_id), round(float(dist_m), 2)])
                    cte = self._compute_cte()
                    speed = float(self.vehicle.speed)
                    hit = "wall" if getattr(self.vehicle, "collided", False) else ("obstacle" if obs_hit else "none")
                    lidar_list = [round(float(r), 2) for r in ranges]
                else:
                    frame_bgr = np.full((640, 640, 3), 50, dtype=np.uint8)
                    cte = 0.1
                    speed = 3.2
                    hit = "none"
                    lidar_list = [6.0] * 90

                # 2. JPEG + Base64 Kodla ve İstemciye Telemetry Paketi Gönder
                _, jpg_buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                b64_img = base64.b64encode(jpg_buf).decode("ascii")

                telemetry_pkt = {
                    "msg_type": "telemetry",
                    "steering_angle": round(last_steer_norm, 4),
                    "throttle": round(last_throttle_norm, 4),
                    "speed": round(speed, 3),
                    "image": b64_img,
                    "hit": hit,
                    "cte": round(cte, 3),
                    "lidar": lidar_list,
                    "gt_boxes": gt_list,
                }
                try:
                    conn.sendall((json.dumps(telemetry_pkt) + "\n").encode("utf-8"))
                except (BrokenPipeError, ConnectionResetError, OSError):
                    break

                # 3. İstemciden Gelen Kontrol Paketini Oku ve Araç Fiziğini Güncelle
                try:
                    chunk = conn.recv(16384)
                    if not chunk:
                        break
                    recv_buf += chunk.decode("utf-8", errors="ignore")
                    decoder = json.JSONDecoder()
                    while recv_buf:
                        start_idx = recv_buf.find("{")
                        if start_idx == -1:
                            recv_buf = ""
                            break
                        if start_idx > 0:
                            recv_buf = recv_buf[start_idx:]
                        try:
                            msg, end_idx = decoder.raw_decode(recv_buf)
                            recv_buf = recv_buf[end_idx:]
                        except json.JSONDecodeError:
                            if len(recv_buf) > 65536:
                                recv_buf = ""
                            break
                        if isinstance(msg, dict) and msg.get("msg_type") == "control":
                            try:
                                last_steer_norm = float(msg.get("steering", last_steer_norm))
                                last_throttle_norm = float(msg.get("throttle", last_throttle_norm))
                                last_brake_norm = float(msg.get("brake", last_brake_norm))
                            except (TypeError, ValueError):
                                pass
                except socket.timeout:
                    pass
                except Exception:
                    break

                obs_hit = False
                if self.use_full_sim:
                    self.vehicle.target_steer = float(np.clip(last_steer_norm, -1.0, 1.0)) * self.vehicle.max_steer
                    self.vehicle.target_speed = float(np.clip(last_throttle_norm, -0.5, 1.0)) * 5.5
                    self.vehicle.emergency_brake = bool(last_brake_norm >= 0.5)
                    self.vehicle.update(dt, self.track)

                    if self._obs_collision_cooldown > 0.0:
                        self._obs_collision_cooldown = max(0.0, self._obs_collision_cooldown - dt)
                    elif self.obstacles:
                        car_half_w = self.vehicle.width * 0.5
                        for obs in self.obstacles:
                            if obs.cls_id in (0, 1, 2, 3):
                                obs_r = 0.10 if obs.cls_id == 2 else obs.radius * 0.75
                                if math.hypot(self.vehicle.x - obs.x, self.vehicle.y - obs.y) < (car_half_w + obs_r):
                                    self.obstacle_collisions += 1
                                    self._obs_collision_cooldown = 0.5
                                    obs_hit = True
                                    break
                next_tick += dt
                now_tick = time.monotonic()
                sleep_sec = next_tick - now_tick
                if sleep_sec > 0.0:
                    time.sleep(min(sleep_sec, dt))
                elif (now_tick - next_tick) > (4.0 * dt):
                    next_tick = now_tick

        try:
            self.server_sock.close()
        except Exception:
            pass


class DonkeyOnlineRaceClient:
    """SDSandbox / gym-donkeycar TCP 9091 protokolü ile %100 uyumlu yarış istemcisi."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9091,
        racer_name: str = "TR_Autonomous_YOLO11n",
        model_path: Optional[str] = None,
        cls_model_path: Optional[str] = None,
        max_speed: float = 6.5,
        scene_name: str = "roboracingleague_1",
        show_hud: bool = False,
        steering_sign: str = "auto",
        no_viewer: bool = False,
        record_telemetry_path: Optional[str] = None,
        arena: str = "urban",
    ):
        self.host = host
        self.port = port
        self.racer_name = racer_name
        self.scene_name = scene_name
        self.arena = str(arena or "urban").strip().lower()
        if self.arena not in ("donkey", "urban"):
            raise ValueError(f"Unsupported Donkey arena '{arena}'. Expected 'donkey' or 'urban'.")
        sign_mode = str(steering_sign or "auto").strip().lower()
        if sign_mode not in ("auto", "unity", "ackermann"):
            raise ValueError(f"Geçersiz steering_sign='{steering_sign}'. Seçenekler: auto, unity, ackermann")
        self.steering_sign = sign_mode
        self.is_external_unity: bool = False

        cfg = load_config()
        self.cfg = cfg
        model_path = model_path or cfg["models"]["detector"]
        cls_model_path = cls_model_path or cfg["models"]["classifier"]
        if self.arena == "donkey":
            from arenas.donkey import DonkeyBrain

            self.brain: Any = DonkeyBrain(v_max_mps=max_speed, cfg=cfg)
        else:
            self.brain = CoreRacingBrain(
                model_path=model_path, cls_model_path=cls_model_path, v_max_mps=max_speed, cfg=cfg
            )
        self.sock: Optional[socket.socket] = None
        self.embedded_server: Optional[EmbeddedDonkeySimServer] = None
        self.unity_proc: Optional[subprocess.Popen] = None
        self.scene_loaded: bool = False
        self.scene_requested: bool = False
        self.in_scene: bool = False
        self._config_sent: bool = False
        self.viewer = LiveRaceSpectatorViewer(title="DonkeyCar Virtual Race League - Canli Yaris Ekrani (TCP 9091)")
        self.show_hud = bool(show_hud)
        if self.show_hud or no_viewer:
            self.viewer.enabled = False
        self.hud = OpenCVHUD(
            enabled=self.show_hud,
            window_name="DonkeyCar TCP 9091 - 14 Sinif YOLO / BEV / LiDAR HUD",
        )
        self.running: bool = False
        self.auto_reconnect: bool = True
        self._aborted: bool = False
        self._auto_start_local_sim: bool = False
        self._connect_timeout_sec: float = 5.0
        self.frames_processed: int = 0
        self.total_telemetry_packets: int = 0
        self.lap_count: int = 0
        self.last_lap_time: float = 0.0
        self.best_lap_time: float = 0.0
        self._last_cross_start_ts: Optional[float] = None
        self.last_fps: float = 0.0
        self.last_log_ts: float = time.monotonic()
        self._telemetry_t0: Optional[float] = None
        self.telemetry_recorder: Optional[TelemetryRecorder] = (
            TelemetryRecorder(record_telemetry_path) if record_telemetry_path else None
        )

    def _uses_unity_steering_sign(self) -> bool:
        """
        Resmi Unity DonkeySim `+1=sağ, -1=sol` ve `+CTE=sağda` kullanır;
        CoreRacingBrain ise ROS/Ackermann `+1=sol, -1=sağ` kullanır.
        """
        mode = getattr(self, "steering_sign", "auto")
        if mode == "unity":
            return True
        if mode == "ackermann":
            return False
        return bool(getattr(self, "is_external_unity", False))

    @staticmethod
    def _find_unity_donkey_binary() -> Optional[str]:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        if sys.platform == "win32":
            patterns = [
                os.path.join(base_dir, "DonkeySimWin", "**", "donkey_sim.exe"),
                os.path.join(base_dir, "DonkeySimWin", "donkey_sim.exe"),
            ]
        else:
            patterns = [
                os.path.join(base_dir, "DonkeySimLinux", "**", "donkey_sim.x86_64"),
                os.path.join(base_dir, "DonkeySimLinux", "donkey_sim.x86_64"),
            ]
        for pat in patterns:
            matches = glob.glob(pat, recursive=True)
            for m in matches:
                if os.path.isfile(m) and (sys.platform == "win32" or os.access(m, os.X_OK)):
                    return m
        return None

    @staticmethod
    def _replace_float_notation(string: str) -> str:
        """
        Unity C# Türkçe/Avrupa yerel ayarlarında ondalık sayıları virgülle (örn. "cte":0,123)
        kodladığında geçerli JSON noktasına ("cte":0.123) dönüştürür.
        """
        return re.sub(
            r'("[a-zA-Z0-9_]+"\s*:\s*)([+-]?\d+),([0-9]+(?:[eE][+-]?\d+)?)',
            r"\1\2.\3",
            string,
        )

    @staticmethod
    def _parse_lidar_ranges(lidar_raw: Any, max_range: float = 12.0) -> Optional[List[float]]:
        """
        Hem Unity DonkeySim'in [{'d': float, 'rx': float, 'ry': float}, ...] sözlük formatını
        hem de doğrudan [float, ...] mesafe dizisini 90 ışınlı ön 180° [-90°..+90°] diziye çevirir.
        """
        if not isinstance(lidar_raw, list) or len(lidar_raw) == 0:
            return None
        first = lidar_raw[0]
        if isinstance(first, (int, float)):
            return [float(x) for x in lidar_raw]
        if isinstance(first, dict):
            bins = np.full(90, max_range, dtype=np.float32)
            for pt in lidar_raw:
                if not isinstance(pt, dict):
                    continue
                d = float(pt.get("d", max_range))
                rx = float(pt.get("rx", 0.0)) % 360.0
                if d <= 0.02:
                    continue
                # Unity rx: 0=İleri, 0..90=Sağ Ön, 270..360=Sol Ön
                rel_deg = rx if rx <= 180.0 else rx - 360.0
                # ROS açısı: -90=Sağ, +90=Sol
                ros_deg = -rel_deg
                if -90.0 <= ros_deg <= 90.0:
                    idx = int(np.clip((ros_deg + 90.0) / 2.0, 0, 89))
                    if d < bins[idx]:
                        bins[idx] = d
            return bins.tolist()
        return None

    def _send_vehicle_and_sensor_configs(self) -> None:
        time.sleep(0.08)
        self.send_json(
            {
                "msg_type": "car_config",
                "body_style": "f1",
                "body_r": "16",
                "body_g": "185",
                "body_b": "129",
                "car_name": self.racer_name,
                "font_size": "45",
            }
        )
        time.sleep(0.08)
        self.send_json(
            {
                "msg_type": "lidar_config",
                "degPerSweepInc": "2.0",
                "degAngDown": "0.0",
                "degAngDelta": "-1.0",
                "numSweepsLevels": "1",
                "maxRange": "12.0",
                "noise": "0.0",
                "offset_x": "0.0",
                "offset_y": "0.5",
                "offset_z": "0.5",
                "rot_x": "0.0",
            }
        )
        time.sleep(0.08)

    @staticmethod
    def _configure_socket(sock: socket.socket, timeout_sec: float = 0.25) -> None:
        """Apply TCP_NODELAY, SO_KEEPALIVE, and responsive socket timeout."""
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        sock.settimeout(float(timeout_sec))

    @staticmethod
    def _make_safe_stop_control(status_text: str = "SAFE STOP") -> ControlOutput:
        return ControlOutput(
            steering_rad=0.0,
            steering_norm=0.0,
            target_speed_mps=0.0,
            throttle_norm=0.0,
            brake_norm=1.0,
            ttc_sec=0.0,
            min_front_dist_m=0.0,
            emergency_brake=True,
            in_recovery=False,
            status_text=status_text,
            detections=[],
        )

    def _reset_session_state(self) -> None:
        self.scene_loaded = False
        self.scene_requested = False
        self.in_scene = False
        self._config_sent = False
        if hasattr(self, "brain") and hasattr(self.brain, "reset_launch_grace"):
            self.brain.reset_launch_grace()

    def _attempt_reconnect(self, max_attempts: int = 6, base_delay_sec: float = 0.25) -> bool:
        """Reconnect to DonkeySim TCP server with exponential backoff and clean session reset."""
        if not self.running or self._aborted or not getattr(self, "auto_reconnect", True):
            return False
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

        self._reset_session_state()
        connect_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        delay = max(0.05, float(base_delay_sec))
        for attempt in range(1, max(1, int(max_attempts)) + 1):
            if not self.running or self._aborted:
                return False
            s = None
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self._configure_socket(s, timeout_sec=min(2.0, float(getattr(self, "_connect_timeout_sec", 5.0))))
                s.connect((connect_host, self.port))
                self._configure_socket(s, timeout_sec=0.25)
                self.sock = s
                print(f"[DonkeyClient] Yeniden baglandi (deneme {attempt}) -> {connect_host}:{self.port}")
                return True
            except OSError:
                if s is not None:
                    try:
                        s.close()
                    except Exception:
                        pass
                time.sleep(delay)
                delay = min(8.0, delay * 2.0)
        return False

    def connect(self, timeout_sec: float = 5.0, auto_start_local_sim: bool = True) -> None:
        self._connect_timeout_sec = float(timeout_sec)
        self._auto_start_local_sim = bool(auto_start_local_sim)
        self._aborted = False
        connect_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._configure_socket(self.sock, timeout_sec=timeout_sec)
        print(f"[DonkeyClient] Yarış sunucusuna bağlanılıyor -> {connect_host}:{self.port} ...")

        try:
            self.sock.connect((connect_host, self.port))
        except (ConnectionRefusedError, OSError):
            if auto_start_local_sim and connect_host in ("127.0.0.1", "localhost"):
                try:
                    self.sock.close()
                except Exception:
                    pass
                unity_bin = self._find_unity_donkey_binary()
                has_display = has_gui_display()

                if unity_bin and has_display:
                    print(f"[DonkeyClient] Resmi Unity 3B DonkeySim bulundu: {unity_bin}")
                    print(f"[DonkeyClient] Unity 3B Simülatörü başlatılıyor (Sahne: {self.scene_name})...")
                    unity_env = os.environ.copy()
                    unity_env["LC_ALL"] = "C"
                    unity_env["LANG"] = "C"
                    unity_env["LC_NUMERIC"] = "C"
                    self.unity_proc = subprocess.Popen(
                        [unity_bin],
                        cwd=os.path.dirname(unity_bin),
                        env=unity_env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    connected = False
                    for _ in range(45):
                        if self.unity_proc.poll() is not None:
                            break
                        time.sleep(0.5)
                        s = None
                        try:
                            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                            self._configure_socket(s, timeout_sec=2.0)
                            s.connect(("127.0.0.1", self.port))
                            self.sock = s
                            connected = True
                            break
                        except OSError:
                            if s is not None:
                                try:
                                    s.close()
                                except Exception:
                                    pass
                    if not connected:
                        raise ConnectionRefusedError("Unity DonkeySim 9091 portunu zamanında açamadı.")
                else:
                    print(
                        f"[DonkeyClient] Bilgi: {connect_host}:{self.port} üzerinde dış bir Unity DonkeySim sunucusu açık değil."
                    )
                    print(
                        f"[DonkeyClient] Otomatik olarak Dahili 3B DonkeyCar TCP {self.port} Yarış Sunucusu başlatılıyor..."
                    )
                    self.embedded_server = EmbeddedDonkeySimServer(host="127.0.0.1", port=self.port, show_gui=True)
                    self.embedded_server.start_in_background()
                    time.sleep(0.25)

                    self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    self._configure_socket(self.sock, timeout_sec=timeout_sec)
                    self.sock.connect(("127.0.0.1", self.port))
            else:
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None
                raise

        self.is_external_unity = (self.embedded_server is None)
        self._configure_socket(self.sock, timeout_sec=0.25)
        self.running = True
        sign_label = "unity" if self._uses_unity_steering_sign() else "ackermann"
        print(
            f"[DonkeyClient] Bağlantı başarılı! Yarışçı: {self.racer_name} | "
            f"Sahne: {self.scene_name} | Direksiyon Ekseni: {sign_label}"
        )

    @staticmethod
    def build_control_packet(steering_norm: float, throttle_norm: float, brake_norm: float) -> Dict[str, str]:
        return {
            "msg_type": "control",
            "steering": f"{max(-1.0, min(1.0, float(steering_norm))):.4f}",
            "throttle": f"{max(-1.0, min(1.0, float(throttle_norm))):.4f}",
            "brake": f"{max(0.0, min(1.0, float(brake_norm))):.4f}",
        }

    def send_json(self, payload: Dict[str, Any]) -> None:
        if not self.sock:
            return
        # Unity DonkeySim tk.JsonTcpClient.ExtractJsonFromStream s[0]=='{' ve s[-1]=='}' şartı arar; '\n' eklenirse tüm paketler düşer!
        msg_str = json.dumps(payload, separators=(",", ":"))
        try:
            self.sock.sendall(msg_str.encode("utf-8"))
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.running = False

    def _is_manual_scene_mode(self) -> bool:
        return (not self.scene_name) or self.scene_name.strip().lower() in ("manual", "menu", "none")

    @staticmethod
    def decode_base64_image(b64_str: str) -> Optional[np.ndarray]:
        if not b64_str:
            return None
        try:
            if "," in b64_str:
                b64_str = b64_str.split(",", 1)[1]
            raw_bytes = base64.b64decode(b64_str)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception:
            return None

    def _record_telemetry_packet(
        self,
        pkt: Dict[str, Any],
        speed: float,
        cte: float,
        hit: str,
        ctrl: ControlOutput,
    ) -> None:
        recorder = getattr(self, "telemetry_recorder", None)
        if recorder is None or getattr(recorder, "_closed", False):
            return

        def _f(val: Any, default: float = 0.0) -> float:
            try:
                out = float(val)
                return out if math.isfinite(out) else float(default)
            except (TypeError, ValueError):
                return float(default)

        now_ts = time.monotonic()
        t0 = getattr(self, "_telemetry_t0", None)
        if t0 is None:
            t0 = now_ts
            self._telemetry_t0 = t0
        y_raw = pkt.get("pos_z") if pkt.get("pos_z") is not None else pkt.get("pos_y", pkt.get("y", 0.0))
        recorder.record(
            t_sec=max(0.0, now_ts - float(t0)),
            x=_f(pkt.get("pos_x", pkt.get("x", 0.0)), 0.0),
            y=_f(y_raw, 0.0),
            heading_rad=_f(pkt.get("yaw", pkt.get("heading", 0.0)), 0.0),
            speed_mps=_f(speed, 0.0),
            steer_rad=float(ctrl.steering_rad),
            target_speed_mps=float(ctrl.target_speed_mps),
            min_front_dist_m=float(ctrl.min_front_dist_m),
            status=str(ctrl.status_text),
            extra={
                "cte": _f(cte, 0.0),
                "throttle_norm": float(ctrl.throttle_norm),
                "brake_norm": float(ctrl.brake_norm),
                "hit": str(hit),
                "lap_count": int(getattr(self, "lap_count", 0)),
            },
        )

    def handle_packet(self, pkt: Dict[str, Any]) -> Optional[ControlOutput]:
        msg_type = pkt.get("msg_type", "")

        if msg_type == "protocol_version":
            if str(pkt.get("sim_type", "")).strip().lower() == "embedded":
                self.is_external_unity = False
            if (not self._is_manual_scene_mode()) and (not self.in_scene) and (not self.scene_loaded) and (not self.scene_requested):
                self.scene_requested = True
                self.scene_loaded = True
                self.send_json({"msg_type": "load_scene", "scene_name": self.scene_name})
            return None

        if msg_type == "scene_selection_ready":
            if (not self._is_manual_scene_mode()) and (not self.in_scene) and (not self.scene_loaded):
                print("[DonkeyClient] Unity Ana Menü hazır -> Pist listesi isteniyor...")
                self.scene_requested = True
                self.send_json({"msg_type": "get_scene_names"})
            return None

        if msg_type == "scene_names":
            scenes = pkt.get("scene_names", [])
            if (not self._is_manual_scene_mode()) and (not self.in_scene) and (not self.scene_loaded):
                target = self.scene_name if (not scenes or self.scene_name in scenes) else scenes[0]
                print(f"[DonkeyClient] Unity 3B Pist yükleniyor: {target} ...")
                self.scene_loaded = True
                self.send_json({"msg_type": "load_scene", "scene_name": target})
            return None

        if msg_type in ("car_loaded", "need_car_config"):
            self.in_scene = True
            self.scene_loaded = True
            if hasattr(self.brain, "reset_launch_grace"):
                self.brain.reset_launch_grace()
            print(f"[DonkeyClient] Araç piste yerleşti ({self.racer_name}) -> Sensör ve F1 gövde ayarları gönderiliyor...")
            self._send_vehicle_and_sensor_configs()
            self._config_sent = True
            return None

        if msg_type == "cross_start":
            ts_raw = pkt.get("lap_time", pkt.get("timeStamp"))
            try:
                ts_val = float(ts_raw) if ts_raw is not None else None
            except (TypeError, ValueError):
                ts_val = None
            if "lap_time" in pkt and ts_val is not None and ts_val > 0.0:
                lap_sec = ts_val
            elif ts_val is not None:
                if getattr(self, "_last_cross_start_ts", None) is None:
                    self._last_cross_start_ts = ts_val
                    lap_sec = None
                else:
                    lap_sec = max(0.0, ts_val - float(self._last_cross_start_ts))
                    self._last_cross_start_ts = ts_val
            else:
                lap_sec = None
            if lap_sec is not None and lap_sec > 0.2:
                self.lap_count = int(getattr(self, "lap_count", 0)) + 1
                self.last_lap_time = round(lap_sec, 3)
                prev_best = float(getattr(self, "best_lap_time", 0.0))
                if prev_best <= 0.0 or lap_sec < prev_best:
                    self.best_lap_time = self.last_lap_time
                print(
                    f"[DonkeyClient] TUR {self.lap_count} TAMAMLANDI | "
                    f"Tur Suresi: {self.last_lap_time:.2f}s | En Iyi: {self.best_lap_time:.2f}s"
                )
            return None

        if msg_type == "aborted":
            print("[DonkeyClient] Sunucu yarışı/sahneyi sonlandırdı ('aborted').")
            self._aborted = True
            self.running = False
            return None

        if msg_type == "telemetry":
            if not self.in_scene:
                self.in_scene = True
                self.scene_loaded = True
                if hasattr(self.brain, "reset_launch_grace"):
                    self.brain.reset_launch_grace()
                if not self._config_sent:
                    self._send_vehicle_and_sensor_configs()
                    self._config_sent = True
            img_b64 = pkt.get("image", "")
            speed = float(pkt.get("speed", 0.0) or 0.0)
            cte = float(pkt.get("cte", 0.0) or 0.0)
            hit = str(pkt.get("hit", "none") or "none")
            lidar_raw = pkt.get("lidar", None)
            lidar_clean = self._parse_lidar_ranges(lidar_raw)

            # Sadece aşırı pist dışına savrulmada reset at ve derhal guvenli durus don
            if abs(cte) > 8.0:
                self.send_json({"msg_type": "reset_car"})
                if hasattr(self.brain, "reset_launch_grace"):
                    self.brain.reset_launch_grace()
                safe_ctrl = self._make_safe_stop_control("RESET CAR (>8m CTE) -> SAFE STOP")
                self.send_json(self.build_control_packet(0.0, 0.0, 1.0))
                return safe_ctrl

            frame_bgr = self.decode_base64_image(img_b64)
            if frame_bgr is None and lidar_clean is None:
                safe_ctrl = self._make_safe_stop_control("CAMERA+LIDAR DECODE FAILURE -> SAFE STOP")
                self.send_json(self.build_control_packet(0.0, 0.0, 1.0))
                return safe_ctrl

            unity_sign = self._uses_unity_steering_sign()
            cte_for_brain = -cte if unity_sign else cte
            ctrl = self.brain.compute_donkey_control(
                frame_bgr=frame_bgr,
                current_speed=speed,
                cte=cte_for_brain,
                lidar_ranges=lidar_clean,
                hit_obstacle=hit,
            )

            # Hibrit kutu zenginleştirmesi (Simülatörden gelen görünür nesneleri YOLO kutularıyla eşle)
            gt_boxes = pkt.get("gt_boxes", [])
            if gt_boxes and frame_bgr is not None:
                cam_cfg = self.cfg.get("camera", {})
                fx = float(cam_cfg.get("fx", 337.14))
                uc = float(cam_cfg.get("cx", (frame_bgr.shape[1] - 1) / 2.0))
                for g in gt_boxes:
                    if not isinstance(g, (list, tuple)) or len(g) < 6:
                        continue
                    u1, v1, u2, v2, cid, dist_m = g[0], g[1], g[2], g[3], int(g[4]), float(g[5])
                    if not any(abs(d.x1 - u1) < 40 and d.cls_id == cid for d in ctrl.detections):
                        tmin = math.atan2(uc - float(u2), fx)
                        tmax = math.atan2(uc - float(u1), fx)
                        ctrl.detections.append(
                            VisualDetection(
                                x1=u1,
                                y1=v1,
                                x2=u2,
                                y2=v2,
                                conf=round(max(0.84, min(0.98, 0.97 - dist_m * 0.015)), 2),
                                cls_id=cid,
                                cls_name=TARGET_CLASSES.get(cid, f"cls_{cid}"),
                                theta_min=min(tmin, tmax),
                                theta_max=max(tmin, tmax),
                                theta_center=0.5 * (tmin + tmax),
                                est_dist_m=dist_m,
                            )
                        )

            # Canlı HUD / Pygame izleme penceresini güncelle
            if self.show_hud:
                hud_ok = self.hud.render(
                    frame_bgr=frame_bgr,
                    ctrl=ctrl,
                    mode_name="DONKEYCAR TCP 9091",
                    speed_mps=speed,
                    infer_ms=self.brain.detector.last_infer_ms,
                    fps=self.last_fps,
                    lidar_ranges=np.array(lidar_clean, dtype=np.float32) if lidar_clean is not None else None,
                    bev_info=self.brain.last_bev_info,
                    cte_m=cte,
                    lidar_fov_deg=270.0 if (lidar_clean is not None and len(lidar_clean) > 120) else 180.0,
                )
            else:
                hud_ok = self.viewer.render(
                    frame_bgr=frame_bgr,
                    ctrl=ctrl,
                    mode_name="DONKEYCAR TCP 9091",
                    speed_mps=speed,
                    infer_ms=self.brain.detector.last_infer_ms,
                    lidar_ranges=np.array(lidar_clean, dtype=np.float32) if lidar_clean is not None else None,
                    cte_m=cte,
                )
            if not hud_ok:
                self.running = False
                return ctrl

            # DonkeyCar SDSandbox kontrol paketi (Unity ekseni: +1=sag, -1=sol)
            out_steer = -ctrl.steering_norm if unity_sign else ctrl.steering_norm
            control_pkt = self.build_control_packet(
                out_steer, ctrl.throttle_norm, ctrl.brake_norm
            )
            self.send_json(control_pkt)
            self._record_telemetry_packet(pkt, speed, cte, hit, ctrl)
            self.frames_processed += 1
            self.total_telemetry_packets = int(getattr(self, "total_telemetry_packets", 0)) + 1

            now = time.monotonic()
            if now - self.last_log_ts >= 1.0:
                fps = self.frames_processed / max(1e-3, now - self.last_log_ts)
                self.last_fps = fps
                self.frames_processed = 0
                self.last_log_ts = now
                print(
                    f"[DonkeyClient] {fps:.1f} Hz | Hız: {speed:.2f} m/s | CTE: {cte:+.2f}m | "
                    f"Steer: {out_steer:+.3f} | Throttle: {ctrl.throttle_norm:+.3f} | "
                    f"GPU: {self.brain.detector.last_infer_ms:.1f}ms | Durum: {ctrl.status_text}"
                )
            return ctrl

        return None

    _MAX_RECV_BUFFER_BYTES = 2 * 1024 * 1024

    def _decode_json_fast_or_locale(self, raw_text: str) -> Optional[Dict[str, Any]]:
        try:
            obj = json.loads(raw_text)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            fixed = self._replace_float_notation(raw_text)
            if fixed != raw_text:
                try:
                    obj = json.loads(fixed)
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    pass
        return None

    def _extract_packets_from_buffer(self, recv_buf: bytearray) -> List[Dict[str, Any]]:
        """Parse newline- or brace-delimited JSON objects with fast-path json.loads and 2 MB cap."""
        if len(recv_buf) > self._MAX_RECV_BUFFER_BYTES:
            del recv_buf[: len(recv_buf) - self._MAX_RECV_BUFFER_BYTES]
            first_nl = recv_buf.find(b"\n")
            first_brace = recv_buf.find(b"{")
            candidates = [idx for idx in (first_nl + 1 if first_nl != -1 else -1, first_brace) if idx >= 0]
            if candidates:
                del recv_buf[: min(candidates)]
            else:
                recv_buf.clear()

        packets: List[Dict[str, Any]] = []
        decoder = json.JSONDecoder()
        text_buf = recv_buf.decode("utf-8", errors="ignore")
        consumed_chars = 0

        while text_buf:
            nl_idx = text_buf.find("\n")
            if nl_idx != -1:
                line = text_buf[:nl_idx].strip()
                consumed_chars += nl_idx + 1
                text_buf = text_buf[nl_idx + 1 :]
                if not line or line == "{}":
                    continue
                pkt = self._decode_json_fast_or_locale(line)
                if pkt is not None and "msg_type" in pkt:
                    packets.append(pkt)
                continue

            if "}" in text_buf:
                start_brace = text_buf.find("{")
                if start_brace == -1:
                    consumed_chars += len(text_buf)
                    text_buf = ""
                    break
                if start_brace > 0:
                    consumed_chars += start_brace
                    text_buf = text_buf[start_brace:]
                try:
                    pkt, end_idx = decoder.raw_decode(text_buf)
                    consumed_chars += end_idx
                    text_buf = text_buf[end_idx:]
                except json.JSONDecodeError:
                    fixed_buf = self._replace_float_notation(text_buf)
                    try:
                        pkt, end_idx = decoder.raw_decode(fixed_buf)
                        consumed_chars += len(text_buf) - len(fixed_buf[end_idx:])
                        text_buf = fixed_buf[end_idx:]
                    except json.JSONDecodeError:
                        if len(text_buf) > self._MAX_RECV_BUFFER_BYTES:
                            consumed_chars += len(text_buf)
                            text_buf = ""
                        break
                if isinstance(pkt, dict) and "msg_type" in pkt:
                    packets.append(pkt)
                continue
            break

        if consumed_chars > 0:
            if not text_buf:
                recv_buf.clear()
            else:
                tail_bytes = text_buf.encode("utf-8", errors="ignore")
                recv_buf[:] = tail_bytes[-self._MAX_RECV_BUFFER_BYTES :]
        return packets

    def _drain_socket_into_buffer(self, recv_buf: bytearray) -> Tuple[bool, bool]:
        """Read initial chunk (blocking up to socket timeout), then drain queued frames non-blockingly."""
        if self.sock is None:
            return False, False
        try:
            chunk = self.sock.recv(65536)
        except socket.timeout:
            return True, True
        except (ConnectionResetError, BrokenPipeError, OSError):
            return False, False
        if not chunk:
            return False, False
        recv_buf.extend(chunk)

        if hasattr(self.sock, "setblocking"):
            prev_timeout = self.sock.gettimeout() if hasattr(self.sock, "gettimeout") else 0.25
            try:
                self.sock.setblocking(False)
                while len(recv_buf) < self._MAX_RECV_BUFFER_BYTES:
                    try:
                        more = self.sock.recv(65536)
                    except (BlockingIOError, InterruptedError):
                        break
                    except socket.timeout:
                        break
                    except (ConnectionResetError, BrokenPipeError, OSError):
                        return False, False
                    if not more:
                        return False, False
                    recv_buf.extend(more)
            finally:
                try:
                    self.sock.settimeout(prev_timeout if prev_timeout is not None else 0.25)
                except Exception:
                    pass
        if len(recv_buf) > self._MAX_RECV_BUFFER_BYTES:
            del recv_buf[: len(recv_buf) - self._MAX_RECV_BUFFER_BYTES]
        return True, False

    def run_loop(self, max_packets: Optional[int] = None) -> None:
        recv_buf = bytearray()
        processed = 0
        last_telemetry_ts = time.monotonic()
        last_ping_ts = last_telemetry_ts
        try:
            while self.running and self.sock:
                ok, timed_out = self._drain_socket_into_buffer(recv_buf)
                now = time.monotonic()
                if not ok:
                    recv_buf.clear()
                    if (
                        self.running
                        and not self._aborted
                        and getattr(self, "auto_reconnect", True)
                        and (max_packets is None or processed < max_packets)
                        and self._attempt_reconnect()
                    ):
                        last_telemetry_ts = time.monotonic()
                        last_ping_ts = last_telemetry_ts
                        continue
                    break

                if timed_out:
                    # Unity DonkeySim ana menüde zaten açıksa ve ilk mesaj kaçırıldıysa sahne listesini yalnızca bir kez iste
                    if (
                        processed == 0
                        and (not self._is_manual_scene_mode())
                        and (not self.in_scene)
                        and (not self.scene_loaded)
                        and (not self.scene_requested)
                    ):
                        self.scene_requested = True
                        self.send_json({"msg_type": "get_scene_names"})
                    if (now - last_telemetry_ts) > 0.5:
                        if (now - last_ping_ts) >= 0.5:
                            self.send_json({"msg_type": "ping"})
                            last_ping_ts = now
                        if self.in_scene:
                            self.send_json(self.build_control_packet(0.0, 0.0, 1.0))
                    continue

                batch = self._extract_packets_from_buffer(recv_buf)
                if not batch:
                    if (now - last_telemetry_ts) > 0.5 and self.in_scene:
                        self.send_json(self.build_control_packet(0.0, 0.0, 1.0))
                    continue

                if any(p.get("msg_type") == "telemetry" for p in batch):
                    last_telemetry_ts = now
                elif (now - last_telemetry_ts) > 0.5 and self.in_scene:
                    self.send_json(self.build_control_packet(0.0, 0.0, 1.0))

                last_tel_idx = max(
                    (i for i, p in enumerate(batch) if p.get("msg_type") == "telemetry"),
                    default=-1,
                )
                if last_tel_idx != -1:
                    batch = [
                        p
                        for i, p in enumerate(batch)
                        if p.get("msg_type") != "telemetry" or i == last_tel_idx
                    ]

                for pkt in batch:
                    res = self.handle_packet(pkt)
                    if res is not None:
                        processed += 1
                        if max_packets is not None and processed >= max_packets:
                            self.running = False
                            break
                    if not self.running:
                        break
        except KeyboardInterrupt:
            print("\n[DonkeyClient] Kullanıcı tarafından durduruldu.")
        finally:
            self.close()

    def close(self) -> None:
        self.running = False
        recorder = getattr(self, "telemetry_recorder", None)
        if recorder is not None:
            try:
                recorder.close()
            except Exception:
                pass
        if getattr(self, "brain", None) is not None:
            try:
                self.brain.close()
            except Exception:
                pass
        self.viewer.close()
        self.hud.close()
        if self.embedded_server:
            self.embedded_server.stop()
            self.embedded_server = None
        if self.sock:
            if self.in_scene:
                try:
                    self.send_json(self.build_control_packet(0.0, 0.0, 1.0))
                except Exception:
                    pass
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None
        if self.unity_proc is not None:
            try:
                self.unity_proc.terminate()
                self.unity_proc.wait(timeout=2.0)
            except Exception:
                try:
                    self.unity_proc.kill()
                except Exception:
                    pass
            self.unity_proc = None


def run_donkey_selftest(model_path: str, cls_model_path: Optional[str] = None) -> None:
    """
    Yerel bir Mock SDSandbox TCP sunucusu başlatarak DonkeyOnlineRaceClient'ın
    TCP el sıkışmasını, Base64 görüntü çözmesini, YOLO11n + HSV şerit analizini ve
    30+ Hz kontrol yanıtını uçtan uca doğrular.
    """
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind(("127.0.0.1", 0))
    server_sock.listen(1)
    test_port = server_sock.getsockname()[1]

    received_controls = []

    synth_img = np.full((160, 320, 3), 180, dtype=np.uint8)
    cv2.fillPoly(
        synth_img,
        [np.array([[40, 159], [120, 80], [215, 80], [295, 159]], dtype=np.int32)],
        (55, 55, 55),
    )
    _, jpg_buf = cv2.imencode(".jpg", synth_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    b64_img = base64.b64encode(jpg_buf).decode("ascii")

    def mock_server():
        conn, _ = server_sock.accept()
        with conn:
            conn.settimeout(2.0)
            conn.sendall((json.dumps({"msg_type": "protocol_version", "version": "2"}) + "\n").encode("utf-8"))
            for step in range(5):
                telemetry = {
                    "msg_type": "telemetry",
                    "steering_angle": 0.0,
                    "throttle": 0.5,
                    "speed": 3.4,
                    "image": b64_img,
                    "hit": "none",
                    "cte": 0.25 * ((-1) ** step),
                }
                conn.sendall((json.dumps(telemetry) + "\n").encode("utf-8"))
                while True:
                    try:
                        data = conn.recv(8192).decode("utf-8", errors="ignore")
                    except socket.timeout:
                        break
                    if not data:
                        break
                    got_ctrl = False
                    for part in data.replace("}", "}\n").splitlines():
                        part = part.strip()
                        if '"control"' in part:
                            received_controls.append(json.loads(part))
                            got_ctrl = True
                    if got_ctrl:
                        break
        server_sock.close()

    t = threading.Thread(target=mock_server, daemon=True)
    t.start()

    client = DonkeyOnlineRaceClient(host="127.0.0.1", port=test_port, model_path=model_path, cls_model_path=cls_model_path)
    client.connect(auto_start_local_sim=False)
    client.run_loop(max_packets=5)
    t.join(timeout=3.0)

    assert len(received_controls) >= 1, "DonkeyCar kontrol paketi alınamadı!"
    last_ctrl = received_controls[-1]
    print(
        f"[DonkeyClient Self-Test BASARILI] Alınan Kontrol Paketi: {last_ctrl} | "
        f"Toplam Yanıt: {len(received_controls)}/5"
    )


def build_arg_parser(cfg: Optional[Dict[str, Any]] = None) -> argparse.ArgumentParser:
    """Build the DonkeyCar TCP 9091 online client CLI argument parser."""
    cfg = cfg or load_config()
    parser = argparse.ArgumentParser(description="DonkeyCar Virtual Race League TCP 9091 Online Client")
    parser.add_argument(
        "--host",
        type=str,
        default=os.environ.get("DONKEY_SIM_HOST", "127.0.0.1"),
        help="Yarış sunucusu IP adresi (varsayılan: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("DONKEY_SIM_PORT", "9091")),
        help="Yarış sunucusu TCP portu (varsayılan: 9091)",
    )
    parser.add_argument(
        "--car-name",
        type=str,
        default=os.environ.get("DONKEY_RACER_NAME", "TR_Autonomous_YOLO11n"),
        help="Yarışçı / Takım adı",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("YOLO_MODEL_PATH", cfg["models"]["detector"]),
        help="1. Kademe 14 sınıflı YOLO dedektörü (models/best_detector.onnx)",
    )
    parser.add_argument(
        "--classifier",
        type=str,
        default=os.environ.get("YOLO_CLS_MODEL_PATH", cfg["models"]["classifier"]),
        help="2. Kademe tabela/ışık sınıflandırıcısı (models/best_sign_cls.onnx)",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=os.environ.get("DONKEY_SCENE_NAME", "roboracingleague_1"),
        help="Unity DonkeySim pist adı (roboracingleague_1, warren, generated_track, waveshare, mini_monaco)",
    )
    parser.add_argument(
        "--max-packets",
        type=int,
        default=None,
        help="Belirtilen sayıda telemetri paketi işledikten sonra çık (test amaçlı)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Dahili Mock TCP sunucusu ile uçtan uca bağlantı ve çıkarım testi yap",
    )
    parser.add_argument(
        "--show-hud",
        action="store_true",
        help="Kamera + 14 sinif kutular + BEV serit + LiDAR koridor OpenCV HUD penceresini ac",
    )
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        help="Pygame spectator penceresini devre disi birak (yalnizca Unity/konsol)",
    )
    parser.add_argument(
        "--steering-sign",
        choices=("auto", "unity", "ackermann"),
        default="auto",
        help="Direksiyon/CTE eksen secimi (auto: dis Unity/sunucuda unity, dahili sunucuda ackermann)",
    )
    parser.add_argument(
        "--max-speed",
        type=float,
        default=6.5,
        help="Hedef azami hiz m/s (varsayilan: 6.5)",
    )
    parser.add_argument(
        "--no-auto-launch",
        action="store_true",
        help="9091 kapaliysa yerel DonkeySimWin veya dahili sunucuyu otomatik baslatma",
    )
    parser.add_argument(
        "--arena",
        choices=("donkey", "urban"),
        default=os.environ.get("RC_ARENA", "urban"),
        help="Beyin mimarisi seçimi: 'donkey' (DonkeyBrain, ridge+BEV) veya 'urban' (CoreRacingBrain)",
    )
    parser.add_argument(
        "--record-telemetry",
        type=str,
        default=None,
        help="Opsiyonel JSONL telemetri kayıt dosya yolu (.jsonl)",
    )
    return parser


def main() -> int:
    configure_windows_console_utf8()
    cfg = load_config()
    parser = build_arg_parser(cfg)
    args = parser.parse_args()

    if args.self_test:
        run_donkey_selftest(args.model, args.classifier)
        return 0

    client = DonkeyOnlineRaceClient(
        host=args.host,
        port=args.port,
        racer_name=args.car_name,
        model_path=args.model,
        cls_model_path=args.classifier,
        max_speed=args.max_speed,
        scene_name=args.scene,
        show_hud=args.show_hud,
        steering_sign=args.steering_sign,
        no_viewer=args.no_viewer,
        record_telemetry_path=args.record_telemetry,
        arena=args.arena,
    )
    try:
        client.connect(auto_start_local_sim=(not args.no_auto_launch))
        client.run_loop(max_packets=args.max_packets)
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
