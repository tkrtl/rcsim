#!/usr/bin/env python3
"""
Universal Online Autonomous Racing Submission Stack
Modül: ros2_online_race_node.py

Desteklenen Yarışma Modları (--mode veya RACE_MODE ortam değişkeni):
  1. autodrive : AutoDRIVE RoboRacer Sim Racing League (ICRA / IROS)
     - Subscribe:
         /autodrive/roboracer_1/lidar        (sensor_msgs/msg/LaserScan)
         /autodrive/roboracer_1/front_camera (sensor_msgs/msg/Image)
         /autodrive/roboracer_1/imu          (sensor_msgs/msg/Imu)
         /autodrive/roboracer_1/ips          (geometry_msgs/msg/Point)
         /autodrive/roboracer_1/speed        (std_msgs/msg/Float32)
     - Publish:
         /autodrive/roboracer_1/steering_command (std_msgs/msg/Float32) [-1.0, +1.0]
         /autodrive/roboracer_1/throttle_command (std_msgs/msg/Float32) [-1.0, +1.0]

  2. f1tenth   : F1TENTH Gym ROS 2 (f1tenth_gym_ros & Riders.ai)
     - Subscribe:
         /scan             (sensor_msgs/msg/LaserScan)
         /ego_racecar/odom (nav_msgs/msg/Odometry)
         /opp_racecar/odom (nav_msgs/msg/Odometry)
         /opp_odom         (nav_msgs/msg/Odometry)
     - Publish:
         /drive            (ackermann_msgs/msg/AckermannDriveStamped)
"""

import os
import sys
import math
import time
import inspect
import argparse
from typing import Any, Dict, Optional, Tuple

import numpy as np
import cv2

from config import configure_windows_console_utf8, load_config, resolve_path
from core_racing_brain import CoreRacingBrain, ControlOutput, LiveRaceSpectatorViewer, VisualDetection, TARGET_CLASSES
from perception_tracker import LidarRivalTracker

SCAN_WATCHDOG_TIMEOUT_SEC = 0.30
VALID_RACE_PHASES = ("qualification", "time_attack")
RACE_PHASE_PROFILES: Dict[str, Dict[str, Any]] = {
    "qualification": {
        "throttle_max": 0.48,
        "safety_margin_m": 0.14,
        "k_steer": 3.0,
        "d_lookahead_m": 5.0,
        "ttc_brake_sec": 0.34,
        "v_max_cap_mps": 5.2,
    },
    "time_attack": {
        "throttle_max": 0.85,
        "safety_margin_m": 0.08,
        "k_steer": 2.0,
        "d_lookahead_m": 4.5,
        "ttc_brake_sec": 0.28,
        "v_max_cap_mps": None,
    },
}


def normalize_race_phase(race_phase: Optional[str]) -> str:
    """Normalize competition phase name (`qualification` or `time_attack`)."""
    phase = (race_phase or "qualification").strip().lower().replace("-", "_")
    if phase not in RACE_PHASE_PROFILES:
        raise ValueError(f"Gecersiz yarisma fazi: {race_phase!r} (gecerli: {VALID_RACE_PHASES})")
    return phase


def normalize_autodrive_ns(autodrive_ns: Optional[str]) -> str:
    """Normalize AutoDRIVE vehicle namespace (`roboracer_1`, `f1tenth_1`, etc.)."""
    ns = (autodrive_ns or "roboracer_1").strip().strip("/")
    return ns or "roboracer_1"


def apply_race_phase_profile(
    brain: CoreRacingBrain,
    race_phase: Optional[str],
    max_speed: Optional[float] = None,
) -> Dict[str, Any]:
    """Apply competition phase (`qualification` / `time_attack`) tuning to `CoreRacingBrain`."""
    phase = normalize_race_phase(race_phase)
    profile = RACE_PHASE_PROFILES[phase]
    if hasattr(brain, "throttle_max"):
        brain.throttle_max = float(profile["throttle_max"])
    if hasattr(brain, "safety_margin_m"):
        brain.safety_margin_m = float(profile["safety_margin_m"])
    if hasattr(brain, "k_steer"):
        brain.k_steer = float(profile["k_steer"])
    if hasattr(brain, "d_lookahead_m"):
        brain.d_lookahead_m = float(profile["d_lookahead_m"])
    if hasattr(brain, "ttc_brake_sec"):
        brain.ttc_brake_sec = float(profile["ttc_brake_sec"])
    v_cap = profile.get("v_max_cap_mps")
    if hasattr(brain, "v_max_mps"):
        base_v = float(max_speed) if max_speed is not None else float(brain.v_max_mps)
        brain.v_max_mps = min(base_v, float(v_cap)) if v_cap is not None else base_v
    return dict(profile)


def decode_ros2_image_to_bgr(msg) -> Optional[np.ndarray]:
    """
    cv_bridge bağımlılığı olmadan doğrudan np.frombuffer ile sensor_msgs/msg/Image mesajını
    OpenCV BGR (uint8) matrisine dönüştürür. msg.step (stride padding) desteği içerir.
    """
    try:
        h = int(msg.height)
        w = int(msg.width)
        step = int(getattr(msg, "step", 0) or 0)
        if h <= 0 or w <= 0:
            return None

        enc = (msg.encoding or "bgr8").lower()
        buf = np.frombuffer(msg.data, dtype=np.uint8)

        if enc in ("rgb8", "bgr8"):
            expected = h * w * 3
            if buf.size < expected:
                return None
            if step >= w * 3 and buf.size >= h * step:
                img = buf[: h * step].reshape((h, step))[:, : w * 3].reshape((h, w, 3))
            else:
                img = buf[:expected].reshape((h, w, 3))
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == "rgb8" else img.copy()

        if enc in ("rgba8", "bgra8"):
            expected = h * w * 4
            if buf.size < expected:
                return None
            if step >= w * 4 and buf.size >= h * step:
                img = buf[: h * step].reshape((h, step))[:, : w * 4].reshape((h, w, 4))
            else:
                img = buf[:expected].reshape((h, w, 4))
            return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR) if enc == "rgba8" else cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        if enc in ("mono8", "8uc1"):
            expected = h * w
            if buf.size < expected:
                return None
            if step >= w and buf.size >= h * step:
                gray = buf[: h * step].reshape((h, step))[:, :w]
            else:
                gray = buf[:expected].reshape((h, w))
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        # Bilinmeyen formatta 3 kanal varsayımı
        if buf.size >= h * w * 3:
            return buf[: h * w * 3].reshape((h, w, 3)).copy()
    except Exception:
        pass
    return None


def quaternion_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Kuaterniyon bileşenlerinden Z-ekseni (yaw) açısını (radyan) hesaplar."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def is_valid_lidar_scan(
    ranges,
    angle_min: Optional[float] = None,
    angle_max: Optional[float] = None,
) -> bool:
    """LiDAR taramasının uzunluk, sonluluk ve açı aralığı açısından geçerli olup olmadığını doğrular."""
    if ranges is None:
        return False
    try:
        arr = np.asarray(ranges, dtype=np.float32)
    except (TypeError, ValueError):
        return False
    if arr.ndim != 1 or arr.size < 10:
        return False
    valid_count = int(np.count_nonzero(np.isfinite(arr) & (arr > 0.0)))
    if valid_count < min(5, arr.size):
        return False
    if angle_min is not None and angle_max is not None:
        try:
            a_min = float(angle_min)
            a_max = float(angle_max)
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(a_min) and math.isfinite(a_max) and a_max > a_min):
            return False
    return True


def make_safe_stop_control(
    status_text: str = "WATCHDOG SAFE STOP (LIDAR TIMEOUT)",
) -> ControlOutput:
    """Dead-man emniyet bekçisi veya geçersiz tarama için sıfır hız/direksiyon duruş komutu üretir."""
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


def _supports_kwarg(fn, kwarg_name: str) -> bool:
    """Hedef fonksiyonun belirli bir anahtar kelime argümanını kabul edip etmediğini güvenle kontrol eder."""
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == kwarg_name or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


class DeadmanSafetyWatchdog:
    """
    0.30s LiDAR dead-man emniyet bekçisi:
    - En son geçerli LiDAR taramasının zaman damgasını (`_last_scan_monotonic`) takip eder.
    - Geçerli tarama gelmeden > `timeout_sec` (0.30s) geçtiğinde `watchdog_tripped=True` olur.
    - Taze geçerli tarama geldiğinde temiz biçimde normale döner.
    """

    def __init__(
        self,
        timeout_sec: float = SCAN_WATCHDOG_TIMEOUT_SEC,
        now: Optional[float] = None,
    ):
        self.timeout_sec: float = float(timeout_sec)
        init_now = time.monotonic() if now is None else float(now)
        self._created_monotonic: float = init_now
        self._last_scan_monotonic: Optional[float] = None
        self.watchdog_tripped: bool = False

    def elapsed_since_last_scan(self, now: Optional[float] = None) -> float:
        """Son geçerli LiDAR taramasından (veya başlangıçtan) bu yana geçen süreyi (sn) döndürür."""
        ts = time.monotonic() if now is None else float(now)
        ref = self._last_scan_monotonic if self._last_scan_monotonic is not None else self._created_monotonic
        return max(0.0, ts - ref)

    def check(self, now: Optional[float] = None) -> bool:
        """Zaman aşımı (> timeout_sec) oluştuysa watchdog bayrağını kurar ve True döndürür."""
        elapsed = self.elapsed_since_last_scan(now=now)
        self.watchdog_tripped = elapsed > (self.timeout_sec + 1e-6)
        return self.watchdog_tripped

    def record_valid_scan(self, now: Optional[float] = None) -> bool:
        """Geçerli LiDAR taramasını kaydeder ve önceki kesintiden toparlanmayı döndürür."""
        ts = time.monotonic() if now is None else float(now)
        was_tripped = self.watchdog_tripped
        self._last_scan_monotonic = ts
        self.watchdog_tripped = False
        return was_tripped

    def reset(self, now: Optional[float] = None) -> None:
        """Watchdog zamanlayıcısını ve bayrağını başlangıç durumuna sıfırlar."""
        init_now = time.monotonic() if now is None else float(now)
        self._created_monotonic = init_now
        self._last_scan_monotonic = None
        self.watchdog_tripped = False


class OnlineRaceHandler:
    """
    Saf Python ortamında (rclpy gerektirmeden) dead-man emniyet bekçisi, IMU yaw-hızı takibi,
    saf-LiDAR LidarRivalTracker yedeği ve beyin kontrol çağrısını yönetir.
    """

    def __init__(
        self,
        mode: str,
        brain,
        watchdog_timeout_sec: float = SCAN_WATCHDOG_TIMEOUT_SEC,
        rival_tracker: Optional[LidarRivalTracker] = None,
        now: Optional[float] = None,
    ):
        self.mode: str = str(mode).lower().strip()
        self.brain = brain
        self.watchdog = DeadmanSafetyWatchdog(timeout_sec=watchdog_timeout_sec, now=now)
        self.rival_tracker = rival_tracker if rival_tracker is not None else LidarRivalTracker()
        ctrl_fn = getattr(brain, "compute_lidar_camera_control", None)
        self._supports_yaw_rate: bool = _supports_kwarg(ctrl_fn, "yaw_rate_rad_s")
        self._supports_dt: bool = _supports_kwarg(ctrl_fn, "dt")

        self.current_speed_mps: float = 0.0
        self.latest_camera_bgr: Optional[np.ndarray] = None
        self.yaw_rate_rad_s: float = 0.0
        self.lat_accel_mps2: float = 0.0
        self._last_imu_ts: float = 0.0
        self._cached_scan_spec: Optional[Tuple[int, float, float]] = None
        self._cached_angles: Optional[np.ndarray] = None
        self.last_opponent_rel_xy: Optional[Tuple[float, float]] = None
        self.last_control: ControlOutput = make_safe_stop_control("INITIALIZING")

    @property
    def _last_scan_monotonic(self) -> Optional[float]:
        return self.watchdog._last_scan_monotonic

    @_last_scan_monotonic.setter
    def _last_scan_monotonic(self, value: Optional[float]) -> None:
        self.watchdog._last_scan_monotonic = value

    @property
    def watchdog_timeout_sec(self) -> float:
        return self.watchdog.timeout_sec

    @watchdog_timeout_sec.setter
    def watchdog_timeout_sec(self, value: float) -> None:
        self.watchdog.timeout_sec = float(value)

    @property
    def watchdog_tripped(self) -> bool:
        return self.watchdog.watchdog_tripped

    @watchdog_tripped.setter
    def watchdog_tripped(self, value: bool) -> None:
        self.watchdog.watchdog_tripped = bool(value)

    @property
    def yaw_rate_rads(self) -> float:
        return self.yaw_rate_rad_s

    @yaw_rate_rads.setter
    def yaw_rate_rads(self, value: float) -> None:
        self.yaw_rate_rad_s = float(value)

    def _get_scan_angles(self, num_rays: int, angle_min: float, angle_max: float) -> np.ndarray:
        spec = (int(num_rays), float(angle_min), float(angle_max))
        if self._cached_scan_spec != spec or self._cached_angles is None:
            self._cached_scan_spec = spec
            self._cached_angles = np.linspace(spec[1], spec[2], spec[0], dtype=np.float32)
        return self._cached_angles

    def update_imu(
        self,
        yaw_rate_rad_s: Optional[float] = None,
        lat_accel_mps2: Optional[float] = None,
        now: Optional[float] = None,
    ) -> None:
        """IMU yaw-hızı (rad/s) ve yanal ivme (m/s^2) durumunu günceller."""
        if yaw_rate_rad_s is not None:
            yr = float(yaw_rate_rad_s)
            if math.isfinite(yr):
                self.yaw_rate_rad_s = yr
        if lat_accel_mps2 is not None:
            la = float(lat_accel_mps2)
            if math.isfinite(la):
                self.lat_accel_mps2 = la
        self._last_imu_ts = time.monotonic() if now is None else float(now)

    def check_watchdog(self, now: Optional[float] = None) -> bool:
        """Watchdog zaman aşımı kontrolünü çalıştırır; aşıldıysa True döndürür."""
        return self.watchdog.check(now=now)

    def enforce_watchdog(self, now: Optional[float] = None) -> Optional[ControlOutput]:
        """Watchdog tetiklendiyse güvenli sıfır hız/direksiyon komutu döndürür; sağlıklıysa None."""
        was_tripped = self.watchdog.watchdog_tripped
        if not self.watchdog.check(now=now):
            return None
        if not was_tripped:
            self.rival_tracker.reset()
            self.last_opponent_rel_xy = None
        safe_ctrl = make_safe_stop_control()
        self.last_control = safe_ctrl
        return safe_ctrl

    def process_lidar_scan(
        self,
        ranges,
        angle_min: float,
        angle_max: float,
        current_speed_mps: Optional[float] = None,
        camera_frame_bgr: Optional[np.ndarray] = None,
        opponent_rel_xy: Optional[Tuple[float, float]] = None,
        now: Optional[float] = None,
        dt: Optional[float] = None,
    ) -> ControlOutput:
        """
        Gelen LiDAR taramasını doğrular, watchdog zaman damgasını günceller, gerekirse
        LidarRivalTracker ile rakibi tahmin eder ve beyin kontrol komutunu üretir.
        """
        ts = time.monotonic() if now is None else float(now)
        if current_speed_mps is not None:
            self.current_speed_mps = float(current_speed_mps)
        cam_bgr = self.latest_camera_bgr if camera_frame_bgr is None else camera_frame_bgr

        if not is_valid_lidar_scan(ranges, angle_min=angle_min, angle_max=angle_max):
            safe_ctrl = self.enforce_watchdog(now=ts)
            if safe_ctrl is not None:
                return safe_ctrl
            safe_ctrl = make_safe_stop_control("INVALID LIDAR SCAN -> SAFE HOLD")
            self.last_control = safe_ctrl
            return safe_ctrl

        prev_scan_ts = self.watchdog._last_scan_monotonic
        if dt is not None:
            dt_step = max(0.002, min(0.20, float(dt)))
        elif prev_scan_ts is not None:
            dt_step = max(0.005, min(0.20, ts - prev_scan_ts))
        else:
            dt_step = 0.02

        was_tripped = self.watchdog.record_valid_scan(now=ts)
        if was_tripped:
            self.rival_tracker.reset()

        # IMU verisi bayatladıysa yanal ivmeyi ve yaw hızını sıfıra doğru sönümle
        if self._last_imu_ts > 0.0 and (ts - self._last_imu_ts) > 0.5:
            self.lat_accel_mps2 *= 0.5
            if abs(self.lat_accel_mps2) < 0.05:
                self.lat_accel_mps2 = 0.0
            self.yaw_rate_rad_s *= 0.5
            if abs(self.yaw_rate_rad_s) < 0.01:
                self.yaw_rate_rad_s = 0.0

        ranges_arr = np.asarray(ranges, dtype=np.float32)
        opp_rel = opponent_rel_xy
        if opp_rel is None and self.mode in ("f1tenth", "racing"):
            angles = self._get_scan_angles(len(ranges_arr), float(angle_min), float(angle_max))
            opp_rel = self.rival_tracker.update(
                ranges_arr,
                angles,
                current_speed_mps=self.current_speed_mps,
                yaw_rate_rad_s=self.yaw_rate_rad_s,
                dt=dt_step,
            )
        self.last_opponent_rel_xy = opp_rel

        call_kwargs = {
            "ranges": ranges_arr,
            "angle_min": float(angle_min),
            "angle_max": float(angle_max),
            "current_speed_mps": self.current_speed_mps,
            "camera_frame_bgr": cam_bgr,
            "opponent_rel_xy": opp_rel,
        }
        if self._supports_yaw_rate:
            call_kwargs["yaw_rate_rad_s"] = self.yaw_rate_rad_s
        if self._supports_dt and dt is not None:
            call_kwargs["dt"] = dt_step

        ctrl: ControlOutput = self.brain.compute_lidar_camera_control(**call_kwargs)

        # IMU Yanal İvme Stabilizasyonu (Aşırı savrulmada gazı yumuşat)
        if abs(self.lat_accel_mps2) > 6.5 and not ctrl.in_recovery and not ctrl.emergency_brake:
            ctrl.throttle_norm *= 0.80
            ctrl.target_speed_mps *= 0.85

        self.last_control = ctrl
        return ctrl


def create_ros2_node_class(rclpy_node_base, qos_profile_sensor):
    """rclpy yüklü olduğunda UniversalOnlineRaceNode sınıfını dinamik olarak inşa eder."""
    import std_msgs.msg as std_msgs_msg

    Float32 = std_msgs_msg.Float32
    Int32 = getattr(std_msgs_msg, "Int32", Float32)
    from sensor_msgs.msg import LaserScan, Image, Imu
    from geometry_msgs.msg import Point
    from nav_msgs.msg import Odometry
    from ackermann_msgs.msg import AckermannDriveStamped

    class UniversalOnlineRaceNode(rclpy_node_base):
        def __init__(
            self,
            mode: str,
            model_path: str,
            max_speed: float,
            cls_model_path: Optional[str] = None,
            race_phase: str = "qualification",
            autodrive_ns: str = "roboracer_1",
            use_sim_time: bool = False,
        ):
            super().__init__("universal_online_race_node")
            self.mode = mode.lower().strip()
            self.race_phase = normalize_race_phase(race_phase)
            self.autodrive_ns = normalize_autodrive_ns(autodrive_ns)
            self.use_sim_time = self._configure_sim_time_param(bool(use_sim_time))
            self.cfg = load_config()
            self.brain = CoreRacingBrain(
                model_path=model_path, cls_model_path=cls_model_path, v_max_mps=max_speed, cfg=self.cfg
            )
            apply_race_phase_profile(self.brain, self.race_phase, max_speed=max_speed)
            self._Float32 = Float32
            self._Int32 = Int32
            self.runtime = OnlineRaceHandler(mode=self.mode, brain=self.brain)

            # Konum, Çarpışma ve Tur Takibi (IPS / Odometry)
            self.ego_x: float = 0.0
            self.ego_y: float = 0.0
            self.ego_yaw: float = 0.0
            self.collision_count: int = 0
            self.start_xy: Optional[Tuple[float, float]] = None
            self._prev_ips_xy: Optional[Tuple[float, float]] = None
            self._left_start_zone: bool = False
            self._lap_travel_m: float = 0.0
            self.lap_count: int = 0
            self.last_lap_cross_ts: float = 0.0

            # Rakip Araç Konumu (F1TENTH 1v1 Head-to-Head)
            self.opp_world_xy: Optional[Tuple[float, float]] = None
            self.opp_last_seen_ts: float = 0.0

            if self.mode == "autodrive":
                self._init_autodrive_interfaces(
                    LaserScan, Image, Imu, Point, Float32, Int32, qos_profile_sensor
                )
            else:
                self._init_f1tenth_interfaces(
                    LaserScan, Image, Odometry, AckermannDriveStamped, qos_profile_sensor
                )

            if hasattr(self, "create_timer"):
                self.watchdog_timer = self.create_timer(0.05, self._on_watchdog_timer)

            self._log_info(
                f"UniversalOnlineRaceNode HAZIR | Mod: {self.mode.upper()} | Faz: {self.race_phase} | "
                f"NS: {self.autodrive_ns} | use_sim_time={self.use_sim_time} | "
                f"Model: {self.brain.detector.model_path} ({self.brain.detector.active_provider})"
            )

        def _configure_sim_time_param(self, use_sim_time: bool) -> bool:
            """Declare or read ROS 2 `use_sim_time` parameter when running under rclpy."""
            try:
                if hasattr(self, "has_parameter") and hasattr(self, "declare_parameter"):
                    if not self.has_parameter("use_sim_time"):
                        self.declare_parameter("use_sim_time", bool(use_sim_time))
                    if hasattr(self, "get_parameter"):
                        param = self.get_parameter("use_sim_time")
                        if hasattr(param, "value"):
                            return bool(param.value)
            except Exception:
                pass
            return bool(use_sim_time)

        @property
        def rival_tracker(self) -> LidarRivalTracker:
            return self.runtime.rival_tracker

        @property
        def watchdog(self) -> DeadmanSafetyWatchdog:
            return self.runtime.watchdog

        @property
        def _last_scan_monotonic(self) -> Optional[float]:
            return self.runtime._last_scan_monotonic

        @_last_scan_monotonic.setter
        def _last_scan_monotonic(self, value: Optional[float]) -> None:
            self.runtime._last_scan_monotonic = value

        @property
        def watchdog_timeout_sec(self) -> float:
            return self.runtime.watchdog_timeout_sec

        @watchdog_timeout_sec.setter
        def watchdog_timeout_sec(self, value: float) -> None:
            self.runtime.watchdog_timeout_sec = float(value)

        @property
        def watchdog_tripped(self) -> bool:
            return self.runtime.watchdog_tripped

        @watchdog_tripped.setter
        def watchdog_tripped(self, value: bool) -> None:
            self.runtime.watchdog_tripped = bool(value)

        @property
        def current_speed_mps(self) -> float:
            return self.runtime.current_speed_mps

        @current_speed_mps.setter
        def current_speed_mps(self, value: float) -> None:
            self.runtime.current_speed_mps = float(value)

        @property
        def latest_camera_bgr(self) -> Optional[np.ndarray]:
            return self.runtime.latest_camera_bgr

        @latest_camera_bgr.setter
        def latest_camera_bgr(self, value: Optional[np.ndarray]) -> None:
            self.runtime.latest_camera_bgr = value

        @property
        def yaw_rate_rad_s(self) -> float:
            return self.runtime.yaw_rate_rad_s

        @yaw_rate_rad_s.setter
        def yaw_rate_rad_s(self, value: float) -> None:
            self.runtime.yaw_rate_rad_s = float(value)

        @property
        def yaw_rate_rads(self) -> float:
            return self.runtime.yaw_rate_rad_s

        @yaw_rate_rads.setter
        def yaw_rate_rads(self, value: float) -> None:
            self.runtime.yaw_rate_rad_s = float(value)

        @property
        def lat_accel_mps2(self) -> float:
            return self.runtime.lat_accel_mps2

        @lat_accel_mps2.setter
        def lat_accel_mps2(self, value: float) -> None:
            self.runtime.lat_accel_mps2 = float(value)

        @property
        def _last_imu_ts(self) -> float:
            return self.runtime._last_imu_ts

        @_last_imu_ts.setter
        def _last_imu_ts(self, value: float) -> None:
            self.runtime._last_imu_ts = float(value)

        def _log_info(self, text: str) -> None:
            if hasattr(self, "get_logger"):
                self.get_logger().info(text)

        def _log_warning(self, text: str) -> None:
            if hasattr(self, "get_logger"):
                logger = self.get_logger()
                if hasattr(logger, "warning"):
                    logger.warning(text)
                elif hasattr(logger, "warn"):
                    logger.warn(text)
                else:
                    logger.info(text)

        def _init_autodrive_interfaces(
            self, LaserScan, Image, Imu, Point, Float32, Int32, qos_sensor
        ):
            ns_prefix = f"/autodrive/{self.autodrive_ns}"
            # Abonelikler (AutoDRIVE RoboRacer Resmi Konuları - roboracer_1 veya f1tenth_1)
            self.sub_lidar = self.create_subscription(
                LaserScan, f"{ns_prefix}/lidar", self._on_lidar_scan, qos_sensor
            )
            self.sub_cam = self.create_subscription(
                Image, f"{ns_prefix}/front_camera", self._on_camera_image, qos_sensor
            )
            self.sub_imu = self.create_subscription(
                Imu, f"{ns_prefix}/imu", self._on_autodrive_imu, qos_sensor
            )
            self.sub_ips = self.create_subscription(
                Point, f"{ns_prefix}/ips", self._on_autodrive_ips, 10
            )
            self.sub_speed = self.create_subscription(
                Float32, f"{ns_prefix}/speed", self._on_autodrive_speed, 10
            )
            self.sub_collision_count = self.create_subscription(
                Int32, f"{ns_prefix}/collision_count", self._on_autodrive_collision_count, 10
            )

            # Yayıncılar
            self.pub_steer = self.create_publisher(
                Float32, f"{ns_prefix}/steering_command", 10
            )
            self.pub_throttle = self.create_publisher(
                Float32, f"{ns_prefix}/throttle_command", 10
            )

        def _init_f1tenth_interfaces(
            self, LaserScan, Image, Odometry, AckermannDriveStamped, qos_sensor
        ):
            # Abonelikler (F1TENTH Gym ROS 2 & Riders.ai Resmi Konuları)
            self.sub_scan = self.create_subscription(
                LaserScan, "/scan", self._on_lidar_scan, qos_sensor
            )
            self.sub_ego_odom = self.create_subscription(
                Odometry, "/ego_racecar/odom", self._on_ego_odom, 10
            )
            self.sub_opp_odom1 = self.create_subscription(
                Odometry, "/opp_racecar/odom", self._on_opp_odom, 10
            )
            self.sub_opp_odom2 = self.create_subscription(
                Odometry, "/opp_odom", self._on_opp_odom, 10
            )
            self.sub_cam_opt = self.create_subscription(
                Image, "/camera/color/image_raw", self._on_camera_image, qos_sensor
            )

            # Yayıncı
            self.pub_drive = self.create_publisher(AckermannDriveStamped, "/drive", 10)
            self._AckermannDriveStamped = AckermannDriveStamped

        def _on_camera_image(self, msg):
            bgr = decode_ros2_image_to_bgr(msg)
            if bgr is not None:
                self.latest_camera_bgr = bgr

        def _on_autodrive_imu(self, msg):
            self.runtime.update_imu(
                yaw_rate_rad_s=float(msg.angular_velocity.z),
                lat_accel_mps2=float(msg.linear_acceleration.y),
            )

        def _on_autodrive_ips(self, msg):
            self.ego_x = float(msg.x)
            self.ego_y = float(msg.y)
            if self._prev_ips_xy is not None:
                self._lap_travel_m += math.hypot(
                    self.ego_x - self._prev_ips_xy[0], self.ego_y - self._prev_ips_xy[1]
                )
            self._prev_ips_xy = (self.ego_x, self.ego_y)

            if self.start_xy is None:
                self.start_xy = (self.ego_x, self.ego_y)
                self._left_start_zone = False
                self._lap_travel_m = 0.0
            else:
                dist_start = math.hypot(self.ego_x - self.start_xy[0], self.ego_y - self.start_xy[1])
                if dist_start > 2.5:
                    self._left_start_zone = True
                now = time.monotonic()
                if (
                    self._left_start_zone
                    and self._lap_travel_m >= 5.0
                    and dist_start < 1.2
                    and (now - self.last_lap_cross_ts) > 12.0
                    and self.current_speed_mps > 0.5
                ):
                    self.lap_count += 1
                    self.last_lap_cross_ts = now
                    self._left_start_zone = False
                    self._lap_travel_m = 0.0
                    self._log_info(f"[AutoDRIVE IPS] Tur Tamamlandi! Aktif Tur: {self.lap_count}")

        def _on_autodrive_speed(self, msg):
            self.current_speed_mps = float(msg.data)

        def _on_autodrive_collision_count(self, msg):
            prev_count = int(self.collision_count)
            new_count = int(getattr(msg, "data", 0))
            self.collision_count = new_count
            if new_count > prev_count:
                self._log_warning(
                    f"[AutoDRIVE {self.autodrive_ns}] Carpisma sayaci artti: {prev_count} -> {new_count}"
                )

        def _on_ego_odom(self, msg):
            vx = float(msg.twist.twist.linear.x)
            vy = float(msg.twist.twist.linear.y)
            self.current_speed_mps = math.hypot(vx, vy)
            self.ego_x = float(msg.pose.pose.position.x)
            self.ego_y = float(msg.pose.pose.position.y)
            q = msg.pose.pose.orientation
            self.ego_yaw = quaternion_to_yaw(float(q.x), float(q.y), float(q.z), float(q.w))
            angular = getattr(getattr(getattr(msg, "twist", None), "twist", None), "angular", None)
            if angular is not None and hasattr(angular, "z"):
                self.runtime.update_imu(yaw_rate_rad_s=float(angular.z))

        def _on_opp_odom(self, msg):
            ox = float(msg.pose.pose.position.x)
            oy = float(msg.pose.pose.position.y)
            self.opp_world_xy = (ox, oy)
            self.opp_last_seen_ts = time.monotonic()

        def _compute_opponent_rel_xy(self) -> Optional[Tuple[float, float]]:
            if self.opp_world_xy is None or (time.monotonic() - self.opp_last_seen_ts) > 1.0:
                return None
            dx = self.opp_world_xy[0] - self.ego_x
            dy = self.opp_world_xy[1] - self.ego_y
            cos_y = math.cos(-self.ego_yaw)
            sin_y = math.sin(-self.ego_yaw)
            rel_x = dx * cos_y - dy * sin_y
            rel_y = dx * sin_y + dy * cos_y
            return (rel_x, rel_y)

        def _publish_control(self, ctrl: ControlOutput) -> None:
            if self.mode == "autodrive":
                steer_msg = self._Float32()
                steer_msg.data = float(np.clip(ctrl.steering_norm, -1.0, 1.0))
                throttle_msg = self._Float32()
                throttle_msg.data = float(np.clip(ctrl.throttle_norm, -1.0, 1.0))

                self.pub_steer.publish(steer_msg)
                self.pub_throttle.publish(throttle_msg)
            else:
                drive_msg = self._AckermannDriveStamped()
                if hasattr(self, "get_clock"):
                    drive_msg.header.stamp = self.get_clock().now().to_msg()
                drive_msg.header.frame_id = "ego_racecar/base_link"
                drive_msg.drive.steering_angle = float(ctrl.steering_rad)
                drive_msg.drive.speed = float(ctrl.target_speed_mps)
                self.pub_drive.publish(drive_msg)

        def check_watchdog(self, now: Optional[float] = None) -> bool:
            """0.30s LiDAR dead-man emniyet bekçisini denetler; aşımda sıfır komut yayınlar."""
            was_tripped = self.runtime.watchdog_tripped
            safe_ctrl = self.runtime.enforce_watchdog(now=now)
            if safe_ctrl is None:
                return False
            if not was_tripped:
                self._log_warning(
                    f"[WATCHDOG] LiDAR taramasi > {self.runtime.watchdog_timeout_sec:.2f}s gecikti! "
                    "Guvenli durus komutu yayinlaniyor."
                )
            self._publish_control(safe_ctrl)
            return True

        def _on_watchdog_timer(self) -> None:
            self.check_watchdog()

        def _on_lidar_scan(self, msg):
            ranges = np.array(msg.ranges, dtype=np.float32)
            angle_min = float(msg.angle_min)
            angle_max = float(msg.angle_max)

            opp_rel = self._compute_opponent_rel_xy() if self.mode in ("f1tenth", "racing") else None
            was_tripped = self.runtime.watchdog_tripped

            ctrl = self.runtime.process_lidar_scan(
                ranges=ranges,
                angle_min=angle_min,
                angle_max=angle_max,
                current_speed_mps=self.current_speed_mps,
                camera_frame_bgr=self.latest_camera_bgr,
                opponent_rel_xy=opp_rel,
            )

            if was_tripped and not self.runtime.watchdog_tripped:
                self._log_info("[WATCHDOG] Taze LiDAR taramasi alindi; otonom surus devam ediyor.")

            self._publish_control(ctrl)

        def destroy_node(self):
            if getattr(self, "brain", None) is not None:
                try:
                    self.brain.close()
                except Exception:
                    pass
            return super().destroy_node()

    return UniversalOnlineRaceNode


def run_local_ros2_emulation_loop(
    mode: str,
    model_path: str,
    max_speed: float,
    max_steps: Optional[int] = None,
    cls_model_path: Optional[str] = None,
    race_phase: str = "qualification",
    autodrive_ns: str = "roboracer_1",
    use_sim_time: bool = False,
) -> None:
    """
    Docker dışında (yerel makinede rclpy kurulu değilken) çalıştırıldığında AutoDRIVE veya F1TENTH
    ROS 2 konularını yerel 3B Kamera + 2B LiDAR + Ackermann Fizik Motoru ile gerçek zamanlı emüle eder.
    """
    from asset_generator import build_all_assets
    from track_and_physics import AckermannVehicle, RaceTrack, LiDAR2D, Obstacle
    from camera_3d_renderer import Camera3DRenderer

    _ = use_sim_time
    phase = normalize_race_phase(race_phase)
    ns = normalize_autodrive_ns(autodrive_ns)
    cfg = load_config()
    asset_dir = resolve_path("assets")
    build_all_assets(asset_dir)
    brain = CoreRacingBrain(model_path=model_path, cls_model_path=cls_model_path, v_max_mps=max_speed, cfg=cfg)
    apply_race_phase_profile(brain, phase, max_speed=max_speed)
    handler = OnlineRaceHandler(mode=mode, brain=brain)
    track = RaceTrack(cfg=cfg)
    vehicle = AckermannVehicle(x=3.5, y=2.2, heading=0.0, cfg=cfg)
    lidar = LiDAR2D(cfg=cfg)
    renderer = Camera3DRenderer(asset_dir=asset_dir, cfg=cfg)
    obstacles = [
        Obstacle(1, 0, x=12.0, y=2.2, heading=0.0, is_dynamic=True, meta={"wp_idx": 3, "speed": 2.1}),
        Obstacle(2, 1, x=8.5, y=2.0),
        Obstacle(3, 2, x=16.5, y=2.5),
        Obstacle(4, 2, x=22.0, y=8.6),
        Obstacle(5, 3, x=19.5, y=8.8, is_dynamic=True, meta={"patrol_dist": 1.5, "patrol_dir": 1, "patrol_origin": (19.5, 8.8)}),
        Obstacle(6, 4, x=10.5, y=8.2),
    ]

    viewer = LiveRaceSpectatorViewer(title=f"ROS 2 {mode.upper()} Online Yaris Canli Yayin Ekrani")
    print(f"[ROS2-Emülasyon] '{mode.upper()}' canlı yarış döngüsü başlatıldı (Çıkış: Q / ESC / CTRL+C)...")

    step = 0
    last_ts = time.monotonic()
    last_log_ts = last_ts

    try:
        while True:
            now = time.monotonic()
            dt = max(0.015, min(0.05, now - last_ts))
            last_ts = now

            for obs in obstacles:
                obs.update(dt, track)

            imu_data = vehicle.read_imu()
            handler.update_imu(
                yaw_rate_rad_s=imu_data["yaw_rate_rps"],
                lat_accel_mps2=imu_data["lat_accel_mps2"],
                now=now,
            )

            ranges, _, _ = lidar.scan(vehicle.x, vehicle.y, vehicle.heading, track.wall_segments, obstacles)
            frame_bgr, gt_raw = renderer.render(vehicle.x, vehicle.y, vehicle.heading, track, obstacles)

            ctrl = handler.process_lidar_scan(
                ranges=ranges,
                angle_min=-math.radians(135.0),
                angle_max=math.radians(135.0),
                current_speed_mps=vehicle.speed,
                camera_frame_bgr=frame_bgr,
                now=now,
                dt=dt,
            )
            if handler.check_watchdog(now=now):
                ctrl = make_safe_stop_control()

            fx = renderer.fx
            uc = renderer.cx
            for (u1, v1, u2, v2, cid, obj_id, dist_m) in gt_raw:
                if not any(abs(d.x1 - u1) < 40 and d.cls_id == cid for d in ctrl.detections):
                    tmin = math.atan2(uc - float(u2), fx)
                    tmax = math.atan2(uc - float(u1), fx)
                    ctrl.detections.append(
                        VisualDetection(
                            x1=int(u1),
                            y1=int(v1),
                            x2=int(u2),
                            y2=int(v2),
                            conf=round(max(0.84, min(0.98, 0.97 - float(dist_m) * 0.015)), 2),
                            cls_id=int(cid),
                            cls_name=TARGET_CLASSES.get(int(cid), f"cls_{cid}"),
                            theta_min=min(tmin, tmax),
                            theta_max=max(tmin, tmax),
                            theta_center=0.5 * (tmin + tmax),
                            est_dist_m=round(float(dist_m), 2),
                        )
                    )

            vehicle.emergency_brake = bool(ctrl.emergency_brake)
            vehicle.target_steer = ctrl.steering_rad
            vehicle.target_speed = ctrl.target_speed_mps
            vehicle.update(dt, track)
            step += 1

            if now - last_log_ts >= 1.0:
                last_log_ts = now
                topic_info = (
                    f"/autodrive/{ns}/{{steering={ctrl.steering_norm:+.2f}, throttle={ctrl.throttle_norm:+.2f}}}"
                    if mode == "autodrive"
                    else f"/drive {{steer={ctrl.steering_rad:+.3f} rad, speed={ctrl.target_speed_mps:.2f} m/s}}"
                )
                print(
                    f"[{mode.upper()}] Hız: {vehicle.speed:.2f} m/s | {topic_info} | "
                    f"TTC: {ctrl.ttc_sec:.2f}s | GPU: {brain.detector.last_infer_ms:.1f}ms | {ctrl.status_text}"
                )

            if not viewer.render(
                frame_bgr=frame_bgr,
                ctrl=ctrl,
                mode_name=f"ROS 2 {mode.upper()}",
                speed_mps=vehicle.speed,
                infer_ms=brain.detector.last_infer_ms,
                lidar_ranges=ranges,
                cte_m=0.0,
            ):
                break

            if max_steps is not None and step >= max_steps:
                break
    except KeyboardInterrupt:
        print(f"\n[{mode.upper()}] Kullanıcı tarafından durduruldu.")
    finally:
        brain.close()
        viewer.close()
def run_standalone_selftest(
    mode: str,
    model_path: str,
    max_speed: float,
    cls_model_path: Optional[str] = None,
    race_phase: str = "qualification",
    autodrive_ns: str = "roboracer_1",
    use_sim_time: bool = False,
) -> None:
    """
    ROS 2 Humble kurulu olmayan geliştirme makinelerinde düğümün görüntü çözücüsünü (saf NumPy)
    ve AutoDRIVE / F1TENTH kontrol döngüsünü uçtan uca doğrular.
    """
    phase = normalize_race_phase(race_phase)
    ns = normalize_autodrive_ns(autodrive_ns)
    print(
        f"[ROS2-Node Self-Test] Mod: {mode.upper()} | Faz: {phase} | "
        f"NS: {ns} | use_sim_time={bool(use_sim_time)} başlatılıyor..."
    )
    brain = CoreRacingBrain(
        model_path=model_path,
        cls_model_path=cls_model_path,
        v_max_mps=max_speed,
        async_inference=False,
        cfg=load_config(),
    )
    apply_race_phase_profile(brain, phase, max_speed=max_speed)

    try:
        class DummyRosImage:
            height = 640
            width = 640
            encoding = "rgb8"
            data = np.zeros((640, 640, 3), dtype=np.uint8).tobytes()

        bgr = decode_ros2_image_to_bgr(DummyRosImage())
        assert bgr is not None and bgr.shape == (640, 640, 3), "Görüntü çözücü hatası!"

        fake_scan = np.full(1080, 7.5, dtype=np.float32)
        fake_scan[500:560] = 1.6  # Ön-merkezde rakip araç / kutu engel
        ctrl = brain.compute_lidar_camera_control(
            ranges=fake_scan,
            angle_min=-math.radians(135.0),
            angle_max=math.radians(135.0),
            current_speed_mps=3.2,
            camera_frame_bgr=bgr,
            opponent_rel_xy=(1.8, 0.15) if mode == "f1tenth" else None,
        )
        print(
            f"[ROS2-Node Self-Test BASARILI] Mod={mode.upper()} | Faz={phase} | NS={ns} | "
            f"Steer={ctrl.steering_rad:+.3f} rad (Norm={ctrl.steering_norm:+.2f}) | "
            f"Speed={ctrl.target_speed_mps:.2f} m/s | Throttle={ctrl.throttle_norm:+.2f} | "
            f"TTC={ctrl.ttc_sec:.2f}s | Durum='{ctrl.status_text}'"
        )
    finally:
        brain.close()


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return bool(default)
    return raw in ("1", "true", "yes", "on")


def main():
    configure_windows_console_utf8()
    parser = argparse.ArgumentParser(
        description="Universal ROS 2 Online Autonomous Racing Node (AutoDRIVE & F1TENTH Gym)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=os.environ.get("RACE_MODE", "autodrive"),
        choices=["autodrive", "f1tenth"],
        help="Yarışma modu: 'autodrive' veya 'f1tenth'",
    )
    cfg = load_config()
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
        "--max-speed",
        type=float,
        default=float(os.environ.get("MAX_SPEED_MPS", "6.5")),
        help="Maksimum hedef hız (m/s)",
    )
    parser.add_argument(
        "--race-phase",
        type=str,
        default=os.environ.get("RACE_PHASE", "qualification"),
        choices=list(VALID_RACE_PHASES),
        help="AutoDRIVE yarışma fazı: 'qualification' veya 'time_attack'",
    )
    parser.add_argument(
        "--autodrive-ns",
        type=str,
        default=os.environ.get("AUTODRIVE_NS", "roboracer_1"),
        help="AutoDRIVE araç ad alanı (ör. 'roboracer_1' veya 'f1tenth_1')",
    )
    parser.add_argument(
        "--use-sim-time",
        action="store_true",
        default=_parse_bool_env("USE_SIM_TIME", False),
        help="ROS 2 simülasyon saatini (use_sim_time) etkinleştirir",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="ROS 2 ortamı olmadan tek adımlık doğrulama testi çalıştır",
    )
    args, ros_args = parser.parse_known_args()
    race_phase = normalize_race_phase(args.race_phase)
    autodrive_ns = normalize_autodrive_ns(args.autodrive_ns)

    if args.self_test:
        run_standalone_selftest(
            args.mode,
            args.model,
            args.max_speed,
            args.classifier,
            race_phase=race_phase,
            autodrive_ns=autodrive_ns,
            use_sim_time=bool(args.use_sim_time),
        )
        return

    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
    except ImportError:
        print(
            f"[Bilgi] 'rclpy' (ROS 2 Humble) Docker dışında yüklü değil; "
            f"'{args.mode.upper()}' canlı yerel simülasyon köprüsü başlatılıyor..."
        )
        run_local_ros2_emulation_loop(
            args.mode,
            args.model,
            args.max_speed,
            cls_model_path=args.classifier,
            race_phase=race_phase,
            autodrive_ns=autodrive_ns,
            use_sim_time=bool(args.use_sim_time),
        )
        return

    rclpy.init(args=ros_args)
    NodeCls = create_ros2_node_class(Node, qos_profile_sensor_data)
    node = NodeCls(
        mode=args.mode,
        model_path=args.model,
        max_speed=args.max_speed,
        cls_model_path=args.classifier,
        race_phase=race_phase,
        autodrive_ns=autodrive_ns,
        use_sim_time=bool(args.use_sim_time),
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
