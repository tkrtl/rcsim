#!/usr/bin/env python3
"""
1:10 Otonom RC Araç Three.js 3B Test Ortamı + NVIDIA CUDA GPU YOLO11n Sunucusu
Tarayıcınızda (Chrome / Edge / Firefox) 3B WebGL simülatörünü başlatır ve
640x640 kamera karelerini NVIDIA CUDA GPU (CUDAExecutionProvider / CPU fallback) üzerinde koşturur.
"""

import os
import sys

import argparse
import base64
import binascii
import http.server
import json
import logging
import math
import posixpath
import signal
import socketserver
import tempfile
import threading
import time
import urllib.parse
from typing import Any
import webbrowser
import zipfile

import cv2
import numpy as np

from config import configure_windows_console_utf8, load_config
from fusion_and_controller import YOLOInferenceEngine, get_gpu_telemetry

LOGGER = logging.getLogger(__name__)
CFG = load_config()
PORT = int(CFG.get("server", {}).get("web_port", 8080))
DIRECTORY = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(DIRECTORY, "dataset")
MAX_BODY_BYTES = 4 * 1024 * 1024
LOCAL_CSRF_HOSTS = {"127.0.0.1", "localhost", "::1"}

# Global GPU YOLO11n Motoru (Başlangıçta RTX 4060 CUDA üzerine yüklenir)
YOLO_ENGINE = None
YOLO_LOCK = threading.Lock()
GPU_CACHE_LOCK = threading.Lock()
GPU_CACHE = {"ts": 0.0, "data": None}
FRAME_COUNTER_LOCK = threading.Lock()
FRAME_COUNTER = 0
DATASET_COUNT_LOCK = threading.Lock()
DATASET_COUNT = None
DATASET_COUNT_DIR = None
F1TENTH_BRIDGE_LOCK = threading.Lock()
F1TENTH_BRIDGE = None


class WebF1TenthBridge:
    """Thread-safe bridge connecting Three.js Web 3D to the real C++17 F1TenthBrain stack."""

    def __init__(self) -> None:
        from arenas.f1tenth.f1tenth_brain import F1TenthBrain
        from control_modules.h2h_game_planner import GameTheoreticH2HPlanner
        from core.cpp_bridge import is_cpp_core_available
        from perception_tracker import LidarRivalTracker

        self._lock = threading.Lock()
        self._cpp_available = is_cpp_core_available()
        self.brain = F1TenthBrain(
            v_max_mps=8.0,
            max_steer_rad=math.radians(32.0),
            max_lidar_range_m=12.0,
            wheelbase_m=0.32,
            use_cpp="auto",
            use_cbf=True,
        )
        web_steer_rate = math.radians(240.0)
        self.brain.params.max_steer_rate_rad_s = web_steer_rate
        self.brain.params.v_max_mps = 8.0
        self.brain.params.max_steer_rad = math.radians(32.0)
        self.brain.params.car_width_m = 0.28
        self.brain.params.car_length_m = 0.46
        from core.safety_shield import LidarSafetyShield
        shield_kw = {
            "params": self.brain.params,
            "v_min_mps": 1.2,
            "v_max_mps": 8.0,
            "max_steer_rad": math.radians(32.0),
            "max_lidar_range_m": 12.0,
            "safety_margin_m": 0.12,
            "disparity_thresh_m": 0.30,
            "ttc_brake_sec": 0.30,
            "max_steer_rate_rad_s": web_steer_rate,
            "car_width_m": 0.28,
            "car_length_m": 0.46,
        }
        self._web_shield_base_kw = dict(shield_kw)
        self.brain.safety_shield = LidarSafetyShield(**shield_kw)
        if self.brain.cpp_backend_active:
            from core.cpp_bridge import CppLidarSafetyShield

            self.brain.cpp_shield = CppLidarSafetyShield(**shield_kw)
        self.rival_shields: dict[str, Any] = {}
        self.rival_tracker = LidarRivalTracker(max_fov_deg=135.0, max_range_m=12.0)
        self.h2h_planner = GameTheoreticH2HPlanner()
        self.track_rev: int = -1
        self.raceline_loaded: bool = False
        self.last_h2h_maneuver: str = "HOLD_LINE"
        self._stall_sec: float = 0.0
        self._recovery_hold_sec: float = 0.0

    def _activate_raceline_if_valid(
        self,
        raceline_raw,
        speeds_raw,
        half_width_m: float = 1.25,
        track_rev: int = 0,
        left_half_widths_raw=None,
        right_half_widths_raw=None,
    ) -> bool:
        if not isinstance(raceline_raw, list) or not isinstance(speeds_raw, list):
            return False
        if len(raceline_raw) < 8 or len(speeds_raw) != len(raceline_raw):
            return False
        pts = np.asarray(raceline_raw, dtype=np.float64)
        spds = np.asarray(speeds_raw, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 2:
            return False
        if not (bool(np.all(np.isfinite(pts[:, :2]))) and bool(np.all(np.isfinite(spds)))):
            return False
        lhw = None
        rhw = None
        if (
            isinstance(left_half_widths_raw, list)
            and isinstance(right_half_widths_raw, list)
            and len(left_half_widths_raw) == len(raceline_raw)
            and len(right_half_widths_raw) == len(raceline_raw)
        ):
            lhw_arr = np.asarray(left_half_widths_raw, dtype=np.float64)
            rhw_arr = np.asarray(right_half_widths_raw, dtype=np.float64)
            if bool(np.all(np.isfinite(lhw_arr))) and bool(np.all(np.isfinite(rhw_arr))):
                lhw = np.maximum(0.30, lhw_arr)
                rhw = np.maximum(0.30, rhw_arr)
        ctrl_name = "sqp_mpcc_cpp" if self.brain.cpp_backend_active else "sqp_mpcc"
        ctrl_kwargs = (
            {"horizon": 12, "dt_mpc": 0.05, "margin_m": 0.36}
            if ctrl_name == "sqp_mpcc_cpp"
            else {"horizon": 12, "dt_mpc": 0.05, "car_margin_m": 0.36}
        )
        self.brain.activate_raceline(
            raceline=pts[:, :2],
            speeds=spds,
            controller=ctrl_name,
            half_width_m=max(0.5, float(half_width_m)),
            left_half_widths=lhw,
            right_half_widths=rhw,
            ctrl_kwargs=ctrl_kwargs,
        )
        self.track_rev = int(track_rev)
        self.raceline_loaded = True
        return True

    def reset(self, payload: dict) -> dict:
        with self._lock:
            pose = payload.get("pose")
            if isinstance(pose, list) and len(pose) >= 3:
                self.brain.reset(float(pose[0]), float(pose[1]), float(pose[2]))
            else:
                self.brain.reset()
            self.rival_tracker.reset()
            self.h2h_planner.reset()
            self.rival_shields.clear()
            self.track_rev = -1
            self.raceline_loaded = False
            self.last_h2h_maneuver = "HOLD_LINE"
            self._stall_sec = 0.0
            self._recovery_hold_sec = 0.0
            if "raceline" in payload and "speeds" in payload:
                self._activate_raceline_if_valid(
                    payload.get("raceline"),
                    payload.get("speeds"),
                    half_width_m=float(payload.get("half_width_m", 1.25)),
                    track_rev=int(payload.get("track_rev", 0)),
                    left_half_widths_raw=payload.get("left_half_widths"),
                    right_half_widths_raw=payload.get("right_half_widths"),
                )
            return {
                "ok": True,
                "backend": "C++17" if self.brain.cpp_backend_active else "Python",
                "controller": self.brain.active_controller_name,
                "raceline_loaded": self.raceline_loaded,
                "cpp_core_available": self._cpp_available,
            }

    def step(self, payload: dict) -> dict:
        ranges_raw = payload.get("ranges")
        if not isinstance(ranges_raw, list) or len(ranges_raw) < 16:
            return {"ok": False, "error": "Invalid ranges array"}
        ranges = np.asarray(ranges_raw, dtype=np.float32)
        if not bool(np.any(np.isfinite(ranges))):
            return {"ok": False, "error": "Ranges contain no finite values"}

        angle_min = float(payload.get("angle_min", -2.3561945))
        angle_max = float(payload.get("angle_max", 2.3561945))
        speed = float(payload.get("speed", 0.0))
        yaw_rate = float(payload.get("yaw_rate", 0.0))
        dt = max(0.005, min(0.15, float(payload.get("dt", 0.025))))
        pure_sensor = bool(payload.get("pure_sensor", True))

        if "max_speed" in payload and payload["max_speed"] is not None:
            ms = max(1.5, min(14.0, float(payload["max_speed"])))
            self.brain.v_max_mps = ms
            if self.brain.cpp_shield is not None:
                self.brain.cpp_shield.v_max_mps = ms
            self.brain.safety_shield.v_max_mps = ms

        mu_override = None
        if "tire_grip" in payload and payload["tire_grip"] is not None:
            tg = float(payload["tire_grip"])
            if math.isfinite(tg) and tg < 0.98:
                mu_override = max(0.35, tg * float(self.brain.params.mu_nom))

        with self._lock:
            angles = np.linspace(angle_min, angle_max, len(ranges), dtype=np.float32)
            opp_rel = self.rival_tracker.update(
                ranges,
                angles,
                current_speed_mps=speed,
                yaw_rate_rad_s=yaw_rate,
                dt=dt,
            )
            rivals_rel_state = [
                (float(t.x[0]), float(t.x[1]), float(t.x[2]) - speed, float(t.x[3]))
                for t in getattr(self.rival_tracker, "_tracks", [])
                if t.hits >= self.rival_tracker.min_hits and float(t.x[0]) > -0.25
            ]
            if opp_rel is not None and not rivals_rel_state:
                rivals_rel_state = [(float(opp_rel[0]), float(opp_rel[1]), 0.0, 0.0)]

            if pure_sensor:
                out = self.brain.compute_lidar_camera_control(
                    ranges=ranges,
                    angle_min=angle_min,
                    angle_max=angle_max,
                    current_speed_mps=speed,
                    dt=dt,
                    yaw_rate_rad_s=yaw_rate,
                    opponents_rel_xy=[(r[0], r[1]) for r in rivals_rel_state] if rivals_rel_state else None,
                )
                phase = "PURE_SENSOR_SHIELD"
                controller = "cpp_safety_shield" if self.brain.cpp_backend_active else "safety_shield"
                self.last_h2h_maneuver = "HOLD_LINE"
            else:
                req_rev = int(payload.get("track_rev", 0))
                if (
                    "raceline" in payload
                    and "speeds" in payload
                    and (not self.raceline_loaded or req_rev != self.track_rev)
                ):
                    self._activate_raceline_if_valid(
                        payload.get("raceline"),
                        payload.get("speeds"),
                        half_width_m=float(payload.get("half_width_m", 1.25)),
                        track_rev=req_rev,
                        left_half_widths_raw=payload.get("left_half_widths"),
                        right_half_widths_raw=payload.get("right_half_widths"),
                    )

                if rivals_rel_state:
                    _goff, _gvsc, h2h_man, _gdbg = self.h2h_planner.plan(
                        ego_ey=0.0,
                        ego_speed_mps=speed,
                        rivals_rel=rivals_rel_state,
                        half_width_m=float(self.brain.half_width_m),
                        dt=dt,
                    )
                    self.last_h2h_maneuver = h2h_man
                else:
                    self.last_h2h_maneuver = "HOLD_LINE"

                finite_front = ranges[(np.abs(angles) <= 0.70) & np.isfinite(ranges)]
                raw_front_min = float(np.min(finite_front)) if finite_front.size > 0 else 12.0

                pose = payload.get("pose")
                has_pose = (
                    isinstance(pose, list)
                    and len(pose) >= 3
                    and all(math.isfinite(float(pose[i])) for i in range(3))
                )
                if has_pose and self.brain.raceline is not None and self.brain.speeds is not None:
                    out = self.brain.step_autonomous_race(
                        ranges=ranges,
                        angle_min=angle_min,
                        angle_max=angle_max,
                        current_speed_mps=speed,
                        pose_xytheta=(float(pose[0]), float(pose[1]), float(pose[2])),
                        dt=dt,
                        yaw_rate_rad_s=yaw_rate,
                        rivals_rel_state=rivals_rel_state if rivals_rel_state else None,
                        mu_est=mu_override,
                    )
                    phase = self.brain.race_phase
                    controller = self.brain.active_controller_name
                    if abs(speed) < 0.35 and (raw_front_min < 0.75 or out.min_front_dist_m < 0.75):
                        self._stall_sec += dt
                    else:
                        self._stall_sec = max(0.0, self._stall_sec - 2.0 * dt)
                    if self._stall_sec >= 0.30:
                        self._recovery_hold_sec = 0.75
                        self._stall_sec = 0.0
                    if (
                        out.emergency_brake
                        or (min(out.min_front_dist_m, raw_front_min) < 0.75 and abs(speed) < 0.55)
                        or self._recovery_hold_sec > 0.0
                    ):
                        out = self.brain.compute_lidar_camera_control(
                            ranges=ranges,
                            angle_min=angle_min,
                            angle_max=angle_max,
                            current_speed_mps=speed,
                            dt=dt,
                            yaw_rate_rad_s=yaw_rate,
                            opponents_rel_xy=[(r[0], r[1]) for r in rivals_rel_state] if rivals_rel_state else None,
                        )
                        self._recovery_hold_sec = max(0.0, self._recovery_hold_sec - dt)
                        if (
                            (self._recovery_hold_sec > 0.0 or (raw_front_min < 0.42 and abs(speed) < 0.35))
                            and not out.in_recovery
                            and out.target_speed_mps >= 0.0
                        ):
                            from core.types import ControlOutput

                            left_m = ranges[(angles >= 0.6) & (angles <= 1.8) & np.isfinite(ranges)]
                            right_m = ranges[(angles >= -1.8) & (angles <= -0.6) & np.isfinite(ranges)]
                            d_left = float(np.median(left_m)) if left_m.size > 0 else 1.0
                            d_right = float(np.median(right_m)) if right_m.size > 0 else 1.0
                            rev_steer = -0.36 if d_left >= d_right else 0.36
                            out = ControlOutput(
                                steering_rad=rev_steer,
                                steering_norm=round(rev_steer / max(0.05, float(self.brain.max_steer_rad)), 4),
                                target_speed_mps=-0.85,
                                throttle_norm=0.0,
                                brake_norm=0.0,
                                ttc_sec=round(float(out.ttc_sec), 2),
                                min_front_dist_m=round(float(min(out.min_front_dist_m, raw_front_min)), 2),
                                emergency_brake=False,
                                in_recovery=True,
                                status_text="F1TENTH C++17 RECOVERY (REVERSE)",
                            )
                        phase = "RECOVERY_SHIELD"
                        controller = "cpp_safety_shield" if self.brain.cpp_backend_active else "safety_shield"
                else:
                    out = self.brain.compute_lidar_camera_control(
                        ranges=ranges,
                        angle_min=angle_min,
                        angle_max=angle_max,
                        current_speed_mps=speed,
                        dt=dt,
                        yaw_rate_rad_s=yaw_rate,
                        opponents_rel_xy=[(r[0], r[1]) for r in rivals_rel_state] if rivals_rel_state else None,
                    )
                    phase = "EXPLORATION"
                    controller = "cpp_safety_shield" if self.brain.cpp_backend_active else "safety_shield"

            return {
                "ok": True,
                "steer_rad": float(out.steering_rad),
                "target_speed_mps": float(out.target_speed_mps),
                "throttle_norm": float(out.throttle_norm),
                "brake_norm": float(out.brake_norm),
                "emergency_brake": bool(out.emergency_brake),
                "in_recovery": bool(out.in_recovery),
                "ttc_sec": float(out.ttc_sec),
                "min_front_dist_m": float(out.min_front_dist_m),
                "status_text": str(out.status_text),
                "backend": "C++17" if self.brain.cpp_backend_active else "Python",
                "controller": controller,
                "phase": phase,
                "pure_sensor": pure_sensor,
                "solve_us": round(float(self.brain.last_solve_us), 2),
                "mu_hat": round(float(self.brain.last_mu_hat), 4),
                "cbf_intervened": bool(self.brain.last_cbf_intervened),
                "h2h_maneuver": self.last_h2h_maneuver,
                "rivals_detected": len(rivals_rel_state),
            }

    def _get_or_create_rival_shield(self, rival_id: str, v_max_mps: float):
        v_cap = max(1.5, min(9.5, float(v_max_mps)))
        entry = self.rival_shields.get(rival_id)
        if entry is not None and abs(entry[1] - v_cap) < 0.15:
            return entry[0]
        kw = dict(self._web_shield_base_kw)
        kw["v_max_mps"] = v_cap
        if self.brain.cpp_backend_active:
            from core.cpp_bridge import CppLidarSafetyShield

            shield = CppLidarSafetyShield(**kw)
        else:
            from core.safety_shield import LidarSafetyShield

            shield = LidarSafetyShield(**kw)
        self.rival_shields[rival_id] = (shield, v_cap)
        return shield

    def step_rivals(self, payload: dict) -> dict:
        rivals_raw = payload.get("rivals")
        if not isinstance(rivals_raw, list):
            return {"ok": False, "error": "Invalid rivals list"}
        commands: dict[str, dict[str, Any]] = {}
        t0 = time.perf_counter()
        with self._lock:
            for item in rivals_raw[:8]:
                if not isinstance(item, dict):
                    continue
                rid = str(item.get("id", "")).strip()
                ranges_raw = item.get("ranges")
                if not rid or not isinstance(ranges_raw, list) or len(ranges_raw) < 16:
                    continue
                ranges = np.asarray(ranges_raw, dtype=np.float32)
                if not bool(np.any(np.isfinite(ranges))):
                    continue
                angle_min = float(item.get("angle_min", -2.3561945))
                angle_max = float(item.get("angle_max", 2.3561945))
                speed = float(item.get("speed", 0.0))
                dt = max(0.005, min(0.15, float(item.get("dt", 0.025))))
                v_max = float(item.get("max_speed", 4.0))
                mu_override = None
                if "tire_grip" in item and item["tire_grip"] is not None:
                    tg = float(item["tire_grip"])
                    if math.isfinite(tg) and tg < 0.98:
                        mu_override = max(0.35, tg * float(self.brain.params.mu_nom))
                shield = self._get_or_create_rival_shield(rid, v_max)
                out = shield.compute_reactive_control(
                    ranges=ranges,
                    angle_min=angle_min,
                    angle_max=angle_max,
                    current_speed_mps=speed,
                    dt=dt,
                    mu_override=mu_override,
                )
                commands[rid] = {
                    "steer_rad": float(out.steering_rad),
                    "target_speed_mps": float(out.target_speed_mps),
                    "throttle_norm": float(out.throttle_norm),
                    "brake_norm": float(out.brake_norm),
                    "emergency_brake": bool(out.emergency_brake),
                    "in_recovery": bool(out.in_recovery),
                    "min_front_dist_m": float(out.min_front_dist_m),
                }
        solve_us = (time.perf_counter() - t0) * 1e6
        return {
            "ok": True,
            "backend": "C++17" if self.brain.cpp_backend_active else "Python",
            "count": len(commands),
            "solve_us": round(solve_us, 2),
            "commands": commands,
        }


def get_f1tenth_bridge() -> WebF1TenthBridge:
    global F1TENTH_BRIDGE
    with F1TENTH_BRIDGE_LOCK:
        if F1TENTH_BRIDGE is None:
            F1TENTH_BRIDGE = WebF1TenthBridge()
        return F1TENTH_BRIDGE

CANONICAL_14_CLASSES = (
    "path: ./dataset\n"
    "train: images/train\n"
    "val: images/train\n"
    "names:\n"
    "  0: rc_car\n"
    "  1: box_obstacle\n"
    "  2: traffic_cone\n"
    "  3: pedestrian\n"
    "  4: sign_stop\n"
    "  5: sign_crosswalk\n"
    "  6: sign_parking\n"
    "  7: sign_priority\n"
    "  8: sign_highway_entry\n"
    "  9: sign_highway_exit\n"
    "  10: sign_no_entry\n"
    "  11: traffic_light\n"
    "  12: road_line_marking\n"
    "  13: zebra_crossing\n"
)

FALLBACK_COMPETITION_PROFILES = {
    "bfmc_smart_city": {
        "id": "bfmc_smart_city",
        "name": "BFMC Smart City",
        "region": "Europe (Bosch Future Mobility Challenge)",
        "description": "Urban autonomous driving with stop signs, traffic lights, crosswalks, pedestrians, and parallel parking.",
        "max_speed_mps": 5.5,
        "stop_hold_sec": 3.0,
        "penalties": {
            "stop_violation": 15,
            "red_light_violation": 20,
            "pedestrian_violation": 25,
            "lane_departure": 5,
            "wall_contact": 10,
        },
        "max_flags_dq": 3,
    },
    "roboracer_f1tenth": {
        "id": "roboracer_f1tenth",
        "name": "RoboRacer / F1TENTH",
        "region": "Europe / International",
        "description": "High-speed head-to-head autonomous racing focused on apex optimization, overtaking, and wall-free laps.",
        "max_speed_mps": 9.5,
        "stop_hold_sec": 0.0,
        "penalties": {
            "stop_violation": 5,
            "red_light_violation": 10,
            "pedestrian_violation": 20,
            "lane_departure": 4,
            "wall_contact": 15,
        },
        "max_flags_dq": 3,
    },
    "carolo_cup": {
        "id": "carolo_cup",
        "name": "Carolo-Cup",
        "region": "Germany / Europe (TU Braunschweig)",
        "description": "Precision lane keeping, obstacle evasion, priority/no-entry sign compliance, and tight parallel parking.",
        "max_speed_mps": 6.5,
        "stop_hold_sec": 3.0,
        "penalties": {
            "stop_violation": 15,
            "red_light_violation": 20,
            "pedestrian_violation": 25,
            "lane_departure": 8,
            "wall_contact": 12,
        },
        "max_flags_dq": 3,
    },
}

ALLOWED_STATIC_PREFIXES = ("/web/", "/models/", "/assets/", "/dataset/")
BLOCKED_EXACT_NAMES = {"dockerfile", "config.yaml", ".dockerignore", ".gitignore"}
BLOCKED_EXTENSIONS = (".py", ".pyc", ".pyo", ".sh", ".bat", ".ps1")


def get_competition_profiles_payload():
    """Avrupa yarışma profillerini competition_env modülünden veya yerleşik yedekten döndürür."""
    profiles = dict(FALLBACK_COMPETITION_PROFILES)
    default_profile = str(CFG.get("competition", {}).get("default_profile", "bfmc_smart_city"))
    source = "fallback"

    try:
        import competition_env  # type: ignore

        mod_profiles = None
        if hasattr(competition_env, "get_competition_profiles"):
            mod_profiles = competition_env.get_competition_profiles()
        elif hasattr(competition_env, "COMPETITION_PROFILES"):
            mod_profiles = competition_env.COMPETITION_PROFILES
        elif hasattr(competition_env, "PROFILES"):
            mod_profiles = competition_env.PROFILES

        if isinstance(mod_profiles, dict) and mod_profiles:
            merged = {}
            for key, base_meta in profiles.items():
                val = mod_profiles.get(key)
                if isinstance(val, dict):
                    raw_dict = val
                elif val is not None and hasattr(val, "__dict__"):
                    raw_dict = {k: v for k, v in vars(val).items() if not k.startswith("_")}
                else:
                    raw_dict = {}
                if raw_dict:
                    combined = {**base_meta, **raw_dict, "id": key}
                    combined["name"] = raw_dict.get("display_name") or base_meta["name"]
                    combined["display_name"] = combined["name"]
                    merged[key] = combined
                else:
                    merged[key] = {**base_meta, "display_name": base_meta["name"]}
            profiles = merged
            source = "competition_env"
    except Exception:
        pass

    return {
        "ok": True,
        "default_profile": default_profile if default_profile in profiles else "bfmc_smart_city",
        "source": source,
        "profiles": profiles,
    }


def get_cached_gpu_telemetry():
    now = time.monotonic()
    with GPU_CACHE_LOCK:
        if GPU_CACHE["data"] is not None and (now - GPU_CACHE["ts"]) <= 1.0:
            return dict(GPU_CACHE["data"])
    data = get_gpu_telemetry()
    with GPU_CACHE_LOCK:
        GPU_CACHE["data"] = data
        GPU_CACHE["ts"] = time.monotonic()
        return dict(data)


def _get_dataset_count() -> int:
    global DATASET_COUNT, DATASET_COUNT_DIR
    with DATASET_COUNT_LOCK:
        if DATASET_COUNT is None or DATASET_COUNT_DIR != DATASET_DIR:
            img_dir = os.path.join(DATASET_DIR, "images", "train")
            if os.path.isdir(img_dir):
                DATASET_COUNT = sum(1 for f in os.listdir(img_dir) if f.endswith(".jpg"))
            else:
                DATASET_COUNT = 0
            DATASET_COUNT_DIR = DATASET_DIR
        return DATASET_COUNT


def _increment_dataset_count() -> int:
    global DATASET_COUNT, DATASET_COUNT_DIR
    with DATASET_COUNT_LOCK:
        if DATASET_COUNT is None or DATASET_COUNT_DIR != DATASET_DIR:
            img_dir = os.path.join(DATASET_DIR, "images", "train")
            if os.path.isdir(img_dir):
                DATASET_COUNT = sum(1 for f in os.listdir(img_dir) if f.endswith(".jpg"))
            else:
                DATASET_COUNT = 0
            DATASET_COUNT_DIR = DATASET_DIR
        else:
            DATASET_COUNT += 1
        return DATASET_COUNT


def _reset_dataset_count() -> None:
    global DATASET_COUNT, DATASET_COUNT_DIR
    with DATASET_COUNT_LOCK:
        DATASET_COUNT = 0
        DATASET_COUNT_DIR = DATASET_DIR


def ensure_dataset_structure():
    os.makedirs(os.path.join(DATASET_DIR, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(DATASET_DIR, "labels", "train"), exist_ok=True)
    yaml_path = os.path.join(DATASET_DIR, "data.yaml")
    if not os.path.exists(yaml_path):
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write(CANONICAL_14_CLASSES)


def _is_safe_allowed_static_path(request_path: str) -> bool:
    """Yalnızca /web/*, /models/*, /assets/*, /dataset/* yollarına izin verir; hassas dosyaları engeller."""
    raw_path = urllib.parse.urlsplit(request_path).path
    decoded = urllib.parse.unquote(raw_path)

    if "\\" in raw_path or "\\" in decoded or "\x00" in decoded:
        return False
    if ".." in raw_path.split("/") or ".." in decoded.split("/"):
        return False

    norm_path = posixpath.normpath(decoded)
    if not norm_path.startswith("/"):
        norm_path = "/" + norm_path
    if decoded.endswith("/") and not norm_path.endswith("/"):
        norm_path += "/"

    segments = [seg for seg in norm_path.split("/") if seg]
    if not segments:
        return False

    for seg in segments:
        low = seg.lower()
        if seg.startswith(".") or low in BLOCKED_EXACT_NAMES:
            return False

    last_low = segments[-1].lower()
    if last_low.endswith(BLOCKED_EXTENSIONS):
        return False

    if not (norm_path == "/web" or norm_path.startswith(ALLOWED_STATIC_PREFIXES)):
        return False

    base_real = os.path.realpath(DIRECTORY)
    target_real = os.path.realpath(os.path.join(base_real, *segments))
    allowed_roots = [os.path.realpath(os.path.join(base_real, p.strip("/"))) for p in ALLOWED_STATIC_PREFIXES]
    try:
        if os.path.commonpath([base_real, target_real]) != base_real:
            return False
        if not any(os.path.commonpath([root, target_real]) == root for root in allowed_roots):
            return False
    except ValueError:
        return False
    return True


def _extract_hostname(url_or_host: str, is_host_header: bool = False) -> str:
    val = (url_or_host or "").strip()
    if not val:
        return ""
    try:
        parsed = urllib.parse.urlsplit(f"http://{val}" if is_host_header else val)
        return (parsed.hostname or "").strip().lower()
    except ValueError:
        return ""


def _parse_bool_flag(raw_val, default: bool = True) -> bool:
    if raw_val is None:
        return default
    if isinstance(raw_val, bool):
        return raw_val
    low = str(raw_val).strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return default


class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def setup(self):
        super().setup()
        try:
            self.request.settimeout(30.0)
        except OSError:
            pass

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def finish(self):
        try:
            super().finish()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def list_directory(self, path):
        self.send_error(403, "Directory listing forbidden")
        return None

    def log_message(self, format, *args):
        # Yüksek frekanslı GPU çıkarım isteklerinde terminali kirletmemek için filtrele
        if args and isinstance(args[0], str) and "/api/gpu_yolo_infer" in args[0]:
            return
        super().log_message(format, *args)

    def _is_local_csrf_valid(self) -> bool:
        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch_site == "cross-site":
            return False

        host_hdr = self.headers.get("Host")
        if host_hdr is not None:
            host_name = _extract_hostname(host_hdr, is_host_header=True)
            if host_name not in LOCAL_CSRF_HOSTS:
                return False

        origin_hdr = self.headers.get("Origin")
        if origin_hdr is not None:
            if origin_hdr.strip().lower() == "null":
                return False
            origin_host = _extract_hostname(origin_hdr, is_host_header=False)
            if origin_host not in LOCAL_CSRF_HOSTS:
                return False

        referer_hdr = self.headers.get("Referer")
        if origin_hdr is None and referer_hdr is not None:
            ref_host = _extract_hostname(referer_hdr, is_host_header=False)
            if ref_host not in LOCAL_CSRF_HOSTS:
                return False

        return True

    def _read_request_body(self):
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return b"", None, None
        try:
            length = int(raw_len.strip())
        except (TypeError, ValueError):
            self.close_connection = True
            return None, 400, "Invalid Content-Length"
        if length < 0:
            self.close_connection = True
            return None, 400, "Negative Content-Length"
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            return None, 413, f"Payload too large (max {MAX_BODY_BYTES} bytes)"
        if length == 0:
            return b"", None, None
        chunks = []
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(remaining)
            if not chunk:
                self.close_connection = True
                return None, 400, "Incomplete request body"
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks), None, None

    def do_HEAD(self):
        try:
            req_path = urllib.parse.urlsplit(self.path).path
            if req_path.startswith("/api/"):
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if req_path in ("/", ""):
                self.send_response(302)
                self.send_header("Location", "/web/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if not _is_safe_allowed_static_path(self.path):
                self.send_error(403, "Forbidden")
                return
            super().do_HEAD()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def do_GET(self):
        try:
            req_path = urllib.parse.urlsplit(self.path).path

            if req_path in ("/", ""):
                self.send_response(302)
                self.send_header("Location", "/web/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            if req_path == "/api/gpu_status":
                gpu_info = get_cached_gpu_telemetry()
                self._send_json({
                    "ok": True,
                    "provider": getattr(YOLO_ENGINE, "active_provider", "CPUExecutionProvider"),
                    "device": getattr(YOLO_ENGINE, "device_label", "CPU"),
                    "infer_ms": getattr(YOLO_ENGINE, "last_infer_ms", 0.0),
                    "gpu": gpu_info,
                })
                return

            if req_path == "/api/competition_profiles":
                self._send_json(get_competition_profiles_payload())
                return

            if req_path == "/api/f1tenth_status":
                try:
                    from core.cpp_bridge import is_cpp_core_available

                    cpp_ok = is_cpp_core_available()
                except Exception:
                    cpp_ok = False
                self._send_json({
                    "ok": True,
                    "cpp_core_available": cpp_ok,
                    "backend": "C++17" if cpp_ok else "Python",
                    "version": "8.3.4",
                })
                return

            if req_path == "/api/dataset_stats":
                ensure_dataset_structure()
                count = _get_dataset_count()
                self._send_json({"ok": True, "count": count, "path": "dataset"})
                return

            if req_path == "/api/download_dataset":
                ensure_dataset_structure()
                with tempfile.SpooledTemporaryFile(max_size=16 * 1024 * 1024) as spool:
                    with DATASET_COUNT_LOCK:
                        with zipfile.ZipFile(spool, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                            for root, _, files in os.walk(DATASET_DIR):
                                for file in files:
                                    full_p = os.path.join(root, file)
                                    rel_p = os.path.relpath(full_p, DIRECTORY)
                                    if os.path.isfile(full_p):
                                        zf.write(full_p, rel_p)
                    spool.seek(0, os.SEEK_END)
                    total_size = spool.tell()
                    spool.seek(0)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Disposition", 'attachment; filename="yolo11_rc_dataset.zip"')
                    self.send_header("Content-Length", str(total_size))
                    self.end_headers()
                    while True:
                        chunk = spool.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                return

            if req_path.startswith("/api/"):
                self._send_json({"ok": False, "error": "API endpoint not found"}, status=404)
                return

            if not _is_safe_allowed_static_path(self.path):
                self.send_error(403, "Forbidden")
                return

            super().do_GET()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:
            LOGGER.exception("Unhandled error in GET %s", self.path)
            self._send_json({"ok": False, "error": "Internal server error"}, status=500)

    def do_POST(self):
        try:
            parsed_url = urllib.parse.urlsplit(self.path)
            req_path = parsed_url.path

            if req_path == "/api/gpu_yolo_infer":
                if not self._is_local_csrf_valid():
                    self._send_json({"ok": False, "error": "Forbidden cross-origin request"}, status=403)
                    return
                raw, err_status, err_msg = self._read_request_body()
                if err_status is not None or raw is None:
                    self._send_json(
                        {"ok": False, "error": err_msg or "Invalid request body"},
                        status=err_status or 400,
                    )
                    return

                ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                qs = urllib.parse.parse_qs(parsed_url.query)
                gt_boxes = []

                if ctype == "image/jpeg":
                    np_arr = np.frombuffer(raw, dtype=np.uint8)
                    frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) if np_arr.size > 0 else None
                    if frame_bgr is None:
                        self._send_json({"ok": False, "error": "Invalid JPEG image payload"}, status=400)
                        return
                    x_pure = self.headers.get("X-Pure-Onnx")
                    q_pure = qs.get("pure_onnx", [None])[0]
                    pure_onnx = _parse_bool_flag(x_pure if x_pure is not None else q_pure, default=True)
                    gt_arg = None
                else:
                    try:
                        payload = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        self._send_json({"ok": False, "error": "Invalid JSON payload"}, status=400)
                        return
                    if not isinstance(payload, dict):
                        self._send_json({"ok": False, "error": "JSON payload must be an object"}, status=400)
                        return

                    img_b64 = payload.get("image", "")
                    if not isinstance(img_b64, str) or not img_b64:
                        self._send_json({"ok": False, "error": "Invalid image payload"}, status=400)
                        return
                    if "," in img_b64:
                        img_b64 = img_b64.split(",", 1)[1]
                    try:
                        img_bytes = base64.b64decode(img_b64, validate=True)
                    except (binascii.Error, ValueError):
                        self._send_json({"ok": False, "error": "Invalid base64 image payload"}, status=400)
                        return
                    np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                    frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) if np_arr.size > 0 else None
                    if frame_bgr is None:
                        self._send_json({"ok": False, "error": "Invalid image payload"}, status=400)
                        return

                    gt_raw = payload.get("gt_boxes", [])
                    if not isinstance(gt_raw, list):
                        gt_raw = []
                    for g in gt_raw:
                        if not isinstance(g, dict):
                            continue
                        try:
                            gt_boxes.append((
                                int(round(float(g.get("x1", 0)))),
                                int(round(float(g.get("y1", 0)))),
                                int(round(float(g.get("x2", 0)))),
                                int(round(float(g.get("y2", 0)))),
                                int(g.get("cls", 0)),
                                int(g.get("id", 0)),
                                float(g.get("dist", 5.0)),
                            ))
                        except (TypeError, ValueError):
                            continue

                    pure_onnx_raw = payload.get("pure_onnx", None)
                    pure_onnx = (len(gt_boxes) == 0) if pure_onnx_raw is None else bool(pure_onnx_raw)
                    gt_arg = None if (pure_onnx or not gt_boxes) else gt_boxes

                if not YOLO_LOCK.acquire(blocking=False):
                    self._send_json({
                        "ok": True,
                        "skipped": True,
                        "provider": getattr(YOLO_ENGINE, "active_provider", "CPUExecutionProvider"),
                        "device": getattr(YOLO_ENGINE, "device_label", "CPU"),
                        "infer_ms": getattr(YOLO_ENGINE, "last_infer_ms", 0.0),
                        "pure_onnx": pure_onnx,
                        "detections": [],
                    })
                    return

                try:
                    dets = YOLO_ENGINE.detect(frame_bgr, ground_truth_boxes=gt_arg) if YOLO_ENGINE else []
                finally:
                    YOLO_LOCK.release()

                gpu_info = get_cached_gpu_telemetry()
                self._send_json({
                    "ok": True,
                    "provider": getattr(YOLO_ENGINE, "active_provider", "CPUExecutionProvider"),
                    "device": getattr(YOLO_ENGINE, "device_label", "CPU"),
                    "infer_ms": getattr(YOLO_ENGINE, "last_infer_ms", 0.0),
                    "pure_onnx": pure_onnx,
                    "gpu": gpu_info,
                    "detections": [
                        {
                            "x1": int(d[0]),
                            "y1": int(d[1]),
                            "x2": int(d[2]),
                            "y2": int(d[3]),
                            "conf": float(d[4]),
                            "cls": int(d[5]),
                        }
                        for d in dets
                    ],
                })
                return

            if req_path == "/api/save_yolo_frame":
                if not self._is_local_csrf_valid():
                    self._send_json({"ok": False, "error": "Forbidden cross-origin request"}, status=403)
                    return

                global FRAME_COUNTER
                raw, err_status, err_msg = self._read_request_body()
                if err_status is not None or raw is None:
                    self._send_json(
                        {"ok": False, "error": err_msg or "Invalid request body"},
                        status=err_status or 400,
                    )
                    return

                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json({"ok": False, "error": "Invalid JSON payload"}, status=400)
                    return
                if not isinstance(payload, dict):
                    self._send_json({"ok": False, "error": "JSON payload must be an object"}, status=400)
                    return

                img_b64 = payload.get("image_base64") or payload.get("image") or ""
                if not isinstance(img_b64, str) or not img_b64:
                    self._send_json({"ok": False, "error": "Invalid image payload"}, status=400)
                    return
                if "," in img_b64:
                    img_b64 = img_b64.split(",", 1)[1]
                try:
                    img_bytes = base64.b64decode(img_b64, validate=True)
                except (binascii.Error, ValueError):
                    self._send_json({"ok": False, "error": "Invalid base64 image payload"}, status=400)
                    return

                np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                decoded = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) if np_arr.size > 0 else None
                if decoded is None:
                    self._send_json({"ok": False, "error": "Invalid JPEG image payload"}, status=400)
                    return

                ensure_dataset_structure()
                yolo_lines = list(payload.get("yolo_lines", [])) if isinstance(payload.get("yolo_lines"), list) else []
                if not yolo_lines and isinstance(payload.get("boxes"), list):
                    for b in payload.get("boxes", []):
                        if not isinstance(b, dict):
                            continue
                        try:
                            yolo_lines.append(
                                f"{int(b.get('cls', 0))} {float(b.get('x_center', 0.5)):.6f} "
                                f"{float(b.get('y_center', 0.5)):.6f} {float(b.get('width', 0.1)):.6f} "
                                f"{float(b.get('height', 0.1)):.6f}"
                            )
                        except (TypeError, ValueError):
                            continue

                with FRAME_COUNTER_LOCK:
                    FRAME_COUNTER += 1
                    seq = FRAME_COUNTER
                stamp = f"frame_{int(time.time() * 1000)}_{os.getpid()}_{seq:06d}"
                img_path = os.path.join(DATASET_DIR, "images", "train", f"{stamp}.jpg")
                lbl_path = os.path.join(DATASET_DIR, "labels", "train", f"{stamp}.txt")

                with open(img_path, "wb") as f_img:
                    f_img.write(img_bytes)
                with open(lbl_path, "w", encoding="utf-8") as f_lbl:
                    f_lbl.write("\n".join(str(line) for line in yolo_lines) + ("\n" if yolo_lines else ""))

                count = _increment_dataset_count()
                self._send_json({"ok": True, "count": count, "total_frames": count, "saved": stamp})
                return

            if req_path == "/api/f1tenth_reset":
                if not self._is_local_csrf_valid():
                    self._send_json({"ok": False, "error": "Forbidden cross-origin request"}, status=403)
                    return
                raw, err_status, err_msg = self._read_request_body()
                if err_status is not None:
                    self._send_json({"ok": False, "error": err_msg}, status=err_status)
                    return
                payload = {}
                if raw:
                    try:
                        parsed = json.loads(raw.decode("utf-8"))
                        if isinstance(parsed, dict):
                            payload = parsed
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        self._send_json({"ok": False, "error": "Invalid JSON payload"}, status=400)
                        return
                res = get_f1tenth_bridge().reset(payload)
                self._send_json(res, status=200 if res.get("ok") else 400)
                return

            if req_path == "/api/f1tenth_step":
                if not self._is_local_csrf_valid():
                    self._send_json({"ok": False, "error": "Forbidden cross-origin request"}, status=403)
                    return
                raw, err_status, err_msg = self._read_request_body()
                if err_status is not None or raw is None:
                    self._send_json(
                        {"ok": False, "error": err_msg or "Invalid request body"},
                        status=err_status or 400,
                    )
                    return
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json({"ok": False, "error": "Invalid JSON payload"}, status=400)
                    return
                if not isinstance(payload, dict):
                    self._send_json({"ok": False, "error": "JSON payload must be an object"}, status=400)
                    return
                res = get_f1tenth_bridge().step(payload)
                self._send_json(res, status=200 if res.get("ok") else 400)
                return

            if req_path == "/api/f1tenth_rivals_step":
                if not self._is_local_csrf_valid():
                    self._send_json({"ok": False, "error": "Forbidden cross-origin request"}, status=403)
                    return
                raw, err_status, err_msg = self._read_request_body()
                if err_status is not None or raw is None:
                    self._send_json(
                        {"ok": False, "error": err_msg or "Invalid request body"},
                        status=err_status or 400,
                    )
                    return
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json({"ok": False, "error": "Invalid JSON payload"}, status=400)
                    return
                if not isinstance(payload, dict):
                    self._send_json({"ok": False, "error": "JSON payload must be an object"}, status=400)
                    return
                res = get_f1tenth_bridge().step_rivals(payload)
                self._send_json(res, status=200 if res.get("ok") else 400)
                return

            if req_path == "/api/clear_dataset":
                if not self._is_local_csrf_valid():
                    self._send_json({"ok": False, "error": "Forbidden cross-origin request"}, status=403)
                    return
                _, err_status, err_msg = self._read_request_body()
                if err_status is not None:
                    self._send_json({"ok": False, "error": err_msg}, status=err_status)
                    return
                ensure_dataset_structure()
                with DATASET_COUNT_LOCK:
                    for sub in [("images", "train"), ("labels", "train")]:
                        d = os.path.join(DATASET_DIR, *sub)
                        for f in os.listdir(d):
                            fp = os.path.join(d, f)
                            if os.path.isfile(fp):
                                os.remove(fp)
                    global DATASET_COUNT
                    DATASET_COUNT = 0
                self._send_json({"ok": True, "count": 0})
                return

            self.send_error(404, "Endpoint not found")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:
            LOGGER.exception("Unhandled error in POST %s", self.path)
            self._send_json({"ok": False, "error": "Internal server error"}, status=500)

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True


class ThreadedHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = sys.platform != "win32"
    daemon_threads = True


def build_web_url(
    port: int,
    profile: str = "default",
    cpp_brain: bool = True,
    pure_sensor: bool = True,
    lab_tab: str = "kontrol",
) -> str:
    """Build the Pit-Wall Web 3D URL, emitting query params only for non-default options."""
    from urllib.parse import urlencode

    base = f"http://127.0.0.1:{int(port)}/web/"
    params: dict[str, str] = {}
    if profile and profile != "default":
        params["profile"] = str(profile)
    if not cpp_brain:
        params["cpp"] = "0"
    if not pure_sensor:
        params["pure"] = "0"
    if lab_tab and lab_tab != "kontrol":
        params["tab"] = str(lab_tab)
    return f"{base}?{urlencode(params)}" if params else base


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="1:10 Otonom RC Three.js Pit-Wall + RTX GPU Web Simülatörü")
    parser.add_argument("--port", type=int, default=PORT, help=f"Başlangıç HTTP portu (varsayılan: {PORT})")
    parser.add_argument("--no-browser", action="store_true", help="Tarayıcıyı otomatik açma")
    parser.add_argument(
        "--profile",
        choices=["default", "bfmc_smart_city", "carolo_cup", "roboracer_f1tenth"],
        default="default",
        help="Başlangıç yarışma profili",
    )
    parser.add_argument(
        "--lab-tab",
        choices=["kontrol", "analiz", "kayit"],
        default="kontrol",
        help="Mühendislik paneli başlangıç sekmesi",
    )
    parser.add_argument(
        "--no-cpp",
        action="store_true",
        help="F1TENTH C++17 köprüsünü başlangıçta kapalı tut",
    )
    parser.add_argument(
        "--track-aware",
        action="store_true",
        help="Saf Sensör yerine pist-farkında (Box-iLQR) modla başlat",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    global YOLO_ENGINE
    configure_windows_console_utf8()
    args = parse_args(argv)

    model_path = os.path.join(DIRECTORY, CFG["models"]["detector"])
    cls_model_path = os.path.join(DIRECTORY, CFG["models"]["classifier"])
    YOLO_ENGINE = YOLOInferenceEngine(model_path=model_path, cls_model_path=cls_model_path, cfg=CFG)
    gpu_info = get_cached_gpu_telemetry()

    start_port = int(args.port)
    handler = CustomHTTPRequestHandler

    # Port meşgulse alternatif bir port bul (127.0.0.1 güvenli bağlamı)
    httpd = None
    bound_port = None
    for p in range(start_port, start_port + 20):
        try:
            httpd = ThreadedHTTPServer(("127.0.0.1", p), handler)
            bound_port = p
            break
        except OSError:
            continue

    if httpd is None or bound_port is None:
        print(
            f"[WEB] HATA: 127.0.0.1 üzerinde {start_port}..{start_port + 19} aralığındaki hiçbir port açılamadı.",
            file=sys.stderr,
        )
        return 1

    prev_sigterm = None
    is_main_thread = threading.current_thread() is threading.main_thread()
    if is_main_thread and hasattr(signal, "SIGTERM"):
        def _handle_sigterm(_signum, _frame):
            threading.Thread(target=httpd.shutdown, daemon=True).start()
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        url = build_web_url(
            bound_port,
            profile=args.profile,
            cpp_brain=not args.no_cpp,
            pure_sensor=not args.track_aware,
            lab_tab=args.lab_tab,
        )
        print("=" * 68)
        print(" [WEB] 1:10 OTONOM RC v8.3.4 PIT-WALL + C++17 F1TENTH + RTX GPU")
        print("=" * 68)
        print(f" [+] Yerel Sunucu Aktif          : {url}")
        print(f" [+] Aktif YOLO11n Çıkarım Cihazı: {YOLO_ENGINE.device_label}")
        print(f" [+] ONNX Runtime Sağlayıcısı    : {YOLO_ENGINE.active_provider} ({YOLO_ENGINE.last_infer_ms} ms)")
        print(f" [+] GPU VRAM & Sıcaklık         : {gpu_info['vram_used_mb']} / {gpu_info['vram_total_mb']} MiB | {gpu_info['temp_c']}°C")
        print(" [*] Web Serial API (ESP32 USB)  : AKTİF")
        print("=" * 68)
        print(" Çıkmak için CTRL+C tuşlarına basın.\n")

        if not args.no_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass

        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[WEB] Sunucu kapatılıyor...")
            httpd.shutdown()
    finally:
        if is_main_thread and prev_sigterm is not None and hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, prev_sigterm)
        httpd.server_close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
