#!/usr/bin/env python3
"""
Multi-environment visual diagnostic and closed-loop evaluation suite.

Runs all 6 racing environments:
  1. fusion_camera_onnx       (SensorFusionAndController + 3D Camera + ONNX + Obstacles)
  2. core_camera_onnx         (CoreRacingBrain + 3D Camera + ONNX + Obstacles)
  3. bev_white_line_onnx      (White-line BEV mode + 3D Camera + ONNX + Obstacles)
  4. donkey_tcp_9091          (EmbeddedDonkeySimServer + DonkeyOnlineRaceClient TCP loop)
  5. autodrive_socketio_4567  (In-process Socket.IO full-track sim + AutoDriveDirectBridge)
  6. ros2_emulation           (ROS 2 local emulation loop with CoreRacingBrain + 3D Camera)

For each environment, renders a 1920x1080 diagnostic PNG sheet containing:
  - 2D top-down track & speed-colored trajectory map with obstacle clearance rings
  - Speed & minimum-clearance time-series plot
  - KPI & diagnostics summary panel
  - 4 milestone OpenCVHUD.compose_frame(...) snapshots + per-keyframe telemetry table
"""

import argparse
import base64
import json
import math
import os
import socket
from socketserver import ThreadingMixIn
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = PROJECT_ROOT
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import configure_windows_console_utf8, imwrite_unicode, load_config
from core_racing_brain import (
    TARGET_CLASSES,
    ControlOutput,
    CoreRacingBrain,
    VisualDetection,
)
from fusion_and_controller import SensorFusionAndController, YOLOInferenceEngine
from headless_eval import _crossed_start_line, spawn_default_race_obstacles
from sim_hud import OpenCVHUD
from track_and_physics import AckermannVehicle, LiDAR2D, Obstacle, RaceTrack, RealismConfig

DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "eval_outputs", "visual_eval")

ENV_NAMES = (
    "fusion_camera_onnx",
    "core_camera_onnx",
    "bev_white_line_onnx",
    "donkey_tcp_9091",
    "autodrive_socketio_4567",
    "ros2_emulation",
)


def _ascii(text: Any) -> str:
    trans = str.maketrans(
        {
            "ç": "c",
            "Ç": "C",
            "ğ": "g",
            "Ğ": "G",
            "ı": "i",
            "İ": "I",
            "ö": "o",
            "Ö": "O",
            "ş": "s",
            "Ş": "S",
            "ü": "u",
            "Ü": "U",
        }
    )
    return str(text).translate(trans).encode("ascii", errors="ignore").decode("ascii")


def _find_free_port() -> int:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = int(probe.getsockname()[1])
    probe.close()
    return port


def _speed_to_bgr(speed_mps: float, max_speed: float = 6.5) -> Tuple[int, int, int]:
    ratio = float(np.clip(abs(speed_mps) / max(0.5, max_speed), 0.0, 1.0))
    if ratio < 0.5:
        t = ratio * 2.0
        # Blue-cyan -> Green
        return (int(240 * (1.0 - t) + 70 * t), int(140 * (1.0 - t) + 225 * t), int(50 * (1.0 - t) + 90 * t))
    t = (ratio - 0.5) * 2.0
    # Green -> Bright Orange/Yellow
    return (int(70 * (1.0 - t) + 40 * t), int(225 * (1.0 - t) + 190 * t), int(90 * (1.0 - t) + 255 * t))


def _min_clearance_to_obstacles(
    vehicle_x: float,
    vehicle_y: float,
    vehicle_width: float,
    obstacles: Sequence[Obstacle],
) -> float:
    best = 99.9
    car_half_w = vehicle_width * 0.5
    for obs in obstacles:
        if obs.cls_id not in (0, 1, 2, 3):
            continue
        obs_r = 0.10 if obs.cls_id == 2 else obs.radius * 0.75
        clr = math.hypot(vehicle_x - obs.x, vehicle_y - obs.y) - (car_half_w + obs_r)
        if clr < best:
            best = clr
    return float(best)


def _min_clearance_to_walls(
    vehicle_x: float,
    vehicle_y: float,
    vehicle_width: float,
    wall_segments: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
) -> float:
    best = 99.9
    car_half_w = vehicle_width * 0.5
    for (x1, y1), (x2, y2) in wall_segments:
        sx = x2 - x1
        sy = y2 - y1
        seg_len_sq = sx * sx + sy * sy
        if seg_len_sq <= 1e-8:
            d = math.hypot(vehicle_x - x1, vehicle_y - y1)
        else:
            t = max(0.0, min(1.0, ((vehicle_x - x1) * sx + (vehicle_y - y1) * sy) / seg_len_sq))
            px = x1 + t * sx
            py = y1 + t * sy
            d = math.hypot(vehicle_x - px, vehicle_y - py)
        clr = d - car_half_w
        if clr < best:
            best = clr
    return float(best)


def _det_list_to_visual(
    fused_or_raw: Sequence[Any],
    fx: float,
    cx: float,
) -> List[VisualDetection]:
    out: List[VisualDetection] = []
    for item in fused_or_raw or ():
        if isinstance(item, VisualDetection):
            out.append(item)
            continue
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox")
        if bbox is not None and len(bbox) >= 4:
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        else:
            x1 = int(item.get("x1", 0))
            y1 = int(item.get("y1", 0))
            x2 = int(item.get("x2", 0))
            y2 = int(item.get("y2", 0))
        cid = int(item.get("cls_id", 0))
        cname = str(item.get("cls_name", TARGET_CLASSES.get(cid, f"cls_{cid}")))
        conf = float(item.get("conf", 0.9))
        dist_m = float(item.get("dist_m", item.get("est_dist_m", 5.0)))
        tmin = float(item.get("theta_min_rad", math.atan2(cx - float(x2), fx)))
        tmax = float(item.get("theta_max_rad", math.atan2(cx - float(x1), fx)))
        out.append(
            VisualDetection(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                conf=conf,
                cls_id=cid,
                cls_name=cname,
                theta_min=min(tmin, tmax),
                theta_max=max(tmin, tmax),
                theta_center=0.5 * (tmin + tmax),
                est_dist_m=dist_m,
            )
        )
    return out


def _select_milestone_indices(total_steps: int) -> List[int]:
    if total_steps <= 0:
        return []
    fracs = (0.15, 0.40, 0.65, 0.88)
    indices = [max(0, min(total_steps - 1, int(round(f * (total_steps - 1))))) for f in fracs]
    return indices


class _TrajectoryRecorder:
    """Collects pose, clearance, speed, collision markers, and 4 milestone HUD frames."""

    def __init__(self, track: RaceTrack, vehicle_width: float = 0.28):
        self.track = track
        self.vehicle_width = vehicle_width
        self.poses: List[Tuple[float, float, float, float]] = []  # x, y, heading, speed
        self.sim_times: List[float] = []
        self.obs_clearances: List[float] = []
        self.wall_clearances: List[float] = []
        self.collision_points: List[Tuple[float, float, str]] = []
        self.snapshots: List[Dict[str, Any]] = []

    def record_step(
        self,
        sim_time: float,
        x: float,
        y: float,
        heading: float,
        speed: float,
        obstacles: Sequence[Obstacle],
        wall_hit: bool = False,
        obs_hit: bool = False,
    ) -> None:
        self.poses.append((float(x), float(y), float(heading), float(speed)))
        self.sim_times.append(float(sim_time))
        self.obs_clearances.append(
            _min_clearance_to_obstacles(x, y, self.vehicle_width, obstacles)
        )
        self.wall_clearances.append(
            _min_clearance_to_walls(x, y, self.vehicle_width, self.track.wall_segments)
        )
        if wall_hit:
            self.collision_points.append((float(x), float(y), "WALL"))
        if obs_hit:
            self.collision_points.append((float(x), float(y), "OBS"))

    def record_candidate_snapshot(
        self,
        hud: OpenCVHUD,
        frame_bgr: Optional[np.ndarray],
        ctrl: ControlOutput,
        mode_name: str,
        speed_mps: float,
        infer_ms: float,
        fps: float,
        lidar_ranges: Optional[np.ndarray],
        bev_info: Optional[Dict[str, Any]],
        cte_m: float,
        lidar_fov_deg: float,
        sim_time: float,
        x: float,
        y: float,
    ) -> None:
        hud_img = hud.compose_frame(
            frame_bgr=frame_bgr,
            ctrl=ctrl,
            mode_name=mode_name,
            speed_mps=speed_mps,
            infer_ms=infer_ms,
            fps=fps,
            lidar_ranges=lidar_ranges,
            bev_info=bev_info,
            cte_m=cte_m,
            lidar_fov_deg=lidar_fov_deg,
        )
        det_names = [f"{d.cls_name}({d.est_dist_m:.1f}m)" for d in (ctrl.detections or [])[:3]]
        bev_mode = (bev_info or {}).get("mode", "N/A") if isinstance(bev_info, dict) else "N/A"
        self.snapshots.append(
            {
                "hud_img": hud_img,
                "sim_time": round(float(sim_time), 2),
                "x": round(float(x), 2),
                "y": round(float(y), 2),
                "speed": round(float(speed_mps), 2),
                "steer_deg": round(math.degrees(float(ctrl.steering_rad)), 1),
                "min_front": round(float(ctrl.min_front_dist_m), 2),
                "status": _ascii(ctrl.status_text)[:42],
                "det_summary": ", ".join(det_names) if det_names else "none",
                "bev_mode": _ascii(bev_mode),
            }
        )


def _draw_track_panel(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    track: RaceTrack,
    obstacles: Sequence[Obstacle],
    recorder: _TrajectoryRecorder,
    vehicle_width: float = 0.28,
) -> None:
    x0, y0, w, h = rect
    panel = canvas[y0 : y0 + h, x0 : x0 + w]
    panel[:] = (16, 21, 31)
    cv2.rectangle(panel, (0, 0), (w - 1, h - 1), (52, 68, 92), 1)
    cv2.putText(
        panel,
        "2D TOP-DOWN TRACK & SPEED-COLORED TRAJECTORY MAP",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 205, 80),
        1,
        cv2.LINE_AA,
    )

    pad_x, pad_top, pad_bot = 24, 34, 24
    world_w = track.width_m + 1.2
    world_h = track.height_m + 1.2
    scale = min((w - 2 * pad_x) / world_w, (h - pad_top - pad_bot) / world_h)
    ox = (w - track.width_m * scale) * 0.5
    oy = pad_top + ((h - pad_top - pad_bot) - track.height_m * scale) * 0.5

    def w2p(wx: float, wy: float) -> Tuple[int, int]:
        px = int(round(ox + wx * scale))
        py = int(round(oy + (track.height_m - wy) * scale))
        return px, py

    # Fill asphalt ribbon cleanly between outer and inner boundary walls
    if getattr(track, "outer_walls", None) and getattr(track, "inner_walls", None):
        outer_poly = np.array([w2p(seg[0][0], seg[0][1]) for seg in track.outer_walls], dtype=np.int32)
        inner_poly = np.array([w2p(seg[0][0], seg[0][1]) for seg in track.inner_walls], dtype=np.int32)
        cv2.fillPoly(panel, [outer_poly], (44, 50, 62))
        cv2.fillPoly(panel, [inner_poly], (16, 21, 31))

    # Centerline (dashed look)
    cl = track.centerline
    for i in range(0, len(cl), 2):
        p0 = w2p(cl[i][0], cl[i][1])
        p1 = w2p(cl[(i + 1) % len(cl)][0], cl[(i + 1) % len(cl)][1])
        cv2.line(panel, p0, p1, (90, 105, 130), 1, cv2.LINE_AA)

    # Start line
    (sx1, sy1), (sx2, sy2) = track.start_line
    sp1, sp2 = w2p(sx1, sy1), w2p(sx2, sy2)
    cv2.line(panel, sp1, sp2, (240, 240, 255), 3, cv2.LINE_AA)
    cv2.putText(
        panel,
        "START",
        (sp1[0] - 18, sp2[1] - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (220, 235, 255),
        1,
        cv2.LINE_AA,
    )

    # Walls
    for (wx1, wy1), (wx2, wy2) in track.wall_segments:
        cv2.line(panel, w2p(wx1, wy1), w2p(wx2, wy2), (195, 208, 226), 2, cv2.LINE_AA)

    # Obstacles + collision clearance circles
    car_half_w = vehicle_width * 0.5
    obs_colors = {
        0: (60, 180, 255),   # rc_car
        1: (70, 140, 220),   # box_obstacle
        2: (40, 165, 255),   # traffic_cone
        3: (80, 90, 245),    # pedestrian
        4: (50, 60, 235),    # sign_stop
        14: (60, 60, 240),   # light_red
    }
    for obs in obstacles:
        opx, opy = w2p(obs.x, obs.y)
        color = obs_colors.get(obs.cls_id, (200, 175, 80))
        if obs.cls_id in (0, 1, 2, 3):
            obs_r = 0.10 if obs.cls_id == 2 else obs.radius * 0.75
            clr_r_px = max(3, int(round((car_half_w + obs_r) * scale)))
            cv2.circle(panel, (opx, opy), clr_r_px, (95, 115, 145), 1, cv2.LINE_AA)
            body_r_px = max(3, int(round(obs.radius * scale)))
            cv2.circle(panel, (opx, opy), body_r_px, color, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(panel, (opx - 3, opy - 3), (opx + 3, opy + 3), color, -1)

    # Trajectory path colored by speed
    poses = recorder.poses
    for i in range(1, len(poses)):
        x_a, y_a, _, _ = poses[i - 1]
        x_b, y_b, _, spd = poses[i]
        cv2.line(panel, w2p(x_a, y_a), w2p(x_b, y_b), _speed_to_bgr(spd), 2, cv2.LINE_AA)

    # Periodic heading arrows
    if poses:
        step_arrow = max(12, len(poses) // 18)
        for i in range(0, len(poses), step_arrow):
            px, py, hdg, spd = poses[i]
            p_start = w2p(px, py)
            ax = px + 0.65 * math.cos(hdg)
            ay = py + 0.65 * math.sin(hdg)
            p_end = w2p(ax, ay)
            cv2.arrowedLine(panel, p_start, p_end, _speed_to_bgr(spd), 1, cv2.LINE_AA, tipLength=0.35)

        s_pt = w2p(poses[0][0], poses[0][1])
        e_pt = w2p(poses[-1][0], poses[-1][1])
        cv2.circle(panel, s_pt, 6, (90, 240, 140), -1, cv2.LINE_AA)
        cv2.circle(panel, e_pt, 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(panel, e_pt, 8, (40, 210, 255), 2, cv2.LINE_AA)

    # Collision markers if any
    for cx, cy, kind in recorder.collision_points:
        cpx, cpy = w2p(cx, cy)
        cv2.line(panel, (cpx - 6, cpy - 6), (cpx + 6, cpy + 6), (40, 40, 255), 2)
        cv2.line(panel, (cpx - 6, cpy + 6), (cpx + 6, cpy - 6), (40, 40, 255), 2)
        cv2.putText(panel, kind, (cpx + 7, cpy), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 60, 255), 1)

    # Speed legend bar
    lx0, ly0 = w - 185, 8
    cv2.putText(panel, "Speed (m/s): 0", (lx0 - 92, ly0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (185, 200, 220), 1)
    for dx in range(110):
        spd = (dx / 109.0) * 6.5
        cv2.line(panel, (lx0 + dx, ly0 + 4), (lx0 + dx, ly0 + 13), _speed_to_bgr(spd), 1)
    cv2.putText(panel, "6.5+", (lx0 + 115, ly0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (185, 200, 220), 1)


def _draw_timeseries_panel(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    recorder: _TrajectoryRecorder,
) -> None:
    x0, y0, w, h = rect
    panel = canvas[y0 : y0 + h, x0 : x0 + w]
    panel[:] = (16, 21, 31)
    cv2.rectangle(panel, (0, 0), (w - 1, h - 1), (52, 68, 92), 1)
    cv2.putText(
        panel,
        "SPEED (m/s) & MINIMUM OBSTACLE/WALL CLEARANCE (m) PROFILE",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 205, 80),
        1,
        cv2.LINE_AA,
    )

    gx0, gy0, gw, gh = 54, 38, w - 74, h - 66
    cv2.rectangle(panel, (gx0, gy0), (gx0 + gw, gy0 + gh), (36, 48, 66), 1)
    # 0m collision line at y_val=0 -> let's map y in [0.0 .. 7.0] for speed, and [0.0 .. 2.5] scaled
    for tick in (0, 2, 4, 6):
        py = gy0 + gh - int(round((tick / 7.0) * gh))
        cv2.line(panel, (gx0, py), (gx0 + gw, py), (28, 36, 50), 1)
        cv2.putText(panel, f"{tick}", (18, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 170, 195), 1)

    n = len(recorder.poses)
    if n >= 2:
        pts_spd = []
        pts_obs = []
        pts_wall = []
        for i in range(n):
            px = gx0 + int(round((i / float(n - 1)) * gw))
            spd = max(0.0, min(7.0, recorder.poses[i][3]))
            obs_c = max(0.0, min(3.5, recorder.obs_clearances[i])) * 2.0
            wall_c = max(0.0, min(3.5, recorder.wall_clearances[i])) * 2.0
            pts_spd.append((px, gy0 + gh - int(round((spd / 7.0) * gh))))
            pts_obs.append((px, gy0 + gh - int(round((obs_c / 7.0) * gh))))
            pts_wall.append((px, gy0 + gh - int(round((wall_c / 7.0) * gh))))
        cv2.polylines(panel, [np.array(pts_wall, dtype=np.int32)], False, (190, 140, 255), 1, cv2.LINE_AA)
        cv2.polylines(panel, [np.array(pts_obs, dtype=np.int32)], False, (255, 200, 60), 2, cv2.LINE_AA)
        cv2.polylines(panel, [np.array(pts_spd, dtype=np.int32)], False, (80, 235, 140), 2, cv2.LINE_AA)

    cv2.putText(panel, "Speed (m/s)", (gx0 + 8, gy0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 235, 140), 1)
    cv2.putText(panel, "Obs Clr x2 (m)", (gx0 + 125, gy0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 200, 60), 1)
    cv2.putText(panel, "Wall Clr x2 (m)", (gx0 + 270, gy0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 140, 255), 1)

    t_end = recorder.sim_times[-1] if recorder.sim_times else 0.0
    cv2.putText(panel, "t=0.0s", (gx0, gy0 + gh + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 170, 195), 1)
    cv2.putText(panel, f"t={t_end:.1f}s", (gx0 + gw - 55, gy0 + gh + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 170, 195), 1)


def _draw_kpi_panel(
    canvas: np.ndarray,
    rect: Tuple[int, int, int, int],
    metrics: Dict[str, Any],
) -> None:
    x0, y0, w, h = rect
    panel = canvas[y0 : y0 + h, x0 : x0 + w]
    panel[:] = (16, 21, 31)
    cv2.rectangle(panel, (0, 0), (w - 1, h - 1), (52, 68, 92), 1)
    cv2.putText(
        panel,
        "ENVIRONMENT KPI & COLLISION AUDIT",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 205, 80),
        1,
        cv2.LINE_AA,
    )

    rows = [
        ("Environment", _ascii(metrics["env_name"]), (225, 235, 245)),
        ("Mode / Brain", _ascii(metrics["brain_label"]), (120, 220, 255)),
        ("Laps / Steps", f"{metrics['laps_completed']} laps | {metrics['steps']} steps", (225, 235, 245)),
        ("Distance / SimTime", f"{metrics['distance_m']:.2f} m | {metrics['sim_time_sec']:.2f} s", (225, 235, 245)),
        ("Avg / Max Speed", f"{metrics['average_speed_mps']:.2f} / {metrics['max_speed_mps']:.2f} m/s", (90, 235, 150)),
        ("Min Obs Clearance", f"{metrics['min_obs_clearance_m']:.3f} m", (255, 205, 80)),
        ("Min Wall Clearance", f"{metrics['min_wall_clearance_m']:.3f} m", (190, 150, 255)),
        ("Wall / Obs Collisions", f"{metrics['wall_collisions']} wall | {metrics['obstacle_collisions']} obs", (90, 235, 150) if metrics["collisions"] == 0 else (70, 70, 255)),
        ("Forward Progress", "OK" if metrics["forward_ok"] else "LOW", (90, 235, 150) if metrics["forward_ok"] else (70, 70, 255)),
        ("Audit Verdict", "PASS" if metrics["ok"] else "FAIL", (90, 235, 150) if metrics["ok"] else (70, 70, 255)),
    ]
    y = 52
    for label, value, color in rows:
        cv2.putText(panel, label, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (145, 165, 195), 1, cv2.LINE_AA)
        cv2.putText(panel, value, (220, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        y += 28


def _compose_diagnostic_sheet(
    env_name: str,
    metrics: Dict[str, Any],
    track: RaceTrack,
    obstacles: Sequence[Obstacle],
    recorder: _TrajectoryRecorder,
    out_path: str,
) -> str:
    """Compose a 1920x1080 diagnostic PNG sheet and save to out_path."""
    canvas = np.full((1080, 1920, 3), (12, 16, 24), dtype=np.uint8)

    # Top header bar
    cv2.rectangle(canvas, (0, 0), (1920, 44), (8, 12, 20), -1)
    cv2.line(canvas, (0, 44), (1920, 44), (48, 64, 88), 1)
    status_txt = "PASS" if metrics["ok"] else "FAIL"
    status_col = (80, 235, 140) if metrics["ok"] else (70, 75, 255)
    header = (
        f"VISUAL EVAL | {env_name.upper()} | {metrics['brain_label']} | "
        f"DIST={metrics['distance_m']:.1f}m | LAPS={metrics['laps_completed']} | "
        f"COL={metrics['collisions']} (W:{metrics['wall_collisions']}, O:{metrics['obstacle_collisions']})"
    )
    cv2.putText(canvas, _ascii(header), (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 240, 250), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (1790, 7), (1904, 37), status_col, -1)
    cv2.putText(canvas, status_txt, (1818, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (10, 14, 20), 2, cv2.LINE_AA)

    # Left column: 2D Map, Speed/Clearance plot, KPI table
    _draw_track_panel(canvas, (16, 54, 744, 334), track, obstacles, recorder)
    _draw_timeseries_panel(canvas, (16, 398, 744, 320), recorder)
    _draw_kpi_panel(canvas, (16, 728, 744, 336), metrics)

    # Right column: 2x2 HUD keyframes + bottom telemetry breakdown
    snaps = recorder.snapshots
    chosen_idxs = _select_milestone_indices(len(snaps))
    labels = ("~15%", "~40%", "~65%", "~88%")
    grid_rects = (
        (774, 54, 558, 342),
        (1346, 54, 558, 342),
        (774, 408, 558, 342),
        (1346, 408, 558, 342),
    )

    chosen_snaps: List[Tuple[str, Dict[str, Any]]] = []
    for pos_idx, rect in enumerate(grid_rects):
        rx, ry, rw, rh = rect
        cell = canvas[ry : ry + rh, rx : rx + rw]
        cell[:] = (16, 21, 31)
        cv2.rectangle(cell, (0, 0), (rw - 1, rh - 1), (52, 68, 92), 1)
        if pos_idx < len(chosen_idxs):
            snap = snaps[chosen_idxs[pos_idx]]
            chosen_snaps.append((labels[pos_idx], snap))
            title = (
                f"KF#{pos_idx + 1} ({labels[pos_idx]}) t={snap['sim_time']:.2f}s | "
                f"({snap['x']:.1f},{snap['y']:.1f}) | v={snap['speed']:.2f}m/s | "
                f"steer={snap['steer_deg']:+.1f}d"
            )
            cv2.rectangle(cell, (1, 1), (rw - 2, 26), (10, 14, 22), -1)
            cv2.putText(cell, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 230, 170), 1, cv2.LINE_AA)
            hud_resized = cv2.resize(snap["hud_img"], (rw - 2, rh - 28), interpolation=cv2.INTER_AREA)
            cell[27 : rh - 1, 1 : rw - 1] = hud_resized
        else:
            cv2.putText(cell, f"KF#{pos_idx + 1} (no frame)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 150, 170), 1)

    # Bottom-right keyframe telemetry breakdown
    tx0, ty0, tw, th = 774, 762, 1130, 302
    tpanel = canvas[ty0 : ty0 + th, tx0 : tx0 + tw]
    tpanel[:] = (16, 21, 31)
    cv2.rectangle(tpanel, (0, 0), (tw - 1, th - 1), (52, 68, 92), 1)
    cv2.putText(
        tpanel,
        "KEYFRAME TELEMETRY, YOLO DETECTIONS & BEV SUMMARY",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 205, 80),
        1,
        cv2.LINE_AA,
    )
    y = 58
    for idx, (tag, snap) in enumerate(chosen_snaps, start=1):
        line1 = (
            f"KF#{idx} ({tag}) t={snap['sim_time']:.2f}s | pose=({snap['x']:.2f}, {snap['y']:.2f}) | "
            f"v={snap['speed']:.2f}m/s | min_front={snap['min_front']:.2f}m | BEV={snap['bev_mode']}"
        )
        line2 = f"   Status: {snap['status']} | Detections: {snap['det_summary']}"
        cv2.putText(tpanel, line1, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 232, 245), 1, cv2.LINE_AA)
        cv2.putText(tpanel, line2, (14, y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 210, 180), 1, cv2.LINE_AA)
        y += 58

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ok = imwrite_unicode(out_path, canvas)
    if not ok:
        raise RuntimeError(f"Failed to write diagnostic image: {out_path}")
    return out_path


def _check_obstacle_collision(
    vehicle: AckermannVehicle,
    obstacles: Sequence[Obstacle],
    cooldown: float,
    dt: float,
) -> Tuple[bool, float]:
    if cooldown > 0.0:
        return False, max(0.0, cooldown - dt)
    car_half_w = vehicle.width * 0.5
    for obs in obstacles:
        if obs.cls_id in (0, 1, 2, 3):
            obs_r = 0.10 if obs.cls_id == 2 else obs.radius * 0.75
            if math.hypot(vehicle.x - obs.x, vehicle.y - obs.y) < (car_half_w + obs_r):
                return True, 0.5
    return False, 0.0


def _resolve_realism_bundle(cfg: Dict[str, Any], realism: str) -> Tuple[RealismConfig, np.random.Generator]:
    mode = str(realism or "ideal").strip().lower()
    if mode not in ("ideal", "realistic"):
        raise ValueError(f"Unsupported realism '{realism}'. Must be 'ideal' or 'realistic'.")
    rcfg = RealismConfig.from_config(cfg)
    rcfg.mode = mode
    return rcfg, np.random.default_rng(42)


def _update_obstacles(obstacles: Sequence[Obstacle], dt: float, track: RaceTrack, ego_vehicle: AckermannVehicle) -> None:
    for obs in obstacles:
        try:
            obs.update(dt, track, obstacles=obstacles, ego_vehicle=ego_vehicle)
        except TypeError:
            obs.update(dt, track)


def _run_fusion_or_bev_env(
    env_name: str,
    cfg: Dict[str, Any],
    hud: OpenCVHUD,
    quick: bool,
    white_line_mode: bool,
    out_dir: str,
    realism: str = "ideal",
    pure_onnx: bool = False,
) -> Dict[str, Any]:
    from camera_3d_renderer import Camera3DRenderer

    t_wall0 = time.perf_counter()
    dt = 0.025 if white_line_mode else 0.02
    target_laps = 1 if quick else 2
    max_seconds = (
        45.0
        if quick
        else (
            (100.0 if white_line_mode else 90.0)
            if realism == "realistic"
            else (65.0 if white_line_mode else 60.0)
        )
    )
    max_steps = int(max_seconds / dt) + 1

    realism_cfg, rng = _resolve_realism_bundle(cfg, realism)
    track = RaceTrack(cfg=cfg)
    vehicle = AckermannVehicle(x=3.5, y=2.2, heading=0.0, cfg=cfg, realism=realism_cfg)
    lidar = LiDAR2D(cfg=cfg, realism=realism_cfg)
    renderer = Camera3DRenderer(cfg=cfg)
    obstacles = spawn_default_race_obstacles(track)
    controller = SensorFusionAndController(fx=renderer.fx, cx=renderer.cx, cfg=cfg)
    yolo_engine = YOLOInferenceEngine(cfg=cfg)
    recorder = _TrajectoryRecorder(track, vehicle.width)

    lap_times: List[float] = []
    last_lap_ts = 0.0
    prev_xy = (vehicle.x, vehicle.y)
    sim_time = 0.0
    distance_m = 0.0
    max_speed_mps = 0.0
    obstacle_collisions = 0
    obs_cooldown = 0.0
    steps = 0
    snapshot_every = 8

    while steps < max_steps and sim_time < max_seconds:
        _update_obstacles(obstacles, dt, track, vehicle)
        active_obstacles = [
            obs for obs in obstacles if not (white_line_mode and obs.cls_id == 2)
        ]
        ranges, _, _ = lidar.scan(
            vehicle.x,
            vehicle.y,
            vehicle.heading,
            track.wall_segments,
            active_obstacles,
            realism=realism_cfg,
            rng=rng,
        )
        cam_frame_bgr, projected_boxes = renderer.render(
            vehicle.x,
            vehicle.y,
            vehicle.heading,
            track,
            active_obstacles,
            white_line_mode=white_line_mode,
            realism=realism_cfg,
            rng=rng,
            speed_mps=vehicle.speed,
            yaw_rate_rps=vehicle.yaw_rate_rps,
            pitch_offset_deg=vehicle.camera_pitch_offset_deg,
        )
        dets = yolo_engine.detect(cam_frame_bgr, projected_boxes, pure_onnx=bool(pure_onnx))
        fused_objects = controller.fuse_camera_lidar(dets, ranges, apply_tracking=True)
        telemetry = controller.update_controller(
            dt=dt,
            vehicle=vehicle,
            lidar_ranges=ranges,
            fused_objects=fused_objects,
            is_autonomous=True,
            track=track,
            obstacles=active_obstacles,
            camera_frame_bgr=cam_frame_bgr,
            white_line_mode=white_line_mode,
        )
        prev_wall_col = int(vehicle.collision_count)
        vehicle.update(dt, track, obstacles=active_obstacles)
        wall_hit = int(vehicle.collision_count) > prev_wall_col
        obs_hit, obs_cooldown = _check_obstacle_collision(
            vehicle, active_obstacles, obs_cooldown, dt
        )
        if obs_hit:
            obstacle_collisions += 1

        sim_time += dt
        steps += 1
        distance_m += abs(vehicle.speed) * dt
        max_speed_mps = max(max_speed_mps, float(vehicle.speed))
        recorder.record_step(
            sim_time,
            vehicle.x,
            vehicle.y,
            vehicle.heading,
            vehicle.speed,
            active_obstacles,
            wall_hit=wall_hit,
            obs_hit=obs_hit,
        )

        if steps % snapshot_every == 1 or steps == 1:
            vis_dets = _det_list_to_visual(fused_objects, renderer.fx, renderer.cx)
            ctrl_snap = ControlOutput(
                steering_rad=float(vehicle.target_steer),
                steering_norm=float(np.clip(vehicle.target_steer / max(0.1, vehicle.max_steer), -1.0, 1.0)),
                target_speed_mps=float(vehicle.target_speed),
                throttle_norm=float(np.clip(vehicle.target_speed / 6.5 * 0.5, 0.0, 1.0)),
                brake_norm=1.0 if vehicle.emergency_brake else 0.0,
                ttc_sec=float(telemetry.get("ttc_sec", 99.9)),
                min_front_dist_m=float(telemetry.get("min_front_dist_m", 12.0)),
                emergency_brake=bool(vehicle.emergency_brake),
                in_recovery=bool(controller.wall_recovery_sec > 0.0),
                status_text=str(telemetry.get("active_sign_rule") or ("BEV+FTG" if white_line_mode else "FUSION+FTG")),
                detections=vis_dets,
            )
            bev_snap = {
                "mode": telemetry.get("bev_mode", "INACTIVE"),
                "valid": telemetry.get("bev_valid", False),
                "bev_vis": telemetry.get("bev_vis"),
                "lat_err_m": telemetry.get("lat_err_m", 0.0),
            }
            recorder.record_candidate_snapshot(
                hud=hud,
                frame_bgr=cam_frame_bgr,
                ctrl=ctrl_snap,
                mode_name=env_name.upper(),
                speed_mps=vehicle.speed,
                infer_ms=float(getattr(yolo_engine, "last_infer_ms", 0.0) or 0.0),
                fps=1.0 / dt,
                lidar_ranges=ranges,
                bev_info=bev_snap,
                cte_m=float(telemetry.get("lat_err_m", 0.0)),
                lidar_fov_deg=270.0,
                sim_time=sim_time,
                x=vehicle.x,
                y=vehicle.y,
            )

        curr_xy = (vehicle.x, vehicle.y)
        if _crossed_start_line(prev_xy, curr_xy, track.start_line) and sim_time - last_lap_ts > 5.0:
            lap_times.append(round(sim_time - last_lap_ts, 3))
            last_lap_ts = sim_time
            if len(lap_times) >= target_laps:
                break
        prev_xy = curr_xy

    wall_col = int(vehicle.collision_count)
    total_col = wall_col + obstacle_collisions
    finished = len(lap_times) >= target_laps
    forward_ok = distance_m >= 45.0
    ok = bool(finished and total_col == 0 and forward_ok)
    metrics = {
        "env_name": env_name,
        "brain_label": f"SensorFusion + ONNX ({'BEV' if white_line_mode else 'Camera+LiDAR'})",
        "laps_completed": len(lap_times),
        "lap_times_sec": lap_times,
        "steps": steps,
        "distance_m": round(distance_m, 2),
        "sim_time_sec": round(sim_time, 3),
        "wall_time_sec": round(time.perf_counter() - t_wall0, 3),
        "average_speed_mps": round(distance_m / max(1e-6, sim_time), 3),
        "max_speed_mps": round(max_speed_mps, 3),
        "min_obs_clearance_m": round(min(recorder.obs_clearances) if recorder.obs_clearances else 0.0, 3),
        "min_wall_clearance_m": round(min(recorder.wall_clearances) if recorder.wall_clearances else 0.0, 3),
        "wall_collisions": wall_col,
        "obstacle_collisions": obstacle_collisions,
        "collisions": total_col,
        "finished": finished,
        "forward_ok": forward_ok,
        "ok": ok,
    }
    img_path = os.path.join(out_dir, f"{env_name}.png")
    _compose_diagnostic_sheet(env_name, metrics, track, obstacles, recorder, img_path)
    metrics["image_path"] = img_path
    return metrics


def _run_core_camera_or_ros2_env(
    env_name: str,
    cfg: Dict[str, Any],
    hud: OpenCVHUD,
    quick: bool,
    enrich_gt: bool,
    out_dir: str,
    realism: str = "ideal",
    pure_onnx: bool = False,
) -> Dict[str, Any]:
    from camera_3d_renderer import Camera3DRenderer

    t_wall0 = time.perf_counter()
    dt = 0.02
    target_laps = 1 if quick else 2
    max_seconds = 45.0 if quick else (90.0 if realism == "realistic" else 60.0)
    max_steps = int(max_seconds / dt) + 1

    realism_cfg, rng = _resolve_realism_bundle(cfg, realism)
    track = RaceTrack(cfg=cfg)
    vehicle = AckermannVehicle(x=3.5, y=2.2, heading=0.0, cfg=cfg, realism=realism_cfg)
    lidar = LiDAR2D(cfg=cfg, realism=realism_cfg)
    renderer = Camera3DRenderer(cfg=cfg)
    obstacles = spawn_default_race_obstacles(track)
    brain = CoreRacingBrain(cfg=cfg, async_inference=False)
    brain.reset_launch_grace(2.2)
    recorder = _TrajectoryRecorder(track, vehicle.width)

    lap_times: List[float] = []
    last_lap_ts = 0.0
    prev_xy = (vehicle.x, vehicle.y)
    sim_time = 0.0
    distance_m = 0.0
    max_speed_mps = 0.0
    obstacle_collisions = 0
    obs_cooldown = 0.0
    steps = 0
    snapshot_every = 8

    try:
        while steps < max_steps and sim_time < max_seconds:
            _update_obstacles(obstacles, dt, track, vehicle)
            active_obstacles = list(obstacles)
            ranges, _, _ = lidar.scan(
                vehicle.x,
                vehicle.y,
                vehicle.heading,
                track.wall_segments,
                active_obstacles,
                realism=realism_cfg,
                rng=rng,
            )
            cam_frame_bgr, gt_raw = renderer.render(
                vehicle.x,
                vehicle.y,
                vehicle.heading,
                track,
                active_obstacles,
                realism=realism_cfg,
                rng=rng,
                speed_mps=vehicle.speed,
                yaw_rate_rps=vehicle.yaw_rate_rps,
                pitch_offset_deg=vehicle.camera_pitch_offset_deg,
            )
            ctrl = brain.compute_lidar_camera_control(
                ranges=ranges,
                angle_min=float(lidar.relative_angles[0]),
                angle_max=float(lidar.relative_angles[-1]),
                current_speed_mps=vehicle.speed,
                camera_frame_bgr=cam_frame_bgr,
                dt=dt,
            )
            if enrich_gt and not pure_onnx and gt_raw:
                fx, uc = renderer.fx, renderer.cx
                for (u1, v1, u2, v2, cid, _obj_id, dist_m) in gt_raw:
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

            vehicle.target_steer = float(ctrl.steering_rad)
            vehicle.target_speed = float(ctrl.target_speed_mps)
            vehicle.emergency_brake = bool(ctrl.emergency_brake)

            prev_wall_col = int(vehicle.collision_count)
            vehicle.update(dt, track, obstacles=active_obstacles)
            wall_hit = int(vehicle.collision_count) > prev_wall_col
            obs_hit, obs_cooldown = _check_obstacle_collision(
                vehicle, obstacles, obs_cooldown, dt
            )
            if obs_hit:
                obstacle_collisions += 1

            sim_time += dt
            steps += 1
            distance_m += abs(vehicle.speed) * dt
            max_speed_mps = max(max_speed_mps, float(vehicle.speed))
            recorder.record_step(
                sim_time,
                vehicle.x,
                vehicle.y,
                vehicle.heading,
                vehicle.speed,
                obstacles,
                wall_hit=wall_hit,
                obs_hit=obs_hit,
            )

            if steps % snapshot_every == 1 or steps == 1:
                recorder.record_candidate_snapshot(
                    hud=hud,
                    frame_bgr=cam_frame_bgr,
                    ctrl=ctrl,
                    mode_name=env_name.upper(),
                    speed_mps=vehicle.speed,
                    infer_ms=float(getattr(brain.detector, "last_infer_ms", 0.0) or 0.0),
                    fps=1.0 / dt,
                    lidar_ranges=ranges,
                    bev_info=brain.last_bev_info,
                    cte_m=0.0,
                    lidar_fov_deg=270.0,
                    sim_time=sim_time,
                    x=vehicle.x,
                    y=vehicle.y,
                )

            curr_xy = (vehicle.x, vehicle.y)
            if _crossed_start_line(prev_xy, curr_xy, track.start_line) and sim_time - last_lap_ts > 5.0:
                lap_times.append(round(sim_time - last_lap_ts, 3))
                last_lap_ts = sim_time
                if len(lap_times) >= target_laps:
                    break
            prev_xy = curr_xy
    finally:
        brain.close()

    wall_col = int(vehicle.collision_count)
    total_col = wall_col + obstacle_collisions
    finished = len(lap_times) >= target_laps
    forward_ok = distance_m >= 45.0
    ok = bool(finished and total_col == 0 and forward_ok)
    metrics = {
        "env_name": env_name,
        "brain_label": "CoreRacingBrain (ROS2 Local Emulation)" if enrich_gt else "CoreRacingBrain + ONNX",
        "laps_completed": len(lap_times),
        "lap_times_sec": lap_times,
        "steps": steps,
        "distance_m": round(distance_m, 2),
        "sim_time_sec": round(sim_time, 3),
        "wall_time_sec": round(time.perf_counter() - t_wall0, 3),
        "average_speed_mps": round(distance_m / max(1e-6, sim_time), 3),
        "max_speed_mps": round(max_speed_mps, 3),
        "min_obs_clearance_m": round(min(recorder.obs_clearances) if recorder.obs_clearances else 0.0, 3),
        "min_wall_clearance_m": round(min(recorder.wall_clearances) if recorder.wall_clearances else 0.0, 3),
        "wall_collisions": wall_col,
        "obstacle_collisions": obstacle_collisions,
        "collisions": total_col,
        "finished": finished,
        "forward_ok": forward_ok,
        "ok": ok,
    }
    img_path = os.path.join(out_dir, f"{env_name}.png")
    _compose_diagnostic_sheet(env_name, metrics, track, obstacles, recorder, img_path)
    metrics["image_path"] = img_path
    return metrics


def _run_donkey_tcp_env(
    cfg: Dict[str, Any],
    hud: OpenCVHUD,
    quick: bool,
    out_dir: str,
) -> Dict[str, Any]:
    from donkey_online_client import DonkeyOnlineRaceClient, EmbeddedDonkeySimServer

    t_wall0 = time.perf_counter()
    free_port = _find_free_port()
    max_packets = 280 if quick else 1200

    server = EmbeddedDonkeySimServer(host="127.0.0.1", port=free_port, show_gui=False)
    server.start_in_background()
    client = DonkeyOnlineRaceClient(
        host="127.0.0.1",
        port=free_port,
        show_hud=False,
        steering_sign="ackermann",
    )
    client.viewer.enabled = False

    track = server.track
    obstacles = list(server.obstacles)
    recorder = _TrajectoryRecorder(track, server.vehicle.width)
    state_lock = threading.Lock()
    state: Dict[str, Any] = {
        "lap_times": [],
        "last_lap_ts": 0.0,
        "prev_xy": (server.vehicle.x, server.vehicle.y),
        "sim_time": 0.0,
        "distance_m": 0.0,
        "max_speed_mps": 0.0,
        "prev_wall_col": 0,
        "prev_obs_col": 0,
        "packet_idx": 0,
    }
    snapshot_every = max(8, max_packets // 16)

    orig_handle = client.handle_packet

    def wrapped_handle(pkt):
        ctrl = orig_handle(pkt)
        if ctrl is not None and server.use_full_sim:
            with state_lock:
                state["packet_idx"] += 1
                packet_idx = state["packet_idx"]
                vx, vy = float(server.vehicle.x), float(server.vehicle.y)
                vhdg, vspd = float(server.vehicle.heading), float(server.vehicle.speed)
                dt_step = 0.025
                state["sim_time"] += dt_step
                step_dist = math.hypot(vx - state["prev_xy"][0], vy - state["prev_xy"][1])
                state["distance_m"] += step_dist
                state["max_speed_mps"] = max(state["max_speed_mps"], abs(vspd))

                cur_wall_col = int(server.vehicle.collision_count)
                cur_obs_col = int(getattr(server, "obstacle_collisions", 0))
                wall_hit = cur_wall_col > state["prev_wall_col"]
                obs_hit = cur_obs_col > state["prev_obs_col"]
                state["prev_wall_col"] = cur_wall_col
                state["prev_obs_col"] = cur_obs_col

                recorder.record_step(
                    state["sim_time"], vx, vy, vhdg, vspd, obstacles, wall_hit=wall_hit, obs_hit=obs_hit
                )

                if packet_idx % snapshot_every == 1 or packet_idx == max_packets:
                    frame_bgr = client.decode_base64_image(pkt.get("image", ""))
                    lidar_clean = client._parse_lidar_ranges(pkt.get("lidar"))
                    recorder.record_candidate_snapshot(
                        hud=hud,
                        frame_bgr=frame_bgr,
                        ctrl=ctrl,
                        mode_name="DONKEYCAR TCP 9091",
                        speed_mps=vspd,
                        infer_ms=float(getattr(client.brain.detector, "last_infer_ms", 0.0) or 0.0),
                        fps=max(client.last_fps, 1.0 / dt_step),
                        lidar_ranges=np.array(lidar_clean, dtype=np.float32) if lidar_clean is not None else None,
                        bev_info=client.brain.last_bev_info,
                        cte_m=float(pkt.get("cte", 0.0) or 0.0),
                        lidar_fov_deg=180.0,
                        sim_time=state["sim_time"],
                        x=vx,
                        y=vy,
                    )

                curr_xy = (vx, vy)
                if _crossed_start_line(state["prev_xy"], curr_xy, track.start_line) and state["sim_time"] - state["last_lap_ts"] > 5.0:
                    state["lap_times"].append(round(state["sim_time"] - state["last_lap_ts"], 3))
                    state["last_lap_ts"] = state["sim_time"]
                state["prev_xy"] = curr_xy
        return ctrl

    client.handle_packet = wrapped_handle
    try:
        client.connect(auto_start_local_sim=False)
        client.run_loop(max_packets=max_packets)
    finally:
        client.close()
        server.stop()
        srv_thread = getattr(server, "thread", None)
        if srv_thread is not None and srv_thread.is_alive():
            srv_thread.join(timeout=2.0)

    with state_lock:
        lap_times = list(state["lap_times"])
        packet_idx = int(state["packet_idx"])
        distance_m = float(state["distance_m"])
        sim_time = float(state["sim_time"])
        max_speed_mps = float(state["max_speed_mps"])

    wall_col = int(server.vehicle.collision_count)
    obs_col = int(getattr(server, "obstacle_collisions", 0))
    total_col = wall_col + obs_col
    min_dist_req = 12.0 if quick else 35.0
    forward_ok = distance_m >= min_dist_req
    ok = bool(packet_idx >= max_packets // 2 and total_col == 0 and forward_ok)
    metrics = {
        "env_name": "donkey_tcp_9091",
        "brain_label": "EmbeddedDonkeySimServer + DonkeyOnlineRaceClient",
        "laps_completed": len(lap_times),
        "lap_times_sec": lap_times,
        "steps": packet_idx,
        "distance_m": round(distance_m, 2),
        "sim_time_sec": round(sim_time, 3),
        "wall_time_sec": round(time.perf_counter() - t_wall0, 3),
        "average_speed_mps": round(distance_m / max(1e-6, sim_time), 3),
        "max_speed_mps": round(max_speed_mps, 3),
        "min_obs_clearance_m": round(min(recorder.obs_clearances) if recorder.obs_clearances else 0.0, 3),
        "min_wall_clearance_m": round(min(recorder.wall_clearances) if recorder.wall_clearances else 0.0, 3),
        "wall_collisions": wall_col,
        "obstacle_collisions": obs_col,
        "collisions": total_col,
        "finished": forward_ok,
        "forward_ok": forward_ok,
        "ok": ok,
    }
    img_path = os.path.join(out_dir, "donkey_tcp_9091.png")
    _compose_diagnostic_sheet("donkey_tcp_9091", metrics, track, obstacles, recorder, img_path)
    metrics["image_path"] = img_path
    return metrics


class _QuietWSGIHandler(WSGIRequestHandler):
    def log_message(self, *args):
        pass


class _ThreadingWSGIServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


def _run_autodrive_socketio_env(
    cfg: Dict[str, Any],
    hud: OpenCVHUD,
    quick: bool,
    out_dir: str,
    realism: str = "ideal",
) -> Dict[str, Any]:
    import socketio
    from autodrive_direct_bridge import STEER_TOPIC, THROTTLE_TOPIC, AutoDriveDirectBridge
    from camera_3d_renderer import Camera3DRenderer

    t_wall0 = time.perf_counter()
    dt = 0.025
    max_frames = 220 if quick else 960

    realism_cfg, rng = _resolve_realism_bundle(cfg, realism)
    track = RaceTrack(cfg=cfg)
    vehicle = AckermannVehicle(x=3.5, y=2.2, heading=0.0, cfg=cfg, realism=realism_cfg)
    lidar = LiDAR2D(fov_deg=270.0, num_rays=1080, max_range=12.0, cfg=cfg, realism=realism_cfg)
    renderer = Camera3DRenderer(cfg=cfg)
    obstacles = spawn_default_race_obstacles(track)
    recorder = _TrajectoryRecorder(track, vehicle.width)

    sio_server = socketio.Server(
        async_mode="threading",
        cors_allowed_origins="*",
        ping_interval=1,
        ping_timeout=2,
        always_connect=True,
    )
    app = socketio.WSGIApp(sio_server)

    state = {
        "sim_time": 0.0,
        "distance_m": 0.0,
        "max_speed_mps": 0.0,
        "obs_collisions": 0,
        "obs_cooldown": 0.0,
        "last_lap_ts": 0.0,
        "lap_times": [],
        "prev_xy": (vehicle.x, vehicle.y),
        "steps": 0,
        "last_frame": None,
        "last_ranges": None,
    }
    state_lock = threading.Lock()
    snapshot_every = max(8, max_frames // 16)
    bridge_holder: Dict[str, Any] = {"bridge": None}

    def _emit_sensors(target_sid=None):
        ranges, _, _ = lidar.scan(
            vehicle.x,
            vehicle.y,
            vehicle.heading,
            track.wall_segments,
            obstacles,
            realism=realism_cfg,
            rng=rng,
        )
        frame_bgr, _ = renderer.render(
            vehicle.x,
            vehicle.y,
            vehicle.heading,
            track,
            obstacles,
            realism=realism_cfg,
            rng=rng,
            speed_mps=vehicle.speed,
            yaw_rate_rps=vehicle.yaw_rate_rps,
            pitch_offset_deg=vehicle.camera_pitch_offset_deg,
        )
        _, jpg_buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        b64_img = base64.b64encode(jpg_buf).decode("ascii")
        with state_lock:
            state["last_frame"] = frame_bgr
            state["last_ranges"] = ranges
        sio_server.emit("front_camera_image", b64_img, to=target_sid)
        sio_server.emit("lidar_range_array", [round(float(r), 3) for r in ranges], to=target_sid)
        sio_server.emit("speed", float(vehicle.speed), to=target_sid)
        sio_server.emit("ips", {"x": float(vehicle.x), "y": float(vehicle.y), "yaw": float(vehicle.heading)}, to=target_sid)

    @sio_server.on("connect")
    def on_connect(sid, environ):
        _emit_sensors(sid)

    @sio_server.on("control_command")
    def on_control(sid, payload):
        steer_norm = float(payload.get(STEER_TOPIC, 0.0))
        throttle_norm = float(payload.get(THROTTLE_TOPIC, 0.0))
        vehicle.target_steer = float(np.clip(steer_norm, -1.0, 1.0)) * vehicle.max_steer
        if throttle_norm <= -0.8:
            vehicle.emergency_brake = True
            vehicle.target_speed = 0.0
        elif throttle_norm < 0.0:
            vehicle.emergency_brake = False
            vehicle.target_speed = float(throttle_norm) * 3.0
        elif throttle_norm == 0.0:
            vehicle.emergency_brake = False
            vehicle.target_speed = 0.0
        else:
            vehicle.emergency_brake = False
            # CoreRacingBrain maps v_target / 6.5 * 0.50 -> throttle_norm
            vehicle.target_speed = float(min(6.5, max(0.0, throttle_norm * 13.0)))

        _update_obstacles(obstacles, dt, track, vehicle)

        with state_lock:
            prev_wall_col = int(vehicle.collision_count)
            vehicle.update(dt, track, obstacles=obstacles)
            wall_hit = int(vehicle.collision_count) > prev_wall_col
            obs_hit, state["obs_cooldown"] = _check_obstacle_collision(
                vehicle, obstacles, state["obs_cooldown"], dt
            )
            if obs_hit:
                state["obs_collisions"] += 1

            state["sim_time"] += dt
            state["steps"] += 1
            state["distance_m"] += abs(vehicle.speed) * dt
            state["max_speed_mps"] = max(state["max_speed_mps"], float(vehicle.speed))

            recorder.record_step(
                state["sim_time"],
                vehicle.x,
                vehicle.y,
                vehicle.heading,
                vehicle.speed,
                obstacles,
                wall_hit=wall_hit,
                obs_hit=obs_hit,
            )

            bridge_obj = bridge_holder.get("bridge")
            if bridge_obj is not None and (
                state["steps"] % snapshot_every == 2 or state["steps"] == max_frames
            ):
                ctrl = bridge_obj.last_ctrl
                if ctrl is not None:
                    snap_frame = state["last_frame"]
                    snap_ranges = state["last_ranges"]
                    recorder.record_candidate_snapshot(
                        hud=hud,
                        frame_bgr=snap_frame,
                        ctrl=ctrl,
                        mode_name="AUTODRIVE SOCKET.IO 4567",
                        speed_mps=vehicle.speed,
                        infer_ms=float(getattr(bridge_obj.brain.detector, "last_infer_ms", 0.0) or 0.0),
                        fps=1.0 / dt,
                        lidar_ranges=snap_ranges,
                        bev_info=bridge_obj.brain.last_bev_info,
                        cte_m=0.0,
                        lidar_fov_deg=270.0,
                        sim_time=state["sim_time"],
                        x=vehicle.x,
                        y=vehicle.y,
                    )

            curr_xy = (vehicle.x, vehicle.y)
            if _crossed_start_line(state["prev_xy"], curr_xy, track.start_line) and state["sim_time"] - state["last_lap_ts"] > 5.0:
                state["lap_times"].append(round(state["sim_time"] - state["last_lap_ts"], 3))
                state["last_lap_ts"] = state["sim_time"]
            state["prev_xy"] = curr_xy
            should_emit = state["steps"] < max_frames

        if should_emit:
            _emit_sensors(sid)

    port = _find_free_port()
    httpd = make_server(
        "127.0.0.1", port, app, server_class=_ThreadingWSGIServer, handler_class=_QuietWSGIHandler
    )
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    bridge = AutoDriveDirectBridge(
        host="127.0.0.1",
        port=port,
        show_hud=False,
        compute_hz=150.0,
        lidar_fov_deg=270.0,
        cfg=cfg,
    )
    bridge.brain.reset_launch_grace(2.2)
    bridge_holder["bridge"] = bridge

    try:
        bridge.connect(timeout_sec=5.0, transports=["polling"])
        bridge.run(max_frames=max_frames, timeout_sec=max(30.0, float(max_frames) * 0.5))
    finally:
        bridge.stop()
        httpd.shutdown()
        httpd.server_close()
        srv_thread.join(timeout=3.0)

    with state_lock:
        wall_col = int(vehicle.collision_count)
        obs_col = int(state["obs_collisions"])
        total_col = wall_col + obs_col
        min_dist_req = 12.0 if quick else 35.0
        forward_ok = state["distance_m"] >= min_dist_req
        ok = bool(state["steps"] >= max_frames // 2 and total_col == 0 and forward_ok)
        metrics = {
            "env_name": "autodrive_socketio_4567",
            "brain_label": "AutoDriveDirectBridge + Socket.IO Sim",
            "laps_completed": len(state["lap_times"]),
            "lap_times_sec": list(state["lap_times"]),
            "steps": state["steps"],
            "distance_m": round(state["distance_m"], 2),
            "sim_time_sec": round(state["sim_time"], 3),
            "wall_time_sec": round(time.perf_counter() - t_wall0, 3),
            "average_speed_mps": round(state["distance_m"] / max(1e-6, state["sim_time"]), 3),
            "max_speed_mps": round(state["max_speed_mps"], 3),
            "min_obs_clearance_m": round(min(recorder.obs_clearances) if recorder.obs_clearances else 0.0, 3),
            "min_wall_clearance_m": round(min(recorder.wall_clearances) if recorder.wall_clearances else 0.0, 3),
            "wall_collisions": wall_col,
            "obstacle_collisions": obs_col,
            "collisions": total_col,
            "finished": forward_ok,
            "forward_ok": forward_ok,
            "ok": ok,
        }
    img_path = os.path.join(out_dir, "autodrive_socketio_4567.png")
    _compose_diagnostic_sheet("autodrive_socketio_4567", metrics, track, obstacles, recorder, img_path)
    metrics["image_path"] = img_path
    return metrics


def run_visual_eval_suite(
    quick: bool = False,
    out_dir: Optional[str] = None,
    realism: str = "ideal",
    pure_onnx: bool = False,
) -> Dict[str, Any]:
    """Run all 6 visual racing environments, save 1920x1080 diagnostic PNGs, and return report."""
    realism_mode = str(realism or "ideal").strip().lower()
    if realism_mode not in ("ideal", "realistic"):
        raise ValueError(f"Unsupported realism '{realism}'. Must be 'ideal' or 'realistic'.")

    target_dir = os.path.abspath(out_dir or DEFAULT_OUT_DIR)
    os.makedirs(target_dir, exist_ok=True)
    cfg = load_config()
    hud = OpenCVHUD(enabled=False, width=1280, height=720)
    started = time.perf_counter()

    env_results: Dict[str, Dict[str, Any]] = {}
    images: Dict[str, str] = {}

    runners = (
        ("fusion_camera_onnx", lambda: _run_fusion_or_bev_env("fusion_camera_onnx", cfg, hud, quick, False, target_dir, realism=realism_mode, pure_onnx=bool(pure_onnx))),
        ("core_camera_onnx", lambda: _run_core_camera_or_ros2_env("core_camera_onnx", cfg, hud, quick, False, target_dir, realism=realism_mode, pure_onnx=bool(pure_onnx))),
        ("bev_white_line_onnx", lambda: _run_fusion_or_bev_env("bev_white_line_onnx", cfg, hud, quick, True, target_dir, realism=realism_mode, pure_onnx=bool(pure_onnx))),
        ("donkey_tcp_9091", lambda: _run_donkey_tcp_env(cfg, hud, quick, target_dir)),
        ("autodrive_socketio_4567", lambda: _run_autodrive_socketio_env(cfg, hud, quick, target_dir, realism=realism_mode)),
        ("ros2_emulation", lambda: _run_core_camera_or_ros2_env("ros2_emulation", cfg, hud, quick, True, target_dir, realism=realism_mode, pure_onnx=bool(pure_onnx))),
    )

    for name, fn in runners:
        res = fn()
        env_results[name] = res
        images[name] = res["image_path"]

    hud.close()
    overall_ok = all(
        bool(item.get("ok")) and int(item.get("collisions", -1)) == 0 and os.path.isfile(item.get("image_path", ""))
        for item in env_results.values()
    )
    return {
        "ok": overall_ok,
        "quick": bool(quick),
        "realism": realism_mode,
        "pure_onnx": bool(pure_onnx),
        "out_dir": target_dir,
        "duration_sec": round(time.perf_counter() - started, 3),
        "images": images,
        "environments": env_results,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    configure_windows_console_utf8()
    parser = argparse.ArgumentParser(description="Multi-environment visual evaluation suite")
    parser.add_argument("--quick", action="store_true", help="Run shorter laps/frames per environment")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Directory for 1920x1080 PNG sheets")
    parser.add_argument("--realism", choices=("ideal", "realistic"), default="ideal", help="Physics/sensor realism mode")
    parser.add_argument("--pure-onnx", action="store_true", help="Hide projected GT boxes and run pure ONNX inference")
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    parser.add_argument("--json-out", default=None, help="Write JSON report to file")
    args = parser.parse_args(argv)

    report = run_visual_eval_suite(
        quick=args.quick,
        out_dir=args.out_dir,
        realism=args.realism,
        pure_onnx=args.pure_onnx,
    )
    if args.json_out:
        out_abs = os.path.abspath(args.json_out)
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)
        with open(out_abs, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("=" * 84)
        print(f" VISUAL EVAL SUITE | ok={report['ok']} | quick={report['quick']} | {report['duration_sec']}s")
        print(f" Output Dir: {report['out_dir']}")
        print("-" * 84)
        for name, item in report["environments"].items():
            status = "PASS" if item["ok"] else "FAIL"
            print(
                f" [{status}] {name:<24s} dist={item['distance_m']:>6.2f}m "
                f"laps={item['laps_completed']} col={item['collisions']} "
                f"(W:{item['wall_collisions']},O:{item['obstacle_collisions']}) "
                f"wall_t={item['wall_time_sec']}s"
            )
        print("=" * 84)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
