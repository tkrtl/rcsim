#!/usr/bin/env python3
"""
Resmi F1TENTH Gym (f1tenth_gym v1.0.0) Native Windows 11 & AI Rakip Yarış Koşucusu.

Resmi F1 pistlerinde (Spielberg, Monza, Austin, Budapest vb.) 1080 ışınlı 270°
2B LiDAR verisiyle `CoreRacingBrain` otonom yarış çekirdeğini koşturur; isteğe bağlı
Pure-Pursuit AI rakiplerle kafa kafaya (head-to-head) geçiş senaryoları sunar.
"""

import argparse
from collections import deque
import inspect
import json
import math
import shutil
import sys
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from config import configure_windows_console_utf8, has_gui_display, load_config
from control_modules import (
    CBFSafetyFilter,
    DynamicTireLookupTable,
    MAPController,
    FrenetOvertakePlanner,
    FrenetRivalPredictor,
    GameTheoreticH2HPlanner,
    MinimumTimeRacelineOptimizer,
    OnlineFrictionEstimator,
    RacelineLQRController,
    RacelineMPCCController,
    SQPMPCCController,
    SectorILCSpeedAdapter,
)
from core.cpp_bridge import CppCBFSafetyFilter, CppDynamicSQPMPCC, is_cpp_core_available
from arenas.f1tenth import F1TenthBrain
from perception_tracker import LidarRivalTracker
from slam_graph import PoseGraphSLAM, align_trajectory_se2_ate
from slam_mapper import (
    OccupancyGridMapper,
    ParticleFilterLocalizer,
    _cyclic_smooth,
    optimize_raceline_and_speed,
)
from telemetry_recorder import TelemetryRecorder

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover - f1tenth_gym opsiyonel dış kurulum
    gym = None


def _supports_kwarg(fn: Any, kwarg_name: str) -> bool:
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


def compute_pure_pursuit_control(
    pose_x: float,
    pose_y: float,
    pose_theta: float,
    xs: np.ndarray,
    ys: np.ndarray,
    vxs: Optional[np.ndarray],
    wheelbase: float = 0.3302,
    lookahead_m: float = 1.15,
    s_min: float = -0.4189,
    s_max: float = 0.4189,
    max_speed: float = 4.6,
    scan: Optional[np.ndarray] = None,
    lateral_offset_m: float = 0.0,
    current_speed: float = 0.0,
    v_scale: float = 0.72,
) -> Tuple[float, float]:
    """AI rakip araçlar için pist merkez/yarış çizgisi üzerinde Pure-Pursuit kontrolü üretir."""
    n = len(xs)
    if n < 2:
        return 0.0, 2.0

    eff_lookahead = max(float(lookahead_m), 0.70 + 0.16 * max(0.0, float(current_speed)))

    dx_all = xs - pose_x
    dy_all = ys - pose_y
    d2 = dx_all * dx_all + dy_all * dy_all
    closest_idx = int(np.argmin(d2))

    target_idx = closest_idx
    min_d = math.sqrt(float(d2[closest_idx]))
    if min_d <= eff_lookahead:
        for offset in range(1, n):
            cand = (closest_idx + offset) % n
            if math.hypot(float(xs[cand] - pose_x), float(ys[cand] - pose_y)) >= eff_lookahead:
                target_idx = cand
                break

    tx_pt = float(xs[target_idx])
    ty_pt = float(ys[target_idx])
    eff_lat_off = float(lateral_offset_m)
    if abs(eff_lat_off) > 1e-4 and scan is not None and len(scan) > 20:
        m_scan = len(scan)
        left_slice = scan[int(0.62 * m_scan) : int(0.84 * m_scan)]
        right_slice = scan[int(0.16 * m_scan) : int(0.38 * m_scan)]
        side_slice = left_slice if eff_lat_off > 0.0 else right_slice
        if len(side_slice) > 0:
            side_clear = float(np.percentile(side_slice, 15))
            if not math.isfinite(side_clear):
                side_clear = 0.0
            if side_clear < 0.80:
                eff_lat_off *= max(0.0, min(1.0, side_clear / 0.80))

    if abs(eff_lat_off) > 1e-4:
        prev_i = (target_idx - 1) % n
        next_i = (target_idx + 1) % n
        seg_dx = float(xs[next_i] - xs[prev_i])
        seg_dy = float(ys[next_i] - ys[prev_i])
        seg_len = math.hypot(seg_dx, seg_dy)
        if seg_len > 1e-6:
            nx = -seg_dy / seg_len
            ny = seg_dx / seg_len
            tx_pt += nx * eff_lat_off
            ty_pt += ny * eff_lat_off

    gx = tx_pt - pose_x
    gy = ty_pt - pose_y
    cos_t = math.cos(pose_theta)
    sin_t = math.sin(pose_theta)
    local_x = cos_t * gx + sin_t * gy
    local_y = -sin_t * gx + cos_t * gy
    dist2 = max(1e-4, local_x * local_x + local_y * local_y)
    curvature = (2.0 * local_y) / dist2
    steer = float(np.clip(math.atan(wheelbase * curvature), s_min, s_max))

    if vxs is not None and len(vxs) == n:
        v_ref = float(vxs[target_idx])
        if n >= 20:
            v_preview_min = v_ref
            arc_dist = 0.0
            max_preview_steps = min(n - 1, 45)
            prev_px = float(xs[closest_idx])
            prev_py = float(ys[closest_idx])
            for offset in range(1, max_preview_steps + 1):
                p_idx = (closest_idx + offset) % n
                px = float(xs[p_idx])
                py = float(ys[p_idx])
                arc_dist += math.hypot(px - prev_px, py - prev_py)
                prev_px, prev_py = px, py
                v_cand = float(vxs[p_idx])
                if v_cand < v_preview_min:
                    v_preview_min = v_cand
                if arc_dist >= 4.0:
                    break
            v_ref = min(v_ref, v_preview_min)
        base_v = v_ref * float(v_scale)
    else:
        base_v = max_speed
    target_spd = min(max_speed, max(1.4, base_v) * math.exp(-0.9 * abs(steer)))

    if scan is not None and len(scan) > 20:
        m_scan = len(scan)
        mid = m_scan // 2
        span = max(3, m_scan // 16)
        front_min = float(np.min(scan[max(0, mid - span) : min(m_scan, mid + span + 1)]))
        v_front = math.sqrt(2.0 * 5.2 * max(0.05, front_min - 0.50))
        target_spd = min(target_spd, max(0.8, v_front))
        if front_min < 1.1:
            target_spd = min(target_spd, max(0.8, 1.5 * front_min))

        left_flank = scan[min(m_scan - 1, mid + span) : min(m_scan, mid + 4 * span)]
        right_flank = scan[max(0, mid - 4 * span) : max(1, mid - span)]
        left_min = float(np.min(left_flank)) if len(left_flank) > 0 else 10.0
        right_min = float(np.min(right_flank)) if len(right_flank) > 0 else 10.0
        nudge = 0.0
        if left_min < 0.42:
            nudge -= min(0.15, (0.42 - left_min) * 0.6)
        if right_min < 0.42:
            nudge += min(0.15, (0.42 - right_min) * 0.6)
        if abs(nudge) > 0.0:
            steer = float(np.clip(steer + nudge, s_min, s_max))

    return steer, target_spd


def _all_rivals_rel_xy(
    ego_x: float,
    ego_y: float,
    ego_theta: float,
    poses_x: np.ndarray,
    poses_y: np.ndarray,
    ego_idx: int = 0,
) -> List[Tuple[float, float]]:
    """Return all rival `(rel_x, rel_y)` coordinates in ego frame, sorted nearest-first."""
    if len(poses_x) <= 1:
        return []
    cos_t = math.cos(ego_theta)
    sin_t = math.sin(ego_theta)
    rivals: List[Tuple[float, float, float]] = []
    for idx in range(len(poses_x)):
        if idx == ego_idx:
            continue
        dx = float(poses_x[idx]) - ego_x
        dy = float(poses_y[idx]) - ego_y
        dist = math.hypot(dx, dy)
        rel_x = cos_t * dx + sin_t * dy
        rel_y = -sin_t * dx + cos_t * dy
        rivals.append((dist, rel_x, rel_y))
    rivals.sort(key=lambda item: item[0])
    return [(rx, ry) for _d, rx, ry in rivals]


def _mask_rivals_in_scan(
    scan: np.ndarray,
    scan_angles: np.ndarray,
    rivals_rel: List[Tuple[float, float]],
    half_width_m: float = 0.42,
    max_dist_m: float = 8.0,
) -> np.ndarray:
    """Mask LiDAR sectors occupied by any known/detected rival across the full 270 deg FOV."""
    if not rivals_rel or len(scan) == 0 or len(scan) != len(scan_angles):
        return scan
    masked: Optional[np.ndarray] = None
    for rx, ry in rivals_rel:
        opp_dist = math.hypot(float(rx), float(ry))
        if 0.15 < opp_dist < float(max_dist_m):
            if masked is None:
                masked = scan.copy()
            opp_ang = math.atan2(float(ry), float(rx))
            ang_diff = np.abs(((scan_angles - opp_ang + math.pi) % (2.0 * math.pi)) - math.pi)
            rival_sec = ang_diff < math.atan2(float(half_width_m), max(0.25, opp_dist))
            masked[rival_sec] = np.nan
    return masked if masked is not None else scan


def _all_rivals_state_rel(
    ego_x: float,
    ego_y: float,
    ego_theta: float,
    ego_vx: float,
    ego_vy: float,
    poses_x: np.ndarray,
    poses_y: np.ndarray,
    poses_theta: np.ndarray,
    vels_x: np.ndarray,
    vels_y: Optional[np.ndarray] = None,
    ego_idx: int = 0,
) -> List[Tuple[float, float, float, float]]:
    """Return rival ``(rel_x, rel_y, vx_rel, vy_rel)`` in ego frame, nearest-first."""
    if len(poses_x) <= 1:
        return []
    cos_t = math.cos(ego_theta)
    sin_t = math.sin(ego_theta)
    ego_vx_w = cos_t * float(ego_vx) - sin_t * float(ego_vy)
    ego_vy_w = sin_t * float(ego_vx) + cos_t * float(ego_vy)
    rivals: List[Tuple[float, float, float, float, float]] = []
    for idx in range(len(poses_x)):
        if idx == ego_idx:
            continue
        dx = float(poses_x[idx]) - ego_x
        dy = float(poses_y[idx]) - ego_y
        dist = math.hypot(dx, dy)
        rel_x = cos_t * dx + sin_t * dy
        rel_y = -sin_t * dx + cos_t * dy

        r_th = float(poses_theta[idx])
        r_vx = float(vels_x[idx])
        r_vy = float(vels_y[idx]) if vels_y is not None else 0.0
        r_vx_w = math.cos(r_th) * r_vx - math.sin(r_th) * r_vy
        r_vy_w = math.sin(r_th) * r_vx + math.cos(r_th) * r_vy
        dvx_w = r_vx_w - ego_vx_w
        dvy_w = r_vy_w - ego_vy_w
        vx_rel = cos_t * dvx_w + sin_t * dvy_w
        vy_rel = -sin_t * dvx_w + cos_t * dvy_w
        rivals.append((dist, rel_x, rel_y, vx_rel, vy_rel))
    rivals.sort(key=lambda item: item[0])
    return [(rx, ry, vxr, vyr) for _d, rx, ry, vxr, vyr in rivals]


def _nearest_rival_rel_xy(
    ego_x: float,
    ego_y: float,
    ego_theta: float,
    poses_x: np.ndarray,
    poses_y: np.ndarray,
    ego_idx: int = 0,
) -> Optional[Tuple[float, float]]:
    rivals = _all_rivals_rel_xy(ego_x, ego_y, ego_theta, poses_x, poses_y, ego_idx=ego_idx)
    return rivals[0] if rivals else None


def _ensure_f1tenth_map_compat(map_name: str) -> None:
    """
    api.f1tenth.org arşivleri `<Map>.yaml` adıyla açılır; `f1tenth_gym` v1.0.0 ise
    `<Map>_map.yaml` bekler. Eksikse yerel uyumluluk kopyası oluşturur.
    """
    try:
        from f1tenth_gym.envs.track.utils import find_track_dir
    except Exception:
        return
    try:
        track_dir = find_track_dir(map_name)
    except Exception:
        return
    expected_yaml = track_dir / f"{track_dir.stem}_map.yaml"
    if expected_yaml.exists():
        return
    for cand in (track_dir / f"{track_dir.stem}.yaml", track_dir / f"{map_name}.yaml"):
        if cand.exists():
            shutil.copyfile(str(cand), str(expected_yaml))
            return


def _resample_closed_loop(pts: np.ndarray, n_points: int) -> np.ndarray:
    """Resample a closed (M, 2) polyline uniformly by arc length to `n_points` points."""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] != 2:
        return arr

    closed = np.vstack([arr, arr[0:1]])
    ds = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    keep = np.concatenate([[True], ds[:-1] > 1e-4])
    cleaned = arr[keep] if int(np.sum(keep)) >= 4 else arr

    closed = np.vstack([cleaned, cleaned[0:1]])
    seg_ds = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg_ds)])
    total = float(s[-1])
    if total <= 1e-6:
        return cleaned

    s_new = np.linspace(0.0, total, int(n_points), endpoint=False)
    x_new = np.interp(s_new, s, closed[:, 0])
    y_new = np.interp(s_new, s, closed[:, 1])
    return np.column_stack([x_new, y_new])


def _probe_wall_distances(
    pts: np.ndarray,
    normals: np.ndarray,
    grid_mapper: OccupancyGridMapper,
    occ_threshold: float = 0.48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Probe left (+normal) and right (-normal) occupancy-grid wall distances from `pts`."""
    probs = grid_mapper.occupancy_probabilities()
    res_m = float(grid_mapper.resolution_m)
    step = 0.5 * res_m
    d_probe = np.arange(0.12, 3.6, step, dtype=np.float64)
    n = len(pts)
    dl_arr = np.full(n, np.nan, dtype=np.float64)
    dr_arr = np.full(n, np.nan, dtype=np.float64)
    cell_inward_guard = 0.85 * res_m

    for i in range(n):
        px, py = float(pts[i, 0]), float(pts[i, 1])
        nx, ny = float(normals[i, 0]), float(normals[i, 1])

        gx_l, gy_l = grid_mapper._world_to_grid_batch(px + d_probe * nx, py + d_probe * ny)
        inb_l = grid_mapper._in_bounds_mask(gx_l, gy_l)
        occ_l = np.zeros(len(d_probe), dtype=bool)
        occ_l[inb_l] = probs[gy_l[inb_l], gx_l[inb_l]] >= occ_threshold

        gx_r, gy_r = grid_mapper._world_to_grid_batch(px - d_probe * nx, py - d_probe * ny)
        inb_r = grid_mapper._in_bounds_mask(gx_r, gy_r)
        occ_r = np.zeros(len(d_probe), dtype=bool)
        occ_r[inb_r] = probs[gy_r[inb_r], gx_r[inb_r]] >= occ_threshold

        if np.any(occ_l):
            dl_arr[i] = max(0.30, float(d_probe[int(np.argmax(occ_l))]) - cell_inward_guard)
        if np.any(occ_r):
            dr_arr[i] = max(0.30, float(d_probe[int(np.argmax(occ_r))]) - cell_inward_guard)
    return dl_arr, dr_arr


def _extract_closed_centerline_and_widths(
    trajectory_xy: np.ndarray,
    grid_mapper: OccupancyGridMapper,
    max_points: int = 420,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """
    Build a smooth closed centerline, conservative half-width, and per-waypoint
    left/right wall clearance arrays measured directly from the final centerline.
    """
    raw = np.asarray(trajectory_xy, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] < 4 or raw.shape[1] != 2:
        raise ValueError("trajectory_xy must have shape (N, 2) with N >= 4")

    closed = np.vstack([raw, raw[0:1]])
    total_len = float(np.sum(np.linalg.norm(np.diff(closed, axis=0), axis=1)))
    n_points = max(32, min(int(max_points), int(round(max(total_len, 32.0) / 1.0))))
    pts = _resample_closed_loop(raw, n_points)

    tangents = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    t_norms = np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)
    normals = np.stack([-tangents[:, 1] / t_norms[:, 0], tangents[:, 0] / t_norms[:, 0]], axis=1)

    dl_raw, dr_raw = _probe_wall_distances(pts, normals, grid_mapper)
    centered = pts.copy()
    valid = np.isfinite(dl_raw) & np.isfinite(dr_raw)
    for i in np.flatnonzero(valid):
        total_w = float(dl_raw[i] + dr_raw[i])
        if 0.70 <= total_w <= 6.2:
            shift = float(np.clip(0.5 * (dl_raw[i] - dr_raw[i]), -0.85, 0.85))
            centered[i] = pts[i] + shift * normals[i]

    # Mild smoothing (2 passes) then re-center any corner where smoothing pulled the path toward a wall.
    cx = _cyclic_smooth(centered[:, 0], passes=2)
    cy = _cyclic_smooth(centered[:, 1], passes=2)
    centerline = _resample_closed_loop(np.column_stack([cx, cy]), n_points)

    for _ in range(2):
        cl_tan = np.roll(centerline, -1, axis=0) - np.roll(centerline, 1, axis=0)
        cl_norms = np.maximum(np.linalg.norm(cl_tan, axis=1, keepdims=True), 1e-9)
        cl_normals = np.stack([-cl_tan[:, 1] / cl_norms[:, 0], cl_tan[:, 0] / cl_norms[:, 0]], axis=1)
        left_chk, right_chk = _probe_wall_distances(centerline, cl_normals, grid_mapper)
        valid_chk = np.isfinite(left_chk) & np.isfinite(right_chk)
        corr = np.zeros(len(centerline), dtype=np.float64)
        for i in np.flatnonzero(valid_chk):
            tot = float(left_chk[i] + right_chk[i])
            if 0.70 <= tot <= 6.2:
                asy = 0.5 * float(left_chk[i] - right_chk[i])
                if min(float(left_chk[i]), float(right_chk[i])) < 0.70 or abs(asy) > 0.20:
                    corr[i] = float(np.clip(0.85 * asy, -0.55, 0.55))
        if np.max(np.abs(corr)) > 0.03:
            corr_sm = _cyclic_smooth(corr, passes=1)
            centerline = _resample_closed_loop(centerline + corr_sm[:, None] * cl_normals, n_points)
        else:
            break

    cl_tan = np.roll(centerline, -1, axis=0) - np.roll(centerline, 1, axis=0)
    cl_norms = np.maximum(np.linalg.norm(cl_tan, axis=1, keepdims=True), 1e-9)
    cl_normals = np.stack([-cl_tan[:, 1] / cl_norms[:, 0], cl_tan[:, 0] / cl_norms[:, 0]], axis=1)
    left_cl, right_cl = _probe_wall_distances(centerline, cl_normals, grid_mapper)

    valid_hw = np.isfinite(left_cl) & np.isfinite(right_cl)
    half_widths = 0.5 * (left_cl[valid_hw] + right_cl[valid_hw])
    half_widths = half_widths[(half_widths >= 0.40) & (half_widths <= 3.10)]
    half_width_m = float(np.percentile(half_widths, 15)) if len(half_widths) >= 12 else 1.10
    half_width_m = float(np.clip(half_width_m, 0.75, 2.50))

    left_fill = np.where(np.isfinite(left_cl), left_cl, half_width_m)
    right_fill = np.where(np.isfinite(right_cl), right_cl, half_width_m)
    # Conservative envelope: never inflate local wall clearance above actual probed distance
    left_hw = np.clip(np.minimum(left_fill, _cyclic_smooth(left_fill, passes=1)), 0.42, 2.80)
    right_hw = np.clip(np.minimum(right_fill, _cyclic_smooth(right_fill, passes=1)), 0.42, 2.80)
    return centerline, half_width_m, left_hw, right_hw


def _extract_closed_centerline_from_trajectory(
    trajectory_xy: np.ndarray,
    grid_mapper: OccupancyGridMapper,
    max_points: int = 260,
) -> Tuple[np.ndarray, float]:
    """
    Build a smooth closed centerline and conservative half-width estimate from
    Lap 1's recorded trajectory and the mapped occupancy grid walls.
    """
    centerline, half_width_m, _, _ = _extract_closed_centerline_and_widths(
        trajectory_xy, grid_mapper, max_points=max_points
    )
    return centerline, half_width_m


def _create_slam_mapper(unwrapped: Any, ego_x: float, ego_y: float) -> OccupancyGridMapper:
    """Create a sensor-only OccupancyGridMapper without peeking at ground-truth track maps."""
    _ = unwrapped
    return OccupancyGridMapper(
        resolution_m=0.15,
        width_m=160.0,
        height_m=160.0,
        origin_xy=(float(ego_x) - 80.0, float(ego_y) - 80.0),
    )


def _compute_raceline_pure_pursuit(
    pose_x: float,
    pose_y: float,
    pose_theta: float,
    raceline: np.ndarray,
    speeds: np.ndarray,
    wheelbase: float,
    lookahead_m: float,
    s_min: float,
    s_max: float,
    lateral_offset_m: float = 0.0,
) -> Tuple[float, float, int]:
    """Compute Pure-Pursuit steering and distance-based lookahead speed along a closed raceline."""
    n = len(raceline)
    if n < 2:
        return 0.0, 2.0, 0

    dx = raceline[:, 0] - float(pose_x)
    dy = raceline[:, 1] - float(pose_y)
    d2 = dx * dx + dy * dy
    closest_idx = int(np.argmin(d2))

    # Distance-based lookahead along cumulative closed-loop arc length
    gx = float(raceline[closest_idx, 0])
    gy = float(raceline[closest_idx, 1])
    target_idx = closest_idx
    accum_s = 0.0
    for offset in range(n):
        i0 = (closest_idx + offset) % n
        i1 = (closest_idx + offset + 1) % n
        seg_dx = float(raceline[i1, 0] - raceline[i0, 0])
        seg_dy = float(raceline[i1, 1] - raceline[i0, 1])
        seg_len = math.hypot(seg_dx, seg_dy)
        if accum_s + seg_len >= lookahead_m and seg_len > 1e-6:
            frac = max(0.0, min(1.0, (lookahead_m - accum_s) / seg_len))
            gx = float(raceline[i0, 0]) + frac * seg_dx
            gy = float(raceline[i0, 1]) + frac * seg_dy
            target_idx = i1
            break
        accum_s += seg_len
        gx = float(raceline[i1, 0])
        gy = float(raceline[i1, 1])
        target_idx = i1

    if abs(float(lateral_offset_m)) > 1e-4:
        p_prev = (target_idx - 1) % n
        p_next = (target_idx + 1) % n
        t_dx = float(raceline[p_next, 0] - raceline[p_prev, 0])
        t_dy = float(raceline[p_next, 1] - raceline[p_prev, 1])
        t_len = math.hypot(t_dx, t_dy)
        if t_len > 1e-6:
            gx += (-t_dy / t_len) * float(lateral_offset_m)
            gy += (t_dx / t_len) * float(lateral_offset_m)

    rel_gx = gx - float(pose_x)
    rel_gy = gy - float(pose_y)
    cos_t = math.cos(pose_theta)
    sin_t = math.sin(pose_theta)
    local_x = cos_t * rel_gx + sin_t * rel_gy
    local_y = -sin_t * rel_gx + cos_t * rel_gy
    dist2 = max(1e-4, local_x * local_x + local_y * local_y)
    curvature = (2.0 * local_y) / dist2
    steer = float(np.clip(math.atan(wheelbase * curvature), s_min, s_max))

    horizon = min(4, n)
    target_speed = float(min(speeds[(closest_idx + k) % n] for k in range(horizon)))
    return steer, target_speed, closest_idx


def run_f1tenth_race(
    map_name: str = "Spielberg",
    rivals: int = 0,
    target_laps: int = 2,
    max_steps: Optional[int] = None,
    max_speed: float = 6.5,
    headless: bool = False,
    seed: int = 42,
    verbose: bool = True,
    oracle_rival: bool = False,
    slam_racing: bool = False,
    record_telemetry: Optional[str] = None,
    controller: str = "lqr",
    frenet_overtake: bool = True,
    controller_params: Optional[Dict[str, Any]] = None,
    race_profile: str = "standard",
    adaptive_grip: bool = True,
    track_mu_override: Optional[float] = None,
    lidar_noise_std_m: float = 0.0,
    lidar_dropout_prob: float = 0.0,
    action_delay_steps: int = 0,
    rival_speed_scale: float = 0.68,
    use_icp_slam: bool = False,
    odom_v_noise_std: float = 0.0,
    odom_yaw_noise_std: float = 0.0,
    odom_yaw_bias_rps: float = 0.0,
    min_time_raceline: bool = False,
    use_ilc: bool = False,
    use_cbf: bool = False,
    h2h_game: bool = False,
    blocking_rivals: bool = False,
) -> Dict[str, Any]:
    """Resmi F1TENTH Gym ortamında yarış koşturur ve özet metrik sözlüğü döndürür."""
    ctrl_mode = str(controller).strip().lower()
    if ctrl_mode not in ("lqr", "map", "mpcc", "sqp_mpcc", "sqp_mpcc_cpp", "pure_pursuit"):
        raise ValueError(
            f"Unsupported controller '{controller}'; expected 'lqr', 'map', 'mpcc', 'sqp_mpcc', 'sqp_mpcc_cpp', or 'pure_pursuit'"
        )
    profile_mode = str(race_profile).strip().lower()
    if profile_mode not in ("standard", "championship"):
        raise ValueError(f"Unsupported race_profile '{race_profile}'; expected 'standard' or 'championship'")
    effective_max_steps = (
        max(12000, int(target_laps) * 9000) if max_steps is None else max(1, int(max_steps))
    )
    ctrl_params = dict(controller_params or {})

    if gym is None:
        raise RuntimeError("gymnasium kurulu değil. Kurulum: .\\.venv\\Scripts\\python.exe scripts\\install_official_sims.py --f1tenth")

    try:
        import f1tenth_gym  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "f1tenth_gym kurulu değil. Kurulum: .\\.venv\\Scripts\\python.exe scripts\\install_official_sims.py --f1tenth"
        ) from exc

    cfg = load_config()
    _ensure_f1tenth_map_compat(map_name)
    num_agents = 1 + max(0, int(rivals))
    use_gui = (not headless) and has_gui_display()
    render_mode = "human" if use_gui else None
    timestep = 0.01

    env = gym.make(
        "f1tenth_gym:f1tenth-v0",
        config={
            "map": map_name,
            "num_agents": num_agents,
            "timestep": timestep,
            "integrator": "rk4",
            "control_input": ["speed", "steering_angle"],
            "model": "st",
            "observation_config": {"type": "original"},
            "reset_config": {"type": "rl_random_static"},
            "seed": int(seed),
        },
        render_mode=render_mode,
    )

    unwrapped = env.unwrapped
    params = dict(getattr(unwrapped, "params", {}) or {})
    s_min = float(params.get("s_min", -0.4189))
    s_max = float(params.get("s_max", 0.4189))
    v_min = float(params.get("v_min", -5.0))
    v_max_env = float(params.get("v_max", 20.0))
    wheelbase = float(params.get("lf", 0.15875)) + float(params.get("lr", 0.17145))
    mu_env = float(params.get("mu", 1.0489))
    a_max_env = float(params.get("a_max", 9.51))
    v_switch_env = float(params.get("v_switch", 7.319))
    sv_max_env = float(params.get("sv_max", 3.2))

    # Optional hidden track grip override for Sim-to-Real / low-grip resilience testing;
    # deliberately applied ONLY to the simulator physics so controllers stay 100% zero-oracle.
    if track_mu_override is not None:
        mu_sim = max(0.25, float(track_mu_override))
        if hasattr(unwrapped, "params") and isinstance(unwrapped.params, dict):
            unwrapped.params["mu"] = mu_sim
        if hasattr(unwrapped, "sim"):
            if hasattr(unwrapped.sim, "params") and isinstance(unwrapped.sim.params, dict):
                unwrapped.sim.params["mu"] = mu_sim
            for ag in getattr(unwrapped.sim, "agents", ()) or ():
                if hasattr(ag, "params") and isinstance(ag.params, dict):
                    ag.params["mu"] = mu_sim

    fault_rng = (
        np.random.default_rng(int(seed) + 997)
        if (float(lidar_noise_std_m) > 0.0 or float(lidar_dropout_prob) > 0.0)
        else None
    )
    has_odom_noise = (
        float(odom_v_noise_std) > 0.0
        or float(odom_yaw_noise_std) > 0.0
        or abs(float(odom_yaw_bias_rps)) > 0.0
    )
    odom_rng = np.random.default_rng(int(seed) + 2027) if has_odom_noise else None
    icp_slam_active = bool(slam_racing and (use_icp_slam or has_odom_noise))
    delay_len = max(0, int(action_delay_steps))
    action_queue: Deque[Tuple[float, float]] = deque(maxlen=max(1, delay_len + 1))

    scan_sim = unwrapped.sim.agents[0].scan_simulator
    scan_fov_rad = float(getattr(scan_sim, "fov", 4.7))
    scan_max_range = float(getattr(scan_sim, "max_range", 30.0))

    # In championship SLAM mode, keep Lap-1 reactive exploration at safe speed <= 6.5 m/s
    # while unlocking full GGV velocity profile in Phase 2 (Lap 2+).
    brain_v_max = (
        min(6.5, float(max_speed), v_max_env)
        if (slam_racing and profile_mode == "championship")
        else min(float(max_speed), v_max_env)
    )
    brain = F1TenthBrain(
        v_max_mps=brain_v_max,
        max_steer_rad=abs(s_max),
        max_lidar_range_m=min(15.0, scan_max_range),
        wheelbase_m=wheelbase,
        async_inference=False,
        cfg=cfg,
    )
    lidar_rival_tracker = (
        None
        if oracle_rival
        else LidarRivalTracker(
            max_fov_deg=135.0,
            max_range_m=14.0 if profile_mode == "championship" else 9.0,
        )
    )
    supports_multi_rival = _supports_kwarg(brain.compute_lidar_camera_control, "opponents_rel_xy")
    supports_pf_ignore = _supports_kwarg(ParticleFilterLocalizer.update, "ignore_sectors")
    supports_asym_opt = _supports_kwarg(optimize_raceline_and_speed, "left_half_widths")
    supports_opt_solver = _supports_kwarg(optimize_raceline_and_speed, "solver")
    supports_opt_vswitch = _supports_kwarg(optimize_raceline_and_speed, "v_switch")
    supports_opt_metrics = _supports_kwarg(optimize_raceline_and_speed, "return_metrics")
    scan_angles: Optional[np.ndarray] = None

    track = getattr(unwrapped, "track", None)
    if use_gui and track is not None and getattr(track, "raceline", None) is not None:
        try:
            unwrapped.add_render_callback(track.raceline.render_waypoints)
        except Exception:
            pass

    line = None
    if track is not None:
        line = getattr(track, "raceline", None) or getattr(track, "centerline", None)
    rival_xs = np.asarray(line.xs, dtype=np.float32) if line is not None else np.zeros(0, dtype=np.float32)
    rival_ys = np.asarray(line.ys, dtype=np.float32) if line is not None else np.zeros(0, dtype=np.float32)
    rival_vxs = np.asarray(line.vxs, dtype=np.float32) if (line is not None and getattr(line, "vxs", None) is not None) else None

    obs, _info = env.reset(seed=int(seed))
    if use_gui:
        env.render()

    recorder: Optional[TelemetryRecorder] = TelemetryRecorder(record_telemetry) if record_telemetry else None
    grid_mapper: Optional[OccupancyGridMapper] = None
    pose_graph_slam: Optional[PoseGraphSLAM] = None
    gt_kf_xy: List[Tuple[float, float]] = []
    localizer: Optional[ParticleFilterLocalizer] = None
    opt_raceline: Optional[np.ndarray] = None
    opt_speeds: Optional[np.ndarray] = None
    slam_traj_xy: List[Tuple[float, float]] = []
    last_map_pose: Optional[Tuple[float, float, float]] = None
    last_traj_xy: Optional[Tuple[float, float]] = None
    phase2_active = False
    slam_opt_info: Optional[Dict[str, Any]] = None
    phase2_half_width_m = 1.15
    prev_steer_cmd = 0.0
    lqr_ctrl: Optional[RacelineLQRController] = None
    map_ctrl: Optional[MAPController] = None
    mpcc_ctrl: Optional[RacelineMPCCController] = None
    sqp_mpcc_ctrl: Optional[SQPMPCCController] = None
    sqp_mpcc_cpp_ctrl: Optional[CppDynamicSQPMPCC] = None
    frenet_planner: Optional[FrenetOvertakePlanner] = None
    rival_predictor: Optional[FrenetRivalPredictor] = (
        FrenetRivalPredictor(mu_rival=0.92 * mu_env, horizon=int(ctrl_params.get("horizon", 12)), dt_mpc=float(ctrl_params.get("dt_mpc", 0.05)))
        if (slam_racing and num_agents > 1)
        else None
    )
    ilc_adapter: Optional[SectorILCSpeedAdapter] = (
        SectorILCSpeedAdapter(num_sectors=int(ctrl_params.get("ilc_sectors", 12)))
        if (slam_racing and use_ilc)
        else None
    )
    h2h_game_planner: Optional[GameTheoreticH2HPlanner] = (
        GameTheoreticH2HPlanner()
        if (slam_racing and num_agents > 1 and h2h_game)
        else None
    )
    rival_block_offsets = [0.0 for _ in range(num_agents)]
    cbf_ctrl: Any = None
    if slam_racing and use_cbf:
        cbf_kw = {
            "wheelbase_m": wheelbase,
            "car_width_m": float(params.get("width", 0.31)),
            "car_length_m": float(params.get("length", 0.58)),
            "safety_margin_m": 0.08,
            "a_max": a_max_env,
            "a_brake": max(a_max_env, 9.5),
        }
        cbf_ctrl = CppCBFSafetyFilter(**cbf_kw) if is_cpp_core_available() else CBFSafetyFilter(**cbf_kw)
    opt_left_hw: Optional[np.ndarray] = None
    opt_right_hw: Optional[np.ndarray] = None
    min_time_info: Optional[Dict[str, Any]] = None
    if slam_racing:
        if icp_slam_active:
            grid_mapper = _create_slam_mapper(unwrapped, 0.0, 0.0)
            pose_graph_slam = PoseGraphSLAM(grid_mapper, init_pose=(0.0, 0.0, 0.0))
        else:
            grid_mapper = _create_slam_mapper(unwrapped, float(obs["poses_x"][0]), float(obs["poses_y"][0]))
        if ctrl_mode == "lqr":
            lqr_allowed_keys = {
                "q_ey",
                "q_epsi",
                "r_steer",
                "n_dare_iters",
                "mu_lat",
                "preview_base_m",
                "preview_speed_gain",
                "preview_max_m",
                "speed_scale",
                "v_min_ctrl",
                "err_speed_damp_ey",
                "err_speed_damp_epsi",
                "max_lat_accel_mps2",
            }
            lqr_kwargs = {k: v for k, v in ctrl_params.items() if k in lqr_allowed_keys}
            lqr_ctrl = RacelineLQRController(**lqr_kwargs)
        elif ctrl_mode == "sqp_mpcc_cpp":
            if is_cpp_core_available():
                cpp_sqp_keys = {
                    "horizon",
                    "dt_mpc",
                    "q_ey",
                    "q_epsi",
                    "q_v",
                    "q_beta",
                    "r_ddelta",
                    "r_ax",
                    "w_bound",
                    "w_rival",
                    "margin_m",
                    "sqp_iters",
                }
                cpp_sqp_kwargs = {k: v for k, v in ctrl_params.items() if k in cpp_sqp_keys}
                sqp_mpcc_cpp_ctrl = CppDynamicSQPMPCC(
                    params=brain.params,
                    mu_nom=mu_env,
                    sv_max=sv_max_env,
                    a_max=a_max_env,
                    a_brake=max(a_max_env, 9.5),
                    lf=float(params.get("lf", 0.15875)),
                    lr=float(params.get("lr", 0.17145)),
                    mass=float(params.get("m", 3.74)),
                    Iz=float(params.get("I", 0.04712)),
                    C_Sf=float(params.get("C_Sf", 4.718)),
                    C_Sr=float(params.get("C_Sr", 5.4562)),
                    **cpp_sqp_kwargs,
                )
            else:
                sqp_mpcc_ctrl = SQPMPCCController(
                    mu_nom=mu_env,
                    sv_max=sv_max_env,
                    a_max=a_max_env,
                    a_brake=max(a_max_env, 9.5),
                    lf=float(params.get("lf", 0.15875)),
                    lr=float(params.get("lr", 0.17145)),
                    mass=float(params.get("m", 3.74)),
                    Iz=float(params.get("I", 0.04712)),
                    C_Sf=float(params.get("C_Sf", 4.718)),
                    C_Sr=float(params.get("C_Sr", 5.4562)),
                    tire_model="linear",
                )
        elif ctrl_mode == "sqp_mpcc":
            sqp_allowed_keys = {
                "horizon",
                "dt_mpc",
                "q_ey",
                "q_epsi",
                "q_v",
                "q_delta",
                "r_steer_rate",
                "r_accel",
                "w_slack",
                "w_slack_lin",
                "car_margin_m",
                "speed_scale",
                "v_min_ctrl",
                "rival_margin_lon_m",
                "rival_margin_lat_m",
                "max_iter",
            }
            sqp_kwargs = {k: v for k, v in ctrl_params.items() if k in sqp_allowed_keys}
            sqp_mpcc_ctrl = SQPMPCCController(
                mu_nom=mu_env,
                sv_max=sv_max_env,
                a_max=a_max_env,
                a_brake=max(a_max_env, 9.5),
                lf=float(params.get("lf", 0.15875)),
                lr=float(params.get("lr", 0.17145)),
                mass=float(params.get("m", 3.74)),
                Iz=float(params.get("I", 0.04712)),
                C_Sf=float(params.get("C_Sf", 4.718)),
                C_Sr=float(params.get("C_Sr", 5.4562)),
                tire_model="linear",
                **sqp_kwargs,
            )
        elif ctrl_mode == "mpcc":
            mpcc_allowed_keys = {
                "horizon",
                "dt_mpc",
                "q_contour",
                "q_lag",
                "q_heading",
                "q_progress",
                "r_steer_rate",
                "r_accel",
                "w_boundary",
                "w_friction",
                "w_rival",
                "k_us",
                "car_margin_m",
                "speed_scale",
                "v_min_ctrl",
                "q_beta",
                "p_long",
                "p_ellipse",
                "alpha_max_rad",
                "w_alpha",
                "vx_blend_min",
                "vx_blend_max",
                "horizon_dt_growth",
                "tire_model",
            }
            mpcc_kwargs = {k: v for k, v in ctrl_params.items() if k in mpcc_allowed_keys}
            mpcc_kwargs.setdefault("tire_model", "linear")
            mpcc_ctrl = RacelineMPCCController(
                mu_nom=mu_env,
                sv_max=sv_max_env,
                a_max=a_max_env,
                a_brake=max(a_max_env, 9.5),
                lf=float(params.get("lf", 0.15875)),
                lr=float(params.get("lr", 0.17145)),
                mass=float(params.get("m", 3.74)),
                Iz=float(params.get("I", 0.04712)),
                C_Sf=float(params.get("C_Sf", 4.718)),
                C_Sr=float(params.get("C_Sr", 5.4562)),
                **mpcc_kwargs,
            )
        elif ctrl_mode == "map":
            tire_lut = DynamicTireLookupTable(
                mu=mu_env,
                C_Sf=float(params.get("C_Sf", 4.718)),
                C_Sr=float(params.get("C_Sr", 5.4562)),
                lf=float(params.get("lf", 0.15875)),
                lr=float(params.get("lr", 0.17145)),
                m=float(params.get("m", 3.74)),
                I=float(params.get("I", 0.04712)),
                s_max=max(abs(s_min), abs(s_max)),
                tire_model="linear",
            )
            map_allowed_keys = {
                "l1_base_m",
                "l1_speed_gain",
                "l1_min_m",
                "l1_max_m",
                "kappa_ff_blend",
                "speed_scale",
                "v_min_ctrl",
                "brake_preview_base_m",
                "brake_preview_gain",
                "brake_preview_max_m",
                "err_speed_deadzone_m",
                "err_speed_damp",
                "min_target_speed_mps",
                "sideslip_ff_gain",
                "epsi_damp_gain",
                "yaw_rate_damp_gain",
            }
            map_kwargs = {k: v for k, v in ctrl_params.items() if k in map_allowed_keys}
            # Linear-ST dynamic model under-predicts sideslip damping on entry transients;
            # disable feedforward beta_ss shift and enable active yaw/heading damping.
            map_kwargs.setdefault("sideslip_ff_gain", 0.35)
            if profile_mode == "championship":
                map_kwargs.setdefault("l1_base_m", 0.68)
                map_kwargs.setdefault("l1_speed_gain", 0.14)
                map_kwargs.setdefault("brake_preview_base_m", 0.50)
                map_kwargs.setdefault("brake_preview_gain", 0.09)
                map_kwargs.setdefault("brake_preview_max_m", 2.85)
                map_kwargs.setdefault("epsi_damp_gain", 0.05)
                map_kwargs.setdefault("yaw_rate_damp_gain", 0.03)
            map_ctrl = MAPController(tire_lut=tire_lut, **map_kwargs)
        if frenet_overtake:
            if profile_mode == "championship":
                frenet_planner = FrenetOvertakePlanner(
                    s_horizon_m=8.5,
                    max_offset_slew_m=0.032,
                    rival_safe_dist_m=0.78,
                    rival_buffer_dist_m=1.60,
                )
            else:
                frenet_planner = FrenetOvertakePlanner(s_horizon_m=5.5)

    friction_est: Optional[OnlineFrictionEstimator] = (
        OnlineFrictionEstimator(
            mu_nom=mu_env,
            C_Sf=float(params.get("C_Sf", 4.718)),
            C_Sr=float(params.get("C_Sr", 5.4562)),
            lf=float(params.get("lf", 0.15875)),
            lr=float(params.get("lr", 0.17145)),
            m=float(params.get("m", 3.74)),
        )
        if (slam_racing and adaptive_grip)
        else None
    )

    t_wall0 = time.perf_counter()
    steps = 0
    sim_time = 0.0
    ego_collisions = 0
    ego_laps = 0
    prev_lap_time = 0.0
    lap_durations: List[float] = []
    speeds: List[float] = []
    last_log_step = 0

    try:
        while steps < effective_max_steps:
            scans = obs["scans"]
            poses_x = obs["poses_x"]
            poses_y = obs["poses_y"]
            poses_theta = obs["poses_theta"]
            vels_x = obs["linear_vels_x"]
            vels_y = obs.get("linear_vels_y", None)

            ego_x = float(poses_x[0])
            ego_y = float(poses_y[0])
            ego_theta = float(poses_theta[0])
            ego_scan = np.asarray(scans[0], dtype=np.float32)
            ego_speed = float(vels_x[0])
            ego_vy = float(vels_y[0]) if vels_y is not None else 0.0
            ego_yaw_rate = float(obs["ang_vels_z"][0]) if "ang_vels_z" in obs else 0.0
            if odom_rng is not None:
                odom_v = ego_speed + float(odom_rng.normal(0.0, float(odom_v_noise_std)))
                odom_yr = (
                    ego_yaw_rate
                    + float(odom_yaw_bias_rps)
                    + float(odom_rng.normal(0.0, float(odom_yaw_noise_std)))
                )
            else:
                odom_v = ego_speed
                odom_yr = ego_yaw_rate
            speeds.append(ego_speed)

            if scan_angles is None or len(scan_angles) != len(ego_scan):
                scan_angles = np.linspace(
                    -0.5 * scan_fov_rad, 0.5 * scan_fov_rad, len(ego_scan), dtype=np.float32
                )

            if fault_rng is not None:
                ego_scan = ego_scan.copy()
                if float(lidar_noise_std_m) > 0.0:
                    ego_scan += fault_rng.normal(0.0, float(lidar_noise_std_m), size=ego_scan.shape).astype(np.float32)
                    ego_scan = np.clip(ego_scan, 0.05, float(scan_max_range))
                if float(lidar_dropout_prob) > 0.0:
                    drop = fault_rng.random(ego_scan.shape) < float(lidar_dropout_prob)
                    ego_scan[drop] = float(scan_max_range)

            if ego_scan.size >= 3:
                a_s = ego_scan[:-2]
                b_s = ego_scan[1:-1]
                c_s = ego_scan[2:]
                med_s = np.maximum(np.minimum(a_s, b_s), np.minimum(np.maximum(a_s, b_s), c_s))
                ego_scan = ego_scan.copy()
                ego_scan[1:-1] = med_s

            if oracle_rival:
                rivals_rel_state = _all_rivals_state_rel(
                    ego_x,
                    ego_y,
                    ego_theta,
                    ego_speed,
                    ego_vy,
                    poses_x,
                    poses_y,
                    poses_theta,
                    vels_x,
                    vels_y=vels_y,
                    ego_idx=0,
                )
                rivals_rel = [(rx, ry) for rx, ry, _vx, _vy in rivals_rel_state]
                opp_rel = rivals_rel[0] if rivals_rel else None
            else:
                opp_rel = lidar_rival_tracker.update(
                    ego_scan,
                    scan_angles,
                    current_speed_mps=ego_speed,
                    yaw_rate_rad_s=ego_yaw_rate,
                    dt=timestep,
                )
                rivals_rel_state = [
                    (float(t.x[0]), float(t.x[1]), float(t.x[2]) - ego_speed, float(t.x[3]) - ego_vy)
                    for t in getattr(lidar_rival_tracker, "_tracks", [])
                    if t.hits >= lidar_rival_tracker.min_hits and float(t.x[0]) > -0.25
                ]
                if opp_rel is not None and not rivals_rel_state:
                    rivals_rel_state = [(float(opp_rel[0]), float(opp_rel[1]), 0.0, 0.0)]
                rivals_rel = [(rx, ry) for rx, ry, _vx, _vy in rivals_rel_state]

            if slam_racing and not phase2_active and grid_mapper is not None:
                map_range_m = min(15.0, scan_max_range)
                if pose_graph_slam is not None:
                    map_scan = _mask_rivals_in_scan(
                        ego_scan,
                        scan_angles,
                        rivals_rel,
                        half_width_m=0.42,
                        max_dist_m=8.0,
                    )
                    prev_kf_count = len(pose_graph_slam.nodes)
                    pose_graph_slam.step(
                        odom_v,
                        odom_yr,
                        timestep,
                        map_scan,
                        scan_angles,
                        max_range_m=map_range_m,
                    )
                    if len(pose_graph_slam.nodes) > prev_kf_count:
                        gt_kf_xy.append((ego_x, ego_y))
                else:
                    if (
                        last_map_pose is None
                        or math.hypot(ego_x - last_map_pose[0], ego_y - last_map_pose[1]) >= 0.18
                        or abs(((ego_theta - last_map_pose[2] + math.pi) % (2.0 * math.pi)) - math.pi) >= 0.08
                    ):
                        if hasattr(grid_mapper, "ensure_bounds"):
                            grid_mapper.ensure_bounds(
                                ego_x - map_range_m - 2.0,
                                ego_y - map_range_m - 2.0,
                                ego_x + map_range_m + 2.0,
                                ego_y + map_range_m + 2.0,
                            )
                        map_scan = _mask_rivals_in_scan(
                            ego_scan,
                            scan_angles,
                            rivals_rel,
                            half_width_m=0.42,
                            max_dist_m=8.0,
                        )
                        grid_mapper.update_scan(
                            ego_x,
                            ego_y,
                            ego_theta,
                            map_scan,
                            scan_angles,
                            max_range_m=map_range_m,
                        )
                        last_map_pose = (ego_x, ego_y, ego_theta)

                    if last_traj_xy is None or math.hypot(ego_x - last_traj_xy[0], ego_y - last_traj_xy[1]) >= 0.25:
                        slam_traj_xy.append((ego_x, ego_y))
                        last_traj_xy = (ego_x, ego_y)

            brain_kwargs: Dict[str, Any] = {
                "ranges": ego_scan,
                "angle_min": -0.5 * scan_fov_rad,
                "angle_max": 0.5 * scan_fov_rad,
                "current_speed_mps": ego_speed,
                "camera_frame_bgr": None,
                "opponent_rel_xy": opp_rel,
                "dt": timestep,
                "yaw_rate_rad_s": odom_yr if icp_slam_active else ego_yaw_rate,
                "odom_pose": (ego_x, ego_y, ego_theta),
                "applied_steer_rad": prev_steer_cmd,
            }
            if supports_multi_rival:
                brain_kwargs["opponents_rel_xy"] = rivals_rel
            ctrl = brain.compute_lidar_camera_control(**brain_kwargs)

            steer_cmd = float(np.clip(ctrl.steering_rad, s_min, s_max))
            speed_cmd = float(np.clip(ctrl.target_speed_mps, max(-1.5, v_min), min(max_speed, v_max_env)))
            status_str = ctrl.status_text
            loc_pose: Optional[Tuple[float, float, float]] = None

            if (
                slam_racing
                and phase2_active
                and localizer is not None
                and opt_raceline is not None
                and opt_speeds is not None
            ):
                pf_noise_xy = (
                    max(0.01, 0.5 * float(odom_v_noise_std) * timestep + 0.015)
                    if has_odom_noise
                    else 0.01
                )
                pf_noise_th = (
                    max(0.008, (float(odom_yaw_noise_std) + abs(float(odom_yaw_bias_rps))) * timestep * 2.5 + 0.012)
                    if has_odom_noise
                    else 0.008
                )
                localizer.predict(
                    v_mps=odom_v if icp_slam_active else ego_speed,
                    yaw_rate_rad_s=odom_yr if icp_slam_active else ego_yaw_rate,
                    dt=timestep,
                    pos_noise_xy=pf_noise_xy,
                    pos_noise_theta=pf_noise_th,
                )
                pf_update_interval = 1 if (profile_mode == "championship" or ego_speed > 6.5) else 2
                pf_subsample = 16 if profile_mode == "championship" else 18
                if (steps % pf_update_interval) == 0:
                    pf_scan = _mask_rivals_in_scan(
                        ego_scan, scan_angles, rivals_rel, half_width_m=0.42, max_dist_m=8.0
                    )
                    if supports_pf_ignore and rivals_rel:
                        ignore_mask = np.isnan(pf_scan) & ~np.isnan(ego_scan)
                        localizer.update(
                            ego_scan,
                            scan_angles,
                            max_range_m=min(15.0, scan_max_range),
                            subsample=pf_subsample,
                            ignore_sectors=ignore_mask,
                        )
                    else:
                        localizer.update(
                            pf_scan,
                            scan_angles,
                            max_range_m=min(15.0, scan_max_range),
                            subsample=pf_subsample,
                        )
                loc_x, loc_y, loc_theta = localizer.estimate_pose()
                loc_pose = (loc_x, loc_y, loc_theta)

                rival_lat_offset = 0.0
                overtake_speed_scale = 1.0
                rival_pass_cap = float("inf")
                close_rival = False
                if frenet_planner is not None and rivals_rel_state:
                    rival_lat_offset, overtake_speed_scale, frenet_dbg = frenet_planner.plan(
                        ego_x=loc_x,
                        ego_y=loc_y,
                        ego_theta=loc_theta,
                        ego_speed=ego_speed,
                        raceline=opt_raceline,
                        scan=ego_scan,
                        scan_angles=scan_angles,
                        rivals=rivals_rel_state,
                        half_width_m=phase2_half_width_m,
                        dt=timestep,
                    )
                    if h2h_game_planner is not None:
                        d2_g = (opt_raceline[:, 0] - loc_x) ** 2 + (opt_raceline[:, 1] - loc_y) ** 2
                        idx_g = int(np.argmin(d2_g))
                        i_prev = (idx_g - 2) % len(opt_raceline)
                        i_next = (idx_g + 4) % len(opt_raceline)
                        v1_g = opt_raceline[idx_g] - opt_raceline[i_prev]
                        v2_g = opt_raceline[i_next] - opt_raceline[idx_g]
                        cross_g = float(v1_g[0] * v2_g[1] - v1_g[1] * v2_g[0])
                        den_g = max(1e-4, float(np.linalg.norm(v1_g) * np.linalg.norm(v2_g) * max(0.1, np.linalg.norm(v1_g + v2_g))))
                        kap_g = float(np.clip(2.0 * cross_g / den_g, -1.5, 1.5))
                        g_off, g_vscale, _g_man, _g_dbg = h2h_game_planner.plan(
                            ego_ey=0.0,
                            ego_speed_mps=ego_speed,
                            rivals_rel=rivals_rel_state,
                            half_width_m=phase2_half_width_m,
                            kappa_ahead=kap_g,
                            dt=timestep,
                        )
                        # Blend strategic game offset smoothly when rival is ahead (Frenet stays active safety guard)
                        if _g_man != "HOLD_LINE" and _g_dbg.get("min_ell", 99.0) >= 0.95:
                            rival_lat_offset = float(np.clip(0.55 * rival_lat_offset + 0.45 * g_off, -max(0.0, phase2_half_width_m - 0.36), max(0.0, phase2_half_width_m - 0.36)))
                            overtake_speed_scale = min(overtake_speed_scale, g_vscale)
                    min_pred_r = float(frenet_dbg.get("min_rival_dist", float("inf")))
                    for rx, ry, vxr, _vyr in rivals_rel_state:
                        dist_r = math.hypot(rx, ry)
                        if rx > 0.20 and abs(ry) < 0.42 and dist_r < 0.60:
                            close_rival = True
                            break
                        genuinely_ahead = (rx > 0.55) or (rx > 0.15 and abs(ry) < 0.48)
                        if genuinely_ahead and rx < 13.5 and (abs(ry) < 1.25 or min_pred_r < 1.05):
                            if ego_speed > 6.5 or (abs(ry) < 0.75 and dist_r < 5.0):
                                rival_vx_est = max(
                                    2.0 if rival_speed_scale > 0.75 else 1.2,
                                    ego_speed + float(vxr),
                                )
                                decel_pass = 4.2 if profile_mode == "championship" else 3.8
                                gap_margin = 1.65 if profile_mode == "championship" else 0.90
                                v_gap = rival_vx_est + math.sqrt(2.0 * decel_pass * max(0.0, dist_r - gap_margin))
                                if dist_r < 1.15 and min_pred_r < 0.55 and rx > 0.0:
                                    v_gap = min(v_gap, max(0.8, 0.75 * rival_vx_est))
                                rival_pass_cap = min(rival_pass_cap, v_gap)
                else:
                    max_lat_avoid = max(0.0, phase2_half_width_m - 0.42)
                    for rx, ry in rivals_rel:
                        dist_r = math.hypot(rx, ry)
                        if rx > -0.40 and dist_r < 1.85:
                            close_rival = True
                            break
                        if 0.0 < rx < 5.0 and abs(ry) < 1.2:
                            shift_mag = min(0.55, max_lat_avoid)
                            rival_lat_offset = -shift_mag if ry >= 0.0 else shift_mag
                            break

                mu_hat_live = friction_est.mu_hat if friction_est is not None else None
                if mu_hat_live is not None and hasattr(brain.ekf, "set_mu_est"):
                    brain.ekf.set_mu_est(mu_hat_live)
                rivals_for_ctrl = rivals_rel_state
                if rival_predictor is not None and rivals_rel_state:
                    rivals_for_ctrl = rival_predictor.predict_ego_relative(
                        rivals_rel_state,
                        ego_speed_mps=ego_speed,
                        half_width_m=phase2_half_width_m,
                    )
                if ctrl_mode == "sqp_mpcc_cpp" and sqp_mpcc_cpp_ctrl is not None:
                    ekf_st = brain.ekf.state()
                    rl_steer, rl_speed, _ = sqp_mpcc_cpp_ctrl.compute_control(
                        pose_x=loc_x,
                        pose_y=loc_y,
                        pose_theta=loc_theta,
                        speed_mps=ego_speed,
                        raceline=opt_raceline,
                        speeds=opt_speeds,
                        wheelbase=wheelbase,
                        s_min=s_min,
                        s_max=s_max,
                        lateral_offset_m=rival_lat_offset,
                        dt=timestep,
                        yaw_rate_rad_s=ego_yaw_rate,
                        mu_est=mu_hat_live,
                        half_width_m=phase2_half_width_m,
                        rivals=rivals_for_ctrl,
                        left_half_widths=opt_left_hw,
                        right_half_widths=opt_right_hw,
                        vy_mps=float(getattr(ekf_st, "vy", 0.0)),
                        last_steer_rad=prev_steer_cmd,
                    )
                elif ctrl_mode == "sqp_mpcc" and sqp_mpcc_ctrl is not None:
                    rl_steer, rl_speed, _ = sqp_mpcc_ctrl.compute_control(
                        pose_x=loc_x,
                        pose_y=loc_y,
                        pose_theta=loc_theta,
                        speed_mps=ego_speed,
                        raceline=opt_raceline,
                        speeds=opt_speeds,
                        wheelbase=wheelbase,
                        s_min=s_min,
                        s_max=s_max,
                        lateral_offset_m=rival_lat_offset,
                        dt=timestep,
                        yaw_rate_rad_s=ego_yaw_rate,
                        mu_est=mu_hat_live,
                        half_width_m=phase2_half_width_m,
                        rivals=rivals_for_ctrl,
                    )
                elif ctrl_mode == "mpcc" and mpcc_ctrl is not None:
                    rl_steer, rl_speed, _ = mpcc_ctrl.compute_control(
                        pose_x=loc_x,
                        pose_y=loc_y,
                        pose_theta=loc_theta,
                        speed_mps=ego_speed,
                        raceline=opt_raceline,
                        speeds=opt_speeds,
                        wheelbase=wheelbase,
                        s_min=s_min,
                        s_max=s_max,
                        lateral_offset_m=rival_lat_offset,
                        dt=timestep,
                        yaw_rate_rad_s=ego_yaw_rate,
                        mu_est=mu_hat_live,
                        half_width_m=phase2_half_width_m,
                        rivals=rivals_rel_state,
                    )
                elif ctrl_mode == "map" and map_ctrl is not None:
                    rl_steer, rl_speed, _ = map_ctrl.compute_control(
                        pose_x=loc_x,
                        pose_y=loc_y,
                        pose_theta=loc_theta,
                        speed_mps=ego_speed,
                        raceline=opt_raceline,
                        speeds=opt_speeds,
                        wheelbase=wheelbase,
                        s_min=s_min,
                        s_max=s_max,
                        lateral_offset_m=rival_lat_offset,
                        dt=timestep,
                        yaw_rate_rad_s=ego_yaw_rate,
                        mu_est=mu_hat_live,
                    )
                elif ctrl_mode == "lqr" and lqr_ctrl is not None:
                    rl_steer, rl_speed, _ = lqr_ctrl.compute_control(
                        pose_x=loc_x,
                        pose_y=loc_y,
                        pose_theta=loc_theta,
                        speed_mps=ego_speed,
                        raceline=opt_raceline,
                        speeds=opt_speeds,
                        wheelbase=wheelbase,
                        s_min=s_min,
                        s_max=s_max,
                        lateral_offset_m=rival_lat_offset,
                        dt=timestep,
                        mu_est=mu_hat_live,
                    )
                else:
                    lookahead_m = float(np.clip(0.95 + 0.18 * ego_speed, 0.95, 2.20))
                    rl_steer, rl_speed, _ = _compute_raceline_pure_pursuit(
                        pose_x=loc_x,
                        pose_y=loc_y,
                        pose_theta=loc_theta,
                        raceline=opt_raceline,
                        speeds=opt_speeds,
                        wheelbase=wheelbase,
                        lookahead_m=lookahead_m,
                        s_min=s_min,
                        s_max=s_max,
                        lateral_offset_m=rival_lat_offset,
                    )

                min_any = float(np.min(ego_scan))
                rl_corr_mask = (scan_angles >= rl_steer - 0.18) & (scan_angles <= rl_steer + 0.18)
                d_rl_corr = float(np.percentile(ego_scan[rl_corr_mask], 15)) if np.any(rl_corr_mask) else min_any

                if profile_mode == "championship":
                    min_any_override = 0.33
                    min_any_ramp_span = 0.15
                    min_front_override = 0.65
                    min_front_ramp_span = 0.40
                    min_any_slow = 0.38
                    min_front_slow = 0.82
                    a_brake_safe = float(ctrl_params.get("a_brake_safe", 8.2 if ctrl_mode == "sqp_mpcc_cpp" else 7.8))
                    d_stop_margin = 0.38
                else:
                    min_any_override = 0.34
                    min_any_ramp_span = 0.15
                    min_front_override = 0.72
                    min_front_ramp_span = 0.45
                    min_any_slow = 0.40
                    min_front_slow = 0.92
                    a_brake_safe = float(ctrl_params.get("a_brake_safe", 5.8))
                    d_stop_margin = 0.40

                steered_path_blocked = d_rl_corr < (min_front_override + 0.30)
                emergency_override = (
                    ctrl.in_recovery
                    or close_rival
                    or min_any < min_any_override
                    or (ctrl.emergency_brake and steered_path_blocked)
                    or (ctrl.min_front_dist_m < min_front_override and d_rl_corr < (min_front_override + 0.45))
                )

                if emergency_override:
                    status_str = f"SLAM-P2 SAFETY OVERRIDE | {ctrl.status_text}"
                else:
                    w_wall = float(np.clip((min_any - min_any_override) / min_any_ramp_span, 0.0, 1.0))
                    eff_front_dist = max(float(ctrl.min_front_dist_m), d_rl_corr)
                    w_corr = float(
                        np.clip((eff_front_dist - min_front_override) / min_front_ramp_span, 0.0, 1.0)
                    )
                    default_w_rl = 0.96 if ctrl_mode in ("map", "lqr", "mpcc", "sqp_mpcc", "sqp_mpcc_cpp") else 0.88
                    w_rl_base = float(ctrl_params.get("w_rl", default_w_rl))
                    w_rl = float(np.clip(w_rl_base, 0.0, 1.0)) * w_wall * w_corr
                    raw_steer = float(np.clip(w_rl * rl_steer + (1.0 - w_rl) * ctrl.steering_rad, s_min, s_max))
                    # Deadbanded pure-sensor ESC yaw-stability damper (active only on severe oversteer/spinout)
                    if profile_mode == "championship" and ego_speed > 4.5:
                        if friction_est is not None:
                            r_nom = friction_est.yaw_rate_reference(ego_speed, raw_steer)
                        else:
                            r_nom = raw_steer * ego_speed / max(
                                0.1 * wheelbase, wheelbase + 0.0022 * ego_speed * ego_speed
                            )
                        yaw_excess = ego_yaw_rate - r_nom
                        oversteer_excess = abs(ego_yaw_rate) - abs(r_nom)
                        spin_reversal = abs(ego_yaw_rate) > 1.8 and (raw_steer * ego_yaw_rate < -0.06)
                        if spin_reversal or (oversteer_excess > 1.15 and abs(ego_yaw_rate) > 2.4):
                            excess_signed = math.copysign(max(0.0, abs(yaw_excess) - 0.85), yaw_excess)
                            raw_steer = float(np.clip(raw_steer - 0.10 * excess_signed, s_min, s_max))
                    max_delta = sv_max_env * timestep
                    steer_cmd = float(
                        np.clip(
                            prev_steer_cmd + np.clip(raw_steer - prev_steer_cmd, -max_delta, max_delta),
                            s_min,
                            s_max,
                        )
                    )

                    # Physical swept-width corridor along steer_cmd prevents wide-angle side-wall truncation
                    # on high-speed straights while keeping tight frontal/rival clearance.
                    ang_rel = scan_angles - steer_cmd
                    x_s = ego_scan * np.cos(ang_rel)
                    y_s = ego_scan * np.sin(ang_rel)
                    swept_half_w = 0.33 if num_agents > 1 else 0.29
                    swept_mask = np.isfinite(x_s) & (x_s > 0.10) & (np.abs(y_s) <= swept_half_w)
                    if np.any(swept_mask):
                        pct_sw = 5.0 if num_agents > 1 else 10.0
                        d_swept = float(np.percentile(x_s[swept_mask], pct_sw))
                    else:
                        d_swept = min_any

                    solo_clear_straight = (
                        (num_agents == 1)
                        and (abs(steer_cmd) < 0.055)
                        and (d_rl_corr > 2.8)
                        and (min_any > 0.38)
                    )
                    if solo_clear_straight:
                        d_corr = d_swept
                    else:
                        corr_mask = (scan_angles >= steer_cmd - 0.16) & (scan_angles <= steer_cmd + 0.16)
                        d_wedge = float(np.percentile(ego_scan[corr_mask], 15)) if np.any(corr_mask) else min_any
                        d_corr = min(d_swept, d_wedge)

                    grip_scale = friction_est.speed_scale() if friction_est is not None else 1.0
                    a_brake_eff = a_brake_safe * (grip_scale * grip_scale) if grip_scale < 0.96 else a_brake_safe
                    v_safe = math.sqrt(2.0 * max(1.0, a_brake_eff) * max(0.15, d_corr - d_stop_margin))
                    blended_spd = min(rl_speed, v_safe, rival_pass_cap, float(max_speed), float(v_max_env))
                    if grip_scale < 1.0 and ctrl_mode != "sqp_mpcc_cpp":
                        blended_spd *= grip_scale
                    if frenet_planner is not None and rivals_rel_state:
                        blended_spd *= overtake_speed_scale
                    elif abs(rival_lat_offset) > 0.05:
                        blended_spd = min(blended_spd, float(max_speed) * 0.85)
                    if min_any < min_any_slow or (
                        ctrl.min_front_dist_m < min_front_slow and d_rl_corr < min_front_slow + 0.35
                    ):
                        blended_spd = min(blended_spd, float(ctrl.target_speed_mps))
                    speed_cmd = float(np.clip(blended_spd, max(-1.5, v_min), min(max_speed, v_max_env)))
                    if ilc_adapter is not None and opt_raceline is not None and len(opt_raceline) > 0:
                        d2_ilc = (opt_raceline[:, 0] - loc_x) ** 2 + (opt_raceline[:, 1] - loc_y) ** 2
                        idx_ilc = int(np.argmin(d2_ilc))
                        s_frac = float(idx_ilc) / float(len(opt_raceline))
                        lat_err_ilc = math.sqrt(float(d2_ilc[idx_ilc]))
                        mu_eff_ilc = float(mu_hat_live if mu_hat_live is not None else mu_env)
                        util_ilc = abs(ego_speed * ego_yaw_rate) / max(1.0, mu_eff_ilc * 9.81)
                        ilc_adapter.record_sample(s_frac, lat_err_ilc, util_ilc, min_any)
                        speed_cmd = float(
                            np.clip(speed_cmd * ilc_adapter.speed_multiplier(s_frac), max(-1.5, v_min), min(max_speed, v_max_env))
                        )
                    if cbf_ctrl is not None:
                        left_m = (scan_angles >= 0.45) & (scan_angles <= 1.75)
                        right_m = (scan_angles <= -0.45) & (scan_angles >= -1.75)
                        d_left_w = float(np.percentile(ego_scan[left_m], 15)) if np.any(left_m) else 4.0
                        d_right_w = float(np.percentile(ego_scan[right_m], 15)) if np.any(right_m) else 4.0
                        riv_cbf = None
                        if rivals_rel_state:
                            ahead_r = [r for r in rivals_rel_state if r[0] > 0.05]
                            if ahead_r:
                                nr = min(ahead_r, key=lambda r: math.hypot(r[0], r[1]))
                                riv_cbf = (float(nr[0]), float(nr[1]), float(nr[2]))
                        accel_nom = float(
                            np.clip((speed_cmd - ego_speed) / max(0.05, timestep * 5.0), -a_max_env, a_max_env)
                        )
                        cbf_res = cbf_ctrl.filter(
                            steer_nom=steer_cmd,
                            accel_nom=accel_nom,
                            speed_mps=ego_speed,
                            s_min=s_min,
                            s_max=s_max,
                            dt=timestep,
                            mu_est=float(mu_hat_live if mu_hat_live is not None else mu_env),
                            d_left_wall=d_left_w,
                            d_right_wall=d_right_w,
                            d_front_obs=float(d_corr),
                            rival_state=riv_cbf,
                        )
                        steer_cmd = float(np.clip(cbf_res["steer_rad"], s_min, s_max))
                        if cbf_res["num_constraints"] > 0 and float(cbf_res["accel_mps2"]) < accel_nom - 0.05:
                            v_cbf_cmd = max(0.0, ego_speed + float(cbf_res["accel_mps2"]) * 0.08)
                            speed_cmd = float(
                                np.clip(min(speed_cmd, v_cbf_cmd), max(-1.5, v_min), min(max_speed, v_max_env))
                            )
                    status_str = f"SLAM-P2 AMCL+{ctrl_mode.upper()} (v={speed_cmd:.2f})"

            if friction_est is not None:
                friction_est.update(ego_speed, ego_yaw_rate, steer_cmd, dt=timestep)
                if hasattr(brain.ekf, "set_mu_est"):
                    brain.ekf.set_mu_est(friction_est.mu_hat)
            prev_steer_cmd = steer_cmd

            if delay_len > 0:
                action_queue.append((steer_cmd, speed_cmd))
                exec_steer, exec_speed = action_queue[0]
            else:
                exec_steer, exec_speed = steer_cmd, speed_cmd

            actions = np.zeros((num_agents, 2), dtype=np.float32)
            actions[0, 0] = exec_steer
            actions[0, 1] = exec_speed

            if recorder is not None:
                extra: Dict[str, Any] = {
                    "lap": int(ego_laps),
                    "step": int(steps),
                    "slam_phase": (2 if phase2_active else 1) if slam_racing else 0,
                }
                if loc_pose is not None:
                    extra["pf_x"] = round(loc_pose[0], 4)
                    extra["pf_y"] = round(loc_pose[1], 4)
                    extra["pf_theta"] = round(loc_pose[2], 4)
                recorder.record(
                    t_sec=sim_time,
                    x=ego_x,
                    y=ego_y,
                    heading_rad=ego_theta,
                    speed_mps=ego_speed,
                    steer_rad=steer_cmd,
                    target_speed_mps=speed_cmd,
                    min_front_dist_m=float(ctrl.min_front_dist_m),
                    status=status_str,
                    extra=extra,
                )

            for r_idx in range(1, num_agents):
                r_scan = np.asarray(scans[r_idx], dtype=np.float32)
                r_lat_off = 0.0
                if blocking_rivals:
                    # Active defensive blocking AI: shifts smoothly toward approaching ego line
                    dx_ego = float(ego_x - poses_x[r_idx])
                    dy_ego = float(ego_y - poses_y[r_idx])
                    r_th = float(poses_theta[r_idx])
                    cos_rt, sin_rt = math.cos(r_th), math.sin(r_th)
                    ego_lon = dx_ego * cos_rt + dy_ego * sin_rt
                    ego_lat = -dx_ego * sin_rt + dy_ego * cos_rt
                    tgt_blk = 0.0
                    if -6.5 < ego_lon < -0.35 and abs(ego_lat) < 2.0:
                        tgt_blk = float(np.clip(0.85 * ego_lat, -0.52, 0.52))
                    cur_blk = rival_block_offsets[r_idx]
                    step_blk = float(np.clip(tgt_blk - cur_blk, -0.65 * timestep, 0.65 * timestep))
                    cur_blk = float(np.clip(cur_blk + step_blk, -0.52, 0.52))
                    rival_block_offsets[r_idx] = cur_blk
                    r_lat_off = cur_blk
                r_lookahead = 1.05 + 0.15 * ((r_idx - 1) % 3)
                r_scale_base = float(rival_speed_scale) if math.isfinite(rival_speed_scale) else 0.68
                if r_scale_base > 0.75:
                    r_v_scale = min(0.95, r_scale_base + 0.03 * ((r_idx - 1) % 3))
                    r_max_spd = min(max_speed * 0.90, max_speed * r_v_scale)
                else:
                    r_v_scale = min(0.75, r_scale_base + 0.04 * ((r_idx - 1) % 3))
                    r_max_spd = min(4.8, max_speed * (r_scale_base + 0.06 * ((r_idx - 1) % 3)))
                r_steer, r_spd = compute_pure_pursuit_control(
                    pose_x=float(poses_x[r_idx]),
                    pose_y=float(poses_y[r_idx]),
                    pose_theta=float(poses_theta[r_idx]),
                    xs=rival_xs,
                    ys=rival_ys,
                    vxs=rival_vxs,
                    wheelbase=wheelbase,
                    lookahead_m=r_lookahead,
                    s_min=s_min,
                    s_max=s_max,
                    max_speed=r_max_spd,
                    scan=r_scan,
                    lateral_offset_m=r_lat_off,
                    current_speed=float(vels_x[r_idx]),
                    v_scale=r_v_scale,
                )
                actions[r_idx, 0] = r_steer
                actions[r_idx, 1] = r_spd

            obs, reward, done, truncated, _info = env.step(actions)
            steps += 1
            sim_time += float(reward)

            if use_gui:
                try:
                    env.render()
                except Exception:
                    break

            raw_laps = getattr(unwrapped, "lap_counts", None)
            cur_laps = int(obs["lap_counts"][0])
            if isinstance(raw_laps, (list, tuple, np.ndarray)) and len(raw_laps) > 0:
                cur_laps = max(cur_laps, int(raw_laps[0]))
            raw_cur_time = getattr(unwrapped, "current_time", None)
            if isinstance(raw_cur_time, (int, float, np.floating, np.integer)):
                cur_lap_t = float(raw_cur_time)
            else:
                cur_lap_t = float(obs["lap_times"][0])

            if cur_laps > ego_laps:
                lap_dur = cur_lap_t - prev_lap_time if cur_lap_t > prev_lap_time else sim_time
                prev_lap_time = cur_lap_t
                lap_durations.append(round(lap_dur, 3))
                ego_laps = cur_laps
                if verbose:
                    print(f"[F1TENTH] {map_name} | Tur {ego_laps}/{target_laps} tamamlandı ({lap_dur:.2f}s)")
                if phase2_active and ilc_adapter is not None:
                    ilc_adapter.end_lap(collisions=ego_collisions)

                if slam_racing and ego_laps >= 1 and not phase2_active and ego_laps < int(target_laps):
                    pg_stats: Optional[Dict[str, Any]] = None
                    if pose_graph_slam is not None and len(pose_graph_slam.nodes) >= 4:
                        pg_stats = pose_graph_slam.finalize_loop_closure_and_rebuild(
                            max_range_m=min(15.0, scan_max_range)
                        )
                        traj_for_opt = pose_graph_slam.get_trajectory_xy()
                        if len(gt_kf_xy) >= 2:
                            gt_arr = np.asarray(gt_kf_xy, dtype=np.float64)
                            pg_stats["slam_ate_rmse_m"] = round(
                                align_trajectory_se2_ate(traj_for_opt, gt_arr), 4
                            )
                            pg_stats["odom_ate_rmse_m"] = round(
                                align_trajectory_se2_ate(pose_graph_slam.get_odom_trajectory_xy(), gt_arr), 4
                            )
                        init_pf_x, init_pf_y, init_pf_th = pose_graph_slam.current_pose
                    else:
                        traj_for_opt = np.asarray(slam_traj_xy, dtype=np.float64)
                        init_pf_x = float(obs["poses_x"][0])
                        init_pf_y = float(obs["poses_y"][0])
                        init_pf_th = float(obs["poses_theta"][0])

                    if grid_mapper is not None and len(traj_for_opt) >= 4:
                        centerline, half_width_m, left_hw, right_hw = _extract_closed_centerline_and_widths(
                            traj_for_opt,
                            grid_mapper,
                        )
                        phase2_half_width_m = half_width_m
                        if profile_mode == "championship":
                            mu_plan = (
                                min(mu_env, friction_est.mu_hat)
                                if (friction_est is not None and friction_est.speed_scale() < 1.0)
                                else mu_env
                            )
                            grip_ratio = mu_plan / max(0.2, mu_env)
                            if ctrl_mode == "sqp_mpcc_cpp":
                                opt_kwargs: Dict[str, Any] = {
                                    "half_width_m": half_width_m,
                                    "margin_m": float(ctrl_params.get("opt_margin_m", 0.46)),
                                    "mu_lat": float(ctrl_params.get("opt_mu_lat", min(0.92, 0.88 * mu_plan))),
                                    "a_brake": float(ctrl_params.get("opt_a_brake", min(8.0, 0.84 * a_max_env * grip_ratio))),
                                    "a_accel": float(ctrl_params.get("opt_a_accel", min(8.3, 0.87 * a_max_env))),
                                    "v_max": min(float(max_speed), v_max_env),
                                    "iters": 40,
                                }
                            else:
                                opt_kwargs = {
                                    "half_width_m": half_width_m,
                                    "margin_m": float(ctrl_params.get("opt_margin_m", 0.48)),
                                    "mu_lat": float(ctrl_params.get("opt_mu_lat", min(0.90, 0.86 * mu_plan))),
                                    "a_brake": float(ctrl_params.get("opt_a_brake", min(7.4, 0.78 * a_max_env * grip_ratio))),
                                    "a_accel": float(ctrl_params.get("opt_a_accel", min(7.5, 0.79 * a_max_env))),
                                    "v_max": min(float(max_speed), v_max_env),
                                    "iters": 40,
                                }
                            pf_particles = 200
                            pf_std_xy, pf_std_theta = (0.30, 0.10) if pose_graph_slam is not None else (0.20, 0.06)
                        else:
                            opt_kwargs = {
                                "half_width_m": half_width_m,
                                "margin_m": float(ctrl_params.get("opt_margin_m", 0.48)),
                                "mu_lat": float(ctrl_params.get("opt_mu_lat", 0.88)),
                                "a_brake": float(ctrl_params.get("opt_a_brake", 5.5)),
                                "a_accel": float(ctrl_params.get("opt_a_accel", 5.0)),
                                "v_max": min(float(max_speed), v_max_env),
                                "iters": 30,
                            }
                            pf_particles = 150
                            pf_std_xy, pf_std_theta = (0.32, 0.10) if pose_graph_slam is not None else (0.25, 0.08)
                        if supports_opt_solver:
                            opt_kwargs["solver"] = "qp"
                        if supports_opt_vswitch:
                            opt_kwargs["v_switch"] = v_switch_env
                        if supports_opt_metrics:
                            opt_kwargs["return_metrics"] = True
                        if supports_asym_opt:
                            opt_kwargs["left_half_widths"] = left_hw
                            opt_kwargs["right_half_widths"] = right_hw
                        opt_res = optimize_raceline_and_speed(centerline, **opt_kwargs)
                        opt_raceline = opt_res["raceline"]
                        opt_speeds = opt_res["speeds"]
                        cl_tan = np.roll(centerline, -1, axis=0) - np.roll(centerline, 1, axis=0)
                        cl_normals = np.stack([-cl_tan[:, 1], cl_tan[:, 0]], axis=1) / np.maximum(
                            np.linalg.norm(cl_tan, axis=1, keepdims=True), 1e-9
                        )
                        init_off = np.sum((opt_raceline - centerline) * cl_normals, axis=1)
                        if left_hw is not None and right_hw is not None:
                            opt_left_hw = np.maximum(0.25, np.asarray(left_hw, dtype=np.float64) - init_off)
                            opt_right_hw = np.maximum(0.25, np.asarray(right_hw, dtype=np.float64) + init_off)
                        else:
                            opt_left_hw = None
                            opt_right_hw = None
                        if min_time_raceline:
                            mt_opt = MinimumTimeRacelineOptimizer(
                                mu=float(opt_kwargs["mu_lat"]),
                                friction_margin=0.98,
                                a_max_mps2=float(opt_kwargs["a_accel"]),
                                a_brake_mps2=float(opt_kwargs["a_brake"]),
                                v_max_mps=min(float(max_speed), v_max_env),
                                margin_m=float(opt_kwargs["margin_m"]),
                            )
                            mt_res = mt_opt.optimize(
                                centerline,
                                half_widths_left=left_hw,
                                half_widths_right=right_hw,
                                default_half_width_m=half_width_m,
                                initial_offsets=init_off,
                            )
                            opt_raceline = mt_res["raceline"]
                            opt_speeds = mt_res["speeds"]
                            opt_left_hw = mt_res["residual_left_hw"]
                            opt_right_hw = mt_res["residual_right_hw"]
                            min_time_info = {
                                "t_init_sec": mt_res["t_init_sec"],
                                "t_opt_sec": mt_res["t_opt_sec"],
                                "delta_sec": mt_res["delta_sec"],
                            }
                        localizer = ParticleFilterLocalizer(grid_mapper, num_particles=pf_particles, seed=int(seed))
                        localizer.initialize_around(
                            init_pf_x,
                            init_pf_y,
                            init_pf_th,
                            std_xy=pf_std_xy,
                            std_theta=pf_std_theta,
                        )
                        phase2_active = True
                        slam_opt_info = {
                            "raceline_points": int(len(opt_raceline)),
                            "estimated_half_width_m": round(half_width_m, 3),
                            "orig_mean_curv": round(float(opt_res["orig_mean_curv"]), 5),
                            "opt_mean_curv": round(float(opt_res["opt_mean_curv"]), 5),
                        }
                        if pg_stats is not None:
                            slam_opt_info["icp_slam"] = pg_stats
                        if "solver_used" in opt_res:
                            slam_opt_info["solver_used"] = opt_res["solver_used"]
                        if "peak_curv_orig" in opt_res:
                            slam_opt_info["peak_curv_orig"] = round(float(opt_res["peak_curv_orig"]), 5)
                        if "peak_curv_opt" in opt_res:
                            slam_opt_info["peak_curv_opt"] = round(float(opt_res["peak_curv_opt"]), 5)
                        if "theoretical_lap_sec" in opt_res:
                            slam_opt_info["theoretical_lap_sec"] = round(float(opt_res["theoretical_lap_sec"]), 3)
                        if min_time_info is not None:
                            slam_opt_info["min_time_raceline"] = min_time_info
                        if verbose:
                            print(
                                f"[F1TENTH-SLAM] Phase 2 aktif | pts={len(opt_raceline)} | "
                                f"hw={half_width_m:.2f}m | curv={opt_res['orig_mean_curv']:.4f}->{opt_res['opt_mean_curv']:.4f}"
                            )

            if float(obs["collisions"][0]) > 0.0:
                ego_collisions += 1
                if verbose:
                    print(f"[F1TENTH] {map_name} | Çarpışma tespit edildi (adim={steps}, sim_t={sim_time:.2f}s)")
                break

            if verbose and (steps - last_log_step) >= 200:
                last_log_step = steps
                print(
                    f"[F1TENTH] t={sim_time:5.1f}s | Tur: {ego_laps}/{target_laps} | "
                    f"Hiz: {ego_speed:.2f} m/s | Steer: {math.degrees(steer_cmd):+.1f}d | {status_str}"
                )

            stop_on_done = bool(done) and (int(target_laps) <= 2 or ego_collisions > 0)
            if ego_laps >= int(target_laps) or stop_on_done or bool(truncated):
                break
    finally:
        if recorder is not None:
            recorder.close()
        brain.close()
        env.close()

    wall_time = round(time.perf_counter() - t_wall0, 3)
    best_lap = min(lap_durations) if lap_durations else None
    report = {
        "ok": bool(ego_collisions == 0 and ego_laps >= int(target_laps)),
        "map": map_name,
        "rivals": max(0, int(rivals)),
        "target_laps": int(target_laps),
        "laps_completed": int(ego_laps),
        "lap_times_sec": lap_durations,
        "best_lap_sec": best_lap,
        "collisions": int(ego_collisions),
        "steps": int(steps),
        "sim_time_sec": round(sim_time, 3),
        "avg_speed_mps": round(float(np.mean(speeds)) if speeds else 0.0, 3),
        "max_speed_mps": round(float(np.max(speeds)) if speeds else 0.0, 3),
        "wall_time_sec": wall_time,
        "headless": not use_gui,
        "slam_racing": bool(slam_racing),
        "icp_slam": bool(icp_slam_active),
        "controller": ctrl_mode,
        "race_profile": profile_mode,
        "frenet_overtake": bool(frenet_overtake),
        "rival_speed_scale": float(rival_speed_scale),
        "brain_type": "F1TenthBrain",
        "cpp_backend_active": bool(getattr(brain, "cpp_backend_active", False)),
        "use_cbf": bool(use_cbf),
        "min_time_raceline": bool(min_time_raceline),
        "ekf_faults_rejected": int(brain.ekf.total_faults_rejected),
    }
    if slam_opt_info is not None:
        report["slam_info"] = slam_opt_info
    if ilc_adapter is not None:
        report["ilc"] = ilc_adapter.snapshot()
    if h2h_game_planner is not None:
        report["h2h_game"] = h2h_game_planner.snapshot()
    if blocking_rivals:
        report["blocking_rivals"] = True
    if friction_est is not None:
        report["adaptive_grip"] = friction_est.snapshot()
    if recorder is not None:
        report["telemetry_path"] = str(recorder.path)
        report["telemetry_records"] = int(recorder.record_count)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    configure_windows_console_utf8()
    parser = argparse.ArgumentParser(description="Resmi F1TENTH Gym (Spielberg, Monza, Austin vb.) yarış koşucusu")
    parser.add_argument("--map", default="Spielberg", help="Resmi F1TENTH pisti (örn. Spielberg, Monza, Austin, Budapest)")
    parser.add_argument("--rivals", type=int, default=0, help="Pure-Pursuit AI rakip araç sayısı (0..2)")
    parser.add_argument("--laps", type=int, default=2, help="Hedef tur sayısı (varsayılan: 2)")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Azami simülasyon adımı (varsayılan: otomatik, max(12000, laps*9000))",
    )
    parser.add_argument("--max-speed", type=float, default=None, help="Azami hedef hız m/s (standard: 6.5, championship: 11.5)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true", help="Pencere açmadan maksimum hızda koştur")
    parser.add_argument("--oracle-rival", action="store_true", help="Rakip pozisyonu için saf LiDAR yerine simülatör oracle poses_x/poses_y kullan")
    parser.add_argument("--slam-racing", action="store_true", help="1. turda SLAM haritalama yap, 2+ turlarda AMCL + optimize yarış çizgisi kullan")
    parser.add_argument("--icp-slam", action="store_true", help="1. turda ground-truth kullanmadan 2B ICP + Pose-Graph SLAM etkinleştir")
    parser.add_argument("--odom-v-noise", type=float, default=0.0, help="Odometri hız Gauss gürültü std (m/s)")
    parser.add_argument("--odom-yaw-noise", type=float, default=0.0, help="Odometri açısal hız Gauss gürültü std (rad/s)")
    parser.add_argument("--odom-yaw-bias", type=float, default=0.0, help="Sabit jiroskop sapma/bias değeri (rad/s)")
    parser.add_argument(
        "--race-profile",
        choices=("standard", "championship"),
        default="standard",
        help="Yarış profili: standard (6.5 m/s, lqr) veya championship (11.5 m/s, MAP)",
    )
    parser.add_argument(
        "--controller",
        choices=("lqr", "map", "mpcc", "sqp_mpcc", "sqp_mpcc_cpp", "pure_pursuit"),
        default=None,
        help="Phase-2 yarış çizgisi takip kontrolcüsü (standard varsayılan: lqr, championship varsayılan: map)",
    )
    parser.add_argument("--min-time-raceline", action="store_true", help="Phase-2 GGV minimum-süre geç-apex çizgi optimizasyonunu etkinleştir")
    parser.add_argument("--ilc", action="store_true", help="Tur bazlı sektör Iterative Learning Control (ILC) hız adaptasyonunu etkinleştir")
    parser.add_argument("--cbf", action="store_true", help="2B QP Control Barrier Function (CBF) güvenlik filtresini etkinleştir")
    parser.add_argument("--h2h-game", action="store_true", help="Oyun-teorik Stackelberg/IBR H2H sollama & savunma planlayıcısını etkinleştir")
    parser.add_argument("--blocking-rivals", action="store_true", help="AI rakiplerde aktif savunma/bloklama davranışını etkinleştir")
    parser.add_argument(
        "--rival-speed-scale",
        type=float,
        default=0.68,
        help="AI rakip hız ölçeği (varsayılan: 0.68; >0.75 güçlü rakip H2H modunu açar)",
    )
    parser.add_argument(
        "--frenet-overtake",
        action="store_true",
        dest="frenet_overtake",
        help="Phase-2 çok adaylı Frenet sollama planlayıcısını etkinleştir (varsayılan: açık)",
    )
    parser.add_argument(
        "--no-frenet-overtake",
        action="store_false",
        dest="frenet_overtake",
        help="Phase-2 Frenet sollama planlayıcısını devre dışı bırak",
    )
    parser.set_defaults(frenet_overtake=True)
    parser.add_argument("--record-telemetry", type=str, default=None, help="JSONL telemetri kayıt dosyası yolu")
    parser.add_argument("--json", action="store_true", help="Sonucu JSON yazdır")
    args = parser.parse_args(argv)

    eff_controller = (
        args.controller
        if args.controller is not None
        else ("map" if args.race_profile == "championship" else "lqr")
    )
    eff_max_speed = float(args.max_speed) if args.max_speed is not None else (11.5 if args.race_profile == "championship" else 6.5)

    rep = run_f1tenth_race(
        map_name=args.map,
        rivals=args.rivals,
        target_laps=args.laps,
        max_steps=args.max_steps,
        max_speed=eff_max_speed,
        headless=args.headless,
        seed=args.seed,
        verbose=not args.json,
        oracle_rival=args.oracle_rival,
        slam_racing=args.slam_racing,
        record_telemetry=args.record_telemetry,
        controller=eff_controller,
        frenet_overtake=args.frenet_overtake,
        race_profile=args.race_profile,
        rival_speed_scale=args.rival_speed_scale,
        use_icp_slam=args.icp_slam,
        odom_v_noise_std=args.odom_v_noise,
        odom_yaw_noise_std=args.odom_yaw_noise,
        odom_yaw_bias_rps=args.odom_yaw_bias,
        min_time_raceline=args.min_time_raceline,
        use_ilc=args.ilc,
        use_cbf=args.cbf,
        h2h_game=args.h2h_game,
        blocking_rivals=args.blocking_rivals,
    )
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print("=" * 72)
        print(
            f" F1TENTH GYM OZET | ok={rep['ok']} | map={rep['map']} | "
            f"laps={rep['laps_completed']}/{rep['target_laps']} | col={rep['collisions']} | "
            f"best_lap={rep['best_lap_sec']}s | avg_v={rep['avg_speed_mps']} m/s | wall={rep['wall_time_sec']}s"
        )
        print("=" * 72)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
