#!/usr/bin/env python3
"""
Unseen Procedural Multi-Track Stress Benchmark.

Generates smooth, non-self-intersecting closed circuits using Fourier radial
perturbations and evaluates pure-LiDAR `CoreRacingBrain` (`strict_sensor_only=True`,
zero map/obstacle hints) under realistic Ackermann & LiDAR dynamics.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config import configure_windows_console_utf8, load_config
from core_racing_brain import CoreRacingBrain
from telemetry_recorder import TelemetryRecorder
from track_and_physics import AckermannVehicle, LiDAR2D, RealismConfig

DEFAULT_SEEDS: List[int] = [11, 23, 37, 51, 79]
Point2D = Tuple[float, float]
Segment2D = Tuple[Point2D, Point2D]


def _orient2d(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _on_segment(ax: float, ay: float, bx: float, by: float, px: float, py: float, eps: float = 1e-9) -> bool:
    return (
        min(ax, bx) - eps <= px <= max(ax, bx) + eps
        and min(ay, by) - eps <= py <= max(ay, by) + eps
    )


def _segments_intersect(a1: Point2D, a2: Point2D, b1: Point2D, b2: Point2D, eps: float = 1e-9) -> bool:
    """Return True if closed 2D line segments [a1, a2] and [b1, b2] intersect."""
    ax1, ay1 = a1
    ax2, ay2 = a2
    bx1, by1 = b1
    bx2, by2 = b2

    if (
        max(ax1, ax2) < min(bx1, bx2) - eps
        or max(bx1, bx2) < min(ax1, ax2) - eps
        or max(ay1, ay2) < min(by1, by2) - eps
        or max(by1, by2) < min(ay1, ay2) - eps
    ):
        return False

    o1 = _orient2d(ax1, ay1, ax2, ay2, bx1, by1)
    o2 = _orient2d(ax1, ay1, ax2, ay2, bx2, by2)
    o3 = _orient2d(bx1, by1, bx2, by2, ax1, ay1)
    o4 = _orient2d(bx1, by1, bx2, by2, ax2, ay2)

    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True

    if abs(o1) <= eps and _on_segment(ax1, ay1, ax2, ay2, bx1, by1, eps):
        return True
    if abs(o2) <= eps and _on_segment(ax1, ay1, ax2, ay2, bx2, by2, eps):
        return True
    if abs(o3) <= eps and _on_segment(bx1, by1, bx2, by2, ax1, ay1, eps):
        return True
    if abs(o4) <= eps and _on_segment(bx1, by1, bx2, by2, ax2, ay2, eps):
        return True
    return False


def _polyline_has_self_intersection(pts: Sequence[Point2D], eps: float = 1e-9) -> bool:
    """Return True if any non-adjacent segments of a closed polyline intersect."""
    n = len(pts)
    if n < 4:
        return False

    arr = np.asarray(pts, dtype=np.float64)
    p1 = arr
    p2 = np.roll(arr, -1, axis=0)
    min_x = np.minimum(p1[:, 0], p2[:, 0])
    max_x = np.maximum(p1[:, 0], p2[:, 0])
    min_y = np.minimum(p1[:, 1], p2[:, 1])
    max_y = np.maximum(p1[:, 1], p2[:, 1])

    overlap_x = (max_x[:, None] >= min_x[None, :] - eps) & (max_x[None, :] >= min_x[:, None] - eps)
    overlap_y = (max_y[:, None] >= min_y[None, :] - eps) & (max_y[None, :] >= min_y[:, None] - eps)
    candidates = overlap_x & overlap_y

    idx_i, idx_j = np.where(np.triu(candidates, k=2))
    for i_np, j_np in zip(idx_i, idx_j):
        i = int(i_np)
        j = int(j_np)
        if i == 0 and j == n - 1:
            continue
        if _segments_intersect(pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n], eps=eps):
            return True
    return False


def _polylines_intersect(pts_a: Sequence[Point2D], pts_b: Sequence[Point2D], eps: float = 1e-9) -> bool:
    """Return True if any segment of closed polyline A intersects any segment of B."""
    na = len(pts_a)
    nb = len(pts_b)
    if na < 2 or nb < 2:
        return False

    arr_a = np.asarray(pts_a, dtype=np.float64)
    a2 = np.roll(arr_a, -1, axis=0)
    ax_min = np.minimum(arr_a[:, 0], a2[:, 0])
    ax_max = np.maximum(arr_a[:, 0], a2[:, 0])
    ay_min = np.minimum(arr_a[:, 1], a2[:, 1])
    ay_max = np.maximum(arr_a[:, 1], a2[:, 1])

    arr_b = np.asarray(pts_b, dtype=np.float64)
    b2 = np.roll(arr_b, -1, axis=0)
    bx_min = np.minimum(arr_b[:, 0], b2[:, 0])
    bx_max = np.maximum(arr_b[:, 0], b2[:, 0])
    by_min = np.minimum(arr_b[:, 1], b2[:, 1])
    by_max = np.maximum(arr_b[:, 1], b2[:, 1])

    candidates = (
        (ax_max[:, None] >= bx_min[None, :] - eps)
        & (bx_max[None, :] >= ax_min[:, None] - eps)
        & (ay_max[:, None] >= by_min[None, :] - eps)
        & (by_max[None, :] >= ay_min[:, None] - eps)
    )
    idx_i, idx_j = np.where(candidates)
    for i_np, j_np in zip(idx_i, idx_j):
        i = int(i_np)
        j = int(j_np)
        if _segments_intersect(pts_a[i], pts_a[(i + 1) % na], pts_b[j], pts_b[(j + 1) % nb], eps=eps):
            return True
    return False


class ProceduralTrack:
    """Closed procedural racing circuit compatible with `AckermannVehicle` and `LiDAR2D`."""

    def __init__(
        self,
        centerline: List[Point2D],
        road_width_m: float,
        seed: int,
        fourier_params: Dict[str, float],
    ) -> None:
        self.seed: int = int(seed)
        self.fourier_params: Dict[str, float] = dict(fourier_params)
        self.center: Point2D = (0.0, 0.0)

        self.centerline: List[Point2D] = list(centerline)
        self.cl_arr: np.ndarray = np.asarray(self.centerline, dtype=np.float32)

        self.road_width: float = float(road_width_m)
        self.track_width: float = self.road_width
        self.lane_width_m: float = self.road_width
        self.is_two_lane: bool = False

        # Empty competition zone attributes for full RaceTrack compatibility
        self.dashed_segments_mask = None
        self.parking_bays: List[Any] = []
        self.stop_lines: List[Any] = []
        self.crosswalk_zones: List[Any] = []
        self.highway_zones: List[Any] = []
        self.no_entry_zones: List[Any] = []

        self._precompute_arc_lengths_and_curvatures()
        self._build_walls()

        x0, y0 = self.centerline[0]
        h0 = math.atan2(float(self.tangents[0][1]), float(self.tangents[0][0]))
        self.spawn_pose: Tuple[float, float, float] = (float(x0), float(y0), float(h0))
        self.start_line: Segment2D = (self.inner_wall[0], self.outer_wall[0])

    def _precompute_arc_lengths_and_curvatures(self) -> None:
        n = len(self.centerline)
        dists = np.zeros(n, dtype=np.float32)
        for i in range(n):
            p0 = self.centerline[i]
            p1 = self.centerline[(i + 1) % n]
            dists[i] = math.hypot(p1[0] - p0[0], p1[1] - p0[1])

        self.cum_arc_lengths = np.concatenate([[0.0], np.cumsum(dists)]).astype(np.float32)
        self.cum_lengths = self.cum_arc_lengths
        self.total_track_length = float(self.cum_arc_lengths[-1])

        self.tangents = np.zeros((n, 2), dtype=np.float32)
        self.curvatures = np.zeros(n, dtype=np.float32)
        self.signed_curvatures = np.zeros(n, dtype=np.float32)

        for i in range(n):
            p_prev = self.centerline[(i - 1) % n]
            p_curr = self.centerline[i]
            p_next = self.centerline[(i + 1) % n]

            dx = p_next[0] - p_prev[0]
            dy = p_next[1] - p_prev[1]
            chord = math.hypot(dx, dy) + 1e-6
            self.tangents[i] = [dx / chord, dy / chord]

            dx_prev = p_curr[0] - p_prev[0]
            dy_prev = p_curr[1] - p_prev[1]
            ds_prev = math.hypot(dx_prev, dy_prev)

            dx_next = p_next[0] - p_curr[0]
            dy_next = p_next[1] - p_curr[1]
            ds_next = math.hypot(dx_next, dy_next)

            h_prev = math.atan2(dy_prev, dx_prev)
            h_next = math.atan2(dy_next, dx_next)
            dh = (h_next - h_prev + math.pi) % (2.0 * math.pi) - math.pi
            ds_mean = 0.5 * (ds_prev + ds_next)
            signed_k = dh / (ds_mean + 1e-6)
            self.signed_curvatures[i] = signed_k
            self.curvatures[i] = abs(signed_k)

    def _build_walls(self) -> None:
        n = len(self.centerline)
        half_w = 0.5 * self.road_width
        inner_pts: List[Point2D] = []
        outer_pts: List[Point2D] = []

        # CCW centerline: left normal (-ty, tx) points inward; right normal (ty, -tx) points outward.
        for i in range(n):
            cx, cy = self.centerline[i]
            tx = float(self.tangents[i][0])
            ty = float(self.tangents[i][1])
            in_nx, in_ny = -ty, tx
            out_nx, out_ny = ty, -tx
            inner_pts.append((float(cx + in_nx * half_w), float(cy + in_ny * half_w)))
            outer_pts.append((float(cx + out_nx * half_w), float(cy + out_ny * half_w)))

        self.inner_wall: List[Point2D] = inner_pts
        self.outer_wall: List[Point2D] = outer_pts
        self.inner_polygon: List[Point2D] = inner_pts
        self.outer_polygon: List[Point2D] = outer_pts

        self.inner_walls: List[Segment2D] = [
            (inner_pts[i], inner_pts[(i + 1) % n]) for i in range(n)
        ]
        self.outer_walls: List[Segment2D] = [
            (outer_pts[i], outer_pts[(i + 1) % n]) for i in range(n)
        ]
        self.wall_segments: List[Segment2D] = self.outer_walls + self.inner_walls

    def _closest_idx(self, x: float, y: float, car_heading: Optional[float] = None) -> Tuple[int, float]:
        dists = np.hypot(self.cl_arr[:, 0] - x, self.cl_arr[:, 1] - y)
        if car_heading is not None:
            car_tan = np.array([math.cos(car_heading), math.sin(car_heading)], dtype=np.float32)
            dots = np.sum(self.tangents * car_tan, axis=1)
            effective_dists = dists + np.where(dots > 0.0, 0.0, 8.0)
            closest_idx = int(np.argmin(effective_dists))
        else:
            closest_idx = int(np.argmin(dists))
        return closest_idx, float(dists[closest_idx])

    def get_progress_s(self, x: float, y: float, heading: Optional[float] = None) -> Tuple[float, float, float, int]:
        """Return `(s_m, lat_err_m, heading_alignment, idx)` along the closed loop."""
        n = len(self.centerline)
        idx, _ = self._closest_idx(x, y, car_heading=heading)
        p0 = self.centerline[idx]
        p1 = self.centerline[(idx + 1) % n]
        seg_dx = p1[0] - p0[0]
        seg_dy = p1[1] - p0[1]
        seg_len = math.hypot(seg_dx, seg_dy) + 1e-6

        proj = ((x - p0[0]) * seg_dx + (y - p0[1]) * seg_dy) / seg_len
        proj_clamped = max(0.0, min(seg_len, proj))
        s_m = (float(self.cum_lengths[idx]) + proj_clamped) % max(1e-6, self.total_track_length)

        nx = -seg_dy / seg_len
        ny = seg_dx / seg_len
        lat_err_m = float((x - p0[0]) * nx + (y - p0[1]) * ny)

        if heading is not None:
            tx, ty = float(self.tangents[idx][0]), float(self.tangents[idx][1])
            heading_alignment = float(math.cos(heading) * tx + math.sin(heading) * ty)
        else:
            heading_alignment = 1.0

        return (float(s_m), lat_err_m, heading_alignment, idx)

    def get_closest_centerline_info(
        self,
        x: float,
        y: float,
        lookahead_m: float = 1.5,
        car_heading: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Match `RaceTrack.get_closest_centerline_info` API for controller/physics compatibility."""
        cl = self.centerline
        n = len(cl)
        closest_idx, d_cl = self._closest_idx(x, y, car_heading=car_heading)

        p0 = cl[closest_idx]
        p1 = cl[(closest_idx + 1) % n]
        seg_dx = p1[0] - p0[0]
        seg_dy = p1[1] - p0[1]
        seg_len = math.hypot(seg_dx, seg_dy) + 1e-6
        nx = -seg_dy / seg_len
        ny = seg_dx / seg_len
        lat_error = float((x - p0[0]) * nx + (y - p0[1]) * ny)

        closest_s = float(self.cum_lengths[closest_idx])
        target_s = (closest_s + max(1.2, float(lookahead_m))) % self.total_track_length
        target_idx = int(np.searchsorted(self.cum_lengths, target_s)) % n
        lookahead_wp = cl[target_idx]

        dx = lookahead_wp[0] - x
        dy = lookahead_wp[1] - y
        goal_heading = math.atan2(dy, dx)

        window_m = max(0.5, float(lookahead_m))
        curv_slice = [float(self.curvatures[closest_idx])]
        for k in range(1, n):
            idx_k = (closest_idx + k) % n
            s_k = float(self.cum_lengths[idx_k])
            ds = (s_k - closest_s) if s_k >= closest_s else (self.total_track_length - closest_s + s_k)
            curv_slice.append(float(self.curvatures[idx_k]))
            if ds >= window_m:
                break

        max_curv = float(max(curv_slice))
        is_approaching_curve = max_curv > 0.20
        safe_corner_speed = math.sqrt(4.5 / max(0.04, max_curv))

        return {
            "closest_idx": closest_idx,
            "lateral_error": lat_error,
            "dist_to_centerline": d_cl,
            "lookahead_idx": target_idx,
            "lookahead_wp": lookahead_wp,
            "goal_heading": goal_heading,
            "is_approaching_curve": is_approaching_curve,
            "max_curv": max_curv,
            "safe_corner_speed": safe_corner_speed,
        }


def _sample_even_fourier_centerline(
    r0: float,
    a2: float,
    a3: float,
    a4: float,
    p2: float,
    p3: float,
    p4: float,
    n_points: int = 220,
    dense_samples: int = 2400,
) -> Tuple[List[Point2D], float]:
    """Sample a Fourier radial curve densely and resample by uniform arc length."""
    theta = np.linspace(0.0, 2.0 * math.pi, dense_samples, endpoint=False)
    radii = r0 * (
        1.0
        + a2 * np.cos(2.0 * theta + p2)
        + a3 * np.cos(3.0 * theta + p3)
        + a4 * np.cos(4.0 * theta + p4)
    )
    min_r = float(np.min(radii))
    xs = radii * np.cos(theta)
    ys = radii * np.sin(theta)

    xs_closed = np.append(xs, xs[0])
    ys_closed = np.append(ys, ys[0])
    ds = np.hypot(np.diff(xs_closed), np.diff(ys_closed))
    s_dense = np.concatenate([[0.0], np.cumsum(ds)])
    total_len = float(s_dense[-1])

    s_targets = np.linspace(0.0, total_len, n_points, endpoint=False)
    x_even = np.interp(s_targets, s_dense, xs_closed)
    y_even = np.interp(s_targets, s_dense, ys_closed)
    pts = [(float(x), float(y)) for x, y in zip(x_even, y_even)]
    return pts, min_r


def _validate_track_geometry(track: ProceduralTrack, min_r: float, road_width_m: float) -> bool:
    """Validate positive radius, bounded curvature, wall clearance, and zero self-intersections."""
    if min_r <= max(4.5, road_width_m + 1.5):
        return False

    max_allowed_curv = 1.0 / (0.5 * road_width_m + 0.55)
    if float(np.max(track.curvatures)) > max_allowed_curv:
        return False

    if _polyline_has_self_intersection(track.centerline):
        return False
    if _polyline_has_self_intersection(track.inner_wall):
        return False
    if _polyline_has_self_intersection(track.outer_wall):
        return False
    if _polylines_intersect(track.inner_wall, track.outer_wall):
        return False

    inner_arr = np.asarray(track.inner_wall, dtype=np.float64)
    outer_arr = np.asarray(track.outer_wall, dtype=np.float64)
    d2 = (
        (inner_arr[:, 0:1] - outer_arr[None, :, 0]) ** 2
        + (inner_arr[:, 1:2] - outer_arr[None, :, 1]) ** 2
    )
    min_wall_gap = float(np.sqrt(np.min(d2)))
    if min_wall_gap < 0.75 * road_width_m:
        return False

    return True


def generate_procedural_track(
    seed: int,
    road_width_m: float = 2.4,
    cfg: Optional[Dict[str, Any]] = None,
) -> ProceduralTrack:
    """
    Generate a deterministic, smooth, non-self-intersecting closed Fourier circuit.

    Uses radial perturbation:
        r(theta) = r0 * (1 + a2*cos(2*theta+p2) + a3*cos(3*theta+p3) + a4*cos(4*theta+p4))
    with automatic harmonic damping if needed so inner and outer walls never self-intersect.
    """
    _ = cfg
    width_m = float(road_width_m)
    rng = np.random.default_rng(int(seed))

    r0 = float(rng.uniform(10.0, 12.0))
    a2 = float(rng.uniform(0.12, 0.26))
    a3 = float(rng.uniform(0.06, 0.16))
    a4 = float(rng.uniform(0.03, 0.09))
    p2, p3, p4 = [float(v) for v in rng.uniform(0.0, 2.0 * math.pi, size=3)]

    n_points = 220
    last_track: Optional[ProceduralTrack] = None
    for attempt in range(32):
        if attempt == 31:
            a2, a3, a4 = 0.0, 0.0, 0.0
        pts, min_r = _sample_even_fourier_centerline(
            r0=r0,
            a2=a2,
            a3=a3,
            a4=a4,
            p2=p2,
            p3=p3,
            p4=p4,
            n_points=n_points,
        )
        candidate = ProceduralTrack(
            centerline=pts,
            road_width_m=width_m,
            seed=int(seed),
            fourier_params={
                "r0": r0,
                "a2": a2,
                "a3": a3,
                "a4": a4,
                "p2": p2,
                "p3": p3,
                "p4": p4,
            },
        )
        last_track = candidate
        if _validate_track_geometry(candidate, min_r=min_r, road_width_m=width_m):
            return candidate
        a2 *= 0.85
        a3 *= 0.85
        a4 *= 0.85

    assert last_track is not None
    return last_track


def run_unseen_track_trial(
    seed: int,
    max_sim_sec: float = 45.0,
    dt: float = 0.02,
    record_path: Optional[str] = None,
    target_laps: Optional[int] = None,
    stop_on_collision: bool = True,
) -> Dict[str, Any]:
    """Run a single pure-LiDAR autonomous trial on an unseen procedural circuit."""
    cfg = load_config()
    track = generate_procedural_track(seed=int(seed), cfg=cfg)
    rcfg = RealismConfig.from_config(cfg)
    rcfg.mode = "realistic"

    rng = np.random.default_rng(int(seed))
    x0, y0, h0 = track.spawn_pose
    vehicle = AckermannVehicle(x0, y0, h0, cfg=cfg, realism=rcfg)
    lidar = LiDAR2D(cfg=cfg, realism=rcfg)
    brain = CoreRacingBrain(strict_sensor_only=True, async_inference=False, cfg=cfg)
    brain.reset_launch_grace(2.2)

    recorder: Optional[TelemetryRecorder] = (
        TelemetryRecorder(record_path) if record_path is not None else None
    )

    dt_f = float(dt)
    max_steps = max(1, int(round(float(max_sim_sec) / dt_f)))
    sim_time = 0.0
    distance_m = 0.0
    laps_completed = 0
    prev_theta = math.atan2(vehicle.y - track.center[1], vehicle.x - track.center[0])
    cum_angle = 0.0
    steer_history: List[float] = []

    try:
        for _ in range(max_steps):
            ranges, _, _ = lidar.scan(
                vehicle.x,
                vehicle.y,
                vehicle.heading,
                track.wall_segments,
                [],
                realism=rcfg,
                rng=rng,
            )
            ctrl = brain.compute_lidar_camera_control(
                ranges=ranges,
                angle_min=float(lidar.relative_angles[0]),
                angle_max=float(lidar.relative_angles[-1]),
                current_speed_mps=vehicle.speed,
                camera_frame_bgr=None,
                dt=dt_f,
                track=None,
                obstacles=None,
            )

            vehicle.target_steer = float(ctrl.steering_rad)
            vehicle.target_speed = float(ctrl.target_speed_mps)
            vehicle.emergency_brake = bool(ctrl.emergency_brake)
            vehicle.update(dt_f, track, obstacles=None)

            sim_time += dt_f
            distance_m += abs(float(vehicle.speed)) * dt_f
            steer_history.append(float(vehicle.steer))

            curr_theta = math.atan2(vehicle.y - track.center[1], vehicle.x - track.center[0])
            dtheta = (curr_theta - prev_theta + math.pi) % (2.0 * math.pi) - math.pi
            cum_angle += dtheta
            prev_theta = curr_theta
            if cum_angle >= (laps_completed + 1) * (2.0 * math.pi):
                laps_completed += 1

            if recorder is not None:
                recorder.record(
                    t_sec=sim_time,
                    x=vehicle.x,
                    y=vehicle.y,
                    heading_rad=vehicle.heading,
                    speed_mps=vehicle.speed,
                    steer_rad=vehicle.steer,
                    target_speed_mps=ctrl.target_speed_mps,
                    min_front_dist_m=ctrl.min_front_dist_m,
                    status=ctrl.status_text,
                    extra={
                        "laps_completed": laps_completed,
                        "collisions": int(vehicle.collision_count),
                    },
                )

            if stop_on_collision and (vehicle.collision_count + vehicle.obstacle_collision_count) > 0:
                break
            if target_laps is not None and laps_completed >= int(target_laps):
                break
    finally:
        if recorder is not None:
            recorder.close()
        brain.close()

    collisions = int(vehicle.collision_count + vehicle.obstacle_collision_count)
    avg_speed_mps = (distance_m / sim_time) if sim_time > 0.0 else 0.0
    if len(steer_history) >= 2:
        st = np.asarray(steer_history, dtype=np.float64)
        dst = np.diff(st) / dt_f
        steer_rms_rate_deg_s = math.degrees(float(np.sqrt(np.mean(dst * dst))))
    else:
        steer_rms_rate_deg_s = 0.0

    ok = bool(collisions == 0 and laps_completed >= 1)
    return {
        "seed": int(seed),
        "ok": ok,
        "laps_completed": int(laps_completed),
        "collisions": collisions,
        "avg_speed_mps": round(float(avg_speed_mps), 3),
        "steer_rms_rate_deg_s": round(float(steer_rms_rate_deg_s), 3),
        "sim_time_sec": round(float(sim_time), 3),
        "track_length_m": round(float(track.total_track_length), 3),
    }


def _parse_seeds(raw_tokens: Optional[Sequence[str]]) -> List[int]:
    if not raw_tokens:
        return list(DEFAULT_SEEDS)
    seeds: List[int] = []
    for token in raw_tokens:
        for part in str(token).split(","):
            stripped = part.strip()
            if stripped:
                seeds.append(int(stripped))
    return seeds or list(DEFAULT_SEEDS)


def main(argv: Optional[Sequence[str]] = None) -> int:
    configure_windows_console_utf8()
    parser = argparse.ArgumentParser(
        description="Unseen procedural Fourier multi-track pure-LiDAR stress benchmark"
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=None,
        help="Track RNG seeds (space or comma separated; default: 11 23 37 51 79)",
    )
    parser.add_argument(
        "--max-sec",
        type=float,
        default=45.0,
        help="Simulation duration per track in seconds (default: 45.0)",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=0.02,
        help="Simulation step size in seconds (default: 0.02)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit benchmark report as JSON",
    )
    parser.add_argument(
        "--record-dir",
        type=str,
        default=None,
        help="Optional directory to write per-seed JSONL telemetry logs",
    )
    parser.add_argument(
        "--target-laps",
        type=int,
        default=None,
        help="Optional lap count to exit early once reached (default: full --max-sec)",
    )
    args = parser.parse_args(argv)

    seeds = _parse_seeds(args.seeds)
    rec_dir = Path(args.record_dir) if args.record_dir else None
    if rec_dir is not None:
        rec_dir.mkdir(parents=True, exist_ok=True)

    trials: List[Dict[str, Any]] = []
    redirect_ctx = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with redirect_ctx:
        for seed in seeds:
            rec_path = str(rec_dir / f"track_seed_{seed}.jsonl") if rec_dir is not None else None
            trial_kwargs: Dict[str, Any] = {
                "seed": seed,
                "max_sim_sec": float(args.max_sec),
                "dt": float(args.dt),
                "record_path": rec_path,
            }
            if args.target_laps is not None:
                trial_kwargs["target_laps"] = int(args.target_laps)
            result = run_unseen_track_trial(**trial_kwargs)
            trials.append(result)

    all_ok = all(item["ok"] for item in trials)
    summary = {
        "ok": all_ok,
        "seeds": seeds,
        "max_sec": float(args.max_sec),
        "dt": float(args.dt),
        "trials": trials,
    }

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print("=" * 72)
        print(" UNSEEN PROCEDURAL MULTI-TRACK BENCHMARK (PURE LIDAR, REALISTIC)")
        print("=" * 72)
        for t in trials:
            status = "PASS" if t["ok"] else "FAIL"
            print(
                f" seed={t['seed']:3d} | {status} | laps={t['laps_completed']} | "
                f"collisions={t['collisions']} | avg_v={t['avg_speed_mps']:.2f} m/s | "
                f"steer_rms={t['steer_rms_rate_deg_s']:.1f} deg/s | len={t['track_length_m']:.1f} m"
            )
        print("=" * 72)
        print(f" OVERALL: {'PASS' if all_ok else 'FAIL'} ({sum(1 for t in trials if t['ok'])}/{len(trials)})")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
