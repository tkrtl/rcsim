"""
Frenet-frame multi-candidate smooth overtaking planner with LiDAR corridor
clearance, constant-velocity multi-rival trajectory prediction, and directional
hysteresis.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


class FrenetOvertakePlanner:
    """
    Generates 5-7 smooth lateral-offset trajectories using a cubic Hermite
    blend ``3*u^2 - 2*u^3`` over ``s_horizon`` and scores each candidate against:
    - LiDAR ray corridor wall clearance along the candidate arc,
    - Predicted multi-rival positions ``(rx + vx_rel * t, ry + vy_rel * t)``,
    - Offset smoothness ``|d_target - prev_d|``, raceline preference ``|d_target|``,
      and directional hysteresis to eliminate left/right chattering.
    """

    def __init__(
        self,
        num_candidates: int = 7,
        s_horizon_m: float = 5.5,
        horizon_samples: int = 12,
        car_half_width_m: float = 0.22,
        wall_safe_dist_m: float = 0.36,
        wall_buffer_dist_m: float = 0.62,
        rival_safe_dist_m: float = 0.62,
        rival_buffer_dist_m: float = 1.20,
        w_wall: float = 38.0,
        w_rival: float = 28.0,
        w_center: float = 0.55,
        w_smooth: float = 1.15,
        w_hysteresis: float = 1.65,
        max_lat_default_m: float = 0.85,
        rival_mask_radius_m: float = 0.48,
        scan_max_wall_range_m: float = 12.0,
        max_offset_slew_m: float = 0.015,
    ) -> None:
        n_cand = max(5, min(9, int(num_candidates)))
        if (n_cand % 2) == 0:
            n_cand += 1
        self.num_candidates = n_cand
        self.s_horizon_m = max(2.0, float(s_horizon_m))
        self.horizon_samples = max(6, int(horizon_samples))
        self.car_half_width_m = max(0.10, float(car_half_width_m))
        self.wall_safe_dist_m = max(0.18, float(wall_safe_dist_m))
        self.wall_buffer_dist_m = max(self.wall_safe_dist_m + 0.05, float(wall_buffer_dist_m))
        self.rival_safe_dist_m = max(0.30, float(rival_safe_dist_m))
        self.rival_buffer_dist_m = max(self.rival_safe_dist_m + 0.10, float(rival_buffer_dist_m))
        self.w_wall = float(w_wall)
        self.w_rival = float(w_rival)
        self.w_center = float(w_center)
        self.w_smooth = float(w_smooth)
        self.w_hysteresis = float(w_hysteresis)
        self.max_lat_default_m = max(0.0, float(max_lat_default_m))
        self.rival_mask_radius_m = max(0.20, float(rival_mask_radius_m))
        self.scan_max_wall_range_m = max(2.0, float(scan_max_wall_range_m))
        self.max_offset_slew_m = max(0.002, float(max_offset_slew_m))

        self.prev_d: float = 0.0
        self.committed_side: int = 0
        self.hold_steps: int = 0
        self._clear_steps: int = 0

    def reset(self) -> None:
        """Reset lateral offset memory and directional hysteresis state."""
        self.prev_d = 0.0
        self.committed_side = 0
        self.hold_steps = 0
        self._clear_steps = 0

    @staticmethod
    def _normalize_rivals(
        rivals: Optional[Sequence[Tuple[float, ...]]],
    ) -> List[Tuple[float, float, float, float]]:
        out: List[Tuple[float, float, float, float]] = []
        if not rivals:
            return out
        for r in rivals:
            if len(r) < 2:
                continue
            rx = float(r[0])
            ry = float(r[1])
            vx = float(r[2]) if len(r) >= 3 else 0.0
            vy = float(r[3]) if len(r) >= 4 else 0.0
            if not (math.isfinite(rx) and math.isfinite(ry)):
                continue
            if not math.isfinite(vx):
                vx = 0.0
            if not math.isfinite(vy):
                vy = 0.0
            if rx > -0.9 and math.hypot(rx, ry) < 12.0:
                out.append((rx, ry, vx, vy))
        return out

    def _extract_wall_points_ego(
        self,
        scan: Optional[np.ndarray],
        scan_angles: Optional[np.ndarray],
        rivals_norm: Sequence[Tuple[float, float, float, float]],
    ) -> np.ndarray:
        if scan is None or scan_angles is None:
            return np.zeros((0, 2), dtype=np.float64)
        r_arr = np.asarray(scan, dtype=np.float64).ravel()
        a_arr = np.asarray(scan_angles, dtype=np.float64).ravel()
        if r_arr.size == 0 or r_arr.size != a_arr.size:
            return np.zeros((0, 2), dtype=np.float64)

        stride = max(1, r_arr.size // 220)
        r_sub = r_arr[::stride]
        a_sub = a_arr[::stride]
        valid = (
            np.isfinite(r_sub)
            & np.isfinite(a_sub)
            & (r_sub > 0.05)
            & (r_sub < self.scan_max_wall_range_m - 0.15)
        )
        if not np.any(valid):
            return np.zeros((0, 2), dtype=np.float64)

        r_v = r_sub[valid]
        a_v = a_sub[valid]
        wx = r_v * np.cos(a_v)
        wy = r_v * np.sin(a_v)
        pts = np.column_stack([wx, wy])
        pts = pts[pts[:, 0] > -0.45]
        if len(pts) == 0 or not rivals_norm:
            return pts

        # Mask points belonging to tracked dynamic rivals so wall clearance measures walls only
        keep = np.ones(len(pts), dtype=bool)
        rad2 = self.rival_mask_radius_m ** 2
        for rx, ry, _vx, _vy in rivals_norm:
            d2 = (pts[:, 0] - rx) ** 2 + (pts[:, 1] - ry) ** 2
            keep &= d2 > rad2
        return pts[keep]

    @staticmethod
    def _sample_closed_raceline_frame(
        ego_x: float,
        ego_y: float,
        ego_theta: float,
        raceline: Optional[np.ndarray],
        s_grid: np.ndarray,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Return ``(e_y_ego, ref_pts_ego, normals_ego)`` along ``s_grid`` in ego frame.
        Falls back to a straight forward axis if ``raceline`` is omitted.
        """
        if raceline is None:
            ref_pts = np.column_stack([s_grid, np.zeros_like(s_grid)])
            normals = np.tile(np.array([[0.0, 1.0]], dtype=np.float64), (len(s_grid), 1))
            return 0.0, ref_pts, normals

        rl = np.asarray(raceline, dtype=np.float64)
        n = len(rl)
        if rl.ndim != 2 or n < 3 or rl.shape[1] != 2 or not np.all(np.isfinite(rl)):
            ref_pts = np.column_stack([s_grid, np.zeros_like(s_grid)])
            normals = np.tile(np.array([[0.0, 1.0]], dtype=np.float64), (len(s_grid), 1))
            return 0.0, ref_pts, normals

        nxt = np.roll(rl, -1, axis=0)
        prv = np.roll(rl, 1, axis=0)
        seg_ds = np.maximum(np.linalg.norm(nxt - rl, axis=1), 1e-6)
        cum_s = np.concatenate([[0.0], np.cumsum(seg_ds)])
        total_len = max(float(cum_s[-1]), 1e-6)

        dx = rl[:, 0] - float(ego_x)
        dy = rl[:, 1] - float(ego_y)
        closest_idx = int(np.argmin(dx * dx + dy * dy))

        tan_vecs = nxt - prv
        tan_norms = np.maximum(np.linalg.norm(tan_vecs, axis=1, keepdims=True), 1e-9)
        tangents = tan_vecs / tan_norms
        normals_w = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)

        # Compute current lateral offset of ego relative to closest raceline point
        e_y_ego = float(
            (ego_x - rl[closest_idx, 0]) * normals_w[closest_idx, 0]
            + (ego_y - rl[closest_idx, 1]) * normals_w[closest_idx, 1]
        )

        # Sample closed raceline world points & normals at s_0 + s_grid
        s0 = float(cum_s[closest_idx])
        s_queries = (s0 + s_grid) % total_len

        rl_wrap = np.vstack([rl, rl[0:1]])
        nrm_wrap = np.vstack([normals_w, normals_w[0:1]])
        wx = np.interp(s_queries, cum_s, rl_wrap[:, 0])
        wy = np.interp(s_queries, cum_s, rl_wrap[:, 1])
        nx = np.interp(s_queries, cum_s, nrm_wrap[:, 0])
        ny = np.interp(s_queries, cum_s, nrm_wrap[:, 1])
        n_len = np.maximum(np.hypot(nx, ny), 1e-9)
        nx /= n_len
        ny /= n_len

        # Transform into ego frame (+x forward, +y left)
        cos_t = math.cos(ego_theta)
        sin_t = math.sin(ego_theta)
        dw_x = wx - float(ego_x)
        dw_y = wy - float(ego_y)
        rel_x = cos_t * dw_x + sin_t * dw_y
        rel_y = -sin_t * dw_x + cos_t * dw_y
        rel_nx = cos_t * nx + sin_t * ny
        rel_ny = -sin_t * nx + cos_t * ny

        return e_y_ego, np.column_stack([rel_x, rel_y]), np.column_stack([rel_nx, rel_ny])

    def plan(
        self,
        ego_x: float,
        ego_y: float,
        ego_theta: float,
        ego_speed: float,
        raceline: Optional[np.ndarray] = None,
        scan: Optional[np.ndarray] = None,
        scan_angles: Optional[np.ndarray] = None,
        rivals: Optional[Sequence[Tuple[float, ...]]] = None,
        half_width_m: float = 1.15,
        max_lat_m: Optional[float] = None,
    ) -> Tuple[float, float, Dict[str, Any]]:
        """
        Score 5-7 cubic-Hermite lateral offset trajectories and select the safest,
        smoothest overtake offset.

        Returns ``(best_lat_offset_m, speed_scale, debug_info)``.
        """
        if not (math.isfinite(ego_x) and math.isfinite(ego_y) and math.isfinite(ego_theta)):
            return 0.0, 0.8, {"fallback": 1.0}

        if max_lat_m is not None and math.isfinite(max_lat_m):
            max_lat = max(0.0, float(max_lat_m))
        else:
            max_lat = min(self.max_lat_default_m, max(0.0, float(half_width_m) - self.car_half_width_m - 0.14))

        rivals_norm = self._normalize_rivals(rivals)
        # If no rivals are within forward overtaking relevance, smoothly slew back to raceline
        forward_rivals = [r for r in rivals_norm if r[0] > -0.35 and math.hypot(r[0], r[1]) < 8.5]
        if max_lat <= 0.05 or not forward_rivals:
            self._clear_steps += 1
            if self._clear_steps >= 15:
                step_back = min(abs(self.prev_d), self.max_offset_slew_m)
                if self.prev_d > 0.0:
                    self.prev_d -= step_back
                elif self.prev_d < 0.0:
                    self.prev_d += step_back
                if abs(self.prev_d) < 0.02:
                    self.prev_d = 0.0
                    self.committed_side = 0
                    self.hold_steps = 0
            return float(self.prev_d), 1.0, {
                "active": False,
                "best_d": float(self.prev_d),
                "min_rival_dist": float("inf"),
                "min_wall_dist": float("inf"),
                "committed_side": int(self.committed_side),
            }
        self._clear_steps = 0

        v_eff = max(1.5, abs(float(ego_speed)) if math.isfinite(ego_speed) else 2.0)
        s_grid = np.linspace(0.25, self.s_horizon_m, self.horizon_samples, dtype=np.float64)
        u_grid = np.linspace(0.0, 1.0, self.horizon_samples, dtype=np.float64)
        hermite = 3.0 * (u_grid ** 2) - 2.0 * (u_grid ** 3)
        t_grid = np.clip(s_grid / v_eff, 0.0, 2.2)

        e_y_ego, ref_pts_ego, normals_ego = self._sample_closed_raceline_frame(
            ego_x, ego_y, ego_theta, raceline, s_grid
        )
        d_start = float(np.clip(0.5 * (e_y_ego + self.prev_d), -max_lat, max_lat))
        wall_pts = self._extract_wall_points_ego(scan, scan_angles, rivals_norm)

        d_candidates = np.linspace(-max_lat, max_lat, self.num_candidates, dtype=np.float64)
        # Precompute predicted rival trajectories: shape (R, M, 2)
        rival_trajs = np.zeros((len(rivals_norm), self.horizon_samples, 2), dtype=np.float64)
        for r_i, (rx, ry, vx_rel, vy_rel) in enumerate(rivals_norm):
            rival_trajs[r_i, :, 0] = rx + vx_rel * t_grid
            rival_trajs[r_i, :, 1] = ry + vy_rel * t_grid

        best_score = float("inf")
        best_d = 0.0
        best_wall_dist = float("inf")
        best_rival_dist = float("inf")
        candidate_scores: List[Tuple[float, float]] = []

        for d_target in d_candidates:
            d_val = float(d_target)
            d_prof = d_start + (d_val - d_start) * hermite
            arc_ego = ref_pts_ego + d_prof[:, None] * normals_ego

            # 1. LiDAR wall corridor clearance
            min_wall_dist = float("inf")
            wall_cost = 0.0
            if len(wall_pts) > 0:
                diffs_w = arc_ego[:, None, :] - wall_pts[None, :, :]
                dists_w = np.sqrt(np.sum(diffs_w * diffs_w, axis=2))
                min_wall_dist = float(np.min(dists_w))
                if min_wall_dist < self.wall_safe_dist_m:
                    wall_cost += 1200.0 + 600.0 * (self.wall_safe_dist_m - min_wall_dist)
                elif min_wall_dist < self.wall_buffer_dist_m:
                    pen = self.wall_buffer_dist_m - min_wall_dist
                    wall_cost += self.w_wall * (pen * pen)

            # 2. Multi-rival dynamic predicted clearance
            min_rival_dist = float("inf")
            rival_cost = 0.0
            for r_i in range(len(rivals_norm)):
                d_r = np.sqrt(np.sum((arc_ego - rival_trajs[r_i]) ** 2, axis=1))
                r_min = float(np.min(d_r))
                if r_min < min_rival_dist:
                    min_rival_dist = r_min
                if r_min < self.rival_safe_dist_m:
                    rival_cost += 950.0 + 450.0 * (self.rival_safe_dist_m - r_min)
                elif r_min < self.rival_buffer_dist_m:
                    pen = self.rival_buffer_dist_m - r_min
                    rival_cost += self.w_rival * (pen * pen)

            # 3. Smoothness, raceline preference, and directional hysteresis
            smooth_cost = self.w_smooth * abs(d_val - self.prev_d) + 0.35 * ((d_val - self.prev_d) ** 2)
            center_cost = self.w_center * (d_val * d_val)
            hyst_cost = 0.0
            if self.committed_side != 0 and (d_val * self.committed_side) < -0.04:
                hyst_cost = self.w_hysteresis

            total_cost = wall_cost + rival_cost + smooth_cost + center_cost + hyst_cost
            candidate_scores.append((round(d_val, 3), round(total_cost, 3)))

            if total_cost < best_score:
                best_score = total_cost
                best_d = d_val
                best_wall_dist = min_wall_dist
                best_rival_dist = min_rival_dist

        # Update hysteresis commitment
        if abs(best_d) >= 0.12:
            new_side = 1 if best_d > 0.0 else -1
            if new_side == self.committed_side:
                self.hold_steps += 1
            else:
                self.committed_side = new_side
                self.hold_steps = 1
        elif self.hold_steps > 0:
            self.hold_steps = max(0, self.hold_steps - 1)
            if self.hold_steps == 0:
                self.committed_side = 0

        # Smoothly slew-limit lateral offset output to prevent high-speed oscillation
        delta_d = float(np.clip(best_d - self.prev_d, -self.max_offset_slew_m, self.max_offset_slew_m))
        smooth_d = float(np.clip(self.prev_d + delta_d, -max_lat, max_lat))
        self.prev_d = smooth_d

        # Compute speed scale based on lateral maneuver and residual clearance
        speed_scale = 1.0
        if abs(smooth_d) > 0.08:
            speed_scale = min(speed_scale, 0.94)
        if best_rival_dist < self.rival_safe_dist_m:
            speed_scale = min(speed_scale, 0.55)
        elif best_rival_dist < 0.90:
            speed_scale = min(speed_scale, 0.78)
        if best_wall_dist < self.wall_safe_dist_m:
            speed_scale = min(speed_scale, 0.55)
        elif best_wall_dist < 0.48:
            speed_scale = min(speed_scale, 0.85)

        debug_info: Dict[str, Any] = {
            "active": True,
            "best_d": float(smooth_d),
            "target_d": float(best_d),
            "best_score": float(best_score),
            "min_rival_dist": float(best_rival_dist),
            "min_wall_dist": float(best_wall_dist),
            "committed_side": int(self.committed_side),
            "e_y_ego": float(e_y_ego),
            "candidates": candidate_scores,
        }
        return float(smooth_d), float(speed_scale), debug_info
