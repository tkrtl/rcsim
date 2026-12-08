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
    ForzaETH Predictive Spliner: generates 5-9 smooth lateral-offset trajectories
    using a cubic Hermite blend ``3*u^2 - 2*u^3`` over ``s_horizon`` and scores
    each candidate against:
    - LiDAR ray corridor wall clearance along the candidate arc,
    - Multi-step predicted rival positions at ``t_k in (0.15, 0.35, 0.60, 0.90, 1.25)`` s
      evaluating both intercept-time clearance and spatial corridor clearance,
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
        pred_horizons_s: Sequence[float] = (0.15, 0.35, 0.60, 0.90, 1.25),
        clear_grace_steps: int = 4,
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
        self.pred_horizons_s = tuple(float(t) for t in pred_horizons_s if float(t) > 0.0) or (
            0.15, 0.35, 0.60, 0.90, 1.25
        )
        self.clear_grace_steps = max(1, int(clear_grace_steps))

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
        # Rejoin raceline smoothly once no rivals remain ahead of rx >= -0.15 m
        forward_rivals = [r for r in rivals_norm if r[0] >= -0.15 and math.hypot(r[0], r[1]) < 8.5]
        if max_lat <= 0.05 or not forward_rivals:
            self._clear_steps += 1
            if self._clear_steps >= self.clear_grace_steps:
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
        s_start = 0.25
        s_grid = np.linspace(s_start, self.s_horizon_m, self.horizon_samples, dtype=np.float64)
        u_grid = np.linspace(0.0, 1.0, self.horizon_samples, dtype=np.float64)
        hermite = 3.0 * (u_grid ** 2) - 2.0 * (u_grid ** 3)

        # Multi-step intercept-time prediction grid t_k in (0.15, 0.35, 0.60, 0.90, 1.25) s
        t_pred = np.asarray(self.pred_horizons_s, dtype=np.float64)
        s_pred = np.clip(v_eff * t_pred, s_start, self.s_horizon_m)
        u_pred = np.clip((s_pred - s_start) / max(1e-6, self.s_horizon_m - s_start), 0.0, 1.0)
        hermite_pred = 3.0 * (u_pred ** 2) - 2.0 * (u_pred ** 3)

        e_y_ego, ref_pts_ego, normals_ego = self._sample_closed_raceline_frame(
            ego_x, ego_y, ego_theta, raceline, s_grid
        )
        d_start = float(np.clip(0.5 * (e_y_ego + self.prev_d), -max_lat, max_lat))
        wall_pts = self._extract_wall_points_ego(scan, scan_angles, rivals_norm)

        d_candidates = np.linspace(-max_lat, max_lat, self.num_candidates, dtype=np.float64)

        # Precompute multi-step intercept times per rival: t_k in pred_horizons_s plus
        # longitudinal crossing time t_cross when closing (vx_rel < -0.1, rx > 0).
        n_r = len(forward_rivals)
        rival_eval_times: List[np.ndarray] = []
        rival_d_preds: List[np.ndarray] = []
        rival_world_pts: List[np.ndarray] = []
        for rx, ry, vx_rel, vy_rel in forward_rivals:
            t_list = [0.04, 0.08, 0.12, *t_pred]
            if vx_rel < -0.10 and rx > 0.0:
                t_cross = min(2.5, -rx / vx_rel)
                t_list.append(t_cross)
            t_arr = np.asarray(t_list, dtype=np.float64)
            rival_eval_times.append(t_arr)

            s_k = np.clip(v_eff * t_arr, s_start, self.s_horizon_m)
            u_k = np.clip((s_k - s_start) / max(1e-6, self.s_horizon_m - s_start), 0.0, 1.0)
            rival_d_preds.append(3.0 * (u_k ** 2) - 2.0 * (u_k ** 3))

            # Spatial corridor check only for non-crossing corridor obstacles (|vy_rel| < 0.45);
            # fast lateral crossers are evaluated strictly at matched intercept times so old lanes are not ghosted.
            if abs(vy_rel) < 0.45:
                pts_r = np.column_stack(
                    [rx + vx_rel * np.concatenate([[0.0], t_pred]), ry + vy_rel * np.concatenate([[0.0], t_pred])]
                )
            else:
                pts_r = None
            rival_world_pts.append(pts_r)

        best_score = float("inf")
        best_d = 0.0
        best_wall_dist = float("inf")
        best_rival_dist = float("inf")
        best_intercept_dist = float("inf")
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

            # 2. Multi-step predictive rival clearance (intercept-time + corridor clearance)
            min_rival_dist = float("inf")
            min_int_dist = float("inf")
            rival_cost = 0.0
            for r_i, (rx, ry, vx_rel, vy_rel) in enumerate(forward_rivals):
                t_arr = rival_eval_times[r_i]
                d_pred_r = d_start + (d_val - d_start) * rival_d_preds[r_i]

                dx_int = rx + vx_rel * t_arr
                dy_int = (ry + e_y_ego + vy_rel * t_arr) - d_pred_r
                d_int = np.hypot(dx_int, dy_int)
                r_int_min = float(np.min(d_int))

                if rival_world_pts[r_i] is not None:
                    diffs_r = arc_ego[:, None, :] - rival_world_pts[r_i][None, :, :]
                    d_spatial = np.sqrt(np.sum(diffs_r * diffs_r, axis=2))
                    r_spatial_min = float(np.min(d_spatial))
                    r_min = min(r_int_min, r_spatial_min)
                else:
                    r_min = r_int_min
                if r_int_min < min_int_dist:
                    min_int_dist = r_int_min
                if r_min < min_rival_dist:
                    min_rival_dist = r_min

                if r_min < self.rival_safe_dist_m:
                    rival_cost += 950.0 + 450.0 * (self.rival_safe_dist_m - r_min)
                elif r_min < self.rival_buffer_dist_m:
                    pen = self.rival_buffer_dist_m - r_min
                    rival_cost += self.w_rival * (pen * pen)

                # Side-by-side pass-holding guard: never cut back toward a rival
                # that is still alongside or slightly ahead (-0.15 <= rx <= 0.95).
                if -0.15 <= rx <= 0.95 and abs(ry) < 1.25:
                    target_sep = abs((ry + e_y_ego) - d_val)
                    if target_sep < self.rival_buffer_dist_m * 0.72:
                        lat_pen = (self.rival_buffer_dist_m * 0.72) - target_sep
                        rival_cost += 420.0 * lat_pen + 180.0 * (lat_pen * lat_pen)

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
                best_intercept_dist = min_int_dist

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

        # Keep speed high (0.95-1.0) when passing corridor clearance >= 0.72 m is confirmed
        speed_scale = 1.0
        if best_rival_dist < self.rival_safe_dist_m:
            speed_scale = min(speed_scale, 0.55)
        elif best_rival_dist < 0.72:
            speed_scale = min(speed_scale, 0.78)
        elif abs(smooth_d) > 0.08 and best_rival_dist < 0.90:
            speed_scale = min(speed_scale, 0.96)
        if best_wall_dist < self.wall_safe_dist_m:
            speed_scale = min(speed_scale, 0.55)
        elif best_wall_dist < 0.45:
            speed_scale = min(speed_scale, 0.85)

        debug_info: Dict[str, Any] = {
            "active": True,
            "best_d": float(smooth_d),
            "target_d": float(best_d),
            "best_score": float(best_score),
            "min_rival_dist": float(best_rival_dist),
            "min_intercept_dist": float(best_intercept_dist),
            "min_wall_dist": float(best_wall_dist),
            "committed_side": int(self.committed_side),
            "e_y_ego": float(e_y_ego),
            "candidates": candidate_scores,
        }
        return float(smooth_d), float(speed_scale), debug_info
