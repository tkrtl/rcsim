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
        self._rl_cache_key: Optional[Tuple[Any, ...]] = None
        self._rl_cache_val: Optional[Dict[str, Any]] = None

    def reset(self) -> None:
        """Reset lateral offset memory and directional hysteresis state."""
        self.prev_d = 0.0
        self.committed_side = 0
        self.hold_steps = 0
        self._clear_steps = 0
        self._rl_cache_key = None
        self._rl_cache_val = None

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

    def _get_raceline_geom(self, raceline: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
        if raceline is None:
            return None
        rl = np.asarray(raceline, dtype=np.float64)
        n = len(rl)
        if rl.ndim != 2 or n < 3 or rl.shape[1] != 2 or not np.all(np.isfinite(rl)):
            return None
        key = (id(raceline), rl.shape, float(rl[0, 0]), float(rl[0, 1]), float(rl[n // 2, 0]), float(rl[-1, 1]))
        if self._rl_cache_key == key and self._rl_cache_val is not None:
            return self._rl_cache_val

        nxt = np.roll(rl, -1, axis=0)
        prv = np.roll(rl, 1, axis=0)
        seg_vecs = nxt - rl
        seg_ds = np.maximum(np.linalg.norm(seg_vecs, axis=1), 1e-6)
        cum_s = np.concatenate([[0.0], np.cumsum(seg_ds)])
        total_len = max(float(cum_s[-1]), 1e-6)

        a = rl - prv
        b = nxt - rl
        c = nxt - prv
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        denom = np.maximum(
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(c, axis=1),
            1e-9,
        )
        kappa = 2.0 * cross / denom
        if len(kappa) >= 3:
            kappa = 0.25 * np.roll(kappa, 1) + 0.5 * kappa + 0.25 * np.roll(kappa, -1)

        tan_vecs = nxt - prv
        tan_norms = np.maximum(np.linalg.norm(tan_vecs, axis=1, keepdims=True), 1e-9)
        tangents = tan_vecs / tan_norms
        normals_w = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)

        geom = {
            "rl": rl,
            "n": n,
            "seg_vecs": seg_vecs,
            "seg_ds": seg_ds,
            "cum_s": cum_s,
            "total_len": total_len,
            "kappa": kappa,
            "tangents": tangents,
            "normals_w": normals_w,
            "rl_wrap": np.vstack([rl, rl[0:1]]),
            "nrm_wrap": np.vstack([normals_w, normals_w[0:1]]),
        }
        self._rl_cache_key = key
        self._rl_cache_val = geom
        return geom

    @staticmethod
    def _project_point_to_raceline(
        px: float,
        py: float,
        geom: Dict[str, Any],
    ) -> Tuple[float, float, int, float]:
        """Continuously project ``(px, py)`` onto adjacent closed-raceline segments.

        Returns ``(s_proj, d_proj, seg_idx, kappa_at_s)``.
        """
        rl = geom["rl"]
        n = geom["n"]
        seg_vecs = geom["seg_vecs"]
        seg_ds = geom["seg_ds"]
        cum_s = geom["cum_s"]
        total_len = geom["total_len"]
        normals_w = geom["normals_w"]
        kappa_arr = geom["kappa"]

        dx = rl[:, 0] - px
        dy = rl[:, 1] - py
        closest_idx = int(np.argmin(dx * dx + dy * dy))

        best_dist2 = float("inf")
        best_s = float(cum_s[closest_idx])
        best_d = 0.0
        best_seg = closest_idx
        best_kappa = float(kappa_arr[closest_idx])

        for seg_idx in ((closest_idx - 1) % n, closest_idx):
            p0x = float(rl[seg_idx, 0])
            p0y = float(rl[seg_idx, 1])
            svx = float(seg_vecs[seg_idx, 0])
            svy = float(seg_vecs[seg_idx, 1])
            sv_len2 = svx * svx + svy * svy
            if sv_len2 <= 1e-12:
                continue
            t_frac = max(0.0, min(1.0, ((px - p0x) * svx + (py - p0y) * svy) / sv_len2))
            proj_x = p0x + t_frac * svx
            proj_y = p0y + t_frac * svy
            dist2 = (px - proj_x) ** 2 + (py - proj_y) ** 2
            if dist2 < best_dist2:
                best_dist2 = dist2
                best_seg = seg_idx
                nxt_idx = (seg_idx + 1) % n
                best_s = (float(cum_s[seg_idx]) + t_frac * float(seg_ds[seg_idx])) % total_len
                nx = (1.0 - t_frac) * float(normals_w[seg_idx, 0]) + t_frac * float(normals_w[nxt_idx, 0])
                ny = (1.0 - t_frac) * float(normals_w[seg_idx, 1]) + t_frac * float(normals_w[nxt_idx, 1])
                n_len = math.hypot(nx, ny)
                if n_len > 1e-9:
                    nx /= n_len
                    ny /= n_len
                best_d = (px - proj_x) * nx + (py - proj_y) * ny
                best_kappa = (1.0 - t_frac) * float(kappa_arr[seg_idx]) + t_frac * float(kappa_arr[nxt_idx])

        return best_s, best_d, best_seg, best_kappa

    def _sample_closed_raceline_frame(
        self,
        ego_x: float,
        ego_y: float,
        ego_theta: float,
        raceline: Optional[np.ndarray],
        s_grid: np.ndarray,
    ) -> Tuple[float, np.ndarray, np.ndarray, Optional[Dict[str, Any]]]:
        """
        Return ``(e_y_ego, ref_pts_ego, normals_ego, cached_geom)`` along ``s_grid`` in ego frame.
        Falls back to a straight forward axis if ``raceline`` is omitted.
        """
        geom = self._get_raceline_geom(raceline)
        if geom is None:
            ref_pts = np.column_stack([s_grid, np.zeros_like(s_grid)])
            normals = np.tile(np.array([[0.0, 1.0]], dtype=np.float64), (len(s_grid), 1))
            return 0.0, ref_pts, normals, None

        cum_s = geom["cum_s"]
        total_len = geom["total_len"]

        s0, e_y_ego, _seg_e, _kappa_e = self._project_point_to_raceline(float(ego_x), float(ego_y), geom)
        s_queries = (s0 + s_grid) % total_len

        wx = np.interp(s_queries, cum_s, geom["rl_wrap"][:, 0])
        wy = np.interp(s_queries, cum_s, geom["rl_wrap"][:, 1])
        nx = np.interp(s_queries, cum_s, geom["nrm_wrap"][:, 0])
        ny = np.interp(s_queries, cum_s, geom["nrm_wrap"][:, 1])
        n_len = np.maximum(np.hypot(nx, ny), 1e-9)
        nx /= n_len
        ny /= n_len

        cos_t = math.cos(ego_theta)
        sin_t = math.sin(ego_theta)
        dw_x = wx - float(ego_x)
        dw_y = wy - float(ego_y)
        rel_x = cos_t * dw_x + sin_t * dw_y
        rel_y = -sin_t * dw_x + cos_t * dw_y
        rel_nx = cos_t * nx + sin_t * ny
        rel_ny = -sin_t * nx + cos_t * ny

        return e_y_ego, np.column_stack([rel_x, rel_y]), np.column_stack([rel_nx, rel_ny]), geom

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
        dt: float = 0.01,
    ) -> Tuple[float, float, Dict[str, Any]]:
        """
        Score 5-7 cubic-Hermite lateral offset trajectories and select the safest,
        smoothest overtake offset.

        Returns ``(best_lat_offset_m, speed_scale, debug_info)``.
        """
        if not (math.isfinite(ego_x) and math.isfinite(ego_y) and math.isfinite(ego_theta)):
            return 0.0, 0.8, {"fallback": 1.0}

        dt_safe = float(dt) if (math.isfinite(dt) and dt > 0.0) else 0.01
        eff_slew = self.max_offset_slew_m * max(0.2, min(5.0, dt_safe / 0.01))

        if max_lat_m is not None and math.isfinite(max_lat_m):
            max_lat = max(0.0, float(max_lat_m))
        else:
            max_lat = min(self.max_lat_default_m, max(0.0, float(half_width_m) - self.car_half_width_m - 0.18))

        rivals_norm = self._normalize_rivals(rivals)
        # Rejoin raceline smoothly once no rivals remain alongside/ahead of rx >= -0.15 m
        forward_rivals = [r for r in rivals_norm if r[0] >= -0.15 and math.hypot(r[0], r[1]) < 8.5]
        if max_lat <= 0.05 or not forward_rivals:
            self._clear_steps += 1
            if self._clear_steps >= self.clear_grace_steps:
                step_back = min(abs(self.prev_d), eff_slew)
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

        v_ego_true = max(0.0, float(ego_speed)) if math.isfinite(ego_speed) else 0.0
        v_eff = max(1.5, abs(float(ego_speed)) if math.isfinite(ego_speed) else 2.0)
        s_start = 0.25
        s_grid = np.linspace(s_start, self.s_horizon_m, self.horizon_samples, dtype=np.float64)
        u_grid = np.linspace(0.0, 1.0, self.horizon_samples, dtype=np.float64)
        hermite = 3.0 * (u_grid ** 2) - 2.0 * (u_grid ** 3)

        # Multi-step intercept-time prediction grid t_k in (0.15, 0.35, 0.60, 0.90, 1.25) s
        t_pred = np.asarray(self.pred_horizons_s, dtype=np.float64)

        e_y_ego, ref_pts_ego, normals_ego, geom = self._sample_closed_raceline_frame(
            ego_x, ego_y, ego_theta, raceline, s_grid
        )
        d_start = float(np.clip(0.5 * (e_y_ego + self.prev_d), -max_lat, max_lat))
        wall_pts = self._extract_wall_points_ego(scan, scan_angles, rivals_norm)

        d_candidates = np.linspace(-max_lat, max_lat, self.num_candidates, dtype=np.float64)
        n_cand = len(d_candidates)

        # Batched trajectory generation: arc_all has shape (C, H, 2)
        d_prof_all = d_start + (d_candidates[:, None] - d_start) * hermite[None, :]
        arc_all = ref_pts_ego[None, :, :] + d_prof_all[:, :, None] * normals_ego[None, :, :]

        # 1. Batched LiDAR wall corridor clearance across all C candidates
        if len(wall_pts) > 0:
            diffs_w = arc_all[:, :, None, :] - wall_pts[None, None, :, :]
            dists_w = np.sqrt(np.sum(diffs_w * diffs_w, axis=3))
            min_wall_c = np.min(dists_w, axis=(1, 2))
            wall_costs = np.zeros(n_cand, dtype=np.float64)
            bad_w = min_wall_c < self.wall_safe_dist_m
            buf_w = (~bad_w) & (min_wall_c < self.wall_buffer_dist_m)
            wall_costs[bad_w] = 1200.0 + 600.0 * (self.wall_safe_dist_m - min_wall_c[bad_w])
            wall_costs[buf_w] = self.w_wall * ((self.wall_buffer_dist_m - min_wall_c[buf_w]) ** 2)
        else:
            min_wall_c = np.full(n_cand, float("inf"), dtype=np.float64)
            wall_costs = np.zeros(n_cand, dtype=np.float64)

        # 2. Curved-Frenet (when raceline is available) + linear intercept rival trajectory predictions
        cos_e = math.cos(ego_theta)
        sin_e = math.sin(ego_theta)
        rival_costs = np.zeros(n_cand, dtype=np.float64)
        min_rival_c = np.full(n_cand, float("inf"), dtype=np.float64)
        min_int_c = np.full(n_cand, float("inf"), dtype=np.float64)

        for rx, ry, vx_rel, vy_rel in forward_rivals:
            t_list = [0.04, 0.08, 0.12, *t_pred]
            if vx_rel < -0.10 and rx > 0.0:
                t_list.append(min(2.5, -rx / vx_rel))
            t_arr = np.asarray(t_list, dtype=np.float64)

            s_k = np.clip(v_eff * t_arr, s_start, self.s_horizon_m)
            u_k = np.clip((s_k - s_start) / max(1e-6, self.s_horizon_m - s_start), 0.0, 1.0)
            herm_k = 3.0 * (u_k ** 2) - 2.0 * (u_k ** 3)
            # Shape (C, K): candidate lateral offset at each intercept time t_k
            d_pred_ck = d_start + (d_candidates[:, None] - d_start) * herm_k[None, :]

            if geom is not None:
                cum_s = geom["cum_s"]
                total_len = geom["total_len"]
                normals_w = geom["normals_w"]
                tangents = geom["tangents"]

                wr_x = ego_x + cos_e * rx - sin_e * ry
                wr_y = ego_y + sin_e * rx + cos_e * ry
                s_r0, d_r0, jr, kappa_r = self._project_point_to_raceline(wr_x, wr_y, geom)

                # Absolute rival world velocity components projected onto raceline tangent & normal
                vx_riv_e = v_ego_true + vx_rel
                vy_riv_e = vy_rel
                wv_x = cos_e * vx_riv_e - sin_e * vy_riv_e
                wv_y = sin_e * vx_riv_e + cos_e * vy_riv_e
                v_r_s = float(np.clip(wv_x * tangents[jr, 0] + wv_y * tangents[jr, 1], 0.0, 14.0))
                v_r_d = float(np.clip(wv_x * normals_w[jr, 0] + wv_y * normals_w[jr, 1], -2.5, 2.5))

                # Apex-closing rival intent prediction: when entering/in a corner outside the apex,
                # bias lateral velocity prediction smoothly toward the inside apex.
                apex_sign = 1.0 if kappa_r > 0.0 else -1.0
                if abs(kappa_r) > 0.06 and (d_r0 * apex_sign) < 0.35:
                    v_r_d_apex = apex_sign * min(0.9, 0.25 + 1.8 * abs(kappa_r))
                    v_r_d = float(np.clip(v_r_d + 0.55 * v_r_d_apex, -2.5, 2.5))

                # Ego future arc along raceline at t_arr vs rival curved future arc
                s_e0, _d_e0, _je, _kappa_e = self._project_point_to_raceline(ego_x, ego_y, geom)
                s_riv_k = s_r0 + v_r_s * t_arr
                ds_int = ((s_riv_k - (s_e0 + v_eff * t_arr) + 0.5 * total_len) % total_len) - 0.5 * total_len
                d_riv_k = d_r0 + v_r_d * np.minimum(t_arr, 0.65)
                d_int_ck = np.hypot(ds_int[None, :], d_riv_k[None, :] - d_pred_ck)

                # World-space predicted rival coordinates mapped back to ego frame for spatial check
                s_q_r = s_riv_k % total_len
                rx_w_k = np.interp(s_q_r, cum_s, geom["rl_wrap"][:, 0]) + d_riv_k * np.interp(
                    s_q_r, cum_s, geom["nrm_wrap"][:, 0]
                )
                ry_w_k = np.interp(s_q_r, cum_s, geom["rl_wrap"][:, 1]) + d_riv_k * np.interp(
                    s_q_r, cum_s, geom["nrm_wrap"][:, 1]
                )
                pts_r_ego = np.column_stack(
                    [
                        cos_e * (rx_w_k - ego_x) + sin_e * (ry_w_k - ego_y),
                        -sin_e * (rx_w_k - ego_x) + cos_e * (ry_w_k - ego_y),
                    ]
                )
            else:
                dx_int = rx + vx_rel * t_arr
                dy_int = (ry + e_y_ego + vy_rel * t_arr)[None, :] - d_pred_ck
                d_int_ck = np.hypot(dx_int[None, :], dy_int)
                pts_r_ego = (
                    np.column_stack(
                        [rx + vx_rel * np.concatenate([[0.0], t_pred]), ry + vy_rel * np.concatenate([[0.0], t_pred])]
                    )
                    if abs(vy_rel) < 0.45
                    else None
                )

            r_int_min_c = np.min(d_int_ck, axis=1)
            if pts_r_ego is not None:
                diffs_r = arc_all[:, :, None, :] - pts_r_ego[None, None, :, :]
                r_spatial_c = np.min(np.sqrt(np.sum(diffs_r * diffs_r, axis=3)), axis=(1, 2))
                r_min_c = np.minimum(r_int_min_c, r_spatial_c)
            else:
                r_min_c = r_int_min_c

            min_int_c = np.minimum(min_int_c, r_int_min_c)
            min_rival_c = np.minimum(min_rival_c, r_min_c)

            bad_r = r_min_c < self.rival_safe_dist_m
            buf_r = (~bad_r) & (r_min_c < self.rival_buffer_dist_m)
            rival_costs[bad_r] += 950.0 + 450.0 * (self.rival_safe_dist_m - r_min_c[bad_r])
            rival_costs[buf_r] += self.w_rival * ((self.rival_buffer_dist_m - r_min_c[buf_r]) ** 2)

            # Side-by-side pass-holding guard: never cut back toward a rival
            # that is still alongside or slightly ahead (-0.15 <= rx <= 0.95).
            if -0.15 <= rx <= 0.95 and abs(ry) < 1.25:
                sep = np.abs((ry + e_y_ego) - d_candidates)
                hold_lim = self.rival_buffer_dist_m * 0.72
                too_close = sep < hold_lim
                if np.any(too_close):
                    lat_pen = hold_lim - sep[too_close]
                    rival_costs[too_close] += 420.0 * lat_pen + 180.0 * (lat_pen * lat_pen)

        # 3. Batched smoothness, raceline preference, and directional hysteresis
        smooth_costs = self.w_smooth * np.abs(d_candidates - self.prev_d) + 0.35 * ((d_candidates - self.prev_d) ** 2)
        center_costs = self.w_center * (d_candidates * d_candidates)
        hyst_costs = np.zeros(n_cand, dtype=np.float64)
        if self.committed_side != 0:
            hyst_costs[(d_candidates * self.committed_side) < -0.04] = self.w_hysteresis

        total_costs = wall_costs + rival_costs + smooth_costs + center_costs + hyst_costs
        best_idx = int(np.argmin(total_costs))
        best_d = float(d_candidates[best_idx])
        best_score = float(total_costs[best_idx])
        best_wall_dist = float(min_wall_c[best_idx])
        best_rival_dist = float(min_rival_c[best_idx])
        best_intercept_dist = float(min_int_c[best_idx])
        candidate_scores = [
            (round(float(d_candidates[i]), 3), round(float(total_costs[i]), 3)) for i in range(n_cand)
        ]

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
        delta_d = float(np.clip(best_d - self.prev_d, -eff_slew, eff_slew))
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
