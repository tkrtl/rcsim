"""
Discrete-time LQR lateral tracking controller with exact Ackermann curvature
feedforward, speed-scheduled preview lookahead, and lateral-acceleration speed cap.
"""

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np


def _wrap_angle(angle: float) -> float:
    return ((float(angle) + math.pi) % (2.0 * math.pi)) - math.pi


def _cyclic_smooth_1d(arr: np.ndarray, passes: int = 1) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).copy()
    n = len(out)
    if n < 3:
        return out
    for _ in range(max(0, int(passes))):
        out = 0.2 * np.roll(out, 1) + 0.6 * out + 0.2 * np.roll(out, -1)
    return out


class RacelineLQRController:
    """
    Closed-loop LQR lateral controller for closed raceline trajectories.

    Models discrete-time linearized bicycle lateral error dynamics ``x = [e_y, e_psi]``
    around ``(v, kappa_ref)``, solves the discrete algebraic Riccati equation (DARE)
    via pure-NumPy fixed-point iteration, adds exact Ackermann curvature feedforward
    ``delta_ff = atan(L * kappa_ref)``, and caps target speed by lateral grip
    ``sqrt(mu_lat * g / |kappa|)``.
    """

    def __init__(
        self,
        q_ey: float = 0.80,
        q_epsi: float = 0.90,
        r_steer: float = 1.80,
        n_dare_iters: int = 30,
        mu_lat: float = 0.92,
        preview_base_m: float = 0.50,
        preview_speed_gain: float = 0.12,
        preview_max_m: float = 1.75,
        speed_scale: float = 1.0,
        v_min_ctrl: float = 1.2,
        err_speed_damp_ey: float = 0.22,
        err_speed_damp_epsi: float = 0.35,
        gravity: float = 9.81,
        max_lat_accel_mps2: Optional[float] = None,
    ) -> None:
        self.q_ey = max(1e-4, float(q_ey))
        self.q_epsi = max(1e-4, float(q_epsi))
        self.r_steer = max(1e-4, float(r_steer))
        self.n_dare_iters = max(5, int(n_dare_iters))
        self.mu_lat = max(0.1, float(mu_lat))
        self.preview_base_m = max(0.0, float(preview_base_m))
        self.preview_speed_gain = max(0.0, float(preview_speed_gain))
        self.preview_max_m = max(0.0, float(preview_max_m))
        self.speed_scale = max(0.1, float(speed_scale))
        self.v_min_ctrl = max(0.25, float(v_min_ctrl))
        self.err_speed_damp_ey = max(0.0, float(err_speed_damp_ey))
        self.err_speed_damp_epsi = max(0.0, float(err_speed_damp_epsi))
        self.gravity = max(1.0, float(gravity))
        self.max_lat_accel_mps2 = (
            max(0.5, float(max_lat_accel_mps2))
            if (max_lat_accel_mps2 is not None and math.isfinite(max_lat_accel_mps2))
            else None
        )

        self._geom_cache_key: Optional[Tuple[Any, ...]] = None
        self._geom_cache_val: Optional[Dict[str, Any]] = None

    @staticmethod
    def _build_raceline_geometry(raceline: np.ndarray) -> Dict[str, Any]:
        pts = np.asarray(raceline, dtype=np.float64)
        n = len(pts)
        nxt = np.roll(pts, -1, axis=0)
        prv = np.roll(pts, 1, axis=0)

        seg_vecs = nxt - pts
        seg_ds = np.linalg.norm(seg_vecs, axis=1)
        seg_ds_safe = np.maximum(seg_ds, 1e-6)
        seg_unit = seg_vecs / seg_ds_safe[:, None]

        cum_s = np.concatenate([[0.0], np.cumsum(seg_ds_safe)])
        total_len = float(cum_s[-1])

        # Signed Menger curvature at each vertex
        a = pts - prv
        b = nxt - pts
        c = nxt - prv
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        denom = np.maximum(
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(c, axis=1),
            1e-9,
        )
        kappa_raw = 2.0 * cross / denom
        kappa = _cyclic_smooth_1d(kappa_raw, passes=4)

        tan_vecs = nxt - prv
        tan_norms = np.maximum(np.linalg.norm(tan_vecs, axis=1, keepdims=True), 1e-9)
        tangents = tan_vecs / tan_norms

        return {
            "pts": pts,
            "n": n,
            "seg_vecs": seg_vecs,
            "seg_ds": seg_ds_safe,
            "seg_unit": seg_unit,
            "cum_s": cum_s,
            "total_len": max(total_len, 1e-6),
            "kappa": kappa,
            "tangents": tangents,
        }

    def _get_geometry(self, raceline: np.ndarray) -> Dict[str, Any]:
        n = len(raceline)
        key = (
            id(raceline),
            raceline.shape,
            float(raceline[0, 0]),
            float(raceline[0, 1]),
            float(raceline[n // 2, 0]),
            float(raceline[-1, 1]),
        )
        if self._geom_cache_key != key or self._geom_cache_val is None:
            self._geom_cache_val = self._build_raceline_geometry(raceline)
            self._geom_cache_key = key
        return self._geom_cache_val

    def _solve_dare_gain(
        self,
        v_ctrl: float,
        wheelbase: float,
        kappa_ref: float,
        dt: float,
    ) -> Tuple[float, float, float]:
        """Solve 2-state lateral DARE via allocation-free scalar Riccati iteration."""
        delta_ff = math.atan(wheelbase * kappa_ref)
        cos_ff = max(0.35, math.cos(delta_ff))
        l_eff = max(0.05, wheelbase * (cos_ff * cos_ff))

        v_dt = v_ctrl * dt
        b1 = v_dt / l_eff
        b0 = 0.5 * v_dt * b1

        q0 = self.q_ey
        q1 = self.q_epsi
        r_val = self.r_steer

        p00 = q0
        p01 = 0.0
        p11 = q1
        k0 = 0.0
        k1 = 0.0
        for _ in range(self.n_dare_iters):
            g0 = b0 * p00 + b1 * p01
            g1 = b0 * p01 + b1 * p11
            denom = g0 * b0 + g1 * b1 + r_val
            if denom < 1e-12:
                denom = 1e-12
            inv_denom = 1.0 / denom
            k0 = g0 * inv_denom
            k1 = (g0 * v_dt + g1) * inv_denom

            a00 = 1.0 - b0 * k0
            a01 = v_dt - b0 * k1
            a10 = -b1 * k0
            a11 = 1.0 - b1 * k1

            t00 = p00 * a00 + p01 * a10
            t01 = p00 * a01 + p01 * a11
            t10 = p01 * a00 + p11 * a10
            t11 = p01 * a01 + p11 * a11

            pn00 = q0 + a00 * t00 + a10 * t10 + r_val * k0 * k0
            pn01 = a00 * t01 + a10 * t11 + r_val * k0 * k1
            pn11 = q1 + a01 * t01 + a11 * t11 + r_val * k1 * k1

            dmax = max(abs(pn00 - p00), abs(pn01 - p01), abs(pn11 - p11))
            p00, p01, p11 = pn00, pn01, pn11
            if dmax < 1e-7:
                break

        return delta_ff, k0, k1

    @staticmethod
    def _sample_closed_scalar(arr: np.ndarray, cum_s: np.ndarray, total_len: float, s_query: float) -> float:
        sq = float(s_query) % total_len
        n = len(arr)
        i0 = int(np.searchsorted(cum_s, sq, side="right")) - 1
        if i0 < 0:
            i0 = 0
        elif i0 >= n:
            i0 = n - 1
        s0 = float(cum_s[i0])
        s1 = float(cum_s[i0 + 1])
        span = s1 - s0
        if span <= 1e-12:
            return float(arr[i0])
        t = (sq - s0) / span
        if t <= 0.0:
            return float(arr[i0])
        if t >= 1.0:
            return float(arr[(i0 + 1) % n])
        v0 = float(arr[i0])
        v1 = float(arr[(i0 + 1) % n])
        return v0 + t * (v1 - v0)

    def compute_control(
        self,
        pose_x: float,
        pose_y: float,
        pose_theta: float,
        speed_mps: float,
        raceline: np.ndarray,
        speeds: np.ndarray,
        wheelbase: float,
        s_min: float,
        s_max: float,
        lateral_offset_m: float = 0.0,
        dt: float = 0.01,
        mu_est: Optional[float] = None,
    ) -> Tuple[float, float, Dict[str, float]]:
        """
        Compute steering angle (rad) and target speed (m/s) along a closed raceline.

        Returns ``(steer_rad, target_speed_mps, debug_info)``.
        """
        s_lo = float(min(s_min, s_max)) if (math.isfinite(s_min) and math.isfinite(s_max)) else -0.4189
        s_hi = float(max(s_min, s_max)) if (math.isfinite(s_min) and math.isfinite(s_max)) else 0.4189

        if not (math.isfinite(pose_x) and math.isfinite(pose_y) and math.isfinite(pose_theta)):
            return 0.0, 0.0, {"fallback": 1.0, "nan_pose": 1.0}

        rl_arr = np.asarray(raceline, dtype=np.float64)
        spd_arr = np.asarray(speeds, dtype=np.float64).ravel()
        if rl_arr.ndim != 2 or rl_arr.shape[0] < 3 or rl_arr.shape[1] != 2 or not np.all(np.isfinite(rl_arr)):
            return 0.0, 1.5, {"fallback": 1.0, "bad_raceline": 1.0}

        wb = max(0.05, float(wheelbase)) if math.isfinite(wheelbase) else 0.3302
        dt_safe = float(np.clip(dt, 1e-4, 0.5)) if math.isfinite(dt) else 0.01
        v_raw = float(speed_mps) if math.isfinite(speed_mps) else 0.0
        lat_off = float(lateral_offset_m) if math.isfinite(lateral_offset_m) else 0.0

        geom = self._get_geometry(rl_arr)
        pts = geom["pts"]
        n = geom["n"]
        seg_vecs = geom["seg_vecs"]
        seg_ds = geom["seg_ds"]
        cum_s = geom["cum_s"]
        total_len = geom["total_len"]
        kappa_arr = geom["kappa"]
        tangents = geom["tangents"]

        dx = pts[:, 0] - float(pose_x)
        dy = pts[:, 1] - float(pose_y)
        d2 = dx * dx + dy * dy
        closest_idx = int(np.argmin(d2))

        # Project ego pose onto adjacent segments to obtain smooth arc-length coordinates
        pose_vec = np.array([float(pose_x), float(pose_y)], dtype=np.float64)
        best_dist2 = float("inf")
        best_proj = pts[closest_idx]
        best_s = float(cum_s[closest_idx])
        best_tan = tangents[closest_idx]

        for seg_idx in ((closest_idx - 1) % n, closest_idx):
            p0 = pts[seg_idx]
            sv = seg_vecs[seg_idx]
            sv_len2 = float(sv[0] * sv[0] + sv[1] * sv[1])
            if sv_len2 <= 1e-12:
                continue
            t_frac = float(np.clip(np.dot(pose_vec - p0, sv) / sv_len2, 0.0, 1.0))
            proj = p0 + t_frac * sv
            dist2 = float(np.sum((pose_vec - proj) ** 2))
            if dist2 < best_dist2:
                best_dist2 = dist2
                best_proj = proj
                best_s = (float(cum_s[seg_idx]) + t_frac * float(seg_ds[seg_idx])) % total_len
                t_interp = (1.0 - t_frac) * tangents[seg_idx] + t_frac * tangents[(seg_idx + 1) % n]
                t_norm = float(np.linalg.norm(t_interp))
                best_tan = (t_interp / t_norm) if t_norm > 1e-9 else geom["seg_unit"][seg_idx]

        n_left = np.array([-best_tan[1], best_tan[0]], dtype=np.float64)
        e_y_raw = float(np.dot(pose_vec - best_proj, n_left))
        e_y = e_y_raw - lat_off

        theta_ref = math.atan2(float(best_tan[1]), float(best_tan[0]))
        e_psi = _wrap_angle(float(pose_theta) - theta_ref)

        # Speed-scheduled preview lookahead for curvature anticipation & target speed
        v_abs = abs(v_raw)
        preview_m = float(
            np.clip(
                self.preview_base_m + self.preview_speed_gain * v_abs,
                0.0,
                self.preview_max_m,
            )
        )
        kappa_proj = self._sample_closed_scalar(kappa_arr, cum_s, total_len, best_s)
        kappa_prev = self._sample_closed_scalar(kappa_arr, cum_s, total_len, best_s + preview_m)
        kappa_ref = 0.60 * kappa_proj + 0.40 * kappa_prev

        # Curvature-compensated heading preview: exact zero bias on steady circles,
        # smooth turn-in anticipation entering sharp hairpins.
        hdg_prev_m = 0.50 * preview_m
        if hdg_prev_m > 1e-3:
            tan_ahead_x = self._sample_closed_scalar(tangents[:, 0], cum_s, total_len, best_s + hdg_prev_m)
            tan_ahead_y = self._sample_closed_scalar(tangents[:, 1], cum_s, total_len, best_s + hdg_prev_m)
            theta_ahead = math.atan2(tan_ahead_y, tan_ahead_x)
            theta_eff = _wrap_angle(theta_ahead - kappa_proj * hdg_prev_m)
            e_psi = _wrap_angle(float(pose_theta) - theta_eff)

        v_ctrl = max(v_abs, self.v_min_ctrl)
        delta_ff, k_ey, k_epsi = self._solve_dare_gain(v_ctrl, wb, kappa_ref, dt_safe)
        ey_eff = 0.55 * math.tanh(e_y / 0.55)
        u_fb = -(k_ey * ey_eff + k_epsi * e_psi)
        steer_raw = delta_ff + u_fb
        if not math.isfinite(steer_raw):
            steer_raw = 0.0
        steer_rad = float(np.clip(steer_raw, s_lo, s_hi))

        # Target speed: follow pre-optimized GGV speeds over short preview arc;
        # apply lateral grip cap only if speeds are missing or tracking error |e_y| > 0.55m.
        has_valid_speeds = len(spd_arr) == n and bool(np.any(np.isfinite(spd_arr)))
        if has_valid_speeds:
            finite_spds = np.where(np.isfinite(spd_arr), spd_arr, 2.0)
            mean_ds = total_len / max(1, n)
            brake_lookahead_m = max(0.45, 0.08 * v_abs + 0.008 * v_abs * v_abs)
            horizon_pts = max(2, min(n, int(math.ceil(brake_lookahead_m / max(mean_ds, 0.05))) + 1))
            base_speed = float(min(finite_spds[(closest_idx + k) % n] for k in range(horizon_pts)))
            v_prof_max = float(np.max(finite_spds)) * self.speed_scale
        else:
            base_speed = 3.0
            v_prof_max = 6.5 * self.speed_scale

        mu_nom = max(0.2, float(self.mu_lat))
        has_mu_drop = False
        if mu_est is not None and math.isfinite(mu_est):
            mu_eff = max(0.30, min(mu_nom, float(mu_est)))
            has_mu_drop = mu_eff < 0.98 * mu_nom
        else:
            mu_eff = mu_nom
        kappa_eff = max(abs(kappa_proj), abs(kappa_ref), 1e-4)
        a_lat_lim = (
            min(self.max_lat_accel_mps2, mu_eff * self.gravity)
            if (self.max_lat_accel_mps2 is not None and has_mu_drop)
            else (
                self.max_lat_accel_mps2
                if self.max_lat_accel_mps2 is not None
                else (mu_eff * self.gravity)
            )
        )
        v_lat_cap = math.sqrt(a_lat_lim / kappa_eff)

        ey_excess = max(0.0, abs(e_y) - 0.55)
        epsi_excess = max(0.0, abs(e_psi) - 0.28)
        err_damp = math.exp(
            -self.err_speed_damp_ey * ey_excess - self.err_speed_damp_epsi * epsi_excess
        )
        raw_speed = (
            base_speed
            if (has_valid_speeds and abs(e_y) <= 0.55 and not has_mu_drop)
            else min(base_speed, v_lat_cap)
        )
        target_speed = raw_speed * self.speed_scale * err_damp
        if not math.isfinite(target_speed):
            target_speed = 1.5
        target_speed = float(np.clip(target_speed, 0.4, max(0.4, v_prof_max)))

        debug_info: Dict[str, float] = {
            "e_y": float(e_y),
            "e_psi": float(e_psi),
            "kappa_ref": float(kappa_ref),
            "delta_ff": float(delta_ff),
            "u_fb": float(u_fb),
            "k_ey": float(k_ey),
            "k_epsi": float(k_epsi),
            "preview_m": float(preview_m),
            "v_lat_cap": float(v_lat_cap),
            "mu_eff": float(mu_eff),
            "closest_idx": float(closest_idx),
        }
        return steer_rad, target_speed, debug_info
