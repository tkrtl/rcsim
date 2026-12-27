"""
ForzaETH Model- and Acceleration-based Pursuit (MAP) controller with dynamic
single-track steady-state tire lookup table (Becker et al., ETH Zurich).
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Module-level cache keyed by rounded tire/vehicle parameters
_TIRE_LUT_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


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


class DynamicTireLookupTable:
    """
    2D steady-state cornering lookup table ``(v_x, a_lat) -> delta`` derived from
    the dynamic single-track bicycle model with Pacejka-saturated lateral tire
    forces and steady-state yaw moment balance ``l_f F_yf cos(delta) = l_r F_yr``.

    Each velocity slice is truncated at its lateral-grip peak ``delta_peak(v_x)``
    so unstable post-peak drift angles are never commanded.
    """

    def __init__(
        self,
        mu: float = 1.0489,
        C_Sf: float = 4.718,
        C_Sr: float = 5.4562,
        lf: float = 0.15875,
        lr: float = 0.17145,
        m: float = 3.74,
        I: float = 0.04712,
        g: float = 9.81,
        s_max: float = 0.4189,
        v_min: float = 0.8,
        v_max: float = 16.0,
        n_v: int = 65,
        n_delta: int = 85,
        pacejka_c: float = 1.55,
        tire_model: str = "pacejka",
    ) -> None:
        tire_mode = str(tire_model).strip().lower()
        if tire_mode not in ("pacejka", "linear"):
            raise ValueError(f"Unsupported tire_model {tire_model!r}; expected 'pacejka' or 'linear'")
        self.mu = max(0.1, float(mu))
        self.C_Sf = max(0.2, float(C_Sf))
        self.C_Sr = max(0.2, float(C_Sr))
        self.lf = max(0.02, float(lf))
        self.lr = max(0.02, float(lr))
        self.L = self.lf + self.lr
        self.m = max(0.2, float(m))
        self.I = max(1e-4, float(I))
        self.g = max(1.0, float(g))
        self.s_max = max(0.05, float(s_max))
        self.v_min = max(0.3, float(v_min))
        self.v_max = max(self.v_min + 0.5, float(v_max))
        self.n_v = max(16, int(n_v))
        self.n_delta = max(24, int(n_delta))
        self.pacejka_c = max(1.05, min(1.95, float(pacejka_c)))
        self.tire_model = tire_mode

        # Static axle normal loads
        self.F_zf = self.m * self.g * (self.lr / self.L)
        self.F_zr = self.m * self.g * (self.lf / self.L)

        cache_key = (
            round(self.mu, 5),
            round(self.C_Sf, 5),
            round(self.C_Sr, 5),
            round(self.lf, 5),
            round(self.lr, 5),
            round(self.m, 5),
            round(self.I, 5),
            round(self.g, 5),
            round(self.s_max, 5),
            round(self.v_min, 4),
            round(self.v_max, 4),
            self.n_v,
            self.n_delta,
            round(self.pacejka_c, 4),
            self.tire_model,
        )
        cached = _TIRE_LUT_CACHE.get(cache_key)
        if cached is None:
            cached = self._build_table()
            _TIRE_LUT_CACHE[cache_key] = cached

        self.v_grid: np.ndarray = cached["v_grid"]
        self.delta_grid: np.ndarray = cached["delta_grid"]
        self._alat_curves: List[np.ndarray] = cached["alat_curves"]
        self._delta_curves: List[np.ndarray] = cached["delta_curves"]
        self._beta_curves: List[np.ndarray] = cached["beta_curves"]
        self.delta_peaks: np.ndarray = cached["delta_peaks"]
        self.alat_peaks: np.ndarray = cached["alat_peaks"]

    def _solve_steady_state(
        self, vx: float, delta: float, beta_init: float, r_init: float
    ) -> Tuple[float, float, float]:
        """Solve steady-state (beta, r) for fixed (v_x, delta) via damped Newton."""
        mu = self.mu
        Fzf = self.F_zf
        Fzr = self.F_zr
        lf = self.lf
        lr = self.lr
        m = self.m
        I_z = self.I
        C = self.pacejka_c
        Bf = self.C_Sf / C
        Br = self.C_Sr / C
        cos_d = math.cos(delta)

        beta = beta_init
        r = r_init
        eps = 1e-5

        def _residual(b: float, rr: float) -> Tuple[float, float]:
            vx_c = max(0.15, vx * math.cos(b))
            vy_s = vx * math.sin(b)
            af = delta - math.atan2(vy_s + lf * rr, vx_c)
            ar = -math.atan2(vy_s - lr * rr, vx_c)
            Fyf = mu * Fzf * math.sin(C * math.atan(Bf * af))
            Fyr = mu * Fzr * math.sin(C * math.atan(Br * ar))
            f1 = (Fyf * cos_d + Fyr) / (m * vx) - rr
            f2 = (lf * Fyf * cos_d - lr * Fyr) / I_z
            return f1, f2

        for _ in range(36):
            f1, f2 = _residual(beta, r)
            if abs(f1) < 1e-6 and abs(f2) < 1e-5:
                break
            f1_b, f2_b = _residual(beta + eps, r)
            f1_r, f2_r = _residual(beta, r + eps)
            j11 = (f1_b - f1) / eps
            j12 = (f1_r - f1) / eps
            j21 = (f2_b - f2) / eps
            j22 = (f2_r - f2) / eps
            det = j11 * j22 - j12 * j21
            if abs(det) < 1e-12:
                break
            db = (-f1 * j22 + f2 * j12) / det
            dr = (-j11 * f2 + j21 * f1) / det
            scale = min(1.0, 0.05 / max(abs(db), 1e-9), 0.6 / max(abs(dr), 1e-9))
            beta = max(-0.75, min(0.75, beta + scale * db))
            r += scale * dr

        return vx * r, beta, r

    def _build_table(self) -> Dict[str, Any]:
        v_grid = np.linspace(self.v_min, self.v_max, self.n_v, dtype=np.float64)
        delta_grid = np.linspace(0.0, self.s_max, self.n_delta, dtype=np.float64)

        alat_curves: List[np.ndarray] = []
        delta_curves: List[np.ndarray] = []
        beta_curves: List[np.ndarray] = []
        delta_peaks = np.zeros(self.n_v, dtype=np.float64)
        alat_peaks = np.zeros(self.n_v, dtype=np.float64)

        Cf_tot = self.mu * self.C_Sf * self.F_zf
        Cr_tot = self.mu * self.C_Sr * self.F_zr
        k_us = (self.m / self.L) * (self.lr / max(1e-6, Cf_tot) - self.lf / max(1e-6, Cr_tot))
        ay_grip_max = self.mu * self.g

        for iv, vx in enumerate(v_grid):
            if self.tire_model == "linear":
                vx_f = float(vx)
                vx2 = vx_f * vx_f
                denom_lin = max(0.05 * self.L, self.L + k_us * vx2)
                ay_smax = self.s_max * vx2 / denom_lin
                ay_pk = min(ay_grip_max, ay_smax)
                delta_pk = min(self.s_max, ay_pk * denom_lin / max(1e-6, vx2))
                d_slice = np.linspace(0.0, max(1e-4, delta_pk), self.n_delta, dtype=np.float64)
                a_slice = d_slice * (vx2 / denom_lin)
                b_slice = (self.lr * a_slice) / max(1e-6, vx2) - (self.m * a_slice * self.lf) / (
                    self.L * max(1e-6, Cr_tot)
                )
                a_slice[0] = 0.0
                b_slice[0] = 0.0
                a_slice = np.maximum.accumulate(a_slice)
                alat_curves.append(a_slice)
                delta_curves.append(d_slice)
                beta_curves.append(b_slice)
                delta_peaks[iv] = float(d_slice[-1])
                alat_peaks[iv] = float(a_slice[-1])
                continue

            alats = np.zeros(self.n_delta, dtype=np.float64)
            betas = np.zeros(self.n_delta, dtype=np.float64)
            beta_w = 0.0
            r_w = 0.0
            for j, delta in enumerate(delta_grid):
                if j == 0:
                    alats[0] = 0.0
                    betas[0] = 0.0
                    continue
                ay, beta_w, r_w = self._solve_steady_state(float(vx), float(delta), beta_w, r_w)
                alats[j] = max(0.0, ay)
                betas[j] = beta_w

            # Truncate strictly at the grip peak so post-peak drift is excluded
            pk = int(np.argmax(alats))
            if pk < 1:
                pk = 1
            a_slice = alats[: pk + 1].copy()
            d_slice = delta_grid[: pk + 1].copy()
            b_slice = betas[: pk + 1].copy()
            # Ensure strictly non-decreasing lateral acceleration along slice
            a_slice = np.maximum.accumulate(a_slice)

            alat_curves.append(a_slice)
            delta_curves.append(d_slice)
            beta_curves.append(b_slice)
            delta_peaks[iv] = float(d_slice[-1])
            alat_peaks[iv] = float(a_slice[-1])

        return {
            "v_grid": v_grid,
            "delta_grid": delta_grid,
            "alat_curves": alat_curves,
            "delta_curves": delta_curves,
            "beta_curves": beta_curves,
            "delta_peaks": delta_peaks,
            "alat_peaks": alat_peaks,
        }

    def delta_peak(self, v_x: float) -> float:
        """Return peak stable steering angle (rad) at longitudinal speed ``v_x``."""
        vx_q = float(np.clip(abs(v_x) if math.isfinite(v_x) else self.v_min, self.v_min, self.v_max))
        return float(np.interp(vx_q, self.v_grid, self.delta_peaks))

    def max_lat_accel(self, v_x: float) -> float:
        """Return peak steady-state lateral acceleration (m/s^2) at speed ``v_x``."""
        vx_q = float(np.clip(abs(v_x) if math.isfinite(v_x) else self.v_min, self.v_min, self.v_max))
        return float(np.interp(vx_q, self.v_grid, self.alat_peaks))

    def _lookup_table_only(self, vx_abs: float, ay_abs: float) -> float:
        vx_q = min(max(vx_abs, self.v_min), self.v_max)
        idx = int(np.searchsorted(self.v_grid, vx_q, side="right")) - 1
        idx = max(0, min(len(self.v_grid) - 2, idx))
        v0 = float(self.v_grid[idx])
        v1 = float(self.v_grid[idx + 1])
        alpha = float(np.clip((vx_q - v0) / max(1e-9, v1 - v0), 0.0, 1.0))

        d0 = float(np.interp(ay_abs, self._alat_curves[idx], self._delta_curves[idx]))
        d1 = float(np.interp(ay_abs, self._alat_curves[idx + 1], self._delta_curves[idx + 1]))
        return (1.0 - alpha) * d0 + alpha * d1

    def lookup_sideslip(self, v_x: float, a_lat_des: float) -> float:
        """
        Look up steady-state body sideslip angle ``beta_ss`` (rad) for desired
        lateral acceleration ``a_lat_des`` at longitudinal speed ``v_x``.
        """
        if not (math.isfinite(v_x) and math.isfinite(a_lat_des)):
            return 0.0
        vx_abs = abs(float(v_x))
        if vx_abs < self.v_min:
            return 0.0
        sign = 1.0 if a_lat_des >= 0.0 else -1.0
        ay_abs = abs(float(a_lat_des))
        vx_q = min(vx_abs, self.v_max)
        idx = int(np.searchsorted(self.v_grid, vx_q, side="right")) - 1
        idx = max(0, min(len(self.v_grid) - 2, idx))
        v0 = float(self.v_grid[idx])
        v1 = float(self.v_grid[idx + 1])
        alpha = float(np.clip((vx_q - v0) / max(1e-9, v1 - v0), 0.0, 1.0))

        b0 = float(np.interp(ay_abs, self._alat_curves[idx], self._beta_curves[idx]))
        b1 = float(np.interp(ay_abs, self._alat_curves[idx + 1], self._beta_curves[idx + 1]))
        return sign * ((1.0 - alpha) * b0 + alpha * b1)

    def lookup_steer(
        self,
        v_x: float,
        a_lat_des: float,
        s_min: float = -0.4189,
        s_max: float = 0.4189,
    ) -> float:
        """
        Look up steady-state front steering angle (rad) for desired lateral
        acceleration ``a_lat_des`` at speed ``v_x`` using bilinear table
        interpolation (odd-symmetric) and kinematic Ackermann fallback below
        ``0.8 m/s``.
        """
        s_lo = float(min(s_min, s_max)) if (math.isfinite(s_min) and math.isfinite(s_max)) else -self.s_max
        s_hi = float(max(s_min, s_max)) if (math.isfinite(s_min) and math.isfinite(s_max)) else self.s_max

        if not (math.isfinite(v_x) and math.isfinite(a_lat_des)):
            return 0.0

        sign = 1.0 if a_lat_des >= 0.0 else -1.0
        ay_abs = abs(float(a_lat_des))
        vx_abs = abs(float(v_x))

        if vx_abs < self.v_min:
            v_kin = max(0.25, vx_abs)
            delta_kin = math.atan((self.L * ay_abs) / (v_kin * v_kin))
            blend_lo = 0.65 * self.v_min
            if vx_abs > blend_lo:
                u = (vx_abs - blend_lo) / max(1e-6, self.v_min - blend_lo)
                w = u * u * (3.0 - 2.0 * u)
                delta_tbl = self._lookup_table_only(self.v_min, ay_abs)
                delta_mag = (1.0 - w) * delta_kin + w * delta_tbl
            else:
                delta_mag = delta_kin
        else:
            delta_mag = self._lookup_table_only(vx_abs, ay_abs)

        steer = sign * delta_mag
        if not math.isfinite(steer):
            return 0.0
        return float(np.clip(steer, s_lo, s_hi))


class ForzaETHMAPController:
    """
    ForzaETH Model- and Acceleration-based Pursuit (MAP) controller:
    - Velocity-scheduled ``L_1(v)`` lookahead along closed raceline (+ lateral offset),
    - Intercept lateral acceleration ``2 v^2 / L_1 * sin(eta)`` with gentle
      curvature feedforward blend for hairpin turn-in,
    - Dynamic tire lookup table ``DynamicTireLookupTable`` for understeer-compensated
      steering without exceeding the grip peak,
    - Clean GGV ``speeds`` lookup over a short braking-preview arc without artificial
      straight-line throttling.
    """

    def __init__(
        self,
        tire_lut: Optional[DynamicTireLookupTable] = None,
        l1_base_m: float = 0.75,
        l1_speed_gain: float = 0.17,
        l1_min_m: float = 0.60,
        l1_max_m: float = 3.00,
        kappa_ff_blend: float = 0.14,
        speed_scale: float = 1.0,
        v_min_ctrl: float = 0.85,
        brake_preview_base_m: float = 0.35,
        brake_preview_gain: float = 0.06,
        brake_preview_max_m: float = 1.25,
        err_speed_deadzone_m: float = 0.50,
        err_speed_damp: float = 0.30,
        min_target_speed_mps: float = 0.5,
        sideslip_ff_gain: float = 1.0,
        epsi_damp_gain: float = 0.0,
        yaw_rate_damp_gain: float = 0.0,
    ) -> None:
        self.tire_lut = tire_lut if tire_lut is not None else DynamicTireLookupTable()
        self.l1_base_m = max(0.1, float(l1_base_m))
        self.l1_speed_gain = max(0.0, float(l1_speed_gain))
        self.l1_min_m = max(0.2, float(l1_min_m))
        self.l1_max_m = max(self.l1_min_m, float(l1_max_m))
        self.kappa_ff_blend = float(np.clip(kappa_ff_blend, 0.0, 0.5))
        self.speed_scale = max(0.1, float(speed_scale))
        self.v_min_ctrl = max(0.25, float(v_min_ctrl))
        self.brake_preview_base_m = max(0.1, float(brake_preview_base_m))
        self.brake_preview_gain = max(0.0, float(brake_preview_gain))
        self.brake_preview_max_m = max(self.brake_preview_base_m, float(brake_preview_max_m))
        self.err_speed_deadzone_m = max(0.05, float(err_speed_deadzone_m))
        self.err_speed_damp = max(0.0, float(err_speed_damp))
        self.min_target_speed_mps = max(0.2, float(min_target_speed_mps))
        self.sideslip_ff_gain = float(np.clip(sideslip_ff_gain, 0.0, 1.5))
        self.epsi_damp_gain = float(max(0.0, min(1.2, epsi_damp_gain)))
        self.yaw_rate_damp_gain = float(max(0.0, min(0.5, yaw_rate_damp_gain)))

        self._geom_cache_key: Optional[Tuple[Any, ...]] = None
        self._geom_cache_val: Optional[Dict[str, Any]] = None

    def reset(self) -> None:
        """Reset cached geometry state."""
        self._geom_cache_key = None
        self._geom_cache_val = None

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
        total_len = max(float(cum_s[-1]), 1e-6)

        a = pts - prv
        b = nxt - pts
        c = nxt - prv
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        denom = np.maximum(
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) * np.linalg.norm(c, axis=1),
            1e-9,
        )
        kappa = _cyclic_smooth_1d(2.0 * cross / denom, passes=2)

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
            "total_len": total_len,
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
        yaw_rate_rad_s: Optional[float] = None,
        mu_est: Optional[float] = None,
    ) -> Tuple[float, float, Dict[str, float]]:
        """
        Compute steering angle (rad) and target speed (m/s) along a closed raceline.

        Returns ``(steer_rad, target_speed_mps, debug_info)``.
        """
        del wheelbase, dt  # tire_lut holds physical wheelbase; kept for unified signature
        s_lo = float(min(s_min, s_max)) if (math.isfinite(s_min) and math.isfinite(s_max)) else -0.4189
        s_hi = float(max(s_min, s_max)) if (math.isfinite(s_min) and math.isfinite(s_max)) else 0.4189

        if not (math.isfinite(pose_x) and math.isfinite(pose_y) and math.isfinite(pose_theta)):
            return 0.0, 0.0, {"fallback": 1.0, "nan_pose": 1.0}

        rl_arr = np.asarray(raceline, dtype=np.float64)
        spd_arr = np.asarray(speeds, dtype=np.float64).ravel()
        if rl_arr.ndim != 2 or rl_arr.shape[0] < 3 or rl_arr.shape[1] != 2 or not np.all(np.isfinite(rl_arr)):
            return 0.0, 1.5, {"fallback": 1.0, "bad_raceline": 1.0}

        v_raw = float(speed_mps) if math.isfinite(speed_mps) else 0.0
        v_abs = abs(v_raw)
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
        closest_idx = int(np.argmin(dx * dx + dy * dy))

        # Project ego pose onto adjacent segments for smooth arc-length & cross-track error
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
        e_y = float(np.dot(pose_vec - best_proj, n_left)) - lat_off
        theta_ref = math.atan2(float(best_tan[1]), float(best_tan[0]))
        e_psi = _wrap_angle(float(pose_theta) - theta_ref)

        # Velocity-scheduled L1 lookahead point + lateral overtake shift
        l1_dist = float(np.clip(self.l1_base_m + self.l1_speed_gain * v_abs, self.l1_min_m, self.l1_max_m))
        s_look = (best_s + l1_dist) % total_len
        gx = self._sample_closed_scalar(pts[:, 0], cum_s, total_len, s_look)
        gy = self._sample_closed_scalar(pts[:, 1], cum_s, total_len, s_look)
        if abs(lat_off) > 1e-5:
            tx = self._sample_closed_scalar(tangents[:, 0], cum_s, total_len, s_look)
            ty = self._sample_closed_scalar(tangents[:, 1], cum_s, total_len, s_look)
            t_len = math.hypot(tx, ty)
            if t_len > 1e-9:
                gx += (-ty / t_len) * lat_off
                gy += (tx / t_len) * lat_off

        rel_gx = gx - float(pose_x)
        rel_gy = gy - float(pose_y)

        # Predict steady-state sideslip beta_ss from the tire table so intercept angle eta
        # is evaluated relative to the vehicle's course (velocity) vector psi + beta_ss.
        v_eff = max(v_abs, self.v_min_ctrl)
        kappa_here = self._sample_closed_scalar(kappa_arr, cum_s, total_len, best_s)
        kappa_ahead = self._sample_closed_scalar(kappa_arr, cum_s, total_len, best_s + 0.40 * l1_dist)
        kappa_ref = 0.55 * kappa_here + 0.45 * kappa_ahead
        a_lat_ff = v_eff * v_eff * kappa_ref
        beta_ss = self.sideslip_ff_gain * self.tire_lut.lookup_sideslip(v_raw, a_lat_ff)

        course_theta = float(pose_theta) + beta_ss
        cos_t = math.cos(course_theta)
        sin_t = math.sin(course_theta)
        local_x = cos_t * rel_gx + sin_t * rel_gy
        local_y = -sin_t * rel_gx + cos_t * rel_gy

        l1_eff = max(0.25, math.hypot(local_x, local_y))
        eta = math.atan2(local_y, local_x)

        a_lat_pp = (2.0 * v_eff * v_eff / l1_eff) * math.sin(eta)

        w_ff = self.kappa_ff_blend * max(0.0, 1.0 - abs(e_y) / 0.45) * max(0.0, 1.0 - abs(lat_off) / 0.25)
        a_lat_des = (1.0 - w_ff) * a_lat_pp + w_ff * a_lat_ff

        mu_nom = max(0.2, float(self.tire_lut.mu))
        if mu_est is not None and math.isfinite(mu_est):
            mu_eff = max(0.30, min(mu_nom, float(mu_est)))
        else:
            mu_eff = mu_nom
        mu_ratio = mu_eff / mu_nom
        a_lat_lut = (a_lat_des / max(0.45, mu_ratio)) if mu_ratio < 0.98 else a_lat_des

        steer_lut = self.tire_lut.lookup_steer(v_raw, a_lat_lut, s_lo, s_hi)

        # Optional active heading + yaw-rate damping stabilizer for high-speed cornering
        steer_raw = steer_lut
        if self.epsi_damp_gain > 0.0 or (self.yaw_rate_damp_gain > 0.0 and yaw_rate_rad_s is not None):
            speed_gate = float(np.clip((v_abs - 3.5) / 3.5, 0.0, 1.0))
            if self.epsi_damp_gain > 0.0:
                steer_raw -= speed_gate * self.epsi_damp_gain * e_psi
            if self.yaw_rate_damp_gain > 0.0 and yaw_rate_rad_s is not None and math.isfinite(yaw_rate_rad_s):
                yaw_err = float(yaw_rate_rad_s) - v_eff * kappa_ref
                steer_raw -= speed_gate * self.yaw_rate_damp_gain * yaw_err
        steer_rad = float(np.clip(steer_raw, s_lo, s_hi))

        # Clean GGV speed lookup over short latency/braking preview arc (no double-throttling)
        if len(spd_arr) == n and np.any(np.isfinite(spd_arr)):
            finite_spds = np.where(np.isfinite(spd_arr), spd_arr, 2.0)
            mean_ds = total_len / max(1, n)
            brake_quad = 0.008 * v_abs * v_abs if v_abs > 6.5 else 0.0
            brake_arc = float(
                np.clip(
                    self.brake_preview_base_m + self.brake_preview_gain * v_abs + brake_quad,
                    self.brake_preview_base_m,
                    max(self.brake_preview_max_m, self.brake_preview_base_m),
                )
            )
            horizon_pts = max(2, min(n, int(math.ceil(brake_arc / max(mean_ds, 0.05))) + 1))
            base_speed = float(min(finite_spds[(closest_idx + k) % n] for k in range(horizon_pts)))
            v_prof_max = float(np.max(finite_spds)) * self.speed_scale
        else:
            base_speed = 3.0
            v_prof_max = 6.5 * self.speed_scale

        if mu_ratio < 0.98 or abs(e_y) > 0.55:
            kappa_cap = max(abs(kappa_here), abs(kappa_ref), 1e-4)
            v_lat_cap = math.sqrt((0.92 * mu_eff * self.tire_lut.g) / kappa_cap)
            base_speed = min(base_speed, v_lat_cap)

        ey_excess = max(0.0, abs(e_y) - self.err_speed_deadzone_m)
        epsi_excess = max(0.0, abs(e_psi) - 0.28)
        err_scale = max(0.50, (1.0 / (1.0 + self.err_speed_damp * ey_excess)) * math.exp(-0.35 * epsi_excess))
        target_speed = base_speed * self.speed_scale * err_scale
        if not math.isfinite(target_speed):
            target_speed = 1.5
        target_speed = float(np.clip(target_speed, self.min_target_speed_mps, max(self.min_target_speed_mps, v_prof_max)))

        debug_info: Dict[str, float] = {
            "e_y": float(e_y),
            "e_psi": float(e_psi),
            "l1_dist": float(l1_dist),
            "eta": float(eta),
            "beta_ss": float(beta_ss),
            "a_lat_des": float(a_lat_des),
            "a_lat_pp": float(a_lat_pp),
            "kappa_ref": float(kappa_ref),
            "err_scale": float(err_scale),
            "mu_eff": float(mu_eff),
            "closest_idx": float(closest_idx),
        }
        return steer_rad, target_speed, debug_info
