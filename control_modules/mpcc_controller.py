"""
Constrained receding-horizon pure-NumPy Model Predictive Contouring Controller
(MPCC) for closed F1TENTH racelines.

Independent pure-NumPy implementation (no third-party source code copied).
Formulation informed by:
- A. Liniger, A. Domahidi, and M. Morari, "Optimization-Based Autonomous Racing
  of 1:43 Scale RC Cars," Optimal Control Applications and Methods,
  36(5):628-647, 2015 (arXiv:1711.07300; reference repo:
  https://github.com/alexliniger/MPCC, Apache-2.0).
- J. Kabzan, M. I. Valls, V. J. F. Reijgwart, et al. (incl. A. Liniger,
  J. Lygeros, and R. Siegwart), "AMZ Driverless: The Full Autonomous Racing
  System," arXiv:1905.05150, 2019.

Parameterizes control trajectories over a receding horizon with a 5-DOF spline
basis ``(d_steer_0, d_steer_mid, d_steer_end, v_scale_near, v_scale_far)`` and
evaluates vectorized nonlinear dynamic-understeer bicycle rollouts with explicit
penalties for:
- contouring error, lag error, heading error, and arc-length progress,
- track boundary margins (``half_width_m - car_margin_m``),
- coupled lateral/longitudinal friction circle saturation,
- ellipsoidal multi-rival collision avoidance (``1.10 m x 0.58 m``),
- steering-rate and acceleration smoothness.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _wrap_angle_np(angles: np.ndarray) -> np.ndarray:
    return (angles + np.pi) % (2.0 * np.pi) - np.pi


def _cyclic_smooth_1d(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).copy()
    if out.size < 3:
        return out
    for _ in range(max(0, int(passes))):
        out = 0.25 * np.roll(out, 1) + 0.5 * out + 0.25 * np.roll(out, -1)
    return out


class RacelineMPCCController:
    """Fast pure-NumPy receding-horizon MPCC with friction & rival constraints."""

    def __init__(
        self,
        horizon: int = 10,
        dt_mpc: float = 0.06,
        q_contour: float = 4.5,
        q_lag: float = 1.2,
        q_heading: float = 1.6,
        q_progress: float = 1.35,
        r_steer_rate: float = 2.4,
        r_accel: float = 0.15,
        w_boundary: float = 120.0,
        w_friction: float = 240.0,
        w_rival: float = 220.0,
        mu_nom: float = 1.0489,
        k_us: float = 0.0022,
        sv_max: float = 3.2,
        a_max: float = 9.0,
        a_brake: float = 9.5,
        car_margin_m: float = 0.32,
        speed_scale: float = 1.0,
        gravity: float = 9.81,
        v_min_ctrl: float = 1.0,
        lf: float = 0.15875,
        lr: float = 0.17145,
        mass: float = 3.74,
        Iz: float = 0.04712,
        C_Sf: float = 4.718,
        C_Sr: float = 5.4562,
        pacejka_c: float = 1.55,
        vx_blend_min: float = 1.5,
        vx_blend_max: float = 3.5,
        q_beta: float = 0.35,
        p_long: float = 0.85,
        p_ellipse: float = 0.98,
        alpha_max_rad: float = 0.40,
        w_alpha: float = 60.0,
        horizon_dt_growth: float = 1.04,
        tire_model: str = "pacejka",
    ) -> None:
        tire_mode = str(tire_model).strip().lower()
        if tire_mode not in ("pacejka", "linear"):
            raise ValueError(f"Unsupported tire_model {tire_model!r}; expected 'pacejka' or 'linear'")
        self.tire_model = tire_mode
        self.horizon = max(4, min(20, int(horizon)))
        self.dt_mpc = max(0.02, min(0.15, float(dt_mpc)))
        self.horizon_dt_growth = max(1.0, min(1.25, float(horizon_dt_growth)))
        self._dt_steps = self.dt_mpc * (self.horizon_dt_growth ** np.arange(self.horizon, dtype=np.float64))
        self._t_steps = np.cumsum(self._dt_steps)
        self.horizon_sec = float(self._t_steps[-1])

        self.q_contour = max(0.0, float(q_contour))
        self.q_lag = max(0.0, float(q_lag))
        self.q_heading = max(0.0, float(q_heading))
        self.q_progress = max(0.0, float(q_progress))
        self.q_beta = max(0.0, float(q_beta))
        self.r_steer_rate = max(0.0, float(r_steer_rate))
        self.r_accel = max(0.0, float(r_accel))
        self.w_boundary = max(0.0, float(w_boundary))
        self.w_friction = max(0.0, float(w_friction))
        self.w_alpha = max(0.0, float(w_alpha))
        self.w_rival = max(0.0, float(w_rival))
        self.mu_nom = max(0.2, float(mu_nom))
        self.k_us = float(k_us)
        self.sv_max = max(0.5, float(sv_max))
        self.a_max = max(0.5, float(a_max))
        self.a_brake = max(0.5, float(a_brake))
        self.car_margin_m = max(0.05, float(car_margin_m))
        self.speed_scale = max(0.2, float(speed_scale))
        self.gravity = max(1.0, float(gravity))
        self.v_min_ctrl = max(0.2, float(v_min_ctrl))

        # AMZ blended kinematic-dynamic single-track Pacejka parameters
        self.lf = max(0.02, float(lf))
        self.lr = max(0.02, float(lr))
        self.mass = max(0.2, float(mass))
        self.Iz = max(1e-4, float(Iz))
        self.C_Sf = max(0.2, float(C_Sf))
        self.C_Sr = max(0.2, float(C_Sr))
        self.pacejka_c = max(1.05, min(1.95, float(pacejka_c)))
        self.vx_blend_min = max(0.2, float(vx_blend_min))
        self.vx_blend_max = max(self.vx_blend_min + 0.25, float(vx_blend_max))
        self.p_long = max(0.1, float(p_long))
        self.p_ellipse = max(0.5, min(1.25, float(p_ellipse)))
        self.alpha_max_rad = max(0.12, min(0.85, float(alpha_max_rad)))

        # Precompute smooth 3-knot spline basis weights over non-uniform horizon times (H, 3)
        t_span = max(1e-6, float(self._t_steps[-1] - self._t_steps[0]))
        u_h = (self._t_steps - self._t_steps[0]) / t_span
        # Quadratic Lagrange basis anchored at u = 0, 0.5, 1.0
        b0 = (u_h - 0.5) * (u_h - 1.0) / 0.5
        b1 = -u_h * (u_h - 1.0) / 0.25
        b2 = u_h * (u_h - 0.5) / 0.5
        self._steer_basis = np.column_stack([b0, b1, b2])  # (H, 3)
        # Smooth near/far blend for 2 velocity-scale DOFs (H, 2)
        h_s = 3.0 * (u_h ** 2) - 2.0 * (u_h ** 3)
        self._vel_basis = np.column_stack([1.0 - h_s, h_s])  # (H, 2)

        # Deterministic structured + local exploration offsets for Round 1 (zero RNG drift)
        self._init_offsets = self._build_initial_candidate_bank()
        self._refine_offsets = self._build_refinement_bank()

        self._geom_cache_key: Optional[Tuple[Any, ...]] = None
        self._geom_cache_val: Optional[Dict[str, Any]] = None
        self._warm_u: np.ndarray = np.array([0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64)
        self._prev_delta: Optional[float] = None

    @staticmethod
    def _build_initial_candidate_bank() -> np.ndarray:
        """Build deterministic 45-candidate 5-DOF offset bank for Round-1 rollout."""
        rows: List[List[float]] = [
            [0.0, 0.0, 0.0, 0.0, 0.0],  # Warm-start / baseline
        ]
        # Uniform steering sweeps (fast tracking & sharp turn-in/out)
        for ds in (-0.28, -0.18, -0.10, -0.045, 0.045, 0.10, 0.18, 0.28):
            rows.append([ds, ds, ds * 0.7, 0.0, 0.0])
        # Lead-in / recovery steering shapes
        for d0, d1, d2 in (
            (-0.22, -0.10, 0.04),
            (0.22, 0.10, -0.04),
            (-0.14, 0.06, 0.08),
            (0.14, -0.06, -0.08),
            (-0.18, -0.22, -0.12),
            (0.18, 0.22, 0.12),
            (-0.08, -0.18, -0.12),
            (0.08, 0.18, 0.12),
            (-0.34, -0.22, -0.05),
            (0.34, 0.22, 0.05),
            (-0.12, 0.12, -0.05),
            (0.12, -0.12, 0.05),
        ):
            rows.append([d0, d1, d2, 0.0, 0.0])
        # Braking / speed-modulation candidates paired with steering corrections
        for d0 in (-0.16, -0.07, 0.0, 0.07, 0.16):
            rows.append([d0, d0 * 0.85, d0 * 0.4, -0.18, -0.18])
            rows.append([d0, d0 * 0.85, d0 * 0.4, -0.35, -0.25])
            rows.append([d0, d0 * 0.85, d0 * 0.4, -0.50, -0.40])
            rows.append([d0, d0 * 0.85, d0 * 0.4, 0.08, 0.08])
        # Deep rival-evasion + brake pairs
        for d0 in (-0.28, -0.18, 0.18, 0.28):
            rows.append([d0, d0 * 0.65, -d0 * 0.15, -0.22, -0.15])
        return np.asarray(rows, dtype=np.float64)

    @staticmethod
    def _build_refinement_bank() -> np.ndarray:
        """Build deterministic 25-candidate local refinement bank for Round 2."""
        rows: List[List[float]] = [[0.0, 0.0, 0.0, 0.0, 0.0]]
        for d0 in (-0.06, -0.028, 0.028, 0.06):
            rows.append([d0, 0.0, 0.0, 0.0, 0.0])
            rows.append([d0, d0 * 0.7, 0.0, 0.0, 0.0])
            rows.append([d0, d0 * 0.9, d0 * 0.5, 0.0, 0.0])
        for d1 in (-0.05, -0.022, 0.022, 0.05):
            rows.append([0.0, d1, d1 * 0.5, 0.0, 0.0])
        for dv_n, dv_f in (
            (-0.14, -0.10),
            (-0.07, -0.05),
            (0.06, 0.04),
            (0.12, 0.08),
            (-0.10, 0.0),
            (0.0, -0.12),
            (-0.22, -0.18),
            (0.05, -0.08),
        ):
            rows.append([0.0, 0.0, 0.0, dv_n, dv_f])
        return np.asarray(rows, dtype=np.float64)

    def reset(self) -> None:
        """Reset warm-start control spline and steering state."""
        self._warm_u = np.array([0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64)
        self._prev_delta = None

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
        normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)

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
            "normals": normals,
            "pts_wrap": np.vstack([pts, pts[0:1]]),
            "tan_wrap": np.vstack([tangents, tangents[0:1]]),
            "nrm_wrap": np.vstack([normals, normals[0:1]]),
            "kappa_wrap": np.concatenate([kappa, kappa[0:1]]),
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
    def _project_pose(
        px: float,
        py: float,
        geom: Dict[str, Any],
    ) -> Tuple[float, float, float, float, int]:
        """Project ``(px, py)`` continuously onto adjacent closed-raceline segments."""
        pts = geom["pts"]
        n = geom["n"]
        seg_vecs = geom["seg_vecs"]
        seg_ds = geom["seg_ds"]
        cum_s = geom["cum_s"]
        total_len = geom["total_len"]
        tangents = geom["tangents"]
        kappa_arr = geom["kappa"]

        dx = pts[:, 0] - px
        dy = pts[:, 1] - py
        closest_idx = int(np.argmin(dx * dx + dy * dy))

        best_dist2 = float("inf")
        best_s = float(cum_s[closest_idx])
        best_proj_x = float(pts[closest_idx, 0])
        best_proj_y = float(pts[closest_idx, 1])
        best_tx = float(tangents[closest_idx, 0])
        best_ty = float(tangents[closest_idx, 1])
        best_kappa = float(kappa_arr[closest_idx])

        for seg_idx in ((closest_idx - 1) % n, closest_idx):
            p0x = float(pts[seg_idx, 0])
            p0y = float(pts[seg_idx, 1])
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
                best_proj_x = proj_x
                best_proj_y = proj_y
                best_s = (float(cum_s[seg_idx]) + t_frac * float(seg_ds[seg_idx])) % total_len
                nxt_idx = (seg_idx + 1) % n
                tx = (1.0 - t_frac) * float(tangents[seg_idx, 0]) + t_frac * float(tangents[nxt_idx, 0])
                ty = (1.0 - t_frac) * float(tangents[seg_idx, 1]) + t_frac * float(tangents[nxt_idx, 1])
                tn = math.hypot(tx, ty)
                if tn > 1e-9:
                    best_tx, best_ty = tx / tn, ty / tn
                else:
                    best_tx = float(geom["seg_unit"][seg_idx, 0])
                    best_ty = float(geom["seg_unit"][seg_idx, 1])
                best_kappa = (1.0 - t_frac) * float(kappa_arr[seg_idx]) + t_frac * float(kappa_arr[nxt_idx])

        e_y_raw = (px - best_proj_x) * (-best_ty) + (py - best_proj_y) * best_tx
        theta_ref = math.atan2(best_ty, best_tx)
        return best_s, e_y_raw, theta_ref, best_kappa, closest_idx

    def _prepare_rivals_world(
        self,
        rivals: Optional[Sequence[Tuple[float, ...]]],
        pose_x: float,
        pose_y: float,
        pose_theta: float,
        ego_speed: float,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Convert ego-relative rivals to world-frame constant-velocity trajectories ``(R, H)``."""
        if not rivals:
            return None
        cos_e = math.cos(pose_theta)
        sin_e = math.sin(pose_theta)
        v_e = max(0.0, ego_speed)
        r_list: List[Tuple[float, float, float, float, float, float]] = []
        for r in rivals:
            if len(r) < 2:
                continue
            rx = float(r[0])
            ry = float(r[1])
            if not (math.isfinite(rx) and math.isfinite(ry)):
                continue
            if rx < -0.5 or math.hypot(rx, ry) > 10.5:
                continue
            vx_rel = float(r[2]) if len(r) >= 3 and math.isfinite(float(r[2])) else 0.0
            vy_rel = float(r[3]) if len(r) >= 4 and math.isfinite(float(r[3])) else 0.0
            wx0 = pose_x + cos_e * rx - sin_e * ry
            wy0 = pose_y + sin_e * rx + cos_e * ry
            # World rival velocity from ego frame velocity + relative velocity
            vx_r_e = v_e + vx_rel
            vy_r_e = vy_rel
            wvx = cos_e * vx_r_e - sin_e * vy_r_e
            wvy = sin_e * vx_r_e + cos_e * vy_r_e
            spd_r = math.hypot(wvx, wvy)
            if spd_r > 0.4:
                ct, st = wvx / spd_r, wvy / spd_r
            else:
                ct, st = cos_e, sin_e
            r_list.append((wx0, wy0, wvx, wvy, ct, st))
        if not r_list:
            return None
        arr = np.asarray(r_list, dtype=np.float64)
        t_steps = self._t_steps  # (H,) non-uniform horizon timestamps
        # Shapes: (R, H)
        rx_w = arr[:, 0:1] + arr[:, 2:3] * t_steps[None, :]
        ry_w = arr[:, 1:2] + arr[:, 3:4] * t_steps[None, :]
        r_cos = arr[:, 4:5]  # (R, 1)
        r_sin = arr[:, 5:6]  # (R, 1)
        return rx_w, ry_w, r_cos, r_sin

    def _evaluate_candidates(
        self,
        u_batch: np.ndarray,
        pose_x: float,
        pose_y: float,
        pose_theta: float,
        v_init: float,
        delta_init: float,
        yaw_rate_init: float,
        s0: float,
        ref_s_grid: np.ndarray,
        ref_xy: np.ndarray,
        ref_tan: np.ndarray,
        ref_nrm: np.ndarray,
        ref_theta: np.ndarray,
        ref_kappa: np.ndarray,
        ref_v: np.ndarray,
        hw_steps: np.ndarray,
        wb: float,
        s_lo: float,
        s_hi: float,
        lat_off: float,
        mu_eff: float,
        v_max_eff: float,
        rivals_w: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized AMZ blended kinematic-dynamic Pacejka rollout & MPCC cost over ``B`` candidates."""
        b = len(u_batch)
        h = self.horizon

        # Steering and velocity reference sequences (B, H)
        steer_cmds = np.clip(u_batch[:, 0:3] @ self._steer_basis.T, s_lo, s_hi)
        v_scales = np.clip(u_batch[:, 3:5] @ self._vel_basis.T, 0.25, 1.15)
        v_cmds = np.clip(v_scales * ref_v[None, :], 0.4, v_max_eff)

        v0 = max(0.35, float(v_init))
        x = np.full(b, pose_x, dtype=np.float64)
        y = np.full(b, pose_y, dtype=np.float64)
        psi = np.full(b, pose_theta, dtype=np.float64)
        vx = np.full(b, v0, dtype=np.float64)
        r0_clamped = float(np.clip(yaw_rate_init, -8.0, 8.0))
        r = np.full(b, r0_clamped, dtype=np.float64)
        delta = np.full(b, delta_init, dtype=np.float64)

        total_cost = np.zeros(b, dtype=np.float64)
        max_util = np.zeros(b, dtype=np.float64)
        max_bdry_viol = np.zeros(b, dtype=np.float64)
        min_rival_ell = np.full(b, 99.0, dtype=np.float64)
        max_beta_dyn = np.zeros(b, dtype=np.float64)
        max_alpha_f = np.zeros(b, dtype=np.float64)

        # Pacejka / linear-clamped static axle loads scaled online by estimated mu_eff
        f_zf = self.mass * self.gravity * (self.lr / wb)
        f_zr = self.mass * self.gravity * (self.lf / wb)
        d_f = max(1e-3, mu_eff * f_zf)
        d_r = max(1e-3, mu_eff * f_zr)
        b_f = self.C_Sf / self.pacejka_c
        b_r = self.C_Sr / self.pacejka_c
        c_pac = self.pacejka_c
        cf_lin = d_f * c_pac * b_f
        cr_lin = d_r * c_pac * b_r
        inv_mass = 1.0 / self.mass
        inv_iz = 1.0 / self.Iz
        blend_span = max(0.25, self.vx_blend_max - self.vx_blend_min)
        lr_over_wb = self.lr / wb

        # Steady-state rear-slip vy0 initialization blended with kinematic target
        alpha_r_ss = float(np.clip((self.mass * self.lf * v0 * r0_clamped) / max(1e-3, wb * cr_lin), -0.35, 0.35))
        vy_dyn0 = float(np.clip(self.lr * r0_clamped - v0 * math.tan(alpha_r_ss), -1.8, 1.8))
        vy_kin0 = float(np.clip(lr_over_wb * v0 * math.tan(delta_init), -1.5, 1.5))
        lam0 = float(np.clip((v0 - self.vx_blend_min) / blend_span, 0.0, 1.0))
        vy0 = lam0 * vy_dyn0 + (1.0 - lam0) * vy_kin0
        vy = np.full(b, vy0, dtype=np.float64)

        # Cap rollout longitudinal accel/brake by live tire grip so wet surfaces stay feasible
        a_lon_up_eff = min(self.a_max, max(2.0, mu_eff * self.gravity * 0.95))
        a_lon_dn_eff = min(self.a_brake, max(2.5, mu_eff * self.gravity * 1.05))
        use_linear_tire = self.tire_model == "linear"

        _ = s0
        _ = ref_s_grid
        _ = ref_nrm

        a_lon_scale = max(1.0, self.a_max)
        for k in range(h):
            dt_k = float(self._dt_steps[k])
            max_d_delta = self.sv_max * dt_k
            max_dv_up = a_lon_up_eff * dt_k
            max_dv_dn = a_lon_dn_eff * dt_k

            d_cmd = steer_cmds[:, k]
            d_next = np.clip(delta + np.clip(d_cmd - delta, -max_d_delta, max_d_delta), s_lo, s_hi)
            d_rate = (d_next - delta) / dt_k

            v_cmd = v_cmds[:, k]
            vx_next = np.clip(vx + np.clip(v_cmd - vx, -max_dv_dn, max_dv_up), 0.4, v_max_eff)
            a_long = (vx_next - vx) / dt_k
            vx_mid = 0.5 * (vx + vx_next)
            vx_dyn = np.maximum(vx_mid, 1.0)

            # AMZ Eq. (11): linear kinematic <-> dynamic blend weight
            lam = np.clip((vx_mid - self.vx_blend_min) / blend_span, 0.0, 1.0)
            tan_d = np.tan(d_next)
            cos_d = np.cos(d_next)

            # Kinematic reference states (AMZ Eq. 10)
            vy_kin = lr_over_wb * vx_next * tan_d
            r_kin = vx_next * tan_d / wb

            # Dynamic single-track model (AMZ Eq. 5-6) with exact 2x2 coupled implicit Jacobian solve
            alpha_f = d_next - np.arctan2(vy + self.lf * r, vx_dyn)
            alpha_r = -np.arctan2(vy - self.lr * r, vx_dyn)
            if use_linear_tire:
                raw_fy = cf_lin * alpha_f
                f_fy = np.clip(raw_fy, -d_f, d_f)
                caf = np.where(np.abs(raw_fy) < d_f, cf_lin, 0.05 * cf_lin)
                raw_ry = cr_lin * alpha_r
                f_ry = np.clip(raw_ry, -d_r, d_r)
                car = np.where(np.abs(raw_ry) < d_r, cr_lin, 0.05 * cr_lin)
            else:
                atan_bf = np.arctan(b_f * alpha_f)
                f_fy = d_f * np.sin(c_pac * atan_bf)
                caf = np.maximum(0.05 * cf_lin, cf_lin * np.cos(c_pac * atan_bf) / (1.0 + (b_f * alpha_f) ** 2))
                atan_br = np.arctan(b_r * alpha_r)
                f_ry = d_r * np.sin(c_pac * atan_br)
                car = np.maximum(0.05 * cr_lin, cr_lin * np.cos(c_pac * atan_br) / (1.0 + (b_r * alpha_r) ** 2))

            vy_dot_dyn = (f_ry + f_fy * cos_d) * inv_mass - vx_dyn * r
            r_dot_dyn = (self.lf * f_fy * cos_d - self.lr * f_ry) * inv_iz

            j11 = -(caf * cos_d + car) / (self.mass * vx_dyn)
            j12 = -(self.lf * caf * cos_d - self.lr * car) / (self.mass * vx_dyn) - vx_dyn
            j21 = -(self.lf * caf * cos_d - self.lr * car) / (self.Iz * vx_dyn)
            j22 = -(self.lf * self.lf * caf * cos_d + self.lr * self.lr * car) / (self.Iz * vx_dyn)
            a11 = 1.0 - dt_k * j11
            a12 = -dt_k * j12
            a21 = -dt_k * j21
            a22 = 1.0 - dt_k * j22
            det = np.maximum(1e-6, a11 * a22 - a12 * a21)
            vy_next_dyn = vy + dt_k * (a22 * vy_dot_dyn - a12 * r_dot_dyn) / det
            r_next_dyn = r + dt_k * (-a21 * vy_dot_dyn + a11 * r_dot_dyn) / det

            vy_next = np.clip(lam * vy_next_dyn + (1.0 - lam) * vy_kin, -3.0, 3.0)
            r_next = np.clip(lam * r_next_dyn + (1.0 - lam) * r_kin, -8.0, 8.0)

            psi_mid = psi + 0.5 * r_next * dt_k
            cos_pm = np.cos(psi_mid)
            sin_pm = np.sin(psi_mid)
            x = x + (vx_mid * cos_pm - vy_next * sin_pm) * dt_k
            y = y + (vx_mid * sin_pm + vy_next * cos_pm) * dt_k
            psi = _wrap_angle_np(psi + r_next * dt_k)

            # Reference point at step k
            rx_k = ref_xy[k, 0]
            ry_k = ref_xy[k, 1]
            tx_k = ref_tan[k, 0]
            ty_k = ref_tan[k, 1]
            nx_k = -ty_k
            ny_k = tx_k

            dx_k = x - rx_k
            dy_k = y - ry_k
            e_c_raw = dx_k * nx_k + dy_k * ny_k
            e_c = e_c_raw - lat_off
            e_l = dx_k * tx_k + dy_k * ty_k
            e_psi = _wrap_angle_np(psi - ref_theta[k])

            # Stage cost: contouring + asymmetric lag + heading + progress + control effort
            e_l_behind = np.minimum(0.0, e_l)
            total_cost += (
                self.q_contour * (e_c * e_c)
                + self.q_lag * (e_l_behind * e_l_behind)
                + 0.10 * self.q_lag * (e_l * e_l)
                + self.q_heading * (e_psi * e_psi)
                - self.q_progress * (vx_next * dt_k)
                + self.r_steer_rate * (d_rate * d_rate) * 0.08
                + self.r_accel * ((a_long / a_lon_scale) ** 2)
            )

            # AMZ Sec. 5.3 sideslip regularization: q_beta * (beta_kin - beta_dyn)^2
            beta_dyn = np.arctan2(vy_next, vx_dyn)
            beta_kin = np.arctan(tan_d * lr_over_wb)
            if self.q_beta > 0.0:
                beta_diff = beta_kin - beta_dyn
                total_cost += self.q_beta * (beta_diff * beta_diff)
            max_beta_dyn = np.maximum(max_beta_dyn, np.abs(beta_dyn))
            max_alpha_f = np.maximum(max_alpha_f, np.abs(alpha_f))

            # Curvature-tightened convex inner track boundary (AMZ Eq. 15)
            sagitta_k = 0.5 * abs(float(ref_kappa[k])) * np.minimum(e_l * e_l, 0.8)
            r_eff_k = np.maximum(0.30, float(hw_steps[k]) - self.car_margin_m - sagitta_k)
            bdry_viol = np.maximum(0.0, np.abs(e_c_raw) - r_eff_k)
            if self.w_boundary > 0.0:
                total_cost += self.w_boundary * (0.10 * bdry_viol + bdry_viol * bdry_viol)
            max_bdry_viol = np.maximum(max_bdry_viol, bdry_viol)

            # Front slip-angle constraint (understeer protection)
            alpha_viol = np.maximum(0.0, np.abs(alpha_f) - self.alpha_max_rad)
            if self.w_alpha > 0.0:
                total_cost += self.w_alpha * (0.15 * alpha_viol + alpha_viol * alpha_viol)

            # Coupled per-axle friction ellipse constraints (AMZ Eq. 12)
            f_ax = 0.5 * self.mass * a_long
            u_rear = np.sqrt((f_ry / d_r) ** 2 + ((self.p_long * f_ax) / d_r) ** 2)
            u_front = np.sqrt((f_fy / d_f) ** 2 + ((self.p_long * f_ax) / d_f) ** 2)
            util = np.maximum(u_rear, u_front)
            fric_viol = np.maximum(0.0, util - self.p_ellipse)
            if self.w_friction > 0.0:
                total_cost += self.w_friction * (0.10 * fric_viol + fric_viol * fric_viol)
            max_util = np.maximum(max_util, util)

            # Ellipsoidal rival collision avoidance (1.10 m x 0.58 m)
            if rivals_w is not None and self.w_rival > 0.0:
                rx_w, ry_w, r_cos, r_sin = rivals_w
                # Shape (R, B)
                ddx = x[None, :] - rx_w[:, k : k + 1]
                ddy = y[None, :] - ry_w[:, k : k + 1]
                r_lon = r_cos * ddx + r_sin * ddy
                r_lat = -r_sin * ddx + r_cos * ddy
                ell_d = np.sqrt((r_lon / 1.10) ** 2 + (r_lat / 0.58) ** 2)
                # Soft barrier starts gently at 1.25 and strongly penalizes < 1.0
                r_pen_soft = np.maximum(0.0, 1.25 - ell_d)
                r_pen_hard = np.maximum(0.0, 1.0 - ell_d)
                total_cost += np.sum(
                    (0.35 * self.w_rival) * (r_pen_soft * r_pen_soft)
                    + (3.5 * self.w_rival) * (r_pen_hard * r_pen_hard),
                    axis=0,
                )
                min_rival_ell = np.minimum(min_rival_ell, np.min(ell_d, axis=0))

            vx = vx_next
            vy = vy_next
            r = r_next
            delta = d_next

        return total_cost, max_util, max_bdry_viol, min_rival_ell, max_beta_dyn, max_alpha_f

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
        half_width_m: float = 1.15,
        rivals: Optional[Sequence[Tuple[float, ...]]] = None,
        half_widths: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, Dict[str, float]]:
        """
        Solve receding-horizon MPCC problem and return
        ``(steer_rad, target_speed_mps, debug_info)``.
        """
        del dt  # horizon uses dt_mpc; kept for unified runner signature
        s_lo = float(min(s_min, s_max)) if (math.isfinite(s_min) and math.isfinite(s_max)) else -0.4189
        s_hi = float(max(s_min, s_max)) if (math.isfinite(s_min) and math.isfinite(s_max)) else 0.4189
        wb = float(wheelbase) if (math.isfinite(wheelbase) and wheelbase > 0.05) else 0.3302

        if not (math.isfinite(pose_x) and math.isfinite(pose_y) and math.isfinite(pose_theta)):
            return 0.0, 0.0, {"fallback": 1.0, "nan_pose": 1.0}

        rl_arr = np.asarray(raceline, dtype=np.float64)
        spd_arr = np.asarray(speeds, dtype=np.float64).ravel()
        if rl_arr.ndim != 2 or rl_arr.shape[0] < 3 or rl_arr.shape[1] != 2 or not np.all(np.isfinite(rl_arr)):
            return 0.0, 1.5, {"fallback": 1.0, "bad_raceline": 1.0}

        v_raw = float(speed_mps) if math.isfinite(speed_mps) else 0.0
        v_abs = abs(v_raw)
        lat_off = float(lateral_offset_m) if math.isfinite(lateral_offset_m) else 0.0

        if mu_est is not None and math.isfinite(mu_est):
            mu_eff = max(0.30, min(self.mu_nom, float(mu_est)))
        else:
            mu_eff = self.mu_nom

        if v_abs > 3.5:
            l_eff_v = max(0.1 * wb, wb + self.k_us * (v_abs * v_abs))
            delta_env = math.atan((l_eff_v * 1.25 * mu_eff * self.gravity) / max(1.0, v_abs * v_abs))
            delta_lim = max(0.08, delta_env)
            s_lo_eff = max(s_lo, -delta_lim)
            s_hi_eff = min(s_hi, delta_lim)
        else:
            s_lo_eff, s_hi_eff = s_lo, s_hi

        geom = self._get_geometry(rl_arr)
        cum_s = geom["cum_s"]
        total_len = geom["total_len"]
        n = geom["n"]

        s0, e_y_raw, theta_ref0, kappa0, closest_idx = self._project_pose(float(pose_x), float(pose_y), geom)
        e_y = e_y_raw - lat_off
        e_psi0 = _wrap_angle(float(pose_theta) - theta_ref0)

        has_valid_speeds = len(spd_arr) == n and bool(np.any(np.isfinite(spd_arr)))
        if has_valid_speeds:
            finite_spds = np.where(np.isfinite(spd_arr), spd_arr, 2.0)
            spd_wrap = np.concatenate([finite_spds, finite_spds[0:1]])
            v_prof_max = max(0.4, float(np.max(finite_spds)) * self.speed_scale)
            mean_ds = total_len / max(1, n)
            brake_quad = 0.008 * v_abs * v_abs if v_abs > 6.5 else 0.0
            brake_arc = float(np.clip(0.50 + 0.09 * v_abs + brake_quad, 0.50, 2.85))
            horizon_pts = max(2, min(n, int(math.ceil(brake_arc / max(mean_ds, 0.05))) + 1))
            base_brake_speed = float(min(finite_spds[(closest_idx + k) % n] for k in range(horizon_pts))) * self.speed_scale
        else:
            spd_wrap = np.full(n + 1, 3.0, dtype=np.float64)
            v_prof_max = 6.5 * self.speed_scale
            base_brake_speed = 3.0 * self.speed_scale

        # Integrate horizon reference arc forward using non-uniform dt_steps
        s_grid = np.empty(self.horizon, dtype=np.float64)
        s_cur = s0
        v_cur_ref = max(self.v_min_ctrl, min(v_prof_max, v_abs if v_abs > 0.5 else float(spd_wrap[closest_idx])))
        for k_h in range(self.horizon):
            v_ref_here = float(np.interp(s_cur, cum_s, spd_wrap)) * self.speed_scale
            v_step = max(self.v_min_ctrl, min(v_prof_max, 0.35 * v_cur_ref + 0.65 * v_ref_here))
            s_cur = (s_cur + v_step * float(self._dt_steps[k_h])) % total_len
            s_grid[k_h] = s_cur
        v_roll = max(self.v_min_ctrl, min(v_prof_max, 0.5 * v_abs + 0.5 * float(np.interp(s0, cum_s, spd_wrap)) * self.speed_scale))

        rx_k = np.interp(s_grid, cum_s, geom["pts_wrap"][:, 0])
        ry_k = np.interp(s_grid, cum_s, geom["pts_wrap"][:, 1])
        tx_k = np.interp(s_grid, cum_s, geom["tan_wrap"][:, 0])
        ty_k = np.interp(s_grid, cum_s, geom["tan_wrap"][:, 1])
        t_norm = np.maximum(np.hypot(tx_k, ty_k), 1e-9)
        tx_k /= t_norm
        ty_k /= t_norm
        ref_xy = np.column_stack([rx_k, ry_k])
        ref_tan = np.column_stack([tx_k, ty_k])
        ref_nrm = np.column_stack([-ty_k, tx_k])
        ref_theta = np.arctan2(ty_k, tx_k)
        ref_kappa = np.interp(s_grid, cum_s, geom["kappa_wrap"])
        ref_v_raw = np.interp(s_grid, cum_s, spd_wrap) * self.speed_scale

        # Variable per-waypoint track half-width support (AMZ Eq. 15)
        if half_widths is not None:
            hw_arr = np.asarray(half_widths, dtype=np.float64).ravel()
            if len(hw_arr) == n and bool(np.all(np.isfinite(hw_arr))):
                hw_wrap = np.concatenate([hw_arr, hw_arr[0:1]])
                hw_steps = np.interp(s_grid, cum_s, hw_wrap)
            else:
                hw_steps = np.full(self.horizon, float(half_width_m), dtype=np.float64)
        else:
            hw_steps = np.full(self.horizon, float(half_width_m), dtype=np.float64)

        # Enforce physical friction-circle lateral speed ceiling on horizon reference speed
        v_cap_h = np.sqrt((0.92 * mu_eff * self.gravity) / np.maximum(np.abs(ref_kappa), 1e-4))
        if mu_eff < 0.98 * self.mu_nom or abs(e_y) > 0.55 or not has_valid_speeds:
            ref_v = np.minimum(ref_v_raw, v_cap_h)
        else:
            ref_v = np.minimum(ref_v_raw, np.sqrt((1.05 * mu_eff * self.gravity) / np.maximum(np.abs(ref_kappa), 1e-4)))
        ref_v = np.clip(ref_v, 0.4, v_prof_max)
        ref_v[0] = min(ref_v[0], max(0.4, base_brake_speed))
        if len(ref_v) > 1:
            ref_v[1] = min(ref_v[1], max(0.4, base_brake_speed))

        # Curvature feedforward seed anchored to current lateral/heading errors
        l_eff0 = max(0.1 * wb, wb + self.k_us * (v_roll * v_roll))
        ff_0 = math.atan(l_eff0 * kappa0)
        ff_mid = math.atan(l_eff0 * float(ref_kappa[self.horizon // 2]))
        ff_end = math.atan(l_eff0 * float(ref_kappa[-1]))
        fb_corr = float(np.clip(-0.55 * e_y - 0.65 * e_psi0, s_lo_eff, s_hi_eff))
        seed_ff = np.array(
            [
                np.clip(ff_0 + fb_corr, s_lo_eff, s_hi_eff),
                np.clip(ff_mid + 0.5 * fb_corr, s_lo_eff, s_hi_eff),
                np.clip(ff_end, s_lo_eff, s_hi_eff),
                1.0,
                1.0,
            ],
            dtype=np.float64,
        )

        # Round 1: Evaluate structured offsets centered on feedforward seed + warm-start seed
        delta_init = self._prev_delta if (self._prev_delta is not None and math.isfinite(self._prev_delta)) else ff_0
        yaw_rate_init = (
            float(yaw_rate_rad_s)
            if (yaw_rate_rad_s is not None and math.isfinite(yaw_rate_rad_s))
            else (max(0.35, v_abs) * math.tan(delta_init) / l_eff0)
        )
        u_r1 = seed_ff[None, :] + self._init_offsets
        u_r1 = np.vstack([u_r1, self._warm_u[None, :]])
        u_r1[:, 0:3] = np.clip(u_r1[:, 0:3], s_lo_eff, s_hi_eff)
        u_r1[:, 3:5] = np.clip(u_r1[:, 3:5], 0.25, 1.10)

        rivals_w = self._prepare_rivals_world(rivals, float(pose_x), float(pose_y), float(pose_theta), v_abs)
        costs1, util1, bdry1, riv1, beta1, af1 = self._evaluate_candidates(
            u_r1,
            float(pose_x),
            float(pose_y),
            float(pose_theta),
            v_abs,
            delta_init,
            yaw_rate_init,
            s0,
            s_grid,
            ref_xy,
            ref_tan,
            ref_nrm,
            ref_theta,
            ref_kappa,
            ref_v,
            hw_steps,
            wb,
            s_lo_eff,
            s_hi_eff,
            lat_off,
            mu_eff,
            v_prof_max,
            rivals_w,
        )
        elite_idx = np.argsort(costs1)[:5]
        elite_mean = np.mean(u_r1[elite_idx[:3]], axis=0)
        best_u1 = u_r1[int(elite_idx[0])]

        # Round 2: Fine local refinement around both best candidate and elite mean
        u_r2 = np.vstack([best_u1[None, :] + self._refine_offsets, elite_mean[None, :]])
        u_r2[:, 0:3] = np.clip(u_r2[:, 0:3], s_lo_eff, s_hi_eff)
        u_r2[:, 3:5] = np.clip(u_r2[:, 3:5], 0.25, 1.10)
        costs2, util2, bdry2, riv2, beta2, af2 = self._evaluate_candidates(
            u_r2,
            float(pose_x),
            float(pose_y),
            float(pose_theta),
            v_abs,
            delta_init,
            yaw_rate_init,
            s0,
            s_grid,
            ref_xy,
            ref_tan,
            ref_nrm,
            ref_theta,
            ref_kappa,
            ref_v,
            hw_steps,
            wb,
            s_lo_eff,
            s_hi_eff,
            lat_off,
            mu_eff,
            v_prof_max,
            rivals_w,
        )

        i2 = int(np.argmin(costs2))
        if float(costs2[i2]) <= float(costs1[int(elite_idx[0])]):
            best_u = u_r2[i2]
            best_cost = float(costs2[i2])
            best_util = float(util2[i2])
            best_bdry = float(bdry2[i2])
            best_riv = float(riv2[i2])
            best_beta = float(beta2[i2])
            best_af = float(af2[i2])
        else:
            i1 = int(elite_idx[0])
            best_u = u_r1[i1]
            best_cost = float(costs1[i1])
            best_util = float(util1[i1])
            best_bdry = float(bdry1[i1])
            best_riv = float(riv1[i1])
            best_beta = float(beta1[i1])
            best_af = float(af1[i1])

        if not np.all(np.isfinite(best_u)):
            best_u = seed_ff.copy()

        # Warm-start next step shifted slightly forward
        self._warm_u = np.array(
            [best_u[0], 0.5 * (best_u[1] + best_u[2]), best_u[2], best_u[3], best_u[4]],
            dtype=np.float64,
        )

        steer_rad = float(np.clip(best_u[0], s_lo_eff, s_hi_eff))
        if yaw_rate_rad_s is not None and math.isfinite(yaw_rate_rad_s) and v_abs > 3.5:
            speed_gate = min(1.0, (v_abs - 3.5) / 3.5)
            yaw_err = float(yaw_rate_rad_s) - v_abs * kappa0
            steer_rad = float(np.clip(steer_rad - speed_gate * 0.035 * yaw_err, s_lo_eff, s_hi_eff))
        self._prev_delta = steer_rad

        v_ref_near = float(min(ref_v[0], ref_v[1])) if ref_v[1] < ref_v[0] else float(ref_v[0])
        target_speed = min(float(best_u[3] * v_ref_near), base_brake_speed)
        if mu_eff < 0.98 * self.mu_nom or abs(e_y) > 0.55:
            kappa_cap = max(abs(kappa0), abs(float(ref_kappa[0])), abs(float(ref_kappa[min(2, self.horizon - 1)])), 1e-4)
            v_lat_cap = math.sqrt((0.92 * mu_eff * self.gravity) / kappa_cap)
            target_speed = min(target_speed, v_lat_cap)
        ey_excess = max(0.0, abs(e_y) - 0.35)
        epsi_excess = max(0.0, abs(e_psi0) - 0.25)
        err_scale = max(0.45, (1.0 / (1.0 + 0.8 * ey_excess)) * math.exp(-0.45 * epsi_excess))
        target_speed *= err_scale
        if not math.isfinite(target_speed):
            target_speed = 1.5
        target_speed = float(np.clip(target_speed, 0.4, v_prof_max))

        blend_lam = float(np.clip((v_abs - self.vx_blend_min) / max(0.25, self.vx_blend_max - self.vx_blend_min), 0.0, 1.0))
        debug_info: Dict[str, float] = {
            "e_y": float(e_y),
            "e_psi": float(e_psi0),
            "kappa_ref": float(kappa0),
            "mu_eff": float(mu_eff),
            "mpcc_cost": float(best_cost),
            "friction_util_max": float(best_util),
            "boundary_viol_max": float(best_bdry),
            "min_rival_ell": float(best_riv),
            "beta_dyn_max": float(best_beta),
            "alpha_f_max": float(best_af),
            "horizon_sec": float(self.horizon_sec),
            "blend_lambda": float(blend_lam),
            "v_scale_near": float(best_u[3]),
            "closest_idx": float(closest_idx),
        }
        return steer_rad, target_speed, debug_info
