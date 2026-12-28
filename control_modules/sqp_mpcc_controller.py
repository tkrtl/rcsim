"""
Real C-core OSQP SQP-RTI Model Predictive Contouring Controller (MPCC)
for closed F1TENTH / RoboRacer racelines.

Solves a sparse linearized Frenet dynamic-understeer bicycle Quadratic Program
(QP) at every control step using OSQP's precompiled C/QDLDL solver:
- Horizon ``N = 12`` steps, ``dt_mpc = 0.05 s`` (``0.60 s`` lookahead).
- State: ``x_k = [e_y, e_psi, v, delta]^T``
- Input: ``u_k = [delta_dot, a]^T``
- Soft corridor slack variables ``s_k >= 0`` for guaranteed feasibility under
  external perturbations or sudden obstacle intrusion.
- Linearized H2H rival half-space corridor sculpting (pass side with larger clearance).
- Runtime vehicle physics parameters (SysID-ready; zero hardcoded magic tires).
- Graceful fallback to pure-NumPy ``RacelineMPCCController`` if ``osqp`` is
  unavailable or returns a non-optimal status.

Formulation informed by Liniger, Domahidi & Morari (OCAM 2015, arXiv:1711.07300)
and AMZ Driverless (Kabzan et al., arXiv:1905.05150, 2019). Independent
implementation (zero third-party source code copied).
"""

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from control_modules.mpcc_controller import RacelineMPCCController

try:
    import osqp

    _HAS_OSQP = True
except ImportError:  # pragma: no cover - fallback path tested via monkeypatch
    osqp = None
    _HAS_OSQP = False


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _cyclic_smooth_1d(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).copy()
    if out.size < 3:
        return out
    for _ in range(max(0, int(passes))):
        out = 0.25 * np.roll(out, 1) + 0.5 * out + 0.25 * np.roll(out, -1)
    return out


class SQPMPCCController:
    """Sparse OSQP-backed SQP-RTI MPCC for closed F1TENTH racelines."""

    def __init__(
        self,
        horizon: int = 12,
        dt_mpc: float = 0.05,
        q_ey: float = 18.0,
        q_epsi: float = 9.0,
        q_v: float = 1.6,
        q_delta: float = 2.5,
        r_steer_rate: float = 1.8,
        r_accel: float = 0.14,
        w_slack: float = 800.0,
        w_slack_lin: float = 120.0,
        mu_nom: float = 1.0489,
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
        tire_model: str = "linear",
        rival_margin_lon_m: float = 1.15,
        rival_margin_lat_m: float = 0.62,
        max_iter: int = 120,
    ) -> None:
        self.horizon = max(5, min(25, int(horizon)))
        self.dt_mpc = max(0.02, min(0.12, float(dt_mpc)))
        self.q_ey = max(0.1, float(q_ey))
        self.q_epsi = max(0.1, float(q_epsi))
        self.q_v = max(0.05, float(q_v))
        self.q_delta = max(0.05, float(q_delta))
        self.r_steer_rate = max(0.01, float(r_steer_rate))
        self.r_accel = max(0.01, float(r_accel))
        self.w_slack = max(10.0, float(w_slack))
        self.w_slack_lin = max(0.0, float(w_slack_lin))
        self.mu_nom = max(0.2, float(mu_nom))
        self.sv_max = max(0.5, float(sv_max))
        self.a_max = max(0.5, float(a_max))
        self.a_brake = max(0.5, float(a_brake))
        self.car_margin_m = max(0.05, float(car_margin_m))
        self.speed_scale = max(0.2, float(speed_scale))
        self.gravity = max(1.0, float(gravity))
        self.v_min_ctrl = max(0.2, float(v_min_ctrl))
        self.lf = max(0.05, float(lf))
        self.lr = max(0.05, float(lr))
        self.mass = max(0.5, float(mass))
        self.Iz = max(0.01, float(Iz))
        self.C_Sf = max(0.2, float(C_Sf))
        self.C_Sr = max(0.2, float(C_Sr))
        self.pacejka_c = max(1.0, float(pacejka_c))
        self.tire_model = str(tire_model).strip().lower()
        self.rival_margin_lon_m = max(0.4, float(rival_margin_lon_m))
        self.rival_margin_lat_m = max(0.35, float(rival_margin_lat_m))
        self.max_iter = max(40, int(max_iter))

        self.fallback_count: int = 0
        self.solve_count: int = 0
        self._last_steer_cmd: float = 0.0
        self._prev_v_plan: Optional[np.ndarray] = None
        self._prev_z_sol: Optional[np.ndarray] = None
        self._cached_geom_key: Optional[Tuple[int, float, float, float]] = None
        self._cached_geom: Optional[Dict[str, np.ndarray]] = None

        self._fallback_mpcc = RacelineMPCCController(
            horizon=min(12, self.horizon),
            dt_mpc=self.dt_mpc,
            mu_nom=self.mu_nom,
            sv_max=self.sv_max,
            a_max=self.a_max,
            a_brake=self.a_brake,
            car_margin_m=self.car_margin_m,
            speed_scale=self.speed_scale,
            gravity=self.gravity,
            v_min_ctrl=self.v_min_ctrl,
            lf=self.lf,
            lr=self.lr,
            mass=self.mass,
            Iz=self.Iz,
            C_Sf=self.C_Sf,
            C_Sr=self.C_Sr,
            pacejka_c=self.pacejka_c,
            tire_model=self.tire_model if self.tire_model in ("pacejka", "linear") else "linear",
        )

    def reset(self) -> None:
        self._last_steer_cmd = 0.0
        self._prev_v_plan = None
        self._prev_z_sol = None
        self._cached_geom_key = None
        self._cached_geom = None
        self._fallback_mpcc.reset()

    def _get_track_geometry(self, raceline: np.ndarray) -> Dict[str, Any]:
        pts = np.asarray(raceline, dtype=np.float64)[:, :2]
        n = pts.shape[0]
        key = (n, float(pts[0, 0]), float(pts[0, 1]), float(pts[n // 2, 0]))
        if self._cached_geom_key == key and self._cached_geom is not None:
            return self._cached_geom

        nxt = np.roll(pts, -1, axis=0)
        seg = nxt - pts
        seg_len = np.maximum(1e-6, np.hypot(seg[:, 0], seg[:, 1]))
        s_cum = np.concatenate([[0.0], np.cumsum(seg_len)])
        total_len = float(s_cum[-1])
        s_pts = s_cum[:-1]

        prv = np.roll(pts, 1, axis=0)
        tang = nxt - prv
        tang_norm = np.maximum(1e-6, np.hypot(tang[:, 0], tang[:, 1]))
        tx = tang[:, 0] / tang_norm
        ty = tang[:, 1] / tang_norm
        headings = np.arctan2(ty, tx)

        # Signed curvature via central angle difference
        d_next = np.arctan2(seg[:, 1], seg[:, 0])
        d_prev = np.roll(d_next, 1)
        dpsi = (d_next - d_prev + np.pi) % (2.0 * np.pi) - np.pi
        ds_pair = 0.5 * (seg_len + np.roll(seg_len, 1))
        kappa_raw = dpsi / np.maximum(1e-4, ds_pair)
        kappa = _cyclic_smooth_1d(np.clip(kappa_raw, -1.5, 1.5), passes=2)

        geom = {
            "pts": pts,
            "s_pts": s_pts,
            "total_len": total_len,
            "headings": headings,
            "kappa": kappa,
            "tx": tx,
            "ty": ty,
        }
        self._cached_geom_key = key
        self._cached_geom = geom
        return geom

    def _interp_closed(self, s_query: float, s_pts: np.ndarray, total_len: float, vals: np.ndarray) -> float:
        sq = s_query % total_len
        n = s_pts.size
        idx = int(np.searchsorted(s_pts, sq, side="right")) - 1
        if idx < 0:
            idx = n - 1
        idx_n = (idx + 1) % n
        s0 = float(s_pts[idx])
        s1 = float(s_pts[idx_n])
        if s1 < s0:
            s1 += total_len
        if sq < s0:
            sq += total_len
        frac = (sq - s0) / max(1e-6, s1 - s0)
        return float(vals[idx]) + frac * (float(vals[idx_n]) - float(vals[idx]))

    def _build_and_solve_qp(
        self,
        ey0: float,
        epsi0: float,
        v0: float,
        delta0: float,
        kappas: np.ndarray,
        v_bar: np.ndarray,
        v_caps: np.ndarray,
        ey_min: np.ndarray,
        ey_max: np.ndarray,
        ey_tgt: np.ndarray,
        delta_ff: np.ndarray,
        eff_gain: np.ndarray,
        s_min: float,
        s_max: float,
        a_max_eff: float,
        a_brake_eff: float,
    ) -> Tuple[Optional[np.ndarray], int]:
        N = self.horizon
        dt = self.dt_mpc
        n_x = 4 * (N + 1)
        n_u = 2 * N
        n_z = n_x + n_u + N

        # Diagonal Hessian P (OSQP solves 0.5 z^T P z + q^T z)
        p_diag = np.zeros(n_z, dtype=np.float64)
        q = np.zeros(n_z, dtype=np.float64)

        for k in range(1, N + 1):
            term_w = 2.5 if k == N else 1.0
            base = 4 * k
            p_diag[base] = 2.0 * term_w * self.q_ey
            q[base] = -2.0 * term_w * self.q_ey * float(ey_tgt[k - 1])
            p_diag[base + 1] = 2.0 * term_w * self.q_epsi
            p_diag[base + 2] = 2.0 * self.q_v
            q[base + 2] = -2.0 * self.q_v * float(v_caps[k - 1])
            p_diag[base + 3] = 2.0 * self.q_delta
            q[base + 3] = -2.0 * self.q_delta * float(delta_ff[k - 1])

        u_off = n_x
        for k in range(N):
            p_diag[u_off + 2 * k] = 2.0 * self.r_steer_rate
            p_diag[u_off + 2 * k + 1] = 2.0 * self.r_accel

        s_off = n_x + n_u
        for k in range(N):
            p_diag[s_off + k] = 2.0 * self.w_slack
            q[s_off + k] = self.w_slack_lin

        P = sp.diags(p_diag, format="csc")

        # Sparse constraint triplets (rows, cols, data) + bounds (l, u)
        rows: List[int] = []
        cols: List[int] = []
        data: List[float] = []
        l_list: List[float] = []
        u_list: List[float] = []
        r = 0

        def add_row(entries: Sequence[Tuple[int, float]], lb: float, ub: float) -> None:
            nonlocal r
            for c_idx, val in entries:
                rows.append(r)
                cols.append(c_idx)
                data.append(float(val))
            l_list.append(float(lb))
            u_list.append(float(ub))
            r += 1

        # 1. Initial state equality x_0 = [ey0, epsi0, v0, delta0]
        for j, val in enumerate((ey0, epsi0, v0, delta0)):
            add_row([(j, 1.0)], val, val)

        # 2. Linearized Frenet dynamic-understeer bicycle dynamics
        for k in range(N):
            xk = 4 * k
            xk1 = 4 * (k + 1)
            uk = u_off + 2 * k
            vk_bar = max(0.35, float(v_bar[k]))
            kap_k = float(kappas[k])
            gain_k = float(eff_gain[k])

            add_row([(xk1, 1.0), (xk, -1.0), (xk + 1, -dt * vk_bar)], 0.0, 0.0)
            add_row([(xk1 + 1, 1.0), (xk + 1, -1.0), (xk + 3, -dt * gain_k), (xk + 2, dt * kap_k)], 0.0, 0.0)
            add_row([(xk1 + 2, 1.0), (xk + 2, -1.0), (uk + 1, -dt)], 0.0, 0.0)
            add_row([(xk1 + 3, 1.0), (xk + 3, -1.0), (uk, -dt)], 0.0, 0.0)

        # 3. Soft corridor & rival half-space bounds: ey_k - s_k <= ey_max, ey_k + s_k >= ey_min
        for k in range(1, N + 1):
            ey_idx = 4 * k
            sk_idx = s_off + (k - 1)
            add_row([(ey_idx, 1.0), (sk_idx, -1.0)], -np.inf, float(ey_max[k - 1]))
            add_row([(ey_idx, 1.0), (sk_idx, 1.0)], float(ey_min[k - 1]), np.inf)

        # 4. Direct variable bounds: slack, steering, steering rate, accel, speed
        for k in range(N):
            add_row([(s_off + k, 1.0)], 0.0, np.inf)
        for k in range(1, N + 1):
            add_row([(4 * k + 3, 1.0)], s_min, s_max)
        for k in range(N):
            add_row([(u_off + 2 * k, 1.0)], -self.sv_max, self.sv_max)
            add_row([(u_off + 2 * k + 1, 1.0)], -a_brake_eff, a_max_eff)
        for k in range(1, N + 1):
            # Ensure physical braking ramp from v0 is always feasible inside QP
            v_phys_floor = max(self.v_min_ctrl, float(v0) - 0.85 * a_brake_eff * (k * dt))
            v_hi = max(float(v_caps[k - 1]), v_phys_floor)
            add_row([(4 * k + 2, 1.0)], self.v_min_ctrl, v_hi)

        A = sp.csc_matrix((np.asarray(data, dtype=np.float64), (rows, cols)), shape=(r, n_z))
        l_vec = np.asarray(l_list, dtype=np.float64)
        u_vec = np.asarray(u_list, dtype=np.float64)

        prob = osqp.OSQP()
        prob.setup(
            P=P,
            q=q,
            A=A,
            l=l_vec,
            u=u_vec,
            verbose=False,
            polishing=False,
            eps_abs=2e-3,
            eps_rel=2e-3,
            max_iter=self.max_iter,
        )
        if self._prev_z_sol is not None and self._prev_z_sol.size == n_z:
            try:
                prob.warm_start(x=self._prev_z_sol)
            except Exception:
                pass
        res = prob.solve(raise_error=False)
        status_val = int(res.info.status_val)
        if status_val not in (1, 2) or res.x is None or not np.all(np.isfinite(res.x)):
            return None, status_val
        return np.asarray(res.x, dtype=np.float64), status_val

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
    ) -> Tuple[float, float, Dict[str, Any]]:
        """Compute optimal steering (rad) and target speed (m/s) via OSQP SQP-RTI."""
        t0 = time.perf_counter()
        if not (
            math.isfinite(float(pose_x))
            and math.isfinite(float(pose_y))
            and math.isfinite(float(pose_theta))
            and math.isfinite(float(speed_mps))
        ):
            self.fallback_count += 1
            return 0.0, 0.0, {"fallback": 1.0, "solver": "nan_guard", "solve_ms": 0.0}

        pts = np.asarray(raceline, dtype=np.float64)
        spd_arr = np.asarray(speeds, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 4 or spd_arr.shape[0] != pts.shape[0]:
            self.fallback_count += 1
            return 0.0, 0.0, {"fallback": 1.0, "solver": "bad_raceline", "solve_ms": 0.0}

        if not _HAS_OSQP:
            self.fallback_count += 1
            s_fb, v_fb, dbg_fb = self._fallback_mpcc.compute_control(
                pose_x, pose_y, pose_theta, speed_mps, raceline, speeds, wheelbase,
                s_min, s_max, lateral_offset_m=lateral_offset_m, dt=dt,
                yaw_rate_rad_s=yaw_rate_rad_s, mu_est=mu_est,
                half_width_m=half_width_m, rivals=rivals, half_widths=half_widths,
            )
            dbg_fb["solver"] = "fallback_no_osqp"
            return s_fb, v_fb, dbg_fb

        geom = self._get_track_geometry(pts)
        r_pts = geom["pts"]
        s_pts = geom["s_pts"]
        total_len = float(geom["total_len"])
        headings = geom["headings"]
        kappa_arr = geom["kappa"]
        tx_arr = geom["tx"]
        ty_arr = geom["ty"]

        dx_all = r_pts[:, 0] - float(pose_x)
        dy_all = r_pts[:, 1] - float(pose_y)
        idx0 = int(np.argmin(dx_all * dx_all + dy_all * dy_all))
        s0 = float(s_pts[idx0])

        tx0 = float(tx_arr[idx0])
        ty0 = float(ty_arr[idx0])
        nx0, ny0 = -ty0, tx0
        ey0 = float((float(pose_x) - float(r_pts[idx0, 0])) * nx0 + (float(pose_y) - float(r_pts[idx0, 1])) * ny0)
        epsi0 = _wrap_angle(float(pose_theta) - float(headings[idx0]))
        v0 = max(self.v_min_ctrl, float(speed_mps))
        delta0 = float(np.clip(self._last_steer_cmd, s_min, s_max))

        mu_eff = max(0.25, float(self.mu_nom if mu_est is None else mu_est))
        mu_ratio = min(1.0, mu_eff / max(0.2, self.mu_nom))
        a_max_eff = max(1.0, self.a_max * mu_ratio)
        a_brake_eff = max(1.5, self.a_brake * mu_ratio)

        L = max(0.15, float(wheelbase if wheelbase > 0.05 else (self.lf + self.lr)))
        f_zf = self.mass * self.gravity * (self.lr / L)
        f_zr = self.mass * self.gravity * (self.lf / L)
        cf_tot = mu_eff * self.C_Sf * f_zf
        cr_tot = mu_eff * self.C_Sr * f_zr
        k_us = (self.mass / L) * (self.lr / max(1e-6, cf_tot) - self.lf / max(1e-6, cr_tot))
        k_us = float(np.clip(k_us, -0.02, 0.05))

        N = self.horizon
        dt_m = self.dt_mpc
        v_bar = np.empty(N, dtype=np.float64)
        if self._prev_v_plan is not None and self._prev_v_plan.size == N:
            v_bar[:-1] = np.clip(self._prev_v_plan[1:], self.v_min_ctrl, 20.0)
            v_bar[-1] = v_bar[-2]
            v_bar[0] = v0
        else:
            v_bar[:] = v0

        hw_arr = None
        if half_widths is not None and len(half_widths) == r_pts.shape[0]:
            hw_arr = np.asarray(half_widths, dtype=np.float64)

        kappas = np.empty(N, dtype=np.float64)
        v_caps = np.empty(N, dtype=np.float64)
        ey_min = np.empty(N, dtype=np.float64)
        ey_max = np.empty(N, dtype=np.float64)
        ey_tgt = np.empty(N, dtype=np.float64)
        delta_ff = np.empty(N, dtype=np.float64)
        eff_gain = np.empty(N, dtype=np.float64)
        s_rel = np.empty(N, dtype=np.float64)

        s_walk = s0
        for k in range(N):
            s_walk += float(v_bar[k]) * dt_m
            s_rel[k] = s_walk - s0
            kap_k = self._interp_closed(s_walk, s_pts, total_len, kappa_arr)
            v_ref_k = self._interp_closed(s_walk, s_pts, total_len, spd_arr) * self.speed_scale
            v_fric_k = math.sqrt((0.92 * mu_eff * self.gravity) / max(0.02, abs(kap_k)))
            v_cap_k = max(self.v_min_ctrl, min(v_ref_k, v_fric_k))

            kappas[k] = kap_k
            v_caps[k] = v_cap_k
            eff_l = max(0.15, L + k_us * float(v_bar[k]) * float(v_bar[k]))
            eff_gain[k] = float(v_bar[k]) / eff_l
            delta_ff[k] = float(np.clip(math.atan(kap_k * eff_l), s_min, s_max))

            hw_k = float(self._interp_closed(s_walk, s_pts, total_len, hw_arr)) if hw_arr is not None else float(half_width_m)
            usable = max(0.18, hw_k - self.car_margin_m)
            ey_min[k] = -usable
            ey_max[k] = usable
            ey_tgt[k] = float(np.clip(lateral_offset_m, -usable + 0.05, usable - 0.05))

        # H2H rival half-space corridor sculpting (linear convex bounds for OSQP)
        if rivals:
            cos_e = math.cos(epsi0)
            sin_e = math.sin(epsi0)
            for riv in rivals:
                if len(riv) < 2:
                    continue
                rx, ry = float(riv[0]), float(riv[1])
                rvx = float(riv[2]) if len(riv) >= 3 else 0.0
                rvy = float(riv[3]) if len(riv) >= 4 else 0.0
                if rx < -0.6 or rx > 12.0 or abs(ry) > 3.5:
                    continue
                for k in range(N):
                    tk = (k + 1) * dt_m
                    rx_t = rx + rvx * tk
                    ry_t = ry + rvy * tk
                    # Rotate rival from body frame into Frenet track frame at s0
                    ds_r = rx_t * cos_e - ry_t * sin_e
                    ey_r = ey0 + (rx_t * sin_e + ry_t * cos_e)
                    if abs(ds_r - float(s_rel[k])) < self.rival_margin_lon_m:
                        room_left = float(ey_max[k]) - (ey_r + self.rival_margin_lat_m)
                        room_right = (ey_r - self.rival_margin_lat_m) - float(ey_min[k])
                        if room_left >= room_right and room_left >= -0.15:
                            new_min = min(float(ey_max[k]) - 0.10, ey_r + self.rival_margin_lat_m)
                            ey_min[k] = max(float(ey_min[k]), new_min)
                            ey_tgt[k] = max(float(ey_tgt[k]), float(ey_min[k]) + 0.08)
                        elif room_right >= -0.15:
                            new_max = max(float(ey_min[k]) + 0.10, ey_r - self.rival_margin_lat_m)
                            ey_max[k] = min(float(ey_max[k]), new_max)
                            ey_tgt[k] = min(float(ey_tgt[k]), float(ey_max[k]) - 0.08)
                        ey_tgt[k] = float(np.clip(ey_tgt[k], ey_min[k], ey_max[k]))

        z_opt, status_val = self._build_and_solve_qp(
            ey0=ey0,
            epsi0=epsi0,
            v0=v0,
            delta0=delta0,
            kappas=kappas,
            v_bar=v_bar,
            v_caps=v_caps,
            ey_min=ey_min,
            ey_max=ey_max,
            ey_tgt=ey_tgt,
            delta_ff=delta_ff,
            eff_gain=eff_gain,
            s_min=s_min,
            s_max=s_max,
            a_max_eff=a_max_eff,
            a_brake_eff=a_brake_eff,
        )
        solve_ms = (time.perf_counter() - t0) * 1000.0

        if z_opt is None:
            self.fallback_count += 1
            s_fb, v_fb, dbg_fb = self._fallback_mpcc.compute_control(
                pose_x, pose_y, pose_theta, speed_mps, raceline, speeds, wheelbase,
                s_min, s_max, lateral_offset_m=lateral_offset_m, dt=dt,
                yaw_rate_rad_s=yaw_rate_rad_s, mu_est=mu_est,
                half_width_m=half_width_m, rivals=rivals, half_widths=half_widths,
            )
            self._last_steer_cmd = float(s_fb)
            dbg_fb["solver"] = "fallback_osqp_fail"
            dbg_fb["status_val"] = float(status_val)
            dbg_fb["solve_ms"] = round(solve_ms, 3)
            return s_fb, v_fb, dbg_fb

        self.solve_count += 1
        self._prev_z_sol = z_opt.copy()
        v_plan = np.array([z_opt[4 * (k + 1) + 2] for k in range(N)], dtype=np.float64)
        self._prev_v_plan = np.clip(v_plan, self.v_min_ctrl, 20.0)

        steer_cmd = float(np.clip(z_opt[4 + 3], s_min, s_max))
        # Rate-limit step output smoothly over actual control dt
        dt_eff = max(0.005, min(0.10, float(dt)))
        max_step = self.sv_max * dt_eff
        steer_cmd = float(np.clip(steer_cmd, delta0 - max_step, delta0 + max_step))
        steer_cmd = float(np.clip(steer_cmd, s_min, s_max))
        self._last_steer_cmd = steer_cmd

        # Optimal 1-step-ahead speed capped by friction circle & GGV preview
        v_opt_1 = float(z_opt[4 + 2])
        v_ref_0 = float(v_caps[0])
        # Extra 4.5 m kinematic preview prevents overshooting abrupt unmodeled corners
        v_prev_min = v_ref_0
        for extra_d in (1.5, 3.0, 4.5):
            v_ahead = self._interp_closed(s0 + extra_d, s_pts, total_len, spd_arr) * self.speed_scale
            v_prev_min = min(v_prev_min, math.sqrt(max(0.0, v_ahead * v_ahead + 2.0 * a_brake_eff * extra_d)))
        speed_cmd = float(np.clip(min(v_opt_1, v_prev_min), self.v_min_ctrl, max(self.v_min_ctrl, v_ref_0)))

        s_off = 4 * (N + 1) + 2 * N
        max_slack = float(np.max(np.maximum(0.0, z_opt[s_off : s_off + N])))
        return steer_cmd, speed_cmd, {
            "solver": "osqp",
            "status_val": float(status_val),
            "solve_ms": round(solve_ms, 3),
            "mu_eff": round(mu_eff, 4),
            "ey": round(ey0, 4),
            "epsi": round(epsi0, 4),
            "delta_ff": round(float(delta_ff[0]), 4),
            "max_slack": round(max_slack, 4),
            "fallback": 0.0,
        }
