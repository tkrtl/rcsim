"""
Single-Ackermann 4-State Online DARE-LQR Controller (1:10 RC adaptation).

Online 4-state discrete-time algebraic Riccati (DARE-LQR) lateral controller
for front-steer Single-Ackermann 1:10 autonomous RC cars:
  - State:   X = [e_y, e_y_dot, e_psi, e_psi_dot]^T
  - Input:   u = delta_feedback (rad), decoupled from curvature feedforward
  - Jacobian: g_delta = v_m / (L * max(0.5, cos^2(delta_ff)))
              (NOT 2*v/L, which applies only to 4WS Dual-Ackermann platforms!)

Key features:
  1. Online 4x4 Discrete Algebraic Riccati Equation (DARE) fixed-point solver.
  2. Hybrid model + measurement error derivative estimation (noise-free damping).
  3. Asymptotic smooth path acquisition heading target with hysteresis.
  4. Segmented straight / curve / single-line feedback scaling.
  5. Curvature + error-gated speed cap for safe tight-hairpin entry.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np


def solve_dare_4x4(
    A: np.ndarray,
    B: np.ndarray,
    Q: np.ndarray,
    R: float,
    max_iter: int = 60,
    tol: float = 1e-6,
) -> np.ndarray:
    """Solve single-input 4x4 infinite-horizon DARE via zero-alloc scalar fixed-point iteration."""
    # Exploit the exact sparse structure of the 4-state kinematic error model:
    # A = [[1, dt, 0, 0], [0, 0, v, 0], [0, 0, 1, dt], [0, 0, 0, 0]], B = [0, 0, 0, g]^T
    dt = float(A[0, 1])
    v = float(A[1, 2])
    g = float(B[3, 0])
    q00, q11, q22, q33 = float(Q[0, 0]), float(Q[1, 1]), float(Q[2, 2]), float(Q[3, 3])
    r_val = max(1e-6, float(R))
    gg = g * g

    p00, p01, p02, p03 = q00, 0.0, 0.0, 0.0
    p11, p12, p13 = q11, 0.0, 0.0
    p22, p23 = q22, 0.0
    p33 = q33

    for _ in range(int(max_iter)):
        # PA rows for sparse A (col 0: r0, col 1: dt*r0, col 2: v*r1+r2, col 3: dt*r2)
        atpa_00 = p00
        atpa_01 = p00 * dt
        atpa_02 = p01 * v + p02
        atpa_03 = p02 * dt
        atpa_11 = p00 * dt * dt
        atpa_12 = dt * (p01 * v + p02)
        atpa_13 = p02 * dt * dt
        atpa_22 = v * (p11 * v + 2.0 * p12) + p22
        atpa_23 = dt * (p12 * v + p22)
        atpa_33 = p22 * dt * dt

        # c = A^T P B / g (sparse B has only entry 3 = g)
        c0 = p03
        c1 = p03 * dt
        c2 = p13 * v + p23
        c3 = p23 * dt
        s_inv = gg / max(1e-12, r_val + gg * p33)

        np00 = q00 + atpa_00 - s_inv * c0 * c0
        np01 = atpa_01 - s_inv * c0 * c1
        np02 = atpa_02 - s_inv * c0 * c2
        np03 = atpa_03 - s_inv * c0 * c3
        np11 = q11 + atpa_11 - s_inv * c1 * c1
        np12 = atpa_12 - s_inv * c1 * c2
        np13 = atpa_13 - s_inv * c1 * c3
        np22 = q22 + atpa_22 - s_inv * c2 * c2
        np23 = atpa_23 - s_inv * c2 * c3
        np33 = q33 + atpa_33 - s_inv * c3 * c3

        diff = max(
            abs(np00 - p00), abs(np01 - p01), abs(np02 - p02), abs(np03 - p03),
            abs(np11 - p11), abs(np12 - p12), abs(np13 - p13),
            abs(np22 - p22), abs(np23 - p23), abs(np33 - p33),
        )
        p00, p01, p02, p03 = np00, np01, np02, np03
        p11, p12, p13 = np11, np12, np13
        p22, p23, p33 = np22, np23, np33
        if diff < tol:
            break

    k_scale = g / max(1e-9, r_val + gg * p33)
    return np.array(
        [
            k_scale * p03,
            k_scale * p03 * dt,
            k_scale * (p13 * v + p23),
            k_scale * p23 * dt,
        ],
        dtype=np.float64,
    )


class FourStateDARELQRController:
    """
    Pure-NumPy Single-Ackermann 4-State Online DARE-LQR path-tracking controller.

    Coordinate / Sign Convention (matches ROS / CoreRacingBrain, +steer = LEFT):
      - `lat_err_m` (from BevWhiteLineTracker): + means road center is LEFT of car
        -> `e_y = -lat_err_m` (+ means car is LEFT of road center -> steer RIGHT < 0).
      - `heading_err_rad` (from BevWhiteLineTracker): + means road tangent points LEFT
        -> `e_psi = -heading_err_rad` (+ means car nose points LEFT -> steer RIGHT < 0).
      - `curvature_1pm`: + means LEFT curve (-> delta_ff > 0).
    """

    def __init__(
        self,
        wheelbase_m: float = 0.33,
        q_diag: tuple[float, float, float, float] = (10.0, 0.35, 9.0, 0.30),
        r_weight: float = 5.5,
        straight_fb_scale: float = 0.65,
        curve_fb_scale: float = 1.00,
        single_line_fb_mult: float = 0.85,
        acq_enter_ey_m: float = 0.24,
        acq_exit_ey_m: float = 0.10,
        acq_gain: float = 0.85,
        acq_merge_len_m: float = 1.35,
        max_curve_speed_mps: float = 3.40,
        a_lat_max_mps2: float = 3.8,
    ) -> None:
        self.wheelbase_m = max(0.15, float(wheelbase_m))
        self.Q = np.diag(np.asarray(q_diag, dtype=np.float64))
        self.R = max(0.1, float(r_weight))
        self.straight_fb_scale = float(straight_fb_scale)
        self.curve_fb_scale = float(curve_fb_scale)
        self.single_line_fb_mult = float(single_line_fb_mult)
        self.acq_enter_ey_m = float(acq_enter_ey_m)
        self.acq_exit_ey_m = float(acq_exit_ey_m)
        self.acq_gain = float(acq_gain)
        self.acq_merge_len_m = max(0.4, float(acq_merge_len_m))
        self.max_curve_speed_mps = max(1.5, float(max_curve_speed_mps))
        self.a_lat_max_mps2 = max(1.5, float(a_lat_max_mps2))

        self._has_prev: bool = False
        self._prev_ey: float = 0.0
        self._prev_epsi: float = 0.0
        self._ey_dot_f: float = 0.0
        self._epsi_dot_f: float = 0.0
        self._prev_steer: float = 0.0
        self._acq_active: bool = False

    def reset(self) -> None:
        self._has_prev = False
        self._prev_ey = 0.0
        self._prev_epsi = 0.0
        self._ey_dot_f = 0.0
        self._epsi_dot_f = 0.0
        self._prev_steer = 0.0
        self._acq_active = False

    def compute(
        self,
        lat_err_m: float,
        heading_err_rad: float,
        curvature_1pm: float,
        speed_mps: float,
        dt: float,
        yaw_rate_rad_s: Optional[float] = None,
        max_steer_rad: float = 0.4538,
        single_line_mode: bool = False,
        far_heading_err_rad: Optional[float] = None,
    ) -> Dict[str, Any]:
        dt_safe = max(0.005, min(0.15, float(dt)))
        v_m = max(0.35, abs(float(speed_mps)))
        L = self.wheelbase_m

        # Convert BevWhiteLineTracker sign (+road left) to car-error frame (+car left)
        e_y = float(np.clip(-float(lat_err_m), -2.5, 2.5))
        e_psi = float(np.clip(-float(heading_err_rad), -1.2, 1.2))
        kappa_ff = float(np.clip(float(curvature_1pm), -1.2, 1.2))
        is_curve = abs(kappa_ff) > 0.10

        # Smooth asymptotic path acquisition hysteresis (Section 11.1-11.2)
        if not self._acq_active and abs(e_y) > self.acq_enter_ey_m:
            self._acq_active = True
        elif self._acq_active and abs(e_y) < self.acq_exit_ey_m:
            self._acq_active = False

        # Curvature feedforward (Section 6.4 — decoupled from LQR feedback)
        delta_ff = math.atan(L * kappa_ff)
        cos_ff = math.cos(delta_ff)
        # Single-Ackermann steering Jacobian: v / (L * cos^2(delta_ff))
        g_delta = v_m / (L * max(0.5, cos_ff * cos_ff))

        # Hybrid model + measurement error rates (Section 8.1-8.2)
        ey_dot_model = v_m * math.sin(e_psi)
        if yaw_rate_rad_s is not None and math.isfinite(float(yaw_rate_rad_s)):
            epsi_dot_model = float(yaw_rate_rad_s) - v_m * kappa_ff
        else:
            epsi_dot_model = v_m * (math.tan(self._prev_steer) / L - kappa_ff)

        if self._has_prev:
            ey_dot_meas = float(np.clip((e_y - self._prev_ey) / dt_safe, -3.0, 3.0))
            d_psi = (e_psi - self._prev_epsi + math.pi) % (2.0 * math.pi) - math.pi
            epsi_dot_meas = float(np.clip(d_psi / dt_safe, -4.0, 4.0))
            w_meas = 0.30 if is_curve else 0.12
            ey_dot_sample = (1.0 - w_meas) * ey_dot_model + w_meas * ey_dot_meas
            epsi_dot_sample = (1.0 - w_meas) * epsi_dot_model + w_meas * epsi_dot_meas
        else:
            ey_dot_sample = ey_dot_model
            epsi_dot_sample = epsi_dot_model

        alpha_r = 0.35
        if not self._has_prev:
            self._ey_dot_f = ey_dot_sample
            self._epsi_dot_f = epsi_dot_sample
        else:
            self._ey_dot_f += alpha_r * (ey_dot_sample - self._ey_dot_f)
            self._epsi_dot_f += alpha_r * (epsi_dot_sample - self._epsi_dot_f)

        ey_dot = float(np.clip(self._ey_dot_f, -1.5, 1.5))
        epsi_dot = float(np.clip(self._epsi_dot_f, -2.5, 2.5))

        self._prev_ey = e_y
        self._prev_epsi = e_psi
        self._has_prev = True

        # Construct discrete 4-state error system and solve DARE online
        A = np.array(
            [
                [1.0, dt_safe, 0.0, 0.0],
                [0.0, 0.0, v_m, 0.0],
                [0.0, 0.0, 1.0, dt_safe],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        B = np.array([[0.0], [0.0], [0.0], [g_delta]], dtype=np.float64)
        K = solve_dare_4x4(A, B, self.Q, self.R)

        # Apply smooth acquisition shaping & segmented feedback scaling (Sections 8.3 & 11.2)
        e_y_eff = e_y
        e_psi_ctrl = e_psi
        if self._acq_active and abs(kappa_ff) < 0.22:
            e_psi_target = self.acq_gain * math.atan2(-e_y, self.acq_merge_len_m)
            e_psi_ctrl = e_psi - e_psi_target
            e_y_eff = 0.45 * e_y
            fb_scale = 0.78
        else:
            fb_scale = self.curve_fb_scale if is_curve else self.straight_fb_scale
            if not is_curve and abs(e_y_eff) < 0.03:
                # 3 cm smooth deadzone on straights eliminates micro-hunting
                e_y_eff *= abs(e_y_eff) / 0.03

        if single_line_mode:
            fb_scale *= self.single_line_fb_mult

        delta_fb = -fb_scale * (
            float(K[0]) * e_y_eff
            + float(K[1]) * ey_dot
            + float(K[2]) * e_psi_ctrl
            + float(K[3]) * epsi_dot
        )

        max_s = max(0.05, float(max_steer_rad))
        steer_rad = float(np.clip(delta_ff + delta_fb, -max_s, max_s))
        self._prev_steer = steer_rad

        if far_heading_err_rad is not None and math.isfinite(float(far_heading_err_rad)):
            far_f = float(np.clip(float(far_heading_err_rad), -1.2, 1.2))
            hdg_preview = max(abs(e_psi), 0.85 * abs(far_f))
            k_preview = abs(far_f - float(heading_err_rad)) / 1.6
        else:
            hdg_preview = abs(e_psi)
            k_preview = 0.0

        # Error-gated & far-curvature-gated speed cap (Sections 10.2-10.3)
        f_e = float(np.clip(1.0 / (1.0 + 1.45 * abs(e_y) + 1.35 * hdg_preview), 0.36, 1.0))
        k_est = max(0.05, max(abs(kappa_ff), k_preview) + 0.55 * abs(e_y) + 0.65 * hdg_preview)
        v_curv = math.sqrt(self.a_lat_max_mps2 / k_est)
        v_cap = max(1.55, min(self.max_curve_speed_mps * f_e, v_curv))
        if single_line_mode:
            v_cap = min(v_cap, 2.25)

        k_list: List[float] = [round(float(val), 5) for val in K]
        return {
            "steer_rad": steer_rad,
            "v_cap_mps": round(v_cap, 3),
            "K": k_list,
            "e_y": round(e_y, 4),
            "e_psi": round(e_psi, 4),
            "delta_ff": round(delta_ff, 4),
            "delta_fb": round(delta_fb, 4),
            "acquisition_active": bool(self._acq_active),
        }
