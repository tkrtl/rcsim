"""
Pure-Python reference QP Control Barrier Function (CBF) Safety Filter.

Matches ``cpp_core/src/cbf_safety_filter.cpp`` (< 1e-4 parity) using Dykstra's
alternating projections on the exact 2-variable weighted QP:
    min  w_steer * (delta - delta_nom)^2 + w_accel * (a - a_nom)^2
    s.t. a_i * delta + b_i * a >= c_i  (wall + longitudinal + H2H rival CBFs)
         delta in [s_min, s_max], a in [a_lo, a_hi]

Zero cv2 / onnxruntime / city_router dependencies.
"""

import math
from typing import Any, Dict, List, Optional, Tuple


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class CBFSafetyFilter:
    """Minimal-intervention 2D QP CBF safety filter."""

    def __init__(
        self,
        wheelbase_m: float = 0.3302,
        car_width_m: float = 0.31,
        car_length_m: float = 0.58,
        safety_margin_m: float = 0.08,
        alpha_cbf: float = 2.6,
        w_steer: float = 12.0,
        w_accel: float = 1.0,
        a_max: float = 9.0,
        a_brake: float = 9.5,
        d_stop_buffer_m: float = 0.25,
    ) -> None:
        self.wheelbase_m = max(0.15, float(wheelbase_m))
        self.car_width_m = max(0.15, float(car_width_m))
        self.car_length_m = max(0.20, float(car_length_m))
        self.safety_margin_m = max(0.02, float(safety_margin_m))
        self.alpha_cbf = max(0.2, float(alpha_cbf))
        self.w_steer = max(0.1, float(w_steer))
        self.w_accel = max(0.05, float(w_accel))
        self.a_max = max(0.5, float(a_max))
        self.a_brake = max(1.0, float(a_brake))
        self.d_stop_buffer_m = max(0.05, float(d_stop_buffer_m))

    def filter(
        self,
        steer_nom: float,
        accel_nom: float,
        speed_mps: float,
        s_min: float = -0.4189,
        s_max: float = 0.4189,
        dt: float = 0.02,
        mu_est: float = 0.85,
        d_left_wall: float = 4.0,
        d_right_wall: float = 4.0,
        d_front_obs: float = 10.0,
        rival_state: Optional[Tuple[float, float, float]] = None,
    ) -> Dict[str, Any]:
        """Filter nominal ``(steer_nom, accel_nom)`` through linear CBF half-spaces."""
        if not (math.isfinite(steer_nom) and math.isfinite(accel_nom) and math.isfinite(speed_mps)):
            return {
                "steer_rad": 0.0,
                "accel_mps2": -self.a_brake,
                "target_speed_mps": 0.0,
                "min_barrier_val": 0.0,
                "intervened": True,
                "num_constraints": 0,
            }

        dt_s = _clamp(float(dt), 0.005, 0.15)
        v = max(0.0, float(speed_mps))
        mu = _clamp(float(mu_est) if math.isfinite(float(mu_est)) else 0.85, 0.25, 1.50)
        half_w = 0.5 * self.car_width_m + self.safety_margin_m
        half_l = 0.5 * self.car_length_m + self.d_stop_buffer_m
        L = self.wheelbase_m

        eff_a_lat = 0.96 * mu * 9.81
        d_lo = min(float(s_min), float(s_max))
        d_hi = max(float(s_min), float(s_max))
        a_lo = -min(self.a_brake, 1.05 * mu * 9.81)
        a_hi = min(self.a_max, 1.05 * mu * 9.81)

        d0 = _clamp(float(steer_nom), d_lo, d_hi)
        a0 = _clamp(float(accel_nom), a_lo, a_hi)

        cons: List[Tuple[float, float, float]] = []

        h_left = float(d_left_wall) - half_w
        if math.isfinite(d_left_wall) and h_left < 0.45 and v > 0.4:
            look = max(0.35, v * 0.18)
            d_max_left = math.atan((L * max(0.0, self.alpha_cbf * h_left)) / (v * look))
            cons.append((-1.0, 0.0, -_clamp(d_max_left, 0.02, abs(d_hi))))

        h_right = float(d_right_wall) - half_w
        if math.isfinite(d_right_wall) and h_right < 0.45 and v > 0.4:
            look = max(0.35, v * 0.18)
            d_max_right = math.atan((L * max(0.0, self.alpha_cbf * h_right)) / (v * look))
            cons.append((1.0, 0.0, -_clamp(d_max_right, 0.02, abs(d_lo))))

        a_brk_eff = max(2.0, 0.90 * mu * 9.81)
        min_h = min(h_left, h_right)
        if math.isfinite(d_front_obs):
            h_front = float(d_front_obs) - half_l - (v * v) / (2.0 * a_brk_eff)
            min_h = min(min_h, h_front)
            if h_front < 0.85 and v > 0.3:
                a_safe = _clamp(self.alpha_cbf * h_front * 2.5, a_lo, a_hi)
                cons.append((0.0, -1.0, -a_safe))

        if rival_state is not None:
            rdx, rdy, rvx_rel = float(rival_state[0]), float(rival_state[1]), float(rival_state[2])
            if math.isfinite(rdx) and math.isfinite(rdy) and 0.05 < rdx < 4.5 and abs(rdy) < 1.2:
                safe_lat = self.car_width_m + 0.18
                gap_lat = abs(rdy) - safe_lat
                v_close = max(0.0, -rvx_rel)
                d_brk_r = (v_close * v_close) / (2.0 * a_brk_eff)
                h_riv = rdx - half_l - d_brk_r
                min_h = min(min_h, max(h_riv, gap_lat))
                if gap_lat < 0.12 and h_riv < 1.2:
                    push_sign = -1.0 if rdy >= 0.0 else 1.0
                    urgency = _clamp((1.2 - h_riv) / 1.2, 0.0, 1.0)
                    lat_req = 0.08 * urgency + 0.16 * _clamp((0.12 - gap_lat) / 0.25, 0.0, 1.0)
                    cons.append((push_sign, -0.025 * urgency, lat_req - 0.02))

        if v > 3.5:
            d_grip = math.atan(eff_a_lat * L / max(1.0, v * v))
            d_lim = _clamp(d_grip * 1.15, 0.10, max(abs(d_lo), abs(d_hi)))
            d_lo = max(d_lo, -d_lim)
            d_hi = min(d_hi, d_lim)

        sq_wd = math.sqrt(self.w_steer)
        sq_wa = math.sqrt(self.w_accel)
        d = _clamp(d0, d_lo, d_hi)
        a = _clamp(a0, a_lo, a_hi)

        if cons:
            z0_nom, z1_nom = sq_wd * d0, sq_wa * a0
            z0, z1 = sq_wd * d, sq_wa * a
            dyk_p = [[0.0, 0.0] for _ in cons]
            bx0, bx1 = 0.0, 0.0
            for it in range(20):
                all_ok = True
                for i, (ca, cb, cc) in enumerate(cons):
                    g0, g1 = ca / sq_wd, cb / sq_wa
                    nn = g0 * g0 + g1 * g1
                    if nn < 1e-12:
                        continue
                    tx0, tx1 = z0 + dyk_p[i][0], z1 + dyk_p[i][1]
                    viol = cc - (g0 * tx0 + g1 * tx1)
                    if viol > 0.0:
                        step = viol / nn
                        nx0, nx1 = tx0 + step * g0, tx1 + step * g1
                        dyk_p[i][0], dyk_p[i][1] = tx0 - nx0, tx1 - nx1
                        z0, z1 = nx0, nx1
                        all_ok = False
                    else:
                        dyk_p[i][0], dyk_p[i][1] = 0.0, 0.0
                tx0, tx1 = z0 + bx0, z1 + bx1
                nx0 = _clamp(tx0, sq_wd * d_lo, sq_wd * d_hi)
                nx1 = _clamp(tx1, sq_wa * a_lo, sq_wa * a_hi)
                if abs(nx0 - z0) > 1e-7 or abs(nx1 - z1) > 1e-7:
                    all_ok = False
                bx0, bx1 = tx0 - nx0, tx1 - nx1
                z0, z1 = nx0, nx1
                if it >= 2 and all_ok:
                    break
            d = _clamp(z0 / sq_wd, d_lo, d_hi)
            a = _clamp(z1 / sq_wa, a_lo, a_hi)
            if (z0 - z0_nom) ** 2 + (z1 - z1_nom) ** 2 < 1e-10:
                d, a = d0, a0

        intervened = (abs(d - float(steer_nom)) > 1e-3) or (abs(a - float(accel_nom)) > 1e-2)
        return {
            "steer_rad": d,
            "accel_mps2": a,
            "target_speed_mps": max(0.0, v + a * dt_s),
            "min_barrier_val": min_h,
            "intervened": intervened,
            "num_constraints": len(cons),
        }
