"""
Pure-sensor online adaptive tire-friction estimator.

Compares filtered measured yaw rate against a matched first-order single-track
yaw-rate reference model (Mode A: understeer / cornering stiffness deficit) and
guards against sustained opposite-sign spinouts (Mode B), without reading any
ground-truth track ``mu``.
"""

import math
from typing import Dict, Optional


class OnlineFrictionEstimator:
    """Pure-sensor dual-mode tire-surface friction ``mu_hat`` estimator."""

    def __init__(
        self,
        mu_nom: float = 1.0489,
        C_Sf: float = 4.718,
        C_Sr: float = 5.4562,
        lf: float = 0.15875,
        lr: float = 0.17145,
        m: float = 3.74,
        gravity: float = 9.81,
        mu_min: float = 0.45,
        min_speed_mps: float = 4.0,
        min_steer_rad: float = 0.04,
        min_pred_ay_mps2: float = 5.2,
        alpha_down: float = 0.09,
        alpha_up: float = 0.03,
        nominal_deadband: float = 0.94,
        steer_lpf_tau_s: float = 0.04,
        yaw_ref_tau_s: float = 0.11,
        yaw_meas_tau_s: float = 0.03,
        min_steady_steps: int = 7,
    ) -> None:
        self.mu_nom = max(0.2, float(mu_nom))
        self.mu_min = min(self.mu_nom, max(0.2, float(mu_min)))
        self.C_Sf = max(0.2, float(C_Sf))
        self.C_Sr = max(0.2, float(C_Sr))
        self.lf = max(0.02, float(lf))
        self.lr = max(0.02, float(lr))
        self.L = self.lf + self.lr
        self.m = max(0.2, float(m))
        self.gravity = max(1.0, float(gravity))

        f_zf = self.m * self.gravity * (self.lr / self.L)
        f_zr = self.m * self.gravity * (self.lf / self.L)
        cf_tot = self.mu_nom * self.C_Sf * f_zf
        cr_tot = self.mu_nom * self.C_Sr * f_zr
        self.k_us_nom = (self.m / self.L) * (self.lr / max(1e-6, cf_tot) - self.lf / max(1e-6, cr_tot))

        self.min_speed_mps = max(0.5, float(min_speed_mps))
        self.min_steer_rad = max(0.005, float(min_steer_rad))
        self.min_pred_ay_mps2 = max(0.5, float(min_pred_ay_mps2))
        self.alpha_down = float(max(0.005, min(0.5, alpha_down)))
        self.alpha_up = float(max(0.001, min(0.2, alpha_up)))
        self.nominal_deadband = float(max(0.80, min(1.0, nominal_deadband)))
        self.steer_lpf_tau_s = max(0.0, float(steer_lpf_tau_s))
        self.yaw_ref_tau_s = max(0.0, float(yaw_ref_tau_s))
        self.yaw_meas_tau_s = max(0.0, float(yaw_meas_tau_s))
        self.min_steady_steps = max(1, int(min_steady_steps))

        self.mu_hat: float = self.mu_nom
        self._prev_steer: Optional[float] = None
        self._steer_lpf: float = 0.0
        self._r_nom_lpf: float = 0.0
        self._yr_lpf: float = 0.0
        self._steady_steps: int = 0
        self._low_grip_steps: int = 0
        self._spin_steps: int = 0
        self._mu_peak_obs: float = 0.0
        self.updates_count: int = 0
        self.last_ratio: float = 1.0

    def reset(self) -> None:
        """Reset adapted friction back to nominal surface grip."""
        self.mu_hat = self.mu_nom
        self._prev_steer = None
        self._steer_lpf = 0.0
        self._r_nom_lpf = 0.0
        self._yr_lpf = 0.0
        self._steady_steps = 0
        self._low_grip_steps = 0
        self._spin_steps = 0
        self._mu_peak_obs = 0.0
        self.updates_count = 0
        self.last_ratio = 1.0

    def yaw_rate_reference(self, speed_mps: float, steer_rad: float) -> float:
        """Compute nominal single-track steady-state yaw rate reference (rad/s)."""
        v = max(0.0, abs(float(speed_mps)))
        v2 = v * v
        return float(steer_rad) * v / max(0.1 * self.L, self.L + self.k_us_nom * v2)

    def update(
        self,
        speed_mps: float,
        yaw_rate_rad_s: float,
        steer_rad: float,
        dt: float = 0.01,
    ) -> float:
        """
        Update ``mu_hat`` from current velocity, yaw rate, and steering command.
        Returns updated ``mu_hat``.
        """
        if not (
            math.isfinite(speed_mps)
            and math.isfinite(yaw_rate_rad_s)
            and math.isfinite(steer_rad)
            and math.isfinite(dt)
            and dt > 0.0
        ):
            return self.mu_hat

        v = abs(float(speed_mps))
        steer = float(steer_rad)
        yr = float(yaw_rate_rad_s)
        dt_f = float(dt)

        a_st = dt_f / (self.steer_lpf_tau_s + dt_f) if self.steer_lpf_tau_s > 0.0 else 1.0
        self._steer_lpf = (1.0 - a_st) * self._steer_lpf + a_st * steer
        steer_eff = self._steer_lpf

        r_inst = self.yaw_rate_reference(v, steer_eff)
        a_ref = dt_f / (self.yaw_ref_tau_s + dt_f) if self.yaw_ref_tau_s > 0.0 else 1.0
        self._r_nom_lpf = (1.0 - a_ref) * self._r_nom_lpf + a_ref * r_inst

        a_meas = dt_f / (self.yaw_meas_tau_s + dt_f) if self.yaw_meas_tau_s > 0.0 else 1.0
        self._yr_lpf = (1.0 - a_meas) * self._yr_lpf + a_meas * yr
        mu_ay_meas = abs(v * self._yr_lpf) / self.gravity

        steer_rate = abs(steer - self._prev_steer) / dt_f if self._prev_steer is not None else 0.0
        self._prev_steer = steer

        if v >= 3.0:
            self._mu_peak_obs = max(0.0, self._mu_peak_obs - 0.004 * dt_f)

        # Mode B: Sustained opposite-sign spinout / rear instability
        spin_opposite = (
            v >= 4.0
            and abs(self._yr_lpf) > 1.8
            and (steer_eff * self._yr_lpf) < -0.06
            and abs(self._r_nom_lpf) > 0.45
            and (self._r_nom_lpf * self._yr_lpf) < -0.25
        )
        if spin_opposite:
            self._spin_steps += 1
        else:
            self._spin_steps = 0

        if self._spin_steps >= 4:
            self._steady_steps = 0
            self._low_grip_steps = 0
            self._mu_peak_obs *= 0.85
            self.mu_hat = max(self.mu_min, 0.85 * self.mu_hat + 0.15 * self.mu_min)
            self.updates_count += 1
            self.last_ratio = 0.45
            return self.mu_hat

        # Exclude low speed, straightaways, and rapid chicane transitions
        if v < self.min_speed_mps or abs(steer_eff) < self.min_steer_rad or steer_rate > 0.80:
            self._steady_steps = 0
            self._low_grip_steps = 0
            return self.mu_hat

        r_ref_abs = abs(self._r_nom_lpf)
        ay_pred_lpf = v * r_ref_abs
        if ay_pred_lpf < self.min_pred_ay_mps2 or r_ref_abs < 0.45:
            self._steady_steps = 0
            self._low_grip_steps = 0
            return self.mu_hat

        self._steady_steps += 1
        if self._steady_steps < self.min_steady_steps:
            return self.mu_hat

        # Matched yaw-response ratio: aligns transient phase between steer -> yaw_rate
        r_sign = 1.0 if self._r_nom_lpf >= 0.0 else -1.0
        yr_aligned = self._yr_lpf * r_sign
        ratio = max(0.0, yr_aligned) / max(0.35, r_ref_abs)
        self.last_ratio = float(max(0.0, min(1.25, ratio)))

        if ratio >= 0.88:
            self._low_grip_steps = 0
            # Only confirm higher grip when actual measured lateral accel proves it
            # (prevents slow sub-saturation corners on wet asphalt from resetting mu_hat to dry mu_nom).
            if r_ref_abs >= 0.82 * abs(r_inst) and ay_pred_lpf >= 4.5:
                self._mu_peak_obs = max(self._mu_peak_obs, min(self.mu_nom, mu_ay_meas))
            if self.mu_hat < self.mu_nom and mu_ay_meas >= 0.85 * self.mu_hat:
                target_mu = min(self.mu_nom, max(self._mu_peak_obs, mu_ay_meas / 0.85))
                if target_mu > self.mu_hat:
                    self.mu_hat = (1.0 - self.alpha_up) * self.mu_hat + self.alpha_up * target_mu
                    self.updates_count += 1
        elif ratio < 0.72:
            # Distinguish true deep tire saturation from corner-exit unwinding or dry-hairpin transients.
            not_unwinding = abs(r_inst) >= 0.85 * r_ref_abs
            mu_obs = max(self.mu_min, min(self.mu_nom, max(mu_ay_meas, self.mu_nom * ratio)))
            if not_unwinding and ay_pred_lpf >= 7.5 and ratio < 0.72:
                self._low_grip_steps += 1
                self.mu_hat = (1.0 - self.alpha_down) * self.mu_hat + self.alpha_down * mu_obs
                if self._low_grip_steps >= 14:
                    self._mu_peak_obs = (1.0 - self.alpha_down) * self._mu_peak_obs + self.alpha_down * mu_obs
                self.updates_count += 1
            elif not_unwinding and ratio < 0.72:
                self._low_grip_steps = max(0, self._low_grip_steps - 1)
                a_mild = 0.35 * self.alpha_down
                self.mu_hat = (1.0 - a_mild) * self.mu_hat + a_mild * mu_obs
                self.updates_count += 1
            else:
                self._low_grip_steps = 0
        else:
            self._low_grip_steps = max(0, self._low_grip_steps - 1)

        floor_mu = max(self.mu_min, min(self.mu_nom, self._mu_peak_obs))
        self.mu_hat = max(floor_mu, min(self.mu_nom, self.mu_hat))
        return self.mu_hat

    def speed_scale(self) -> float:
        """
        Return velocity scaling factor ``sqrt(mu_hat / mu_nom)`` in ``[0.62, 1.0]``.
        Returns exact ``1.0`` inside nominal grip deadband so dry-track speed is untouched.
        """
        if self.mu_hat >= self.nominal_deadband * self.mu_nom:
            return 1.0
        scale = math.sqrt(max(0.1, self.mu_hat / self.mu_nom))
        return float(max(0.62, min(1.0, scale)))

    def snapshot(self) -> Dict[str, float]:
        """Return diagnostic summary dictionary."""
        return {
            "mu_nom": float(self.mu_nom),
            "mu_hat": round(float(self.mu_hat), 4),
            "speed_scale": round(self.speed_scale(), 4),
            "last_ratio": round(float(self.last_ratio), 4),
            "updates": float(self.updates_count),
        }
