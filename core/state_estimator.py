"""
Pure-NumPy 6-State Vehicle Extended Kalman Filter (EKF).

State vector: ``X = [x, y, psi, vx, vy, r]^T``
- Blended kinematic-dynamic bicycle prediction with exact 2x2 coupled implicit
  Jacobian integration on ``(vy, r)`` for unconditional stability.
- Integrated two-stage ``MultiSensorFaultDetector`` (Chi-square spike gate +
  progressive variance-based drift isolator + low-speed ZSMU update).
- Pure-NumPy vectorized midpoint-referenced SE(2) LiDAR scan deskewing (zero
  ``cv2`` or ``onnxruntime`` dependencies).
"""

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from core.fault_and_delay import MultiSensorFaultDetector
from core.types import VehicleState
from core.vehicle_params import VehicleParams


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class SixStateVehicleEKF:
    """Centralized 6-state EKF with live fault isolation, ZSMU, and scan deskew."""

    def __init__(
        self,
        params: Optional[VehicleParams] = None,
        speed_fault_detector: Optional[MultiSensorFaultDetector] = None,
        yaw_fault_detector: Optional[MultiSensorFaultDetector] = None,
        vx_blend_min: float = 1.5,
        vx_blend_max: float = 3.5,
    ) -> None:
        self.params = params if params is not None else VehicleParams()
        self.speed_fault_detector = (
            speed_fault_detector
            if speed_fault_detector is not None
            else MultiSensorFaultDetector(chi2_thresh=9.21, variance_thresh=0.45, zsmu_speed_limit_mps=6.0)
        )
        self.yaw_fault_detector = (
            yaw_fault_detector
            if yaw_fault_detector is not None
            else MultiSensorFaultDetector(chi2_thresh=9.21, variance_thresh=0.35, zsmu_speed_limit_mps=6.0)
        )
        self.vx_blend_min = float(vx_blend_min)
        self.vx_blend_max = max(self.vx_blend_min + 0.1, float(vx_blend_max))

        # Diagonal process noise rates per second [x, y, psi, vx, vy, r]
        self.q_diag = np.array([0.04, 0.04, 0.02, 0.50, 0.35, 0.40], dtype=np.float64)

        self.x_vec = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64) * 0.1
        self._last_steer_rad: float = 0.0
        self._time_sec: float = 0.0
        self.zsmu_count: int = 0
        self._initialized: bool = False
        self.mu_est: float = float(self.params.mu_nom)

    def set_mu_est(self, mu_est: float) -> None:
        """EMA-smooth live tire friction estimate into the EKF dynamic model."""
        if not math.isfinite(float(mu_est)):
            return
        clamped = max(0.35, min(1.40, float(mu_est)))
        self.mu_est = 0.75 * self.mu_est + 0.25 * clamped

    @property
    def total_faults_rejected(self) -> int:
        return int(
            self.speed_fault_detector.total_rejected_spikes
            + self.speed_fault_detector.total_rejected_drifts
            + self.yaw_fault_detector.total_rejected_spikes
            + self.yaw_fault_detector.total_rejected_drifts
        )

    def reset(
        self,
        x: float = 0.0,
        y: float = 0.0,
        psi: float = 0.0,
        vx: float = 0.0,
        vy: float = 0.0,
        yaw_rate: float = 0.0,
    ) -> None:
        self.x_vec[:] = (float(x), float(y), _wrap_angle(float(psi)), float(vx), float(vy), float(yaw_rate))
        self.P = np.eye(6, dtype=np.float64) * 0.1
        self._last_steer_rad = 0.0
        self._time_sec = 0.0
        self.zsmu_count = 0
        self._initialized = (abs(float(vx)) > 1e-6) or (abs(float(yaw_rate)) > 1e-6)
        self.mu_est = float(self.params.mu_nom)

    def state(self) -> VehicleState:
        return VehicleState(
            x=float(self.x_vec[0]),
            y=float(self.x_vec[1]),
            psi=float(self.x_vec[2]),
            vx=float(self.x_vec[3]),
            vy=float(self.x_vec[4]),
            yaw_rate=float(self.x_vec[5]),
            steer_rad=float(self._last_steer_rad),
            timestamp_sec=float(self._time_sec),
        )

    def _step_model(self, state: np.ndarray, dt: float, steer_rad: float, accel_mps2: float) -> np.ndarray:
        """One blended kinematic-dynamic bicycle step with exact 2x2 implicit (vy, r) solve."""
        p = self.params
        x, y, psi, vx, vy, r = [float(v) for v in state]
        delta = float(np.clip(steer_rad, -p.max_steer_rad, p.max_steer_rad))
        L = max(0.15, p.lf_m + p.lr_m)

        vx_next = max(-3.0, min(max(25.0, p.v_max_mps + 5.0), vx + float(accel_mps2) * dt))

        # Kinematic target states
        tan_d = math.tan(delta)
        r_kin = (vx / L) * tan_d
        vy_kin = (p.lr_m / L) * vx * tan_d

        # Blend weight: 0 (kinematic) -> 1 (dynamic)
        blend = float(np.clip((abs(vx) - self.vx_blend_min) / (self.vx_blend_max - self.vx_blend_min), 0.0, 1.0))

        if blend > 0.0 and abs(vx) > 0.5:
            vx_s = math.copysign(max(0.5, abs(vx)), vx)
            f_zf = p.mass_kg * p.gravity * (p.lr_m / L)
            f_zr = p.mass_kg * p.gravity * (p.lf_m / L)
            cf = self.mu_est * p.C_Sf * f_zf
            cr = self.mu_est * p.C_Sr * f_zr
            m = max(0.5, p.mass_kg)
            Iz = max(0.01, p.Iz_kgm2)

            alpha_f = delta - (vy + p.lf_m * r) / vx_s
            alpha_r = -(vy - p.lr_m * r) / vx_s
            fy_f = cf * max(-0.45, min(0.45, alpha_f))
            fy_r = cr * max(-0.45, min(0.45, alpha_r))
            cos_d = math.cos(delta)

            f_vy = (fy_f * cos_d + fy_r) / m - vx_s * r
            f_r = (p.lf_m * fy_f * cos_d - p.lr_m * fy_r) / Iz

            # Exact 2x2 coupled implicit Jacobian J = d(f_vy, f_r)/d(vy, r)
            j00 = -(cf * cos_d + cr) / (m * vx_s)
            j01 = -(p.lf_m * cf * cos_d - p.lr_m * cr) / (m * vx_s) - vx_s
            j10 = -(p.lf_m * cf * cos_d - p.lr_m * cr) / (Iz * vx_s)
            j11 = -(p.lf_m * p.lf_m * cf * cos_d + p.lr_m * p.lr_m * cr) / (Iz * vx_s)

            a00 = 1.0 - dt * j00
            a01 = -dt * j01
            a10 = -dt * j10
            a11 = 1.0 - dt * j11
            det = a00 * a11 - a01 * a10
            if abs(det) > 1e-9:
                rhs0 = dt * f_vy
                rhs1 = dt * f_r
                dvy = (a11 * rhs0 - a01 * rhs1) / det
                dr = (-a10 * rhs0 + a00 * rhs1) / det
                vy_dyn = float(np.clip(vy + dvy, -4.0, 4.0))
                r_dyn = float(np.clip(r + dr, -8.0, 8.0))
            else:
                vy_dyn = vy_kin
                r_dyn = r_kin
        else:
            vy_dyn = vy_kin
            r_dyn = r_kin

        vy_next = (1.0 - blend) * vy_kin + blend * vy_dyn
        r_next = (1.0 - blend) * r_kin + blend * r_dyn

        psi_mid = psi + 0.5 * r_next * dt
        cos_p = math.cos(psi_mid)
        sin_p = math.sin(psi_mid)
        vx_mid = 0.5 * (vx + vx_next)
        vy_mid = 0.5 * (vy + vy_next)
        x_next = x + (vx_mid * cos_p - vy_mid * sin_p) * dt
        y_next = y + (vx_mid * sin_p + vy_mid * cos_p) * dt
        psi_next = _wrap_angle(psi + r_next * dt)
        return np.array([x_next, y_next, psi_next, vx_next, vy_next, r_next], dtype=np.float64)

    def predict(self, dt: float, steer_rad: float, accel_mps2: float = 0.0) -> VehicleState:
        """Advance EKF state and covariance forward by ``dt`` seconds."""
        dt_safe = max(0.0, min(0.25, float(dt)))
        self._last_steer_rad = float(np.clip(steer_rad, -self.params.max_steer_rad, self.params.max_steer_rad))
        if dt_safe <= 1e-9:
            return self.state()

        x0 = self.x_vec.copy()
        x_pred = self._step_model(x0, dt_safe, self._last_steer_rad, accel_mps2)

        # Compact finite-difference Jacobian F (6 evaluations, < 15 us)
        F = np.empty((6, 6), dtype=np.float64)
        eps = 1e-4
        for j in range(6):
            xp = x0.copy()
            xp[j] += eps
            diff = self._step_model(xp, dt_safe, self._last_steer_rad, accel_mps2) - x_pred
            diff[2] = _wrap_angle(float(diff[2]))
            F[:, j] = diff / eps

        self.x_vec = x_pred
        self.P = F @ self.P @ F.T + np.diag(self.q_diag * dt_safe)
        self.P = 0.5 * (self.P + self.P.T)
        self._time_sec += dt_safe
        return self.state()

    def _kalman_update_scalar(self, idx: int, meas: float, meas_var: float, wrap_angle: bool = False) -> None:
        r_var = max(1e-6, float(meas_var))
        innov = float(meas) - float(self.x_vec[idx])
        if wrap_angle:
            innov = _wrap_angle(innov)
        s = float(self.P[idx, idx]) + r_var
        if s <= 1e-12:
            return
        K = self.P[:, idx] / s
        self.x_vec = self.x_vec + K * innov
        self.x_vec[2] = _wrap_angle(float(self.x_vec[2]))
        # Joseph-form covariance update
        I_KH = np.eye(6, dtype=np.float64)
        I_KH[:, idx] -= K
        self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * r_var
        self.P = 0.5 * (self.P + self.P.T)

    def update_sensors(
        self,
        speed_measurements: Optional[Dict[str, float]] = None,
        yaw_rate_measurements: Optional[Dict[str, float]] = None,
        steer_rad: float = 0.0,
        pose_meas: Optional[Tuple[float, float, float]] = None,
        r_speed: float = 0.04,
        r_yaw: float = 0.02,
        r_pose: Tuple[float, float, float] = (0.04, 0.04, 0.02),
    ) -> Dict[str, Any]:
        """Run fault-isolated sensor updates and low-speed ZSMU when warranted."""
        speed_info: Optional[Dict[str, Any]] = None
        yaw_info: Optional[Dict[str, Any]] = None
        zsmu_needed = False

        if not self._initialized:
            if pose_meas is not None:
                px, py, ppsi = pose_meas
                if math.isfinite(float(px)):
                    self.x_vec[0] = float(px)
                if math.isfinite(float(py)):
                    self.x_vec[1] = float(py)
                if math.isfinite(float(ppsi)):
                    self.x_vec[2] = _wrap_angle(float(ppsi))
            if speed_measurements:
                vals = [float(v) for v in speed_measurements.values() if math.isfinite(float(v))]
                if vals:
                    self.x_vec[3] = sum(vals) / float(len(vals))
            if yaw_rate_measurements:
                vals = [float(v) for v in yaw_rate_measurements.values() if math.isfinite(float(v))]
                if vals:
                    self.x_vec[5] = sum(vals) / float(len(vals))
            self._initialized = True
            return {
                "state": self.state(),
                "speed_fault_info": None,
                "yaw_fault_info": None,
                "zsmu_applied": False,
            }

        if speed_measurements:
            speed_info = self.speed_fault_detector.filter_measurements(
                speed_measurements,
                predicted=float(self.x_vec[3]),
                innovation_var=max(0.25, float(self.P[3, 3]) + r_speed),
                speed_mps=float(self.x_vec[3]),
            )
            if speed_info["accepted"]:
                n_acc = max(1, len(speed_info["accepted"]))
                self._kalman_update_scalar(3, float(speed_info["fused"]), r_speed / n_acc)
            zsmu_needed = zsmu_needed or bool(speed_info["zsmu_recommended"])

        if yaw_rate_measurements:
            mu_drop = max(0.0, float(self.params.mu_nom) - self.mu_est)
            yaw_info = self.yaw_fault_detector.filter_measurements(
                yaw_rate_measurements,
                predicted=float(self.x_vec[5]),
                innovation_var=max(
                    0.35,
                    float(self.P[5, 5]) + r_yaw + 0.08 * abs(float(self.x_vec[3])) + 0.25 * mu_drop,
                ),
                speed_mps=float(self.x_vec[3]),
            )
            if yaw_info["accepted"]:
                n_acc = max(1, len(yaw_info["accepted"]))
                self._kalman_update_scalar(5, float(yaw_info["fused"]), r_yaw / n_acc)
            zsmu_needed = zsmu_needed or bool(yaw_info["zsmu_recommended"])

        if pose_meas is not None:
            px, py, ppsi = pose_meas
            if math.isfinite(float(px)):
                self._kalman_update_scalar(0, float(px), r_pose[0])
            if math.isfinite(float(py)):
                self._kalman_update_scalar(1, float(py), r_pose[1])
            if math.isfinite(float(ppsi)):
                self._kalman_update_scalar(2, float(ppsi), r_pose[2], wrap_angle=True)

        zsmu_applied = False
        if zsmu_needed and abs(float(self.x_vec[3])) < self.speed_fault_detector.zsmu_speed_limit_mps:
            L = max(0.15, self.params.lf_m + self.params.lr_m)
            vy_kin = (self.params.lr_m / L) * float(self.x_vec[3]) * math.tan(
                float(np.clip(steer_rad, -self.params.max_steer_rad, self.params.max_steer_rad))
            )
            self._kalman_update_scalar(4, vy_kin, 0.08)
            self.zsmu_count += 1
            zsmu_applied = True

        return {
            "state": self.state(),
            "speed_fault_info": speed_info,
            "yaw_fault_info": yaw_info,
            "zsmu_applied": zsmu_applied,
        }

    def deskew_scan(
        self,
        ranges: np.ndarray,
        angles: np.ndarray,
        scan_duration_sec: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Midpoint-referenced SE(2) motion deskew for 2D LiDAR scans."""
        dur = float(scan_duration_sec)
        r_arr = np.asarray(ranges, dtype=np.float32)
        a_arr = np.asarray(angles, dtype=np.float32)
        n = r_arr.size
        if dur <= 1e-6 or n < 2:
            return r_arr, a_arr
        vx = float(self.x_vec[3])
        yr = float(self.x_vec[5])
        if abs(vx) <= 1e-4 and abs(yr) <= 1e-4:
            return r_arr, a_arr

        valid = np.isfinite(r_arr) & (r_arr > 0.03)
        dt_ray = np.linspace(-0.5 * dur, 0.5 * dur, n, dtype=np.float64)
        dtheta = yr * dt_ray
        dx = vx * dt_ray * np.cos(0.5 * dtheta)
        dy = vx * dt_ray * np.sin(0.5 * dtheta)

        a_f = a_arr.astype(np.float64)
        r_f = np.where(valid, r_arr.astype(np.float64), 0.0)
        x_end = dx + r_f * np.cos(a_f + dtheta)
        y_end = dy + r_f * np.sin(a_f + dtheta)

        r_corr = np.hypot(x_end, y_end).astype(np.float32)
        a_corr = np.arctan2(y_end, x_end).astype(np.float32)
        return np.where(valid, r_corr, r_arr), np.where(valid, a_corr, a_arr)
