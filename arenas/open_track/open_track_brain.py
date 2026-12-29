"""
Isolated Open-Track Blind Racing Brain (e.g., Unity 6.7 Nürburgring GP strict blind).

ZERO YOLO / ``onnxruntime``, ZERO MPCC / SQP / MAP, ZERO ``CityRoadGraph``,
ZERO DonkeyCar, ZERO ``slam_mapper``.

Stack:
- ``BevWhiteLineTracker`` (2D directional top-hat + asphalt-adjacent filter + far-heading preview)
- ``FourStateDARELQRController`` (Single-Ackermann ``v / (L * max(0.5, cos^2(delta_ff)))``)
- ``ObservationDelayCompensator`` (odometry-integrated lane lag compensation)
- ``LidarSafetyShield`` (pure-NumPy FTG + disparity extender + curved-corridor TTC + recovery)
"""

from collections import deque
import math
import time
from typing import Any, Deque, Dict, Optional, Tuple

import numpy as np

from config import load_config
from control_modules.four_state_dare_lqr import FourStateDARELQRController
from core.fault_and_delay import ObservationDelayCompensator
from core.safety_shield import LidarSafetyShield
from core.types import ControlOutput
from core.vehicle_params import VehicleParams
from perception_modules.bev_lane_tracker import BevWhiteLineTracker


class _NullDetector:
    """Lightweight stub so HUD/bridge telemetry can read ``detector.last_infer_ms``."""

    active_provider: str = "NONE"
    last_infer_ms: float = 0.0
    has_stage2_cls: bool = False


class _LightweightSlipEstimator:
    """Minimal servo-lag-compensated Ackermann understeer/oversteer estimator (zero cv2/onnx)."""

    def __init__(
        self,
        wheelbase_m: float = 0.32,
        understeer_gradient: float = 0.015,
        servo_tau_sec: float = 0.03,
        min_gain: float = 0.55,
        max_gain: float = 1.25,
        oversteer_damping: float = 0.35,
        countersteer_gain: float = 0.06,
    ) -> None:
        self.wheelbase_m = max(1e-3, float(wheelbase_m))
        self.understeer_gradient = max(0.0, float(understeer_gradient))
        self.servo_tau_sec = max(0.0, float(servo_tau_sec))
        self.min_gain = min(1.0, max(0.1, float(min_gain)))
        self.max_gain = max(1.0, float(max_gain))
        self.oversteer_damping = max(0.0, float(oversteer_damping))
        self.countersteer_gain = max(0.0, float(countersteer_gain))
        self._filtered_steer = 0.0

    def reset(self) -> None:
        self._filtered_steer = 0.0

    def slip_compensated_steer(
        self,
        cmd_steer_rad: float,
        speed_mps: float,
        measured_yaw_rate_rad_s: float,
        max_steer_rad: float,
        dt: float,
    ) -> float:
        steer = max(-1.4, min(1.4, float(cmd_steer_rad)))
        if dt > 0.0 and self.servo_tau_sec > 0.0:
            alpha = 1.0 - math.exp(-dt / self.servo_tau_sec)
            self._filtered_steer += alpha * (steer - self._filtered_steer)
            eff_steer = self._filtered_steer
        else:
            self._filtered_steer = steer
            eff_steer = steer

        v = max(0.0, float(speed_mps))
        r_meas = float(measured_yaw_rate_rad_s)
        r_kin = (v / self.wheelbase_m) * math.tan(eff_steer)
        r_err = r_meas - r_kin
        same_sign = (eff_steer * r_meas) > 0.0
        excess_yaw = (abs(r_meas) - abs(r_kin)) if same_sign else 0.0

        gain = 1.0
        counter = 0.0
        if abs(eff_steer) > 0.02 and v > 0.8:
            if excess_yaw > 0.15:
                gain = max(self.min_gain, 1.0 - self.oversteer_damping * min(1.0, excess_yaw / 2.5))
                counter = -math.copysign(min(0.14, self.countersteer_gain * excess_yaw), r_meas)
            elif same_sign and abs(r_err) > 0.15:
                deficit = max(0.0, abs(r_kin) - abs(r_meas))
                gain = min(self.max_gain, 1.0 + self.understeer_gradient * v * deficit)
        return max(-max_steer_rad, min(max_steer_rad, steer * gain + counter))


class OpenTrackBlindBrain:
    """Isolated blind open-track brain: BEV white lines + 4S-DARE-LQR + LiDAR Safety Shield."""

    def __init__(
        self,
        v_max_mps: Optional[float] = None,
        max_steer_rad: Optional[float] = None,
        max_lidar_range_m: Optional[float] = None,
        cfg: Optional[Dict[str, Any]] = None,
        control_delay_sec: Optional[float] = None,
        use_cpp: Any = "auto",
    ) -> None:
        self.cfg: Dict[str, Any] = load_config() if cfg is None else cfg
        veh_cfg = self.cfg.get("vehicle", {}) or {}
        ctrl_cfg = self.cfg.get("control", {}) or {}
        lidar_cfg = self.cfg.get("lidar", {}) or {}
        real_cfg = self.cfg.get("realism", {}) or {}

        self.wheelbase_m = max(0.15, float(veh_cfg.get("wheelbase_m", 0.32)))
        self.car_width_m = max(0.15, float(veh_cfg.get("width_m", 0.28)))
        self.car_length_m = max(0.20, float(veh_cfg.get("length_m", 0.46)))
        self.tire_grip_mu = max(0.15, float(real_cfg.get("tire_grip_mu", 0.85)))
        self.esc_lag_sec = max(0.0, float(real_cfg.get("esc_lag_sec", 0.06)))
        self.max_steer_rad = (
            abs(float(max_steer_rad))
            if max_steer_rad is not None
            else math.radians(
                min(
                    float(veh_cfg.get("max_steer_deg", 26.0)),
                    float(ctrl_cfg.get("max_steer_deg", 26.0)),
                )
            )
        )
        self.max_steer_rate_rad_s = math.radians(float(veh_cfg.get("max_steer_rate_dps", 160.0)))
        self.v_min_mps = float(ctrl_cfg.get("v_min_mps", 1.2))
        self.v_max_mps = float(ctrl_cfg.get("v_max_mps", 6.5) if v_max_mps is None else v_max_mps)
        self.throttle_max = float(ctrl_cfg.get("throttle_max", 0.50))
        self.max_lidar_range_m = float(
            lidar_cfg.get("max_range_m", 12.0) if max_lidar_range_m is None else max_lidar_range_m
        )
        self.safety_margin_m = float(ctrl_cfg.get("safety_margin_m", 0.08))
        self.disparity_thresh_m = float(ctrl_cfg.get("disparity_thresh_m", 0.30))
        self.ttc_brake_sec = float(ctrl_cfg.get("ttc_brake_sec", 0.28))
        self.k_steer = float(ctrl_cfg.get("k_steer", 2.4))
        self.d_lookahead_m = float(ctrl_cfg.get("lookahead_m", 4.5))
        self.control_delay_sec: float = float(
            ctrl_cfg.get("control_delay_sec", 0.06) if control_delay_sec is None else control_delay_sec
        )

        params = VehicleParams(
            wheelbase_m=self.wheelbase_m,
            car_width_m=self.car_width_m,
            car_length_m=self.car_length_m,
            mu_nom=self.tire_grip_mu,
            max_steer_rad=self.max_steer_rad,
            max_steer_rate_rad_s=self.max_steer_rate_rad_s,
            v_max_mps=self.v_max_mps,
            esc_lag_sec=self.esc_lag_sec,
            servo_latency_sec=float(real_cfg.get("servo_latency_sec", 0.03)),
        )
        self.safety_shield = LidarSafetyShield(
            params=params,
            v_min_mps=self.v_min_mps,
            v_max_mps=self.v_max_mps,
            max_steer_rad=self.max_steer_rad,
            max_lidar_range_m=self.max_lidar_range_m,
            safety_margin_m=self.safety_margin_m,
            disparity_thresh_m=self.disparity_thresh_m,
            ttc_brake_sec=self.ttc_brake_sec,
            k_steer=self.k_steer,
            d_lookahead_m=self.d_lookahead_m,
            max_steer_rate_rad_s=self.max_steer_rate_rad_s,
            car_width_m=self.car_width_m,
            car_length_m=self.car_length_m,
            tire_grip_mu=self.tire_grip_mu,
        )
        self.bev_tracker = BevWhiteLineTracker(cfg=self.cfg)
        self.cpp_backend_active: bool = False
        want_cpp = use_cpp is True
        if use_cpp == "auto":
            from core.cpp_bridge import is_cpp_core_available

            want_cpp = is_cpp_core_available()
        if want_cpp:
            from core.cpp_bridge import CppFourStateDARELQR

            self.open_road_lqr: Any = CppFourStateDARELQR(wheelbase_m=self.wheelbase_m)
            self.cpp_backend_active = True
        else:
            self.open_road_lqr = FourStateDARELQRController(wheelbase_m=self.wheelbase_m)
        self._obs_delay_comp = ObservationDelayCompensator()
        self.slip_estimator = _LightweightSlipEstimator(wheelbase_m=self.wheelbase_m)
        self.detector = _NullDetector()
        self.last_bev_info: Optional[Dict[str, Any]] = None

        # Open-road session latch & hold state (exact CoreRacingBrain parity)
        self._open_road_latch_sec: float = 0.0
        self._open_bev_hold_sec: float = 0.0
        self._last_open_bev_steer: float = 0.0
        self._last_open_bev_vcap: float = 2.4

        # Steering filter & Smith predictor state
        self._has_prev_steer: bool = False
        self._prev_raw_steer_rad: float = 0.0
        self._prev_base_steer_rad: float = 0.0
        self._slip_delta_lpf: float = 0.0
        self._steer_deriv_lpf: float = 0.0
        self.prev_steer_rad: float = 0.0
        self.last_cmd_throttle: float = 0.0
        self._ctrl_time: float = 0.0
        self._last_step_ts: float = time.monotonic()
        self._steer_cmd_history: Deque[Tuple[float, float]] = deque(maxlen=64)

    def reset(self) -> None:
        self.safety_shield.reset()
        self.open_road_lqr.reset()
        self._obs_delay_comp.reset()
        self.slip_estimator.reset()
        self.last_bev_info = None
        self._open_road_latch_sec = 0.0
        self._open_bev_hold_sec = 0.0
        self._last_open_bev_steer = 0.0
        self._last_open_bev_vcap = 2.4
        self._has_prev_steer = False
        self._prev_raw_steer_rad = 0.0
        self._prev_base_steer_rad = 0.0
        self._slip_delta_lpf = 0.0
        self._steer_deriv_lpf = 0.0
        self.prev_steer_rad = 0.0
        self.last_cmd_throttle = 0.0
        self._ctrl_time = 0.0
        self._last_step_ts = time.monotonic()
        self._steer_cmd_history.clear()

    def close(self) -> None:
        """No-op cleanup (no background ONNX/YOLO threads exist)."""

    def _lookup_delayed_steer(self, fallback_steer: float) -> float:
        if self.control_delay_sec <= 1e-4 or not self._steer_cmd_history:
            return float(fallback_steer)
        target_t = self._ctrl_time - self.control_delay_sec
        best_steer = float(self._steer_cmd_history[0][1])
        best_err = abs(self._steer_cmd_history[0][0] - target_t)
        for ts, st in self._steer_cmd_history:
            err = abs(ts - target_t)
            if err <= best_err:
                best_err = err
                best_steer = float(st)
        return best_steer

    def _filter_and_limit_steering(
        self,
        raw_steer_rad: float,
        current_speed_mps: float,
        dt: float,
        r_min: float,
        yaw_rate_rad_s: Optional[float],
        open_road_env: bool,
    ) -> Tuple[float, float]:
        dt_safe = max(0.002, min(0.20, float(dt)))
        speed_f = max(0.0, float(current_speed_mps))
        raw_in = float(raw_steer_rad)
        if r_min > 1.0:
            small_blend = 1.0 - float(
                np.clip((abs(raw_steer_rad) - math.radians(10.0)) / math.radians(3.0), 0.0, 1.0)
            )
            speed_atten = 1.0 / (1.0 + 0.08 * max(0.0, speed_f - 2.5))
            raw_steer_rad *= (1.0 - small_blend) + small_blend * speed_atten

        if open_road_env and abs(raw_steer_rad) < math.radians(1.0):
            raw_steer_rad *= abs(raw_steer_rad) / math.radians(1.0)

        if self._has_prev_steer:
            deriv_src = raw_in if (open_road_env or self.control_delay_sec > 1e-4) else raw_steer_rad
            raw_dsteer = float(np.clip((deriv_src - self._prev_raw_steer_rad) / dt_safe, -8.0, 8.0))
            alpha_d_filt = 1.0 - math.exp(-dt_safe / 0.08)
            self._steer_deriv_lpf += alpha_d_filt * (raw_dsteer - self._steer_deriv_lpf)
            if r_min > 0.9 and (not open_road_env) and self.control_delay_sec <= 1e-4:
                raw_steer_rad += float(
                    np.clip(0.045 * self._steer_deriv_lpf, -math.radians(3.5), math.radians(3.5))
                )
        else:
            self._steer_deriv_lpf = 0.0
        self._prev_raw_steer_rad = raw_in if (open_road_env or self.control_delay_sec > 1e-4) else raw_steer_rad

        eff_max_steer = self.max_steer_rad
        if (open_road_env or self.control_delay_sec > 0.0) and speed_f > 3.2 and r_min > 1.1:
            phys_max = math.atan2(11.5 * self.wheelbase_m, speed_f * speed_f)
            eff_max_steer = min(self.max_steer_rad, max(math.radians(8.0), phys_max))
            raw_steer_rad = float(np.clip(raw_steer_rad, -eff_max_steer, eff_max_steer))

        tau_steer = 0.030 if r_min < 0.95 else 0.065
        if r_min < 0.65:
            slew_mult = 2.30
        elif r_min < 0.90:
            slew_mult = 1.50
        else:
            slew_mult = 1.0
        max_delta = self.max_steer_rate_rad_s * slew_mult * dt_safe

        if not self._has_prev_steer:
            ema_cold = 0.80 if r_min < 0.95 else 0.75
            base_steer = float(
                np.clip(
                    ema_cold * raw_steer_rad + (1.0 - ema_cold) * self._prev_base_steer_rad,
                    -eff_max_steer,
                    eff_max_steer,
                )
            )
        else:
            alpha_dt = 1.0 - math.exp(-dt_safe / tau_steer)
            base_steer = alpha_dt * raw_steer_rad + (1.0 - alpha_dt) * self._prev_base_steer_rad
            delta_b = base_steer - self._prev_base_steer_rad
            if abs(delta_b) > max_delta:
                base_steer = self._prev_base_steer_rad + math.copysign(max_delta, delta_b)
            base_steer = float(np.clip(base_steer, -eff_max_steer, eff_max_steer))
        self._prev_base_steer_rad = base_steer

        self._ctrl_time += dt_safe
        delayed_steer = self._lookup_delayed_steer(base_steer)
        target_slip_delta = 0.0
        if yaw_rate_rad_s is not None and math.isfinite(float(yaw_rate_rad_s)):
            yaw_meas = float(yaw_rate_rad_s)
            if speed_f > 1.5:
                comp_steer = self.slip_estimator.slip_compensated_steer(
                    delayed_steer,
                    speed_f,
                    yaw_meas,
                    max_steer_rad=self.max_steer_rad,
                    dt=dt_safe,
                )
                target_slip_delta = comp_steer - delayed_steer
            if speed_f > 1.2 and (open_road_env or self.control_delay_sec > 0.0):
                r_expected = speed_f * math.tan(delayed_steer) / self.wheelbase_m
                yaw_err = float(np.clip(yaw_meas - r_expected, -2.5, 2.5))
                yaw_damp = float(np.clip(-0.085 * yaw_err, -math.radians(6.0), math.radians(6.0)))
                target_slip_delta += yaw_damp

        if not self._has_prev_steer:
            self._slip_delta_lpf = target_slip_delta
            steer_rad = float(np.clip(base_steer + self._slip_delta_lpf, -eff_max_steer, eff_max_steer))
        else:
            alpha_slip = 1.0 - math.exp(-dt_safe / 0.045)
            self._slip_delta_lpf += alpha_slip * (target_slip_delta - self._slip_delta_lpf)
            steer_rad = base_steer + self._slip_delta_lpf
            delta_s = steer_rad - self.prev_steer_rad
            if abs(delta_s) > max_delta:
                steer_rad = self.prev_steer_rad + math.copysign(max_delta, delta_s)
            steer_rad = float(np.clip(steer_rad, -eff_max_steer, eff_max_steer))

        self.prev_steer_rad = steer_rad
        self.safety_shield.prev_steer_rad = steer_rad
        self._has_prev_steer = True
        self._steer_cmd_history.append((self._ctrl_time, steer_rad))
        steer_norm = float(np.clip(steer_rad / max(0.05, self.max_steer_rad), -1.0, 1.0))
        return steer_rad, steer_norm

    def compute_lidar_camera_control(
        self,
        ranges: np.ndarray,
        angle_min: float,
        angle_max: float,
        current_speed_mps: float,
        camera_frame_bgr: Optional[np.ndarray] = None,
        dt: Optional[float] = None,
        yaw_rate_rad_s: Optional[float] = None,
        **_unused: Any,
    ) -> ControlOutput:
        """Compute blind open-track steering/speed from camera BEV + 2D LiDAR + IMU yaw."""
        wall_now = time.monotonic()
        if dt is None:
            dt_safe = max(0.005, min(0.15, wall_now - self._last_step_ts))
        else:
            dt_safe = max(0.002, min(0.20, float(dt)))
        self._last_step_ts = wall_now

        self.safety_shield._clock += dt_safe
        prep = self.safety_shield.preprocess_scan(ranges, angle_min, angle_max)
        if prep is None:
            return ControlOutput(
                steering_rad=0.0,
                steering_norm=0.0,
                target_speed_mps=0.0,
                throttle_norm=0.0,
                brake_norm=0.5,
                ttc_sec=0.0,
                min_front_dist_m=0.0,
                emergency_brake=True,
                in_recovery=False,
                status_text="OPEN-TRACK INVALID SCAN",
            )
        proc_ranges, angles, angle_inc = prep

        # Sync recovery FSM throttle history
        self.safety_shield.last_cmd_throttle = self.last_cmd_throttle
        rec = self.safety_shield.step_recovery_fsm(dt_safe, proc_ranges, angles, current_speed_mps)
        if rec is not None:
            self.last_cmd_throttle = rec.throttle_norm
            return rec

        # Front LiDAR FOV + read-only disparity extender + FTG gap steering
        fov_limit = math.radians(78.0)
        fov_idx = np.where((angles >= -fov_limit) & (angles <= fov_limit))[0]
        fov_ranges = proc_ranges[fov_idx].copy()
        fov_angles = angles[fov_idx]
        raw_fov = fov_ranges.copy()

        base_hw = 0.5 * self.car_width_m + self.safety_margin_m
        eff_hw = min(
            0.38,
            max(base_hw, min(0.34, base_hw + 0.06 + 0.012 * max(0.0, float(current_speed_mps)))),
        )
        self.safety_shield.apply_disparity_extender(
            raw_fov, fov_ranges, angle_inc, eff_hw, self.disparity_thresh_m
        )

        min_idx = int(np.argmin(raw_fov))
        r_min = max(0.12, float(raw_fov[min_idx]))
        masked = fov_ranges.copy()
        if r_min < 0.90:
            b_scale = float(np.clip((0.90 - r_min) / 0.25, 0.0, 1.0))
            eff_bw = 0.21 * b_scale
            if eff_bw >= 0.02:
                b_ang = math.asin(min(0.90, eff_bw / r_min))
                b_rays = max(1, int(math.ceil(b_ang / max(1e-4, angle_inc))))
                masked[max(0, min_idx - b_rays) : min(len(masked), min_idx + b_rays + 1)] = 0.0

        corridor = self.safety_shield.estimate_corridor_clearance(proc_ranges, angles)
        d_left = corridor["d_left"]
        d_right = corridor["d_right"]
        raw_steer_rad, passable_width_m, is_blockade = self.safety_shield.select_gap_steering(
            fov_angles=fov_angles,
            fov_ranges=fov_ranges,
            masked_ranges=masked,
            fov_limit=fov_limit,
            r_min=r_min,
            min_idx=min_idx,
            d_front_center=corridor["d_front_center"],
            d_left=d_left,
            d_right=d_right,
            corridor_bias=corridor["corridor_bias"],
            d_flank=corridor["d_flank"],
        )

        # BEV white-line extraction
        has_cam = camera_frame_bgr is not None and camera_frame_bgr.size > 0
        bev_res: Optional[Dict[str, Any]] = None
        if has_cam and camera_frame_bgr is not None:
            bev_res = self.bev_tracker.process_frame(camera_frame_bgr, max_steer_rad=self.max_steer_rad)
        self.last_bev_info = bev_res

        # Exact CoreRacingBrain open-road session latch & 4S-DARE-LQR arbitration
        open_road_env_instant = has_cam and (d_left > 1.75) and (d_right > 1.75) and (r_min > 1.05)
        if open_road_env_instant:
            self._open_road_latch_sec = 4.0
        else:
            self._open_road_latch_sec = max(0.0, self._open_road_latch_sec - dt_safe)
        in_open_road_session = open_road_env_instant or (self._open_road_latch_sec > 0.0 and has_cam)
        open_road_env = open_road_env_instant or (in_open_road_session and r_min > 1.05)

        if open_road_env or self.control_delay_sec > 1e-4:
            yr_obs = (
                float(yaw_rate_rad_s)
                if (yaw_rate_rad_s is not None and math.isfinite(float(yaw_rate_rad_s)))
                else (float(current_speed_mps) * math.tan(self.prev_steer_rad) / self.wheelbase_m)
            )
            self._obs_delay_comp.record(self._ctrl_time, float(current_speed_mps), yr_obs)

        open_road_steer_override: Optional[float] = None
        open_road_v_cap: Optional[float] = None
        open_road_status: Optional[str] = None
        if open_road_env:
            if bev_res is not None and bev_res.get("valid"):
                lat_err_in = float(bev_res.get("lat_err_m", 0.0))
                hdg_err_in = float(bev_res.get("heading_err_rad", 0.0))
                curv_in = float(bev_res.get("curvature_1pm", 0.0))
                if self.control_delay_sec > 1e-4:
                    obs_lag = 0.5 * self.control_delay_sec
                    lat_err_in, hdg_err_in = self._obs_delay_comp.compensate_lane_error(
                        lat_err_m=lat_err_in,
                        heading_err_rad=hdg_err_in,
                        curvature_1pm=curv_in,
                        t_obs=self._ctrl_time - obs_lag,
                        t_now=self._ctrl_time,
                    )
                lqr_out = self.open_road_lqr.compute(
                    lat_err_m=lat_err_in,
                    heading_err_rad=hdg_err_in,
                    curvature_1pm=curv_in,
                    speed_mps=float(current_speed_mps),
                    dt=dt_safe,
                    yaw_rate_rad_s=yaw_rate_rad_s,
                    max_steer_rad=self.max_steer_rad,
                    single_line_mode=(bev_res.get("mode") != "BOTH_LINES"),
                    far_heading_err_rad=float(bev_res.get("far_heading_err_rad", 0.0)),
                )
                open_road_steer_override = float(lqr_out["steer_rad"])
                open_road_v_cap = float(lqr_out["v_cap_mps"])
                self._last_open_bev_steer = open_road_steer_override
                self._last_open_bev_vcap = open_road_v_cap
                self._open_bev_hold_sec = 0.75
                open_road_status = f"4S-DARE-LQR ({bev_res.get('mode')})"
            elif self._open_bev_hold_sec > 0.0:
                self._open_bev_hold_sec = max(0.0, self._open_bev_hold_sec - dt_safe)
                open_road_steer_override = 0.94 * self._last_open_bev_steer
                open_road_v_cap = 1.65
                open_road_status = "4S-DARE-LQR (HOLD)"
            else:
                open_road_v_cap = 1.65
                open_road_status = "OPEN-ROAD SAFE (NO_LINE)"
        if in_open_road_session and open_road_v_cap is None:
            open_road_v_cap = 2.0
            open_road_status = "OPEN-ROAD OBSTACLE CAP (FTG)"

        # Blend BEV / 4S-DARE-LQR steering with FTG
        if open_road_env and open_road_steer_override is not None:
            open_clr = float(np.clip((r_min - 1.05) / 0.55, 0.35, 1.0))
            bev_w = 0.94 * open_clr
            raw_steer_rad = bev_w * float(open_road_steer_override) + (1.0 - bev_w) * raw_steer_rad
        elif open_road_env and bev_res is not None and bev_res.get("valid"):
            open_clr = float(np.clip((r_min - 1.05) / 0.55, 0.25, 1.0))
            base_w = 0.88 if bev_res.get("mode") == "BOTH_LINES" else 0.78
            bev_w = base_w * open_clr
            raw_steer_rad = bev_w * float(bev_res["steer_rad"]) + (1.0 - bev_w) * raw_steer_rad
        elif (
            bev_res is not None
            and bev_res.get("mode") == "BOTH_LINES"
            and r_min > 2.0
            and corridor["d_front_center"] > 2.6
            and bev_res.get("valid")
        ):
            clr_factor = min(
                float(np.clip((r_min - 2.0) / 0.6, 0.0, 1.0)),
                float(np.clip((corridor["d_front_center"] - 2.6) / 0.8, 0.0, 1.0)),
            )
            bev_w = 0.18 * clr_factor
            raw_steer_rad = bev_w * float(bev_res["steer_rad"]) + (1.0 - bev_w) * raw_steer_rad

        steer_rad, steer_norm = self._filter_and_limit_steering(
            raw_steer_rad=raw_steer_rad,
            current_speed_mps=current_speed_mps,
            dt=dt_safe,
            r_min=r_min,
            yaw_rate_rad_s=yaw_rate_rad_s,
            open_road_env=open_road_env,
        )

        d_corridor, d_min_corridor, d_curve_open = self.safety_shield.estimate_curved_corridor_clearance(
            proc_ranges=proc_ranges,
            angles=angles,
            steer_rad=steer_rad,
            r_min=r_min,
        )
        ttc_sec, is_emergency = self.safety_shield.compute_ttc_and_brake(
            d_min_corridor=d_min_corridor,
            current_speed_mps=current_speed_mps,
            passable_width_m=passable_width_m,
            dt=dt_safe,
        )
        if is_emergency:
            self.last_cmd_throttle = -1.0
            return ControlOutput(
                steering_rad=round(steer_rad, 4),
                steering_norm=round(steer_norm, 4),
                target_speed_mps=0.0,
                throttle_norm=-1.0,
                brake_norm=1.0,
                ttc_sec=round(ttc_sec, 2),
                min_front_dist_m=round(d_min_corridor, 2),
                emergency_brake=True,
                in_recovery=False,
                status_text=f"TTC ACIL FREN ({ttc_sec:.2f}s < {self.ttc_brake_sec:.2f}s, KORIDOR {d_min_corridor:.2f}m)",
            )

        v_target, throttle_norm, brake_norm = self.safety_shield.compute_safe_speed(
            steer_rad=steer_rad,
            current_speed_mps=current_speed_mps,
            d_corridor=d_corridor,
            d_curve_open=d_curve_open,
            d_flank=corridor["d_flank"],
            d_front_q=corridor["d_front_q"],
            corridor_width_m=corridor["corridor_width_m"],
            r_min=r_min,
            passable_width_m=passable_width_m,
            is_blockade=is_blockade,
            dt=dt_safe,
            mu_override=self.tire_grip_mu,
        )
        # Keep throttle scale consistent with CoreRacingBrain open-track profile
        if brake_norm <= 0.0:
            throttle_norm = min(throttle_norm, self.throttle_max)

        status_msg = f"OPEN-TRACK FTG (GAP={passable_width_m:.2f}m)"
        if open_road_v_cap is not None:
            v_bev_cap = open_road_v_cap
            if v_target > v_bev_cap:
                v_target = v_bev_cap
                if current_speed_mps > v_bev_cap + 0.15:
                    throttle_norm = 0.0
                    brake_norm = min(0.80, max(0.18, 0.55 * (current_speed_mps - v_bev_cap)))
                elif current_speed_mps > v_bev_cap:
                    throttle_norm = 0.0
                    brake_norm = 0.0
                else:
                    throttle_norm = min(
                        throttle_norm,
                        max(0.12, (v_bev_cap / max(1.0, self.v_max_mps)) * self.throttle_max),
                    )
            if open_road_status:
                status_msg = open_road_status

        self.last_cmd_throttle = throttle_norm
        return ControlOutput(
            steering_rad=round(steer_rad, 4),
            steering_norm=round(steer_norm, 4),
            target_speed_mps=round(v_target, 3),
            throttle_norm=round(throttle_norm, 4),
            brake_norm=round(brake_norm, 4),
            ttc_sec=round(min(99.9, ttc_sec), 2),
            min_front_dist_m=round(d_min_corridor, 2),
            emergency_brake=False,
            in_recovery=False,
            status_text=status_msg,
        )
