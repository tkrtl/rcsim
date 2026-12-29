"""
Isolated F1TENTH / RoboRacer Autonomous Racing Brain.

Zero city-traffic bloat: NO ``cv2``, NO ``onnxruntime``, NO 14-class YOLO11,
NO 10-class traffic-sign classifier, NO OpenCV BEV lane tracker, NO 4S-DARE-LQR,
NO CityRoadGraph.

Integrates:
- Runtime ``VehicleParams`` loaded from ``arenas/f1tenth/vehicle_params.yaml``
- Centralized 6-state ``SixStateVehicleEKF`` with live ``MultiSensorFaultDetector``
  and midpoint-referenced SE(2) LiDAR scan deskewing
- Pure-NumPy ``LidarSafetyShield`` (FTG + Disparity Extender + Curved-Corridor TTC)
- ``OnlineFrictionEstimator`` (live tire grip ``mu_hat``)
- Optional ``F1TenthVisionRivalSlot`` (defaults to ``NullVisionRivalSlot``)
- Lap-1 ``EXPLORATION`` -> Lap-2 ``RACING`` auto-transition (MPCC / MAP / LQR + Frenet)
"""

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from arenas.f1tenth.vision_slot import F1TenthVisionRivalSlot, NullVisionRivalSlot
from control_modules.adaptive_friction import OnlineFrictionEstimator
from control_modules.cbf_safety_filter import CBFSafetyFilter
from control_modules.frenet_overtake import FrenetOvertakePlanner
from control_modules.frenet_rival_predictor import FrenetRivalPredictor
from control_modules.lqr_mpc import RacelineLQRController
from control_modules.map_controller import DynamicTireLookupTable, MAPController
from control_modules.mpcc_controller import RacelineMPCCController
from control_modules.sqp_mpcc_controller import SQPMPCCController
from core.cpp_bridge import (
    CppCBFSafetyFilter,
    CppDynamicSQPMPCC,
    CppLidarSafetyShield,
    CppSixStateEKF,
    is_cpp_core_available,
)
from core.safety_shield import LidarSafetyShield
from core.state_estimator import SixStateVehicleEKF
from core.types import ControlOutput
from core.vehicle_params import VehicleParams


class F1TenthBrain:
    """Lean, isolated autonomous brain built exclusively for F1TENTH racing."""

    def __init__(
        self,
        params: Optional[VehicleParams] = None,
        params_path: Optional[str] = None,
        v_max_mps: Optional[float] = None,
        max_steer_rad: Optional[float] = None,
        max_lidar_range_m: float = 15.0,
        wheelbase_m: Optional[float] = None,
        cfg: Optional[Dict[str, Any]] = None,
        vision_slot: Optional[F1TenthVisionRivalSlot] = None,
        async_inference: bool = False,  # accepted for API drop-in compatibility
        use_cpp: Any = "auto",
        use_cbf: bool = True,
    ) -> None:
        del async_inference
        overrides: Dict[str, Any] = {}
        if wheelbase_m is not None:
            overrides["wheelbase_m"] = float(wheelbase_m)
        if max_steer_rad is not None:
            overrides["max_steer_rad"] = abs(float(max_steer_rad))

        ctrl_cfg = (cfg.get("control", {}) or {}) if isinstance(cfg, dict) else {}
        veh_cfg = (cfg.get("vehicle", {}) or {}) if isinstance(cfg, dict) else {}
        real_cfg = (cfg.get("realism", {}) or {}) if isinstance(cfg, dict) else {}

        self.params: VehicleParams = (
            params
            if params is not None
            else VehicleParams.from_yaml(path=params_path, overrides=overrides)
        )
        self.wheelbase_m = float(self.params.wheelbase_m)
        self.max_steer_rad = abs(float(self.params.max_steer_rad))
        self.v_max_mps = float(self.params.v_max_mps)
        reactive_v_max = float(self.params.v_max_mps if v_max_mps is None else v_max_mps)
        self.max_lidar_range_m = float(max_lidar_range_m)

        self.cpp_backend_active: bool = (use_cpp is True) or (
            use_cpp == "auto" and is_cpp_core_available()
        )
        self.use_cbf: bool = bool(use_cbf)
        self.ekf: Any = CppSixStateEKF(self.params) if self.cpp_backend_active else SixStateVehicleEKF(self.params)
        shield_kw = {
            "params": self.params,
            "v_min_mps": float(ctrl_cfg.get("v_min_mps", 1.2)),
            "v_max_mps": reactive_v_max,
            "max_steer_rad": self.max_steer_rad,
            "max_lidar_range_m": self.max_lidar_range_m,
            "safety_margin_m": float(ctrl_cfg.get("safety_margin_m", 0.08)),
            "disparity_thresh_m": float(ctrl_cfg.get("disparity_thresh_m", 0.30)),
            "ttc_brake_sec": float(ctrl_cfg.get("ttc_brake_sec", 0.28)),
            "k_steer": float(ctrl_cfg.get("k_steer", 2.4)),
            "d_lookahead_m": float(ctrl_cfg.get("lookahead_m", 4.5)),
            "car_width_m": float(veh_cfg["width_m"]) if "width_m" in veh_cfg else None,
            "car_length_m": float(veh_cfg["length_m"]) if "length_m" in veh_cfg else None,
            "tire_grip_mu": float(real_cfg["tire_grip_mu"]) if "tire_grip_mu" in real_cfg else None,
        }
        self.safety_shield = LidarSafetyShield(**shield_kw)
        self.cpp_shield: Optional[CppLidarSafetyShield] = (
            CppLidarSafetyShield(**shield_kw) if self.cpp_backend_active else None
        )
        cbf_kw = {
            "wheelbase_m": self.wheelbase_m,
            "car_width_m": self.params.car_width_m,
            "car_length_m": self.params.car_length_m,
            "safety_margin_m": float(ctrl_cfg.get("safety_margin_m", 0.08)),
            "a_max": self.params.a_max_mps2,
            "a_brake": self.params.a_brake_mps2,
        }
        self.cbf_filter: Any = CppCBFSafetyFilter(**cbf_kw) if self.cpp_backend_active else CBFSafetyFilter(**cbf_kw)
        self.rival_predictor = FrenetRivalPredictor(mu_rival=0.92 * self.params.mu_nom, gravity=self.params.gravity)
        self.friction_est = OnlineFrictionEstimator(
            mu_nom=self.params.mu_nom,
            C_Sf=self.params.C_Sf,
            C_Sr=self.params.C_Sr,
            lf=self.params.lf_m,
            lr=self.params.lr_m,
            m=self.params.mass_kg,
            gravity=self.params.gravity,
        )
        self.vision_slot: F1TenthVisionRivalSlot = vision_slot if vision_slot is not None else NullVisionRivalSlot()

        # Lap-1 EXPLORATION -> Lap-2 RACING state
        self.race_phase: str = "EXPLORATION"
        self.active_controller_name: str = "ftg"
        self.raceline: Optional[np.ndarray] = None
        self.speeds: Optional[np.ndarray] = None
        self.half_width_m: float = 1.15
        self.left_half_widths: Optional[np.ndarray] = None
        self.right_half_widths: Optional[np.ndarray] = None
        self.mpcc_ctrl: Optional[RacelineMPCCController] = None
        self.sqp_mpcc_ctrl: Optional[SQPMPCCController] = None
        self.sqp_mpcc_cpp_ctrl: Optional[CppDynamicSQPMPCC] = None
        self.map_ctrl: Optional[MAPController] = None
        self.lqr_ctrl: Optional[RacelineLQRController] = None
        self.frenet_planner: Optional[FrenetOvertakePlanner] = None
        self._last_steer_rad: float = 0.0
        self._last_speed_mps: float = 0.0
        self._clock: float = 0.0
        self.last_solve_us: float = 0.0
        self.last_cbf_intervened: bool = False
        self.last_mu_hat: float = float(self.params.mu_nom)

    def reset(self, x: float = 0.0, y: float = 0.0, psi: float = 0.0) -> None:
        self.ekf.reset(x=x, y=y, psi=psi)
        self.safety_shield.reset()
        if self.cpp_shield is not None:
            self.cpp_shield.reset()
        self.friction_est.reset()
        self.rival_predictor.reset()
        self.race_phase = "EXPLORATION"
        self.active_controller_name = "ftg"
        self._last_steer_rad = 0.0
        self._last_speed_mps = 0.0
        self._clock = 0.0
        self.last_solve_us = 0.0
        self.last_cbf_intervened = False
        self.last_mu_hat = float(self.params.mu_nom)
        if self.mpcc_ctrl is not None:
            self.mpcc_ctrl.reset()
        if self.sqp_mpcc_ctrl is not None:
            self.sqp_mpcc_ctrl.reset()
        if self.sqp_mpcc_cpp_ctrl is not None:
            self.sqp_mpcc_cpp_ctrl.reset()
        if self.map_ctrl is not None:
            self.map_ctrl.reset()
        if self.lqr_ctrl is not None:
            self.lqr_ctrl.reset()

    def close(self) -> None:
        """No-op cleanup (no background YOLO threads or GPU sessions exist)."""

    def activate_raceline(
        self,
        raceline: np.ndarray,
        speeds: np.ndarray,
        controller: str = "mpcc",
        half_width_m: float = 1.15,
        left_half_widths: Optional[np.ndarray] = None,
        right_half_widths: Optional[np.ndarray] = None,
        ctrl_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Transition from Lap-1 EXPLORATION to Lap-2 RACING with the chosen controller."""
        pts = np.asarray(raceline, dtype=np.float64)
        spds = np.asarray(speeds, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 4 or pts.shape[1] < 2:
            raise ValueError(f"Expected raceline shape (N>=4, 2), got {pts.shape}")
        if spds.shape[0] != pts.shape[0]:
            raise ValueError(f"Speed profile length {spds.shape[0]} != raceline length {pts.shape[0]}")

        self.raceline = pts[:, :2].copy()
        self.speeds = spds.copy()
        self.half_width_m = float(half_width_m)
        self.left_half_widths = np.asarray(left_half_widths, dtype=np.float64) if left_half_widths is not None else None
        self.right_half_widths = np.asarray(right_half_widths, dtype=np.float64) if right_half_widths is not None else None

        kw = dict(ctrl_kwargs or {})
        mode = str(controller).strip().lower()
        self.mpcc_ctrl = None
        self.sqp_mpcc_ctrl = None
        self.sqp_mpcc_cpp_ctrl = None
        self.map_ctrl = None
        self.lqr_ctrl = None

        if mode == "sqp_mpcc_cpp":
            self.sqp_mpcc_cpp_ctrl = CppDynamicSQPMPCC(params=self.params, **kw)
        elif mode == "sqp_mpcc":
            base_kw = {
                "lf": self.params.lf_m,
                "lr": self.params.lr_m,
                "mass": self.params.mass_kg,
                "Iz": self.params.Iz_kgm2,
                "C_Sf": self.params.C_Sf,
                "C_Sr": self.params.C_Sr,
                "pacejka_c": self.params.pacejka_c,
                "mu_nom": self.params.mu_nom,
                "sv_max": self.params.max_steer_rate_rad_s,
                "a_max": self.params.a_max_mps2,
                "a_brake": self.params.a_brake_mps2,
                "gravity": self.params.gravity,
                "tire_model": self.params.tire_model,
            }
            base_kw.update(kw)
            if "margin_m" in base_kw:
                margin_val = base_kw.pop("margin_m")
                base_kw.setdefault("car_margin_m", margin_val)
            self.sqp_mpcc_ctrl = SQPMPCCController(**base_kw)
        elif mode == "mpcc":
            base_kw = self.params.to_mpcc_kwargs()
            base_kw.update(kw)
            self.mpcc_ctrl = RacelineMPCCController(**base_kw)
        elif mode == "map":
            tire_lut = DynamicTireLookupTable(
                mu=self.params.mu_nom,
                C_Sf=self.params.C_Sf,
                C_Sr=self.params.C_Sr,
                lf=self.params.lf_m,
                lr=self.params.lr_m,
                m=self.params.mass_kg,
                I=self.params.Iz_kgm2,
                g=self.params.gravity,
                s_max=self.max_steer_rad,
                pacejka_c=self.params.pacejka_c,
                tire_model=self.params.tire_model,
            )
            self.map_ctrl = MAPController(tire_lut=tire_lut, **kw)
        elif mode == "lqr":
            self.lqr_ctrl = RacelineLQRController(**kw)
        else:
            raise ValueError(f"Unsupported F1TENTH raceline controller: {controller!r}")

        self.frenet_planner = FrenetOvertakePlanner()
        self.active_controller_name = mode
        self.race_phase = "RACING"

    def _step_ekf_and_deskew(
        self,
        ranges: np.ndarray,
        angle_min: float,
        angle_max: float,
        current_speed_mps: float,
        dt: float,
        yaw_rate_rad_s: Optional[float] = None,
        odom_pose: Optional[Tuple[float, float, float]] = None,
        speed_measurements: Optional[Dict[str, float]] = None,
        yaw_rate_measurements: Optional[Dict[str, float]] = None,
        scan_duration_sec: Optional[float] = None,
        applied_steer_rad: Optional[float] = None,
    ) -> Tuple[np.ndarray, float, float]:
        dt_safe = max(0.002, min(0.20, float(dt)))
        accel_est = (float(current_speed_mps) - self._last_speed_mps) / dt_safe
        accel_est = float(np.clip(accel_est, -self.params.a_brake_mps2, self.params.a_max_mps2))
        self._last_speed_mps = float(current_speed_mps)
        steer_for_ekf = float(self._last_steer_rad if applied_steer_rad is None else applied_steer_rad)

        self.ekf.predict(dt_safe, steer_for_ekf, accel_mps2=accel_est)

        spd_meas = speed_measurements if speed_measurements is not None else {"wheel_odom": float(current_speed_mps)}
        yr_meas: Optional[Dict[str, float]] = yaw_rate_measurements
        if yr_meas is None and yaw_rate_rad_s is not None and math.isfinite(float(yaw_rate_rad_s)):
            yr_meas = {"imu_gyro": float(yaw_rate_rad_s)}

        self.ekf.update_sensors(
            speed_measurements=spd_meas,
            yaw_rate_measurements=yr_meas,
            steer_rad=steer_for_ekf,
            pose_meas=odom_pose,
        )

        dur = float(self.params.scan_duration_sec if scan_duration_sec is None else scan_duration_sec)
        if dur > 1e-6 and len(ranges) >= 2:
            angles = np.linspace(float(angle_min), float(angle_max), len(ranges), dtype=np.float32)
            deskewed_r, _deskewed_a = self.ekf.deskew_scan(ranges, angles, scan_duration_sec=dur)
            return deskewed_r, float(angle_min), float(angle_max)
        return ranges, float(angle_min), float(angle_max)

    def _collect_rivals_xy(
        self,
        opponent_rel_xy: Optional[Tuple[float, float]] = None,
        opponents_rel_xy: Optional[Sequence[Tuple[float, float]]] = None,
        frame_bgr: Optional[Any] = None,
    ) -> List[Tuple[float, float]]:
        rivals: List[Tuple[float, float]] = []
        if opponent_rel_xy is not None:
            rivals.append((float(opponent_rel_xy[0]), float(opponent_rel_xy[1])))
        if opponents_rel_xy:
            for ox, oy in opponents_rel_xy:
                rivals.append((float(ox), float(oy)))
        if frame_bgr is not None:
            for obs in self.vision_slot.detect_rivals(frame_bgr, timestamp_sec=self._clock):
                rivals.append((float(obs.x_rel_m), float(obs.y_rel_m)))
        return rivals

    def compute_reactive_control(
        self,
        ranges: np.ndarray,
        angle_min: float,
        angle_max: float,
        current_speed_mps: float,
        dt: float = 0.02,
        yaw_rate_rad_s: Optional[float] = None,
        opponent_rel_xy: Optional[Tuple[float, float]] = None,
        opponents_rel_xy: Optional[Sequence[Tuple[float, float]]] = None,
        odom_pose: Optional[Tuple[float, float, float]] = None,
        speed_measurements: Optional[Dict[str, float]] = None,
        yaw_rate_measurements: Optional[Dict[str, float]] = None,
        scan_duration_sec: Optional[float] = None,
        camera_frame_bgr: Optional[Any] = None,
        applied_steer_rad: Optional[float] = None,
    ) -> ControlOutput:
        """Pure-LiDAR reactive FTG + EKF + TTC safety control."""
        dt_safe = max(0.002, min(0.20, float(dt)))
        self._clock += dt_safe
        scan_r, a_min, a_max = self._step_ekf_and_deskew(
            ranges=ranges,
            angle_min=angle_min,
            angle_max=angle_max,
            current_speed_mps=current_speed_mps,
            dt=dt_safe,
            yaw_rate_rad_s=yaw_rate_rad_s,
            odom_pose=odom_pose,
            speed_measurements=speed_measurements,
            yaw_rate_measurements=yaw_rate_measurements,
            scan_duration_sec=scan_duration_sec,
            applied_steer_rad=applied_steer_rad,
        )
        rivals = self._collect_rivals_xy(opponent_rel_xy, opponents_rel_xy, frame_bgr=camera_frame_bgr)
        mu_hat = float(self.friction_est.mu_hat)
        self.ekf.set_mu_est(mu_hat)
        active_shield: Any = self.cpp_shield if self.cpp_shield is not None else self.safety_shield
        t0 = time.perf_counter()
        out = active_shield.compute_reactive_control(
            ranges=scan_r,
            angle_min=a_min,
            angle_max=a_max,
            current_speed_mps=current_speed_mps,
            dt=dt_safe,
            rivals_rel_xy=rivals if rivals else None,
            mu_override=mu_hat,
        )
        self.last_solve_us = (time.perf_counter() - t0) * 1e6
        self.last_cbf_intervened = False
        self.last_mu_hat = mu_hat
        self._last_steer_rad = float(out.steering_rad)
        return out

    def compute_lidar_camera_control(
        self,
        ranges: np.ndarray,
        angle_min: float,
        angle_max: float,
        current_speed_mps: float,
        camera_frame_bgr: Optional[Any] = None,
        dt: float = 0.02,
        opponent_rel_xy: Optional[Tuple[float, float]] = None,
        opponents_rel_xy: Optional[Sequence[Tuple[float, float]]] = None,
        yaw_rate_rad_s: Optional[float] = None,
        odom_pose: Optional[Tuple[float, float, float]] = None,
        applied_steer_rad: Optional[float] = None,
        **_ignored: Any,
    ) -> ControlOutput:
        """Drop-in alias matching ``f1tenth_gym_runner`` call convention."""
        return self.compute_reactive_control(
            ranges=ranges,
            angle_min=angle_min,
            angle_max=angle_max,
            current_speed_mps=current_speed_mps,
            dt=dt,
            yaw_rate_rad_s=yaw_rate_rad_s,
            opponent_rel_xy=opponent_rel_xy,
            opponents_rel_xy=opponents_rel_xy,
            odom_pose=odom_pose,
            camera_frame_bgr=camera_frame_bgr,
            applied_steer_rad=applied_steer_rad,
        )

    def step_autonomous_race(
        self,
        ranges: np.ndarray,
        angle_min: float,
        angle_max: float,
        current_speed_mps: float,
        pose_xytheta: Tuple[float, float, float],
        dt: float = 0.01,
        yaw_rate_rad_s: Optional[float] = None,
        rivals_rel_state: Optional[Sequence[Tuple[float, float, float, float]]] = None,
        mu_est: Optional[float] = None,
        scan_duration_sec: float = 0.0,
    ) -> ControlOutput:
        """Unified Lap-1 EXPLORATION / Lap-2 RACING step guarded by TTC safety shield."""
        dt_safe = max(0.002, min(0.20, float(dt)))
        self._clock += dt_safe
        scan_r, a_min, a_max = self._step_ekf_and_deskew(
            ranges=ranges,
            angle_min=angle_min,
            angle_max=angle_max,
            current_speed_mps=current_speed_mps,
            dt=dt_safe,
            yaw_rate_rad_s=yaw_rate_rad_s,
            odom_pose=pose_xytheta,
            scan_duration_sec=scan_duration_sec,
        )

        if self.race_phase != "RACING" or self.raceline is None or self.speeds is None:
            rivals_xy = [(float(r[0]), float(r[1])) for r in (rivals_rel_state or ())]
            out = self.safety_shield.compute_reactive_control(
                ranges=scan_r,
                angle_min=a_min,
                angle_max=a_max,
                current_speed_mps=current_speed_mps,
                dt=dt_safe,
                rivals_rel_xy=rivals_xy if rivals_xy else None,
            )
            self._last_steer_rad = float(out.steering_rad)
            return out

        px, py, pth = float(pose_xytheta[0]), float(pose_xytheta[1]), float(pose_xytheta[2])
        mu_eff = float(self.friction_est.mu_hat if mu_est is None else mu_est)
        self.ekf.set_mu_est(mu_eff)
        rivals_adj = (
            self.rival_predictor.predict_ego_relative(rivals_rel_state, float(current_speed_mps), half_width_m=self.half_width_m)
            if rivals_rel_state
            else None
        )
        if self.sqp_mpcc_cpp_ctrl is not None:
            ekf_st = self.ekf.state()
            t0 = time.perf_counter()
            steer_cmd, speed_cmd, _dbg = self.sqp_mpcc_cpp_ctrl.compute_control(
                pose_x=px,
                pose_y=py,
                pose_theta=pth,
                speed_mps=float(current_speed_mps),
                raceline=self.raceline,
                speeds=self.speeds,
                wheelbase=self.wheelbase_m,
                s_min=-self.max_steer_rad,
                s_max=self.max_steer_rad,
                dt=dt_safe,
                yaw_rate_rad_s=yaw_rate_rad_s,
                mu_est=mu_eff,
                half_width_m=self.half_width_m,
                rivals=rivals_adj,
                left_half_widths=self.left_half_widths,
                right_half_widths=self.right_half_widths,
                vy_mps=ekf_st.vy,
                last_steer_rad=self._last_steer_rad,
            )
            self.last_solve_us = float(_dbg.get("solve_us", (time.perf_counter() - t0) * 1e6))
            label = "F1TENTH C++17 SQP-MPCC"
        elif self.sqp_mpcc_ctrl is not None:
            hw_arr = None
            if self.left_half_widths is not None and self.right_half_widths is not None:
                hw_arr = np.minimum(self.left_half_widths, self.right_half_widths)
            t0 = time.perf_counter()
            steer_cmd, speed_cmd, _dbg = self.sqp_mpcc_ctrl.compute_control(
                pose_x=px,
                pose_y=py,
                pose_theta=pth,
                speed_mps=float(current_speed_mps),
                raceline=self.raceline,
                speeds=self.speeds,
                wheelbase=self.wheelbase_m,
                s_min=-self.max_steer_rad,
                s_max=self.max_steer_rad,
                dt=dt_safe,
                yaw_rate_rad_s=yaw_rate_rad_s,
                mu_est=mu_eff,
                half_width_m=self.half_width_m,
                rivals=list(rivals_rel_state) if rivals_rel_state else None,
                half_widths=hw_arr,
            )
            self.last_solve_us = (time.perf_counter() - t0) * 1e6
            label = "F1TENTH SQP-MPCC"
        elif self.mpcc_ctrl is not None:
            hw_arr = None
            if self.left_half_widths is not None and self.right_half_widths is not None:
                hw_arr = np.minimum(self.left_half_widths, self.right_half_widths)
            steer_cmd, speed_cmd, _dbg = self.mpcc_ctrl.compute_control(
                pose_x=px,
                pose_y=py,
                pose_theta=pth,
                speed_mps=float(current_speed_mps),
                raceline=self.raceline,
                speeds=self.speeds,
                wheelbase=self.wheelbase_m,
                s_min=-self.max_steer_rad,
                s_max=self.max_steer_rad,
                dt=dt_safe,
                yaw_rate_rad_s=yaw_rate_rad_s,
                mu_est=mu_eff,
                half_width_m=self.half_width_m,
                rivals=list(rivals_rel_state) if rivals_rel_state else None,
                half_widths=hw_arr,
            )
            label = "F1TENTH MPCC"
        elif self.map_ctrl is not None:
            steer_cmd, speed_cmd, _dbg = self.map_ctrl.compute_control(
                pose_x=px,
                pose_y=py,
                pose_theta=pth,
                speed_mps=float(current_speed_mps),
                raceline=self.raceline,
                speeds=self.speeds,
                wheelbase=self.wheelbase_m,
                s_min=-self.max_steer_rad,
                s_max=self.max_steer_rad,
                dt=dt_safe,
                yaw_rate_rad_s=yaw_rate_rad_s,
                mu_est=mu_eff,
            )
            label = "F1TENTH MAP"
        elif self.lqr_ctrl is not None:
            steer_cmd, speed_cmd, _dbg = self.lqr_ctrl.compute_control(
                pose_x=px,
                pose_y=py,
                pose_theta=pth,
                speed_mps=float(current_speed_mps),
                raceline=self.raceline,
                speeds=self.speeds,
                wheelbase=self.wheelbase_m,
                s_min=-self.max_steer_rad,
                s_max=self.max_steer_rad,
                dt=dt_safe,
                mu_est=mu_eff,
            )
            label = "F1TENTH LQR"
        else:
            return self.safety_shield.compute_reactive_control(
                ranges=scan_r,
                angle_min=a_min,
                angle_max=a_max,
                current_speed_mps=current_speed_mps,
                dt=dt_safe,
            )

        steer_cmd = float(np.clip(steer_cmd, -self.max_steer_rad, self.max_steer_rad))
        speed_cmd = float(np.clip(speed_cmd, 0.0, self.v_max_mps))

        # Safety shield: CBF QP filter + curved-corridor TTC emergency brake check
        self.last_cbf_intervened = False
        self.last_mu_hat = mu_eff
        prep = self.safety_shield.preprocess_scan(scan_r, a_min, a_max)
        if prep is not None:
            proc, angles, _ = prep
            r_min = float(np.min(proc))
            if self.use_cbf:
                cor = self.safety_shield.estimate_corridor_clearance(proc, angles)
                riv_cbf = None
                if rivals_rel_state:
                    nearest = min(
                        (r for r in rivals_rel_state if float(r[0]) > 0.05),
                        key=lambda r: math.hypot(float(r[0]), float(r[1])),
                        default=None,
                    )
                    if nearest is not None:
                        riv_cbf = (float(nearest[0]), float(nearest[1]), float(nearest[2]))
                accel_nom = float(
                    np.clip(
                        (speed_cmd - float(current_speed_mps)) / max(0.05, dt_safe),
                        -self.params.a_brake_mps2,
                        self.params.a_max_mps2,
                    )
                )
                cbf_out = self.cbf_filter.filter(
                    steer_nom=steer_cmd,
                    accel_nom=accel_nom,
                    speed_mps=float(current_speed_mps),
                    s_min=-self.max_steer_rad,
                    s_max=self.max_steer_rad,
                    dt=dt_safe,
                    mu_est=mu_eff,
                    d_left_wall=cor["d_left"],
                    d_right_wall=cor["d_right"],
                    d_front_obs=cor["d_front_center"],
                    rival_state=riv_cbf,
                )
                self.last_cbf_intervened = bool(cbf_out.get("intervened", False))
                steer_cmd = float(cbf_out["steer_rad"])
                if cbf_out["num_constraints"] > 0 and float(cbf_out["accel_mps2"]) < accel_nom - 0.05:
                    v_cbf_cmd = max(0.0, float(current_speed_mps) + float(cbf_out["accel_mps2"]) * 0.08)
                    speed_cmd = min(speed_cmd, v_cbf_cmd)
            _d_cor, d_min_cor, _d_open = self.safety_shield.estimate_curved_corridor_clearance(
                proc, angles, steer_cmd, r_min
            )
            ttc_sec, is_emerg = self.safety_shield.compute_ttc_and_brake(
                d_min_cor, current_speed_mps, passable_width_m=2.0, dt=dt_safe
            )
        else:
            d_min_cor, ttc_sec, is_emerg = 10.0, 9.9, False

        self._last_steer_rad = steer_cmd
        if is_emerg:
            return ControlOutput(
                steering_rad=round(steer_cmd, 4),
                steering_norm=round(float(np.clip(steer_cmd / max(0.05, self.max_steer_rad), -1.0, 1.0)), 4),
                target_speed_mps=0.0,
                throttle_norm=-1.0,
                brake_norm=1.0,
                ttc_sec=round(ttc_sec, 2),
                min_front_dist_m=round(d_min_cor, 2),
                emergency_brake=True,
                in_recovery=False,
                status_text=f"{label} TTC BRAKE ({ttc_sec:.2f}s, {d_min_cor:.2f}m)",
            )

        thr_norm = float(np.clip(speed_cmd / max(1.0, self.v_max_mps), 0.0, 1.0))
        return ControlOutput(
            steering_rad=round(steer_cmd, 4),
            steering_norm=round(float(np.clip(steer_cmd / max(0.05, self.max_steer_rad), -1.0, 1.0)), 4),
            target_speed_mps=round(speed_cmd, 3),
            throttle_norm=round(thr_norm, 4),
            brake_norm=0.0,
            ttc_sec=round(ttc_sec, 2),
            min_front_dist_m=round(d_min_cor, 2),
            emergency_brake=False,
            in_recovery=False,
            status_text=f"{label} (mu={mu_eff:.2f})",
        )
