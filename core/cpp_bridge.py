"""
Optional ctypes bridge to the compiled C++17 hot-core (``cpp_core/build/rcsim_core.*``).

All three wrappers preserve drop-in API parity with their Python counterparts:
- ``CppSixStateEKF``
- ``CppFourStateDARELQR``
- ``CppLidarSafetyShield``
"""

import ctypes
import math
from pathlib import Path
import platform
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.types import ControlOutput, VehicleState
from core.vehicle_params import VehicleParams


def _find_library_path() -> Optional[Path]:
    root = Path(__file__).resolve().parent.parent / "cpp_core" / "build"
    system = platform.system().lower()
    if system == "windows":
        candidates = [root / "rcsim_core.dll"]
    elif system == "darwin":
        candidates = [root / "librcsim_core.dylib", root / "rcsim_core.dylib"]
    else:
        candidates = [root / "librcsim_core.so", root / "rcsim_core.so"]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class _VehicleParamsC(ctypes.Structure):
    _fields_ = [
        ("wheelbase_m", ctypes.c_double),
        ("lf_m", ctypes.c_double),
        ("lr_m", ctypes.c_double),
        ("mass_kg", ctypes.c_double),
        ("Iz_kgm2", ctypes.c_double),
        ("car_width_m", ctypes.c_double),
        ("car_length_m", ctypes.c_double),
        ("C_Sf", ctypes.c_double),
        ("C_Sr", ctypes.c_double),
        ("mu_nom", ctypes.c_double),
        ("max_steer_rad", ctypes.c_double),
        ("max_steer_rate_rad_s", ctypes.c_double),
        ("v_max_mps", ctypes.c_double),
        ("esc_lag_sec", ctypes.c_double),
        ("gravity", ctypes.c_double),
    ]


class _VehicleStateC(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("psi", ctypes.c_double),
        ("vx", ctypes.c_double),
        ("vy", ctypes.c_double),
        ("yaw_rate", ctypes.c_double),
        ("steer_rad", ctypes.c_double),
        ("timestamp_sec", ctypes.c_double),
    ]


class _DARELQRConfigC(ctypes.Structure):
    _fields_ = [
        ("wheelbase_m", ctypes.c_double),
        ("q0", ctypes.c_double),
        ("q1", ctypes.c_double),
        ("q2", ctypes.c_double),
        ("q3", ctypes.c_double),
        ("r_weight", ctypes.c_double),
        ("straight_fb_scale", ctypes.c_double),
        ("curve_fb_scale", ctypes.c_double),
        ("single_line_fb_mult", ctypes.c_double),
        ("acq_enter_ey_m", ctypes.c_double),
        ("acq_exit_ey_m", ctypes.c_double),
        ("acq_gain", ctypes.c_double),
        ("acq_merge_len_m", ctypes.c_double),
        ("max_curve_speed_mps", ctypes.c_double),
        ("a_lat_max_mps2", ctypes.c_double),
    ]


class _DARELQRResultC(ctypes.Structure):
    _fields_ = [
        ("steer_rad", ctypes.c_double),
        ("v_cap_mps", ctypes.c_double),
        ("K", ctypes.c_double * 4),
        ("e_y", ctypes.c_double),
        ("e_psi", ctypes.c_double),
        ("delta_ff", ctypes.c_double),
        ("delta_fb", ctypes.c_double),
        ("acquisition_active", ctypes.c_int32),
    ]


class _ShieldConfigC(ctypes.Structure):
    _fields_ = [
        ("params", _VehicleParamsC),
        ("v_min_mps", ctypes.c_double),
        ("v_max_mps", ctypes.c_double),
        ("max_steer_rad", ctypes.c_double),
        ("max_lidar_range_m", ctypes.c_double),
        ("safety_margin_m", ctypes.c_double),
        ("disparity_thresh_m", ctypes.c_double),
        ("ttc_brake_sec", ctypes.c_double),
        ("k_steer", ctypes.c_double),
        ("d_lookahead_m", ctypes.c_double),
        ("max_steer_rate_rad_s", ctypes.c_double),
        ("car_width_m", ctypes.c_double),
        ("car_length_m", ctypes.c_double),
        ("tire_grip_mu", ctypes.c_double),
    ]


class _ShieldOutputC(ctypes.Structure):
    _fields_ = [
        ("steering_rad", ctypes.c_double),
        ("steering_norm", ctypes.c_double),
        ("target_speed_mps", ctypes.c_double),
        ("throttle_norm", ctypes.c_double),
        ("brake_norm", ctypes.c_double),
        ("ttc_sec", ctypes.c_double),
        ("min_front_dist_m", ctypes.c_double),
        ("emergency_brake", ctypes.c_int32),
        ("in_recovery", ctypes.c_int32),
        ("is_blockade", ctypes.c_int32),
        ("passable_width_m", ctypes.c_double),
    ]


_LIB_CACHE: Optional[ctypes.CDLL] = None


def _load_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    path = _find_library_path()
    if path is None:
        raise RuntimeError(
            "Compiled C++17 core library not found. Run `python cpp_core/build_native.py`."
        )
    lib = ctypes.CDLL(str(path))
    lib.rcsim_version.restype = ctypes.c_char_p
    lib.rcsim_version.argtypes = []

    lib.rcsim_ekf_create.argtypes = [ctypes.POINTER(_VehicleParamsC)]
    lib.rcsim_ekf_create.restype = ctypes.c_void_p
    lib.rcsim_ekf_destroy.argtypes = [ctypes.c_void_p]
    lib.rcsim_ekf_destroy.restype = None
    lib.rcsim_ekf_reset.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.rcsim_ekf_reset.restype = None
    lib.rcsim_ekf_predict.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.rcsim_ekf_predict.restype = _VehicleStateC
    lib.rcsim_ekf_update_sensors.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.rcsim_ekf_update_sensors.restype = ctypes.c_int32
    lib.rcsim_ekf_state.argtypes = [ctypes.c_void_p]
    lib.rcsim_ekf_state.restype = _VehicleStateC
    lib.rcsim_ekf_faults_rejected.argtypes = [ctypes.c_void_p]
    lib.rcsim_ekf_faults_rejected.restype = ctypes.c_int32
    lib.rcsim_ekf_zsmu_count.argtypes = [ctypes.c_void_p]
    lib.rcsim_ekf_zsmu_count.restype = ctypes.c_int32
    lib.rcsim_ekf_deskew_scan.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.rcsim_ekf_deskew_scan.restype = None

    lib.rcsim_dare_create.argtypes = [ctypes.POINTER(_DARELQRConfigC)]
    lib.rcsim_dare_create.restype = ctypes.c_void_p
    lib.rcsim_dare_destroy.argtypes = [ctypes.c_void_p]
    lib.rcsim_dare_destroy.restype = None
    lib.rcsim_dare_reset.argtypes = [ctypes.c_void_p]
    lib.rcsim_dare_reset.restype = None
    lib.rcsim_dare_compute.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
    ]
    lib.rcsim_dare_compute.restype = _DARELQRResultC

    lib.rcsim_shield_create.argtypes = [ctypes.POINTER(_ShieldConfigC)]
    lib.rcsim_shield_create.restype = ctypes.c_void_p
    lib.rcsim_shield_destroy.argtypes = [ctypes.c_void_p]
    lib.rcsim_shield_destroy.restype = None
    lib.rcsim_shield_reset.argtypes = [ctypes.c_void_p]
    lib.rcsim_shield_reset.restype = None
    lib.rcsim_shield_compute.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
    ]
    lib.rcsim_shield_compute.restype = _ShieldOutputC

    _LIB_CACHE = lib
    return lib


def is_cpp_core_available() -> bool:
    """Return True if the compiled C++17 shared library can be loaded."""
    try:
        _load_lib()
        return True
    except Exception:
        return False


def _to_params_c(params: VehicleParams) -> _VehicleParamsC:
    return _VehicleParamsC(
        wheelbase_m=float(params.wheelbase_m),
        lf_m=float(params.lf_m),
        lr_m=float(params.lr_m),
        mass_kg=float(params.mass_kg),
        Iz_kgm2=float(params.Iz_kgm2),
        car_width_m=float(params.car_width_m),
        car_length_m=float(params.car_length_m),
        C_Sf=float(params.C_Sf),
        C_Sr=float(params.C_Sr),
        mu_nom=float(params.mu_nom),
        max_steer_rad=float(params.max_steer_rad),
        max_steer_rate_rad_s=float(params.max_steer_rate_rad_s),
        v_max_mps=float(params.v_max_mps),
        esc_lag_sec=float(params.esc_lag_sec),
        gravity=float(params.gravity),
    )


def _from_state_c(st: _VehicleStateC) -> VehicleState:
    return VehicleState(
        x=float(st.x),
        y=float(st.y),
        psi=float(st.psi),
        vx=float(st.vx),
        vy=float(st.vy),
        yaw_rate=float(st.yaw_rate),
        steer_rad=float(st.steer_rad),
        timestamp_sec=float(st.timestamp_sec),
    )


class CppSixStateEKF:
    """C++17-backed drop-in equivalent of ``core.state_estimator.SixStateVehicleEKF``."""

    def __init__(self, params: Optional[VehicleParams] = None) -> None:
        self._lib = _load_lib()
        self.params = params if params is not None else VehicleParams()
        p_c = _to_params_c(self.params)
        self._handle = self._lib.rcsim_ekf_create(ctypes.byref(p_c))

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None:
            lib.rcsim_ekf_destroy(handle)
            self._handle = None

    def reset(
        self, x: float = 0.0, y: float = 0.0, psi: float = 0.0,
        vx: float = 0.0, vy: float = 0.0, yaw_rate: float = 0.0,
    ) -> None:
        self._lib.rcsim_ekf_reset(self._handle, x, y, psi, vx, vy, yaw_rate)

    def state(self) -> VehicleState:
        return _from_state_c(self._lib.rcsim_ekf_state(self._handle))

    @property
    def total_faults_rejected(self) -> int:
        return int(self._lib.rcsim_ekf_faults_rejected(self._handle))

    @property
    def zsmu_count(self) -> int:
        return int(self._lib.rcsim_ekf_zsmu_count(self._handle))

    def predict(self, dt: float, steer_rad: float, accel_mps2: float = 0.0) -> VehicleState:
        return _from_state_c(self._lib.rcsim_ekf_predict(self._handle, dt, steer_rad, accel_mps2))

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
        spd_arr = None
        n_spd = 0
        if speed_measurements:
            vals = [float(v) for v in speed_measurements.values()]
            n_spd = len(vals)
            spd_arr = (ctypes.c_double * n_spd)(*vals)
        yaw_arr = None
        n_yaw = 0
        if yaw_rate_measurements:
            vals = [float(v) for v in yaw_rate_measurements.values()]
            n_yaw = len(vals)
            yaw_arr = (ctypes.c_double * n_yaw)(*vals)
        pose_arr = None
        if pose_meas is not None:
            pose_arr = (ctypes.c_double * 3)(float(pose_meas[0]), float(pose_meas[1]), float(pose_meas[2]))
        zsmu = int(
            self._lib.rcsim_ekf_update_sensors(
                self._handle,
                spd_arr, n_spd,
                yaw_arr, n_yaw,
                float(steer_rad),
                pose_arr,
                float(r_speed), float(r_yaw),
                float(r_pose[0]), float(r_pose[1]), float(r_pose[2]),
            )
        )
        return {"state": self.state(), "zsmu_applied": bool(zsmu)}

    def deskew_scan(
        self, ranges: np.ndarray, angles: np.ndarray, scan_duration_sec: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        r_in = np.ascontiguousarray(ranges, dtype=np.float32)
        a_in = np.ascontiguousarray(angles, dtype=np.float32)
        n = int(r_in.size)
        r_out = np.empty(n, dtype=np.float32)
        a_out = np.empty(n, dtype=np.float32)
        self._lib.rcsim_ekf_deskew_scan(
            self._handle,
            r_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            a_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            float(scan_duration_sec),
            r_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            a_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return r_out, a_out


class CppFourStateDARELQR:
    """C++17-backed drop-in equivalent of ``FourStateDARELQRController``."""

    def __init__(
        self,
        wheelbase_m: float = 0.33,
        q_diag: Tuple[float, float, float, float] = (10.0, 0.35, 9.0, 0.30),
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
        self._lib = _load_lib()
        cfg_c = _DARELQRConfigC(
            wheelbase_m=float(wheelbase_m),
            q0=float(q_diag[0]),
            q1=float(q_diag[1]),
            q2=float(q_diag[2]),
            q3=float(q_diag[3]),
            r_weight=float(r_weight),
            straight_fb_scale=float(straight_fb_scale),
            curve_fb_scale=float(curve_fb_scale),
            single_line_fb_mult=float(single_line_fb_mult),
            acq_enter_ey_m=float(acq_enter_ey_m),
            acq_exit_ey_m=float(acq_exit_ey_m),
            acq_gain=float(acq_gain),
            acq_merge_len_m=float(acq_merge_len_m),
            max_curve_speed_mps=float(max_curve_speed_mps),
            a_lat_max_mps2=float(a_lat_max_mps2),
        )
        self._handle = self._lib.rcsim_dare_create(ctypes.byref(cfg_c))

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None:
            lib.rcsim_dare_destroy(handle)
            self._handle = None

    def reset(self) -> None:
        self._lib.rcsim_dare_reset(self._handle)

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
        has_yr = 1 if (yaw_rate_rad_s is not None and math.isfinite(float(yaw_rate_rad_s))) else 0
        yr_val = float(yaw_rate_rad_s) if has_yr else 0.0
        has_fh = 1 if (far_heading_err_rad is not None and math.isfinite(float(far_heading_err_rad))) else 0
        fh_val = float(far_heading_err_rad) if has_fh else 0.0
        res = self._lib.rcsim_dare_compute(
            self._handle,
            float(lat_err_m),
            float(heading_err_rad),
            float(curvature_1pm),
            float(speed_mps),
            float(dt),
            has_yr,
            yr_val,
            float(max_steer_rad),
            1 if single_line_mode else 0,
            has_fh,
            fh_val,
        )
        return {
            "steer_rad": float(res.steer_rad),
            "v_cap_mps": round(float(res.v_cap_mps), 3),
            "K": [round(float(res.K[i]), 5) for i in range(4)],
            "e_y": round(float(res.e_y), 4),
            "e_psi": round(float(res.e_psi), 4),
            "delta_ff": round(float(res.delta_ff), 4),
            "delta_fb": round(float(res.delta_fb), 4),
            "acquisition_active": bool(res.acquisition_active),
        }


class CppLidarSafetyShield:
    """C++17-backed drop-in equivalent of ``core.safety_shield.LidarSafetyShield``."""

    def __init__(
        self,
        params: Optional[VehicleParams] = None,
        v_min_mps: float = 1.2,
        v_max_mps: Optional[float] = None,
        max_steer_rad: Optional[float] = None,
        max_lidar_range_m: float = 15.0,
        safety_margin_m: float = 0.08,
        disparity_thresh_m: float = 0.30,
        ttc_brake_sec: float = 0.28,
        k_steer: float = 2.4,
        d_lookahead_m: float = 4.5,
        max_steer_rate_rad_s: float = 2.8,
        car_width_m: Optional[float] = None,
        car_length_m: Optional[float] = None,
        tire_grip_mu: Optional[float] = None,
    ) -> None:
        self._lib = _load_lib()
        self.params = params if params is not None else VehicleParams()
        cfg_c = _ShieldConfigC(
            params=_to_params_c(self.params),
            v_min_mps=float(v_min_mps),
            v_max_mps=float(self.params.v_max_mps if v_max_mps is None else v_max_mps),
            max_steer_rad=abs(float(self.params.max_steer_rad if max_steer_rad is None else max_steer_rad)),
            max_lidar_range_m=float(max_lidar_range_m),
            safety_margin_m=float(safety_margin_m),
            disparity_thresh_m=float(disparity_thresh_m),
            ttc_brake_sec=float(ttc_brake_sec),
            k_steer=float(k_steer),
            d_lookahead_m=float(d_lookahead_m),
            max_steer_rate_rad_s=float(max_steer_rate_rad_s),
            car_width_m=float(self.params.car_width_m if car_width_m is None else car_width_m),
            car_length_m=float(self.params.car_length_m if car_length_m is None else car_length_m),
            tire_grip_mu=float(self.params.mu_nom if tire_grip_mu is None else tire_grip_mu),
        )
        self._handle = self._lib.rcsim_shield_create(ctypes.byref(cfg_c))

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None:
            lib.rcsim_shield_destroy(handle)
            self._handle = None

    def reset(self) -> None:
        self._lib.rcsim_shield_reset(self._handle)

    def compute_reactive_control(
        self,
        ranges: np.ndarray,
        angle_min: float,
        angle_max: float,
        current_speed_mps: float,
        dt: float = 0.02,
        rivals_rel_xy: Optional[Sequence[Tuple[float, float]]] = None,
        mu_override: Optional[float] = None,
    ) -> ControlOutput:
        r_arr = np.ascontiguousarray(ranges, dtype=np.float32)
        n_rays = int(r_arr.size)
        riv_ptr = None
        n_riv = 0
        if rivals_rel_xy:
            flat: List[float] = []
            for rx, ry in rivals_rel_xy:
                flat.append(float(rx))
                flat.append(float(ry))
            n_riv = len(rivals_rel_xy)
            riv_ptr = (ctypes.c_double * len(flat))(*flat)
        has_mu = 1 if mu_override is not None else 0
        mu_val = float(mu_override) if mu_override is not None else 0.0

        out = self._lib.rcsim_shield_compute(
            self._handle,
            r_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_rays,
            float(angle_min),
            float(angle_max),
            float(current_speed_mps),
            float(dt),
            riv_ptr,
            n_riv,
            has_mu,
            mu_val,
        )
        status = (
            "F1TENTH C++17 TTC BRAKE"
            if out.emergency_brake
            else ("F1TENTH C++17 RECOVERY" if out.in_recovery else f"F1TENTH C++17 FTG (GAP={out.passable_width_m:.2f}m)")
        )
        return ControlOutput(
            steering_rad=round(float(out.steering_rad), 4),
            steering_norm=round(float(out.steering_norm), 4),
            target_speed_mps=round(float(out.target_speed_mps), 3),
            throttle_norm=round(float(out.throttle_norm), 4),
            brake_norm=round(float(out.brake_norm), 4),
            ttc_sec=round(float(out.ttc_sec), 2),
            min_front_dist_m=round(float(out.min_front_dist_m), 2),
            emergency_brake=bool(out.emergency_brake),
            in_recovery=bool(out.in_recovery),
            status_text=status,
        )
