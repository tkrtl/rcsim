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


class _SQPMPCCConfigC(ctypes.Structure):
    _fields_ = [
        ("lf_m", ctypes.c_double),
        ("lr_m", ctypes.c_double),
        ("mass_kg", ctypes.c_double),
        ("Iz_kgm2", ctypes.c_double),
        ("C_Sf", ctypes.c_double),
        ("C_Sr", ctypes.c_double),
        ("pacejka_c", ctypes.c_double),
        ("mu_nom", ctypes.c_double),
        ("gravity", ctypes.c_double),
        ("sv_max", ctypes.c_double),
        ("a_max", ctypes.c_double),
        ("a_brake", ctypes.c_double),
        ("dt_mpc", ctypes.c_double),
        ("q_ey", ctypes.c_double),
        ("q_epsi", ctypes.c_double),
        ("q_v", ctypes.c_double),
        ("q_beta", ctypes.c_double),
        ("r_ddelta", ctypes.c_double),
        ("r_ax", ctypes.c_double),
        ("w_bound", ctypes.c_double),
        ("w_rival", ctypes.c_double),
        ("margin_m", ctypes.c_double),
        ("horizon", ctypes.c_int32),
        ("sqp_iters", ctypes.c_int32),
    ]


class _SQPMPCCResultC(ctypes.Structure):
    _fields_ = [
        ("steer_rad", ctypes.c_double),
        ("target_speed_mps", ctypes.c_double),
        ("accel_mps2", ctypes.c_double),
        ("solve_us", ctypes.c_double),
        ("max_ey_viol", ctypes.c_double),
        ("min_rival_dist", ctypes.c_double),
        ("blend_lambda", ctypes.c_double),
        ("mu_eff", ctypes.c_double),
        ("sqp_iters", ctypes.c_int32),
        ("fallback", ctypes.c_int32),
    ]


class _CBFConfigC(ctypes.Structure):
    _fields_ = [
        ("wheelbase_m", ctypes.c_double),
        ("car_width_m", ctypes.c_double),
        ("car_length_m", ctypes.c_double),
        ("safety_margin_m", ctypes.c_double),
        ("alpha_cbf", ctypes.c_double),
        ("w_steer", ctypes.c_double),
        ("w_accel", ctypes.c_double),
        ("a_max", ctypes.c_double),
        ("a_brake", ctypes.c_double),
        ("d_stop_buffer_m", ctypes.c_double),
    ]


class _CBFResultC(ctypes.Structure):
    _fields_ = [
        ("steer_rad", ctypes.c_double),
        ("accel_mps2", ctypes.c_double),
        ("target_speed_mps", ctypes.c_double),
        ("min_barrier_val", ctypes.c_double),
        ("intervened", ctypes.c_int32),
        ("num_constraints", ctypes.c_int32),
    ]


class _AMCLConfigC(ctypes.Structure):
    _fields_ = [
        ("num_particles", ctypes.c_int32),
        ("alpha_slow", ctypes.c_double),
        ("alpha_fast", ctypes.c_double),
        ("seed", ctypes.c_uint64),
    ]


class _AMCLPoseC(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("theta", ctypes.c_double),
        ("w_slow", ctypes.c_double),
        ("w_fast", ctypes.c_double),
        ("kidnap_recoveries", ctypes.c_int32),
    ]


class _PLICPConfigC(ctypes.Structure):
    _fields_ = [
        ("max_iters", ctypes.c_int32),
        ("tol", ctypes.c_double),
        ("max_corr_dist_m", ctypes.c_double),
        ("fine_corr_dist_m", ctypes.c_double),
        ("huber_delta_m", ctypes.c_double),
        ("min_inliers", ctypes.c_int32),
        ("prior_weight_xy", ctypes.c_double),
        ("prior_weight_th", ctypes.c_double),
        ("p2p_corner_weight", ctypes.c_double),
        ("max_trans_corr_m", ctypes.c_double),
        ("max_rot_corr_rad", ctypes.c_double),
    ]


class _PLICPResultC(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("theta", ctypes.c_double),
        ("raw_x", ctypes.c_double),
        ("raw_y", ctypes.c_double),
        ("raw_theta", ctypes.c_double),
        ("rmse", ctypes.c_double),
        ("inlier_ratio", ctypes.c_double),
        ("inliers", ctypes.c_int32),
        ("iters", ctypes.c_int32),
        ("converged", ctypes.c_int32),
        ("fitness_ok", ctypes.c_int32),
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
    lib.rcsim_ekf_set_mu_est.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.rcsim_ekf_set_mu_est.restype = None
    lib.rcsim_ekf_get_mu_est.argtypes = [ctypes.c_void_p]
    lib.rcsim_ekf_get_mu_est.restype = ctypes.c_double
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

    lib.rcsim_sqp_mpcc_create.argtypes = [ctypes.POINTER(_SQPMPCCConfigC)]
    lib.rcsim_sqp_mpcc_create.restype = ctypes.c_void_p
    lib.rcsim_sqp_mpcc_destroy.argtypes = [ctypes.c_void_p]
    lib.rcsim_sqp_mpcc_destroy.restype = None
    lib.rcsim_sqp_mpcc_reset.argtypes = [ctypes.c_void_p]
    lib.rcsim_sqp_mpcc_reset.restype = None
    lib.rcsim_sqp_mpcc_solve.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    ]
    lib.rcsim_sqp_mpcc_solve.restype = _SQPMPCCResultC

    lib.rcsim_cbf_create.argtypes = [ctypes.POINTER(_CBFConfigC)]
    lib.rcsim_cbf_create.restype = ctypes.c_void_p
    lib.rcsim_cbf_destroy.argtypes = [ctypes.c_void_p]
    lib.rcsim_cbf_destroy.restype = None
    lib.rcsim_cbf_filter.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
    ]
    lib.rcsim_cbf_filter.restype = _CBFResultC

    lib.rcsim_amcl_score_particles.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.rcsim_amcl_score_particles.restype = None

    lib.rcsim_amcl_create.argtypes = [ctypes.POINTER(_AMCLConfigC)]
    lib.rcsim_amcl_create.restype = ctypes.c_void_p
    lib.rcsim_amcl_destroy.argtypes = [ctypes.c_void_p]
    lib.rcsim_amcl_destroy.restype = None
    lib.rcsim_amcl_set_map.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.rcsim_amcl_set_map.restype = None
    lib.rcsim_amcl_set_occ_grid_i8.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.rcsim_amcl_set_occ_grid_i8.restype = None
    lib.rcsim_amcl_init_around.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.rcsim_amcl_init_around.restype = None
    lib.rcsim_amcl_predict.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.rcsim_amcl_predict.restype = None
    lib.rcsim_amcl_update.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.rcsim_amcl_update.restype = None
    lib.rcsim_amcl_estimate_pose.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.rcsim_amcl_estimate_pose.restype = _AMCLPoseC

    lib.rcsim_pl_icp_match.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(_PLICPConfigC),
        ctypes.c_double,
        ctypes.c_int32,
    ]
    lib.rcsim_pl_icp_match.restype = _PLICPResultC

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

    @property
    def mu_est(self) -> float:
        return float(self._lib.rcsim_ekf_get_mu_est(self._handle))

    def set_mu_est(self, mu_est: float) -> None:
        self._lib.rcsim_ekf_set_mu_est(self._handle, float(mu_est))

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


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class CppDynamicSQPMPCC:
    """C++17 7-state Dynamic Pacejka Nonlinear SQP-RTI MPCC wrapper."""

    def __init__(
        self,
        params: Optional[VehicleParams] = None,
        horizon: int = 12,
        dt_mpc: float = 0.05,
        sqp_iters: int = 3,
        q_ey: float = 22.0,
        q_epsi: float = 14.0,
        q_v: float = 1.2,
        q_beta: float = 6.0,
        r_ddelta: float = 0.35,
        r_ax: float = 0.06,
        w_bound: float = 260.0,
        w_rival: float = 180.0,
        margin_m: float = 0.32,
        **kwargs: Any,
    ) -> None:
        self._lib = _load_lib()
        p = params if params is not None else VehicleParams()
        self.params = p
        self.horizon = max(4, min(16, int(horizon)))
        self.dt_mpc = max(0.02, float(dt_mpc))
        self.fallback_count: int = 0
        self._cache_key: Optional[Tuple[int, int, float]] = None
        self._cache_geom: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

        cfg_c = _SQPMPCCConfigC(
            lf_m=float(kwargs.get("lf", p.lf_m)),
            lr_m=float(kwargs.get("lr", p.lr_m)),
            mass_kg=float(kwargs.get("mass", p.mass_kg)),
            Iz_kgm2=float(kwargs.get("Iz", p.Iz_kgm2)),
            C_Sf=float(kwargs.get("C_Sf", p.C_Sf)),
            C_Sr=float(kwargs.get("C_Sr", p.C_Sr)),
            pacejka_c=float(kwargs.get("pacejka_c", p.pacejka_c)),
            mu_nom=float(kwargs.get("mu_nom", p.mu_nom)),
            gravity=float(kwargs.get("gravity", p.gravity)),
            sv_max=float(kwargs.get("sv_max", p.max_steer_rate_rad_s)),
            a_max=float(kwargs.get("a_max", p.a_max_mps2)),
            a_brake=float(kwargs.get("a_brake", p.a_brake_mps2)),
            dt_mpc=self.dt_mpc,
            q_ey=float(q_ey),
            q_epsi=float(q_epsi),
            q_v=float(q_v),
            q_beta=float(q_beta),
            r_ddelta=float(r_ddelta),
            r_ax=float(r_ax),
            w_bound=float(w_bound),
            w_rival=float(w_rival),
            margin_m=float(margin_m),
            horizon=self.horizon,
            sqp_iters=max(1, int(sqp_iters)),
        )
        self._handle = self._lib.rcsim_sqp_mpcc_create(ctypes.byref(cfg_c))

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None:
            lib.rcsim_sqp_mpcc_destroy(handle)
            self._handle = None

    def reset(self) -> None:
        self._lib.rcsim_sqp_mpcc_reset(self._handle)

    def _get_geom(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        key = (id(pts), len(pts), float(pts[0, 0]) + float(pts[-1, 1]))
        if self._cache_key == key and self._cache_geom is not None:
            return self._cache_geom
        nxt = np.roll(pts, -1, axis=0)
        prv = np.roll(pts, 1, axis=0)
        seg = nxt - pts
        ds = np.maximum(1e-4, np.hypot(seg[:, 0], seg[:, 1]))
        cum_s = np.concatenate(([0.0], np.cumsum(ds[:-1])))
        tang = nxt - prv
        hdg = np.arctan2(tang[:, 1], tang[:, 0])
        v1 = pts - prv
        v2 = nxt - pts
        l1 = np.maximum(1e-4, np.hypot(v1[:, 0], v1[:, 1]))
        l2 = np.maximum(1e-4, np.hypot(v2[:, 0], v2[:, 1]))
        cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        d12 = np.maximum(1e-4, np.hypot(nxt[:, 0] - prv[:, 0], nxt[:, 1] - prv[:, 1]))
        kappa = np.clip((2.0 * cross) / np.maximum(1e-6, l1 * l2 * d12), -2.5, 2.5)
        kappa = 0.25 * np.roll(kappa, 1) + 0.50 * kappa + 0.25 * np.roll(kappa, -1)
        self._cache_key = key
        self._cache_geom = (cum_s, hdg, kappa, ds)
        return self._cache_geom

    def compute_control(
        self,
        pose_x: float,
        pose_y: float,
        pose_theta: float,
        speed_mps: float,
        raceline: np.ndarray,
        speeds: np.ndarray,
        wheelbase: float = 0.3302,
        s_min: float = -0.4189,
        s_max: float = 0.4189,
        lateral_offset_m: float = 0.0,
        dt: float = 0.02,
        yaw_rate_rad_s: Optional[float] = None,
        mu_est: Optional[float] = None,
        half_width_m: float = 1.15,
        rivals: Optional[Sequence[Tuple[float, float, float, float]]] = None,
        half_widths: Optional[np.ndarray] = None,
        left_half_widths: Optional[np.ndarray] = None,
        right_half_widths: Optional[np.ndarray] = None,
        vy_mps: float = 0.0,
        last_steer_rad: float = 0.0,
        rivals_frenet_pred: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[float, float, Dict[str, Any]]:
        if not (
            math.isfinite(float(pose_x))
            and math.isfinite(float(pose_y))
            and math.isfinite(float(pose_theta))
            and math.isfinite(float(speed_mps))
        ):
            self.fallback_count += 1
            return 0.0, 0.0, {"solver": "cpp_sqp_mpcc_7state", "fallback": 1.0}

        pts = np.asarray(raceline, dtype=np.float64)[:, :2]
        spds = np.asarray(speeds, dtype=np.float64)
        cum_s, hdg, kappa, _ds = self._get_geom(pts)
        dx = pts[:, 0] - float(pose_x)
        dy = pts[:, 1] - float(pose_y)
        best = int(np.argmin(dx * dx + dy * dy))

        lat_off = float(lateral_offset_m)
        ref_h = float(hdg[best])
        nx, ny = -math.sin(ref_h), math.cos(ref_h)
        ey0 = (float(pose_x) - float(pts[best, 0])) * nx + (float(pose_y) - float(pts[best, 1])) * ny
        ey0_eff = ey0 - lat_off
        epsi0 = _wrap_angle(float(pose_theta) - ref_h)
        s0 = float(cum_s[best])
        vx0 = max(0.3, float(speed_mps))
        r0 = float(yaw_rate_rad_s) if (yaw_rate_rad_s is not None and math.isfinite(float(yaw_rate_rad_s))) else (
            vx0 * math.tan(float(last_steer_rad)) / max(0.15, float(wheelbase))
        )
        mu_eff = float(self.params.mu_nom if mu_est is None else mu_est)

        h1 = self.horizon + 1
        total_len = float(cum_s[-1]) + max(0.05, float(_ds[-1]))
        s_wrap = np.append(cum_s, total_len)
        s_query = (s0 + np.arange(h1, dtype=np.float64) * max(1.5, vx0) * self.dt_mpc) % total_len

        rk = np.interp(s_query, s_wrap, np.append(kappa, kappa[0]))
        rv = np.interp(s_query, s_wrap, np.append(spds, spds[0]))
        if left_half_widths is not None and right_half_widths is not None:
            wl_in = np.asarray(left_half_widths, dtype=np.float64)
            wr_in = np.asarray(right_half_widths, dtype=np.float64)
            rwl = np.interp(s_query, s_wrap, np.append(wl_in, wl_in[0]))
            rwr = np.interp(s_query, s_wrap, np.append(wr_in, wr_in[0]))
        elif half_widths is not None:
            hw_in = np.asarray(half_widths, dtype=np.float64)
            hw_q = np.interp(s_query, s_wrap, np.append(hw_in, hw_in[0]))
            rwl = hw_q.copy()
            rwr = hw_q.copy()
        else:
            rwl = np.full(h1, float(half_width_m), dtype=np.float64)
            rwr = np.full(h1, float(half_width_m), dtype=np.float64)

        if abs(lat_off) > 1e-6:
            rwl = np.maximum(0.20, rwl - lat_off)
            rwr = np.maximum(0.20, rwr + lat_off)

        riv_s_ptr = None
        riv_d_ptr = None
        n_riv = 0
        if rivals_frenet_pred is not None:
            sp_arr = np.ascontiguousarray(rivals_frenet_pred[0], dtype=np.float64)
            dp_arr = np.ascontiguousarray(rivals_frenet_pred[1], dtype=np.float64)
            if sp_arr.ndim == 2 and sp_arr.shape[1] >= h1:
                n_riv = int(sp_arr.shape[0])
                riv_s_ptr = sp_arr[:, :h1].copy().ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                dp_shifted = dp_arr[:, :h1].copy() - lat_off
                riv_d_ptr = dp_shifted.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        elif rivals:
            n_riv = len(rivals)
            sp_arr = np.empty((n_riv, h1), dtype=np.float64)
            dp_arr = np.empty((n_riv, h1), dtype=np.float64)
            for ri, (rx, ry, rvx, rvy) in enumerate(rivals):
                # Ego-relative -> Frenet approximation
                rs0 = s0 + float(rx) * math.cos(epsi0) - float(ry) * math.sin(epsi0)
                rd0 = ey0_eff + float(rx) * math.sin(epsi0) + float(ry) * math.cos(epsi0)
                vs_r = vx0 + float(rvx)
                vd_r = float(rvy)
                for k in range(h1):
                    t_k = k * self.dt_mpc
                    sp_arr[ri, k] = rs0 + vs_r * t_k
                    dp_arr[ri, k] = rd0 + vd_r * t_k * 0.85
            riv_s_ptr = sp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            riv_d_ptr = dp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        out = self._lib.rcsim_sqp_mpcc_solve(
            self._handle,
            s0,
            ey0_eff,
            epsi0,
            vx0,
            float(vy_mps),
            r0,
            float(last_steer_rad),
            float(s_min),
            float(s_max),
            mu_eff,
            float(dt),
            rk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            rv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            rwl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            rwr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            riv_s_ptr,
            riv_d_ptr,
            n_riv,
        )
        if out.fallback:
            self.fallback_count += 1
        v_cmd = float(out.target_speed_mps)
        if not out.fallback:
            grip_scale_in = math.sqrt(max(0.30, min(1.0, mu_eff / max(0.25, float(self.params.mu_nom)))))
            a_brake_eff = min(float(self.params.a_brake_mps2), 0.88 * max(0.25, mu_eff) * float(self.params.gravity))
            spd_wrap = np.append(spds, spds[0])
            for extra_d in (1.5, 3.0, 4.5, 6.5, 8.5, 10.5):
                v_ahead = float(np.interp((s0 + extra_d) % total_len, s_wrap, spd_wrap)) * grip_scale_in
                v_lim = math.sqrt(max(0.0, v_ahead * v_ahead + 2.0 * a_brake_eff * extra_d))
                if v_lim < v_cmd:
                    v_cmd = v_lim
        return (
            float(out.steer_rad),
            v_cmd,
            {
                "solver": "cpp_sqp_mpcc_7state",
                "solve_us": round(float(out.solve_us), 2),
                "sqp_iters": int(out.sqp_iters),
                "max_ey_viol": round(float(out.max_ey_viol), 4),
                "min_rival_dist": round(float(out.min_rival_dist), 3),
                "blend_lambda": round(float(out.blend_lambda), 3),
                "mu_eff": round(float(out.mu_eff), 4),
                "fallback": float(out.fallback),
            },
        )


class CppCBFSafetyFilter:
    """C++17-backed 2D QP Control Barrier Function safety filter."""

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
        self._lib = _load_lib()
        cfg_c = _CBFConfigC(
            wheelbase_m=float(wheelbase_m),
            car_width_m=float(car_width_m),
            car_length_m=float(car_length_m),
            safety_margin_m=float(safety_margin_m),
            alpha_cbf=float(alpha_cbf),
            w_steer=float(w_steer),
            w_accel=float(w_accel),
            a_max=float(a_max),
            a_brake=float(a_brake),
            d_stop_buffer_m=float(d_stop_buffer_m),
        )
        self._handle = self._lib.rcsim_cbf_create(ctypes.byref(cfg_c))

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None:
            lib.rcsim_cbf_destroy(handle)
            self._handle = None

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
        has_riv = 1 if rival_state is not None else 0
        rdx, rdy, rvx = (float(rival_state[0]), float(rival_state[1]), float(rival_state[2])) if rival_state is not None else (0.0, 0.0, 0.0)
        out = self._lib.rcsim_cbf_filter(
            self._handle,
            float(steer_nom),
            float(accel_nom),
            float(speed_mps),
            float(s_min),
            float(s_max),
            float(dt),
            float(mu_est),
            float(d_left_wall),
            float(d_right_wall),
            float(d_front_obs),
            rdx,
            rdy,
            rvx,
            has_riv,
        )
        return {
            "steer_rad": float(out.steer_rad),
            "accel_mps2": float(out.accel_mps2),
            "target_speed_mps": float(out.target_speed_mps),
            "min_barrier_val": float(out.min_barrier_val),
            "intervened": bool(out.intervened),
            "num_constraints": int(out.num_constraints),
        }


def cpp_amcl_score_particles(
    particles: np.ndarray,
    r_sub: np.ndarray,
    a_sub: np.ndarray,
    probs: np.ndarray,
    field: np.ndarray,
    origin_x: float,
    origin_y: float,
    resolution_m: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """C++17 batch likelihood-field scorer matching ``_amcl_score_particles_numba``."""
    lib = _load_lib()
    p_arr = np.ascontiguousarray(particles, dtype=np.float64)
    r_arr = np.ascontiguousarray(r_sub, dtype=np.float64)
    a_arr = np.ascontiguousarray(a_sub, dtype=np.float64)
    pr_arr = np.ascontiguousarray(probs, dtype=np.float64)
    fl_arr = np.ascontiguousarray(field, dtype=np.float64)
    n_p = int(p_arr.shape[0])
    n_r = int(r_arr.shape[0])
    ny, nx = int(pr_arr.shape[0]), int(pr_arr.shape[1])
    out_ll = np.empty(n_p, dtype=np.float64)
    out_mo = np.empty(n_p, dtype=np.float64)
    lib.rcsim_amcl_score_particles(
        p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_p,
        r_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_r,
        pr_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(origin_x),
        float(origin_y),
        float(resolution_m),
        nx,
        ny,
        out_ll.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_mo.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out_ll, out_mo


class CppAMCLocalizer:
    """Compiled C++17 Likelihood-Field Augmented-MCL localizer."""

    def __init__(
        self,
        num_particles: int = 200,
        alpha_slow: float = 0.015,
        alpha_fast: float = 0.18,
        seed: int = 42,
    ) -> None:
        self._lib = _load_lib()
        cfg_c = _AMCLConfigC(
            num_particles=int(num_particles),
            alpha_slow=float(alpha_slow),
            alpha_fast=float(alpha_fast),
            seed=int(seed),
        )
        self._handle = self._lib.rcsim_amcl_create(ctypes.byref(cfg_c))

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None:
            lib.rcsim_amcl_destroy(handle)
            self._handle = None

    def set_map(
        self,
        probs: np.ndarray,
        field: np.ndarray,
        origin_x: float,
        origin_y: float,
        resolution_m: float,
    ) -> None:
        pr = np.ascontiguousarray(probs, dtype=np.float64)
        fl = np.ascontiguousarray(field, dtype=np.float64)
        ny, nx = int(pr.shape[0]), int(pr.shape[1])
        self._lib.rcsim_amcl_set_map(
            self._handle,
            pr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            fl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            nx, ny, float(origin_x), float(origin_y), float(resolution_m),
        )

    def set_occupancy_grid_i8(
        self,
        occ_i8: np.ndarray,
        origin_x: float,
        origin_y: float,
        resolution_m: float,
        sigma_hit_m: float = 0.20,
    ) -> None:
        arr = np.ascontiguousarray(occ_i8, dtype=np.int8)
        ny, nx = int(arr.shape[0]), int(arr.shape[1])
        self._lib.rcsim_amcl_set_occ_grid_i8(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            nx, ny, float(origin_x), float(origin_y), float(resolution_m), float(sigma_hit_m),
        )

    def initialize_around(
        self, x: float, y: float, theta: float, std_xy: float = 0.25, std_theta: float = 0.08
    ) -> None:
        self._lib.rcsim_amcl_init_around(
            self._handle, float(x), float(y), float(theta), float(std_xy), float(std_theta)
        )

    def predict(
        self, v_mps: float, yaw_rate_rps: float, dt: float,
        pos_noise_xy: float = 0.015, pos_noise_theta: float = 0.010,
    ) -> None:
        self._lib.rcsim_amcl_predict(
            self._handle, float(v_mps), float(yaw_rate_rps), float(dt),
            float(pos_noise_xy), float(pos_noise_theta),
        )

    def update(
        self,
        ranges: np.ndarray,
        angles: np.ndarray,
        max_range_m: float = 12.0,
        subsample: int = 18,
        ignore_mask: Optional[np.ndarray] = None,
    ) -> None:
        r_arr = np.ascontiguousarray(ranges, dtype=np.float64).ravel()
        a_arr = np.ascontiguousarray(angles, dtype=np.float64).ravel()
        n = int(r_arr.size)
        ign_ptr = None
        if ignore_mask is not None:
            ign_arr = np.ascontiguousarray(ignore_mask, dtype=np.uint8).ravel()
            if ign_arr.size == n:
                ign_ptr = ign_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._lib.rcsim_amcl_update(
            self._handle,
            r_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n, float(max_range_m), int(subsample), ign_ptr,
        )

    def estimate_pose(self, cluster_radius_m: float = 0.75) -> Tuple[float, float, float]:
        out = self._lib.rcsim_amcl_estimate_pose(self._handle, float(cluster_radius_m))
        return (float(out.x), float(out.y), float(out.theta))


def cpp_pl_icp_match(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    init_pose: Tuple[float, float, float],
    max_iters: int = 20,
    tol: float = 1e-4,
    max_corr_dist_m: float = 0.85,
    fine_corr_dist_m: float = 0.45,
    huber_delta_m: float = 0.12,
    min_inliers: int = 18,
    prior_weight_xy: float = 2.5,
    prior_weight_th: float = 0.4,
    p2p_corner_weight: float = 0.0,
    max_trans_corr_m: float = 0.65,
    max_rot_corr_rad: float = 0.35,
    dst_normals: Optional[np.ndarray] = None,
    dst_has_normal: Optional[np.ndarray] = None,
    max_corr_override: Optional[float] = None,
    enforce_gate: bool = True,
) -> Dict[str, Any]:
    """Compiled C++17 2D hybrid PL-ICP scan matcher matching ``ScanMatcher2D.match``."""
    lib = _load_lib()
    s_arr = np.ascontiguousarray(src_pts, dtype=np.float64)
    d_arr = np.ascontiguousarray(dst_pts, dtype=np.float64)
    n_ptr = None
    hn_ptr = None
    if dst_normals is not None and dst_has_normal is not None and len(dst_normals) == len(d_arr):
        n_arr = np.ascontiguousarray(dst_normals, dtype=np.float64)
        hn_arr = np.ascontiguousarray(dst_has_normal, dtype=np.uint8)
        n_ptr = n_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        hn_ptr = hn_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    cfg_c = _PLICPConfigC(
        max_iters=int(max_iters),
        tol=float(tol),
        max_corr_dist_m=float(max_corr_dist_m),
        fine_corr_dist_m=float(fine_corr_dist_m),
        huber_delta_m=float(huber_delta_m),
        min_inliers=int(min_inliers),
        prior_weight_xy=float(prior_weight_xy),
        prior_weight_th=float(prior_weight_th),
        p2p_corner_weight=float(p2p_corner_weight),
        max_trans_corr_m=float(max_trans_corr_m),
        max_rot_corr_rad=float(max_rot_corr_rad),
    )
    out = lib.rcsim_pl_icp_match(
        s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(s_arr.shape[0]),
        d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(d_arr.shape[0]),
        n_ptr,
        hn_ptr,
        float(init_pose[0]),
        float(init_pose[1]),
        float(init_pose[2]),
        ctypes.byref(cfg_c),
        -1.0 if max_corr_override is None else float(max_corr_override),
        1 if enforce_gate else 0,
    )
    return {
        "pose": (float(out.x), float(out.y), float(out.theta)),
        "raw_pose": (float(out.raw_x), float(out.raw_y), float(out.raw_theta)),
        "rmse": float(out.rmse) if out.rmse < 1e8 else float("inf"),
        "inlier_ratio": float(out.inlier_ratio),
        "inliers": int(out.inliers),
        "iters": int(out.iters),
        "converged": bool(out.converged),
        "fitness_ok": bool(out.fitness_ok),
    }
