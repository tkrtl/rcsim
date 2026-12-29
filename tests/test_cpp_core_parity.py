"""Numerical parity (< 1e-4) and speedup benchmark for C++17 hot-core vs Python."""

import json
import math
import os
from pathlib import Path
import time

import numpy as np
import pytest

from control_modules.four_state_dare_lqr import FourStateDARELQRController
from core.cpp_bridge import (
    CppFourStateDARELQR,
    CppLidarSafetyShield,
    CppSixStateEKF,
    is_cpp_core_available,
)
from core.safety_shield import LidarSafetyShield
from core.state_estimator import SixStateVehicleEKF
from core.vehicle_params import VehicleParams

pytestmark = pytest.mark.skipif(
    not is_cpp_core_available(),
    reason="cpp_core/build/rcsim_core shared library not built",
)


def _make_corridor_scan(n: int = 270, obstacle_front: bool = False) -> np.ndarray:
    angles = np.linspace(-math.radians(135.0), math.radians(135.0), n, dtype=np.float32)
    ranges = np.full(n, 8.0, dtype=np.float32)
    # Side walls at y = +-1.25 m
    sin_a = np.abs(np.sin(angles))
    wall_r = np.where(sin_a > 0.08, 1.25 / np.maximum(sin_a, 0.08), 10.0)
    ranges = np.minimum(ranges, wall_r.astype(np.float32))
    # Add a slight left-side opening / asymmetry so gap choice is non-trivial
    left_mask = (angles > 0.15) & (angles < 0.70)
    ranges[left_mask] = np.minimum(ranges[left_mask] + 1.8, 9.0)
    if obstacle_front:
        front_mask = np.abs(angles) < math.radians(16.0)
        ranges[front_mask] = 0.45
    return ranges


def test_ekf_6state_parity_faults_zsmu_and_deskew() -> None:
    params = VehicleParams.from_yaml()
    py_ekf = SixStateVehicleEKF(params)
    cpp_ekf = CppSixStateEKF(params)

    py_ekf.reset(x=1.0, y=-0.5, psi=0.12)
    cpp_ekf.reset(x=1.0, y=-0.5, psi=0.12)

    # Cold-start initialization
    py_ekf.update_sensors(
        speed_measurements={"enc": 2.0, "ekf": 2.02},
        yaw_rate_measurements={"imu": 0.10, "odom": 0.10},
        steer_rad=0.05,
        pose_meas=(1.0, -0.5, 0.12),
    )
    cpp_ekf.update_sensors(
        speed_measurements={"enc": 2.0, "ekf": 2.02},
        yaw_rate_measurements={"imu": 0.10, "odom": 0.10},
        steer_rad=0.05,
        pose_meas=(1.0, -0.5, 0.12),
    )

    for k in range(30):
        steer = 0.18 * math.sin(0.25 * k)
        accel = 1.2 if k < 15 else -0.6
        py_st = py_ekf.predict(0.02, steer, accel)
        cpp_st = cpp_ekf.predict(0.02, steer, accel)
        assert abs(py_st.x - cpp_st.x) < 1e-4
        assert abs(py_st.y - cpp_st.y) < 1e-4
        assert abs(py_st.psi - cpp_st.psi) < 1e-4
        assert abs(py_st.vx - cpp_st.vx) < 1e-4
        assert abs(py_st.vy - cpp_st.vy) < 1e-4
        assert abs(py_st.yaw_rate - cpp_st.yaw_rate) < 1e-4

        spd_meas = {"enc": py_st.vx + 0.02, "odom": py_st.vx - 0.01}
        yaw_meas = {"imu": py_st.yaw_rate + 0.01, "odom": py_st.yaw_rate - 0.01}
        if k == 10:
            spd_meas["spike"] = 18.0  # Chi-square spike
        if k == 20:
            spd_meas["drift"] = py_st.vx + 1.1  # Progressive variance drift
            spd_meas["alt"] = py_st.vx + 0.01
        py_ekf.update_sensors(spd_meas, yaw_meas, steer_rad=steer)
        cpp_ekf.update_sensors(spd_meas, yaw_meas, steer_rad=steer)

    assert cpp_ekf.total_faults_rejected == py_ekf.total_faults_rejected
    assert cpp_ekf.total_faults_rejected >= 2
    assert cpp_ekf.zsmu_count == py_ekf.zsmu_count

    # Deskew parity
    angles = np.linspace(-2.0, 2.0, 270, dtype=np.float32)
    ranges = _make_corridor_scan(270)
    r_py, a_py = py_ekf.deskew_scan(ranges, angles, scan_duration_sec=0.025)
    r_cpp, a_cpp = cpp_ekf.deskew_scan(ranges, angles, scan_duration_sec=0.025)
    assert float(np.max(np.abs(r_py - r_cpp))) < 1e-4
    assert float(np.max(np.abs(a_py - a_cpp))) < 1e-4


def test_dare_lqr_4state_parity_all_modes() -> None:
    py_lqr = FourStateDARELQRController(wheelbase_m=0.32)
    cpp_lqr = CppFourStateDARELQR(wheelbase_m=0.32)

    cases = [
        # (lat_err, hdg_err, curv, speed, dt, yaw_rate, single_line, far_hdg)
        (0.01, 0.01, 0.00, 2.8, 0.025, 0.0, False, 0.01),   # straight deadzone
        (0.32, 0.08, 0.05, 2.5, 0.025, 0.1, False, 0.10),   # acquisition enter
        (0.18, 0.05, 0.04, 2.6, 0.025, 0.05, False, 0.05),  # acquisition hold
        (0.05, -0.02, 0.01, 2.9, 0.025, 0.0, False, -0.01), # acquisition exit
        (-0.12, -0.14, 0.45, 2.2, 0.025, 0.8, False, -0.35), # tight curve + far preview
        (0.10, 0.10, -0.25, 2.0, 0.025, None, True, 0.22),  # single-line + no yaw rate
    ]
    for lat, hdg, curv, spd, dt, yr, sl, fh in cases:
        o_py = py_lqr.compute(lat, hdg, curv, spd, dt, yaw_rate_rad_s=yr, single_line_mode=sl, far_heading_err_rad=fh)
        o_cpp = cpp_lqr.compute(lat, hdg, curv, spd, dt, yaw_rate_rad_s=yr, single_line_mode=sl, far_heading_err_rad=fh)
        assert abs(o_py["steer_rad"] - o_cpp["steer_rad"]) < 1e-4
        assert abs(o_py["v_cap_mps"] - o_cpp["v_cap_mps"]) < 1e-3
        assert o_py["acquisition_active"] == o_cpp["acquisition_active"]
        for kp, kc in zip(o_py["K"], o_cpp["K"]):
            assert abs(kp - kc) < 1e-4


def test_safety_shield_parity_gap_and_ttc_brake() -> None:
    params = VehicleParams.from_yaml()
    py_sh = LidarSafetyShield(params=params, v_max_mps=6.5)
    cpp_sh = CppLidarSafetyShield(params=params, v_max_mps=6.5)

    scan_open = _make_corridor_scan(270, obstacle_front=False)
    o_py = py_sh.compute_reactive_control(scan_open, -math.radians(135.0), math.radians(135.0), 3.0, dt=0.02)
    o_cpp = cpp_sh.compute_reactive_control(scan_open, -math.radians(135.0), math.radians(135.0), 3.0, dt=0.02)
    assert abs(o_py.steering_rad - o_cpp.steering_rad) < 1e-4
    assert abs(o_py.target_speed_mps - o_cpp.target_speed_mps) < 1e-3
    assert o_py.emergency_brake == o_cpp.emergency_brake

    # Emergency TTC brake case
    scan_block = _make_corridor_scan(270, obstacle_front=True)
    b_py = py_sh.compute_reactive_control(scan_block, -math.radians(135.0), math.radians(135.0), 4.5, dt=0.02)
    b_cpp = cpp_sh.compute_reactive_control(scan_block, -math.radians(135.0), math.radians(135.0), 4.5, dt=0.02)
    assert b_py.emergency_brake is True
    assert b_cpp.emergency_brake is True
    assert abs(b_py.min_front_dist_m - b_cpp.min_front_dist_m) < 1e-2


def test_cpp_core_speedup_benchmark(tmp_path: Path) -> None:
    iters = 1000
    params = VehicleParams.from_yaml()
    scan = _make_corridor_scan(270, obstacle_front=False)
    a_min, a_max = -math.radians(135.0), math.radians(135.0)

    py_ekf = SixStateVehicleEKF(params)
    cpp_ekf = CppSixStateEKF(params)
    py_ekf.update_sensors({"enc": 3.0}, {"imu": 0.1}, steer_rad=0.05)
    cpp_ekf.update_sensors({"enc": 3.0}, {"imu": 0.1}, steer_rad=0.05)

    t0 = time.perf_counter()
    for _ in range(iters):
        py_ekf.predict(0.02, 0.08, 0.2)
    ekf_py_us = (time.perf_counter() - t0) * 1e6 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        cpp_ekf.predict(0.02, 0.08, 0.2)
    ekf_cpp_us = (time.perf_counter() - t0) * 1e6 / iters

    py_lqr = FourStateDARELQRController(wheelbase_m=0.32)
    cpp_lqr = CppFourStateDARELQR(wheelbase_m=0.32)
    t0 = time.perf_counter()
    for _ in range(iters):
        py_lqr.compute(0.12, 0.08, 0.25, 2.5, 0.025, yaw_rate_rad_s=0.4, far_heading_err_rad=0.18)
    lqr_py_us = (time.perf_counter() - t0) * 1e6 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        cpp_lqr.compute(0.12, 0.08, 0.25, 2.5, 0.025, yaw_rate_rad_s=0.4, far_heading_err_rad=0.18)
    lqr_cpp_us = (time.perf_counter() - t0) * 1e6 / iters

    py_sh = LidarSafetyShield(params=params, v_max_mps=6.5)
    cpp_sh = CppLidarSafetyShield(params=params, v_max_mps=6.5)
    t0 = time.perf_counter()
    for _ in range(iters):
        py_sh.compute_reactive_control(scan, a_min, a_max, 3.0, dt=0.02)
    sh_py_us = (time.perf_counter() - t0) * 1e6 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        cpp_sh.compute_reactive_control(scan, a_min, a_max, 3.0, dt=0.02)
    sh_cpp_us = (time.perf_counter() - t0) * 1e6 / iters

    payload = {
        "iterations": iters,
        "ekf_predict": {
            "python_us": round(ekf_py_us, 2),
            "cpp17_us": round(ekf_cpp_us, 2),
            "speedup_x": round(ekf_py_us / max(1e-6, ekf_cpp_us), 2),
        },
        "dare_lqr_4state": {
            "python_us": round(lqr_py_us, 2),
            "cpp17_us": round(lqr_cpp_us, 2),
            "speedup_x": round(lqr_py_us / max(1e-6, lqr_cpp_us), 2),
        },
        "safety_shield_270rays": {
            "python_us": round(sh_py_us, 2),
            "cpp17_us": round(sh_cpp_us, 2),
            "speedup_x": round(sh_py_us / max(1e-6, sh_cpp_us), 2),
        },
    }
    if os.environ.get("WRITE_CPP_BENCH") == "1":
        out_path = Path(__file__).resolve().parent.parent / "benchmarks" / "cpp_core_speedup.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_path = tmp_path / "cpp_core_speedup.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    assert ekf_cpp_us < ekf_py_us
    assert lqr_cpp_us < lqr_py_us
    assert sh_cpp_us < sh_py_us
