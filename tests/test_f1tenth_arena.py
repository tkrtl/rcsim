"""Phase 1 tests: strict F1TENTH arena isolation, 6-state EKF, and Lap-1->Lap-2 transition."""

import math
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from arenas.f1tenth import F1TenthBrain
from control_modules.mpcc_controller import RacelineMPCCController
from core.state_estimator import SixStateVehicleEKF
from core.vehicle_params import VehicleParams


def test_f1tenth_brain_strict_isolation_no_yolo_or_bev():
    """F1TenthBrain must never import OpenCV, ONNX, city YOLO, BEV, DARE-LQR, or CityRouter."""
    repo_root = Path(__file__).resolve().parent.parent
    probe = textwrap.dedent(
        """
        import sys, time
        import numpy as np
        t0 = time.perf_counter()
        from arenas.f1tenth import F1TenthBrain
        brain = F1TenthBrain()
        init_ms = (time.perf_counter() - t0) * 1000.0
        ranges = np.full(270, 5.0, dtype=np.float32)
        for _ in range(10):
            out = brain.compute_reactive_control(
                ranges=ranges,
                angle_min=-2.35,
                angle_max=2.35,
                current_speed_mps=3.5,
                dt=0.02,
                yaw_rate_rad_s=0.05,
            )
        assert out.target_speed_mps > 0.0
        forbidden = [
            "cv2",
            "onnxruntime",
            "perception_modules.bev_lane_tracker",
            "control_modules.four_state_dare_lqr",
            "control_modules.city_router",
        ]
        loaded = [m for m in forbidden if m in sys.modules]
        assert not loaded, f"Forbidden bloat modules imported: {loaded}"
        print(f"OK init_ms={init_ms:.2f}")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert "OK init_ms=" in proc.stdout


def test_six_state_ekf_live_fault_rejection_zsmu_and_deskew():
    params = VehicleParams.from_yaml()
    ekf = SixStateVehicleEKF(params=params)
    ekf.reset(x=0.0, y=0.0, psi=0.0, vx=4.0, vy=0.0, yaw_rate=0.4)

    steer = 0.08
    for step in range(25):
        ekf.predict(dt=0.02, steer_rad=steer, accel_mps2=0.0)
        # Inject spike (+12 m/s) on one encoder and drift (+4 rad/s) on one gyro
        spd_meas = {"enc_l": 4.0, "enc_r": 4.05}
        yr_meas = {"imu_0": 0.40, "imu_1": 0.41}
        if step == 10:
            spd_meas["enc_bad"] = 16.0
        if step == 15:
            yr_meas["imu_bad"] = 4.4
        res = ekf.update_sensors(
            speed_measurements=spd_meas,
            yaw_rate_measurements=yr_meas,
            steer_rad=steer,
        )
        if step == 10:
            assert "enc_bad" in res["speed_fault_info"]["rejected_spike"]
        if step == 15:
            assert "imu_bad" in res["yaw_fault_info"]["rejected_spike"]

    st = ekf.state()
    assert ekf.total_faults_rejected >= 2
    assert abs(st.vx - 4.0) < 0.25
    assert abs(st.yaw_rate - 0.40) < 0.15

    # Low-speed single-sensor update triggers AMZ ZSMU kinematic vy update
    ekf.reset(vx=2.5, vy=0.5, yaw_rate=0.2)
    zres = ekf.update_sensors(
        speed_measurements={"enc_only": 2.5},
        yaw_rate_measurements={"imu_only": 0.2},
        steer_rad=0.10,
    )
    assert zres["zsmu_applied"] is True
    assert ekf.zsmu_count == 1
    assert abs(ekf.state().vy) < 0.5

    # Deskew no-op when scan_duration_sec == 0
    angles = np.linspace(-2.0, 2.0, 100, dtype=np.float32)
    raw_r = np.full(100, 4.0, dtype=np.float32)
    r0, a0 = ekf.deskew_scan(raw_r, angles, scan_duration_sec=0.0)
    assert np.array_equal(r0, raw_r) and np.array_equal(a0, angles)

    # Moving-car deskew shifts endpoint ranges noticeably
    ekf.reset(vx=8.0, yaw_rate=1.2)
    r1, a1 = ekf.deskew_scan(raw_r, angles, scan_duration_sec=0.05)
    assert np.max(np.abs(r1 - raw_r)) > 0.05
    assert np.max(np.abs(a1 - angles)) > 0.01


def test_vehicle_params_yaml_loading_and_mpcc_kwargs():
    params = VehicleParams.from_yaml()
    assert params.wheelbase_m == pytest.approx(0.3302, abs=1e-4)
    assert params.mass_kg == pytest.approx(3.74, abs=1e-3)
    assert params.tire_model in ("linear", "pacejka")

    mpcc = RacelineMPCCController(**params.to_mpcc_kwargs())
    assert mpcc.tire_model == params.tire_model
    assert mpcc.mu_nom == pytest.approx(params.mu_nom, abs=1e-4)


def test_f1tenth_brain_lap1_exploration_to_lap2_racing_transition():
    brain = F1TenthBrain()
    assert brain.race_phase == "EXPLORATION"

    # Lap 1: pure-LiDAR reactive exploration
    angles = np.linspace(-2.35, 2.35, 270, dtype=np.float32)
    open_ranges = np.full(270, 6.0, dtype=np.float32)
    out_exp = brain.step_autonomous_race(
        ranges=open_ranges,
        angle_min=float(angles[0]),
        angle_max=float(angles[-1]),
        current_speed_mps=3.0,
        pose_xytheta=(0.0, 0.0, 0.0),
        dt=0.02,
    )
    assert "FTG" in out_exp.status_text

    # Build circular raceline and transition to Lap 2 RACING (MPCC)
    th = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    raceline = np.column_stack([8.0 * np.cos(th), 8.0 * np.sin(th)])
    speeds = np.full(180, 7.5, dtype=np.float64)
    brain.activate_raceline(raceline, speeds, controller="mpcc", half_width_m=1.15)
    assert brain.race_phase == "RACING"

    out_mpcc = brain.step_autonomous_race(
        ranges=open_ranges,
        angle_min=float(angles[0]),
        angle_max=float(angles[-1]),
        current_speed_mps=6.0,
        pose_xytheta=(8.0, 0.0, 0.5 * math.pi),
        dt=0.02,
        rivals_rel_state=[(3.0, 0.15, -1.5, 0.0)],
    )
    assert "F1TENTH MPCC" in out_mpcc.status_text
    assert out_mpcc.emergency_brake is False
    assert out_mpcc.target_speed_mps > 1.0

    # Sudden wall directly ahead at 0.30 m must trigger TTC emergency brake override
    wall_ranges = open_ranges.copy()
    wall_ranges[np.abs(angles) < math.radians(25.0)] = 0.30
    out_brake = brain.step_autonomous_race(
        ranges=wall_ranges,
        angle_min=float(angles[0]),
        angle_max=float(angles[-1]),
        current_speed_mps=6.0,
        pose_xytheta=(8.0, 0.0, 0.5 * math.pi),
        dt=0.02,
    )
    assert out_brake.emergency_brake is True
    assert out_brake.target_speed_mps == 0.0
    assert out_brake.brake_norm == 1.0

    # Also verify MAP controller activation path
    brain.activate_raceline(raceline, speeds, controller="map", half_width_m=1.15)
    out_map = brain.step_autonomous_race(
        ranges=open_ranges,
        angle_min=float(angles[0]),
        angle_max=float(angles[-1]),
        current_speed_mps=5.5,
        pose_xytheta=(8.0, 0.0, 0.5 * math.pi),
        dt=0.02,
    )
    assert "F1TENTH MAP" in out_map.status_text
