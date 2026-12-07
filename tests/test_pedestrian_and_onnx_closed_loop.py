import math

import numpy as np
import pytest

import fusion_and_controller as fc
from core_racing_brain import CoreRacingBrain, VisualDetection
from hardware import ESP32SerialBridge as HardwarePkgESP32SerialBridge
from hardware import calculate_crc16_ccitt as hardware_pkg_crc16
from hardware.esp32_serial import ESP32SerialBridge, calculate_crc16_ccitt
from headless_eval import run_headless_evaluation
from perception_modules import BevWhiteLineTracker as PerceptionPkgBevWhiteLineTracker
from perception_modules.bev_lane_tracker import BevWhiteLineTracker
from track_and_physics import AckermannVehicle


def test_modular_reexports_preserve_class_identity():
    """Verify backward-compatible re-exports between extracted modules and fusion_and_controller."""
    assert ESP32SerialBridge is fc.ESP32SerialBridge
    assert HardwarePkgESP32SerialBridge is fc.ESP32SerialBridge
    assert calculate_crc16_ccitt is fc.calculate_crc16_ccitt
    assert hardware_pkg_crc16 is fc.calculate_crc16_ccitt

    assert BevWhiteLineTracker is fc.BevWhiteLineTracker
    assert PerceptionPkgBevWhiteLineTracker is fc.BevWhiteLineTracker


def test_pedestrian_creep_gate_fusion_and_core(monkeypatch):
    """Verify both controllers stop in corridor and enforce <= 0.40 m/s creep nearby."""
    ctl = fc.SensorFusionAndController()
    ranges = np.full(len(ctl.relative_angles), 6.0, dtype=np.float32)

    # Side/passing pedestrian (dist=1.6m, lat_offset=1.0m): no corridor stop, >= 0.85s creep <= 0.40 m/s
    veh = AckermannVehicle(x=3.5, y=2.2, heading=0.0)
    veh.speed = 1.8
    theta_deg = math.degrees(math.asin(1.0 / 1.6))
    ctl.update_controller(
        dt=0.025,
        vehicle=veh,
        lidar_ranges=ranges,
        fused_objects=[{"cls_id": 3, "cls_name": "pedestrian", "dist_m": 1.6, "theta_deg": theta_deg}],
        is_autonomous=True,
    )
    assert ctl.pedestrian_stop_active is False
    assert ctl.pedestrian_creep_timer >= 0.85
    assert veh.target_speed <= 0.40

    # Corridor pedestrian (dist=2.1m, lat_offset=0.0m): full yield stop
    ctl.update_controller(
        dt=0.025,
        vehicle=veh,
        lidar_ranges=ranges,
        fused_objects=[{"cls_id": 3, "cls_name": "pedestrian", "dist_m": 2.1, "theta_deg": 0.0}],
        is_autonomous=True,
    )
    assert ctl.pedestrian_stop_active is True
    assert veh.target_speed == 0.0

    # Mirror in CoreRacingBrain
    brain = CoreRacingBrain(async_inference=False)
    try:
        brain._clock = 10.0
        brain.launch_grace_until = 0.0
        brain_angles = np.linspace(-math.radians(135.0), math.radians(135.0), 270, dtype=np.float32)
        brain_ranges = np.full(270, 6.0, dtype=np.float32)
        theta_rad = math.asin(1.0 / 1.6)
        det_side = VisualDetection(
            x1=120,
            y1=120,
            x2=150,
            y2=220,
            conf=0.90,
            cls_id=3,
            cls_name="pedestrian",
            theta_min=theta_rad - 0.05,
            theta_max=theta_rad + 0.05,
            theta_center=theta_rad,
            est_dist_m=1.6,
            lidar_confirmed=True,
        )
        monkeypatch.setattr(
            brain,
            "_run_camera_perception_and_bev",
            lambda _frame: ([det_side], True, None),
        )
        ctrl = brain.compute_lidar_camera_control(
            ranges=brain_ranges,
            angle_min=float(brain_angles[0]),
            angle_max=float(brain_angles[-1]),
            current_speed_mps=1.8,
            dt=0.025,
        )
        assert brain.ped_creep_until >= 10.025 + 0.85
        assert ctrl.target_speed_mps <= 0.40
    finally:
        brain.close()


@pytest.mark.slow
@pytest.mark.parametrize("realism", ["ideal", "realistic"])
def test_bev_white_line_zero_pedestrian_yield_violation(realism):
    """Ensure bev_white_line completes lap with 0 collisions, 0 yield/stop violations, score >= 100, Grade A."""
    report = run_headless_evaluation(
        max_seconds=45.0,
        dt=0.025,
        target_laps=1,
        with_obstacles=True,
        with_camera=True,
        white_line_mode=True,
        brain_type="fusion",
        use_onnx=False,
        profile="default",
        realism=realism,
    )
    violations = report["violations"]
    assert report["finished"] is True
    assert report["collisions"] == 0
    assert violations.get("PEDESTRIAN_YIELD_VIOLATION", 0) == 0
    assert violations.get("STOP_SIGN_VIOLATION", 0) == 0
    assert report["competition_score"] >= 100.0
    assert report["grade"] == "A"


@pytest.mark.slow
def test_closed_loop_onnx_zero_collisions_and_active_provider():
    """Run real ONNX closed-loop evaluation and confirm 0 collisions + valid ONNX Runtime provider."""
    report = run_headless_evaluation(
        max_seconds=45.0,
        dt=0.025,
        target_laps=1,
        with_obstacles=True,
        with_camera=True,
        white_line_mode=True,
        brain_type="fusion",
        use_onnx=True,
        profile="default",
        realism="ideal",
    )
    assert report["collisions"] == 0
    assert report["active_provider"] in (
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    )
