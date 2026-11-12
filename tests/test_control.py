import numpy as np
import pytest

from fusion_and_controller import SensorFusionAndController


def _ranges(controller, value=8.0):
    return np.full(len(controller.relative_angles), value, dtype=np.float32)


def test_ftg_open_corridor_drives_straight():
    controller = SensorFusionAndController()
    steer, speed, gap_start, gap_end, smoothed, meta = controller.compute_follow_the_gap(
        _ranges(controller), vehicle_speed=3.0
    )

    assert abs(steer) < np.radians(5.0)
    assert speed > 2.0
    assert 0 <= gap_start < gap_end < len(smoothed)
    assert meta["is_on_track"] is True


def test_ftg_steers_away_from_left_wall():
    controller = SensorFusionAndController()
    ranges = _ranges(controller)
    left_wall = (controller.relative_angles >= np.radians(30.0)) & (
        controller.relative_angles <= np.radians(65.0)
    )
    ranges[left_wall] = 0.60

    steer, _, _, _, _, meta = controller.compute_follow_the_gap(ranges, vehicle_speed=3.0)

    assert meta["d_left_m"] < meta["d_right_m"]
    assert steer < 0.0


def test_ftg_steers_away_from_right_wall():
    controller = SensorFusionAndController()
    ranges = _ranges(controller)
    right_wall = (controller.relative_angles <= np.radians(-20.0)) & (
        controller.relative_angles >= np.radians(-65.0)
    )
    ranges[right_wall] = 0.45

    steer, _, _, _, _, meta = controller.compute_follow_the_gap(ranges, vehicle_speed=3.0)

    assert meta["d_right_m"] < meta["d_left_m"]
    assert steer > 0.0


def test_pedestrian_forces_zero_target_speed_and_emergency_brake():
    from track_and_physics import AckermannVehicle

    controller = SensorFusionAndController()
    vehicle = AckermannVehicle(x=3.5, y=2.2, heading=0.0)
    vehicle.speed = 3.0
    pedestrian = {
        "cls_id": 3,
        "cls_name": "pedestrian",
        "dist_m": 1.2,
        "theta_deg": 0.0,
        "theta_min_rad": np.radians(-10.0),
        "theta_max_rad": np.radians(10.0),
    }

    telemetry = controller.update_controller(
        dt=0.02,
        vehicle=vehicle,
        lidar_ranges=_ranges(controller, 6.0),
        fused_objects=[pedestrian],
        is_autonomous=True,
    )

    assert vehicle.emergency_brake is True
    assert vehicle.target_speed == 0.0
    assert telemetry["emergency_brake"] is True
    assert telemetry["is_stopped"] is True
