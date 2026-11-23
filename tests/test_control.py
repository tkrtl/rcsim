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


def test_corridor_bias_symmetric_when_both_walls_close():
    controller = SensorFusionAndController()
    ranges = np.full(len(controller.relative_angles), 5.0, dtype=np.float32)
    left_mask = (controller.relative_angles >= np.radians(20.0)) & (controller.relative_angles <= np.radians(65.0))
    right_mask = (controller.relative_angles <= -np.radians(20.0)) & (controller.relative_angles >= -np.radians(65.0))
    ranges[left_mask] = 0.55
    ranges[right_mask] = 0.36  # Sağ duvar çok daha yakın

    steer, _, _, _, _, _ = controller.compute_follow_the_gap(ranges, vehicle_speed=2.5)
    assert steer > 0.0, f"Her iki duvar yakinken daha yakin sag duvardan sola kacmali: steer={steer}"


def test_wall_recovery_respects_yaw_cap_and_cooldown():
    from track_and_physics import AckermannVehicle

    controller = SensorFusionAndController()
    vehicle = AckermannVehicle(x=3.5, y=2.2, heading=0.0)
    vehicle.speed = 0.0
    ranges = np.full(len(controller.relative_angles), 2.5, dtype=np.float32)
    front_block = (controller.relative_angles >= -np.radians(65.0)) & (controller.relative_angles <= np.radians(65.0))
    ranges[front_block] = 0.42

    # Fiziksel olarak on bariyere dayanmisken kurtarma baslar ve cooldown/yaw sinirina uyar
    total_yaw = 0.0
    entered_recovery = False
    exited_recovery = False
    for _ in range(45):
        controller.update_controller(0.05, vehicle, ranges, [], is_autonomous=True)
        if controller.wall_recovery_sec <= 0.0 and vehicle.target_speed > 0.0:
            # Duvara dayali oldugu icin ileri gidemiyor
            vehicle.speed = 0.05
        else:
            vehicle.update(0.05)
        if controller.wall_recovery_sec > 0.0:
            entered_recovery = True
            total_yaw += abs(vehicle.speed / max(0.2, vehicle.L) * np.tan(vehicle.steer)) * 0.05
        elif entered_recovery:
            exited_recovery = True
            assert controller.wall_recovery_cooldown_sec > 0.5
            break

    assert entered_recovery is True
    assert exited_recovery is True
    assert total_yaw <= np.radians(40.0), f"Kurtarma donusu asiri buyuk (ters gitme riski): {np.degrees(total_yaw):.1f}deg"


def test_parking_does_not_double_trigger_while_parked():
    controller = SensorFusionAndController()
    ranges = np.full(len(controller.relative_angles), 6.0, dtype=np.float32)
    sign = {
        "cls_id": 6,
        "cls_name": "sign_parking",
        "dist_m": 2.0,
        "theta_deg": -20.0,
        "theta_min_rad": np.radians(-30.0),
        "theta_max_rad": np.radians(-10.0),
    }

    controller._update_semantic_sign_state_machine(0.05, [sign], ranges)
    assert controller.is_parked is True

    # Park suresi dolarken tabela hala gorulse bile bittiginde 2. kez park baslamamali
    for _ in range(65):
        controller._update_semantic_sign_state_machine(0.05, [sign], ranges)

    assert controller.is_parked is False
    assert controller.parking_search_active is False
    assert controller.parking_cooldown > 0.0
