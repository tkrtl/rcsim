import numpy as np
import pytest

from core_racing_brain import TARGET_CLASSES
from fusion_and_controller import SensorFusionAndController


def _obj(cls_id, name, dist=1.0, theta_deg=0.0):
    return {
        "cls_id": cls_id,
        "cls_name": name,
        "dist_m": dist,
        "theta_deg": theta_deg,
        "theta_min_rad": np.radians(theta_deg - 10.0),
        "theta_max_rad": np.radians(theta_deg + 10.0),
    }


def _controller():
    controller = SensorFusionAndController()
    ranges = np.full(len(controller.relative_angles), 6.0, dtype=np.float32)
    return controller, ranges


def test_canonical_class_map_has_14_stage1_and_3_stage2_classes():
    assert [TARGET_CLASSES[i] for i in range(14)] == [
        "rc_car",
        "box_obstacle",
        "traffic_cone",
        "pedestrian",
        "sign_stop",
        "sign_crosswalk",
        "sign_parking",
        "sign_priority",
        "sign_highway_entry",
        "sign_highway_exit",
        "sign_no_entry",
        "traffic_light",
        "road_line_marking",
        "zebra_crossing",
    ]
    assert TARGET_CLASSES[14] == "light_red"
    assert TARGET_CLASSES[15] == "light_yellow"
    assert TARGET_CLASSES[16] == "light_green"


def test_stop_sign_holds_three_seconds_then_five_second_cooldown():
    controller, ranges = _controller()
    stop = _obj(4, "sign_stop", 1.5)

    controller._update_semantic_sign_state_machine(0.01, [stop], ranges)
    assert controller.is_stopped_for_sign is True
    assert controller.stop_timer == pytest.approx(controller.stop_duration, abs=0.05)

    controller._update_semantic_sign_state_machine(controller.stop_duration, [], ranges)
    assert controller.is_stopped_for_sign is False
    assert controller.stop_cooldown == pytest.approx(5.0, abs=1e-6)

    controller._update_semantic_sign_state_machine(0.01, [stop], ranges)
    assert controller.is_stopped_for_sign is False

    controller._update_semantic_sign_state_machine(5.0, [], ranges)
    controller._update_semantic_sign_state_machine(0.01, [stop], ranges)
    assert controller.is_stopped_for_sign is True


def test_pedestrian_forces_emergency_stop():
    controller, ranges = _controller()
    controller._update_semantic_sign_state_machine(0.02, [_obj(3, "pedestrian", 1.2)], ranges)
    assert controller.pedestrian_stop_active is True


def test_red_light_latches_until_green_and_green_releases():
    controller, ranges = _controller()
    controller._update_semantic_sign_state_machine(0.02, [_obj(14, "light_red", 1.4)], ranges)
    assert controller.red_light_latched is True

    controller._update_semantic_sign_state_machine(0.5, [], ranges)
    assert controller.red_light_latched is True

    controller._update_semantic_sign_state_machine(0.02, [_obj(16, "light_green", 1.4)], ranges)
    assert controller.red_light_latched is False


def test_crosswalk_activates_slow_timer():
    controller, ranges = _controller()
    controller._update_semantic_sign_state_machine(0.02, [_obj(5, "sign_crosswalk", 2.0)], ranges)
    assert controller.crosswalk_slow_timer > 0.0


def test_highway_entry_and_exit_change_throttle_limits():
    controller, ranges = _controller()
    baseline = controller.throttle_max
    controller._update_semantic_sign_state_machine(0.02, [_obj(8, "sign_highway_entry", 2.0)], ranges)
    assert controller.throttle_max == pytest.approx(0.85)

    controller._update_semantic_sign_state_machine(0.02, [_obj(9, "sign_highway_exit", 2.0)], ranges)
    assert controller.throttle_max == pytest.approx(0.50)
    assert controller.throttle_max == pytest.approx(baseline)


def test_priority_and_no_entry_timers_activate():
    controller, ranges = _controller()
    controller._update_semantic_sign_state_machine(0.02, [_obj(7, "sign_priority", 2.0)], ranges)
    assert controller.priority_timer > 0.0

    controller._update_semantic_sign_state_machine(0.02, [_obj(10, "sign_no_entry", 2.0)], ranges)
    assert controller.no_entry_timer > 0.0
    assert controller.no_entry_sector_rad[0] < controller.no_entry_sector_rad[1]


def test_parking_finds_open_bay():
    controller, ranges = _controller()
    controller._update_semantic_sign_state_machine(0.02, [_obj(6, "sign_parking", 2.0)], ranges)
    assert controller.is_parked is True
    assert controller.parking_exec_timer > 0.0


def test_core_brain_deterministic_clock_advances_by_explicit_dt(monkeypatch):
    import core_racing_brain as crb
    from core_racing_brain import CoreRacingBrain

    brain = CoreRacingBrain(async_inference=False)
    try:
        # Freeze wall time.monotonic to verify _clock advances solely by explicit dt
        monkeypatch.setattr(crb.time, "monotonic", lambda: 99999.0)
        brain._clock = 100.0
        brain.launch_grace_until = 102.2
        angles = np.linspace(-np.radians(135.0), np.radians(135.0), 270, dtype=np.float32)
        ranges = np.full(270, 6.0, dtype=np.float32)

        for _ in range(5):
            brain.compute_lidar_camera_control(
                ranges=ranges,
                angle_min=float(angles[0]),
                angle_max=float(angles[-1]),
                current_speed_mps=2.0,
                dt=0.05,
            )

        assert brain._clock == pytest.approx(100.25, abs=1e-9)
    finally:
        brain.close()


def test_core_brain_bearing_filters_for_sign_stop_and_light_red():
    import math
    from core_racing_brain import CoreRacingBrain, VisualDetection

    brain = CoreRacingBrain(async_inference=False)
    try:
        def _det(cls_id, name, deg, dist):
            rad = math.radians(deg)
            return VisualDetection(
                x1=100, y1=100, x2=140, y2=140, conf=0.90,
                cls_id=cls_id, cls_name=name,
                theta_min=rad - 0.05, theta_max=rad + 0.05, theta_center=rad,
                est_dist_m=dist,
            )

        # Side-angle detections (>= 35 deg for sign_stop, >= 38 deg for light_red) are ignored
        hold_stop, emerg, _, _ = brain._evaluate_semantic_rules(
            now=10.0,
            detections=[_det(4, "sign_stop", 40.0, 1.2), _det(14, "light_red", -42.0, 1.4)],
        )
        assert hold_stop is False
        assert emerg is False
        assert brain.stop_hold_until == 0.0
        assert brain.red_light_latched is False

        # Forward detections (< 35 deg for sign_stop, < 38 deg for light_red) are obeyed
        hold_stop_fwd, emerg_fwd, _, _ = brain._evaluate_semantic_rules(
            now=10.0,
            detections=[_det(4, "sign_stop", 20.0, 1.2)],
        )
        assert hold_stop_fwd is True
        assert emerg_fwd is False

        _, emerg_red_fwd, _, _ = brain._evaluate_semantic_rules(
            now=20.0,
            detections=[_det(14, "light_red", -25.0, 1.4)],
        )
        assert emerg_red_fwd is True
        assert brain.red_light_latched is True
    finally:
        brain.close()


def test_core_brain_priority_min_speed_floor_when_active_and_not_slowed():
    from core_racing_brain import CoreRacingBrain

    brain = CoreRacingBrain(async_inference=False)
    try:
        brain.reset_launch_grace(2.2)
        frame = np.zeros((160, 320, 3), dtype=np.uint8)
        lidar = [10.0] * 90

        ctrl_base = brain.compute_donkey_control(
            frame_bgr=frame, current_speed=2.0, cte=0.0, lidar_ranges=lidar, dt=0.05
        )
        p_min = float(brain.semantics.get("priority_min_speed_mps", 4.2))
        assert ctrl_base.target_speed_mps < p_min

        # Priority active with speed_mult >= 1.0 raises target speed floor
        brain.priority_until = brain._clock + 3.0
        ctrl_priority = brain.compute_donkey_control(
            frame_bgr=frame, current_speed=2.0, cte=0.0, lidar_ranges=lidar, dt=0.05
        )
        assert ctrl_priority.target_speed_mps >= p_min - 0.15

        # Crosswalk slowdown (speed_mult < 1.0) disables the priority floor
        brain.crosswalk_slow_until = brain._clock + 2.0
        ctrl_slowed = brain.compute_donkey_control(
            frame_bgr=frame, current_speed=2.0, cte=0.0, lidar_ranges=lidar, dt=0.05
        )
        assert ctrl_slowed.target_speed_mps < ctrl_priority.target_speed_mps
        assert ctrl_slowed.target_speed_mps < 2.0
    finally:
        brain.close()


def test_ackermann_vehicle_collided_flag_lifecycle():
    from track_and_physics import AckermannVehicle, RaceTrack

    track = RaceTrack()
    vehicle = AckermannVehicle(x=3.5, y=2.2, heading=0.0)
    assert vehicle.collided is False

    # Move vehicle into bottom outer wall (centerline y=2.2 - half_w 1.2 = 1.0) and resolve collision
    vehicle.y = 1.05
    vehicle.resolve_wall_collision(track)
    assert vehicle.collided is True
    assert vehicle.collision_count == 1

    # Moving back to clear track clears collided on next resolve
    vehicle.x = 3.5
    vehicle.y = 2.2
    vehicle.resolve_wall_collision(track)
    assert vehicle.collided is False

    # Trigger collision again, then verify reset() clears collided and count
    vehicle.y = 1.05
    vehicle.resolve_wall_collision(track)
    assert vehicle.collided is True
    vehicle.reset()
    assert vehicle.collided is False
    assert vehicle.collision_count == 0


def test_bev_single_line_unsafe_guard_in_update_controller(monkeypatch):
    from track_and_physics import AckermannVehicle, RaceTrack

    track = RaceTrack()
    frame = np.zeros((160, 320, 3), dtype=np.uint8)

    def _run_case(lidar_ranges, bev_result, white_line_mode):
        vehicle = AckermannVehicle(x=3.5, y=2.2, heading=0.0)
        vehicle.speed = 2.0
        controller, _ = _controller()
        if bev_result is not None:
            monkeypatch.setattr(
                controller.bev_tracker,
                "process_frame",
                lambda _img, max_steer_rad=0.45: bev_result,
            )
        controller.update_controller(
            dt=0.02, vehicle=vehicle, lidar_ranges=lidar_ranges, fused_objects=[],
            is_autonomous=True, track=track, camera_frame_bgr=frame if white_line_mode else None,
            white_line_mode=white_line_mode,
        )
        return vehicle.target_steer

    _, open_ranges = _controller()
    ftg_steer = _run_case(open_ranges, None, white_line_mode=False)

    # Case 1: SINGLE_LEFT opposing FTG steer is suppressed (bev_weight = 0.0)
    opposing_steer = -0.35 if ftg_steer >= 0.0 else 0.35
    steer_single_opposing = _run_case(
        open_ranges,
        {"valid": True, "steer_rad": opposing_steer, "lat_err_m": 0.2, "mode": "SINGLE_LEFT", "bev_vis": None},
        white_line_mode=True,
    )
    assert steer_single_opposing == pytest.approx(ftg_steer, abs=1e-6)

    # Case 2: SINGLE_RIGHT even with same sign is suppressed when min_front_any < 2.4m
    ctrl_tmp, front_close_ranges = _controller()
    front_mask = (ctrl_tmp.relative_angles >= -np.radians(20.0)) & (ctrl_tmp.relative_angles <= np.radians(20.0))
    front_close_ranges[front_mask] = 1.8
    ftg_close_steer = _run_case(front_close_ranges, None, white_line_mode=False)

    same_sign_steer = 0.35 if ftg_close_steer >= 0.0 else -0.35
    steer_single_close = _run_case(
        front_close_ranges,
        {"valid": True, "steer_rad": same_sign_steer, "lat_err_m": 0.2, "mode": "SINGLE_RIGHT", "bev_vis": None},
        white_line_mode=True,
    )
    assert steer_single_close == pytest.approx(ftg_close_steer, abs=1e-6)

    # Case 3: BOTH_LINES on open road is NOT suppressed and blends toward BEV steer
    steer_both = _run_case(
        open_ranges,
        {"valid": True, "steer_rad": 0.35, "lat_err_m": 0.2, "mode": "BOTH_LINES", "bev_vis": None},
        white_line_mode=True,
    )
    assert steer_both != pytest.approx(ftg_steer, abs=1e-3)
