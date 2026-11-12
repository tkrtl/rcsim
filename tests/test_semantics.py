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
