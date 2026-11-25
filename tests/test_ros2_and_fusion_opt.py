import math
import sys
import types
from typing import Optional

import numpy as np
import pytest

import ros2_online_race_node as ros2_node_mod
from core_racing_brain import ControlOutput, CoreRacingBrain
from fusion_and_controller import SensorFusionAndController
from perception_tracker import LidarRivalTracker
from track_and_physics import AckermannVehicle, RaceTrack


class _RecordingBrainNoYaw:
    """Fake brain without yaw_rate_rad_s parameter to verify inspect.signature guard."""

    def __init__(self):
        self.calls = []
        self.detector = types.SimpleNamespace(model_path="dummy.onnx", active_provider="CPU")

    def compute_lidar_camera_control(
        self,
        ranges,
        angle_min,
        angle_max,
        current_speed_mps,
        camera_frame_bgr=None,
        opponent_rel_xy=None,
    ):
        self.calls.append(
            {
                "ranges": np.asarray(ranges, dtype=np.float32).copy(),
                "angle_min": float(angle_min),
                "angle_max": float(angle_max),
                "current_speed_mps": float(current_speed_mps),
                "opponent_rel_xy": opponent_rel_xy,
            }
        )
        return ControlOutput(
            steering_rad=0.14,
            steering_norm=0.31,
            target_speed_mps=3.4,
            throttle_norm=0.45,
            brake_norm=0.0,
            ttc_sec=4.0,
            min_front_dist_m=5.0,
            emergency_brake=False,
            in_recovery=False,
            status_text="OK",
            detections=[],
        )

    def close(self):
        pass


class _RecordingBrainWithYaw(_RecordingBrainNoYaw):
    """Fake brain that accepts yaw_rate_rad_s and dt."""

    def compute_lidar_camera_control(
        self,
        ranges,
        angle_min,
        angle_max,
        current_speed_mps,
        camera_frame_bgr=None,
        opponent_rel_xy=None,
        yaw_rate_rad_s=0.0,
        dt=None,
    ):
        out = super().compute_lidar_camera_control(
            ranges=ranges,
            angle_min=angle_min,
            angle_max=angle_max,
            current_speed_mps=current_speed_mps,
            camera_frame_bgr=camera_frame_bgr,
            opponent_rel_xy=opponent_rel_xy,
        )
        self.calls[-1]["yaw_rate_rad_s"] = float(yaw_rate_rad_s)
        self.calls[-1]["dt"] = dt
        return out


def _make_corridor_scan_with_rival(
    num_rays: int = 270,
    car_x: Optional[float] = 2.8,
    car_y: float = -0.35,
    car_half_w: float = 0.16,
):
    angles = np.linspace(-math.radians(135.0), math.radians(135.0), num_rays, dtype=np.float32)
    ranges = np.full(num_rays, 10.0, dtype=np.float32)
    side_mask = np.abs(angles) >= math.radians(18.0)
    ranges[side_mask] = np.clip(1.2 / np.abs(np.sin(angles[side_mask])), 0.45, 8.5)
    if car_x is not None:
        a_lo = math.atan2(car_y - car_half_w, car_x)
        a_hi = math.atan2(car_y + car_half_w, car_x)
        car_mask = (angles >= a_lo) & (angles <= a_hi)
        ranges[car_mask] = car_x / np.cos(angles[car_mask])
    return ranges, angles


def _install_mock_ros2_msgs(monkeypatch):
    """Installs minimal ROS 2 message stubs into sys.modules without requiring rclpy."""

    class _Float32:
        def __init__(self):
            self.data = 0.0

    class _Header:
        def __init__(self):
            self.stamp = None
            self.frame_id = ""

    class _Drive:
        def __init__(self):
            self.steering_angle = 0.0
            self.speed = 0.0

    class _AckermannDriveStamped:
        def __init__(self):
            self.header = _Header()
            self.drive = _Drive()

    class _LaserScan:
        pass

    class _Image:
        pass

    class _Imu:
        pass

    class _Point:
        pass

    class _Odometry:
        pass

    stub_modules = {
        "std_msgs": types.ModuleType("std_msgs"),
        "std_msgs.msg": types.SimpleNamespace(Float32=_Float32),
        "sensor_msgs": types.ModuleType("sensor_msgs"),
        "sensor_msgs.msg": types.SimpleNamespace(LaserScan=_LaserScan, Image=_Image, Imu=_Imu),
        "geometry_msgs": types.ModuleType("geometry_msgs"),
        "geometry_msgs.msg": types.SimpleNamespace(Point=_Point),
        "nav_msgs": types.ModuleType("nav_msgs"),
        "nav_msgs.msg": types.SimpleNamespace(Odometry=_Odometry),
        "ackermann_msgs": types.ModuleType("ackermann_msgs"),
        "ackermann_msgs.msg": types.SimpleNamespace(AckermannDriveStamped=_AckermannDriveStamped),
    }
    for name, mod in stub_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)


class _DummyLogger:
    def __init__(self):
        self.infos = []
        self.warnings = []

    def info(self, msg):
        self.infos.append(str(msg))

    def warning(self, msg):
        self.warnings.append(str(msg))


class _DummyPublisher:
    def __init__(self, msg_type, topic):
        self.msg_type = msg_type
        self.topic = topic
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


class _DummyClock:
    def now(self):
        return types.SimpleNamespace(to_msg=lambda: types.SimpleNamespace(sec=0, nanosec=0))


class _DummyRos2NodeBase:
    def __init__(self, node_name):
        self.node_name = node_name
        self.subscriptions = {}
        self.publishers = {}
        self.timers = []
        self._logger = _DummyLogger()
        self._clock = _DummyClock()

    def create_subscription(self, msg_type, topic, callback, qos):
        self.subscriptions[topic] = callback
        return callback

    def create_publisher(self, msg_type, topic, qos):
        pub = _DummyPublisher(msg_type, topic)
        self.publishers[topic] = pub
        return pub

    def create_timer(self, period_sec, callback):
        timer = types.SimpleNamespace(period_sec=float(period_sec), callback=callback)
        self.timers.append(timer)
        return timer

    def get_logger(self):
        return self._logger

    def get_clock(self):
        return self._clock

    def destroy_node(self):
        return True


def test_deadman_watchdog_active_trips_above_030s_and_recovers():
    brain = _RecordingBrainNoYaw()
    handler = ros2_node_mod.OnlineRaceHandler(mode="f1tenth", brain=brain, now=100.0)
    ranges = np.full(270, 6.0, dtype=np.float32)
    a_min, a_max = -math.radians(135.0), math.radians(135.0)

    assert handler.watchdog_timeout_sec == pytest.approx(0.30, abs=1e-9)
    assert handler.watchdog_tripped is False

    # Valid scan arrives at t=100.0 -> active, normal non-zero control
    ctrl_ok = handler.process_lidar_scan(
        ranges=ranges,
        angle_min=a_min,
        angle_max=a_max,
        current_speed_mps=2.5,
        now=100.0,
        dt=0.02,
    )
    assert handler._last_scan_monotonic == pytest.approx(100.0, abs=1e-9)
    assert handler.watchdog_tripped is False
    assert ctrl_ok.steering_rad == pytest.approx(0.14)
    assert ctrl_ok.target_speed_mps == pytest.approx(3.4)
    assert ctrl_ok.throttle_norm == pytest.approx(0.45)

    # Elapsed <= 0.30s (at t=100.15 and exact boundary t=100.30) -> stays active
    assert handler.check_watchdog(now=100.15) is False
    assert handler.enforce_watchdog(now=100.30) is None
    assert handler.watchdog_tripped is False

    # Elapsed > 0.30s (at t=100.305) -> trips and commands safe zero steer + zero speed/throttle
    assert handler.check_watchdog(now=100.305) is True
    assert handler.watchdog_tripped is True
    safe_ctrl = handler.enforce_watchdog(now=100.35)
    assert safe_ctrl is not None
    assert safe_ctrl.steering_rad == 0.0
    assert safe_ctrl.steering_norm == 0.0
    assert safe_ctrl.target_speed_mps == 0.0
    assert safe_ctrl.throttle_norm == 0.0
    assert safe_ctrl.brake_norm == 1.0
    assert safe_ctrl.emergency_brake is True

    # Fresh valid scan arrives at t=100.50 -> clean recovery
    ctrl_rec = handler.process_lidar_scan(
        ranges=ranges,
        angle_min=a_min,
        angle_max=a_max,
        current_speed_mps=0.5,
        now=100.50,
        dt=0.02,
    )
    assert handler.watchdog_tripped is False
    assert handler._last_scan_monotonic == pytest.approx(100.50, abs=1e-9)
    assert ctrl_rec.target_speed_mps == pytest.approx(3.4)
    assert ctrl_rec.throttle_norm == pytest.approx(0.45)


def test_deadman_watchdog_rejects_invalid_scans_until_timeout():
    brain = _RecordingBrainNoYaw()
    handler = ros2_node_mod.OnlineRaceHandler(mode="autodrive", brain=brain, now=50.0)
    valid_ranges = np.full(270, 5.0, dtype=np.float32)
    a_min, a_max = -math.radians(135.0), math.radians(135.0)

    handler.process_lidar_scan(valid_ranges, a_min, a_max, current_speed_mps=2.0, now=50.0)
    assert handler._last_scan_monotonic == pytest.approx(50.0)
    assert len(brain.calls) == 1

    # All-NaN scan at t=50.10 does NOT refresh _last_scan_monotonic and commands safe hold
    bad_nan = np.full(270, np.nan, dtype=np.float32)
    ctrl_bad1 = handler.process_lidar_scan(bad_nan, a_min, a_max, current_speed_mps=2.0, now=50.10)
    assert handler._last_scan_monotonic == pytest.approx(50.0)
    assert handler.watchdog_tripped is False
    assert ctrl_bad1.target_speed_mps == 0.0
    assert ctrl_bad1.throttle_norm == 0.0
    assert ctrl_bad1.steering_rad == 0.0
    assert len(brain.calls) == 1

    # Short invalid scan at t=50.35 -> elapsed > 0.30s -> watchdog trips
    ctrl_bad2 = handler.process_lidar_scan(
        np.array([1.0, 2.0, 3.0], dtype=np.float32),
        a_min,
        a_max,
        current_speed_mps=2.0,
        now=50.35,
    )
    assert handler._last_scan_monotonic == pytest.approx(50.0)
    assert handler.watchdog_tripped is True
    assert ctrl_bad2.target_speed_mps == 0.0
    assert ctrl_bad2.steering_rad == 0.0

    # Valid scan resumes at t=50.45 -> recovers
    ctrl_resume = handler.process_lidar_scan(valid_ranges, a_min, a_max, current_speed_mps=1.0, now=50.45)
    assert handler.watchdog_tripped is False
    assert handler._last_scan_monotonic == pytest.approx(50.45)
    assert ctrl_resume.target_speed_mps == pytest.approx(3.4)
    assert len(brain.calls) == 2


def test_universal_ros2_node_watchdog_timer_and_recovery(monkeypatch):
    _install_mock_ros2_msgs(monkeypatch)
    fake_now = [10.0]
    monkeypatch.setattr(ros2_node_mod.time, "monotonic", lambda: fake_now[0])
    monkeypatch.setattr(ros2_node_mod, "CoreRacingBrain", lambda **_kw: _RecordingBrainWithYaw())

    NodeCls = ros2_node_mod.create_ros2_node_class(_DummyRos2NodeBase, qos_profile_sensor=10)

    # 1. AutoDRIVE mode: timer publishes 0 steer & 0 throttle on >0.30s timeout and recovers
    node_ad = NodeCls(mode="autodrive", model_path="dummy.onnx", max_speed=6.5)
    try:
        assert len(node_ad.timers) == 1
        assert node_ad.timers[0].period_sec == pytest.approx(0.05)

        imu_msg = types.SimpleNamespace(
            angular_velocity=types.SimpleNamespace(z=0.35),
            linear_acceleration=types.SimpleNamespace(y=1.1),
        )
        node_ad._on_autodrive_imu(imu_msg)
        assert node_ad.yaw_rate_rad_s == pytest.approx(0.35)
        assert node_ad.yaw_rate_rads == pytest.approx(0.35)

        scan_msg = types.SimpleNamespace(
            ranges=np.full(270, 5.0, dtype=np.float32),
            angle_min=-math.radians(135.0),
            angle_max=math.radians(135.0),
        )
        node_ad._on_lidar_scan(scan_msg)
        assert node_ad.watchdog_tripped is False
        assert node_ad.publishers["/autodrive/roboracer_1/steering_command"].messages[-1].data == pytest.approx(0.31)
        assert node_ad.publishers["/autodrive/roboracer_1/throttle_command"].messages[-1].data == pytest.approx(0.45)

        # Within <= 0.30s timer tick keeps running without tripping
        fake_now[0] = 10.30
        node_ad._on_watchdog_timer()
        assert node_ad.watchdog_tripped is False

        # Beyond 0.30s timer tick trips and publishes safe zero steer + throttle
        fake_now[0] = 10.32
        node_ad._on_watchdog_timer()
        assert node_ad.watchdog_tripped is True
        assert node_ad.publishers["/autodrive/roboracer_1/steering_command"].messages[-1].data == 0.0
        assert node_ad.publishers["/autodrive/roboracer_1/throttle_command"].messages[-1].data == 0.0

        # Fresh scan recovers cleanly
        fake_now[0] = 10.40
        node_ad._on_lidar_scan(scan_msg)
        assert node_ad.watchdog_tripped is False
        assert node_ad.publishers["/autodrive/roboracer_1/throttle_command"].messages[-1].data == pytest.approx(0.45)
    finally:
        node_ad.destroy_node()

    # 2. F1TENTH mode: timer publishes 0 steering_angle & 0 speed on timeout and recovers
    fake_now[0] = 20.0
    node_f1 = NodeCls(mode="f1tenth", model_path="dummy.onnx", max_speed=6.5)
    try:
        scan_msg = types.SimpleNamespace(
            ranges=np.full(270, 5.0, dtype=np.float32),
            angle_min=-math.radians(135.0),
            angle_max=math.radians(135.0),
        )
        node_f1._on_lidar_scan(scan_msg)
        assert node_f1.publishers["/drive"].messages[-1].drive.speed == pytest.approx(3.4)

        fake_now[0] = 20.33
        node_f1._on_watchdog_timer()
        assert node_f1.watchdog_tripped is True
        last_drive = node_f1.publishers["/drive"].messages[-1].drive
        assert last_drive.steering_angle == 0.0
        assert last_drive.speed == 0.0

        fake_now[0] = 20.40
        node_f1._on_lidar_scan(scan_msg)
        assert node_f1.watchdog_tripped is False
        assert node_f1.publishers["/drive"].messages[-1].drive.speed == pytest.approx(3.4)
    finally:
        node_f1.destroy_node()


def test_lidar_rival_tracker_fallback_when_oracle_absent():
    brain = _RecordingBrainWithYaw()
    handler = ros2_node_mod.OnlineRaceHandler(mode="f1tenth", brain=brain, now=1.0)
    assert isinstance(handler.rival_tracker, LidarRivalTracker)

    ranges, angles = _make_corridor_scan_with_rival(car_x=2.8, car_y=-0.35, car_half_w=0.16)
    a_min, a_max = float(angles[0]), float(angles[-1])

    handler.update_imu(yaw_rate_rad_s=0.12, now=1.0)

    # Frame 1 (min_hits=2 -> unconfirmed yet)
    handler.process_lidar_scan(
        ranges=ranges,
        angle_min=a_min,
        angle_max=a_max,
        current_speed_mps=0.0,
        opponent_rel_xy=None,
        now=1.00,
        dt=0.02,
    )
    assert brain.calls[-1]["opponent_rel_xy"] is None
    assert brain.calls[-1]["yaw_rate_rad_s"] == pytest.approx(0.12)

    # Frame 2 & Frame 3 -> pure-LiDAR LidarRivalTracker fallback confirms rival cluster
    handler.process_lidar_scan(
        ranges=ranges,
        angle_min=a_min,
        angle_max=a_max,
        current_speed_mps=0.0,
        opponent_rel_xy=None,
        now=1.02,
        dt=0.02,
    )
    opp2 = brain.calls[-1]["opponent_rel_xy"]
    assert opp2 is not None
    assert opp2[0] == pytest.approx(2.8, abs=0.18)
    assert opp2[1] == pytest.approx(-0.35, abs=0.18)

    # When oracle opponent odometry IS present, oracle takes priority directly
    handler.process_lidar_scan(
        ranges=ranges,
        angle_min=a_min,
        angle_max=a_max,
        current_speed_mps=0.0,
        opponent_rel_xy=(1.55, 0.25),
        now=1.04,
        dt=0.02,
    )
    assert brain.calls[-1]["opponent_rel_xy"] == (1.55, 0.25)


def test_universal_node_f1tenth_rival_fallback_and_yaw_signature_guard(monkeypatch):
    _install_mock_ros2_msgs(monkeypatch)
    fake_now = [30.0]
    monkeypatch.setattr(ros2_node_mod.time, "monotonic", lambda: fake_now[0])

    # 1. Brain WITHOUT yaw_rate_rad_s parameter must never raise TypeError
    no_yaw_brain = _RecordingBrainNoYaw()
    monkeypatch.setattr(ros2_node_mod, "CoreRacingBrain", lambda **_kw: no_yaw_brain)
    NodeCls = ros2_node_mod.create_ros2_node_class(_DummyRos2NodeBase, qos_profile_sensor=10)
    node = NodeCls(mode="f1tenth", model_path="dummy.onnx", max_speed=6.5)
    try:
        ego_odom = types.SimpleNamespace(
            twist=types.SimpleNamespace(
                twist=types.SimpleNamespace(
                    linear=types.SimpleNamespace(x=1.5, y=0.0),
                    angular=types.SimpleNamespace(z=0.28),
                )
            ),
            pose=types.SimpleNamespace(
                pose=types.SimpleNamespace(
                    position=types.SimpleNamespace(x=0.0, y=0.0),
                    orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                )
            ),
        )
        node._on_ego_odom(ego_odom)
        assert node.yaw_rate_rad_s == pytest.approx(0.28)
        assert node.current_speed_mps == pytest.approx(1.5)

        # No /opp_odom received -> _compute_opponent_rel_xy() is None -> falls back to LidarRivalTracker
        assert node._compute_opponent_rel_xy() is None
        ranges, angles = _make_corridor_scan_with_rival(car_x=3.0, car_y=0.25, car_half_w=0.15)
        scan_msg = types.SimpleNamespace(
            ranges=ranges,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
        )
        node._on_lidar_scan(scan_msg)
        fake_now[0] = 30.02
        node._on_lidar_scan(scan_msg)
        opp_est = no_yaw_brain.calls[-1]["opponent_rel_xy"]
        assert opp_est is not None
        assert opp_est[0] == pytest.approx(3.0, abs=0.20)
        assert opp_est[1] == pytest.approx(0.25, abs=0.20)
        assert "yaw_rate_rad_s" not in no_yaw_brain.calls[-1]
    finally:
        node.destroy_node()


def test_f1tenth_rival_tracker_fallback_with_real_core_racing_brain():
    brain = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    try:
        handler = ros2_node_mod.OnlineRaceHandler(mode="f1tenth", brain=brain, now=0.0)
        ranges, angles = _make_corridor_scan_with_rival(car_x=1.8, car_y=0.08, car_half_w=0.16)
        a_min, a_max = float(angles[0]), float(angles[-1])

        ctrl = None
        for step in range(3):
            ctrl = handler.process_lidar_scan(
                ranges=ranges,
                angle_min=a_min,
                angle_max=a_max,
                current_speed_mps=2.4,
                opponent_rel_xy=None,
                now=0.02 * step,
                dt=0.02,
            )

        assert handler.last_opponent_rel_xy is not None
        assert handler.last_opponent_rel_xy[0] == pytest.approx(1.8, abs=0.20)
        assert handler.last_opponent_rel_xy[1] == pytest.approx(0.08, abs=0.20)
        assert ctrl is not None
        assert abs(ctrl.steering_rad) > 0.05
        assert ctrl.emergency_brake is False
    finally:
        brain.close()


def test_ftg_modular_refactor_helpers_and_straight_corridor_parity():
    ctl = SensorFusionAndController()
    for helper_name in (
        "_preprocess_ftg_scan",
        "_compute_corridor_bias",
        "_mask_disparity_and_safety_bubble",
        "_plan_ftg_overtake",
        "_select_best_ftg_gap_and_steer",
        "_apply_two_lane_fusion",
        "_filter_and_slew_steer",
        "_compute_ftg_target_speed",
    ):
        helper = getattr(ctl, helper_name)
        assert callable(helper)
        assert helper.__doc__ and len(helper.__doc__.strip()) > 0

    angles = ctl.relative_angles
    ranges = np.full(len(angles), 7.5, dtype=np.float32)
    ranges[np.abs(angles) >= math.radians(25.0)] = 1.4

    steer, speed, gap_start, gap_end, smoothed, meta = ctl.compute_follow_the_gap(
        ranges, vehicle_speed=3.5, dt=0.02
    )
    assert steer == pytest.approx(0.002277362704275278, abs=1e-7)
    assert speed == pytest.approx(5.267826876426369, abs=1e-7)
    assert int(gap_start) == 70
    assert int(gap_end) == 199
    assert float(np.min(smoothed)) == pytest.approx(1.4, abs=1e-4)
    assert meta["is_on_track"] is True
    assert meta["is_approaching_curve"] is False
    assert meta["passable_width_m"] == pytest.approx(9.53369222248243, abs=1e-6)


def test_ftg_modular_refactor_sharp_curve_parity():
    ctl_left = SensorFusionAndController()
    angles = ctl_left.relative_angles
    ranges_left = np.full(len(angles), 1.3, dtype=np.float32)
    ranges_left[(angles >= math.radians(22.0)) & (angles <= math.radians(65.0))] = 5.5

    steer_l, speed_l, gap_s_l, gap_e_l, _, meta_l = ctl_left.compute_follow_the_gap(
        ranges_left, vehicle_speed=4.2, dt=0.02
    )
    assert steer_l == pytest.approx(0.3630284844148206, abs=1e-7)
    assert speed_l == pytest.approx(1.6158855726880668, abs=1e-7)
    assert int(gap_s_l) == 70
    assert int(gap_e_l) == 199
    assert meta_l["is_approaching_curve"] is True
    assert meta_l["d_left_m"] > meta_l["d_right_m"]

    # Symmetric sharp right curve produces mirrored steering magnitude
    ctl_right = SensorFusionAndController()
    ranges_right = np.full(len(angles), 1.3, dtype=np.float32)
    ranges_right[(angles <= -math.radians(22.0)) & (angles >= -math.radians(65.0))] = 5.5

    steer_r, speed_r, _, _, _, meta_r = ctl_right.compute_follow_the_gap(
        ranges_right, vehicle_speed=4.2, dt=0.02
    )
    assert steer_r < -0.30
    assert speed_r == pytest.approx(speed_l, abs=1e-3)
    assert meta_r["d_right_m"] > meta_r["d_left_m"]


def test_ftg_modular_refactor_obstacle_bubble_and_disparity_parity():
    ctl = SensorFusionAndController()
    angles = ctl.relative_angles
    ranges = np.full(len(angles), 6.0, dtype=np.float32)
    ranges[(angles >= math.radians(2.0)) & (angles <= math.radians(14.0))] = 0.72

    steer, speed, gap_start, gap_end, smoothed, meta = ctl.compute_follow_the_gap(
        ranges, vehicle_speed=3.0, dt=0.02
    )
    assert steer == pytest.approx(0.3630284844148206, abs=1e-7)
    assert speed == pytest.approx(1.6158855726880668, abs=1e-7)
    assert int(gap_start) == 173
    assert int(gap_end) == 199
    assert float(np.min(smoothed)) == pytest.approx(0.05, abs=1e-5)
    assert meta["passable_width_m"] == pytest.approx(1.6222975227929064, abs=1e-6)
    # Bubble + disparity must zero/depress the obstacle rays around +8 deg
    obs_center_idx = int(np.argmin(np.abs(angles - math.radians(8.0))))
    assert float(smoothed[obs_center_idx]) == pytest.approx(0.05, abs=1e-5)


def test_ftg_modular_refactor_two_lane_bias_and_multi_step_slew_parity():
    trk = RaceTrack(is_two_lane=True)
    veh = AckermannVehicle(x=6.0, y=2.55, heading=0.0)
    ctl = SensorFusionAndController()
    angles = ctl.relative_angles
    ranges = np.full(len(angles), 6.0, dtype=np.float32)

    steer, speed, gap_start, gap_end, _, meta = ctl.compute_follow_the_gap(
        ranges, vehicle_speed=3.0, vehicle=veh, track=trk, obstacles=[], dt=0.02
    )
    assert steer == pytest.approx(-0.1057032931613638, abs=1e-7)
    assert speed == pytest.approx(5.267826876426369, abs=1e-7)
    assert int(gap_start) == 70
    assert int(gap_end) == 199
    assert meta["lat_err_m"] == pytest.approx(0.34999878095662657, abs=1e-5)
    assert meta["two_lane_has_blocker"] is False

    # Warm multi-step slew-rate limiting checks:
    # 1) Standard 1.0x slew cap when front is open (>= 3.2m, overtake_active=False)
    ctl_seq = SensorFusionAndController()
    r_straight = np.full(len(angles), 7.0, dtype=np.float32)
    s0, _, _, _, _, _ = ctl_seq.compute_follow_the_gap(r_straight, vehicle_speed=3.0, dt=0.02)
    assert ctl_seq._has_prev_steer is True

    r_curve_open_front = np.full(len(angles), 1.3, dtype=np.float32)
    r_curve_open_front[(angles >= -math.radians(11.0)) & (angles <= math.radians(11.0))] = 3.5
    r_curve_open_front[(angles >= math.radians(22.0)) & (angles <= math.radians(65.0))] = 6.0
    s1, _, _, _, _, _ = ctl_seq.compute_follow_the_gap(r_curve_open_front, vehicle_speed=3.0, dt=0.02)
    assert s1 > math.radians(2.0)
    assert abs(s1 - s0) <= (ctl_seq.max_steer_rate_rad_s * 0.02 + 1e-6)

    # 2) 1.65x overtake/evasion slew cap when front obstruction < 3.2m
    ctl_ov = SensorFusionAndController()
    s0_ov, _, _, _, _, _ = ctl_ov.compute_follow_the_gap(r_straight, vehicle_speed=3.0, dt=0.02)
    r_turn_close = np.full(len(angles), 1.3, dtype=np.float32)
    r_turn_close[(angles >= math.radians(22.0)) & (angles <= math.radians(65.0))] = 5.5
    s1_ov, _, _, _, _, _ = ctl_ov.compute_follow_the_gap(r_turn_close, vehicle_speed=3.0, dt=0.02)
    assert abs(s1_ov - s0_ov) <= (ctl_ov.max_steer_rate_rad_s * 1.65 * 0.02 + 1e-6)


def test_is_valid_lidar_scan_and_stale_opp_odom_fallback(monkeypatch):
    assert ros2_node_mod.is_valid_lidar_scan(None) is False
    assert ros2_node_mod.is_valid_lidar_scan([]) is False
    assert ros2_node_mod.is_valid_lidar_scan(np.ones(9, dtype=np.float32)) is False
    assert ros2_node_mod.is_valid_lidar_scan(np.full(270, np.nan, dtype=np.float32)) is False
    assert ros2_node_mod.is_valid_lidar_scan(np.full(270, np.inf, dtype=np.float32)) is False
    assert ros2_node_mod.is_valid_lidar_scan(np.zeros(270, dtype=np.float32)) is False
    assert ros2_node_mod.is_valid_lidar_scan(np.full(270, 3.0), angle_min=1.0, angle_max=1.0) is False
    assert ros2_node_mod.is_valid_lidar_scan(np.full(270, 3.0), angle_min=-2.35, angle_max=2.35) is True

    _install_mock_ros2_msgs(monkeypatch)
    fake_now = [40.0]
    monkeypatch.setattr(ros2_node_mod.time, "monotonic", lambda: fake_now[0])
    spy_brain = _RecordingBrainWithYaw()
    monkeypatch.setattr(ros2_node_mod, "CoreRacingBrain", lambda **_kw: spy_brain)
    NodeCls = ros2_node_mod.create_ros2_node_class(_DummyRos2NodeBase, qos_profile_sensor=10)
    node = NodeCls(mode="f1tenth", model_path="dummy.onnx", max_speed=6.5)
    try:
        ranges, angles = _make_corridor_scan_with_rival(car_x=2.5, car_y=0.20, car_half_w=0.15)
        scan_msg = types.SimpleNamespace(
            ranges=ranges, angle_min=float(angles[0]), angle_max=float(angles[-1])
        )
        # Fresh oracle /opp_odom is used while <= 1.0s old
        opp_msg = types.SimpleNamespace(
            pose=types.SimpleNamespace(
                pose=types.SimpleNamespace(position=types.SimpleNamespace(x=1.2, y=-0.4))
            )
        )
        node._on_opp_odom(opp_msg)
        node._on_lidar_scan(scan_msg)
        assert spy_brain.calls[-1]["opponent_rel_xy"] == pytest.approx((1.2, -0.4))

        # When oracle /opp_odom expires (> 1.0s), node falls back cleanly to LidarRivalTracker
        fake_now[0] = 41.20
        node._on_lidar_scan(scan_msg)
        fake_now[0] = 41.22
        node._on_lidar_scan(scan_msg)
        opp_fb = spy_brain.calls[-1]["opponent_rel_xy"]
        assert opp_fb is not None
        assert opp_fb[0] == pytest.approx(2.5, abs=0.20)
        assert opp_fb[1] == pytest.approx(0.20, abs=0.20)
    finally:
        node.destroy_node()
