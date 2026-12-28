"""Strict import-isolation & smoke tests across all modular racing arenas."""

import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np


def _run_import_probe(stmt: str, forbidden: list[str]) -> list[str]:
    code = (
        f"{stmt}\n"
        "import sys\n"
        f"bad = [m for m in {forbidden!r} if m in sys.modules]\n"
        "print('BAD:' + ','.join(bad))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("BAD:"):
            raw = line[4:].strip()
            return [x for x in raw.split(",") if x]
    raise AssertionError(f"Probe did not report BAD line. stdout={proc.stdout!r} stderr={proc.stderr!r}")


def test_open_track_arena_strict_isolation() -> None:
    forbidden = [
        "onnxruntime",
        "core_racing_brain",
        "control_modules.city_router",
        "control_modules.mpcc_controller",
        "control_modules.sqp_mpcc_controller",
        "control_modules.map_controller",
        "donkey_online_client",
        "slam_mapper",
    ]
    bad = _run_import_probe("from arenas.open_track import OpenTrackBlindBrain", forbidden)
    assert bad == [], f"OpenTrackBlindBrain leaked forbidden modules: {bad}"


def test_donkey_arena_strict_isolation() -> None:
    forbidden = [
        "onnxruntime",
        "core_racing_brain",
        "control_modules.city_router",
        "control_modules.mpcc_controller",
        "control_modules.sqp_mpcc_controller",
        "control_modules.map_controller",
        "control_modules.four_state_dare_lqr",
        "slam_mapper",
    ]
    bad = _run_import_probe("from arenas.donkey import DonkeyBrain", forbidden)
    assert bad == [], f"DonkeyBrain leaked forbidden modules: {bad}"


def test_f1tenth_ros2_node_strict_isolation() -> None:
    forbidden = [
        "cv2",
        "onnxruntime",
        "core_racing_brain",
        "control_modules.city_router",
        "perception_modules.bev_lane_tracker",
        "donkey_online_client",
    ]
    bad = _run_import_probe("from arenas.f1tenth.ros2_node import F1TenthROS2Node", forbidden)
    assert bad == [], f"F1TenthROS2Node leaked forbidden modules: {bad}"


def test_f1tenth_ros2_node_step_from_messages() -> None:
    from arenas.f1tenth.ros2_node import F1TenthROS2Node

    node = F1TenthROS2Node(scan_duration_sec=0.025)
    scan = SimpleNamespace(
        ranges=[5.0] * 180,
        angle_min=-math.radians(135.0),
        angle_max=math.radians(135.0),
        angle_increment=math.radians(270.0) / 179.0,
        scan_time=0.0,
        header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)),
    )
    odom = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            )
        ),
        twist=SimpleNamespace(
            twist=SimpleNamespace(
                linear=SimpleNamespace(x=2.5, y=0.0, z=0.0),
                angular=SimpleNamespace(x=0.0, y=0.0, z=0.02),
            )
        ),
    )
    imu = SimpleNamespace(angular_velocity=SimpleNamespace(x=0.0, y=0.0, z=0.03))
    ctrl = node.step_from_messages(scan, odom_msg=odom, imu_msg=imu, dt=0.02)
    assert math.isfinite(ctrl.steering_rad)
    assert math.isfinite(ctrl.target_speed_mps)
    drive = node.build_drive_dict(ctrl)
    assert "steering_angle" in drive and "speed" in drive
    assert node.steps == 1


def test_open_track_and_donkey_smoke() -> None:
    from arenas.donkey import DonkeyBrain
    from arenas.open_track import OpenTrackBlindBrain

    ot = OpenTrackBlindBrain()
    ranges = np.full(270, 8.0, dtype=np.float32)
    frame = np.full((360, 640, 3), 75, dtype=np.uint8)
    frame[220:, 140:155] = 240
    frame[220:, 485:500] = 240
    out = ot.compute_lidar_camera_control(
        ranges=ranges,
        angle_min=-math.radians(135.0),
        angle_max=math.radians(135.0),
        current_speed_mps=2.0,
        camera_frame_bgr=frame,
        dt=0.025,
        yaw_rate_rad_s=0.0,
    )
    assert math.isfinite(out.steering_rad)
    assert out.target_speed_mps > 0.0
    ot.close()

    dk = DonkeyBrain()
    dk_out = dk.compute_donkey_control(
        frame_bgr=frame,
        current_speed=2.0,
        cte=0.0,
        lidar_ranges=ranges.tolist(),
        dt=0.025,
    )
    assert math.isfinite(dk_out.steering_rad)
    assert dk_out.target_speed_mps > 0.0
    dk.close()


def test_urban_autonomy_brain_route_attachment_smoke() -> None:
    from arenas.urban import UrbanAutonomyBrain
    from control_modules.city_router import CityRoadGraph

    g = CityRoadGraph()
    g.add_node("A", 0.0, 0.0)
    g.add_node("B", 5.0, 0.0)
    g.add_edge("A", "B", speed_limit_mps=2.5)
    urban = UrbanAutonomyBrain(skip_warmup=True, async_inference=False)
    try:
        tracker = urban.set_city_route(g, "A", "B")
        assert tracker.node_path == ["A", "B"]
        ranges = np.full(270, 8.0, dtype=np.float32)
        out = urban.compute_lidar_camera_control(
            ranges=ranges,
            angle_min=-math.radians(135.0),
            angle_max=math.radians(135.0),
            current_speed_mps=1.5,
            camera_frame_bgr=None,
            dt=0.02,
            vehicle_pose=(0.5, 0.0, 0.0),
        )
        assert out.target_speed_mps <= 2.5 + 1e-3
    finally:
        urban.close()
