import base64
import gzip
import json
import math
import socket
import struct
import sys
import threading
import time
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

import autodrive_direct_bridge as ad_bridge
import donkey_online_client as donkey_mod
import f1tenth_gym_runner as f1_runner
import ros2_online_race_node as ros2_mod
from core_racing_brain import ControlOutput
from slam_mapper import OccupancyGridMapper
from track_and_physics import LiDAR2D, RaceTrack


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_jpeg_b64() -> str:
    img = np.full((32, 48, 3), 60, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _make_gzip_lidar_b64(ranges) -> str:
    txt = "\n".join(f"{float(r):.3f}" for r in ranges)
    return base64.b64encode(gzip.compress(txt.encode("utf-8"))).decode("ascii")


def _install_ros2_stubs(monkeypatch, with_qos_profile: bool = True, with_parameter: bool = True):
    class _Float32:
        def __init__(self):
            self.data = 0.0

    class _Int32:
        def __init__(self):
            self.data = 0

    class _Empty:
        pass

    stub_modules = {
        "std_msgs": types.ModuleType("std_msgs"),
        "std_msgs.msg": types.SimpleNamespace(Float32=_Float32, Int32=_Int32),
        "sensor_msgs": types.ModuleType("sensor_msgs"),
        "sensor_msgs.msg": types.SimpleNamespace(LaserScan=_Empty, Image=_Empty, Imu=_Empty),
        "geometry_msgs": types.ModuleType("geometry_msgs"),
        "geometry_msgs.msg": types.SimpleNamespace(Point=_Empty),
        "nav_msgs": types.ModuleType("nav_msgs"),
        "nav_msgs.msg": types.SimpleNamespace(Odometry=_Empty),
        "ackermann_msgs": types.ModuleType("ackermann_msgs"),
        "ackermann_msgs.msg": types.SimpleNamespace(AckermannDriveStamped=_Empty),
    }

    if with_parameter:
        class _ParamType:
            BOOL = "BOOL"

        class _Parameter:
            Type = _ParamType

            def __init__(self, name, ptype, value):
                self.name = name
                self.type = ptype
                self.value = value

        stub_modules["rclpy"] = types.ModuleType("rclpy")
        stub_modules["rclpy.parameter"] = types.SimpleNamespace(Parameter=_Parameter)

    if with_qos_profile:
        class _QoSProfile:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        stub_modules["rclpy.qos"] = types.SimpleNamespace(
            QoSProfile=_QoSProfile,
            ReliabilityPolicy=types.SimpleNamespace(BEST_EFFORT="BEST_EFFORT", RELIABLE="RELIABLE"),
            HistoryPolicy=types.SimpleNamespace(KEEP_LAST="KEEP_LAST"),
            DurabilityPolicy=types.SimpleNamespace(VOLATILE="VOLATILE"),
        )

    for name, mod in stub_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)


def test_ros2_use_sim_time_override_clock_fn_dt_and_qos(monkeypatch):
    _install_ros2_stubs(monkeypatch, with_qos_profile=True, with_parameter=True)

    brain_calls = []

    class _SpyBrain:
        def __init__(self, **_kw):
            self.detector = types.SimpleNamespace(model_path="m.onnx", active_provider="CPU")
            self.reset_calls = []

        def reset_launch_grace(self, seconds=2.2):
            self.reset_calls.append(seconds)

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
            brain_calls.append({"dt": dt, "speed": current_speed_mps, "yaw_rate": yaw_rate_rad_s})
            return ControlOutput(
                steering_rad=0.1,
                steering_norm=0.2,
                target_speed_mps=3.0,
                throttle_norm=0.4,
                brake_norm=0.0,
                ttc_sec=4.0,
                min_front_dist_m=5.0,
                emergency_brake=False,
                in_recovery=False,
                status_text="OK",
            )

        def close(self):
            pass

    monkeypatch.setattr(ros2_mod, "CoreRacingBrain", _SpyBrain)

    sim_ns = [0]

    class _MockNode:
        def __init__(self, _name):
            # Simulate rclpy Node pre-declaring use_sim_time=False
            self.params = {"use_sim_time": False}
            self.set_params_calls = []
            self.subs = {}
            self.sub_qos = {}
            self.pubs = {}
            self.timers = []

        def has_parameter(self, name):
            return name in self.params

        def declare_parameter(self, name, value):
            self.params[name] = value

        def set_parameters(self, params):
            self.set_params_calls.append(params)
            for p in params:
                self.params[p.name] = p.value

        def get_parameter(self, name):
            return types.SimpleNamespace(value=self.params.get(name))

        def get_clock(self):
            return types.SimpleNamespace(
                now=lambda: types.SimpleNamespace(nanoseconds=sim_ns[0])
            )

        def create_subscription(self, _msg_type, topic, cb, qos):
            self.subs[topic] = cb
            self.sub_qos[topic] = qos
            return cb

        def create_publisher(self, _msg_type, topic, _qos):
            pub = types.SimpleNamespace(messages=[], publish=lambda m: pub.messages.append(m))
            self.pubs[topic] = pub
            return pub

        def create_timer(self, period, cb):
            self.timers.append((period, cb))
            return (period, cb)

        def get_logger(self):
            return types.SimpleNamespace(info=lambda _m: None, warning=lambda _m: None)

        def destroy_node(self):
            return True

    NodeCls = ros2_mod.create_ros2_node_class(_MockNode, qos_profile_sensor=10)
    node = NodeCls(mode="autodrive", model_path="m.onnx", max_speed=6.5, use_sim_time=True)
    try:
        assert node.use_sim_time is True
        assert node.params["use_sim_time"] is True
        assert len(node.set_params_calls) == 1

        # BEST_EFFORT + depth=1 QoS applied to streaming topics
        lidar_qos = node.sub_qos["/autodrive/roboracer_1/lidar"]
        assert lidar_qos.kwargs["reliability"] == "BEST_EFFORT"
        assert lidar_qos.kwargs["depth"] == 1

        # Before /clock ticks (nanoseconds == 0), clock_fn must guard against 0.0
        assert node._current_time_sec() > 0.0
        assert node.check_watchdog() is False

        # Once /clock ticks, sim clock takes over cleanly and header.stamp delta forwards dt
        sim_ns[0] = 1_000_000_000  # 1.0s
        scan1 = types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=1, nanosec=0)),
            ranges=np.full(270, 5.0, dtype=np.float32),
            angle_min=-2.35,
            angle_max=2.35,
        )
        node._on_lidar_scan(scan1)
        assert brain_calls[-1]["dt"] == pytest.approx(0.02, abs=1e-6)

        sim_ns[0] = 1_040_000_000  # 1.04s
        scan2 = types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=1, nanosec=40_000_000)),
            ranges=np.full(270, 5.0, dtype=np.float32),
            angle_min=-2.35,
            angle_max=2.35,
        )
        node._on_lidar_scan(scan2)
        assert brain_calls[-1]["dt"] == pytest.approx(0.04, abs=1e-6)

        # Watchdog uses sim clock now (>0.30s in sim time trips it)
        sim_ns[0] = 1_400_000_000  # 1.40s (0.36s after scan2)
        assert node.check_watchdog() is True

        # Collision count increment triggers launch grace nudge
        col_msg = types.SimpleNamespace(data=1)
        node.subs["/autodrive/roboracer_1/collision_count"](col_msg)
        assert len(node.brain.reset_calls) == 1
    finally:
        node.destroy_node()


def test_ros2_autodrive_negative_throttle_braking_signed_reverse_and_lap_crossing(monkeypatch):
    _install_ros2_stubs(monkeypatch, with_qos_profile=False, with_parameter=False)

    ctrl_brake = ControlOutput(
        steering_rad=0.0,
        steering_norm=0.0,
        target_speed_mps=0.0,
        throttle_norm=0.0,
        brake_norm=0.75,
        ttc_sec=0.2,
        min_front_dist_m=0.5,
        emergency_brake=True,
        in_recovery=False,
        status_text="BRAKE",
    )
    assert ros2_mod.map_autodrive_throttle(ctrl_brake, current_speed_mps=3.5) == pytest.approx(-0.75)
    assert ros2_mod.map_autodrive_throttle(ctrl_brake, current_speed_mps=0.0) == pytest.approx(0.0)

    class _MinimalNode:
        def __init__(self, _name):
            self.subs = {}
            self.pubs = {}
            self.timers = []

        def create_subscription(self, _t, topic, cb, _q):
            self.subs[topic] = cb
            return cb

        def create_publisher(self, _t, topic, _q):
            pub = types.SimpleNamespace(messages=[], publish=lambda m: pub.messages.append(m))
            self.pubs[topic] = pub
            return pub

        def create_timer(self, p, cb):
            self.timers.append((p, cb))
            return (p, cb)

        def get_logger(self):
            return types.SimpleNamespace(info=lambda _m: None, warning=lambda _m: None)

        def destroy_node(self):
            return True

    NodeCls = ros2_mod.create_ros2_node_class(_MinimalNode, qos_profile_sensor=10)

    # 1. AutoDRIVE active negative throttle when moving
    node_ad = NodeCls(mode="autodrive", model_path="models/best_detector.onnx", max_speed=6.5)
    try:
        node_ad.current_speed_mps = 4.0
        node_ad._publish_control(ctrl_brake)
        assert node_ad.pubs["/autodrive/roboracer_1/throttle_command"].messages[-1].data < -0.5

        # Ordered segment-crossing lap detection on IPS loop
        fake_t = [10.0]
        monkeypatch.setattr(ros2_mod.time, "monotonic", lambda: fake_t[0])
        pts = [(0.0, 0.0), (2.0, 0.0), (5.0, 0.0), (5.0, 4.0), (0.0, 4.0), (-1.5, 0.0), (1.0, 0.0)]
        for idx, (px, py) in enumerate(pts):
            fake_t[0] = 10.0 + idx * 2.0
            node_ad._on_autodrive_ips(types.SimpleNamespace(x=px, y=py))
        assert node_ad.lap_count == 1
    finally:
        node_ad.destroy_node()

    # 2. F1TENTH signed reverse speed
    node_f1 = NodeCls(mode="f1tenth", model_path="models/best_detector.onnx", max_speed=6.5)
    try:
        rev_odom = types.SimpleNamespace(
            twist=types.SimpleNamespace(
                twist=types.SimpleNamespace(
                    linear=types.SimpleNamespace(x=-1.8, y=0.4),
                    angular=types.SimpleNamespace(z=0.0),
                )
            ),
            pose=types.SimpleNamespace(
                pose=types.SimpleNamespace(
                    position=types.SimpleNamespace(x=0.0, y=0.0),
                    orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                )
            ),
        )
        node_f1._on_ego_odom(rev_odom)
        assert node_f1.current_speed_mps == pytest.approx(-math.hypot(1.8, 0.4), abs=1e-6)
    finally:
        node_f1.destroy_node()


def test_autodrive_direct_bridge_watchdog_no_fake_lidar_ratelimit_and_race_phase(monkeypatch):
    # 1. Server mode: rate-limit before JPEG/GZIP decode, no fake 10m LiDAR, lat_accel damping, --race-phase
    decode_calls = {"img": 0, "lidar": 0}
    orig_img = ad_bridge.decode_base64_image
    orig_lid = ad_bridge.decode_autodrive_gzip_lidar

    def _spy_img(data):
        decode_calls["img"] += 1
        return orig_img(data)

    def _spy_lid(data, max_range=10.0):
        decode_calls["lidar"] += 1
        return orig_lid(data, max_range=max_range)

    monkeypatch.setattr(ad_bridge, "decode_base64_image", _spy_img)
    monkeypatch.setattr(ad_bridge, "decode_autodrive_gzip_lidar", _spy_lid)

    srv = ad_bridge.AutoDriveUnityBridgeServer(
        host="127.0.0.1", port=0, max_speed=6.5, compute_hz=10.0, race_phase="qualification"
    )
    try:
        assert srv.brain.v_max_mps == pytest.approx(5.2)
        assert srv.brain.max_lidar_range_m == pytest.approx(srv.max_range_m)

        # Missing LiDAR must trigger safe-stop, NEVER synthesize 10m open LiDAR
        cmd_missing = srv._process_bridge_event(
            {
                "V1 Front Camera Image": _make_jpeg_b64(),
                "V1 Linear Velocity": "2.5 0.0 0.0",
            }
        )
        assert srv.last_ctrl is not None and srv.last_ctrl.emergency_brake is True
        assert float(cmd_missing["V1 Throttle"]) < 0.0

        # Valid frame decodes once, then immediate second frame skips JPEG/GZIP decode via rate limit
        payload_ok = {
            "V1 Front Camera Image": _make_jpeg_b64(),
            "V1 LIDAR Range Array": _make_gzip_lidar_b64([5.0] * 1080),
            "V1 Linear Velocity": "3.0 0.0 0.0",
            "V1 Linear Acceleration": "0.0 8.0 0.0",
            "V1 Position": "0.0 0.0 0.0",
        }
        fake_t = [100.0]
        monkeypatch.setattr(ad_bridge.time, "monotonic", lambda: fake_t[0])
        decode_calls["img"] = 0
        decode_calls["lidar"] = 0
        srv._last_compute_ts = 0.0
        srv._process_bridge_event(payload_ok)
        assert decode_calls["img"] == 1
        assert decode_calls["lidar"] == 1
        assert srv.last_telemetry["lat_accel_mps2"] == pytest.approx(8.0)

        fake_t[0] = 100.02
        srv._process_bridge_event(payload_ok)
        assert decode_calls["img"] == 1
        assert decode_calls["lidar"] == 1
    finally:
        srv.stop()

    # 2. Direct client bridge: separate _last_lidar_ts + watchdog timeout emits safe-stop (no fake 10m)
    bridge = ad_bridge.AutoDriveDirectBridge(max_speed=6.5, race_phase="time_attack")
    try:
        assert bridge.brain.v_max_mps == pytest.approx(6.5)
        assert bridge.watchdog.timeout_sec == pytest.approx(0.30)
        emitted = []
        bridge.sio = types.SimpleNamespace(
            connected=True,
            emit=lambda evt, data: emitted.append((evt, data)),
        )
        # Camera alone should NOT fake 10m open LiDAR
        bridge._on_camera(_make_jpeg_b64())
        assert bridge._last_lidar_ts is None
        bridge._process_latest()
        assert bridge.last_ctrl is not None and bridge.last_ctrl.emergency_brake is True
        assert emitted and emitted[0][0] == "control_command"

        # Valid LiDAR sets _last_lidar_ts, then >0.30s silence trips watchdog safe-stop
        bridge._on_lidar({"lidar_range_array": [4.5] * 1080})
        assert bridge._last_lidar_ts is not None
        bridge._last_lidar_ts = time.monotonic() - 0.50
        bridge.watchdog._last_scan_monotonic = time.monotonic() - 0.50
        bridge._last_compute_ts = 0.0
        emitted.clear()
        bridge._process_latest()
        assert bridge.last_ctrl.emergency_brake is True
        assert emitted and emitted[0][0] == "control_command"
    finally:
        bridge.stop()


def test_donkey_client_reconnect_bounded_buffer_fastpath_and_safe_stop(monkeypatch):
    client = donkey_mod.DonkeyOnlineRaceClient(show_hud=False, no_viewer=True)
    try:
        sent = []
        client.send_json = lambda p: sent.append(p)
        client.in_scene = True
        client.scene_loaded = True
        client._config_sent = True

        # 1. Immediate safe-stop return on extreme CTE (> 8.0m) without running brain control
        called_brain = []
        client.brain.compute_donkey_control = lambda **_kw: called_brain.append(True)
        ctrl_rst = client.handle_packet({"msg_type": "telemetry", "cte": 9.5, "speed": 2.0, "image": ""})
        assert ctrl_rst is not None and ctrl_rst.emergency_brake is True
        assert any(p.get("msg_type") == "reset_car" for p in sent)
        assert any(p.get("msg_type") == "control" and float(p.get("brake", 0.0)) == 1.0 for p in sent)
        assert called_brain == []

        # 2. Immediate safe-stop return on dual camera + LiDAR decode failure
        sent.clear()
        ctrl_bad = client.handle_packet({"msg_type": "telemetry", "cte": 0.0, "speed": 2.0, "image": "bad!!", "lidar": None})
        assert ctrl_bad is not None and ctrl_bad.emergency_brake is True
        assert any(p.get("msg_type") == "control" and float(p.get("brake", 0.0)) == 1.0 for p in sent)
        assert called_brain == []

        # 3. 2 MB buffer cap & fast-path JSON vs Turkish-locale fallback
        oversized = bytearray(b"x" * (2 * 1024 * 1024 + 500) + b'\n{"msg_type":"telemetry","speed":2,50}\n')
        pkts = client._extract_packets_from_buffer(oversized)
        assert len(oversized) <= client._MAX_RECV_BUFFER_BYTES
        assert pkts and pkts[-1]["speed"] == pytest.approx(2.5)

        # 4. Exponential-backoff reconnect resets session state and calls reset_launch_grace
        grace_calls = []
        client.brain.reset_launch_grace = lambda: grace_calls.append(True)
        client.running = True
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(2)
        port = srv_sock.getsockname()[1]
        client.host = "127.0.0.1"
        client.port = port
        try:
            accepted = []

            def _accept_once():
                c, _ = srv_sock.accept()
                accepted.append(c)

            t = threading.Thread(target=_accept_once, daemon=True)
            t.start()
            ok = client._attempt_reconnect(max_attempts=2, base_delay_sec=0.05)
            t.join(timeout=2.0)
            assert ok is True
            assert client.scene_loaded is False
            assert client._config_sent is False
            assert grace_calls == [True]
            assert client.sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
            for c in accepted:
                c.close()
        finally:
            srv_sock.close()
    finally:
        client.close()


def test_f1tenth_runner_multi_rival_masking_and_sensor_only_mapper():
    angles = np.linspace(-math.radians(135.0), math.radians(135.0), 270, dtype=np.float32)
    scan = np.full(270, 6.0, dtype=np.float32)
    # Two rivals: one front-left (+45 deg) and one behind-right (-115 deg, outside old > -0.25 check)
    rivals = [(2.0, 2.0), (-1.2, -2.5)]
    masked = f1_runner._mask_rivals_in_scan(scan, angles, rivals, half_width_m=0.45, max_dist_m=8.0)
    ang_r1 = math.atan2(2.0, 2.0)
    ang_r2 = math.atan2(-2.5, -1.2)
    idx1 = int(np.argmin(np.abs(angles - ang_r1)))
    idx2 = int(np.argmin(np.abs(angles - ang_r2)))
    assert np.isnan(masked[idx1])
    assert np.isnan(masked[idx2])

    # _create_slam_mapper must not peek at track.occupancy_map
    fake_unwrapped = types.SimpleNamespace(
        track=types.SimpleNamespace(
            spec=types.SimpleNamespace(resolution=0.05, origin=(-999.0, -999.0)),
            occupancy_map=np.zeros((10, 10), dtype=np.uint8),
        )
    )
    mapper = f1_runner._create_slam_mapper(fake_unwrapped, 5.0, 6.0)
    assert mapper.origin_xy == pytest.approx((-75.0, -74.0))
    assert mapper.width_m == pytest.approx(160.0)

    # Per-waypoint half-width extraction returns (centerline, half_width_m, left_hw, right_hw)
    track = RaceTrack()
    lidar = LiDAR2D()
    grid = OccupancyGridMapper(resolution_m=0.10, width_m=40.0, height_m=40.0, origin_xy=(-5.0, -5.0))
    for i in range(len(track.cl_arr)):
        px, py = float(track.cl_arr[i, 0]), float(track.cl_arr[i, 1])
        hdg = math.atan2(float(track.tangents[i, 1]), float(track.tangents[i, 0]))
        r, _, _ = lidar.scan(px, py, hdg, track, [])
        grid.update_scan(px, py, hdg, r, lidar.relative_angles, max_range_m=lidar.max_range)
    cl, hw, l_hw, r_hw = f1_runner._extract_closed_centerline_and_widths(track.cl_arr, grid, max_points=100)
    assert len(cl) == len(l_hw) == len(r_hw)
    assert 0.80 <= hw <= 2.50


def test_docker_entrypoints_and_cli_hardening_invariants():
    # 1. No hardcoded /home/taha in entrypoints; --max-speed forwarded in donkey branch
    for sh_rel in ("autodrive_devkit.sh", "online_competitions/docker/autodrive_devkit.sh"):
        sh_text = (REPO_ROOT / sh_rel).read_text(encoding="utf-8")
        assert "/home/taha" not in sh_text
        assert "${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" in sh_text
    root_sh = (REPO_ROOT / "autodrive_devkit.sh").read_text(encoding="utf-8")
    assert '--max-speed "${MAX_SPEED_MPS}"' in root_sh

    # 2. requirements-docker.txt pins numpy<2.0 + headless opencv + onnxruntime-gpu
    req_docker = (REPO_ROOT / "requirements-docker.txt").read_text(encoding="utf-8")
    assert "numpy>=1.26.0,<2.0" in req_docker
    assert "opencv-python-headless" in req_docker
    assert "onnxruntime-gpu" in req_docker

    # 3. Dockerfiles remove apt python3-numpy & eventlet, guard LD_LIBRARY_PATH, set USER + HEALTHCHECK
    for df_name in ("Dockerfile", "Dockerfile.autodrive"):
        df_text = (REPO_ROOT / df_name).read_text(encoding="utf-8")
        assert "python3-numpy" not in df_text
        assert "eventlet" not in df_text
        assert "${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" in df_text
        assert "USER autodrive" in df_text
        assert "HEALTHCHECK " in df_text
        assert "requirements-docker.txt" in df_text

    # 4. .dockerignore excludes recursive __pycache__ and .py[cod]
    di_text = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "**/__pycache__/" in di_text
    assert "**/*.py[cod]" in di_text

    # 5. Compose files include init: true and stop_grace_period: 5s
    for cf_name in ("docker-compose.yml", "docker-compose.autodrive.yml"):
        doc = yaml.safe_load((REPO_ROOT / cf_name).read_text(encoding="utf-8"))
        for svc_name, svc in doc["services"].items():
            assert svc.get("init") is True, f"{cf_name}:{svc_name} missing init: true"
            assert svc.get("stop_grace_period") == "5s", f"{cf_name}:{svc_name} missing stop_grace_period: 5s"

    # 6. CLI flags aligned across online_competitions/*
    ad_node = (REPO_ROOT / "online_competitions" / "autodrive_roboracer_node.py").read_text(encoding="utf-8")
    f1_node = (REPO_ROOT / "online_competitions" / "f1tenth_gym_node.py").read_text(encoding="utf-8")
    dk_node = (REPO_ROOT / "online_competitions" / "donkeycar_tcp_client.py").read_text(encoding="utf-8")
    for flag in ("--race-phase", "--use-sim-time", "--record-telemetry"):
        assert flag in ad_node
        assert flag in f1_node
    for flag in ("--steering-sign", "--record-telemetry"):
        assert flag in dk_node
