import math
import os
import time
import types
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

import ros2_online_race_node as ros2_node_mod
from core_racing_brain import CoreRacingBrain, VisualDetection


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_p0_1_dockerfiles_have_required_modules_headless_cv2_and_no_bashrc():
    dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    autodrive_df_text = (REPO_ROOT / "Dockerfile.autodrive").read_text(encoding="utf-8")

    required_copies = [
        "sim_to_real_harness.py",
        "telemetry_recorder.py",
        "orchestrator.py",
        "competition_env.py",
        "headless_eval.py",
        "visual_eval_suite.py",
        "slam_mapper.py",
        "f1tenth_gym_runner.py",
        "online_competitions/",
    ]
    for label, text in (("Dockerfile", dockerfile_text), ("Dockerfile.autodrive", autodrive_df_text)):
        for rel in required_copies:
            assert rel in text, f"{label} missing COPY for {rel}"
        assert "opencv-python-headless" in text, f"{label} must use opencv-python-headless"
        non_comment_lines = [
            ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")
        ]
        assert not any(".bashrc" in ln for ln in non_comment_lines), (
            f"{label} must never modify ~/.bashrc in executable instructions"
        )
        assert not any(
            ln.endswith("opencv-python") or "opencv-python " in ln for ln in non_comment_lines
        ), f"{label} must not install GUI opencv-python"
        assert 'ENTRYPOINT ["/home/autodrive_devkit/autodrive_devkit.sh"]' in text

    assert "FROM autodriveecosystem/autodrive_roboracer_api" in autodrive_df_text

    dockerignore_text = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert ".venv/" in dockerignore_text
    assert "AutoDRIVESimWin/" in dockerignore_text
    assert "DonkeySimWin/" in dockerignore_text


def test_p0_2_compose_files_valid_nvidia_gpu_schema_no_legacy_keys():
    for fname in ("docker-compose.yml", "docker-compose.autodrive.yml"):
        raw = (REPO_ROOT / fname).read_text(encoding="utf-8")
        assert "gpus:" not in raw, f"{fname} must not contain invalid 'gpus:' key"
        doc = yaml.safe_load(raw)
        assert isinstance(doc, dict)
        assert "version" not in doc, f"{fname} must omit obsolete top-level 'version:' key"
        services = doc["services"]
        assert len(services) >= 2
        for svc_name, svc in services.items():
            devices = (
                svc.get("deploy", {})
                .get("resources", {})
                .get("reservations", {})
                .get("devices", [])
            )
            assert any(
                d.get("driver") == "nvidia"
                and str(d.get("count")) == "all"
                and "gpu" in (d.get("capabilities") or [])
                for d in devices
            ), f"{fname} service '{svc_name}' missing standard NVIDIA GPU reservation"


def test_p0_4_compute_donkey_control_async_nonblocking_and_graceful_stale_decay():
    brain = CoreRacingBrain(async_inference=True)
    try:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[85:, 30] = 255
        frame[85:, 130] = 255
        lidar = [6.0] * 180

        orig_infer = brain.detector.infer
        sign_det = VisualDetection(
            x1=50,
            y1=30,
            x2=80,
            y2=65,
            conf=0.90,
            cls_id=8,
            cls_name="sign_priority",
            theta_min=-0.1,
            theta_max=0.1,
            theta_center=0.0,
            est_dist_m=2.5,
        )

        def slow_infer(_img):
            time.sleep(0.14)
            return [sign_det]

        brain.detector.infer = slow_infer
        try:
            # Prime async worker (first call waits up to 0.35s for warmup)
            first = brain.compute_donkey_control(frame, current_speed=2.5, lidar_ranges=lidar, dt=0.02)
            assert first is not None

            t0 = time.perf_counter()
            for _ in range(12):
                out = brain.compute_donkey_control(frame, current_speed=2.8, lidar_ranges=lidar, dt=0.02)
                assert out.target_speed_mps > 0.0
            elapsed = time.perf_counter() - t0
            # 12 sequential synchronous inferences would take >= 1.68s; async must finish well under 0.30s
            limit_s = 0.80 if os.environ.get("CI") else 0.30
            assert elapsed < limit_s, f"compute_donkey_control blocked synchronously ({elapsed:.3f}s, limit {limit_s:.2f}s)"
        finally:
            brain.detector.infer = orig_infer

        # Verify 1.5s graceful confidence decay on stale worker before hard reset
        brain._async_primed = True
        brain._last_fresh_tracked_detections = [sign_det]
        brain._last_tracked_detections = [sign_det]

        brain._async_worker.latest_with_seq = lambda max_age_sec=None: (
            None,
            brain._stale_after_sec + 0.60,
            99,
        )
        dets_mid, fresh_mid, _ = brain._run_camera_perception_and_bev(frame)
        assert fresh_mid is False
        assert len(dets_mid) == 1
        expected_mid_conf = round(0.90 * (1.0 - 0.60 / 1.5), 4)
        assert dets_mid[0].conf == pytest.approx(expected_mid_conf, abs=1e-3)
        assert brain._last_tracked_detections

        # Past stale_decay_sec (1.5s) -> clears stale detections & resets tracker
        brain._async_worker.latest_with_seq = lambda max_age_sec=None: (
            None,
            brain._stale_after_sec + 1.60,
            99,
        )
        dets_end, fresh_end, _ = brain._run_camera_perception_and_bev(frame)
        assert fresh_end is False
        assert dets_end == []
        assert brain._last_tracked_detections == []
    finally:
        brain.close()


def test_p1_1_autodrive_phases_dual_namespace_collision_topic_and_use_sim_time(monkeypatch):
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
    for name, mod in stub_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    class _FakeBaseNode:
        def __init__(self, _node_name):
            self.subs = {}
            self.pubs = {}
            self.params = {}
            self.timers = []
            self.warnings = []
            self.infos = []

        def has_parameter(self, name):
            return name in self.params

        def declare_parameter(self, name, value):
            self.params[name] = value

        def get_parameter(self, name):
            return types.SimpleNamespace(value=self.params.get(name))

        def create_subscription(self, _msg_type, topic, callback, _qos):
            self.subs[topic] = callback
            return (topic, callback)

        def create_publisher(self, _msg_type, topic, _qos):
            pub = types.SimpleNamespace(topic=topic, publish=lambda _m: None)
            self.pubs[topic] = pub
            return pub

        def create_timer(self, period, cb):
            self.timers.append((period, cb))
            return (period, cb)

        def get_logger(self):
            return types.SimpleNamespace(
                info=self.infos.append,
                warning=self.warnings.append,
            )

        def destroy_node(self):
            return True

    NodeCls = ros2_node_mod.create_ros2_node_class(_FakeBaseNode, qos_profile_sensor=10)

    qual_node = NodeCls(
        mode="autodrive",
        model_path="models/best_detector.onnx",
        max_speed=6.5,
        cls_model_path="models/best_sign_cls.onnx",
        race_phase="qualification",
        autodrive_ns="f1tenth_1",
        use_sim_time=True,
    )
    try:
        assert qual_node.race_phase == "qualification"
        assert qual_node.autodrive_ns == "f1tenth_1"
        assert qual_node.use_sim_time is True
        assert qual_node.params["use_sim_time"] is True
        assert qual_node.brain.throttle_max == pytest.approx(0.48)
        assert qual_node.brain.safety_margin_m == pytest.approx(0.14)
        assert qual_node.brain.v_max_mps == pytest.approx(5.2)

        assert "/autodrive/f1tenth_1/lidar" in qual_node.subs
        assert "/autodrive/f1tenth_1/front_camera" in qual_node.subs
        assert "/autodrive/f1tenth_1/imu" in qual_node.subs
        assert "/autodrive/f1tenth_1/ips" in qual_node.subs
        assert "/autodrive/f1tenth_1/speed" in qual_node.subs
        assert "/autodrive/f1tenth_1/collision_count" in qual_node.subs
        assert "/autodrive/f1tenth_1/steering_command" in qual_node.pubs
        assert "/autodrive/f1tenth_1/throttle_command" in qual_node.pubs

        col_msg = _Int32()
        col_msg.data = 2
        qual_node.subs["/autodrive/f1tenth_1/collision_count"](col_msg)
        assert qual_node.collision_count == 2
        assert any("Carpisma" in w for w in qual_node.warnings)
    finally:
        qual_node.destroy_node()

    ta_node = NodeCls(
        mode="autodrive",
        model_path="models/best_detector.onnx",
        max_speed=6.5,
        cls_model_path="models/best_sign_cls.onnx",
        race_phase="time_attack",
        autodrive_ns="roboracer_1",
        use_sim_time=False,
    )
    try:
        assert ta_node.race_phase == "time_attack"
        assert ta_node.autodrive_ns == "roboracer_1"
        assert ta_node.use_sim_time is False
        assert ta_node.brain.throttle_max == pytest.approx(0.85)
        assert ta_node.brain.safety_margin_m == pytest.approx(0.08)
        assert ta_node.brain.v_max_mps == pytest.approx(6.5)
        assert "/autodrive/roboracer_1/collision_count" in ta_node.subs
    finally:
        ta_node.destroy_node()

    for sh_rel in ("autodrive_devkit.sh", "online_competitions/docker/autodrive_devkit.sh"):
        sh_text = (REPO_ROOT / sh_rel).read_text(encoding="utf-8")
        assert "--race-phase" in sh_text
        assert "--autodrive-ns" in sh_text
        assert "--use-sim-time" in sh_text
