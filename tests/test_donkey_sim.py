import json

import cv2
import numpy as np

from core_racing_brain import ControlOutput
from donkey_online_client import DonkeyOnlineRaceClient


def test_build_control_packet_clamps_and_formats():
    packet = DonkeyOnlineRaceClient.build_control_packet(2.0, -0.2, 0.5)
    assert packet["msg_type"] == "control"
    assert packet["steering"] == "1.0000"
    assert packet["throttle"] == "-0.2000"
    assert packet["brake"] == "0.5000"
    assert set(json.loads(json.dumps(packet))) == {"msg_type", "steering", "throttle", "brake"}


def test_decode_tcp_camera_frame():
    image = np.zeros((16, 24, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    import base64

    encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
    frame = DonkeyOnlineRaceClient.decode_base64_image(encoded)
    assert frame is not None
    assert frame.shape == (16, 24, 3)


def test_parse_tcp_lidar_ranges():
    raw = [{"d": 1.5, "rx": 0.0}, {"d": 2.5, "rx": 90.0}]
    ranges = DonkeyOnlineRaceClient._parse_lidar_ranges(raw, max_range=10.0)
    assert ranges is not None
    assert len(ranges) == 90
    assert ranges[45] == 1.5
    assert ranges[0] == 2.5
    assert ranges[1] == 10.0


def test_command_bridge_accepts_control_output():
    import autodrive_direct_bridge as bridge

    ctrl = ControlOutput(
        steering_rad=0.1,
        steering_norm=0.25,
        target_speed_mps=3.0,
        throttle_norm=0.75,
        brake_norm=0.0,
        ttc_sec=10.0,
        min_front_dist_m=5.0,
        emergency_brake=False,
        in_recovery=False,
        status_text="TEST",
    )
    payload = bridge.build_command_payload(ctrl)
    assert payload[bridge.STEER_TOPIC] == "0.2500"
    assert payload[bridge.THROTTLE_TOPIC] == "0.7500"


def test_send_json_omits_trailing_newline_for_unity():
    sent = []

    class FakeSock:
        def sendall(self, data: bytes):
            sent.append(data.decode("utf-8"))

    client = DonkeyOnlineRaceClient.__new__(DonkeyOnlineRaceClient)
    client.sock = FakeSock()
    client.running = True
    client.send_json({"msg_type": "control", "throttle": "0.5000"})

    assert len(sent) == 1
    assert sent[0].startswith("{")
    assert sent[0].endswith("}")
    assert "\n" not in sent[0]


def test_manual_scene_mode_and_launch_grace_prevent_reverse_stall():
    import numpy as np
    from core_racing_brain import CoreRacingBrain

    client = DonkeyOnlineRaceClient.__new__(DonkeyOnlineRaceClient)
    client.scene_name = "manual"
    client.scene_loaded = False
    client.scene_requested = False
    client.in_scene = False
    client._config_sent = False
    client.racer_name = "test"
    sent_types = []
    client.send_json = lambda p: sent_types.append(p.get("msg_type"))
    client.brain = type("B", (), {"reset_launch_grace": lambda self=None: None})()

    client.handle_packet({"msg_type": "protocol_version", "version": "2"})
    client.handle_packet({"msg_type": "scene_names", "scene_names": ["roboracingleague_1", "warren"]})
    assert "load_scene" not in sent_types

    brain = CoreRacingBrain(async_inference=False)
    brain.reset_launch_grace(2.2)
    frame = np.zeros((160, 320, 3), dtype=np.uint8)
    ctrl = brain.compute_donkey_control(frame_bgr=frame, current_speed=0.0, cte=0.0, lidar_ranges=[6.0] * 90)
    assert ctrl.in_recovery is False
    assert ctrl.throttle_norm >= 0.45
    assert ctrl.brake_norm == 0.0

    # Hiz hedefinin ustundeyken fren sırasında gaz tamamen sifir olmali
    ctrl_brake = brain.compute_donkey_control(frame_bgr=frame, current_speed=8.0, cte=0.0, lidar_ranges=[6.0] * 90)
    assert ctrl_brake.brake_norm > 0.0
    assert ctrl_brake.throttle_norm == 0.0
    brain.close()


def test_donkey_client_init_sets_cfg_gt_boxes_and_close():
    import base64

    client = DonkeyOnlineRaceClient(show_hud=False)
    try:
        client.viewer.enabled = False
        assert isinstance(client.cfg, dict)
        assert "camera" in client.cfg

        sent_packets = []
        client.send_json = lambda p: sent_packets.append(p)
        client.in_scene = True
        client.scene_loaded = True
        client._config_sent = True

        image = np.zeros((160, 320, 3), dtype=np.uint8)
        ok, buffer = cv2.imencode(".jpg", image)
        assert ok
        encoded = base64.b64encode(buffer.tobytes()).decode("ascii")

        # gt_boxes present: regression check for self.cfg["camera"] lookup
        ctrl = client.handle_packet(
            {
                "msg_type": "telemetry",
                "image": encoded,
                "speed": 1.0,
                "cte": 0.0,
                "hit": "none",
                "lidar": [6.0] * 90,
                "gt_boxes": [[120, 40, 160, 100, 4, 1.5]],
            }
        )
        assert ctrl is not None
        assert any(d.cls_id == 4 and d.x1 == 120 for d in ctrl.detections)
        assert any(p.get("msg_type") == "control" for p in sent_packets)
    finally:
        orig_brain_close = client.brain.close
        brain_closed = []

        def tracked_close():
            brain_closed.append(True)
            orig_brain_close()

        client.brain.close = tracked_close
        client.close()
        assert brain_closed == [True]


def test_compute_donkey_control_temporal_tracker_and_conf_fallback(monkeypatch):
    from core_racing_brain import CoreRacingBrain, VisualDetection

    brain = CoreRacingBrain(async_inference=False)
    try:
        brain.reset_launch_grace(2.2)
        frame = np.zeros((160, 320, 3), dtype=np.uint8)

        high_det = VisualDetection(
            x1=130, y1=50, x2=190, y2=110, conf=0.82, cls_id=5, cls_name="sign_crosswalk",
            theta_min=-0.1, theta_max=0.1, theta_center=0.0, est_dist_m=2.0,
        )
        low_det = VisualDetection(
            x1=20, y1=50, x2=60, y2=100, conf=0.38, cls_id=2, cls_name="traffic_cone",
            theta_min=0.3, theta_max=0.4, theta_center=0.35, est_dist_m=3.0,
        )

        # Frame 1: tracker min_hits=2 returns [], so fallback keeps only conf >= 0.45
        monkeypatch.setattr(brain.detector, "infer", lambda _img: [high_det, low_det])
        ctrl1 = brain.compute_donkey_control(
            frame_bgr=frame, current_speed=1.0, cte=0.0, lidar_ranges=[6.0] * 90, dt=0.05
        )
        assert [d.cls_id for d in ctrl1.detections] == [5]

        # Frame 2: repeated low_det reaches min_hits=2 in TemporalDetectionTracker
        monkeypatch.setattr(brain.detector, "infer", lambda _img: [low_det])
        ctrl2 = brain.compute_donkey_control(
            frame_bgr=frame, current_speed=1.0, cte=0.0, lidar_ranges=[6.0] * 90, dt=0.05
        )
        assert len(ctrl2.detections) == 1
        assert ctrl2.detections[0].cls_id == 2
        assert ctrl2.detections[0].cls_name == "traffic_cone"
    finally:
        brain.close()
