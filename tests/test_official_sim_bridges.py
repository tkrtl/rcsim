import base64
import gzip
import hashlib
import json
import os
import socket
import struct
import threading

import cv2
import numpy as np
import pytest

from autodrive_direct_bridge import (
    AutoDriveUnityBridgeServer,
    build_unity_bridge_command,
    decode_autodrive_gzip_lidar,
    parse_autodrive_bridge_packet,
)
from core_racing_brain import ControlOutput
from donkey_online_client import DonkeyOnlineRaceClient
from f1tenth_gym_runner import _nearest_rival_rel_xy, compute_pure_pursuit_control


def _jpeg_b64() -> str:
    img = np.full((120, 160, 3), 55, dtype=np.uint8)
    cv2.line(img, (80, 119), (80, 10), (245, 245, 245), 3)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _gzip_lidar_b64(ranges) -> str:
    text = "\n".join(f"{float(r):.4f}" for r in ranges)
    gz = gzip.compress(text.encode("utf-8"))
    return base64.b64encode(gz).decode("ascii")


def _ws_send_client_frame(sock: socket.socket, opcode: int, payload: bytes, fin: bool = True) -> None:
    mask_key = os.urandom(4)
    n = len(payload)
    b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
    hdr = bytearray([b0])
    if n < 126:
        hdr.append(0x80 | n)
    elif n < 65536:
        hdr.append(0x80 | 126)
        hdr.extend(struct.pack("!H", n))
    else:
        hdr.append(0x80 | 127)
        hdr.extend(struct.pack("!Q", n))
    hdr.extend(mask_key)
    masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    sock.sendall(bytes(hdr) + masked)


def _ws_recv_server_frame(sock: socket.socket):
    def _exact(sz: int) -> bytes:
        buf = bytearray()
        while len(buf) < sz:
            chunk = sock.recv(sz - len(buf))
            if not chunk:
                raise EOFError("WebSocket closed")
            buf.extend(chunk)
        return bytes(buf)

    hdr = _exact(2)
    opcode = hdr[0] & 0x0F
    length = hdr[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", _exact(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _exact(8))[0]
    data = _exact(length) if length > 0 else b""
    return opcode, data


def test_decode_autodrive_gzip_lidar_and_packet():
    raw_ranges = [3.5 + 0.001 * i for i in range(1080)]
    raw_ranges[0] = float("nan")
    raw_ranges[5] = -2.0
    b64_gz = _gzip_lidar_b64(raw_ranges)

    parsed = decode_autodrive_gzip_lidar(b64_gz, max_range=10.0)
    assert parsed is not None
    assert parsed.shape == (1080,)
    assert parsed[0] == pytest.approx(10.0)
    assert parsed[5] == pytest.approx(10.0)
    assert parsed[100] == pytest.approx(3.6, abs=1e-3)

    pkt = parse_autodrive_bridge_packet(
        {
            "V1 Front Camera Image": _jpeg_b64(),
            "V1 LIDAR Range Array": b64_gz,
            "V1 Linear Velocity": "2,50 -0,50 0.0",
            "V1 Position": "1,20 3,40 0,05",
            "V1 Lap Count": "2",
            "V1 Lap Time": "14,25",
            "V1 Collisions": "1",
        },
        max_range=10.0,
    )
    assert pkt["frame"] is not None and pkt["frame"].shape == (120, 160, 3)
    assert pkt["ranges"] is not None and len(pkt["ranges"]) == 1080
    assert pkt["speed_mps"] == pytest.approx(np.hypot(2.5, -0.5), abs=1e-3)
    assert pkt["position"][:2] == pytest.approx([1.2, 3.4], abs=1e-3)
    assert pkt["lap_count"] == 2
    assert pkt["lap_time"] == pytest.approx(14.25)
    assert pkt["collisions"] == 1


def test_build_unity_bridge_command_brake_mapping():
    ctrl = ControlOutput(
        steering_rad=0.2,
        steering_norm=1.4,
        target_speed_mps=0.0,
        throttle_norm=0.0,
        brake_norm=0.8,
        ttc_sec=0.15,
        min_front_dist_m=0.35,
        emergency_brake=True,
        in_recovery=False,
        status_text="TTC",
    )
    cmd = build_unity_bridge_command(ctrl, current_speed_mps=3.0, reset=False)
    assert set(cmd.keys()) == {"V1 Throttle", "V1 Steering", "V1 Reset"}
    assert float(cmd["V1 Steering"]) == pytest.approx(1.0)
    assert float(cmd["V1 Throttle"]) < 0.0
    assert cmd["V1 Reset"] == "False"


def test_autodrive_unity_websocket_bridge_roundtrip():
    server = AutoDriveUnityBridgeServer(host="127.0.0.1", port=0, show_hud=False)
    port = server.start_background(max_frames=1)
    try:
        sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        try:
            ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                f"GET /socket.io/?EIO=3&transport=websocket HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Upgrade: websocket\r\n"
                f"Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\n"
                f"Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
            sock.sendall(req)

            resp = b""
            while not resp.endswith(b"\r\n\r\n"):
                chunk = sock.recv(1)
                assert chunk, "Connection closed before HTTP 101 header end"
                resp += chunk
            expected_accept = base64.b64encode(
                hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
            ).decode("ascii")
            assert b"101 Switching Protocols" in resp
            assert expected_accept.encode("ascii") in resp

            op0, msg0 = _ws_recv_server_frame(sock)
            assert op0 == 0x1 and msg0.startswith(b"0{")
            op1, msg1 = _ws_recv_server_frame(sock)
            assert op1 == 0x1 and msg1 == b"40"

            # Engine.IO v3 ping/pong
            _ws_send_client_frame(sock, 0x1, b"2")
            op_pong, msg_pong = _ws_recv_server_frame(sock)
            assert op_pong == 0x1 and msg_pong == b"3"

            # Fragmented Bridge telemetry frame with 1080-beam gzip LiDAR + Base64 JPEG
            bridge_payload = {
                "V1 Throttle": "0.25",
                "V1 Steering": "0.0",
                "V1 Encoder Angles": "0.0 0.0",
                "V1 Position": "1.0 2.0 0.0",
                "V1 Orientation Quaternion": "0.0 0.0 0.0 1.0",
                "V1 Angular Velocity": "0.0 0.0 0.0",
                "V1 Linear Acceleration": "0.0 0.0 0.0",
                "V1 Linear Velocity": "2.2 0.0 0.0",
                "V1 LIDAR Scan Rate": "40.0",
                "V1 LIDAR Range Array": _gzip_lidar_b64([5.0] * 1080),
                "V1 Front Camera Image": _jpeg_b64(),
                "V1 Lap Count": "1",
                "V1 Lap Time": "4.5",
                "V1 Last Lap Time": "0.0",
                "V1 Best Lap Time": "0.0",
                "V1 Collisions": "0",
            }
            full_sio = ("42" + json.dumps(["Bridge", bridge_payload], separators=(",", ":"))).encode("utf-8")
            mid = len(full_sio) // 2
            _ws_send_client_frame(sock, 0x1, full_sio[:mid], fin=False)
            _ws_send_client_frame(sock, 0x0, full_sio[mid:], fin=True)

            op_cmd, raw_cmd = _ws_recv_server_frame(sock)
            assert op_cmd == 0x1
            txt = raw_cmd.decode("utf-8")
            assert txt.startswith("42")
            evt_name, cmd_data = json.loads(txt[2:])
            assert evt_name == "Bridge"
            assert set(cmd_data.keys()) == {"V1 Throttle", "V1 Steering", "V1 Reset"}
            assert -1.0 <= float(cmd_data["V1 Throttle"]) <= 1.0
            assert -1.0 <= float(cmd_data["V1 Steering"]) <= 1.0
            assert server.total_frames >= 1
        finally:
            sock.close()
    finally:
        server.stop()


def test_donkey_turkish_locale_and_unity_sign_inversion():
    broken = '{"msg_type":"telemetry","speed":2,75,"cte":-1,34,"wheel_1":-0,25,"pos_x":4,5e-1}'
    fixed = json.loads(DonkeyOnlineRaceClient._replace_float_notation(broken))
    assert fixed["speed"] == pytest.approx(2.75)
    assert fixed["cte"] == pytest.approx(-1.34)
    assert fixed["wheel_1"] == pytest.approx(-0.25)
    assert fixed["pos_x"] == pytest.approx(0.45)

    client = DonkeyOnlineRaceClient(show_hud=False, steering_sign="unity", no_viewer=True)
    try:
        sent = []
        client.send_json = lambda p: sent.append(p)
        client.in_scene = True
        client.scene_loaded = True
        client._config_sent = True

        seen_cte = []
        orig_compute = client.brain.compute_donkey_control

        def _spy_compute(*args, **kwargs):
            seen_cte.append(kwargs.get("cte"))
            out = orig_compute(*args, **kwargs)
            out.steering_norm = 0.42  # CoreRacingBrain Sol (+0.42)
            return out

        client.brain.compute_donkey_control = _spy_compute
        client.handle_packet(
            {
                "msg_type": "telemetry",
                "image": _jpeg_b64(),
                "speed": 1.5,
                "cte": 1.25,  # Unity'de +1.25 = pistin SAĞI
                "hit": "none",
                "lidar": [6.0] * 90,
            }
        )
        assert seen_cte[-1] == pytest.approx(-1.25)
        ctrl_pkts = [p for p in sent if p.get("msg_type") == "control"]
        assert ctrl_pkts and float(ctrl_pkts[-1]["steering"]) == pytest.approx(-0.42)

        client.handle_packet({"msg_type": "cross_start", "lap_time": 11.45})
        assert client.lap_count == 1
        assert client.best_lap_time == pytest.approx(11.45)
    finally:
        client.close()


def test_f1tenth_runner_helpers():
    xs = np.array([0.0, 2.0, 4.0, 6.0], dtype=np.float32)
    ys = np.array([0.0, 0.5, 1.0, 1.0], dtype=np.float32)
    vxs = np.array([4.0, 4.0, 4.0, 4.0], dtype=np.float32)
    steer, spd = compute_pure_pursuit_control(0.0, 0.0, 0.0, xs, ys, vxs)
    assert steer > 0.0
    assert 1.0 <= spd <= 5.0

    rel = _nearest_rival_rel_xy(1.0, 2.0, 0.0, np.array([1.0, 4.0]), np.array([2.0, 3.0]), ego_idx=0)
    assert rel is not None
    assert rel[0] == pytest.approx(3.0)
    assert rel[1] == pytest.approx(1.0)


def test_donkey_lane_vision_prefers_bev_over_checkered_start_line():
    from core_racing_brain import CoreRacingBrain

    # 1. 160x120 duz pist + start/finish dama tahtasi + golge lekesi + sag duvar
    img = np.full((120, 160, 3), 55, dtype=np.uint8)
    cv2.line(img, (10, 118), (58, 60), (245, 245, 245), 3)
    cv2.line(img, (150, 118), (102, 60), (245, 245, 245), 3)
    cv2.rectangle(img, (75, 72), (108, 112), (110, 110, 110), -1)
    for x in range(28, 132, 8):
        col = (240, 240, 240) if (x // 8) % 2 == 0 else (25, 25, 25)
        cv2.rectangle(img, (x, 82), (x + 7, 88), col, -1)
    cv2.rectangle(img, (135, 35), (159, 65), (220, 220, 220), -1)

    # 2. Yalnizca sol beyaz seride yapisik arac -> SAGA (< -0.10) donmeli
    hug_left = np.full((120, 160, 3), 55, dtype=np.uint8)
    cv2.line(hug_left, (46, 118), (62, 62), (245, 245, 245), 4)

    # 3. Sari orta cizgi sag tarafta (sola kaymis generated_track) -> guclu SAGA (< -0.35)
    drifted_left = np.full((120, 160, 3), 55, dtype=np.uint8)
    cv2.line(drifted_left, (138, 118), (112, 65), (0, 220, 240), 4)

    brain = CoreRacingBrain(async_inference=False)
    try:
        vis_steer, _sev, vis_conf = brain._extract_donkey_lane_vision(img, speed=1.5)
        assert vis_conf >= 0.75
        assert abs(vis_steer) < 0.25

        s_left, _sev2, c_left = brain._extract_donkey_lane_vision(hug_left, speed=1.5)
        assert c_left >= 0.75
        assert s_left < -0.10

        s_yel, _sev3, c_yel = brain._extract_donkey_lane_vision(drifted_left, speed=1.5)
        assert c_yel >= 0.75
        assert s_yel < -0.35
    finally:
        brain.close()
