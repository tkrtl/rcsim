import base64
import gzip
import json
import math
import os
import socket
import struct
import time

import cv2
import numpy as np

from autodrive_direct_bridge import AutoDriveUnityBridgeServer
from scripts.export_unity_track_telemetry import (
    DEFAULT_OUT_DIR,
    build_unity_telemetry,
)


def _ws_send_masked_text(sock: socket.socket, text: str) -> None:
    payload = text.encode("utf-8")
    mask_key = os.urandom(4)
    header = bytearray([0x81])
    n = len(payload)
    if n < 126:
        header.append(0x80 | n)
    elif n < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", n))
    header.extend(mask_key)
    masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
    sock.sendall(bytes(header) + masked)


def _ws_recv_exact(sock: socket.socket, count: int, rx_buf: bytearray | None = None) -> bytes:
    buf = bytearray()
    if rx_buf is not None and len(rx_buf) > 0:
        take = min(count, len(rx_buf))
        buf.extend(rx_buf[:take])
        del rx_buf[:take]
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise ConnectionError("WebSocket closed early")
        buf.extend(chunk)
    return bytes(buf)


def _ws_recv_text(sock: socket.socket, rx_buf: bytearray | None = None) -> str:
    b1, b2 = _ws_recv_exact(sock, 2, rx_buf)
    masked = (b2 & 0x80) != 0
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", _ws_recv_exact(sock, 2, rx_buf))[0]
    elif length == 127:
        length = struct.unpack("!Q", _ws_recv_exact(sock, 8, rx_buf))[0]
    mask_key = _ws_recv_exact(sock, 4, rx_buf) if masked else b""
    payload = _ws_recv_exact(sock, length, rx_buf)
    if masked:
        payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
    return payload.decode("utf-8")


def test_build_unity_telemetry_transform_and_ggv_math():
    # Synthetic right-handed oval shifted and rotated
    n = 120
    theta = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    rx = 100.0 + 40.0 * np.cos(theta)
    ry = -50.0 + 20.0 * np.sin(theta)
    wr = np.full(n, 5.0)
    wl = np.full(n, 5.0)

    root, summary, wps = build_unity_telemetry(rx, ry, wr, wl, scale=0.10, min_width_m=1.60)
    assert root["numPoints"] == n
    assert wps[0]["x_m"] == 0.0 and wps[0]["z_m"] == 0.0
    assert abs(wps[0]["heading_rad"]) < 0.08
    assert summary["min_width_m" if "min_width_m" in summary else "unity_width_1to10_m"]["min"] >= 1.60
    assert summary["closed_loop_gap_m"] < 0.5
    assert summary["ggv_ref"]["theoretical_lap_sec"] > 0.0
    for w in wps:
        assert math.isfinite(w["curvature_1pm"])
        assert math.isfinite(w["v_ref_mps"]) and w["v_ref_mps"] > 0.0


def test_nuerburgring_gp_exported_artifacts_valid():
    json_path = os.path.join(DEFAULT_OUT_DIR, "Assets", "RCSimNurb", "Resources", "nuerburgring_gp_1_10.json")
    csv_path = os.path.join(DEFAULT_OUT_DIR, "telemetry", "nuerburgring_gp_1_10.csv")
    preview_path = os.path.join(DEFAULT_OUT_DIR, "telemetry", "nuerburgring_gp_1_10_preview.png")

    assert os.path.isfile(json_path), f"Missing {json_path}"
    assert os.path.isfile(csv_path), f"Missing {csv_path}"
    assert os.path.isfile(preview_path), f"Missing {preview_path}"
    assert os.path.getsize(preview_path) > 20_000

    with open(json_path, "r", encoding="utf-8") as f:
        root = json.load(f)

    assert root["numPoints"] > 1000
    assert 500.0 <= root["totalLengthM"] <= 530.0
    assert root["minWidthM"] >= 1.59
    assert len(root["waypoints"]) == root["numPoints"]
    wp0 = root["waypoints"][0]
    assert wp0["x_m"] == 0.0 and wp0["z_m"] == 0.0
    assert abs(wp0["heading_rad"]) < 0.05


def test_unity6_strict_blind_autodrive_websocket_roundtrip():
    """Verify exact payload emitted by AutoDriveSensorBridge.cs works over EIO=3 WS."""
    server = AutoDriveUnityBridgeServer(host="127.0.0.1", port=0, show_hud=False, arena="open_track")
    port = server.start_background(max_frames=3)
    sock = None
    try:
        sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET /socket.io/?EIO=3&transport=websocket HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(req.encode("ascii"))
        resp = b""
        while b"\r\n\r\n" not in resp:
            resp += sock.recv(1024)
        sep = resp.index(b"\r\n\r\n")
        assert b"101 Switching Protocols" in resp[:sep]
        rx_buf = bytearray(resp[sep + 4 :])

        # Engine.IO open + Socket.IO connect
        msg_open = _ws_recv_text(sock, rx_buf)
        assert msg_open.startswith("0{")
        msg_conn = _ws_recv_text(sock, rx_buf)
        assert msg_conn.startswith("40")

        # Build exact C# strictBlindMode payload
        ranges = np.full(1080, 6.0, dtype=np.float32)
        ranges[:120] = 1.4
        ranges[-120:] = 1.4
        lidar_txt = "\n".join(f"{float(v):.3f}" for v in ranges)
        lidar_b64 = base64.b64encode(gzip.compress(lidar_txt.encode("utf-8"))).decode("ascii")

        dummy_bgr = np.full((240, 320, 3), 80, dtype=np.uint8)
        ok, jpg = cv2.imencode(".jpg", dummy_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        assert ok
        cam_b64 = base64.b64encode(jpg.tobytes()).decode("ascii")

        payload = {
            "V1 LIDAR Range Array": lidar_b64,
            "V1 Front Camera Image": cam_b64,
            "V1 Linear Velocity": "0.000 0.000 1.250",
            "V1 Angular Velocity": "0.0000 0.0000 0.0500",
            "V1 Linear Acceleration": "0.000 0.120 0.000",
            "V1 Position": "0 0 0",
            "V1 Orientation Quaternion": "0 0 0 1",
            "V1 Throttle": "0.2000",
            "V1 Steering": "0.0000",
            "V1 Lap Count": "0",
            "V1 Lap Time": "1.20",
            "V1 Collisions": "0",
        }
        _ws_send_masked_text(sock, "42" + json.dumps(["Bridge", payload], separators=(",", ":")))
        reply_raw = _ws_recv_text(sock, rx_buf)
        assert reply_raw.startswith("42")
        evt_name, cmd = json.loads(reply_raw[2:])
        assert evt_name == "Bridge"
        assert "V1 Throttle" in cmd and "V1 Steering" in cmd
        thr = float(cmd["V1 Throttle"])
        str_val = float(cmd["V1 Steering"])
        assert -1.0 <= thr <= 1.0 and -1.0 <= str_val <= 1.0
        time.sleep(0.05)
    finally:
        if sock is not None:
            sock.close()
        server.stop()
