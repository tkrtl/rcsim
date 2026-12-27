import base64
import threading
import time
from socketserver import ThreadingMixIn
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

import cv2
import numpy as np
import pytest

pytest.importorskip("socketio")

import socketio

from autodrive_direct_bridge import (
    STEER_TOPIC,
    THROTTLE_TOPIC,
    AutoDriveDirectBridge,
)


class _QuietHandler(WSGIRequestHandler):
    def log_message(self, *args):
        pass


class _ThreadingWSGIServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


def _jpeg_b64() -> str:
    image = np.full((120, 160, 3), 60, dtype=np.uint8)
    cv2.line(image, (80, 119), (80, 0), (245, 245, 245), 3)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def test_bridge_receives_telemetry_and_sends_commands(free_tcp_port: int):
    server = socketio.Server(
        async_mode="threading",
        cors_allowed_origins="*",
        ping_interval=1,
        ping_timeout=2,
        always_connect=True,
    )
    app = socketio.WSGIApp(server)
    received = threading.Event()
    commands = []

    @server.on("connect")
    def on_connect(sid, environ):
        server.emit("front_camera_image", _jpeg_b64(), to=sid)
        server.emit("lidar_range_array", [4.0] * 1080, to=sid)
        server.emit("speed", 1.0, to=sid)
        server.emit("ips", {"x": 1.0, "y": 2.0, "yaw": 0.0}, to=sid)

    @server.on("control_command")
    def on_control(sid, payload):
        commands.append(payload)
        received.set()

    httpd = make_server(
        "127.0.0.1",
        free_tcp_port,
        app,
        server_class=_ThreadingWSGIServer,
        handler_class=_QuietHandler,
    )
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    bridge = AutoDriveDirectBridge(
        host="127.0.0.1",
        port=free_tcp_port,
        show_hud=False,
        compute_hz=1000.0,
    )
    if getattr(bridge.brain, "detector", None) is not None and hasattr(
        bridge.brain.detector, "skip_warmup"
    ):
        bridge.brain.detector.skip_warmup = True

    try:
        bridge.connect(timeout_sec=5.0, transports=["polling"])
        bridge.run(max_frames=1, timeout_sec=10.0)
        assert received.wait(10.0), "Köprü control_command göndermedi"
    finally:
        bridge.stop()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)

    assert commands, "control_command payload boş"
    payload = commands[-1]
    assert set(payload) == {STEER_TOPIC, THROTTLE_TOPIC}
    assert -1.0 <= float(payload[STEER_TOPIC]) <= 1.0
    assert -1.0 <= float(payload[THROTTLE_TOPIC]) <= 1.0
    assert bridge.total_frames >= 1


def test_bridge_run_respects_timeout_sec_without_hanging():
    bridge = AutoDriveDirectBridge(show_hud=False, compute_hz=1000.0)
    bridge.sio = object()
    bridge.running = True
    bridge._process_latest = lambda: None
    t0 = time.monotonic()
    bridge.run(max_frames=1, timeout_sec=0.05)
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0
    assert bridge.running is False
