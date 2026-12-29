import base64
import http.client
import json
import os
import threading
import zipfile
from io import BytesIO

import cv2
import numpy as np
import pytest

import run_web
from core_racing_brain import ControlOutput, VisualDetection
from sim_hud import OpenCVHUD
from telemetry_recorder import load_telemetry_log


def _make_jpeg_bytes(width=64, height=64, color=(40, 120, 200)) -> bytes:
    img = np.full((height, width, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok
    return buf.tobytes()


@pytest.fixture
def web_server(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "dataset"
    monkeypatch.setattr(run_web, "DATASET_DIR", str(dataset_dir))
    monkeypatch.setattr(run_web, "DATASET_COUNT", None)
    monkeypatch.setattr(run_web, "DATASET_COUNT_DIR", None)

    class _FakeEngine:
        active_provider = "CUDAExecutionProvider"
        device_label = "RTX 4060"
        last_infer_ms = 3.2

        def detect(self, frame_bgr, ground_truth_boxes=None):
            assert frame_bgr is not None and frame_bgr.size > 0
            if ground_truth_boxes:
                return [(10, 12, 50, 60, 0.91, 4)]
            return [(20, 22, 54, 58, 0.88, 2)]

    monkeypatch.setattr(run_web, "YOLO_ENGINE", _FakeEngine())
    monkeypatch.setattr(run_web, "get_gpu_telemetry", lambda: {"gpu_name": "TestGPU", "vram_used_mb": 100, "vram_total_mb": 8188, "gpu_util_pct": 12, "temp_c": 45})

    server = run_web.ThreadedHTTPServer(("127.0.0.1", 0), run_web.CustomHTTPRequestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port, dataset_dir
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_run_web_http11_and_lazy_gpu_cache():
    assert run_web.CustomHTTPRequestHandler.protocol_version == "HTTP/1.1"
    assert run_web.MAX_BODY_BYTES == 4 * 1024 * 1024
    assert hasattr(run_web, "GPU_CACHE_LOCK")


def test_run_web_binary_jpeg_and_json_gpu_infer(web_server):
    port, _ = web_server
    jpg = _make_jpeg_bytes()

    # Binary image/jpeg upload with X-Pure-Onnx header
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(
            "POST",
            "/api/gpu_yolo_infer",
            body=jpg,
            headers={
                "Content-Type": "image/jpeg",
                "Content-Length": str(len(jpg)),
                "X-Pure-Onnx": "true",
            },
        )
        resp = conn.getresponse()
        assert resp.status == 200
        assert resp.version == 11
        payload = json.loads(resp.read().decode("utf-8"))
        assert payload["ok"] is True
        assert payload["pure_onnx"] is True
        assert len(payload["detections"]) == 1
        assert payload["detections"][0]["cls"] == 2

        # JSON base64 fallback on same HTTP/1.1 keep-alive connection
        b64 = base64.b64encode(jpg).decode("ascii")
        jbody = json.dumps({
            "image": f"data:image/jpeg;base64,{b64}",
            "pure_onnx": False,
            "gt_boxes": [{"x1": 10, "y1": 12, "x2": 50, "y2": 60, "cls": 4, "id": 1, "dist": 2.0}],
        }).encode("utf-8")
        conn.request(
            "POST",
            "/api/gpu_yolo_infer",
            body=jbody,
            headers={"Content-Type": "application/json", "Content-Length": str(len(jbody))},
        )
        resp2 = conn.getresponse()
        assert resp2.status == 200
        payload2 = json.loads(resp2.read().decode("utf-8"))
        assert payload2["ok"] is True
        assert payload2["pure_onnx"] is False
        assert payload2["detections"][0]["cls"] == 4
    finally:
        conn.close()


def test_run_web_nonblocking_yolo_lock_returns_skipped(web_server):
    port, _ = web_server
    jpg = _make_jpeg_bytes()

    assert run_web.YOLO_LOCK.acquire(blocking=False)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(
                "POST",
                "/api/gpu_yolo_infer",
                body=jpg,
                headers={"Content-Type": "image/jpeg", "Content-Length": str(len(jpg))},
            )
            resp = conn.getresponse()
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["ok"] is True
            assert data["skipped"] is True
            assert data["detections"] == []
        finally:
            conn.close()
    finally:
        run_web.YOLO_LOCK.release()


def test_run_web_body_limits_and_bad_content_length(web_server):
    port, _ = web_server

    # 413 on Content-Length > MAX_BODY_BYTES
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("POST", "/api/gpu_yolo_infer")
        conn.putheader("Content-Type", "image/jpeg")
        conn.putheader("Content-Length", str(run_web.MAX_BODY_BYTES + 1))
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 413
    finally:
        conn.close()

    # 400 on negative / non-numeric Content-Length
    for bad_len in ("-5", "not-a-number"):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("POST", "/api/gpu_yolo_infer")
            conn.putheader("Content-Type", "image/jpeg")
            conn.putheader("Content-Length", bad_len)
            conn.endheaders()
            resp = conn.getresponse()
            assert resp.status == 400
        finally:
            conn.close()


def test_run_web_csrf_jpeg_validation_and_dataset_zip_streaming(web_server):
    port, dataset_dir = web_server
    jpg = _make_jpeg_bytes()
    b64_ok = base64.b64encode(jpg).decode("ascii")
    b64_bad = base64.b64encode(b"not-a-jpeg").decode("ascii")

    # 1. Cross-site Origin blocked with 403 on state-mutating endpoints
    for endpoint in ("/api/save_yolo_frame", "/api/clear_dataset"):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            body = json.dumps({"image": b64_ok, "boxes": []}).encode("utf-8")
            conn.request(
                "POST",
                endpoint,
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": str(len(body)),
                    "Origin": "https://evil.example",
                },
            )
            resp = conn.getresponse()
            assert resp.status == 403
        finally:
            conn.close()

    # 2. Invalid JPEG rejected with 400
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        body_bad = json.dumps({"image": b64_bad, "boxes": []}).encode("utf-8")
        conn.request(
            "POST",
            "/api/save_yolo_frame",
            body=body_bad,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body_bad)),
                "Origin": f"http://127.0.0.1:{port}",
            },
        )
        resp = conn.getresponse()
        assert resp.status == 400
    finally:
        conn.close()

    # 3. Valid save + stats + streamed ZIP download + clear
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        body_ok = json.dumps({"image": b64_ok, "boxes": [{"cls": 4, "x_center": 0.5, "y_center": 0.5, "width": 0.2, "height": 0.3}]}).encode("utf-8")
        conn.request(
            "POST",
            "/api/save_yolo_frame",
            body=body_ok,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(body_ok)),
                "Origin": f"http://localhost:{port}",
            },
        )
        resp = conn.getresponse()
        assert resp.status == 200
        saved = json.loads(resp.read().decode("utf-8"))
        assert saved["ok"] is True
        assert saved["count"] == 1

        conn.request("GET", "/api/download_dataset")
        zresp = conn.getresponse()
        assert zresp.status == 200
        zbytes = zresp.read()
        with zipfile.ZipFile(BytesIO(zbytes), "r") as zf:
            names = zf.namelist()
            assert any(n.endswith(".jpg") for n in names)
            assert any(n.endswith(".txt") for n in names)

        conn.request(
            "POST",
            "/api/clear_dataset",
            body=b"{}",
            headers={"Content-Type": "application/json", "Content-Length": "2", "Origin": f"http://127.0.0.1:{port}"},
        )
        cresp = conn.getresponse()
        assert cresp.status == 200
        assert json.loads(cresp.read().decode("utf-8"))["count"] == 0
    finally:
        conn.close()


def test_run_web_path_traversal_and_directory_listing_403(web_server):
    port, _ = web_server
    for bad_path in (
        "/web/",
        "/models/",
        "/web/../run_web.py",
        "/web/%2e%2e/config.yaml",
        "/config.yaml",
        "/run_web.py",
        "/web/..\\run_web.py",
    ):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", bad_path)
            resp = conn.getresponse()
            # /web/ serves index.html (200), /models/ triggers list_directory -> 403, traversal/blocked -> 403
            if bad_path == "/web/":
                assert resp.status == 200
            else:
                assert resp.status == 403, f"Expected 403 for {bad_path}, got {resp.status}"
        finally:
            conn.close()

    assert run_web._is_safe_allowed_static_path("/web/index.html") is True
    assert run_web._is_safe_allowed_static_path("/web/../main.py") is False
    assert run_web._is_safe_allowed_static_path("/web/..\\main.py") is False


def test_main_record_telemetry_and_white_line_active_obstacles(tmp_path, monkeypatch):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import main as main_mod
    from track_and_physics import Obstacle

    telemetry_path = tmp_path / "run_telemetry.jsonl"
    monkeypatch.setattr(main_mod, "build_all_assets", lambda *_a, **_kw: None)

    app = main_mod.SimulatorApp(
        profile="bfmc_smart_city",
        realism_mode="ideal",
        pure_onnx=True,
        smoke_steps=3,
        record_telemetry_path=str(telemetry_path),
    )
    app.white_line_mode = True
    # Place a cone right on the vehicle to verify active_obstacles filters cls_id == 2
    app.obstacles.append(Obstacle(9999, 2, x=app.vehicle.x + 0.1, y=app.vehicle.y))

    seen_obstacle_classes = []
    orig_update = app.vehicle.update

    def spy_update(dt, track, obstacles=None):
        seen_obstacle_classes.append([o.cls_id for o in (obstacles or [])])
        return orig_update(dt, track, obstacles=obstacles)

    monkeypatch.setattr(app.vehicle, "update", spy_update)

    rc = app.run()
    assert rc == 0
    assert len(seen_obstacle_classes) == 3
    for cls_list in seen_obstacle_classes:
        assert 2 not in cls_list, "Cones (cls_id=2) must be excluded in white_line_mode"

    assert telemetry_path.is_file()
    records = load_telemetry_log(telemetry_path)
    assert len(records) == 3
    assert app._telemetry_recorder._closed is True

    # Replay telemetry via CLI main()
    rc_replay = main_mod.main([
        "--profile", "bfmc_smart_city",
        "--realism", "ideal",
        "--smoke-steps", "2",
        "--replay-telemetry", str(telemetry_path),
    ])
    assert rc_replay == 0


def test_sim_hud_vectorized_compose_and_responsive_scaling():
    hud_std = OpenCVHUD(enabled=False, width=1280, height=720)
    hud_wide = OpenCVHUD(enabled=False, width=1600, height=900)

    frame = np.full((240, 320, 3), 50, dtype=np.uint8)
    lidar = np.full(270, 5.5, dtype=np.float32)
    lidar[120:150] = 1.1
    det = VisualDetection(
        x1=40, y1=50, x2=110, y2=140,
        conf=0.92, cls_id=4, cls_name="sign_stop",
        theta_min=-0.1, theta_max=0.1, theta_center=0.0, est_dist_m=1.1,
    )
    ctrl = ControlOutput(
        steering_rad=0.12,
        steering_norm=0.25,
        target_speed_mps=3.4,
        throttle_norm=0.6,
        brake_norm=0.0,
        emergency_brake=False,
        in_recovery=False,
        ttc_sec=2.1,
        min_front_dist_m=1.1,
        status_text="OK",
        detections=[det],
    )

    out_std = hud_std.compose_frame(frame, ctrl, "test", 2.8, 4.1, fps=58.0, lidar_ranges=lidar, cte_m=0.04)
    out_wide = hud_wide.compose_frame(frame, ctrl, "test", 2.8, 4.1, fps=58.0, lidar_ranges=lidar, cte_m=0.04)

    assert out_std.shape == (720, 1280, 3)
    assert out_std.dtype == np.uint8
    assert out_wide.shape == (900, 1600, 3)
    assert out_wide.dtype == np.uint8
    assert (270, 270.0) in hud_std._lidar_trig_cache
    assert len(hud_std._sparkline_history) == 1


def test_run_web_f1tenth_cpp_bridge_pure_sensor_and_racing(web_server):
    import math
    from core.cpp_bridge import is_cpp_core_available

    port, _ = web_server
    cpp_expected = is_cpp_core_available()

    def _req(method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            hdrs = dict(headers or {})
            raw = None
            if body is not None:
                raw = json.dumps(body).encode("utf-8")
                hdrs.setdefault("Content-Type", "application/json")
                hdrs["Content-Length"] = str(len(raw))
            conn.request(method, path, body=raw, headers=hdrs)
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()

    # 1. Status endpoint
    st, info = _req("GET", "/api/f1tenth_status")
    assert st == 200
    assert info["ok"] is True
    assert info["cpp_core_available"] is cpp_expected

    # 2. Cross-origin CSRF guard returns 403
    st_csrf, _ = _req(
        "POST",
        "/api/f1tenth_reset",
        body={},
        headers={"Origin": "https://evil.example.com"},
    )
    assert st_csrf == 403

    # 3. Reset
    st_r, res_r = _req("POST", "/api/f1tenth_reset", body={"pose": [8.0, 0.0, 0.5 * math.pi]})
    assert st_r == 200
    assert res_r["ok"] is True

    # 4. Pure-sensor step (strictly no pose / raceline)
    angles = np.linspace(-math.radians(135.0), math.radians(135.0), 270)
    ranges = [float(min(12.0, 1.3 / max(0.08, abs(math.sin(a))))) for a in angles]
    st_p, res_p = _req(
        "POST",
        "/api/f1tenth_step",
        body={
            "ranges": ranges,
            "angle_min": float(angles[0]),
            "angle_max": float(angles[-1]),
            "speed": 4.0,
            "yaw_rate": 0.0,
            "dt": 0.02,
            "pure_sensor": True,
        },
    )
    assert st_p == 200
    assert res_p["ok"] is True
    assert res_p["pure_sensor"] is True
    assert res_p["phase"] == "PURE_SENSOR_SHIELD"
    assert math.isfinite(res_p["steer_rad"])
    assert math.isfinite(res_p["target_speed_mps"])
    assert res_p["solve_us"] > 0.0
    if cpp_expected:
        assert res_p["backend"] == "C++17"
        assert res_p["controller"] == "cpp_safety_shield"

    # 5. Track-aware F1TENTH Box-iLQR SQP-MPCC step (with asymmetric half-widths)
    th = np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
    raceline = [[float(8.0 * math.cos(t)), float(8.0 * math.sin(t))] for t in th]
    speeds = [7.5] * 120
    left_hw = [0.85] * 120
    right_hw = [1.15] * 120
    st_m, res_m = _req(
        "POST",
        "/api/f1tenth_step",
        body={
            "ranges": ranges,
            "angle_min": float(angles[0]),
            "angle_max": float(angles[-1]),
            "speed": 6.0,
            "yaw_rate": 0.5,
            "dt": 0.02,
            "pure_sensor": False,
            "pose": [8.0, 0.0, 0.5 * math.pi],
            "track_rev": 2,
            "raceline": raceline,
            "speeds": speeds,
            "half_width_m": 1.0,
            "left_half_widths": left_hw,
            "right_half_widths": right_hw,
        },
    )
    assert st_m == 200
    assert res_m["ok"] is True
    assert res_m["pure_sensor"] is False
    assert res_m["phase"] == "RACING"
    assert math.isfinite(res_m["steer_rad"])
    assert math.isfinite(res_m["target_speed_mps"])
    assert res_m["solve_us"] > 0.0
    if cpp_expected:
        assert res_m["backend"] == "C++17"
        assert res_m["controller"] == "sqp_mpcc_cpp"
    bridge = run_web.get_f1tenth_bridge()
    assert bridge.brain.left_half_widths is not None
    assert bridge.brain.right_half_widths is not None
    assert np.allclose(bridge.brain.left_half_widths, 0.85)
    assert np.allclose(bridge.brain.right_half_widths, 1.15)

    # 6. Stall recovery: pinned near 0.18 m raw frontal wall triggers reverse RECOVERY_SHIELD
    blocked_ranges = [0.18 if abs(a) <= 0.35 else r for a, r in zip(angles, ranges)]
    res_rec = None
    for _ in range(8):
        st_rec, res_rec = _req(
            "POST",
            "/api/f1tenth_step",
            body={
                "ranges": blocked_ranges,
                "angle_min": float(angles[0]),
                "angle_max": float(angles[-1]),
                "speed": 0.04,
                "yaw_rate": 0.0,
                "dt": 0.05,
                "pure_sensor": False,
                "pose": [8.0, 0.0, 0.5 * math.pi],
                "track_rev": 2,
            },
        )
        assert st_rec == 200
        assert res_rec["ok"] is True
    assert res_rec is not None
    assert res_rec["phase"] == "RECOVERY_SHIELD"
    assert res_rec["in_recovery"] is True
    assert res_rec["target_speed_mps"] < 0.0
    assert res_rec["emergency_brake"] is False


def test_run_web_f1tenth_rivals_cpp_batch_and_csrf(web_server):
    import math

    port, _ = web_server
    cpp_expected = run_web.get_f1tenth_bridge().brain.cpp_backend_active

    def _post(path, body, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            raw = json.dumps(body).encode("utf-8")
            hdrs = {"Content-Type": "application/json", "Content-Length": str(len(raw))}
            if headers:
                hdrs.update(headers)
            conn.request("POST", path, body=raw, headers=hdrs)
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()

    # 1. Cross-origin blocked
    st_csrf, _ = _post(
        "/api/f1tenth_rivals_step",
        {"rivals": []},
        headers={"Origin": "https://evil.example.com"},
    )
    assert st_csrf == 403

    # 2. Valid 2-rival batch
    angles = np.linspace(-math.radians(135.0), math.radians(135.0), 270)
    ranges = [float(min(12.0, 1.1 / max(0.08, abs(math.sin(a))))) for a in angles]
    st, data = _post(
        "/api/f1tenth_rivals_step",
        {
            "rivals": [
                {
                    "id": "301",
                    "ranges": ranges,
                    "angle_min": float(angles[0]),
                    "angle_max": float(angles[-1]),
                    "speed": 3.2,
                    "dt": 0.025,
                    "max_speed": 4.0,
                    "tire_grip": 1.0,
                },
                {
                    "id": "302",
                    "ranges": ranges,
                    "angle_min": float(angles[0]),
                    "angle_max": float(angles[-1]),
                    "speed": 2.8,
                    "dt": 0.025,
                    "max_speed": 3.6,
                    "tire_grip": 0.75,
                },
            ]
        },
    )
    assert st == 200
    assert data["ok"] is True
    assert data["count"] == 2
    assert data["solve_us"] > 0.0
    if cpp_expected:
        assert data["backend"] == "C++17"
    for rid in ("301", "302"):
        cmd = data["commands"][rid]
        assert math.isfinite(cmd["steer_rad"])
        assert math.isfinite(cmd["target_speed_mps"])
        assert isinstance(cmd["in_recovery"], bool)

    # 3. Reset clears per-rival shield pool
    st_r, res_r = _post("/api/f1tenth_reset", {})
    assert st_r == 200
    assert res_r["ok"] is True
    assert len(run_web.get_f1tenth_bridge().rival_shields) == 0


def test_run_web_f1tenth_python_fallback_margin_and_asymmetric_widths(monkeypatch):
    import math
    import arenas.f1tenth.f1tenth_brain as f1tenth_brain_mod
    import core.cpp_bridge as cpp_bridge_mod

    monkeypatch.setattr(cpp_bridge_mod, "is_cpp_core_available", lambda: False)
    monkeypatch.setattr(f1tenth_brain_mod, "is_cpp_core_available", lambda: False)

    bridge = run_web.WebF1TenthBridge()
    assert bridge.brain.cpp_backend_active is False

    angles = np.linspace(-math.radians(135.0), math.radians(135.0), 270)
    ranges = [float(min(12.0, 1.3 / max(0.08, abs(math.sin(a))))) for a in angles]
    th = np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
    raceline = [[float(8.0 * math.cos(t)), float(8.0 * math.sin(t))] for t in th]
    speeds = [7.5] * 120
    res = bridge.step(
        {
            "ranges": ranges,
            "angle_min": float(angles[0]),
            "angle_max": float(angles[-1]),
            "speed": 6.0,
            "yaw_rate": 0.5,
            "dt": 0.02,
            "pure_sensor": False,
            "pose": [8.0, 0.0, 0.5 * math.pi],
            "track_rev": 2,
            "raceline": raceline,
            "speeds": speeds,
            "half_width_m": 1.0,
            "left_half_widths": [0.85] * 120,
            "right_half_widths": [1.15] * 120,
        }
    )
    assert res["ok"] is True
    assert res["backend"] == "Python"
    assert res["controller"] == "sqp_mpcc"
    assert res["phase"] == "RACING"
    assert bridge.brain.sqp_mpcc_ctrl is not None
    assert bridge.brain.sqp_mpcc_ctrl.car_margin_m == pytest.approx(0.36)
