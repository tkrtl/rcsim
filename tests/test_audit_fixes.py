import http.client
import inspect
import json
import math
import threading
from pathlib import Path

import pytest

import orchestrator
import run_web
from hardware.esp32_serial import ESP32SerialBridge
from scripts.sysid_calibrate import fit_vehicle_params, load_telemetry_jsonl
from sim_to_real_harness import DynamicSlipEstimator
from telemetry_recorder import detect_telemetry_anomalies

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dynamic_slip_estimator_opposite_sign_spinout_triggers_oversteer():
    est = DynamicSlipEstimator(wheelbase_m=0.33)
    # Commanding left turn (+0.20 rad at 5 m/s) while spinning right (-1.5 rad/s)
    res_high = est.update(cmd_steer_rad=0.20, speed_mps=5.0, measured_yaw_rate_rad_s=-1.5, dt=0.02)
    assert res_high["oversteer_detected"] == 1.0
    assert res_high["understeer_detected"] == 0.0
    assert res_high["compensation_gain"] <= 1.0
    assert res_high["countersteer_rad"] > 0.0

    # Opposite-sign yaw smaller than expected magnitude must still be oversteer, not understeer
    est2 = DynamicSlipEstimator(wheelbase_m=0.33)
    res_low = est2.update(cmd_steer_rad=0.20, speed_mps=5.0, measured_yaw_rate_rad_s=-0.1, dt=0.02)
    assert res_low["oversteer_detected"] == 1.0
    assert res_low["understeer_detected"] == 0.0


def test_run_web_head_allowlist_and_gpu_infer_csrf():
    server = run_web.ThreadedHTTPServer(("127.0.0.1", 0), run_web.CustomHTTPRequestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("HEAD", "/config.yaml")
            resp = conn.getresponse()
            assert resp.status == 403
            resp.read()

            conn.request(
                "POST",
                "/api/gpu_yolo_infer",
                body=b"{}",
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": "2",
                    "Origin": "https://evil.example",
                },
            )
            resp2 = conn.getresponse()
            assert resp2.status == 403
            resp2.read()
        finally:
            conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_esp32_sector_mask_rx_telemetry_and_web_header_endianness():
    bridge = ESP32SerialBridge(serial_port=None)
    pkt, _hex = bridge.build_packet(
        is_autonomous=True,
        has_obstacle=False,
        emergency_brake=False,
        target_speed=2.0,
        steer=0.1,
        min_dist_m=3.5,
        obs_angle_deg=0.0,
        sector_mask=0x1FFFF,  # out of uint16 range -> masked cleanly
    )
    assert len(pkt) == 16
    assert pkt[0] == 0xAA and pkt[1] == 0x55

    parsed = ESP32SerialBridge.parse_rx_telemetry("ENC:3.42,BAT:12.15,YAW:-14.5,ESTOP:1")
    assert parsed["enc_speed_mps"] == pytest.approx(3.42)
    assert parsed["battery_v"] == pytest.approx(12.15)
    assert parsed["imu_yaw_deg"] == pytest.approx(-14.5)
    assert parsed["estop_active"] is True

    html = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "view.setUint16(0, 0xAA55, true)" not in html
    assert html.count("view.setUint8(0, 0xAA);") >= 2
    assert html.count("view.setUint8(1, 0x55);") >= 2


def test_sysid_loads_web_jsonl_and_handles_nans(tmp_path):
    log_path = tmp_path / "web_log.jsonl"
    lines = []
    for i in range(60):
        t = i * 0.05
        hdg = 0.02 * math.sin(t)
        spd = 2.5 + 0.3 * math.sin(t)
        steer = 0.05 if i % 4 else float("nan")
        if i == 10:
            lines.append(
                json.dumps(
                    {
                        "t": t,
                        "x": float(i) * 0.1,
                        "y": 0.0,
                        "heading": hdg,
                        "speed": float("nan"),
                        "steer": 0.0,
                        "targetSpeed": 2.8,
                    }
                )
            )
        else:
            lines.append(
                json.dumps(
                    {
                        "t": t,
                        "x": float(i) * 0.1,
                        "y": 0.0,
                        "heading": hdg,
                        "speed": spd,
                        "steer": steer if math.isfinite(steer) else None,
                        "targetSpeed": 2.8,
                    }
                )
            )
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rows = load_telemetry_jsonl(str(log_path))
    assert len(rows) == 60
    assert "t_sec" in rows[0] and "heading_rad" in rows[0]

    # Inject a NaN row directly to verify fit_vehicle_params skips non-finite residuals
    rows[5]["speed_mps"] = float("nan")
    rows[6]["steer_rad"] = float("nan")
    res = fit_vehicle_params(rows)
    assert math.isfinite(res["mu"])
    assert math.isfinite(res["diagnostics"]["yaw_rate_rmse_rps"])
    assert math.isfinite(res["diagnostics"]["speed_rmse_mps"])


def test_detect_telemetry_anomalies_ignores_explicit_none_distance():
    records = [
        {
            "t_sec": 0.0,
            "x": 0.0,
            "y": 0.0,
            "heading_rad": 0.0,
            "speed_mps": 2.0,
            "steer_rad": 0.0,
            "target_speed_mps": 2.0,
            "min_front_dist_m": None,
            "status": "OK",
        },
        {
            "t_sec": 0.1,
            "x": 0.2,
            "y": 0.0,
            "heading_rad": 0.0,
            "speed_mps": 2.0,
            "steer_rad": 0.0,
            "target_speed_mps": 2.0,
            "min_front_dist_m": None,
            "status": "OK",
        },
    ]
    report = detect_telemetry_anomalies(records)
    assert not any(a["type"] == "collision_dip" for a in report["anomalies"])


def test_orchestrator_visual_eval_suite_signature_forwards_realism_and_pure_onnx():
    sig = inspect.signature(orchestrator.run_visual_eval_suite)
    assert "realism" in sig.parameters
    assert "pure_onnx" in sig.parameters
