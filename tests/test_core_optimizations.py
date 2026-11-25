import base64
import gzip
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

import autodrive_direct_bridge as ad_bridge
import donkey_online_client as donkey_cli
from core_racing_brain import CoreRacingBrain
from sim_to_real_harness import DynamicSlipEstimator
from telemetry_recorder import load_telemetry_log, summarize_telemetry_log


def _angles_270() -> np.ndarray:
    return np.linspace(-math.radians(135.0), math.radians(135.0), 270, dtype=np.float32)


def _jpeg_b64() -> str:
    img = np.full((120, 160, 3), 55, dtype=np.uint8)
    cv2.line(img, (80, 119), (80, 10), (245, 245, 245), 3)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _gzip_lidar_b64(ranges) -> str:
    text = "\n".join(f"{float(r):.4f}" for r in ranges)
    return base64.b64encode(gzip.compress(text.encode("utf-8"))).decode("ascii")


def _make_curved_corridor_scan(
    angles: np.ndarray,
    side_wall_dist: float,
    curve_wall_dist: float,
    steer_hint_rad: float = 0.0,
) -> np.ndarray:
    """
    Build a synthetic 270-deg LiDAR scan with controlled lateral corridor width
    and a curved-corridor obstruction at `curve_wall_dist` ahead.
    """
    ranges = np.full(len(angles), 7.5, dtype=np.float32)
    left_side = (angles >= math.radians(20.0)) & (angles <= math.radians(105.0))
    right_side = (angles >= -math.radians(105.0)) & (angles <= -math.radians(20.0))
    ranges[left_side] = side_wall_dist
    ranges[right_side] = side_wall_dist

    kappa = math.tan(steer_hint_rad) / 0.32
    x_r = curve_wall_dist * np.cos(angles)
    y_r = curve_wall_dist * np.sin(angles)
    y_rel = y_r - 0.5 * kappa * (x_r * x_r)
    in_arc = (
        (angles >= -math.radians(50.0))
        & (angles <= math.radians(50.0))
        & (x_r > 0.15)
        & (np.abs(y_rel) < 0.25)
    )
    ranges[in_arc] = curve_wall_dist
    return ranges


def test_adaptive_curve_brake_formula_continuity_and_monotonicity():
    # Continuous at nominal 2.40m track width
    left_eps = CoreRacingBrain._compute_adaptive_curve_brake_speed(2.8, 2.3999)
    mid = CoreRacingBrain._compute_adaptive_curve_brake_speed(2.8, 2.40)
    right_eps = CoreRacingBrain._compute_adaptive_curve_brake_speed(2.8, 2.4001)
    assert left_eps is not None and mid is not None and right_eps is not None
    assert left_eps == pytest.approx(mid, abs=1e-3)
    assert right_eps == pytest.approx(mid, abs=1e-3)

    # Narrower corridors produce lower safe curve-braking speeds at identical d_curve_open
    widths = [1.2, 1.8, 2.4, 3.0, 3.8]
    speeds = [CoreRacingBrain._compute_adaptive_curve_brake_speed(2.6, w) for w in widths]
    assert all(s is not None for s in speeds)
    for earlier, later in zip(speeds, speeds[1:]):
        assert earlier <= later
    assert speeds[0] < speeds[2] < speeds[-1]

    # Early lookahead trigger: narrow chicane brakes at d_curve_open=4.1m, wide sweeper does not
    narrow_early = CoreRacingBrain._compute_adaptive_curve_brake_speed(4.1, 1.3)
    wide_no_spurious = CoreRacingBrain._compute_adaptive_curve_brake_speed(4.1, 3.8)
    assert narrow_early is not None
    assert wide_no_spurious is None


def test_width_adaptive_curved_braking_narrow_vs_wide_corridor():
    angles = _angles_270()

    # Case 1: Medium curve wall at 2.6m ahead, narrow chicane (2*0.60=1.20m) vs wide sweeper (2*2.20=4.40m)
    narrow_scan = _make_curved_corridor_scan(angles, side_wall_dist=0.60, curve_wall_dist=2.6)
    wide_scan = _make_curved_corridor_scan(angles, side_wall_dist=2.20, curve_wall_dist=2.6)

    brain_narrow = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    brain_wide = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    try:
        out_narrow = brain_narrow.compute_lidar_camera_control(
            ranges=narrow_scan,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=4.5,
            camera_frame_bgr=None,
            dt=0.02,
        )
        out_wide = brain_wide.compute_lidar_camera_control(
            ranges=wide_scan,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=4.5,
            camera_frame_bgr=None,
            dt=0.02,
        )
        assert out_narrow.emergency_brake is False
        assert out_wide.emergency_brake is False
        assert out_narrow.target_speed_mps < out_wide.target_speed_mps - 0.35
        assert out_narrow.brake_norm > out_wide.brake_norm
    finally:
        brain_narrow.close()
        brain_wide.close()

    # Case 2: Long lookahead (4.1m) triggers early braking in narrow chicane, allows fast entry in wide sweeper
    narrow_long = _make_curved_corridor_scan(angles, side_wall_dist=0.60, curve_wall_dist=4.1)
    wide_long = _make_curved_corridor_scan(angles, side_wall_dist=2.20, curve_wall_dist=4.1)

    brain_nl = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    brain_wl = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    try:
        out_nl = brain_nl.compute_lidar_camera_control(
            ranges=narrow_long,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=4.8,
            camera_frame_bgr=None,
            dt=0.02,
        )
        out_wl = brain_wl.compute_lidar_camera_control(
            ranges=wide_long,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=4.8,
            camera_frame_bgr=None,
            dt=0.02,
        )
        assert out_nl.target_speed_mps < out_wl.target_speed_mps - 0.5
        assert out_wl.brake_norm == 0.0
    finally:
        brain_nl.close()
        brain_wl.close()


def test_live_dynamic_slip_estimator_wiring_understeer_and_bounds():
    angles = _angles_270()

    # Mid-turn left geometry: open gap around +14 deg (~0.24 rad, well below 0.454 max_steer_rad)
    left_turn_scan = np.full(270, 6.0, dtype=np.float32)
    left_turn_scan[angles < -math.radians(8.0)] = 1.25
    left_turn_scan[angles > math.radians(36.0)] = 1.35

    # Mid-turn right geometry: open gap around -14 deg
    right_turn_scan = np.full(270, 6.0, dtype=np.float32)
    right_turn_scan[angles > math.radians(8.0)] = 1.25
    right_turn_scan[angles < -math.radians(36.0)] = 1.35

    brain_none = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    brain_slip = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    try:
        assert isinstance(brain_slip.slip_estimator, DynamicSlipEstimator)
        assert brain_slip.slip_estimator.wheelbase_m == pytest.approx(brain_slip.wheelbase_m)

        # 1. Left turn understeer at 4.0 m/s
        out_none_l = brain_none.compute_lidar_camera_control(
            ranges=left_turn_scan,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=4.0,
            camera_frame_bgr=None,
            dt=0.02,
        )
        assert brain_none.slip_estimator.last_estimate is None
        assert math.radians(5.0) < out_none_l.steering_rad < brain_none.max_steer_rad - 0.05

        out_slip_l = brain_slip.compute_lidar_camera_control(
            ranges=left_turn_scan,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=4.0,
            camera_frame_bgr=None,
            dt=0.02,
            yaw_rate_rad_s=0.35,  # Much lower than kinematic yaw rate -> understeer
        )
        assert brain_slip.slip_estimator.last_estimate is not None
        assert brain_slip.slip_estimator.last_estimate["understeer_detected"] == 1.0
        assert out_none_l.steering_rad < out_slip_l.steering_rad <= brain_slip.max_steer_rad
        assert abs(out_slip_l.steering_norm) <= 1.0

        # Saturated hard-turn check: slip compensation never shrinks saturated steer and never exceeds max_steer_rad
        hard_left_scan = np.full(270, 6.0, dtype=np.float32)
        hard_left_scan[angles < -math.radians(5.0)] = 1.15
        hard_left_scan[angles > math.radians(45.0)] = 2.6
        brain_sat_none = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
        brain_sat_slip = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
        try:
            out_sn = brain_sat_none.compute_lidar_camera_control(
                ranges=hard_left_scan,
                angle_min=float(angles[0]),
                angle_max=float(angles[-1]),
                current_speed_mps=4.0,
                camera_frame_bgr=None,
                dt=0.02,
            )
            out_ss = brain_sat_slip.compute_lidar_camera_control(
                ranges=hard_left_scan,
                angle_min=float(angles[0]),
                angle_max=float(angles[-1]),
                current_speed_mps=4.0,
                camera_frame_bgr=None,
                dt=0.02,
                yaw_rate_rad_s=0.20,
            )
            assert out_ss.steering_rad >= out_sn.steering_rad - 1e-4
            assert out_ss.steering_rad <= brain_sat_slip.max_steer_rad + 1e-4
        finally:
            brain_sat_none.close()
            brain_sat_slip.close()

        # 2. Low speed (1.0 m/s <= 1.5 m/s) does NOT amplify steering
        brain_low_none = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
        brain_low_slip = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
        try:
            out_ln = brain_low_none.compute_lidar_camera_control(
                ranges=left_turn_scan,
                angle_min=float(angles[0]),
                angle_max=float(angles[-1]),
                current_speed_mps=1.0,
                camera_frame_bgr=None,
                dt=0.02,
            )
            out_ls = brain_low_slip.compute_lidar_camera_control(
                ranges=left_turn_scan,
                angle_min=float(angles[0]),
                angle_max=float(angles[-1]),
                current_speed_mps=1.0,
                camera_frame_bgr=None,
                dt=0.02,
                yaw_rate_rad_s=0.0,
            )
            assert out_ls.steering_rad == pytest.approx(out_ln.steering_rad, abs=1e-6)
        finally:
            brain_low_none.close()
            brain_low_slip.close()

        # 3. Right turn understeer (negative steer & negative yaw rate deficit) + NaN guard
        brain_rn = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
        brain_rs = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
        brain_nan = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
        try:
            out_rn = brain_rn.compute_lidar_camera_control(
                ranges=right_turn_scan,
                angle_min=float(angles[0]),
                angle_max=float(angles[-1]),
                current_speed_mps=4.0,
                camera_frame_bgr=None,
                dt=0.02,
            )
            out_rs = brain_rs.compute_lidar_camera_control(
                ranges=right_turn_scan,
                angle_min=float(angles[0]),
                angle_max=float(angles[-1]),
                current_speed_mps=4.0,
                camera_frame_bgr=None,
                dt=0.02,
                yaw_rate_rad_s=-0.35,
            )
            out_nan = brain_nan.compute_lidar_camera_control(
                ranges=right_turn_scan,
                angle_min=float(angles[0]),
                angle_max=float(angles[-1]),
                current_speed_mps=4.0,
                camera_frame_bgr=None,
                dt=0.02,
                yaw_rate_rad_s=float("nan"),
            )
            assert -brain_rs.max_steer_rad <= out_rs.steering_rad < out_rn.steering_rad < 0.0
            assert out_nan.steering_rad == pytest.approx(out_rn.steering_rad, abs=1e-6)
        finally:
            brain_rn.close()
            brain_rs.close()
            brain_nan.close()

        # 4. Multi-step 50 Hz smoothness & slew-rate compliance under sustained understeer
        prev_steer = None
        for _ in range(15):
            step_out = brain_slip.compute_lidar_camera_control(
                ranges=left_turn_scan,
                angle_min=float(angles[0]),
                angle_max=float(angles[-1]),
                current_speed_mps=4.2,
                camera_frame_bgr=None,
                dt=0.02,
                yaw_rate_rad_s=0.4,
            )
            assert abs(step_out.steering_rad) <= brain_slip.max_steer_rad + 1e-6
            if prev_steer is not None:
                assert abs(step_out.steering_rad - prev_steer) <= (
                    brain_slip.max_steer_rate_rad_s * 0.02 + 2e-4
                )
            prev_steer = step_out.steering_rad
    finally:
        brain_none.close()
        brain_slip.close()


def test_autodrive_imu_yaw_rate_parsing_and_wiring(tmp_path: Path):
    # 1. Direct IMU yaw rate parser variants
    assert ad_bridge.parse_imu_yaw_rate("0.01 -0.02 0.45") == pytest.approx(0.45)
    assert ad_bridge.parse_imu_yaw_rate("0,01 -0,02 0,45") == pytest.approx(0.45)
    assert ad_bridge.parse_imu_yaw_rate([0.0, 0.0, -0.33]) == pytest.approx(-0.33)
    assert ad_bridge.parse_imu_yaw_rate({"angular_velocity": {"x": 0.0, "y": 0.0, "z": 0.52}}) == pytest.approx(0.52)
    assert ad_bridge.parse_imu_yaw_rate({"yaw_rate_rad_s": -0.25}) == pytest.approx(-0.25)
    assert ad_bridge.parse_imu_yaw_rate("") is None
    assert ad_bridge.parse_imu_yaw_rate(None) is None
    assert ad_bridge.parse_imu_yaw_rate(float("nan")) is None

    # 2. Bridge packet extraction preserves angular_velocity and sets yaw_rate_rad_s only when available
    pkt_with_imu = ad_bridge.parse_autodrive_bridge_packet(
        {
            "V1 Linear Velocity": "3.0 0.0 0.0",
            "V1 Angular Velocity": "0,01 -0,02 0,42",
        }
    )
    assert pkt_with_imu["yaw_rate_rad_s"] == pytest.approx(0.42, abs=1e-4)

    pkt_no_imu = ad_bridge.parse_autodrive_bridge_packet({"V1 Linear Velocity": "3.0 0.0 0.0"})
    assert pkt_no_imu["yaw_rate_rad_s"] is None
    assert pkt_no_imu["angular_velocity"] == [0.0, 0.0, 0.0]

    # 3. AutoDriveUnityBridgeServer forwards yaw_rate_rad_s and writes & closes TelemetryRecorder
    log_path = tmp_path / "logs" / "autodrive_server.jsonl"
    server = ad_bridge.AutoDriveUnityBridgeServer(
        host="127.0.0.1",
        port=0,
        show_hud=False,
        compute_hz=1000.0,
        record_telemetry_path=str(log_path),
    )
    seen_yaw_rates = []
    orig_compute = server.brain.compute_lidar_camera_control

    def _spy_compute(*args, **kwargs):
        seen_yaw_rates.append(kwargs.get("yaw_rate_rad_s"))
        return orig_compute(*args, **kwargs)

    server.brain.compute_lidar_camera_control = _spy_compute
    try:
        b64_gz = _gzip_lidar_b64([4.5] * 1080)
        b64_img = _jpeg_b64()

        server._process_bridge_event(
            {
                "V1 Linear Velocity": "3.0 0.0 0.0",
                "V1 Position": "1.2 3.4 0.0",
                "V1 Orientation Quaternion": "0.0 0.0 0.0 1.0",
                "V1 Angular Velocity": "0.0 0.0 0.37",
                "V1 LIDAR Range Array": b64_gz,
                "V1 Front Camera Image": b64_img,
                "V1 Lap Count": "1",
                "V1 Collisions": "0",
            }
        )
        server._last_compute_ts = 0.0  # bypass compute_hz gate for second test packet
        server._process_bridge_event(
            {
                "V1 Linear Velocity": "3.2 0.0 0.0",
                "V1 Position": "1.5 3.4 0.0",
                "V1 Orientation Quaternion": "0.0 0.0 0.0 1.0",
                "V1 LIDAR Range Array": b64_gz,
                "V1 Front Camera Image": b64_img,
            }
        )
    finally:
        server.stop()

    assert seen_yaw_rates[0] == pytest.approx(0.37, abs=1e-4)
    assert seen_yaw_rates[1] is None
    assert server.telemetry_recorder is not None
    assert server.telemetry_recorder._closed is True

    records = load_telemetry_log(log_path)
    assert len(records) == 2
    assert records[0]["x"] == pytest.approx(1.2, abs=1e-4)
    assert records[0]["extra"]["yaw_rate_rad_s"] == pytest.approx(0.37, abs=1e-4)
    assert records[1]["extra"]["yaw_rate_rad_s"] is None
    summary = summarize_telemetry_log(records)
    assert summary["count"] == 2

    # 4. AutoDriveDirectBridge (client mode) forwards _on_imu yaw_rate_rad_s and records telemetry
    client_log = tmp_path / "autodrive_client.jsonl"
    bridge = ad_bridge.AutoDriveDirectBridge(
        host="127.0.0.1",
        port=4567,
        show_hud=False,
        compute_hz=1000.0,
        record_telemetry_path=str(client_log),
    )
    client_yaw_rates = []
    orig_client_compute = bridge.brain.compute_lidar_camera_control

    def _spy_client_compute(*args, **kwargs):
        client_yaw_rates.append(kwargs.get("yaw_rate_rad_s"))
        return orig_client_compute(*args, **kwargs)

    bridge.brain.compute_lidar_camera_control = _spy_client_compute
    try:
        bridge._on_lidar([4.5] * 1080)
        bridge._on_speed(2.8)
        bridge._on_ips({"x": 2.0, "y": -1.0, "yaw": 0.25})
        bridge._on_imu({"angular_velocity": {"x": 0.0, "y": 0.0, "z": -0.61}})
        bridge._process_latest()
    finally:
        bridge.stop()

    assert client_yaw_rates == [pytest.approx(-0.61, abs=1e-4)]
    assert bridge.telemetry_recorder is not None
    assert bridge.telemetry_recorder._closed is True
    client_records = load_telemetry_log(client_log)
    assert len(client_records) == 1
    assert client_records[0]["heading_rad"] == pytest.approx(0.25)
    assert client_records[0]["extra"]["yaw_rate_rad_s"] == pytest.approx(-0.61, abs=1e-4)


def test_cli_record_telemetry_arg_parsers_and_donkey_client_recording(tmp_path: Path):
    # 1. AutoDRIVE CLI parser
    ad_parser = ad_bridge.build_arg_parser()
    assert ad_parser.parse_args([]).record_telemetry is None
    ad_args = ad_parser.parse_args(["--mode", "server", "--record-telemetry", "logs/ad.jsonl"])
    assert ad_args.record_telemetry == "logs/ad.jsonl"

    # 2. DonkeyCar CLI parser
    dk_parser = donkey_cli.build_arg_parser()
    assert dk_parser.parse_args([]).record_telemetry is None
    dk_args = dk_parser.parse_args(["--record-telemetry", "logs/donkey.jsonl", "--no-viewer"])
    assert dk_args.record_telemetry == "logs/donkey.jsonl"
    assert dk_args.no_viewer is True

    # 3. DonkeyOnlineRaceClient telemetry recording & safe close lifecycle
    donkey_log = tmp_path / "donkey_run.jsonl"
    client = donkey_cli.DonkeyOnlineRaceClient(
        show_hud=False,
        no_viewer=True,
        record_telemetry_path=str(donkey_log),
    )
    try:
        sent_packets = []
        client.send_json = lambda p: sent_packets.append(p)
        client.in_scene = True
        client.scene_loaded = True
        client._config_sent = True

        img_b64 = _jpeg_b64()
        for step in range(3):
            ctrl = client.handle_packet(
                {
                    "msg_type": "telemetry",
                    "image": img_b64,
                    "speed": 2.2 + 0.1 * step,
                    "cte": 0.15 * (step - 1),
                    "hit": "none",
                    "pos_x": 1.0 + 0.5 * step,
                    "pos_z": 2.0,
                    "yaw": 0.05 * step,
                    "lidar": [6.0] * 90,
                }
            )
            assert ctrl is not None
    finally:
        client.close()
        client.close()  # idempotent double close on exit

    assert client.telemetry_recorder is not None
    assert client.telemetry_recorder._closed is True
    with pytest.raises(ValueError):
        client.telemetry_recorder.record(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    records = load_telemetry_log(donkey_log)
    assert len(records) == 3
    assert records[0]["x"] == pytest.approx(1.0)
    assert records[0]["y"] == pytest.approx(2.0)
    assert records[2]["x"] == pytest.approx(2.0)
    assert records[1]["extra"]["cte"] == pytest.approx(0.0)
    summary = summarize_telemetry_log(records)
    assert summary["count"] == 3
    assert summary["avg_speed_mps"] == pytest.approx(2.3, abs=1e-3)


def test_refactored_core_brain_edge_cases_and_helper_parity():
    angles = _angles_270()
    brain = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    try:
        # Short LiDAR scan triggers safe stop fallback
        short_out = brain.compute_lidar_camera_control(
            ranges=np.array([1.0, 2.0, 3.0], dtype=np.float32),
            angle_min=-1.0,
            angle_max=1.0,
            current_speed_mps=2.0,
            dt=0.02,
        )
        assert short_out.emergency_brake is True
        assert short_out.target_speed_mps == 0.0
        assert short_out.brake_norm == 1.0

        # Non-finite LiDAR readings are sanitized safely
        dirty_ranges = np.full(270, 5.0, dtype=np.float32)
        dirty_ranges[10] = float("nan")
        dirty_ranges[20] = float("inf")
        dirty_ranges[30] = -2.0
        clean_out = brain.compute_lidar_camera_control(
            ranges=dirty_ranges,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=2.5,
            dt=0.02,
        )
        assert math.isfinite(clean_out.steering_rad)
        assert math.isfinite(clean_out.target_speed_mps)
        assert abs(clean_out.steering_rad) <= brain.max_steer_rad

        # Direct helper sanity check
        prep = brain._preprocess_lidar_scan(dirty_ranges, float(angles[0]), float(angles[-1]))
        assert prep is not None
        proc_ranges, proc_angles, angle_inc = prep
        assert proc_ranges.shape == (270,)
        assert np.all(np.isfinite(proc_ranges))
        assert angle_inc > 0.0

        corridor = brain._estimate_corridor_clearance(proc_ranges, proc_angles)
        assert corridor["corridor_width_m"] >= 0.5
        d_corr, d_min_corr, d_curve_open = brain._estimate_curved_corridor_clearance(
            proc_ranges, proc_angles, clean_out.steering_rad, r_min=float(np.min(proc_ranges))
        )
        assert d_corr > 0.0 and d_min_corr > 0.0 and d_curve_open > 0.0
    finally:
        brain.close()
