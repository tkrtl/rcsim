import math
import struct
import sys
import types

import cv2
import numpy as np
import pytest

import fusion_and_controller as fc
from fusion_and_controller import (
    BevWhiteLineTracker,
    SensorFusionAndController,
    YOLOInferenceEngine,
    calculate_crc16_ccitt,
)
from perception_tracker import run_stage1_yolo_onnx
from sim_to_real_harness import DynamicSlipEstimator
from track_and_physics import AckermannVehicle


def _make_straight_lane_frame(w=320, h=240, road_val=60, line_val=235):
    img = np.full((h, w, 3), road_val, dtype=np.uint8)
    # Perspective-projected left & right white lines centered around x=160
    cv2.line(img, (18, int(h * 0.94)), (108, int(h * 0.50)), (line_val, line_val, line_val), 7)
    cv2.line(img, (w - 18, int(h * 0.94)), (w - 108, int(h * 0.50)), (line_val, line_val, line_val), 7)
    return img


def test_sign_priority_never_blocks_sign_stop_and_semantic_rules():
    ctl = SensorFusionAndController()
    ranges = np.full(len(ctl.relative_angles), 6.0, dtype=np.float32)

    # 1. sign_priority activates priority_timer
    ctl._update_semantic_sign_state_machine(
        0.02,
        [{"cls_id": 7, "cls_name": "sign_priority", "dist_m": 2.0, "theta_deg": 0.0}],
        ranges,
    )
    assert ctl.priority_timer > 0.0

    # 2. sign_stop < 2.6m clears priority_timer and triggers approach decel then hold
    ctl._update_semantic_sign_state_machine(
        0.02,
        [{"cls_id": 4, "cls_name": "sign_stop", "dist_m": 2.1, "theta_deg": 10.0}],
        ranges,
        strict_stop_hold=True,
    )
    assert ctl.priority_timer == 0.0
    assert ctl.stop_approach_active is True
    assert ctl.is_stopped_for_sign is False

    # Close-range widened bearing gate (44 deg < 48 deg) still triggers sign_stop
    ctl._update_semantic_sign_state_machine(
        0.02,
        [{"cls_id": 4, "cls_name": "sign_stop", "dist_m": 1.4, "theta_deg": 44.0}],
        ranges,
        current_speed=0.0,
        strict_stop_hold=True,
    )
    assert ctl.is_stopped_for_sign is True
    assert ctl.stop_timer == pytest.approx(ctl.stop_duration, abs=0.05)

    # 3. Pedestrian 0.35s hysteresis holds past 0.25s without flicker drop
    ctl.reset()
    ctl._update_semantic_sign_state_machine(
        0.02,
        [{"cls_id": 3, "cls_name": "pedestrian", "dist_m": 1.8, "theta_deg": 0.0}],
        ranges,
    )
    assert ctl.pedestrian_stop_active is True
    assert ctl.pedestrian_clear_timer == pytest.approx(0.35, abs=1e-6)
    ctl._update_semantic_sign_state_machine(0.25, [], ranges)
    assert ctl.pedestrian_stop_active is True
    ctl._update_semantic_sign_state_machine(0.15, [], ranges)
    assert ctl.pedestrian_stop_active is False

    # 4. Extended stopped red-light latch (> 4.5s when stationary)
    ctl.reset()
    ctl._update_semantic_sign_state_machine(
        0.02,
        [{"cls_id": 14, "cls_name": "light_red", "dist_m": 1.5, "theta_deg": 0.0}],
        ranges,
        current_speed=0.0,
    )
    assert ctl.red_light_latched is True
    ctl._update_semantic_sign_state_machine(4.8, [], ranges, current_speed=0.0)
    assert ctl.red_light_latched is True

    # 5. Crosswalk floor removed (no max(2.25, ...) floor) & mid-lane parking disabled when flag=False
    ctl.reset()
    veh = AckermannVehicle(x=3.5, y=2.2, heading=0.0)
    veh.speed = 2.0
    ctl.update_controller(
        0.02,
        veh,
        ranges,
        [
            {"cls_id": 5, "cls_name": "sign_crosswalk", "dist_m": 1.8, "theta_deg": 0.0},
            {"cls_id": 6, "cls_name": "sign_parking", "dist_m": 2.0, "theta_deg": -20.0},
        ],
        is_autonomous=True,
        parking_maneuver_enabled=False,
    )
    assert ctl.is_parked is False
    assert ctl.parking_search_active is False
    assert 0.80 <= veh.target_speed < 2.25


def test_fuse_camera_lidar_calibration_phantom_rejection_and_pole_rescue():
    ctl = SensorFusionAndController()
    ranges = np.full(len(ctl.relative_angles), 11.0, dtype=np.float32)

    # 1. Sign ref_h_m=0.52m (pole+panel) calibration & LiDAR trust when in reasonable range
    center_idx = len(ctl.relative_angles) // 2
    r_sign = ranges.copy()
    r_sign[center_idx - 2 : center_idx + 3] = 2.1
    # box_h = 65px -> vis_dist = 0.52 * 337.14 / 65 = 2.70m; LiDAR=2.1m (~0.78*vis) trusted!
    fused_sign = ctl.fuse_camera_lidar(
        [[300, 175, 340, 240, 0.90, 4]], r_sign, apply_tracking=False
    )
    assert len(fused_sign) == 1
    assert fused_sign[0]["dist_m"] == pytest.approx(2.1, abs=0.1)

    # 2. Phantom pedestrian in open 11m corridor gets lidar_confirmed=False and is ignored by FSM
    fused_phantom = ctl.fuse_camera_lidar(
        [[300, 220, 340, 340, 0.88, 3]], ranges, apply_tracking=False
    )
    assert fused_phantom[0]["lidar_confirmed"] is False
    ctl._update_semantic_sign_state_machine(0.02, fused_phantom, ranges)
    assert ctl.pedestrian_stop_active is False

    # 3. Pole HSV traffic-light rescue on tall pedestrian(3)/sign_stop(4) crop
    frame = np.full((240, 320, 3), 120, dtype=np.uint8)
    # Dark pole housing (x=140..170, y=40..145 -> h=105, w=30 -> h/w=3.5 > 1.6) with bright red upper lamp
    frame[40:145, 140:170] = (20, 20, 20)
    cv2.circle(frame, (155, 58), 9, (10, 10, 255), -1)
    rescued_cls, rescued_conf = YOLOInferenceEngine._rescue_pole_traffic_light(
        frame, 140, 40, 170, 145, 3, 0.65
    )
    assert rescued_cls == 14
    assert rescued_conf >= 0.75


def test_bev_tracker_diagonal_shadow_glare_zebra_and_normal_offset():
    tracker = BevWhiteLineTracker()
    assert tracker.lane_width_m == pytest.approx(2.4, abs=1e-6)

    # 1. Synthetic straight lane with sharp diagonal shadow band + bright (+78) glare band
    shadow_glare = _make_straight_lane_frame(w=320, h=240, road_val=60, line_val=230).astype(np.int16)
    yy, xx = np.mgrid[0:240, 0:320]
    shadow_band = (yy > (0.45 * xx + 50)) & (yy < (0.45 * xx + 110))
    glare_band = (yy > (0.55 * xx - 15)) & (yy < (0.55 * xx + 35))
    shadow_glare[shadow_band] = np.clip(shadow_glare[shadow_band] - 32, 0, 255)
    shadow_glare[glare_band] = np.clip(shadow_glare[glare_band] + 78, 0, 255)
    shadow_frame = shadow_glare.astype(np.uint8)

    res_sg = tracker.process_frame(shadow_frame, speed_mps=3.0)
    assert res_sg["valid"] is True
    assert res_sg["mode"] == "BOTH_LINES"
    assert abs(res_sg["steer_rad"]) < 0.05, f"Shadow/glare spike steered to {res_sg['steer_rad']}"

    # 2. Synthetic zebra crossing & stop bar across straight lane
    tracker.reset()
    zebra_frame = _make_straight_lane_frame(w=320, h=240, road_val=55, line_val=235)
    for x0 in range(62, 252, 24):
        cv2.rectangle(zebra_frame, (x0, 145), (x0 + 13, 185), (235, 235, 235), -1)
    cv2.rectangle(zebra_frame, (55, 195), (265, 206), (235, 235, 235), -1)

    res_zebra = tracker.process_frame(zebra_frame, speed_mps=2.5)
    assert res_zebra["valid"] is True
    assert abs(res_zebra["steer_rad"]) < 0.05, f"Zebra/stop bar disturbed steer: {res_zebra['steer_rad']}"

    # 3. Single-line recovery curved normal offset: x_c(y) = x_s(y) +/- 0.5*W*hypot(1, dx/dy)
    # Curve with slope dx/dy = 1.0 -> offset must be 0.5 * W * sqrt(2) > 0.5 * W
    left_fit = np.array([0.0, 1.0, 40.0], dtype=np.float64)
    c_fit = BevWhiteLineTracker._normal_offset_center_fit(left_fit, +1.0, lane_width_px=190.0, bev_h=240)
    expected_x = np.polyval(left_fit, 120.0) + 0.5 * 190.0 * math.hypot(1.0, 1.0)
    assert float(np.polyval(c_fit, 120.0)) == pytest.approx(expected_x, abs=0.5)

    # 4. Stanley speed normalization: higher speed reduces lateral gain magnitude
    offcenter_frame = _make_straight_lane_frame(w=320, h=240, road_val=60, line_val=235)
    offcenter_frame = np.roll(offcenter_frame, shift=18, axis=1)
    tracker.reset()
    res_slow = tracker.process_frame(offcenter_frame, speed_mps=1.2)
    tracker.reset()
    res_fast = tracker.process_frame(offcenter_frame, speed_mps=5.5)
    assert res_slow["valid"] is True and res_fast["valid"] is True
    assert abs(res_fast["steer_rad"]) < abs(res_slow["steer_rad"])


def test_grip_cap_live_slip_ttc_floor_removal_and_config_sync():
    custom_cfg = {
        "control": {"k_steer": 2.6, "v_min_mps": 1.1, "v_max_mps": 5.8, "throttle_max": 0.50},
        "track": {"lane_width_m": 2.4},
        "realism": {"tire_grip_mu": 0.55, "esc_lag_sec": 0.06},
    }
    ctl = SensorFusionAndController(cfg=custom_cfg)
    assert isinstance(ctl.slip_estimator, DynamicSlipEstimator)
    assert ctl.k_steer == pytest.approx(2.6)
    assert ctl.v_min_mps == pytest.approx(1.1)
    assert ctl.v_max_mps == pytest.approx(5.8)

    angles = ctl.relative_angles

    # 1. Grip cap & width-adaptive curved braking in update_controller
    turn_scan = np.full(len(angles), 6.0, dtype=np.float32)
    turn_scan[angles < -math.radians(6.0)] = 1.15
    turn_scan[angles > math.radians(38.0)] = 1.25

    veh_no_slip = AckermannVehicle(x=3.5, y=2.2, heading=0.0)
    veh_no_slip.speed = 3.5
    veh_no_slip.yaw_rate_rps = 3.5 / 0.32 * math.tan(0.35)  # no understeer deficit
    ctl.update_controller(0.02, veh_no_slip, turn_scan, [], is_autonomous=True)
    kappa = abs(math.tan(veh_no_slip.target_steer)) / veh_no_slip.L
    v_grip_bound = math.sqrt((0.55 * 9.81) / max(0.05, kappa))
    assert veh_no_slip.target_speed <= v_grip_bound + 0.05

    # 2. Live slip compensation increases steering when yaw_rate_rps shows understeer at > 1.5 m/s
    ctl_slip = SensorFusionAndController(cfg=custom_cfg)
    veh_understeer = AckermannVehicle(x=3.5, y=2.2, heading=0.0)
    veh_understeer.speed = 3.5
    veh_understeer.yaw_rate_rps = 0.25  # severe understeer deficit
    ctl_slip.update_controller(0.02, veh_understeer, turn_scan, [], is_autonomous=True)
    assert abs(veh_understeer.target_steer) > abs(veh_no_slip.target_steer)

    # 3. Removed 0.75m TTC floor: close front-left obstacle at 0.48m triggers emergency brake
    #    even when steered away so curved tube is empty
    ctl_ttc = SensorFusionAndController()
    veh_fast = AckermannVehicle(x=3.5, y=2.2, heading=0.0)
    veh_fast.speed = 3.0
    ttc_scan = np.full(len(angles), 6.0, dtype=np.float32)
    ttc_scan[(angles >= math.radians(15.0)) & (angles <= math.radians(30.0))] = 0.48
    tel_ttc = ctl_ttc.update_controller(0.02, veh_fast, ttc_scan, [], is_autonomous=True)
    assert tel_ttc["min_front_dist_m"] < 0.75
    assert tel_ttc["emergency_brake"] is True

    # 4. Bounded narrow gap chord width rejection (< 0.78m when background is deep)
    ctl_pinch = SensorFusionAndController()
    pinch_scan = np.full(len(angles), 5.0, dtype=np.float32)
    pinch_scan[(angles >= math.radians(-35.0)) & (angles <= math.radians(-14.0))] = 0.85
    pinch_scan[(angles >= math.radians(14.0)) & (angles <= math.radians(35.0))] = 0.85
    _, _, _, _, _, meta_pinch = ctl_pinch.compute_follow_the_gap(pinch_scan, vehicle_speed=2.0)
    assert meta_pinch["passable_width_m"] < 0.78


def test_yolo_inference_engine_iobinding_cuda_graph_parity_and_skip_warmup():
    eng_fast = YOLOInferenceEngine(skip_warmup=True)
    assert eng_fast.is_real_model is True
    assert eng_fast.is_onnx is True
    assert eng_fast.skip_warmup is True
    assert eng_fast.last_infer_ms == 0.0  # warmup skipped

    # Never call plain session.run() when CUDA Graph is active
    if eng_fast._cuda_graph_enabled:
        assert eng_fast._det_io_binding is not None
        orig_run = eng_fast.onnx_session.run

        def _forbid_plain_run(*_a, **_kw):
            raise AssertionError("Plain session.run() must never be called when enable_cuda_graph='1'")

        eng_fast.onnx_session.run = _forbid_plain_run
        try:
            img = np.full((640, 640, 3), 90, dtype=np.uint8)
            dets_cg = eng_fast.detect(img, pure_onnx=True)
            assert isinstance(dets_cg, list)
        finally:
            eng_fast.onnx_session.run = orig_run

    # Numerical parity against baseline run_stage1_yolo_onnx on CPU session
    import onnxruntime as ort
    img_test = _make_straight_lane_frame(w=640, h=640, road_val=80, line_val=230)
    cpu_sess = ort.InferenceSession(eng_fast.model_path, providers=["CPUExecutionProvider"])
    base_dets, _ = run_stage1_yolo_onnx(
        onnx_session=cpu_sess,
        input_name=eng_fast.input_name,
        output_name=eng_fast.output_name,
        input_hw=eng_fast.det_input_hw,
        frame_bgr=img_test,
        conf_thresh=eng_fast.conf_thresh,
        iou_thresh=eng_fast.iou_thresh,
        stage1_names=eng_fast.stage1_names,
        name_to_cls_id=fc.NAME_TO_CLS_ID,
    )
    eng_dets = eng_fast.detect(img_test, pure_onnx=True)
    assert len(eng_dets) == len(base_dets)
    for d_e, d_b in zip(eng_dets, base_dets):
        assert d_e[5] == d_b[5]
        assert abs(d_e[4] - d_b[4]) <= 1e-3


def test_esp32_serial_hardening_disconnect_reconnect_and_safe_stop(monkeypatch):
    fake_now = [10.0]
    monkeypatch.setattr(fc.time, "monotonic", lambda: fake_now[0])

    created_ports = []

    class _FakeSerial:
        def __init__(self, port, baudrate=115200, timeout=0.01, write_timeout=None):
            self.port = port
            self.baudrate = baudrate
            self.timeout = timeout
            self.write_timeout = write_timeout
            self.closed = False
            self.fail_writes = False
            self.written = []
            created_ports.append(self)

        def write(self, data):
            if self.fail_writes:
                raise OSError("UART write timeout")
            self.written.append(bytes(data))
            return len(data)

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "serial", types.SimpleNamespace(Serial=_FakeSerial))

    ctl = SensorFusionAndController(serial_port="COM_TEST")
    assert len(created_ports) == 1
    assert created_ports[0].write_timeout == pytest.approx(0.02)
    assert ctl.serial_connected is True

    # 3 consecutive write errors close the broken handle & record error
    port1 = ctl.serial_conn
    port1.fail_writes = True
    for _ in range(2):
        ctl._build_esp32_packet(True, False, False, 1.5, 0.0, 4.0, 0.0, 0)
        assert ctl.serial_conn is port1  # < 3 errors yet
    ctl._build_esp32_packet(True, False, False, 1.5, 0.0, 4.0, 0.0, 0)
    assert port1.closed is True
    assert ctl.serial_conn is None
    assert ctl.serial_connected is False
    assert "UART write timeout" in ctl.serial_error

    # Cooldown (< 2.0s) prevents immediate reconnect spam; >= 2.0s reconnects cleanly
    fake_now[0] = 10.5
    ctl._build_esp32_packet(True, False, False, 1.0, 0.0, 4.0, 0.0, 0)
    assert len(created_ports) == 1
    assert ctl.serial_conn is None

    fake_now[0] = 12.2
    ctl._build_esp32_packet(True, False, False, 1.0, 0.0, 4.0, 0.0, 0)
    assert len(created_ports) == 2
    assert ctl.serial_conn is created_ports[1]
    assert ctl.serial_connected is True

    # Telemetry exposes serial_connected & serial_error; close() sends AA 55 zero-speed safe-stop
    veh = AckermannVehicle(x=3.5, y=2.2, heading=0.0)
    ranges = np.full(len(ctl.relative_angles), 6.0, dtype=np.float32)
    tel = ctl.update_controller(0.02, veh, ranges, [], is_autonomous=True)
    assert tel["serial_connected"] is True
    assert tel["serial_error"] == ""

    ctl.close()
    assert ctl.serial_conn is None
    assert ctl.serial_connected is False
    assert created_ports[1].closed is True
    safe_pkt = created_ports[1].written[-1]
    assert len(safe_pkt) == 16
    assert safe_pkt[:2] == b"\xaa\x55"
    h0, h1, flags, speed_mms, steer_mrad, _, _, _, _ = struct.unpack("<BBBhhHhHB", safe_pkt[:14])
    assert (h0, h1) == (0xAA, 0x55)
    assert (flags & (1 << 2)) != 0  # emergency_brake bit set
    assert speed_mms == 0
    assert steer_mrad == 0
    assert struct.unpack("<H", safe_pkt[14:])[0] == calculate_crc16_ccitt(safe_pkt[:14])
