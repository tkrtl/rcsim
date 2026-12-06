import copy
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from config import load_config
from core_racing_brain import CoreRacingBrain, VisualDetection, YOLO11nFastDetector
from perception_tracker import run_stage1_yolo_onnx


def _angles_270() -> np.ndarray:
    return np.linspace(-math.radians(135.0), math.radians(135.0), 270, dtype=np.float32)


class _DummyDetector:
    def __init__(self, dets=None):
        self.dets = list(dets or [])
        self.active_provider = "Dummy"
        self.last_infer_ms = 0.0

    def get_intrinsics(self, img_w: int, img_h: int):
        fx = (img_w / 2.0) / math.tan(math.radians(87.0 / 2.0))
        return fx, img_w / 2.0

    def infer(self, _frame_bgr):
        return list(self.dets)


def test_friction_circle_lateral_grip_cap():
    cfg_low = copy.deepcopy(load_config())
    cfg_low["realism"]["tire_grip_mu"] = 0.35
    cfg_low["realism"]["esc_lag_sec"] = 0.08
    cfg_low["realism"]["servo_latency_sec"] = 0.04
    cfg_low["vehicle"]["length_m"] = 0.48

    cfg_high = copy.deepcopy(load_config())
    cfg_high["realism"]["tire_grip_mu"] = 0.95

    brain_low = CoreRacingBrain(cfg=cfg_low, async_inference=False, detector=_DummyDetector())
    brain_high = CoreRacingBrain(cfg=cfg_high, async_inference=False, detector=_DummyDetector())
    try:
        assert brain_low.tire_grip_mu == pytest.approx(0.35)
        assert brain_low.esc_lag_sec == pytest.approx(0.08)
        assert brain_low.servo_latency_sec == pytest.approx(0.04)
        assert brain_low.car_length_m == pytest.approx(0.48)

        steer = math.radians(20.0)
        v_low, _, _ = brain_low._compute_target_speed_and_pedals(
            now=10.0,
            steer_rad=steer,
            current_speed_mps=3.5,
            d_corridor=6.0,
            d_curve_open=6.0,
            d_flank=2.5,
            d_front_q=5.0,
            corridor_width_m=3.0,
            r_min=2.5,
            passable_width_m=2.5,
            is_blockade=False,
            overtake_active=False,
            ped_or_red_stop=False,
            speed_mult=1.0,
            tail_target_speed=None,
            dt=0.02,
        )
        v_high, _, _ = brain_high._compute_target_speed_and_pedals(
            now=10.0,
            steer_rad=steer,
            current_speed_mps=3.5,
            d_corridor=6.0,
            d_curve_open=6.0,
            d_flank=2.5,
            d_front_q=5.0,
            corridor_width_m=3.0,
            r_min=2.5,
            passable_width_m=2.5,
            is_blockade=False,
            overtake_active=False,
            ped_or_red_stop=False,
            speed_mult=1.0,
            tail_target_speed=None,
            dt=0.02,
        )
        kappa = abs(math.tan(steer)) / brain_low.wheelbase_m
        max_lat_low = math.sqrt((0.35 * 9.81) / kappa)
        assert v_low <= max_lat_low + 1e-6
        assert v_low < v_high

        # Higher longitudinal braking demand tightens available lateral friction circle grip
        v_cruise = brain_low._compute_friction_circle_grip_cap(steer, 2.0, 2.0, dt=0.02)
        v_trail_brake = brain_low._compute_friction_circle_grip_cap(steer, 5.0, 1.0, dt=0.02)
        assert v_trail_brake < v_cruise
    finally:
        brain_low.close()
        brain_high.close()


def test_curved_corridor_ttc_no_075_blindspot_and_circular_arc():
    angles = _angles_270()
    brain = CoreRacingBrain(async_inference=False, detector=_DummyDetector())
    try:
        # 1. When abs(steer) > 0.06 and in_curve_tube is empty, d_min_corridor MUST NOT clamp up to 0.75m
        ranges = np.full(270, 5.0, dtype=np.float32)
        # Place close obstacle inside tangent cone (+12 deg) at 0.45m (outside curved tube or at side)
        cone_mask = (angles >= math.radians(8.0)) & (angles <= math.radians(16.0))
        ranges[cone_mask] = 0.45
        _, d_min_corr, _ = brain._estimate_curved_corridor_clearance(
            ranges, angles, steer_rad=math.radians(18.0), r_min=0.45
        )
        assert d_min_corr <= 0.45 + 1e-4

        # 2. Speed-aware stopping gate: at 4.5 m/s, 1.1m wall has TTC=0.244s < 0.28s and d_stop > 1.1m -> emergency!
        wall_ranges = np.full(270, 1.10, dtype=np.float32)
        out_fast = brain.compute_lidar_camera_control(
            ranges=wall_ranges,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=4.5,
            dt=0.02,
        )
        assert out_fast.emergency_brake is True
        assert out_fast.throttle_norm <= 0.0

        # 3. Exact circular arc detects obstacle along tight R = 1/kappa arc at x=0.55m, y=R - sqrt(R^2 - x^2)
        steer_tight = math.radians(24.0)
        kappa = math.tan(steer_tight) / brain.wheelbase_m
        R = 1.0 / kappa
        arc_x = 0.55
        arc_y = R - math.sqrt(max(0.0, R * R - arc_x * arc_x))
        arc_ang = math.atan2(arc_y, arc_x)
        arc_dist = math.hypot(arc_x, arc_y)
        arc_scan = np.full(270, 6.0, dtype=np.float32)
        arc_scan[np.abs(angles - arc_ang) < math.radians(4.0)] = arc_dist
        _, d_min_arc, d_curve_arc = brain._estimate_curved_corridor_clearance(
            arc_scan, angles, steer_rad=steer_tight, r_min=arc_dist
        )
        assert d_min_arc <= arc_dist + 0.02
        assert d_curve_arc <= arc_dist + 0.02
    finally:
        brain.close()


def test_zero_throttle_stop_and_gap_chord_pinch_width():
    cfg = copy.deepcopy(load_config())
    cfg["semantics"]["crosswalk_speed_multiplier"] = 0.0
    brain = CoreRacingBrain(cfg=cfg, async_inference=False, detector=_DummyDetector())
    try:
        # 1. Zero target speed / speed_mult == 0.0 -> throttle_norm == 0.0, brake_norm > 0
        vt, th, br = brain._compute_target_speed_and_pedals(
            now=5.0,
            steer_rad=0.0,
            current_speed_mps=0.0,
            d_corridor=4.0,
            d_curve_open=4.0,
            d_flank=2.0,
            d_front_q=4.0,
            corridor_width_m=2.4,
            r_min=2.0,
            passable_width_m=2.0,
            is_blockade=False,
            overtake_active=False,
            ped_or_red_stop=False,
            speed_mult=0.0,
            tail_target_speed=None,
        )
        assert vt == 0.0
        assert th == 0.0
        assert br > 0.0

        # Donkey control zero speed_mult also outputs zero throttle and positive brake
        brain.crosswalk_slow_until = brain._clock + 2.0
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        dk_stop = brain.compute_donkey_control(frame_bgr=frame, current_speed=0.0, lidar_ranges=[6.0] * 90, dt=0.02)
        assert dk_stop.target_speed_mps == 0.0
        assert dk_stop.throttle_norm == 0.0
        assert dk_stop.brake_norm > 0.0

        # 2. Gap chord width between bounding rays (best_start-1, best_end+1)
        fov_angles = np.linspace(-math.radians(78.0), math.radians(78.0), 157, dtype=np.float32)
        fov_ranges = np.full(157, 1.0, dtype=np.float32)
        # Open corridor from -8 deg to +8 deg at 3.0m, bounded by 1.0m obstacles at -9 and +9 deg
        open_idx = np.abs(fov_angles) <= math.radians(8.0)
        fov_ranges[open_idx] = 3.0
        _, passable_w, is_blockade = brain._select_gap_steering(
            fov_angles=fov_angles,
            fov_ranges=fov_ranges,
            masked_ranges=fov_ranges.copy(),
            fov_limit=math.radians(78.0),
            r_min=1.0,
            min_idx=0,
            d_front_center=1.5,
            d_left=1.0,
            d_right=1.0,
            corridor_bias=0.0,
            overtake_active=False,
            overtake_angle=0.0,
        )
        # Chord between (1.0m @ -9 deg) and (1.0m @ +9 deg) is 2*1.0*sin(9 deg) ~= 0.313m < 0.78m
        assert passable_w == pytest.approx(2.0 * 1.0 * math.sin(math.radians(9.0)), abs=0.05)
        assert is_blockade is True

        # 3. Close inner wall repulsion (< 0.55m) is NOT attenuated by opposing gap
        steer_close, _, _ = brain._select_gap_steering(
            fov_angles=fov_angles,
            fov_ranges=np.full(157, 5.0, dtype=np.float32),
            masked_ranges=np.full(157, 5.0, dtype=np.float32),
            fov_limit=math.radians(78.0),
            r_min=0.45,
            min_idx=0,
            d_front_center=5.0,
            d_left=0.45,
            d_right=2.0,
            corridor_bias=-0.25,
            overtake_active=False,
            overtake_angle=0.0,
            d_flank=0.45,
        )
        assert steer_close <= -0.25 + 1e-3
    finally:
        brain.close()


def test_semantic_priority_stop_strict_hold_no_entry_hsv_ped_parking():
    brain = CoreRacingBrain(async_inference=False, detector=_DummyDetector())
    try:
        def _det(cls_id, name, deg, dist, x1=300, y1=200, x2=340, y2=260):
            rad = math.radians(deg)
            return VisualDetection(
                x1=x1, y1=y1, x2=x2, y2=y2, conf=0.90,
                cls_id=cls_id, cls_name=name,
                theta_min=rad - 0.05, theta_max=rad + 0.05, theta_center=rad,
                est_dist_m=dist,
            )

        # 1. sign_priority MUST NOT suppress sign_stop, and clears priority_until
        brain._evaluate_semantic_rules(now=10.0, detections=[_det(7, "sign_priority", 0.0, 2.0)])
        assert brain.priority_until > 10.0
        hold, emerg, _, _ = brain._evaluate_semantic_rules(
            now=10.2, detections=[_det(4, "sign_stop", 0.0, 1.5)]
        )
        assert hold is True
        assert emerg is False
        assert brain.priority_until == 0.0

        # 2. strict_stop_hold: approach decel (< 2.4m), speed-gated 3.0s hold (<= 0.15 m/s), emergency_brake=True
        brain.reset_launch_grace()
        assert brain.priority_until == 0.0
        assert brain.stop_hold_until == 0.0
        hold_app, _, _, _ = brain._evaluate_semantic_rules(
            now=20.0,
            detections=[_det(4, "sign_stop", 5.0, 2.1)],
            current_speed_mps=3.0,
            strict_stop_hold=True,
        )
        assert hold_app is False
        assert brain.stop_approach_active is True

        # Trigger stop at <= 1.6m while still moving at 1.2 m/s -> hold timer must NOT decrement while moving
        hold_move, _, _, _ = brain._evaluate_semantic_rules(
            now=20.2,
            detections=[_det(4, "sign_stop", 5.0, 1.4)],
            current_speed_mps=1.2,
            dt=0.5,
            strict_stop_hold=True,
        )
        assert hold_move is True
        assert brain._stop_hold_remaining == pytest.approx(3.0, abs=1e-6)

        # Stop completely (<= 0.15 m/s) for 3.0s -> releases after 3.0s
        for k in range(30):
            hold_step, _, _, _ = brain._evaluate_semantic_rules(
                now=20.3 + k * 0.1,
                detections=[],
                current_speed_mps=0.05,
                dt=0.1,
                strict_stop_hold=True,
            )
        assert hold_step is False

        # In compute_lidar_camera_control, stop_sign_hold sets emergency_brake=True (2 frames for min_hits=2 tracker)
        brain.reset_launch_grace()
        brain.detector = _DummyDetector([_det(4, "sign_stop", 0.0, 1.4, x1=280, y1=200, x2=360, y2=280)])
        angles = _angles_270()
        for _ in range(2):
            ctrl_stop = brain.compute_lidar_camera_control(
                ranges=np.full(270, 5.0, dtype=np.float32),
                angle_min=float(angles[0]),
                angle_max=float(angles[-1]),
                current_speed_mps=2.0,
                camera_frame_bgr=np.zeros((640, 640, 3), dtype=np.uint8),
                dt=0.02,
                strict_stop_hold=True,
            )
        assert ctrl_stop.target_speed_mps == 0.0
        assert ctrl_stop.throttle_norm == 0.0
        assert ctrl_stop.emergency_brake is True

        # 3. no_entry_sector rotates with yaw_delta_rad
        brain.reset_launch_grace()
        brain._evaluate_semantic_rules(now=30.0, detections=[_det(10, "sign_no_entry", 0.0, 2.0)])
        ne_before = brain.no_entry_sector
        brain._evaluate_semantic_rules(now=30.1, detections=[], yaw_delta_rad=0.25, dt=0.1)
        assert brain.no_entry_sector[0] == pytest.approx(ne_before[0] - 0.25, abs=1e-6)
        assert brain.no_entry_sector[1] == pytest.approx(ne_before[1] - 0.25, abs=1e-6)

        # 4. Stopped red_light_latched extends >= 4.5s and unlatches on green
        brain.reset_launch_grace()
        brain._evaluate_semantic_rules(now=40.0, detections=[_det(14, "light_red", 0.0, 1.5)], current_speed_mps=0.0)
        assert brain.red_light_latched is True
        _, emerg_wait, _, _ = brain._evaluate_semantic_rules(now=43.8, detections=[], current_speed_mps=0.0)
        assert emerg_wait is True
        assert brain.red_light_latched is True
        _, emerg_green, _, _ = brain._evaluate_semantic_rules(
            now=44.0, detections=[_det(16, "light_green", 0.0, 2.0)], current_speed_mps=0.0
        )
        assert emerg_green is False
        assert brain.red_light_latched is False

        # 5. Tall-pole HSV traffic light rescue on pedestrian(3) / sign_stop(4) when h/w > 1.6
        pole_img = np.full((160, 120, 3), 200, dtype=np.uint8)
        cv2.rectangle(pole_img, (40, 10), (80, 95), (25, 25, 25), -1)  # dark housing
        cv2.circle(pole_img, (60, 28), 8, (0, 0, 255), -1)  # bright red top lamp in BGR
        rescued_id, _, rescued_name = YOLO11nFastDetector._rescue_tall_pole_traffic_light(
            pole_img, 40, 10, 80, 145, cid=3, conf=0.65
        )
        assert rescued_id == 14
        assert rescued_name == "light_red"

        # 6. Phantom pedestrian(3) fails lidar_confirmed and does not leak stale True on missed frame
        brain.reset_launch_grace()
        phantom_ped = _det(3, "pedestrian", 0.0, 1.5)
        open_ranges = np.full(270, 10.5, dtype=np.float32)
        brain._fuse_detections_with_lidar([phantom_ped], open_ranges, angles)
        assert phantom_ped.lidar_confirmed is False
        _, emerg_phantom, _, _ = brain._evaluate_semantic_rules(now=50.0, detections=[phantom_ped])
        assert emerg_phantom is False

        # Missed frame in temporal tracker must not fabricate lidar_confirmed=True
        brain.detection_tracker.min_hits = 1
        frame_dummy = np.zeros((160, 160, 3), dtype=np.uint8)
        tracked_1 = brain._apply_temporal_tracking([phantom_ped], frame_dummy)
        assert len(tracked_1) == 1 and tracked_1[0].lidar_confirmed is False
        brain._last_tracked_detections = tracked_1
        tracked_2 = brain._apply_temporal_tracking([], frame_dummy)
        assert len(tracked_2) == 1 and tracked_2[0].lidar_confirmed is False

        # 7. Mid-lane sign_parking does NOT stop on uniform corridor without right-side bay pocket
        brain.reset_launch_grace()
        uniform_corridor = np.full(270, 1.2, dtype=np.float32)
        uniform_corridor[np.abs(angles) < math.radians(20.0)] = 6.0
        brain._evaluate_semantic_rules(
            now=60.0, detections=[_det(6, "sign_parking", -15.0, 1.8)], proc_ranges=uniform_corridor, angles=angles
        )
        assert brain.parking_until == 0.0

        # Genuine right-side recessed bay pocket triggers parking
        bay_scan = uniform_corridor.copy()
        bay_scan[(angles >= -math.radians(75.0)) & (angles <= -math.radians(40.0))] = 2.1
        brain._evaluate_semantic_rules(
            now=60.2, detections=[], proc_ranges=bay_scan, angles=angles
        )
        assert brain.parking_until > 60.2

        # 8. reset_launch_grace clears all semantic latches
        brain.throttle_max = 0.85
        brain.red_light_latched = True
        brain.stop_hold_until = 999.0
        brain.priority_until = 999.0
        brain.no_entry_until = 999.0
        brain.reset_launch_grace()
        assert brain.throttle_max == pytest.approx(brain._default_throttle_max)
        assert brain.red_light_latched is False
        assert brain.stop_hold_until == 0.0
        assert brain.priority_until == 0.0
        assert brain.no_entry_until == 0.0
        assert brain.parking_until == 0.0
    finally:
        brain.close()


def test_donkey_high_speed_corridor_avoid_and_multi_rival_di():
    # 1. DI detector=None/custom + skip_warmup=True + multi-rival opponents_rel_xy
    brain = CoreRacingBrain(async_inference=False, detector=_DummyDetector(), skip_warmup=True)
    try:
        angles = _angles_270()
        open_scan = np.full(270, 8.0, dtype=np.float32)
        out_single = brain.compute_lidar_camera_control(
            ranges=open_scan,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=2.5,
            dt=0.02,
            opponents_rel_xy=[(2.2, 0.35)],
        )
        brain.reset_launch_grace()
        out_multi = brain.compute_lidar_camera_control(
            ranges=open_scan,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=2.5,
            dt=0.02,
            opponents_rel_xy=[(2.2, 0.35), (1.3, 0.0)],
        )
        assert out_multi.min_front_dist_m <= 1.35
        assert out_multi.target_speed_mps < out_single.target_speed_mps
        assert abs(out_multi.steering_rad) > abs(out_single.steering_rad)

        # 2. Donkey high-speed respects v_max_mps & lateral grip cap
        lane_frame = np.full((120, 160, 3), 55, dtype=np.uint8)
        cv2.line(lane_frame, (10, 118), (58, 60), (245, 245, 245), 3)
        cv2.line(lane_frame, (150, 118), (102, 60), (245, 245, 245), 3)
        ctrl_fast = brain.compute_donkey_control(
            frame_bgr=lane_frame, current_speed=2.0, lidar_ranges=[8.0] * 90, dt=0.05
        )
        assert ctrl_fast.target_speed_mps > 3.0
        assert ctrl_fast.target_speed_mps <= brain.v_max_mps

        # 3. Corridor lateral overlap filters out side cones and uses max instead of sum
        brain.reset_launch_grace()
        off_corridor_cone = VisualDetection(
            x1=10, y1=60, x2=30, y2=90, conf=0.9, cls_id=2, cls_name="traffic_cone",
            theta_min=0.55, theta_max=0.65, theta_center=0.60, est_dist_m=2.5,  # lat_off = 1.41m > 0.85m
        )
        brain.detector = _DummyDetector([off_corridor_cone])
        ctrl_side = brain.compute_donkey_control(
            frame_bgr=lane_frame, current_speed=2.0, lidar_ranges=[6.0] * 90, dt=0.05
        )
        brain.reset_launch_grace()
        brain.detector = _DummyDetector([])
        ctrl_clean = brain.compute_donkey_control(
            frame_bgr=lane_frame, current_speed=2.0, lidar_ranges=[6.0] * 90, dt=0.05
        )
        assert ctrl_side.steering_norm == pytest.approx(ctrl_clean.steering_norm, abs=1e-5)

        # 4. Donkey stall threshold: < 0.20 m/s for 0.6s triggers recovery
        brain.reset_launch_grace(0.0)
        brain.launch_grace_until = brain._clock - 1.0
        brain.last_cmd_throttle = 0.40
        rec_triggered = False
        for _ in range(8):  # 0.8s > 0.6s
            out_s = brain.compute_donkey_control(
                frame_bgr=lane_frame, current_speed=0.12, lidar_ranges=[6.0] * 90, dt=0.10
            )
            if out_s.in_recovery:
                rec_triggered = True
                break
        assert rec_triggered is True
    finally:
        brain.close()


def test_yolo_detector_iobinding_parity_and_stage2_skip(monkeypatch):
    model_file = Path(__file__).resolve().parent.parent / "models" / "best_detector.onnx"
    if not model_file.is_file():
        pytest.skip("models/best_detector.onnx not found")

    det = YOLO11nFastDetector(cfg=load_config(), skip_warmup=True)
    assert det.onnx_session is not None

    # Render a realistic test image (or synthetic scene) and compare IOBinding vs run_stage1_yolo_onnx
    img = np.full((640, 640, 3), 70, dtype=np.uint8)
    cv2.rectangle(img, (260, 220), (380, 420), (35, 35, 220), -1)

    if det._use_iobinding and det._io_binding is not None:
        raw_io, _ = det._run_stage1_iobinding(img)
        if not det._cuda_graph_enabled:
            raw_ref, _ = run_stage1_yolo_onnx(
                det.onnx_session, det.input_name, det.output_name, det.input_hw,
                img, det.conf_thresh, det.iou_thresh, det.stage1_names,
                {"traffic_sign": 4, **{v: k for k, v in det.stage1_names.items()}},
            )
            assert len(raw_io) == len(raw_ref)
        else:
            # Verify against a fresh CPU/non-CUDA-graph InferenceSession for exact output parity
            import onnxruntime as ort

            ref_sess = ort.InferenceSession(det.model_path, providers=["CPUExecutionProvider"])
            from core_racing_brain import NAME_TO_CLS_ID

            raw_ref, _ = run_stage1_yolo_onnx(
                ref_sess, det.input_name, det.output_name, det.input_hw,
                img, det.conf_thresh, det.iou_thresh, det.stage1_names, NAME_TO_CLS_ID,
            )
            assert len(raw_io) == len(raw_ref)
            for a, b in zip(raw_io, raw_ref):
                assert a[:4] == b[:4]
                assert a[5] == b[5]
                assert a[4] == pytest.approx(b[4], abs=1e-4)

    # Verify Stage-2 CNN is skipped for sign_* when stage1_conf >= 0.92 and called when < 0.92
    stage2_calls = []
    monkeypatch.setattr(
        det,
        "_verify_stage2",
        lambda _f, x1, y1, x2, y2, cid, conf: (stage2_calls.append((cid, conf)) or (cid, conf, "sign_stop")),
    )
    monkeypatch.setattr(
        det,
        "_run_stage1_iobinding",
        lambda _f: ([[100, 100, 160, 160, 0.95, 4], [200, 100, 260, 160, 0.80, 5]], 1.0),
    )
    det._use_iobinding = True
    det._io_binding = object()
    det._io_input_ortval = object()
    out_dets = det.infer(img)
    assert len(out_dets) == 2
    assert len(stage2_calls) == 1
    assert stage2_calls[0][0] == 5
