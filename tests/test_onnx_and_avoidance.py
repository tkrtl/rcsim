import math

import numpy as np

from core_racing_brain import CoreRacingBrain
from fusion_and_controller import DEFAULT_STAGE2_NAMES, SensorFusionAndController, TARGET_CLASSES
from perception_tracker import (
    _inspect_traffic_light_hsv,
    letterbox_bgr,
    resolve_stage2_classification,
)


def test_letterbox_bgr_preserves_dimensions_and_ratio():
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    padded, scale, (dw, dh) = letterbox_bgr(img, (768, 768))
    assert padded.shape == (768, 768, 3)
    assert math.isclose(scale, 768.0 / 160.0, rel_tol=1e-4)
    assert dw == 0.0
    assert dh > 0.0


def test_hsv_traffic_light_guard_overrides_wrong_yellow_stage2():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    # Parlak yesil daire ciz (BGR: B=0, G=255, R=0)
    frame[30:70, 30:70] = (0, 255, 0)
    assert _inspect_traffic_light_hsv(frame) == "light_green"

    class _FakeSess:
        def run(self, _outs, _feed):
            # light_yellow olasılığını yüksek üret (STAGE2_NAMES indeksine göre)
            y_idx = next(k for k, v in DEFAULT_STAGE2_NAMES.items() if v == "light_yellow")
            logits = np.full(len(DEFAULT_STAGE2_NAMES), -5.0, dtype=np.float32)
            logits[y_idx] = 5.0
            return [logits]

    name_to_id = {v: k for k, v in TARGET_CLASSES.items()}
    cid, conf, cname, _ = resolve_stage2_classification(
        frame_bgr=frame,
        x1=10,
        y1=10,
        x2=90,
        y2=90,
        stage1_cls_id=16,
        stage1_conf=0.80,
        cls_onnx_session=_FakeSess(),
        cls_pt_model=None,
        cls_input_name="images",
        cls_output_name="output0",
        cls_input_hw=(128, 128),
        stage2_names=DEFAULT_STAGE2_NAMES,
        target_classes=TARGET_CLASSES,
        name_to_cls_id=name_to_id,
    )
    assert cname == "light_green"
    assert cid == name_to_id["light_green"]
    assert conf > 0.75


def test_stage2_guard_preserves_confident_stage1_sign():
    frame = np.full((80, 80, 3), 180, dtype=np.uint8)

    class _FakeSignFlipSess:
        def run(self, _outs, _feed):
            hw_exit = next(k for k, v in DEFAULT_STAGE2_NAMES.items() if v == "sign_highway_exit")
            probs = np.full(len(DEFAULT_STAGE2_NAMES), 0.01, dtype=np.float32)
            probs[hw_exit] = 0.80
            return [probs]

    name_to_id = {v: k for k, v in TARGET_CLASSES.items()}
    cid, _conf, cname, _ = resolve_stage2_classification(
        frame_bgr=frame,
        x1=0,
        y1=0,
        x2=80,
        y2=80,
        stage1_cls_id=name_to_id["sign_crosswalk"],
        stage1_conf=0.82,
        cls_onnx_session=_FakeSignFlipSess(),
        cls_pt_model=None,
        cls_input_name="images",
        cls_output_name="output0",
        cls_input_hw=(128, 128),
        stage2_names=DEFAULT_STAGE2_NAMES,
        target_classes=TARGET_CLASSES,
        name_to_cls_id=name_to_id,
    )
    assert cname == "sign_crosswalk"
    assert cid == name_to_id["sign_crosswalk"]


def test_fuse_camera_lidar_rejects_foreground_ray_on_distant_light():
    ctrl = SensorFusionAndController()
    ranges = np.full(len(ctrl.relative_angles), 12.0, dtype=np.float32)
    # Ön merkezde yakın bir engel/duvar ışını (1.3m), ama kutu yüksekliği 33px -> görsel ışık ~6.6m
    center_idx = len(ctrl.relative_angles) // 2
    ranges[center_idx - 2 : center_idx + 3] = 1.30
    fused = ctrl.fuse_camera_lidar(
        [[309, 250, 331, 283, 0.75, 14]],
        ranges,
        apply_tracking=False,
    )
    assert len(fused) == 1
    assert fused[0]["dist_m"] > 3.5


def test_donkey_control_steers_around_front_obstacle_via_disparity_gap():
    brain = CoreRacingBrain(async_inference=False)
    try:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        n_rays = 180
        ranges = np.full(n_rays, 5.5, dtype=np.float32)
        # Tam ön ve hafif sağda yakın bir engel bloğu; sol koridor tamamen açık
        ranges[70:98] = 0.85
        # Kamera tespiti ön sağda engel gösteriyor (sola kaçışla uyumlu)
        out = brain.compute_donkey_control(
            frame_bgr=frame,
            current_speed=2.0,
            cte=0.0,
            lidar_ranges=ranges.tolist(),
        )
        assert not out.emergency_brake
        assert abs(out.steering_norm) >= 0.25
        # Sol koridor daha açık olduğu için Ackermann steering_rad pozitif (sol) olmalı
        assert out.steering_rad > 0.08
    finally:
        brain.close()
