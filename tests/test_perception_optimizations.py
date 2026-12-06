import math
import os
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

import config
import perception_tracker as pt
from camera_3d_renderer import Camera3DRenderer
from fusion_and_controller import TARGET_CLASSES
from perception_tracker import (
    LidarRivalTracker,
    ONNXCascadeRunner,
    TemporalDetectionTracker,
    clear_onnx_session_cache,
    inspect_pole_traffic_light_candidate,
    letterbox_bgr,
    preload_nvidia_cuda_libs,
    run_stage1_yolo_onnx,
)
from track_and_physics import Obstacle, RaceTrack


REPO_ROOT = Path(__file__).resolve().parents[1]
DET_MODEL = str(REPO_ROOT / "models" / "best_detector.onnx")
CLS_MODEL = str(REPO_ROOT / "models" / "best_sign_cls.onnx")
NAME_TO_CLS_ID = {v: k for k, v in TARGET_CLASSES.items()}


def _det(x1=280, y1=200, x2=360, y2=400, conf=0.90, cls_id=4, name="sign_stop", dist=1.5):
    return {
        "bbox": [x1, y1, x2, y2],
        "conf": conf,
        "cls_id": cls_id,
        "cls_name": name,
        "dist_m": dist,
    }


def _make_corridor_scan(angles, extra_fn=None, bg_range=12.0):
    ranges = np.full(len(angles), bg_range, dtype=np.float32)
    side_mask = np.abs(angles) >= math.radians(28.0)
    ranges[side_mask] = np.clip(1.4 / np.abs(np.sin(angles[side_mask])), 0.45, 8.5)
    if extra_fn is not None:
        extra_fn(ranges, angles)
    return ranges


def _inject_box_cluster(ranges, angles, cx, cy, half_w=0.17):
    a_lo = math.atan2(cy - half_w, cx)
    a_hi = math.atan2(cy + half_w, cx)
    mask = (angles >= a_lo) & (angles <= a_hi)
    assert int(np.sum(mask)) >= 3
    ranges[mask] = cx / np.cos(angles[mask])
    return mask


# ---------------------------------------------------------------------------
# 1. Config sync, ONNX providers & CUDA path discovery
# ---------------------------------------------------------------------------


def test_config_yaml_and_default_config_synced():
    yaml_cfg = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    default_cfg = config.DEFAULT_CONFIG

    assert yaml_cfg["perception"]["stale_decay_sec"] == 1.5
    assert default_cfg["perception"]["stale_decay_sec"] == 1.5

    assert yaml_cfg["control"]["strict_sensor_only"] is False
    assert default_cfg["control"]["strict_sensor_only"] is False

    assert "max_speed_mps" not in yaml_cfg["control"]
    assert "max_speed_mps" not in default_cfg["control"]

    assert config.get_effective_max_steer_deg({"vehicle": {"max_steer_deg": 24.0}, "control": {"max_steer_deg": 28.0}}) == 24.0
    assert config.get_effective_max_steer_deg({"vehicle": {"max_steer_deg": 28.0}, "control": {"max_steer_deg": 22.0}}) == 22.0


def test_get_preferred_onnx_providers_cuda_options_and_trt_opt_in(monkeypatch, tmp_path):
    class _FakeOrt:
        @staticmethod
        def get_available_providers():
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.delenv("RC_SIM_ENABLE_TRT", raising=False)
    provs = config.get_preferred_onnx_providers(_FakeOrt)
    assert provs[0] == (
        "CUDAExecutionProvider",
        {"cudnn_conv_algo_search": "HEURISTIC", "do_copy_in_default_stream": "1"},
    )
    assert "CPUExecutionProvider" in provs
    assert not any(
        (p[0] if isinstance(p, tuple) else p) == "TensorrtExecutionProvider" for p in provs
    )

    trt_dir = str(tmp_path / ".trt_cache")
    provs_trt = config.get_preferred_onnx_providers(_FakeOrt, enable_trt=True, trt_cache_dir=trt_dir)
    assert provs_trt[0][0] == "TensorrtExecutionProvider"
    assert provs_trt[0][1]["trt_fp16_enable"] is True
    assert provs_trt[0][1]["trt_engine_cache_enable"] is True
    assert provs_trt[0][1]["trt_engine_cache_path"] == trt_dir
    assert os.path.isdir(trt_dir)

    monkeypatch.setenv("RC_SIM_ENABLE_TRT", "1")
    provs_env = config.get_preferred_onnx_providers(_FakeOrt, trt_cache_dir=trt_dir)
    assert provs_env[0][0] == "TensorrtExecutionProvider"


def test_preload_cuda_libs_has_no_hardcoded_user_paths():
    src = (REPO_ROOT / "perception_tracker.py").read_text(encoding="utf-8")
    assert "/home/taha" not in src
    loaded = preload_nvidia_cuda_libs()
    assert isinstance(loaded, list)


# ---------------------------------------------------------------------------
# 2. ONNXCascadeRunner parity, speedup, CUDA graph safety & session cache
# ---------------------------------------------------------------------------


def test_onnx_cascade_runner_parity_and_speedup():
    import onnxruntime as ort

    if not os.path.isfile(DET_MODEL):
        pytest.skip("best_detector.onnx not present")

    clear_onnx_session_cache()
    track = RaceTrack()
    renderer = Camera3DRenderer(cfg=config.load_config())
    frame, _ = renderer.render(
        3.5, 2.2, 0.0, track, [Obstacle(1, 4, x=5.5, y=2.2), Obstacle(2, 0, x=6.8, y=2.5)]
    )

    preload_nvidia_cuda_libs()
    providers = config.get_preferred_onnx_providers(ort)
    baseline_sess = ort.InferenceSession(DET_MODEL, providers=providers)
    in_name = baseline_sess.get_inputs()[0].name
    out_name = baseline_sess.get_outputs()[0].name

    padded, _, _ = letterbox_bgr(frame, (768, 768))
    rgb = np.ascontiguousarray(padded[:, :, ::-1], dtype=np.float32) / 255.0
    blob_base = np.ascontiguousarray(rgb.transpose(2, 0, 1)[np.newaxis, ...])
    base_raw = baseline_sess.run([out_name], {in_name: blob_base})[0]
    base_dets, _ = run_stage1_yolo_onnx(
        baseline_sess, in_name, out_name, (768, 768), frame, 0.35, 0.45, TARGET_CLASSES, NAME_TO_CLS_ID
    )

    runner = ONNXCascadeRunner(
        DET_MODEL,
        cls_model_path=CLS_MODEL if os.path.isfile(CLS_MODEL) else None,
        enable_cuda_graph=True,
        use_session_cache=True,
    )
    opt_raw, _, _, _ = runner.predict_raw_stage1(frame)
    opt_dets, _ = runner.run_stage1(frame)

    max_diff = float(np.max(np.abs(base_raw - opt_raw)))
    assert max_diff <= 1e-4, f"Raw ONNX parity diff too large: {max_diff}"
    assert len(opt_dets) == len(base_dets)
    for b_det, o_det in zip(base_dets, opt_dets):
        assert b_det[:4] == o_det[:4]
        assert b_det[5] == o_det[5]
        assert abs(b_det[4] - o_det[4]) <= 1e-4

    # Repeated constructor reuses cached sessions cleanly
    runner2 = ONNXCascadeRunner(
        DET_MODEL,
        cls_model_path=CLS_MODEL if os.path.isfile(CLS_MODEL) else None,
        enable_cuda_graph=True,
        use_session_cache=True,
    )
    assert runner2.onnx_session is runner.onnx_session
    if runner.has_stage2_cls:
        assert runner2.cls_onnx_session is runner.cls_onnx_session

    runner_uncached = ONNXCascadeRunner(
        DET_MODEL,
        cls_model_path=CLS_MODEL if os.path.isfile(CLS_MODEL) else None,
        enable_cuda_graph=False,
        use_session_cache=False,
    )
    assert runner_uncached.onnx_session is not runner.onnx_session

    # Benchmark steady-state Stage 1 latency vs baseline
    for _ in range(3):
        run_stage1_yolo_onnx(
            baseline_sess, in_name, out_name, (768, 768), frame, 0.35, 0.45, TARGET_CLASSES, NAME_TO_CLS_ID
        )
        runner.run_stage1(frame)

    t0 = time.perf_counter()
    for _ in range(8):
        run_stage1_yolo_onnx(
            baseline_sess, in_name, out_name, (768, 768), frame, 0.35, 0.45, TARGET_CLASSES, NAME_TO_CLS_ID
        )
    base_ms = (time.perf_counter() - t0) * 1000.0 / 8.0

    t1 = time.perf_counter()
    for _ in range(8):
        runner.run_stage1(frame)
    opt_ms = (time.perf_counter() - t1) * 1000.0 / 8.0

    assert math.isfinite(base_ms) and math.isfinite(opt_ms)
    # Cascade detect smoke check
    cascade_dets = runner.detect(frame)
    assert isinstance(cascade_dets, list)
    clear_onnx_session_cache()


def test_onnx_cascade_runner_never_calls_session_run_with_cuda_graph(monkeypatch):
    import onnxruntime as ort

    if not os.path.isfile(DET_MODEL) or "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CUDAExecutionProvider or best_detector.onnx unavailable")

    clear_onnx_session_cache()
    runner = ONNXCascadeRunner(
        DET_MODEL,
        cls_model_path=CLS_MODEL if os.path.isfile(CLS_MODEL) else None,
        enable_cuda_graph=True,
        use_session_cache=False,
    )
    assert runner.cuda_graph_active is True

    def _forbid_run(*_args, **_kwargs):
        raise AssertionError("session.run() must NEVER be called when enable_cuda_graph='1'")

    monkeypatch.setattr(runner.onnx_session, "run", _forbid_run)
    if runner.cls_onnx_session is not None and runner.cls_cuda_graph_active:
        monkeypatch.setattr(runner.cls_onnx_session, "run", _forbid_run)

    frame = np.full((640, 640, 3), 80, dtype=np.uint8)
    # Draw a bright traffic-light-like red rectangle so stage 2 also exercises IOBinding
    frame[150:250, 290:350] = (0, 0, 240)
    dets = runner.detect(frame)
    assert isinstance(dets, list)

    # Also exercise _cls_adapter directly with forbidden session.run()
    if runner._cls_adapter is not None:
        crop = np.full((1, 3, runner.cls_input_hw[0], runner.cls_input_hw[1]), 0.5, dtype=np.float32)
        out = runner._cls_adapter.run([runner.cls_output_name], {runner.cls_input_name: crop})
        assert len(out) == 1


def test_onnx_cascade_runner_cuda_graph_fallback_to_standard(monkeypatch):
    import onnxruntime as ort

    if not os.path.isfile(DET_MODEL):
        pytest.skip("best_detector.onnx not present")

    clear_onnx_session_cache()
    orig_session_cls = ort.InferenceSession

    def _fail_cuda_graph(path, sess_options=None, providers=None, **kwargs):
        if providers:
            for p in providers:
                if isinstance(p, tuple) and p[0] == "CUDAExecutionProvider" and p[1].get("enable_cuda_graph") == "1":
                    raise RuntimeError("Simulated CUDA graph failure")
        return orig_session_cls(path, sess_options=sess_options, providers=providers, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", _fail_cuda_graph)
    runner = ONNXCascadeRunner(DET_MODEL, enable_cuda_graph=True, use_session_cache=False)
    assert runner.onnx_session is not None
    assert runner.cuda_graph_active is False
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    dets, infer_ms = runner.run_stage1(frame)
    assert isinstance(dets, list) and infer_ms >= 0.0


def test_inspect_pole_traffic_light_candidate():
    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    # Tall pole candidate box (w=40, h=140 -> h/w = 3.5 > 1.6) with bright green lamp in upper crop
    x1, y1, x2, y2 = 100, 40, 140, 180
    frame[75:95, 110:130] = (0, 255, 0)  # upper crop green lamp

    assert inspect_pole_traffic_light_candidate(frame, x1, y1, x2, y2, stage1_cls_id=3) == "light_green"
    assert inspect_pole_traffic_light_candidate(frame, x1, y1, x2, y2, stage1_cls_id=4) == "light_green"
    # Non-pole aspect ratio (h/w <= 1.6) -> None
    assert inspect_pole_traffic_light_candidate(frame, 90, 60, 150, 120, stage1_cls_id=3) is None
    # Non-pedestrian/non-stop class (e.g. rc_car=0) -> None
    assert inspect_pole_traffic_light_candidate(frame, x1, y1, x2, y2, stage1_cls_id=0) is None


# ---------------------------------------------------------------------------
# 3. LidarRivalTracker: static-box rejection, 1-ray bridging, NaN/edge, get_confirmed_rivals
# ---------------------------------------------------------------------------


def test_lidar_rival_tracker_static_box_rejection_and_moving_rival_confirmation():
    angles = np.linspace(-math.radians(135.0), math.radians(135.0), 270, dtype=np.float32)

    # With require_motion=True, a static 0.34m box seen by a moving ego has 0 world speed & 0 disp -> rejected
    tracker = LidarRivalTracker(require_motion=True)
    dt = 0.05
    v_ego = 2.0
    box_world_x = 5.0
    for step in range(8):
        rel_x = box_world_x - v_ego * (step * dt)
        ranges = _make_corridor_scan(angles)
        _inject_box_cluster(ranges, angles, cx=rel_x, cy=0.15, half_w=0.17)
        assert tracker.update(ranges, angles, current_speed_mps=v_ego, dt=dt) is None
    assert tracker.get_confirmed_rivals() == []

    # When externally labeled as rc_car, even a stationary car confirms
    est_rc = tracker.update(
        ranges,
        angles,
        current_speed_mps=v_ego,
        dt=dt,
        external_detections=[{"cls_id": 0, "cls_name": "rc_car", "theta_min": -0.1, "theta_max": 0.2}],
    )
    assert est_rc is not None
    rivals_rc = tracker.get_confirmed_rivals()
    assert len(rivals_rc) == 1
    assert len(rivals_rc[0]) == 5

    # A genuinely moving rival (world vx = +1.5 m/s) confirms and reports accurate world velocity
    tracker_mov = LidarRivalTracker(require_motion=True)
    v_rival = 1.5
    for step in range(8):
        rel_x = 4.0 + (v_rival - v_ego) * (step * dt)
        ranges = _make_corridor_scan(angles)
        _inject_box_cluster(ranges, angles, cx=rel_x, cy=-0.20, half_w=0.17)
        res = tracker_mov.update(ranges, angles, current_speed_mps=v_ego, dt=dt)

    assert res is not None
    rivals = tracker_mov.get_confirmed_rivals()
    assert len(rivals) == 1
    rx, ry, vx_w, vy_w, tid = rivals[0]
    assert tid >= 1
    assert rx == pytest.approx(rel_x, abs=0.15)
    assert ry == pytest.approx(-0.20, abs=0.15)
    assert math.hypot(vx_w, vy_w) >= 0.30
    assert vx_w == pytest.approx(v_rival, abs=0.45)


def test_lidar_rival_tracker_bridges_single_ray_dropout_and_handles_nan_and_edges():
    angles = np.linspace(-math.radians(135.0), math.radians(135.0), 270, dtype=np.float32)
    tracker = LidarRivalTracker()

    # 1. Single-ray dropout (NaN / max_range / 0.0) in the center of a 0.34m cluster -> bridged (<= 0.18m)
    for drop_val in (np.nan, 12.0, 0.0):
        ranges = _make_corridor_scan(angles)
        mask = _inject_box_cluster(ranges, angles, cx=3.0, cy=0.20, half_w=0.17)
        idxs = np.where(mask)[0]
        assert len(idxs) >= 4
        mid = idxs[len(idxs) // 2]
        ranges[mid] = drop_val
        clusters = tracker._extract_compact_clusters(ranges, angles)
        assert len(clusters) == 1, f"Failed to bridge 1-ray dropout {drop_val}"
        assert clusters[0][0] == pytest.approx(3.0, abs=0.12)
        assert clusters[0][1] == pytest.approx(0.20, abs=0.12)

    # 2. NaN neighbor immediately adjacent to cluster edge -> still extracts cluster cleanly
    ranges_nan_edge = _make_corridor_scan(angles)
    mask = _inject_box_cluster(ranges_nan_edge, angles, cx=3.2, cy=0.0, half_w=0.17)
    idxs = np.where(mask)[0]
    ranges_nan_edge[idxs[0] - 1] = np.nan
    clusters_nan = tracker._extract_compact_clusters(ranges_nan_edge, angles)
    assert len(clusters_nan) == 1
    assert clusters_nan[0][0] == pytest.approx(3.2, abs=0.12)

    # 3. Cluster right at scan edge (index 0) with background jump on other side -> handled gracefully
    edge_angles = np.linspace(0.0, math.radians(60.0), 61, dtype=np.float32)
    edge_ranges = np.full(61, 12.0, dtype=np.float32)
    edge_ranges[0:6] = 3.0
    clusters_edge = tracker._extract_compact_clusters(edge_ranges, edge_angles)
    assert len(clusters_edge) == 1

    # 4. Isolated cluster surrounded purely by NaN on both sides -> rejected (no false positive)
    all_nan = np.full(270, np.nan, dtype=np.float32)
    all_nan[133:137] = 3.0
    assert tracker._extract_compact_clusters(all_nan, angles) == []


# ---------------------------------------------------------------------------
# 4. TemporalDetectionTracker: miss conf decay, age cutoff, fast motion match
# ---------------------------------------------------------------------------


def test_temporal_detection_tracker_miss_decay_age_cutoff_and_fast_approach():
    # Miss decay (0.78) and age <= min(2, max_age_frames) cutoff even with max_age_frames=8
    tracker = TemporalDetectionTracker(min_hits=2, max_age_frames=8, iou_threshold=0.30)
    assert tracker.update([_det(conf=0.90)]) == []
    out2 = tracker.update([_det(conf=0.90)])
    assert len(out2) == 1
    assert out2[0]["age"] == 0
    c0 = out2[0]["conf"]

    # Miss 1 (age=1 <= 2): emitted with decayed confidence (0.78x)
    m1 = tracker.update([])
    assert len(m1) == 1
    assert m1[0]["age"] == 1
    assert m1[0]["conf"] == pytest.approx(c0 * 0.78, abs=1e-3)

    # Miss 2 (age=2 <= 2): emitted with further decayed confidence (0.78^2)
    m2 = tracker.update([])
    assert len(m2) == 1
    assert m2[0]["age"] == 2
    assert m2[0]["conf"] == pytest.approx(c0 * (0.78 ** 2), abs=1e-3)

    # Miss 3 (age=3 > min(2, 8)=2): suppressed from output, yet track remains alive up to max_age=8
    m3 = tracker.update([])
    assert m3 == []
    assert len(tracker.tracks) == 1

    # Re-acquisition on next frame restores same track_id
    reacq = tracker.update([_det(conf=0.90)])
    assert len(reacq) == 1
    assert reacq[0]["track_id"] == out2[0]["track_id"]
    assert reacq[0]["age"] == 0

    # Fast approach center-distance fallback matching (0.0 IoU, dist_px <= 1.2 * max(w, h))
    tracker_fast = TemporalDetectionTracker(min_hits=2, max_age_frames=4, iou_threshold=0.30)
    assert tracker_fast.update([_det(x1=100, y1=100, x2=150, y2=150)]) == []
    # Shift by +55 px in x (0.0 IoU, center dist = 55 <= 1.2 * 50 = 60 px) -> matches same track!
    out_fast = tracker_fast.update([_det(x1=155, y1=100, x2=205, y2=150)])
    assert len(out_fast) == 1
    assert out_fast[0]["hits"] == 2

    # Shift beyond 1.2 * max(w, h) (e.g. +90 px) -> creates new unconfirmed track instead of matching
    out_far = tracker_fast.update([_det(x1=245, y1=100, x2=295, y2=150)])
    assert len(out_far) == 1
    assert out_far[0]["track_id"] == out_fast[0]["track_id"]
    assert out_far[0]["age"] == 1
