import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import config
import perception_tracker as pt
from camera_3d_renderer import Camera3DRenderer
from perception_tracker import (
    ONNXCascadeRunner,
    benchmark_onnx_providers,
    clear_onnx_session_cache,
    get_preferred_onnx_providers,
    load_onnx_session_with_cuda,
)
from track_and_physics import Obstacle, RaceTrack, RealismConfig


REPO_ROOT = Path(__file__).resolve().parents[1]
DET_MODEL = str(REPO_ROOT / "models" / "best_detector.onnx")
CLS_MODEL = str(REPO_ROOT / "models" / "best_sign_cls.onnx")


def test_camera_3d_renderer_realistic_determinism_and_rng_fallback():
    cfg = config.load_config()
    track = RaceTrack()
    obstacles = [
        Obstacle(1, 4, x=5.5, y=2.2),
        Obstacle(2, 0, x=6.8, y=2.5),
        Obstacle(3, 13, x=8.0, y=2.2, heading=0.0),
    ]
    realism = RealismConfig(mode="realistic")
    renderer = Camera3DRenderer(cfg=cfg)

    frame1, boxes1 = renderer.render(
        3.5,
        2.2,
        0.0,
        track,
        obstacles,
        realism=realism,
        rng=np.random.default_rng(42),
        speed_mps=2.5,
        yaw_rate_rps=0.15,
        pitch_offset_deg=-0.5,
    )
    frame2, boxes2 = renderer.render(
        3.5,
        2.2,
        0.0,
        track,
        obstacles,
        realism=realism,
        rng=np.random.default_rng(42),
        speed_mps=2.5,
        yaw_rate_rps=0.15,
        pitch_offset_deg=-0.5,
    )

    assert frame1.shape == (640, 640, 3)
    assert frame1.dtype == np.uint8
    assert np.array_equal(frame1, frame2)
    assert boxes1 == boxes2

    if realism.camera_noise_std > 0.0:
        frame3, _ = renderer.render(
            3.5,
            2.2,
            0.0,
            track,
            obstacles,
            realism=realism,
            rng=np.random.default_rng(99),
            speed_mps=2.5,
            yaw_rate_rps=0.15,
            pitch_offset_deg=-0.5,
        )
        assert not np.array_equal(frame1, frame3)

    class _MockLegacyRng:
        def __init__(self, seed):
            self._inner = np.random.default_rng(seed)

        def normal(self, loc=0.0, scale=1.0, size=None):
            return self._inner.normal(loc, scale, size=size)

    frame_legacy, _ = renderer.render(
        3.5,
        2.2,
        0.0,
        track,
        obstacles,
        realism=realism,
        rng=_MockLegacyRng(7),
        speed_mps=2.5,
        yaw_rate_rps=0.15,
    )
    assert frame_legacy.shape == (640, 640, 3)
    assert frame_legacy.dtype == np.uint8


def test_camera_3d_renderer_bg_cache_hits_and_bounded_caches():
    cfg = config.load_config()
    track = RaceTrack()
    renderer = Camera3DRenderer(cfg=cfg)
    assert len(renderer._bg_template_cache) == 1

    renderer.render(3.5, 2.2, 0.0, track, [], pitch_offset_deg=-1.5)
    size_after_first_pitch = len(renderer._bg_template_cache)
    assert size_after_first_pitch >= 1

    renderer.render(3.5, 2.2, 0.0, track, [], pitch_offset_deg=-1.5)
    assert len(renderer._bg_template_cache) == size_after_first_pitch

    renderer.render(3.5, 2.2, 0.0, track, [], pitch_offset_deg=2.0)
    assert len(renderer._bg_template_cache) >= size_after_first_pitch

    # Returning copies must isolate cache contents from caller mutations
    tpl = renderer._build_background_template(280)
    tpl_before = tpl.copy()
    tpl[:] = 0
    tpl_again = renderer._build_background_template(280)
    assert np.array_equal(tpl_again, tpl_before)

    # Bounded cache eviction (max 64 entries) across all three caches
    small_renderer = Camera3DRenderer(width=320, height=300, cfg=cfg)
    for i in range(80):
        small_renderer._build_background_template(100 + i)
        small_renderer._get_lighting_masks(100 + i)
        small_renderer._get_lens_distortion_lut(-0.04 + i * 0.0005)

    assert len(small_renderer._bg_template_cache) == 64
    assert len(small_renderer._lighting_mask_cache) == 64
    assert len(small_renderer._lens_lut_cache) == 64


def test_camera_3d_renderer_fixed_point_remap_parity():
    renderer = Camera3DRenderer(cfg=config.load_config())
    k1 = -0.042
    map_16s, map_u16 = renderer._get_lens_distortion_lut(k1)
    assert map_16s.dtype == np.int16
    assert map_u16.dtype == np.uint16

    grid_y, grid_x = np.mgrid[0 : renderer.height, 0 : renderer.width].astype(np.float32)
    xn = (grid_x - float(renderer.cx)) / max(1.0, float(renderer.fx))
    yn = (grid_y - float(renderer.cy)) / max(1.0, float(renderer.fy))
    r2 = xn * xn + yn * yn
    denom = np.maximum(0.40, 1.0 + float(k1) * r2)
    map_x = ((xn / denom) * float(renderer.fx) + float(renderer.cx)).astype(np.float32)
    map_y = ((yn / denom) * float(renderer.fy) + float(renderer.cy)).astype(np.float32)

    img = np.zeros((renderer.height, renderer.width, 3), dtype=np.uint8)
    cv2.rectangle(img, (120, 140), (520, 500), (200, 180, 140), -1)
    cv2.line(img, (0, 320), (639, 320), (255, 255, 255), 4, cv2.LINE_AA)

    out_float = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out_fixed = cv2.remap(img, map_16s, map_u16, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    diff = np.abs(out_float.astype(np.int16) - out_fixed.astype(np.int16))
    assert float(np.mean(diff)) < 1.0
    assert int(np.max(diff)) <= 12


def test_camera_3d_renderer_realistic_render_speed():
    track = RaceTrack()
    renderer = Camera3DRenderer(cfg=config.load_config())
    realism = RealismConfig(mode="realistic")
    obstacles = [
        Obstacle(1, 4, x=5.5, y=2.2),
        Obstacle(2, 0, x=6.8, y=2.5),
        Obstacle(3, 13, x=8.0, y=2.2, heading=0.0),
    ]
    rng = np.random.default_rng(7)

    for _ in range(5):
        renderer.render(
            3.5,
            2.2,
            0.0,
            track,
            obstacles,
            realism=realism,
            rng=rng,
            speed_mps=2.5,
            yaw_rate_rps=0.15,
            pitch_offset_deg=-0.5,
        )

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        frame, _ = renderer.render(
            3.5,
            2.2,
            0.0,
            track,
            obstacles,
            realism=realism,
            rng=rng,
            speed_mps=2.5,
            yaw_rate_rps=0.15,
            pitch_offset_deg=-0.5,
        )
    mean_ms = (time.perf_counter() - t0) * 1000.0 / iters
    assert frame.shape == (640, 640, 3)
    limit_ms = 60.0 if os.environ.get("CI") else 25.0
    assert mean_ms < limit_ms, f"Realistic 640x640 render too slow: {mean_ms:.2f} ms/frame (limit {limit_ms:.1f} ms)"


def test_get_preferred_onnx_providers_trt_options_and_default_cache(monkeypatch, tmp_path):
    class _FakeOrt:
        @staticmethod
        def get_available_providers():
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.delenv("RC_SIM_ENABLE_TRT", raising=False)

    provs_no_trt = get_preferred_onnx_providers(_FakeOrt, enable_trt=False)
    assert not any(
        (p[0] if isinstance(p, tuple) else p) == "TensorrtExecutionProvider"
        for p in provs_no_trt
    )

    provs_default_trt = get_preferred_onnx_providers(_FakeOrt, enable_trt=True)
    assert provs_default_trt[0][0] == "TensorrtExecutionProvider"
    opts = provs_default_trt[0][1]
    assert opts["trt_fp16_enable"] is True
    assert opts["trt_engine_cache_enable"] is True
    expected_default_cache = str(REPO_ROOT / ".trt_cache")
    assert opts["trt_engine_cache_path"] == expected_default_cache
    assert os.path.isdir(expected_default_cache)

    custom_cache = str(tmp_path / "trt_engine_cache")
    provs_custom = get_preferred_onnx_providers(
        _FakeOrt, enable_trt=True, trt_cache_dir=custom_cache
    )
    assert provs_custom[0][1]["trt_engine_cache_path"] == custom_cache
    assert os.path.isdir(custom_cache)


def test_trt_graceful_fallback_to_cuda_and_cpu(monkeypatch):
    import onnxruntime as ort

    if not os.path.isfile(DET_MODEL):
        pytest.skip("best_detector.onnx not present")

    clear_onnx_session_cache()
    orig_session_cls = ort.InferenceSession

    # Case 1: Simulate ORT silently falling back to CPU when TRT EP fails to load nvinfer*.dll
    def _trt_silent_cpu_fallback(path, sess_options=None, providers=None, **kwargs):
        prov_names = [p[0] if isinstance(p, tuple) else p for p in (providers or [])]
        if "TensorrtExecutionProvider" in prov_names:
            return orig_session_cls(path, sess_options=sess_options, providers=["CPUExecutionProvider"], **kwargs)
        return orig_session_cls(path, sess_options=sess_options, providers=providers, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", _trt_silent_cpu_fallback)
    has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    sess, meta = load_onnx_session_with_cuda(
        DET_MODEL, enable_cuda_graph=True, enable_trt=True, return_metadata=True
    )
    assert sess is not None
    assert meta["fallback_reason"] is not None
    if has_cuda:
        assert meta["provider"] == "CUDAExecutionProvider"
        assert meta["cuda_graph"] is True
        assert sess.get_providers()[0] == "CUDAExecutionProvider"
    else:
        assert meta["provider"] == "CPUExecutionProvider"

    runner = ONNXCascadeRunner(
        DET_MODEL,
        cls_model_path=CLS_MODEL if os.path.isfile(CLS_MODEL) else None,
        enable_cuda_graph=True,
        enable_trt=True,
        use_session_cache=False,
    )
    assert runner.onnx_session is not None
    assert runner.fallback_reason is not None
    if has_cuda:
        assert runner.active_provider == "CUDAExecutionProvider"
        assert runner.cuda_graph_active is True

    # Case 2: Simulate TRT raising AND CUDA raising -> falls back cleanly to CPUExecutionProvider
    def _trt_and_cuda_fail(path, sess_options=None, providers=None, **kwargs):
        prov_names = [p[0] if isinstance(p, tuple) else p for p in (providers or [])]
        if "TensorrtExecutionProvider" in prov_names:
            raise RuntimeError("nvinfer_10.dll missing")
        if "CUDAExecutionProvider" in prov_names:
            raise RuntimeError("CUDA driver unavailable")
        return orig_session_cls(path, sess_options=sess_options, providers=providers, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", _trt_and_cuda_fail)
    sess_cpu, meta_cpu = load_onnx_session_with_cuda(
        DET_MODEL, enable_cuda_graph=True, enable_trt=True, return_metadata=True
    )
    assert meta_cpu["provider"] == "CPUExecutionProvider"
    assert meta_cpu["cuda_graph"] is False
    assert "CUDA driver unavailable" in meta_cpu["fallback_reason"]
    assert sess_cpu.get_providers() == ["CPUExecutionProvider"]
    clear_onnx_session_cache()


def test_benchmark_onnx_providers_structure():
    missing_report = benchmark_onnx_providers("nonexistent_model.onnx", include_trt=True, iters=2)
    assert json.dumps(missing_report)
    assert missing_report["results"] == []
    assert missing_report["fallback_reason"]

    if not os.path.isfile(DET_MODEL):
        pytest.skip("best_detector.onnx not present")

    report = benchmark_onnx_providers(
        DET_MODEL,
        cls_model_path=CLS_MODEL if os.path.isfile(CLS_MODEL) else None,
        include_trt=True,
        iters=3,
        warmup=1,
    )
    serialized = json.dumps(report)
    assert isinstance(serialized, str)
    assert report["model_path"] == DET_MODEL
    assert report["iters"] == 3
    assert isinstance(report["available_providers"], list)
    assert len(report["results"]) >= 2

    for entry in report["results"]:
        assert "provider" in entry
        assert "cuda_graph" in entry
        assert "mean_ms" in entry
        assert "fallback_reason" in entry
        assert isinstance(entry["cuda_graph"], bool)
        assert entry["mean_ms"] is not None and entry["mean_ms"] > 0.0
