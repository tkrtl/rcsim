"""
Merkezi yapılandırma yükleyici.

Tüm modüller model yollarını, kamera intrinsics değerlerini, araç geometrisini,
sensör ve kontrol parametrelerini buradan okur. `config.yaml` bulunamazsa veya
PyYAML kurulu değilse aşağıdaki yerleşik varsayılanlar kullanılır.
"""

import copy
import os
import sys

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML opsiyonel yedek
    yaml = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_ENV_VAR = "RC_SIM_CONFIG"

DEFAULT_CONFIG = {
    "models": {
        "detector": "models/best_detector.onnx",
        "classifier": "models/best_sign_cls.onnx",
        "detector_imgsz": 768,
        "classifier_imgsz": 128,
        "confidence_threshold": 0.35,
        "iou_threshold": 0.45,
    },
    "camera": {
        "width": 640,
        "height": 640,
        "hfov_deg": 87.0,
        "fx": 337.14,
        "fy": 337.14,
        "cx": 320.0,
        "cy": 320.0,
        "mount_height_m": 0.15,
        "pitch_deg": -6.5,
    },
    "vehicle": {
        "wheelbase_m": 0.32,
        "width_m": 0.28,
        "length_m": 0.46,
        "radius_m": 0.18,
        # Tekil max_steer_deg önceliği: efektif limit min(vehicle.max_steer_deg, control.max_steer_deg)
        "max_steer_deg": 26.0,
        "max_speed_mps": 10.0,
        "max_accel_mps2": 4.5,
        "max_decel_mps2": 8.5,
        "max_steer_rate_dps": 160.0,
    },
    "lidar": {
        "fov_deg": 270.0,
        "num_rays": 270,
        "max_range_m": 12.0,
    },
    "track": {
        "width_m": 28.5,
        "height_m": 11.0,
        "lane_width_m": 2.4,
    },
    "control": {
        "v_min_mps": 1.2,
        "v_max_mps": 6.5,
        # Tekil max_steer_deg önceliği: min(vehicle.max_steer_deg, control.max_steer_deg)
        "max_steer_deg": 26.0,
        "strict_sensor_only": False,
        "safety_margin_m": 0.08,
        "disparity_thresh_m": 0.30,
        "ttc_brake_sec": 0.28,
        "k_steer": 2.4,
        "lookahead_m": 4.5,
        "throttle_max": 0.50,
        "base_max_speed_mps": 6.5,
    },
    "perception": {
        "async_inference": True,
        "stale_after_ms": 650,
        "stale_decay_sec": 1.5,
        "tracking": {
            "enabled": True,
            "iou_threshold": 0.30,
            "max_age_frames": 8,
            "min_hits": 2,
            "bbox_ema_alpha": 0.55,
            "distance_ema_alpha": 0.45,
            "class_history": 7,
        },
    },
    "semantics": {
        "stop_distance_m": 1.8,
        "stop_hold_sec": 3.0,
        "stop_cooldown_sec": 5.0,
        "pedestrian_stop_distance_m": 2.2,
        "red_light_stop_distance_m": 2.2,
        "red_light_clear_sec": 1.2,
        "crosswalk_slow_distance_m": 2.5,
        "crosswalk_slow_sec": 1.5,
        "crosswalk_speed_multiplier": 0.40,
        "highway_entry_distance_m": 3.5,
        "highway_entry_throttle": 0.85,
        "highway_exit_distance_m": 3.5,
        "highway_exit_throttle": 0.50,
        "priority_distance_m": 3.2,
        "priority_min_speed_mps": 4.2,
        "priority_hold_sec": 3.0,
        "no_entry_distance_m": 3.8,
        "parking_distance_m": 3.0,
        "parking_hold_sec": 3.0,
        "parking_cooldown_sec": 8.0,
        "parking_bay_depth_m": 0.95,
    },
    "server": {
        "web_port": 8080,
    },
    "evaluation": {
        "dt_sec": 0.02,
        "max_seconds": 60.0,
    },
    "realism": {
        "mode": "realistic",
        "tire_grip_mu": 0.85,
        "cornering_stiffness": 18.0,
        "esc_lag_sec": 0.06,
        "servo_latency_sec": 0.03,
        "servo_deadband_deg": 0.35,
        "lidar_noise_std_m": 0.015,
        "lidar_dropout_prob": 0.015,
        "imu_gyro_noise_rps": 0.012,
        "encoder_slip_std": 0.025,
        "camera_lens_k1": -0.12,
        "camera_noise_std": 3.5,
        "camera_motion_blur": True,
        "lighting_preset": "daylight_hall",
        "pitch_squat_deg_per_g": 2.2,
    },
    "competition": {
        "default_profile": "bfmc_smart_city",
        "stop_line_speed_thresh_mps": 0.15,
        "stop_hold_required_sec": 3.0,
        "max_flags_dq": 3,
        "graze_threshold_m": 0.05,
        "city_min_speed_mps": 0.20,
        "highway_min_speed_mps": 0.40,
        "random_seed": 42,
    },
}

_CACHE = None


def _deep_merge(base, override):
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def config_path():
    return os.environ.get(CONFIG_ENV_VAR, os.path.join(BASE_DIR, "config.yaml"))


def load_config(path=None):
    """YAML yapılandırmasını yükler ve yerleşik varsayılanlarla birleştirir."""
    global _CACHE
    resolved = path or config_path()
    if _CACHE is not None and path is None:
        return _CACHE

    loaded = {}
    if yaml is not None and os.path.isfile(resolved):
        try:
            with open(resolved, "r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle) or {}
        except Exception as exc:  # bozuk YAML simülatörü durdurmasın
            print(f"[config] Uyarı: '{resolved}' okunamadı ({exc}), varsayılanlar kullanılıyor.")

    merged = _deep_merge(DEFAULT_CONFIG, loaded)
    if path is None:
        _CACHE = merged
    return merged


def get_cfg(*keys, default=None):
    """Örn. get_cfg('models', 'detector') -> 'models/best_detector.onnx'."""
    node = load_config()
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def resolve_path(path):
    """Göreli yolları proje köküne göre mutlak yola çevirir."""
    if not path:
        return path
    if os.path.isabs(path):
        return path
    return os.path.join(BASE_DIR, path)


def configure_windows_console_utf8() -> None:
    """Windows konsollarında Türkçe/UTF-8 çıktıların bozulmasını ve UnicodeEncodeError'u önler."""
    for stream in (getattr(sys, "stdout", None), getattr(sys, "stderr", None)):
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def has_gui_display() -> bool:
    """Windows, macOS ve X11/Wayland masaüstü ortamlarında GUI ekranının varlığını kontrol eder."""
    if os.environ.get("HEADLESS", "").strip() == "1":
        return False
    if os.environ.get("SDL_VIDEODRIVER", "").strip().lower() == "dummy":
        return False
    if sys.platform in ("win32", "darwin"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def imread_unicode(path: str, flags: int = -1):
    """Windows Türkçe/Unicode dosya yollarını destekleyerek OpenCV ile görüntü okur."""
    if not path or not os.path.isfile(path):
        return None
    try:
        import cv2
        import numpy as np

        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def imwrite_unicode(path: str, img) -> bool:
    """Windows Türkçe/Unicode dosya yollarını destekleyerek OpenCV görüntüsü kaydeder."""
    if not path or img is None:
        return False
    try:
        import cv2

        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        _, ext = os.path.splitext(path)
        ext = ext if ext else ".png"
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        buf.tofile(path)
        return True
    except Exception:
        return False


def get_effective_max_steer_deg(cfg=None) -> float:
    """Tekil direksiyon limiti: min(vehicle.max_steer_deg, control.max_steer_deg) döndürür."""
    resolved = load_config() if cfg is None else cfg
    veh_deg = float(resolved.get("vehicle", {}).get("max_steer_deg", 26.0))
    ctrl_deg = float(resolved.get("control", {}).get("max_steer_deg", veh_deg))
    return min(veh_deg, ctrl_deg)


def get_preferred_onnx_providers(
    ort_module,
    enable_trt: bool = False,
    trt_cache_dir: str | None = None,
) -> list:
    """Kullanılabilir en hızlı ONNX Runtime execution provider sırasını döndürür."""
    if ort_module is None:
        return ["CPUExecutionProvider"]
    try:
        avail = list(ort_module.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]

    use_trt = bool(enable_trt) or os.environ.get("RC_SIM_ENABLE_TRT", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )

    providers = []
    if use_trt and "TensorrtExecutionProvider" in avail:
        cache_path = (
            resolve_path(trt_cache_dir)
            if trt_cache_dir
            else os.path.join(BASE_DIR, "models", ".trt_cache")
        )
        try:
            os.makedirs(cache_path, exist_ok=True)
        except OSError:
            pass
        providers.append(
            (
                "TensorrtExecutionProvider",
                {
                    "trt_fp16_enable": True,
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": cache_path,
                },
            )
        )
    if "CUDAExecutionProvider" in avail:
        providers.append(
            (
                "CUDAExecutionProvider",
                {
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "do_copy_in_default_stream": "1",
                },
            )
        )
    if "DmlExecutionProvider" in avail:
        providers.append("DmlExecutionProvider")
    if "CPUExecutionProvider" in avail or not providers:
        providers.append("CPUExecutionProvider")
    return providers
