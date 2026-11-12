"""
Merkezi yapılandırma yükleyici.

Tüm modüller model yollarını, kamera intrinsics değerlerini, araç geometrisini,
sensör ve kontrol parametrelerini buradan okur. `config.yaml` bulunamazsa veya
PyYAML kurulu değilse aşağıdaki yerleşik varsayılanlar kullanılır.
"""

import copy
import os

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
        "max_speed_mps": 6.5,
        "max_steer_deg": 26.0,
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
