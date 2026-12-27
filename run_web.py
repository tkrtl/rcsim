#!/usr/bin/env python3
"""
1:10 Otonom RC Araç Three.js 3B Test Ortamı + NVIDIA CUDA GPU YOLO11n Sunucusu
Tarayıcınızda (Chrome / Edge / Firefox) 3B WebGL simülatörünü başlatır ve
640x640 kamera karelerini NVIDIA CUDA GPU (CUDAExecutionProvider / CPU fallback) üzerinde koşturur.
"""

import os
import sys

import argparse
import base64
import binascii
import http.server
import json
import logging
import posixpath
import signal
import socketserver
import tempfile
import threading
import time
import urllib.parse
import webbrowser
import zipfile

import cv2
import numpy as np

from config import configure_windows_console_utf8, load_config
from fusion_and_controller import YOLOInferenceEngine, get_gpu_telemetry

LOGGER = logging.getLogger(__name__)
CFG = load_config()
PORT = int(CFG.get("server", {}).get("web_port", 8080))
DIRECTORY = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(DIRECTORY, "dataset")
MAX_BODY_BYTES = 4 * 1024 * 1024
LOCAL_CSRF_HOSTS = {"127.0.0.1", "localhost", "::1"}

# Global GPU YOLO11n Motoru (Başlangıçta RTX 4060 CUDA üzerine yüklenir)
YOLO_ENGINE = None
YOLO_LOCK = threading.Lock()
GPU_CACHE_LOCK = threading.Lock()
GPU_CACHE = {"ts": 0.0, "data": None}
FRAME_COUNTER_LOCK = threading.Lock()
FRAME_COUNTER = 0
DATASET_COUNT_LOCK = threading.Lock()
DATASET_COUNT = None
DATASET_COUNT_DIR = None

CANONICAL_14_CLASSES = (
    "path: ./dataset\n"
    "train: images/train\n"
    "val: images/train\n"
    "names:\n"
    "  0: rc_car\n"
    "  1: box_obstacle\n"
    "  2: traffic_cone\n"
    "  3: pedestrian\n"
    "  4: sign_stop\n"
    "  5: sign_crosswalk\n"
    "  6: sign_parking\n"
    "  7: sign_priority\n"
    "  8: sign_highway_entry\n"
    "  9: sign_highway_exit\n"
    "  10: sign_no_entry\n"
    "  11: traffic_light\n"
    "  12: road_line_marking\n"
    "  13: zebra_crossing\n"
)

FALLBACK_COMPETITION_PROFILES = {
    "bfmc_smart_city": {
        "id": "bfmc_smart_city",
        "name": "BFMC Smart City",
        "region": "Europe (Bosch Future Mobility Challenge)",
        "description": "Urban autonomous driving with stop signs, traffic lights, crosswalks, pedestrians, and parallel parking.",
        "max_speed_mps": 5.5,
        "stop_hold_sec": 3.0,
        "penalties": {
            "stop_violation": 15,
            "red_light_violation": 20,
            "pedestrian_violation": 25,
            "lane_departure": 5,
            "wall_contact": 10,
        },
        "max_flags_dq": 3,
    },
    "roboracer_f1tenth": {
        "id": "roboracer_f1tenth",
        "name": "RoboRacer / F1TENTH",
        "region": "Europe / International",
        "description": "High-speed head-to-head autonomous racing focused on apex optimization, overtaking, and wall-free laps.",
        "max_speed_mps": 9.5,
        "stop_hold_sec": 0.0,
        "penalties": {
            "stop_violation": 5,
            "red_light_violation": 10,
            "pedestrian_violation": 20,
            "lane_departure": 4,
            "wall_contact": 15,
        },
        "max_flags_dq": 3,
    },
    "carolo_cup": {
        "id": "carolo_cup",
        "name": "Carolo-Cup",
        "region": "Germany / Europe (TU Braunschweig)",
        "description": "Precision lane keeping, obstacle evasion, priority/no-entry sign compliance, and tight parallel parking.",
        "max_speed_mps": 6.5,
        "stop_hold_sec": 3.0,
        "penalties": {
            "stop_violation": 15,
            "red_light_violation": 20,
            "pedestrian_violation": 25,
            "lane_departure": 8,
            "wall_contact": 12,
        },
        "max_flags_dq": 3,
    },
}

ALLOWED_STATIC_PREFIXES = ("/web/", "/models/", "/assets/", "/dataset/")
BLOCKED_EXACT_NAMES = {"dockerfile", "config.yaml", ".dockerignore", ".gitignore"}
BLOCKED_EXTENSIONS = (".py", ".pyc", ".pyo", ".sh", ".bat", ".ps1")


def get_competition_profiles_payload():
    """Avrupa yarışma profillerini competition_env modülünden veya yerleşik yedekten döndürür."""
    profiles = dict(FALLBACK_COMPETITION_PROFILES)
    default_profile = str(CFG.get("competition", {}).get("default_profile", "bfmc_smart_city"))
    source = "fallback"

    try:
        import competition_env  # type: ignore

        mod_profiles = None
        if hasattr(competition_env, "get_competition_profiles"):
            mod_profiles = competition_env.get_competition_profiles()
        elif hasattr(competition_env, "COMPETITION_PROFILES"):
            mod_profiles = competition_env.COMPETITION_PROFILES
        elif hasattr(competition_env, "PROFILES"):
            mod_profiles = competition_env.PROFILES

        if isinstance(mod_profiles, dict) and mod_profiles:
            merged = {}
            for key, base_meta in profiles.items():
                val = mod_profiles.get(key)
                if isinstance(val, dict):
                    raw_dict = val
                elif val is not None and hasattr(val, "__dict__"):
                    raw_dict = {k: v for k, v in vars(val).items() if not k.startswith("_")}
                else:
                    raw_dict = {}
                if raw_dict:
                    combined = {**base_meta, **raw_dict, "id": key}
                    combined["name"] = raw_dict.get("display_name") or base_meta["name"]
                    combined["display_name"] = combined["name"]
                    merged[key] = combined
                else:
                    merged[key] = {**base_meta, "display_name": base_meta["name"]}
            profiles = merged
            source = "competition_env"
    except Exception:
        pass

    return {
        "ok": True,
        "default_profile": default_profile if default_profile in profiles else "bfmc_smart_city",
        "source": source,
        "profiles": profiles,
    }


def get_cached_gpu_telemetry():
    now = time.monotonic()
    with GPU_CACHE_LOCK:
        if GPU_CACHE["data"] is not None and (now - GPU_CACHE["ts"]) <= 1.0:
            return dict(GPU_CACHE["data"])
    data = get_gpu_telemetry()
    with GPU_CACHE_LOCK:
        GPU_CACHE["data"] = data
        GPU_CACHE["ts"] = time.monotonic()
        return dict(data)


def _get_dataset_count() -> int:
    global DATASET_COUNT, DATASET_COUNT_DIR
    with DATASET_COUNT_LOCK:
        if DATASET_COUNT is None or DATASET_COUNT_DIR != DATASET_DIR:
            img_dir = os.path.join(DATASET_DIR, "images", "train")
            if os.path.isdir(img_dir):
                DATASET_COUNT = sum(1 for f in os.listdir(img_dir) if f.endswith(".jpg"))
            else:
                DATASET_COUNT = 0
            DATASET_COUNT_DIR = DATASET_DIR
        return DATASET_COUNT


def _increment_dataset_count() -> int:
    global DATASET_COUNT, DATASET_COUNT_DIR
    with DATASET_COUNT_LOCK:
        if DATASET_COUNT is None or DATASET_COUNT_DIR != DATASET_DIR:
            img_dir = os.path.join(DATASET_DIR, "images", "train")
            if os.path.isdir(img_dir):
                DATASET_COUNT = sum(1 for f in os.listdir(img_dir) if f.endswith(".jpg"))
            else:
                DATASET_COUNT = 0
            DATASET_COUNT_DIR = DATASET_DIR
        else:
            DATASET_COUNT += 1
        return DATASET_COUNT


def _reset_dataset_count() -> None:
    global DATASET_COUNT, DATASET_COUNT_DIR
    with DATASET_COUNT_LOCK:
        DATASET_COUNT = 0
        DATASET_COUNT_DIR = DATASET_DIR


def ensure_dataset_structure():
    os.makedirs(os.path.join(DATASET_DIR, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(DATASET_DIR, "labels", "train"), exist_ok=True)
    yaml_path = os.path.join(DATASET_DIR, "data.yaml")
    if not os.path.exists(yaml_path):
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write(CANONICAL_14_CLASSES)


def _is_safe_allowed_static_path(request_path: str) -> bool:
    """Yalnızca /web/*, /models/*, /assets/*, /dataset/* yollarına izin verir; hassas dosyaları engeller."""
    raw_path = urllib.parse.urlsplit(request_path).path
    decoded = urllib.parse.unquote(raw_path)

    if "\\" in raw_path or "\\" in decoded or "\x00" in decoded:
        return False
    if ".." in raw_path.split("/") or ".." in decoded.split("/"):
        return False

    norm_path = posixpath.normpath(decoded)
    if not norm_path.startswith("/"):
        norm_path = "/" + norm_path
    if decoded.endswith("/") and not norm_path.endswith("/"):
        norm_path += "/"

    segments = [seg for seg in norm_path.split("/") if seg]
    if not segments:
        return False

    for seg in segments:
        low = seg.lower()
        if seg.startswith(".") or low in BLOCKED_EXACT_NAMES:
            return False

    last_low = segments[-1].lower()
    if last_low.endswith(BLOCKED_EXTENSIONS):
        return False

    if not (norm_path == "/web" or norm_path.startswith(ALLOWED_STATIC_PREFIXES)):
        return False

    base_real = os.path.realpath(DIRECTORY)
    target_real = os.path.realpath(os.path.join(base_real, *segments))
    allowed_roots = [os.path.realpath(os.path.join(base_real, p.strip("/"))) for p in ALLOWED_STATIC_PREFIXES]
    try:
        if os.path.commonpath([base_real, target_real]) != base_real:
            return False
        if not any(os.path.commonpath([root, target_real]) == root for root in allowed_roots):
            return False
    except ValueError:
        return False
    return True


def _extract_hostname(url_or_host: str, is_host_header: bool = False) -> str:
    val = (url_or_host or "").strip()
    if not val:
        return ""
    try:
        parsed = urllib.parse.urlsplit(f"http://{val}" if is_host_header else val)
        return (parsed.hostname or "").strip().lower()
    except ValueError:
        return ""


def _parse_bool_flag(raw_val, default: bool = True) -> bool:
    if raw_val is None:
        return default
    if isinstance(raw_val, bool):
        return raw_val
    low = str(raw_val).strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return default


class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def setup(self):
        super().setup()
        try:
            self.request.settimeout(30.0)
        except OSError:
            pass

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def finish(self):
        try:
            super().finish()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def list_directory(self, path):
        self.send_error(403, "Directory listing forbidden")
        return None

    def log_message(self, format, *args):
        # Yüksek frekanslı GPU çıkarım isteklerinde terminali kirletmemek için filtrele
        if args and isinstance(args[0], str) and "/api/gpu_yolo_infer" in args[0]:
            return
        super().log_message(format, *args)

    def _is_local_csrf_valid(self) -> bool:
        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch_site == "cross-site":
            return False

        host_hdr = self.headers.get("Host")
        if host_hdr is not None:
            host_name = _extract_hostname(host_hdr, is_host_header=True)
            if host_name not in LOCAL_CSRF_HOSTS:
                return False

        origin_hdr = self.headers.get("Origin")
        if origin_hdr is not None:
            if origin_hdr.strip().lower() == "null":
                return False
            origin_host = _extract_hostname(origin_hdr, is_host_header=False)
            if origin_host not in LOCAL_CSRF_HOSTS:
                return False

        referer_hdr = self.headers.get("Referer")
        if origin_hdr is None and referer_hdr is not None:
            ref_host = _extract_hostname(referer_hdr, is_host_header=False)
            if ref_host not in LOCAL_CSRF_HOSTS:
                return False

        return True

    def _read_request_body(self):
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return b"", None, None
        try:
            length = int(raw_len.strip())
        except (TypeError, ValueError):
            self.close_connection = True
            return None, 400, "Invalid Content-Length"
        if length < 0:
            self.close_connection = True
            return None, 400, "Negative Content-Length"
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            return None, 413, f"Payload too large (max {MAX_BODY_BYTES} bytes)"
        if length == 0:
            return b"", None, None
        chunks = []
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(remaining)
            if not chunk:
                self.close_connection = True
                return None, 400, "Incomplete request body"
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks), None, None

    def do_HEAD(self):
        try:
            req_path = urllib.parse.urlsplit(self.path).path
            if req_path.startswith("/api/"):
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if req_path in ("/", ""):
                self.send_response(302)
                self.send_header("Location", "/web/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if not _is_safe_allowed_static_path(self.path):
                self.send_error(403, "Forbidden")
                return
            super().do_HEAD()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def do_GET(self):
        try:
            req_path = urllib.parse.urlsplit(self.path).path

            if req_path in ("/", ""):
                self.send_response(302)
                self.send_header("Location", "/web/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            if req_path == "/api/gpu_status":
                gpu_info = get_cached_gpu_telemetry()
                self._send_json({
                    "ok": True,
                    "provider": getattr(YOLO_ENGINE, "active_provider", "CPUExecutionProvider"),
                    "device": getattr(YOLO_ENGINE, "device_label", "CPU"),
                    "infer_ms": getattr(YOLO_ENGINE, "last_infer_ms", 0.0),
                    "gpu": gpu_info,
                })
                return

            if req_path == "/api/competition_profiles":
                self._send_json(get_competition_profiles_payload())
                return

            if req_path == "/api/dataset_stats":
                ensure_dataset_structure()
                count = _get_dataset_count()
                self._send_json({"ok": True, "count": count, "path": "dataset"})
                return

            if req_path == "/api/download_dataset":
                ensure_dataset_structure()
                with tempfile.SpooledTemporaryFile(max_size=16 * 1024 * 1024) as spool:
                    with DATASET_COUNT_LOCK:
                        with zipfile.ZipFile(spool, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                            for root, _, files in os.walk(DATASET_DIR):
                                for file in files:
                                    full_p = os.path.join(root, file)
                                    rel_p = os.path.relpath(full_p, DIRECTORY)
                                    if os.path.isfile(full_p):
                                        zf.write(full_p, rel_p)
                    spool.seek(0, os.SEEK_END)
                    total_size = spool.tell()
                    spool.seek(0)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Disposition", 'attachment; filename="yolo11_rc_dataset.zip"')
                    self.send_header("Content-Length", str(total_size))
                    self.end_headers()
                    while True:
                        chunk = spool.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                return

            if req_path.startswith("/api/"):
                self._send_json({"ok": False, "error": "API endpoint not found"}, status=404)
                return

            if not _is_safe_allowed_static_path(self.path):
                self.send_error(403, "Forbidden")
                return

            super().do_GET()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:
            LOGGER.exception("Unhandled error in GET %s", self.path)
            self._send_json({"ok": False, "error": "Internal server error"}, status=500)

    def do_POST(self):
        try:
            parsed_url = urllib.parse.urlsplit(self.path)
            req_path = parsed_url.path

            if req_path == "/api/gpu_yolo_infer":
                if not self._is_local_csrf_valid():
                    self._send_json({"ok": False, "error": "Forbidden cross-origin request"}, status=403)
                    return
                raw, err_status, err_msg = self._read_request_body()
                if err_status is not None or raw is None:
                    self._send_json(
                        {"ok": False, "error": err_msg or "Invalid request body"},
                        status=err_status or 400,
                    )
                    return

                ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                qs = urllib.parse.parse_qs(parsed_url.query)
                gt_boxes = []

                if ctype == "image/jpeg":
                    np_arr = np.frombuffer(raw, dtype=np.uint8)
                    frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) if np_arr.size > 0 else None
                    if frame_bgr is None:
                        self._send_json({"ok": False, "error": "Invalid JPEG image payload"}, status=400)
                        return
                    x_pure = self.headers.get("X-Pure-Onnx")
                    q_pure = qs.get("pure_onnx", [None])[0]
                    pure_onnx = _parse_bool_flag(x_pure if x_pure is not None else q_pure, default=True)
                    gt_arg = None
                else:
                    try:
                        payload = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        self._send_json({"ok": False, "error": "Invalid JSON payload"}, status=400)
                        return
                    if not isinstance(payload, dict):
                        self._send_json({"ok": False, "error": "JSON payload must be an object"}, status=400)
                        return

                    img_b64 = payload.get("image", "")
                    if not isinstance(img_b64, str) or not img_b64:
                        self._send_json({"ok": False, "error": "Invalid image payload"}, status=400)
                        return
                    if "," in img_b64:
                        img_b64 = img_b64.split(",", 1)[1]
                    try:
                        img_bytes = base64.b64decode(img_b64, validate=True)
                    except (binascii.Error, ValueError):
                        self._send_json({"ok": False, "error": "Invalid base64 image payload"}, status=400)
                        return
                    np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                    frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) if np_arr.size > 0 else None
                    if frame_bgr is None:
                        self._send_json({"ok": False, "error": "Invalid image payload"}, status=400)
                        return

                    gt_raw = payload.get("gt_boxes", [])
                    if not isinstance(gt_raw, list):
                        gt_raw = []
                    for g in gt_raw:
                        if not isinstance(g, dict):
                            continue
                        try:
                            gt_boxes.append((
                                int(round(float(g.get("x1", 0)))),
                                int(round(float(g.get("y1", 0)))),
                                int(round(float(g.get("x2", 0)))),
                                int(round(float(g.get("y2", 0)))),
                                int(g.get("cls", 0)),
                                int(g.get("id", 0)),
                                float(g.get("dist", 5.0)),
                            ))
                        except (TypeError, ValueError):
                            continue

                    pure_onnx_raw = payload.get("pure_onnx", None)
                    pure_onnx = (len(gt_boxes) == 0) if pure_onnx_raw is None else bool(pure_onnx_raw)
                    gt_arg = None if (pure_onnx or not gt_boxes) else gt_boxes

                if not YOLO_LOCK.acquire(blocking=False):
                    self._send_json({
                        "ok": True,
                        "skipped": True,
                        "provider": getattr(YOLO_ENGINE, "active_provider", "CPUExecutionProvider"),
                        "device": getattr(YOLO_ENGINE, "device_label", "CPU"),
                        "infer_ms": getattr(YOLO_ENGINE, "last_infer_ms", 0.0),
                        "pure_onnx": pure_onnx,
                        "detections": [],
                    })
                    return

                try:
                    dets = YOLO_ENGINE.detect(frame_bgr, ground_truth_boxes=gt_arg) if YOLO_ENGINE else []
                finally:
                    YOLO_LOCK.release()

                gpu_info = get_cached_gpu_telemetry()
                self._send_json({
                    "ok": True,
                    "provider": getattr(YOLO_ENGINE, "active_provider", "CPUExecutionProvider"),
                    "device": getattr(YOLO_ENGINE, "device_label", "CPU"),
                    "infer_ms": getattr(YOLO_ENGINE, "last_infer_ms", 0.0),
                    "pure_onnx": pure_onnx,
                    "gpu": gpu_info,
                    "detections": [
                        {
                            "x1": int(d[0]),
                            "y1": int(d[1]),
                            "x2": int(d[2]),
                            "y2": int(d[3]),
                            "conf": float(d[4]),
                            "cls": int(d[5]),
                        }
                        for d in dets
                    ],
                })
                return

            if req_path == "/api/save_yolo_frame":
                if not self._is_local_csrf_valid():
                    self._send_json({"ok": False, "error": "Forbidden cross-origin request"}, status=403)
                    return

                global FRAME_COUNTER
                raw, err_status, err_msg = self._read_request_body()
                if err_status is not None or raw is None:
                    self._send_json(
                        {"ok": False, "error": err_msg or "Invalid request body"},
                        status=err_status or 400,
                    )
                    return

                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json({"ok": False, "error": "Invalid JSON payload"}, status=400)
                    return
                if not isinstance(payload, dict):
                    self._send_json({"ok": False, "error": "JSON payload must be an object"}, status=400)
                    return

                img_b64 = payload.get("image_base64") or payload.get("image") or ""
                if not isinstance(img_b64, str) or not img_b64:
                    self._send_json({"ok": False, "error": "Invalid image payload"}, status=400)
                    return
                if "," in img_b64:
                    img_b64 = img_b64.split(",", 1)[1]
                try:
                    img_bytes = base64.b64decode(img_b64, validate=True)
                except (binascii.Error, ValueError):
                    self._send_json({"ok": False, "error": "Invalid base64 image payload"}, status=400)
                    return

                np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                decoded = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) if np_arr.size > 0 else None
                if decoded is None:
                    self._send_json({"ok": False, "error": "Invalid JPEG image payload"}, status=400)
                    return

                ensure_dataset_structure()
                yolo_lines = list(payload.get("yolo_lines", [])) if isinstance(payload.get("yolo_lines"), list) else []
                if not yolo_lines and isinstance(payload.get("boxes"), list):
                    for b in payload.get("boxes", []):
                        if not isinstance(b, dict):
                            continue
                        try:
                            yolo_lines.append(
                                f"{int(b.get('cls', 0))} {float(b.get('x_center', 0.5)):.6f} "
                                f"{float(b.get('y_center', 0.5)):.6f} {float(b.get('width', 0.1)):.6f} "
                                f"{float(b.get('height', 0.1)):.6f}"
                            )
                        except (TypeError, ValueError):
                            continue

                with FRAME_COUNTER_LOCK:
                    FRAME_COUNTER += 1
                    seq = FRAME_COUNTER
                stamp = f"frame_{int(time.time() * 1000)}_{os.getpid()}_{seq:06d}"
                img_path = os.path.join(DATASET_DIR, "images", "train", f"{stamp}.jpg")
                lbl_path = os.path.join(DATASET_DIR, "labels", "train", f"{stamp}.txt")

                with open(img_path, "wb") as f_img:
                    f_img.write(img_bytes)
                with open(lbl_path, "w", encoding="utf-8") as f_lbl:
                    f_lbl.write("\n".join(str(line) for line in yolo_lines) + ("\n" if yolo_lines else ""))

                count = _increment_dataset_count()
                self._send_json({"ok": True, "count": count, "total_frames": count, "saved": stamp})
                return

            if req_path == "/api/clear_dataset":
                if not self._is_local_csrf_valid():
                    self._send_json({"ok": False, "error": "Forbidden cross-origin request"}, status=403)
                    return
                _, err_status, err_msg = self._read_request_body()
                if err_status is not None:
                    self._send_json({"ok": False, "error": err_msg}, status=err_status)
                    return
                ensure_dataset_structure()
                with DATASET_COUNT_LOCK:
                    for sub in [("images", "train"), ("labels", "train")]:
                        d = os.path.join(DATASET_DIR, *sub)
                        for f in os.listdir(d):
                            fp = os.path.join(d, f)
                            if os.path.isfile(fp):
                                os.remove(fp)
                    global DATASET_COUNT
                    DATASET_COUNT = 0
                self._send_json({"ok": True, "count": 0})
                return

            self.send_error(404, "Endpoint not found")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:
            LOGGER.exception("Unhandled error in POST %s", self.path)
            self._send_json({"ok": False, "error": "Internal server error"}, status=500)

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True


class ThreadedHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = sys.platform != "win32"
    daemon_threads = True


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="1:10 Otonom RC Three.js + RTX GPU Web Simülatörü")
    parser.add_argument("--port", type=int, default=PORT, help=f"Başlangıç HTTP portu (varsayılan: {PORT})")
    parser.add_argument("--no-browser", action="store_true", help="Tarayıcıyı otomatik açma")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    global YOLO_ENGINE
    configure_windows_console_utf8()
    args = parse_args(argv)

    model_path = os.path.join(DIRECTORY, CFG["models"]["detector"])
    cls_model_path = os.path.join(DIRECTORY, CFG["models"]["classifier"])
    YOLO_ENGINE = YOLOInferenceEngine(model_path=model_path, cls_model_path=cls_model_path, cfg=CFG)
    gpu_info = get_cached_gpu_telemetry()

    start_port = int(args.port)
    handler = CustomHTTPRequestHandler

    # Port meşgulse alternatif bir port bul (127.0.0.1 güvenli bağlamı)
    httpd = None
    bound_port = None
    for p in range(start_port, start_port + 20):
        try:
            httpd = ThreadedHTTPServer(("127.0.0.1", p), handler)
            bound_port = p
            break
        except OSError:
            continue

    if httpd is None or bound_port is None:
        print(
            f"[WEB] HATA: 127.0.0.1 üzerinde {start_port}..{start_port + 19} aralığındaki hiçbir port açılamadı.",
            file=sys.stderr,
        )
        return 1

    prev_sigterm = None
    is_main_thread = threading.current_thread() is threading.main_thread()
    if is_main_thread and hasattr(signal, "SIGTERM"):
        def _handle_sigterm(_signum, _frame):
            threading.Thread(target=httpd.shutdown, daemon=True).start()
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        url = f"http://127.0.0.1:{bound_port}/web/"
        print("=" * 68)
        print(" [WEB] 1:10 OTONOM RC ÜÇ BOYUTLU THREE.JS + RTX GPU TEST ORTAMI")
        print("=" * 68)
        print(f" [+] Yerel Sunucu Aktif          : {url}")
        print(f" [+] Aktif YOLO11n Çıkarım Cihazı: {YOLO_ENGINE.device_label}")
        print(f" [+] ONNX Runtime Sağlayıcısı    : {YOLO_ENGINE.active_provider} ({YOLO_ENGINE.last_infer_ms} ms)")
        print(f" [+] GPU VRAM & Sıcaklık         : {gpu_info['vram_used_mb']} / {gpu_info['vram_total_mb']} MiB | {gpu_info['temp_c']}°C")
        print(" [*] Web Serial API (ESP32 USB)  : AKTİF")
        print("=" * 68)
        print(" Çıkmak için CTRL+C tuşlarına basın.\n")

        if not args.no_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass

        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[WEB] Sunucu kapatılıyor...")
            httpd.shutdown()
    finally:
        if is_main_thread and prev_sigterm is not None and hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, prev_sigterm)
        httpd.server_close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
