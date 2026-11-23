#!/usr/bin/env python3
"""
1:10 Otonom RC Araç Three.js 3B Test Ortamı + NVIDIA RTX GPU YOLO11n Sunucusu
Tarayıcınızda (Chrome / Edge / Firefox) 3B WebGL simülatörünü başlatır ve
640x640 kamera karelerini NVIDIA GeForce RTX 4060 (CUDAExecutionProvider) üzerinde koşturur.
"""

import os
import sys

# Linux üzerinde sistem python3 ile çağrıldıysa GPU destekli ai_env sanal ortamına geç
AI_ENV_DIR = "/home/taha/ai_env"
AI_ENV_PYTHON = "/home/taha/ai_env/bin/python"
if (
    sys.platform != "win32"
    and os.path.exists(AI_ENV_PYTHON)
    and os.path.abspath(sys.prefix) != os.path.abspath(AI_ENV_DIR)
):
    os.execv(AI_ENV_PYTHON, [AI_ENV_PYTHON] + sys.argv)

import argparse
import base64
import http.server
import io
import json
import posixpath
import socketserver
import threading
import time
import urllib.parse
import webbrowser
import zipfile

import cv2
import numpy as np

from config import configure_windows_console_utf8, load_config
from fusion_and_controller import YOLOInferenceEngine, get_gpu_telemetry

CFG = load_config()
PORT = int(CFG.get("server", {}).get("web_port", 8080))
DIRECTORY = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(DIRECTORY, "dataset")

# Global GPU YOLO11n Motoru (Başlangıçta RTX 4060 CUDA üzerine yüklenir)
YOLO_ENGINE = None
YOLO_LOCK = threading.Lock()
GPU_CACHE = {"ts": 0.0, "data": get_gpu_telemetry()}
FRAME_COUNTER_LOCK = threading.Lock()
FRAME_COUNTER = 0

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
    now = time.time()
    if now - GPU_CACHE["ts"] > 1.0:
        GPU_CACHE["data"] = get_gpu_telemetry()
        GPU_CACHE["ts"] = now
    return GPU_CACHE["data"]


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

    if "\\" in raw_path or "\\" in decoded:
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

    if norm_path == "/web":
        return True
    return norm_path.startswith(ALLOWED_STATIC_PREFIXES)


class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def log_message(self, format, *args):
        # Yüksek frekanslı GPU çıkarım isteklerinde terminali kirletmemek için filtrele
        if args and isinstance(args[0], str) and "/api/gpu_yolo_infer" in args[0]:
            return
        super().log_message(format, *args)

    def do_GET(self):
        req_path = urllib.parse.urlsplit(self.path).path

        if req_path in ("/", ""):
            self.send_response(302)
            self.send_header("Location", "/web/")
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
            img_dir = os.path.join(DATASET_DIR, "images", "train")
            count = len([f for f in os.listdir(img_dir) if f.endswith(".jpg")])
            self._send_json({"ok": True, "count": count, "path": DATASET_DIR})
            return

        if req_path == "/api/download_dataset":
            ensure_dataset_structure()
            mem_zip = io.BytesIO()
            with zipfile.ZipFile(mem_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                for root, _, files in os.walk(DATASET_DIR):
                    for file in files:
                        full_p = os.path.join(root, file)
                        rel_p = os.path.relpath(full_p, DIRECTORY)
                        zf.write(full_p, rel_p)
            data = mem_zip.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="yolo11_rc_dataset.zip"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if req_path.startswith("/api/"):
            self._send_json({"ok": False, "error": "API endpoint not found"}, status=404)
            return

        if not _is_safe_allowed_static_path(self.path):
            self.send_error(403, "Forbidden")
            return

        super().do_GET()

    def do_POST(self):
        req_path = urllib.parse.urlsplit(self.path).path

        if req_path == "/api/gpu_yolo_infer":
            try:
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))

                img_b64 = payload.get("image", "")
                if "," in img_b64:
                    img_b64 = img_b64.split(",", 1)[1]
                img_bytes = base64.b64decode(img_b64)
                np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR) if np_arr.size > 0 else None
                if frame_bgr is None:
                    self._send_json({"ok": False, "error": "Invalid image payload"}, status=400)
                    return

                gt_raw = payload.get("gt_boxes", [])
                if not isinstance(gt_raw, list):
                    gt_raw = []
                gt_boxes = []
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

                with YOLO_LOCK:
                    dets = YOLO_ENGINE.detect(frame_bgr, ground_truth_boxes=gt_arg) if YOLO_ENGINE else []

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
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
            return

        if req_path == "/api/save_yolo_frame":
            try:
                global FRAME_COUNTER
                ensure_dataset_structure()
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))

                img_b64 = payload.get("image_base64") or payload.get("image") or ""
                if "," in img_b64:
                    img_b64 = img_b64.split(",", 1)[1]
                img_bytes = base64.b64decode(img_b64)
                yolo_lines = list(payload.get("yolo_lines", []))
                if not yolo_lines and "boxes" in payload:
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
                    f_lbl.write("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))

                img_dir = os.path.join(DATASET_DIR, "images", "train")
                count = len([f for f in os.listdir(img_dir) if f.endswith(".jpg")])
                self._send_json({"ok": True, "count": count, "total_frames": count, "saved": stamp})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
            return

        if req_path == "/api/clear_dataset":
            try:
                ensure_dataset_structure()
                for sub in [("images", "train"), ("labels", "train")]:
                    d = os.path.join(DATASET_DIR, *sub)
                    for f in os.listdir(d):
                        os.remove(os.path.join(d, f))
                self._send_json({"ok": True, "count": 0})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
            return

        self.send_error(404, "Endpoint not found")

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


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
    gpu_info = get_gpu_telemetry()

    start_port = int(args.port)
    handler = CustomHTTPRequestHandler

    # Port meşgulse alternatif bir port bul (127.0.0.1 güvenli bağlamı)
    for p in range(start_port, start_port + 20):
        try:
            with ThreadedHTTPServer(("127.0.0.1", p), handler) as httpd:
                url = f"http://127.0.0.1:{p}/web/"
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
                    httpd.server_close()
                return 0
        except OSError:
            continue

    print(
        f"[WEB] HATA: 127.0.0.1 üzerinde {start_port}..{start_port + 19} aralığındaki hiçbir port açılamadı.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
