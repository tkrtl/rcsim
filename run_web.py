#!/home/taha/ai_env/bin/python
"""
1:10 Otonom RC Araç Three.js 3B Test Ortamı + NVIDIA RTX GPU YOLO11n Sunucusu
Tarayıcınızda (Chrome / Edge / Firefox) 3B WebGL simülatörünü başlatır ve
640x640 kamera karelerini NVIDIA GeForce RTX 4060 (CUDAExecutionProvider) üzerinde koşturur.
"""

import os
import sys

# Eğer sistem python3 ile çağrıldıysa otomatik olarak GPU destekli ai_env sanal ortamına geç
AI_ENV_DIR = "/home/taha/ai_env"
AI_ENV_PYTHON = "/home/taha/ai_env/bin/python"
if os.path.exists(AI_ENV_PYTHON) and os.path.abspath(sys.prefix) != os.path.abspath(AI_ENV_DIR):
    os.execv(AI_ENV_PYTHON, [AI_ENV_PYTHON] + sys.argv)

import json
import base64
import time
import zipfile
import io
import threading
import webbrowser
import http.server
import socketserver
import numpy as np
import cv2

from config import load_config
from fusion_and_controller import YOLOInferenceEngine, get_gpu_telemetry

CFG = load_config()
PORT = int(CFG.get("server", {}).get("web_port", 8080))
DIRECTORY = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(DIRECTORY, "dataset")

# Global GPU YOLO11n Motoru (Başlangıçta RTX 4060 CUDA üzerine yüklenir)
YOLO_ENGINE = None
YOLO_LOCK = threading.Lock()
GPU_CACHE = {"ts": 0.0, "data": get_gpu_telemetry()}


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
        yaml_content = (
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
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write(yaml_content)


class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def log_message(self, format, *args):
        # Yüksek frekanslı GPU çıkarım isteklerinde terminali kirletmemek için filtrele
        if "/api/gpu_yolo_infer" in (args[0] if args else ""):
            return
        super().log_message(format, *args)

    def do_GET(self):
        if self.path == "/api/gpu_status":
            gpu_info = get_cached_gpu_telemetry()
            self._send_json({
                "ok": True,
                "provider": getattr(YOLO_ENGINE, "active_provider", "CPUExecutionProvider"),
                "device": getattr(YOLO_ENGINE, "device_label", "CPU"),
                "infer_ms": getattr(YOLO_ENGINE, "last_infer_ms", 0.0),
                "gpu": gpu_info,
            })
            return

        if self.path == "/api/dataset_stats":
            ensure_dataset_structure()
            img_dir = os.path.join(DATASET_DIR, "images", "train")
            count = len([f for f in os.listdir(img_dir) if f.endswith(".jpg")])
            self._send_json({"ok": True, "count": count, "path": DATASET_DIR})
            return

        if self.path == "/api/download_dataset":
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

        super().do_GET()

    def do_POST(self):
        if self.path == "/api/gpu_yolo_infer":
            try:
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))

                img_b64 = payload.get("image", "")
                if "," in img_b64:
                    img_b64 = img_b64.split(",", 1)[1]
                img_bytes = base64.b64decode(img_b64)
                np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                gt_raw = payload.get("gt_boxes", [])
                gt_boxes = []
                for g in gt_raw:
                    gt_boxes.append((
                        int(g.get("x1", 0)),
                        int(g.get("y1", 0)),
                        int(g.get("x2", 0)),
                        int(g.get("y2", 0)),
                        int(g.get("cls", 0)),
                        int(g.get("id", 0)),
                        float(g.get("dist", 5.0)),
                    ))

                with YOLO_LOCK:
                    dets = YOLO_ENGINE.detect(frame_bgr, ground_truth_boxes=gt_boxes) if YOLO_ENGINE else []

                gpu_info = get_cached_gpu_telemetry()
                self._send_json({
                    "ok": True,
                    "provider": getattr(YOLO_ENGINE, "active_provider", "CPUExecutionProvider"),
                    "device": getattr(YOLO_ENGINE, "device_label", "CPU"),
                    "infer_ms": getattr(YOLO_ENGINE, "last_infer_ms", 0.0),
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

        if self.path == "/api/save_yolo_frame":
            try:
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
                        yolo_lines.append(
                            f"{int(b.get('cls', 0))} {float(b.get('x_center', 0.5)):.6f} "
                            f"{float(b.get('y_center', 0.5)):.6f} {float(b.get('width', 0.1)):.6f} "
                            f"{float(b.get('height', 0.1)):.6f}"
                        )

                stamp = f"frame_{int(time.time() * 1000)}_{os.getpid()}"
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

        if self.path == "/api/clear_dataset":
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
    allow_reuse_address = True
    daemon_threads = True


def main():
    global YOLO_ENGINE
    model_path = os.path.join(DIRECTORY, CFG["models"]["detector"])
    cls_model_path = os.path.join(DIRECTORY, CFG["models"]["classifier"])
    YOLO_ENGINE = YOLOInferenceEngine(model_path=model_path, cls_model_path=cls_model_path, cfg=CFG)
    gpu_info = get_gpu_telemetry()

    port = PORT
    handler = CustomHTTPRequestHandler

    # Port meşgulse alternatif bir port bul
    for p in range(PORT, PORT + 20):
        try:
            with ThreadedHTTPServer(("", p), handler) as httpd:
                url = f"http://localhost:{p}/web/"
                print("=" * 68)
                print(" 🚀 1:10 OTONOM RC ÜÇ BOYUTLU THREE.JS + RTX GPU TEST ORTAMI")
                print("=" * 68)
                print(f" [+] Yerel Sunucu Aktif          : {url}")
                print(f" [+] Aktif YOLO11n Çıkarım Cihazı: {YOLO_ENGINE.device_label}")
                print(f" [+] ONNX Runtime Sağlayıcısı    : {YOLO_ENGINE.active_provider} ({YOLO_ENGINE.last_infer_ms} ms)")
                print(f" [+] GPU VRAM & Sıcaklık         : {gpu_info['vram_used_mb']} / {gpu_info['vram_total_mb']} MiB | {gpu_info['temp_c']}°C")
                print(f" [*] Web Serial API (ESP32 USB)  : AKTİF")
                print("=" * 68)
                print(" Çıkmak için CTRL+C tuşlarına basın.\n")

                try:
                    webbrowser.open(url)
                except Exception:
                    pass

                httpd.serve_forever()
                break
        except OSError:
            continue

if __name__ == "__main__":
    main()
