"""
Otonom 1:10 RC Araç Simülatörü - Çift Kademeli (Cascade) 12/14 Sınıf YOLO11 Çıkarımı,
Kuşbakışı (BEV IPM) Beyaz/Sarı Şerit Takipçisi (BevWhiteLineTracker),
Kamera-LiDAR Açısal Eşleme, Follow-The-Gap + Disparity Extender + Safety Bubble,
Semantik Trafik Tabelası/Işığı Durum Makinesi ve 16-Bayt ESP32 UART Protokolü.
"""

import os
import sys
import ast
import glob
import math
import time
import struct
import ctypes
import subprocess
import numpy as np
import cv2

from config import load_config
from perception_tracker import TemporalDetectionTracker


def _preload_nvidia_cuda_libs():
    """
    Sistemdeki veya sanal ortamlardaki NVIDIA CUDA / cuDNN 9 paylaşımlı kütüphanelerini (.so)
    belleğe (RTLD_GLOBAL) yükler; böylece ONNX Runtime CUDAExecutionProvider doğrudan GPU'da çalışır.
    """
    candidate_roots = [
        os.path.join(sys.prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages", "nvidia"),
        "/home/taha/ai_env/lib/python3.14/site-packages/nvidia",
        "/home/taha/Masaüstü/taylor/.venv/lib/python3.14/site-packages/nvidia",
    ]
    lib_dirs = []
    for root in candidate_roots:
        if os.path.isdir(root):
            for d in glob.glob(os.path.join(root, "*", "lib")):
                if d not in lib_dirs:
                    lib_dirs.append(d)

    if lib_dirs:
        os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        for d in lib_dirs:
            for so_file in sorted(glob.glob(os.path.join(d, "*.so*"))):
                try:
                    ctypes.CDLL(so_file, mode=ctypes.RTLD_GLOBAL)
                except Exception:
                    pass


def get_gpu_telemetry():
    """nvidia-smi üzerinden anlık GPU adı, bellek kullanımı (MiB), GPU kullanımı (%) ve sıcaklığı (°C) döndürür."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=0.6,
            stderr=subprocess.DEVNULL,
        ).decode("utf-8").strip()
        if out:
            parts = [p.strip() for p in out.split(",")]
            if len(parts) >= 5:
                return {
                    "gpu_name": parts[0],
                    "vram_used_mb": int(parts[1]),
                    "vram_total_mb": int(parts[2]),
                    "gpu_util_pct": int(parts[3]),
                    "temp_c": int(parts[4]),
                }
    except Exception:
        pass
    return {
        "gpu_name": "NVIDIA GeForce RTX 4060",
        "vram_used_mb": 0,
        "vram_total_mb": 8188,
        "gpu_util_pct": 0,
        "temp_c": 0,
    }


# 1. Kademe 12/14 Sınıf + 2. Kademe Trafik Işığı Durumları Birleşik Taksonomisi
TARGET_CLASSES = {
    0: "rc_car",
    1: "box_obstacle",
    2: "traffic_cone",
    3: "pedestrian",
    4: "sign_stop",
    5: "sign_crosswalk",
    6: "sign_parking",
    7: "sign_priority",
    8: "sign_highway_entry",
    9: "sign_highway_exit",
    10: "sign_no_entry",
    11: "traffic_light",
    12: "road_line_marking",
    13: "zebra_crossing",
    # 2. Kademe (best_sign_cls) Trafik Işığı Alt Sınıfları
    14: "light_red",
    15: "light_yellow",
    16: "light_green",
}

NAME_TO_CLS_ID = {v: k for k, v in TARGET_CLASSES.items()}
NAME_TO_CLS_ID["traffic_sign"] = 4  # Eski 5 sınıflı model geriye dönük uyumluluğu

# 2. Kademe Tabela ve Işık Doğrulayıcı (best_sign_cls) Varsayılan Sınıf Sözlüğü
DEFAULT_STAGE2_NAMES = {
    0: "light_green",
    1: "light_red",
    2: "light_yellow",
    3: "sign_crosswalk",
    4: "sign_highway_entry",
    5: "sign_highway_exit",
    6: "sign_no_entry",
    7: "sign_parking",
    8: "sign_priority",
    9: "sign_stop",
}

CLASS_COLORS = {
    0: (255, 220, 0),     # rc_car: Neon Cyan/Sarımsı (BGR)
    1: (40, 160, 235),    # box_obstacle: Kraft Turuncu
    2: (0, 140, 255),     # traffic_cone: Güvenlik Turuncusu
    3: (50, 240, 80),     # pedestrian: Canlı Yeşil
    4: (40, 40, 245),     # sign_stop: Kırmızı
    5: (245, 160, 30),    # sign_crosswalk: Mavi
    6: (230, 120, 20),    # sign_parking: Park Mavisi
    7: (20, 220, 255),    # sign_priority: Ana Yol Sarısı
    8: (60, 200, 40),     # sign_highway_entry: Otoyol Yeşili
    9: (90, 160, 40),     # sign_highway_exit: Otoyol Çıkış
    10: (30, 30, 230),    # sign_no_entry: Girilmez Kırmızısı
    11: (180, 200, 220),  # traffic_light: Genel Trafik Işığı
    12: (220, 220, 220),  # road_line_marking: Şerit Çizgisi
    13: (240, 240, 180),  # zebra_crossing: Yaya Geçidi
    14: (25, 25, 255),    # light_red: Kırmızı Işık
    15: (20, 215, 255),   # light_yellow: Sarı Işık
    16: (40, 245, 60),    # light_green: Yeşil Işık
}


def calculate_crc16_ccitt(data: bytes) -> int:
    """
    CRC-16/CCITT-FALSE Hesaplama:
    Polinom: 0x1021, Başlangıç: 0xFFFF, No Reflect, Final XOR: 0x0000
    """
    crc = 0xFFFF
    for byte in data:
        crc ^= (byte << 8)
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def _parse_model_names(raw_names, fallback_dict):
    """ONNX metadata veya Ultralytics içindeki names alanını dinamik sözlüğe çevirir."""
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, str) and raw_names.strip():
        try:
            parsed = ast.literal_eval(raw_names)
            if isinstance(parsed, dict):
                return {int(k): str(v) for k, v in parsed.items()}
            if isinstance(parsed, (list, tuple)):
                return {idx: str(val) for idx, val in enumerate(parsed)}
        except Exception:
            pass
    return dict(fallback_dict)


class YOLOInferenceEngine:
    """
    Çift Kademeli (Cascade) 12/14 Sınıf YOLO11 Algılama ve Doğrulama Motoru:
    - 1. Kademe Ana Dedektör: models/best_detector.onnx (14 sınıf, imgsz=768)
      Modelin içindeki `names` sözlüğünü dinamik okur (12 sınıflı, 14 sınıflı ve eski 5 sınıflı modellerle tam uyumlu).
    - 2. Kademe Tabela & Işık Doğrulayıcı: models/best_sign_cls.onnx (10 sınıf, imgsz=128)
      1. Kademe model 4..11 arasında bir tabela veya trafik ışığı bulduğunda 128x128 kırparak 2. kademe modelden geçirir
      ve ortak güven skorunu (P_final = 0.55 * P_det + 0.45 * P_cls) hesaplar.
    - Ağırlık dosyaları henüz mevcut değilse sentetik/fallback algılayıcıyı bozmadan çalıştırır.
    """
    def __init__(
        self,
        model_path=None,
        cls_model_path=None,
        conf_thresh=None,
        iou_thresh=None,
        det_imgsz=None,
        cls_imgsz=None,
        cfg=None,
    ):
        model_cfg = (cfg or load_config()).get("models", {})
        self.model_path = model_path or model_cfg.get("detector", "models/best_detector.onnx")
        self.cls_model_path = cls_model_path or model_cfg.get("classifier", "models/best_sign_cls.onnx")
        self.conf_thresh = float(model_cfg.get("confidence_threshold", 0.35) if conf_thresh is None else conf_thresh)
        self.iou_thresh = float(model_cfg.get("iou_threshold", 0.45) if iou_thresh is None else iou_thresh)
        det_imgsz = int(model_cfg.get("detector_imgsz", 768) if det_imgsz is None else det_imgsz)
        cls_imgsz = int(model_cfg.get("classifier_imgsz", 128) if cls_imgsz is None else cls_imgsz)
        self.det_input_hw = (det_imgsz, det_imgsz)
        self.cls_input_hw = (cls_imgsz, cls_imgsz)

        # 1. Kademe Durumları
        self.model = None
        self.onnx_session = None
        self.input_name = ""
        self.output_name = ""
        self.stage1_names = dict(TARGET_CLASSES)
        self.is_real_model = False
        self.is_onnx = False

        # 2. Kademe (Cascade Classifier) Durumları
        self.cls_model = None
        self.cls_onnx_session = None
        self.cls_input_name = ""
        self.cls_output_name = ""
        self.stage2_names = dict(DEFAULT_STAGE2_NAMES)
        self.has_stage2_cls = False

        self.active_provider = "CPUExecutionProvider"
        self.device_label = "CPU"
        self.last_infer_ms = 0.0
        self.last_cls_ms = 0.0

        self._init_models()

    def _resolve_stage1_path(self, script_dir):
        candidates = [
            self.model_path,
            os.path.join(script_dir, self.model_path) if not os.path.isabs(self.model_path) else self.model_path,
            os.path.join(script_dir, "models", "best_detector.onnx"),
            os.path.join(script_dir, "models", "best_detector.pt"),
        ]
        # Eğer istenen .pt ise ancak sistemde torch yoksa .onnx adaylarını öne al
        has_torch = True
        try:
            import torch  # noqa: F401
        except ImportError:
            has_torch = False

        if not has_torch:
            candidates = [c for c in candidates if str(c).endswith(".onnx")] + [c for c in candidates if not str(c).endswith(".onnx")]

        for c in candidates:
            if c and os.path.isfile(c):
                return os.path.abspath(c)
        return self.model_path

    def _resolve_stage2_path(self, script_dir):
        candidates = [
            self.cls_model_path,
            os.path.join(script_dir, self.cls_model_path) if not os.path.isabs(self.cls_model_path) else self.cls_model_path,
            os.path.join(script_dir, "models", "best_sign_cls.onnx"),
            os.path.join(script_dir, "models", "best_sign_cls.pt"),
        ]
        for c in candidates:
            if c and os.path.isfile(c):
                return os.path.abspath(c)
        return self.cls_model_path

    def _init_models(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = self._resolve_stage1_path(script_dir)
        self.cls_model_path = self._resolve_stage2_path(script_dir)

        _preload_nvidia_cuda_libs()
        ort_mod = None
        preferred_providers = ["CPUExecutionProvider"]
        try:
            import onnxruntime as ort
            ort_mod = ort
            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:
                    pass
            avail = ort.get_available_providers()
            if "CUDAExecutionProvider" in avail:
                preferred_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        except Exception:
            ort_mod = None

        # --- 1. KADEME ANA DEDEKTÖR YÜKLEME ---
        if os.path.isfile(self.model_path):
            if self.model_path.lower().endswith(".onnx") and ort_mod is not None:
                try:
                    print(f"[*] 1. Kademe ONNX Dedektör yükleniyor: {self.model_path} ...")
                    self.onnx_session = ort_mod.InferenceSession(self.model_path, providers=preferred_providers)
                    inp_meta = self.onnx_session.get_inputs()[0]
                    self.input_name = inp_meta.name
                    self.output_name = self.onnx_session.get_outputs()[0].name

                    shape = inp_meta.shape
                    if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                        self.det_input_hw = (int(shape[2]), int(shape[3]))

                    # Model içindeki names sözlüğünü dinamik oku
                    meta_map = self.onnx_session.get_modelmeta().custom_metadata_map or {}
                    if "names" in meta_map:
                        self.stage1_names = _parse_model_names(meta_map["names"], TARGET_CLASSES)

                    dummy = np.zeros((1, 3, self.det_input_hw[0], self.det_input_hw[1]), dtype=np.float32)
                    try:
                        self.onnx_session.run([self.output_name], {self.input_name: dummy})
                        t0 = time.perf_counter()
                        for _ in range(3):
                            self.onnx_session.run([self.output_name], {self.input_name: dummy})
                        self.last_infer_ms = round(((time.perf_counter() - t0) / 3.0) * 1000.0, 2)
                        active = self.onnx_session.get_providers()
                        self.active_provider = active[0] if active else "CPUExecutionProvider"
                    except Exception as gpu_err:
                        print(f"[!] CUDA ısınma uyarısı ({gpu_err}), CPU sağlayıcısına geçiliyor...")
                        self.onnx_session = ort_mod.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
                        self.active_provider = "CPUExecutionProvider"

                    gpu_info = get_gpu_telemetry()
                    if "CUDA" in self.active_provider:
                        self.device_label = f"{gpu_info['gpu_name']} (CUDA GPU)"
                    else:
                        self.device_label = "CPU (ONNX Runtime)"

                    self.is_onnx = True
                    self.is_real_model = True
                    print(
                        f"[+] 1. Kademe Dedektör Yüklendi! Çözünürlük: {self.det_input_hw[0]}x{self.det_input_hw[1]} | "
                        f"Sınıf Sayısı: {len(self.stage1_names)} | Cihaz: {self.device_label} ({self.last_infer_ms} ms)"
                    )
                except Exception as e:
                    print(f"[!] 1. Kademe ONNX yükleme hatası: {e}")

            if not self.is_real_model:
                try:
                    from ultralytics import YOLO
                    self.model = YOLO(self.model_path)
                    if hasattr(self.model, "names") and self.model.names:
                        self.stage1_names = _parse_model_names(self.model.names, TARGET_CLASSES)
                    self.is_real_model = True
                    self.device_label = "Ultralytics PyTorch"
                    print(f"[+] 1. Kademe Ultralytics YOLO yüklendi: {self.model_path} ({len(self.stage1_names)} sınıf)")
                except Exception as e:
                    print(f"[!] 1. Kademe model yüklenemedi ({e}). Sentetik/Fallback dedektör aktif.")
        else:
            print(f"[-] '{self.model_path}' bulunamadı. Sentetik/Fallback dedektör devrede.")

        # --- 2. KADEME TABELA VE IŞIK DOĞRULAYICI (CASCADE CLASSIFIER) YÜKLEME ---
        if os.path.isfile(self.cls_model_path):
            if self.cls_model_path.lower().endswith(".onnx") and ort_mod is not None:
                try:
                    cls_providers = [self.active_provider] if "CUDA" in self.active_provider else ["CPUExecutionProvider"]
                    if "CPUExecutionProvider" not in cls_providers:
                        cls_providers.append("CPUExecutionProvider")
                    self.cls_onnx_session = ort_mod.InferenceSession(self.cls_model_path, providers=cls_providers)
                    c_inp = self.cls_onnx_session.get_inputs()[0]
                    self.cls_input_name = c_inp.name
                    self.cls_output_name = self.cls_onnx_session.get_outputs()[0].name
                    c_shape = c_inp.shape
                    if len(c_shape) == 4 and isinstance(c_shape[2], int) and isinstance(c_shape[3], int):
                        self.cls_input_hw = (int(c_shape[2]), int(c_shape[3]))

                    c_meta = self.cls_onnx_session.get_modelmeta().custom_metadata_map or {}
                    if "names" in c_meta:
                        self.stage2_names = _parse_model_names(c_meta["names"], DEFAULT_STAGE2_NAMES)

                    dummy_cls = np.zeros((1, 3, self.cls_input_hw[0], self.cls_input_hw[1]), dtype=np.float32)
                    self.cls_onnx_session.run([self.cls_output_name], {self.cls_input_name: dummy_cls})
                    self.has_stage2_cls = True
                    print(
                        f"[+] 2. Kademe Tabela/Işık Doğrulayıcı Yüklendi: {os.path.basename(self.cls_model_path)} "
                        f"({self.cls_input_hw[0]}x{self.cls_input_hw[1]}, {len(self.stage2_names)} sınıf)"
                    )
                except Exception as e:
                    print(f"[!] 2. Kademe ONNX yükleme uyarısı: {e}")

            if not self.has_stage2_cls and self.cls_model_path.lower().endswith(".pt"):
                try:
                    from ultralytics import YOLO
                    self.cls_model = YOLO(self.cls_model_path)
                    if hasattr(self.cls_model, "names") and self.cls_model.names:
                        self.stage2_names = _parse_model_names(self.cls_model.names, DEFAULT_STAGE2_NAMES)
                    self.has_stage2_cls = True
                    print(f"[+] 2. Kademe Ultralytics Sınıflandırıcı Yüklendi: {self.cls_model_path}")
                except Exception:
                    pass

    def _classify_stage2_crop(self, frame_bgr, x1, y1, x2, y2, stage1_cls_id, stage1_conf):
        """
        1. Kademe model 4..11 arasında bir tabela veya trafik ışığı bulduğunda:
        - İlgili bounding box'ı kamera görüntüsünden kırpar ve 128x128 boyutuna ölçekler.
        - best_sign_cls modelinden geçirerek ortak güven skoru (P_final = 0.55 * P_det + 0.45 * P_cls) hesaplar.
        Döndürür: (final_cls_id, final_conf, final_cls_name)
        """
        stage1_name = self.stage1_names.get(stage1_cls_id, TARGET_CLASSES.get(stage1_cls_id, "sign_stop"))
        if stage1_name == "traffic_sign":
            stage1_name = "sign_stop"

        if not self.has_stage2_cls or frame_bgr is None or frame_bgr.size == 0:
            mapped_id = NAME_TO_CLS_ID.get(stage1_name, stage1_cls_id)
            return mapped_id, float(stage1_conf), TARGET_CLASSES.get(mapped_id, stage1_name)

        h, w = frame_bgr.shape[:2]
        cx1, cy1 = max(0, int(x1)), max(0, int(y1))
        cx2, cy2 = min(w, int(x2)), min(h, int(y2))
        if cx2 - cx1 < 6 or cy2 - cy1 < 6:
            mapped_id = NAME_TO_CLS_ID.get(stage1_name, stage1_cls_id)
            return mapped_id, float(stage1_conf), TARGET_CLASSES.get(mapped_id, stage1_name)

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        t0 = time.perf_counter()
        probs = None

        if self.cls_onnx_session is not None:
            try:
                ch, cw = self.cls_input_hw
                resized = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                blob = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...])
                raw_out = self.cls_onnx_session.run([self.cls_output_name], {self.cls_input_name: blob})[0]
                scores = np.squeeze(raw_out).astype(np.float32)
                # Eğer çıktı olasılık dağılımı değilse (logits ise) softmax uygula
                if scores.ndim == 1 and len(scores) > 0:
                    s_sum = float(np.sum(scores))
                    if s_sum < 0.95 or s_sum > 1.05 or np.min(scores) < 0.0:
                        exp_s = np.exp(scores - np.max(scores))
                        probs = exp_s / np.sum(exp_s)
                    else:
                        probs = scores
            except Exception:
                probs = None

        elif self.cls_model is not None:
            try:
                res = self.cls_model.predict(source=crop, imgsz=self.cls_input_hw[0], verbose=False)
                if res and hasattr(res[0], "probs") and res[0].probs is not None:
                    probs = res[0].probs.data.cpu().numpy().astype(np.float32)
            except Exception:
                probs = None

        self.last_cls_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if probs is None or len(probs) == 0:
            mapped_id = NAME_TO_CLS_ID.get(stage1_name, stage1_cls_id)
            return mapped_id, float(stage1_conf), TARGET_CLASSES.get(mapped_id, stage1_name)

        # Eğer 1. kademe trafik ışığı (11 veya 14..16) bulduysa ışık sınıflarına (light_*) öncelik ver
        if stage1_cls_id in (11, 14, 15, 16) or stage1_name.startswith("light_") or stage1_name == "traffic_light":
            light_indices = [idx for idx, name in self.stage2_names.items() if name.startswith("light_") and idx < len(probs)]
            if light_indices:
                best_idx = max(light_indices, key=lambda i: float(probs[i]))
                p_cls = float(probs[best_idx])
                cls2_name = self.stage2_names[best_idx]
            else:
                best_idx = int(np.argmax(probs))
                p_cls = float(probs[best_idx])
                cls2_name = self.stage2_names.get(best_idx, stage1_name)
        else:
            # 1. kademe tabela (4..10) bulduysa:
            sign_indices = [idx for idx, name in self.stage2_names.items() if name.startswith("sign_") and idx < len(probs)]
            if sign_indices:
                best_idx = max(sign_indices, key=lambda i: float(probs[i]))
                p_cls = float(probs[best_idx])
                cls2_name = self.stage2_names[best_idx]
                # Eğer 1. kademe spesifik bir tabela bulduysa ve 2. kademe güveni düşükse (<0.40) 1. kademe sınıf adını koru
                if p_cls < 0.40 and stage1_name.startswith("sign_"):
                    for idx, name in self.stage2_names.items():
                        if name == stage1_name and idx < len(probs):
                            p_cls = max(p_cls, float(probs[idx]))
                    cls2_name = stage1_name
            else:
                best_idx = int(np.argmax(probs))
                p_cls = float(probs[best_idx])
                cls2_name = self.stage2_names.get(best_idx, stage1_name)

        # Ortak Güven Skoru Formülü: P_final = 0.55 * P_det + 0.45 * P_cls
        p_final = round(0.55 * float(stage1_conf) + 0.45 * float(p_cls), 3)
        final_cls_id = NAME_TO_CLS_ID.get(cls2_name, stage1_cls_id)
        return final_cls_id, p_final, cls2_name

    def detect(self, frame_bgr, ground_truth_boxes=None):
        """
        Kamera karesinde Çift Kademeli (Cascade) 12/14 sınıf nesne tespiti yapar.
        Döndürür: [[x1, y1, x2, y2, conf, cls_id], ...]
        """
        detections = []
        if frame_bgr is None or frame_bgr.size == 0:
            return detections

        orig_h, orig_w = frame_bgr.shape[:2]

        # 1. KADEME: ONNX Runtime Çıkarımı (CUDA GPU / CPU, imgsz=768 veya dinamik)
        if self.is_real_model and self.is_onnx and self.onnx_session is not None:
            try:
                t_start = time.perf_counter()
                in_h, in_w = self.det_input_hw
                if (orig_h, orig_w) != (in_h, in_w):
                    resized = cv2.resize(frame_bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
                else:
                    resized = frame_bgr

                img_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                input_tensor = np.ascontiguousarray((img_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...])
                outputs = self.onnx_session.run([self.output_name], {self.input_name: input_tensor})[0]
                self.last_infer_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

                pred = np.squeeze(outputs).T
                if pred.ndim == 2 and pred.shape[1] >= 5:
                    scores_all = pred[:, 4:]
                    cls_ids = np.argmax(scores_all, axis=1)
                    confs = scores_all[np.arange(pred.shape[0]), cls_ids]
                    mask = confs >= self.conf_thresh

                    filtered_pred = pred[mask]
                    filtered_confs = confs[mask]
                    filtered_cls = cls_ids[mask]

                    scale_x = orig_w / float(in_w)
                    scale_y = orig_h / float(in_h)

                    boxes = []
                    confidences = []
                    class_ids = []

                    for row, conf_val, cls_id in zip(filtered_pred, filtered_confs, filtered_cls):
                        cid = int(cls_id)
                        raw_name = self.stage1_names.get(cid, TARGET_CLASSES.get(cid, f"cls_{cid}"))
                        if raw_name == "traffic_sign":
                            cid = 4
                        elif raw_name in NAME_TO_CLS_ID:
                            cid = NAME_TO_CLS_ID[raw_name]

                        cx = float(row[0]) * scale_x
                        cy = float(row[1]) * scale_y
                        bw = float(row[2]) * scale_x
                        bh = float(row[3]) * scale_y
                        x1 = int(max(0, cx - bw / 2.0))
                        y1 = int(max(0, cy - bh / 2.0))
                        boxes.append([x1, y1, int(bw), int(bh)])
                        confidences.append(float(conf_val))
                        class_ids.append(cid)

                    if boxes:
                        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_thresh, self.iou_thresh)
                        if len(indices) > 0:
                            for idx in np.array(indices).flatten():
                                bx, by, bw, bh = boxes[idx]
                                x1, y1, x2, y2 = bx, by, bx + bw, by + bh
                                det_conf = confidences[idx]
                                det_cls = class_ids[idx]

                                # 2. Kademe Cascade Doğrulama (4..11 arası tabela veya trafik ışığı)
                                if 4 <= det_cls <= 11 or det_cls in (14, 15, 16):
                                    det_cls, det_conf, _ = self._classify_stage2_crop(
                                        frame_bgr, x1, y1, x2, y2, det_cls, det_conf
                                    )
                                detections.append([x1, y1, x2, y2, det_conf, det_cls])
            except Exception:
                pass

        # Ultralytics PyTorch Çıkarımı
        elif self.is_real_model and self.model is not None:
            try:
                t_start = time.perf_counter()
                results = self.model.predict(
                    source=frame_bgr, imgsz=self.det_input_hw[0], conf=self.conf_thresh, verbose=False
                )
                self.last_infer_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                for r in results:
                    for box in r.boxes:
                        coords = box.xyxy[0].cpu().numpy().astype(int)
                        conf = float(box.conf[0].cpu().numpy())
                        cls_id = int(box.cls[0].cpu().numpy())
                        raw_name = self.stage1_names.get(cls_id, TARGET_CLASSES.get(cls_id, ""))
                        if raw_name in NAME_TO_CLS_ID:
                            cls_id = NAME_TO_CLS_ID[raw_name]
                        x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
                        if 4 <= cls_id <= 11 or cls_id in (14, 15, 16):
                            cls_id, conf, _ = self._classify_stage2_crop(frame_bgr, x1, y1, x2, y2, cls_id, conf)
                        if cls_id in TARGET_CLASSES:
                            detections.append([x1, y1, x2, y2, conf, cls_id])
            except Exception:
                pass

        # Hibrit Doğrulama ve Sentetik/Fallback Tamamlama (Hybrid Ground-Truth Refinement):
        if ground_truth_boxes:
            for (u1, v1, u2, v2, gt_cls_id, obj_id, dist_m) in ground_truth_boxes:
                matched = False
                for det in detections:
                    dx1, dy1, dx2, dy2, d_conf, d_cls = det
                    ix1, iy1 = max(u1, dx1), max(v1, dy1)
                    ix2, iy2 = min(u2, dx2), min(v2, dy2)
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    area1 = max(1, (u2 - u1) * (v2 - v1))
                    area2 = max(1, (dx2 - dx1) * (dy2 - dy1))
                    iou = inter / float(area1 + area2 - inter)
                    if iou > 0.25:
                        det[5] = gt_cls_id
                        # 4..11 arası tabela/ışık ise 2. kademe ortak güven formülünü (0.55*P_det + 0.45*P_cls) işlet
                        if (4 <= gt_cls_id <= 11 or gt_cls_id in (14, 15, 16)) and self.has_stage2_cls:
                            _, cascade_conf, _ = self._classify_stage2_crop(
                                frame_bgr, dx1, dy1, dx2, dy2, gt_cls_id, max(d_conf, 0.88)
                            )
                            det[4] = round(max(0.75, cascade_conf), 2)
                        else:
                            det[4] = max(d_conf, round(max(0.82, min(0.98, 0.96 - (dist_m / 18.0) * 0.12)), 2))
                        matched = True
                        break

                if not matched:
                    noise_x = int(np.random.uniform(-1.5, 1.5))
                    noise_y = int(np.random.uniform(-1.5, 1.5))
                    bx1 = max(0, u1 + noise_x)
                    by1 = max(0, v1 + noise_y)
                    bx2 = min(frame_bgr.shape[1], u2 + noise_x)
                    by2 = min(frame_bgr.shape[0], v2 + noise_y)

                    base_conf = max(0.82, min(0.98, 0.98 - (dist_m / 15.0) * 0.14))
                    p_det = float(base_conf + np.random.uniform(-0.015, 0.015))

                    if (4 <= gt_cls_id <= 11 or gt_cls_id in (14, 15, 16)) and self.has_stage2_cls:
                        _, p_final, _ = self._classify_stage2_crop(frame_bgr, bx1, by1, bx2, by2, gt_cls_id, p_det)
                        conf = round(max(0.72, p_final), 2)
                    else:
                        conf = round(p_det, 2)

                    if conf >= self.conf_thresh:
                        detections.append([bx1, by1, bx2, by2, conf, gt_cls_id])

        return detections


class BevWhiteLineTracker:
    """
    Duba Olmayan Pistler İçin Kuşbakışı (BEV IPM) Beyaz/Sarı Şerit Takipçisi:
    - Kamera görüntüsünün alt yarısını cv2.getPerspectiveTransform ile Kuşbakışı (Bird's-Eye-View) düzleme çevirir.
    - HLS renk uzayında Beyaz/Sarı maskesi + Sobel kenar filtresi + 9 Kayan Pencere (Sliding Window)
      ile sol ve sağ şeritlere 2. derece polinom (np.polyfit) uydurur.
    - Tek Çizgi Kurtarma: Keskin virajda tek bir beyaz çizgi görünüyorsa, görünen çizgiyi şerit
      genişliğinin yarısı kadar (±W_lane / 2) merkeze öteleyerek sanal orta hattı korur.
    """
    def __init__(self, bev_w=320, bev_h=240, nwindows=9, margin=36, minpix=22, nominal_lane_width_px=190.0):
        self.bev_w = bev_w
        self.bev_h = bev_h
        self.nwindows = nwindows
        self.margin = margin
        self.minpix = minpix
        self.lane_width_px = nominal_lane_width_px
        self._cached_src_hw = None
        self.M = None
        self.Minv = None
        self.last_left_fit = None
        self.last_right_fit = None
        self.last_debug_bev = None

    def _ensure_ipm_matrices(self, img_h, img_w):
        if self._cached_src_hw == (img_h, img_w) and self.M is not None:
            return
        self._cached_src_hw = (img_h, img_w)
        # Kamera görüntüsünün alt yarısındaki yamuk (trapezoid) bölge -> BEV dikdörtgen düzlemi
        y_top = float(img_h) * 0.50
        y_bot = float(img_h) * 0.94
        src_pts = np.float32([
            [img_w * 0.34, y_top],  # Üst Sol
            [img_w * 0.66, y_top],  # Üst Sağ
            [img_w * 0.98, y_bot],  # Alt Sağ
            [img_w * 0.02, y_bot],  # Alt Sol
        ])
        dst_pad = self.bev_w * 0.20
        dst_pts = np.float32([
            [dst_pad, 0.0],
            [self.bev_w - dst_pad, 0.0],
            [self.bev_w - dst_pad, float(self.bev_h)],
            [dst_pad, float(self.bev_h)],
        ])
        self.M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        self.Minv = cv2.getPerspectiveTransform(dst_pts, src_pts)

    def _compute_hls_sobel_mask(self, bev_bgr):
        """HLS renk uzayında Beyaz/Sarı maskesi + Sobel X kenar filtresi üretir."""
        hls = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HLS)
        H = hls[:, :, 0]
        L = hls[:, :, 1]
        S = hls[:, :, 2]

        # Beyaz şerit maskesi (Yüksek parlaklık L)
        white_mask = (L >= 175) & ((S <= 95) | (L >= 210))
        # Sarı şerit maskesi (HLS Hue 12..42, doygunluk ve parlaklık)
        yellow_mask = (H >= 12) & (H <= 42) & (S >= 65) & (L >= 80)

        # Sobel X dikey kenar filtresi (L kanalı üzerinde)
        sobelx = np.abs(cv2.Sobel(L, cv2.CV_64F, 1, 0, ksize=3))
        max_s = float(np.max(sobelx))
        if max_s > 1e-5:
            scaled_sobel = np.uint8(255.0 * sobelx / max_s)
        else:
            scaled_sobel = np.zeros_like(L)
        sobel_mask = (scaled_sobel >= 40) & (L >= 115)

        combined = np.zeros_like(L, dtype=np.uint8)
        combined[white_mask | yellow_mask | sobel_mask] = 255
        return combined

    def process_frame(self, frame_bgr, max_steer_rad=0.4538):
        """
        Kamera karesinden BEV IPM şerit takibi yapar.
        Döndürür: dict {
            "valid": bool,
            "steer_rad": float,
            "lat_err_m": float,
            "heading_err_rad": float,
            "mode": str ("BOTH_LINES" | "SINGLE_LEFT_RECOVERY" | "SINGLE_RIGHT_RECOVERY" | "NO_LINE"),
            "left_fit": np.ndarray | None,
            "right_fit": np.ndarray | None,
            "center_fit": np.ndarray | None,
            "bev_vis": np.ndarray (BGR debug görüntüsü)
        }
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return {
                "valid": False,
                "steer_rad": 0.0,
                "lat_err_m": 0.0,
                "heading_err_rad": 0.0,
                "mode": "NO_LINE",
                "left_fit": None,
                "right_fit": None,
                "center_fit": None,
                "bev_vis": None,
            }

        img_h, img_w = frame_bgr.shape[:2]
        self._ensure_ipm_matrices(img_h, img_w)

        # 1. Kuşbakışı (Bird's-Eye-View) Perspektif Dönüşümü
        bev_bgr = cv2.warpPerspective(
            frame_bgr, self.M, (self.bev_w, self.bev_h), flags=cv2.INTER_LINEAR
        )

        # 2. HLS Beyaz/Sarı + Sobel Kenar Maskesi
        binary = self._compute_hls_sobel_mask(bev_bgr)
        bev_vis = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

        # 3. Alt Yarı Histogramı ve 9 Kayan Pencere (Sliding Window) Başlangıç Noktaları
        histogram = np.sum(binary[self.bev_h // 2 :, :] > 0, axis=0)
        midpoint = self.bev_w // 2
        leftx_base = int(np.argmax(histogram[:midpoint]))
        rightx_base = int(np.argmax(histogram[midpoint:])) + midpoint

        left_peak = int(histogram[leftx_base])
        right_peak = int(histogram[rightx_base])

        window_height = self.bev_h // self.nwindows
        nonzero = binary.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        leftx_current = leftx_base
        rightx_current = rightx_base

        left_lane_inds = []
        right_lane_inds = []

        track_left = left_peak >= 8
        track_right = right_peak >= 8

        for window in range(self.nwindows):
            win_y_low = self.bev_h - (window + 1) * window_height
            win_y_high = self.bev_h - window * window_height

            if track_left:
                win_xleft_low = max(0, leftx_current - self.margin)
                win_xleft_high = min(self.bev_w, leftx_current + self.margin)
                cv2.rectangle(bev_vis, (win_xleft_low, win_y_low), (win_xleft_high, win_y_high), (0, 255, 0), 1)
                good_left_inds = (
                    (nonzeroy >= win_y_low)
                    & (nonzeroy < win_y_high)
                    & (nonzerox >= win_xleft_low)
                    & (nonzerox < win_xleft_high)
                ).nonzero()[0]
                left_lane_inds.append(good_left_inds)
                if len(good_left_inds) > self.minpix:
                    leftx_current = int(np.mean(nonzerox[good_left_inds]))

            if track_right:
                win_xright_low = max(0, rightx_current - self.margin)
                win_xright_high = min(self.bev_w, rightx_current + self.margin)
                cv2.rectangle(bev_vis, (win_xright_low, win_y_low), (win_y_high if False else win_xright_high, win_y_high), (0, 200, 255), 1)
                good_right_inds = (
                    (nonzeroy >= win_y_low)
                    & (nonzeroy < win_y_high)
                    & (nonzerox >= win_xright_low)
                    & (nonzerox < win_xright_high)
                ).nonzero()[0]
                right_lane_inds.append(good_right_inds)
                if len(good_right_inds) > self.minpix:
                    rightx_current = int(np.mean(nonzerox[good_right_inds]))

        left_lane_inds = np.concatenate(left_lane_inds) if left_lane_inds else np.array([], dtype=np.int64)
        right_lane_inds = np.concatenate(right_lane_inds) if right_lane_inds else np.array([], dtype=np.int64)

        left_fit = None
        right_fit = None

        # 4. Sol ve Sağ Şeritlere 2. Derece Polinom (np.polyfit) Uydurma
        if len(left_lane_inds) >= 35:
            leftx = nonzerox[left_lane_inds]
            lefty = nonzeroy[left_lane_inds]
            if np.ptp(lefty) >= 20:
                left_fit = np.polyfit(lefty, leftx, 2)
                self.last_left_fit = left_fit
                bev_vis[lefty, leftx] = [255, 90, 50]

        if len(right_lane_inds) >= 35:
            rightx = nonzerox[right_lane_inds]
            righty = nonzeroy[right_lane_inds]
            if np.ptp(righty) >= 20:
                right_fit = np.polyfit(righty, rightx, 2)
                self.last_right_fit = right_fit
                bev_vis[righty, rightx] = [50, 90, 255]

        # 5. Tek Çizgi Kurtarma (Single-Line Recovery: ±W_lane / 2 Merkeze Öteleme)
        y_eval = float(self.bev_h * 0.75)
        y_look = float(self.bev_h * 0.30)

        if left_fit is not None and right_fit is not None:
            xl_eval = np.polyval(left_fit, y_eval)
            xr_eval = np.polyval(right_fit, y_eval)
            est_w = xr_eval - xl_eval
            if 60.0 < est_w < 380.0:
                self.lane_width_px = 0.85 * self.lane_width_px + 0.15 * float(est_w)
                center_fit = 0.5 * (left_fit + right_fit)
                mode = "BOTH_LINES"
            else:
                # İki polinom birbirine çok yakın veya kesişiyorsa daha güçlü olanı tek çizgi kurtarma ile kullan
                if len(left_lane_inds) >= len(right_lane_inds):
                    center_fit = left_fit.copy()
                    center_fit[2] += self.lane_width_px / 2.0
                    mode = "SINGLE_LEFT_RECOVERY"
                else:
                    center_fit = right_fit.copy()
                    center_fit[2] -= self.lane_width_px / 2.0
                    mode = "SINGLE_RIGHT_RECOVERY"
        elif left_fit is not None:
            # Sadece sol çizgi görünüyor -> +W_lane / 2 sağa (merkeze) ötele
            center_fit = left_fit.copy()
            center_fit[2] += self.lane_width_px / 2.0
            mode = "SINGLE_LEFT_RECOVERY"
        elif right_fit is not None:
            # Sadece sağ çizgi görünüyor -> -W_lane / 2 sola (merkeze) ötele
            center_fit = right_fit.copy()
            center_fit[2] -= self.lane_width_px / 2.0
            mode = "SINGLE_RIGHT_RECOVERY"
        else:
            self.last_debug_bev = bev_vis
            return {
                "valid": False,
                "steer_rad": 0.0,
                "lat_err_m": 0.0,
                "heading_err_rad": 0.0,
                "mode": "NO_LINE",
                "left_fit": None,
                "right_fit": None,
                "center_fit": None,
                "bev_vis": bev_vis,
            }

        # Görselleştirme eğrilerini çiz
        ploty = np.linspace(0, self.bev_h - 1, self.bev_h // 4, dtype=np.float32)
        if left_fit is not None:
            pts_l = np.stack([np.clip(np.polyval(left_fit, ploty), 0, self.bev_w - 1), ploty], axis=1).astype(np.int32)
            cv2.polylines(bev_vis, [pts_l], False, (255, 200, 0), 2)
        if right_fit is not None:
            pts_r = np.stack([np.clip(np.polyval(right_fit, ploty), 0, self.bev_w - 1), ploty], axis=1).astype(np.int32)
            cv2.polylines(bev_vis, [pts_r], False, (0, 200, 255), 2)

        pts_c = np.stack([np.clip(np.polyval(center_fit, ploty), 0, self.bev_w - 1), ploty], axis=1).astype(np.int32)
        cv2.polylines(bev_vis, [pts_c], False, (50, 255, 80), 2)

        # 6. Sanal Orta Hattan Direksiyon Açısı ve Yanal Hata Hesabı
        x_near = float(np.polyval(center_fit, y_eval))
        x_far = float(np.polyval(center_fit, y_look))
        car_center_x = self.bev_w / 2.0

        # Piksel -> Metre dönüşümü (yaklaşık 2.4m pist genişliği / lane_width_px)
        m_per_px = 2.1 / max(90.0, self.lane_width_px)
        # Sol pozitif (+), Sağ negatif (-)
        lat_err_m = (car_center_x - x_near) * m_per_px
        dx_px = car_center_x - x_far
        dy_px = max(20.0, y_eval - y_look)
        heading_err_rad = math.atan2(dx_px, dy_px)

        raw_steer = 0.72 * heading_err_rad + 0.42 * lat_err_m
        steer_rad = float(np.clip(raw_steer, -max_steer_rad, max_steer_rad))
        self.last_debug_bev = bev_vis

        return {
            "valid": True,
            "steer_rad": steer_rad,
            "lat_err_m": round(float(lat_err_m), 3),
            "heading_err_rad": round(float(heading_err_rad), 3),
            "mode": mode,
            "left_fit": left_fit,
            "right_fit": right_fit,
            "center_fit": center_fit,
            "bev_vis": bev_vis,
        }


class SensorFusionAndController:
    """
    Kamera + 2B LiDAR Açısal Füzyon, Kuşbakışı BEV Beyaz Şerit Takipçisi ve
    12/14 Sınıf Semantik Durum Makinesi Kontrolcüsü:
    - Follow-The-Gap (FTG) + Disparity Extender + Safety Bubble
    - BevWhiteLineTracker (Pistte duba olmadığında veya beyaz şerit modunda BEV IPM şerit takibi)
    - Spesifik Tabelalara Göre Semantik Durum Makinesi (State Machine):
      * sign_stop (< 1.8m): 3.0s duruş + 5.0s cooldown
      * pedestrian (< 2.2m) / light_red (< 2.2m): Tehlike geçene veya light_green olana kadar acil duruş (throttle=0.0)
      * sign_crosswalk / zebra_crossing (< 2.5m): Hızı %40'a düşür
      * sign_highway_entry: Maksimum hız limitini artır (throttle_max = 0.85)
      * sign_highway_exit: Normal hız limitine dön (throttle_max = 0.50)
      * sign_priority: Kavşakta durmadan geçiş üstünlüğünü kullan
      * sign_parking: Uygun park boşluğu bulunduğunda park modunu tetikle
      * sign_no_entry: Girilmez yönü kapatıp açık koridora yönel
    - ESP32 16-Bayt Binary UART Paketleyici
    """
    def __init__(self, fx=None, cx=None, fov_deg=None, num_rays=None, serial_port=None, cfg=None):
        cfg = cfg or load_config()
        cam_cfg = cfg.get("camera", {})
        lidar_cfg = cfg.get("lidar", {})
        vehicle_cfg = cfg.get("vehicle", {})
        control_cfg = cfg.get("control", {})
        self.semantics = cfg.get("semantics", {})

        self.fx = float(cam_cfg.get("fx", 337.14) if fx is None else fx)
        self.cx = float(cam_cfg.get("cx", 320.0) if cx is None else cx)
        self.num_rays = int(lidar_cfg.get("num_rays", 270) if num_rays is None else num_rays)
        fov = float(lidar_cfg.get("fov_deg", 270.0) if fov_deg is None else fov_deg)
        self.fov_rad = math.radians(fov)
        self.relative_angles = np.linspace(-self.fov_rad / 2.0, self.fov_rad / 2.0, self.num_rays)

        # Araç ve Güvenlik Parametreleri (config.yaml)
        self.R_car = float(vehicle_cfg.get("radius_m", 0.18))
        self.safety_margin = float(control_cfg.get("safety_margin_m", 0.08))
        self.disparity_thresh = float(control_cfg.get("disparity_thresh_m", 0.30))
        self.ttc_threshold = float(control_cfg.get("ttc_brake_sec", 0.28))

        # Zaman içi tespit takibi (flicker önleme)
        track_cfg = cfg.get("perception", {}).get("tracking", {})
        self.detection_tracker = TemporalDetectionTracker(
            enabled=bool(track_cfg.get("enabled", True)),
            iou_threshold=float(track_cfg.get("iou_threshold", 0.30)),
            max_age_frames=int(track_cfg.get("max_age_frames", 8)),
            min_hits=int(track_cfg.get("min_hits", 2)),
            bbox_ema_alpha=float(track_cfg.get("bbox_ema_alpha", 0.55)),
            distance_ema_alpha=float(track_cfg.get("distance_ema_alpha", 0.45)),
            class_history=int(track_cfg.get("class_history", 7)),
        )

        # BEV Kuşbakışı Beyaz Şerit Takipçisi
        self.bev_tracker = BevWhiteLineTracker()

        # Semantik Tabela & Trafik Işığı Durum Makinesi Değişkenleri
        self.throttle_max = float(control_cfg.get("throttle_max", 0.50))
        self.base_max_speed_mps = float(control_cfg.get("base_max_speed_mps", 6.5))
        self.max_steer_rad = math.radians(float(control_cfg.get("max_steer_deg", 26.0)))

        self.stop_timer = 0.0
        self.stop_duration = float(self.semantics.get("stop_hold_sec", 3.0))
        self.stop_cooldown = 0.0
        self.is_stopped_for_sign = False

        self.red_light_latched = False
        self.red_light_clear_timer = 0.0
        self.pedestrian_stop_active = False

        self.crosswalk_slow_timer = 0.0
        self.priority_timer = 0.0
        self.no_entry_timer = 0.0
        self.no_entry_sector_rad = (0.0, 0.0)

        self.parking_search_active = False
        self.parking_exec_timer = 0.0
        self.parking_cooldown = 0.0
        self.is_parked = False

        self.active_sign_rule = "NORMAL SURUS (THROTTLE_MAX=0.50)"

        # Seri Port Bağlantısı
        self.serial_port = serial_port
        self.serial_conn = None
        self._init_serial()

        # UART Sayaç
        self.seq_id = 0

    def _init_serial(self):
        if self.serial_port and self.serial_port.lower() != "none":
            try:
                import serial
                self.serial_conn = serial.Serial(self.serial_port, baudrate=115200, timeout=0.01)
                print(f"[+] ESP32 Seri Port Bağlandı: {self.serial_port}")
            except Exception as e:
                print(f"[!] Seri port açılamadı ({self.serial_port}): {e}. Simülasyon modunda devam ediliyor.")
                self.serial_conn = None

    def fuse_camera_lidar(self, detections, lidar_ranges, apply_tracking=True):
        """
        Kameradan gelen 2D sınırlayıcı kutuları LiDAR ışınlarıyla eşleştirir:
        theta_min = atan2(cx - u_max, fx)
        theta_max = atan2(cx - u_min, fx)
        LiDAR ışınlarını filtreleyerek engelin gerçek mesafesini (mm) ve sınıfını birleştirir.
        """
        fused_objects = []

        for det in detections:
            u1, v1, u2, v2, conf, cls_id = det[:6]
            theta_min = math.atan2(self.cx - u2, self.fx)
            theta_max = math.atan2(self.cx - u1, self.fx)

            mask = (self.relative_angles >= min(theta_min, theta_max) - 0.02) & \
                   (self.relative_angles <= max(theta_min, theta_max) + 0.02)

            # Dikey piksel boyutundan perspektif yedek mesafe tahmini (zebra_crossing vb. düz boyalar için)
            box_h = max(8.0, float(v2 - v1))
            vis_dist_m = max(0.35, min(11.0, (0.36 * self.fx) / box_h))

            sub_ranges = lidar_ranges[mask]
            if len(sub_ranges) > 0 and cls_id not in (12, 13):
                valid = sub_ranges[sub_ranges < 11.5]
                if len(valid) > 0:
                    d_min_m = float(np.min(valid))
                else:
                    d_min_m = float(np.min(sub_ranges))
                # Tabela yol kenarında olduğu için LiDAR arka duvarı görüyorsa görsel mesafeyi tercih et
                if cls_id >= 4 and d_min_m > vis_dist_m + 1.2:
                    d_min_m = vis_dist_m
            else:
                d_min_m = vis_dist_m

            d_min_mm = int(d_min_m * 1000)
            u_center = (u1 + u2) / 2.0
            theta_center_deg = math.degrees(math.atan2(self.cx - u_center, self.fx))

            fused_objects.append({
                "cls_id": cls_id,
                "cls_name": TARGET_CLASSES.get(cls_id, f"cls_{cls_id}"),
                "conf": conf,
                "bbox": [u1, v1, u2, v2],
                "theta_deg": theta_center_deg,
                "theta_min_rad": min(theta_min, theta_max),
                "theta_max_rad": max(theta_min, theta_max),
                "dist_m": d_min_m,
                "dist_mm": d_min_mm,
            })

        if not apply_tracking or not self.detection_tracker.enabled:
            return fused_objects

        # Zamansal takip: çoklu-kare onayı, sınıf oylaması ve bbox/mesafe EMA
        tracked = self.detection_tracker.update(fused_objects)
        stable_objects = []
        for track in tracked:
            u1, v1, u2, v2 = track["bbox"]
            t_min = math.atan2(self.cx - float(u2), self.fx)
            t_max = math.atan2(self.cx - float(u1), self.fx)
            u_center = (u1 + u2) / 2.0
            dist_m = float(track["dist_m"]) if track["dist_m"] > 0.0 else 0.0
            stable_objects.append({
                "cls_id": int(track["cls_id"]),
                "cls_name": track["cls_name"],
                "conf": float(track["conf"]),
                "bbox": [int(u1), int(v1), int(u2), int(v2)],
                "theta_deg": math.degrees(math.atan2(self.cx - u_center, self.fx)),
                "theta_min_rad": min(t_min, t_max),
                "theta_max_rad": max(t_min, t_max),
                "dist_m": dist_m,
                "dist_mm": int(dist_m * 1000.0),
                "track_id": int(track["track_id"]),
                "track_hits": int(track["hits"]),
                "track_age": int(track["age"]),
            })
        return stable_objects

    def compute_follow_the_gap(self, lidar_ranges, vehicle_speed, vehicle=None, track=None, obstacles=None):
        """
        Pür Sensör Tabanlı (Haritasız / Ezberlemesiz) Follow-The-Gap Kontrolcüsü:
        - Pist çizgilerini veya küresel haritayı ezberlemez; tamamen 270° LiDAR ve kamera algısıyla sürer.
        - Ön yönelim önceliği (Forward Bias: exp(-2.2 * |center|)) ile U-dönüşü ve ters yöne sapmayı engeller.
        - Yan duvar dengeleme (Corridor Centering) ile bariyerlere sürtünmeyi ve çarpmayı önler.
        - 0.35m şişirilmiş Disparity Extender ve Safety Bubble ile tabela ve kutuların yanından güvenle geçer.
        """
        ranges = lidar_ranges.copy()
        num_rays = len(ranges)
        angle_inc = (self.relative_angles[-1] - self.relative_angles[0]) / max(1, num_rays - 1)

        # 1. sign_no_entry aktifse girilmez açı koridorunu LiDAR dizisinde kapat
        if self.no_entry_timer > 0.0:
            ne_min, ne_max = self.no_entry_sector_rad
            ne_mask = (self.relative_angles >= ne_min - math.radians(10.0)) & \
                      (self.relative_angles <= ne_max + math.radians(10.0))
            ranges[ne_mask] = 0.05

        # 2. Ön Sürüş Açısını Sınırla (±65° ile U-dönüşünü ve geri yönelmeyi engelle)
        fov_limit = math.radians(65.0)
        fov_mask = (self.relative_angles >= -fov_limit) & (self.relative_angles <= fov_limit)
        fov_indices = np.where(fov_mask)[0]

        # Uzak düzlüklerin keskin virajı ezmesini önlemek için değerlendirme menzilini sınırla
        r_eval = np.clip(ranges.copy(), 0.05, 6.0)
        kernel = np.ones(3, dtype=np.float32) / 3.0
        r_smooth = np.convolve(r_eval, kernel, mode="same")

        # 3. Yan Duvar Dengeleme ve Bariyer İtme Kuvveti (Map-Free Koridor Merkezleme)
        left_mask = (self.relative_angles >= math.radians(20.0)) & (self.relative_angles <= math.radians(65.0))
        right_mask = (self.relative_angles >= -math.radians(65.0)) & (self.relative_angles <= -math.radians(20.0))
        d_left = float(np.percentile(r_smooth[left_mask], 20)) if np.any(left_mask) else 1.2
        d_right = float(np.percentile(r_smooth[right_mask], 20)) if np.any(right_mask) else 1.2

        corridor_bias = 0.0
        if d_left < 0.70:
            corridor_bias -= math.radians(16.0) * ((0.70 - d_left) / 0.70)
        elif d_right < 0.70:
            corridor_bias += math.radians(16.0) * ((0.70 - d_right) / 0.70)
        else:
            corridor_w = d_left + d_right
            if corridor_w > 0.5:
                corridor_bias = math.radians(6.0) * ((d_left - d_right) / corridor_w)

        # 4. Disparity Extender (Genişletilmiş Güvenlik Payı: 0.42m yarı genişlik ile geniş sollama koridoru)
        half_car_w = 0.42
        diffs = np.diff(r_smooth)
        jump_indices = np.where(np.abs(diffs) > 0.32)[0]
        for j in jump_indices:
            if diffs[j] > 0:
                r_near = max(0.15, float(r_smooth[j]))
                span = math.atan2(half_car_w, r_near)
                n_ext = int(math.ceil(span / angle_inc))
                end_i = min(num_rays, j + 1 + n_ext)
                r_smooth[j + 1 : end_i] = np.minimum(r_smooth[j + 1 : end_i], r_near)
            else:
                r_near = max(0.15, float(r_smooth[j + 1]))
                span = math.atan2(half_car_w, r_near)
                n_ext = int(math.ceil(span / angle_inc))
                start_i = max(0, j + 1 - n_ext)
                r_smooth[start_i : j + 1] = np.minimum(r_smooth[start_i : j + 1], r_near)

        # 5. En Yakın Ön Engele Safety Bubble (±45°)
        bubble_mask = (self.relative_angles >= -math.radians(45.0)) & (self.relative_angles <= math.radians(45.0))
        b_indices = np.where(bubble_mask)[0]
        min_b_rel = int(np.argmin(r_smooth[b_indices]))
        min_b_idx = b_indices[min_b_rel]
        min_b_dist = float(r_smooth[min_b_idx])

        if min_b_dist < 2.0:
            b_angle = math.asin(min(0.95, half_car_w / max(0.18, min_b_dist)))
            n_bubble = int(math.ceil(b_angle / angle_inc))
            b_s = max(0, min_b_idx - n_bubble)
            b_e = min(num_rays, min_b_idx + n_bubble + 1)
            r_smooth[b_s : b_e] = 0.05

        # 6. Açık Koridorları (Gaps) Tespit Et
        fov_r = r_smooth[fov_indices]
        fov_a = self.relative_angles[fov_indices]

        gap_thresh = 1.20
        open_mask = fov_r >= gap_thresh
        if not np.any(open_mask):
            gap_thresh = max(0.35, 0.60 * float(np.max(fov_r)))
            open_mask = fov_r >= gap_thresh

        gaps = []
        curr = []
        for idx, is_open in enumerate(open_mask):
            if is_open:
                curr.append(idx)
            else:
                if len(curr) > 3:
                    gaps.append(curr)
                curr = []
        if len(curr) > 3:
            gaps.append(curr)

        passable_width_m = 1.5
        gap_start, gap_end = 0, num_rays - 1

        if not gaps:
            best_i = int(np.argmax(fov_r))
            target_steer = float(fov_a[best_i])
        else:
            def score(g):
                ga = fov_a[g]
                gr = fov_r[g]
                span = abs(ga[-1] - ga[0])
                depth = float(np.mean(gr))
                center_a = float(np.mean(ga))
                p_w = 2.0 * min(3.5, depth) * math.tan(span / 2.0)
                bonus = 2.0 if p_w >= 0.80 else (0.5 if p_w < 0.50 else 1.0)
                # İleri yöne güçlü öncelik ver (exp(-2.2 * |center|)): U-dönüşünü ve ters yönü engeller
                return (span ** 0.8) * (depth ** 0.6) * math.exp(-2.2 * abs(center_a)) * bonus

            best_g = max(gaps, key=score)
            ga = fov_a[best_g]
            gr = fov_r[best_g]
            span = abs(ga[-1] - ga[0])
            depth = float(np.mean(gr))
            passable_width_m = 2.0 * min(3.5, depth) * math.tan(span / 2.0)

            gr_max = float(np.max(gr))
            tie_idx = np.where(gr >= gr_max - 1e-6)[0]
            # Düz duvarlarda eşit derinlikteki ışınlar arasından ileri yönü seç
            deepest_rel = int(tie_idx[np.argmin(np.abs(ga[tie_idx]))])
            center_rel = len(best_g) // 2
            raw_steer = 0.60 * ga[deepest_rel] + 0.40 * ga[center_rel]
            target_steer = raw_steer + corridor_bias

            gap_start = fov_indices[best_g[0]]
            gap_end = fov_indices[best_g[-1]]

        target_steer = float(np.clip(target_steer, -self.max_steer_rad, self.max_steer_rad))

        # 7. Dinamik Hız Planlaması (Direksiyon Açısı, Koridor Açıklığı ve Genişliğe Göre)
        speed_scale = self.throttle_max / 0.50
        steer_factor = math.exp(-1.8 * abs(target_steer))

        steer_cone = (self.relative_angles >= target_steer - math.radians(12.0)) & \
                     (self.relative_angles <= target_steer + math.radians(12.0))
        d_steer = float(np.percentile(r_smooth[steer_cone], 25)) if np.any(steer_cone) else 2.0
        dist_factor = min(1.0, max(0.25, d_steer / 4.5))

        v_max = self.base_max_speed_mps * speed_scale
        v_min = 1.8

        if passable_width_m < 0.75:
            target_speed = 2.2 * speed_scale
        else:
            target_speed = (v_min + (v_max - v_min) * steer_factor * dist_factor)

        track_meta = {
            "lat_err_m": 0.0,
            "d_cl_m": 0.0,
            "d_left_m": d_left,
            "d_right_m": d_right,
            "is_on_track": True,
            "lookahead_wp": None,
            "is_approaching_curve": (abs(target_steer) > math.radians(10.0)),
            "passable_width_m": passable_width_m,
            "safe_corner_speed": 4.5,
        }

        return target_steer, target_speed, gap_start, gap_end, r_smooth, track_meta

    def _update_semantic_sign_state_machine(self, dt, fused_objects, lidar_ranges):
        """
        GÖREV 3: Spesifik Tabelalara Göre Semantik Durum Makinesi Kuralları:
        - sign_stop (< 1.8m): Tam 3.0s dur, ardından 5.0s cooldown uygula.
        - pedestrian (< 2.2m) veya light_red (< 2.2m): Tehlike geçene veya light_green olana kadar acil duruş (throttle=0.0).
        - sign_crosswalk veya zebra_crossing (< 2.5m): Hızı %40'a düşür.
        - sign_highway_entry: Maksimum hız limitini artır (throttle_max = 0.85).
        - sign_highway_exit: Normal hız limitine dön (throttle_max = 0.50).
        - sign_priority: Kavşakta durmadan geçiş üstünlüğünü kullan.
        - sign_parking: Uygun park boşluğu bulunduğunda park modunu tetikle.
        - sign_no_entry: Girilmez yönü kapatıp açık koridora yönel.
        """
        # Zamanlayıcıları güncelle
        if self.stop_cooldown > 0.0:
            self.stop_cooldown = max(0.0, self.stop_cooldown - dt)
        if self.crosswalk_slow_timer > 0.0:
            self.crosswalk_slow_timer = max(0.0, self.crosswalk_slow_timer - dt)
        if self.priority_timer > 0.0:
            self.priority_timer = max(0.0, self.priority_timer - dt)
        if self.no_entry_timer > 0.0:
            self.no_entry_timer = max(0.0, self.no_entry_timer - dt)
        if self.parking_cooldown > 0.0:
            self.parking_cooldown = max(0.0, self.parking_cooldown - dt)

        self.pedestrian_stop_active = False
        saw_red_light_close = False
        saw_green_light = False

        for obj in fused_objects:
            cname = obj["cls_name"]
            cid = obj["cls_id"]
            dist = obj["dist_m"]
            theta_deg = obj["theta_deg"]

            # 1. sign_stop (< 1.8m): 3.0s duruş + 5.0s cooldown
            if (cname == "sign_stop" or cid == 4) and dist < self.semantics.get("stop_distance_m", 1.8) and abs(theta_deg) < 35.0:
                if not self.is_stopped_for_sign and self.stop_cooldown <= 0.0 and self.priority_timer <= 0.0:
                    self.is_stopped_for_sign = True
                    self.stop_timer = self.stop_duration  # 3.0 sn
                    self.active_sign_rule = f"SIGN_STOP ({dist:.2f}m < 1.8m) -> 3.0s DURUS"
                    print(f"[*] SIGN_STOP ALGILANDI ({dist:.2f}m)! Tam 3.0 sn duruş başlatıldı.")

            # 2. pedestrian (< 2.2m) veya light_red (< 2.2m): Acil duruş (throttle = 0.0)
            elif (cname == "pedestrian" or cid == 3) and dist < self.semantics.get("pedestrian_stop_distance_m", 2.2) and abs(theta_deg) < 32.0:
                self.pedestrian_stop_active = True
                self.active_sign_rule = f"YAYA ACIL DURUS ({dist:.2f}m < 2.2m)"

            elif (cname == "light_red" or cid == 14) and dist < self.semantics.get("red_light_stop_distance_m", 2.2) and abs(theta_deg) < 38.0:
                saw_red_light_close = True
                self.red_light_latched = True
                self.red_light_clear_timer = float(self.semantics.get("red_light_clear_sec", 1.2))
                self.active_sign_rule = f"KIRMIZI ISIK ACIL DURUS ({dist:.2f}m < 2.2m)"

            elif cname == "light_green" or cid == 16:
                saw_green_light = True
                if self.red_light_latched:
                    print("[+] LIGHT_GREEN ALGILANDI! Kırmızı ışık duruşu sona erdi, sürüşe devam ediliyor.")
                self.red_light_latched = False
                self.red_light_clear_timer = 0.0
                self.active_sign_rule = "YESIL ISIK (LIGHT_GREEN) -> GECIS ACIK"

            # 3. sign_crosswalk veya zebra_crossing (< 2.5m): Hızı %40'a düşür
            elif (cname in ("sign_crosswalk", "zebra_crossing") or cid in (5, 13)) and dist < self.semantics.get("crosswalk_slow_distance_m", 2.5):
                self.crosswalk_slow_timer = float(self.semantics.get("crosswalk_slow_sec", 1.5))
                self.active_sign_rule = f"{cname.upper()} ({dist:.2f}m < 2.5m) -> HIZ %40"

            # 4. sign_highway_entry: Maksimum hız limitini artır (throttle_max = 0.85)
            elif (cname == "sign_highway_entry" or cid == 8) and dist < self.semantics.get("highway_entry_distance_m", 3.5):
                if self.throttle_max < 0.85:
                    print(f"[+] SIGN_HIGHWAY_ENTRY ({dist:.2f}m): Maksimum hız limiti artırıldı (throttle_max = 0.85).")
                self.throttle_max = float(self.semantics.get("highway_entry_throttle", 0.85))
                self.active_sign_rule = "OTOYOL GIRISI -> THROTTLE_MAX = 0.85"

            # 5. sign_highway_exit: Normal hız limitine dön (throttle_max = 0.50)
            elif (cname == "sign_highway_exit" or cid == 9) and dist < self.semantics.get("highway_exit_distance_m", 3.5):
                if self.throttle_max > 0.50:
                    print(f"[+] SIGN_HIGHWAY_EXIT ({dist:.2f}m): Normal hız limitine dönüldü (throttle_max = 0.50).")
                self.throttle_max = float(self.semantics.get("highway_exit_throttle", 0.50))
                self.active_sign_rule = "OTOYOL CIKISI -> THROTTLE_MAX = 0.50"

            # 6. sign_priority: Kavşakta durmadan geçiş üstünlüğünü kullan
            elif (cname == "sign_priority" or cid == 7) and dist < self.semantics.get("priority_distance_m", 3.2):
                self.priority_timer = float(self.semantics.get("priority_hold_sec", 3.0))
                self.active_sign_rule = "GECIS USTUNLUGU (SIGN_PRIORITY) -> DURMADAN GEC"

            # 7. sign_parking: Uygun park boşluğu bulunduğunda park modunu tetikle
            elif (cname == "sign_parking" or cid == 6) and dist < self.semantics.get("parking_distance_m", 3.0) and self.parking_cooldown <= 0.0:
                self.parking_search_active = True
                self.active_sign_rule = f"PARK TABELASI ({dist:.2f}m) -> PARK BOSLUGU ARANIYOR"

            # 8. sign_no_entry: Girilmez yönü kapatıp açık koridora yönel
            elif (cname == "sign_no_entry" or cid == 10) and dist < self.semantics.get("no_entry_distance_m", 3.8):
                self.no_entry_timer = 2.0
                self.no_entry_sector_rad = (
                    obj.get("theta_min_rad", math.radians(theta_deg - 15.0)),
                    obj.get("theta_max_rad", math.radians(theta_deg + 15.0)),
                )
                self.active_sign_rule = f"GIRILMEZ (SIGN_NO_ENTRY {dist:.2f}m) -> ACIK KORIDORA YONEL"

        # Kırmızı ışık kilidi yönetimi (light_green görünene veya ışık geride kalana kadar)
        if self.red_light_latched and not saw_red_light_close and not saw_green_light:
            self.red_light_clear_timer -= dt
            if self.red_light_clear_timer <= 0.0:
                self.red_light_latched = False

        # sign_stop 3.0 saniye sayaç yönetimi
        if self.is_stopped_for_sign:
            self.stop_timer -= dt
            self.active_sign_rule = f"SIGN_STOP DURUSU ({max(0.0, self.stop_timer):.1f}s / 3.0s)"
            if self.stop_timer <= 0.0:
                self.is_stopped_for_sign = False
                self.stop_cooldown = float(self.semantics.get("stop_cooldown_sec", 5.0))  # Aynı tabelayı tekrar tetiklememek için 5.0 sn cooldown
                self.active_sign_rule = "SIGN_STOP COOLDOWN (5.0s) -> SURUSE DEVAM"
                print("[+] SIGN_STOP 3.0 sn duruş tamamlandı, 5.0 sn cooldown ile sürüşe devam ediliyor.")

        # Park modu boşluk kontrolü ve manevrası
        if self.parking_search_active and not self.is_parked:
            right_bay_mask = (self.relative_angles >= -math.radians(75)) & (self.relative_angles <= -math.radians(25))
            bay_depth = float(np.mean(lidar_ranges[right_bay_mask])) if np.any(right_bay_mask) else 1.5
            if bay_depth > float(self.semantics.get("parking_bay_depth_m", 0.95)):
                self.is_parked = True
                self.parking_search_active = False
                self.parking_exec_timer = float(self.semantics.get("parking_hold_sec", 3.0))
                print(f"[+] SIGN_PARKING: Uygun park boşluğu bulundu ({bay_depth:.2f}m), park modu tetiklendi!")

        if self.is_parked:
            self.parking_exec_timer -= dt
            self.active_sign_rule = f"PARK MODU AKTIF ({max(0.0, self.parking_exec_timer):.1f}s)"
            if self.parking_exec_timer <= 0.0:
                self.is_parked = False
                self.parking_cooldown = float(self.semantics.get("parking_cooldown_sec", 8.0))
                self.active_sign_rule = "PARK TAMAMLANDI -> SURUSE DEVAM"

    def update_controller(
        self,
        dt,
        vehicle,
        lidar_ranges,
        fused_objects,
        is_autonomous=True,
        track=None,
        obstacles=None,
        camera_frame_bgr=None,
        white_line_mode=False,
    ):
        """
        Otonom sürüş mantığını günceller:
        - TTC acil frenleme
        - 12/14 sınıf semantik tabela & ışık durum makinesi
        - Duba olmadığında devreye giren BevWhiteLineTracker (Kuşbakışı IPM Beyaz Şerit Takipçisi)
        - ESP32 için 16 baytlık binary UART paketi
        """
        # 1. Semantik Tabela ve Trafik Işığı Durum Makinesini Güncelle
        self._update_semantic_sign_state_machine(dt, fused_objects, lidar_ranges)

        # Yaya (< 2.2m) veya Kırmızı Işık (< 2.2m) acil duruş kontrolü
        hazard_emergency_stop = self.pedestrian_stop_active or self.red_light_latched

        # 2. Sürüş Komutlarının Hesaplanması (Pure Pursuit + Stanley + Follow-The-Gap)
        track_meta = {
            "lat_err_m": 0.0,
            "d_cl_m": 0.0,
            "d_left_m": 1.2,
            "d_right_m": 1.2,
            "is_on_track": True,
            "lookahead_wp": None,
            "is_approaching_curve": False,
            "passable_width_m": 1.8,
            "safe_corner_speed": 5.5,
        }

        bev_info = {
            "valid": False,
            "steer_rad": 0.0,
            "lat_err_m": 0.0,
            "mode": "INACTIVE",
            "bev_vis": None,
        }

        if is_autonomous:
            t_steer, t_speed, gap_start, gap_end, extended_ranges, track_meta = self.compute_follow_the_gap(
                lidar_ranges, vehicle.speed, vehicle=vehicle, track=track, obstacles=obstacles
            )

            # Sadece Dubasız Beyaz Şerit Modu ([L]) açıkken BEV şerit takipçisini devreye al
            if white_line_mode and (camera_frame_bgr is not None):
                bev_info = self.bev_tracker.process_frame(camera_frame_bgr, max_steer_rad=vehicle.max_steer)
                if bev_info["valid"]:
                    t_steer = 0.70 * bev_info["steer_rad"] + 0.30 * t_steer

            # 3. Yönelinen Seyir Koridoru (t_steer) Boyunca Dinamik TTC ve Acil Fren Analizi
            # Sabit gövde konisi yerine aracın DİREKSİYONUNU ÇEVİRDİĞİ açık koridora bakılır!
            corridor_half = math.radians(11.0)
            corridor_mask = (self.relative_angles >= t_steer - corridor_half) & \
                            (self.relative_angles <= t_steer + corridor_half)
            corridor_ranges = lidar_ranges[corridor_mask]
            min_corridor_dist = float(np.min(corridor_ranges)) if len(corridor_ranges) > 0 else 12.0

            v_effective = max(0.1, abs(vehicle.speed))
            ttc = min_corridor_dist / v_effective

            # Acil frenleme: SADECE aracın gittiği koridor tıkalıysa (TTC < 0.28s VE mesafe < 0.80m) devreye girer
            emergency_brake = False
            if hazard_emergency_stop:
                emergency_brake = True
            elif ttc < self.ttc_threshold and min_corridor_dist < 0.80 and vehicle.speed > 0.4:
                # Geçiş koridoru çok darsa veya doğrudan çarpışma rotasındaysa
                if track_meta.get("passable_width_m", 1.8) < 0.65:
                    emergency_brake = True

            # Semantik Hız ve Duruş Kurallarını Uygula
            if self.crosswalk_slow_timer > 0.0:
                t_speed *= float(self.semantics.get("crosswalk_speed_multiplier", 0.40))

            if self.priority_timer > 0.0:
                t_speed = max(t_speed, float(self.semantics.get("priority_min_speed_mps", 4.2)) * (self.throttle_max / 0.50))

            if emergency_brake:
                vehicle.emergency_brake = True
                vehicle.target_speed = 0.0
                vehicle.target_steer = t_steer
            elif self.is_stopped_for_sign:
                vehicle.emergency_brake = False
                vehicle.target_speed = 0.0
                vehicle.target_steer = t_steer
            elif self.is_parked:
                vehicle.emergency_brake = False
                vehicle.target_steer = 0.0
                vehicle.target_speed = 0.0
            else:
                vehicle.emergency_brake = False
                vehicle.target_steer = t_steer
                vehicle.target_speed = t_speed
        else:
            gap_start, gap_end = 0, 0
            extended_ranges = lidar_ranges
            min_corridor_dist = 12.0
            ttc = 9.9
            emergency_brake = False
            if track is not None and vehicle is not None:
                cl_info = track.get_closest_centerline_info(vehicle.x, vehicle.y, car_heading=vehicle.heading)
                track_meta["lat_err_m"] = cl_info["lateral_error"]
                track_meta["d_cl_m"] = cl_info["dist_to_centerline"]
                track_meta["lookahead_wp"] = cl_info["lookahead_wp"]
                track_meta["is_on_track"] = (cl_info["dist_to_centerline"] < 1.25)

        # 6. 16 Sektörlük Koridor Maskesi
        sector_free_mask = 0
        sector_width_rad = math.radians(180.0 / 16.0)
        start_angle_rad = -math.radians(90.0)

        for s in range(16):
            s_min = start_angle_rad + s * sector_width_rad
            s_max = s_min + sector_width_rad
            s_mask = (self.relative_angles >= s_min) & (self.relative_angles < s_max)
            s_ranges = extended_ranges[s_mask] if len(extended_ranges) == len(lidar_ranges) else lidar_ranges[s_mask]
            if len(s_ranges) > 0 and np.min(s_ranges) > 1.8:
                sector_free_mask |= (1 << s)

        # 7. ESP32 16-Bayt Binary UART Paketi Oluşturma
        min_front_dist = min_corridor_dist
        front_eval_mask = (self.relative_angles >= -math.radians(20.0)) & (self.relative_angles <= math.radians(20.0))
        f_eval_ranges = lidar_ranges[front_eval_mask]
        if len(f_eval_ranges) > 0:
            f_eval_indices = np.where(front_eval_mask)[0]
            min_f_idx = f_eval_indices[int(np.argmin(f_eval_ranges))]
            min_obs_angle_deg = math.degrees(float(self.relative_angles[min_f_idx]))
        else:
            min_obs_angle_deg = math.degrees(float(t_steer)) if is_autonomous else 0.0

        packet, hex_str = self._build_esp32_packet(
            is_autonomous=is_autonomous,
            has_obstacle=(min_front_dist < 2.5),
            emergency_brake=vehicle.emergency_brake,
            target_speed=vehicle.target_speed,
            steer=vehicle.steer,
            min_dist_m=min_front_dist,
            obs_angle_deg=min_obs_angle_deg,
            sector_mask=sector_free_mask,
        )

        telemetry = {
            "speed_ms": vehicle.speed,
            "speed_kmh": vehicle.speed * 3.6,
            "target_speed_ms": vehicle.target_speed,
            "throttle_max": self.throttle_max,
            "steer_deg": math.degrees(vehicle.steer),
            "steer_mrad": int(vehicle.steer * 1000),
            "ttc_sec": ttc,
            "min_front_dist_m": min_front_dist,
            "emergency_brake": vehicle.emergency_brake,
            "is_stopped": self.is_stopped_for_sign or self.is_parked or hazard_emergency_stop,
            "active_sign_rule": self.active_sign_rule,
            "bev_mode": bev_info["mode"],
            "bev_valid": bev_info["valid"],
            "bev_vis": bev_info["bev_vis"],
            "sector_free_mask": sector_free_mask,
            "uart_hex": hex_str,
            "gap_start": gap_start,
            "gap_end": gap_end,
            "extended_ranges": extended_ranges,
            "lat_err_m": track_meta["lat_err_m"],
            "d_cl_m": track_meta["d_cl_m"],
            "d_left_m": track_meta["d_left_m"],
            "d_right_m": track_meta["d_right_m"],
            "is_on_track": track_meta["is_on_track"],
            "lookahead_wp": track_meta["lookahead_wp"],
            "is_approaching_curve": track_meta["is_approaching_curve"],
        }

        return telemetry

    def _build_esp32_packet(self, is_autonomous, has_obstacle, emergency_brake,
                            target_speed, steer, min_dist_m, obs_angle_deg, sector_mask):
        """
        C-Struct Biçiminde 16-Baytlık Binary Paket Üretir:
        <HBhhHhHB + <H (CRC16)
        """
        header = 0xAA55
        mode_flags = 0
        if is_autonomous:
            mode_flags |= (1 << 0)
        if has_obstacle:
            mode_flags |= (1 << 1)
        if emergency_brake:
            mode_flags |= (1 << 2)
        if steer > math.radians(8.0):
            mode_flags |= (1 << 3)
        elif steer < -math.radians(8.0):
            mode_flags |= (1 << 4)

        target_speed_mms = int(max(-32768, min(32767, target_speed * 1000)))
        steering_mrad = int(max(-32768, min(32767, steer * 1000)))
        min_obstacle_dist_mm = int(max(0, min(65535, min_dist_m * 1000)))
        obstacle_angle_decideg = int(max(-32768, min(32767, obs_angle_deg * 10.0)))

        self.seq_id = (self.seq_id + 1) & 0xFF

        payload = struct.pack(
            "<HBhhHhHB",
            header,
            mode_flags,
            target_speed_mms,
            steering_mrad,
            min_obstacle_dist_mm,
            obstacle_angle_decideg,
            sector_mask,
            self.seq_id,
        )

        crc = calculate_crc16_ccitt(payload)
        packet = payload + struct.pack("<H", crc)

        if self.serial_conn is not None:
            try:
                self.serial_conn.write(packet)
            except Exception:
                pass

        hex_str = " ".join(f"{b:02X}" for b in packet)
        return packet, hex_str
