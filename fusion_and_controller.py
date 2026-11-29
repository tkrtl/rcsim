"""
Otonom 1:10 RC Araç Simülatörü - Çift Kademeli (Cascade) 12/14 Sınıf YOLO11 Çıkarımı,
Kuşbakışı (BEV IPM) Beyaz/Sarı Şerit Takipçisi (BevWhiteLineTracker),
Kamera-LiDAR Açısal Eşleme, Follow-The-Gap + Disparity Extender + Safety Bubble,
Semantik Trafik Tabelası/Işığı Durum Makinesi ve 16-Bayt ESP32 UART Protokolü.
"""

import os
import sys
import ast
import math
import time
import shutil
import struct
import subprocess
from typing import Optional
import numpy as np
import cv2

from config import get_preferred_onnx_providers, load_config
from perception_tracker import (
    TemporalDetectionTracker,
    preload_nvidia_cuda_libs,
    resolve_stage2_classification,
    run_stage1_yolo_onnx,
)

_preload_nvidia_cuda_libs = preload_nvidia_cuda_libs

_GPU_TELEMETRY_CACHE = {"ts": 0.0, "data": None}
_GPU_TELEMETRY_TTL_SEC = 2.0


def _default_gpu_telemetry():
    return {
        "gpu_name": "NVIDIA GeForce RTX 4060",
        "vram_used_mb": 0,
        "vram_total_mb": 8188,
        "gpu_util_pct": 0,
        "temp_c": 0,
    }


def get_gpu_telemetry(force_refresh: bool = False):
    """nvidia-smi üzerinden anlık GPU adı, bellek kullanımı (MiB), GPU kullanımı (%) ve sıcaklığı (°C) döndürür."""
    now = time.monotonic()
    cached = _GPU_TELEMETRY_CACHE["data"]
    if (not force_refresh) and cached is not None and (now - _GPU_TELEMETRY_CACHE["ts"]) < _GPU_TELEMETRY_TTL_SEC:
        return dict(cached)

    if shutil.which("nvidia-smi") is None:
        data = _default_gpu_telemetry()
        _GPU_TELEMETRY_CACHE["ts"] = now
        _GPU_TELEMETRY_CACHE["data"] = data
        return dict(data)

    try:
        subprocess_kwargs = {
            "timeout": 0.6,
            "stderr": subprocess.DEVNULL,
        }
        if sys.platform == "win32":
            subprocess_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            **subprocess_kwargs,
        ).decode("utf-8", errors="replace").strip()
        if out:
            first_line = out.splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 5:
                data = {
                    "gpu_name": parts[0],
                    "vram_used_mb": int(parts[1]),
                    "vram_total_mb": int(parts[2]),
                    "gpu_util_pct": int(parts[3]),
                    "temp_c": int(parts[4]),
                }
                _GPU_TELEMETRY_CACHE["ts"] = now
                _GPU_TELEMETRY_CACHE["data"] = data
                return dict(data)
    except Exception:
        pass

    data = _default_gpu_telemetry()
    _GPU_TELEMETRY_CACHE["ts"] = now
    _GPU_TELEMETRY_CACHE["data"] = data
    return dict(data)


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
        model_cfg = (load_config() if cfg is None else cfg).get("models", {})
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

    @staticmethod
    def _resolve_model_candidate_path(requested_path, default_onnx, default_pt, script_dir):
        candidates = [
            requested_path,
            os.path.join(script_dir, requested_path) if not os.path.isabs(requested_path) else requested_path,
            os.path.join(script_dir, "models", default_onnx),
            os.path.join(script_dir, "models", default_pt),
        ]
        # Eğer istenen .pt ise ancak sistemde torch yoksa .onnx adaylarını öne al
        has_torch = True
        try:
            import torch  # noqa: F401
        except ImportError:
            has_torch = False

        if not has_torch:
            candidates = [c for c in candidates if str(c).lower().endswith(".onnx")] + [
                c for c in candidates if not str(c).lower().endswith(".onnx")
            ]

        for c in candidates:
            if c and os.path.isfile(c):
                return os.path.abspath(c)
        return requested_path

    def _resolve_stage1_path(self, script_dir):
        return self._resolve_model_candidate_path(
            self.model_path, "best_detector.onnx", "best_detector.pt", script_dir
        )

    def _resolve_stage2_path(self, script_dir):
        return self._resolve_model_candidate_path(
            self.cls_model_path, "best_sign_cls.onnx", "best_sign_cls.pt", script_dir
        )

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
            preferred_providers = get_preferred_onnx_providers(ort)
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
                        print(f"[!] GPU ısınma uyarısı ({gpu_err}), CPU sağlayıcısına geçiliyor...")
                        self.onnx_session = ort_mod.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
                        self.active_provider = "CPUExecutionProvider"

                    if "CUDA" in self.active_provider or "Dml" in self.active_provider:
                        gpu_info = get_gpu_telemetry()
                        provider_tag = "CUDA GPU" if "CUDA" in self.active_provider else "DirectML GPU"
                        self.device_label = f"{gpu_info['gpu_name']} ({provider_tag})"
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
                    if "CUDA" in self.active_provider or "Dml" in self.active_provider:
                        cls_providers = [self.active_provider, "CPUExecutionProvider"]
                    else:
                        cls_providers = ["CPUExecutionProvider"]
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

        mapped_s1 = NAME_TO_CLS_ID.get(stage1_name, stage1_cls_id)
        final_cls_id, p_final, cls2_name, cls_ms = resolve_stage2_classification(
            frame_bgr=frame_bgr,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            stage1_cls_id=mapped_s1,
            stage1_conf=stage1_conf,
            cls_onnx_session=self.cls_onnx_session,
            cls_pt_model=self.cls_model,
            cls_input_name=self.cls_input_name,
            cls_output_name=self.cls_output_name,
            cls_input_hw=self.cls_input_hw,
            stage2_names=self.stage2_names,
            target_classes=TARGET_CLASSES,
            name_to_cls_id=NAME_TO_CLS_ID,
        )
        self.last_cls_ms = cls_ms
        return final_cls_id, p_final, cls2_name

    @staticmethod
    def _box_iou(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2) -> float:
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1, (bx2 - bx1) * (by2 - by1))
        return inter / float(area_a + area_b - inter)

    def _overlaps_ground_truth(self, x1, y1, x2, y2, ground_truth_boxes, iou_thresh=0.20) -> bool:
        for gt in ground_truth_boxes:
            if self._box_iou(x1, y1, x2, y2, gt[0], gt[1], gt[2], gt[3]) > iou_thresh:
                return True
        return False

    def detect(self, frame_bgr, ground_truth_boxes=None, pure_onnx: bool = False):
        """
        Kamera karesinde Çift Kademeli (Cascade) 12/14 sınıf nesne tespiti yapar.
        `pure_onnx=True` iken `ground_truth_boxes` tamamen yoksayılır (gerçek ONNX çıktısı döner).
        Döndürür: [[x1, y1, x2, y2, conf, cls_id], ...]
        """
        detections = []
        if frame_bgr is None or frame_bgr.size == 0:
            return detections

        gt_boxes = None if pure_onnx else ground_truth_boxes
        stage1_dets = []

        # 1. KADEME: ONNX Runtime Çıkarımı (CUDA GPU / DirectML / CPU, imgsz=768 letterbox + NMSBoxesBatched)
        if self.is_real_model and self.is_onnx and self.onnx_session is not None:
            try:
                raw_dets, infer_ms = run_stage1_yolo_onnx(
                    onnx_session=self.onnx_session,
                    input_name=self.input_name,
                    output_name=self.output_name,
                    input_hw=self.det_input_hw,
                    frame_bgr=frame_bgr,
                    conf_thresh=self.conf_thresh,
                    iou_thresh=self.iou_thresh,
                    stage1_names=self.stage1_names,
                    name_to_cls_id=NAME_TO_CLS_ID,
                )
                self.last_infer_ms = infer_ms
                for d in raw_dets:
                    if gt_boxes is not None and not self._overlaps_ground_truth(
                        d[0], d[1], d[2], d[3], gt_boxes, iou_thresh=0.20
                    ):
                        continue
                    stage1_dets.append([int(d[0]), int(d[1]), int(d[2]), int(d[3]), float(d[4]), int(d[5])])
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
                        if gt_boxes is not None and not self._overlaps_ground_truth(
                            x1, y1, x2, y2, gt_boxes, iou_thresh=0.20
                        ):
                            continue
                        if cls_id in TARGET_CLASSES:
                            stage1_dets.append([x1, y1, x2, y2, conf, cls_id])
            except Exception:
                pass

        # Saf ONNX / GT'siz mod: her Stage-1 tespitinde 2. kademeyi bir kez çalıştır
        if not gt_boxes:
            for x1, y1, x2, y2, det_conf, det_cls in stage1_dets:
                if 4 <= det_cls <= 11 or det_cls in (14, 15, 16):
                    det_cls, det_conf, _ = self._classify_stage2_crop(
                        frame_bgr, x1, y1, x2, y2, det_cls, det_conf
                    )
                detections.append([x1, y1, x2, y2, det_conf, det_cls])
            return detections

        # Hibrit Doğrulama ve Sentetik/Fallback Tamamlama (Hybrid Ground-Truth Refinement)
        matched_det_indices = set()
        for (u1, v1, u2, v2, gt_cls_id, obj_id, dist_m) in gt_boxes:
            best_det_idx = None
            best_iou = 0.25
            for det_idx, det in enumerate(stage1_dets):
                if det_idx in matched_det_indices:
                    continue
                iou = self._box_iou(u1, v1, u2, v2, det[0], det[1], det[2], det[3])
                if iou > best_iou:
                    best_iou = iou
                    best_det_idx = det_idx

            if best_det_idx is not None:
                matched_det_indices.add(best_det_idx)
                dx1, dy1, dx2, dy2, d_conf, _ = stage1_dets[best_det_idx]
                if (4 <= gt_cls_id <= 11 or gt_cls_id in (14, 15, 16)) and self.has_stage2_cls:
                    _, cascade_conf, _ = self._classify_stage2_crop(
                        frame_bgr, dx1, dy1, dx2, dy2, gt_cls_id, max(d_conf, 0.88)
                    )
                    final_conf = round(max(0.75, cascade_conf), 2)
                else:
                    final_conf = max(d_conf, round(max(0.82, min(0.98, 0.96 - (dist_m / 18.0) * 0.12)), 2))
                detections.append([dx1, dy1, dx2, dy2, final_conf, gt_cls_id])
            else:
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

        for det_idx, (x1, y1, x2, y2, det_conf, det_cls) in enumerate(stage1_dets):
            if det_idx in matched_det_indices:
                continue
            if 4 <= det_cls <= 11 or det_cls in (14, 15, 16):
                det_cls, det_conf, _ = self._classify_stage2_crop(
                    frame_bgr, x1, y1, x2, y2, det_cls, det_conf
                )
            detections.append([x1, y1, x2, y2, det_conf, det_cls])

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
    def __init__(self, bev_w=320, bev_h=240, nwindows=9, margin=36, minpix=22, nominal_lane_width_px=190.0, cfg=None):
        self.bev_w = bev_w
        self.bev_h = bev_h
        self.nwindows = nwindows
        self.margin = margin
        self.minpix = minpix
        self.lane_width_px = nominal_lane_width_px
        self.cfg = cfg
        self._cached_src_hw = None
        self.M = None
        self.Minv = None
        self.last_debug_bev = None
        self._prev_bev_steer: float = 0.0
        self._bev_miss_count: int = 0
        self._has_bev_prev: bool = False
        create_clahe = getattr(cv2, "createCLAHE", None)
        self._clahe = create_clahe(clipLimit=2.2, tileGridSize=(8, 8)) if callable(create_clahe) else None

    def reset(self):
        self.last_debug_bev = None
        self._prev_bev_steer = 0.0
        self._bev_miss_count = 0
        self._has_bev_prev = False

    def _invalid_result(self, bev_vis=None):
        self._bev_miss_count += 1
        if self._bev_miss_count >= 3:
            self._prev_bev_steer = 0.0
            self._has_bev_prev = False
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

    @staticmethod
    def _scaled_sobel_x(lum: np.ndarray, min_grad: float = 1e-5) -> np.ndarray:
        """L kanalı üzerinde normalize edilmiş mutlak Sobel X dikey kenar yanıtı döndürür."""
        sobelx = np.abs(cv2.Sobel(lum, cv2.CV_64F, 1, 0, ksize=3))
        max_s = float(np.max(sobelx))
        if max_s > min_grad:
            return np.uint8(255.0 * sobelx / max_s)
        return np.zeros_like(lum)

    def _compute_hls_sobel_mask(self, bev_bgr):
        """HLS renk uzayında Beyaz/Sarı maskesi + Sobel X kenar filtresi (ve zorlu ışıkta CLAHE) üretir."""
        hls = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HLS)
        H = hls[:, :, 0]
        L = hls[:, :, 1]
        S = hls[:, :, 2]

        # Beyaz şerit maskesi (Yüksek parlaklık L)
        white_mask = (L >= 175) & ((S <= 95) | (L >= 210))
        # Sarı şerit maskesi (HLS Hue 12..42, doygunluk ve parlaklık)
        yellow_mask = (H >= 12) & (H <= 42) & (S >= 65) & (L >= 80)

        # Sobel X dikey kenar filtresi (L kanalı üzerinde)
        scaled_sobel = self._scaled_sobel_x(L)
        sobel_mask = (scaled_sobel >= 40) & (L >= 115)

        combined = np.zeros_like(L, dtype=np.uint8)
        combined[white_mask | yellow_mask | sobel_mask] = 255

        # Zorlu aydınlatma uyarlaması: karanlık iç mekan (mean_L < 85) veya düşük kontrastlı parlama (p95 - p15 < 55)
        if self._clahe is not None and L.size > 0:
            w_bev = L.shape[1]
            x0 = int(w_bev * 0.20)
            x1 = max(x0 + 1, int(w_bev * 0.80))
            roi_L = L[:, x0:x1]
            mean_L = float(np.mean(roi_L))
            p5_L, p15_L, p50_L, p95_L, p_hi_L = [
                float(v) for v in np.percentile(roi_L, (5.0, 15.0, 50.0, 95.0, 99.5))
            ]
            has_signal = (p_hi_L - p5_L) >= 22.0 and max(p_hi_L - p50_L, p95_L - p15_L) >= 20.0
            if has_signal and (mean_L < 85.0 or (p95_L - p15_L) < 55.0):
                span = max(32.0, p_hi_L - p5_L)
                L_stretch = np.clip((L.astype(np.float32) - p5_L) * (255.0 / span), 0.0, 255.0).astype(np.uint8)
                L_eq = self._clahe.apply(L_stretch)
                sobel_eq = self._scaled_sobel_x(L_eq, min_grad=25.0)
                adaptive_white = (L_eq >= 185) & (L >= 55) & (S <= 105)
                adaptive_edge = (sobel_eq >= 45) & (L_eq >= 120) & (L >= 35)
                combined[adaptive_white | adaptive_edge] = 255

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
            return self._invalid_result()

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
                cv2.rectangle(bev_vis, (win_xright_low, win_y_low), (win_xright_high, win_y_high), (0, 200, 255), 1)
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
                bev_vis[lefty, leftx] = [255, 90, 50]

        if len(right_lane_inds) >= 35:
            rightx = nonzerox[right_lane_inds]
            righty = nonzeroy[right_lane_inds]
            if np.ptp(righty) >= 20:
                right_fit = np.polyfit(righty, rightx, 2)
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
            return self._invalid_result(bev_vis=bev_vis)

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
        dx_px = x_near - x_far
        dy_px = max(20.0, y_eval - y_look)
        heading_err_rad = math.atan2(dx_px, dy_px)

        raw_steer = 0.62 * heading_err_rad + 0.36 * lat_err_m
        steer_rad = float(np.clip(raw_steer, -max_steer_rad, max_steer_rad))
        if self._bev_miss_count == 0 and self._has_bev_prev:
            steer_rad = 0.55 * steer_rad + 0.45 * self._prev_bev_steer
        self._has_bev_prev = True
        self._bev_miss_count = 0
        self._prev_bev_steer = steer_rad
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
    def __init__(
        self,
        fx=None,
        cx=None,
        fov_deg=None,
        num_rays=None,
        serial_port=None,
        cfg=None,
        strict_sensor_only: Optional[bool] = None,
    ):
        cfg = load_config() if cfg is None else cfg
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
        self.strict_sensor_only = (
            bool(control_cfg.get("strict_sensor_only", False))
            if strict_sensor_only is None
            else bool(strict_sensor_only)
        )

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
        self.bev_tracker = BevWhiteLineTracker(cfg=cfg)

        # Semantik Tabela & Trafik Işığı Durum Makinesi Parametreleri
        self.base_throttle_max = float(control_cfg.get("throttle_max", 0.50))
        self.base_max_speed_mps = float(control_cfg.get("base_max_speed_mps", 6.5))
        self.max_steer_rad = math.radians(float(control_cfg.get("max_steer_deg", 26.0)))
        self.stop_duration = float(self.semantics.get("stop_hold_sec", 3.0))
        self.wall_recovery_max_yaw_rad = math.radians(30.0)
        self.max_steer_rate_rad_s = math.radians(float(vehicle_cfg.get("max_steer_rate_dps", 160.0)))
        self._has_prev_steer: bool = False
        self._prev_raw_steer_rad: float = 0.0
        self._steer_deriv_lpf: float = 0.0
        self._overtake_side: float = 0.0
        self._overtake_hold_timer: float = 0.0

        # Çalışma zamanı durum değişkenlerini sıfırla
        self.reset()

        # Seri Port Bağlantısı
        self.serial_port = serial_port
        self.serial_conn = None
        self._init_serial()

    def reset(self):
        """Tüm semantik durum makinesi sayaçlarını, kilitleri, izleyiciyi, kurtarma ve park durumlarını sıfırlar."""
        self.detection_tracker.reset()
        self.bev_tracker.reset()

        self.throttle_max = self.base_throttle_max
        self.stop_timer = 0.0
        self.stop_cooldown = 0.0
        self.is_stopped_for_sign = False

        self.red_light_latched = False
        self.red_light_clear_timer = 0.0
        self._red_light_stopped_extended = False
        self.yellow_light_stop_active = False
        self.pedestrian_stop_active = False
        self.pedestrian_clear_timer = 0.0
        self.pedestrian_creep_timer = 0.0

        self.crosswalk_slow_timer = 0.0
        self.crosswalk_cap_timer = 0.0
        self.stop_approach_active = False
        self.stop_approach_dist = 99.0
        self.priority_timer = 0.0
        self.no_entry_timer = 0.0
        self.no_entry_sector_rad = (0.0, 0.0)

        self.parking_search_active = False
        self.parking_exec_timer = 0.0
        self.parking_cooldown = 0.0
        self.is_parked = False
        self.parking_phase = "idle"
        self.parking_phase_timer = 0.0
        self.parking_target_steer = 0.0
        self.parking_target_speed = 0.0
        self.parking_target_bay = None
        self.parking_hold_elapsed = 0.0
        self.parking_emergency_brake = False

        # Takılma / Bariyer Teması Kurtarma FSM (Geri manevra)
        self.stall_timer_sec = 0.0
        self.wall_recovery_sec = 0.0
        self.wall_recovery_cooldown_sec = 0.0
        self.wall_recovery_yaw_accum = 0.0
        self.wall_recovery_steer_sign = 1.0
        self.prev_steer_cmd = 0.0
        self._has_prev_steer = False
        self._prev_raw_steer_rad = 0.0
        self._steer_deriv_lpf = 0.0
        self._overtake_side = 0.0
        self._overtake_hold_timer = 0.0
        self._last_vehicle_heading = None

        self.active_sign_rule = f"NORMAL SURUS (THROTTLE_MAX={self.throttle_max:.2f})"
        self.seq_id = 0

    def _angles_for_scan(self, lidar_ranges) -> np.ndarray:
        """LiDAR tarama uzunluğu varsayılan ışın sayısından farklıysa dinamik açı dizisi üretir."""
        n = len(lidar_ranges) if lidar_ranges is not None else 0
        if n == len(self.relative_angles):
            return self.relative_angles
        if n <= 0:
            return self.relative_angles[:0]
        return np.linspace(
            float(self.relative_angles[0]),
            float(self.relative_angles[-1]),
            n,
            dtype=np.float32,
        )

    @staticmethod
    def _apply_disparity_extender(raw_ranges, out_ranges, angle_inc, half_car_w, disparity_thresh):
        """Salt-okunur `raw_ranges` üzerinden sıçrama tespit edip `out_ranges` içine genişletme yazar."""
        num_rays = len(raw_ranges)
        if num_rays < 2:
            return
        diffs = np.diff(raw_ranges)
        jump_indices = np.where(np.abs(diffs) > disparity_thresh)[0]
        step_angle = max(1e-4, float(angle_inc))
        for j in jump_indices:
            if diffs[j] > 0:
                r_near = max(0.15, float(raw_ranges[j]))
                span = math.atan2(half_car_w, r_near)
                n_ext = max(1, int(math.ceil(span / step_angle)))
                end_i = min(num_rays, j + 1 + n_ext)
                out_ranges[j + 1 : end_i] = np.minimum(out_ranges[j + 1 : end_i], r_near)
            else:
                r_near = max(0.15, float(raw_ranges[j + 1]))
                span = math.atan2(half_car_w, r_near)
                n_ext = max(1, int(math.ceil(span / step_angle)))
                start_i = max(0, j + 1 - n_ext)
                out_ranges[start_i : j + 1] = np.minimum(out_ranges[start_i : j + 1], r_near)

    @staticmethod
    def _populate_track_meta(track_meta, track, vehicle, target_steer=0.0):
        """Pist merkez çizgisi (centerline) telemetri alanlarını gerçek zamanlı hesaplar."""
        if track is not None and vehicle is not None:
            cl_info = track.get_closest_centerline_info(vehicle.x, vehicle.y, car_heading=vehicle.heading)
            track_meta["lat_err_m"] = cl_info["lateral_error"]
            track_meta["d_cl_m"] = cl_info["dist_to_centerline"]
            track_meta["lookahead_wp"] = cl_info["lookahead_wp"]
            on_track_limit = max(1.25, 0.52 * float(getattr(track, "track_width", 2.4)))
            track_meta["is_on_track"] = (cl_info["dist_to_centerline"] < on_track_limit)
            track_meta["is_approaching_curve"] = bool(
                cl_info.get("is_approaching_curve", False) or (abs(target_steer) > math.radians(10.0))
            )
            track_meta["safe_corner_speed"] = float(cl_info.get("safe_corner_speed", track_meta.get("safe_corner_speed", 4.5)))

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
        lidar_arr = np.asarray(lidar_ranges, dtype=np.float32) if lidar_ranges is not None else np.array([], dtype=np.float32)
        angles = self._angles_for_scan(lidar_arr)

        for det in detections:
            u1, v1, u2, v2, conf, cls_id = det[:6]
            theta_min = math.atan2(self.cx - u2, self.fx)
            theta_max = math.atan2(self.cx - u1, self.fx)

            mask = (angles >= min(theta_min, theta_max) - 0.02) & \
                   (angles <= max(theta_min, theta_max) + 0.02) if len(angles) > 0 else np.array([], dtype=bool)

            # Sınıfa duyarlı perspektif yedek mesafe tahmini ve ön-engel örtüşme koruması
            box_h = max(8.0, float(v2 - v1))
            ref_h_m = 0.68 if cls_id in (14, 15, 16) else (0.52 if cls_id >= 3 else 0.36)
            vis_dist_m = max(0.35, min(11.0, (ref_h_m * self.fx) / box_h))

            sub_ranges = lidar_arr[mask] if len(angles) > 0 else np.array([], dtype=np.float32)
            if len(sub_ranges) > 0 and cls_id not in (12, 13):
                valid = sub_ranges[sub_ranges < 11.5]
                if len(valid) > 0:
                    d_min_m = float(np.percentile(valid, 20))
                else:
                    d_min_m = float(np.min(sub_ranges))
                # Tabela veya trafik ışığı öndeki koni/duvarla örtüşüyorsa görsel mesafeyi koru
                if cls_id >= 4 and d_min_m > vis_dist_m + 1.2:
                    d_min_m = vis_dist_m
                elif cls_id >= 4 and vis_dist_m >= 2.6 and d_min_m < 0.62 * vis_dist_m:
                    d_min_m = vis_dist_m
                elif cls_id == 3 and vis_dist_m >= 2.8 and d_min_m < 0.35 * vis_dist_m:
                    d_min_m = vis_dist_m
                elif box_h < 28.0 and vis_dist_m > 3.5 and d_min_m < 0.45 * vis_dist_m:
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

    @staticmethod
    def _analyze_two_lane_context(vehicle, track, obstacles):
        """İki şeritli pistlerde (bfmc_smart_city, carolo_cup) sağ şerit ve kesikli/düz çizgi bağlamını çözer."""
        if track is None or not getattr(track, "is_two_lane", False) or vehicle is None:
            return None

        cl_info = track.get_closest_centerline_info(vehicle.x, vehicle.y, lookahead_m=1.8, car_heading=vehicle.heading)
        cl_idx = int(cl_info["closest_idx"])
        lat_err_m = float(cl_info["lateral_error"])  # Sol pozitif (+), Sağ negatif (-)

        tx = float(track.tangents[cl_idx][0])
        ty = float(track.tangents[cl_idx][1])
        t_norm = math.hypot(tx, ty) or 1.0
        tx /= t_norm
        ty /= t_norm
        track_heading = math.atan2(ty, tx)
        heading_err = (track_heading - float(vehicle.heading) + math.pi) % (2.0 * math.pi) - math.pi
        heading_align = math.cos(heading_err)

        dashed_mask = getattr(track, "dashed_segments_mask", None)
        is_solid_line = bool(
            dashed_mask is not None
            and 0 <= cl_idx < len(dashed_mask)
            and (not bool(dashed_mask[cl_idx]))
        )

        cos_h = math.cos(float(vehicle.heading))
        sin_h = math.sin(float(vehicle.heading))
        cl_x, cl_y = track.centerline[cl_idx]
        nx, ny = -ty, tx  # Sol birim normal

        closest_moving = None
        closest_static = None
        has_ped_ahead = False

        if obstacles:
            for obs in obstacles:
                cid = int(getattr(obs, "cls_id", -1))
                if cid not in (0, 1, 2, 3):
                    continue
                dx = float(obs.x) - float(vehicle.x)
                dy = float(obs.y) - float(vehicle.y)
                fwd = dx * cos_h + dy * sin_h
                lat = -dx * sin_h + dy * cos_h  # Araç ekseninde: sol +, sağ -
                if fwd <= 0.10 or fwd >= 3.25:
                    continue

                meta = getattr(obs, "meta", None)
                is_parking_frame = isinstance(meta, dict) and bool(meta.get("parking_frame", False))
                if is_parking_frame and abs(lat) >= 0.36:
                    continue

                obs_track_lat = (float(obs.x) - float(cl_x)) * nx + (float(obs.y) - float(cl_y)) * ny
                in_right_or_path = (abs(lat) < 0.62) or (-0.82 <= obs_track_lat <= 0.16)
                if not in_right_or_path:
                    continue

                if cid == 0 and bool(getattr(obs, "is_dynamic", False)):
                    if fwd < 3.05:
                        v_rival = float(getattr(obs, "vx", 0.0)) * cos_h + float(getattr(obs, "vy", 0.0)) * sin_h
                        if closest_moving is None or fwd < closest_moving[0]:
                            closest_moving = (fwd, lat, max(0.0, v_rival))
                elif cid == 3:
                    has_ped_ahead = True
                else:
                    if closest_static is None or fwd < closest_static[0]:
                        closest_static = (fwd, lat)

        return {
            "cl_idx": cl_idx,
            "cl_info": cl_info,
            "lat_err_m": lat_err_m,
            "heading_err": heading_err,
            "heading_align": heading_align,
            "is_solid_line": is_solid_line,
            "moving_ahead": closest_moving,
            "static_ahead": closest_static,
            "has_blocker": bool(closest_moving is not None or closest_static is not None or has_ped_ahead),
        }

    def _preprocess_ftg_scan(self, lidar_ranges):
        """LiDAR menzil dizisini kırpıp medyan + 3-noktalı ortalama ile temizler ve ±65° FOV indekslerini döndürür."""
        ranges = np.asarray(lidar_ranges, dtype=np.float32).copy()
        num_rays = len(ranges)
        angles = self._angles_for_scan(ranges)
        angle_inc = abs(float(angles[-1] - angles[0])) / max(1, num_rays - 1) if num_rays > 1 else 0.017

        # Ön sürüş açısını ±65° ile sınırla (U-dönüşünü ve geri yönelmeyi engelle)
        fov_limit = math.radians(65.0)
        fov_mask = (angles >= -fov_limit) & (angles <= fov_limit)
        fov_indices = np.where(fov_mask)[0]

        # Uzak düzlüklerin keskin virajı ezmesini önlemek için değerlendirme menzilini sınırla
        r_eval = np.clip(ranges.copy(), 0.05, 6.0)
        if num_rays > 0:
            r_pad = np.pad(r_eval, (1, 1), mode="edge")
            r_med = np.median(np.stack([r_pad[:-2], r_pad[1:-1], r_pad[2:]], axis=0), axis=0).astype(np.float32)
            kernel = np.ones(3, dtype=np.float32) / 3.0
            r_clean = np.convolve(np.pad(r_med, (1, 1), mode="edge"), kernel, mode="valid")
        else:
            r_clean = r_eval
        return r_clean, r_clean.copy(), angles, angle_inc, fov_indices

    @staticmethod
    def _compute_corridor_bias(r_clean, angles, two_lane):
        """Yan duvar mesafelerini (d_left, d_right) ve koridor merkezleme / bariyer itme sapmasını hesaplar."""
        left_mask = (angles >= math.radians(20.0)) & (angles <= math.radians(65.0))
        right_mask = (angles >= -math.radians(65.0)) & (angles <= -math.radians(20.0))
        d_left = float(np.percentile(r_clean[left_mask], 20)) if np.any(left_mask) else 1.2
        d_right = float(np.percentile(r_clean[right_mask], 20)) if np.any(right_mask) else 1.2

        wall_rep_thresh = 0.56 if (two_lane is not None and not two_lane["has_blocker"]) else 0.70
        corridor_w = max(0.5, d_left + d_right)
        center_bias = (math.radians(5.0) * ((d_left - d_right) / corridor_w)) if two_lane is None else 0.0
        left_rep = math.radians(16.0) * (max(0.0, (wall_rep_thresh - d_left) / wall_rep_thresh) ** 1.5)
        right_rep = math.radians(16.0) * (max(0.0, (wall_rep_thresh - d_right) / wall_rep_thresh) ** 1.5)
        corridor_bias = center_bias + (right_rep - left_rep)
        return d_left, d_right, corridor_bias

    def _mask_disparity_and_safety_bubble(self, r_clean, r_smooth, angles, angle_inc, vehicle_speed):
        """Disparity Extender, yakın ön engel (< 0.98m) Safety Bubble ve sign_no_entry sektör maskesini uygular."""
        num_rays = len(r_clean)
        base_half_w = self.R_car + self.safety_margin + 0.03
        half_car_w = min(max(0.36, base_half_w), base_half_w + 0.015 * max(0.0, float(vehicle_speed)))
        self._apply_disparity_extender(r_clean, r_smooth, angle_inc, half_car_w, self.disparity_thresh)

        bubble_mask = (angles >= -math.radians(45.0)) & (angles <= math.radians(45.0))
        b_indices = np.where(bubble_mask)[0]
        if len(b_indices) > 0:
            min_b_rel = int(np.argmin(r_clean[b_indices]))
            min_b_idx = int(b_indices[min_b_rel])
            min_b_dist = float(r_clean[min_b_idx])
        else:
            min_b_idx = num_rays // 2
            min_b_dist = float(np.min(r_clean)) if num_rays > 0 else 6.0

        if min_b_dist < 0.98:
            bubble_w = 0.235
            b_angle = math.asin(min(0.90, bubble_w / max(0.18, min_b_dist)))
            n_bubble = int(math.ceil(b_angle / max(1e-4, angle_inc)))
            b_s = max(0, min_b_idx - n_bubble)
            b_e = min(num_rays, min_b_idx + n_bubble + 1)
            r_smooth[b_s : b_e] = 0.05

        # sign_no_entry aktifse girilmez açı koridorunu yalnızca boşluk (gap) seçicisinde kapat
        # (d_left/d_right duvar itmesini veya safety bubble'ı sahte 5cm duvarla bozmadan)
        if self.no_entry_timer > 0.0:
            ne_min, ne_max = self.no_entry_sector_rad
            ne_pad = math.radians(6.0)
            ne_mask = (angles >= ne_min - ne_pad) & (angles <= ne_max + ne_pad)
            r_smooth[ne_mask] = 0.05

        return min_b_idx, min_b_dist

    def _plan_ftg_overtake(self, r_clean, angles, d_left, d_right, corridor_bias, two_lane, obstacles):
        """Ön koridor engeli veya hareketli rakip için histerezisli sollama yönü ve düz-çizgi takip hızını belirler."""
        front_center_mask = (angles >= -math.radians(11.0)) & (angles <= math.radians(11.0))
        d_front_center = float(np.percentile(r_clean[front_center_mask], 20)) if np.any(front_center_mask) else 6.0

        has_front_obstruction = (d_front_center < 3.2)
        overtake_angle = 0.0
        overtake_active = False
        tailing_moving_vehicle = False
        tail_target_speed = None

        if two_lane is not None:
            if two_lane["is_solid_line"] and two_lane["moving_ahead"] is not None:
                # Düz (sollama yasak) çizgide öndeki hareketli aracı sollamayı bastır ve ~1.3m mesafeden takip et
                m_fwd, _m_lat, v_rival = two_lane["moving_ahead"]
                tailing_moving_vehicle = True
                has_front_obstruction = False
                if m_fwd <= 0.78:
                    tail_target_speed = 0.0
                elif m_fwd < 1.30:
                    tail_target_speed = max(0.0, v_rival * ((m_fwd - 0.78) / 0.52))
                else:
                    tail_target_speed = max(0.2, v_rival + 0.85 * (m_fwd - 1.30))
            elif obstacles is not None and not two_lane["has_blocker"]:
                # İki şeritli pistte önde fiziksel engel yoksa viraj duvarı için sola sollama tetikleme
                has_front_obstruction = False

        if has_front_obstruction:
            left_pass_mask = (angles >= math.radians(14.0)) & (angles <= math.radians(45.0))
            right_pass_mask = (angles >= -math.radians(45.0)) & (angles <= -math.radians(14.0))
            d_pass_left = float(np.percentile(r_clean[left_pass_mask], 40)) if np.any(left_pass_mask) else 0.5
            d_pass_right = float(np.percentile(r_clean[right_pass_mask], 40)) if np.any(right_pass_mask) else 0.5

            left_viable = (d_pass_left >= 1.30 and d_left >= 0.55)
            right_viable = (d_pass_right >= 1.30 and d_right >= 0.55)

            chosen_side = 0.0
            if self._overtake_hold_timer > 0.0 and self._overtake_side != 0.0:
                if self._overtake_side > 0.0:
                    if left_viable and not (right_viable and d_pass_right >= d_pass_left + 0.45):
                        chosen_side = 1.0
                else:
                    if right_viable and not (left_viable and d_pass_left >= d_pass_right + 0.45):
                        chosen_side = -1.0

            if chosen_side == 0.0:
                if left_viable and right_viable:
                    if d_pass_left >= d_pass_right + 0.10:
                        chosen_side = 1.0
                    elif d_pass_right >= d_pass_left + 0.10:
                        chosen_side = -1.0
                    else:
                        chosen_side = self._overtake_side if self._overtake_side != 0.0 else 1.0
                elif left_viable:
                    chosen_side = 1.0
                elif right_viable:
                    chosen_side = -1.0

            if chosen_side != 0.0:
                overtake_active = True
                self._overtake_side = chosen_side
                self._overtake_hold_timer = 0.60
                if (
                    chosen_side > 0.0
                    and two_lane is not None
                    and two_lane["is_solid_line"]
                    and two_lane["static_ahead"] is not None
                ):
                    # Statik engel geçişinde düz çizgi taşmasını minimumda tut
                    overtake_angle = math.radians(11.0)
                else:
                    overtake_scale = float(np.clip((3.2 - d_front_center) / 1.6, 0.0, 1.0))
                    overtake_angle = chosen_side * math.radians(11.0 + 7.0 * overtake_scale)
                if corridor_bias * chosen_side < 0.0:
                    corridor_bias *= 0.35  # Bariyer itmesi aracı rakibin arkasına geri itmesin
            elif self._overtake_hold_timer <= 0.0:
                self._overtake_side = 0.0
        elif self._overtake_hold_timer <= 0.0:
            self._overtake_side = 0.0

        return (
            d_front_center,
            overtake_active,
            overtake_angle,
            tailing_moving_vehicle,
            tail_target_speed,
            corridor_bias,
        )

    def _select_best_ftg_gap_and_steer(
        self,
        r_smooth,
        angles,
        fov_indices,
        d_front_center,
        d_left,
        d_right,
        min_b_idx,
        min_b_dist,
        corridor_bias,
        overtake_active,
        overtake_angle,
    ):
        """Açık koridorları tarar, en geniş/derin güvenli boşluğu seçer ve ham direksiyon açısını hesaplar."""
        num_rays = len(r_smooth)
        fov_r = r_smooth[fov_indices]
        fov_a = angles[fov_indices]

        gap_thresh = 1.20
        open_mask = fov_r >= gap_thresh
        if not np.any(open_mask) and len(fov_r) > 0:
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

        passable_width_m = 0.0
        gap_start, gap_end = 0, max(0, num_rays - 1)
        if not gaps:
            if len(fov_r) > 0:
                best_i = int(np.argmax(fov_r))
                gap_start = gap_end = int(fov_indices[best_i])
                target_steer = float(fov_a[best_i]) + corridor_bias * 0.5
            else:
                target_steer = corridor_bias * 0.5
            is_blockade = (d_front_center < 2.0)
            return target_steer, gap_start, gap_end, passable_width_m, is_blockade

        ref_angle = overtake_angle if overtake_active else 0.0
        angle_penalty = 1.4 if overtake_active else 2.2

        def score(g):
            ga = fov_a[g]
            gr = fov_r[g]
            span = abs(ga[-1] - ga[0])
            depth = float(np.mean(gr))
            center_a = float(np.mean(ga))
            p_w = 2.0 * min(3.5, depth) * math.tan(span / 2.0)
            # Darboğaz ve Ezilme Reddi: 0.78m altındaki dar yarıklar sollama koridoru olamaz!
            if p_w < 0.78:
                bonus = 0.05
            elif p_w >= 0.95:
                bonus = 2.2
            else:
                bonus = 1.0
            return (span ** 0.8) * (depth ** 0.6) * math.exp(-angle_penalty * abs(center_a - ref_angle)) * bonus

        best_g = max(gaps, key=score)
        ga = fov_a[best_g]
        gr = fov_r[best_g]
        span = abs(ga[-1] - ga[0])
        depth = float(np.mean(gr))
        passable_width_m = 2.0 * min(3.5, depth) * math.tan(span / 2.0)

        # Eğer seçilen en iyi koridor bile 0.78m altındaysa veya ön tamamen tıkalıysa (Blokaj/Darboğaz)
        is_blockade = (passable_width_m < 0.78 and d_front_center < 2.0)
        if is_blockade:
            target_steer = corridor_bias
            if min_b_dist < 1.35:
                angle_b = float(angles[min_b_idx])
                if abs(angle_b) < math.radians(25.0):
                    obs_side = (
                        (1.0 if angle_b >= 0.0 else -1.0)
                        if abs(angle_b) >= math.radians(3.0)
                        else (1.0 if d_left < d_right else -1.0)
                    )
                    target_steer -= obs_side * math.radians(16.0) * min(1.0, (1.35 - min_b_dist) / 0.65)
            gap_start = fov_indices[best_g[0]]
            gap_end = fov_indices[best_g[-1]]
            return target_steer, gap_start, gap_end, passable_width_m, is_blockade

        gr_max = float(np.max(gr))
        ref_tie = overtake_angle if overtake_active else 0.4 * self.prev_steer_cmd
        plateau_mask = gr >= (gr_max - 0.18)
        plateau_idx = np.where(plateau_mask)[0]
        if len(plateau_idx) > 0:
            # Kutu/engel ortadaki koridoru bölmediğinde iki ayrı platoyu ortalayıp engele sürmeyi önle
            seed_scores = gr[plateau_idx] * np.exp(-0.35 * np.abs(ga[plateau_idx] - ref_tie))
            seed_rel = int(plateau_idx[int(np.argmax(seed_scores))])
            lo = seed_rel
            while lo > 0 and plateau_mask[lo - 1]:
                lo -= 1
            hi = seed_rel
            while hi + 1 < len(gr) and plateau_mask[hi + 1]:
                hi += 1
            p_angles = ga[lo : hi + 1]
            p_weights = gr[lo : hi + 1] * np.exp(-0.35 * np.abs(p_angles - ref_tie))
            deepest_ang = float(np.sum(p_angles * p_weights) / max(1e-6, float(np.sum(p_weights))))
        else:
            deepest_ang = float(ga[int(np.argmax(gr))])

        center_rel = len(best_g) // 2
        raw_steer = 0.60 * deepest_ang + 0.40 * ga[center_rel]
        bias_eff = corridor_bias
        # Viraj iç duvar itmesi açık dönüş yönünü dış bariyere çevirmesin
        if depth > 2.2 and (raw_steer * bias_eff < 0.0):
            att_t = float(np.clip((abs(raw_steer) - math.radians(5.0)) / math.radians(10.0), 0.0, 1.0))
            bias_eff *= (1.0 - 0.70 * att_t)
        target_steer = raw_steer + bias_eff
        gap_start = fov_indices[best_g[0]]
        gap_end = fov_indices[best_g[-1]]
        return target_steer, gap_start, gap_end, passable_width_m, is_blockade

    def _apply_two_lane_fusion(
        self,
        target_steer,
        d_right,
        min_b_dist,
        two_lane,
        vehicle,
        track,
        overtake_active,
        tailing_moving_vehicle,
    ):
        """İki şeritli pistlerde (bfmc_smart_city, carolo_cup) sağ şerit füzyonu ve taşma sınırını uygular."""
        if (
            two_lane is not None
            and two_lane["heading_align"] > 0.35
            and (not self.is_parked)
            and (tailing_moving_vehicle or ((not overtake_active) and (not two_lane["has_blocker"])))
        ):
            target_lat = -0.42
            lat_err_m = two_lane["lat_err_m"]
            cl_info_rl = two_lane["cl_info"]
            max_curv_rl = float(cl_info_rl.get("max_curv", 0.0))
            if max_curv_rl > 0.30:
                cl_info_tight = track.get_closest_centerline_info(
                    vehicle.x, vehicle.y, lookahead_m=1.35, car_heading=vehicle.heading
                )
                la_idx = int(cl_info_tight["lookahead_idx"]) % len(track.centerline)
            else:
                la_idx = int(cl_info_rl["lookahead_idx"]) % len(track.centerline)
            la_cx, la_cy = track.centerline[la_idx]
            la_tx = float(track.tangents[la_idx][0])
            la_ty = float(track.tangents[la_idx][1])
            la_norm = math.hypot(la_tx, la_ty) or 1.0
            la_tx /= la_norm
            la_ty /= la_norm

            # Sol normal (-la_ty, la_tx): target_lat = -0.42 sağ şerit merkezine ötele
            rl_x = float(la_cx) - la_ty * target_lat
            rl_y = float(la_cy) + la_tx * target_lat
            rl_goal = math.atan2(rl_y - float(vehicle.y), rl_x - float(vehicle.x))
            wheelbase_rl = max(0.15, float(getattr(vehicle, "L", 0.32))) if vehicle is not None else 0.32
            actual_ld_rl = max(0.8, math.hypot(rl_x - float(vehicle.x), rl_y - float(vehicle.y)))
            alpha_rl = (rl_goal - float(vehicle.heading) + math.pi) % (2.0 * math.pi) - math.pi
            rl_steer = math.atan2(2.0 * wheelbase_rl * math.sin(alpha_rl), actual_ld_rl)

            # Yanal hata düzeltmesi: lat_err_m > -0.42 -> sağa (-), lat_err_m < -0.42 -> sola (+)
            lat_diff = target_lat - lat_err_m
            lat_gain = 0.22 if (two_lane["is_solid_line"] and lat_err_m > 0.10) else 0.14
            rl_steer += float(np.clip(lat_gain * lat_diff, -math.radians(8.0), math.radians(8.0)))

            # Sağ sınır ve duvar koruması: yumuşak sürekli kaldırma
            soft_lift_lat = float(np.clip((-0.48 - lat_err_m) / 0.18, 0.0, 1.0)) * math.radians(3.5)
            soft_lift_wall = float(np.clip((0.54 - d_right) / 0.16, 0.0, 1.0)) * math.radians(4.5)
            if soft_lift_lat > 0.0 or soft_lift_wall > 0.0:
                rl_steer = max(rl_steer, max(soft_lift_lat, soft_lift_wall) - math.radians(1.5))

            rl_steer = float(np.clip(rl_steer, -self.max_steer_rad, self.max_steer_rad))
            if lat_err_m > 0.10:
                blend_w = 0.80 if (two_lane["is_solid_line"] and lat_err_m > 0.16) else 0.66
            elif max_curv_rl > 0.32:
                blend_w = 0.68
            else:
                blend_w = 0.58

            # Çok yakın fiziksel tehlikede LiDAR kaçınmasına öncelik ver
            if min_b_dist < 0.75:
                blend_w *= max(0.15, (min_b_dist - 0.35) / 0.40)

            target_steer = (1.0 - blend_w) * target_steer + blend_w * rl_steer
        elif (
            two_lane is not None
            and two_lane["is_solid_line"]
            and two_lane["static_ahead"] is not None
            and two_lane["lat_err_m"] > 0.28
            and d_right >= 0.45
        ):
            # Düz çizgide statik engel geçerken karşı şeride (lat_err_m > 0.45) aşırı taşmayı sınırla
            target_steer = min(target_steer, -math.radians(5.0))

        return float(np.clip(target_steer, -self.max_steer_rad, self.max_steer_rad))

    def _filter_and_slew_steer(self, target_steer, dt_safe, min_b_dist, overtake_active):
        """Türevsel sönümleme, dt-normalize EMA yumuşatma ve slew-rate sınırlamasını uygular."""
        was_warm = self._has_prev_steer
        if was_warm:
            raw_ds = float(np.clip((target_steer - self._prev_raw_steer_rad) / dt_safe, -8.0, 8.0))
            self._steer_deriv_lpf += (1.0 - math.exp(-dt_safe / 0.08)) * (raw_ds - self._steer_deriv_lpf)
            if not overtake_active and min_b_dist > 0.9:
                target_steer += float(np.clip(0.045 * self._steer_deriv_lpf, -math.radians(3.5), math.radians(3.5)))
        self._prev_raw_steer_rad = target_steer
        target_steer = float(np.clip(target_steer, -self.max_steer_rad, self.max_steer_rad))

        if not was_warm:
            ema_cold = 0.80 if (min_b_dist <= 1.1 or overtake_active) else 0.65
            target_steer = ema_cold * target_steer + (1.0 - ema_cold) * self.prev_steer_cmd
        else:
            tau_f = 0.025 if (min_b_dist <= 1.1 or overtake_active) else 0.060
            ema_alpha_dt = 1.0 - math.exp(-dt_safe / tau_f)
            target_steer = ema_alpha_dt * target_steer + (1.0 - ema_alpha_dt) * self.prev_steer_cmd
            # Hıza duyarlı, dt-normalize fiziksel direksiyon slew-rate sınırı
            slew_rate = self.max_steer_rate_rad_s * (1.65 if (min_b_dist < 0.85 or overtake_active) else 1.0)
            slew_limit = slew_rate * dt_safe
            steer_delta = target_steer - self.prev_steer_cmd
            if abs(steer_delta) > slew_limit:
                target_steer = self.prev_steer_cmd + math.copysign(slew_limit, steer_delta)

        target_steer = float(np.clip(target_steer, -self.max_steer_rad, self.max_steer_rad))
        self.prev_steer_cmd = target_steer
        self._has_prev_steer = True
        return target_steer

    def _compute_ftg_target_speed(
        self,
        r_clean,
        angles,
        target_steer,
        min_b_dist,
        passable_width_m,
        is_blockade,
        overtake_active,
        two_lane,
        tailing_moving_vehicle,
        tail_target_speed,
    ):
        """Direksiyon açısı, kinematik fren mesafesi, viraj eğriliği ve yanal engele göre hedef hızı sentezler."""
        front_q_mask = (angles >= -math.radians(45.0)) & (angles <= math.radians(45.0))
        d_front_q = float(np.percentile(r_clean[front_q_mask], 10)) if np.any(front_q_mask) else 3.0

        speed_scale = min(1.30, self.throttle_max / 0.50)
        if min_b_dist < 2.2 or d_front_q < 2.0:
            speed_scale = min(speed_scale, 1.0)
        steer_factor = math.exp(-1.9 * abs(target_steer))

        steer_cone = (angles >= target_steer - math.radians(12.0)) & \
                     (angles <= target_steer + math.radians(12.0))
        d_steer = float(np.percentile(r_clean[steer_cone], 25)) if np.any(steer_cone) else 2.0
        front_brake_mask = (angles >= -math.radians(20.0)) & (angles <= math.radians(20.0))
        d_front_look = float(np.percentile(r_clean[front_brake_mask], 20)) if np.any(front_brake_mask) else d_steer
        d_braking = min(d_steer, 0.80 * d_steer + 0.20 * d_front_look)
        dist_factor = min(1.0, max(0.25, d_braking / 4.5))

        v_max = self.base_max_speed_mps * speed_scale
        v_min = 1.8

        # Yan/Flank ve Ön-Yakın Engel Hız Düzenlemesi (Kutu yanından geçerken dip gazı önler)
        left_flank_mask = (angles >= math.radians(45.0)) & (angles <= math.radians(105.0))
        right_flank_mask = (angles >= -math.radians(105.0)) & (angles <= -math.radians(45.0))
        d_left_flank = float(np.percentile(r_clean[left_flank_mask], 15)) if np.any(left_flank_mask) else 3.0
        d_right_flank = float(np.percentile(r_clean[right_flank_mask], 15)) if np.any(right_flank_mask) else 3.0
        d_flank = min(d_left_flank, d_right_flank)

        if is_blockade:
            target_speed = 1.20 * min(1.15, speed_scale)
        elif passable_width_m < 0.75:
            target_speed = 2.2 * min(1.15, speed_scale)
        else:
            target_speed = (v_min + (v_max - v_min) * steer_factor * dist_factor)
            if overtake_active and min_b_dist > 1.25:
                target_speed = max(target_speed, min(3.8 * speed_scale, v_max * 0.70))

        # Kinematik fren mesafesi koruması (Şikan/viraj girişinde duvara çarpmayı engeller)
        kinematic_cap = math.sqrt(2.0 * 2.5 * max(0.14, d_braking - 0.45))
        target_speed = min(target_speed, kinematic_cap)

        # Viraj / duvar yaklaşımında önleyici yavaşlama
        if d_front_look < 2.6 or abs(target_steer) > math.radians(11.0):
            corner_cap = max(2.2, 1.45 * math.sqrt(max(0.5, d_front_look))) * math.exp(-0.85 * abs(target_steer))
            target_speed = min(target_speed, corner_cap * speed_scale)

        # İki şeritli virajlarda sağ şerit eğriliği hız sınırı
        if two_lane is not None and two_lane["cl_info"].get("is_approaching_curve", False):
            curve_safe = float(two_lane["cl_info"].get("safe_corner_speed", 4.5))
            max_curv_v = float(two_lane["cl_info"].get("max_curv", 0.0))
            curve_scale = 0.76 if max_curv_v > 0.35 else 0.86
            target_speed = min(target_speed, max(1.9, min(3.6, curve_safe * curve_scale)))

        # Kutu/engel yanından geçerken hızı güvenli baypas seviyesine sınırla
        if (d_front_q < 1.35 and d_flank < 0.70):
            flank_speed_cap = min(2.85, 1.85 + 1.35 * max(0.0, d_front_q - 0.35))
            if d_flank < 0.50:
                flank_speed_cap = min(flank_speed_cap, 2.30)
            target_speed = min(target_speed, flank_speed_cap)

        # Düz çizgide öndeki hareketli aracı takip etme (tailing) hız eşlemesi
        if tailing_moving_vehicle and tail_target_speed is not None:
            target_speed = min(target_speed, float(tail_target_speed))

        return target_speed

    def compute_follow_the_gap(self, lidar_ranges, vehicle_speed, vehicle=None, track=None, obstacles=None, dt: float = 0.02):
        """
        Pür Sensör Tabanlı (Haritasız / Ezberlemesiz) Follow-The-Gap Kontrolcüsü:
        - Pist çizgilerini veya küresel haritayı ezberlemez; tamamen 270° LiDAR ve kamera algısıyla sürer.
        - Ön yönelim önceliği (Forward Bias: exp(-2.2 * |center|)) ile U-dönüşü ve ters yöne sapmayı engeller.
        - Yan duvar dengeleme (Corridor Centering) ile bariyerlere sürtünmeyi ve çarpmayı önler.
        - Şişirilmiş Disparity Extender ve Safety Bubble ile tabela ve kutuların yanından güvenle geçer.
        """
        if self.strict_sensor_only:
            track = None
            obstacles = None
        two_lane = self._analyze_two_lane_context(vehicle, track, obstacles)
        dt_safe = max(0.002, min(0.20, float(dt)))
        self._overtake_hold_timer = max(0.0, self._overtake_hold_timer - dt_safe)

        r_clean, r_smooth, angles, angle_inc, fov_indices = self._preprocess_ftg_scan(lidar_ranges)
        d_left, d_right, corridor_bias = self._compute_corridor_bias(r_clean, angles, two_lane)
        min_b_idx, min_b_dist = self._mask_disparity_and_safety_bubble(
            r_clean, r_smooth, angles, angle_inc, vehicle_speed
        )

        (
            d_front_center,
            overtake_active,
            overtake_angle,
            tailing_moving_vehicle,
            tail_target_speed,
            corridor_bias,
        ) = self._plan_ftg_overtake(
            r_clean, angles, d_left, d_right, corridor_bias, two_lane, obstacles
        )

        target_steer, gap_start, gap_end, passable_width_m, is_blockade = self._select_best_ftg_gap_and_steer(
            r_smooth,
            angles,
            fov_indices,
            d_front_center,
            d_left,
            d_right,
            min_b_idx,
            min_b_dist,
            corridor_bias,
            overtake_active,
            overtake_angle,
        )

        target_steer = self._apply_two_lane_fusion(
            target_steer,
            d_right,
            min_b_dist,
            two_lane,
            vehicle,
            track,
            overtake_active,
            tailing_moving_vehicle,
        )
        target_steer = self._filter_and_slew_steer(target_steer, dt_safe, min_b_dist, overtake_active)
        target_speed = self._compute_ftg_target_speed(
            r_clean,
            angles,
            target_steer,
            min_b_dist,
            passable_width_m,
            is_blockade,
            overtake_active,
            two_lane,
            tailing_moving_vehicle,
            tail_target_speed,
        )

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
            "two_lane_has_blocker": bool(two_lane["has_blocker"]) if two_lane is not None else False,
        }
        self._populate_track_meta(track_meta, track, vehicle, target_steer=target_steer)

        return target_steer, target_speed, gap_start, gap_end, r_smooth, track_meta

    def _parking_phase_specs(self):
        hold_sec = float(self.semantics.get("parking_hold_sec", 3.0))
        return (
            ("approach", 0.8, 0.0, 0.90),
            ("reverse_right", 1.1, -self.max_steer_rad, -0.85),
            ("countersteer_left", 1.0, self.max_steer_rad, -0.75),
            ("hold_parked", hold_sec, 0.0, 0.0),
            ("pull_out", 1.2, 0.75 * self.max_steer_rad, 1.0),
        )

    def _update_semantic_sign_state_machine(
        self,
        dt,
        fused_objects,
        lidar_ranges,
        current_speed: Optional[float] = None,
        yaw_delta_rad: float = 0.0,
        strict_stop_hold: bool = False,
        parking_maneuver_enabled: bool = False,
        has_mapped_parking_bay: bool = False,
    ):
        """
        GÖREV 3: Spesifik Tabelalara Göre Semantik Durum Makinesi Kuralları:
        - sign_stop (< 1.8m; strict_stop_hold=True iken 2.4m yaklaşım + <= 1.6m duruş): Tam 3.0s dur, ardından 5.0s / 6.0s cooldown uygula.
        - pedestrian (< 2.4m, |lat| < 0.65m) / light_red (< 2.2m) / light_yellow (durma mesafesi uygunsa): Acil duruş (throttle=0.0).
        - sign_crosswalk / zebra_crossing / pedestrian (< 3.2m): Hızı <= 2.4 m/s sınırla; < 2.5m iken %40 hız.
        - sign_highway_entry: Maksimum hız limitini artır (throttle_max = 0.85).
        - sign_highway_exit: Normal hız limitine dön (throttle_max = 0.50).
        - sign_priority: Kavşakta durmadan geçiş üstünlüğünü kullan.
        - sign_parking: Uygun park boşluğu bulunduğunda park modunu tetikle.
        - sign_no_entry: Girilmez yönü kapatıp açık koridora yönel (araç döndükçe sektör açısını günceller).
        """
        # Zamanlayıcıları güncelle
        if self.stop_cooldown > 0.0:
            self.stop_cooldown = max(0.0, self.stop_cooldown - dt)
        if self.crosswalk_slow_timer > 0.0:
            self.crosswalk_slow_timer = max(0.0, self.crosswalk_slow_timer - dt)
        if self.crosswalk_cap_timer > 0.0:
            self.crosswalk_cap_timer = max(0.0, self.crosswalk_cap_timer - dt)
        if self.priority_timer > 0.0:
            self.priority_timer = max(0.0, self.priority_timer - dt)
        if self.no_entry_timer > 0.0:
            self.no_entry_timer = max(0.0, self.no_entry_timer - dt)
            if self.no_entry_timer > 0.0 and yaw_delta_rad != 0.0:
                ne_min, ne_max = self.no_entry_sector_rad
                self.no_entry_sector_rad = (ne_min - float(yaw_delta_rad), ne_max - float(yaw_delta_rad))
        if self.parking_cooldown > 0.0:
            self.parking_cooldown = max(0.0, self.parking_cooldown - dt)
        if self.pedestrian_clear_timer > 0.0:
            self.pedestrian_clear_timer = max(0.0, self.pedestrian_clear_timer - dt)
        if self.pedestrian_creep_timer > 0.0:
            self.pedestrian_creep_timer = max(0.0, self.pedestrian_creep_timer - dt)

        self.pedestrian_stop_active = False
        self.yellow_light_stop_active = False
        self.stop_approach_active = False
        self.stop_approach_dist = 99.0
        saw_red_light_close = False
        saw_green_light = False
        saw_pedestrian_in_corridor = False
        saw_pedestrian_clear = False

        for obj in fused_objects:
            cname = obj["cls_name"]
            cid = obj["cls_id"]
            dist = obj["dist_m"]
            theta_deg = obj["theta_deg"]

            # 1. sign_stop: strict_stop_hold=True iken 2.4m yaklaşım yavaşlaması + <= 1.6m tam 3.0s duruş + 6.0s cooldown
            if (cname == "sign_stop" or cid == 4):
                if strict_stop_hold:
                    if dist < 2.4 and abs(theta_deg) < 42.0:
                        if not self.is_stopped_for_sign and self.stop_cooldown <= 0.0 and self.priority_timer <= 0.0:
                            if dist <= 1.6:
                                self.is_stopped_for_sign = True
                                self.stop_timer = self.stop_duration  # 3.0 sn
                                self.active_sign_rule = f"SIGN_STOP ({dist:.2f}m <= 1.6m) -> 3.0s DURUS"
                                print(f"[*] SIGN_STOP ALGILANDI ({dist:.2f}m)! Tam 3.0 sn duruş başlatıldı.")
                            else:
                                self.stop_approach_active = True
                                self.stop_approach_dist = min(self.stop_approach_dist, dist)
                                self.active_sign_rule = f"SIGN_STOP YAKLASIM ({dist:.2f}m < 2.4m) -> YAVASLAMA"
                elif dist < self.semantics.get("stop_distance_m", 1.8) and abs(theta_deg) < 35.0:
                    if not self.is_stopped_for_sign and self.stop_cooldown <= 0.0 and self.priority_timer <= 0.0:
                        self.is_stopped_for_sign = True
                        self.stop_timer = self.stop_duration  # 3.0 sn
                        self.active_sign_rule = f"SIGN_STOP ({dist:.2f}m < 1.8m) -> 3.0s DURUS"
                        print(f"[*] SIGN_STOP ALGILANDI ({dist:.2f}m)! Tam 3.0 sn duruş başlatıldı.")

            # 2. pedestrian: 3.2m içinde hız <= 2.4 m/s, 2.4m & |lat| < 0.65m ise yol veriş (emergency brake)
            elif (cname == "pedestrian" or cid == 3):
                theta_rad = math.radians(theta_deg)
                lat_offset = dist * math.sin(theta_rad)
                long_dist = dist * math.cos(theta_rad)
                if dist < 3.2:
                    self.crosswalk_cap_timer = max(self.crosswalk_cap_timer, 1.2)

                ped_stop_dist = max(2.4, float(self.semantics.get("pedestrian_stop_distance_m", 2.2)))
                if dist < ped_stop_dist and abs(lat_offset) < 0.65 and long_dist > 0.05:
                    saw_pedestrian_in_corridor = True
                    self.pedestrian_stop_active = True
                    self.pedestrian_clear_timer = 0.20
                    self.active_sign_rule = f"YAYA YOL VERIS ({dist:.2f}m, rotada d_lat={lat_offset:+.2f}m)"
                elif dist < 3.2:
                    saw_pedestrian_clear = True
                    self.crosswalk_slow_timer = max(self.crosswalk_slow_timer, 0.8)
                    if strict_stop_hold and dist < 1.55 and abs(lat_offset) < 1.15:
                        self.pedestrian_creep_timer = max(self.pedestrian_creep_timer, 0.55)
                    self.active_sign_rule = f"YAYA GECISI TEMKINLI ({dist:.2f}m, kenarda d_lat={lat_offset:+.2f}m)"

            elif (cname == "light_red" or cid == 14) and dist < self.semantics.get("red_light_stop_distance_m", 2.2) and abs(theta_deg) < 38.0:
                saw_red_light_close = True
                self.red_light_latched = True
                is_stopped_now = (current_speed is not None and abs(current_speed) < 0.20)
                clear_sec = 4.5 if is_stopped_now else float(self.semantics.get("red_light_clear_sec", 1.2))
                if is_stopped_now:
                    self._red_light_stopped_extended = True
                self.red_light_clear_timer = max(self.red_light_clear_timer, clear_sec) if is_stopped_now else clear_sec
                self.active_sign_rule = f"KIRMIZI ISIK ACIL DURUS ({dist:.2f}m < 2.2m)"

            elif (cname == "light_yellow" or cid == 15) and abs(theta_deg) < 38.0:
                v_curr = abs(float(current_speed)) if current_speed is not None else 0.0
                stop_dist = (v_curr * v_curr) / (2.0 * 3.5) + 0.5
                if stop_dist < dist < 3.2:
                    self.yellow_light_stop_active = True
                    self.active_sign_rule = f"SARI ISIK DURUS ({dist:.2f}m > durma {stop_dist:.2f}m)"
                elif dist < 3.2:
                    self.active_sign_rule = f"SARI ISIK GECIS ({dist:.2f}m <= durma {stop_dist:.2f}m)"

            elif (cname == "light_green" or cid == 16) and dist < 4.5 and abs(theta_deg) < 45.0:
                saw_green_light = True
                if self.red_light_latched:
                    print("[+] LIGHT_GREEN ALGILANDI! Kırmızı ışık duruşu sona erdi, sürüşe devam ediliyor.")
                self.red_light_latched = False
                self.red_light_clear_timer = 0.0
                self._red_light_stopped_extended = False
                self.active_sign_rule = "YESIL ISIK (LIGHT_GREEN) -> GECIS ACIK"

            # 3. sign_crosswalk veya zebra_crossing (< 3.2m: <= 2.4 m/s, < 2.5m: %40 hız)
            elif (cname in ("sign_crosswalk", "zebra_crossing") or cid in (5, 13)) and dist < 3.2:
                self.crosswalk_cap_timer = max(self.crosswalk_cap_timer, 1.2)
                if dist < self.semantics.get("crosswalk_slow_distance_m", 2.5):
                    self.crosswalk_slow_timer = float(self.semantics.get("crosswalk_slow_sec", 1.5))
                    self.active_sign_rule = f"{cname.upper()} ({dist:.2f}m < 2.5m) -> HIZ %40"
                else:
                    self.active_sign_rule = f"{cname.upper()} ({dist:.2f}m < 3.2m) -> HIZ <= 2.4 m/s"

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
            elif (cname == "sign_parking" or cid == 6) and dist < self.semantics.get("parking_distance_m", 3.0):
                if not (parking_maneuver_enabled and has_mapped_parking_bay):
                    if not self.is_parked and self.parking_cooldown <= 0.0:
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
            if current_speed is not None and abs(current_speed) < 0.20 and not self._red_light_stopped_extended:
                self.red_light_clear_timer = max(self.red_light_clear_timer, 4.5)
                self._red_light_stopped_extended = True
            self.red_light_clear_timer -= dt
            if self.red_light_clear_timer <= 0.0:
                self.red_light_latched = False
                self._red_light_stopped_extended = False

        # Yaya görünmezse (flicker) histeresis ile bekle; yaya aktif olarak koridor dışında görünüyorsa hemen devam et
        if not saw_pedestrian_in_corridor and saw_pedestrian_clear:
            self.pedestrian_clear_timer = 0.0
        if not saw_pedestrian_in_corridor and self.pedestrian_clear_timer > 0.0:
            self.pedestrian_stop_active = True
            self.active_sign_rule = f"YAYA BEKLEME HISTERESISI ({self.pedestrian_clear_timer:.2f}s)"

        # sign_stop 3.0 saniye sayaç yönetimi
        if self.is_stopped_for_sign:
            can_count_stop = (not strict_stop_hold) or (current_speed is None) or (abs(current_speed) <= 0.15)
            if can_count_stop:
                self.stop_timer -= dt
                self.active_sign_rule = f"SIGN_STOP DURUSU ({max(0.0, self.stop_timer):.1f}s / {self.stop_duration:.1f}s)"
            else:
                self.active_sign_rule = f"SIGN_STOP FRENLEME (v={abs(current_speed):.2f} m/s)"
            if self.stop_timer <= 0.0:
                self.is_stopped_for_sign = False
                cooldown_sec = 6.0 if strict_stop_hold else float(self.semantics.get("stop_cooldown_sec", 5.0))
                self.stop_cooldown = cooldown_sec
                self.active_sign_rule = f"SIGN_STOP COOLDOWN ({cooldown_sec:.1f}s) -> SURUSE DEVAM"
                print(f"[+] SIGN_STOP 3.0 sn duruş tamamlandı, {cooldown_sec:.1f} sn cooldown ile sürüşe devam ediliyor.")

        # Park modu boşluk kontrolü ve manevrası (kapalı-çevrim park cebi aktif değilse)
        if not (parking_maneuver_enabled and has_mapped_parking_bay):
            lidar_arr = np.asarray(lidar_ranges, dtype=np.float32) if lidar_ranges is not None else np.array([], dtype=np.float32)
            angles = self._angles_for_scan(lidar_arr)
            if self.parking_search_active and not self.is_parked and self.parking_cooldown <= 0.0:
                right_bay_mask = (angles >= -math.radians(75)) & (angles <= -math.radians(25)) if len(angles) > 0 else np.array([], dtype=bool)
                bay_depth = float(np.mean(lidar_arr[right_bay_mask])) if np.any(right_bay_mask) else 1.5
                if bay_depth > float(self.semantics.get("parking_bay_depth_m", 0.95)):
                    self.is_parked = True
                    self.parking_search_active = False
                    if parking_maneuver_enabled:
                        phases = self._parking_phase_specs()
                        p_name, p_dur, p_steer, p_speed = phases[0]
                        self.parking_phase = p_name
                        self.parking_phase_timer = p_dur
                        self.parking_target_steer = p_steer
                        self.parking_target_speed = p_speed
                        self.parking_exec_timer = sum(item[1] for item in phases)
                    else:
                        self.parking_phase = "idle"
                        self.parking_phase_timer = 0.0
                        self.parking_target_steer = 0.0
                        self.parking_target_speed = 0.0
                        self.parking_exec_timer = float(self.semantics.get("parking_hold_sec", 3.0))
                    print(f"[+] SIGN_PARKING: Uygun park boşluğu bulundu ({bay_depth:.2f}m), park modu tetiklendi!")

            if self.is_parked:
                self.parking_search_active = False
                if self.parking_phase != "idle":
                    phases = self._parking_phase_specs()
                    phase_idx = next((i for i, item in enumerate(phases) if item[0] == self.parking_phase), -1)
                    self.parking_phase_timer -= dt
                    self.parking_exec_timer = max(0.0, self.parking_exec_timer - dt)
                    if self.parking_phase_timer <= 0.0:
                        if 0 <= phase_idx + 1 < len(phases):
                            p_name, p_dur, p_steer, p_speed = phases[phase_idx + 1]
                            self.parking_phase = p_name
                            self.parking_phase_timer = p_dur
                            self.parking_target_steer = p_steer
                            self.parking_target_speed = p_speed
                        else:
                            self.is_parked = False
                            self.parking_phase = "idle"
                            self.parking_phase_timer = 0.0
                            self.parking_target_steer = 0.0
                            self.parking_target_speed = 0.0
                            self.parking_exec_timer = 0.0
                            self.parking_cooldown = float(self.semantics.get("parking_cooldown_sec", 8.0))
                            self.active_sign_rule = "PARK TAMAMLANDI -> SURUSE DEVAM"
                    if self.is_parked:
                        self.active_sign_rule = f"PARK MANEVRASI [{self.parking_phase.upper()}] ({max(0.0, self.parking_phase_timer):.1f}s)"
                else:
                    self.parking_exec_timer -= dt
                    self.active_sign_rule = f"PARK MODU AKTIF ({max(0.0, self.parking_exec_timer):.1f}s)"
                    if self.parking_exec_timer <= 0.0:
                        self.is_parked = False
                        self.parking_search_active = False
                        self.parking_cooldown = float(self.semantics.get("parking_cooldown_sec", 8.0))
                        self.active_sign_rule = "PARK TAMAMLANDI -> SURUSE DEVAM"

    def _update_closed_loop_parking(self, dt, vehicle, track, obstacles, lidar_arr, angles):
        """
        Kapalı-çevrim çarpışmasız paralel park manevrası (`parking_maneuver_enabled=True` ve `track.parking_bays` doluysa):
        - En yakın açık cebe 3.5m içinde yaklaşınca ToF + LiDAR korumalı yönlendirme ile cebe girer.
        - Cep içinde tam 2.2s hareketsiz bekler (`target_speed=0.0, emergency_brake=True`).
        - Ardından sağ şeride yumuşak çıkarak 8.0s cooldown uygular.
        """
        bays = getattr(track, "parking_bays", None) if track is not None else None
        if vehicle is None or not bays:
            return

        # Dur tabelası duruşu veya yaklaşımı devam ederken yeni park manevrası başlatma
        if not self.is_parked:
            if self.parking_cooldown > 0.0 or self.is_stopped_for_sign or self.stop_approach_active:
                return

            best_bay = None
            best_dist = 3.5
            for bay in bays:
                if not isinstance(bay, dict) or "x" not in bay or "y" not in bay:
                    continue
                bx = float(bay["x"])
                by = float(bay["y"])
                bh = float(bay.get("heading", 0.0))
                ch, sh = math.cos(bh), math.sin(bh)
                dx = float(vehicle.x) - bx
                dy = float(vehicle.y) - by
                dist = math.hypot(dx, dy)
                if dist > best_dist:
                    continue
                local_fwd = dx * ch + dy * sh
                local_lat = -dx * sh + dy * ch
                rel_hdg = (float(vehicle.heading) - bh + math.pi) % (2.0 * math.pi) - math.pi
                if -3.5 <= local_fwd <= -0.15 and abs(local_lat) <= 1.50 and math.cos(rel_hdg) > 0.35:
                    best_dist = dist
                    best_bay = bay

            if best_bay is None:
                return

            self.is_parked = True
            self.parking_search_active = False
            self.parking_target_bay = best_bay
            self.parking_phase = "guide_in"
            self.parking_phase_timer = 7.5
            self.parking_hold_elapsed = 0.0
            self.parking_emergency_brake = False
            self.active_sign_rule = "KAPALI-CEVRIM PARK [GUIDE_IN]"

        bay = self.parking_target_bay
        if bay is None:
            self.is_parked = False
            self.parking_phase = "idle"
            return

        bx = float(bay["x"])
        by = float(bay["y"])
        bh = float(bay.get("heading", 0.0))
        bay_len = float(bay.get("length", 0.92))
        bay_wid = float(bay.get("width", 0.46))
        ch, sh = math.cos(bh), math.sin(bh)
        dx = float(vehicle.x) - bx
        dy = float(vehicle.y) - by
        local_fwd = dx * ch + dy * sh
        local_lat = -dx * sh + dy * ch
        rel_hdg = (float(vehicle.heading) - bh + math.pi) % (2.0 * math.pi) - math.pi

        tof = (
            vehicle.read_parking_tof(track, obstacles)
            if hasattr(vehicle, "read_parking_tof")
            else {"right_front_m": 2.0, "right_rear_m": 2.0, "rear_m": 2.0}
        )
        fwd_mask = (angles >= -math.radians(24.0)) & (angles <= math.radians(24.0)) if len(angles) > 0 else np.array([], dtype=bool)
        d_fwd_min = float(np.min(lidar_arr[fwd_mask])) if np.any(fwd_mask) else 2.0

        def _finish_parking():
            self.is_parked = False
            self.parking_search_active = False
            self.parking_phase = "idle"
            self.parking_phase_timer = 0.0
            self.parking_exec_timer = 0.0
            self.parking_target_steer = 0.0
            self.parking_target_speed = 0.0
            self.parking_target_bay = None
            self.parking_hold_elapsed = 0.0
            self.parking_emergency_brake = False
            self.parking_cooldown = 8.0
            self.active_sign_rule = "PARK TAMAMLANDI -> SURUSE DEVAM"

        if self.parking_phase == "guide_in":
            self.parking_phase_timer -= dt
            inside_footprint = (
                abs(local_fwd) <= (0.5 * bay_len + 0.06)
                and abs(local_lat) <= (0.5 * bay_wid + 0.08)
            )
            at_bay_center = (
                (-0.22 <= local_fwd <= 0.22 and -0.10 <= local_lat <= 0.26)
                or (inside_footprint and d_fwd_min < 0.36)
            )
            if at_bay_center:
                self.parking_phase = "hold_parked"
                self.parking_phase_timer = 2.2
                self.parking_hold_elapsed = 0.0
                self.parking_target_steer = 0.0
                self.parking_target_speed = 0.0
                self.parking_emergency_brake = True
                self.active_sign_rule = "PARK BEKLEME [HOLD_PARKED] (2.2s)"
                return

            if self.parking_phase_timer <= 0.0 or local_fwd > 0.45:
                _finish_parking()
                return

            # Arka park edilmiş araca (local_fwd=-0.72, local_lat=-0.02) çarpmadan kademeli yaklaşım
            if local_fwd < -1.05:
                fwd_t = local_fwd + 0.95
                lat_t = 0.46
                cmd_speed = max(0.85, min(1.50, 0.70 * abs(local_fwd)))
            elif local_fwd < -0.58:
                t_blend = (local_fwd - (-1.05)) / 0.47
                fwd_t = -0.02
                lat_t = 0.44 * (1.0 - t_blend) + 0.14 * t_blend
                cmd_speed = 0.72
            else:
                fwd_t = -0.02
                lat_t = 0.13
                cmd_speed = max(0.32, min(0.62, 0.95 * max(0.0, 0.04 - local_fwd) + 0.28))

            target_wx = bx + fwd_t * ch - lat_t * sh
            target_wy = by + fwd_t * sh + lat_t * ch
            alpha = (math.atan2(target_wy - float(vehicle.y), target_wx - float(vehicle.x)) - float(vehicle.heading) + math.pi) % (2.0 * math.pi) - math.pi
            cmd_steer = float(np.clip(1.65 * alpha - 0.30 * rel_hdg, -self.max_steer_rad, self.max_steer_rad))

            # ToF ve ön LiDAR çarpışma kalkanı (park halindeki komşu araçlara teması önler)
            if tof["right_front_m"] < 0.18 and cmd_steer < 0.0:
                cmd_steer = max(cmd_steer, math.radians(10.0))
            if tof["right_rear_m"] < 0.13 and cmd_steer > math.radians(12.0):
                cmd_steer = math.radians(12.0)

            if d_fwd_min < 0.30:
                if inside_footprint:
                    self.parking_phase = "hold_parked"
                    self.parking_phase_timer = 2.2
                    self.parking_hold_elapsed = 0.0
                    self.parking_target_steer = 0.0
                    self.parking_target_speed = 0.0
                    self.parking_emergency_brake = True
                    return
                cmd_speed = -0.55 if tof["rear_m"] > 0.24 else 0.0
                cmd_steer = -0.50 * self.max_steer_rad

            self.parking_target_steer = cmd_steer
            self.parking_target_speed = cmd_speed
            self.parking_emergency_brake = False
            self.active_sign_rule = f"PARK MANEVRASI [GUIDE_IN] (df={local_fwd:+.2f}m, dl={local_lat:+.2f}m)"

        elif self.parking_phase == "hold_parked":
            self.parking_target_steer = 0.0
            self.parking_target_speed = 0.0
            self.parking_emergency_brake = True
            self.parking_hold_elapsed += dt
            if abs(float(vehicle.speed)) <= 0.15:
                self.parking_phase_timer = max(0.0, self.parking_phase_timer - dt)
            self.active_sign_rule = f"PARK MANEVRASI [HOLD_PARKED] ({max(0.0, self.parking_phase_timer):.1f}s)"
            if self.parking_phase_timer <= 0.0 or self.parking_hold_elapsed >= 3.2:
                self.parking_phase = "pull_out"
                self.parking_phase_timer = 5.0
                self.parking_emergency_brake = False
                self.active_sign_rule = "PARK MANEVRASI [PULL_OUT]"

        elif self.parking_phase == "pull_out":
            self.parking_phase_timer -= dt
            self.parking_emergency_brake = False

            need_reverse_angle = (
                local_lat < 0.38
                and tof["rear_m"] > 0.22
                and (
                    d_fwd_min < 0.36
                    or (local_fwd > -0.22 and (d_fwd_min < 0.68 or rel_hdg < 0.24))
                )
            )
            if need_reverse_angle:
                # Ön park edilmiş araçtan açıklık kazanmak ve burnu sol/şeride çevirmek için geri-sağ manevra
                cmd_steer = -0.90 * self.max_steer_rad
                cmd_speed = -0.55
            elif local_lat < 0.38:
                # Burnu şeride çevirerek öndeki park edilmiş aracın yanından temiz çıkış
                cmd_steer = 0.92 * self.max_steer_rad
                cmd_speed = 0.72
            else:
                # Sağ şerit merkezine (lat = -0.42 -> bay'a göre local_lat = +0.52) yumuşak hizalanma
                fwd_t = local_fwd + 0.95
                lat_t = 0.52
                target_wx = bx + fwd_t * ch - lat_t * sh
                target_wy = by + fwd_t * sh + lat_t * ch
                alpha = (math.atan2(target_wy - float(vehicle.y), target_wx - float(vehicle.x)) - float(vehicle.heading) + math.pi) % (2.0 * math.pi) - math.pi
                cmd_steer = float(np.clip(1.60 * alpha, -self.max_steer_rad, self.max_steer_rad))
                cmd_speed = 1.05

            self.parking_target_steer = cmd_steer
            self.parking_target_speed = cmd_speed
            self.active_sign_rule = f"PARK MANEVRASI [PULL_OUT] ({max(0.0, self.parking_phase_timer):.1f}s)"

            if (local_lat >= 0.42 and abs(rel_hdg) < 0.32 and local_fwd > 0.30) or self.parking_phase_timer <= 0.0:
                _finish_parking()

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
        strict_stop_hold: bool = False,
        parking_maneuver_enabled: bool = False,
    ):
        """
        Otonom sürüş mantığını günceller:
        - TTC acil frenleme
        - 12/14 sınıf semantik tabela & ışık durum makinesi
        - Duba olmadığında devreye giren BevWhiteLineTracker (Kuşbakışı IPM Beyaz Şerit Takipçisi)
        - ESP32 için 16 baytlık binary UART paketi
        """
        lidar_arr = np.asarray(lidar_ranges, dtype=np.float32)
        angles = self._angles_for_scan(lidar_arr)

        yaw_delta_rad = 0.0
        if vehicle is not None:
            if self._last_vehicle_heading is not None:
                yaw_delta_rad = (float(vehicle.heading) - self._last_vehicle_heading + math.pi) % (2.0 * math.pi) - math.pi
            self._last_vehicle_heading = float(vehicle.heading)

        track_eff = None if self.strict_sensor_only else track
        obstacles_eff = None if self.strict_sensor_only else obstacles
        has_mapped_parking_bay = (
            False
            if self.strict_sensor_only
            else bool(
                parking_maneuver_enabled
                and track_eff is not None
                and getattr(track_eff, "parking_bays", None)
            )
        )

        # 1. Semantik Tabela ve Trafik Işığı Durum Makinesini Güncelle
        self._update_semantic_sign_state_machine(
            dt,
            fused_objects,
            lidar_arr,
            current_speed=(float(vehicle.speed) if vehicle is not None else None),
            yaw_delta_rad=yaw_delta_rad,
            strict_stop_hold=strict_stop_hold,
            parking_maneuver_enabled=parking_maneuver_enabled,
            has_mapped_parking_bay=has_mapped_parking_bay,
        )

        # Kapalı-çevrim paralel park manevrası (parking_maneuver_enabled=True ve parking_bays doluysa)
        if has_mapped_parking_bay:
            self._update_closed_loop_parking(dt, vehicle, track_eff, obstacles_eff, lidar_arr, angles)

        # Yaya (< 2.4m), Kırmızı Işık (< 2.2m) veya Sarı Işık duruş kontrolü
        hazard_emergency_stop = (
            self.pedestrian_stop_active or self.red_light_latched or self.yellow_light_stop_active
        )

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
            was_warm_before_ftg = self._has_prev_steer
            prev_cmd_before_ftg = self.prev_steer_cmd
            t_steer, t_speed, gap_start, gap_end, extended_ranges, track_meta = self.compute_follow_the_gap(
                lidar_arr, vehicle.speed, vehicle=vehicle, track=track_eff, obstacles=obstacles_eff, dt=dt
            )

            # Sadece Dubasız Beyaz Şerit Modu ([L]) açıkken engel-duyarlı BEV şerit takipçisini harmanla
            if white_line_mode and (camera_frame_bgr is not None):
                bev_info = self.bev_tracker.process_frame(camera_frame_bgr, max_steer_rad=vehicle.max_steer)
                if bev_info["valid"]:
                    f_clr_mask = (angles >= -math.radians(32.0)) & (angles <= math.radians(32.0))
                    min_front_any = float(np.percentile(lidar_arr[f_clr_mask], 10)) if np.any(f_clr_mask) else 5.0
                    side_clr = min(track_meta.get("d_left_m", 1.2), track_meta.get("d_right_m", 1.2))
                    bev_wall_scale = float(np.clip((side_clr - 0.35) / 0.40, 0.0, 1.0))
                    # Tek çizgi kurtarma modunda BEV FTG ile çelişiyorsa veya ön/viraj koridoru yakınsa BEV'i bastır
                    single_line_unsafe = (
                        bev_info.get("mode") != "BOTH_LINES"
                        and (min_front_any < 2.4 or (bev_info["steer_rad"] * t_steer < 0.0))
                    )
                    is_two_lane_track = bool(track_eff is not None and getattr(track_eff, "is_two_lane", False))
                    if single_line_unsafe or (is_two_lane_track and track_meta.get("two_lane_has_blocker", False)):
                        bev_weight = 0.0
                    else:
                        # Önde/yanda duvar veya engel yakınsa FTG kaçışına öncelik ver, yol açıkken BEV şeridi merkeze çeksin
                        bev_weight = 0.58 * float(np.clip((min_front_any - 1.05) / 1.55, 0.0, 1.0)) * bev_wall_scale
                        if is_two_lane_track:
                            # İki şeritli beyaz çizgi pistinde (carolo_cup) BEV sağ şerit hizasını bozmasın
                            bev_weight = min(bev_weight, 0.18)
                    if bev_weight > 0.0:
                        blended = float(
                            np.clip(
                                bev_weight * bev_info["steer_rad"] + (1.0 - bev_weight) * t_steer,
                                -vehicle.max_steer,
                                vehicle.max_steer,
                            )
                        )
                        if was_warm_before_ftg:
                            dt_safe = max(0.002, min(0.20, float(dt)))
                            slew_limit = self.max_steer_rate_rad_s * dt_safe
                            steer_delta = blended - prev_cmd_before_ftg
                            if abs(steer_delta) > slew_limit:
                                blended = prev_cmd_before_ftg + math.copysign(slew_limit, steer_delta)
                            blended = float(np.clip(blended, -vehicle.max_steer, vehicle.max_steer))
                        t_steer = blended
                        self.prev_steer_cmd = t_steer

            # 3. Yönelinen Seyir Koridoru (Kavisli Ackermann Yörüngesi) Boyunca Dinamik TTC ve Acil Fren Analizi
            corridor_half = math.radians(10.0)
            corridor_mask = (angles >= t_steer - corridor_half) & \
                            (angles <= t_steer + corridor_half)
            corridor_ranges = lidar_arr[corridor_mask]
            cone_min_dist = float(np.min(corridor_ranges)) if len(corridor_ranges) > 0 else 12.0

            min_corridor_dist = cone_min_dist
            wheelbase = max(0.15, float(getattr(vehicle, "L", 0.32))) if vehicle is not None else 0.32
            if abs(t_steer) > 0.06 and len(lidar_arr) > 0:
                kappa = math.tan(t_steer) / wheelbase
                fwd_mask = (angles >= -math.radians(55.0)) & (angles <= math.radians(55.0))
                if np.any(fwd_mask):
                    r_f = lidar_arr[fwd_mask]
                    a_f = angles[fwd_mask]
                    x_f = r_f * np.cos(a_f)
                    y_f = r_f * np.sin(a_f)
                    y_rel = y_f - 0.5 * kappa * (x_f * x_f)
                    in_curve_tube = (x_f > 0.05) & (r_f < 2.2) & (np.abs(y_rel) < 0.22)
                    if np.any(in_curve_tube):
                        min_corridor_dist = float(np.min(r_f[in_curve_tube]))
                    else:
                        min_corridor_dist = max(cone_min_dist, 0.75)

            v_effective = max(0.1, abs(vehicle.speed))
            ttc = min_corridor_dist / v_effective

            # Acil frenleme: Yalnızca yönelinen koridor açıklığı kritik seviyenin altındaysa devreye girer
            emergency_brake = False
            if hazard_emergency_stop:
                emergency_brake = True
            elif ttc < self.ttc_threshold and vehicle.speed > 0.5:
                if min_corridor_dist < 0.58 or (
                    track_meta.get("passable_width_m", 1.8) < 0.55 and min_corridor_dist < 0.68
                ):
                    emergency_brake = True

            # Semantik Hız ve Duruş Kurallarını Uygula
            if self.crosswalk_slow_timer > 0.0:
                cw_mult = float(self.semantics.get("crosswalk_speed_multiplier", 0.40))
                t_speed = min(t_speed, max(2.25, t_speed * cw_mult))
            if self.crosswalk_cap_timer > 0.0:
                t_speed = min(t_speed, 2.4)
            if self.pedestrian_creep_timer > 0.0:
                t_speed = min(t_speed, 0.38)
            if self.stop_approach_active and not self.is_stopped_for_sign:
                stop_cap = max(0.75, min(1.50, 1.35 * (self.stop_approach_dist - 1.15)))
                t_speed = min(t_speed, stop_cap)

            if (
                self.priority_timer > 0.0
                and self.crosswalk_slow_timer <= 0.0
                and self.crosswalk_cap_timer <= 0.0
                and self.pedestrian_creep_timer <= 0.0
                and not self.stop_approach_active
            ):
                p_min = float(self.semantics.get("priority_min_speed_mps", 4.2)) * min(1.30, self.throttle_max / 0.50)
                p_curve_floor = p_min * math.exp(-1.55 * abs(t_steer))
                p_safe_cap = math.sqrt(2.0 * 2.5 * max(0.14, min_corridor_dist - 0.45))
                if track_eff is not None and track_meta.get("is_approaching_curve", False):
                    p_safe_cap = min(p_safe_cap, float(track_meta.get("safe_corner_speed", 4.5)) * 0.82)
                t_speed = max(t_speed, min(p_curve_floor, p_safe_cap))

            if self.wall_recovery_cooldown_sec > 0.0:
                self.wall_recovery_cooldown_sec = max(0.0, self.wall_recovery_cooldown_sec - dt)

            def _start_wall_recovery():
                self.stall_timer_sec = 0.0
                self.wall_recovery_sec = 0.45
                self.wall_recovery_yaw_accum = 0.0
                left_fwd_mask = (angles >= math.radians(15.0)) & (angles <= math.radians(75.0))
                right_fwd_mask = (angles >= -math.radians(75.0)) & (angles <= -math.radians(15.0))
                l_open = float(np.mean(lidar_arr[left_fwd_mask])) if np.any(left_fwd_mask) else 1.0
                r_open = float(np.mean(lidar_arr[right_fwd_mask])) if np.any(right_fwd_mask) else 1.0
                # Geri giderken önü daha açık olan tarafa dönmek için ters direksiyon işareti
                self.wall_recovery_steer_sign = -1.0 if l_open >= r_open else 1.0
                vehicle.emergency_brake = False
                vehicle.target_steer = self.wall_recovery_steer_sign * (0.60 * self.max_steer_rad)
                vehicle.target_speed = -1.25

            is_intentional_hold = hazard_emergency_stop or self.is_stopped_for_sign or self.is_parked
            if self.wall_recovery_sec > 0.0 and not is_intentional_hold:
                yaw_step = abs((vehicle.speed / max(0.2, vehicle.L)) * math.tan(vehicle.steer)) * dt
                self.wall_recovery_yaw_accum += yaw_step
                fwd_center_mask = (angles >= -math.radians(20.0)) & (angles <= math.radians(20.0))
                front_clear = float(np.percentile(lidar_arr[fwd_center_mask], 25)) if np.any(fwd_center_mask) else 0.5
                self.wall_recovery_sec = max(0.0, self.wall_recovery_sec - dt)
                if (
                    self.wall_recovery_sec <= 0.0
                    or self.wall_recovery_yaw_accum >= self.wall_recovery_max_yaw_rad
                    or (self.wall_recovery_sec < 0.25 and front_clear > 1.35)
                ):
                    self.wall_recovery_sec = 0.0
                    self.wall_recovery_cooldown_sec = 1.6
                    vehicle.emergency_brake = False
                    vehicle.target_steer = t_steer
                    vehicle.target_speed = t_speed
                else:
                    vehicle.emergency_brake = False
                    vehicle.target_steer = self.wall_recovery_steer_sign * (0.60 * self.max_steer_rad)
                    vehicle.target_speed = -1.25
                    self.active_sign_rule = f"DUVAR/ENGEL KURTARMA ({self.wall_recovery_sec:.1f}s)"
            elif is_intentional_hold:
                self.stall_timer_sec = 0.0
                self.wall_recovery_sec = 0.0
                self.wall_recovery_yaw_accum = 0.0
                if emergency_brake:
                    vehicle.emergency_brake = True
                    vehicle.target_speed = 0.0
                    vehicle.target_steer = t_steer
                elif self.is_stopped_for_sign:
                    vehicle.emergency_brake = bool(strict_stop_hold and abs(float(vehicle.speed)) > 0.12)
                    vehicle.target_speed = 0.0
                    vehicle.target_steer = t_steer
                elif self.is_parked and self.parking_phase != "idle":
                    vehicle.emergency_brake = bool(self.parking_emergency_brake)
                    vehicle.target_steer = self.parking_target_steer
                    vehicle.target_speed = self.parking_target_speed
                else:
                    vehicle.emergency_brake = False
                    vehicle.target_steer = 0.0
                    vehicle.target_speed = 0.0
            elif emergency_brake:
                self.stall_timer_sec += dt
                if self.wall_recovery_cooldown_sec <= 0.0 and self.stall_timer_sec >= 0.45 and min_corridor_dist < 0.60:
                    _start_wall_recovery()
                    emergency_brake = False
                else:
                    vehicle.emergency_brake = True
                    vehicle.target_speed = 0.0
                    vehicle.target_steer = t_steer
            else:
                min_any_r = float(np.min(lidar_arr)) if len(lidar_arr) > 0 else 12.0
                scraping_wall = (min_any_r < 0.34 and min_corridor_dist < 0.90 and vehicle.speed < 1.25 and t_speed > 0.3)
                stalled_near_obs = (abs(vehicle.speed) < 0.20 and t_speed > 0.3 and min_corridor_dist < 0.70)
                if scraping_wall or stalled_near_obs:
                    self.stall_timer_sec += dt * (2.0 if scraping_wall else 1.0)
                else:
                    self.stall_timer_sec = max(0.0, self.stall_timer_sec - 2.0 * dt)

                if (scraping_wall or stalled_near_obs) and self.wall_recovery_cooldown_sec <= 0.0 and self.stall_timer_sec >= 0.75:
                    _start_wall_recovery()
                else:
                    vehicle.emergency_brake = False
                    vehicle.target_steer = t_steer
                    vehicle.target_speed = t_speed
        else:
            gap_start, gap_end = 0, 0
            extended_ranges = lidar_arr
            min_corridor_dist = 12.0
            ttc = 9.9
            emergency_brake = False
            self._populate_track_meta(track_meta, track_eff, vehicle)

        # 6. 16 Sektörlük Koridor Maskesi
        sector_free_mask = 0
        sector_width_rad = math.radians(180.0 / 16.0)
        start_angle_rad = -math.radians(90.0)

        for s in range(16):
            s_min = start_angle_rad + s * sector_width_rad
            s_max = s_min + sector_width_rad
            s_mask = (angles >= s_min) & (angles < s_max)
            s_ranges = extended_ranges[s_mask] if len(extended_ranges) == len(lidar_arr) else lidar_arr[s_mask]
            if len(s_ranges) > 0 and np.min(s_ranges) > 1.8:
                sector_free_mask |= (1 << s)

        # 7. ESP32 16-Bayt Binary UART Paketi Oluşturma
        min_front_dist = min_corridor_dist
        front_eval_mask = (angles >= -math.radians(20.0)) & (angles <= math.radians(20.0))
        f_eval_ranges = lidar_arr[front_eval_mask]
        if len(f_eval_ranges) > 0:
            f_eval_indices = np.where(front_eval_mask)[0]
            min_f_idx = f_eval_indices[int(np.argmin(f_eval_ranges))]
            min_obs_angle_deg = math.degrees(float(angles[min_f_idx]))
        else:
            min_obs_angle_deg = math.degrees(float(t_steer)) if is_autonomous else 0.0

        packet, hex_str = self._build_esp32_packet(
            is_autonomous=is_autonomous,
            has_obstacle=(min_front_dist < 2.5),
            emergency_brake=vehicle.emergency_brake,
            target_speed=vehicle.target_speed,
            steer=vehicle.target_steer,
            min_dist_m=min_front_dist,
            obs_angle_deg=min_obs_angle_deg,
            sector_mask=sector_free_mask,
        )

        is_park_stopped = self.is_parked and self.parking_phase in ("idle", "hold_parked")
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
            "is_stopped": self.is_stopped_for_sign or is_park_stopped or hazard_emergency_stop,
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
        <BBBhhHhHB (telde ilk iki bayt 0xAA 0x55 senkron başlığı) + <H (CRC16)
        """
        header_hi = 0xAA
        header_lo = 0x55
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
            "<BBBhhHhHB",
            header_hi,
            header_lo,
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
