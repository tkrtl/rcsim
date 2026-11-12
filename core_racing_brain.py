#!/home/taha/ai_env/bin/python
"""
Universal Online Autonomous Racing Submission Stack
Modül: core_racing_brain.py

- Çift Kademeli (Cascade) 12/14 Sınıf YOLO11 Algılama Motoru:
  * 1. Kademe Ana Dedektör: models/best_detector.onnx (14 sınıf, imgsz=768)
    Dinamik `names` sözlüğü okuma (12 sınıflı, 14 sınıflı ve 5 sınıflı modellerle uyumlu).
  * 2. Kademe Tabela ve Işık Doğrulayıcı: models/best_sign_cls.onnx (10 sınıf, imgsz=128)
    4..11 arası tabela/trafik ışığı kutularını 128x128 kırparak P_final = 0.55 * P_det + 0.45 * P_cls hesaplar.
- Duba Olmayan Pistler İçin Kuşbakışı (BEV IPM) Beyaz/Sarı Şerit Takipçisi (BevWhiteLineTracker):
  * cv2.getPerspectiveTransform + HLS Beyaz/Sarı + Sobel X + 9 Kayan Pencere + 2. Derece Polinom + Tek Çizgi Kurtarma (±W_lane/2).
- Spesifik Tabelalara Göre Semantik Karar Mekanizması (State Machine):
  * sign_stop (<1.8m: 3.0s duruş + 5.0s cooldown), pedestrian / light_red (<2.2m: acil duruş, light_green ile devam),
    sign_crosswalk / zebra_crossing (<2.5m: %40 hız), sign_highway_entry (throttle_max=0.85),
    sign_highway_exit (throttle_max=0.50), sign_priority (durmadan geçiş), sign_parking (park modu),
    sign_no_entry (girilmez yönü kapatıp açık koridora yönelme).
"""

import os
import sys
import ast
import glob
import math
import time
import ctypes
from dataclasses import dataclass, field, replace
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import cv2

from config import load_config
from perception_tracker import AsyncInferenceWorker, TemporalDetectionTracker
from fusion_and_controller import (
    TARGET_CLASSES,
    NAME_TO_CLS_ID,
    DEFAULT_STAGE2_NAMES,
    CLASS_COLORS,
    BevWhiteLineTracker,
    _parse_model_names,
)


def preload_nvidia_cuda_libs() -> None:
    """
    Sistemdeki veya sanal ortamdaki NVIDIA CUDA / cuDNN paylaşımlı kütüphanelerini (.so)
    belleğe (RTLD_GLOBAL) yükler. Hakem sunucusunda GPU yoksa sessizce devam eder.
    """
    candidate_roots = [
        os.path.join(
            sys.prefix,
            "lib",
            f"python{sys.version_info.major}.{sys.version_info.minor}",
            "site-packages",
            "nvidia",
        ),
        "/home/taha/ai_env/lib/python3.14/site-packages/nvidia",
        "/home/taha/Masaüstü/taylor/.venv/lib/python3.14/site-packages/nvidia",
        "/usr/local/cuda/lib64",
    ]
    lib_dirs = []
    for root in candidate_roots:
        if os.path.isdir(root):
            if root.endswith("lib64"):
                lib_dirs.append(root)
            else:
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


@dataclass
class VisualDetection:
    """Kamera üzerinde tespit edilen nesne ve açısal izdüşümü."""
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    cls_id: int
    cls_name: str
    theta_min: float  # Radyan (Sol pozitif, Sağ negatif — ROS 2 standart ekseni)
    theta_max: float  # Radyan
    theta_center: float
    est_dist_m: float = 10.0


@dataclass
class ControlOutput:
    """Hem ROS 2 (AutoDRIVE / F1TENTH) hem de TCP (DonkeyCar) için birleşik kontrol çıktısı."""
    steering_rad: float          # Radyan cinsinden direksiyon açısı (Sol +, Sağ -)
    steering_norm: float         # [-1.0, +1.0] normalize direksiyon komutu
    target_speed_mps: float      # Hedef hız (m/s)
    throttle_norm: float         # [-1.0, +1.0] normalize gaz/fren komutu
    brake_norm: float            # [0.0, +1.0] fren şiddeti
    ttc_sec: float               # Çarpışma süresi (saniye)
    min_front_dist_m: float      # Ön koridordaki en yakın engel mesafesi (m)
    emergency_brake: bool        # TTC acil fren bayrağı
    in_recovery: bool            # Takılma kurtarma (geri manevra) aktif mi?
    status_text: str             # Telemetri durum açıklaması
    detections: List[VisualDetection] = field(default_factory=list)


class YOLO11nFastDetector:
    """
    Google Colab'da eğitilmiş Çift Kademeli (Cascade) 12/14 sınıflı YOLO11 dedektörünü
    (models/best_detector.onnx, imgsz=768) ve 2. kademe tabela/ışık sınıflandırıcısını
    (models/best_sign_cls.onnx, imgsz=128) GPU (CUDAExecutionProvider) veya CPU üzerinde koşturur.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        cls_model_path: Optional[str] = None,
        conf_thresh: Optional[float] = None,
        iou_thresh: Optional[float] = None,
        hfov_deg: Optional[float] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ):
        cfg = cfg or load_config()
        model_cfg = cfg.get("models", {})
        cam_cfg = cfg.get("camera", {})
        self.conf_thresh = float(model_cfg.get("confidence_threshold", 0.35) if conf_thresh is None else conf_thresh)
        self.iou_thresh = float(model_cfg.get("iou_threshold", 0.45) if iou_thresh is None else iou_thresh)
        self.hfov_deg = float(cam_cfg.get("hfov_deg", 87.0) if hfov_deg is None else hfov_deg)
        model_path = model_path or model_cfg.get("detector", "models/best_detector.onnx")
        cls_model_path = cls_model_path or model_cfg.get("classifier", "models/best_sign_cls.onnx")

        self.onnx_session = None
        self.pt_model = None
        self.input_name = ""
        self.output_name = ""
        self.input_hw = (768, 768)
        self.stage1_names: Dict[int, str] = dict(TARGET_CLASSES)

        self.cls_onnx_session = None
        self.cls_pt_model = None
        self.cls_input_name = ""
        self.cls_output_name = ""
        self.cls_input_hw = (128, 128)
        self.stage2_names: Dict[int, str] = dict(DEFAULT_STAGE2_NAMES)
        self.has_stage2_cls = False

        self.active_provider = "CPUExecutionProvider"
        self.last_infer_ms = 0.0
        self.model_path = self._resolve_model_path(model_path)
        self.cls_model_path = self._resolve_cls_model_path(cls_model_path)
        self._load_model()

    def _resolve_model_path(self, requested_path: str) -> str:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            requested_path,
            os.path.join(base_dir, requested_path),
            os.path.join(base_dir, "models", "best_detector.onnx"),
            os.path.join(base_dir, "models", "best_detector.pt"),
        ]
        for c in candidates:
            if c and os.path.isfile(c):
                return os.path.abspath(c)
        return requested_path

    def _resolve_cls_model_path(self, requested_cls_path: str) -> str:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            requested_cls_path,
            os.path.join(base_dir, requested_cls_path),
            os.path.join(base_dir, "models", "best_sign_cls.onnx"),
            os.path.join(base_dir, "models", "best_sign_cls.pt"),
        ]
        for c in candidates:
            if c and os.path.isfile(c):
                return os.path.abspath(c)
        return requested_cls_path

    def _load_model(self) -> None:
        if not os.path.isfile(self.model_path):
            print(f"[CoreRacingBrain] Uyarı: '{self.model_path}' bulunamadı. Yalnızca LiDAR/BEV Füzyonu çalışacak.")
            return

        preload_nvidia_cuda_libs()
        ort_mod = None
        providers = ["CPUExecutionProvider"]
        sess_opts = None

        try:
            import onnxruntime as ort
            ort_mod = ort
            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:
                    pass
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 4) // 2))
            avail = ort.get_available_providers()
            if "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        except Exception:
            ort_mod = None

        # 1. Kademe ONNX Yükleme
        if self.model_path.lower().endswith(".onnx") and ort_mod is not None:
            try:
                self.onnx_session = ort_mod.InferenceSession(self.model_path, sess_options=sess_opts, providers=providers)
                inp_meta = self.onnx_session.get_inputs()[0]
                self.input_name = inp_meta.name
                self.output_name = self.onnx_session.get_outputs()[0].name

                shape = inp_meta.shape
                if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                    self.input_hw = (int(shape[2]), int(shape[3]))

                meta_map = self.onnx_session.get_modelmeta().custom_metadata_map or {}
                if "names" in meta_map:
                    self.stage1_names = _parse_model_names(meta_map["names"], TARGET_CLASSES)

                dummy = np.zeros((1, 3, self.input_hw[0], self.input_hw[1]), dtype=np.float32)
                try:
                    for _ in range(2):
                        self.onnx_session.run([self.output_name], {self.input_name: dummy})
                    t0 = time.perf_counter()
                    for _ in range(2):
                        self.onnx_session.run([self.output_name], {self.input_name: dummy})
                    self.last_infer_ms = round(((time.perf_counter() - t0) / 2.0) * 1000.0, 2)
                    active = self.onnx_session.get_providers()
                    self.active_provider = active[0] if active else "CPUExecutionProvider"
                except Exception:
                    self.onnx_session = ort_mod.InferenceSession(
                        self.model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
                    )
                    self.active_provider = "CPUExecutionProvider"

                print(
                    f"[CoreRacingBrain] 1. Kademe YOLO11 Yüklendi: {os.path.basename(self.model_path)} "
                    f"({self.input_hw[0]}x{self.input_hw[1]}, {len(self.stage1_names)} sınıf) "
                    f"| Sağlayıcı: {self.active_provider} | Gecikme: {self.last_infer_ms} ms"
                )
            except Exception as e:
                print(f"[CoreRacingBrain] 1. Kademe ONNX uyarısı ({e}), Ultralytics deneniyor...")

        if self.onnx_session is None:
            try:
                from ultralytics import YOLO
                self.pt_model = YOLO(self.model_path)
                if hasattr(self.pt_model, "names") and self.pt_model.names:
                    self.stage1_names = _parse_model_names(self.pt_model.names, TARGET_CLASSES)
                self.active_provider = "Ultralytics-PyTorch"
                print(f"[CoreRacingBrain] 1. Kademe Ultralytics YOLO Yüklendi: {self.model_path}")
            except Exception as e:
                print(f"[CoreRacingBrain] 1. Kademe Model yüklenemedi: {e}")

        # 2. Kademe Tabela ve Işık Doğrulayıcı (best_sign_cls) Yükleme
        if os.path.isfile(self.cls_model_path):
            if self.cls_model_path.lower().endswith(".onnx") and ort_mod is not None:
                try:
                    cls_prov = [self.active_provider] if "CUDA" in self.active_provider else ["CPUExecutionProvider"]
                    if "CPUExecutionProvider" not in cls_prov:
                        cls_prov.append("CPUExecutionProvider")
                    self.cls_onnx_session = ort_mod.InferenceSession(self.cls_model_path, sess_options=sess_opts, providers=cls_prov)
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
                        f"[CoreRacingBrain] 2. Kademe Sınıflandırıcı Yüklendi: {os.path.basename(self.cls_model_path)} "
                        f"({self.cls_input_hw[0]}x{self.cls_input_hw[1]}, {len(self.stage2_names)} sınıf)"
                    )
                except Exception as e:
                    print(f"[CoreRacingBrain] 2. Kademe ONNX uyarısı: {e}")
            elif self.cls_model_path.lower().endswith(".pt"):
                try:
                    from ultralytics import YOLO
                    self.cls_pt_model = YOLO(self.cls_model_path)
                    if hasattr(self.cls_pt_model, "names") and self.cls_pt_model.names:
                        self.stage2_names = _parse_model_names(self.cls_pt_model.names, DEFAULT_STAGE2_NAMES)
                    self.has_stage2_cls = True
                except Exception:
                    pass

    def _verify_stage2(self, frame_bgr: np.ndarray, x1: int, y1: int, x2: int, y2: int, cid: int, p_det: float) -> Tuple[int, float, str]:
        """
        4..11 arası tabela veya trafik ışığı kutusunu 128x128 kırparak best_sign_cls modelinden geçirir
        ve P_final = 0.55 * P_det + 0.45 * P_cls ortak güven skorunu hesaplar.
        """
        s1_name = self.stage1_names.get(cid, TARGET_CLASSES.get(cid, "sign_stop"))
        if s1_name == "traffic_sign":
            s1_name = "sign_stop"

        if not self.has_stage2_cls or frame_bgr is None or frame_bgr.size == 0:
            mapped = NAME_TO_CLS_ID.get(s1_name, cid)
            return mapped, float(p_det), TARGET_CLASSES.get(mapped, s1_name)

        h, w = frame_bgr.shape[:2]
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(w, x2), min(h, y2)
        if cx2 - cx1 < 6 or cy2 - cy1 < 6:
            mapped = NAME_TO_CLS_ID.get(s1_name, cid)
            return mapped, float(p_det), TARGET_CLASSES.get(mapped, s1_name)

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        probs = None

        if self.cls_onnx_session is not None:
            try:
                ch, cw = self.cls_input_hw
                resized = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                blob = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...])
                out = self.cls_onnx_session.run([self.cls_output_name], {self.cls_input_name: blob})[0]
                scores = np.squeeze(out).astype(np.float32)
                if scores.ndim == 1 and len(scores) > 0:
                    s_sum = float(np.sum(scores))
                    if s_sum < 0.95 or s_sum > 1.05 or np.min(scores) < 0.0:
                        exp_s = np.exp(scores - np.max(scores))
                        probs = exp_s / np.sum(exp_s)
                    else:
                        probs = scores
            except Exception:
                probs = None
        elif self.cls_pt_model is not None:
            try:
                res = self.cls_pt_model.predict(source=crop, imgsz=self.cls_input_hw[0], verbose=False)
                if res and hasattr(res[0], "probs") and res[0].probs is not None:
                    probs = res[0].probs.data.cpu().numpy().astype(np.float32)
            except Exception:
                probs = None

        if probs is None or len(probs) == 0:
            mapped = NAME_TO_CLS_ID.get(s1_name, cid)
            return mapped, float(p_det), TARGET_CLASSES.get(mapped, s1_name)

        if cid in (11, 14, 15, 16) or s1_name == "traffic_light" or s1_name.startswith("light_"):
            light_idxs = [i for i, n in self.stage2_names.items() if n.startswith("light_") and i < len(probs)]
            best_i = max(light_idxs, key=lambda i: float(probs[i])) if light_idxs else int(np.argmax(probs))
            p_cls = float(probs[best_i])
            cls2_name = self.stage2_names.get(best_i, s1_name)
        else:
            sign_idxs = [i for i, n in self.stage2_names.items() if n.startswith("sign_") and i < len(probs)]
            best_i = max(sign_idxs, key=lambda i: float(probs[i])) if sign_idxs else int(np.argmax(probs))
            p_cls = float(probs[best_i])
            cls2_name = self.stage2_names.get(best_i, s1_name)
            if p_cls < 0.40 and s1_name.startswith("sign_"):
                cls2_name = s1_name

        p_final = round(0.55 * float(p_det) + 0.45 * float(p_cls), 3)
        final_cid = NAME_TO_CLS_ID.get(cls2_name, cid)
        return final_cid, p_final, cls2_name

    def infer(self, frame_bgr: np.ndarray) -> List[VisualDetection]:
        """
        BGR kamera görüntüsü üzerinde Çift Kademeli (Cascade) 12/14 sınıf çıkarım yapar ve
        her kutu için yatay odak uzaklığı fx üzerinden [theta_min, theta_max] açılarını hesaplar.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        orig_h, orig_w = frame_bgr.shape[:2]
        fx = (orig_w / 2.0) / math.tan(math.radians(self.hfov_deg / 2.0))
        u_center = orig_w / 2.0

        raw_boxes: List[Tuple[int, int, int, int, float, int, str]] = []
        t_start = time.perf_counter()

        if self.onnx_session is not None:
            in_h, in_w = self.input_hw
            if (orig_h, orig_w) != (in_h, in_w):
                resized = cv2.resize(frame_bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
            else:
                resized = frame_bgr

            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            blob = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...])
            outputs = self.onnx_session.run([self.output_name], {self.input_name: blob})[0]
            self.last_infer_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

            pred = np.squeeze(outputs).T  # [N, 4 + num_classes]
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

                nms_boxes = []
                nms_confs = []
                nms_cls = []

                for row, c_val, cls_id in zip(filtered_pred, filtered_confs, filtered_cls):
                    cid = int(cls_id)
                    raw_name = self.stage1_names.get(cid, TARGET_CLASSES.get(cid, f"cls_{cid}"))
                    if raw_name == "traffic_sign":
                        cid = 4
                    elif raw_name in NAME_TO_CLS_ID:
                        cid = NAME_TO_CLS_ID[raw_name]

                    cx, cy, w, h = row[0] * scale_x, row[1] * scale_y, row[2] * scale_x, row[3] * scale_y
                    x1 = int(max(0, cx - w / 2.0))
                    y1 = int(max(0, cy - h / 2.0))
                    bw = int(min(orig_w - x1, w))
                    bh = int(min(orig_h - y1, h))
                    if 4 < bw < int(orig_w * 0.85) and 4 < bh < int(orig_h * 0.85):
                        nms_boxes.append([x1, y1, bw, bh])
                        nms_confs.append(float(c_val))
                        nms_cls.append(cid)

                if nms_boxes:
                    indices = cv2.dnn.NMSBoxes(nms_boxes, nms_confs, self.conf_thresh, self.iou_thresh)
                    if len(indices) > 0:
                        for idx in np.array(indices).flatten():
                            bx, by, bw, bh = nms_boxes[idx]
                            x1, y1, x2, y2 = bx, by, bx + bw, by + bh
                            det_conf = nms_confs[idx]
                            det_cid = nms_cls[idx]
                            det_name = TARGET_CLASSES.get(det_cid, f"cls_{det_cid}")

                            if 4 <= det_cid <= 11 or det_cid in (14, 15, 16):
                                det_cid, det_conf, det_name = self._verify_stage2(
                                    frame_bgr, x1, y1, x2, y2, det_cid, det_conf
                                )
                            raw_boxes.append((x1, y1, x2, y2, det_conf, det_cid, det_name))

        elif self.pt_model is not None:
            results = self.pt_model.predict(source=frame_bgr, imgsz=self.input_hw[0], conf=self.conf_thresh, verbose=False)
            self.last_infer_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            for r in results:
                for b in r.boxes:
                    xyxy = b.xyxy[0].cpu().numpy().astype(int)
                    conf = float(b.conf[0].cpu().numpy())
                    cid = int(b.cls[0].cpu().numpy())
                    raw_name = self.stage1_names.get(cid, TARGET_CLASSES.get(cid, f"cls_{cid}"))
                    if raw_name in NAME_TO_CLS_ID:
                        cid = NAME_TO_CLS_ID[raw_name]
                    x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                    det_name = TARGET_CLASSES.get(cid, raw_name)
                    if 4 <= cid <= 11 or cid in (14, 15, 16):
                        cid, conf, det_name = self._verify_stage2(frame_bgr, x1, y1, x2, y2, cid, conf)
                    raw_boxes.append((x1, y1, x2, y2, conf, cid, det_name))

        detections: List[VisualDetection] = []
        for (x1, y1, x2, y2, conf, cid, cname) in raw_boxes:
            theta_min = math.atan2(u_center - float(x2), fx)
            theta_max = math.atan2(u_center - float(x1), fx)
            if theta_min > theta_max:
                theta_min, theta_max = theta_max, theta_min
            theta_center = 0.5 * (theta_min + theta_max)

            box_h = max(8.0, float(y2 - y1))
            est_dist = max(0.35, min(12.0, (0.28 * fx) / box_h))

            detections.append(
                VisualDetection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    conf=round(conf, 3),
                    cls_id=cid,
                    cls_name=cname,
                    theta_min=theta_min,
                    theta_max=theta_max,
                    theta_center=theta_center,
                    est_dist_m=round(est_dist, 2),
                )
            )

        return detections


class CoreRacingBrain:
    """
    3 Online Yarışma Standardı (AutoDRIVE, F1TENTH Gym, DonkeyCar) için ortak otonom yarış çekirdeği:
    - Çift Kademeli (Cascade) 12/14 Sınıf YOLO11 + 2B LiDAR Açısal Füzyon
    - BevWhiteLineTracker (Duba olmayan pistlerde BEV IPM + HLS/Sobel + 9 Sliding Window + 2. Derece Polinom + Tek Çizgi Kurtarma)
    - Spesifik Tabelalara Göre Semantik Durum Makinesi (State Machine)
    - Follow-The-Gap + Disparity Extender + Safety Bubble + TTC Acil Frenleme + Stuck Recovery FSM
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        cls_model_path: Optional[str] = None,
        car_width_m: Optional[float] = None,
        safety_margin_m: Optional[float] = None,
        disparity_thresh_m: Optional[float] = None,
        max_lidar_range_m: Optional[float] = None,
        v_min_mps: Optional[float] = None,
        v_max_mps: Optional[float] = None,
        k_steer: Optional[float] = None,
        d_lookahead_m: Optional[float] = None,
        ttc_brake_sec: Optional[float] = None,
        max_steer_rad: Optional[float] = None,
        hfov_deg: Optional[float] = None,
        async_inference: Optional[bool] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ):
        cfg = cfg or load_config()
        model_cfg = cfg.get("models", {})
        control_cfg = cfg.get("control", {})
        vehicle_cfg = cfg.get("vehicle", {})
        lidar_cfg = cfg.get("lidar", {})
        perc_cfg = cfg.get("perception", {})
        self.semantics = cfg.get("semantics", {})
        model_path = model_path or model_cfg.get("detector", "models/best_detector.onnx")
        cls_model_path = cls_model_path or model_cfg.get("classifier", "models/best_sign_cls.onnx")
        hfov_deg = float(cfg.get("camera", {}).get("hfov_deg", 87.0) if hfov_deg is None else hfov_deg)

        self.detector = YOLO11nFastDetector(
            model_path=model_path, cls_model_path=cls_model_path, hfov_deg=hfov_deg
        )
        self.bev_tracker = BevWhiteLineTracker()

        self.car_width_m = float(vehicle_cfg.get("width_m", 0.30) if car_width_m is None else car_width_m)
        self.safety_margin_m = float(control_cfg.get("safety_margin_m", 0.08) if safety_margin_m is None else safety_margin_m)
        self.disparity_thresh_m = float(control_cfg.get("disparity_thresh_m", 0.30) if disparity_thresh_m is None else disparity_thresh_m)
        self.max_lidar_range_m = float(lidar_cfg.get("max_range_m", 10.0) if max_lidar_range_m is None else max_lidar_range_m)
        self.v_min_mps = float(control_cfg.get("v_min_mps", 1.2) if v_min_mps is None else v_min_mps)
        self.v_max_mps = float(control_cfg.get("v_max_mps", 6.5) if v_max_mps is None else v_max_mps)
        self.k_steer = float(control_cfg.get("k_steer", 2.4) if k_steer is None else k_steer)
        self.d_lookahead_m = float(control_cfg.get("lookahead_m", 4.5) if d_lookahead_m is None else d_lookahead_m)
        self.ttc_brake_sec = float(control_cfg.get("ttc_brake_sec", 0.28) if ttc_brake_sec is None else ttc_brake_sec)
        self.max_steer_rad = float(max_steer_rad) if max_steer_rad is not None else math.radians(
            float(control_cfg.get("max_steer_deg", 26.0))
        )
        self.hfov_deg = hfov_deg

        # Zaman içi tespit takibi (flicker önleme) ve asenkron çıkarım
        track_cfg = perc_cfg.get("tracking", {})
        self.detection_tracker = TemporalDetectionTracker(
            enabled=bool(track_cfg.get("enabled", True)),
            iou_threshold=float(track_cfg.get("iou_threshold", 0.30)),
            max_age_frames=int(track_cfg.get("max_age_frames", 8)),
            min_hits=int(track_cfg.get("min_hits", 2)),
            bbox_ema_alpha=float(track_cfg.get("bbox_ema_alpha", 0.55)),
            distance_ema_alpha=float(track_cfg.get("distance_ema_alpha", 0.45)),
            class_history=int(track_cfg.get("class_history", 7)),
        )
        if async_inference is None:
            async_inference = bool(perc_cfg.get("async_inference", True))
        self._async_worker = AsyncInferenceWorker(
            infer_fn=self._infer_frame,
            enabled=bool(async_inference),
            stale_after_sec=float(perc_cfg.get("stale_after_ms", 650)) / 1000.0,
            name="rc-sim-yolo-infer",
        )
        self._async_primed = False
        self._last_async_result_id = None
        self._last_tracked_detections: Optional[List[VisualDetection]] = None

        # Yumuşatma ve Durum Değişkenleri
        self.prev_steer_rad: float = 0.0
        self.prev_cte: float = 0.0
        self.last_cmd_throttle: float = 0.0

        # Stuck Recovery (Takılma Kurtarma) Durum Makinesi Değişkenleri
        self.stall_Accum_sec: float = 0.0
        self.recovery_remaining_sec: float = 0.0
        self.recovery_steer_sign: float = 1.0
        self.last_step_ts: float = time.monotonic()

        # Semantik Tabela & Işık Durum Makinesi Değişkenleri
        self.throttle_max: float = float(control_cfg.get("throttle_max", 0.50))
        self.stop_hold_until: float = 0.0        # sign_stop: tam 3.0s duruş
        self.stop_cooldown_until: float = 0.0    # sign_stop: 5.0s cooldown
        self.red_light_latched: bool = False     # light_red (<2.2m) -> light_green olana kadar acil duruş
        self.red_light_clear_until: float = 0.0
        self.crosswalk_slow_until: float = 0.0   # sign_crosswalk / zebra_crossing (<2.5m) -> %40 hız
        self.priority_until: float = 0.0         # sign_priority -> durmadan geçiş
        self.no_entry_until: float = 0.0         # sign_no_entry -> girilmez yönü kapat
        self.no_entry_sector: Tuple[float, float] = (0.0, 0.0)
        self.parking_search_active: bool = False
        self.parking_until: float = 0.0
        self.parking_cooldown_until: float = 0.0

    def _infer_frame(self, frame_bgr: np.ndarray) -> List[VisualDetection]:
        """Asenkron iş parçacığının çağırdığı saf çıkarım fonksiyonu."""
        return self.detector.infer(frame_bgr)

    def _apply_temporal_tracking(
        self, detections: List[VisualDetection], frame_bgr: np.ndarray
    ) -> List[VisualDetection]:
        """Tespitleri çoklu-kare onayı, sınıf oylaması ve EMA ile stabilize eder."""
        if not self.detection_tracker.enabled:
            return detections

        normalized = [
            {
                "bbox": [d.x1, d.y1, d.x2, d.y2],
                "conf": d.conf,
                "cls_id": d.cls_id,
                "cls_name": d.cls_name,
                "dist_m": d.est_dist_m,
            }
            for d in detections
        ]
        tracked = self.detection_tracker.update(normalized)

        orig_h, orig_w = frame_bgr.shape[:2]
        fx = (orig_w / 2.0) / math.tan(math.radians(self.hfov_deg / 2.0))
        u_center = orig_w / 2.0
        stable = []
        for track in tracked:
            x1, y1, x2, y2 = track["bbox"]
            theta_min = math.atan2(u_center - float(x2), fx)
            theta_max = math.atan2(u_center - float(x1), fx)
            if theta_min > theta_max:
                theta_min, theta_max = theta_max, theta_min
            stable.append(
                VisualDetection(
                    x1=int(x1),
                    y1=int(y1),
                    x2=int(x2),
                    y2=int(y2),
                    conf=round(float(track["conf"]), 3),
                    cls_id=int(track["cls_id"]),
                    cls_name=str(track["cls_name"]),
                    theta_min=theta_min,
                    theta_max=theta_max,
                    theta_center=0.5 * (theta_min + theta_max),
                    est_dist_m=round(float(track["dist_m"]), 2),
                )
            )
        return stable

    def close(self) -> None:
        """Asenkron çıkarım iş parçacığını güvenli biçimde durdurur."""
        self._async_worker.stop()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _evaluate_semantic_rules(
        self,
        now: float,
        detections: List[VisualDetection],
        proc_ranges: Optional[np.ndarray] = None,
        angles: Optional[np.ndarray] = None,
    ) -> Tuple[bool, bool, float, str]:
        """
        GÖREV 3: Spesifik Tabelalara Göre Semantik Durum Makinesi:
        Döndürür: (is_stop_sign_hold, is_emergency_ped_or_red, speed_multiplier, rule_status_str)
        """
        ped_emergency = False
        saw_red_close = False
        saw_green = False
        rule_str = ""
        sem = self.semantics

        for det in detections:
            cname = det.cls_name
            cid = det.cls_id
            dist = det.est_dist_m

            # 1. sign_stop (< 1.8m): Tam 3.0 saniye dur, ardından 5.0 saniye cooldown uygula
            if (cname == "sign_stop" or cid == 4) and dist < float(sem.get("stop_distance_m", 1.8)):
                if now >= self.stop_cooldown_until and now >= self.stop_hold_until and now >= self.priority_until:
                    self.stop_hold_until = now + float(sem.get("stop_hold_sec", 3.0))
                    self.stop_cooldown_until = self.stop_hold_until + float(sem.get("stop_cooldown_sec", 5.0))
                rule_str = f"SIGN_STOP ({dist:.2f}m < 1.8m) -> 3.0s DURUS"

            # 2. pedestrian (< 2.2m) veya light_red (< 2.2m): Tehlike geçene veya light_green olana kadar acil duruş
            elif (cname == "pedestrian" or cid == 3) and dist < float(sem.get("pedestrian_stop_distance_m", 2.2)) and abs(det.theta_center) < math.radians(32.0):
                ped_emergency = True
                rule_str = f"PEDESTRIAN ({dist:.2f}m < 2.2m) -> ACIL DURUS"

            elif (cname == "light_red" or cid == 14) and dist < float(sem.get("red_light_stop_distance_m", 2.2)):
                saw_red_close = True
                self.red_light_latched = True
                self.red_light_clear_until = now + float(sem.get("red_light_clear_sec", 1.2))
                rule_str = f"LIGHT_RED ({dist:.2f}m < 2.2m) -> ACIL DURUS"

            elif cname == "light_green" or cid == 16:
                saw_green = True
                self.red_light_latched = False
                self.red_light_clear_until = 0.0
                rule_str = "LIGHT_GREEN -> DEVAM"

            # 3. sign_crosswalk veya zebra_crossing (< 2.5m): Hızı %40'a düşür
            elif (cname in ("sign_crosswalk", "zebra_crossing") or cid in (5, 13)) and dist < float(sem.get("crosswalk_slow_distance_m", 2.5)):
                self.crosswalk_slow_until = now + float(sem.get("crosswalk_slow_sec", 1.5))
                rule_str = f"{cname.upper()} ({dist:.2f}m < 2.5m) -> HIZ %40"

            # 4. sign_highway_entry: Maksimum hız limitini artır (throttle_max = 0.85)
            elif (cname == "sign_highway_entry" or cid == 8) and dist < float(sem.get("highway_entry_distance_m", 3.5)):
                self.throttle_max = float(sem.get("highway_entry_throttle", 0.85))
                rule_str = "SIGN_HIGHWAY_ENTRY -> THROTTLE_MAX=0.85"

            # 5. sign_highway_exit: Normal hız limitine dön (throttle_max = 0.50)
            elif (cname == "sign_highway_exit" or cid == 9) and dist < float(sem.get("highway_exit_distance_m", 3.5)):
                self.throttle_max = float(sem.get("highway_exit_throttle", 0.50))
                rule_str = "SIGN_HIGHWAY_EXIT -> THROTTLE_MAX=0.50"

            # 6. sign_priority: Kavşakta durmadan geçiş üstünlüğünü kullan
            elif (cname == "sign_priority" or cid == 7) and dist < float(sem.get("priority_distance_m", 3.2)):
                self.priority_until = now + float(sem.get("priority_hold_sec", 3.0))
                rule_str = "SIGN_PRIORITY -> GECIS USTUNLUGU"

            # 7. sign_parking: Uygun park boşluğu bulunduğunda park modunu tetikle
            elif (cname == "sign_parking" or cid == 6) and dist < float(sem.get("parking_distance_m", 3.0)) and now >= self.parking_cooldown_until:
                self.parking_search_active = True
                rule_str = "SIGN_PARKING -> PARK BOSLUGU ARANIYOR"

            # 8. sign_no_entry: Girilmez yönü kapatıp açık koridora yönel
            elif (cname == "sign_no_entry" or cid == 10) and dist < float(sem.get("no_entry_distance_m", 3.8)):
                self.no_entry_until = now + 2.0
                self.no_entry_sector = (det.theta_min - 0.18, det.theta_max + 0.18)
                rule_str = "SIGN_NO_ENTRY -> ACIK KORIDORA YONEL"

        if self.red_light_latched and not saw_red_close and not saw_green and now > self.red_light_clear_until:
            self.red_light_latched = False

        # Girilmez yönü (sign_no_entry) LiDAR koridorunda kapat
        if now < self.no_entry_until and proc_ranges is not None and angles is not None:
            ne_min, ne_max = self.no_entry_sector
            ne_mask = (angles >= ne_min) & (angles <= ne_max)
            proc_ranges[ne_mask] = 0.05

        # Park boşluğu kontrolü
        if self.parking_search_active and now >= self.parking_until:
            bay_open = True
            if proc_ranges is not None and angles is not None:
                right_mask = (angles >= -math.radians(75.0)) & (angles <= -math.radians(25.0))
                if np.any(right_mask):
                    bay_open = float(np.mean(proc_ranges[right_mask])) > float(sem.get("parking_bay_depth_m", 0.95))
            if bay_open:
                self.parking_search_active = False
                self.parking_until = now + float(sem.get("parking_hold_sec", 3.0))
                self.parking_cooldown_until = self.parking_until + float(sem.get("parking_cooldown_sec", 8.0))
                rule_str = "SIGN_PARKING -> PARK MODU AKTIF"

        is_stop_sign_hold = (now < self.stop_hold_until)
        is_emergency_ped_or_red = ped_emergency or self.red_light_latched
        speed_mult = float(sem.get("crosswalk_speed_multiplier", 0.40)) if (now < self.crosswalk_slow_until) else 1.0

        if is_stop_sign_hold:
            rule_str = f"SIGN_STOP DURUSU ({self.stop_hold_until - now:.1f}s / 3.0s)"
        elif is_emergency_ped_or_red and not rule_str:
            rule_str = "YAYA / KIRMIZI ISIK ACIL DURUS (THROTTLE=0.0)"

        return is_stop_sign_hold, is_emergency_ped_or_red, speed_mult, rule_str

    def compute_lidar_camera_control(
        self,
        ranges: np.ndarray,
        angle_min: float,
        angle_max: float,
        current_speed_mps: float,
        camera_frame_bgr: Optional[np.ndarray] = None,
        opponent_rel_xy: Optional[Tuple[float, float]] = None,
        dt: Optional[float] = None,
    ) -> ControlOutput:
        """
        2B LiDAR taraması ve opsiyonel RGB kamera görüntüsünü birleştirerek
        direksiyon (radyan / normalize) ve hız/gaz komutlarını üretir.
        """
        now = time.monotonic()
        if dt is None:
            dt = max(0.005, min(0.2, now - self.last_step_ts))
        self.last_step_ts = now

        # 1. Kamera Çift Kademeli (Cascade) 12/14 Sınıf YOLO Çıkarımı
        #    Asenkron modda LiDAR + BEV + kontrol döngüsü çıkarımı beklemez.
        detections: List[VisualDetection] = []
        detections_fresh = False
        if camera_frame_bgr is not None:
            if self._async_worker.enabled:
                self._async_worker.submit(camera_frame_bgr)
                latest = self._async_worker.latest()
                if latest is None and not self._async_primed:
                    latest = self._async_worker.wait_latest(0.35)
                    self._async_primed = True
                if latest is not None:
                    if id(latest) != self._last_async_result_id:
                        self._last_async_result_id = id(latest)
                        detections_fresh = True
                    detections = [replace(d) for d in latest]
                elif self._async_primed:
                    # Çıkarım bayatladı: güvenlik için eski tabela/ışık tespitlerini temizle
                    self.detection_tracker.reset()
                    self._last_tracked_detections = []
            else:
                detections = self.detector.infer(camera_frame_bgr)
                detections_fresh = True

        # 2. LiDAR Ön İşleme: inf/NaN temizliği + 5 noktalı hareketli ortalama filtresi
        num_rays = len(ranges)
        if num_rays < 10:
            return ControlOutput(
                steering_rad=0.0,
                steering_norm=0.0,
                target_speed_mps=0.0,
                throttle_norm=0.0,
                brake_norm=1.0,
                ttc_sec=0.0,
                min_front_dist_m=0.0,
                emergency_brake=True,
                in_recovery=False,
                status_text="LIDAR VERISI BEKLENIYOR",
                detections=detections,
            )

        angles = np.linspace(angle_min, angle_max, num_rays, dtype=np.float32)
        angle_inc = abs(angle_max - angle_min) / max(1, num_rays - 1)

        clean_ranges = np.array(ranges, dtype=np.float32)
        invalid_mask = ~np.isfinite(clean_ranges) | (clean_ranges <= 0.03)
        clean_ranges[invalid_mask] = self.max_lidar_range_m
        clean_ranges = np.clip(clean_ranges, 0.05, self.max_lidar_range_m)

        kernel = np.ones(5, dtype=np.float32) / 5.0
        proc_ranges = np.convolve(clean_ranges, kernel, mode="same")

        # 3. Kamera + LiDAR Açısal Füzyon
        dynamic_margin_scale = 1.0

        for det in detections:
            in_sector = (angles >= det.theta_min) & (angles <= det.theta_max)
            if np.any(in_sector) and det.cls_id not in (12, 13):
                sec_min = float(np.min(proc_ranges[in_sector]))
                if det.cls_id < 4 or sec_min <= det.est_dist_m + 1.2:
                    det.est_dist_m = round(sec_min, 2)

            if det.cls_id in (0, 1) and det.est_dist_m < 4.5:
                dynamic_margin_scale = max(dynamic_margin_scale, 1.35)

        # Zaman içi tespit takibi: aynı çıkarım sonucunu tekrar tekrar işleyip
        # hit sayacını şişirmemek için yalnızca yeni karelerde güncelle.
        if camera_frame_bgr is not None:
            if detections_fresh or self._last_tracked_detections is None:
                self._last_tracked_detections = self._apply_temporal_tracking(
                    detections, camera_frame_bgr
                )
            detections = [replace(d) for d in self._last_tracked_detections]

        # Semantik Tabela ve Trafik Işığı Kurallarını İşlet
        stop_sign_hold, ped_or_red_stop, speed_mult, sign_rule_str = self._evaluate_semantic_rules(
            now=now, detections=detections, proc_ranges=proc_ranges, angles=angles
        )

        # F1TENTH 1v1 rakip odometri füzyonu
        if opponent_rel_xy is not None:
            ox, oy = opponent_rel_xy
            opp_dist = math.hypot(ox, oy)
            if 0.2 < opp_dist < 5.0:
                opp_angle = math.atan2(oy, ox)
                opp_sector = np.abs(angles - opp_angle) < math.atan2(0.28, opp_dist)
                proc_ranges[opp_sector] = np.minimum(proc_ranges[opp_sector], opp_dist)
                dynamic_margin_scale = max(dynamic_margin_scale, 1.35)

        # 4. Takılma Kurtarma Durum Makinesi (Stuck Recovery State Machine)
        if self.recovery_remaining_sec > 0.0:
            self.recovery_remaining_sec -= dt
            rev_steer = self.recovery_steer_sign * (0.65 * self.max_steer_rad)
            return ControlOutput(
                steering_rad=rev_steer,
                steering_norm=float(np.clip(rev_steer / self.max_steer_rad, -1.0, 1.0)),
                target_speed_mps=-1.2,
                throttle_norm=-0.45,
                brake_norm=0.0,
                ttc_sec=9.9,
                min_front_dist_m=float(np.min(proc_ranges)),
                emergency_brake=False,
                in_recovery=True,
                status_text=f"KURTARMA (GERI MANEVRA): {self.recovery_remaining_sec:.1f}s",
                detections=detections,
            )

        is_intentionally_stopped = stop_sign_hold or ped_or_red_stop or (now < self.parking_until)
        if self.last_cmd_throttle > 0.20 and abs(current_speed_mps) < 0.05 and not is_intentionally_stopped:
            self.stall_Accum_sec += dt
            if self.stall_Accum_sec >= 2.0:
                self.stall_Accum_sec = 0.0
                self.recovery_remaining_sec = 1.2
                left_mean = float(np.mean(proc_ranges[angles > 0.15])) if np.any(angles > 0.15) else 1.0
                right_mean = float(np.mean(proc_ranges[angles < -0.15])) if np.any(angles < -0.15) else 1.0
                self.recovery_steer_sign = -1.0 if left_mean >= right_mean else 1.0
                rev_steer = self.recovery_steer_sign * (0.65 * self.max_steer_rad)
                return ControlOutput(
                    steering_rad=rev_steer,
                    steering_norm=float(np.clip(rev_steer / self.max_steer_rad, -1.0, 1.0)),
                    target_speed_mps=-1.2,
                    throttle_norm=-0.45,
                    brake_norm=0.0,
                    ttc_sec=9.9,
                    min_front_dist_m=float(np.min(proc_ranges)),
                    emergency_brake=False,
                    in_recovery=True,
                    status_text="TAKILMA TESPIT EDILDI -> GERI MANEVRA BASLADI",
                    detections=detections,
                )
        else:
            self.stall_Accum_sec = max(0.0, self.stall_Accum_sec - 1.5 * dt)

        # 5. Ön ±78° Sürüş Görüş Alanını (FOV) Filtrele
        fov_limit = math.radians(78.0)
        fov_mask = (angles >= -fov_limit) & (angles <= fov_limit)
        fov_indices = np.where(fov_mask)[0]
        fov_ranges = proc_ranges[fov_indices].copy()
        fov_angles = angles[fov_indices]
        n_fov = len(fov_ranges)

        effective_half_width = (0.5 * self.car_width_m + self.safety_margin_m) * dynamic_margin_scale

        # 6. Disparity Extender
        diffs = np.diff(fov_ranges)
        jump_indices = np.where(np.abs(diffs) > self.disparity_thresh_m)[0]
        for idx in jump_indices:
            if diffs[idx] > 0:
                r_near = max(0.15, float(fov_ranges[idx]))
                span_angle = math.atan2(effective_half_width, r_near)
                n_extend = max(1, int(math.ceil(span_angle / max(1e-4, angle_inc))))
                end_i = min(n_fov, idx + 1 + n_extend)
                fov_ranges[idx + 1 : end_i] = np.minimum(fov_ranges[idx + 1 : end_i], r_near)
            else:
                r_near = max(0.15, float(fov_ranges[idx + 1]))
                span_angle = math.atan2(effective_half_width, r_near)
                n_extend = max(1, int(math.ceil(span_angle / max(1e-4, angle_inc))))
                start_i = max(0, idx + 1 - n_extend)
                fov_ranges[start_i : idx + 1] = np.minimum(fov_ranges[start_i : idx + 1], r_near)

        # 7. Safety Bubble
        min_idx = int(np.argmin(fov_ranges))
        r_min = max(0.12, float(fov_ranges[min_idx]))
        bubble_ratio = min(0.95, effective_half_width / r_min)
        bubble_angle = math.asin(bubble_ratio)
        bubble_radius_rays = max(1, int(math.ceil(bubble_angle / max(1e-4, angle_inc))))

        b_start = max(0, min_idx - bubble_radius_rays)
        b_end = min(n_fov, min_idx + bubble_radius_rays + 1)
        masked_ranges = fov_ranges.copy()
        masked_ranges[b_start:b_end] = 0.0

        # 8. En İyi Boşluk (Max-Gap) Bulucu
        gap_threshold = 1.50
        open_mask = masked_ranges > gap_threshold
        if not np.any(open_mask):
            fallback_thresh = max(0.35, 0.60 * float(np.max(masked_ranges)))
            open_mask = masked_ranges >= fallback_thresh

        best_start, best_end = self._find_max_gap(open_mask, masked_ranges)
        gap_slice = masked_ranges[best_start : best_end + 1]

        passable_width_m = 1.8
        if len(gap_slice) > 0:
            gap_angles = fov_angles[best_start : best_end + 1]
            gap_depth = float(np.median(gap_slice))
            gap_span = abs(float(fov_angles[best_end] - fov_angles[best_start]))
            passable_width_m = 2.0 * gap_depth * math.tan(gap_span / 2.0)

            weighted_depths = gap_slice * (1.0 - 0.15 * (np.abs(gap_angles) / fov_limit))
            best_rel_idx = int(np.argmax(weighted_depths))
            best_point_idx = best_start + best_rel_idx
            gap_center_idx = (best_start + best_end) // 2

            best_point_angle = float(fov_angles[best_point_idx])
            gap_center_angle = float(fov_angles[gap_center_idx])
            raw_steer_rad = 0.60 * best_point_angle + 0.40 * gap_center_angle
        else:
            raw_steer_rad = float(fov_angles[int(np.argmax(fov_ranges))])

        # Yan Duvar Dengeleme ve Bariyer İtme Kuvveti (Map-Free Koridor Merkezleme)
        left_mask = (angles >= math.radians(20.0)) & (angles <= math.radians(65.0))
        right_mask = (angles >= -math.radians(65.0)) & (angles <= -math.radians(20.0))
        d_left = float(np.percentile(proc_ranges[left_mask], 20)) if np.any(left_mask) else 1.2
        d_right = float(np.percentile(proc_ranges[right_mask], 20)) if np.any(right_mask) else 1.2

        corridor_bias = 0.0
        if d_left < 0.70:
            corridor_bias -= math.radians(16.0) * ((0.70 - d_left) / 0.70)
        elif d_right < 0.70:
            corridor_bias += math.radians(16.0) * ((0.70 - d_right) / 0.70)
        else:
            corridor_w = d_left + d_right
            if corridor_w > 0.5:
                corridor_bias = math.radians(6.0) * ((d_left - d_right) / corridor_w)

        raw_steer_rad += corridor_bias

        # Pistte duba (traffic_cone) olmadığında Kuşbakışı BEV Beyaz Şerit Takipçisi desteği
        cone_detected = any(d.cls_id == 2 for d in detections)
        if not cone_detected and camera_frame_bgr is not None and r_min > 1.8:
            bev_res = self.bev_tracker.process_frame(camera_frame_bgr, max_steer_rad=self.max_steer_rad)
            if bev_res["valid"]:
                raw_steer_rad = 0.35 * bev_res["steer_rad"] + 0.65 * raw_steer_rad

        steer_rad = float(np.clip(0.75 * raw_steer_rad + 0.25 * self.prev_steer_rad, -self.max_steer_rad, self.max_steer_rad))
        self.prev_steer_rad = steer_rad
        steer_norm = float(np.clip(steer_rad / self.max_steer_rad, -1.0, 1.0))

        # 9. Yönelinen Seyir Koridoru Boyunca Dinamik TTC ve Acil Fren Analizi
        corridor_half = math.radians(11.0)
        corridor_mask = (angles >= steer_rad - corridor_half) & (angles <= steer_rad + corridor_half)
        corridor_ranges = proc_ranges[corridor_mask]
        d_corridor = float(np.percentile(corridor_ranges, 20)) if len(corridor_ranges) > 0 else r_min
        d_min_corridor = float(np.min(corridor_ranges)) if len(corridor_ranges) > 0 else r_min

        v_eff = max(0.10, abs(current_speed_mps))
        ttc_sec = d_min_corridor / v_eff

        # Acil frenleme: SADECE yönelinen koridor tıkalıysa ve doğrudan çarpışma rotasındaysa devreye girer
        is_emergency = False
        if ped_or_red_stop:
            is_emergency = True
        elif ttc_sec < self.ttc_brake_sec and d_min_corridor < 0.80 and current_speed_mps > 0.4:
            if passable_width_m < 0.65:
                is_emergency = True

        if ped_or_red_stop or stop_sign_hold:
            self.last_cmd_throttle = 0.0
            return ControlOutput(
                steering_rad=steer_rad,
                steering_norm=steer_norm,
                target_speed_mps=0.0,
                throttle_norm=0.0,
                brake_norm=0.95,
                ttc_sec=round(ttc_sec, 2),
                min_front_dist_m=round(d_min_corridor, 2),
                emergency_brake=ped_or_red_stop,
                in_recovery=False,
                status_text=sign_rule_str or "YOLO TABELA / YAYA / KIRMIZI ISIK -> DURUS (THROTTLE=0.0)",
                detections=detections,
            )

        if now < self.parking_until:
            self.last_cmd_throttle = 0.0
            return ControlOutput(
                steering_rad=0.0,
                steering_norm=0.0,
                target_speed_mps=0.0,
                throttle_norm=0.0,
                brake_norm=0.8,
                ttc_sec=round(ttc_sec, 2),
                min_front_dist_m=round(d_min_corridor, 2),
                emergency_brake=False,
                in_recovery=False,
                status_text="SIGN_PARKING -> PARK MODU AKTIF",
                detections=detections,
            )

        if is_emergency:
            self.last_cmd_throttle = -1.0
            return ControlOutput(
                steering_rad=steer_rad,
                steering_norm=steer_norm,
                target_speed_mps=0.0,
                throttle_norm=-1.0,
                brake_norm=1.0,
                ttc_sec=round(ttc_sec, 2),
                min_front_dist_m=round(d_min_corridor, 2),
                emergency_brake=True,
                in_recovery=False,
                status_text=f"TTC ACIL FREN ({ttc_sec:.2f}s < {self.ttc_brake_sec:.2f}s, KORIDOR {d_min_corridor:.2f}m)",
                detections=detections,
            )

        # Dinamik Üstel Hız Formülü + Semantik Hız Çarpanları (crosswalk %40, highway throttle_max 0.85 / 0.50)
        dist_factor = min(1.0, max(0.20, d_corridor / self.d_lookahead_m))
        steer_factor = math.exp(-self.k_steer * abs(steer_rad))
        effective_vmax = self.v_max_mps * (self.throttle_max / 0.50)

        # Geniş bir kaçış koridoru varsa (passable_width_m >= 0.80m), gereksiz fren yapma, akıcı geçiş sağla
        if passable_width_m >= 0.80 and d_corridor > 1.2:
            dist_factor = max(dist_factor, 0.75)

        v_target = (self.v_min_mps + (effective_vmax - self.v_min_mps) * steer_factor * dist_factor) * speed_mult
        v_target = float(np.clip(v_target, 0.0, effective_vmax))

        speed_err = v_target - current_speed_mps
        raw_throttle = ((v_target / max(1.0, effective_vmax)) * self.throttle_max + 0.18 * speed_err) * speed_mult
        throttle_norm = float(np.clip(raw_throttle, 0.10 * speed_mult, self.throttle_max))
        self.last_cmd_throttle = throttle_norm

        status_msg = sign_rule_str if sign_rule_str else f"FTG + CASCADE YOLO (T_MAX={self.throttle_max:.2f})"
        if dynamic_margin_scale > 1.0 and not sign_rule_str:
            status_msg = f"YOLO ENGEL SOLLAMA (GENISLIK={passable_width_m:.2f}m)"

        return ControlOutput(
            steering_rad=round(steer_rad, 4),
            steering_norm=round(steer_norm, 4),
            target_speed_mps=round(v_target, 3),
            throttle_norm=round(throttle_norm, 4),
            brake_norm=0.0,
            ttc_sec=round(min(99.9, ttc_sec), 2),
            min_front_dist_m=round(d_min_corridor, 2),
            emergency_brake=False,
            in_recovery=False,
            status_text=status_msg,
            detections=detections,
        )

    def _extract_donkey_lane_vision(self, frame_bgr: np.ndarray, speed: float) -> Tuple[float, float, float]:
        """
        BevWhiteLineTracker (BEV IPM + HLS Beyaz/Sarı + Sobel + 9 Kayan Pencere + 2. Derece Polinom + Tek Çizgi Kurtarma)
        ve çok-satırlı ufuk eğimi analizi ile haritasız şerit takibi yapar.
        Döndürür: (base_steer, turn_severity, confidence)
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return 0.0, 0.0, 0.0

        # 1. Öncelikle BevWhiteLineTracker (BEV IPM + 9 Sliding Window + np.polyfit) çalıştır
        bev_res = self.bev_tracker.process_frame(frame_bgr, max_steer_rad=self.max_steer_rad)

        h, w, _ = frame_bgr.shape
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        white = (gray > 185)
        yellow = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] > 65) & (hsv[:, :, 2] > 75)
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        contrast = (np.abs(sobel_x) > 30) & (gray > 130)
        lines_mask = (white | yellow | contrast)

        y_bot = min(h - 5, int(h * 0.92))
        y_top = max(10, int(h * 0.48))
        step = max(2, (y_bot - y_top) // 13)
        rows = list(range(y_bot, y_top, -step))
        left_pts = {}
        right_pts = {}

        for y in rows:
            w_nom = (w * 0.44) + (w * 0.46) * ((y - y_top) / max(1.0, float(y_bot - y_top)))
            row_pts = np.where(lines_mask[y, :])[0]
            if len(row_pts) == 0:
                continue

            clusters = []
            curr = [row_pts[0]]
            for pt in row_pts[1:]:
                if pt - curr[-1] <= 4:
                    curr.append(pt)
                else:
                    clusters.append(curr)
                    curr = [pt]
            clusters.append(curr)
            centers = [float(np.mean(c)) for c in clusters if len(c) >= 2]
            if not centers:
                continue

            for c in centers:
                prev_y = y + step
                match_l = prev_y in left_pts and abs(c - left_pts[prev_y]) < (w * 0.12)
                match_r = prev_y in right_pts and abs(c - right_pts[prev_y]) < (w * 0.12)

                if match_l:
                    left_pts[y] = c
                elif match_r:
                    right_pts[y] = c
                else:
                    if c < (w / 2.0) and y not in left_pts:
                        left_pts[y] = c
                    elif c >= (w / 2.0) and y not in right_pts:
                        right_pts[y] = c

        center_pts = []
        for y in rows:
            w_nom = (w * 0.44) + (w * 0.46) * ((y - y_top) / max(1.0, float(y_bot - y_top)))
            has_l = y in left_pts
            has_r = y in right_pts
            if has_l and has_r:
                xc = (left_pts[y] + right_pts[y]) / 2.0
            elif has_l:
                xc = left_pts[y] + (w_nom / 2.0)
            elif has_r:
                xc = right_pts[y] - (w_nom / 2.0)
            else:
                continue
            center_pts.append((y, xc))

        if len(center_pts) < 2:
            if bev_res["valid"]:
                bev_steer_norm = float(np.clip(-bev_res["steer_rad"] / self.max_steer_rad, -1.0, 1.0))
                return bev_steer_norm, abs(bev_steer_norm) * 35.0, 0.85
            return 0.0, 0.0, 0.0

        near_y, near_x = center_pts[0]
        far_y, far_x = center_pts[-1]

        half_w = w / 2.0
        e_lat = (near_x - half_w) / half_w
        dx = far_x - near_x
        dy = near_y - far_y
        heading_deg = math.degrees(math.atan2(dx, dy)) if dy > 0 else 0.0

        turn_sev = abs(heading_deg) + abs(e_lat) * 20.0
        e_term = e_lat if abs(e_lat) > 0.035 else 0.0
        v_eff = max(0.8, abs(speed))

        k_heading = 0.92 if turn_sev > 30.0 else 0.82
        k_lat = 0.38 / (1.0 + 0.10 * v_eff)

        raw_steer = k_heading * (heading_deg / 34.0) + k_lat * e_term
        if bev_res["valid"]:
            bev_steer_norm = float(np.clip(-bev_res["steer_rad"] / self.max_steer_rad, -1.0, 1.0))
            raw_steer = 0.70 * raw_steer + 0.30 * bev_steer_norm

        base_steer = float(np.clip(raw_steer, -1.0, 1.0))
        return base_steer, turn_sev, 1.0

    def compute_donkey_control(
        self,
        frame_bgr: np.ndarray,
        current_speed: float = 0.0,
        cte: float = 0.0,
        lidar_ranges: Optional[List[float]] = None,
        hit_obstacle: str = "none",
    ) -> ControlOutput:
        """
        MOD 3 (DonkeyCar Virtual Race League / SDSandbox TCP 9091) için:
        - Harita / Waypoint OLMADAN, Saf Bilgisayarlı Görü (BEV IPM + HLS/Sobel) ve LiDAR ile tam otonom sürüş.
        - Çift Kademeli 12/14 Sınıf YOLO11 ve Semantik Tabela Durum Makinesi.
        """
        now = time.monotonic()
        dt = max(0.01, min(0.2, now - self.last_step_ts))
        self.last_step_ts = now

        detections = self.detector.infer(frame_bgr) if frame_bgr is not None else []
        stop_sign_hold, ped_or_red_stop, speed_mult, sign_rule_str = self._evaluate_semantic_rules(
            now=now, detections=detections
        )

        if ped_or_red_stop or stop_sign_hold:
            self.last_cmd_throttle = 0.0
            return ControlOutput(
                steering_rad=0.0,
                steering_norm=0.0,
                target_speed_mps=0.0,
                throttle_norm=0.0,
                brake_norm=1.0,
                ttc_sec=1.0,
                min_front_dist_m=1.0,
                emergency_brake=ped_or_red_stop,
                in_recovery=False,
                status_text=sign_rule_str or "DONKEY TABELA/YAYA DURUS (THROTTLE=0.0)",
                detections=detections,
            )

        if self.recovery_remaining_sec > 0.0:
            self.recovery_remaining_sec -= dt
            return ControlOutput(
                steering_rad=-0.30 * self.recovery_steer_sign,
                steering_norm=0.65 * self.recovery_steer_sign,
                target_speed_mps=-1.0,
                throttle_norm=-0.45,
                brake_norm=0.0,
                ttc_sec=5.0,
                min_front_dist_m=1.0,
                emergency_brake=False,
                in_recovery=True,
                status_text="DONKEY KURTARMA (GERI MANEVRA)",
                detections=detections,
            )

        if (hit_obstacle and hit_obstacle != "none") or (self.last_cmd_throttle > 0.15 and abs(current_speed) < 0.04):
            self.stall_Accum_sec += dt
            if self.stall_Accum_sec >= 1.2 or (hit_obstacle and hit_obstacle != "none"):
                self.stall_Accum_sec = 0.0
                self.recovery_remaining_sec = 1.0
                self.recovery_steer_sign = 1.0 if cte >= 0 else -1.0
                return ControlOutput(
                    steering_rad=-0.30 * self.recovery_steer_sign,
                    steering_norm=0.65 * self.recovery_steer_sign,
                    target_speed_mps=-1.0,
                    throttle_norm=-0.45,
                    brake_norm=0.0,
                    ttc_sec=5.0,
                    min_front_dist_m=0.5,
                    emergency_brake=False,
                    in_recovery=True,
                    status_text="DONKEY CARPISMA/TAKILMA KURTARMA",
                    detections=detections,
                )
        else:
            self.stall_Accum_sec = max(0.0, self.stall_Accum_sec - 1.5 * dt)

        vis_steer, vis_turn_sev, vis_conf = self._extract_donkey_lane_vision(frame_bgr, current_speed)
        if vis_conf > 0.5:
            base_steer = vis_steer
            turn_severity = vis_turn_sev
            status_nav = "BEV + SAF GORU OTONOM"
        else:
            base_steer = -0.35 * float(np.clip(cte, -2.5, 2.5))
            turn_severity = abs(base_steer) * 28.0
            status_nav = "YEDEK CTE DENGELEME"

        lidar_steer_donkey = 0.0
        lidar_weight = 0.0
        min_lidar_front = 12.0
        if lidar_ranges and len(lidar_ranges) >= 18:
            l_arr = np.array(lidar_ranges, dtype=np.float32)
            l_arr = np.where(np.isfinite(l_arr) & (l_arr > 0.05), l_arr, 12.0)
            mid = len(l_arr) // 2
            span = max(3, len(l_arr) // 9)
            min_lidar_front = float(np.min(l_arr[max(0, mid - span) : min(len(l_arr), mid + span + 1)]))
            min_side_dist = float(np.min(l_arr))
            right_mean = float(np.mean(l_arr[:mid]))
            left_mean = float(np.mean(l_arr[mid:]))
            if min_side_dist < 1.6:
                lidar_steer_donkey = float(np.clip((right_mean - left_mean) / max(0.8, right_mean + left_mean) * 2.2, -1.0, 1.0))
                lidar_weight = 0.40 if min_side_dist < 1.1 else 0.22

        avoid_steer = 0.0
        min_est_dist = min_lidar_front
        for det in detections:
            if det.cls_id not in (12, 13):
                min_est_dist = min(min_est_dist, det.est_dist_m)
            if det.cls_id in (0, 1, 2, 10) and det.est_dist_m < 4.5:
                repel_mag = max(0.20, min(0.90, (4.5 - det.est_dist_m) / 3.8))
                if det.cls_id in (0, 10):
                    repel_mag *= 1.30
                if det.theta_center >= 0:
                    avoid_steer += repel_mag
                else:
                    avoid_steer -= repel_mag

        combined_steer = (1.0 - lidar_weight) * base_steer + lidar_weight * lidar_steer_donkey + avoid_steer
        raw_donkey_steer = float(np.clip(combined_steer, -1.0, 1.0))

        smooth_factor = 0.60 if abs(raw_donkey_steer) > 0.35 else 0.40
        donkey_steer = smooth_factor * raw_donkey_steer + (1.0 - smooth_factor) * self.prev_steer_rad
        self.prev_steer_rad = donkey_steer

        ttc_sec = min_est_dist / max(0.1, abs(current_speed))
        if ttc_sec < self.ttc_brake_sec and min_est_dist < 1.1:
            self.last_cmd_throttle = 0.0
            return ControlOutput(
                steering_rad=-donkey_steer * self.max_steer_rad,
                steering_norm=round(donkey_steer, 4),
                target_speed_mps=0.0,
                throttle_norm=0.0,
                brake_norm=1.0,
                ttc_sec=round(ttc_sec, 2),
                min_front_dist_m=round(min_est_dist, 2),
                emergency_brake=True,
                in_recovery=False,
                status_text="DONKEY TTC ACIL FREN",
                detections=detections,
            )

        highway_scale = self.throttle_max / 0.50
        target_spd = (1.35 + (2.85 - 1.35) * math.exp(-0.060 * turn_severity)) * highway_scale * speed_mult
        speed_err = target_spd - current_speed

        if speed_err < -0.20:
            throttle = 0.05
            brake = min(0.60, abs(speed_err) * 0.45)
        else:
            throttle = float(np.clip((0.18 + 0.16 * speed_err) * speed_mult, 0.10, min(self.throttle_max, 0.85)))
            brake = 0.0

        self.last_cmd_throttle = throttle

        return ControlOutput(
            steering_rad=round(-donkey_steer * self.max_steer_rad, 4),
            steering_norm=round(donkey_steer, 4),
            target_speed_mps=round(target_spd, 2),
            throttle_norm=round(throttle, 4),
            brake_norm=round(brake, 2),
            ttc_sec=round(min(99.9, ttc_sec), 2),
            min_front_dist_m=round(min_est_dist, 2),
            emergency_brake=False,
            in_recovery=False,
            status_text=sign_rule_str or f"{status_nav} | V: {turn_severity:.0f}d | HEDEF: {target_spd:.1f}m/s",
            detections=detections,
        )

    @staticmethod
    def _find_max_gap(open_mask: np.ndarray, ranges: np.ndarray) -> Tuple[int, int]:
        """En geniş ve ortalama derinliği en yüksek açık koridorun (start_idx, end_idx) aralığını döndürür."""
        best_start = 0
        best_end = len(open_mask) - 1
        best_score = -1.0

        cur_start = None
        for i, is_open in enumerate(open_mask):
            if is_open and cur_start is None:
                cur_start = i
            elif not is_open and cur_start is not None:
                length = i - cur_start
                mean_depth = float(np.mean(ranges[cur_start:i]))
                score = length * (0.6 + 0.4 * mean_depth)
                if score > best_score:
                    best_score = score
                    best_start = cur_start
                    best_end = i - 1
                cur_start = None

        if cur_start is not None:
            length = len(open_mask) - cur_start
            mean_depth = float(np.mean(ranges[cur_start:]))
            score = length * (0.6 + 0.4 * mean_depth)
            if score > best_score:
                best_start = cur_start
                best_end = len(open_mask) - 1

        return best_start, best_end


class LiveRaceSpectatorViewer:
    """
    Yarışı canlı izlemek için Pygame tabanlı Çift Ekran (1280x640) Canlı Yayın Penceresi:
    - SOL EKRAN (640x640): Araç üstü birinci şahıs kamera + canlı Cascade YOLO11 kutuları + açı/mesafe etiketleri
    - SAĞ EKRAN (640x640): Canlı 2B LiDAR Polar Radar + FTG Hedef Yön Vektörü + RTX 4060 GPU & Hız Telemetrisi
    """

    def __init__(self, title: str = "Online Otonom Yaris Canli Yayin Ekrani"):
        self.enabled = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        self.screen = None
        self.title = title
        self._init_done = False

    def _ensure_init(self) -> bool:
        if not self.enabled:
            return False
        if self._init_done:
            return self.screen is not None
        self._init_done = True
        try:
            import pygame

            pygame.init()
            self.screen = pygame.display.set_mode((1280, 640))
            pygame.display.set_caption(f"{self.title}  |  Cikis: ESC veya Q")
            return True
        except Exception:
            self.enabled = False
            self.screen = None
            return False

    def render(
        self,
        frame_bgr: Optional[np.ndarray],
        ctrl: ControlOutput,
        mode_name: str,
        speed_mps: float,
        infer_ms: float,
        lidar_ranges: Optional[np.ndarray] = None,
        cte_m: float = 0.0,
    ) -> bool:
        """Pencereyi günceller. Kullanıcı Q veya ESC'ye basarsa False döndürür."""
        if not self._ensure_init():
            return True

        import pygame

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return False
            if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_ESCAPE, pygame.K_q):
                return False

        canvas = np.zeros((640, 1280, 3), dtype=np.uint8)
        canvas[:, :] = (18, 22, 32)

        if frame_bgr is not None and frame_bgr.size > 0:
            cam_view = cv2.resize(frame_bgr, (640, 640), interpolation=cv2.INTER_LINEAR)
            sx = 640.0 / float(frame_bgr.shape[1])
            sy = 640.0 / float(frame_bgr.shape[0])
        else:
            cam_view = np.full((640, 640, 3), (28, 32, 44), dtype=np.uint8)
            sx, sy = 1.0, 1.0

        for det in ctrl.detections:
            x1, y1 = int(det.x1 * sx), int(det.y1 * sy)
            x2, y2 = int(det.x2 * sx), int(det.y2 * sy)
            col = CLASS_COLORS.get(det.cls_id, (0, 255, 255))
            cv2.rectangle(cam_view, (x1, y1), (x2, y2), col, 2)
            lbl = f"{det.cls_name} {int(det.conf * 100)}% | {det.est_dist_m:.1f}m ({math.degrees(det.theta_center):+.0f}d)"
            cv2.rectangle(cam_view, (x1, max(0, y1 - 22)), (min(638, x1 + 260), y1), col, -1)
            cv2.putText(cam_view, lbl, (x1 + 4, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (10, 12, 18), 1, cv2.LINE_AA)

        cv2.rectangle(cam_view, (0, 0), (640, 38), (12, 16, 26), -1)
        cv2.putText(
            cam_view,
            f"SOL: CANLI KAMERA (640x640) + CASCADE YOLO11 GPU ({infer_ms:.1f} ms)",
            (12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (80, 240, 160),
            1,
            cv2.LINE_AA,
        )
        canvas[:, :640] = cam_view

        right = canvas[:, 640:]
        cv2.rectangle(right, (0, 0), (640, 38), (12, 16, 26), -1)
        cv2.putText(
            right,
            f"SAG: 2B LIDAR POLAR RADAR & FTG ROTA | MOD: {mode_name.upper()}",
            (12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 200, 60),
            1,
            cv2.LINE_AA,
        )

        rcx, rcy = 320, 390
        max_r_px = 260
        for ring_m in (2, 4, 6, 8, 10):
            rad_px = int((ring_m / 10.0) * max_r_px)
            cv2.circle(right, (rcx, rcy), rad_px, (42, 52, 70), 1, cv2.LINE_AA)
            cv2.putText(right, f"{ring_m}m", (rcx + 6, rcy - rad_px + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 130, 155), 1)

        if lidar_ranges is not None and len(lidar_ranges) >= 10:
            n_rays = len(lidar_ranges)
            angles = np.linspace(-math.radians(90.0), math.radians(90.0), n_rays)
            for r_val, ang in zip(lidar_ranges, angles):
                d_clamped = min(10.0, max(0.1, float(r_val)))
                px = int(rcx - math.sin(ang) * (d_clamped / 10.0) * max_r_px)
                py = int(rcy - math.cos(ang) * (d_clamped / 10.0) * max_r_px)
                ray_col = (50, 70, 240) if d_clamped < 1.6 else (70, 190, 90)
                cv2.line(right, (rcx, rcy), (px, py), (32, 60, 48), 1)
                cv2.circle(right, (px, py), 2, ray_col, -1)

        cv2.rectangle(right, (rcx - 12, rcy - 20), (rcx + 12, rcy + 20), (255, 190, 40), -1)
        vec_len = 165
        vx = int(rcx - math.sin(ctrl.steering_rad * 1.8) * vec_len)
        vy = int(rcy - math.cos(ctrl.steering_rad * 1.8) * vec_len)
        cv2.arrowedLine(right, (rcx, rcy), (vx, vy), (255, 220, 0), 3, tipLength=0.15)

        cv2.rectangle(right, (16, 445), (624, 624), (12, 16, 24), -1)
        cv2.rectangle(right, (16, 445), (624, 624), (55, 75, 105), 1)

        lines = [
            f"ANLIK HIZ      : {speed_mps:.2f} m/s ({speed_mps * 3.6:.1f} km/h)  |  HEDEF: {ctrl.target_speed_mps:.2f} m/s",
            f"DIREKSIYON     : {math.degrees(ctrl.steering_rad):+.1f} deg ({ctrl.steering_rad:+.3f} rad | Norm: {ctrl.steering_norm:+.2f})",
            f"GAZ / FREN     : Throttle: {ctrl.throttle_norm:+.2f}  |  Brake: {ctrl.brake_norm:.2f}  |  CTE: {cte_m:+.2f} m",
            f"ENGEL & TTC    : En Yakin: {ctrl.min_front_dist_m:.2f} m  |  TTC: {ctrl.ttc_sec:.2f} sn",
            f"DURUM          : {ctrl.status_text}",
        ]
        for idx, text in enumerate(lines):
            col = (70, 90, 255) if (idx == 4 and (ctrl.emergency_brake or ctrl.in_recovery)) else (225, 235, 245)
            cv2.putText(right, text, (28, 475 + idx * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        self.screen.blit(surf, (0, 0))
        pygame.display.flip()
        return True

    def close(self) -> None:
        if self.screen is not None:
            try:
                import pygame

                pygame.quit()
            except Exception:
                pass
            self.screen = None


if __name__ == "__main__":
    brain = CoreRacingBrain(model_path="models/best_detector.onnx", cls_model_path="models/best_sign_cls.onnx")
    synth_lidar = np.full(270, 6.0, dtype=np.float32)
    synth_lidar[120:145] = 1.4
    synth_img = np.zeros((640, 640, 3), dtype=np.uint8)
    out = brain.compute_lidar_camera_control(
        ranges=synth_lidar,
        angle_min=-math.radians(135.0),
        angle_max=math.radians(135.0),
        current_speed_mps=2.5,
        camera_frame_bgr=synth_img,
    )
    print(
        f"[Self-Test OK] Steer: {out.steering_rad:+.3f} rad ({out.steering_norm:+.2f}) | "
        f"Speed: {out.target_speed_mps:.2f} m/s | Throttle: {out.throttle_norm:.2f} | "
        f"TTC: {out.ttc_sec:.2f}s | Status: {out.status_text}"
    )
