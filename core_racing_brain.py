#!/usr/bin/env python3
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
import math
import time
import threading
from collections import deque
from dataclasses import replace
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import cv2

from config import (
    configure_windows_console_utf8,
    get_preferred_onnx_providers,
    has_gui_display,
    load_config,
)
from perception_tracker import (
    AsyncInferenceWorker,
    TemporalDetectionTracker,
    _bbox_iou,
    _classes_compatible,
    _inspect_traffic_light_hsv_details,
    letterbox_bgr,
    preload_nvidia_cuda_libs,
    resolve_stage2_classification,
    run_stage1_yolo_onnx,
)
from control_modules.four_state_dare_lqr import FourStateDARELQRController
from core.fault_and_delay import ObservationDelayCompensator
from core.types import ControlOutput, VisualDetection
from fusion_and_controller import (
    TARGET_CLASSES,
    NAME_TO_CLS_ID,
    DEFAULT_STAGE2_NAMES,
    CLASS_COLORS,
    BevWhiteLineTracker,
    _parse_model_names,
)

# 1:10 ölçekli nesne sınıflarının gerçekçi fiziksel yükseklikleri (metre)
CLASS_REF_HEIGHT_M: Dict[int, float] = {
    0: 0.22,   # rc_car
    1: 0.30,   # box_obstacle
    2: 0.26,   # traffic_cone
    3: 0.42,   # pedestrian
    4: 0.36,   # sign_stop
    5: 0.36,   # sign_crosswalk
    6: 0.36,   # sign_parking
    7: 0.36,   # sign_priority
    8: 0.36,   # sign_highway_entry
    9: 0.36,   # sign_highway_exit
    10: 0.36,  # sign_no_entry
    11: 0.52,  # traffic_light
    14: 0.52,  # light_red
    15: 0.52,  # light_yellow
    16: 0.52,  # light_green
}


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
        skip_warmup: bool = False,
    ):
        cfg = load_config() if cfg is None else cfg
        model_cfg = cfg.get("models", {})
        cam_cfg = cfg.get("camera", {})
        self.conf_thresh = float(model_cfg.get("confidence_threshold", 0.35) if conf_thresh is None else conf_thresh)
        self.iou_thresh = float(model_cfg.get("iou_threshold", 0.45) if iou_thresh is None else iou_thresh)
        cfg_hfov_deg = float(cam_cfg.get("hfov_deg", 87.0))
        self.hfov_deg = cfg_hfov_deg if hfov_deg is None else float(hfov_deg)
        self.cam_width = int(cam_cfg.get("width", 640))
        self.cam_height = int(cam_cfg.get("height", 640))
        hfov_matches_cfg = (hfov_deg is None) or math.isclose(self.hfov_deg, cfg_hfov_deg, rel_tol=1e-6)
        self.cam_fx = (
            float(cam_cfg.get("fx") or ((self.cam_width / 2.0) / math.tan(math.radians(self.hfov_deg / 2.0))))
            if hfov_matches_cfg
            else (self.cam_width / 2.0) / math.tan(math.radians(self.hfov_deg / 2.0))
        )
        self.cam_cx = float(cam_cfg.get("cx", self.cam_width / 2.0))
        model_path = model_path or model_cfg.get("detector", "models/best_detector.onnx")
        cls_model_path = cls_model_path or model_cfg.get("classifier", "models/best_sign_cls.onnx")
        self.skip_warmup = bool(skip_warmup)

        self.onnx_session = None
        self.pt_model = None
        self.input_name = ""
        self.output_name = ""
        self.input_hw = (768, 768)
        self.stage1_names: Dict[int, str] = dict(TARGET_CLASSES)

        self._infer_lock = threading.Lock()
        self._io_binding = None
        self._io_input_ortval = None
        self._io_output_ortval = None
        self._cuda_graph_enabled = False
        self._use_iobinding = False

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

    def get_intrinsics(self, img_w: int, img_h: int) -> Tuple[float, float]:
        """Görüntü çözünürlüğü config.yaml ile eşleşiyorsa kalibreli (fx, cx) döndürür."""
        if img_w == self.cam_width and img_h == self.cam_height:
            return self.cam_fx, self.cam_cx
        fx = (img_w / 2.0) / math.tan(math.radians(self.hfov_deg / 2.0))
        return fx, img_w / 2.0

    @staticmethod
    def estimate_pinhole_distance(cls_id: int, box_h: float, fx: float) -> float:
        """Sınıf-bilinçli iğne deliği (pinhole) monoküler mesafe tahmini (metre)."""
        ref_h_m = CLASS_REF_HEIGHT_M.get(int(cls_id), 0.36)
        return max(0.35, min(12.0, (ref_h_m * float(fx)) / max(8.0, float(box_h))))

    @staticmethod
    def _has_cuda_provider(providers: List[Any]) -> bool:
        for p in providers:
            name = p[0] if isinstance(p, (tuple, list)) and p else p
            if name == "CUDAExecutionProvider":
                return True
        return False

    @staticmethod
    def _with_cuda_graph_providers(providers: List[Any]) -> List[Any]:
        out: List[Any] = []
        for p in providers:
            if isinstance(p, (tuple, list)) and p:
                name = p[0]
                opts = dict(p[1]) if len(p) > 1 and isinstance(p[1], dict) else {}
                if name == "CUDAExecutionProvider":
                    opts.setdefault("cudnn_conv_algo_search", "HEURISTIC")
                    opts.setdefault("do_copy_in_default_stream", "1")
                    opts["enable_cuda_graph"] = "1"
                out.append((name, opts) if opts else name)
            elif p == "CUDAExecutionProvider":
                out.append(
                    (
                        "CUDAExecutionProvider",
                        {
                            "enable_cuda_graph": "1",
                            "cudnn_conv_algo_search": "HEURISTIC",
                            "do_copy_in_default_stream": "1",
                        },
                    )
                )
            else:
                out.append(p)
        return out

    def _init_persistent_iobinding(self, ort_mod: Any, session: Any, device: str = "cuda") -> bool:
        """Bind persistent input/output OrtValues for zero-alloc IOBinding (and CUDA Graph) execution."""
        inp_meta = session.get_inputs()[0]
        out_meta = session.get_outputs()[0]
        out_shape = out_meta.shape
        if not out_shape or not all(isinstance(d, int) and d > 0 for d in out_shape):
            return False

        in_dummy = np.zeros((1, 3, self.input_hw[0], self.input_hw[1]), dtype=np.float32)
        out_dummy = np.zeros(tuple(int(d) for d in out_shape), dtype=np.float32)
        in_ov = ort_mod.OrtValue.ortvalue_from_numpy(in_dummy, device, 0)
        out_ov = ort_mod.OrtValue.ortvalue_from_numpy(out_dummy, device, 0)
        io_binding = session.io_binding()
        io_binding.bind_ortvalue_input(inp_meta.name, in_ov)
        io_binding.bind_ortvalue_output(out_meta.name, out_ov)

        self._io_input_ortval = in_ov
        self._io_output_ortval = out_ov
        self._io_binding = io_binding
        self._use_iobinding = True
        return True

    def _load_model(self) -> None:
        if not os.path.isfile(self.model_path):
            print(f"[CoreRacingBrain] Uyarı: '{self.model_path}' bulunamadı. Yalnızca LiDAR/BEV Füzyonu çalışacak.")
            return

        preload_nvidia_cuda_libs()
        ort_mod = None
        providers: List[Any] = ["CPUExecutionProvider"]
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
            providers = get_preferred_onnx_providers(ort)
        except Exception:
            ort_mod = None

        # 1. Kademe ONNX Yükleme (CUDA Graph + kalıcı IOBinding, güvenli geri dönüşlü)
        if self.model_path.lower().endswith(".onnx") and ort_mod is not None:
            try:
                loaded_ok = False
                if self._has_cuda_provider(providers):
                    try:
                        cg_providers = self._with_cuda_graph_providers(providers)
                        cg_sess = ort_mod.InferenceSession(
                            self.model_path, sess_options=sess_opts, providers=cg_providers
                        )
                        active_cg = cg_sess.get_providers()
                        if active_cg and active_cg[0] == "CUDAExecutionProvider":
                            inp_meta = cg_sess.get_inputs()[0]
                            self.input_name = inp_meta.name
                            self.output_name = cg_sess.get_outputs()[0].name
                            shape = inp_meta.shape
                            if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                                self.input_hw = (int(shape[2]), int(shape[3]))
                            if self._init_persistent_iobinding(ort_mod, cg_sess, device="cuda"):
                                # CUDA Graph etkin oturumda asla session.run() çağrılmaz; yalnızca run_with_iobinding kullanılır
                                if not self.skip_warmup:
                                    for _ in range(2):
                                        cg_sess.run_with_iobinding(self._io_binding)
                                    t0 = time.perf_counter()
                                    for _ in range(2):
                                        cg_sess.run_with_iobinding(self._io_binding)
                                    self.last_infer_ms = round(((time.perf_counter() - t0) / 2.0) * 1000.0, 2)
                                else:
                                    cg_sess.run_with_iobinding(self._io_binding)
                                self.onnx_session = cg_sess
                                self._cuda_graph_enabled = True
                                self.active_provider = "CUDAExecutionProvider"
                                loaded_ok = True
                    except Exception:
                        self._io_binding = None
                        self._io_input_ortval = None
                        self._io_output_ortval = None
                        self._use_iobinding = False
                        self._cuda_graph_enabled = False

                if not loaded_ok:
                    self.onnx_session = ort_mod.InferenceSession(
                        self.model_path, sess_options=sess_opts, providers=providers
                    )
                    inp_meta = self.onnx_session.get_inputs()[0]
                    self.input_name = inp_meta.name
                    self.output_name = self.onnx_session.get_outputs()[0].name

                    shape = inp_meta.shape
                    if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                        self.input_hw = (int(shape[2]), int(shape[3]))

                    active = self.onnx_session.get_providers()
                    self.active_provider = active[0] if active else "CPUExecutionProvider"
                    bind_dev = "cuda" if self.active_provider == "CUDAExecutionProvider" else "cpu"
                    bound_io = False
                    try:
                        bound_io = self._init_persistent_iobinding(ort_mod, self.onnx_session, device=bind_dev)
                    except Exception:
                        bound_io = False

                    dummy = np.zeros((1, 3, self.input_hw[0], self.input_hw[1]), dtype=np.float32)
                    try:
                        if not self.skip_warmup:
                            for _ in range(2):
                                if bound_io:
                                    self.onnx_session.run_with_iobinding(self._io_binding)
                                else:
                                    self.onnx_session.run([self.output_name], {self.input_name: dummy})
                            t0 = time.perf_counter()
                            for _ in range(2):
                                if bound_io:
                                    self.onnx_session.run_with_iobinding(self._io_binding)
                                else:
                                    self.onnx_session.run([self.output_name], {self.input_name: dummy})
                            self.last_infer_ms = round(((time.perf_counter() - t0) / 2.0) * 1000.0, 2)
                    except Exception:
                        self._io_binding = None
                        self._io_input_ortval = None
                        self._io_output_ortval = None
                        self._use_iobinding = False
                        self.onnx_session = ort_mod.InferenceSession(
                            self.model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
                        )
                        self.active_provider = "CPUExecutionProvider"

                meta_map = self.onnx_session.get_modelmeta().custom_metadata_map or {}
                if "names" in meta_map:
                    self.stage1_names = _parse_model_names(meta_map["names"], TARGET_CLASSES)

                print(
                    f"[CoreRacingBrain] 1. Kademe YOLO11 Yüklendi: {os.path.basename(self.model_path)} "
                    f"({self.input_hw[0]}x{self.input_hw[1]}, {len(self.stage1_names)} sınıf) "
                    f"| Sağlayıcı: {self.active_provider} | CUDAGraph: {self._cuda_graph_enabled} | Gecikme: {self.last_infer_ms} ms"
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
                    if "CUDA" in self.active_provider or "Dml" in self.active_provider:
                        cls_prov = [self.active_provider, "CPUExecutionProvider"]
                    else:
                        cls_prov = ["CPUExecutionProvider"]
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
                    if not self.skip_warmup:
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
                except Exception as e:
                    print(f"[CoreRacingBrain] 2. Kademe Ultralytics uyarısı: {e}")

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

        mapped_s1 = NAME_TO_CLS_ID.get(s1_name, cid)
        final_cid, p_final, cls2_name, _ = resolve_stage2_classification(
            frame_bgr=frame_bgr,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            stage1_cls_id=mapped_s1,
            stage1_conf=p_det,
            cls_onnx_session=self.cls_onnx_session,
            cls_pt_model=self.cls_pt_model,
            cls_input_name=self.cls_input_name,
            cls_output_name=self.cls_output_name,
            cls_input_hw=self.cls_input_hw,
            stage2_names=self.stage2_names,
            target_classes=TARGET_CLASSES,
            name_to_cls_id=NAME_TO_CLS_ID,
        )
        return final_cid, p_final, cls2_name

    @staticmethod
    def _rescue_tall_pole_traffic_light(
        frame_bgr: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        cid: int,
        conf: float,
    ) -> Tuple[int, float, str]:
        """
        Rescue tall-pole traffic light boxes (h/w > 1.6) misclassified as pedestrian (3) or sign_stop (4)
        using dark housing + circular HSV lamp checks.
        """
        if cid not in (3, 4) or frame_bgr is None or frame_bgr.size == 0:
            return cid, conf, TARGET_CLASSES.get(cid, f"cls_{cid}")
        bw = max(1, int(x2) - int(x1))
        bh = max(1, int(y2) - int(y1))
        min_aspect = 1.15 if int(y1) <= 6 else 1.6
        if (bh / float(bw)) <= min_aspect:
            return cid, conf, TARGET_CLASSES.get(cid, f"cls_{cid}")
        if cid == 4 and conf >= 0.88:
            return cid, conf, TARGET_CLASSES.get(cid, "sign_stop")

        ih, iw = frame_bgr.shape[:2]
        cx1, cy1 = max(0, int(x1)), max(0, int(y1))
        cx2, cy2 = min(iw, int(x2)), min(ih, int(y2))
        if cx2 - cx1 < 6 or cy2 - cy1 < 10:
            return cid, conf, TARGET_CLASSES.get(cid, f"cls_{cid}")

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        ch, cw = crop.shape[:2]
        upper_h = max(8, int(round(ch * 0.68)))
        upper_crop = crop[:upper_h, :]
        hsv_u = cv2.cvtColor(upper_crop, cv2.COLOR_BGR2HSV)
        dark_housing_frac = float(np.mean(hsv_u[:, :, 2] <= 95))
        if dark_housing_frac < 0.22:
            return cid, conf, TARGET_CLASSES.get(cid, f"cls_{cid}")

        lamp_name, top_cnt, second_cnt = _inspect_traffic_light_hsv_details(upper_crop)
        if lamp_name is None:
            lamp_name, top_cnt, second_cnt = _inspect_traffic_light_hsv_details(crop)
        if lamp_name is None or lamp_name not in NAME_TO_CLS_ID:
            return cid, conf, TARGET_CLASSES.get(cid, f"cls_{cid}")

        # Verify circular bright lamp contour inside housing
        h_u, s_u, v_u = hsv_u[:, :, 0], hsv_u[:, :, 1], hsv_u[:, :, 2]
        bright_u = (s_u >= 65) & (v_u >= 110)
        if lamp_name == "light_red":
            lamp_mask = (bright_u & ((h_u <= 12) | (h_u >= 165))).astype(np.uint8)
        elif lamp_name == "light_yellow":
            lamp_mask = (bright_u & (h_u > 12) & (h_u <= 34)).astype(np.uint8)
        else:
            lamp_mask = (bright_u & (h_u >= 36) & (h_u <= 95)).astype(np.uint8)

        contours, _ = cv2.findContours(lamp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        has_circular_lamp = False
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 9.0:
                continue
            perim = float(cv2.arcLength(cnt, True))
            if perim > 1e-4:
                circularity = (4.0 * math.pi * area) / (perim * perim)
                if circularity >= 0.42:
                    has_circular_lamp = True
                    break

        if not has_circular_lamp and top_cnt < max(24, 3 * second_cnt):
            return cid, conf, TARGET_CLASSES.get(cid, f"cls_{cid}")

        new_cid = NAME_TO_CLS_ID[lamp_name]
        return new_cid, max(float(conf), 0.72), TARGET_CLASSES.get(new_cid, lamp_name)

    def _run_stage1_iobinding(self, frame_bgr: np.ndarray) -> Tuple[List[List[Any]], float]:
        """Run Stage-1 YOLO ONNX via persistent IOBinding + cv2.dnn.blobFromImage."""
        orig_h, orig_w = frame_bgr.shape[:2]
        padded, r_scale, (dw, dh) = letterbox_bgr(frame_bgr, self.input_hw)
        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 255.0,
            size=(int(self.input_hw[1]), int(self.input_hw[0])),
            swapRB=True,
            crop=False,
        )

        with self._infer_lock:
            t0 = time.perf_counter()
            self._io_input_ortval.update_inplace(blob)
            self.onnx_session.run_with_iobinding(self._io_binding)
            outputs = self._io_output_ortval.numpy().copy()
            infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        pred = np.squeeze(outputs)
        if pred.ndim != 2:
            return [], infer_ms
        if pred.shape[0] < pred.shape[1] and pred.shape[0] <= 64:
            pred = pred.T
        if pred.shape[1] < 5:
            return [], infer_ms

        scores_all = pred[:, 4:]
        cls_ids = np.argmax(scores_all, axis=1)
        confs = scores_all[np.arange(pred.shape[0]), cls_ids]
        mask = confs >= float(self.conf_thresh)
        if not np.any(mask):
            return [], infer_ms

        filtered_pred = pred[mask]
        filtered_confs = confs[mask]
        filtered_cls = cls_ids[mask]

        boxes = []
        confidences = []
        class_ids = []
        min_dim = max(14, int(round(min(orig_h, orig_w) * 0.025)))

        for row, c_val, cid in zip(filtered_pred, filtered_confs, filtered_cls):
            cid_int = int(cid)
            raw_name = self.stage1_names.get(cid_int, "")
            if raw_name in NAME_TO_CLS_ID:
                cid_int = NAME_TO_CLS_ID[raw_name]

            cx = (float(row[0]) - dw) / r_scale
            cy = (float(row[1]) - dh) / r_scale
            bw = float(row[2]) / r_scale
            bh = float(row[3]) / r_scale

            x1 = int(max(0.0, cx - bw / 2.0))
            y1 = int(max(0.0, cy - bh / 2.0))
            x2 = int(min(float(orig_w), cx + bw / 2.0))
            y2 = int(min(float(orig_h), cy + bh / 2.0))
            box_w = x2 - x1
            box_h = y2 - y1
            if box_w <= 6 or box_h <= 6:
                continue
            if cid_int not in (12, 13) and (box_w > orig_w * 0.88 or box_h > orig_h * 0.88):
                continue
            if cid_int <= 11 and min(box_w, box_h) < min_dim and (box_w * box_h) < (min_dim * min_dim) and float(c_val) < 0.78:
                continue

            boxes.append([x1, y1, box_w, box_h])
            confidences.append(float(c_val))
            class_ids.append(cid_int)

        if not boxes:
            return [], infer_ms

        if hasattr(cv2.dnn, "NMSBoxesBatched"):
            indices = cv2.dnn.NMSBoxesBatched(boxes, confidences, class_ids, float(self.conf_thresh), float(self.iou_thresh))
        else:
            indices = cv2.dnn.NMSBoxes(boxes, confidences, float(self.conf_thresh), float(self.iou_thresh))

        raw_dets: List[List[Any]] = []
        if len(indices) > 0:
            for idx in np.array(indices).flatten():
                bx, by, bw, bh = boxes[int(idx)]
                raw_dets.append([bx, by, bx + bw, by + bh, confidences[int(idx)], class_ids[int(idx)]])
        return raw_dets, infer_ms

    def infer(self, frame_bgr: np.ndarray) -> List[VisualDetection]:
        """
        BGR kamera görüntüsü üzerinde Çift Kademeli (Cascade) 12/14 sınıf çıkarım yapar ve
        her kutu için yatay odak uzaklığı fx üzerinden [theta_min, theta_max] açılarını hesaplar.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        orig_h, orig_w = frame_bgr.shape[:2]
        fx, u_center = self.get_intrinsics(orig_w, orig_h)

        raw_boxes: List[Tuple[int, int, int, int, float, int, str]] = []
        t_start = time.perf_counter()

        if self.onnx_session is not None:
            if self._use_iobinding and self._io_binding is not None and self._io_input_ortval is not None:
                raw_dets, infer_ms = self._run_stage1_iobinding(frame_bgr)
            else:
                raw_dets, infer_ms = run_stage1_yolo_onnx(
                    onnx_session=self.onnx_session,
                    input_name=self.input_name,
                    output_name=self.output_name,
                    input_hw=self.input_hw,
                    frame_bgr=frame_bgr,
                    conf_thresh=self.conf_thresh,
                    iou_thresh=self.iou_thresh,
                    stage1_names=self.stage1_names,
                    name_to_cls_id=NAME_TO_CLS_ID,
                )
            self.last_infer_ms = infer_ms
            for x1, y1, x2, y2, det_conf, det_cid in raw_dets:
                det_name = TARGET_CLASSES.get(det_cid, f"cls_{det_cid}")
                is_sign_cls = (4 <= det_cid <= 10) or det_name.startswith("sign_")
                if is_sign_cls and float(det_conf) >= 0.92:
                    pass
                elif 4 <= det_cid <= 11 or det_cid in (14, 15, 16):
                    det_cid, det_conf, det_name = self._verify_stage2(
                        frame_bgr, x1, y1, x2, y2, det_cid, det_conf
                    )
                if det_cid in (3, 4):
                    det_cid, det_conf, det_name = self._rescue_tall_pole_traffic_light(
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
                    is_sign_cls = (4 <= cid <= 10) or det_name.startswith("sign_")
                    if is_sign_cls and conf >= 0.92:
                        pass
                    elif 4 <= cid <= 11 or cid in (14, 15, 16):
                        cid, conf, det_name = self._verify_stage2(frame_bgr, x1, y1, x2, y2, cid, conf)
                    if cid in (3, 4):
                        cid, conf, det_name = self._rescue_tall_pole_traffic_light(
                            frame_bgr, x1, y1, x2, y2, cid, conf
                        )
                    raw_boxes.append((x1, y1, x2, y2, conf, cid, det_name))

        detections: List[VisualDetection] = []
        for (x1, y1, x2, y2, conf, cid, cname) in raw_boxes:
            theta_min = math.atan2(u_center - float(x2), fx)
            theta_max = math.atan2(u_center - float(x1), fx)
            if theta_min > theta_max:
                theta_min, theta_max = theta_max, theta_min
            theta_center = 0.5 * (theta_min + theta_max)

            box_h = max(8.0, float(y2 - y1))
            est_dist = self.estimate_pinhole_distance(cid, box_h, fx)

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
        strict_sensor_only: Optional[bool] = None,
        detector: Optional[Any] = None,
        skip_warmup: bool = False,
    ):
        cfg = load_config() if cfg is None else cfg
        model_cfg = cfg.get("models", {})
        control_cfg = cfg.get("control", {})
        vehicle_cfg = cfg.get("vehicle", {})
        lidar_cfg = cfg.get("lidar", {})
        perc_cfg = cfg.get("perception", {})
        realism_cfg = cfg.get("realism", {}) or {}
        self.semantics = cfg.get("semantics", {})
        model_path = model_path or model_cfg.get("detector", "models/best_detector.onnx")
        cls_model_path = cls_model_path or model_cfg.get("classifier", "models/best_sign_cls.onnx")
        raw_hfov_deg = hfov_deg
        hfov_deg = float(cfg.get("camera", {}).get("hfov_deg", 87.0) if hfov_deg is None else hfov_deg)

        if detector is not None:
            self.detector = detector
        else:
            self.detector = YOLO11nFastDetector(
                model_path=model_path,
                cls_model_path=cls_model_path,
                hfov_deg=raw_hfov_deg,
                cfg=cfg,
                skip_warmup=skip_warmup,
            )
        self.bev_tracker = BevWhiteLineTracker(cfg=cfg)
        self.last_bev_info = None
        self.open_road_lqr = FourStateDARELQRController(
            wheelbase_m=max(0.15, float(vehicle_cfg.get("wheelbase_m", 0.32)))
        )
        self._last_open_bev_steer: float = 0.0
        self._last_open_bev_vcap: float = 2.4
        self._open_bev_hold_sec: float = 0.0
        self._open_road_latch_sec: float = 0.0

        self.car_width_m = float(vehicle_cfg.get("width_m", 0.28) if car_width_m is None else car_width_m)
        self.car_length_m = max(0.20, float(vehicle_cfg.get("length_m", 0.46)))
        self.wheelbase_m = max(0.15, float(vehicle_cfg.get("wheelbase_m", 0.32)))
        self.tire_grip_mu = max(0.15, float(realism_cfg.get("tire_grip_mu", 0.85)))
        self.esc_lag_sec = max(0.0, float(realism_cfg.get("esc_lag_sec", 0.06)))
        self.servo_latency_sec = max(0.0, float(realism_cfg.get("servo_latency_sec", 0.03)))
        self.safety_margin_m = float(control_cfg.get("safety_margin_m", 0.08) if safety_margin_m is None else safety_margin_m)
        self.disparity_thresh_m = float(control_cfg.get("disparity_thresh_m", 0.30) if disparity_thresh_m is None else disparity_thresh_m)
        self.max_lidar_range_m = float(lidar_cfg.get("max_range_m", 12.0) if max_lidar_range_m is None else max_lidar_range_m)
        self.v_min_mps = float(control_cfg.get("v_min_mps", 1.2) if v_min_mps is None else v_min_mps)
        self.v_max_mps = float(control_cfg.get("v_max_mps", 6.5) if v_max_mps is None else v_max_mps)
        self.k_steer = float(control_cfg.get("k_steer", 2.4) if k_steer is None else k_steer)
        self.d_lookahead_m = float(control_cfg.get("lookahead_m", 4.5) if d_lookahead_m is None else d_lookahead_m)
        self.ttc_brake_sec = float(control_cfg.get("ttc_brake_sec", 0.28) if ttc_brake_sec is None else ttc_brake_sec)
        self.max_steer_rad = float(max_steer_rad) if max_steer_rad is not None else math.radians(
            float(control_cfg.get("max_steer_deg", 26.0))
        )
        self.max_steer_rate_rad_s = math.radians(float(vehicle_cfg.get("max_steer_rate_dps", 160.0)))
        self.hfov_deg = hfov_deg
        if strict_sensor_only is None:
            strict_sensor_only = bool(control_cfg.get("strict_sensor_only", False))
        self.strict_sensor_only = bool(strict_sensor_only)
        self.strict_stop_hold = bool(self.semantics.get("strict_stop_hold", False))

        # Canli understeer / yanal kayma kestiricisi (sim_to_real_harness dongusel importunu onlemek icin yerel import)
        from sim_to_real_harness import DynamicSlipEstimator

        self.slip_estimator = DynamicSlipEstimator(wheelbase_m=self.wheelbase_m)
        self._obs_delay_comp = ObservationDelayCompensator()
        self.control_delay_sec: float = float(control_cfg.get("control_delay_sec", 0.0))
        self._ctrl_time: float = 0.0
        self._steer_cmd_history: deque = deque(maxlen=64)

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
        self._stale_after_sec: float = float(perc_cfg.get("stale_after_ms", 650)) / 1000.0
        self._stale_decay_sec: float = max(0.0, float(perc_cfg.get("stale_decay_sec", 1.5)))
        self._async_worker = AsyncInferenceWorker(
            infer_fn=self._infer_frame,
            enabled=bool(async_inference),
            stale_after_sec=self._stale_after_sec,
            name="rc-sim-yolo-infer",
        )
        self._async_primed = False
        self._last_async_seq: int = 0
        self._last_tracked_detections: Optional[List[VisualDetection]] = None
        self._last_fresh_tracked_detections: Optional[List[VisualDetection]] = None
        self._stale_started_ts: Optional[float] = None

        # Yumuşatma ve Durum Değişkenleri
        self.prev_steer_rad: float = 0.0
        self._prev_base_steer_rad: float = 0.0
        self._slip_delta_lpf: float = 0.0
        self._donkey_prev_steer: float = 0.0
        self.prev_cte: float = 0.0
        self.last_cmd_throttle: float = 0.0
        self._has_prev_steer: bool = False
        self._prev_raw_steer_rad: float = 0.0
        self._steer_deriv_lpf: float = 0.0
        self._overtake_side: float = 0.0
        self._overtake_hold_until: float = 0.0
        self._donkey_has_prev_step: bool = False
        self._donkey_prev_vis_steer: float = 0.0
        self._donkey_vis_deriv_lpf: float = 0.0
        self._donkey_turn_sev_lpf: float = 0.0
        self._donkey_has_prev_vis: bool = False

        # Stuck Recovery (Takılma Kurtarma) Durum Makinesi Değişkenleri
        self._clock: float = time.monotonic()
        self.stall_Accum_sec: float = 0.0
        self.recovery_remaining_sec: float = 0.0
        self._recovery_elapsed_sec: float = 0.0
        self._recovery_yaw_accum: float = 0.0
        self.recovery_cooldown_until: float = 0.0
        self.recovery_steer_sign: float = 1.0
        self.launch_grace_until: float = self._clock + 2.2
        self.last_step_ts: float = self._clock

        # Semantik Tabela & Işık Durum Makinesi Değişkenleri
        self._default_throttle_max: float = float(control_cfg.get("throttle_max", 0.50))
        self.throttle_max: float = float(self._default_throttle_max)
        self.stop_hold_until: float = 0.0        # sign_stop: tam 3.0s duruş
        self._stop_hold_remaining: float = 0.0   # strict_stop_hold hız-kapılı kalan süre
        self.stop_cooldown_until: float = 0.0    # sign_stop: 5.0s / 6.0s cooldown
        self.stop_approach_active: bool = False
        self.stop_approach_dist: float = 99.0
        self.red_light_latched: bool = False     # light_red (<2.2m) -> light_green olana kadar acil duruş
        self.red_light_clear_until: float = 0.0
        self._red_light_stopped_extended: bool = False
        self.ped_clear_until: float = 0.0        # pedestrian histeresis bekleme
        self.ped_creep_until: float = 0.0        # yakın kenar yaya geçiş hız sınırı (<= 0.38 m/s)
        self.crosswalk_slow_until: float = 0.0   # sign_crosswalk / zebra_crossing (<2.5m) -> %40 hız
        self.crosswalk_cap_until: float = 0.0    # yaya geçidi / yaya (<3.2m) -> <= 2.4 m/s hız sınırı
        self.priority_until: float = 0.0         # sign_priority -> durmadan geçiş
        self.no_entry_until: float = 0.0         # sign_no_entry -> girilmez yönü kapat
        self.no_entry_sector: Tuple[float, float] = (0.0, 0.0)
        self.parking_search_active: bool = False
        self.parking_search_until: float = 0.0
        self.parking_until: float = 0.0
        self.parking_cooldown_until: float = 0.0
        self._last_vehicle_heading: Optional[float] = None
        self._last_sem_ts: Optional[float] = None

    def reset_launch_grace(self, seconds: float = 2.2) -> None:
        """Yeni pist yükleme veya sıfırlama sonrası kalkış bekleme süresini ve tüm semantik kilitleri yeniler."""
        self.launch_grace_until = self._clock + float(seconds)
        self.stall_Accum_sec = 0.0
        self.recovery_remaining_sec = 0.0
        self._recovery_elapsed_sec = 0.0
        self._recovery_yaw_accum = 0.0
        self.recovery_cooldown_until = 0.0
        self._donkey_prev_steer = 0.0
        self.prev_cte = 0.0
        self._donkey_has_prev_step = False
        self._donkey_has_prev_vis = False
        self._donkey_prev_vis_steer = 0.0
        self._donkey_vis_deriv_lpf = 0.0
        self._donkey_turn_sev_lpf = 0.0
        self._overtake_side = 0.0
        self._overtake_hold_until = 0.0
        self._prev_base_steer_rad = self.prev_steer_rad
        self._slip_delta_lpf = 0.0
        self._ctrl_time = 0.0
        self._steer_cmd_history.clear()
        self._stale_started_ts = None
        self._last_tracked_detections = None
        self._last_fresh_tracked_detections = None
        self._last_vehicle_heading = None
        self._last_sem_ts = None

        self.throttle_max = float(self._default_throttle_max)
        self.stop_hold_until = 0.0
        self._stop_hold_remaining = 0.0
        self.stop_cooldown_until = 0.0
        self.stop_approach_active = False
        self.stop_approach_dist = 99.0
        self.red_light_latched = False
        self.red_light_clear_until = 0.0
        self._red_light_stopped_extended = False
        self.ped_clear_until = 0.0
        self.ped_creep_until = 0.0
        self.crosswalk_slow_until = 0.0
        self.crosswalk_cap_until = 0.0
        self.priority_until = 0.0
        self.no_entry_until = 0.0
        self.no_entry_sector = (0.0, 0.0)
        self.parking_search_active = False
        self.parking_search_until = 0.0
        self.parking_until = 0.0
        self.parking_cooldown_until = 0.0
        self.detection_tracker.reset()
        self.bev_tracker.reset()
        self.open_road_lqr.reset()
        self._last_open_bev_steer = 0.0
        self._last_open_bev_vcap = 2.4
        self._open_bev_hold_sec = 0.0
        self._open_road_latch_sec = 0.0
        self.slip_estimator.reset()
        self._obs_delay_comp.reset()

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
        fx, u_center = self.detector.get_intrinsics(orig_w, orig_h)
        iou_thresh = self.detection_tracker.iou_threshold
        stable = []
        for track in tracked:
            x1, y1, x2, y2 = track["bbox"]
            t_box = [x1, y1, x2, y2]
            t_cid = int(track["cls_id"])
            missed_frames = int(track.get("missed_frames", 0))
            lidar_confirmed: Optional[bool] = None
            best_iou = -1.0
            for d in detections:
                if not _classes_compatible(t_cid, int(d.cls_id)):
                    continue
                iou = _bbox_iou(t_box, [d.x1, d.y1, d.x2, d.y2])
                if iou >= iou_thresh and iou > best_iou:
                    best_iou = iou
                    lidar_confirmed = bool(getattr(d, "lidar_confirmed", True))
            if lidar_confirmed is None and self._last_tracked_detections:
                prev_best = -1.0
                for prev_d in self._last_tracked_detections:
                    if not _classes_compatible(t_cid, int(prev_d.cls_id)):
                        continue
                    iou = _bbox_iou(t_box, [prev_d.x1, prev_d.y1, prev_d.x2, prev_d.y2])
                    if iou >= iou_thresh and iou > prev_best:
                        prev_best = iou
                        lidar_confirmed = bool(getattr(prev_d, "lidar_confirmed", True))
            if lidar_confirmed is None:
                # Yaya/engel sınıflarında kaçırılan karede sahte True sızmasını engelle
                lidar_confirmed = False if (missed_frames > 0 and t_cid in (0, 1, 2, 3, 10)) else True
            elif missed_frames > 0 and t_cid in (0, 1, 2, 3, 10) and not lidar_confirmed:
                lidar_confirmed = False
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
                    cls_id=t_cid,
                    cls_name=str(track["cls_name"]),
                    theta_min=theta_min,
                    theta_max=theta_max,
                    theta_center=0.5 * (theta_min + theta_max),
                    est_dist_m=round(float(track["dist_m"]), 2),
                    lidar_confirmed=bool(lidar_confirmed),
                )
            )
        return stable

    def _fuse_detections_with_lidar(
        self,
        detections: List[VisualDetection],
        proc_ranges: Optional[np.ndarray],
        angles: Optional[np.ndarray],
    ) -> float:
        """Görsel tespitlerin mesafelerini canlı LiDAR ışınlarıyla günceller ve marjin ölçeğini döndürür."""
        dynamic_margin_scale = 1.0
        has_scan = proc_ranges is not None and angles is not None and len(proc_ranges) > 0
        for det in detections:
            vis_dist_m = max(0.35, min(11.0, float(det.est_dist_m)))
            if has_scan and det.cls_id not in (12, 13):
                in_sector = (angles >= det.theta_min) & (angles <= det.theta_max)
                if np.any(in_sector):
                    sec_vals = proc_ranges[in_sector]
                    if det.cls_id in (0, 1, 2, 3, 10):
                        sec_all_min = float(np.min(sec_vals))
                        if (vis_dist_m < 3.5 and sec_all_min > 7.5) or (
                            not getattr(det, "lidar_confirmed", True) and sec_all_min > 7.5
                        ):
                            det.lidar_confirmed = False
                        else:
                            det.lidar_confirmed = True
                    sec_min = float(np.percentile(sec_vals, 20))
                    box_h_px = max(1, det.y2 - det.y1)
                    if det.cls_id >= 4 and vis_dist_m >= 2.6 and sec_min < 0.62 * vis_dist_m:
                        det.est_dist_m = round(vis_dist_m, 2)
                    elif box_h_px < 28 and vis_dist_m > 3.5 and sec_min < 0.45 * vis_dist_m:
                        det.est_dist_m = round(vis_dist_m, 2)
                    elif det.cls_id < 4 or sec_min <= vis_dist_m + 1.2:
                        det.est_dist_m = round(sec_min, 2)
                    else:
                        det.est_dist_m = round(vis_dist_m, 2)
            if getattr(det, "lidar_confirmed", True) and det.cls_id in (0, 1) and det.est_dist_m < 4.5:
                dynamic_margin_scale = max(dynamic_margin_scale, 1.18)
        return dynamic_margin_scale

    @staticmethod
    def _apply_disparity_extender(
        raw_ranges: np.ndarray,
        out_ranges: np.ndarray,
        angle_inc: float,
        half_width_m: float,
        disparity_thresh_m: float,
    ) -> None:
        """Salt-okunur `raw_ranges` üzerinden sıçrama tespit edip `out_ranges` içine yazar."""
        n_fov = len(raw_ranges)
        if n_fov < 2:
            return
        diffs = np.diff(raw_ranges)
        jump_indices = np.where(np.abs(diffs) > disparity_thresh_m)[0]
        step_angle = max(1e-4, float(angle_inc))
        for idx in jump_indices:
            if diffs[idx] > 0:
                r_near = max(0.15, float(raw_ranges[idx]))
                span_angle = math.atan2(half_width_m, r_near)
                n_extend = max(1, int(math.ceil(span_angle / step_angle)))
                end_i = min(n_fov, idx + 1 + n_extend)
                out_ranges[idx + 1 : end_i] = np.minimum(out_ranges[idx + 1 : end_i], r_near)
            else:
                r_near = max(0.15, float(raw_ranges[idx + 1]))
                span_angle = math.atan2(half_width_m, r_near)
                n_extend = max(1, int(math.ceil(span_angle / step_angle)))
                start_i = max(0, idx + 1 - n_extend)
                out_ranges[start_i : idx + 1] = np.minimum(out_ranges[start_i : idx + 1], r_near)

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
        current_speed_mps: float = 0.0,
        yaw_delta_rad: float = 0.0,
        dt: Optional[float] = None,
        strict_stop_hold: Optional[bool] = None,
    ) -> Tuple[bool, bool, float, str]:
        """
        GÖREV 3: Spesifik Tabelalara Göre Semantik Durum Makinesi:
        Döndürür: (is_stop_sign_hold, is_emergency_ped_or_red, speed_multiplier, rule_status_str)
        """
        if dt is not None:
            dt_sem = max(0.0, float(dt))
        elif self._last_sem_ts is not None:
            dt_sem = max(0.0, float(now) - self._last_sem_ts)
        else:
            dt_sem = 0.02
        self._last_sem_ts = float(now)

        strict_hold = self.strict_stop_hold if strict_stop_hold is None else bool(strict_stop_hold)

        if now < self.no_entry_until and yaw_delta_rad != 0.0:
            ne_min, ne_max = self.no_entry_sector
            self.no_entry_sector = (ne_min - float(yaw_delta_rad), ne_max - float(yaw_delta_rad))

        ped_emergency = False
        yellow_emergency = False
        saw_ped_corridor = False
        saw_ped_clear = False
        saw_red_close = False
        saw_green = False
        self.stop_approach_active = False
        self.stop_approach_dist = 99.0
        rule_str = ""
        sem = self.semantics

        for det in detections:
            cname = det.cls_name
            cid = det.cls_id
            dist = det.est_dist_m
            theta_deg = math.degrees(det.theta_center)

            # 1. sign_stop: sign_priority ASLA sign_stop'u bastıramaz!
            if cname == "sign_stop" or cid == 4:
                bearing_gate = 42.0 if strict_hold else 35.0
                if dist < 2.6 and abs(theta_deg) < bearing_gate:
                    self.priority_until = 0.0
                if strict_hold:
                    if dist < 2.4 and abs(theta_deg) < 42.0:
                        if now >= self.stop_cooldown_until and now >= self.stop_hold_until:
                            if dist <= 1.6:
                                hold_sec = float(sem.get("stop_hold_sec", 3.0))
                                self._stop_hold_remaining = hold_sec
                                self.stop_hold_until = now + hold_sec
                                rule_str = f"SIGN_STOP ({dist:.2f}m <= 1.6m) -> 3.0s DURUS"
                            else:
                                self.stop_approach_active = True
                                self.stop_approach_dist = min(self.stop_approach_dist, dist)
                                rule_str = f"SIGN_STOP YAKLASIM ({dist:.2f}m < 2.4m) -> YAVASLAMA"
                elif dist < float(sem.get("stop_distance_m", 1.8)) and abs(theta_deg) < 35.0:
                    if now >= self.stop_cooldown_until and now >= self.stop_hold_until:
                        hold_sec = float(sem.get("stop_hold_sec", 3.0))
                        self.stop_hold_until = now + hold_sec
                        self.stop_cooldown_until = self.stop_hold_until + float(sem.get("stop_cooldown_sec", 5.0))
                    rule_str = f"SIGN_STOP ({dist:.2f}m < 1.8m) -> 3.0s DURUS"

            # 2. pedestrian: LiDAR ile doğrulanmamış hayalet yayaları görmezden gel
            elif cname == "pedestrian" or cid == 3:
                if not getattr(det, "lidar_confirmed", True):
                    continue
                is_light_pole_dup = any(
                    ldet.cls_id in (11, 14, 15, 16)
                    and (
                        (
                            abs(det.theta_center - ldet.theta_center) < math.radians(12.0)
                            and abs(det.est_dist_m - ldet.est_dist_m) < 0.70
                        )
                        or (
                            min(det.x2, ldet.x2) > max(det.x1, ldet.x1)
                            and min(det.y2, ldet.y2) > max(det.y1, ldet.y1)
                        )
                    )
                    for ldet in detections
                )
                if is_light_pole_dup:
                    continue
                theta = det.theta_center
                lat_offset = dist * math.sin(theta)
                long_dist = dist * math.cos(theta)
                if dist < 3.2:
                    self.crosswalk_cap_until = max(self.crosswalk_cap_until, now + 1.2)
                ped_stop_dist = max(2.4, float(sem.get("pedestrian_stop_distance_m", 2.2)))
                if dist < 1.95 and abs(lat_offset) < 1.35:
                    self.ped_creep_until = max(self.ped_creep_until, now + 0.95)
                if dist < ped_stop_dist and abs(lat_offset) < 0.72 and long_dist > 0.05:
                    saw_ped_corridor = True
                    ped_emergency = True
                    self.ped_clear_until = now + 0.35
                    rule_str = f"PEDESTRIAN ({dist:.2f}m, rotada d_lat={lat_offset:+.2f}m) -> YOL VERIS"
                elif dist < 3.2:
                    saw_ped_clear = True
                    self.crosswalk_slow_until = max(self.crosswalk_slow_until, now + 0.8)
                    rule_str = f"PEDESTRIAN ({dist:.2f}m, kenarda d_lat={lat_offset:+.2f}m) -> TEMKINLI GECIS"

            elif (
                (cname == "light_red" or cid == 14)
                and dist < float(sem.get("red_light_stop_distance_m", 2.2))
                and abs(theta_deg) < 38.0
            ):
                saw_red_close = True
                self.red_light_latched = True
                is_stopped_now = abs(float(current_speed_mps)) < 0.20
                clear_sec = (
                    max(4.5, float(sem.get("red_light_stopped_clear_sec", 4.5)))
                    if is_stopped_now
                    else float(sem.get("red_light_clear_sec", 1.2))
                )
                if is_stopped_now:
                    self._red_light_stopped_extended = True
                    self.red_light_clear_until = max(self.red_light_clear_until, now + clear_sec)
                else:
                    self.red_light_clear_until = now + clear_sec
                rule_str = f"LIGHT_RED ({dist:.2f}m < 2.2m) -> ACIL DURUS"

            elif (cname == "light_yellow" or cid == 15) and abs(theta_deg) < 38.0:
                stop_dist = (float(current_speed_mps) * float(current_speed_mps)) / (2.0 * 3.5) + 0.5
                if stop_dist < dist < 3.2:
                    yellow_emergency = True
                    rule_str = f"LIGHT_YELLOW ({dist:.2f}m > durma {stop_dist:.2f}m) -> DURUS"
                elif dist < 3.2:
                    rule_str = f"LIGHT_YELLOW ({dist:.2f}m <= durma {stop_dist:.2f}m) -> GECIS"

            elif (cname == "light_green" or cid == 16) and dist < 4.5 and abs(theta_deg) < 45.0:
                saw_green = True
                self.red_light_latched = False
                self.red_light_clear_until = 0.0
                self._red_light_stopped_extended = False
                rule_str = "LIGHT_GREEN -> DEVAM"

            # 3. sign_crosswalk veya zebra_crossing (< 3.2m: <= 2.4 m/s, < 2.5m: %40 hız)
            elif (cname in ("sign_crosswalk", "zebra_crossing") or cid in (5, 13)) and dist < 3.2:
                self.crosswalk_cap_until = max(self.crosswalk_cap_until, now + 1.2)
                if dist < float(sem.get("crosswalk_slow_distance_m", 2.5)):
                    self.crosswalk_slow_until = now + float(sem.get("crosswalk_slow_sec", 1.5))
                    rule_str = f"{cname.upper()} ({dist:.2f}m < 2.5m) -> HIZ %40"
                else:
                    rule_str = f"{cname.upper()} ({dist:.2f}m < 3.2m) -> HIZ <= 2.4 m/s"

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

            # 7. sign_parking: Yalnızca gerçek sağ park cebi boşluğu doğrulandığında park modunu tetikle
            elif (cname == "sign_parking" or cid == 6) and dist < float(sem.get("parking_distance_m", 3.0)) and now >= self.parking_cooldown_until:
                self.parking_search_active = True
                self.parking_search_until = now + 2.5
                rule_str = "SIGN_PARKING -> PARK BOSLUGU ARANIYOR"

            # 8. sign_no_entry: Girilmez yönü kapatıp açık koridora yönel
            elif (cname == "sign_no_entry" or cid == 10) and dist < float(sem.get("no_entry_distance_m", 3.8)):
                self.no_entry_until = now + 2.0
                self.no_entry_sector = (det.theta_min - 0.18, det.theta_max + 0.18)
                rule_str = "SIGN_NO_ENTRY -> ACIK KORIDORA YONEL"

        if self.red_light_latched and not saw_red_close and not saw_green:
            if abs(float(current_speed_mps)) < 0.20 and not self._red_light_stopped_extended:
                self.red_light_clear_until = max(self.red_light_clear_until, now + 4.5)
                self._red_light_stopped_extended = True
            if now > self.red_light_clear_until:
                self.red_light_latched = False
                self._red_light_stopped_extended = False

        if not saw_ped_corridor and saw_ped_clear:
            self.ped_clear_until = 0.0
        if not saw_ped_corridor and now < self.ped_clear_until:
            ped_emergency = True
            rule_str = f"PEDESTRIAN BEKLEME HISTERESISI ({self.ped_clear_until - now:.1f}s)"

        # strict_stop_hold hız-kapılı (<= 0.15 m/s) 3.0s bekleme sayacı
        if strict_hold and self._stop_hold_remaining > 0.0:
            if abs(float(current_speed_mps)) <= 0.15:
                self._stop_hold_remaining = max(0.0, self._stop_hold_remaining - dt_sem)
                if self._stop_hold_remaining <= 0.0:
                    self.stop_hold_until = 0.0
                    cooldown_sec = float(sem.get("strict_stop_cooldown_sec", 6.0))
                    self.stop_cooldown_until = now + cooldown_sec
                else:
                    self.stop_hold_until = now + self._stop_hold_remaining
            else:
                self.stop_hold_until = now + self._stop_hold_remaining

        # Park boşluğu kontrolü: gerçek sağ-cephe cepli boşluk yoksa şerit ortasında durmayı engelle
        if self.parking_search_active and now >= self.parking_until:
            if now > self.parking_search_until:
                self.parking_search_active = False
            else:
                bay_open = False
                if proc_ranges is not None and angles is not None and len(proc_ranges) == len(angles) and len(angles) > 0:
                    bay_mask = (angles >= -math.radians(80.0)) & (angles <= -math.radians(35.0))
                    fr_mask = (angles >= -math.radians(30.0)) & (angles <= -math.radians(12.0))
                    rr_mask = (angles >= -math.radians(120.0)) & (angles <= -math.radians(85.0))
                    if np.any(bay_mask):
                        bay_depth = float(np.percentile(proc_ranges[bay_mask], 60))
                        req_depth = float(sem.get("parking_bay_depth_m", 0.95))
                        shoulders = []
                        if np.any(fr_mask):
                            shoulders.append(float(np.percentile(proc_ranges[fr_mask], 35)))
                        if np.any(rr_mask):
                            shoulders.append(float(np.percentile(proc_ranges[rr_mask], 35)))
                        if bay_depth > req_depth and shoulders and min(shoulders) < 2.5 and bay_depth >= min(shoulders) + 0.38:
                            bay_open = True
                if bay_open:
                    self.parking_search_active = False
                    self.parking_until = now + float(sem.get("parking_hold_sec", 3.0))
                    self.parking_cooldown_until = self.parking_until + float(sem.get("parking_cooldown_sec", 8.0))
                    rule_str = "SIGN_PARKING -> PARK MODU AKTIF"

        is_stop_sign_hold = (now < self.stop_hold_until) or (strict_hold and self._stop_hold_remaining > 0.0)
        is_emergency_ped_or_red = ped_emergency or yellow_emergency or self.red_light_latched
        speed_mult = float(sem.get("crosswalk_speed_multiplier", 0.40)) if (now < self.crosswalk_slow_until) else 1.0

        if is_stop_sign_hold:
            rem = self._stop_hold_remaining if (strict_hold and self._stop_hold_remaining > 0.0) else max(0.0, self.stop_hold_until - now)
            rule_str = f"SIGN_STOP DURUSU ({rem:.1f}s / 3.0s)"
        elif is_emergency_ped_or_red and not rule_str:
            rule_str = "YAYA / KIRMIZI ISIK ACIL DURUS (THROTTLE=0.0)"

        return is_stop_sign_hold, is_emergency_ped_or_red, speed_mult, rule_str

    def _run_camera_perception_and_bev(
        self, camera_frame_bgr: Optional[np.ndarray]
    ) -> Tuple[List[VisualDetection], bool, Optional[Dict[str, Any]]]:
        """Run asynchronous/synchronous YOLO cascade inference and BEV lane tracking."""
        detections: List[VisualDetection] = []
        detections_fresh = False
        if camera_frame_bgr is not None:
            if self._async_worker.enabled:
                self._async_worker.submit(camera_frame_bgr)
                latest, age_sec, seq = self._async_worker.latest_with_seq(max_age_sec=self._stale_after_sec)
                if latest is None and not self._async_primed:
                    self._async_worker.wait_latest(0.35)
                    self._async_primed = True
                    latest, age_sec, seq = self._async_worker.latest_with_seq(max_age_sec=self._stale_after_sec)
                if latest is not None:
                    self._stale_started_ts = None
                    if seq != self._last_async_seq:
                        self._last_async_seq = seq
                        detections_fresh = True
                        detections = [replace(d) for d in latest]
                elif self._async_primed:
                    # Cikarim bayatladiginda sert sifirlama yerine 1.5s boyunca guveni kademeli azalt
                    if age_sec is not None:
                        stale_elapsed = max(0.0, float(age_sec) - self._stale_after_sec)
                    else:
                        if self._stale_started_ts is None:
                            self._stale_started_ts = time.monotonic()
                        stale_elapsed = max(0.0, time.monotonic() - self._stale_started_ts)

                    if (
                        self._stale_decay_sec > 0.0
                        and stale_elapsed < self._stale_decay_sec
                        and self._last_fresh_tracked_detections
                    ):
                        decay = max(0.0, 1.0 - (stale_elapsed / max(1e-6, self._stale_decay_sec)))
                        decayed = [
                            replace(d, conf=round(d.conf * decay, 4))
                            for d in self._last_fresh_tracked_detections
                            if (d.conf * decay) >= 0.15
                        ]
                        self._last_tracked_detections = decayed
                        detections = [replace(d) for d in decayed]
                    else:
                        self.detection_tracker.reset()
                        self._last_tracked_detections = []
                        self._last_fresh_tracked_detections = []
                        self._stale_started_ts = None
            else:
                detections = self.detector.infer(camera_frame_bgr)
                detections_fresh = True

        bev_res = None
        if camera_frame_bgr is not None and camera_frame_bgr.size > 0:
            bev_res = self.bev_tracker.process_frame(
                camera_frame_bgr, max_steer_rad=self.max_steer_rad
            )
        self.last_bev_info = bev_res
        return detections, detections_fresh, bev_res

    def _preprocess_lidar_scan(
        self, ranges: np.ndarray, angle_min: float, angle_max: float
    ) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        """Clean non-finite/invalid LiDAR ranges and apply edge-preserving median + MA smoothing."""
        num_rays = len(ranges)
        if num_rays < 10:
            return None

        angles = np.linspace(angle_min, angle_max, num_rays, dtype=np.float32)
        angle_inc = abs(angle_max - angle_min) / max(1, num_rays - 1)

        clean_ranges = np.array(ranges, dtype=np.float32)
        invalid_mask = ~np.isfinite(clean_ranges) | (clean_ranges <= 0.03)
        clean_ranges[invalid_mask] = self.max_lidar_range_m
        clean_ranges = np.clip(clean_ranges, 0.05, self.max_lidar_range_m)

        med_pad = np.pad(clean_ranges, (1, 1), mode="edge")
        med_ranges = np.median(
            np.stack((med_pad[:-2], med_pad[1:-1], med_pad[2:]), axis=0), axis=0
        ).astype(np.float32)
        ma_w = 3 if len(clean_ranges) <= 360 else 5
        kernel = np.ones(ma_w, dtype=np.float32) / ma_w
        padded_ranges = np.pad(med_ranges, (ma_w // 2, ma_w // 2), mode="edge")
        proc_ranges = np.convolve(padded_ranges, kernel, mode="valid")
        return proc_ranges, angles, angle_inc

    def _step_recovery_fsm(
        self,
        now: float,
        dt: float,
        proc_ranges: np.ndarray,
        angles: np.ndarray,
        current_speed_mps: float,
        is_intentionally_stopped: bool,
        detections: List[VisualDetection],
    ) -> Optional[ControlOutput]:
        """Update stuck-recovery FSM and return reverse maneuver ControlOutput when active."""
        if is_intentionally_stopped and self.recovery_remaining_sec > 0.0:
            self.recovery_remaining_sec = 0.0
            self._recovery_elapsed_sec = 0.0
            self._recovery_yaw_accum = 0.0
            self.stall_Accum_sec = 0.0

        if self.recovery_remaining_sec > 0.0 and not is_intentionally_stopped:
            self.recovery_remaining_sec -= dt
            self._recovery_elapsed_sec += dt
            front_c_mask = (angles >= -math.radians(15.0)) & (angles <= math.radians(15.0))
            front_clr = float(np.percentile(proc_ranges[front_c_mask], 20)) if np.any(front_c_mask) else 0.0
            cleared_exit = self._recovery_elapsed_sec >= 0.25 and front_clr > 1.35
            timed_out = self.recovery_remaining_sec <= 0.0
            if cleared_exit or timed_out:
                self.recovery_remaining_sec = 0.0
                self._recovery_elapsed_sec = 0.0
                self._recovery_yaw_accum = 0.0
                self.recovery_cooldown_until = now + 1.6
                if front_clr > 1.35:
                    return None
            if self._recovery_yaw_accum >= math.radians(28.0):
                rev_steer = 0.0
            else:
                rev_steer = self.recovery_steer_sign * (0.55 * self.max_steer_rad)
                self._recovery_yaw_accum += abs(float(current_speed_mps) / max(0.15, self.wheelbase_m) * math.tan(rev_steer)) * dt
            self.last_cmd_throttle = -0.42
            return ControlOutput(
                steering_rad=rev_steer,
                steering_norm=float(np.clip(rev_steer / self.max_steer_rad, -1.0, 1.0)),
                target_speed_mps=-0.85,
                throttle_norm=-0.42,
                brake_norm=0.0,
                ttc_sec=9.9,
                min_front_dist_m=float(np.min(proc_ranges)),
                emergency_brake=False,
                in_recovery=True,
                status_text=f"KURTARMA (GERI MANEVRA): {self.recovery_remaining_sec:.1f}s",
                detections=detections,
            )

        min_any_proc = float(np.min(proc_ranges))
        scraping_wall = (min_any_proc < 0.36 and current_speed_mps < 1.25)
        stalled_wall = (abs(current_speed_mps) < 0.22 and min_any_proc < 0.65)
        if (
            now >= self.recovery_cooldown_until
            and (self.last_cmd_throttle > 0.08 or (self.last_cmd_throttle < -0.5 and min_any_proc < 0.55))
            and (stalled_wall or scraping_wall)
            and not is_intentionally_stopped
        ):
            self.stall_Accum_sec += dt * (2.0 if scraping_wall else 1.0)
            if self.stall_Accum_sec >= 0.45:
                self.stall_Accum_sec = 0.0
                self.recovery_remaining_sec = 0.60
                self._recovery_elapsed_sec = 0.0
                self._recovery_yaw_accum = 0.0
                left_mean = float(np.mean(proc_ranges[angles > 0.15])) if np.any(angles > 0.15) else 1.0
                right_mean = float(np.mean(proc_ranges[angles < -0.15])) if np.any(angles < -0.15) else 1.0
                self.recovery_steer_sign = -1.0 if left_mean >= right_mean else 1.0
                self.last_cmd_throttle = -0.42
                rev_steer = self.recovery_steer_sign * (0.55 * self.max_steer_rad)
                return ControlOutput(
                    steering_rad=rev_steer,
                    steering_norm=float(np.clip(rev_steer / self.max_steer_rad, -1.0, 1.0)),
                    target_speed_mps=-0.85,
                    throttle_norm=-0.42,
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
        return None

    def _build_masked_fov_ranges(
        self,
        now: float,
        proc_ranges: np.ndarray,
        angles: np.ndarray,
        angle_inc: float,
        current_speed_mps: float,
        dynamic_margin_scale: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int, float]:
        """Slice front +-78 deg FOV and apply disparity extender, close safety bubble, and no-entry mask."""
        fov_limit = math.radians(78.0)
        fov_mask = (angles >= -fov_limit) & (angles <= fov_limit)
        fov_indices = np.where(fov_mask)[0]
        fov_ranges = proc_ranges[fov_indices].copy()
        fov_angles = angles[fov_indices]
        n_fov = len(fov_ranges)

        base_half_width = 0.5 * self.car_width_m + self.safety_margin_m
        effective_half_width = min(
            0.38,
            max(
                base_half_width,
                min(0.34, base_half_width + 0.06 + 0.012 * max(0.0, float(current_speed_mps))),
            ) * dynamic_margin_scale,
        )

        raw_fov = fov_ranges.copy()
        self._apply_disparity_extender(raw_fov, fov_ranges, angle_inc, effective_half_width, self.disparity_thresh_m)

        min_idx = int(np.argmin(raw_fov))
        r_min = max(0.12, float(raw_fov[min_idx]))
        masked_ranges = fov_ranges.copy()
        if r_min < 0.90:
            bubble_scale = float(np.clip((0.90 - r_min) / 0.25, 0.0, 1.0))
            eff_bubble_w = 0.21 * bubble_scale
            if eff_bubble_w >= 0.02:
                bubble_ratio = min(0.90, eff_bubble_w / r_min)
                bubble_angle = math.asin(bubble_ratio)
                bubble_radius_rays = max(1, int(math.ceil(bubble_angle / max(1e-4, angle_inc))))
                b_start = max(0, min_idx - bubble_radius_rays)
                b_end = min(n_fov, min_idx + bubble_radius_rays + 1)
                masked_ranges[b_start:b_end] = 0.0

        # Girilmez yonu (sign_no_entry) yalnizca bosluk secicisinde kapat (d_left/d_right duvar itmesini bozmadan)
        if now < self.no_entry_until:
            ne_min, ne_max = self.no_entry_sector
            ne_mask_fov = (fov_angles >= ne_min) & (fov_angles <= ne_max)
            masked_ranges[ne_mask_fov] = 0.0

        return fov_angles, fov_ranges, raw_fov, masked_ranges, fov_limit, min_idx, r_min

    @staticmethod
    def _estimate_corridor_clearance(proc_ranges: np.ndarray, angles: np.ndarray) -> Dict[str, float]:
        """Estimate front/side/flank clearances, map-free centering bias, and local lateral width."""
        front_center_mask = (angles >= -math.radians(11.0)) & (angles <= math.radians(11.0))
        d_front_center = float(np.percentile(proc_ranges[front_center_mask], 20)) if np.any(front_center_mask) else 6.0

        left_mask = (angles >= math.radians(20.0)) & (angles <= math.radians(65.0))
        right_mask = (angles >= -math.radians(65.0)) & (angles <= -math.radians(20.0))
        d_left = float(np.percentile(proc_ranges[left_mask], 20)) if np.any(left_mask) else 1.2
        d_right = float(np.percentile(proc_ranges[right_mask], 20)) if np.any(right_mask) else 1.2

        corridor_w = max(0.5, d_left + d_right)
        center_bias = math.radians(5.0) * ((d_left - d_right) / corridor_w)
        left_rep = math.radians(16.0) * (max(0.0, (0.70 - d_left) / 0.70) ** 1.25)
        right_rep = math.radians(16.0) * (max(0.0, (0.70 - d_right) / 0.70) ** 1.25)
        corridor_bias = center_bias + (right_rep - left_rep)

        left_flank_mask = (angles >= math.radians(45.0)) & (angles <= math.radians(105.0))
        right_flank_mask = (angles >= -math.radians(105.0)) & (angles <= -math.radians(45.0))
        has_left_flank = bool(np.any(left_flank_mask))
        has_right_flank = bool(np.any(right_flank_mask))
        d_left_flank = float(np.percentile(proc_ranges[left_flank_mask], 15)) if has_left_flank else 3.0
        d_right_flank = float(np.percentile(proc_ranges[right_flank_mask], 15)) if has_right_flank else 3.0
        d_flank = min(d_left_flank, d_right_flank)

        front_q_mask = (angles >= -math.radians(45.0)) & (angles <= math.radians(45.0))
        d_front_q = float(np.percentile(proc_ranges[front_q_mask], 10)) if np.any(front_q_mask) else 3.0

        eff_left = min(d_left, d_left_flank) if has_left_flank else d_left
        eff_right = min(d_right, d_right_flank) if has_right_flank else d_right
        corridor_width_m = max(0.5, eff_left + eff_right)

        return {
            "d_front_center": d_front_center,
            "d_left": d_left,
            "d_right": d_right,
            "corridor_bias": corridor_bias,
            "d_flank": d_flank,
            "d_front_q": d_front_q,
            "corridor_width_m": corridor_width_m,
        }

    def _plan_overtake_and_two_lane(
        self,
        now: float,
        proc_ranges: np.ndarray,
        angles: np.ndarray,
        detections: List[VisualDetection],
        d_front_center: float,
        d_left: float,
        d_right: float,
        corridor_bias: float,
        track: Optional[Any],
        vehicle: Optional[Any],
        obstacles: Optional[List[Any]],
    ) -> Tuple[bool, float, float, bool, Optional[Dict[str, Any]], bool, bool, Optional[float], Optional[Any]]:
        """Evaluate front obstruction, optional two-lane solid tailing, and dynamic overtake side hold."""
        has_front_obstruction = (d_front_center < 3.2) or any(
            d.cls_id == 0
            and getattr(d, "lidar_confirmed", True)
            and d.est_dist_m < 3.8
            and abs(d.theta_center) < math.radians(18.0)
            for d in detections
        )
        overtake_angle = 0.0
        overtake_active = False
        tail_target_speed: Optional[float] = None
        track_eff = None if self.strict_sensor_only else track
        obstacles_eff = None if self.strict_sensor_only else obstacles
        two_lane_active = (not self.strict_sensor_only) and bool(
            track_eff is not None and getattr(track_eff, "is_two_lane", False) and vehicle is not None
        )
        two_lane_cl = None
        two_lane_solid = False
        two_lane_has_blocker = False

        if two_lane_active:
            two_lane_cl = track_eff.get_closest_centerline_info(
                vehicle.x, vehicle.y, lookahead_m=1.8, car_heading=vehicle.heading
            )
            cl_i = int(two_lane_cl["closest_idx"])
            dashed_m = getattr(track_eff, "dashed_segments_mask", None)
            two_lane_solid = bool(dashed_m is not None and 0 <= cl_i < len(dashed_m) and not bool(dashed_m[cl_i]))
            cos_h, sin_h = math.cos(float(vehicle.heading)), math.sin(float(vehicle.heading))
            for obs in (obstacles_eff or ()):
                cid_o = int(getattr(obs, "cls_id", -1))
                if cid_o not in (0, 1, 2, 3):
                    continue
                dx_o = float(obs.x) - float(vehicle.x)
                dy_o = float(obs.y) - float(vehicle.y)
                fwd_o = dx_o * cos_h + dy_o * sin_h
                lat_o = -dx_o * sin_h + dy_o * cos_h
                if 0.10 < fwd_o < 3.20 and abs(lat_o) < 0.65:
                    two_lane_has_blocker = True
                    if two_lane_solid and cid_o == 0 and bool(getattr(obs, "is_dynamic", False)) and fwd_o < 3.0:
                        v_riv = max(0.0, float(getattr(obs, "vx", 0.0)) * cos_h + float(getattr(obs, "vy", 0.0)) * sin_h)
                        t_spd = 0.0 if fwd_o <= 0.78 else (
                            v_riv * ((fwd_o - 0.78) / 0.52) if fwd_o < 1.30 else max(0.2, v_riv + 0.85 * (fwd_o - 1.30))
                        )
                        tail_target_speed = t_spd if tail_target_speed is None else min(tail_target_speed, t_spd)
                        has_front_obstruction = False
            if obstacles_eff is not None and not two_lane_has_blocker:
                has_front_obstruction = False

        if has_front_obstruction:
            left_pass_mask = (angles >= math.radians(14.0)) & (angles <= math.radians(45.0))
            right_pass_mask = (angles >= -math.radians(45.0)) & (angles <= -math.radians(14.0))
            d_pass_left = float(np.percentile(proc_ranges[left_pass_mask], 40)) if np.any(left_pass_mask) else 0.5
            d_pass_right = float(np.percentile(proc_ranges[right_pass_mask], 40)) if np.any(right_pass_mask) else 0.5

            left_viable = (d_pass_left >= 1.30 and d_left >= 0.55)
            right_viable = (d_pass_right >= 1.30 and d_right >= 0.55)

            chosen_side = 0.0
            if left_viable or right_viable:
                if (now < self._overtake_hold_until) and (self._overtake_side != 0.0):
                    if self._overtake_side > 0.0 and left_viable:
                        chosen_side = 1.0 if ((not right_viable) or (d_pass_right - d_pass_left < 0.45)) else -1.0
                    elif self._overtake_side < 0.0 and right_viable:
                        chosen_side = -1.0 if ((not left_viable) or (d_pass_left - d_pass_right < 0.45)) else 1.0
                if chosen_side == 0.0:
                    if left_viable and (not right_viable or d_pass_left >= d_pass_right + 0.10):
                        chosen_side = 1.0
                    elif right_viable and (not left_viable or d_pass_right > d_pass_left + 0.10):
                        chosen_side = -1.0
                    elif left_viable:
                        chosen_side = 1.0

            if chosen_side != 0.0:
                if chosen_side != self._overtake_side or now >= self._overtake_hold_until:
                    self._overtake_side = chosen_side
                    self._overtake_hold_until = now + 0.65
                overtake_active = True
                ov_mag = math.radians(11.0 + 7.0 * float(np.clip((3.2 - d_front_center) / 1.6, 0.0, 1.0)))
                overtake_angle = chosen_side * ov_mag
                if (chosen_side > 0.0 and corridor_bias < 0.0) or (chosen_side < 0.0 and corridor_bias > 0.0):
                    corridor_bias *= 0.35
        elif now >= self._overtake_hold_until:
            self._overtake_side = 0.0

        return (
            overtake_active,
            overtake_angle,
            corridor_bias,
            two_lane_active,
            two_lane_cl,
            two_lane_solid,
            two_lane_has_blocker,
            tail_target_speed,
            track_eff,
        )

    def _select_gap_steering(
        self,
        fov_angles: np.ndarray,
        fov_ranges: np.ndarray,
        masked_ranges: np.ndarray,
        fov_limit: float,
        r_min: float,
        min_idx: int,
        d_front_center: float,
        d_left: float,
        d_right: float,
        corridor_bias: float,
        overtake_active: bool,
        overtake_angle: float,
        d_flank: float = 3.0,
    ) -> Tuple[float, float, bool]:
        """Select primary Follow-The-Gap steering target, passable gap width, and blockade flag."""
        gap_threshold = 1.50
        open_mask = masked_ranges > gap_threshold
        if not np.any(open_mask):
            fallback_thresh = max(0.35, 0.60 * float(np.max(masked_ranges)))
            open_mask = masked_ranges >= fallback_thresh

        passable_width_m = 0.0
        is_blockade = False
        if not np.any(open_mask):
            best_idx = int(np.argmax(masked_ranges))
            is_blockade = (d_front_center < 2.0)
            raw_steer_rad = float(fov_angles[best_idx]) + corridor_bias * 0.5
            if r_min < 1.35:
                angle_b = float(fov_angles[min_idx])
                if abs(angle_b) < math.radians(25.0):
                    obs_side = (1.0 if angle_b >= 0.0 else -1.0) if abs(angle_b) >= math.radians(3.0) else (1.0 if d_left < d_right else -1.0)
                    raw_steer_rad -= obs_side * math.radians(16.0) * min(1.0, (1.35 - r_min) / 0.65)
            return raw_steer_rad, passable_width_m, is_blockade

        gap_ref_angle = overtake_angle if overtake_active else 0.5 * self.prev_steer_rad
        best_start, best_end = self._find_max_gap(open_mask, masked_ranges, angles=fov_angles, ref_angle=gap_ref_angle)
        gap_slice = masked_ranges[best_start : best_end + 1]
        if len(gap_slice) <= 0:
            raw_steer_rad = float(fov_angles[int(np.argmax(fov_ranges))]) + corridor_bias
            return raw_steer_rad, passable_width_m, is_blockade

        gap_angles = fov_angles[best_start : best_end + 1]
        gap_depth = min(6.0, float(np.median(gap_slice)))
        gap_span = abs(float(fov_angles[best_end] - fov_angles[best_start]))
        half_span = min(gap_span / 2.0, math.radians(75.0))
        if best_start > 0 and best_end < len(fov_ranges) - 1:
            r_lo = max(0.10, float(fov_ranges[best_start - 1]))
            r_hi = max(0.10, float(fov_ranges[best_end + 1]))
            a_lo = float(fov_angles[best_start - 1])
            a_hi = float(fov_angles[best_end + 1])
            chord_w = math.hypot(
                r_hi * math.cos(a_hi) - r_lo * math.cos(a_lo),
                r_hi * math.sin(a_hi) - r_lo * math.sin(a_lo),
            )
            passable_width_m = min(12.0, chord_w)
        else:
            passable_width_m = min(12.0, 2.0 * gap_depth * math.sin(half_span))

        # Darbogaz ve Ezilme Reddi: 0.78m altindaki gecitlere dalma
        if passable_width_m < 0.78 and d_front_center < 2.0:
            is_blockade = True
            raw_steer_rad = corridor_bias
            if r_min < 1.35:
                angle_b = float(fov_angles[min_idx])
                if abs(angle_b) < math.radians(25.0):
                    obs_side = (1.0 if angle_b >= 0.0 else -1.0) if abs(angle_b) >= math.radians(3.0) else (1.0 if d_left < d_right else -1.0)
                    raw_steer_rad -= obs_side * math.radians(16.0) * min(1.0, (1.35 - r_min) / 0.65)
            return raw_steer_rad, passable_width_m, is_blockade

        ref_target_angle = overtake_angle if overtake_active else 0.5 * self.prev_steer_rad
        angle_pen = 0.22 if overtake_active else 0.18
        capped_slice = np.minimum(gap_slice, 6.0)
        weighted_depths = capped_slice * (1.0 - angle_pen * (np.abs(gap_angles - ref_target_angle) / fov_limit))
        w_max = float(np.max(weighted_depths))
        seed_idx = int(np.argmax(weighted_depths))
        plateau_thresh = 0.94 * w_max
        lo = seed_idx
        while lo > 0 and weighted_depths[lo - 1] >= plateau_thresh:
            lo -= 1
        hi = seed_idx
        n_w = len(weighted_depths)
        while hi + 1 < n_w and weighted_depths[hi + 1] >= plateau_thresh:
            hi += 1
        p_weights = weighted_depths[lo : hi + 1]
        w_sum = float(np.sum(p_weights))
        if w_sum > 1e-6:
            best_point_angle = float(np.sum(gap_angles[lo : hi + 1] * p_weights) / w_sum)
        else:
            best_point_angle = float(gap_angles[seed_idx])

        c_sq = capped_slice * capped_slice
        w_center = c_sq * c_sq * c_sq
        w_center_sum = float(np.sum(w_center))
        if w_center_sum > 1e-6:
            gap_center_angle = float(np.sum(gap_angles * w_center) / w_center_sum)
        else:
            gap_center_angle = 0.5 * (float(gap_angles[0]) + float(gap_angles[-1]))
        base_gap_steer = 0.60 * best_point_angle + 0.40 * gap_center_angle

        bias_eff = corridor_bias
        if d_flank < 0.55 and abs(d_left - d_right) > 0.05:
            flank_rep = math.radians(5.0) * ((0.55 - d_flank) / 0.55)
            bias_eff += flank_rep if d_left > d_right else -flank_rep

        # Yakin ic duvarda (< 0.55m) duvar itmesini asla bastirma
        if min(d_left, d_right, d_flank) >= 0.55 and gap_depth > 2.2 and (base_gap_steer * bias_eff < 0.0):
            att_t = float(np.clip((abs(base_gap_steer) - math.radians(5.0)) / math.radians(10.0), 0.0, 1.0))
            bias_eff *= (1.0 - 0.70 * att_t)
        raw_steer_rad = base_gap_steer + bias_eff
        return raw_steer_rad, passable_width_m, is_blockade

    def _blend_two_lane_and_bev_steer(
        self,
        raw_steer_rad: float,
        r_min: float,
        d_front_center: float,
        d_right: float,
        detections: List[VisualDetection],
        bev_res: Optional[Dict[str, Any]],
        two_lane_active: bool,
        two_lane_cl: Optional[Dict[str, Any]],
        two_lane_solid: bool,
        two_lane_has_blocker: bool,
        tail_target_speed: Optional[float],
        overtake_active: bool,
        track_eff: Optional[Any],
        vehicle: Optional[Any],
        d_left: float = 1.2,
        open_road_steer_override: Optional[float] = None,
    ) -> float:
        """Blend right-lane guidance on two-lane tracks and BEV white-line steering when clear."""
        if two_lane_active and two_lane_cl is not None and (tail_target_speed is not None or (not overtake_active and not two_lane_has_blocker)):
            target_lat = -0.42
            lat_err_m = float(two_lane_cl["lateral_error"])
            la_idx = int(two_lane_cl["lookahead_idx"]) % len(track_eff.centerline)
            la_cx, la_cy = track_eff.centerline[la_idx]
            la_tx = float(track_eff.tangents[la_idx][0])
            la_ty = float(track_eff.tangents[la_idx][1])
            la_norm = math.hypot(la_tx, la_ty) or 1.0
            la_tx /= la_norm
            la_ty /= la_norm
            rl_x = float(la_cx) - la_ty * target_lat
            rl_y = float(la_cy) + la_tx * target_lat
            rl_goal = math.atan2(rl_y - float(vehicle.y), rl_x - float(vehicle.x))
            wheelbase_rl = max(0.15, float(getattr(vehicle, "L", self.wheelbase_m)))
            actual_ld_rl = max(0.8, math.hypot(rl_x - float(vehicle.x), rl_y - float(vehicle.y)))
            alpha_rl = (rl_goal - float(vehicle.heading) + math.pi) % (2.0 * math.pi) - math.pi
            rl_steer = math.atan2(2.0 * wheelbase_rl * math.sin(alpha_rl), actual_ld_rl)
            rl_steer += float(np.clip(0.14 * (target_lat - lat_err_m), -math.radians(6.0), math.radians(6.0)))
            soft_lift_lat = float(np.clip((-0.48 - lat_err_m) / 0.18, 0.0, 1.0)) * math.radians(3.5)
            soft_lift_wall = float(np.clip((0.54 - d_right) / 0.16, 0.0, 1.0)) * math.radians(4.5)
            if soft_lift_lat > 0.0 or soft_lift_wall > 0.0:
                rl_steer = max(rl_steer, max(soft_lift_lat, soft_lift_wall) - math.radians(1.5))
            rl_steer = float(np.clip(rl_steer, -self.max_steer_rad, self.max_steer_rad))
            blend_w = 0.72 if (two_lane_solid and lat_err_m > 0.16) else 0.56
            if r_min < 0.75:
                blend_w *= max(0.15, (r_min - 0.35) / 0.40)
            raw_steer_rad = (1.0 - blend_w) * raw_steer_rad + blend_w * rl_steer

        cone_detected = any(d.cls_id == 2 and getattr(d, "lidar_confirmed", True) for d in detections)
        cone_blocking_open_road = any(
            d.cls_id == 2
            and getattr(d, "lidar_confirmed", True)
            and float(getattr(d, "distance_m", 99.0)) < 2.2
            and abs(float(getattr(d, "angle_rad", 0.0))) < math.radians(28.0)
            for d in detections
        )
        open_road_env = (
            (not two_lane_active)
            and (track_eff is None)
            and (bev_res is not None or open_road_steer_override is not None)
            and (d_left > 1.75)
            and (d_right > 1.75)
            and (r_min > 1.05)
        )
        if open_road_env and (not cone_blocking_open_road) and open_road_steer_override is not None:
            open_clr = float(np.clip((r_min - 1.05) / 0.55, 0.35, 1.0))
            bev_w = 0.94 * open_clr
            raw_steer_rad = bev_w * float(open_road_steer_override) + (1.0 - bev_w) * raw_steer_rad
        elif open_road_env and (not cone_blocking_open_road) and bev_res is not None and bev_res.get("valid"):
            open_clr = float(np.clip((r_min - 1.05) / 0.55, 0.25, 1.0))
            base_w = 0.88 if bev_res.get("mode") == "BOTH_LINES" else 0.78
            bev_w = base_w * open_clr
            raw_steer_rad = bev_w * float(bev_res["steer_rad"]) + (1.0 - bev_w) * raw_steer_rad
        elif (
            not cone_detected
            and bev_res is not None
            and bev_res.get("mode") == "BOTH_LINES"
            and r_min > 2.0
            and d_front_center > 2.6
            and bev_res["valid"]
        ):
            clr_factor = min(
                float(np.clip((r_min - 2.0) / 0.6, 0.0, 1.0)),
                float(np.clip((d_front_center - 2.6) / 0.8, 0.0, 1.0)),
            )
            bev_w = (0.14 if two_lane_active else 0.18) * clr_factor
            raw_steer_rad = bev_w * bev_res["steer_rad"] + (1.0 - bev_w) * raw_steer_rad
        return raw_steer_rad

    def _lookup_delayed_steer(self, fallback_steer: float) -> float:
        """Smith Predictor: return steering command emitted ~control_delay_sec ago."""
        if self.control_delay_sec <= 1e-4 or not self._steer_cmd_history:
            return float(fallback_steer)
        target_t = self._ctrl_time - self.control_delay_sec
        best_steer = float(self._steer_cmd_history[0][1])
        best_err = abs(self._steer_cmd_history[0][0] - target_t)
        for ts, st in self._steer_cmd_history:
            err = abs(ts - target_t)
            if err <= best_err:
                best_err = err
                best_steer = float(st)
        return best_steer

    def _filter_and_limit_steering(
        self,
        raw_steer_rad: float,
        current_speed_mps: float,
        dt: float,
        r_min: float,
        overtake_active: bool,
        yaw_rate_rad_s: Optional[float] = None,
        open_road_env: bool = False,
    ) -> Tuple[float, float]:
        """Apply speed attenuation, physical envelope, Smith-aligned slip & active IMU yaw damping, EMA, and slew clamp."""
        dt_safe = max(0.002, min(0.20, float(dt)))
        speed_f = max(0.0, float(current_speed_mps))
        raw_in = float(raw_steer_rad)
        if not overtake_active and r_min > 1.0:
            small_blend = 1.0 - float(np.clip((abs(raw_steer_rad) - math.radians(10.0)) / math.radians(3.0), 0.0, 1.0))
            speed_atten = 1.0 / (1.0 + 0.08 * max(0.0, speed_f - 2.5))
            raw_steer_rad *= (1.0 - small_blend) + small_blend * speed_atten

        if open_road_env and abs(raw_steer_rad) < math.radians(1.0):
            raw_steer_rad *= abs(raw_steer_rad) / math.radians(1.0)

        if self._has_prev_steer:
            deriv_src = raw_in if (open_road_env or self.control_delay_sec > 1e-4) else raw_steer_rad
            raw_dsteer = float(np.clip((deriv_src - self._prev_raw_steer_rad) / dt_safe, -8.0, 8.0))
            alpha_d_filt = 1.0 - math.exp(-dt_safe / 0.08)
            self._steer_deriv_lpf += alpha_d_filt * (raw_dsteer - self._steer_deriv_lpf)
            # Zero-lag internal sim keeps mild lead; delayed/Unity/open-road loops use ESC yaw damping instead.
            if (not overtake_active) and r_min > 0.9 and (not open_road_env) and self.control_delay_sec <= 1e-4:
                raw_steer_rad += float(np.clip(0.045 * self._steer_deriv_lpf, -math.radians(3.5), math.radians(3.5)))
        else:
            self._steer_deriv_lpf = 0.0
        self._prev_raw_steer_rad = raw_in if (open_road_env or self.control_delay_sec > 1e-4) else raw_steer_rad

        eff_max_steer = self.max_steer_rad
        if (open_road_env or self.control_delay_sec > 0.0) and speed_f > 3.2 and r_min > 1.1 and not overtake_active:
            phys_max = math.atan2(11.5 * max(0.15, self.wheelbase_m), speed_f * speed_f)
            eff_max_steer = min(self.max_steer_rad, max(math.radians(8.0), phys_max))
            raw_steer_rad = float(np.clip(raw_steer_rad, -eff_max_steer, eff_max_steer))

        if r_min < 0.95 or overtake_active:
            tau_steer = 0.030
        elif open_road_env:
            tau_steer = 0.065
        else:
            tau_steer = 0.065

        if r_min < 0.65:
            slew_mult = 2.30
        elif r_min < 0.90 or overtake_active:
            slew_mult = 1.50
        else:
            slew_mult = 1.0
        max_rate = self.max_steer_rate_rad_s * slew_mult
        max_delta = max_rate * dt_safe

        if not self._has_prev_steer:
            ema_cold = 0.80 if (r_min < 0.95 or overtake_active) else 0.75
            base_steer = float(
                np.clip(
                    ema_cold * raw_steer_rad + (1.0 - ema_cold) * self._prev_base_steer_rad,
                    -eff_max_steer,
                    eff_max_steer,
                )
            )
        else:
            alpha_dt = 1.0 - math.exp(-dt_safe / tau_steer)
            base_steer = alpha_dt * raw_steer_rad + (1.0 - alpha_dt) * self._prev_base_steer_rad
            delta_b = base_steer - self._prev_base_steer_rad
            if abs(delta_b) > max_delta:
                base_steer = self._prev_base_steer_rad + math.copysign(max_delta, delta_b)
            base_steer = float(np.clip(base_steer, -eff_max_steer, eff_max_steer))
        self._prev_base_steer_rad = base_steer

        self._ctrl_time += dt_safe
        delayed_steer = self._lookup_delayed_steer(base_steer)
        target_slip_delta = 0.0
        if yaw_rate_rad_s is not None and math.isfinite(float(yaw_rate_rad_s)):
            yaw_meas = float(yaw_rate_rad_s)
            if speed_f > 1.5:
                comp_steer = self.slip_estimator.slip_compensated_steer(
                    delayed_steer,
                    speed_f,
                    yaw_meas,
                    max_steer_rad=self.max_steer_rad,
                    dt=dt_safe,
                )
                target_slip_delta = comp_steer - delayed_steer
            if speed_f > 1.2 and (open_road_env or self.control_delay_sec > 0.0):
                r_expected = speed_f * math.tan(delayed_steer) / max(0.15, self.wheelbase_m)
                yaw_err = float(np.clip(yaw_meas - r_expected, -2.5, 2.5))
                yaw_damp = float(np.clip(-0.085 * yaw_err, -math.radians(6.0), math.radians(6.0)))
                target_slip_delta += yaw_damp

        if not self._has_prev_steer:
            self._slip_delta_lpf = target_slip_delta
            steer_rad = float(np.clip(base_steer + self._slip_delta_lpf, -eff_max_steer, eff_max_steer))
        else:
            alpha_slip = 1.0 - math.exp(-dt_safe / 0.045)
            self._slip_delta_lpf += alpha_slip * (target_slip_delta - self._slip_delta_lpf)
            steer_rad = base_steer + self._slip_delta_lpf
            delta_s = steer_rad - self.prev_steer_rad
            if abs(delta_s) > max_delta:
                steer_rad = self.prev_steer_rad + math.copysign(max_delta, delta_s)
            steer_rad = float(np.clip(steer_rad, -eff_max_steer, eff_max_steer))

        self.prev_steer_rad = steer_rad
        self._has_prev_steer = True
        self._steer_cmd_history.append((self._ctrl_time, steer_rad))
        steer_norm = float(np.clip(steer_rad / self.max_steer_rad, -1.0, 1.0))
        return steer_rad, steer_norm

    def _estimate_curved_corridor_clearance(
        self,
        proc_ranges: np.ndarray,
        angles: np.ndarray,
        steer_rad: float,
        r_min: float,
        vehicle: Optional[Any] = None,
    ) -> Tuple[float, float, float]:
        """Project Ackermann circular-arc trajectory corridor to measure tangent and arc clearance."""
        corridor_half = math.radians(11.0)
        corridor_mask = (angles >= steer_rad - corridor_half) & (angles <= steer_rad + corridor_half)
        corridor_ranges = proc_ranges[corridor_mask]
        d_corridor = float(np.percentile(corridor_ranges, 20)) if len(corridor_ranges) > 0 else r_min
        cone_min_corridor = float(np.min(corridor_ranges)) if len(corridor_ranges) > 0 else r_min
        d_min_corridor = cone_min_corridor
        d_curve_open = min(6.0, float(d_corridor))
        if len(proc_ranges) > 0:
            wheelbase_m = max(0.15, float(getattr(vehicle, "L", self.wheelbase_m))) if vehicle is not None else self.wheelbase_m
            car_len = max(0.20, float(getattr(vehicle, "length", self.car_length_m))) if vehicle is not None else self.car_length_m
            front_overhang = 0.5 * car_len
            kappa = math.tan(steer_rad) / wheelbase_m
            fwd_pred_mask = (angles >= -math.radians(55.0)) & (angles <= math.radians(55.0))
            if np.any(fwd_pred_mask):
                r_p = proc_ranges[fwd_pred_mask]
                a_p = angles[fwd_pred_mask]
                x_p = r_p * np.cos(a_p)
                y_p = r_p * np.sin(a_p)
                if abs(kappa) > 1e-3:
                    radius_r = 1.0 / kappa
                    arc_err = np.abs(np.hypot(x_p, y_p - radius_r) - abs(radius_r))
                    outer_corner_r = math.hypot(front_overhang, abs(radius_r) + 0.5 * self.car_width_m + 0.04)
                    overhang_extra = max(0.0, outer_corner_r - (abs(radius_r) + 0.5 * self.car_width_m + 0.04))
                else:
                    arc_err = np.abs(y_p - 0.5 * kappa * (x_p * x_p))
                    overhang_extra = 0.0
                tube_half_w = 0.5 * self.car_width_m + 0.02 + (overhang_extra if abs(steer_rad) > 0.08 else 0.0)
                if abs(steer_rad) > 0.06:
                    in_curve_tube = (x_p > 0.05) & (r_p < 2.2) & (arc_err < tube_half_w)
                    if np.any(in_curve_tube):
                        d_min_corridor = float(np.min(r_p[in_curve_tube]))
                    else:
                        d_min_corridor = cone_min_corridor
                in_pred_tube = (x_p > 0.15) & (arc_err < (0.30 + overhang_extra))
                if np.any(in_pred_tube):
                    d_curve_open = min(6.0, float(np.min(r_p[in_pred_tube])))
        return d_corridor, d_min_corridor, d_curve_open

    @staticmethod
    def _compute_adaptive_curve_brake_speed(
        d_curve_open: float,
        corridor_width_m: float,
        current_speed_mps: float = 0.0,
        lag_sec: float = 0.0,
    ) -> Optional[float]:
        """
        Compute width-adaptive predictive curve-braking speed limit.

        Narrow chicanes (< 2.4m) apply conservative decel, larger margin, and earlier
        lookahead trigger during corner approach (`entry_ramp` above 1.25m) while
        keeping baseline agility when already weaving close past obstacles; wide
        sweeping corners (>= 2.4m) permit higher safe entry speeds without spurious
        braking while preserving close-wall stopping safety.
        """
        d_open = float(d_curve_open)
        w = float(corridor_width_m)
        lag_dist = max(0.0, float(current_speed_mps)) * max(0.0, float(lag_sec))
        if w < 2.40:
            t = float(np.clip((w - 1.20) / 1.20, 0.0, 1.0))
            entry_ramp = float(np.clip((d_open - 1.25) / 0.85, 0.0, 1.0))
            curve_decel = 3.80 - 1.15 * (1.0 - t) * entry_ramp
            curve_margin = 0.55 + 0.22 * (1.0 - t) * entry_ramp
            trigger_dist = 4.50 + 0.65 * (1.0 - t) + lag_dist
        else:
            t = float(np.clip((w - 2.40) / 1.20, 0.0, 1.0))
            # Preserve full baseline braking margin when an obstacle is closely inside the arc (< 1.95m)
            open_ramp = float(np.clip((d_open - 1.95) / 0.65, 0.0, 1.0))
            curve_decel = 3.80 + 1.20 * t * open_ramp
            curve_margin = 0.55 - 0.10 * t * open_ramp
            trigger_dist = 4.50 - 0.90 * t + lag_dist

        if d_open >= trigger_dist:
            return None
        return math.sqrt(2.0 * curve_decel * max(0.25, d_open - curve_margin - lag_dist))

    def _compute_friction_circle_grip_cap(
        self,
        steer_rad: float,
        current_speed_mps: float,
        v_target_pre_grip: float,
        dt: float = 0.02,
        wheelbase_m: Optional[float] = None,
    ) -> float:
        """Compute physical lateral tire grip speed cap from friction circle vs mu * g."""
        wb = max(0.15, float(wheelbase_m if wheelbase_m is not None else self.wheelbase_m))
        kappa = abs(math.tan(float(steer_rad))) / wb
        a_total_max = max(1.0, self.tire_grip_mu * 9.81)
        v_ss = math.sqrt(a_total_max / max(0.05, abs(kappa)))
        v_eff = min(float(v_target_pre_grip), v_ss)
        dt_eff = max(0.18, float(dt) + self.esc_lag_sec)
        if v_eff < current_speed_mps - 0.05:
            a_lon = min(0.80 * a_total_max, (current_speed_mps - v_eff) / dt_eff)
        elif v_eff > current_speed_mps + 0.05:
            a_lon = min(4.5, (v_eff - current_speed_mps) / max(0.20, dt_eff))
        else:
            a_lon = 0.0
        long_sq = min(a_lon * a_lon, 0.70 * a_total_max * a_total_max)
        a_lat_avail = math.sqrt(max(0.5, a_total_max * a_total_max - long_sq))
        return math.sqrt(a_lat_avail / max(0.05, abs(kappa)))

    def _compute_target_speed_and_pedals(
        self,
        now: float,
        steer_rad: float,
        current_speed_mps: float,
        d_corridor: float,
        d_curve_open: float,
        d_flank: float,
        d_front_q: float,
        corridor_width_m: float,
        r_min: float,
        passable_width_m: float,
        is_blockade: bool,
        overtake_active: bool,
        ped_or_red_stop: bool,
        speed_mult: float,
        tail_target_speed: Optional[float],
        dt: float = 0.02,
        wheelbase_m: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        """Compute target speed with curved/flank/grip/semantic caps and convert to throttle/brake commands."""
        dt_safe = max(0.002, min(0.20, float(dt)))
        lag_sec = self.esc_lag_sec + dt_safe
        lag_dist = max(0.0, float(current_speed_mps)) * lag_sec

        dist_factor = min(1.0, max(0.20, d_corridor / self.d_lookahead_m))
        steer_factor = math.exp(-self.k_steer * abs(steer_rad))
        highway_scale = min(1.30, self.throttle_max / 0.50)
        effective_vmax = self.v_max_mps * highway_scale

        if passable_width_m >= 0.85 and d_corridor > 2.4 and r_min > 1.0:
            dist_factor = max(dist_factor, 0.72)

        if is_blockade:
            v_target = 1.20 * min(1.15, highway_scale)
        else:
            v_target = (self.v_min_mps + (effective_vmax - self.v_min_mps) * steer_factor * dist_factor) * speed_mult
            if overtake_active and r_min > 1.15:
                v_target = max(v_target, min(3.8 * highway_scale, effective_vmax * 0.70))
            if now < self.priority_until and speed_mult >= 1.0 and not self.stop_approach_active:
                p_min = float(self.semantics.get("priority_min_speed_mps", 4.2)) * highway_scale
                p_curve_floor = p_min * math.exp(-1.55 * abs(steer_rad))
                p_safe_cap = math.sqrt(2.0 * 2.5 * max(0.14, d_corridor - 0.45))
                v_target = max(v_target, min(p_curve_floor, p_safe_cap))

        # Kinematik fren mesafesi korumasi (ESC gecikme mesafesi dahil)
        v_brake_cap = math.sqrt(2.0 * 3.5 * max(0.10, d_corridor - 0.42 - lag_dist))
        v_target = min(v_target, v_brake_cap)

        # Genislige uyumlu kavisli Ackermann koridoru boyunca ongorulu viraj frenlemesi
        if not ped_or_red_stop:
            v_curve_brake = self._compute_adaptive_curve_brake_speed(
                d_curve_open,
                corridor_width_m,
                current_speed_mps=current_speed_mps,
                lag_sec=lag_sec,
            )
            if v_curve_brake is not None:
                v_target = min(v_target, v_curve_brake)

        # Kutu/engel yanindan gecerken (on-ceyrekte yakin engel ve yanda d_flank < 0.70m varsa) hizi sinirla
        if d_front_q < 1.35 and d_flank < 0.70:
            flank_speed_cap = min(2.85, 1.85 + 1.35 * max(0.0, d_front_q - 0.35))
            if d_flank < 0.50:
                flank_speed_cap = min(flank_speed_cap, 2.30)
            v_target = min(v_target, flank_speed_cap)

        if self.stop_approach_active:
            stop_cap = max(0.75, min(1.50, 1.35 * (self.stop_approach_dist - 1.15)))
            v_target = min(v_target, stop_cap)
        if now < self.crosswalk_cap_until:
            v_target = min(v_target, 2.4)
        if now < self.ped_creep_until:
            v_target = min(v_target, 0.38)
        if tail_target_speed is not None:
            v_target = min(v_target, float(tail_target_speed))

        # Fiziksel yanal lastik tutunma ve surtunme dairesi siniri
        v_grip = self._compute_friction_circle_grip_cap(
            steer_rad=steer_rad,
            current_speed_mps=current_speed_mps,
            v_target_pre_grip=v_target,
            dt=dt_safe,
            wheelbase_m=wheelbase_m,
        )
        v_target = min(v_target, v_grip)
        v_target = float(np.clip(v_target, 0.0, effective_vmax))

        speed_err = v_target - current_speed_mps
        if v_target <= 0.05 or speed_mult <= 0.0:
            throttle_norm = 0.0
            brake_norm = float(np.clip(0.35 + max(0.0, float(current_speed_mps)) / 4.0, 0.35, 0.95))
        elif v_target < current_speed_mps - 0.35:
            throttle_norm = 0.0
            brake_norm = float(np.clip((current_speed_mps - v_target) / 4.0, 0.15, 0.90))
        else:
            raw_throttle = ((v_target / max(1.0, effective_vmax)) * self.throttle_max + 0.18 * speed_err) * speed_mult
            throttle_norm = float(np.clip(raw_throttle, 0.10 * speed_mult, self.throttle_max))
            brake_norm = 0.0
        self.last_cmd_throttle = throttle_norm
        return v_target, throttle_norm, brake_norm

    def compute_lidar_camera_control(
        self,
        ranges: np.ndarray,
        angle_min: float,
        angle_max: float,
        current_speed_mps: float,
        camera_frame_bgr: Optional[np.ndarray] = None,
        opponent_rel_xy: Optional[Tuple[float, float]] = None,
        dt: Optional[float] = None,
        track: Optional[Any] = None,
        vehicle: Optional[Any] = None,
        obstacles: Optional[List[Any]] = None,
        yaw_rate_rad_s: Optional[float] = None,
        opponents_rel_xy: Optional[List[Tuple[float, float]]] = None,
        strict_stop_hold: Optional[bool] = None,
    ) -> ControlOutput:
        """
        2B LiDAR taraması ve opsiyonel RGB kamera görüntüsünü birleştirerek
        direksiyon (radyan / normalize) ve hız/gaz komutlarını üretir.
        """
        wall_now = time.monotonic()
        if dt is None:
            dt = max(0.005, min(0.2, wall_now - self.last_step_ts))
            self._clock = wall_now
        else:
            dt = float(dt)
            self._clock += dt
        self.last_step_ts = wall_now
        now = self._clock

        yaw_delta_rad = 0.0
        if vehicle is not None and getattr(vehicle, "heading", None) is not None:
            h_val = float(vehicle.heading)
            if self._last_vehicle_heading is not None:
                yaw_delta_rad = (h_val - self._last_vehicle_heading + math.pi) % (2.0 * math.pi) - math.pi
            self._last_vehicle_heading = h_val
        elif yaw_rate_rad_s is not None and math.isfinite(float(yaw_rate_rad_s)):
            yaw_delta_rad = float(yaw_rate_rad_s) * dt
        elif vehicle is not None and getattr(vehicle, "yaw_rate_rps", None) is not None:
            yaw_delta_rad = float(vehicle.yaw_rate_rps) * dt
        else:
            yaw_delta_rad = (float(current_speed_mps) / self.wheelbase_m) * math.tan(self.prev_steer_rad) * dt

        detections, detections_fresh, bev_res = self._run_camera_perception_and_bev(camera_frame_bgr)

        lidar_prep = self._preprocess_lidar_scan(ranges, angle_min, angle_max)
        if lidar_prep is None:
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
        proc_ranges, angles, angle_inc = lidar_prep

        dynamic_margin_scale = 1.0
        if camera_frame_bgr is not None:
            if detections_fresh or self._last_tracked_detections is None:
                had_raw = bool(detections)
                dynamic_margin_scale = self._fuse_detections_with_lidar(detections, proc_ranges, angles)
                self._last_tracked_detections = self._apply_temporal_tracking(
                    detections, camera_frame_bgr
                )
                if not had_raw and self._last_tracked_detections:
                    dynamic_margin_scale = max(
                        dynamic_margin_scale,
                        self._fuse_detections_with_lidar(self._last_tracked_detections, proc_ranges, angles),
                    )
                self._last_fresh_tracked_detections = [replace(d) for d in self._last_tracked_detections]
                detections = [replace(d) for d in self._last_tracked_detections]
            elif self._last_tracked_detections:
                detections = [replace(d) for d in self._last_tracked_detections]
                dynamic_margin_scale = self._fuse_detections_with_lidar(detections, proc_ranges, angles)

        stop_sign_hold, ped_or_red_stop, speed_mult, sign_rule_str = self._evaluate_semantic_rules(
            now=now,
            detections=detections,
            proc_ranges=proc_ranges,
            angles=angles,
            current_speed_mps=current_speed_mps,
            yaw_delta_rad=yaw_delta_rad,
            dt=dt,
            strict_stop_hold=strict_stop_hold,
        )

        rivals_xy: List[Tuple[float, float]] = []
        if opponent_rel_xy is not None:
            rivals_xy.append(opponent_rel_xy)
        if opponents_rel_xy:
            rivals_xy.extend(opponents_rel_xy)
        for ox, oy in rivals_xy:
            opp_dist = math.hypot(ox, oy)
            if ox > -0.25 and 0.2 < opp_dist < 5.0:
                opp_angle = math.atan2(oy, ox)
                opp_sector = np.abs(angles - opp_angle) < math.atan2(0.28, opp_dist)
                proc_ranges[opp_sector] = np.minimum(proc_ranges[opp_sector], opp_dist)
                dynamic_margin_scale = max(dynamic_margin_scale, 1.35)

        is_intentionally_stopped = stop_sign_hold or ped_or_red_stop or (now < self.parking_until)
        recovery_out = self._step_recovery_fsm(
            now=now,
            dt=dt,
            proc_ranges=proc_ranges,
            angles=angles,
            current_speed_mps=current_speed_mps,
            is_intentionally_stopped=is_intentionally_stopped,
            detections=detections,
        )
        if recovery_out is not None:
            return recovery_out

        fov_angles, fov_ranges, _raw_fov, masked_ranges, fov_limit, min_idx, r_min = self._build_masked_fov_ranges(
            now=now,
            proc_ranges=proc_ranges,
            angles=angles,
            angle_inc=angle_inc,
            current_speed_mps=current_speed_mps,
            dynamic_margin_scale=dynamic_margin_scale,
        )

        corridor = self._estimate_corridor_clearance(proc_ranges, angles)
        d_front_center = corridor["d_front_center"]
        d_left = corridor["d_left"]
        d_right = corridor["d_right"]

        (
            overtake_active,
            overtake_angle,
            corridor_bias,
            two_lane_active,
            two_lane_cl,
            two_lane_solid,
            two_lane_has_blocker,
            tail_target_speed,
            track_eff,
        ) = self._plan_overtake_and_two_lane(
            now=now,
            proc_ranges=proc_ranges,
            angles=angles,
            detections=detections,
            d_front_center=d_front_center,
            d_left=d_left,
            d_right=d_right,
            corridor_bias=corridor["corridor_bias"],
            track=track,
            vehicle=vehicle,
            obstacles=obstacles,
        )

        raw_steer_rad, passable_width_m, is_blockade = self._select_gap_steering(
            fov_angles=fov_angles,
            fov_ranges=fov_ranges,
            masked_ranges=masked_ranges,
            fov_limit=fov_limit,
            r_min=r_min,
            min_idx=min_idx,
            d_front_center=d_front_center,
            d_left=d_left,
            d_right=d_right,
            corridor_bias=corridor_bias,
            overtake_active=overtake_active,
            overtake_angle=overtake_angle,
            d_flank=corridor["d_flank"],
        )

        open_road_env_instant = (
            (not two_lane_active)
            and (track_eff is None)
            and (camera_frame_bgr is not None)
            and (d_left > 1.75)
            and (d_right > 1.75)
            and (r_min > 1.05)
        )
        if open_road_env_instant:
            self._open_road_latch_sec = 4.0
        else:
            self._open_road_latch_sec = max(0.0, self._open_road_latch_sec - max(0.002, float(dt)))
        in_open_road_session = open_road_env_instant or (
            self._open_road_latch_sec > 0.0
            and (not two_lane_active)
            and (track_eff is None)
            and (camera_frame_bgr is not None)
        )
        open_road_env = open_road_env_instant or (in_open_road_session and r_min > 1.05)
        if open_road_env or self.control_delay_sec > 1e-4:
            yr_obs = (
                float(yaw_rate_rad_s)
                if (yaw_rate_rad_s is not None and math.isfinite(float(yaw_rate_rad_s)))
                else (float(current_speed_mps) * math.tan(self.prev_steer_rad) / max(0.15, self.wheelbase_m))
            )
            self._obs_delay_comp.record(self._ctrl_time, float(current_speed_mps), yr_obs)

        cone_blocking_open_road = any(
            d.cls_id == 2
            and getattr(d, "lidar_confirmed", True)
            and float(getattr(d, "distance_m", 99.0)) < 2.2
            and abs(float(getattr(d, "angle_rad", 0.0))) < math.radians(28.0)
            for d in detections
        )
        open_road_steer_override: Optional[float] = None
        open_road_v_cap: Optional[float] = None
        open_road_status: Optional[str] = None
        if open_road_env and (not cone_blocking_open_road):
            if bev_res is not None and bev_res.get("valid"):
                lat_err_in = float(bev_res.get("lat_err_m", 0.0))
                hdg_err_in = float(bev_res.get("heading_err_rad", 0.0))
                curv_in = float(bev_res.get("curvature_1pm", 0.0))
                if self.control_delay_sec > 1e-4:
                    obs_lag = 0.5 * self.control_delay_sec
                    lat_err_in, hdg_err_in = self._obs_delay_comp.compensate_lane_error(
                        lat_err_m=lat_err_in,
                        heading_err_rad=hdg_err_in,
                        curvature_1pm=curv_in,
                        t_obs=self._ctrl_time - obs_lag,
                        t_now=self._ctrl_time,
                    )
                lqr_out = self.open_road_lqr.compute(
                    lat_err_m=lat_err_in,
                    heading_err_rad=hdg_err_in,
                    curvature_1pm=curv_in,
                    speed_mps=float(current_speed_mps),
                    dt=float(dt),
                    yaw_rate_rad_s=yaw_rate_rad_s,
                    max_steer_rad=self.max_steer_rad,
                    single_line_mode=(bev_res.get("mode") != "BOTH_LINES"),
                    far_heading_err_rad=float(bev_res.get("far_heading_err_rad", 0.0)),
                )
                open_road_steer_override = float(lqr_out["steer_rad"])
                open_road_v_cap = float(lqr_out["v_cap_mps"])
                self._last_open_bev_steer = open_road_steer_override
                self._last_open_bev_vcap = open_road_v_cap
                self._open_bev_hold_sec = 0.75
                open_road_status = f"4S-DARE-LQR ({bev_res.get('mode')})"
            elif self._open_bev_hold_sec > 0.0:
                self._open_bev_hold_sec = max(0.0, self._open_bev_hold_sec - max(0.002, float(dt)))
                open_road_steer_override = 0.94 * self._last_open_bev_steer
                open_road_v_cap = 1.65
                open_road_status = "4S-DARE-LQR (HOLD)"
            else:
                open_road_v_cap = 1.65
                open_road_status = "OPEN-ROAD SAFE (NO_LINE)"
        if in_open_road_session and open_road_v_cap is None:
            open_road_v_cap = 2.0
            open_road_status = "OPEN-ROAD OBSTACLE CAP (FTG)"

        raw_steer_rad = self._blend_two_lane_and_bev_steer(
            raw_steer_rad=raw_steer_rad,
            r_min=r_min,
            d_front_center=d_front_center,
            d_right=d_right,
            detections=detections,
            bev_res=bev_res,
            two_lane_active=two_lane_active,
            two_lane_cl=two_lane_cl,
            two_lane_solid=two_lane_solid,
            two_lane_has_blocker=two_lane_has_blocker,
            tail_target_speed=tail_target_speed,
            overtake_active=overtake_active,
            track_eff=track_eff,
            vehicle=vehicle,
            d_left=d_left,
            open_road_steer_override=open_road_steer_override,
        )

        steer_rad, steer_norm = self._filter_and_limit_steering(
            raw_steer_rad=raw_steer_rad,
            current_speed_mps=current_speed_mps,
            dt=dt,
            r_min=r_min,
            overtake_active=overtake_active,
            yaw_rate_rad_s=yaw_rate_rad_s,
            open_road_env=open_road_env,
        )

        d_corridor, d_min_corridor, d_curve_open = self._estimate_curved_corridor_clearance(
            proc_ranges=proc_ranges,
            angles=angles,
            steer_rad=steer_rad,
            r_min=r_min,
            vehicle=vehicle,
        )

        v_eff = max(0.10, abs(current_speed_mps))
        ttc_sec = d_min_corridor / v_eff

        v_pos = max(0.0, float(current_speed_mps))
        d_stop = v_pos * (self.esc_lag_sec + dt) + (v_pos * v_pos) / (2.0 * 8.0) + 0.25
        d_gate = max(0.58, d_stop)
        is_emergency = False
        if ped_or_red_stop:
            is_emergency = True
        elif ttc_sec < self.ttc_brake_sec and current_speed_mps > 0.5:
            if d_min_corridor < d_gate or (passable_width_m < 0.55 and d_min_corridor < max(0.68, d_stop)):
                is_emergency = True
        elif d_min_corridor < 0.27:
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
                emergency_brake=bool(ped_or_red_stop or stop_sign_hold or is_emergency),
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

        wb_eff = max(0.15, float(getattr(vehicle, "L", self.wheelbase_m))) if vehicle is not None else self.wheelbase_m
        v_target, throttle_norm, brake_norm = self._compute_target_speed_and_pedals(
            now=now,
            steer_rad=steer_rad,
            current_speed_mps=current_speed_mps,
            d_corridor=d_corridor,
            d_curve_open=d_curve_open,
            d_flank=corridor["d_flank"],
            d_front_q=corridor["d_front_q"],
            corridor_width_m=corridor["corridor_width_m"],
            r_min=r_min,
            passable_width_m=passable_width_m,
            is_blockade=is_blockade,
            overtake_active=overtake_active,
            ped_or_red_stop=ped_or_red_stop,
            speed_mult=speed_mult,
            tail_target_speed=tail_target_speed,
            dt=dt,
            wheelbase_m=wb_eff,
        )

        status_msg = sign_rule_str if sign_rule_str else f"FTG + CASCADE YOLO (T_MAX={self.throttle_max:.2f})"
        if open_road_v_cap is not None:
            v_bev_cap = open_road_v_cap
            if v_target > v_bev_cap:
                v_target = v_bev_cap
                if current_speed_mps > v_bev_cap + 0.15:
                    throttle_norm = 0.0
                    brake_norm = min(0.80, max(0.18, 0.55 * (current_speed_mps - v_bev_cap)))
                elif current_speed_mps > v_bev_cap:
                    throttle_norm = 0.0
                    brake_norm = 0.0
                else:
                    throttle_norm = min(
                        throttle_norm,
                        max(0.12, (v_bev_cap / max(1.0, self.v_max_mps)) * self.throttle_max),
                    )
            if not sign_rule_str and open_road_status:
                status_msg = open_road_status
        if dynamic_margin_scale > 1.0 and not sign_rule_str:
            status_msg = f"YOLO ENGEL SOLLAMA (GENISLIK={passable_width_m:.2f}m)"

        return ControlOutput(
            steering_rad=round(steer_rad, 4),
            steering_norm=round(steer_norm, 4),
            target_speed_mps=round(v_target, 3),
            throttle_norm=round(throttle_norm, 4),
            brake_norm=round(brake_norm, 4),
            ttc_sec=round(min(99.9, ttc_sec), 2),
            min_front_dist_m=round(d_min_corridor, 2),
            emergency_brake=False,
            in_recovery=False,
            status_text=status_msg,
            detections=detections,
        )

    @staticmethod
    def _symmetric_ridge_2d(img_f: np.ndarray, dx: int, dy: int) -> np.ndarray:
        """Yatay ve dikey iki taraflı simetrik sırt filtresi; ince şerit boyasını duvar/gölge/parlama kenarlarından ayırır."""
        h, w = img_f.shape
        fl_l = np.pad(img_f, ((0, 0), (dx, 0)), mode="edge")[:, :w]
        fl_r = np.pad(img_f, ((0, 0), (0, dx)), mode="edge")[:, dx:]
        ridge_h = np.minimum(img_f - fl_l, img_f - fl_r)

        fl_u = np.pad(img_f, ((dy, 0), (0, 0)), mode="edge")[:h, :]
        fl_d = np.pad(img_f, ((0, dy), (0, 0)), mode="edge")[dy:, :]
        ridge_v = np.minimum(img_f - fl_u, img_f - fl_d)
        return np.maximum(ridge_h, ridge_v)

    def _extract_donkey_lane_vision(
        self,
        frame_bgr: np.ndarray,
        speed: float,
        bev_res: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, float, float]:
        """
        Simetrik sırt filtresi + iğne deliği perspektif kalibrasyonlu ve ufuk odaklı boyalı şerit takipçisi.
        OpenCVHUD görselleştirmesi için `last_bev_info` alanını da günceller.
        Döndürür: (base_steer, turn_severity, confidence)
        """
        if frame_bgr is None or frame_bgr.size == 0:
            self.last_bev_info = None
            return 0.0, 0.0, 0.0

        if bev_res is None:
            bev_res = self.bev_tracker.process_frame(frame_bgr, max_steer_rad=self.max_steer_rad)
        self.last_bev_info = bev_res

        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        b_ch = frame_bgr[:, :, 0].astype(np.float32)
        r_ch = frame_bgr[:, :, 2].astype(np.float32)
        rb = r_ch - b_ch

        dx_s = max(3, int(round(w * 0.025)))
        dx_l = max(6, int(round(w * 0.056)))
        dy_s = max(3, int(round(h * 0.035)))
        rg_g = np.maximum(self._symmetric_ridge_2d(gray, dx_s, dy_s), self._symmetric_ridge_2d(gray, dx_l, dy_s + 2))
        rg_rb = np.maximum(self._symmetric_ridge_2d(rb, dx_s, dy_s), self._symmetric_ridge_2d(rb, dx_l, dy_s + 2))

        yellow = (rg_rb >= 24.0) & (rb >= 52.0) & (S >= 85) & (V >= 85) & (H >= 14) & (H <= 36)

        y_h = h * 0.36
        y_top = max(8, int(h * 0.42))
        y_bot = min(h - 3, int(h * 0.92))
        step = max(2, int(round(h * 0.017)))
        mid_x = w * 0.5
        max_blob_w = max(8, int(w * 0.16))

        y_road_pts = 0
        for y in range(int(h * 0.54), y_bot, step):
            ys_row = np.where(yellow[y])[0]
            if len(ys_row) == 0:
                continue
            sp = np.where(np.diff(ys_row) > 3)[0] + 1
            for c in np.split(ys_row, sp):
                if 2 <= len(c) <= max_blob_w:
                    cx = float(np.mean(c))
                    if y >= int(h * 0.64) or cx < w * 0.85:
                        y_road_pts += len(c)
        has_yellow_lane = y_road_pts >= 55

        is_green = (H >= 35) & (H <= 90) & (S >= 52)
        if has_yellow_lane:
            white = (~yellow) & (~is_green) & (
                ((rg_g >= 18.0) & (gray >= 82.0) & (S <= 105))
                | ((V >= 210) & (S <= 48) & (rg_g >= 10.0))
            )
        else:
            white = (~yellow) & (~is_green) & (rg_g >= 35.0) & (V >= 165) & (S <= 55)

        mask = (white | yellow).astype(np.uint8) * 255
        for y in range(h):
            xs = np.where(mask[y] > 0)[0]
            if len(xs) == 0:
                continue
            if len(xs) > int(w * 0.34):
                mask[y, :] = 0
                continue
            splits = np.where(np.diff(xs) > 3)[0] + 1
            n_wide = sum(1 for c in np.split(xs, splits) if len(c) >= 4)
            if n_wide >= 5:
                mask[y, :] = 0

        k_prior = (2.30 if has_yellow_lane else 4.35) * (w / 160.0)
        k_min = (1.60 if has_yellow_lane else 2.60) * (w / 160.0)
        k_max = (3.40 if has_yellow_lane else 5.20) * (w / 160.0)

        prev_xl: Optional[float] = None
        prev_xr: Optional[float] = None
        prev_y_l: Optional[int] = None
        prev_y_r: Optional[int] = None
        raw_rows: List[Tuple[int, Optional[float], Optional[float], float]] = []

        for y in range(y_bot, y_top - 1, -step):
            frac = (y - y_top) / max(1.0, float(y_bot - y_top))
            nom_w_prior = k_prior * max(5.0, float(y) - y_h)
            xs = np.where(mask[y] > 0)[0]
            if len(xs) == 0:
                continue

            splits = np.where(np.diff(xs) > 3)[0] + 1
            clusters = [c for c in np.split(xs, splits) if 2 <= len(c) <= max_blob_w]
            if not clusters:
                continue

            ys_c: List[float] = []
            ws_c: List[float] = []
            for c in clusters:
                cx = float(np.mean(c))
                if float(np.mean(yellow[y, c])) > 0.35:
                    ys_c.append(cx)
                else:
                    ws_c.append(cx)

            xl: Optional[float] = None
            xr: Optional[float] = None
            if has_yellow_lane:
                if ys_c:
                    if prev_xl is not None:
                        dy_l = min(3, max(1, (prev_y_l - y) // step)) if prev_y_l is not None else 1
                        cands = [x for x in ys_c if (prev_xl - 14 * dy_l) <= x <= (prev_xl + 16 * dy_l)]
                        xl = min(cands, key=lambda x: abs(x - (prev_xl + 3.0 * dy_l))) if cands else None
                    else:
                        xl = max(ys_c)
                ref_l = xl if xl is not None else prev_xl
                min_gap = max(14.0, nom_w_prior * 0.45)
                right_ws = [
                    x
                    for x in ws_c
                    if (ref_l is None and x >= mid_x * 0.75) or (ref_l is not None and x > ref_l + min_gap)
                ]
                if right_ws:
                    if prev_xr is not None:
                        dy_r = min(3, max(1, (prev_y_r - y) // step)) if prev_y_r is not None else 1
                        rc = [x for x in right_ws if (prev_xr - 14 * dy_r) <= x <= (prev_xr + 14 * dy_r)]
                        xr = min(rc, key=lambda x: abs(x - (prev_xr - 3.0 * dy_r))) if rc else None
                    else:
                        xr = min(right_ws)
            else:
                all_ws = sorted(ws_c)
                min_gap = max(14.0, nom_w_prior * 0.35)
                if prev_xl is not None:
                    dy_l = min(2, max(1, (prev_y_l - y) // step)) if prev_y_l is not None else 1
                    lo = prev_xl - 14 * dy_l
                    hi = prev_xl + 16 * dy_l
                    cands = [x for x in all_ws if lo <= x <= hi and (prev_xr is None or x < prev_xr - min_gap)]
                    if cands:
                        xl = min(cands, key=lambda x: abs(x - (prev_xl + 4.0 * dy_l)))
                if prev_xr is not None:
                    dy_r = min(2, max(1, (prev_y_r - y) // step)) if prev_y_r is not None else 1
                    lo = prev_xr - 16 * dy_r
                    hi = prev_xr + 14 * dy_r
                    ref_xl = xl if xl is not None else prev_xl
                    cands = [x for x in all_ws if lo <= x <= hi and (ref_xl is None or x > ref_xl + min_gap)]
                    if cands:
                        xr = min(cands, key=lambda x: abs(x - (prev_xr - 4.0 * dy_r)))

                if y >= int(h * 0.54):
                    if xl is None and prev_xl is None:
                        lefts = [x for x in all_ws if x < mid_x and (xr is None or x < xr - min_gap)]
                        if lefts:
                            xl = max(lefts)
                    if xr is None and prev_xr is None:
                        rights = [x for x in all_ws if x >= mid_x and (xl is None or x > xl + min_gap)]
                        if rights:
                            xr = min(rights)

            if xl is not None:
                prev_xl = xl
                prev_y_l = y
            if xr is not None:
                prev_xr = xr
                prev_y_r = y

            if xl is not None or xr is not None:
                raw_rows.append((y, xl, xr, frac))

        both_ks = [
            (xr - xl) / max(5.0, float(y) - y_h)
            for (y, xl, xr, _) in raw_rows
            if xl is not None and xr is not None and (xr - xl) >= 12.0
        ]
        if len(both_ks) >= 2:
            k_eff = float(np.clip(np.median(both_ks), k_min, k_max))
        else:
            k_eff = k_prior

        u_rows: List[Tuple[int, float, float, float]] = []
        for (y, xl, xr, frac) in raw_rows:
            nom_w = max(20.0 * (w / 160.0), k_eff * max(5.0, float(y) - y_h))
            if xl is not None and xr is not None and (xr - xl) >= max(12.0, nom_w * 0.35):
                xc = 0.5 * (xl + xr)
                w_row = 2.0
            elif xl is not None:
                xc = xl + 0.5 * nom_w
                w_row = 1.25
            elif xr is not None:
                xc = xr - 0.5 * nom_w
                w_row = 1.25
            else:
                continue

            u_err = float(np.clip((mid_x - xc) / nom_w, -1.6, 1.6))
            look_w = 0.65 + 2.2 * ((1.0 - frac) ** 1.4)
            u_rows.append((y, u_err, w_row, w_row * look_w))

        if len(u_rows) < 3:
            if bev_res.get("valid"):
                bev_steer_norm = float(np.clip(bev_res["steer_rad"] / max(0.20, self.max_steer_rad), -1.0, 1.0))
                bev_turn_sev = abs(math.degrees(float(bev_res.get("heading_err_rad", 0.0)))) + abs(float(bev_res.get("lat_err_m", 0.0))) * 18.0
                return bev_steer_norm, bev_turn_sev, 0.80
            return 0.0, 0.0, 0.0

        us = np.array([r[1] for r in u_rows], dtype=np.float32)
        if len(us) >= 5:
            us_f = us.copy()
            us_f[1:-1] = np.median(np.stack([us[:-2], us[1:-1], us[2:]], axis=0), axis=0)
            us_f[-1] = float(np.clip(us_f[-1], us_f[-2] - 0.40, us_f[-2] + 0.40))
        else:
            us_f = us
        w_rows = np.array([r[2] for r in u_rows], dtype=np.float32)
        ws = np.array([r[3] for r in u_rows], dtype=np.float32)
        u_weighted = float(np.sum(us_f * ws) / np.sum(ws))

        n_top = max(2, len(u_rows) // 4)
        n_bot = max(2, len(u_rows) // 3)
        u_top = float(np.sum(us_f[-n_top:] * w_rows[-n_top:]) / max(1e-6, float(np.sum(w_rows[-n_top:]))))
        u_bot = float(np.sum(us_f[:n_bot] * w_rows[:n_bot]) / max(1e-6, float(np.sum(w_rows[:n_bot]))))
        u_curve = float(np.clip(u_top - u_bot, -0.55, 0.55))

        u_comb = u_weighted + 0.32 * u_curve
        eff_gain = 0.72 + 0.66 * float(np.clip((abs(u_comb) - 0.10) / 0.30, 0.0, 1.0))
        base_steer = float(np.clip(eff_gain * u_comb, -1.0, 1.0))
        max_abs_top2 = float(np.median(np.abs(us_f[-3:]))) if len(us_f) >= 3 else float(np.mean(np.abs(us_f[-2:])))
        turn_sev = max(
            abs(u_weighted) * 70.0,
            abs(u_top) * 90.0,
            abs(u_curve) * 95.0,
            max_abs_top2 * 100.0,
        )
        vis_conf = 1.0 if len(u_rows) >= 4 else 0.75
        return base_steer, turn_sev, vis_conf

    def compute_donkey_control(
        self,
        frame_bgr: np.ndarray,
        current_speed: float = 0.0,
        cte: float = 0.0,
        lidar_ranges: Optional[List[float]] = None,
        hit_obstacle: str = "none",
        dt: Optional[float] = None,
        use_cte_rescue: Optional[bool] = None,
        opponents_rel_xy: Optional[List[Tuple[float, float]]] = None,
        strict_stop_hold: Optional[bool] = None,
    ) -> ControlOutput:
        """
        MOD 3 (DonkeyCar Virtual Race League / SDSandbox TCP 9091) için:
        - Harita / Waypoint OLMADAN, Saf Bilgisayarlı Görü (BEV IPM + HLS/Sobel) ve LiDAR ile tam otonom sürüş.
        - Çift Kademeli 12/14 Sınıf YOLO11 ve Semantik Tabela Durum Makinesi.
        """
        use_cte = (not self.strict_sensor_only) if use_cte_rescue is None else bool(use_cte_rescue)
        wall_now = time.monotonic()
        if dt is None:
            dt = max(0.01, min(0.2, wall_now - self.last_step_ts))
            self._clock = wall_now
        else:
            dt = float(dt)
            self._clock += dt
        self.last_step_ts = wall_now
        now = self._clock

        yaw_delta_rad = (float(current_speed) / self.wheelbase_m) * math.tan(
            self._donkey_prev_steer * self.max_steer_rad
        ) * dt

        valid_frame = frame_bgr if (frame_bgr is not None and frame_bgr.size > 0) else None
        raw_detections, detections_fresh, bev_res = self._run_camera_perception_and_bev(valid_frame)

        has_lidar = (lidar_ranges is not None and len(lidar_ranges) >= 18)
        l_arr = None
        l_angles = None
        angle_inc_d = 0.02
        if has_lidar and lidar_ranges is not None:
            n_rays = len(lidar_ranges)
            half_fov = math.radians(90.0) if n_rays <= 100 else math.radians(135.0)
            prep_l = self._preprocess_lidar_scan(np.asarray(lidar_ranges, dtype=np.float32), -half_fov, half_fov)
            if prep_l is not None:
                l_arr, l_angles, angle_inc_d = prep_l
            else:
                has_lidar = False

        if has_lidar and l_arr is not None and l_angles is not None and opponents_rel_xy:
            for ox, oy in opponents_rel_xy:
                opp_dist = math.hypot(ox, oy)
                if ox > -0.25 and 0.2 < opp_dist < 5.0:
                    opp_angle = math.atan2(oy, ox)
                    opp_sector = np.abs(l_angles - opp_angle) < math.atan2(0.28, opp_dist)
                    l_arr[opp_sector] = np.minimum(l_arr[opp_sector], opp_dist)

        if valid_frame is None:
            self.last_bev_info = None
            detections = []
        elif detections_fresh or self._last_tracked_detections is None:
            if raw_detections:
                if has_lidar and l_arr is not None and l_angles is not None:
                    self._fuse_detections_with_lidar(raw_detections, l_arr, l_angles)
                tracked = self._apply_temporal_tracking(raw_detections, frame_bgr)
                detections = tracked if tracked else [d for d in raw_detections if d.conf >= 0.45]
            else:
                if self.detection_tracker.enabled:
                    detections = self._apply_temporal_tracking([], frame_bgr)
                else:
                    detections = []
            self._last_tracked_detections = [replace(d) for d in detections]
            self._last_fresh_tracked_detections = [replace(d) for d in detections]
        elif self._last_tracked_detections:
            detections = [replace(d) for d in self._last_tracked_detections]
            if has_lidar:
                self._fuse_detections_with_lidar(detections, l_arr, l_angles)
        else:
            detections = []

        vis_steer, vis_turn_sev, vis_conf = self._extract_donkey_lane_vision(
            frame_bgr, current_speed, bev_res=bev_res
        )
        stop_sign_hold, ped_or_red_stop, speed_mult, sign_rule_str = self._evaluate_semantic_rules(
            now=now,
            detections=detections,
            proc_ranges=l_arr,
            angles=l_angles,
            current_speed_mps=current_speed,
            yaw_delta_rad=yaw_delta_rad,
            dt=dt,
            strict_stop_hold=strict_stop_hold,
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
                emergency_brake=bool(ped_or_red_stop or stop_sign_hold),
                in_recovery=False,
                status_text=sign_rule_str or "DONKEY TABELA/YAYA DURUS (THROTTLE=0.0)",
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
                ttc_sec=1.0,
                min_front_dist_m=1.0,
                emergency_brake=False,
                in_recovery=False,
                status_text=sign_rule_str or "SIGN_PARKING -> PARK MODU AKTIF",
                detections=detections,
            )

        if self.recovery_remaining_sec > 0.0:
            self.recovery_remaining_sec -= dt
            if self.recovery_remaining_sec <= 0.0:
                self.recovery_remaining_sec = 0.0
                self.recovery_cooldown_until = now + 1.6
            self.last_cmd_throttle = -0.45
            rec_norm = round(0.65 * self.recovery_steer_sign, 4)
            return ControlOutput(
                steering_rad=round(rec_norm * self.max_steer_rad, 4),
                steering_norm=rec_norm,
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

        in_launch_grace = (now < self.launch_grace_until)
        has_hit = bool(hit_obstacle and hit_obstacle != "none")
        if (
            now >= self.recovery_cooldown_until
            and (has_hit or ((not in_launch_grace) and self.last_cmd_throttle > 0.08 and abs(current_speed) < 0.20))
        ):
            self.stall_Accum_sec += dt
            if self.stall_Accum_sec >= 0.6 or has_hit:
                self.stall_Accum_sec = 0.0
                self.recovery_remaining_sec = 1.0
                if use_cte:
                    self.recovery_steer_sign = 1.0 if cte >= 0 else -1.0
                elif has_lidar:
                    left_m_rec = (l_angles >= math.radians(15.0)) & (l_angles <= math.radians(75.0))
                    right_m_rec = (l_angles >= -math.radians(75.0)) & (l_angles <= -math.radians(15.0))
                    l_open = float(np.mean(l_arr[left_m_rec])) if np.any(left_m_rec) else 1.0
                    r_open = float(np.mean(l_arr[right_m_rec])) if np.any(right_m_rec) else 1.0
                    if abs(l_open - r_open) > 0.15:
                        self.recovery_steer_sign = -1.0 if l_open >= r_open else 1.0
                    else:
                        self.recovery_steer_sign = -1.0 if self._donkey_prev_vis_steer >= 0.0 else 1.0
                else:
                    self.recovery_steer_sign = -1.0 if self._donkey_prev_vis_steer >= 0.0 else 1.0
                self.last_cmd_throttle = -0.45
                rec_norm = round(0.65 * self.recovery_steer_sign, 4)
                return ControlOutput(
                    steering_rad=round(rec_norm * self.max_steer_rad, 4),
                    steering_norm=rec_norm,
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
            self.stall_Accum_sec = 0.0 if in_launch_grace else max(0.0, self.stall_Accum_sec - 1.5 * dt)

        if use_cte:
            d_cte_dt = float(np.clip((float(cte) - float(self.prev_cte)) / max(0.02, float(dt)), -2.5, 2.5))
            self.prev_cte = float(cte)
        else:
            d_cte_dt = 0.0
            self.prev_cte = 0.0

        if vis_conf > 0.5:
            self._donkey_prev_vis_steer = float(vis_steer)
            self._donkey_has_prev_vis = True
            self._donkey_vis_deriv_lpf = 0.0
            small_ang = 1.0 - float(np.clip((abs(vis_steer) - 0.25) / 0.25, 0.0, 1.0))
            v_att = 1.0 / (1.0 + 0.16 * max(0.0, abs(float(current_speed)) - 1.2))
            base_steer = float(np.clip(vis_steer * ((1.0 - small_ang) + small_ang * v_att), -1.0, 1.0))
            turn_severity = vis_turn_sev
            status_nav = "BEV + SAF GORU OTONOM"
        else:
            self._donkey_has_prev_vis = False
            self._donkey_vis_deriv_lpf = 0.0
            if use_cte:
                base_steer = float(np.clip(-0.48 * float(np.clip(cte, -3.5, 3.5)) - 0.30 * d_cte_dt, -1.0, 1.0))
                turn_severity = abs(base_steer) * 28.0
                status_nav = "YEDEK CTE DENGELEME"
            else:
                decay_steer = float(self._donkey_prev_vis_steer) * 0.85
                base_steer = float(np.clip(decay_steer, -1.0, 1.0))
                if frame_bgr is not None and frame_bgr.size > 0:
                    fh, fw = frame_bgr.shape[:2]
                    roi = frame_bgr[fh // 2 :, :]
                    if roi.size > 0:
                        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                        rh, rs, rv = hsv_roi[:, :, 0], hsv_roi[:, :, 1], hsv_roi[:, :, 2]
                        is_green_roi = (rh >= 35) & (rh <= 90) & (rs >= 52)
                        asphalt_mask = (~is_green_roi) & (rv <= 140) & (rs <= 95)
                        _ys_a, xs_a = np.where(asphalt_mask)
                        min_px = max(20, int(0.02 * roi.shape[0] * roi.shape[1]))
                        if len(xs_a) >= min_px:
                            half_span = max(1.0, 0.5 * (fw - 1))
                            cx_asphalt = float(np.mean(xs_a))
                            road_lat_norm = float(
                                np.clip((0.5 * (fw - 1) - cx_asphalt) / half_span, -1.0, 1.0)
                            )
                            asphalt_steer = float(np.clip(0.95 * road_lat_norm, -1.0, 1.0))
                            base_steer = float(np.clip(0.65 * asphalt_steer + 0.35 * decay_steer, -1.0, 1.0))
                self._donkey_prev_vis_steer = float(base_steer)
                turn_severity = abs(base_steer) * 28.0
                status_nav = "SAF GORU ASFALT KURTARMA"

        dt_d = max(0.005, min(0.20, float(dt)))
        if not self._donkey_has_prev_step:
            self._donkey_turn_sev_lpf = turn_severity
        else:
            tau_sev = 0.048 if turn_severity > self._donkey_turn_sev_lpf else 0.20
            alpha_sev = 1.0 - math.exp(-dt_d / tau_sev)
            self._donkey_turn_sev_lpf += alpha_sev * (turn_severity - self._donkey_turn_sev_lpf)
        turn_severity = self._donkey_turn_sev_lpf

        lidar_steer_donkey = 0.0
        lidar_weight = 0.0
        lidar_has_geometry = False
        min_lidar_front = 12.0
        min_side_dist = 12.0
        max_open_front_donkey = 5.0
        if has_lidar and l_arr is not None and l_angles is not None:
            n_rays = len(l_arr)
            angle_inc_d = max(1e-3, float(angle_inc_d))
            mid = n_rays // 2
            span = max(3, n_rays // 9)
            min_lidar_front = float(np.min(l_arr[max(0, mid - span) : min(n_rays, mid + span + 1)]))
            min_side_dist = float(np.min(l_arr))
            lidar_has_geometry = (min_lidar_front < 4.5) or (min_side_dist < 2.2)

            # Koridor merkezleme kuvveti (Ackermann ekseni: - sağ, + sol)
            left_m = (l_angles >= math.radians(20.0)) & (l_angles <= math.radians(65.0))
            right_m = (l_angles >= -math.radians(65.0)) & (l_angles <= -math.radians(20.0))
            d_left_d = float(np.percentile(l_arr[left_m], 20)) if np.any(left_m) else 1.2
            d_right_d = float(np.percentile(l_arr[right_m], 20)) if np.any(right_m) else 1.2
            left_rep_d = math.radians(16.0) * max(0.0, (0.70 - d_left_d) / 0.70)
            right_rep_d = math.radians(16.0) * max(0.0, (0.70 - d_right_d) / 0.70)
            if left_rep_d > 0.0 or right_rep_d > 0.0:
                corridor_bias_d = right_rep_d - left_rep_d
                if abs(corridor_bias_d) < math.radians(2.0) and (d_left_d + d_right_d) > 0.3:
                    corridor_bias_d += math.radians(8.0) * ((d_left_d - d_right_d) / (d_left_d + d_right_d))
            else:
                corridor_w_d = d_left_d + d_right_d
                corridor_bias_d = math.radians(6.0) * ((d_left_d - d_right_d) / corridor_w_d) if corridor_w_d > 0.5 else 0.0

            # Ön ±65° koridorda Disparity Extender + yakında Safety Bubble (Ackermann ekseni: - sağ, + sol)
            fov_m = (l_angles >= -math.radians(65.0)) & (l_angles <= math.radians(65.0))
            if np.any(fov_m):
                f_raw = np.clip(l_arr[fov_m].copy(), 0.05, 5.5)
                f_r = f_raw.copy()
                f_a = l_angles[fov_m]
                # Disparity Extender: değişmez f_raw üzerinden tespit, f_r içine güvenli yazım
                base_half_w_d = 0.5 * self.car_width_m + self.safety_margin_m
                half_w_d = max(
                    base_half_w_d,
                    min(0.34, base_half_w_d + 0.06 + 0.012 * max(0.0, float(current_speed))),
                )
                self._apply_disparity_extender(f_raw, f_r, angle_inc_d, half_w_d, self.disparity_thresh_m)
                m_idx = int(np.argmin(f_raw))
                if f_raw[m_idx] < 0.90:
                    b_half = max(2, int(math.ceil(math.atan2(0.23, max(0.20, float(f_raw[m_idx]))) / angle_inc_d)))
                    f_r[max(0, m_idx - b_half) : min(len(f_r), m_idx + b_half + 1)] = 0.05
                max_open_front_donkey = float(np.max(f_r))
                open_d = f_r >= 1.35
                if not np.any(open_d):
                    open_d = f_r >= max(0.35, 0.65 * max_open_front_donkey)
                if not np.any(open_d):
                    best_ang = float(f_a[int(np.argmax(f_r))])
                else:
                    gd_s, gd_e = self._find_max_gap(open_d, f_r)
                    gap_slice_d = f_r[gd_s : gd_e + 1]
                    gap_angles_d = f_a[gd_s : gd_e + 1]
                    if len(gap_slice_d) > 0:
                        prev_ackermann_ang = self._donkey_prev_steer * self.max_steer_rad
                        w_d = gap_slice_d * (1.0 - 0.12 * np.abs(gap_angles_d - 0.5 * prev_ackermann_ang))
                        best_ang = 0.55 * float(gap_angles_d[int(np.argmax(w_d))]) + 0.45 * float(gap_angles_d[len(gap_slice_d) // 2])
                    else:
                        best_ang = float(f_a[int(np.argmax(f_r))])
                bias_eff_d = corridor_bias_d
                if min(d_left_d, d_right_d) >= 0.55 and max_open_front_donkey > 2.2 and abs(best_ang) > math.radians(9.0) and (best_ang * bias_eff_d < 0.0):
                    bias_eff_d *= 0.30
                lidar_steer_donkey = float(np.clip((best_ang + bias_eff_d) / max(0.20, self.max_steer_rad), -1.0, 1.0))
            else:
                right_mean = float(np.mean(l_arr[:mid]))
                left_mean = float(np.mean(l_arr[mid:]))
                lidar_steer_donkey = float(np.clip((left_mean - right_mean) / max(0.8, left_mean + right_mean) * 2.2, -1.0, 1.0))

            if lidar_has_geometry:
                base_lidar_w = 0.85 if vis_conf <= 0.5 else 0.45
                lidar_weight = base_lidar_w
                if min_lidar_front < 3.8 or min_side_dist < 1.15:
                    w_front = float(np.clip(base_lidar_w + (3.8 - min_lidar_front) / 2.5 * (0.98 - base_lidar_w), base_lidar_w, 0.98))
                    w_side = max(base_lidar_w, 0.88 if min_side_dist < 0.75 else 0.65) if min_side_dist < 1.15 else base_lidar_w
                    lidar_weight = min(0.98, max(base_lidar_w, w_front, w_side))
                prox = max(
                    float(np.clip((4.5 - min_lidar_front) / 1.5, 0.0, 1.0)),
                    float(np.clip((2.2 - min_side_dist) / 0.8, 0.0, 1.0)),
                )
                lidar_weight *= prox
            else:
                lidar_weight = 0.0

        if use_cte:
            cte_off = float(np.clip((abs(cte) - 2.6) / 1.0, 0.0, 1.0))
            if cte_off > 0.0:
                lidar_weight *= (1.0 - cte_off)
        else:
            cte_off = 0.0

        if use_cte and vis_conf > 0.5 and abs(cte) > 2.3 and ((not lidar_has_geometry) or cte_off > 0.0):
            cte_clamped = float(np.clip(cte, -2.8, 2.8))
            cte_pull = float(np.clip(-0.38 * cte_clamped - 0.42 * d_cte_dt, -1.0, 1.0))
            w_cte = min(0.92, (abs(cte) - 2.3) / 1.4)
            if lidar_has_geometry:
                w_cte *= cte_off
            base_steer = (1.0 - w_cte) * base_steer + w_cte * cte_pull
            status_nav = "BEV + CTE PIST KURTARMA"

        max_repel_neg = 0.0
        max_repel_pos = 0.0
        min_est_dist = min_lidar_front
        for det in detections:
            if has_lidar and det.cls_id in (0, 1, 2, 3, 10) and not getattr(det, "lidar_confirmed", True):
                continue
            lat_off = det.est_dist_m * math.sin(det.theta_center)
            fwd_off = det.est_dist_m * math.cos(det.theta_center)
            if det.cls_id in (0, 1, 2, 3, 10) and fwd_off > 0.0 and abs(lat_off) < 0.85:
                min_est_dist = min(min_est_dist, det.est_dist_m)
            if det.cls_id in (0, 1, 2, 10) and det.est_dist_m < 4.5 and fwd_off > 0.0 and abs(lat_off) < 0.85:
                lat_overlap = float(np.clip((0.85 - abs(lat_off)) / 0.45, 0.25, 1.0))
                repel_mag = max(0.20, min(0.90, (4.5 - det.est_dist_m) / 3.8)) * lat_overlap
                if det.cls_id in (0, 10):
                    repel_mag *= 1.30
                # theta_center >= 0 sol tarafta -> sağa (-) kaç; < 0 sağ tarafta -> sola (+) kaç
                if det.theta_center >= 0:
                    max_repel_neg = max(max_repel_neg, repel_mag)
                else:
                    max_repel_pos = max(max_repel_pos, repel_mag)
        avoid_steer = float(np.clip(max_repel_pos - max_repel_neg, -1.0, 1.0))

        # LiDAR boşluk yönü aktifse kameranın zıt yöne itip direksiyonu sıfırlamasını engelle
        if has_lidar and lidar_weight >= 0.35 and abs(lidar_steer_donkey) > 0.08:
            if avoid_steer * lidar_steer_donkey < 0.0:
                avoid_steer = 0.0
            else:
                avoid_steer *= (1.0 - 0.6 * lidar_weight)
        if cte_off > 0.5 and avoid_steer * base_steer < 0.0:
            avoid_steer = 0.0
        combined_steer = (1.0 - lidar_weight) * base_steer + lidar_weight * lidar_steer_donkey + avoid_steer
        raw_donkey_steer = float(np.clip(combined_steer, -1.0, 1.0))

        dt_steer = max(0.01, min(0.20, float(dt)))
        if not self._donkey_has_prev_step:
            cold_scale = 0.75 if lidar_weight > 0.35 else 0.55
            donkey_steer = float(np.clip(cold_scale * raw_donkey_steer, -1.0, 1.0))
        else:
            urgency = float(np.clip((abs(raw_donkey_steer) - 0.35) / 0.35, 0.0, 1.0))
            if (lidar_weight > 0.35) or (use_cte and abs(cte) > 2.3):
                urgency = 1.0
            tau_d = 0.085 - 0.040 * urgency
            alpha_d = 1.0 - math.exp(-dt_steer / tau_d)
            donkey_steer = alpha_d * raw_donkey_steer + (1.0 - alpha_d) * self._donkey_prev_steer
            max_delta_d = (3.2 + 2.2 * urgency) * dt_steer
            delta_d = donkey_steer - self._donkey_prev_steer
            if abs(delta_d) > max_delta_d:
                donkey_steer = self._donkey_prev_steer + math.copysign(max_delta_d, delta_d)
            donkey_steer = float(np.clip(donkey_steer, -1.0, 1.0))
        self._donkey_prev_steer = donkey_steer
        self._donkey_has_prev_step = True

        ttc_sec = min_est_dist / max(0.1, abs(current_speed))
        v_pos_d = max(0.0, float(current_speed))
        d_stop_d = v_pos_d * (self.esc_lag_sec + dt_steer) + (v_pos_d * v_pos_d) / (2.0 * 8.0) + 0.25
        path_blocked = (min_est_dist < max(0.42, d_stop_d)) or (max_open_front_donkey < 0.95 and min_est_dist < max(0.95, d_stop_d))
        if path_blocked and ttc_sec < self.ttc_brake_sec and abs(current_speed) > 0.5:
            self.last_cmd_throttle = 0.0
            return ControlOutput(
                steering_rad=round(donkey_steer * self.max_steer_rad, 4),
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

        highway_scale = min(1.30, self.throttle_max / 0.50)
        effective_vmax_d = self.v_max_mps * highway_scale
        v_straight_donkey = min(self.v_max_mps, max(2.85, 0.72 * self.v_max_mps)) if vis_conf > 0.5 else min(self.v_max_mps, 2.85)
        v_low_donkey = min(1.35, 0.5 * v_straight_donkey)
        target_spd = (v_low_donkey + (v_straight_donkey - v_low_donkey) * math.exp(-0.060 * turn_severity)) * highway_scale * speed_mult
        if now < self.priority_until and speed_mult >= 1.0 and not self.stop_approach_active:
            p_min = float(self.semantics.get("priority_min_speed_mps", 4.2)) * highway_scale
            p_curve_floor = p_min * math.exp(-1.55 * abs(donkey_steer * self.max_steer_rad))
            target_spd = max(target_spd, min(p_curve_floor, effective_vmax_d))

        # Kutu ve yan engel hız regülasyonu + kinematik fren koruması (ESC gecikmeli)
        lag_dist_d = v_pos_d * (self.esc_lag_sec + dt_steer)
        if has_lidar:
            target_spd = min(target_spd, math.sqrt(2.0 * 3.2 * max(0.10, min_lidar_front - 0.38 - lag_dist_d)))
        if has_lidar and (min_side_dist < 0.70 or min_est_dist < 1.35):
            flank_cap = min(2.10 * highway_scale, 1.40 + 0.85 * max(0.0, min_est_dist - 0.40))
            target_spd = min(target_spd, flank_cap)
        if self.stop_approach_active:
            stop_cap = max(0.75, min(1.50, 1.35 * (self.stop_approach_dist - 1.15)))
            target_spd = min(target_spd, stop_cap)
        if now < self.crosswalk_cap_until:
            target_spd = min(target_spd, 2.4)
        if now < self.ped_creep_until:
            target_spd = min(target_spd, 0.38)

        v_grip_d = self._compute_friction_circle_grip_cap(
            steer_rad=donkey_steer * self.max_steer_rad,
            current_speed_mps=current_speed,
            v_target_pre_grip=target_spd,
            dt=dt_steer,
        )
        target_spd = float(np.clip(min(target_spd, v_grip_d), 0.0, effective_vmax_d))

        speed_err = target_spd - current_speed
        if target_spd <= 0.05 or speed_mult <= 0.0:
            throttle = 0.0
            brake = float(np.clip(0.35 + max(0.0, float(current_speed)) * 0.35, 0.35, 0.95))
        elif speed_err < -0.35:
            # Fren sırasında gaz kesinlikle kapalı olmalıdır (throttle=0.0)
            throttle = 0.0
            brake = min(0.60, abs(speed_err) * 0.45)
        else:
            throttle = float(np.clip((0.18 + 0.16 * speed_err) * speed_mult, 0.10, min(self.throttle_max, 0.85)))
            if abs(current_speed) < 0.50 and target_spd > 0.50 and speed_mult > 0.0:
                throttle = max(throttle, min(max(0.45, self.throttle_max), 0.70))
            brake = 0.0

        self.last_cmd_throttle = throttle

        return ControlOutput(
            steering_rad=round(donkey_steer * self.max_steer_rad, 4),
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
    def _find_max_gap(
        open_mask: np.ndarray,
        ranges: np.ndarray,
        angles: Optional[np.ndarray] = None,
        ref_angle: Optional[float] = None,
    ) -> Tuple[int, int]:
        """En geniş ve ortalama derinliği en yüksek açık koridorun (start_idx, end_idx) aralığını döndürür."""
        if len(open_mask) == 0:
            return 0, -1
        if not np.any(open_mask):
            best_idx = int(np.argmax(ranges))
            return best_idx, best_idx

        best_start = 0
        best_end = len(open_mask) - 1
        best_score = -1.0
        use_ref = angles is not None and ref_angle is not None and len(angles) == len(open_mask)

        cur_start = None
        for i, is_open in enumerate(open_mask):
            if is_open and cur_start is None:
                cur_start = i
            elif not is_open and cur_start is not None:
                end_idx = i - 1
                length = i - cur_start
                mean_depth = float(np.mean(np.minimum(ranges[cur_start:i], 6.0)))
                score = length * (0.6 + 0.4 * mean_depth)
                if use_ref and angles is not None and ref_angle is not None:
                    mid_ang = 0.5 * (float(angles[cur_start]) + float(angles[end_idx]))
                    score *= math.exp(-0.55 * abs(mid_ang - float(ref_angle)))
                    if abs(mid_ang) > math.radians(65.0):
                        score *= math.exp(-1.8 * (abs(mid_ang) - math.radians(65.0)))
                if score > best_score:
                    best_score = score
                    best_start = cur_start
                    best_end = end_idx
                cur_start = None

        if cur_start is not None:
            end_idx = len(open_mask) - 1
            length = len(open_mask) - cur_start
            mean_depth = float(np.mean(np.minimum(ranges[cur_start:], 6.0)))
            score = length * (0.6 + 0.4 * mean_depth)
            if use_ref and angles is not None and ref_angle is not None:
                mid_ang = 0.5 * (float(angles[cur_start]) + float(angles[end_idx]))
                score *= math.exp(-0.55 * abs(mid_ang - float(ref_angle)))
                if abs(mid_ang) > math.radians(65.0):
                    score *= math.exp(-1.8 * (abs(mid_ang) - math.radians(65.0)))
            if score > best_score:
                best_score = score
                best_start = cur_start
                best_end = end_idx

        if best_score < 0.0:
            best_idx = int(np.argmax(ranges))
            return best_idx, best_idx

        return best_start, best_end


class LiveRaceSpectatorViewer:
    """
    Yarışı canlı izlemek için Pygame tabanlı Çift Ekran (1280x640) Canlı Yayın Penceresi:
    - SOL EKRAN (640x640): Araç üstü birinci şahıs kamera + canlı Cascade YOLO11 kutuları + açı/mesafe etiketleri
    - SAĞ EKRAN (640x640): Canlı 2B LiDAR Polar Radar + FTG Hedef Yön Vektörü + RTX 4060 GPU & Hız Telemetrisi
    """

    def __init__(
        self,
        title: str = "Online Otonom Yaris Canli Yayin Ekrani",
        cfg: Optional[Dict[str, Any]] = None,
    ):
        self.enabled = has_gui_display()
        lidar_cfg = (cfg or load_config()).get("lidar", {})
        self.lidar_fov_deg = float(lidar_cfg.get("fov_deg", 270.0))
        self.lidar_max_range_m = float(lidar_cfg.get("max_range_m", 12.0))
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
        lidar_fov_deg: Optional[float] = None,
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
            fov_deg = (
                float(lidar_fov_deg)
                if lidar_fov_deg is not None
                else (180.0 if n_rays <= 100 else self.lidar_fov_deg)
            )
            half_fov = math.radians(fov_deg * 0.5)
            angles = np.linspace(-half_fov, half_fov, n_rays)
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
    configure_windows_console_utf8()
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
