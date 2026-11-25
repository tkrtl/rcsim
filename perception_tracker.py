"""
Algı kararlılığı yardımcıları:
- TemporalDetectionTracker: Çoklu-kare onayı, IoU eşleştirme, sınıf oylaması ve
  bbox/mesafe EMA yumuşatması ile tek karelik tabela/ışık titremesini engeller.
- AsyncInferenceWorker: ONNX çıkarımını ayrı bir daemon iş parçacığında çalıştırır;
  LiDAR + BEV + kontrol döngüsü çıkarım gecikmesini beklemeden 50+ Hz akar.
"""

import ctypes
import glob
import math
import os
import queue
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

# Windows AddDllDirectory tanıtıcıları GC tarafından toplanırsa DLL arama yolu
# kaldırıldığı için modül düzeyinde tutulur.
_WIN_DLL_DIR_HANDLES: List[object] = []
_WIN_DLL_DIR_PATHS: set[str] = set()

_TRAFFIC_LIGHT_CLASSES = frozenset({11, 14, 15, 16})
_TRAFFIC_LIGHT_STATE_CLASSES = frozenset({14, 15, 16})
_TRAFFIC_SIGN_CLASSES = frozenset({4, 5, 6, 7, 8, 9, 10})


def preload_nvidia_cuda_libs() -> List[str]:
    """
    Sistemdeki veya sanal ortamdaki NVIDIA CUDA / cuDNN paylaşımlı kütüphanelerini
    belleğe yükler. Windows'ta DLL dizinlerini kaydeder ve `ort.preload_dlls` çağırır;
    POSIX'te `.so` kütüphanelerini RTLD_GLOBAL ile yükler. GPU yoksa sessizce devam eder.
    """
    loaded: List[str] = []

    if sys.platform == "win32":
        candidate_dirs: List[Path] = []
        nvidia_roots = [
            Path(sys.prefix) / "Lib" / "site-packages" / "nvidia",
            Path(sys.executable).parent / "Lib" / "site-packages" / "nvidia",
        ]
        for root in nvidia_roots:
            if root.is_dir():
                for sub in ("bin", "lib"):
                    for d in sorted(root.glob(f"*/{sub}")):
                        if d.is_dir():
                            candidate_dirs.append(d)

        cuda_path = os.environ.get("CUDA_PATH")
        if cuda_path:
            cuda_bin = Path(cuda_path) / "bin"
            if cuda_bin.is_dir():
                candidate_dirs.append(cuda_bin)

        current_path = os.environ.get("PATH", "")
        path_parts = [p for p in current_path.split(os.pathsep) if p]
        path_lower = {os.path.normcase(p) for p in path_parts}
        new_path_entries: List[str] = []

        for d in candidate_dirs:
            d_str = str(d.resolve())
            if d_str not in loaded:
                loaded.append(d_str)
            if d_str not in _WIN_DLL_DIR_PATHS:
                if hasattr(os, "add_dll_directory"):
                    try:
                        handle = os.add_dll_directory(d_str)
                        _WIN_DLL_DIR_HANDLES.append(handle)
                    except OSError:
                        pass
                _WIN_DLL_DIR_PATHS.add(d_str)
            norm_d = os.path.normcase(d_str)
            if norm_d not in path_lower:
                new_path_entries.append(d_str)
                path_lower.add(norm_d)

        if new_path_entries:
            os.environ["PATH"] = os.pathsep.join(new_path_entries + path_parts)

        try:
            import onnxruntime as ort

            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls(cuda=True, cudnn=True)
                except TypeError:
                    ort.preload_dlls()
        except Exception:
            pass

        return loaded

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
    lib_dirs: List[str] = []
    for root in candidate_roots:
        if os.path.isdir(root):
            if root.endswith("lib64"):
                if root not in lib_dirs:
                    lib_dirs.append(root)
            else:
                for d in sorted(glob.glob(os.path.join(root, "*", "lib"))):
                    if os.path.isdir(d) and d not in lib_dirs:
                        lib_dirs.append(d)

    if lib_dirs:
        existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = (
            ":".join(lib_dirs) + (":" + existing_ld if existing_ld else "")
        )
        for d in lib_dirs:
            for so_file in sorted(glob.glob(os.path.join(d, "*.so*"))):
                try:
                    ctypes.CDLL(so_file, mode=ctypes.RTLD_GLOBAL)
                    loaded.append(so_file)
                except Exception:
                    pass

    return loaded


def _bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def normalize_detection(det):
    """Farklı modüllerin tespit sözlüklerini ortak biçime çevirir."""
    if "bbox" in det:
        bbox = list(det["bbox"])
    else:
        bbox = [det["x1"], det["y1"], det["x2"], det["y2"]]
    dist = det.get("dist_m", det.get("est_dist_m", 0.0))
    try:
        dist = float(dist)
    except (TypeError, ValueError):
        dist = 0.0
    return {
        "bbox": [int(round(v)) for v in bbox],
        "conf": float(det.get("conf", 0.0)),
        "cls_id": int(det.get("cls_id", -1)),
        "cls_name": str(det.get("cls_name", f"cls_{det.get('cls_id', -1)}")),
        "dist_m": dist,
    }


def _classes_compatible(trk_cls: int, det_cls: int) -> bool:
    """Sınıf uyumluluğu kapısı: yalnızca aynı sınıf veya aynı trafik ailesi eşleşebilir."""
    if trk_cls == det_cls:
        return True
    if trk_cls in _TRAFFIC_LIGHT_CLASSES and det_cls in _TRAFFIC_LIGHT_CLASSES:
        return True
    if trk_cls in _TRAFFIC_SIGN_CLASSES and det_cls in _TRAFFIC_SIGN_CLASSES:
        return True
    return False


class _Track:
    __slots__ = (
        "track_id",
        "bbox",
        "conf",
        "cls_id",
        "cls_name",
        "dist_m",
        "hits",
        "age",
        "missed_frames",
        "class_history",
        "last_seen",
    )

    def __init__(self, track_id, det, class_history=7):
        self.track_id = track_id
        self.bbox = list(det["bbox"])
        self.conf = det["conf"]
        self.cls_id = det["cls_id"]
        self.cls_name = det["cls_name"]
        self.dist_m = det["dist_m"] if det["dist_m"] > 0.0 else 0.0
        self.hits = 1
        self.age = 0
        self.missed_frames = 0
        self.class_history = deque([(det["cls_id"], det["cls_name"])], maxlen=class_history)
        self.last_seen = time.monotonic()


class TemporalDetectionTracker:
    """Hafif, çoklu-kare onaylı IoU takipçisi (Kalman/ByteTrack alternatifi)."""

    def __init__(
        self,
        enabled=True,
        iou_threshold=0.30,
        max_age_frames=8,
        min_hits=2,
        bbox_ema_alpha=0.55,
        distance_ema_alpha=0.45,
        class_history=7,
    ):
        self.enabled = bool(enabled)
        self.iou_threshold = float(iou_threshold)
        self.max_age_frames = int(max_age_frames)
        self.min_hits = max(1, int(min_hits))
        self.bbox_ema_alpha = float(bbox_ema_alpha)
        self.distance_ema_alpha = float(distance_ema_alpha)
        self.class_history_len = max(1, int(class_history))
        self.tracks = []
        self._next_id = 1

    def reset(self):
        self.tracks = []
        self._next_id = 1

    def _class_vote(self, track):
        votes = Counter(cls_id for cls_id, _ in track.class_history)
        best_id, _ = votes.most_common(1)[0]
        name = track.cls_name
        for cls_id, cls_name in reversed(track.class_history):
            if cls_id == best_id:
                name = cls_name
                break
        return best_id, name

    def update(self, detections):
        """
        detections: [{'bbox':[x1,y1,x2,y2], 'conf':.., 'cls_id':.., 'cls_name':.., 'dist_m':..}, ...]
        Döndürür: onaylanmış (min_hits) ve tazeliği korunmuş takip kayıtları.
        """
        normalized = [normalize_detection(d) for d in (detections or [])]
        if not self.enabled:
            return normalized

        # 1. Sınıf uyumluluğu kapılı IoU matrisi üzerinden açgözlü eşleştirme
        pairs = []
        for t_idx, track in enumerate(self.tracks):
            for d_idx, det in enumerate(normalized):
                if not _classes_compatible(track.cls_id, det["cls_id"]):
                    continue
                iou = _bbox_iou(track.bbox, det["bbox"])
                if iou >= self.iou_threshold:
                    pairs.append((iou, t_idx, d_idx))
        pairs.sort(reverse=True)

        matched_tracks = set()
        matched_dets = set()
        for _, t_idx, d_idx in pairs:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            track = self.tracks[t_idx]
            det = normalized[d_idx]

            a = self.bbox_ema_alpha
            track.bbox = [
                int(round((1.0 - a) * track.bbox[k] + a * det["bbox"][k])) for k in range(4)
            ]
            track.conf = (1.0 - a) * track.conf + a * det["conf"]

            # Trafik ışığı durum değişimlerini (14/15/16) hızlı geçir:
            # 2 ardışık yeni durum veya conf >= 0.72 gelirse oylamayı beklemeden güncelle.
            is_light_switch = (
                track.cls_id in _TRAFFIC_LIGHT_CLASSES
                and det["cls_id"] in _TRAFFIC_LIGHT_STATE_CLASSES
                and det["cls_id"] != track.cls_id
            )
            prev_cls = track.class_history[-1][0] if track.class_history else None
            if is_light_switch and (det["conf"] >= 0.72 or prev_cls == det["cls_id"]):
                keep_count = 2 if prev_cls == det["cls_id"] else 1
                track.class_history.clear()
                for _ in range(keep_count):
                    track.class_history.append((det["cls_id"], det["cls_name"]))
                track.cls_id = det["cls_id"]
                track.cls_name = det["cls_name"]
            else:
                track.cls_name = det["cls_name"]
                track.class_history.append((det["cls_id"], det["cls_name"]))
                track.cls_id, track.cls_name = self._class_vote(track)

            if det["dist_m"] > 0.0:
                da = self.distance_ema_alpha
                track.dist_m = (
                    det["dist_m"]
                    if track.dist_m <= 0.0
                    else (1.0 - da) * track.dist_m + da * det["dist_m"]
                )
            track.hits += 1
            track.age = 0
            track.missed_frames = 0
            track.last_seen = time.monotonic()

        # 2. Mevcut ama eşleşmeyen izleri yaşlandır (yeni izler bu karede yaşlanmaz)
        for t_idx, track in enumerate(self.tracks):
            if t_idx not in matched_tracks:
                track.age += 1
                track.missed_frames += 1

        # 3. Ölü izleri temizle
        self.tracks = [t for t in self.tracks if t.age <= self.max_age_frames]

        # 4. Eşleşmeyen yeni tespitler için iz oluştur
        for d_idx, det in enumerate(normalized):
            if d_idx in matched_dets:
                continue
            self.tracks.append(_Track(self._next_id, det, self.class_history_len))
            self._next_id += 1

        # 5. Yalnızca çoklu-kare onayı almış izleri yayınla
        return [
            {
                "track_id": track.track_id,
                "bbox": list(track.bbox),
                "conf": round(track.conf, 4),
                "cls_id": track.cls_id,
                "cls_name": track.cls_name,
                "dist_m": round(track.dist_m, 3),
                "hits": track.hits,
                "age": track.age,
                "missed_frames": track.missed_frames,
            }
            for track in self.tracks
            if track.hits >= self.min_hits
        ]


class _WorkItem:
    __slots__ = ("frame", "args", "kwargs")

    def __init__(self, frame, args, kwargs):
        self.frame = frame
        self.args = args
        self.kwargs = kwargs


class AsyncInferenceWorker:
    """Tek yuvalı, en-son-kare kazanan asenkron çıkarım işçisi."""

    _STOP = object()

    def __init__(self, infer_fn, enabled=True, stale_after_sec=0.65, name="async-infer"):
        self.infer_fn = infer_fn
        self.enabled = bool(enabled)
        self.stale_after_sec = float(stale_after_sec)
        self.name = name
        self._queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._result_seq: int = 0
        self._latest_result = None
        self._latest_ts = 0.0
        self._last_error: Optional[str] = None
        self._thread = None
        self._stop_event = threading.Event()
        if self.enabled:
            self.start()

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name=self.name, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is self._STOP:
                break
            try:
                result = self.infer_fn(item.frame, *item.args, **item.kwargs)
            except Exception as exc:  # çıkarım hatası ana döngüyü durdurmasın
                with self._cond:
                    self._last_error = str(exc)
                    self._cond.notify_all()
            else:
                with self._cond:
                    self._latest_result = result
                    self._latest_ts = time.monotonic()
                    self._result_seq += 1
                    self._last_error = None
                    self._cond.notify_all()

    def submit(self, frame, *args, **kwargs):
        """En yeni kareyi kuyruğa bırakır; ana iş parçacığını asla bloke etmez."""
        if not self.enabled:
            return False
        if isinstance(frame, np.ndarray):
            safe_frame = frame.copy()
        elif isinstance(frame, tuple):
            safe_frame = tuple(
                elem.copy() if isinstance(elem, np.ndarray) else elem for elem in frame
            )
        else:
            safe_frame = frame
        item = _WorkItem(safe_frame, args, kwargs)
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(item)
            with self._cond:
                self._cond.notify_all()
            return True
        except queue.Full:
            return False

    def latest_with_seq(self, max_age_sec=None) -> tuple:
        """Tamamlanmış en son sonucu, yaşını (sn) ve sıra numarasını döndürür."""
        with self._lock:
            result = self._latest_result
            ts = self._latest_ts
            seq = self._result_seq
        if result is None:
            return None, None, seq
        age_sec = max(0.0, time.monotonic() - ts)
        limit = self.stale_after_sec if max_age_sec is None else float(max_age_sec)
        if limit > 0.0 and age_sec > limit:
            return None, age_sec, seq
        return result, age_sec, seq

    def latest(self, max_age_sec=None):
        """Tamamlanmış en son sonucu döndürür; bayatsa None."""
        result, _age_sec, _seq = self.latest_with_seq(max_age_sec=max_age_sec)
        return result

    def wait_latest(self, timeout_sec=0.35):
        """İlk kare için koşul değişkeni üzerinden bekler; meşgul bekleme yapmaz."""
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        with self._cond:
            while not self._stop_event.is_set():
                if self._latest_result is not None:
                    return self._latest_result
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._cond.wait(timeout=remaining)
            return self._latest_result

    @property
    def last_error(self):
        return self._last_error

    def stop(self):
        if not self.enabled:
            return
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(self._STOP)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def __del__(self):
        try:
            self.stop()
        except Exception:
            pass


def letterbox_bgr(frame_bgr, target_hw=(768, 768), color=(114, 114, 114)):
    """En-boy oranını koruyarak Ultralytics standardında letterbox dolgulama uygular."""
    orig_h, orig_w = frame_bgr.shape[:2]
    in_h, in_w = int(target_hw[0]), int(target_hw[1])
    if orig_h == in_h and orig_w == in_w:
        return frame_bgr, 1.0, (0.0, 0.0)

    scale = min(in_h / float(orig_h), in_w / float(orig_w))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    dw = (in_w - new_w) / 2.0
    dh = (in_h - new_h) / 2.0

    resized = (
        cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if (orig_w, orig_h) != (new_w, new_h)
        else frame_bgr
    )
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    if padded.shape[:2] != (in_h, in_w):
        padded = cv2.resize(padded, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
    return padded, float(scale), (float(dw), float(dh))


def run_stage1_yolo_onnx(
    onnx_session,
    input_name,
    output_name,
    input_hw,
    frame_bgr,
    conf_thresh,
    iou_thresh,
    stage1_names,
    name_to_cls_id,
):
    """
    Ortak 1. Kademe YOLO11 ONNX çıkarımı:
    - Aspect-korumalı letterbox giriş + ters koordinat eşleme
    - Sınıf-bilinçli NMS (NMSBoxesBatched)
    - Ufuk/gürültü piksel boyutu süzgeci
    Döndürür: ([[x1, y1, x2, y2, conf, cls_id], ...], infer_ms)
    """
    orig_h, orig_w = frame_bgr.shape[:2]
    padded, r_scale, (dw, dh) = letterbox_bgr(frame_bgr, input_hw)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    blob = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...])

    t0 = time.perf_counter()
    outputs = onnx_session.run([output_name], {input_name: blob})[0]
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
    mask = confs >= float(conf_thresh)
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
        raw_name = stage1_names.get(cid_int, "")
        if raw_name in name_to_cls_id:
            cid_int = name_to_cls_id[raw_name]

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
        # Dev arka plan/tavan artifaktlarını ele (yol çizgisi hariç)
        if cid_int not in (12, 13) and (box_w > orig_w * 0.88 or box_h > orig_h * 0.88):
            continue
        # Ufuktaki çok küçük piksel gürültülerini ele (yüksek güven hariç)
        if cid_int <= 11 and min(box_w, box_h) < min_dim and (box_w * box_h) < (min_dim * min_dim) and float(c_val) < 0.78:
            continue

        boxes.append([x1, y1, box_w, box_h])
        confidences.append(float(c_val))
        class_ids.append(cid_int)

    if not boxes:
        return [], infer_ms

    if hasattr(cv2.dnn, "NMSBoxesBatched"):
        indices = cv2.dnn.NMSBoxesBatched(boxes, confidences, class_ids, float(conf_thresh), float(iou_thresh))
    else:
        indices = cv2.dnn.NMSBoxes(boxes, confidences, float(conf_thresh), float(iou_thresh))

    raw_dets = []
    if len(indices) > 0:
        for idx in np.array(indices).flatten():
            bx, by, bw, bh = boxes[int(idx)]
            raw_dets.append([bx, by, bx + bw, by + bh, confidences[int(idx)], class_ids[int(idx)]])
    return raw_dets, infer_ms


def _inspect_traffic_light_hsv_details(crop_bgr):
    """
    Trafik ışığı kırpımının merkez gövde şeridinde (x: %20-%80) ve üst/orta/alt
    lamba bölgelerinde baskın aktif lamba rengini HSV ile doğrular.
    Döndürür: (lamp_name_or_none, top_cnt, second_cnt)
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None, 0, 0
    ch, cw = crop_bgr.shape[:2]
    if ch < 3 or cw < 3:
        return None, 0, 0

    x0 = int(cw * 0.20)
    x1 = max(x0 + 1, int(cw * 0.80))
    central_strip = crop_bgr[:, x0:x1]
    hsv = cv2.cvtColor(central_strip, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    bright = (s >= 65) & (v >= 110)
    if not np.any(bright):
        return None, 0, 0

    y_top_end = max(1, int(round(ch * 0.45)))
    y_mid_start = min(ch - 1, int(round(ch * 0.28)))
    y_mid_end = max(y_mid_start + 1, int(round(ch * 0.72)))
    y_bot_start = min(ch - 1, int(round(ch * 0.52)))

    red_mask = bright[:y_top_end, :] & ((h[:y_top_end, :] <= 12) | (h[:y_top_end, :] >= 165))
    yellow_mask = (
        bright[y_mid_start:y_mid_end, :]
        & (h[y_mid_start:y_mid_end, :] > 12)
        & (h[y_mid_start:y_mid_end, :] <= 34)
    )
    green_mask = (
        bright[y_bot_start:, :]
        & (h[y_bot_start:, :] >= 36)
        & (h[y_bot_start:, :] <= 95)
    )

    counts = {
        "light_red": int(np.sum(red_mask)),
        "light_yellow": int(np.sum(yellow_mask)),
        "light_green": int(np.sum(green_mask)),
    }
    ordered = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    top_name, top_cnt = ordered[0]
    second_cnt = ordered[1][1]
    if top_cnt >= 16 and top_cnt >= max(24, 2 * second_cnt):
        return top_name, top_cnt, second_cnt
    return None, top_cnt, second_cnt


def _inspect_traffic_light_hsv(crop_bgr):
    """Trafik ışığı kırpımında baskın aktif lamba rengini HSV ile doğrular."""
    lamp_name, _top_cnt, _second_cnt = _inspect_traffic_light_hsv_details(crop_bgr)
    return lamp_name


def resolve_stage2_classification(
    frame_bgr,
    x1,
    y1,
    x2,
    y2,
    stage1_cls_id,
    stage1_conf,
    cls_onnx_session,
    cls_pt_model,
    cls_input_name,
    cls_output_name,
    cls_input_hw,
    stage2_names,
    target_classes,
    name_to_cls_id,
):
    """
    Ortak 2. Kademe Tabela / Trafik Işığı Doğrulaması:
    - Trafik ışıklarında ONNX sınıflandırıcı + HSV renk doğrulaması
    - Spesifik 1. kademe tabelalarda düşük güvenli yanlış üzerine yazmayı engeller
    Döndürür: (final_cls_id, final_conf, final_name, cls_ms)
    """
    stage1_name = target_classes.get(stage1_cls_id, f"cls_{stage1_cls_id}")
    if frame_bgr is None or frame_bgr.size == 0:
        mapped_id = name_to_cls_id.get(stage1_name, stage1_cls_id)
        return mapped_id, float(stage1_conf), target_classes.get(mapped_id, stage1_name), 0.0

    h, w = frame_bgr.shape[:2]
    cx1, cy1 = max(0, int(x1)), max(0, int(y1))
    cx2, cy2 = min(w, int(x2)), min(h, int(y2))
    if cx2 - cx1 < 6 or cy2 - cy1 < 6:
        mapped_id = name_to_cls_id.get(stage1_name, stage1_cls_id)
        return mapped_id, float(stage1_conf), target_classes.get(mapped_id, stage1_name), 0.0

    crop = frame_bgr[cy1:cy2, cx1:cx2]
    t0 = time.perf_counter()
    probs = None

    if cls_onnx_session is not None:
        try:
            ch, cw = cls_input_hw
            resized = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            blob = np.ascontiguousarray((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...])
            raw_out = cls_onnx_session.run([cls_output_name], {cls_input_name: blob})[0]
            scores = np.squeeze(raw_out).astype(np.float32)
            if scores.ndim == 1 and len(scores) > 0:
                s_sum = float(np.sum(scores))
                if s_sum < 0.95 or s_sum > 1.05 or np.min(scores) < 0.0:
                    exp_s = np.exp(scores - np.max(scores))
                    probs = exp_s / np.sum(exp_s)
                else:
                    probs = scores
        except Exception:
            probs = None
    elif cls_pt_model is not None:
        try:
            res = cls_pt_model.predict(source=crop, imgsz=cls_input_hw[0], verbose=False)
            if res and hasattr(res[0], "probs") and res[0].probs is not None:
                probs = res[0].probs.data.cpu().numpy().astype(np.float32)
        except Exception:
            probs = None

    cls_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    is_light = (
        stage1_cls_id in (11, 14, 15, 16)
        or stage1_name.startswith("light_")
        or stage1_name == "traffic_light"
    )

    if probs is None or len(probs) == 0:
        if is_light:
            hsv_light, _top_cnt, _second_cnt = _inspect_traffic_light_hsv_details(crop)
            if hsv_light in name_to_cls_id:
                lid = name_to_cls_id[hsv_light]
                return lid, float(stage1_conf), target_classes.get(lid, hsv_light), cls_ms
        mapped_id = name_to_cls_id.get(stage1_name, stage1_cls_id)
        return mapped_id, float(stage1_conf), target_classes.get(mapped_id, stage1_name), cls_ms

    if is_light:
        light_indices = [idx for idx, name in stage2_names.items() if name.startswith("light_") and idx < len(probs)]
        best_idx = max(light_indices, key=lambda i: float(probs[i])) if light_indices else int(np.argmax(probs))
        p_cls = float(probs[best_idx])
        cls2_name = stage2_names.get(best_idx, stage1_name)
        hsv_light, top_cnt, second_cnt = _inspect_traffic_light_hsv_details(crop)
        overwhelming_hsv = top_cnt >= 32 and top_cnt >= 3.0 * second_cnt
        if hsv_light is not None and hsv_light != cls2_name and (p_cls < 0.85 or overwhelming_hsv):
            cls2_name = hsv_light
            p_cls = max(p_cls, 0.85)
    else:
        sign_indices = [idx for idx, name in stage2_names.items() if name.startswith("sign_") and idx < len(probs)]
        best_idx = max(sign_indices, key=lambda i: float(probs[i])) if sign_indices else int(np.argmax(probs))
        p_cls = float(probs[best_idx])
        cls2_name = stage2_names.get(best_idx, stage1_name)
        # Eğer 1. kademe spesifik bir tabela bulduysa ve 2. kademe güçlü biçimde daha emin değilse 1. kademeyi koru
        if stage1_name.startswith("sign_") and (p_cls < 0.85 or (stage1_conf >= 0.65 and cls2_name != stage1_name and p_cls < max(0.90, stage1_conf + 0.08))):
            for idx, name in stage2_names.items():
                if name == stage1_name and idx < len(probs):
                    p_cls = max(p_cls, float(probs[idx]))
            cls2_name = stage1_name

    combined_conf = round(0.55 * float(stage1_conf) + 0.45 * float(p_cls), 3)
    final_cls_id = name_to_cls_id.get(cls2_name, stage1_cls_id)
    final_name = target_classes.get(final_cls_id, cls2_name)
    return final_cls_id, combined_conf, final_name, cls_ms


class _LidarKalmanTrack:
    """2B LiDAR tabanlı 4-durumlu (x, y, vx, vy) sabit hız Kalman izi."""

    __slots__ = ("track_id", "x", "P", "hits", "age")

    def __init__(self, track_id: int, cx: float, cy: float):
        self.track_id = int(track_id)
        self.x = np.array([float(cx), float(cy), 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.05, 0.05, 16.0, 16.0]).astype(np.float64)
        self.hits = 1
        self.age = 0


class LidarRivalTracker:
    """
    2B LiDAR taramalarından kompakt ön-plan rakip araç kümesini (cluster) ayırır
    ve ego hareket telafili 4-durumlu 2B sabit hız Kalman filtresiyle takip eder.
    """

    _H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    _I4 = np.eye(4, dtype=np.float64)
    _R_MEAS = np.diag([0.015, 0.015]).astype(np.float64)
    _ASSOC_DIST_M = 0.85

    def __init__(
        self,
        min_range_m: float = 0.4,
        max_range_m: float = 9.0,
        jump_thresh_m: float = 0.35,
        min_width_m: float = 0.14,
        max_width_m: float = 0.85,
        max_fov_deg: float = 75.0,
        min_hits: int = 2,
        max_age: int = 5,
    ):
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.jump_thresh_m = float(jump_thresh_m)
        self.min_width_m = float(min_width_m)
        self.max_width_m = float(max_width_m)
        self.max_fov_deg = float(max_fov_deg)
        self.min_hits = max(1, int(min_hits))
        self.max_age = max(0, int(max_age))
        self._tracks: List[_LidarKalmanTrack] = []
        self._next_id: int = 1

    def reset(self) -> None:
        """Tüm aktif Kalman izlerini ve sayaçları sıfırlar."""
        self._tracks = []
        self._next_id = 1

    def _neighbor_jumps_farther(self, r_neighbor: float, r_edge: float) -> bool:
        if math.isnan(r_neighbor):
            return False
        if math.isinf(r_neighbor) and r_neighbor > 0.0:
            return True
        return r_neighbor > (r_edge + self.jump_thresh_m)

    def _extract_compact_clusters(
        self, ranges: np.ndarray, angles: np.ndarray
    ) -> List[Tuple[float, float]]:
        n = len(ranges)
        if n < 3 or len(angles) != n:
            return []

        fov_rad = math.radians(self.max_fov_deg)
        finite_mask = np.isfinite(ranges)
        valid = (
            finite_mask
            & (np.abs(angles) <= fov_rad)
            & (ranges >= self.min_range_m)
            & (ranges <= self.max_range_m)
        )
        if not np.any(valid):
            return []

        r_safe = np.where(finite_mask, ranges, 0.0)
        xs = r_safe * np.cos(angles)
        ys = r_safe * np.sin(angles)

        raw_clusters: List[Tuple[int, int]] = []
        cur_start: Optional[int] = None
        for i in range(n):
            if not valid[i]:
                if cur_start is not None:
                    raw_clusters.append((cur_start, i - 1))
                    cur_start = None
                continue
            if cur_start is None:
                cur_start = i
                continue
            r_jump = abs(float(ranges[i] - ranges[i - 1]))
            euclid = math.hypot(float(xs[i] - xs[i - 1]), float(ys[i] - ys[i - 1]))
            if r_jump > self.jump_thresh_m or euclid > self.jump_thresh_m:
                raw_clusters.append((cur_start, i - 1))
                cur_start = i
        if cur_start is not None:
            raw_clusters.append((cur_start, n - 1))

        centroids: List[Tuple[float, float]] = []
        for s_idx, e_idx in raw_clusters:
            if (e_idx - s_idx + 1) < 2:
                continue
            if s_idx <= 0 or e_idx >= n - 1:
                continue
            if not self._neighbor_jumps_farther(float(ranges[s_idx - 1]), float(ranges[s_idx])):
                continue
            if not self._neighbor_jumps_farther(float(ranges[e_idx + 1]), float(ranges[e_idx])):
                continue

            width = math.hypot(float(xs[e_idx] - xs[s_idx]), float(ys[e_idx] - ys[s_idx]))
            if width < self.min_width_m or width > self.max_width_m:
                continue

            cx = float(np.mean(xs[s_idx : e_idx + 1]))
            cy = float(np.mean(ys[s_idx : e_idx + 1]))
            centroids.append((cx, cy))
        return centroids

    def _predict_tracks(
        self, current_speed_mps: float, yaw_rate_rad_s: float, dt: float
    ) -> None:
        if not self._tracks:
            return
        dt_safe = max(1e-4, float(dt))
        dx_ego = float(current_speed_mps) * dt_safe
        dtheta = float(yaw_rate_rad_s) * dt_safe
        c = math.cos(dtheta)
        s = math.sin(dtheta)

        F = np.array(
            [
                [c, s, c * dt_safe, s * dt_safe],
                [-s, c, -s * dt_safe, c * dt_safe],
                [0.0, 0.0, c, s],
                [0.0, 0.0, -s, c],
            ],
            dtype=np.float64,
        )
        dt2 = dt_safe * dt_safe
        dt3 = dt2 * dt_safe
        dt4 = dt2 * dt2
        sa2 = 9.0
        Q = np.array(
            [
                [0.25 * dt4 * sa2, 0.0, 0.5 * dt3 * sa2, 0.0],
                [0.0, 0.25 * dt4 * sa2, 0.0, 0.5 * dt3 * sa2],
                [0.5 * dt3 * sa2, 0.0, dt2 * sa2, 0.0],
                [0.0, 0.5 * dt3 * sa2, 0.0, dt2 * sa2],
            ],
            dtype=np.float64,
        )
        ego_shift = np.array([c * dx_ego, -s * dx_ego, 0.0, 0.0], dtype=np.float64)
        for trk in self._tracks:
            trk.x = F @ trk.x - ego_shift
            trk.P = F @ trk.P @ F.T + Q

    def _kalman_update(self, trk: _LidarKalmanTrack, cx: float, cy: float) -> None:
        z = np.array([float(cx), float(cy)], dtype=np.float64)
        y = z - trk.x[:2]
        S = trk.P[:2, :2] + self._R_MEAS
        det = float(S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0])
        if abs(det) > 1e-12:
            S_inv = np.array(
                [[S[1, 1], -S[0, 1]], [-S[1, 0], S[0, 0]]], dtype=np.float64
            ) / det
            K = trk.P[:, :2] @ S_inv
            trk.x = trk.x + K @ y
            I_KH = self._I4 - K @ self._H
            trk.P = I_KH @ trk.P @ I_KH.T + K @ self._R_MEAS @ K.T
        trk.hits += 1
        trk.age = 0

    def update(
        self,
        ranges: np.ndarray,
        angles: np.ndarray,
        current_speed_mps: float = 0.0,
        yaw_rate_rad_s: float = 0.0,
        dt: float = 0.02,
    ) -> Optional[Tuple[float, float]]:
        """
        2B LiDAR taramalarından en yakın onaylı rakip aracın (+x ileri, +y sol)
        göreli `(rel_x, rel_y)` koordinatını döndürür; onaylı iz yoksa `None`.
        """
        ranges_arr = np.asarray(ranges, dtype=np.float64)
        angles_arr = np.asarray(angles, dtype=np.float64)

        self._predict_tracks(current_speed_mps, yaw_rate_rad_s, dt)
        detections = (
            self._extract_compact_clusters(ranges_arr, angles_arr)
            if (ranges_arr.ndim == 1 and angles_arr.ndim == 1)
            else []
        )

        pairs: List[Tuple[float, int, int]] = []
        for t_idx, trk in enumerate(self._tracks):
            tx, ty = float(trk.x[0]), float(trk.x[1])
            for d_idx, (cx, cy) in enumerate(detections):
                dist = math.hypot(tx - cx, ty - cy)
                if dist <= self._ASSOC_DIST_M:
                    pairs.append((dist, t_idx, d_idx))
        pairs.sort(key=lambda item: item[0])

        matched_tracks = set()
        matched_dets = set()
        for _dist, t_idx, d_idx in pairs:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            cx, cy = detections[d_idx]
            self._kalman_update(self._tracks[t_idx], cx, cy)

        for t_idx, trk in enumerate(self._tracks):
            if t_idx not in matched_tracks:
                trk.age += 1

        self._tracks = [t for t in self._tracks if t.age <= self.max_age]

        for d_idx, (cx, cy) in enumerate(detections):
            if d_idx not in matched_dets:
                self._tracks.append(_LidarKalmanTrack(self._next_id, cx, cy))
                self._next_id += 1

        confirmed = [
            t
            for t in self._tracks
            if t.hits >= self.min_hits and float(t.x[0]) > -0.25
        ]
        if not confirmed:
            return None

        closest = min(confirmed, key=lambda t: math.hypot(float(t.x[0]), float(t.x[1])))
        return (float(closest.x[0]), float(closest.x[1]))
