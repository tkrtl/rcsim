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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import resolve_path


def get_preferred_onnx_providers(
    ort_module: Any,
    enable_trt: bool = False,
    trt_cache_dir: Optional[str] = None,
) -> List[Any]:
    """
    Kullanılabilir en hızlı ONNX Runtime execution provider sırasını döndürür.
    `enable_trt=True` (veya `RC_SIM_ENABLE_TRT=1`) ve `TensorrtExecutionProvider`
    mevcutsa FP16 + motor önbelleğini (`.trt_cache`) yapılandırır.
    """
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

    providers: List[Any] = []
    if use_trt and "TensorrtExecutionProvider" in avail:
        if trt_cache_dir:
            cache_path = resolve_path(str(trt_cache_dir))
        else:
            cache_path = str(Path(__file__).resolve().parent / ".trt_cache")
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

    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    exe_dir = Path(sys.executable).resolve().parent
    candidate_roots: List[str] = []
    for root in (
        os.path.join(sys.prefix, "lib", py_ver, "site-packages", "nvidia"),
        str(exe_dir.parent / "lib" / py_ver / "site-packages" / "nvidia"),
        str(exe_dir / "lib" / py_ver / "site-packages" / "nvidia"),
        "/usr/local/cuda/lib64",
    ):
        if root not in candidate_roots:
            candidate_roots.append(root)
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

    def _update_matched_track(self, track: _Track, det: Dict[str, Any]) -> None:
        """Eşleşen izi EMA, sınıf oylaması ve trafik ışığı hızlı geçişiyle günceller."""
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
            self._update_matched_track(self.tracks[t_idx], normalized[d_idx])

        # 1b. Hızlı yaklaşmalarda IoU < eşik olduğunda merkez-mesafe yedek eşleştirme
        dist_pairs = []
        for t_idx, track in enumerate(self.tracks):
            if t_idx in matched_tracks:
                continue
            tx1, ty1, tx2, ty2 = track.bbox
            tcx = 0.5 * (tx1 + tx2)
            tcy = 0.5 * (ty1 + ty2)
            tw = max(1.0, float(tx2 - tx1))
            th = max(1.0, float(ty2 - ty1))
            for d_idx, det in enumerate(normalized):
                if d_idx in matched_dets or not _classes_compatible(track.cls_id, det["cls_id"]):
                    continue
                dx1, dy1, dx2, dy2 = det["bbox"]
                dcx = 0.5 * (dx1 + dx2)
                dcy = 0.5 * (dy1 + dy2)
                dw = max(1.0, float(dx2 - dx1))
                dh = max(1.0, float(dy2 - dy1))
                dist_px = math.hypot(dcx - tcx, dcy - tcy)
                max_wh = max(tw, th, dw, dh)
                if dist_px <= 1.2 * max_wh:
                    dist_pairs.append((dist_px, t_idx, d_idx))
        dist_pairs.sort(key=lambda item: item[0])

        for _, t_idx, d_idx in dist_pairs:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            self._update_matched_track(self.tracks[t_idx], normalized[d_idx])

        # 2. Mevcut ama eşleşmeyen izleri yaşlandır ve güven skorunu düşür
        for t_idx, track in enumerate(self.tracks):
            if t_idx not in matched_tracks:
                track.age += 1
                track.missed_frames += 1
                track.conf *= 0.78

        # 3. Ölü izleri temizle
        self.tracks = [t for t in self.tracks if t.age <= self.max_age_frames]

        # 4. Eşleşmeyen yeni tespitler için iz oluştur
        for d_idx, det in enumerate(normalized):
            if d_idx in matched_dets:
                continue
            self.tracks.append(_Track(self._next_id, det, self.class_history_len))
            self._next_id += 1

        # 5. Yalnızca çoklu-kare onayı almış ve tazeliği korunan izleri yayınla
        emit_max_age = min(2, self.max_age_frames)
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
            if track.hits >= self.min_hits and track.age <= emit_max_age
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


def _decode_yolo_stage1_output(
    outputs,
    orig_h: int,
    orig_w: int,
    r_scale: float,
    dw: float,
    dh: float,
    conf_thresh: float,
    iou_thresh: float,
    stage1_names: Dict[int, str],
    name_to_cls_id: Dict[str, int],
) -> List[List[Any]]:
    """1. Kademe YOLO11 ham çıktı tensörünü NMS + gürültü süzgeciyle kutu listesine çözer."""
    pred = np.squeeze(outputs)
    if pred.ndim != 2:
        return []
    if pred.shape[0] < pred.shape[1] and pred.shape[0] <= 64:
        pred = pred.T
    if pred.shape[1] < 5:
        return []

    scores_all = pred[:, 4:]
    cls_ids = np.argmax(scores_all, axis=1)
    confs = scores_all[np.arange(pred.shape[0]), cls_ids]
    mask = confs >= float(conf_thresh)
    if not np.any(mask):
        return []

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
        return []

    if hasattr(cv2.dnn, "NMSBoxesBatched"):
        indices = cv2.dnn.NMSBoxesBatched(boxes, confidences, class_ids, float(conf_thresh), float(iou_thresh))
    else:
        indices = cv2.dnn.NMSBoxes(boxes, confidences, float(conf_thresh), float(iou_thresh))

    raw_dets = []
    if len(indices) > 0:
        for idx in np.array(indices).flatten():
            bx, by, bw, bh = boxes[int(idx)]
            raw_dets.append([bx, by, bx + bw, by + bh, confidences[int(idx)], class_ids[int(idx)]])
    return raw_dets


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

    raw_dets = _decode_yolo_stage1_output(
        outputs=outputs,
        orig_h=orig_h,
        orig_w=orig_w,
        r_scale=r_scale,
        dw=dw,
        dh=dh,
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        stage1_names=stage1_names,
        name_to_cls_id=name_to_cls_id,
    )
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


def inspect_pole_traffic_light_candidate(
    frame_bgr: np.ndarray,
    x1: Optional[int] = None,
    y1: Optional[int] = None,
    x2: Optional[int] = None,
    y2: Optional[int] = None,
    stage1_cls_id: int = 3,
    min_aspect_ratio: float = 1.6,
    upper_frac: float = 0.65,
    return_details: bool = False,
):
    """
    `pedestrian(3)` veya `sign_stop(4)` olarak etiketlenmiş uzun direkli (h/w > 1.6)
    aday kutunun üst kısmında HSV trafik ışığı lambası varlığını kontrol eder.
    """
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return (None, 0, 0, 0.0) if return_details else None

    cid = int(stage1_cls_id)
    if cid not in (3, 4):
        return (None, 0, 0, 0.0) if return_details else None

    h, w = frame_bgr.shape[:2]
    cx1 = 0 if x1 is None else max(0, int(x1))
    cy1 = 0 if y1 is None else max(0, int(y1))
    cx2 = w if x2 is None else min(w, int(x2))
    cy2 = h if y2 is None else min(h, int(y2))
    bw = cx2 - cx1
    bh = cy2 - cy1
    if bw <= 0 or bh <= 0:
        return (None, 0, 0, 0.0) if return_details else None

    aspect = float(bh) / float(bw)
    if aspect <= float(min_aspect_ratio):
        return (None, 0, 0, aspect) if return_details else None

    upper_h = max(6, int(round(bh * float(upper_frac))))
    upper_crop = frame_bgr[cy1 : min(cy2, cy1 + upper_h), cx1:cx2]
    lamp_name, top_cnt, second_cnt = _inspect_traffic_light_hsv_details(upper_crop)
    if return_details:
        return lamp_name, top_cnt, second_cnt, aspect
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

    __slots__ = (
        "track_id",
        "x",
        "P",
        "hits",
        "age",
        "init_world_xy",
        "world_xy",
        "is_rc_car",
    )

    def __init__(
        self,
        track_id: int,
        cx: float,
        cy: float,
        world_xy: Tuple[float, float] = (0.0, 0.0),
        is_rc_car: bool = False,
    ):
        self.track_id = int(track_id)
        self.x = np.array([float(cx), float(cy), 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.05, 0.05, 16.0, 16.0]).astype(np.float64)
        self.hits = 1
        self.age = 0
        self.init_world_xy = (float(world_xy[0]), float(world_xy[1]))
        self.world_xy = (float(world_xy[0]), float(world_xy[1]))
        self.is_rc_car = bool(is_rc_car)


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
        dropout_bridge_m: float = 0.18,
        require_motion: bool = False,
        min_world_speed_mps: float = 0.30,
        min_world_disp_m: float = 0.25,
    ):
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.jump_thresh_m = float(jump_thresh_m)
        self.min_width_m = float(min_width_m)
        self.max_width_m = float(max_width_m)
        self.max_fov_deg = float(max_fov_deg)
        self.min_hits = max(1, int(min_hits))
        self.max_age = max(0, int(max_age))
        self.dropout_bridge_m = max(0.0, float(dropout_bridge_m))
        self.require_motion = bool(require_motion)
        self.min_world_speed_mps = float(min_world_speed_mps)
        self.min_world_disp_m = float(min_world_disp_m)
        self._tracks: List[_LidarKalmanTrack] = []
        self._next_id: int = 1
        self._ego_x: float = 0.0
        self._ego_y: float = 0.0
        self._ego_theta: float = 0.0

    def reset(self) -> None:
        """Tüm aktif Kalman izlerini ve sayaçları sıfırlar."""
        self._tracks = []
        self._next_id = 1
        self._ego_x = 0.0
        self._ego_y = 0.0
        self._ego_theta = 0.0

    def _rel_to_world(self, rx: float, ry: float) -> Tuple[float, float]:
        c = math.cos(self._ego_theta)
        s = math.sin(self._ego_theta)
        return (
            self._ego_x + c * float(rx) - s * float(ry),
            self._ego_y + s * float(rx) + c * float(ry),
        )

    def _neighbor_jumps_farther(self, r_neighbor: float, r_edge: float) -> bool:
        if math.isnan(r_neighbor):
            return False
        if math.isinf(r_neighbor) and r_neighbor > 0.0:
            return True
        return r_neighbor > (r_edge + self.jump_thresh_m)

    def _check_cluster_edge(
        self,
        ranges: np.ndarray,
        edge_idx: int,
        step: int,
        max_skip: int = 2,
    ) -> Tuple[bool, bool]:
        """
        Küme kenarından dışarı doğru en fazla `max_skip` NaN / <=0 düşen ışını
        atlayarak arka plana sıçrama olup olmadığını kontrol eder.
        Döndürür: (has_far_jump, blocked_by_continuous_neighbor)
        """
        n = len(ranges)
        r_edge = float(ranges[edge_idx])
        for offset in range(1, max_skip + 2):
            idx = edge_idx + step * offset
            if idx < 0 or idx >= n:
                return False, False
            r_nb = float(ranges[idx])
            if math.isnan(r_nb) or r_nb <= 0.0:
                continue
            if self._neighbor_jumps_farther(r_nb, r_edge):
                return True, False
            return False, True
        return False, False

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

        raw_clusters: List[List[int]] = []
        cur_indices: List[int] = []
        i = 0
        while i < n:
            if not valid[i]:
                # Tek ışın düşüşünü (dropout) <= 0.18m Öklid sürekliliği ile köprüle
                if (
                    cur_indices
                    and self.dropout_bridge_m > 0.0
                    and (i + 1) < n
                    and valid[i + 1]
                ):
                    prev_idx = cur_indices[-1]
                    r_bridge = abs(float(ranges[i + 1] - ranges[prev_idx]))
                    euclid_bridge = math.hypot(
                        float(xs[i + 1] - xs[prev_idx]),
                        float(ys[i + 1] - ys[prev_idx]),
                    )
                    if (
                        r_bridge <= self.jump_thresh_m
                        and euclid_bridge <= self.dropout_bridge_m
                    ):
                        i += 1
                        continue
                if cur_indices:
                    raw_clusters.append(cur_indices)
                    cur_indices = []
                i += 1
                continue

            if not cur_indices:
                cur_indices = [i]
                i += 1
                continue

            prev_idx = cur_indices[-1]
            r_jump = abs(float(ranges[i] - ranges[prev_idx]))
            euclid = math.hypot(float(xs[i] - xs[prev_idx]), float(ys[i] - ys[prev_idx]))
            if r_jump > self.jump_thresh_m or euclid > self.jump_thresh_m:
                raw_clusters.append(cur_indices)
                cur_indices = [i]
            else:
                cur_indices.append(i)
            i += 1
        if cur_indices:
            raw_clusters.append(cur_indices)

        centroids: List[Tuple[float, float]] = []
        for idx_list in raw_clusters:
            if len(idx_list) < 2:
                continue
            s_idx = idx_list[0]
            e_idx = idx_list[-1]
            left_jump, left_blocked = self._check_cluster_edge(ranges, s_idx, -1)
            right_jump, right_blocked = self._check_cluster_edge(ranges, e_idx, +1)
            if left_blocked or right_blocked:
                continue
            if not (left_jump or right_jump):
                continue

            width = math.hypot(float(xs[e_idx] - xs[s_idx]), float(ys[e_idx] - ys[s_idx]))
            if width < self.min_width_m or width > self.max_width_m:
                continue

            idx_arr = np.asarray(idx_list, dtype=np.intp)
            cx = float(np.mean(xs[idx_arr]))
            cy = float(np.mean(ys[idx_arr]))
            centroids.append((cx, cy))
        return centroids

    def _predict_tracks(
        self, current_speed_mps: float, yaw_rate_rad_s: float, dt: float
    ) -> None:
        dt_safe = max(1e-4, float(dt))
        dx_ego = float(current_speed_mps) * dt_safe
        dtheta = float(yaw_rate_rad_s) * dt_safe
        c = math.cos(dtheta)
        s = math.sin(dtheta)

        self._ego_x += math.cos(self._ego_theta) * dx_ego
        self._ego_y += math.sin(self._ego_theta) * dx_ego
        self._ego_theta += dtheta

        if not self._tracks:
            return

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
            trk.world_xy = self._rel_to_world(float(trk.x[0]), float(trk.x[1]))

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
        trk.world_xy = self._rel_to_world(float(trk.x[0]), float(trk.x[1]))

    @staticmethod
    def _matches_external_rc_car(
        cx: float, cy: float, external_detections: Optional[Sequence[Any]]
    ) -> bool:
        if not external_detections:
            return False
        bearing = math.atan2(cy, cx)
        for det in external_detections:
            if isinstance(det, dict):
                cls_id = int(det.get("cls_id", -1))
                cls_name = str(det.get("cls_name", ""))
                t_min = det.get("theta_min", det.get("theta_min_rad"))
                t_max = det.get("theta_max", det.get("theta_max_rad"))
                t_ctr = det.get("theta_center", det.get("theta_deg"))
                if cls_id != 0 and cls_name != "rc_car":
                    continue
                if t_min is not None and t_max is not None:
                    lo, hi = min(float(t_min), float(t_max)), max(float(t_min), float(t_max))
                    if (lo - 0.10) <= bearing <= (hi + 0.10):
                        return True
                elif t_ctr is not None:
                    ctr_rad = math.radians(float(t_ctr)) if "theta_deg" in det else float(t_ctr)
                    if abs(bearing - ctr_rad) <= 0.18:
                        return True
                elif "x" in det and "y" in det:
                    if math.hypot(float(det["x"]) - cx, float(det["y"]) - cy) <= 0.65:
                        return True
            else:
                cls_id = int(getattr(det, "cls_id", -1))
                cls_name = str(getattr(det, "cls_name", ""))
                if cls_id != 0 and cls_name != "rc_car":
                    continue
                t_min = getattr(det, "theta_min", None)
                t_max = getattr(det, "theta_max", None)
                if t_min is not None and t_max is not None:
                    lo, hi = min(float(t_min), float(t_max)), max(float(t_min), float(t_max))
                    if (lo - 0.10) <= bearing <= (hi + 0.10):
                        return True
        return False

    def _is_track_confirmed(
        self, trk: _LidarKalmanTrack, require_motion: Optional[bool] = None
    ) -> bool:
        if trk.hits < self.min_hits or float(trk.x[0]) <= -0.25:
            return False
        gate_motion = self.require_motion if require_motion is None else bool(require_motion)
        if not gate_motion or trk.is_rc_car:
            return True
        world_speed = math.hypot(float(trk.x[2]), float(trk.x[3]))
        world_disp = math.hypot(
            trk.world_xy[0] - trk.init_world_xy[0],
            trk.world_xy[1] - trk.init_world_xy[1],
        )
        return world_speed >= self.min_world_speed_mps or world_disp >= self.min_world_disp_m

    def get_confirmed_rivals(
        self, require_motion: Optional[bool] = None
    ) -> List[Tuple[float, float, float, float, int]]:
        """
        Onaylı rakip izlerini `[(x, y, vx_world, vy_world, track_id), ...]` biçiminde döndürür.
        """
        c = math.cos(self._ego_theta)
        s = math.sin(self._ego_theta)
        out: List[Tuple[float, float, float, float, int]] = []
        for t in self._tracks:
            if not self._is_track_confirmed(t, require_motion=require_motion):
                continue
            vx_ego = float(t.x[2])
            vy_ego = float(t.x[3])
            vx_world = c * vx_ego - s * vy_ego
            vy_world = s * vx_ego + c * vy_ego
            out.append((float(t.x[0]), float(t.x[1]), vx_world, vy_world, int(t.track_id)))
        return out

    def update(
        self,
        ranges: np.ndarray,
        angles: np.ndarray,
        current_speed_mps: float = 0.0,
        yaw_rate_rad_s: float = 0.0,
        dt: float = 0.02,
        external_detections: Optional[Sequence[Any]] = None,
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
            trk = self._tracks[t_idx]
            self._kalman_update(trk, cx, cy)
            if self._matches_external_rc_car(cx, cy, external_detections):
                trk.is_rc_car = True

        for t_idx, trk in enumerate(self._tracks):
            if t_idx not in matched_tracks:
                trk.age += 1

        self._tracks = [t for t in self._tracks if t.age <= self.max_age]

        for d_idx, (cx, cy) in enumerate(detections):
            if d_idx not in matched_dets:
                world_xy = self._rel_to_world(cx, cy)
                is_rc = self._matches_external_rc_car(cx, cy, external_detections)
                self._tracks.append(
                    _LidarKalmanTrack(
                        self._next_id,
                        cx,
                        cy,
                        world_xy=world_xy,
                        is_rc_car=is_rc,
                    )
                )
                self._next_id += 1

        confirmed = [t for t in self._tracks if self._is_track_confirmed(t)]
        if not confirmed:
            return None

        closest = min(confirmed, key=lambda t: math.hypot(float(t.x[0]), float(t.x[1])))
        return (float(closest.x[0]), float(closest.x[1]))


_DEFAULT_TARGET_CLASSES: Dict[int, str] = {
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
    14: "light_red",
    15: "light_yellow",
    16: "light_green",
}

_DEFAULT_NAME_TO_CLS_ID: Dict[str, int] = {v: k for k, v in _DEFAULT_TARGET_CLASSES.items()}
_DEFAULT_NAME_TO_CLS_ID["traffic_sign"] = 4

_DEFAULT_STAGE2_NAMES: Dict[int, str] = {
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

_ORT_SESSION_CACHE_LOCK = threading.RLock()
_ORT_SESSION_CACHE: Dict[Tuple[str, str, str], Dict[str, Any]] = {}


def clear_onnx_session_cache() -> None:
    """Testler veya model yenilemeleri için süreç içi ONNX oturum önbelleğini temizler."""
    with _ORT_SESSION_CACHE_LOCK:
        _ORT_SESSION_CACHE.clear()


def _parse_onnx_names(raw_names: Any, fallback: Dict[int, str]) -> Dict[int, str]:
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, str):
        try:
            import ast

            parsed = ast.literal_eval(raw_names)
            if isinstance(parsed, dict):
                return {int(k): str(v) for k, v in parsed.items()}
        except Exception:
            pass
    return dict(fallback)


class _IOBindingSessionAdapter:
    """
    `resolve_stage2_classification` için kalıcı GPU OrtValue + IOBinding çalıştırıcısı.
    `enable_cuda_graph='1'` etkinken asla düz `session.run()` çağırmaz.
    """

    def __init__(
        self,
        session: Any,
        iobinding: Any,
        inp_ov: Any,
        out_ov: Any,
        input_name: str,
        lock: threading.Lock,
    ):
        self._session = session
        self._iobinding = iobinding
        self._inp_ov = inp_ov
        self._out_ov = out_ov
        self._input_name = input_name
        self._lock = lock

    def run(self, _outputs, feed):
        arr = np.ascontiguousarray(feed[self._input_name], dtype=np.float32)
        with self._lock:
            self._inp_ov.update_inplace(arr)
            self._session.run_with_iobinding(self._iobinding)
            return [self._out_ov.numpy().copy()]


def _provider_name(entry: Any) -> str:
    return entry[0] if isinstance(entry, tuple) else str(entry)


def _create_onnx_session_with_fallback(
    ort_mod: Any,
    onnx_path: str,
    enable_cuda_graph: bool = True,
    enable_trt: bool = False,
    trt_cache_dir: Optional[str] = None,
    sess_options: Optional[Any] = None,
    build_bundle_fn: Optional[Any] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """
    TensorRT FP16 (+ motor önbelleği) -> CUDA Graph -> Standart CUDA -> CPU sırasıyla
    ONNX Runtime oturumu kurar. `nvinfer*.dll` eksikliğinde ORT'nin sessizce CPU'ya
    düşmesini yakalayıp CUDAExecutionProvider (+ CUDA Graph)'a güvenli geri dönüş yapar.
    """
    base_providers = get_preferred_onnx_providers(
        ort_mod, enable_trt=enable_trt, trt_cache_dir=trt_cache_dir
    )
    try:
        avail = set(ort_mod.get_available_providers())
    except Exception:
        avail = set()
    has_cuda = "CUDAExecutionProvider" in avail
    trt_requested = any(_provider_name(p) == "TensorrtExecutionProvider" for p in base_providers)

    attempts: List[Tuple[List[Any], str, bool]] = []
    if trt_requested:
        attempts.append((base_providers, "trt", False))
    if enable_cuda_graph and has_cuda:
        cg_providers: List[Any] = [
            (
                "CUDAExecutionProvider",
                {
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "do_copy_in_default_stream": "1",
                    "enable_cuda_graph": "1",
                },
            ),
            "CPUExecutionProvider",
        ]
        attempts.append((cg_providers, "cuda_graph", True))
    if has_cuda:
        non_trt_providers = [
            p for p in base_providers if _provider_name(p) != "TensorrtExecutionProvider"
        ]
        if non_trt_providers:
            attempts.append((non_trt_providers, "cuda", False))
    elif not trt_requested and base_providers != ["CPUExecutionProvider"]:
        attempts.append((base_providers, "other", False))
    attempts.append((["CPUExecutionProvider"], "cpu", False))

    fallback_reasons: List[str] = []
    last_exc: Optional[Exception] = None

    for providers, kind, is_cg in attempts:
        try:
            opts = sess_options
            if opts is None:
                opts = ort_mod.SessionOptions()
                opts.graph_optimization_level = ort_mod.GraphOptimizationLevel.ORT_ENABLE_ALL

            sess = ort_mod.InferenceSession(onnx_path, sess_options=opts, providers=providers)
            active_provs = list(sess.get_providers()) if hasattr(sess, "get_providers") else []
            primary = active_provs[0] if active_provs else "CPUExecutionProvider"

            if kind == "trt" and "TensorrtExecutionProvider" not in active_provs:
                msg = (
                    f"TensorrtExecutionProvider failed to initialize "
                    f"(ORT fell back to {active_provs}); falling back to CUDAExecutionProvider"
                )
                fallback_reasons.append(msg)
                continue
            if is_cg and "CUDAExecutionProvider" not in active_provs:
                msg = f"CUDAExecutionProvider not active for CUDA graph (active={active_provs})"
                fallback_reasons.append(msg)
                continue
            if kind == "cuda" and "CUDAExecutionProvider" not in active_provs:
                msg = f"CUDAExecutionProvider not active (active={active_provs})"
                fallback_reasons.append(msg)
                continue

            fallback_reason = "; ".join(fallback_reasons) if fallback_reasons else None
            meta: Dict[str, Any] = {
                "provider": primary,
                "providers": active_provs,
                "cuda_graph": bool(is_cg),
                "trt_attempted": bool(trt_requested),
                "fallback_reason": fallback_reason,
            }

            if build_bundle_fn is not None:
                bundle = build_bundle_fn(sess, meta, is_cg)
                return bundle, meta
            return sess, meta
        except Exception as exc:
            last_exc = exc
            fallback_reasons.append(f"{kind} failed: {type(exc).__name__}: {exc}")
            continue

    raise RuntimeError(f"ONNX oturumu başlatılamadı ({onnx_path}): {last_exc}")


def load_onnx_session_with_cuda(
    onnx_path: str,
    enable_cuda_graph: bool = True,
    enable_trt: bool = False,
    trt_cache_dir: Optional[str] = None,
    sess_options: Optional[Any] = None,
    ort_module: Optional[Any] = None,
    return_metadata: bool = False,
) -> Any:
    """
    ONNX Runtime oturumunu TRT (isteğe bağlı) -> CUDA Graph -> CUDA -> CPU geri dönüş
    zinciriyle yükler. Varsayılan olarak `InferenceSession` döndürür (`provider_info` ekli);
    `return_metadata=True` ise `(session, metadata)` döndürür.
    """
    preload_nvidia_cuda_libs()
    ort_mod = ort_module
    if ort_mod is None:
        import onnxruntime as ort

        ort_mod = ort
    if hasattr(ort_mod, "preload_dlls"):
        try:
            ort_mod.preload_dlls()
        except Exception:
            pass

    sess, meta = _create_onnx_session_with_fallback(
        ort_mod=ort_mod,
        onnx_path=str(onnx_path),
        enable_cuda_graph=enable_cuda_graph,
        enable_trt=enable_trt,
        trt_cache_dir=trt_cache_dir,
        sess_options=sess_options,
    )
    try:
        sess.provider_info = meta
    except Exception:
        pass
    if return_metadata:
        return sess, meta
    return sess


class ONNXCascadeRunner:
    """
    Ön-tahsisli letterbox tamponu, `cv2.dnn.blobFromImage`, kalıcı GPU `OrtValue` +
    `IOBinding`, güvenli geri dönüşlü `enable_cuda_graph='1'` ve isteğe bağlı süreç içi
    oturum önbelleği ile yüksek hızlı 2-kademeli ONNX çıkarım çalıştırıcısı.
    """

    def __init__(
        self,
        model_path: str,
        cls_model_path: Optional[str] = None,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
        enable_cuda_graph: bool = True,
        enable_trt: bool = False,
        trt_cache_dir: Optional[str] = None,
        use_session_cache: bool = True,
        target_classes: Optional[Dict[int, str]] = None,
        stage2_names: Optional[Dict[int, str]] = None,
    ):
        self.model_path = str(model_path)
        self.cls_model_path = str(cls_model_path) if cls_model_path else ""
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.enable_cuda_graph = bool(enable_cuda_graph)
        self.enable_trt = bool(enable_trt) or os.environ.get(
            "RC_SIM_ENABLE_TRT", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        self.trt_cache_dir = trt_cache_dir
        self.use_session_cache = bool(use_session_cache)

        self.target_classes = dict(target_classes or _DEFAULT_TARGET_CLASSES)
        self.name_to_cls_id = {v: k for k, v in self.target_classes.items()}
        self.name_to_cls_id.setdefault("traffic_sign", 4)
        self.stage1_names = dict(self.target_classes)
        self.stage2_names = dict(stage2_names or _DEFAULT_STAGE2_NAMES)

        self.onnx_session = None
        self.cls_onnx_session = None
        self.input_name: str = "images"
        self.output_name: str = "output0"
        self.input_hw: Tuple[int, int] = (768, 768)
        self.cls_input_name: str = "images"
        self.cls_output_name: str = "output0"
        self.cls_input_hw: Tuple[int, int] = (128, 128)

        self.active_provider: str = "CPUExecutionProvider"
        self.cuda_graph_active: bool = False
        self.cls_cuda_graph_active: bool = False
        self.fallback_reason: Optional[str] = None
        self.cls_fallback_reason: Optional[str] = None
        self.has_stage2_cls: bool = False
        self.last_infer_ms: float = 0.0
        self.last_cls_ms: float = 0.0

        self._det_bundle: Optional[Dict[str, Any]] = None
        self._cls_bundle: Optional[Dict[str, Any]] = None
        self._cls_adapter: Optional[_IOBindingSessionAdapter] = None
        self._letterbox_buf: Optional[np.ndarray] = None
        self._letterbox_pad: Optional[Tuple[int, int, int, int]] = None
        self._blob_buf: Optional[np.ndarray] = None

        self._load_sessions()

    @staticmethod
    def _static_shape(raw_shape: Sequence[Any], default_shape: Tuple[int, ...]) -> Tuple[int, ...]:
        out = []
        for idx, dim in enumerate(default_shape):
            val = raw_shape[idx] if idx < len(raw_shape) else dim
            out.append(int(val) if isinstance(val, int) and val > 0 else int(dim))
        return tuple(out)

    @staticmethod
    def _build_session_options(ort_mod: Any) -> Any:
        opts = ort_mod.SessionOptions()
        opts.graph_optimization_level = ort_mod.GraphOptimizationLevel.ORT_ENABLE_ALL
        return opts

    def _create_bound_bundle(
        self,
        ort_mod: Any,
        onnx_path: str,
        default_in_shape: Tuple[int, int, int, int],
        default_out_shape: Tuple[int, ...],
        allow_cuda_graph: bool,
        allow_trt: bool,
    ) -> Dict[str, Any]:
        """
        Tek bir ONNX modeli için Session + opsiyonel persistent GPU OrtValue + IOBinding kurar.
        `enable_cuda_graph='1'` etkinken ısınma dahil asla düz `session.run()` çağırmaz.
        """
        sess_opts = self._build_session_options(ort_mod)

        def _build_bundle(sess: Any, meta: Dict[str, Any], is_cg: bool) -> Dict[str, Any]:
            inp_meta = sess.get_inputs()[0]
            out_meta = sess.get_outputs()[0]
            inp_name = inp_meta.name
            out_name = out_meta.name
            in_shape = self._static_shape(inp_meta.shape, default_in_shape)
            out_shape = self._static_shape(out_meta.shape, default_out_shape)
            primary = meta["provider"]

            use_cuda_iob = "CUDA" in primary
            if use_cuda_iob:
                inp_ov = ort_mod.OrtValue.ortvalue_from_shape_and_type(
                    list(in_shape), np.float32, "cuda", 0
                )
                out_ov = ort_mod.OrtValue.ortvalue_from_shape_and_type(
                    list(out_shape), np.float32, "cuda", 0
                )
                iob = sess.io_binding()
                iob.bind_ortvalue_input(inp_name, inp_ov)
                iob.bind_ortvalue_output(out_name, out_ov)
                inp_ov.update_inplace(np.zeros(in_shape, dtype=np.float32))
                sess.run_with_iobinding(iob)
                sess.run_with_iobinding(iob)
                return {
                    "session": sess,
                    "input_name": inp_name,
                    "output_name": out_name,
                    "in_shape": in_shape,
                    "out_shape": out_shape,
                    "primary_provider": primary,
                    "use_iobinding": True,
                    "cuda_graph": is_cg,
                    "fallback_reason": meta.get("fallback_reason"),
                    "inp_ov": inp_ov,
                    "out_ov": out_ov,
                    "iobinding": iob,
                    "lock": threading.Lock(),
                }

            if is_cg:
                # Güvenlik kilidi: enable_cuda_graph='1' oturumunda düz session.run() asla çağrılmaz
                raise RuntimeError("CUDA graph requires CUDA IOBinding")

            dummy = np.zeros(in_shape, dtype=np.float32)
            sess.run([out_name], {inp_name: dummy})
            return {
                "session": sess,
                "input_name": inp_name,
                "output_name": out_name,
                "in_shape": in_shape,
                "out_shape": out_shape,
                "primary_provider": primary,
                "use_iobinding": False,
                "cuda_graph": False,
                "fallback_reason": meta.get("fallback_reason"),
                "inp_ov": None,
                "out_ov": None,
                "iobinding": None,
                "lock": threading.Lock(),
            }

        bundle, _meta = _create_onnx_session_with_fallback(
            ort_mod=ort_mod,
            onnx_path=onnx_path,
            enable_cuda_graph=allow_cuda_graph,
            enable_trt=allow_trt,
            trt_cache_dir=self.trt_cache_dir,
            sess_options=sess_opts,
            build_bundle_fn=_build_bundle,
        )
        return bundle

    def _provider_cache_key(self, ort_mod: Any) -> str:
        provs = get_preferred_onnx_providers(
            ort_mod, enable_trt=self.enable_trt, trt_cache_dir=self.trt_cache_dir
        )
        return (
            f"cg={int(self.enable_cuda_graph)}|trt={int(self.enable_trt)}|"
            f"prov={repr(provs)}"
        )

    def _load_sessions(self) -> None:
        if not self.model_path or not os.path.isfile(self.model_path):
            return

        preload_nvidia_cuda_libs()
        try:
            import onnxruntime as ort
        except Exception:
            return

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass

        det_abs = os.path.abspath(self.model_path)
        cls_abs = os.path.abspath(self.cls_model_path) if self.cls_model_path and os.path.isfile(self.cls_model_path) else ""
        prov_key = self._provider_cache_key(ort)
        cache_key = (det_abs, cls_abs, prov_key)

        cached = None
        if self.use_session_cache:
            with _ORT_SESSION_CACHE_LOCK:
                cached = _ORT_SESSION_CACHE.get(cache_key)

        if cached is not None:
            det_bundle = cached["det"]
            cls_bundle = cached.get("cls")
        else:
            det_bundle = self._create_bound_bundle(
                ort_mod=ort,
                onnx_path=det_abs,
                default_in_shape=(1, 3, 768, 768),
                default_out_shape=(1, 18, 12096),
                allow_cuda_graph=self.enable_cuda_graph,
                allow_trt=self.enable_trt,
            )
            cls_bundle = None
            if cls_abs and cls_abs.lower().endswith(".onnx"):
                try:
                    cls_bundle = self._create_bound_bundle(
                        ort_mod=ort,
                        onnx_path=cls_abs,
                        default_in_shape=(1, 3, 128, 128),
                        default_out_shape=(1, len(self.stage2_names)),
                        allow_cuda_graph=self.enable_cuda_graph,
                        allow_trt=self.enable_trt,
                    )
                except Exception:
                    cls_bundle = None

            if self.use_session_cache:
                with _ORT_SESSION_CACHE_LOCK:
                    _ORT_SESSION_CACHE[cache_key] = {"det": det_bundle, "cls": cls_bundle}

        self._det_bundle = det_bundle
        self.onnx_session = det_bundle["session"]
        self.input_name = det_bundle["input_name"]
        self.output_name = det_bundle["output_name"]
        self.input_hw = (int(det_bundle["in_shape"][2]), int(det_bundle["in_shape"][3]))
        self.active_provider = det_bundle["primary_provider"]
        self.cuda_graph_active = bool(det_bundle["cuda_graph"])
        self.fallback_reason = det_bundle.get("fallback_reason")

        meta_map = self.onnx_session.get_modelmeta().custom_metadata_map or {}
        if "names" in meta_map:
            self.stage1_names = _parse_onnx_names(meta_map["names"], self.target_classes)

        if cls_bundle is not None:
            self._cls_bundle = cls_bundle
            self.cls_onnx_session = cls_bundle["session"]
            self.cls_input_name = cls_bundle["input_name"]
            self.cls_output_name = cls_bundle["output_name"]
            self.cls_input_hw = (int(cls_bundle["in_shape"][2]), int(cls_bundle["in_shape"][3]))
            self.cls_cuda_graph_active = bool(cls_bundle["cuda_graph"])
            self.cls_fallback_reason = cls_bundle.get("fallback_reason")
            self.has_stage2_cls = True
            c_meta = self.cls_onnx_session.get_modelmeta().custom_metadata_map or {}
            if "names" in c_meta:
                self.stage2_names = _parse_onnx_names(c_meta["names"], self.stage2_names)
            if cls_bundle["use_iobinding"]:
                self._cls_adapter = _IOBindingSessionAdapter(
                    session=cls_bundle["session"],
                    iobinding=cls_bundle["iobinding"],
                    inp_ov=cls_bundle["inp_ov"],
                    out_ov=cls_bundle["out_ov"],
                    input_name=cls_bundle["input_name"],
                    lock=cls_bundle["lock"],
                )

    def _letterbox_into_buffer(
        self, frame_bgr: np.ndarray
    ) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        orig_h, orig_w = frame_bgr.shape[:2]
        in_h, in_w = self.input_hw
        if orig_h == in_h and orig_w == in_w:
            return frame_bgr, 1.0, (0.0, 0.0)

        scale = min(in_h / float(orig_h), in_w / float(orig_w))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        dw = (in_w - new_w) / 2.0
        dh = (in_h - new_h) / 2.0
        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))

        if (
            top >= 0
            and bottom >= 0
            and left >= 0
            and right >= 0
            and (top + new_h + bottom) == in_h
            and (left + new_w + right) == in_w
        ):
            if self._letterbox_buf is None or self._letterbox_buf.shape != (in_h, in_w, 3):
                self._letterbox_buf = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
                self._letterbox_pad = None
            pad_key = (top, bottom, left, right)
            if self._letterbox_pad != pad_key:
                self._letterbox_buf.fill(114)
                self._letterbox_pad = pad_key
            roi = self._letterbox_buf[top : top + new_h, left : left + new_w]
            if (orig_w, orig_h) != (new_w, new_h):
                cv2.resize(frame_bgr, (new_w, new_h), dst=roi, interpolation=cv2.INTER_LINEAR)
            else:
                np.copyto(roi, frame_bgr)
            return self._letterbox_buf, float(scale), (float(dw), float(dh))

        return letterbox_bgr(frame_bgr, (in_h, in_w))

    def preprocess_stage1(
        self, frame_bgr: np.ndarray
    ) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        """Ön-tahsisli letterbox + NCHW float32 tamponu ile tam eşlenikli tensör üretir."""
        in_h, in_w = self.input_hw
        padded, scale, (dw, dh) = self._letterbox_into_buffer(frame_bgr)
        if self._blob_buf is None or self._blob_buf.shape != (1, 3, in_h, in_w):
            self._blob_buf = np.empty((1, 3, in_h, in_w), dtype=np.float32)
        b_ch, g_ch, r_ch = cv2.split(padded)
        f32_255 = np.float32(255.0)
        np.divide(r_ch, f32_255, out=self._blob_buf[0, 0], dtype=np.float32)
        np.divide(g_ch, f32_255, out=self._blob_buf[0, 1], dtype=np.float32)
        np.divide(b_ch, f32_255, out=self._blob_buf[0, 2], dtype=np.float32)
        return self._blob_buf, scale, (dw, dh)

    def run_stage1_raw(self, blob: np.ndarray) -> Tuple[np.ndarray, float]:
        """Ön-işlenmiş 1. kademe tensörü üzerinden ham ONNX çıktısı üretir."""
        if self._det_bundle is None or self.onnx_session is None:
            return np.zeros((0,), dtype=np.float32), 0.0
        b = self._det_bundle
        arr = np.ascontiguousarray(blob, dtype=np.float32)
        t0 = time.perf_counter()
        if b["use_iobinding"]:
            with b["lock"]:
                b["inp_ov"].update_inplace(arr)
                self.onnx_session.run_with_iobinding(b["iobinding"])
                out = b["out_ov"].numpy().copy()
        else:
            if b["cuda_graph"]:
                raise RuntimeError("session.run() cannot be called when enable_cuda_graph='1'")
            out = self.onnx_session.run([self.output_name], {self.input_name: arr})[0]
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_infer_ms = infer_ms
        return out, infer_ms

    def predict_raw_stage1(
        self, frame_bgr: np.ndarray
    ) -> Tuple[np.ndarray, float, Tuple[float, float], float]:
        """Kareyi ön-işleyip ham Stage-1 tensörünü, ölçeği, dolguyu ve süreyi döndürür."""
        blob, r_scale, (dw, dh) = self.preprocess_stage1(frame_bgr)
        outputs, infer_ms = self.run_stage1_raw(blob)
        return outputs, r_scale, (dw, dh), infer_ms

    def run_stage1(
        self,
        frame_bgr: np.ndarray,
        conf_thresh: Optional[float] = None,
        iou_thresh: Optional[float] = None,
    ) -> Tuple[List[List[Any]], float]:
        """1. Kademe tespiti çalıştırır: `([[x1, y1, x2, y2, conf, cls_id], ...], infer_ms)`."""
        if frame_bgr is None or frame_bgr.size == 0 or self.onnx_session is None:
            return [], 0.0
        orig_h, orig_w = frame_bgr.shape[:2]
        outputs, r_scale, (dw, dh), infer_ms = self.predict_raw_stage1(frame_bgr)
        dets = _decode_yolo_stage1_output(
            outputs=outputs,
            orig_h=orig_h,
            orig_w=orig_w,
            r_scale=r_scale,
            dw=dw,
            dh=dh,
            conf_thresh=self.conf_thresh if conf_thresh is None else float(conf_thresh),
            iou_thresh=self.iou_thresh if iou_thresh is None else float(iou_thresh),
            stage1_names=self.stage1_names,
            name_to_cls_id=self.name_to_cls_id,
        )
        return dets, infer_ms

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_thresh: Optional[float] = None,
        iou_thresh: Optional[float] = None,
    ) -> List[List[Any]]:
        """2 kademeli tam ONNX çıkarımı döndürür: `[[x1, y1, x2, y2, conf, cls_id], ...]`."""
        stage1_dets, _ = self.run_stage1(
            frame_bgr, conf_thresh=conf_thresh, iou_thresh=iou_thresh
        )
        if not stage1_dets:
            return []
        if not self.has_stage2_cls:
            return stage1_dets

        cls_session_or_adapter = (
            self._cls_adapter if self._cls_adapter is not None else self.cls_onnx_session
        )
        results: List[List[Any]] = []
        for x1, y1, x2, y2, det_conf, det_cls in stage1_dets:
            if 4 <= det_cls <= 11 or det_cls in (14, 15, 16):
                det_cls, det_conf, _name, cls_ms = resolve_stage2_classification(
                    frame_bgr=frame_bgr,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    stage1_cls_id=det_cls,
                    stage1_conf=det_conf,
                    cls_onnx_session=cls_session_or_adapter,
                    cls_pt_model=None,
                    cls_input_name=self.cls_input_name,
                    cls_output_name=self.cls_output_name,
                    cls_input_hw=self.cls_input_hw,
                    stage2_names=self.stage2_names,
                    target_classes=self.target_classes,
                    name_to_cls_id=self.name_to_cls_id,
                )
                self.last_cls_ms = cls_ms
            results.append([x1, y1, x2, y2, det_conf, det_cls])
        return results


def benchmark_onnx_providers(
    model_path: str,
    cls_model_path: Optional[str] = None,
    include_trt: bool = True,
    iters: int = 20,
    warmup: int = 5,
) -> Dict[str, Any]:
    """
    ONNX Runtime sağlayıcılarını (CUDA Graph + IOBinding, Standart CUDA ve isteğe bağlı
    TensorRT FP16) karşılaştırır; JSON serileştirilebilir yapılandırılmış metrikler döndürür.
    """
    preload_nvidia_cuda_libs()
    try:
        import onnxruntime as ort

        avail_providers = list(ort.get_available_providers())
    except Exception as exc:
        return {
            "model_path": str(model_path),
            "cls_model_path": str(cls_model_path) if cls_model_path else None,
            "iters": int(iters),
            "available_providers": [],
            "trt_available_in_ort": False,
            "trt_active": False,
            "results": [],
            "fallback_reason": f"onnxruntime unavailable: {type(exc).__name__}: {exc}",
        }

    if not model_path or not os.path.isfile(model_path):
        return {
            "model_path": str(model_path),
            "cls_model_path": str(cls_model_path) if cls_model_path else None,
            "iters": int(iters),
            "available_providers": avail_providers,
            "trt_available_in_ort": "TensorrtExecutionProvider" in avail_providers,
            "trt_active": False,
            "results": [],
            "fallback_reason": f"Model not found: {model_path}",
        }

    n_iters = max(1, int(iters))
    n_warmup = max(1, int(warmup))
    frame = np.full((640, 640, 3), 90, dtype=np.uint8)
    frame[180:300, 270:370] = (30, 30, 220)

    configs: List[Tuple[str, str, Dict[str, Any]]] = [
        (
            "cuda_graph_iobinding",
            "CUDAExecutionProvider",
            {"enable_cuda_graph": True, "enable_trt": False},
        ),
        (
            "cuda_standard_iobinding",
            "CUDAExecutionProvider",
            {"enable_cuda_graph": False, "enable_trt": False},
        ),
    ]
    if include_trt:
        configs.append(
            (
                "tensorrt_fp16",
                "TensorrtExecutionProvider",
                {"enable_cuda_graph": True, "enable_trt": True},
            )
        )

    results: List[Dict[str, Any]] = []
    for label, requested_provider, opts in configs:
        try:
            runner = ONNXCascadeRunner(
                model_path=model_path,
                cls_model_path=cls_model_path,
                use_session_cache=False,
                **opts,
            )
            if runner.onnx_session is None:
                results.append(
                    {
                        "label": label,
                        "requested_provider": requested_provider,
                        "provider": None,
                        "cuda_graph": False,
                        "trt_active": False,
                        "mean_ms": None,
                        "fallback_reason": "ONNX session failed to initialize",
                    }
                )
                continue

            for _ in range(n_warmup):
                runner.run_stage1(frame)

            latencies_ms: List[float] = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                runner.run_stage1(frame)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            arr = np.asarray(latencies_ms, dtype=np.float64)
            mean_ms = float(np.mean(arr))

            cls_mean_ms: Optional[float] = None
            if runner.has_stage2_cls:
                cls_sess = (
                    runner._cls_adapter
                    if runner._cls_adapter is not None
                    else runner.cls_onnx_session
                )
                if cls_sess is not None:
                    for _ in range(n_warmup):
                        resolve_stage2_classification(
                            frame_bgr=frame,
                            x1=270,
                            y1=180,
                            x2=370,
                            y2=300,
                            stage1_cls_id=4,
                            stage1_conf=0.80,
                            cls_onnx_session=cls_sess,
                            cls_pt_model=None,
                            cls_input_name=runner.cls_input_name,
                            cls_output_name=runner.cls_output_name,
                            cls_input_hw=runner.cls_input_hw,
                            stage2_names=runner.stage2_names,
                            target_classes=runner.target_classes,
                            name_to_cls_id=runner.name_to_cls_id,
                        )
                    cls_lat: List[float] = []
                    for _ in range(n_iters):
                        tc0 = time.perf_counter()
                        resolve_stage2_classification(
                            frame_bgr=frame,
                            x1=270,
                            y1=180,
                            x2=370,
                            y2=300,
                            stage1_cls_id=4,
                            stage1_conf=0.80,
                            cls_onnx_session=cls_sess,
                            cls_pt_model=None,
                            cls_input_name=runner.cls_input_name,
                            cls_output_name=runner.cls_output_name,
                            cls_input_hw=runner.cls_input_hw,
                            stage2_names=runner.stage2_names,
                            target_classes=runner.target_classes,
                            name_to_cls_id=runner.name_to_cls_id,
                        )
                        cls_lat.append((time.perf_counter() - tc0) * 1000.0)
                    cls_mean_ms = round(float(np.mean(cls_lat)), 3)

            results.append(
                {
                    "label": label,
                    "requested_provider": requested_provider,
                    "provider": str(runner.active_provider),
                    "cuda_graph": bool(runner.cuda_graph_active),
                    "trt_active": bool(runner.active_provider == "TensorrtExecutionProvider"),
                    "has_stage2_cls": bool(runner.has_stage2_cls),
                    "cls_cuda_graph": bool(runner.cls_cuda_graph_active),
                    "mean_ms": round(mean_ms, 3),
                    "p50_ms": round(float(np.percentile(arr, 50.0)), 3),
                    "p95_ms": round(float(np.percentile(arr, 95.0)), 3),
                    "min_ms": round(float(np.min(arr)), 3),
                    "max_ms": round(float(np.max(arr)), 3),
                    "fps": round(1000.0 / mean_ms, 1) if mean_ms > 0.0 else 0.0,
                    "cls_mean_ms": cls_mean_ms,
                    "fallback_reason": runner.fallback_reason,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "label": label,
                    "requested_provider": requested_provider,
                    "provider": None,
                    "cuda_graph": False,
                    "trt_active": False,
                    "mean_ms": None,
                    "fallback_reason": f"{type(exc).__name__}: {exc}",
                }
            )

    return {
        "model_path": str(model_path),
        "cls_model_path": str(cls_model_path) if cls_model_path else None,
        "iters": n_iters,
        "available_providers": avail_providers,
        "trt_available_in_ort": "TensorrtExecutionProvider" in avail_providers,
        "trt_active": bool(any(r.get("trt_active") for r in results)),
        "results": results,
    }
