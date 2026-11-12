"""
Algı kararlılığı yardımcıları:
- TemporalDetectionTracker: Çoklu-kare onayı, IoU eşleştirme, sınıf oylaması ve
  bbox/mesafe EMA yumuşatması ile tek karelik tabela/ışık titremesini engeller.
- AsyncInferenceWorker: ONNX çıkarımını ayrı bir daemon iş parçacığında çalıştırır;
  LiDAR + BEV + kontrol döngüsü çıkarım gecikmesini beklemeden 50+ Hz akar.
"""

import queue
import threading
import time
from collections import Counter, deque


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

        # 1. IoU matrisi üzerinden açgözlü eşleştirme
        pairs = []
        for t_idx, track in enumerate(self.tracks):
            for d_idx, det in enumerate(normalized):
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
            track.last_seen = time.monotonic()

        # 2. Mevcut ama eşleşmeyen izleri yaşlandır (yeni izler bu karede yaşlanmaz)
        for t_idx, track in enumerate(self.tracks):
            if t_idx not in matched_tracks:
                track.age += 1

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
            }
            for track in self.tracks
            if track.hits >= self.min_hits
        ]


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
        self._latest_result = None
        self._latest_ts = 0.0
        self._last_error = None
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
                payload = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if payload is self._STOP:
                break
            try:
                result = self.infer_fn(payload)
            except Exception as exc:  # çıkarım hatası ana döngüyü durdurmasın
                result = None
                self._last_error = exc
            with self._lock:
                self._latest_result = result
                self._latest_ts = time.monotonic()

    def submit(self, payload):
        """En yeni kareyi kuyruğa bırakır; ana iş parçacığını asla bloke etmez."""
        if not self.enabled:
            return False
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(payload)
            return True
        except queue.Full:
            return False

    def latest(self, max_age_sec=None):
        """Tamamlanmış en son sonucu döndürür; bayatsa None."""
        with self._lock:
            result = self._latest_result
            ts = self._latest_ts
        if result is None:
            return None
        limit = self.stale_after_sec if max_age_sec is None else float(max_age_sec)
        if limit > 0.0 and (time.monotonic() - ts) > limit:
            return None
        return result

    def wait_latest(self, timeout_sec=0.35):
        """İlk kare için kısa süre bekler; ana döngüde sürekli bloklama yapmaz."""
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        while time.monotonic() < deadline:
            result = self.latest(max_age_sec=0.0)
            if result is not None:
                return result
            time.sleep(0.002)
        return None

    @property
    def last_error(self):
        return self._last_error

    def stop(self):
        if not self.enabled:
            return
        self._stop_event.set()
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
