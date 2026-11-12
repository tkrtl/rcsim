import threading

import numpy as np
import pytest

from fusion_and_controller import SensorFusionAndController
from perception_tracker import AsyncInferenceWorker, TemporalDetectionTracker


def _det(x1=280, y1=200, x2=360, y2=400, cls_id=4, name="sign_stop", dist=1.5):
    return {
        "bbox": [x1, y1, x2, y2],
        "conf": 0.9,
        "cls_id": cls_id,
        "cls_name": name,
        "dist_m": dist,
    }


def test_tracker_requires_multiple_hits_before_publishing():
    tracker = TemporalDetectionTracker(min_hits=2, max_age_frames=2)
    assert tracker.update([_det()]) == []

    confirmed = tracker.update([_det()])
    assert len(confirmed) == 1
    assert confirmed[0]["hits"] == 2
    assert confirmed[0]["cls_name"] == "sign_stop"


def test_tracker_tolerates_short_dropout_then_expires():
    tracker = TemporalDetectionTracker(min_hits=2, max_age_frames=1)
    tracker.update([_det()])
    tracker.update([_det()])

    assert len(tracker.update([])) == 1
    assert tracker.update([]) == []


def test_tracker_class_vote_smooths_single_frame_misclassification():
    tracker = TemporalDetectionTracker(min_hits=2, class_history=5)
    tracker.update([_det(cls_id=4, name="sign_stop")])
    tracker.update([_det(cls_id=4, name="sign_stop")])
    tracker.update([_det(cls_id=10, name="sign_no_entry")])
    out = tracker.update([_det(cls_id=4, name="sign_stop")])

    assert len(out) == 1
    assert out[0]["cls_id"] == 4
    assert out[0]["cls_name"] == "sign_stop"


def test_async_worker_runs_in_background_and_latest_is_visible():
    started = threading.Event()
    release = threading.Event()

    def infer(value):
        started.set()
        release.wait(timeout=2.0)
        return value * 2

    worker = AsyncInferenceWorker(infer, stale_after_sec=2.0)
    try:
        assert worker.submit(21)
        assert started.wait(timeout=2.0)
        release.set()
        assert worker.wait_latest(timeout_sec=2.0) == 42
        assert worker.latest(max_age_sec=2.0) == 42
    finally:
        worker.stop()


def test_lidar_camera_bearing_mapping():
    controller = SensorFusionAndController()
    lidar_ranges = np.full(len(controller.relative_angles), 12.0, dtype=np.float32)
    bearing = np.radians(-10.0)
    center = int(np.argmin(np.abs(controller.relative_angles - bearing)))
    lidar_ranges[center - 4 : center + 5] = 1.5

    fused = controller.fuse_camera_lidar(
        [[340, 200, 420, 400, 0.9, 4]], lidar_ranges, apply_tracking=False
    )

    assert len(fused) == 1
    obj = fused[0]
    assert obj["dist_m"] == pytest.approx(1.5, abs=0.05)
    assert obj["theta_min_rad"] < obj["theta_max_rad"]
    assert -14.0 < obj["theta_deg"] < -6.0


def test_left_side_detection_maps_to_positive_bearing():
    controller = SensorFusionAndController()
    lidar_ranges = np.full(len(controller.relative_angles), 12.0, dtype=np.float32)
    left_angle = np.radians(28.0)
    idx = int(np.argmin(np.abs(controller.relative_angles - left_angle)))
    lidar_ranges[idx - 3 : idx + 4] = 2.0

    fused = controller.fuse_camera_lidar(
        [[100, 300, 180, 360, 0.9, 4]],
        lidar_ranges,
        apply_tracking=False,
    )

    assert len(fused) == 1
    assert fused[0]["theta_deg"] > 0.0
    assert fused[0]["dist_m"] == pytest.approx(2.0, abs=0.1)
