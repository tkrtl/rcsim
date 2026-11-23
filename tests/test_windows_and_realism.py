import math
import sys
import threading

import numpy as np
import pytest

import config
from camera_3d_renderer import Camera3DRenderer
from core_racing_brain import CoreRacingBrain, VisualDetection
from donkey_online_client import DonkeyOnlineRaceClient, EmbeddedDonkeySimServer
from fusion_and_controller import YOLOInferenceEngine
from perception_tracker import AsyncInferenceWorker, preload_nvidia_cuda_libs
from track_and_physics import AckermannVehicle, LiDAR2D, Obstacle, RaceTrack, RealismConfig


def test_windows_utf8_display_and_unicode_cv2_io(monkeypatch, tmp_path):
    config.configure_windows_console_utf8()

    monkeypatch.delenv("HEADLESS", raising=False)
    monkeypatch.delenv("SDL_VIDEODRIVER", raising=False)
    if sys.platform in ("win32", "darwin"):
        assert config.has_gui_display() is True

    monkeypatch.setenv("HEADLESS", "1")
    assert config.has_gui_display() is False

    monkeypatch.delenv("HEADLESS", raising=False)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    assert config.has_gui_display() is False

    img = np.zeros((32, 48, 3), dtype=np.uint8)
    img[4:20, 8:36] = (40, 180, 240)
    unicode_file = str(tmp_path / "şğüöçİ_test.png")

    assert config.imwrite_unicode(unicode_file, img) is True
    loaded = config.imread_unicode(unicode_file)
    assert loaded is not None
    assert loaded.shape == img.shape
    assert np.array_equal(loaded, img)


def test_cuda_preload_and_onnx_providers():
    loaded = preload_nvidia_cuda_libs()
    assert isinstance(loaded, list)

    import onnxruntime as ort

    providers = config.get_preferred_onnx_providers(ort)
    assert isinstance(providers, list)
    assert "CPUExecutionProvider" in providers
    assert config.get_preferred_onnx_providers(None) == ["CPUExecutionProvider"]


def test_ackermann_reverse_wall_collision_never_flips_speed_positive():
    track = RaceTrack()
    vehicle = AckermannVehicle(x=3.5, y=1.08, heading=math.pi / 2.2, cfg=config.load_config())
    vehicle.speed = -2.2
    vehicle.target_speed = -2.2

    vehicle.update(0.02, track)

    assert vehicle.collided is True
    assert vehicle.speed <= 0.0


def test_ackermann_continuous_wall_contact_counts_rising_edges_only():
    track = RaceTrack()
    vehicle = AckermannVehicle(x=3.5, y=1.04, heading=-math.pi / 2.0, cfg=config.load_config())
    vehicle.speed = 1.5

    vehicle.resolve_wall_collision(track)
    assert vehicle.collided is True
    assert vehicle.collision_count == 1

    # Re-pin inside the wall without separating first -> no duplicate collision increment
    vehicle.y = 1.04
    vehicle.resolve_wall_collision(track)
    assert vehicle.collided is True
    assert vehicle.collision_count == 1

    # Separate cleanly, then re-contact -> second rising edge increments count
    vehicle.y = 2.2
    vehicle.resolve_wall_collision(track)
    assert vehicle.collided is False

    vehicle.y = 1.04
    vehicle.resolve_wall_collision(track)
    assert vehicle.collided is True
    assert vehicle.collision_count == 2


def test_ackermann_obstacle_collision_pushes_damps_and_counts():
    track = RaceTrack()
    box = Obstacle(1, 1, x=4.45, y=2.2)
    vehicle = AckermannVehicle(x=4.15, y=2.2, heading=0.0, cfg=config.load_config())
    vehicle.speed = 2.5
    vehicle.target_speed = 2.5

    vehicle.update(0.02, track, obstacles=[box])

    assert vehicle.obstacle_collision_count == 1
    assert vehicle.speed < 2.5
    assert vehicle.x < 4.15 + 2.5 * 0.02


def test_ackermann_realistic_mode_pitch_and_sensor_readouts():
    track = RaceTrack()
    realism = RealismConfig(mode="realistic")
    vehicle = AckermannVehicle(x=3.5, y=2.2, heading=0.0, cfg=config.load_config(), realism=realism)
    rng = np.random.default_rng(7)

    vehicle.target_speed = 4.5
    for _ in range(25):
        vehicle.update(0.02, track)

    vehicle.target_speed = 0.0
    vehicle.emergency_brake = True
    for _ in range(10):
        vehicle.update(0.02, track)

    assert math.isfinite(vehicle.x) and math.isfinite(vehicle.y)
    assert 0.0 < vehicle.x < track.width_m
    assert 0.0 < vehicle.y < track.height_m
    assert math.isfinite(vehicle.speed) and math.isfinite(vehicle.slip_angle_rad)
    assert vehicle.camera_pitch_offset_deg < -1e-3

    imu = vehicle.read_imu(rng=rng)
    assert set(imu.keys()) == {"yaw_rate_rps", "lat_accel_mps2", "long_accel_mps2", "pitch_deg"}
    assert all(math.isfinite(float(v)) for v in imu.values())

    wheel_speed = vehicle.read_wheel_speed(rng=rng)
    assert math.isfinite(wheel_speed)

    tof = vehicle.read_parking_tof(track, obstacles=[], max_range_m=2.0, rng=rng)
    assert set(tof.keys()) == {"right_front_m", "right_rear_m", "rear_m"}
    assert all(0.02 <= float(v) <= 2.0 for v in tof.values())


def test_lidar2d_vectorized_scan_bounds_and_determinism():
    track = RaceTrack()
    lidar = LiDAR2D(cfg=config.load_config())
    realism = RealismConfig(mode="realistic")
    obs = [Obstacle(1, 1, x=7.0, y=2.2)]

    r1, angles1, hits1 = lidar.scan(
        3.5, 2.2, 0.0, track.wall_segments, obs, realism=realism, rng=np.random.default_rng(7)
    )
    r2, angles2, hits2 = lidar.scan(
        3.5, 2.2, 0.0, track.wall_segments, obs, realism=realism, rng=np.random.default_rng(7)
    )

    assert r1.shape == (270,)
    assert angles1.shape == (270,)
    assert hits1.shape == (270, 2)
    assert np.all(np.isfinite(r1))
    assert np.all((r1 >= 0.0) & (r1 <= lidar.max_range))
    assert np.array_equal(r1, r2)
    assert np.array_equal(hits1, hits2)


def test_camera_3d_renderer_occlusion_near_clip_zebra_and_lighting():
    track = RaceTrack()
    renderer = Camera3DRenderer(cfg=config.load_config())

    # 1. Z-buffer wall occlusion: car faces south wall at y=1.0 (1.2m away);
    #    obstacle behind wall at y=-0.4 must be excluded, obstacle inside track kept.
    occluded_box = Obstacle(10, 1, x=3.5, y=-0.4)
    visible_box = Obstacle(11, 1, x=3.5, y=1.45)
    frame_occ, boxes_occ = renderer.render(3.5, 2.2, -math.pi / 2.0, track, [occluded_box, visible_box])
    assert frame_occ.shape == (640, 640, 3)
    assert frame_occ.dtype == np.uint8
    exported_ids = {b[5] for b in boxes_occ}
    assert 10 not in exported_ids
    assert 11 in exported_ids

    # 2. Near-plane clipping right beside the south barrier
    frame_near, _ = renderer.render(3.5, 1.18, -0.25, track, [])
    assert frame_near.shape == (640, 640, 3)
    assert frame_near.dtype == np.uint8

    # 3. Flat ground zebra_crossing (cls_id=13) renders and exports a ground bbox
    zebra = Obstacle(22, 13, x=6.0, y=2.2, heading=0.0)
    frame_z, boxes_z = renderer.render(3.5, 2.2, 0.0, track, [zebra])
    assert frame_z.shape == (640, 640, 3)
    assert any(b[4] == 13 and b[5] == 22 for b in boxes_z)

    # 4. All lighting presets under RealismConfig(mode="realistic")
    for preset in ("daylight_hall", "glare", "dim_indoor", "fog"):
        rc = RealismConfig(mode="realistic", lighting_preset=preset)
        frame_l, _ = renderer.render(
            3.5,
            2.2,
            0.0,
            track,
            [visible_box],
            realism=rc,
            rng=np.random.default_rng(7),
            speed_mps=3.2,
            yaw_rate_rps=0.35,
            lighting_preset=preset,
        )
        assert frame_l.shape == (640, 640, 3)
        assert frame_l.dtype == np.uint8


def test_real_onnx_inference_pure_onnx_does_not_leak_gt_boxes():
    engine = YOLOInferenceEngine(cfg=config.load_config())
    assert engine.is_real_model is True
    assert engine.is_onnx is True
    assert engine.has_stage2_cls is True

    blank_frame = np.full((640, 640, 3), 60, dtype=np.uint8)
    bogus_gt = [(0, 0, 50, 50, 9, 999, 1.5)]

    pure_dets = engine.detect(blank_frame, ground_truth_boxes=bogus_gt, pure_onnx=True)
    assert isinstance(pure_dets, list)
    assert math.isfinite(engine.last_infer_ms) and engine.last_infer_ms >= 0.0
    assert not any(d[5] == 9 and d[0] <= 10 and d[1] <= 10 for d in pure_dets)

    # Contrast: with pure_onnx=False on a blank frame, fallback GT completion injects cls=9
    hybrid_dets = engine.detect(blank_frame, ground_truth_boxes=bogus_gt, pure_onnx=False)
    assert any(d[5] == 9 for d in hybrid_dets)


def test_donkey_binary_lookup_and_embedded_server_ephemeral_port(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    bin_path = DonkeyOnlineRaceClient._find_unity_donkey_binary()
    assert bin_path is None or not bin_path.endswith(".x86_64")

    server = EmbeddedDonkeySimServer(host="127.0.0.1", port=0, show_gui=False)
    try:
        bound_port = server.server_sock.getsockname()[1]
        assert bound_port > 0
        server.start_in_background()
        assert server.thread is not None and server.thread.is_alive()
    finally:
        server.stop()

    assert server.thread is None or not server.thread.is_alive()
    assert server.server_sock.fileno() == -1


def test_core_racing_brain_non_ttc_braking_and_traffic_light_rules():
    brain = CoreRacingBrain(async_inference=False, cfg=config.load_config())
    try:
        # 1. Non-TTC braking: front corridor is 2.0m (>= 0.72m, TTC > 0.28s) while speed is 6.0 m/s
        ranges = np.full(270, 2.0, dtype=np.float32)
        ctrl = brain.compute_lidar_camera_control(
            ranges=ranges,
            angle_min=-math.radians(135.0),
            angle_max=math.radians(135.0),
            current_speed_mps=6.0,
            camera_frame_bgr=None,
            dt=0.02,
        )
        assert ctrl.emergency_brake is False
        assert ctrl.throttle_norm == 0.0
        assert ctrl.brake_norm > 0.0

        # 2. light_yellow stop vs proceed decision
        yellow_det = [
            VisualDetection(
                x1=300, y1=180, x2=340, y2=260, conf=0.9, cls_id=15, cls_name="light_yellow",
                theta_min=-0.05, theta_max=0.05, theta_center=0.0, est_dist_m=2.0,
            )
        ]
        _, stop_for_yellow, _, _ = brain._evaluate_semantic_rules(
            now=10.0, detections=yellow_det, current_speed_mps=1.0
        )
        assert stop_for_yellow is True

        _, proceed_on_yellow, _, _ = brain._evaluate_semantic_rules(
            now=10.1, detections=yellow_det, current_speed_mps=5.0
        )
        assert proceed_on_yellow is False

        # 3. Gated light_green unlatch: far (>= 4.5m) or off-angle (>= 45 deg) must NOT unlatch
        red_det = [
            VisualDetection(
                x1=300, y1=180, x2=340, y2=260, conf=0.9, cls_id=14, cls_name="light_red",
                theta_min=-0.05, theta_max=0.05, theta_center=0.0, est_dist_m=1.5,
            )
        ]
        brain._evaluate_semantic_rules(now=20.0, detections=red_det, current_speed_mps=0.5)
        assert brain.red_light_latched is True

        far_green = [
            VisualDetection(
                x1=300, y1=180, x2=340, y2=260, conf=0.9, cls_id=16, cls_name="light_green",
                theta_min=-0.05, theta_max=0.05, theta_center=0.0, est_dist_m=4.6,
            )
        ]
        brain._evaluate_semantic_rules(now=20.2, detections=far_green, current_speed_mps=0.0)
        assert brain.red_light_latched is True

        off_angle_green = [
            VisualDetection(
                x1=40, y1=180, x2=80, y2=260, conf=0.9, cls_id=16, cls_name="light_green",
                theta_min=math.radians(46.0), theta_max=math.radians(52.0),
                theta_center=math.radians(49.0), est_dist_m=2.0,
            )
        ]
        brain._evaluate_semantic_rules(now=20.4, detections=off_angle_green, current_speed_mps=0.0)
        assert brain.red_light_latched is True

        valid_green = [
            VisualDetection(
                x1=300, y1=180, x2=340, y2=260, conf=0.9, cls_id=16, cls_name="light_green",
                theta_min=-0.05, theta_max=0.05, theta_center=0.0, est_dist_m=2.0,
            )
        ]
        brain._evaluate_semantic_rules(now=20.6, detections=valid_green, current_speed_mps=0.0)
        assert brain.red_light_latched is False
    finally:
        brain.close()


def test_async_inference_worker_seq_and_defensive_copy():
    seen_sums = []
    started = threading.Event()
    release = threading.Event()

    def infer_fn(arr):
        started.set()
        release.wait(timeout=2.0)
        total = int(np.sum(arr))
        seen_sums.append(total)
        return total

    worker = AsyncInferenceWorker(infer_fn=infer_fn, enabled=True, stale_after_sec=2.0)
    try:
        res0, age0, seq0 = worker.latest_with_seq()
        assert res0 is None and age0 is None and seq0 == 0

        buf = np.ones((8, 8), dtype=np.uint8)
        assert worker.submit(buf) is True
        assert started.wait(timeout=2.0)
        # Mutate caller array immediately after submit; worker must have copied defensively
        buf.fill(255)
        release.set()

        assert worker.wait_latest(timeout_sec=2.0) == 64
        res1, age1, seq1 = worker.latest_with_seq()
        assert res1 == 64
        assert age1 is not None and age1 >= 0.0
        assert seq1 == 1 and seq1 > seq0

        buf2 = np.full((8, 8), 2, dtype=np.uint8)
        assert worker.submit(buf2) is True
        deadline_iters = 0
        while deadline_iters < 100:
            res2, _, seq2 = worker.latest_with_seq()
            if seq2 >= 2:
                break
            deadline_iters += 1
            threading.Event().wait(0.01)
        assert seq2 == 2
        assert res2 == 128
        assert seen_sums == [64, 128]
    finally:
        worker.stop()
