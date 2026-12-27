"""Phase 4 tests: 11-axis certification artifact, championship showdown with MPCC, replay renderer."""

import json
from pathlib import Path

import cv2
import numpy as np

from scripts.race_replay_renderer import compose_filmstrip_grid, write_mp4_video

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_race_replay_renderer_filmstrip_and_mp4(tmp_path: Path):
    frames = []
    caps = []
    for i in range(6):
        img = np.full((360, 640, 3), (20 + i * 20, 40 + i * 15, 60 + i * 10), dtype=np.uint8)
        cv2.circle(img, (80 + i * 70, 180), 28, (0, 235, 160), -1)
        frames.append(img)
        caps.append(f"frame {i} t={i * 0.5:.1f}s")

    png_path = tmp_path / "strip.png"
    mp4_path = tmp_path / "clip.mp4"
    out_png = compose_filmstrip_grid(frames, caps, png_path, cols=3, rows=2, tile_size=(320, 180))
    out_mp4 = write_mp4_video(frames, mp4_path, fps=10.0)

    assert out_png is not None and Path(out_png).is_file()
    strip = cv2.imread(str(png_path))
    assert strip is not None and strip.shape == (360, 960, 3)

    assert out_mp4 is not None and Path(out_mp4).is_file() and Path(out_mp4).stat().st_size > 0
    cap = cv2.VideoCapture(str(mp4_path))
    assert cap.isOpened()
    read_count = 0
    while True:
        ok, _fr = cap.read()
        if not ok:
            break
        read_count += 1
    cap.release()
    assert read_count == 6


def test_reference_certification_11_axes_schema_and_zero_collisions():
    cert_path = REPO_ROOT / "benchmarks" / "reference_certification.json"
    assert cert_path.is_file(), f"Missing {cert_path}"
    payload = json.loads(cert_path.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["oracle_rival"] is False

    summary = payload["summary"]
    assert summary["total_collisions"] == 0
    for key in (
        "multi_seed_ok",
        "map_v2_ok",
        "hidden_low_grip_ok",
        "s2r_faults_ok",
        "curved_frenet_h2h_ok",
        "cpu_latency_ok",
        "sysid_roundtrip_ok",
        "mpcc_solo_ok",
        "icp_slam_ok",
        "strong_rival_h2h_ok",
        "bfmc_s2r_ok",
    ):
        assert summary[key] is True, f"Certification axis failed: {key}"

    lat = payload["axes"]["cpu_latency_budget"]
    assert "mpcc" in lat and lat["mpcc"]["p50_ms"] < 3.0
    icp = payload["axes"]["icp_pose_graph_slam"]["icp_slam"]
    assert icp["loop_closures"] >= 1
    assert icp["slam_ate_rmse_m"] < icp["odom_ate_rmse_m"]


def test_championship_results_includes_mpcc_and_zero_collisions():
    path = REPO_ROOT / "benchmarks" / "championship_results.json"
    assert path.is_file(), f"Missing {path}"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["oracle_rival"] is False
    for row in payload["controller_showdown"]:
        ctrls = row["controllers"]
        assert {"pure_pursuit", "lqr", "map", "mpcc"}.issubset(set(ctrls.keys()))
        for name, item in ctrls.items():
            assert item["ok"] is True and item["collisions"] == 0, f"{row['map']}/{name} failed"


def test_donkey_protocol_version_embedded_vs_unity_sign():
    from donkey_online_client import DonkeyOnlineRaceClient

    client = DonkeyOnlineRaceClient(host="127.0.0.1", port=9091, show_hud=False, no_viewer=True)
    try:
        client.is_external_unity = True
        client.handle_packet({"msg_type": "protocol_version", "version": "2", "sim_type": "embedded"})
        assert client.is_external_unity is False
        assert client._uses_unity_steering_sign() is False

        client.is_external_unity = True
        client.handle_packet({"msg_type": "protocol_version", "version": "2"})
        assert client.is_external_unity is True
        assert client._uses_unity_steering_sign() is True
    finally:
        client.close()


def test_traffic_light_pole_pedestrian_suppression_and_stale_clear():
    from fusion_and_controller import SensorFusionAndController, YOLOInferenceEngine

    yolo = YOLOInferenceEngine.__new__(YOLOInferenceEngine)
    yolo.is_real_model = True
    yolo.is_onnx = True
    yolo.onnx_session = object()
    yolo.has_stage2_cls = False
    yolo.model = None
    yolo.conf_thresh = 0.25
    yolo.iou_thresh = 0.45
    yolo.last_infer_ms = 0.0
    yolo._box_iou = YOLOInferenceEngine._box_iou

    frame = np.full((360, 480, 3), 60, dtype=np.uint8)
    # Bright green lamp inside pole box
    cv2.circle(frame, (240, 120), 18, (40, 240, 40), -1)

    # Duplicate stage-1 pedestrian box aligned with GT traffic light must be suppressed
    def _fake_run_stage1(_fr):
        return [[210, 100, 270, 260, 0.80, 3]], 1.0

    yolo._run_stage1_yolo = _fake_run_stage1
    gt_boxes = [(215, 95, 265, 250, 16, 16, 1.5)]
    dets = yolo.detect(frame, ground_truth_boxes=gt_boxes, pure_onnx=False)
    assert all(d[5] != 3 for d in dets)

    # Stale _ped_last_rel_xy must be cleared when a traffic light is seen at the same spot
    ctrl = SensorFusionAndController()
    ctrl._ped_last_rel_xy = (1.5, 0.1)
    ctrl._ped_track_ttl = 4.0
    ctrl.pedestrian_stop_active = True
    ctrl.pedestrian_clear_timer = 0.35
    ctrl._update_semantic_sign_state_machine(
        dt=0.02,
        fused_objects=[{"cls_id": 16, "cls_name": "light_green", "dist_m": 1.5, "theta_deg": 4.0, "lidar_confirmed": True}],
        lidar_ranges=np.full(270, 5.0, dtype=np.float32),
        current_speed=0.0,
    )
    assert ctrl._ped_last_rel_xy is None
    assert ctrl.pedestrian_stop_active is False

    # CoreRacingBrain must rescue a top-clipped (y1=0, aspect=1.25) green traffic light pole
    from core_racing_brain import YOLO11nFastDetector

    clipped = np.full((240, 320, 3), 25, dtype=np.uint8)
    cv2.rectangle(clipped, (110, 0), (210, 110), (15, 15, 15), -1)  # dark housing
    cv2.circle(clipped, (160, 52), 20, (40, 245, 40), -1)  # bright green circular lamp
    rescued_cid, _rescued_conf, rescued_name = YOLO11nFastDetector._rescue_tall_pole_traffic_light(
        clipped, 110, 0, 210, 125, 3, 0.72
    )
    assert rescued_cid == 16 and rescued_name == "light_green"
