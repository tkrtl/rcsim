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
