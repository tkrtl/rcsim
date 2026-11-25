import json
import math
from pathlib import Path

import numpy as np
import pytest

from config import load_config
from scripts.unseen_track_benchmark import (
    DEFAULT_SEEDS,
    _polyline_has_self_intersection,
    _polylines_intersect,
    generate_procedural_track,
    main as benchmark_main,
    run_unseen_track_trial,
)
from telemetry_recorder import (
    TelemetryRecorder,
    iter_telemetry_replay,
    load_telemetry_log,
    summarize_telemetry_log,
)
from track_and_physics import AckermannVehicle, LiDAR2D, RealismConfig


def test_telemetry_recorder_roundtrip_replay_and_summary(tmp_path: Path):
    log_path = tmp_path / "nested" / "run.jsonl"

    with TelemetryRecorder(log_path) as rec:
        rec.record(
            t_sec=0.0,
            x=1.0,
            y=2.0,
            heading_rad=0.1,
            speed_mps=2.0,
            steer_rad=0.0,
            target_speed_mps=3.0,
            min_front_dist_m=4.5,
            status="CRUISE",
            extra={"lap": 0},
        )
        rec.record(
            t_sec=0.1,
            x=1.2,
            y=2.02,
            heading_rad=0.12,
            speed_mps=4.0,
            steer_rad=math.radians(5.0),
            target_speed_mps=4.5,
            min_front_dist_m=3.2,
            status="CORNER",
        )
        rec.record(
            t_sec=0.2,
            x=1.6,
            y=2.08,
            heading_rad=0.15,
            speed_mps=3.0,
            steer_rad=math.radians(5.0),
            target_speed_mps=3.5,
            min_front_dist_m=2.1,
            status="APEX",
            extra={"lap": 1, "note": "clean"},
        )
        assert rec.record_count == 3

    with pytest.raises(ValueError):
        rec.record(0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    # Inject blank lines to verify blank-line skipping in replay & loader
    raw_text = log_path.read_text(encoding="utf-8")
    lines = raw_text.splitlines()
    log_path.write_text("\n" + lines[0] + "\n   \n" + "\n".join(lines[1:]) + "\n\n", encoding="utf-8")

    replayed = list(iter_telemetry_replay(log_path))
    loaded = load_telemetry_log(log_path)
    assert replayed == loaded
    assert len(loaded) == 3

    assert loaded[0]["status"] == "CRUISE"
    assert loaded[0]["extra"] == {"lap": 0}
    assert "extra" not in loaded[1]
    assert loaded[2]["extra"] == {"lap": 1, "note": "clean"}

    summary = summarize_telemetry_log(loaded)
    expected_rate_1 = (5.0 - 0.0) / 0.1  # 50 deg/s
    expected_rate_2 = (5.0 - 5.0) / 0.1  # 0 deg/s
    expected_rms = math.sqrt((expected_rate_1**2 + expected_rate_2**2) / 2.0)

    assert summary["count"] == 3
    assert summary["duration_sec"] == pytest.approx(0.2, abs=1e-9)
    assert summary["avg_speed_mps"] == pytest.approx(3.0, abs=1e-9)
    assert summary["max_speed_mps"] == pytest.approx(4.0, abs=1e-9)
    assert summary["steer_rms_rate_deg_s"] == pytest.approx(expected_rms, abs=1e-6)
    assert summary["min_front_dist_m"] == pytest.approx(2.1, abs=1e-9)

    empty_summary = summarize_telemetry_log([])
    assert empty_summary == {
        "count": 0,
        "duration_sec": 0.0,
        "avg_speed_mps": 0.0,
        "max_speed_mps": 0.0,
        "steer_rms_rate_deg_s": 0.0,
        "min_front_dist_m": 0.0,
    }


def test_procedural_track_geometry_non_self_intersecting_and_distinct():
    cfg = load_config()
    tracks = [generate_procedural_track(seed=s, road_width_m=2.4, cfg=cfg) for s in DEFAULT_SEEDS]

    # Determinism check
    track_11_repeat = generate_procedural_track(seed=DEFAULT_SEEDS[0], road_width_m=2.4, cfg=cfg)
    assert np.allclose(tracks[0].centerline, track_11_repeat.centerline)

    # Distinctness check across seeds
    for idx_a in range(len(tracks)):
        for idx_b in range(idx_a + 1, len(tracks)):
            diff = np.linalg.norm(
                np.asarray(tracks[idx_a].centerline) - np.asarray(tracks[idx_b].centerline),
                axis=1,
            )
            assert float(np.mean(diff)) > 0.25

    # Zero self-intersection check across many seeds (pure geometry stress check)
    for extra_seed in range(1, 21):
        extra_track = generate_procedural_track(seed=extra_seed, road_width_m=2.4, cfg=cfg)
        assert not _polyline_has_self_intersection(extra_track.centerline)
        assert not _polyline_has_self_intersection(extra_track.inner_wall)
        assert not _polyline_has_self_intersection(extra_track.outer_wall)
        assert not _polylines_intersect(extra_track.inner_wall, extra_track.outer_wall)

    for track in tracks:
        n = len(track.centerline)
        assert 200 <= n <= 240
        assert track.tangents.shape == (n, 2)
        assert len(track.inner_wall) == n
        assert len(track.outer_wall) == n
        assert len(track.wall_segments) == 2 * n
        assert track.road_width == pytest.approx(2.4)
        assert track.is_two_lane is False

        # Positive radius > 4.5m and evenly spaced closed loop
        cl = np.asarray(track.centerline, dtype=np.float64)
        radii = np.hypot(cl[:, 0], cl[:, 1])
        assert float(np.min(radii)) > 4.5

        diffs = np.roll(cl, -1, axis=0) - cl
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        assert float(np.max(seg_lens) / np.min(seg_lens)) < 1.15

        # Zero self-intersections on centerline, inner wall, outer wall, and wall pairs
        assert not _polyline_has_self_intersection(track.centerline)
        assert not _polyline_has_self_intersection(track.inner_wall)
        assert not _polyline_has_self_intersection(track.outer_wall)
        assert not _polylines_intersect(track.inner_wall, track.outer_wall)

        # Wall segment tuple format ((x1, y1), (x2, y2)) & RaceTrack/Ackermann/LiDAR API compatibility
        seg0 = track.wall_segments[0]
        assert len(seg0) == 2 and len(seg0[0]) == 2 and len(seg0[1]) == 2

        x0, y0, h0 = track.spawn_pose
        cl_info = track.get_closest_centerline_info(x0, y0, lookahead_m=1.5, car_heading=h0)
        for key in (
            "closest_idx",
            "lateral_error",
            "dist_to_centerline",
            "lookahead_idx",
            "lookahead_wp",
            "goal_heading",
            "is_approaching_curve",
            "max_curv",
            "safe_corner_speed",
        ):
            assert key in cl_info
        assert abs(cl_info["lateral_error"]) < 0.05

        rcfg = RealismConfig.from_config(cfg)
        rcfg.mode = "realistic"
        veh = AckermannVehicle(x0, y0, h0, cfg=cfg, realism=rcfg)
        veh.target_speed = 2.0
        veh.update(0.02, track)
        assert veh.collision_count == 0

        lidar = LiDAR2D(cfg=cfg, realism=rcfg)
        ranges, angles, hit_pts = lidar.scan(
            veh.x, veh.y, veh.heading, track.wall_segments, [], realism=rcfg
        )
        assert len(ranges) == lidar.num_rays
        assert len(angles) == lidar.num_rays
        assert hit_pts.shape == (lidar.num_rays, 2)


def test_unseen_tracks_all_default_seeds_pass_zero_collision():
    for seed in DEFAULT_SEEDS:
        report = run_unseen_track_trial(seed=seed, max_sim_sec=45.0, dt=0.02)
        assert report["seed"] == seed
        assert report["collisions"] == 0, f"Seed {seed} collided: {report}"
        assert report["laps_completed"] >= 1, f"Seed {seed} did not complete a lap: {report}"
        assert report["ok"] is True, f"Seed {seed} failed: {report}"
        assert report["avg_speed_mps"] > 1.5
        assert report["steer_rms_rate_deg_s"] >= 0.0
        assert report["track_length_m"] > 30.0


def test_unseen_track_trial_telemetry_recording_and_cli(tmp_path: Path, capsys):
    rec_file = tmp_path / "trial_11.jsonl"
    report = run_unseen_track_trial(
        seed=DEFAULT_SEEDS[0],
        max_sim_sec=4.0,
        dt=0.02,
        record_path=str(rec_file),
    )
    assert report["collisions"] == 0
    assert rec_file.exists()

    records = load_telemetry_log(rec_file)
    assert len(records) == 200
    summary = summarize_telemetry_log(records)
    assert summary["count"] == 200
    assert summary["duration_sec"] == pytest.approx(3.98, abs=1e-6)
    assert summary["steer_rms_rate_deg_s"] == pytest.approx(report["steer_rms_rate_deg_s"], abs=0.01)

    capsys.readouterr()  # Clear stdout from prior trial before testing --json CLI output
    rec_dir = tmp_path / "cli_logs"
    rc = benchmark_main(
        [
            "--seeds",
            str(DEFAULT_SEEDS[0]),
            "--max-sec",
            "20.0",
            "--json",
            "--record-dir",
            str(rec_dir),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert payload["seeds"] == [DEFAULT_SEEDS[0]]
    assert len(payload["trials"]) == 1
    assert payload["trials"][0]["laps_completed"] >= 1
    assert payload["trials"][0]["collisions"] == 0
    assert (rec_dir / f"track_seed_{DEFAULT_SEEDS[0]}.jsonl").exists()
