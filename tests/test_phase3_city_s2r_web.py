"""Phase 3 tests: BFMC live A* routing, multi-sensor Sim-to-Real faults, 100% pure-LiDAR Web rival."""

import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from control_modules import LiveCityRouteTracker, build_bfmc_track_graph
from headless_eval import run_headless_evaluation
from sim_to_real_harness import (
    corrupt_camera_frame,
    corrupt_wheel_encoder_speed,
    run_sim_to_real_stress_test,
)
from track_and_physics import RaceTrack


def _find_chrome_binary():
    for cand in (
        "google-chrome",
        "chromium",
        "chromium-browser",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        found = shutil.which(cand) if not cand.endswith(".exe") else (cand if Path(cand).exists() else None)
        if found:
            return found
    return None


def test_bfmc_live_city_router_detour_and_headless_eval_wiring():
    track = RaceTrack()
    graph = build_bfmc_track_graph(track)
    assert "N0" in graph.nodes and "N7" in graph.nodes
    assert "BYPASS_A" in graph.nodes and "BYPASS_B" in graph.nodes

    tracker = LiveCityRouteTracker.for_track(track)
    initial_path = list(tracker.node_path)
    assert initial_path[0] == "N0" and initial_path[-1] == "N7"
    assert tracker.active_detour is False

    # Trigger dynamic sign_no_entry detour at current start node
    nx0, ny0 = graph.nodes[initial_path[0]]
    nx1, ny1 = graph.nodes[initial_path[1]]
    hdg = math.atan2(ny1 - ny0, nx1 - nx0)
    replanned = tracker.report_hazard_ahead(nx0, ny0, hdg, hazard_type="sign_no_entry")
    assert replanned is True
    assert tracker.active_detour is True
    assert tracker.replan_count == 1
    assert tracker.last_blocked_edge is not None
    assert tracker.node_path[-1] == "N7"

    guidance = tracker.get_guidance(nx0, ny0, hdg)
    assert -0.25 <= guidance["steer_bias_rad"] <= 0.25
    assert guidance["speed_limit_mps"] > 0.0
    snap = tracker.snapshot()
    assert snap["replan_count"] == 1 and len(snap["blocked_edges"]) == 1

    # End-to-end headless_eval BFMC Smart City wiring
    rep = run_headless_evaluation(
        profile="bfmc_smart_city",
        max_seconds=12.0,
        brain_type="fusion",
        with_camera=False,
        seed=42,
    )
    assert rep["collisions"] == 0
    assert "city_router" in rep
    assert rep["city_router"]["waypoints_count"] > 0
    assert rep["city_router"]["route_nodes"][0] == "N0"


def test_multi_sensor_fault_helpers_and_stress_test():
    rng = np.random.default_rng(7)
    frame = np.full((64, 64, 3), 120, dtype=np.uint8)
    assert corrupt_camera_frame(frame, drop_prob=1.0, rng=rng) is None
    corrupted = corrupt_camera_frame(frame, drop_prob=0.0, blur_sigma=1.0, brightness_jitter=10.0, rng=rng)
    assert corrupted is not None and corrupted.shape == frame.shape and corrupted.dtype == np.uint8

    # Encoder slip, noise, and freeze dropout
    s_slip = corrupt_wheel_encoder_speed(5.0, slip_scale=0.85, noise_std_mps=0.0, dropout_prob=0.0, rng=rng)
    assert abs(s_slip - 4.25) < 1e-6
    s_drop = corrupt_wheel_encoder_speed(5.0, slip_scale=1.0, noise_std_mps=0.0, dropout_prob=1.0, prev_speed_mps=3.2, rng=rng)
    assert s_drop == 3.2

    rep = run_sim_to_real_stress_test(
        delay_sec=0.05,
        dropout_prob=0.05,
        noise_std_m=0.04,
        deadband_rad=0.008,
        sim_sec=10.0,
        dt=0.02,
        seed=42,
        with_obstacles=True,
        with_camera=True,
        camera_delay_sec=0.08,
        camera_drop_prob=0.25,
        encoder_slip_scale=0.92,
        encoder_noise_std_mps=0.06,
        encoder_dropout_prob=0.05,
        use_onnx=False,
    )
    assert rep["collisions"] == 0, f"Multi-sensor fault stress test collided: {rep}"
    assert rep["ok"] is True
    ms = rep["multi_sensor_faults"]
    assert ms["with_obstacles"] is True and ms["obstacles_count"] == 4
    assert ms["with_camera"] is True and ms["camera_frames_rendered"] > 0
    assert ms["camera_frames_dropped"] > 0
    assert ms["encoder_faults_active"] is True


def test_web_rival_controller_is_100pct_pure_lidar_no_allcars_peeking():
    html = Path("web/index.html").read_text(encoding="utf-8")
    m = re.search(
        r"function\s+computePureSensorRivalControl\s*\([^)]*\)\s*\{",
        html,
    )
    assert m is not None, "computePureSensorRivalControl not found"
    start = m.start()
    # Brace-match the function body
    depth = 0
    end = start
    for idx in range(m.end() - 1, len(html)):
        if html[idx] == "{":
            depth += 1
        elif html[idx] == "}":
            depth -= 1
            if depth == 0:
                end = idx + 1
                break
    fn_src = html[start:end]

    # Exactly ONE reference to allCars allowed: inside computeRivalLidar(rival, allCars) raycast fallback
    all_cars_hits = re.findall(r"\ballCars\b", fn_src)
    assert len(all_cars_hits) == 2, f"Expected only signature + computeRivalLidar fallback, got: {all_cars_hits}"
    assert "oCar.x" not in fn_src and "oCar.y" not in fn_src and "oCar.speed" not in fn_src
    assert "other.x" not in fn_src and "other.y" not in fn_src and "other.speed" not in fn_src

    chrome = _find_chrome_binary()
    if chrome is not None:
        harness_js = f"""
        const LIDAR_MAX_RANGE = 12.0;
        const LIDAR_FOV_RAD = 4.71238898;
        const TUNING = {{ tireGrip: 1.0, ttcThreshold: 0.45 }};
        function analyze16CorridorSectors() {{ return {{ leftSideDist: 1.1, rightSideDist: 1.1, frontDist: 5.0 }}; }}
        function computeFtgRangesWithBubble(l) {{ return l.ranges; }}
        function computeSweptCurveMinDist() {{ return 5.0; }}
        function findFtgBestAngle() {{ return 0.0; }}
        function applySteerFilterAndSlew(p, t) {{ return t; }}
        function computeRivalLidar() {{ throw new Error('Should not be called when providedLidar is set'); }}
        {fn_src}
        const n = 109;
        const relAngles = new Float32Array(n);
        const ranges = new Float32Array(n);
        for (let i = 0; i < n; i++) {{
            relAngles[i] = -2.35 + (4.70 * i) / (n - 1);
            ranges[i] = 6.0;
        }}
        const lidar = {{ ranges, relAngles }};
        const rA = {{ id: 1, x: 0, y: 0, heading: 0, speed: 2.5, L: 0.32, maxSteer: 0.55 }};
        const rB = {{ id: 1, x: 0, y: 0, heading: 0, speed: 2.5, L: 0.32, maxSteer: 0.55 }};
        const outEmpty = computePureSensorRivalControl(rA, 1/60, [], lidar);
        const outFake = computePureSensorRivalControl(rB, 1/60, [{{ id: 0, cls: 0, x: 0.8, y: 0.05, speed: 0.1 }}], lidar);
        const same = (outEmpty.targetSteer === outFake.targetSteer && outEmpty.targetSpeed === outFake.targetSpeed && outEmpty.brakeCmd === outFake.brakeCmd);
        document.body.innerText = same ? 'PURE_OK' : ('MISMATCH:' + JSON.stringify({{outEmpty, outFake}}));
        """
        with tempfile.TemporaryDirectory() as td:
            page = Path(td) / "pure_rival.html"
            page.write_text(f"<!doctype html><html><body><script>{harness_js}</script></body></html>", encoding="utf-8")
            profile_dir = Path(td) / "prof"
            profile_dir.mkdir()
            res = subprocess.run(
                [
                    chrome,
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    f"--user-data-dir={profile_dir}",
                    "--dump-dom",
                    page.as_uri(),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert "PURE_OK" in res.stdout, f"Pure-LiDAR V8 check failed: {res.stdout}\n{res.stderr}"
