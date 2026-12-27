import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest


INDEX_PATH = Path(__file__).resolve().parent.parent / "web" / "index.html"


def _read_index_html() -> str:
    return INDEX_PATH.read_text(encoding="utf-8")


def _extract_js_block(source: str, start_pattern: str) -> str:
    """Extract a brace-balanced JS function or block starting at start_pattern."""
    m = re.search(start_pattern, source)
    assert m is not None, f"Pattern not found: {start_pattern}"
    brace_start = source.find("{", m.end() - 1)
    assert brace_start != -1, f"Opening brace not found for: {start_pattern}"

    depth = 0
    in_single = False
    in_double = False
    in_template = False
    in_line_comment = False
    in_block_comment = False
    escaped = False

    i = brace_start
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
        elif in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 1
        elif in_single:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "'":
                in_single = False
        elif in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_template:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == "`":
                in_template = False
        else:
            if ch == "/" and nxt == "/":
                in_line_comment = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_block_comment = True
                i += 1
            elif ch == "'":
                in_single = True
            elif ch == '"':
                in_double = True
            elif ch == "`":
                in_template = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return source[m.start() : i + 1]
        i += 1

    raise AssertionError(f"Unbalanced braces for pattern: {start_pattern}")


def _find_chrome_executable() -> str | None:
    candidates = [
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return path
    return None


def test_no_hardcoded_track_profiles_and_dynamic_recompute():
    html = _read_index_html()

    # 1. No hardcoded 240-element float literals in OPT_OFFSETS or OPT_SPEEDS
    assert re.search(r"(?:const|let)\s+OPT_OFFSETS\s*=\s*new\s+Float32Array\s*\(\s*N_CL\s*\)", html) is not None
    assert re.search(r"(?:const|let)\s+OPT_SPEEDS\s*=\s*new\s+Float32Array\s*\(\s*N_CL\s*\)", html) is not None
    assert re.search(r"OPT_OFFSETS\s*=\s*new\s+Float32Array\s*\(\s*\[(?:\s*-?\d+(?:\.\d+)?\s*,){20,}", html) is None
    assert re.search(r"OPT_SPEEDS\s*=\s*new\s+Float32Array\s*\(\s*\[(?:\s*-?\d+(?:\.\d+)?\s*,){20,}", html) is None

    # 2. Dynamic recomputeTrackDynamics() computes Menger curvature + braking/accel passes
    recompute_fn = _extract_js_block(html, r"function\s+recomputeTrackDynamics\s*\(\s*\)\s*\{")
    assert "kappa" in recompute_fn
    assert "smoothedKappa" in recompute_fn
    assert "TUNING.tireGrip" in recompute_fn
    assert "TUNING.maxSpeedLimit" in recompute_fn
    assert "0.85" in recompute_fn
    assert "9.81" in recompute_fn
    assert "5.2" in recompute_fn
    assert "4.5" in recompute_fn
    assert "OPT_OFFSETS.set(prev)" in recompute_fn

    # 3. Called on startup, in rebuildTrackGeometry(), and on tireGrip/maxSpeedLimit updates
    compute_line_pos = html.find("function computeRacingLine()")
    assert compute_line_pos != -1
    startup_call = re.search(r"recomputeTrackDynamics\s*\(\s*\)\s*;", html[:compute_line_pos])
    assert startup_call is not None, "recomputeTrackDynamics() must be called on startup before computeRacingLine()"

    rebuild_fn = _extract_js_block(html, r"function\s+rebuildTrackGeometry\s*\(\s*\)\s*\{")
    m_recomp = re.search(r"recomputeTrackDynamics\s*\(\s*\)\s*;", rebuild_fn)
    m_raceline = re.search(r"computeRacingLine\s*\(\s*\)\s*;", rebuild_fn)
    assert m_recomp is not None and m_raceline is not None
    assert m_recomp.start() < m_raceline.start()

    bind_fn = _extract_js_block(html, r"function\s+bindTuningSliders\s*\(\s*\)\s*\{")
    smax_section = re.search(r"sMax\.oninput\s*=\s*\(\s*\)\s*=>\s*\{[\s\S]*?\};", bind_fn)
    sgrip_section = re.search(r"sGrip\.oninput\s*=\s*\(\s*\)\s*=>\s*\{[\s\S]*?\};", bind_fn)
    assert smax_section is not None and "recomputeTrackDynamics()" in smax_section.group(0)
    assert sgrip_section is not None and "recomputeTrackDynamics()" in sgrip_section.group(0)


def test_pure_sensor_mode_ui_and_zero_oracle_invariant():
    html = _read_index_html()

    # 1. Section 7 & #chk-pure-sensor checked by default
    assert "7. YARIŞMA MODU — SAF SENSÖR (ORACLESİZ)" in html
    assert re.search(r'<input[^>]*id="chk-pure-sensor"[^>]*checked', html) is not None

    # 2. computePureSensorControl must NEVER reference track/oracle globals
    pure_fn = _extract_js_block(
        html,
        r"function\s+computePureSensorControl\s*\([^)]*\)\s*\{",
    )
    forbidden_oracles = (
        "CENTERLINE",
        "CL_NORMALS",
        "OPT_SPEEDS",
        "OPT_OFFSETS",
        "RACING_LINE",
        "OBSTACLES",
    )
    for ident in forbidden_oracles:
        assert re.search(rf"\b{ident}\b", pure_fn) is None, (
            f"computePureSensorControl must not reference oracle identifier {ident}"
        )

    # Also verify pure-sensor helper functions called by computePureSensorControl are oracle-free
    for helper_name in (
        "computeFtgRangesWithBubble",
        "computeSweptCurveMinDist",
        "computeRearSideMinDist",
        "stepClosedLoopParallelPark",
        "analyze16CorridorSectors",
        "findFtgBestAngle",
        "applySteerFilterAndSlew",
    ):
        if re.search(rf"function\s+{helper_name}\s*\(", html):
            helper_fn = _extract_js_block(html, rf"function\s+{helper_name}\s*\([^)]*\)\s*\{{")
            for ident in forbidden_oracles:
                assert re.search(rf"\b{ident}\b", helper_fn) is None, (
                    f"{helper_name} must not reference oracle identifier {ident}"
                )

    # 3. Required pure-sensor pipeline primitives and telemetry contract
    for token in (
        "analyze16CorridorSectors",
        "ftgRanges",
        "findFtgBestAngle",
        "corridor.leftSideDist",
        "corridor.rightSideDist",
        "sweptCenterMin",
        "smoothedFtgBlend",
        "applySteerFilterAndSlew",
        "sensorDetections",
        "TUNING.maxSpeedLimit",
        "lookaheadWp: null",
        "minFrontDist: sweptCenterMin",
    ):
        assert token in pure_fn, f"Missing pure-sensor token: {token}"


def test_closed_loop_park_guards_and_gpu_onnx_wiring():
    html = _read_index_html()

    # 1. Both controllers share/invoke rear-side LiDAR-gated parallel park guard (< 0.35m on 105..135 deg)
    track_fn = _extract_js_block(html, r"function\s+computeTrackAwareControl\s*\([^)]*\)\s*\{")
    pure_fn = _extract_js_block(html, r"function\s+computePureSensorControl\s*\([^)]*\)\s*\{")
    rear_fn = _extract_js_block(html, r"function\s+computeRearSideMinDist\s*\([^)]*\)\s*\{")
    park_fn = _extract_js_block(html, r"function\s+stepClosedLoopParallelPark\s*\([^)]*\)\s*\{")

    assert "105" in rear_fn and "135" in rear_fn
    assert "rearSideMin < 0.35" in park_fn
    assert "parkingPhase === 2" in park_fn and "parkingPhase === 3" in park_fn
    assert "stepClosedLoopParallelPark" in track_fn
    assert "stepClosedLoopParallelPark" in pure_fn

    # 2. dispatchRTXGPUInference sends pure_onnx: true and gt_boxes: [] in pure-sensor mode
    dispatch_fn = _extract_js_block(html, r"async\s+function\s+dispatchRTXGPUInference\s*\([^)]*\)\s*\{")
    assert "isPureSensorMode()" in dispatch_fn
    assert "pure_onnx" in dispatch_fn
    assert "gt_boxes" in dispatch_fn
    assert "gt_boxes: []" in dispatch_fn or "pureSensor ? []" in dispatch_fn

    # 3. animate() routes to computePureSensorControl and renders GPU ONNX overlay without GT fallback in pure-sensor mode
    animate_fn = _extract_js_block(html, r"function\s+animate\s*\(\s*\)\s*\{")
    assert "computePureSensorControl(car, lidarData, freshGpuDets, dt)" in animate_fn
    assert "computeTrackAwareControl(car, lidarData, OBSTACLES, detections, dt)" in animate_fn
    assert "renderYOLOBoundingBoxes(freshGpuDets, 'GPU ONNX')" in animate_fn


def test_web_js_syntax_and_runtime_behavior_in_chrome_v8():
    chrome_exe = _find_chrome_executable()
    if chrome_exe is None:
        pytest.skip("Google Chrome executable not found for headless V8 check")

    html = _read_index_html()
    script_match = re.search(r"<script>\s*([\s\S]*?)\s*</script>\s*</body>", html)
    assert script_match is not None
    full_script = script_match.group(1)

    start_idx = full_script.find("const TRACK_WIDTH_M =")
    end_idx = full_script.find("// 6. THREE.JS")
    assert start_idx != -1 and end_idx != -1 and end_idx > start_idx
    core_js = full_script[start_idx:end_idx]
    escaped_full_script = json.dumps(full_script).replace("</", "<\\/")

    harness_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"></head><body>
<div id="out"></div>
<script>
const _origGetElementById = document.getElementById.bind(document);
document.getElementById = () => null;
try {{
    // Full-script syntax verification without executing DOM/Three.js scene creation
    new Function({escaped_full_script});
}} catch (syntaxErr) {{
    window.__TEST_RESULT = {{ ok: false, stage: 'syntax', error: String(syntaxErr) }};
}}
{core_js}
(function runChecks() {{
    if (window.__TEST_RESULT && !window.__TEST_RESULT.ok) return;
    try {{
        // 1. Dynamic startup OPT_OFFSETS and OPT_SPEEDS
        if (OPT_OFFSETS.length !== 240 || OPT_SPEEDS.length !== 240) {{
            throw new Error('Expected 240 points, got ' + OPT_OFFSETS.length + '/' + OPT_SPEEDS.length);
        }}
        for (let i = 0; i < N_CL; i++) {{
            if (!Number.isFinite(OPT_OFFSETS[i]) || !Number.isFinite(OPT_SPEEDS[i])) {{
                throw new Error('Non-finite initial track dynamic at ' + i);
            }}
        }}

        // 2. Drag straight point RAW_CENTERLINE[2] into a sharp hairpin and verify OPT_SPEEDS drops BEFORE it
        const baselinePreSpeed = OPT_SPEEDS[21];
        RAW_CENTERLINE[2] = [24.0, 9.2];
        CENTERLINE = smoothPolyline(RAW_CENTERLINE, 3);
        N_CL = CENTERLINE.length;
        computeNormals();
        recomputeTrackDynamics();
        computeRacingLine();
        let minIdx = 16;
        let hairpinMinSpeed = OPT_SPEEDS[16];
        for (let idx = 16; idx <= 28; idx++) {{
            if (OPT_SPEEDS[idx] < hairpinMinSpeed) {{
                hairpinMinSpeed = OPT_SPEEDS[idx];
                minIdx = idx;
            }}
        }}
        const preHairpinSpeed = OPT_SPEEDS[minIdx - 3];
        if (!(hairpinMinSpeed < 6.5 && preHairpinSpeed < baselinePreSpeed - 0.8 && preHairpinSpeed > hairpinMinSpeed)) {{
            throw new Error('Dynamic braking profile did not react to new hairpin: minIdx=' + minIdx + ' pre=' + preHairpinSpeed + ' apex=' + hairpinMinSpeed + ' base=' + baselinePreSpeed);
        }}

        // 3. Re-check tireGrip and maxSpeedLimit reactivity
        TUNING.tireGrip = 0.40;
        recomputeTrackDynamics();
        const wetCornerSpeed = OPT_SPEEDS[minIdx];
        if (!(wetCornerSpeed < hairpinMinSpeed)) {{
            throw new Error('tireGrip reduction did not lower corner speed: ' + wetCornerSpeed + ' vs ' + hairpinMinSpeed);
        }}
        TUNING.tireGrip = 1.00;
        TUNING.maxSpeedLimit = 4.5;
        recomputeTrackDynamics();
        for (let i = 0; i < N_CL; i++) {{
            if (OPT_SPEEDS[i] > 4.501) {{
                throw new Error('OPT_SPEEDS exceeded maxSpeedLimit at ' + i + ': ' + OPT_SPEEDS[i]);
            }}
        }}
        TUNING.maxSpeedLimit = 9.5;
        recomputeTrackDynamics();

        // 3b. Sensor-gated parallel park guard also active in computeTrackAwareControl
        const preTestCar = new AckermannCar(9.5, 2.8, 0.0);
        const preLidar = scanLiDAR(preTestCar.x, preTestCar.y, preTestCar.heading, BOUNDARIES.wallSegments, []);
        const preRearBlockedLidar = {{
            ranges: new Float32Array(LIDAR_NUM_RAYS).fill(5.0),
            relAngles: preLidar.relAngles.slice(),
            hitPoints: []
        }};
        for (let i = 0; i < LIDAR_NUM_RAYS; i++) {{
            const absDeg = Math.abs(preRearBlockedLidar.relAngles[i] * 180 / Math.PI);
            if (absDeg >= 110 && absDeg <= 130) preRearBlockedLidar.ranges[i] = 0.28;
        }}
        parkingPhase = 2;
        parkingTimer = 1.2;
        const tTrackPark2 = computeTrackAwareControl(preTestCar, preRearBlockedLidar, [], [], 1 / 60);
        if (parkingPhase !== 3 || tTrackPark2.targetSpeed !== 0.0) {{
            throw new Error('TrackAware Phase 2 did not finish reversing early on rearSideMin < 0.35');
        }}
        const tTrackPark3 = computeTrackAwareControl(preTestCar, preRearBlockedLidar, [], [], 1 / 60);
        if (parkingPhase !== 4 || tTrackPark3.targetSpeed !== 0.0 || tTrackPark3.brakeCmd !== 1.0) {{
            throw new Error('TrackAware Phase 3 did not finish reversing early on rearSideMin < 0.35');
        }}
        parkingPhase = 0;
        parkingTimer = 0.0;
        filteredSteer = 0.0;
        smoothedFtgBlend = 0.0;

        // 4. Poison ALL oracle globals to null to prove computePureSensorControl is 100% oracle-free at runtime!
        const testWalls = BOUNDARIES.wallSegments;
        CENTERLINE = null;
        CL_NORMALS = null;
        OPT_OFFSETS = null;
        OPT_SPEEDS = null;
        RACING_LINE = null;
        OBSTACLES = null;

        const testCar = new AckermannCar(9.5, 2.8, 0.0);
        testCar.speed = 3.0;
        const lidarStraight = scanLiDAR(testCar.x, testCar.y, testCar.heading, testWalls, []);
        const t1 = computePureSensorControl(testCar, lidarStraight, [], 1 / 60);
        if (!Number.isFinite(t1.targetSteer) || !Number.isFinite(t1.targetSpeed) || t1.lookaheadWp !== null) {{
            throw new Error('Invalid pure sensor telemetry: ' + JSON.stringify(t1));
        }}

        // 5. Semantic sign reaction (stop sign -> isStoppedForSign)
        const tStop = computePureSensorControl(testCar, lidarStraight, [{{ clsId: 4, distM: 1.4, thetaDeg: 2.0, conf: 0.9 }}], 1 / 60);
        if (!tStop.isStoppedForSign || tStop.targetSpeed !== 0.0 || tStop.brakeCmd !== 1.0) {{
            throw new Error('Pure sensor failed to stop for stop sign');
        }}
        isStoppedForSign = false;
        stopTimer = 0.0;
        stopCooldown = 0.0;

        // 6. Sensor-gated parallel park phases 2 and 3 early abort when rearSideMin < 0.35
        const rearBlockedLidar = {{
            ranges: new Float32Array(LIDAR_NUM_RAYS).fill(5.0),
            relAngles: lidarStraight.relAngles.slice(),
            hitPoints: []
        }};
        for (let i = 0; i < LIDAR_NUM_RAYS; i++) {{
            const absDeg = Math.abs(rearBlockedLidar.relAngles[i] * 180 / Math.PI);
            if (absDeg >= 110 && absDeg <= 130) rearBlockedLidar.ranges[i] = 0.28;
        }}
        parkingPhase = 2;
        parkingTimer = 1.2;
        const tPark2 = computePureSensorControl(testCar, rearBlockedLidar, [], 1 / 60);
        if (parkingPhase !== 3 || tPark2.targetSpeed !== 0.0) {{
            throw new Error('Phase 2 did not finish reversing early on rearSideMin < 0.35: phase=' + parkingPhase + ' spd=' + tPark2.targetSpeed);
        }}
        const tPark3 = computePureSensorControl(testCar, rearBlockedLidar, [], 1 / 60);
        if (parkingPhase !== 4 || tPark3.targetSpeed !== 0.0 || tPark3.brakeCmd !== 1.0) {{
            throw new Error('Phase 3 did not finish reversing early on rearSideMin < 0.35: phase=' + parkingPhase + ' spd=' + tPark3.targetSpeed);
        }}
        parkingPhase = 0;
        parkingTimer = 0.0;

        // 7. Closed-loop pure-sensor drive for 120 steps (2.0s) with zero oracle globals and zero wall hits
        filteredSteer = 0.0;
        smoothedFtgBlend = 0.0;
        testCar.reset(9.5, 2.8, 0.0);
        for (let step = 0; step < 120; step++) {{
            const ld = scanLiDAR(testCar.x, testCar.y, testCar.heading, testWalls, []);
            const out = computePureSensorControl(testCar, ld, [], 1 / 60);
            testCar.targetSteer = out.targetSteer;
            testCar.brakeCmd = out.brakeCmd || 0.0;
            testCar.throttleCmd = out.throttleCmd || 0.0;
            testCar.emergencyBrake = !!out.emergencyBrake;
            testCar.targetSpeed = out.emergencyBrake ? 0.0 : out.targetSpeed;
            testCar.update(1 / 60, []);
            if (testCar.hitWallThisStep) {{
                throw new Error('Pure sensor hit wall at step ' + step);
            }}
        }}
        if (!(testCar.x > 13.0)) {{
            throw new Error('Pure sensor car did not advance cleanly along straight: x=' + testCar.x);
        }}

        window.__TEST_RESULT = {{
            ok: true,
            minIdx,
            preHairpinSpeed,
            hairpinMinSpeed,
            wetCornerSpeed,
            finalX: testCar.x,
            finalSpeed: testCar.speed
        }};
    }} catch (err) {{
        window.__TEST_RESULT = {{ ok: false, stage: 'runtime', error: String(err && err.stack ? err.stack : err) }};
    }}
    document.body.setAttribute('data-result', JSON.stringify(window.__TEST_RESULT));
}})();
if (!document.body.getAttribute('data-result')) {{
    document.body.setAttribute('data-result', JSON.stringify(window.__TEST_RESULT || {{ ok: false, error: 'no result' }}));
}}
</script></body></html>
"""

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(harness_html)
        tmp_path = Path(tmp.name)

    profile_dir = tempfile.mkdtemp(prefix="rcsim_chrome_")
    try:
        res = subprocess.run(
            [
                chrome_exe,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--no-first-run",
                "--disable-extensions",
                "--disable-background-networking",
                f"--user-data-dir={profile_dir}",
                "--dump-dom",
                tmp_path.as_uri(),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert res.returncode == 0, f"Chrome exited with {res.returncode}: {res.stderr}"
        m = re.search(r'data-result="([^"]+)"', res.stdout)
        assert m is not None, f"Missing data-result in DOM: {res.stdout[:500]}"
        raw_json = (
            m.group(1)
            .replace("&quot;", '"')
            .replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
        )
        payload = json.loads(raw_json)
        assert payload.get("ok") is True, f"Chrome V8 test failed: {payload}"
    finally:
        tmp_path.unlink(missing_ok=True)
        shutil.rmtree(profile_dir, ignore_errors=True)


def test_lidar_rival_tracker_filters_walls_and_tracks_foreground_car():
    import math
    import numpy as np
    from perception_tracker import LidarRivalTracker

    angles = np.linspace(-math.radians(135.0), math.radians(135.0), 270, dtype=np.float32)

    # 1. Open / empty scan -> None
    tracker = LidarRivalTracker()
    open_ranges = np.full(270, 12.0, dtype=np.float32)
    for _ in range(3):
        assert tracker.update(open_ranges, angles, current_speed_mps=2.0, dt=0.02) is None

    # 2. Continuous corridor side walls across [-65..65] deg (y = +/- 1.0m walls) -> None
    corridor_ranges = np.full(270, 12.0, dtype=np.float32)
    side_mask = np.abs(angles) >= math.radians(15.0)
    corridor_ranges[side_mask] = np.clip(1.0 / np.abs(np.sin(angles[side_mask])), 0.45, 8.5)
    for _ in range(4):
        assert tracker.update(corridor_ranges, angles, current_speed_mps=2.0, dt=0.02) is None

    # 3. ~0.30m wide foreground car cluster at (rel_x=3.0, rel_y=0.25) across >= 2 frames
    tracker.reset()
    car_ranges = corridor_ranges.copy()
    car_x, car_y, car_half_w = 3.0, 0.25, 0.15
    a_lo = math.atan2(car_y - car_half_w, car_x)
    a_hi = math.atan2(car_y + car_half_w, car_x)
    car_mask = (angles >= a_lo) & (angles <= a_hi)
    assert int(np.sum(car_mask)) >= 3
    car_ranges[car_mask] = car_x / np.cos(angles[car_mask])

    # Frame 1 (min_hits=2 -> unconfirmed)
    assert tracker.update(car_ranges, angles, current_speed_mps=0.0, yaw_rate_rad_s=0.0, dt=0.02) is None
    # Frame 2 & 3 -> confirmed accurate (rel_x, rel_y)
    est2 = tracker.update(car_ranges, angles, current_speed_mps=0.0, yaw_rate_rad_s=0.0, dt=0.02)
    assert est2 is not None
    assert est2[0] == pytest.approx(car_x, abs=0.15)
    assert est2[1] == pytest.approx(car_y, abs=0.15)

    est3 = tracker.update(car_ranges, angles, current_speed_mps=0.0, yaw_rate_rad_s=0.0, dt=0.02)
    assert est3 is not None
    assert est3[0] == pytest.approx(car_x, abs=0.15)
    assert est3[1] == pytest.approx(car_y, abs=0.15)


def test_core_racing_brain_strict_sensor_only_ignores_track_obstacles_and_cte():
    import math
    import numpy as np
    from core_racing_brain import CoreRacingBrain

    class _PoisonTrack:
        is_two_lane = True
        dashed_segments_mask = [False] * 16
        parking_bays = [{"x": 1.0, "y": 0.0, "heading": 0.0}]

        def get_closest_centerline_info(self, *_args, **_kwargs):
            raise AssertionError("Oracle track must not be queried in strict_sensor_only mode")

    class _PoisonObstacle:
        @property
        def cls_id(self):
            raise AssertionError("Oracle obstacle.cls_id must not be read in strict_sensor_only mode")

        @property
        def x(self):
            raise AssertionError("Oracle obstacle.x must not be read in strict_sensor_only mode")

        @property
        def y(self):
            raise AssertionError("Oracle obstacle.y must not be read in strict_sensor_only mode")

    class _DummyVeh:
        x = 1.0
        y = 1.0
        heading = 0.0
        speed = 2.0
        L = 0.32
        max_steer = 0.45
        steer = 0.0

    angles = np.linspace(-math.radians(135.0), math.radians(135.0), 270, dtype=np.float32)
    ranges = np.full(270, 6.0, dtype=np.float32)

    brain_poison = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    brain_clean = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    try:
        out_poison = brain_poison.compute_lidar_camera_control(
            ranges=ranges,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=2.0,
            camera_frame_bgr=None,
            dt=0.02,
            track=_PoisonTrack(),
            vehicle=_DummyVeh(),
            obstacles=[_PoisonObstacle()],
        )
        out_clean = brain_clean.compute_lidar_camera_control(
            ranges=ranges,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=2.0,
            camera_frame_bgr=None,
            dt=0.02,
            track=None,
            vehicle=_DummyVeh(),
            obstacles=None,
        )
        assert out_poison.steering_rad == pytest.approx(out_clean.steering_rad, abs=1e-6)
        assert out_poison.target_speed_mps == pytest.approx(out_clean.target_speed_mps, abs=1e-6)
    finally:
        brain_poison.close()
        brain_clean.close()

    # compute_donkey_control ignores large cte=-3.0 on dark/neutral frame (vis_conf == 0.0)
    dark_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    brain_strict_cte = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    brain_strict_zero = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    brain_legacy = CoreRacingBrain(async_inference=False, strict_sensor_only=False)
    try:
        _, _, vis_conf = brain_strict_cte._extract_donkey_lane_vision(dark_frame, speed=2.0)
        assert vis_conf == 0.0

        out_strict_cte = brain_strict_cte.compute_donkey_control(
            frame_bgr=dark_frame,
            current_speed=2.0,
            cte=-3.0,
            lidar_ranges=[6.0] * 90,
            dt=0.05,
        )
        out_strict_zero = brain_strict_zero.compute_donkey_control(
            frame_bgr=dark_frame,
            current_speed=2.0,
            cte=0.0,
            lidar_ranges=[6.0] * 90,
            dt=0.05,
        )
        out_legacy = brain_legacy.compute_donkey_control(
            frame_bgr=dark_frame,
            current_speed=2.0,
            cte=-3.0,
            lidar_ranges=[6.0] * 90,
            dt=0.05,
        )

        assert "CTE" not in out_strict_cte.status_text
        assert "SAF GORU" in out_strict_cte.status_text
        assert out_strict_cte.steering_norm == pytest.approx(out_strict_zero.steering_norm, abs=1e-6)
        assert abs(out_strict_cte.steering_norm) <= 0.05
        assert "CTE" in out_legacy.status_text
        assert out_legacy.steering_norm > 0.40
    finally:
        brain_strict_cte.close()
        brain_strict_zero.close()
        brain_legacy.close()


def test_sensor_fusion_controller_strict_sensor_only_ignores_track_and_obstacles():
    import numpy as np
    from fusion_and_controller import SensorFusionAndController

    class _SpySolidTwoLaneTrack:
        is_two_lane = True
        track_width = 2.4
        centerline = [(float(i), 0.0) for i in range(40)]
        tangents = [(1.0, 0.0) for _ in range(40)]
        dashed_segments_mask = [False] * 40
        parking_bays = [{"x": 2.0, "y": -0.6, "heading": 0.0, "length": 0.92, "width": 0.46}]

        def __init__(self):
            self.cl_calls = 0

        def get_closest_centerline_info(self, *_args, **_kwargs):
            self.cl_calls += 1
            return {
                "closest_idx": 1,
                "lookahead_idx": 4,
                "lookahead_wp": (4.0, 0.0),
                "lateral_error": 0.55,
                "dist_to_centerline": 0.55,
                "is_approaching_curve": True,
                "safe_corner_speed": 2.1,
                "max_curv": 0.45,
            }

    class _SpyObstacle:
        def __init__(self):
            self.reads = 0

        @property
        def cls_id(self):
            self.reads += 1
            return 0

        @property
        def x(self):
            self.reads += 1
            return 2.0

        @property
        def y(self):
            self.reads += 1
            return 0.0

        is_dynamic = True
        vx = 0.8
        vy = 0.0

    class _MockVehicle:
        def __init__(self):
            self.x = 1.0
            self.y = 0.55
            self.heading = 0.0
            self.speed = 2.0
            self.L = 0.32
            self.max_steer = 0.45
            self.steer = 0.0
            self.target_steer = 0.0
            self.target_speed = 0.0
            self.emergency_brake = False

    spy_track = _SpySolidTwoLaneTrack()
    spy_obs = _SpyObstacle()
    lidar_ranges = np.full(270, 6.0, dtype=np.float32)
    cam_frame = np.zeros((120, 160, 3), dtype=np.uint8)

    ctl_strict = SensorFusionAndController(strict_sensor_only=True)
    ctl_none = SensorFusionAndController(strict_sensor_only=True)

    steer_s, speed_s, _, _, _, meta_s = ctl_strict.compute_follow_the_gap(
        lidar_ranges, 2.0, vehicle=_MockVehicle(), track=spy_track, obstacles=[spy_obs], dt=0.02
    )
    steer_n, speed_n, _, _, _, meta_n = ctl_none.compute_follow_the_gap(
        lidar_ranges, 2.0, vehicle=_MockVehicle(), track=None, obstacles=None, dt=0.02
    )
    assert spy_track.cl_calls == 0
    assert spy_obs.reads == 0
    assert meta_s["lookahead_wp"] is None
    assert meta_s["lat_err_m"] == 0.0
    assert meta_s["two_lane_has_blocker"] is False
    assert steer_s == pytest.approx(steer_n, abs=1e-6)
    assert speed_s == pytest.approx(speed_n, abs=1e-6)
    assert meta_s["d_left_m"] == pytest.approx(meta_n["d_left_m"], abs=1e-6)

    veh_s = _MockVehicle()
    veh_n = _MockVehicle()
    tel_s = ctl_strict.update_controller(
        dt=0.02,
        vehicle=veh_s,
        lidar_ranges=lidar_ranges,
        fused_objects=[],
        is_autonomous=True,
        track=spy_track,
        obstacles=[spy_obs],
        camera_frame_bgr=cam_frame,
        white_line_mode=True,
        parking_maneuver_enabled=True,
    )
    tel_n = ctl_none.update_controller(
        dt=0.02,
        vehicle=veh_n,
        lidar_ranges=lidar_ranges,
        fused_objects=[],
        is_autonomous=True,
        track=None,
        obstacles=None,
        camera_frame_bgr=cam_frame,
        white_line_mode=True,
        parking_maneuver_enabled=True,
    )
    assert spy_track.cl_calls == 0
    assert spy_obs.reads == 0
    assert ctl_strict.is_parked is False
    assert tel_s["lookahead_wp"] is None
    assert tel_s["lat_err_m"] == 0.0
    assert veh_s.target_steer == pytest.approx(veh_n.target_steer, abs=1e-6)
    assert veh_s.target_speed == pytest.approx(veh_n.target_speed, abs=1e-6)

    # Contrast: legacy mode (strict_sensor_only=False) reads oracle track/obstacles
    ctl_oracle = SensorFusionAndController(strict_sensor_only=False)
    veh_o = _MockVehicle()
    tel_o = ctl_oracle.update_controller(
        dt=0.02,
        vehicle=veh_o,
        lidar_ranges=lidar_ranges,
        fused_objects=[],
        is_autonomous=True,
        track=spy_track,
        obstacles=[spy_obs],
        camera_frame_bgr=cam_frame,
        white_line_mode=True,
        parking_maneuver_enabled=True,
    )
    assert spy_track.cl_calls > 0
    assert spy_obs.reads > 0
    assert tel_o["lookahead_wp"] == (4.0, 0.0)


def test_lidar_camera_cross_validation_rejects_phantom_cone():
    import math
    import cv2
    import numpy as np
    from core_racing_brain import CoreRacingBrain, VisualDetection

    angles = np.linspace(-math.radians(135.0), math.radians(135.0), 270, dtype=np.float32)
    open_ranges = np.full(270, 11.0, dtype=np.float32)

    # 1. Direct _fuse_detections_with_lidar rejects phantom traffic_cone in front of 11.0m open rays
    brain = CoreRacingBrain(async_inference=False)
    try:
        phantom_det = VisualDetection(
            x1=260,
            y1=320,
            x2=310,
            y2=420,
            conf=0.92,
            cls_id=2,
            cls_name="traffic_cone",
            theta_min=0.06,
            theta_max=0.22,
            theta_center=0.14,
            est_dist_m=1.8,
        )
        brain._fuse_detections_with_lidar([phantom_det], open_ranges, angles)
        assert phantom_det.lidar_confirmed is False
    finally:
        brain.close()

    # 2. End-to-end compute_donkey_control with synthetic straight lane + phantom cone causes zero swerve
    lane_img = np.full((120, 160, 3), 55, dtype=np.uint8)
    cv2.line(lane_img, (10, 118), (58, 60), (245, 245, 245), 3)
    cv2.line(lane_img, (150, 118), (102, 60), (245, 245, 245), 3)
    lidar_180 = [11.0] * 180

    brain_clean = CoreRacingBrain(async_inference=False)
    brain_phantom = CoreRacingBrain(async_inference=False)
    try:
        brain_clean.detector.infer = lambda _img: []
        brain_phantom.detector.infer = lambda _img: [
            VisualDetection(
                x1=45,
                y1=60,
                x2=65,
                y2=95,
                conf=0.92,
                cls_id=2,
                cls_name="traffic_cone",
                theta_min=0.06,
                theta_max=0.24,
                theta_center=0.15,
                est_dist_m=1.8,
            )
        ]

        out_clean = brain_clean.compute_donkey_control(
            frame_bgr=lane_img,
            current_speed=2.0,
            cte=0.0,
            lidar_ranges=lidar_180,
            dt=0.05,
        )
        out_phantom = brain_phantom.compute_donkey_control(
            frame_bgr=lane_img,
            current_speed=2.0,
            cte=0.0,
            lidar_ranges=lidar_180,
            dt=0.05,
        )

        assert len(out_phantom.detections) == 1
        assert out_phantom.detections[0].lidar_confirmed is False
        assert out_phantom.steering_norm == pytest.approx(out_clean.steering_norm, abs=1e-5)
    finally:
        brain_clean.close()
        brain_phantom.close()


def test_launcher_gui_strict_sensor_only_flag(tmp_path):
    import launcher_gui

    py = str(tmp_path / "python.exe")
    cmd_on = launcher_gui.build_launch_command(
        "gui",
        {"strict_sensor_only": True},
        python_exe=py,
        project_root=tmp_path,
    )
    assert "--strict-sensor-only" in cmd_on

    cmd_off = launcher_gui.build_launch_command(
        "gui",
        {"strict_sensor_only": False},
        python_exe=py,
        project_root=tmp_path,
    )
    assert "--strict-sensor-only" not in cmd_off


def test_core_brain_curved_corridor_predictive_braking():
    import math
    import numpy as np
    from core_racing_brain import CoreRacingBrain

    angles = np.linspace(-math.radians(135.0), math.radians(135.0), 270, dtype=np.float32)

    brain_straight = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    brain_open_turn = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    brain_curve_wall = CoreRacingBrain(async_inference=False, strict_sensor_only=True)
    try:
        # 1. Open straight (8.0m ahead): no predictive braking throttle
        straight_ranges = np.full(270, 8.0, dtype=np.float32)
        out_straight = brain_straight.compute_lidar_camera_control(
            ranges=straight_ranges,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=4.0,
            camera_frame_bgr=None,
            dt=0.02,
        )
        assert out_straight.target_speed_mps > 4.5
        assert out_straight.emergency_brake is False

        # 2. Turning scan: open tangent corridor (> 5m) vs wall closing along curved Ackermann arc at 1.8m
        turn_open = np.full(270, 5.5, dtype=np.float32)
        turn_open[angles < -math.radians(12.0)] = 1.4
        turn_open[angles > math.radians(32.0)] = 2.8
        out_turn_open = brain_open_turn.compute_lidar_camera_control(
            ranges=turn_open,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=4.0,
            camera_frame_bgr=None,
            dt=0.02,
        )
        assert out_turn_open.steering_rad > math.radians(10.0)
        assert out_turn_open.target_speed_mps > 3.5

        kappa = math.tan(out_turn_open.steering_rad) / 0.32
        x_r = 1.8 * np.cos(angles)
        y_r = 1.8 * np.sin(angles)
        y_rel = y_r - 0.5 * kappa * (x_r * x_r)
        arc_tube = (angles >= -math.radians(55.0)) & (angles <= math.radians(55.0)) & (x_r > 0.15) & (np.abs(y_rel) < 0.25)

        turn_wall = turn_open.copy()
        turn_wall[arc_tube] = 1.8
        out_turn_wall = brain_curve_wall.compute_lidar_camera_control(
            ranges=turn_wall,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=4.0,
            camera_frame_bgr=None,
            dt=0.02,
        )
        assert out_turn_wall.target_speed_mps < 3.5
        assert out_turn_wall.target_speed_mps < out_turn_open.target_speed_mps - 0.4
        assert out_turn_wall.emergency_brake is False
    finally:
        brain_straight.close()
        brain_open_turn.close()
        brain_curve_wall.close()


def test_bev_tracker_adaptive_clahe_handles_dim_lighting_and_rejects_blank():
    import cv2
    import numpy as np
    from fusion_and_controller import BevWhiteLineTracker

    tracker = BevWhiteLineTracker()

    # 1. Dim white-lane road frame (~0.40 brightness: lane L ~ 90 instead of ~225)
    bright_road = np.full((160, 320, 3), 60, dtype=np.uint8)
    cv2.line(bright_road, (30, 150), (110, 82), (225, 225, 225), 8)
    cv2.line(bright_road, (290, 150), (210, 82), (225, 225, 225), 8)
    dim_road = (bright_road.astype(np.float32) * 0.40).astype(np.uint8)

    res_dim = tracker.process_frame(dim_road)
    assert res_dim["valid"] is True
    assert res_dim["mode"] in ("BOTH_LINES", "SINGLE_LEFT_RECOVERY", "SINGLE_RIGHT_RECOVERY")

    # 2. Bright glare / low-contrast road frame (clip(frame * 0.25 + 155)) also tracks validly
    glare_road = np.clip(bright_road.astype(np.float32) * 0.25 + 155.0, 0, 255).astype(np.uint8)
    tracker.reset()
    res_glare = tracker.process_frame(glare_road)
    assert res_glare["valid"] is True

    # 3. Uniform blank dark/gray frames MUST remain invalid (NO_LINE)
    for val in (0, 60, 120):
        tracker.reset()
        blank = np.full((160, 320, 3), val, dtype=np.uint8)
        res_blank = tracker.process_frame(blank)
        assert res_blank["valid"] is False
        assert res_blank["mode"] == "NO_LINE"
