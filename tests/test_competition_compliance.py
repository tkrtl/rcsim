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

    try:
        res = subprocess.run(
            [
                chrome_exe,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--dump-dom",
                tmp_path.as_uri(),
            ],
            capture_output=True,
            text=True,
            timeout=20,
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
