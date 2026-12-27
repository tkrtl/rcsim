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
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return path
    return None


def test_gpu_onnx_30hz_dispatch_cadence_and_overlap_guard():
    html = _read_index_html()
    animate_fn = _extract_js_block(html, r"function\s+animate\s*\(\s*\)\s*\{")
    dispatch_fn = _extract_js_block(
        html, r"async\s+function\s+dispatchRTXGPUInference\s*\([^)]*\)\s*\{"
    )

    # 30 Hz (~33 ms) cadence in both split and pure-sensor fullscreen branches
    cadence_hits = re.findall(r"\(nowSec\s*-\s*lastGpuInferTime\)\s*>=?\s*0\.033", animate_fn)
    assert len(cadence_hits) >= 2, "Expected 0.033s GPU dispatch cadence in both animate() branches"
    assert "0.09" not in animate_fn, "Legacy 0.09s (~11 Hz) polling interval must be replaced by 0.033s"

    # In-flight overlap guard must prevent queueing slow GPU calls
    assert re.search(r"!(?:gpuInferBusy|gpuInferInFlight)", animate_fn) is not None
    assert re.search(r"if\s*\(\s*(?:gpuInferBusy|gpuInferInFlight)\s*\)\s*return\s*;", dispatch_fn) is not None
    assert re.search(r"finally\s*\{[\s\S]*?(?:gpuInferBusy|gpuInferInFlight)\s*=\s*false", dispatch_fn) is not None


def test_pure_sensor_rival_ai_zero_oracle_and_wiring():
    html = _read_index_html()

    # Dedicated computePureSensorRivalControl must exist and remain completely oracle-free
    pure_rival_fn = _extract_js_block(
        html,
        r"function\s+computePureSensorRivalControl\s*\([^)]*\)\s*\{",
    )
    assert "rawRivalRanges" in pure_rival_fn
    assert "computeRivalLidar" in pure_rival_fn or "scanLiDAR" in pure_rival_fn
    assert "applySteerFilterAndSlew" in pure_rival_fn

    forbidden_oracles = (
        "CENTERLINE",
        "CL_NORMALS",
        "OPT_SPEEDS",
        "OPT_OFFSETS",
        "RACING_LINE",
        "OBSTACLES",
        "RAW_CENTERLINE",
        "sampleCenterlineAhead",
        "trackCenterline",
    )
    for ident in forbidden_oracles:
        assert re.search(rf"\b{ident}\b", pure_rival_fn) is None, (
            f"computePureSensorRivalControl must not reference oracle identifier {ident}"
        )

    if re.search(r"function\s+computeRivalLidar\s*\(", html):
        rival_lidar_fn = _extract_js_block(html, r"function\s+computeRivalLidar\s*\([^)]*\)\s*\{")
        for ident in forbidden_oracles:
            assert re.search(rf"\b{ident}\b", rival_lidar_fn) is None, (
                f"computeRivalLidar must not reference oracle identifier {ident}"
            )

    # updateObstacles must route rivals through computePureSensorRivalControl in pure-sensor mode
    # and keep computeRivalAIControl for non-pure-sensor mode
    update_obs_fn = _extract_js_block(html, r"function\s+updateObstacles\s*\([^)]*\)\s*\{")
    assert "isPureSensorMode" in update_obs_fn
    assert "computePureSensorRivalControl(" in update_obs_fn
    assert "computeRivalAIControl(" in update_obs_fn

    # computeRivalAIControl itself must remain intact
    rival_ai_fn = _extract_js_block(html, r"function\s+computeRivalAIControl\s*\([^)]*\)\s*\{")
    assert "sampleCenterlineAhead" in rival_ai_fn
    assert "rawRivalRanges" in rival_ai_fn


def test_jsonl_telemetry_ring_buffer_and_download_ui():
    html = _read_index_html()

    # Download button in UI
    assert re.search(r'<button[^>]*id="btn-download-telemetry"[^>]*>', html) is not None
    assert "rcsim_web_telemetry.jsonl" in html

    # Ring buffer capacity + helper functions + animate wiring
    assert re.search(r"TELEMETRY_RING_MAX\s*=\s*15000", html) is not None
    record_fn = _extract_js_block(html, r"function\s+recordTelemetryFrame\s*\([^)]*\)\s*\{")
    export_fn = _extract_js_block(html, r"function\s+exportTelemetryJsonl\s*\([^)]*\)\s*\{")
    animate_fn = _extract_js_block(html, r"function\s+animate\s*\(\s*\)\s*\{")

    for field in ("t", "x", "y", "heading", "speed", "steer", "targetSpeed", "minFront", "status"):
        assert re.search(rf"\b{field}\s*:", record_fn) is not None, f"Missing telemetry field: {field}"

    assert "new Blob" in export_fn
    assert "rcsim_web_telemetry.jsonl" in export_fn
    assert "a.click()" in export_fn or ".click()" in export_fn
    assert "recordTelemetryFrame(" in animate_fn

    # Button click wiring
    assert re.search(
        r"btn-download-telemetry[\s\S]{0,200}exportTelemetryJsonl\s*\(",
        html,
    ) is not None


def test_web_optimizations_runtime_in_headless_browser():
    chrome_exe = _find_chrome_executable()
    if chrome_exe is None:
        pytest.skip("Headless Chrome/Edge executable not found for runtime JS check")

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
document.getElementById = () => null;
try {{
    new Function({escaped_full_script});
}} catch (syntaxErr) {{
    window.__OPT_TEST = {{ ok: false, stage: 'syntax', error: String(syntaxErr) }};
}}
{core_js}
(function runOptimizationChecks() {{
    if (window.__OPT_TEST && !window.__OPT_TEST.ok) return;
    try {{
        // 1. Poison ALL oracle globals to verify zero-oracle rival AI execution
        const testWalls = BOUNDARIES.wallSegments;
        CENTERLINE = null;
        CL_NORMALS = null;
        OPT_OFFSETS = null;
        OPT_SPEEDS = null;
        RACING_LINE = null;
        OBSTACLES = null;
        sampleCenterlineAhead = function() {{
            throw new Error('Oracle sampleCenterlineAhead must never be called by computePureSensorRivalControl');
        }};

        // 2. Closed-loop rival drive for 480 steps (8.0s) along straight & first curves with zero wall hits
        const rival = {{
            id: 1,
            cls: 0,
            x: 24.0,
            y: 2.8,
            heading: 0.0,
            speed: 0.0,
            radius: 0.24,
            isDyn: true,
            _baseSpeed: 3.0,
            aiCar: new AckermannCar(24.0, 2.8, 0.0)
        }};
        rival.aiCar.customMaxSpeed = 3.0;

        for (let step = 0; step < 480; step++) {{
            const ctrl = computePureSensorRivalControl(rival, 1 / 60, []);
            if (!Number.isFinite(ctrl.targetSteer) || !Number.isFinite(ctrl.targetSpeed)) {{
                throw new Error('Non-finite control from computePureSensorRivalControl at step ' + step);
            }}
            rival.aiCar.targetSteer = ctrl.targetSteer;
            rival.aiCar.brakeCmd = ctrl.brakeCmd || 0.0;
            rival.aiCar.throttleCmd = ctrl.throttleCmd || 0.0;
            rival.aiCar.emergencyBrake = !!ctrl.emergencyBrake;
            rival.aiCar.targetSpeed = ctrl.emergencyBrake ? 0.0 : ctrl.targetSpeed;
            rival.aiCar.update(1 / 60, []);
            rival.x = rival.aiCar.x;
            rival.y = rival.aiCar.y;
            rival.heading = rival.aiCar.heading;
            rival.speed = rival.aiCar.speed;
            if (rival.aiCar.hitWallThisStep) {{
                throw new Error('Pure-sensor rival hit wall at step ' + step + ' pos=(' + rival.x + ',' + rival.y + ')');
            }}
        }}
        if (!(rival.x > 36.0 && rival.y > 4.5)) {{
            throw new Error('Pure-sensor rival did not navigate straight and first curve cleanly: pos=(' + rival.x + ',' + rival.y + ')');
        }}

        // 3. Ego/other-car LiDAR proximity reaction + emergency brake at imminent collision
        const leadRival = {{
            id: 2,
            cls: 0,
            x: 15.0,
            y: 2.8,
            heading: 0.0,
            speed: 3.0,
            radius: 0.24,
            _baseSpeed: 3.2,
            aiCar: new AckermannCar(15.0, 2.8, 0.0)
        }};
        leadRival.aiCar.speed = 3.0;
        leadRival.aiCar.customMaxSpeed = 3.2;

        const openCtrl = computePureSensorRivalControl(leadRival, 1 / 60, []);
        leadRival._pureAiState = null;

        const egoCarAhead = {{
            id: 999,
            cls: 0,
            x: 16.15,
            y: 2.92,
            heading: 0.0,
            speed: 0.5,
            radius: 0.22
        }};
        const proxCtrl = computePureSensorRivalControl(leadRival, 1 / 60, [egoCarAhead]);
        if (!(proxCtrl.targetSpeed < openCtrl.targetSpeed - 0.3)) {{
            throw new Error('Rival did not slow down for close ego car ahead: open=' + openCtrl.targetSpeed + ' prox=' + proxCtrl.targetSpeed);
        }}

        leadRival._pureAiState = null;
        const imminentCar = {{
            id: 998,
            cls: 0,
            x: 15.55,
            y: 2.80,
            heading: 0.0,
            speed: 0.0,
            radius: 0.22
        }};
        const ebrakeCtrl = computePureSensorRivalControl(leadRival, 1 / 60, [imminentCar]);
        if (!ebrakeCtrl.emergencyBrake || ebrakeCtrl.brakeCmd !== 1.0 || ebrakeCtrl.targetSpeed !== 0.0) {{
            throw new Error('Rival did not emergency brake for imminent car: ' + JSON.stringify(ebrakeCtrl));
        }}

        // 4. Telemetry ring-buffer wrap-around (> 15,000 frames) & JSONL Blob download export
        clearTelemetryRingBuffer();
        const totalFrames = TELEMETRY_RING_MAX + 25;
        for (let i = 0; i < totalFrames; i++) {{
            recordTelemetryFrame({{
                t: i * 0.016,
                x: 10.0 + i * 0.01,
                y: 2.8,
                heading: 0.0,
                speed: 2.5,
                steer: 0.02,
                targetSpeed: 2.8,
                minFront: 4.5,
                status: 'OK_' + i
            }});
        }}

        let createdBlob = null;
        let clickedDownload = null;
        let clickedHref = null;
        let clickedCount = 0;
        const origCreateElement = document.createElement.bind(document);
        const origCreateObjectURL = URL.createObjectURL;
        const origRevokeObjectURL = URL.revokeObjectURL;
        const OrigBlob = window.Blob;

        window.Blob = function(parts, opts) {{
            createdBlob = new OrigBlob(parts, opts);
            return createdBlob;
        }};
        URL.createObjectURL = function() {{
            return 'blob:mock-telemetry-url';
        }};
        URL.revokeObjectURL = function() {{}};
        document.createElement = function(tag) {{
            const el = origCreateElement(tag);
            if (String(tag).toLowerCase() === 'a') {{
                el.click = function() {{
                    clickedCount += 1;
                    clickedDownload = el.download;
                    clickedHref = el.href;
                }};
            }}
            return el;
        }};

        let jsonlOut = '';
        try {{
            jsonlOut = exportTelemetryJsonl(true);
        }} finally {{
            window.Blob = OrigBlob;
            URL.createObjectURL = origCreateObjectURL;
            URL.revokeObjectURL = origRevokeObjectURL;
            document.createElement = origCreateElement;
        }}

        const lines = jsonlOut.trim().split('\\n');
        if (lines.length !== TELEMETRY_RING_MAX) {{
            throw new Error('Expected ring buffer length ' + TELEMETRY_RING_MAX + ', got ' + lines.length);
        }}
        const firstRow = JSON.parse(lines[0]);
        const lastRow = JSON.parse(lines[lines.length - 1]);
        if (firstRow.status !== 'OK_25' || lastRow.status !== 'OK_' + (totalFrames - 1)) {{
            throw new Error('Ring buffer wrap mismatch: first=' + firstRow.status + ' last=' + lastRow.status);
        }}
        for (const k of ['t', 'x', 'y', 'heading', 'speed', 'steer', 'targetSpeed', 'minFront', 'status']) {{
            if (!(k in firstRow)) throw new Error('Missing JSONL key: ' + k);
        }}
        if (clickedCount !== 1 || clickedDownload !== 'rcsim_web_telemetry.jsonl' || clickedHref !== 'blob:mock-telemetry-url') {{
            throw new Error('Download anchor trigger failed: count=' + clickedCount + ' download=' + clickedDownload);
        }}
        if (!createdBlob || createdBlob.size !== jsonlOut.length) {{
            throw new Error('Blob payload mismatch');
        }}

        window.__OPT_TEST = {{
            ok: true,
            rivalFinalX: rival.x,
            openSpeed: openCtrl.targetSpeed,
            proxSpeed: proxCtrl.targetSpeed,
            jsonlCount: lines.length,
            firstStatus: firstRow.status,
            lastStatus: lastRow.status
        }};
    }} catch (err) {{
        window.__OPT_TEST = {{ ok: false, stage: 'runtime', error: String(err && err.stack ? err.stack : err) }};
    }}
    document.body.setAttribute('data-opt-result', JSON.stringify(window.__OPT_TEST));
}})();
if (!document.body.getAttribute('data-opt-result')) {{
    document.body.setAttribute('data-opt-result', JSON.stringify(window.__OPT_TEST || {{ ok: false, error: 'no result' }}));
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
        assert res.returncode == 0, f"Headless browser exited with {res.returncode}: {res.stderr}"
        m = re.search(r'data-opt-result="([^"]+)"', res.stdout)
        assert m is not None, f"Missing data-opt-result in DOM: {res.stdout[:500]}"
        raw_json = (
            m.group(1)
            .replace("&quot;", '"')
            .replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
        )
        payload = json.loads(raw_json)
        assert payload.get("ok") is True, f"Runtime browser test failed: {payload}"
    finally:
        tmp_path.unlink(missing_ok=True)
        shutil.rmtree(profile_dir, ignore_errors=True)
