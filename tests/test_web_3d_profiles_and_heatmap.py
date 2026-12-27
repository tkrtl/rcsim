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


def test_competition_profile_selector_and_ui_wiring():
    html = _read_index_html()

    # 1. Both top/sidebar profile selectors present with all 4 required profiles
    for sel_id in ("sel-track-profile", "sel-competition-profile"):
        m = re.search(rf'<select[^>]*id="{sel_id}"[^>]*>([\s\S]*?)</select>', html)
        assert m is not None, f"Missing select #{sel_id}"
        opts = m.group(1)
        for val, label in (
            ("default", "Default"),
            ("bfmc_smart_city", "BFMC Smart City"),
            ("carolo_cup", "Carolo-Cup White-Line"),
            ("roboracer_f1tenth", "RoboRacer / F1TENTH"),
        ):
            assert f'value="{val}"' in opts, f"Missing option {val} in #{sel_id}"
            assert label in opts, f"Missing label {label} in #{sel_id}"

    # 2. Heatmap UI controls & Ghost-Car JSONL controls + delta HUD badge
    for elem_id in (
        "chk-heatmap",
        "sel-heatmap-mode",
        "btn-clear-heatmap",
        "lbl-heatmap-count",
        "inp-ghost-jsonl",
        "btn-clear-ghost-jsonl",
        "ghost-delta-hud",
        "hud-ghost-dt",
        "hud-ghost-dv",
        "hud-ghost-dd",
    ):
        assert f'id="{elem_id}"' in html, f"Missing UI element #{elem_id}"

    # 3. Heatmap uses pre-allocated 4000-point VBO and zero per-frame Float32Array allocation
    assert "HEATMAP_MAX_POINTS = 4000" in html
    assert "new Float32Array(HEATMAP_MAX_POINTS * 3)" in html
    assert "vertexColors: true" in html

    update_hm_fn = _extract_js_block(html, r"function\s+updateCarHeatmap\s*\([^)]*\)\s*\{")
    assert "heatmapGeo.attributes.position.needsUpdate = true" in update_hm_fn
    assert "heatmapGeo.attributes.color.needsUpdate = true" in update_hm_fn
    assert "new Float32Array" not in update_hm_fn

    animate_fn = _extract_js_block(html, r"function\s+animate\s*\(\s*\)\s*\{")
    assert "updateCar(dt)" in animate_fn
    assert "updateGhostCarAndDeltaHUD(" in animate_fn

    # 4. Pure-Sensor zero-oracle invariants remain untouched
    for fn_name in ("computePureSensorControl", "computePureSensorRivalControl"):
        fn_src = _extract_js_block(html, rf"function\s+{fn_name}\s*\([^)]*\)\s*\{{")
        for oracle in ("CENTERLINE", "CL_NORMALS", "OPT_SPEEDS", "OPT_OFFSETS", "RACING_LINE", "OBSTACLES"):
            assert re.search(rf"\b{oracle}\b", fn_src) is None, (
                f"{fn_name} must never reference oracle {oracle}"
            )


def test_profiles_heatmap_and_ghost_jsonl_in_chrome_v8():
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

    update_ghost_fn = _extract_js_block(
        full_script, r"function\s+updateGhostCarAndDeltaHUD\s*\([^)]*\)\s*\{"
    )
    dispose_fn = _extract_js_block(
        full_script, r"function\s+disposeGroupResources\s*\([^)]*\)\s*\{"
    )
    escaped_full_script = json.dumps(full_script).replace("</", "<\\/")

    harness_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"></head><body>
<div id="out"></div>
<script>
const __consoleErrors = [];
const __origConsoleError = console.error.bind(console);
console.error = (...args) => {{
    __consoleErrors.push(args.map(String).join(' '));
    __origConsoleError(...args);
}};
window.onerror = (msg, src, line, col, err) => {{
    __consoleErrors.push(String(msg) + ' @' + line + ':' + col);
}};

const __mockDom = {{}};
function __ensureEl(id) {{
    if (!__mockDom[id]) {{
        const clsSet = new Set();
        __mockDom[id] = {{
            id,
            checked: true,
            value: '',
            innerText: '',
            className: '',
            classList: {{
                add: (c) => clsSet.add(c),
                remove: (c) => clsSet.delete(c),
                contains: (c) => clsSet.has(c)
            }}
        }};
    }}
    return __mockDom[id];
}}
document.getElementById = (id) => {{
    if (id === 'chk-pure-sensor') return {{ checked: true }};
    if (id === 'chk-ai-rivals') return {{ checked: true }};
    if (id && (id.startsWith('hud-ghost') || id === 'ghost-delta-hud' || id === 'chk-ghost')) {{
        return __ensureEl(id);
    }}
    return null;
}};

try {{
    new Function({escaped_full_script});
}} catch (syntaxErr) {{
    window.__TEST_3D = {{ ok: false, stage: 'syntax', error: String(syntaxErr) }};
}}

{core_js}

// Provide minimal THREE stub for testing updateGhostCarAndDeltaHUD & disposeGroupResources
if (typeof THREE === 'undefined') {{
    window.THREE = {{
        Vector3: function(x, y, z) {{ this.x = x; this.y = y; this.z = z; }}
    }};
}}
const SHARED_TEXTURE_SET = new Set();
const TEXTURE_MAP_KEYS = ['map'];
{dispose_fn}

const car = new AckermannCar(9.5, 2.8, 0.0);
let replayActive = false;
let bestLapTrace = [];
let bestLapTime = null;
let currentLapTime = 0.0;
const ghostCarGroup = {{
    visible: false,
    position: {{ copy: function(v) {{ this.x = v.x; this.y = v.y; this.z = v.z; }} }},
    rotation: {{ y: 0 }}
}};
{update_ghost_fn}

(function runChecks() {{
    if (window.__TEST_3D && !window.__TEST_3D.ok) return;
    try {{
        // 1. Track profile switching invokes recomputeTrackDynamics() & updates whiteLineMode + obstacles
        let recomputeCalls = 0;
        const _origRecompute = recomputeTrackDynamics;
        recomputeTrackDynamics = function() {{
            recomputeCalls += 1;
            return _origRecompute();
        }};

        const profResults = {{}};
        for (const pid of ['default', 'bfmc_smart_city', 'carolo_cup', 'roboracer_f1tenth']) {{
            const before = recomputeCalls;
            const prof = applyTrackProfileCore(pid);
            if (recomputeCalls !== before + 1) {{
                throw new Error('Profile ' + pid + ' did not call recomputeTrackDynamics()');
            }}
            const maxOptSpd = Math.max(...Array.from(OPT_SPEEDS));
            if (maxOptSpd > prof.max_speed_mps + 1e-3) {{
                throw new Error('OPT_SPEEDS exceeded max_speed_mps for ' + pid + ': ' + maxOptSpd);
            }}
            profResults[pid] = {{
                whiteLineMode: whiteLineMode,
                obsCount: OBSTACLES.length,
                hasLight: OBSTACLES.some(o => o.cls === 14 || o.cls === 15 || o.cls === 16),
                hasCrosswalk: OBSTACLES.some(o => o.cls === 13),
                hasPed: OBSTACLES.some(o => o.cls === 3),
                hasStop: OBSTACLES.some(o => o.cls === 4),
                maxSpeed: TUNING.maxSpeedLimit
            }};
        }}

        if (profResults.default.whiteLineMode !== false) throw new Error('default whiteLineMode must be false');
        if (profResults.bfmc_smart_city.whiteLineMode !== false || !profResults.bfmc_smart_city.hasLight || !profResults.bfmc_smart_city.hasCrosswalk) {{
            throw new Error('bfmc_smart_city missing light/crosswalk: ' + JSON.stringify(profResults.bfmc_smart_city));
        }}
        if (profResults.carolo_cup.whiteLineMode !== true || !profResults.carolo_cup.hasCrosswalk || !profResults.carolo_cup.hasStop) {{
            throw new Error('carolo_cup whiteLineMode/obstacles mismatch: ' + JSON.stringify(profResults.carolo_cup));
        }}
        if (profResults.roboracer_f1tenth.whiteLineMode !== false || profResults.roboracer_f1tenth.hasLight || profResults.roboracer_f1tenth.hasPed) {{
            throw new Error('roboracer_f1tenth should not have lights/pedestrians: ' + JSON.stringify(profResults.roboracer_f1tenth));
        }}

        // Alias carolo_cup_white_line -> carolo_cup
        applyTrackProfileCore('carolo_cup_white_line');
        if (activeCompetitionProfileId !== 'carolo_cup' || whiteLineMode !== true) {{
            throw new Error('carolo_cup_white_line alias failed');
        }}
        applyTrackProfileCore('default');

        // 2. Heatmap pre-allocated VBO (4000 pts, zero buffer reallocation, Speed/Steer/Brake modes, clear)
        const posBufRef = heatmapPositions.buffer;
        const colBufRef = heatmapColors.buffer;
        clearHeatmapSamples();
        if (heatmapPointCount !== 0) throw new Error('clearHeatmapSamples failed');

        for (let i = 0; i < HEATMAP_MAX_POINTS + 50; i++) {{
            const wx = 10.0 + i * 0.08;
            const wy = 2.8 + Math.sin(i * 0.05) * 0.3;
            const spd = (i % 10);
            const str = ((i % 20) - 10) * 0.04;
            const brk = (i % 50 === 0) ? 1.0 : 0.0;
            const ebrk = (i % 100 === 0);
            recordHeatmapSample(wx, wy, spd, str, Math.abs(str) > 0.35, brk, ebrk, 9.5, 0.56);
        }}
        if (heatmapPointCount !== HEATMAP_MAX_POINTS) {{
            throw new Error('Expected capped heatmapPointCount=' + HEATMAP_MAX_POINTS + ', got ' + heatmapPointCount);
        }}
        if (heatmapPositions.buffer !== posBufRef || heatmapColors.buffer !== colBufRef) {{
            throw new Error('Heatmap VBO buffer was reallocated!');
        }}

        // Test deterministic recoloring across Speed / Steer / Brake modes
        clearHeatmapSamples();
        recordHeatmapSample(10.0, 2.8, 9.0, 0.0, false, 0.0, false, 9.5, 0.56); // fast, straight, no brake
        recordHeatmapSample(10.5, 2.8, 1.0, 0.5, true, 1.0, true, 9.5, 0.56);   // slow, hard steer/drift, ebrake

        setHeatmapColorMode('speed');
        const speedFastR = heatmapColors[0];
        const speedSlowB = heatmapColors[5];
        if (!(speedFastR > 0.8 && speedSlowB > 0.9)) {{
            throw new Error('Speed heatmap colors wrong: fastR=' + speedFastR + ' slowB=' + speedSlowB);
        }}

        setHeatmapColorMode('steer');
        const steerStraightG = heatmapColors[1];
        const steerHardB = heatmapColors[5];
        if (!(steerStraightG > 0.8 && steerHardB > 0.7)) {{
            throw new Error('Steer heatmap colors wrong: g=' + steerStraightG + ' b=' + steerHardB);
        }}

        setHeatmapColorMode('brake');
        const brakeNoneG = heatmapColors[1];
        const brakeEbrakeR = heatmapColors[3];
        const brakeEbrakeG = heatmapColors[4];
        if (!(brakeNoneG > 0.7 && brakeEbrakeR > 0.95 && brakeEbrakeG < 0.15)) {{
            throw new Error('Brake heatmap colors wrong: noneG=' + brakeNoneG + ' ebR=' + brakeEbrakeR + ' ebG=' + brakeEbrakeG);
        }}

        clearHeatmapSamples();
        if (heatmapPointCount !== 0) throw new Error('Heatmap did not clear to 0');

        // 3. Ghost-Car JSONL parsing (Python + Web schemas), pose interpolation & delta HUD updates
        const sampleJsonl = [
            JSON.stringify({{ t_sec: 0.0, x: 9.5, y: 2.8, heading_rad: 3.10, speed_mps: 2.0 }}),
            JSON.stringify({{ t: 1.0, x: 13.5, y: 2.8, heading: -3.10, speed: 4.0 }}),
            JSON.stringify({{ t_sec: 2.0, x: 18.5, y: 3.8, heading_rad: 0.2, speed_mps: 6.0 }})
        ].join('\\n');
        ghostRefFrames = parseGhostJsonlText(sampleJsonl);
        if (ghostRefFrames.length !== 3) {{
            throw new Error('Expected 3 parsed ghost frames, got ' + ghostRefFrames.length);
        }}

        const interpMid = interpolateGhostPoseAtTime(ghostRefFrames, 0.5);
        if (!interpMid || Math.abs(interpMid.x - 11.5) > 1e-4 || Math.abs(interpMid.speed_mps - 3.0) > 1e-4) {{
            throw new Error('Ghost interpolation mismatch: ' + JSON.stringify(interpMid));
        }}
        // Shortest-arc heading wrap across +/-PI between +3.10 and -3.10 -> ~ +/-PI
        if (Math.abs(Math.abs(interpMid.heading_rad) - Math.PI) > 0.02) {{
            throw new Error('Ghost heading wrap mismatch: ' + interpMid.heading_rad);
        }}

        car.x = 13.5;
        car.y = 3.3; // 0.5m lateral offset from ghost at t=1.0
        car.speed = 4.6;
        updateGhostCarAndDeltaHUD(1.0);
        if (!ghostCarGroup.visible) throw new Error('Ghost car mesh should be visible');
        if (__mockDom['ghost-delta-hud'].classList.contains('hidden')) {{
            throw new Error('Ghost delta HUD should be visible');
        }}
        const dtTxt = __mockDom['hud-ghost-dt'].innerText;
        const dvTxt = __mockDom['hud-ghost-dv'].innerText;
        const ddTxt = __mockDom['hud-ghost-dd'].innerText;
        if (!dtTxt.includes('Δt:') || !dvTxt.includes('+0.60 m/s') || !ddTxt.includes('0.50m')) {{
            throw new Error('Ghost delta HUD text mismatch: dt=' + dtTxt + ' dv=' + dvTxt + ' dd=' + ddTxt);
        }}

        // 4. disposeGroupResources cleanly disposes geometry + material
        let disposedGeo = 0, disposedMat = 0;
        const mockGroup = {{
            traverse: (fn) => fn({{
                geometry: {{ dispose: () => {{ disposedGeo += 1; }} }},
                material: {{ dispose: () => {{ disposedMat += 1; }} }}
            }})
        }};
        disposeGroupResources(mockGroup);
        if (disposedGeo !== 1 || disposedMat !== 1) {{
            throw new Error('disposeGroupResources did not dispose geometry/material');
        }}

        // 5. Poison ALL oracle globals after profile switching and run Pure-Sensor ego + rival
        const testWalls = BOUNDARIES.wallSegments;
        CENTERLINE = null;
        CL_NORMALS = null;
        OPT_OFFSETS = null;
        OPT_SPEEDS = null;
        RACING_LINE = null;
        OBSTACLES = null;

        const pureCar = new AckermannCar(9.5, 2.8, 0.0);
        pureCar.speed = 3.0;
        const ld = scanLiDAR(pureCar.x, pureCar.y, pureCar.heading, testWalls, []);
        const pOut = computePureSensorControl(pureCar, ld, [], 1 / 60);
        if (!Number.isFinite(pOut.targetSteer) || !Number.isFinite(pOut.targetSpeed) || pOut.lookaheadWp !== null) {{
            throw new Error('Pure sensor control failed after profile switch: ' + JSON.stringify(pOut));
        }}
        const rivalObj = {{
            id: 1, cls: 0, x: 24.0, y: 2.8, heading: 0.0, speed: 2.5, radius: 0.24,
            _baseSpeed: 3.0, aiCar: new AckermannCar(24.0, 2.8, 0.0)
        }};
        const rLidar = computeRivalLidar(rivalObj, [], testWalls);
        const rOut = computePureSensorRivalControl(rivalObj, 1 / 60, [], rLidar);
        if (!Number.isFinite(rOut.targetSteer) || !Number.isFinite(rOut.targetSpeed)) {{
            throw new Error('Pure sensor rival failed after profile switch: ' + JSON.stringify(rOut));
        }}

        if (__consoleErrors.length > 0) {{
            throw new Error('Console/runtime errors detected: ' + __consoleErrors.join('; '));
        }}

        window.__TEST_3D = {{
            ok: true,
            recomputeCalls,
            profResults,
            dtTxt,
            dvTxt,
            ddTxt
        }};
    }} catch (err) {{
        window.__TEST_3D = {{ ok: false, stage: 'runtime', error: String(err && err.stack ? err.stack : err) }};
    }}
    document.body.setAttribute('data-3d-result', JSON.stringify(window.__TEST_3D));
}})();
if (!document.body.getAttribute('data-3d-result')) {{
    document.body.setAttribute('data-3d-result', JSON.stringify(window.__TEST_3D || {{ ok: false, error: 'no result' }}));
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
        m = re.search(r'data-3d-result="([^"]+)"', res.stdout)
        assert m is not None, f"Missing data-3d-result in DOM: {res.stdout[:500]}"
        raw_json = (
            m.group(1)
            .replace("&quot;", '"')
            .replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
        )
        payload = json.loads(raw_json)
        assert payload.get("ok") is True, f"Headless Chrome 3D/Profile/Heatmap test failed: {payload}"
    finally:
        tmp_path.unlink(missing_ok=True)
        shutil.rmtree(profile_dir, ignore_errors=True)
