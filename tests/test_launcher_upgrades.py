import json
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import launcher_gui

ROOT = Path(launcher_gui.PROJECT_ROOT)


def test_ros2_tab_definition_and_command_builder(tmp_path):
    py = str(tmp_path / "python.exe")
    tab_ids = [item[0] for item in launcher_gui.TAB_DEFINITIONS]
    assert "ros2" in tab_ids

    cmd_default = launcher_gui.build_launch_command("ros2", {}, python_exe=py, project_root=tmp_path)
    assert cmd_default == [
        py,
        str(tmp_path / "ros2_online_race_node.py"),
        "--mode",
        "autodrive",
        "--race-phase",
        "qualification",
        "--autodrive-ns",
        "roboracer_1",
        "--max-speed",
        "6.5",
    ]
    assert "--use-sim-time" not in cmd_default
    assert "--self-test" not in cmd_default
    assert "--record-telemetry" not in cmd_default

    cmd_custom = launcher_gui.build_launch_command(
        "ros2",
        {
            "mode": "f1tenth",
            "race_phase": "time_attack",
            "autodrive_ns": "f1tenth_1",
            "max_speed": 8.25,
            "use_sim_time": True,
            "self_test": True,
            "record_telemetry": "logs/ros2_run.jsonl",
        },
        python_exe=py,
        project_root=tmp_path,
    )
    assert cmd_custom == [
        py,
        str(tmp_path / "ros2_online_race_node.py"),
        "--mode",
        "f1tenth",
        "--race-phase",
        "time_attack",
        "--autodrive-ns",
        "f1tenth_1",
        "--max-speed",
        "8.25",
        "--use-sim-time",
        "--self-test",
        "--record-telemetry",
        "logs/ros2_run.jsonl",
    ]


def test_record_telemetry_and_new_bridge_options(tmp_path):
    py = str(tmp_path / "python.exe")

    for tab_id in ("donkey", "autodrive", "f1tenth"):
        cmd_plain = launcher_gui.build_launch_command(tab_id, {}, python_exe=py, project_root=tmp_path)
        assert "--record-telemetry" not in cmd_plain

        cmd_rec = launcher_gui.build_launch_command(
            tab_id,
            {"record_telemetry": "logs/session.jsonl"},
            python_exe=py,
            project_root=tmp_path,
        )
        assert cmd_rec[-2:] == ["--record-telemetry", "logs/session.jsonl"]

    # AutoDRIVE --no-graphics defaults to False and only emits in server mode
    cmd_ad_default = launcher_gui.build_launch_command("autodrive", {}, python_exe=py, project_root=tmp_path)
    assert "--no-graphics" not in cmd_ad_default

    cmd_ad_nographics = launcher_gui.build_launch_command(
        "autodrive",
        {"mode": "server", "no_graphics": True},
        python_exe=py,
        project_root=tmp_path,
    )
    assert "--no-graphics" in cmd_ad_nographics

    cmd_ad_client = launcher_gui.build_launch_command(
        "autodrive",
        {"mode": "client", "no_graphics": True},
        python_exe=py,
        project_root=tmp_path,
    )
    assert "--no-graphics" not in cmd_ad_client

    # F1TENTH --oracle-rival defaults to False
    cmd_f1_default = launcher_gui.build_launch_command("f1tenth", {}, python_exe=py, project_root=tmp_path)
    assert "--oracle-rival" not in cmd_f1_default

    cmd_f1_oracle = launcher_gui.build_launch_command(
        "f1tenth",
        {"oracle_rival": True},
        python_exe=py,
        project_root=tmp_path,
    )
    assert "--oracle-rival" in cmd_f1_oracle


def test_console_log_buffer_filtering_bounds_and_export(tmp_path):
    buf = launcher_gui.ConsoleLogBuffer(maxlen=4)
    buf.append("Line 0 old info\n")
    buf.append("[PASS] Line 1 passed\n")
    buf.append("[WARN] Yavaslama uyarisi\n")
    buf.append("[ERROR] Sensor timeout\n")
    buf.append("Traceback (most recent call last):\n")

    # Bounded deque evicts oldest entry
    assert len(buf) == 4
    texts = [rec[0] for rec in buf.records]
    assert "Line 0 old info\n" not in texts
    assert texts[0] == "[PASS] Line 1 passed\n"

    assert [r[1] for r in buf.filter_records("INFO")] == ["INFO"]
    assert [r[0] for r in buf.filter_records("WARN")] == ["[WARN] Yavaslama uyarisi\n"]
    assert len(buf.filter_records("ERROR")) == 2
    assert [r[0] for r in buf.filter_records("ALL", "timeout")] == ["[ERROR] Sensor timeout\n"]
    assert [r[0] for r in buf.filter_records("ERROR", "SENSOR")] == ["[ERROR] Sensor timeout\n"]

    out_file = tmp_path / "nested" / "console.log"
    buf.export_to_file(out_file, level_filter="ERROR")
    content = out_file.read_text(encoding="utf-8")
    assert "[ERROR] Sensor timeout\n" in content
    assert "Traceback (most recent call last):\n" in content
    assert "[PASS] Line 1 passed\n" not in content


def test_terminate_process_tree_soft_and_forced_fallback(monkeypatch):
    # Case 1: Windows soft exit succeeds without /F
    calls_soft = []

    class SoftWinProc:
        pid = 4242

        def __init__(self):
            self._alive = True

        def poll(self):
            return None if self._alive else 0

        def send_signal(self, sig):
            calls_soft.append(("send_signal", sig))

        def wait(self, timeout=None):
            calls_soft.append(("wait", timeout))
            if any(c[0] == "taskkill" for c in calls_soft):
                self._alive = False
                return 0
            raise subprocess.TimeoutExpired("proc", timeout)

        def kill(self):
            calls_soft.append(("kill",))
            self._alive = False

    def fake_run_soft(cmd, **_kw):
        calls_soft.append(("taskkill", list(cmd)))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launcher_gui.subprocess, "run", fake_run_soft)
    ok_soft = launcher_gui.terminate_process_tree(
        SoftWinProc(), soft_timeout=1.2, force_timeout=1.0, platform="win32"
    )
    assert ok_soft is True
    taskkill_cmds = [c[1] for c in calls_soft if c[0] == "taskkill"]
    assert taskkill_cmds == [["taskkill", "/T", "/PID", "4242"]]

    # Case 2: Windows stubborn process escalates from soft taskkill to /F
    calls_hard = []

    class HardWinProc:
        pid = 5353

        def __init__(self):
            self._alive = True

        def poll(self):
            return None if self._alive else -9

        def send_signal(self, sig):
            calls_hard.append(("send_signal", sig))

        def wait(self, timeout=None):
            calls_hard.append(("wait", timeout))
            if self._alive:
                raise subprocess.TimeoutExpired("proc", timeout)
            return -9

        def kill(self):
            calls_hard.append(("kill",))
            self._alive = False

    def fake_run_hard(cmd, **_kw):
        calls_hard.append(("taskkill", list(cmd)))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launcher_gui.subprocess, "run", fake_run_hard)
    ok_hard = launcher_gui.terminate_process_tree(
        HardWinProc(), soft_timeout=1.2, force_timeout=0.5, platform="win32"
    )
    assert ok_hard is True
    hard_cmds = [c[1] for c in calls_hard if c[0] == "taskkill"]
    assert hard_cmds == [
        ["taskkill", "/T", "/PID", "5353"],
        ["taskkill", "/F", "/T", "/PID", "5353"],
    ]

    # Case 3: POSIX SIGTERM -> SIGKILL fallback
    pg_signals = []

    class PosixProc:
        pid = 6464

        def __init__(self):
            self._alive = True

        def poll(self):
            return None if self._alive else -9

        def wait(self, timeout=None):
            if self._alive:
                raise subprocess.TimeoutExpired("proc", timeout)
            return -9

        def terminate(self):
            pg_signals.append(("proc.terminate",))

        def kill(self):
            self._alive = False
            pg_signals.append(("proc.kill",))

    monkeypatch.setattr(launcher_gui.os, "getpgid", lambda pid: pid, raising=False)
    monkeypatch.setattr(
        launcher_gui.os,
        "killpg",
        lambda pgid, sig: pg_signals.append(("killpg", pgid, sig)),
        raising=False,
    )
    ok_posix = launcher_gui.terminate_process_tree(
        PosixProc(), soft_timeout=0.5, force_timeout=0.2, platform="linux"
    )
    assert ok_posix is True
    assert pg_signals[0] == ("killpg", 6464, signal.SIGTERM)
    assert ("killpg", 6464, getattr(signal, "SIGKILL", signal.SIGTERM)) in pg_signals


def test_launcher_app_batched_console_and_nonblocking_close(tmp_path):
    if launcher_gui.tk is None:
        pytest.skip("Tkinter unavailable")
    try:
        root = launcher_gui.tk.Tk()
    except Exception as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()

    app = launcher_gui.LauncherApp(
        root,
        project_root=ROOT,
        state_path=tmp_path / ".launcher_state.json",
    )
    try:
        insert_batches = []
        orig_insert = app._insert_console_chunks

        def spy_insert(chunks, replace=False):
            insert_batches.append((list(chunks), replace))
            return orig_insert(chunks, replace=replace)

        app._insert_console_chunks = spy_insert
        for i in range(10):
            app._out_queue.put(("line", f"Info line {i}\n"))
        app._out_queue.put(("line", "[WARN] sample warning\n"))
        app._out_queue.put(("line", "[ERROR] sample failure\n"))

        app._poll_output_queue()
        assert len(insert_batches) == 1
        assert len(app._log_buffer) >= 12

        app._set_console_level_filter("ERROR")
        err_view = app._console_text.get("1.0", "end")
        assert "[ERROR] sample failure" in err_view
        assert "Info line 0" not in err_view

        app._set_console_level_filter("ALL")
        app._console_search_var.set("warning")
        search_view = app._console_text.get("1.0", "end")
        assert "[WARN] sample warning" in search_view
        assert "[ERROR] sample failure" not in search_view

        app._toggle_auto_scroll()
        assert app._auto_scroll is False
        app._toggle_auto_scroll()
        assert app._auto_scroll is True

        app._apply_f1tenth_preset("tier_s")
        assert app._vars["f1tenth"]["race_profile"].get() == "championship"
        assert app._vars["f1tenth"]["controller"].get() == "sqp_mpcc_cpp"
        assert app._vars["f1tenth"]["max_speed"].get() == "11.5"
        assert app._vars["f1tenth"]["min_time_raceline"].get() is True
        assert app._vars["f1tenth"]["ilc"].get() is True
        assert app._vars["f1tenth"]["cbf"].get() is True

        app._apply_f1tenth_preset("standard")
        assert app._vars["f1tenth"]["race_profile"].get() == "standard"
        assert app._vars["f1tenth"]["controller"].get() == "lqr"
        assert app._vars["f1tenth"]["max_speed"].get() == "6.5"
        assert app._vars["f1tenth"]["cbf"].get() is False

        # Non-blocking close even if a dummy running process takes time
        class SlowDummyProc:
            pid = 999999

            def poll(self):
                return None

            def send_signal(self, _sig):
                pass

            def wait(self, timeout=None):
                time.sleep(min(0.15, float(timeout or 0.15)))
                return 0

            def kill(self):
                pass

        with app._proc_lock:
            app._proc = SlowDummyProc()

        t0 = time.perf_counter()
        app.close()
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.5
        app.wait_for_stop(timeout=3.0)
    finally:
        try:
            root.destroy()
        except Exception:
            pass


def test_windows_wrappers_new_commands_and_bat_verbatim_forwarding(tmp_path):
    ps1_text = (ROOT / "run_windows.ps1").read_text(encoding="utf-8")
    bat_text = (ROOT / "run_windows.bat").read_text(encoding="utf-8")

    for cmd in ("ros2", "benchmark", "sim-suite"):
        assert cmd in ps1_text
        assert cmd in bat_text

    # Preserve existing 8 orchestrator commands regex invariant
    ps1_dispatch = re.search(r"\$_\s+-in\s+@\(([^)]+)\)", ps1_text)
    bat_dispatch = re.search(r"for %%C in \(([^)]+)\) do", bat_text)
    assert ps1_dispatch is not None and bat_dispatch is not None
    expected_cmds = {
        "doctor",
        "test",
        "eval",
        "competition",
        "full-verify",
        "visual-eval",
        "unseen-tracks",
        "sim-to-real",
        "robustness",
        "f1tenth-bench",
        "championship-bench",
        "reference-cert",
        "sysid",
        "launch",
    }
    assert set(re.findall(r'"([^"]+)"', ps1_dispatch.group(1))) == expected_cmds
    assert set(bat_dispatch.group(1).split()) == expected_cmds

    if sys.platform != "win32":
        return

    # Test verbatim comma, '=', and quoted path preservation in run_windows.bat
    bat_copy = tmp_path / "run_windows.bat"
    bat_copy.write_text(bat_text, encoding="utf-8")

    venv_scripts = tmp_path / ".venv" / "Scripts"
    venv_scripts.mkdir(parents=True)
    # Create a tiny shim batch/exe? Use real Python via .venv/Scripts/python.exe copy/junction or cmd wrapper
    real_py = ROOT / ".venv" / "Scripts" / "python.exe"
    if not real_py.is_file():
        pytest.skip(".venv python.exe missing")

    # Point python.exe in tmp_path via hardlink + pyvenv.cfg so venvlauncher finds stdlib
    shim_py = venv_scripts / "python.exe"
    try:
        shim_py.hardlink_to(real_py)
    except OSError:
        pytest.skip("Unable to create python.exe hardlink in tmp_path")
    pyvenv_cfg = ROOT / ".venv" / "pyvenv.cfg"
    if pyvenv_cfg.is_file():
        (tmp_path / ".venv" / "pyvenv.cfg").write_text(
            pyvenv_cfg.read_text(encoding="utf-8"), encoding="utf-8"
        )

    # Copy minimal python echo scripts for orchestrator.py, ros2_online_race_node.py, run_sim_suite.py
    echo_script = "import json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    (tmp_path / "orchestrator.py").write_text(echo_script, encoding="utf-8")
    (tmp_path / "ros2_online_race_node.py").write_text(echo_script, encoding="utf-8")
    (tmp_path / "run_sim_suite.py").write_text(echo_script, encoding="utf-8")

    proc = subprocess.run(
        [
            "cmd",
            "/c",
            str(bat_copy),
            "competition",
            "--profiles",
            "bfmc_smart_city,carolo_cup",
            "--conf=0.35",
            "--out",
            r"C:\my logs\out.jsonl",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    forwarded = json.loads(proc.stdout.strip().splitlines()[-1])
    assert forwarded == [
        "competition",
        "--profiles",
        "bfmc_smart_city,carolo_cup",
        "--conf=0.35",
        "--out",
        r"C:\my logs\out.jsonl",
    ]

    proc_ros2 = subprocess.run(
        [
            "cmd",
            "/c",
            str(bat_copy),
            "ros2",
            "--mode=autodrive",
            "--autodrive-ns",
            "roboracer_1",
            "--record-telemetry",
            r"C:\ros logs\run.jsonl",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    assert proc_ros2.returncode == 0, proc_ros2.stderr
    assert json.loads(proc_ros2.stdout.strip().splitlines()[-1]) == [
        "--mode=autodrive",
        "--autodrive-ns",
        "roboracer_1",
        "--record-telemetry",
        r"C:\ros logs\run.jsonl",
    ]

    proc_bench = subprocess.run(
        ["cmd", "/c", str(bat_copy), "benchmark", "--frames=50"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    assert proc_bench.returncode == 0, proc_bench.stderr
    assert json.loads(proc_bench.stdout.strip().splitlines()[-1]) == ["benchmark", "--frames=50"]

    proc_suite = subprocess.run(
        ["cmd", "/c", str(bat_copy), "sim-suite", "--sim=benchmark", "--frames", "25"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    assert proc_suite.returncode == 0, proc_suite.stderr
    assert json.loads(proc_suite.stdout.strip().splitlines()[-1]) == [
        "--sim=benchmark",
        "--frames",
        "25",
    ]


def test_tier_s_f1tenth_and_arena_launch_commands(tmp_path):
    py = str(tmp_path / "python.exe")

    cmd_tier_s = launcher_gui.build_launch_command(
        "f1tenth",
        {
            "map": "Spielberg",
            "rivals": 2,
            "laps": 2,
            "max_speed": 11.5,
            "slam_racing": True,
            "race_profile": "championship",
            "controller": "sqp_mpcc_cpp",
            "icp_slam": True,
            "min_time_raceline": True,
            "ilc": True,
            "cbf": True,
        },
        python_exe=py,
        project_root=tmp_path,
    )
    assert cmd_tier_s == [
        py,
        str(tmp_path / "f1tenth_gym_runner.py"),
        "--map",
        "Spielberg",
        "--rivals",
        "2",
        "--laps",
        "2",
        "--max-speed",
        "11.5",
        "--slam-racing",
        "--race-profile",
        "championship",
        "--controller",
        "sqp_mpcc_cpp",
        "--icp-slam",
        "--min-time-raceline",
        "--ilc",
        "--cbf",
    ]

    # Arena flags omitted on "default", emitted on explicit isolated arenas
    for tab_id, arena in (("donkey", "donkey"), ("autodrive", "open_track"), ("ros2", "f1tenth")):
        cmd_def = launcher_gui.build_launch_command(tab_id, {"arena": "default"}, python_exe=py, project_root=tmp_path)
        assert "--arena" not in cmd_def
        cmd_ar = launcher_gui.build_launch_command(tab_id, {"arena": arena}, python_exe=py, project_root=tmp_path)
        assert cmd_ar[-2:] == ["--arena", arena]

    # New Tier S tools presets
    assert launcher_gui.build_launch_command("tools", {"action": "tier_s_bench"}, python_exe=py, project_root=tmp_path) == [
        py,
        str(tmp_path / "scripts" / "tier_s_benchmark.py"),
    ]
    assert launcher_gui.build_launch_command("tools", {"action": "build_cpp"}, python_exe=py, project_root=tmp_path) == [
        py,
        str(tmp_path / "cpp_core" / "build_native.py"),
    ]
    assert launcher_gui.build_launch_command("tools", {"action": "tier_s_tests"}, python_exe=py, project_root=tmp_path) == [
        py,
        "-m",
        "pytest",
        "tests/test_tier_s_stack.py",
        "tests/test_cpp_core_parity.py",
        "tests/test_all_arenas_isolation.py",
        "-v",
    ]

    # probe_environment exposes cpp_core_built cleanly
    env_empty = launcher_gui.probe_environment(tmp_path)
    assert env_empty["cpp_core_built"] is False
    cpp_dll = tmp_path / "cpp_core" / "build" / "rcsim_core.dll"
    cpp_dll.parent.mkdir(parents=True)
    cpp_dll.write_bytes(b"")
    env_built = launcher_gui.probe_environment(tmp_path)
    assert env_built["cpp_core_built"] is True
    assert env_built["cpp_core_path"] == str(cpp_dll)


def test_web_pit_wall_launcher_hooks_url_and_presets(tmp_path):
    import run_web

    py = str(tmp_path / "python.exe")

    # Default stays minimal and backward-compatible
    assert launcher_gui.build_launch_command("web", {}, python_exe=py, project_root=tmp_path) == [
        py,
        str(tmp_path / "run_web.py"),
        "--port",
        "8080",
    ]
    assert run_web.build_web_url(8080) == "http://127.0.0.1:8080/web/"

    # Non-default options emit CLI flags and matching query params
    cmd = launcher_gui.build_launch_command(
        "web",
        {
            "port": 8090,
            "auto_browser": False,
            "profile": "roboracer_f1tenth",
            "lab_tab": "analiz",
            "cpp_brain": False,
            "pure_sensor": False,
        },
        python_exe=py,
        project_root=tmp_path,
    )
    assert cmd == [
        py,
        str(tmp_path / "run_web.py"),
        "--port",
        "8090",
        "--no-browser",
        "--profile",
        "roboracer_f1tenth",
        "--lab-tab",
        "analiz",
        "--no-cpp",
        "--track-aware",
    ]

    parsed = run_web.parse_args(
        ["--port", "8090", "--no-browser", "--profile", "roboracer_f1tenth", "--lab-tab", "analiz", "--no-cpp", "--track-aware"]
    )
    assert parsed.port == 8090
    assert parsed.no_browser is True
    assert parsed.profile == "roboracer_f1tenth"
    assert parsed.lab_tab == "analiz"
    assert parsed.no_cpp is True
    assert parsed.track_aware is True

    url = run_web.build_web_url(
        parsed.port,
        profile=parsed.profile,
        cpp_brain=not parsed.no_cpp,
        pure_sensor=not parsed.track_aware,
        lab_tab=parsed.lab_tab,
    )
    assert url == "http://127.0.0.1:8090/web/?profile=roboracer_f1tenth&cpp=0&pure=0&tab=analiz"

    # Verify Tk _apply_web_preset behavior when display is available
    if launcher_gui.tk is None:
        return
    try:
        root = launcher_gui.tk.Tk()
    except Exception:
        return
    root.withdraw()
    app = launcher_gui.LauncherApp(root, project_root=ROOT, state_path=tmp_path / ".launcher_state.json")
    try:
        app._apply_web_preset("f1tenth_boxilqr")
        assert app._vars["web"]["profile"].get() == "roboracer_f1tenth"
        assert app._vars["web"]["cpp_brain"].get() is True
        assert app._vars["web"]["pure_sensor"].get() is False
        assert app._vars["web"]["lab_tab"].get() == "kontrol"

        app._apply_web_preset("f1tenth_pure")
        assert app._vars["web"]["profile"].get() == "roboracer_f1tenth"
        assert app._vars["web"]["cpp_brain"].get() is True
        assert app._vars["web"]["pure_sensor"].get() is True
        assert app._vars["web"]["lab_tab"].get() == "kontrol"

        app._apply_web_preset("bfmc_city")
        assert app._vars["web"]["profile"].get() == "bfmc_smart_city"
        assert app._vars["web"]["cpp_brain"].get() is True
        assert app._vars["web"]["pure_sensor"].get() is True
        assert app._vars["web"]["lab_tab"].get() == "analiz"
    finally:
        app.close()
