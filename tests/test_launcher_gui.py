import json
import os
import sys
from pathlib import Path

import pytest

import launcher_gui
import orchestrator


def test_build_launch_command_web(tmp_path):
    py = str(tmp_path / "python.exe")

    cmd_default = launcher_gui.build_launch_command("web", {}, python_exe=py, project_root=tmp_path)
    assert cmd_default == [py, str(tmp_path / "run_web.py"), "--port", "8080"]

    cmd_headless_browser = launcher_gui.build_launch_command(
        "web",
        {"port": 9000, "auto_browser": False},
        python_exe=py,
        project_root=tmp_path,
    )
    assert cmd_headless_browser == [
        py,
        str(tmp_path / "run_web.py"),
        "--port",
        "9000",
        "--no-browser",
    ]


def test_build_launch_command_donkey_local_and_remote(tmp_path):
    py = str(tmp_path / "python.exe")

    cmd_local = launcher_gui.build_launch_command(
        "donkey",
        {
            "remote_mode": False,
            "host": "127.0.0.1",
            "port": 9091,
            "scene": "roboracingleague_1",
            "car_name": "TR_Autonomous_YOLO11n",
            "max_speed": 6.5,
            "steering_sign": "auto",
            "show_hud": True,
            "no_viewer": False,
        },
        python_exe=py,
        project_root=tmp_path,
    )
    assert cmd_local == [
        py,
        str(tmp_path / "donkey_online_client.py"),
        "--host",
        "127.0.0.1",
        "--port",
        "9091",
        "--scene",
        "roboracingleague_1",
        "--car-name",
        "TR_Autonomous_YOLO11n",
        "--max-speed",
        "6.5",
        "--steering-sign",
        "auto",
        "--show-hud",
    ]
    assert "--no-auto-launch" not in cmd_local
    assert "--no-viewer" not in cmd_local

    cmd_remote = launcher_gui.build_launch_command(
        "donkey",
        {
            "remote_mode": True,
            "host": "192.168.1.44",
            "port": 9092,
            "scene": "waveshare",
            "car_name": "TR_Racer",
            "max_speed": 7.0,
            "steering_sign": "unity",
            "show_hud": False,
            "no_viewer": True,
        },
        python_exe=py,
        project_root=tmp_path,
    )
    assert cmd_remote == [
        py,
        str(tmp_path / "donkey_online_client.py"),
        "--host",
        "192.168.1.44",
        "--port",
        "9092",
        "--scene",
        "waveshare",
        "--car-name",
        "TR_Racer",
        "--max-speed",
        "7",
        "--steering-sign",
        "unity",
        "--no-viewer",
        "--no-auto-launch",
    ]
    assert "--show-hud" not in cmd_remote


def test_build_launch_command_autodrive_server_and_client(tmp_path):
    py = str(tmp_path / "python.exe")

    cmd_server = launcher_gui.build_launch_command(
        "autodrive",
        {
            "mode": "server",
            "host": "127.0.0.1",
            "port": 4567,
            "variant": "compete",
            "compute_hz": 30.0,
            "launch_sim": True,
            "show_hud": True,
            "headless_sim": True,
        },
        python_exe=py,
        project_root=tmp_path,
    )
    assert cmd_server == [
        py,
        str(tmp_path / "autodrive_direct_bridge.py"),
        "--mode",
        "server",
        "--host",
        "127.0.0.1",
        "--port",
        "4567",
        "--variant",
        "compete",
        "--compute-hz",
        "30",
        "--launch-sim",
        "--show-hud",
        "--headless-sim",
    ]

    cmd_client = launcher_gui.build_launch_command(
        "autodrive",
        {
            "mode": "client",
            "host": "10.0.0.12",
            "port": 4568,
            "variant": "practice",
            "compute_hz": 40.5,
            "launch_sim": True,
            "show_hud": False,
            "headless_sim": True,
        },
        python_exe=py,
        project_root=tmp_path,
    )
    assert cmd_client == [
        py,
        str(tmp_path / "autodrive_direct_bridge.py"),
        "--mode",
        "client",
        "--host",
        "10.0.0.12",
        "--port",
        "4568",
        "--variant",
        "practice",
        "--compute-hz",
        "40.5",
    ]
    assert "--launch-sim" not in cmd_client
    assert "--headless-sim" not in cmd_client
    assert "--show-hud" not in cmd_client


def test_build_launch_command_f1tenth_and_gui(tmp_path):
    py = str(tmp_path / "python.exe")

    cmd_f1 = launcher_gui.build_launch_command(
        "f1tenth",
        {
            "map": "Monza",
            "rivals": 2,
            "laps": 3,
            "max_speed": 7.25,
            "headless": True,
        },
        python_exe=py,
        project_root=tmp_path,
    )
    assert cmd_f1 == [
        py,
        str(tmp_path / "f1tenth_gym_runner.py"),
        "--map",
        "Monza",
        "--rivals",
        "2",
        "--laps",
        "3",
        "--max-speed",
        "7.25",
        "--headless",
    ]

    cmd_gui = launcher_gui.build_launch_command(
        "gui",
        {
            "profile": "roboracer_f1tenth",
            "realism": "ideal",
            "conf": 0.4,
            "pure_onnx": True,
            "serial_port": "COM3",
        },
        python_exe=py,
        project_root=tmp_path,
    )
    assert cmd_gui == [
        py,
        str(tmp_path / "main.py"),
        "--profile",
        "roboracer_f1tenth",
        "--realism",
        "ideal",
        "--conf",
        "0.40",
        "--pure-onnx",
        "--serial-port",
        "COM3",
    ]

    cmd_gui_plain = launcher_gui.build_launch_command(
        "gui",
        {"serial_port": None, "pure_onnx": False},
        python_exe=py,
        project_root=tmp_path,
    )
    assert "--pure-onnx" not in cmd_gui_plain
    assert "--serial-port" not in cmd_gui_plain


def test_build_launch_command_tools_and_errors(tmp_path):
    py = str(tmp_path / "python.exe")
    expected = {
        "doctor": [py, str(tmp_path / "orchestrator.py"), "doctor"],
        "test": [py, "-m", "pytest", "-v"],
        "full_verify": [py, str(tmp_path / "orchestrator.py"), "full-verify", "--quick"],
        "competition": [py, str(tmp_path / "orchestrator.py"), "competition", "--quick", "--use-onnx"],
        "eval": [py, str(tmp_path / "orchestrator.py"), "eval", "--quick"],
        "visual_eval": [py, str(tmp_path / "orchestrator.py"), "visual-eval", "--quick"],
        "install_sims": [py, str(tmp_path / "scripts" / "install_official_sims.py"), "--all"],
    }
    for action, exp_argv in expected.items():
        assert launcher_gui.build_launch_command("tools", {"action": action}, python_exe=py, project_root=tmp_path) == exp_argv

    with pytest.raises(ValueError):
        launcher_gui.build_launch_command("unknown_tab", {}, python_exe=py, project_root=tmp_path)

    with pytest.raises(ValueError):
        launcher_gui.build_launch_command("tools", {"action": "nonexistent"}, python_exe=py, project_root=tmp_path)


def test_format_command_preview_handles_spaces():
    argv = [
        r"C:\Program Files\Python310\python.exe",
        r"C:\Users\Test User\rc_autonomous_sim\run_web.py",
        "--port",
        "8080",
    ]
    preview = launcher_gui.format_command_preview(argv)
    quote = '"' if os.name == "nt" else "'"
    assert f"{quote}{argv[0]}{quote}" in preview
    assert f"{quote}{argv[1]}{quote}" in preview
    assert preview.endswith("--port 8080")
    assert launcher_gui.format_command_preview([]) == ""


def test_resolve_venv_python_and_probe_environment(tmp_path):
    # Empty directory falls back to sys.executable
    assert launcher_gui.resolve_venv_python(tmp_path) == sys.executable

    # Create mock simulator structure inside tmp_path
    if sys.platform == "win32":
        venv_py = tmp_path / ".venv" / "Scripts" / "python.exe"
    else:
        venv_py = tmp_path / ".venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("", encoding="utf-8")
    assert launcher_gui.resolve_venv_python(tmp_path) == str(venv_py)

    ad_dir = tmp_path / "AutoDRIVESimWin" / "practice" / "autodrive_simulator"
    ad_dir.mkdir(parents=True)
    (ad_dir / "UnityCrashHandler64.exe").write_text("", encoding="utf-8")
    ad_exe = ad_dir / "AutoDRIVE Simulator.exe"
    ad_exe.write_text("", encoding="utf-8")

    dk_exe = tmp_path / "DonkeySimWin" / "DonkeySimWin" / "donkey_sim.exe"
    dk_exe.parent.mkdir(parents=True)
    dk_exe.write_text("", encoding="utf-8")

    mock_env = launcher_gui.probe_environment(tmp_path)
    assert mock_env["venv_python_exists"] is True
    assert mock_env["donkey_sim_exe"] is True
    assert mock_env["autodrive_sim_exe"] is True
    assert mock_env["autodrive_sim_exe_path"] == str(ad_exe)
    assert mock_env["detector_onnx"] is False
    assert mock_env["classifier_onnx"] is False

    # Real repo probe
    repo_env = launcher_gui.probe_environment(launcher_gui.PROJECT_ROOT)
    expected_keys = {
        "project_root",
        "venv_python",
        "venv_python_exists",
        "detector_onnx",
        "detector_onnx_path",
        "classifier_onnx",
        "classifier_onnx_path",
        "donkey_sim_exe",
        "donkey_sim_exe_path",
        "autodrive_sim_exe",
        "autodrive_sim_exe_path",
        "f1tenth_installed",
        "cuda_available",
        "onnx_providers",
    }
    assert expected_keys.issubset(repo_env.keys())
    expected_venv_exists = launcher_gui._venv_python_candidate(launcher_gui.PROJECT_ROOT).is_file()
    assert repo_env["venv_python_exists"] is expected_venv_exists
    assert os.path.isfile(repo_env["venv_python"])
    assert repo_env["detector_onnx"] is True
    assert repo_env["classifier_onnx"] is True
    assert isinstance(repo_env["f1tenth_installed"], bool)
    assert isinstance(repo_env["cuda_available"], bool)
    json.dumps(repo_env)


def test_launcher_state_roundtrip_and_invalid_files(tmp_path):
    state_file = tmp_path / ".launcher_state.json"

    assert launcher_gui.load_launcher_state(state_file) == {}

    payload = {
        "active_tab": "donkey",
        "donkey_remote_host": "10.20.30.40",
        "tabs": {"gui": {"profile": "bfmc_smart_city", "note": "Türkçe şğüöçıİ"}},
    }
    launcher_gui.save_launcher_state(payload, state_file)
    assert launcher_gui.load_launcher_state(state_file) == payload

    state_file.write_text("{corrupt-json", encoding="utf-8")
    assert launcher_gui.load_launcher_state(state_file) == {}

    state_file.write_text("[1, 2, 3]", encoding="utf-8")
    assert launcher_gui.load_launcher_state(state_file) == {}


def test_repo_entrypoint_wiring():
    root = Path(launcher_gui.PROJECT_ROOT)

    assert orchestrator.LAUNCH_TARGETS.get("launcher") == "launcher_gui.py"

    bat_launcher = (root / "START_LAUNCHER.bat").read_text(encoding="utf-8")
    assert "launcher_gui.py" in bat_launcher
    assert "pythonw.exe" in bat_launcher

    ps1_text = (root / "run_windows.ps1").read_text(encoding="utf-8")
    assert '"launcher"' in ps1_text
    assert "launcher_gui.py" in ps1_text

    bat_runner = (root / "run_windows.bat").read_text(encoding="utf-8")
    assert '"launcher"' in bat_runner
    assert "launcher_gui.py" in bat_runner

    gitignore = (root / ".gitignore").read_text(encoding="utf-8")
    assert ".launcher_state.json" in gitignore
