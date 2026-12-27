import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import launcher_gui
import orchestrator

ROOT = Path(orchestrator.BASE_DIR)


def test_core_modules_exist_on_disk_and_include_recent_modules():
    expected_modules = {
        "config",
        "asset_generator",
        "track_and_physics",
        "camera_3d_renderer",
        "perception_tracker",
        "fusion_and_controller",
        "core_racing_brain",
        "competition_env",
        "slam_mapper",
        "telemetry_recorder",
        "sim_to_real_harness",
        "headless_eval",
        "visual_eval_suite",
        "sim_hud",
        "run_sim_suite",
        "donkey_online_client",
        "autodrive_direct_bridge",
        "ros2_online_race_node",
        "f1tenth_gym_runner",
        "launcher_gui",
        "scripts.unseen_track_benchmark",
        "scripts.install_official_sims",
        "scripts.setup_autodrive",
    }
    assert expected_modules.issubset(set(orchestrator.CORE_MODULES))

    for mod_name in orchestrator.CORE_MODULES:
        mod_file = ROOT.joinpath(*mod_name.split(".")).with_suffix(".py")
        assert mod_file.is_file(), f"CORE_MODULES entry '{mod_name}' missing on disk: {mod_file}"


@pytest.mark.parametrize(
    ("args", "expected_tokens"),
    [
        (["--help"], ["doctor", "unseen-tracks", "sim-to-real", "full-verify"]),
        (["unseen-tracks", "--help"], ["--quick", "--seeds", "--max-sec", "--dt", "--record-dir", "--json"]),
        (["sim-to-real", "--help"], ["--quick", "--delay-sec", "--dropout-prob", "--noise-std", "--deadband-rad", "--no-slip-comp", "--json"]),
    ],
)
def test_orchestrator_cli_help_subcommands(args, expected_tokens):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "orchestrator.py"), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    for token in expected_tokens:
        assert token in proc.stdout


def test_orchestrator_doctor_json_cli():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "orchestrator.py"), "doctor", "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["errors"] == []
    core_imports = payload["checks"]["core_imports"]
    assert core_imports["ok"] is True
    assert core_imports["failed"] == {}
    assert set(orchestrator.CORE_MODULES).issubset(set(core_imports["modules"]))


def test_orchestrator_unseen_tracks_and_sim_to_real_json_wiring(monkeypatch, tmp_path, capsys):
    import scripts.unseen_track_benchmark as unseen_mod
    import sim_to_real_harness as s2r_mod

    seen_trials = []

    def fake_unseen_trial(seed, max_sim_sec=45.0, dt=0.02, record_path=None):
        seen_trials.append((seed, max_sim_sec, dt, record_path))
        return {
            "seed": seed,
            "ok": True,
            "laps_completed": 1,
            "collisions": 0,
            "avg_speed_mps": 4.5,
            "steer_rms_rate_deg_s": 22.0,
            "sim_time_sec": max_sim_sec,
            "track_length_m": 70.0,
        }

    def fake_s2r_stress(**kwargs):
        return {
            "ok": True,
            "collisions": 0,
            "laps_completed": 1,
            "avg_speed_mps": 3.8,
            "steer_rms_rate_deg_s": 40.0,
            "sim_time_sec": kwargs.get("sim_sec", 20.0),
        }

    monkeypatch.setattr(unseen_mod, "run_unseen_track_trial", fake_unseen_trial)
    monkeypatch.setattr(s2r_mod, "run_sim_to_real_stress_test", fake_s2r_stress)

    unseen_out = tmp_path / "unseen.json"
    rc_unseen = orchestrator.main(
        ["unseen-tracks", "--quick", "--json", "--json-out", str(unseen_out)]
    )
    assert rc_unseen == 0
    unseen_payload = json.loads(capsys.readouterr().out)
    assert unseen_payload["ok"] is True
    assert unseen_payload["quick"] is True
    assert unseen_payload["seeds"] == [unseen_mod.DEFAULT_SEEDS[0]]
    assert unseen_out.is_file()
    assert seen_trials == [(unseen_mod.DEFAULT_SEEDS[0], 25.0, 0.02, None)]

    s2r_out = tmp_path / "sim_to_real.json"
    rc_s2r = orchestrator.main(
        ["sim-to-real", "--quick", "--json", "--json-out", str(s2r_out)]
    )
    assert rc_s2r == 0
    s2r_payload = json.loads(capsys.readouterr().out)
    assert s2r_payload["ok"] is True
    assert s2r_payload["quick"] is True
    assert s2r_payload["component_checks"]["ok"] is True
    assert s2r_payload["stress_test"]["collisions"] == 0
    assert s2r_out.is_file()

    # Verify non-zero exit code when stress test reports failure
    monkeypatch.setattr(
        s2r_mod,
        "run_sim_to_real_stress_test",
        lambda **_kw: {"ok": False, "collisions": 1, "laps_completed": 0},
    )
    rc_fail = orchestrator.main(["sim-to-real", "--json"])
    assert rc_fail == 1
    fail_payload = json.loads(capsys.readouterr().out)
    assert fail_payload["ok"] is False


def test_launcher_gui_tools_presets_and_slam_racing_options(tmp_path):
    py = str(tmp_path / "python.exe")

    original_seven = {
        "doctor",
        "test",
        "full_verify",
        "competition",
        "eval",
        "visual_eval",
        "install_sims",
    }
    expected_new = {"unseen_tracks", "sim_to_real"}
    preset_ids = [item[0] for item in launcher_gui.TOOLS_PRESETS]

    assert original_seven.issubset(set(launcher_gui.TOOLS_ACTIONS.keys()))
    assert expected_new.issubset(set(launcher_gui.TOOLS_ACTIONS.keys()))
    assert set(preset_ids) == set(launcher_gui.TOOLS_ACTIONS.keys())

    assert launcher_gui.build_launch_command(
        "tools", {"action": "unseen_tracks"}, python_exe=py, project_root=tmp_path
    ) == [py, str(tmp_path / "orchestrator.py"), "unseen-tracks", "--quick"]

    assert launcher_gui.build_launch_command(
        "tools", {"action": "sim_to_real"}, python_exe=py, project_root=tmp_path
    ) == [py, str(tmp_path / "orchestrator.py"), "sim-to-real"]

    # F1TENTH --slam-racing defaults to False and only appears when enabled
    cmd_f1_default = launcher_gui.build_launch_command(
        "f1tenth", {}, python_exe=py, project_root=tmp_path
    )
    assert "--slam-racing" not in cmd_f1_default

    cmd_f1_slam = launcher_gui.build_launch_command(
        "f1tenth", {"slam_racing": True, "headless": True}, python_exe=py, project_root=tmp_path
    )
    assert cmd_f1_slam == [
        py,
        str(tmp_path / "f1tenth_gym_runner.py"),
        "--map",
        "Spielberg",
        "--rivals",
        "1",
        "--laps",
        "2",
        "--max-speed",
        "6.5",
        "--headless",
        "--slam-racing",
    ]

    # GUI defaults keep strict_sensor_only False and omit optional telemetry path unless specified
    cmd_gui_default = launcher_gui.build_launch_command(
        "gui", {}, python_exe=py, project_root=tmp_path
    )
    assert "--strict-sensor-only" not in cmd_gui_default
    assert "--record-telemetry" not in cmd_gui_default

    cmd_gui_opts = launcher_gui.build_launch_command(
        "gui",
        {"strict_sensor_only": True, "record_telemetry": "logs/run.jsonl"},
        python_exe=py,
        project_root=tmp_path,
    )
    assert "--strict-sensor-only" in cmd_gui_opts
    assert "--record-telemetry" in cmd_gui_opts
    assert "logs/run.jsonl" in cmd_gui_opts


def test_windows_launchers_parity_with_orchestrator():
    ps1_text = (ROOT / "run_windows.ps1").read_text(encoding="utf-8")
    bat_text = (ROOT / "run_windows.bat").read_text(encoding="utf-8")

    orchestrator_cmds = (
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
    )

    ps1_dispatch = re.search(r"\$_\s+-in\s+@\(([^)]+)\)", ps1_text)
    bat_dispatch = re.search(r"for %%C in \(([^)]+)\) do", bat_text)
    assert ps1_dispatch is not None
    assert bat_dispatch is not None

    ps1_dispatched = set(re.findall(r'"([^"]+)"', ps1_dispatch.group(1)))
    bat_dispatched = set(bat_dispatch.group(1).split())
    assert ps1_dispatched == set(orchestrator_cmds)
    assert bat_dispatched == set(orchestrator_cmds)

    for cmd in orchestrator_cmds:
        assert cmd in ps1_text, f"{cmd} missing from run_windows.ps1"
        assert cmd in bat_text, f"{cmd} missing from run_windows.bat"

    if sys.platform == "win32":
        bat_help = subprocess.run(
            ["cmd", "/c", str(ROOT / "run_windows.bat"), "help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        assert bat_help.returncode == 0
        assert "unseen-tracks" in bat_help.stdout
        assert "sim-to-real" in bat_help.stdout
