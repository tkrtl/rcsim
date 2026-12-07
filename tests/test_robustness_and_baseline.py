import json
import subprocess
import sys
from pathlib import Path

import pytest

import orchestrator
from headless_eval import compare_against_baseline
from scripts import robustness_matrix

REPO_ROOT = Path(orchestrator.BASE_DIR)


def test_baseline_json_exists_valid_and_passes_compare():
    baseline_path = REPO_ROOT / "benchmarks" / "baseline.json"
    assert baseline_path.is_file(), "benchmarks/baseline.json must exist"

    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    scenarios = data.get("scenarios")
    assert isinstance(scenarios, dict)

    expected_scenarios = {
        "empty_fusion",
        "obstacle_fusion",
        "empty_core",
        "obstacle_core",
        "bev_white_line",
    }
    assert expected_scenarios.issubset(set(scenarios.keys()))

    for name in expected_scenarios:
        sc = scenarios[name]
        assert sc["finished"] is True, f"{name} did not finish in baseline"
        assert int(sc["collisions"]) == 0, f"{name} has collisions in baseline"
        assert int(sc["laps_completed"]) >= 1

    assert float(scenarios["bev_white_line"]["competition_score"]) >= 100.0
    assert scenarios["bev_white_line"]["grade"] == "A"

    cmp_res = compare_against_baseline({"scenarios": scenarios}, data)
    assert cmp_res["ok"] is True
    assert cmp_res["regressions"] == []


def test_dockerfiles_copy_modular_packages():
    required_dirs = ("control_modules/", "hardware/", "perception_modules/")
    for df_name in ("Dockerfile", "Dockerfile.autodrive"):
        text = (REPO_ROOT / df_name).read_text(encoding="utf-8")
        for mod_dir in required_dirs:
            assert f"COPY {mod_dir} /home/autodrive_devkit/{mod_dir}" in text, (
                f"{df_name} missing COPY for {mod_dir}"
            )
        assert "opencv-python-headless" in text
        non_comment = [
            ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")
        ]
        assert not any(".bashrc" in ln for ln in non_comment)


@pytest.mark.parametrize(
    ("args", "expected_tokens"),
    [
        (["robustness", "--help"], ["--quick", "--lighting", "--mu", "--brains", "--html", "--json"]),
        (["f1tenth-bench", "--help"], ["--maps", "--quick", "--max-speed", "--seed", "--tune", "--json"]),
        (["eval", "--help"], ["--quick", "--baseline", "--save-baseline", "--json"]),
    ],
)
def test_orchestrator_new_subcommands_help(args, expected_tokens):
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "orchestrator.py"), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    for tok in expected_tokens:
        assert tok in proc.stdout


def test_orchestrator_eval_save_baseline_and_default_lookup(monkeypatch, tmp_path):
    fake_reports = {
        "empty_fusion": {
            "finished": True,
            "laps_completed": 1,
            "collisions": 0,
            "wall_collisions": 0,
            "obstacle_collisions": 0,
            "best_lap_sec": 12.5,
            "average_speed_mps": 4.2,
            "steer_rms_rate_deg_s": 25.0,
            "competition_score": 100.0,
            "grade": "A",
        },
        "obstacle_fusion": {
            "finished": True,
            "laps_completed": 1,
            "collisions": 0,
            "wall_collisions": 0,
            "obstacle_collisions": 0,
            "best_lap_sec": 15.8,
            "average_speed_mps": 3.4,
            "steer_rms_rate_deg_s": 58.0,
            "competition_score": 100.0,
            "grade": "A",
        },
        "empty_core": {
            "finished": True,
            "laps_completed": 1,
            "collisions": 0,
            "wall_collisions": 0,
            "obstacle_collisions": 0,
            "best_lap_sec": 11.5,
            "average_speed_mps": 4.5,
            "steer_rms_rate_deg_s": 14.0,
            "competition_score": 100.0,
            "grade": "A",
        },
        "obstacle_core": {
            "finished": True,
            "laps_completed": 1,
            "collisions": 0,
            "wall_collisions": 0,
            "obstacle_collisions": 0,
            "best_lap_sec": 14.7,
            "average_speed_mps": 3.8,
            "steer_rms_rate_deg_s": 65.0,
            "competition_score": 100.0,
            "grade": "A",
        },
        "bev_white_line": {
            "finished": True,
            "laps_completed": 1,
            "collisions": 0,
            "wall_collisions": 0,
            "obstacle_collisions": 0,
            "best_lap_sec": 30.2,
            "average_speed_mps": 1.8,
            "steer_rms_rate_deg_s": 53.0,
            "competition_score": 110.0,
            "grade": "A",
        },
    }

    def fake_run_headless(**kwargs):
        brain = kwargs.get("brain_type", "fusion")
        obs = bool(kwargs.get("with_obstacles", False))
        wlm = bool(kwargs.get("white_line_mode", False))
        if wlm:
            return dict(fake_reports["bev_white_line"])
        if brain == "fusion":
            return dict(fake_reports["obstacle_fusion" if obs else "empty_fusion"])
        return dict(fake_reports["obstacle_core" if obs else "empty_core"])

    import headless_eval

    monkeypatch.setattr(headless_eval, "run_headless_evaluation", fake_run_headless)

    saved_path = tmp_path / "nested" / "baseline.json"
    save_res = orchestrator.run_eval_suite(quick=True, save_baseline=str(saved_path))
    assert save_res["ok"] is True
    assert saved_path.is_file()

    cmp_res = orchestrator.run_eval_suite(quick=True, baseline=str(saved_path))
    assert cmp_res["ok"] is True
    assert cmp_res["baseline_comparison"]["ok"] is True

    assert Path(orchestrator._resolve_baseline_path("default")) == (
        REPO_ROOT / "benchmarks" / "baseline.json"
    )


def test_robustness_matrix_schema_and_html_with_mocked_eval(monkeypatch, tmp_path, capsys):
    seen_calls = []

    def fake_eval(**kwargs):
        cfg = kwargs["cfg"]
        seen_calls.append(
            (
                kwargs["brain_type"],
                cfg["realism"]["lighting_preset"],
                cfg["realism"]["tire_grip_mu"],
                kwargs["realism"],
            )
        )
        return {
            "finished": True,
            "laps_completed": 1,
            "best_lap_sec": 13.4,
            "average_speed_mps": 4.1,
            "collisions": 0,
            "wall_collisions": 0,
            "obstacle_collisions": 0,
            "competition_score": 100.0,
            "grade": "A",
            "steer_rms_rate_deg_s": 18.0,
        }

    monkeypatch.setattr(robustness_matrix, "run_headless_evaluation", fake_eval)

    html_out = tmp_path / "robustness_report.html"
    rc = robustness_matrix.main(["--quick", "--json", "--html", str(html_out)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["ok"] is True
    assert payload["quick"] is True
    assert payload["lighting_presets"] == list(robustness_matrix.LIGHTING_PRESETS)
    assert len(payload["cells"]) == 8
    assert {c["lighting_preset"] for c in payload["cells"]} == set(robustness_matrix.LIGHTING_PRESETS)
    assert all(r == "realistic" for (_, _, _, r) in seen_calls)

    assert html_out.is_file()
    html_text = html_out.read_text(encoding="utf-8")
    assert "Domain Randomization Robustness Matrix" in html_text
    assert "daylight_hall" in html_text
    assert "fog" in html_text
    assert "https://" not in html_text


@pytest.mark.slow
def test_robustness_matrix_quick_live_cli_json_and_html(tmp_path):
    html_out = tmp_path / "live_robustness.html"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "robustness_matrix.py"),
            "--quick",
            "--json",
            "--html",
            str(html_out),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["quick"] is True
    assert payload["summary"]["total_cells"] == 8
    assert payload["summary"]["passed_cells"] == 8
    assert payload["summary"]["total_collisions"] == 0

    presets_seen = {c["lighting_preset"] for c in payload["cells"]}
    assert presets_seen == {"daylight_hall", "glare", "dim_indoor", "fog"}
    for cell in payload["cells"]:
        for key in (
            "collisions",
            "laps_completed",
            "best_lap_sec",
            "average_speed_mps",
            "competition_score",
            "grade",
            "ok",
        ):
            assert key in cell
        assert cell["collisions"] == 0
        assert cell["laps_completed"] >= 1
        assert cell["ok"] is True

    assert html_out.is_file()
    html_text = html_out.read_text(encoding="utf-8")
    assert "<table class=\"heatmap\">" in html_text
    for lp in ("daylight_hall", "glare", "dim_indoor", "fog"):
        assert lp in html_text
