import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from headless_eval import compare_against_baseline, run_headless_evaluation
import orchestrator
from telemetry_recorder import (
    TelemetryRecorder,
    detect_telemetry_anomalies,
    generate_html_report,
    load_telemetry_log,
    main as telemetry_main,
    summarize_telemetry_log,
)

ROOT = Path(orchestrator.BASE_DIR)


def test_web_and_python_schema_normalization_roundtrip(tmp_path: Path):
    web_log = tmp_path / "web_telemetry.jsonl"
    web_records = [
        {
            "t": 0.0,
            "x": 3.5,
            "y": 2.2,
            "heading": 0.0,
            "speed": 2.0,
            "steer": 0.0,
            "targetSpeed": 3.0,
            "minFront": 4.8,
            "status": "CRUISE",
        },
        {
            "t": 0.1,
            "x": 3.7,
            "y": 2.22,
            "heading": 0.05,
            "speed": 3.2,
            "steer": math.radians(4.0),
            "targetSpeed": 3.5,
            "minFront": 3.1,
            "status": "CORNER",
        },
        {
            "t": 0.2,
            "x": 4.0,
            "y": 2.28,
            "heading": 0.08,
            "speed": 3.8,
            "steer": math.radians(4.0),
            "targetSpeed": 4.0,
            "minFront": 2.6,
            "status": "OK",
        },
    ]
    web_log.write_text(
        "\n".join(json.dumps(r) for r in web_records) + "\n", encoding="utf-8"
    )

    loaded = load_telemetry_log(web_log)
    assert len(loaded) == 3
    for rec in loaded:
        for key in (
            "t_sec",
            "x",
            "y",
            "heading_rad",
            "speed_mps",
            "steer_rad",
            "target_speed_mps",
            "min_front_dist_m",
            "status",
        ):
            assert key in rec

    summary_from_loaded = summarize_telemetry_log(loaded)
    summary_from_raw_web = summarize_telemetry_log(web_records)
    assert summary_from_loaded == summary_from_raw_web
    assert summary_from_loaded["count"] == 3
    assert summary_from_loaded["duration_sec"] == pytest.approx(0.2, abs=1e-9)
    assert summary_from_loaded["avg_speed_mps"] == pytest.approx(3.0, abs=1e-9)
    assert summary_from_loaded["max_speed_mps"] == pytest.approx(3.8, abs=1e-9)
    assert summary_from_loaded["min_front_dist_m"] == pytest.approx(2.6, abs=1e-9)
    assert summary_from_loaded["steer_rms_rate_deg_s"] > 0.0

    # Mixed Python + Web records summarize seamlessly without KeyError
    py_log = tmp_path / "py_telemetry.jsonl"
    with TelemetryRecorder(py_log) as rec:
        rec.record(0.0, 1.0, 2.0, 0.0, 2.0, 0.0, 3.0, 4.0, "OK")
        rec.record(0.1, 1.2, 2.0, 0.0, 3.0, 0.05, 3.0, 3.5, "OK")
    mixed = load_telemetry_log(py_log) + web_records
    mixed_summary = summarize_telemetry_log(mixed)
    assert mixed_summary["count"] == 5


def test_detect_telemetry_anomalies_and_html_report_cli(tmp_path: Path, capsys):
    bad_records = [
        {
            "t": 0.0,
            "x": 0.0,
            "y": 0.0,
            "heading": 0.0,
            "speed": 0.0,
            "steer": 0.0,
            "targetSpeed": 2.0,
            "minFront": 3.0,
            "status": "START",
        },
        {
            "t": 0.1,
            "x": 0.0,
            "y": 0.0,
            "heading": 0.0,
            "speed": 0.05,
            "steer": 0.45,
            "targetSpeed": 2.0,
            "minFront": 0.20,
            "status": "SPIKE+NEAR",
        },
        {
            "t": 0.4,
            "x": 0.0,
            "y": 0.0,
            "heading": 0.0,
            "speed": 0.0,
            "steer": 0.45,
            "targetSpeed": 2.0,
            "minFront": 0.05,
            "status": "STALL+COL",
        },
        {
            "t": 0.3,
            "x": float("nan"),
            "y": 0.0,
            "heading": 0.0,
            "speed": 1.0,
            "steer": 0.0,
            "targetSpeed": 2.0,
            "minFront": 2.0,
            "status": "REGRESS+NAN",
        },
    ]

    report = detect_telemetry_anomalies(bad_records)
    assert report["ok"] is False
    assert report["has_anomalies"] is True
    assert report["counts"]["steer_rate_spike"] >= 1
    assert report["counts"]["speed_stall"] >= 1
    assert report["counts"]["collision_dip"] >= 1
    assert report["counts"]["timestamp_gap"] >= 1
    assert report["counts"]["timestamp_regression"] >= 1
    assert report["counts"]["non_finite"] >= 1

    jsonl_path = tmp_path / "anomalies.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in bad_records) + "\n", encoding="utf-8"
    )
    html_out = tmp_path / "report.html"
    written = generate_html_report(jsonl_path, html_out)
    assert Path(written).is_file()
    html_text = html_out.read_text(encoding="utf-8")
    assert "<canvas" in html_text
    assert "trajCanvas" in html_text
    assert "tsCanvas" in html_text
    assert "Anomaly Summary" in html_text
    assert "steer_rate_spike" in html_text
    assert "https://cdn." not in html_text

    # CLI --html + --json + --fail-on-anomaly returns exit code 1 on anomalies
    rc = telemetry_main(
        [str(jsonl_path), "--html", str(tmp_path / "cli_report.html"), "--json", "--fail-on-anomaly"]
    )
    assert rc == 1
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["anomalies"]["anomaly_count"] > 0
    assert (tmp_path / "cli_report.html").is_file()


@pytest.mark.slow
def test_bev_white_line_stop_sign_zero_violation_and_telemetry_dir(tmp_path: Path):
    for realism_mode in ("ideal", "realistic"):
        report = run_headless_evaluation(
            max_seconds=45.0,
            dt=0.025,
            target_laps=1,
            with_obstacles=True,
            with_camera=True,
            white_line_mode=True,
            realism=realism_mode,
            record_telemetry_dir=str(tmp_path / realism_mode),
        )

        assert report["finished"] is True
        assert report["laps_completed"] >= 1
        assert report["collisions"] == 0
        assert report["violations"].get("STOP_SIGN_VIOLATION", 0) == 0
        assert report["bonuses"].get("STOP_SIGN_COMPLIANT", 0) >= 1
        assert report["steer_rms_rate_deg_s"] >= 0.0
        assert "telemetry_path" in report
        tel_file = Path(report["telemetry_path"])
        assert tel_file.is_file()
        recs = load_telemetry_log(tel_file)
        assert len(recs) == report["steps"]


def test_compare_against_baseline_detects_regressions():
    baseline = {
        "finished": True,
        "laps_completed": 1,
        "collisions": 0,
        "best_lap_sec": 12.0,
        "average_speed_mps": 4.2,
        "steer_rms_rate_deg_s": 25.0,
        "competition_score": 100.0,
    }
    clean = dict(baseline, best_lap_sec=11.8, average_speed_mps=4.3)
    ok_cmp = compare_against_baseline(clean, baseline)
    assert ok_cmp["ok"] is True
    assert ok_cmp["regressions"] == []

    regressed = dict(
        baseline,
        collisions=1,
        best_lap_sec=16.5,
        average_speed_mps=2.5,
        steer_rms_rate_deg_s=75.0,
        competition_score=70.0,
    )
    bad_cmp = compare_against_baseline(regressed, baseline)
    assert bad_cmp["ok"] is False
    assert len(bad_cmp["regressions"]) >= 4


@pytest.mark.slow
def test_orchestrator_eval_realistic_json_cli():
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "orchestrator.py"),
            "eval",
            "--quick",
            "--realism",
            "realistic",
            "--json",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["realism"] == "realistic"
    assert len(payload["scenarios"]) == 5
    for name, sc in payload["scenarios"].items():
        assert sc["realism_mode"] == "realistic"
        assert "steer_rms_rate_deg_s" in sc
        assert sc["ok"] is True, f"{name} failed: {sc}"
        assert sc["collisions"] == 0
