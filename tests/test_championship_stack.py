import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import f1tenth_gym_runner
import orchestrator
from control_modules import DynamicTireLookupTable


def test_linear_dynamic_tire_lut_accuracy_symmetry_and_caching():
    lut = DynamicTireLookupTable(tire_model="linear")
    lut_cached = DynamicTireLookupTable(tire_model="linear")
    assert lut.v_grid is lut_cached.v_grid

    Cf_tot = lut.mu * lut.C_Sf * lut.F_zf
    Cr_tot = lut.mu * lut.C_Sr * lut.F_zr
    k_us = (lut.m / lut.L) * (lut.lr / Cf_tot - lut.lf / Cr_tot)

    for vx in (4.86, 7.0, 10.0):
        ay_pk = lut.max_lat_accel(vx)
        assert ay_pk == pytest.approx(lut.mu * lut.g, abs=0.25)

        steers = [lut.lookup_steer(vx, ay) for ay in (0.0, 2.0, 5.0, 8.0)]
        assert steers[0] == pytest.approx(0.0, abs=1e-9)
        for idx in range(len(steers) - 1):
            assert steers[idx + 1] > steers[idx]

        # Exact analytical linear bicycle steady-state check at ay = 5.0 m/s^2
        ay_q = 5.0
        expected_delta = ay_q * (lut.L + k_us * vx * vx) / (vx * vx)
        expected_beta = (lut.lr * ay_q) / (vx * vx) - (lut.m * ay_q * lut.lf) / (lut.L * Cr_tot)
        assert lut.lookup_steer(vx, ay_q) == pytest.approx(expected_delta, abs=1e-4)
        assert lut.lookup_sideslip(vx, ay_q) == pytest.approx(expected_beta, abs=1e-4)

        # Odd symmetry
        assert lut.lookup_steer(vx, -ay_q) == pytest.approx(-expected_delta, abs=1e-4)
        assert lut.lookup_sideslip(vx, -ay_q) == pytest.approx(-expected_beta, abs=1e-4)


def test_f1tenth_championship_and_orchestrator_cli_wiring(monkeypatch):
    captured = {}

    def _fake_run(**kwargs):
        captured.update(kwargs)
        return {
            "ok": True,
            "map": kwargs.get("map_name", "Spielberg"),
            "laps_completed": 2,
            "collisions": 0,
            "best_lap_sec": 38.5,
            "avg_speed_mps": 6.5,
            "wall_time_sec": 0.4,
        }

    monkeypatch.setattr(f1tenth_gym_runner, "run_f1tenth_race", _fake_run)

    rc_std = f1tenth_gym_runner.main(["--headless", "--slam-racing", "--json"])
    assert rc_std == 0
    assert captured["race_profile"] == "standard"
    assert captured["controller"] == "lqr"
    assert captured["max_speed"] == pytest.approx(6.5)

    captured.clear()
    rc_champ = f1tenth_gym_runner.main(
        ["--headless", "--slam-racing", "--race-profile", "championship", "--controller", "map", "--json"]
    )
    assert rc_champ == 0
    assert captured["race_profile"] == "championship"
    assert captured["controller"] == "map"
    assert captured["max_speed"] == pytest.approx(11.5)

    root = Path(orchestrator.BASE_DIR)
    proc = subprocess.run(
        [sys.executable, str(root / "orchestrator.py"), "championship-bench", "--help"],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--maps", "--quick", "--max-speed", "--save-json", "--json", "--json-out"):
        assert flag in proc.stdout


def test_live_f1tenth_spielberg_championship_pure_sensor_slam():
    pytest.importorskip("f1tenth_gym")

    rep = f1tenth_gym_runner.run_f1tenth_race(
        map_name="Spielberg",
        rivals=0,
        target_laps=2,
        max_steps=None,
        max_speed=11.5,
        headless=True,
        seed=42,
        verbose=False,
        oracle_rival=False,
        slam_racing=True,
        controller="lqr",
        frenet_overtake=True,
        race_profile="championship",
    )
    assert rep["ok"] is True
    assert rep["collisions"] == 0
    assert rep["laps_completed"] == 2
    assert len(rep["lap_times_sec"]) == 2
    assert rep["lap_times_sec"][1] < 45.0
    assert float(rep["max_speed_mps"]) > 9.5


def test_championship_results_json_schema_and_four_track_zero_collisions():
    results_path = Path(orchestrator.BASE_DIR) / "benchmarks" / "championship_results.json"
    assert results_path.is_file(), f"Missing benchmark artifact: {results_path}"

    payload = json.loads(results_path.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["oracle_rival"] is False
    assert payload["summary"]["total_collisions"] == 0

    showdown = {row["map"]: row for row in payload["controller_showdown"]}
    assert {"Spielberg", "Monza"}.issubset(set(showdown.keys()))
    for row in showdown.values():
        assert {"pure_pursuit", "lqr", "map"}.issubset(set(row["controllers"].keys()))
        for c_res in row["controllers"].values():
            assert c_res["ok"] is True
            assert c_res["collisions"] == 0

    trials = {entry["map"]: entry for entry in payload["championship_time_trial"]}
    assert {"Spielberg", "Monza", "Austin", "Budapest"}.issubset(set(trials.keys()))
    for entry in trials.values():
        assert entry["ok"] is True
        assert entry["collisions"] == 0
        assert entry["lap2_sec"] < entry["lap1_sec"]

    h2h = {entry["map"]: entry for entry in payload["head_to_head_rivals"]}
    assert {"Spielberg", "Monza"}.issubset(set(h2h.keys()))
    for entry in h2h.values():
        assert entry["ok"] is True
        assert entry["collisions"] == 0
        assert entry["rivals"] == 2
