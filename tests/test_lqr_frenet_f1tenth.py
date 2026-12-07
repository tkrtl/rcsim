import math

import numpy as np
import pytest

import f1tenth_gym_runner
from control_modules import FrenetOvertakePlanner, RacelineLQRController


def _make_circle_raceline(radius: float = 12.0, n_pts: int = 180) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def _make_s_curve_closed_loop(n_pts: int = 240) -> np.ndarray:
    # Closed figure-8-free racetrack loop containing a smooth sinusoidal S-curve straight
    xs_top = np.linspace(0.0, 30.0, 80, endpoint=False)
    ys_top = 1.6 * np.sin(2.0 * math.pi * xs_top / 30.0)

    a_right = np.linspace(-math.pi / 2.0, math.pi / 2.0, 40, endpoint=False)
    xs_r = 30.0 + 4.5 * np.cos(a_right)
    ys_r = 4.5 + 4.5 * np.sin(a_right)

    xs_bot = np.linspace(30.0, 0.0, 80, endpoint=False)
    ys_bot = np.full_like(xs_bot, 9.0)

    a_left = np.linspace(math.pi / 2.0, 3.0 * math.pi / 2.0, 40, endpoint=False)
    xs_l = 4.5 * np.cos(a_left)
    ys_l = 4.5 + 4.5 * np.sin(a_left)

    pts = np.vstack(
        [
            np.column_stack([xs_top, ys_top]),
            np.column_stack([xs_r, ys_r]),
            np.column_stack([xs_bot, ys_bot]),
            np.column_stack([xs_l, ys_l]),
        ]
    )
    assert len(pts) == n_pts
    return pts


def test_lqr_circular_feedforward_convergence_and_bounds():
    radius = 12.0
    wheelbase = 0.3302
    s_min, s_max = -0.4189, 0.4189
    raceline = _make_circle_raceline(radius=radius, n_pts=200)
    speeds = np.full(len(raceline), 8.0, dtype=np.float64)

    ctrl = RacelineLQRController(mu_lat=0.85, preview_base_m=0.30, preview_speed_gain=0.06)

    # Zero tracking error on CCW circle -> steering equals Ackermann feedforward atan(L / R)
    pose_x, pose_y, pose_theta = radius, 0.0, math.pi / 2.0
    steer, target_v, dbg = ctrl.compute_control(
        pose_x=pose_x,
        pose_y=pose_y,
        pose_theta=pose_theta,
        speed_mps=5.0,
        raceline=raceline,
        speeds=speeds,
        wheelbase=wheelbase,
        s_min=s_min,
        s_max=s_max,
        dt=0.01,
    )
    expected_ff = math.atan(wheelbase / radius)
    assert math.isfinite(steer) and math.isfinite(target_v)
    assert s_min <= steer <= s_max
    assert dbg["kappa_ref"] == pytest.approx(1.0 / radius, abs=3e-3)
    assert steer == pytest.approx(expected_ff, abs=4e-3)
    # Lateral acceleration cap sqrt(mu * g * R)
    assert target_v <= math.sqrt(0.85 * 9.81 * radius) + 0.25

    # Closed-loop kinematic convergence from initial lateral + heading error on circle
    x, y, th = radius + 0.55, 0.0, math.pi / 2.0 + 0.18
    v = 4.0
    dt = 0.01
    errors = []
    for _ in range(300):
        st, tv, info = ctrl.compute_control(
            x, y, th, v, raceline, speeds, wheelbase, s_min, s_max, dt=dt
        )
        assert s_min <= st <= s_max
        assert math.isfinite(st) and math.isfinite(tv)
        errors.append(abs(info["e_y"]))
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th += (v / wheelbase) * math.tan(st) * dt

    assert errors[0] > 0.45
    assert errors[-1] < 0.05


def test_lqr_s_curve_tracking_and_nan_safety():
    wheelbase = 0.3302
    s_min, s_max = -0.4189, 0.4189
    raceline = _make_s_curve_closed_loop()
    speeds = np.full(len(raceline), 5.5, dtype=np.float64)
    ctrl = RacelineLQRController(mu_lat=0.85)

    # Start near start of sinusoidal S-curve with small perturbation
    x, y, th = 1.0, 0.35, 0.15
    v = 4.2
    dt = 0.01
    ey_hist = []
    for _ in range(450):
        st, tv, dbg = ctrl.compute_control(
            x, y, th, v, raceline, speeds, wheelbase, s_min, s_max, dt=dt
        )
        assert s_min <= st <= s_max
        assert math.isfinite(st) and math.isfinite(tv) and tv > 0.0
        ey_hist.append(abs(dbg["e_y"]))
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th += (v / wheelbase) * math.tan(st) * dt

    assert np.mean(ey_hist[-100:]) < 0.10

    # NaN / Inf / degenerate raceline safety
    st_nan, tv_nan, _ = ctrl.compute_control(
        float("nan"), 0.0, 0.0, 2.0, raceline, speeds, wheelbase, s_min, s_max
    )
    assert st_nan == 0.0 and tv_nan == 0.0
    st_bad, tv_bad, _ = ctrl.compute_control(
        0.0, 0.0, 0.0, float("nan"), np.zeros((2, 2)), speeds, wheelbase, s_min, s_max
    )
    assert math.isfinite(st_bad) and math.isfinite(tv_bad)


def test_frenet_overtake_picks_open_side_avoids_walls_and_has_hysteresis():
    planner = FrenetOvertakePlanner(num_candidates=7, s_horizon_m=5.0, max_offset_slew_m=1.0)
    angles = np.linspace(-math.radians(135.0), math.radians(135.0), 270, dtype=np.float64)

    # Scenario 1: Left wall close at y=+0.55m, right side open (-1.8m), rival blocking center (2.6, 0.0)
    scan_left_wall = np.full_like(angles, 8.0)
    left_mask = angles > math.radians(18.0)
    right_mask = angles < -math.radians(18.0)
    scan_left_wall[left_mask] = np.minimum(8.0, 0.55 / np.maximum(0.15, np.sin(angles[left_mask])))
    scan_left_wall[right_mask] = np.minimum(8.0, 1.80 / np.maximum(0.15, np.sin(-angles[right_mask])))

    d_best, spd_scale, dbg = planner.plan(
        ego_x=0.0,
        ego_y=0.0,
        ego_theta=0.0,
        ego_speed=5.0,
        raceline=None,
        scan=scan_left_wall,
        scan_angles=angles,
        rivals=[(2.6, 0.0, -1.0, 0.0)],
        half_width_m=1.40,
    )
    assert dbg["active"] is True
    assert d_best < -0.35, f"Expected right-side overtake away from left wall, got d={d_best}"
    assert 0.5 < spd_scale <= 1.0

    # Scenario 2: Hysteresis prevents chattering when rival nudges slightly toward center/right
    d_next, _, dbg2 = planner.plan(
        ego_x=0.4,
        ego_y=0.0,
        ego_theta=0.0,
        ego_speed=5.0,
        raceline=None,
        scan=scan_left_wall,
        scan_angles=angles,
        rivals=[(2.2, -0.05, -1.0, 0.0)],
        half_width_m=1.40,
    )
    assert d_next < 0.0, "Directional hysteresis must stay committed to right overtake"
    assert dbg2["committed_side"] == -1

    # Scenario 3: Symmetric walls, rival on right -> picks left open lane
    planner.reset()
    scan_sym = np.full_like(angles, 8.0)
    scan_sym[left_mask] = np.minimum(8.0, 1.60 / np.maximum(0.15, np.sin(angles[left_mask])))
    scan_sym[right_mask] = np.minimum(8.0, 1.60 / np.maximum(0.15, np.sin(-angles[right_mask])))
    d_left, _, _ = planner.plan(
        ego_x=0.0,
        ego_y=0.0,
        ego_theta=0.0,
        ego_speed=5.0,
        raceline=None,
        scan=scan_sym,
        scan_angles=angles,
        rivals=[(2.5, -0.25, -0.8, 0.0)],
        half_width_m=1.40,
    )
    assert d_left > 0.25

    # Scenario 4: Clear track decays back toward 0.0 after grace steps
    for _ in range(25):
        d_clear, spd_clear, _ = planner.plan(
            ego_x=5.0,
            ego_y=0.0,
            ego_theta=0.0,
            ego_speed=5.5,
            raceline=None,
            scan=scan_sym,
            scan_angles=angles,
            rivals=[],
            half_width_m=1.40,
        )
    assert abs(d_clear) < 0.05
    assert spd_clear == pytest.approx(1.0)

    # Scenario 5: Default slew-limited planner ramps smoothly without single-step jumps
    slew_planner = FrenetOvertakePlanner(num_candidates=7, s_horizon_m=5.0)
    d_step1, _, dbg_s1 = slew_planner.plan(
        ego_x=0.0,
        ego_y=0.0,
        ego_theta=0.0,
        ego_speed=5.0,
        raceline=None,
        scan=scan_left_wall,
        scan_angles=angles,
        rivals=[(2.6, 0.0, -1.0, 0.0)],
        half_width_m=1.40,
    )
    assert dbg_s1["target_d"] < -0.35
    assert abs(d_step1) <= slew_planner.max_offset_slew_m + 1e-9


def test_f1tenth_runner_controller_and_auto_max_steps_cli(monkeypatch):
    captured = {}

    def _fake_run(**kwargs):
        captured.update(kwargs)
        return {"ok": True, "map": "Spielberg", "laps_completed": 2, "collisions": 0, "best_lap_sec": 35.0, "avg_speed_mps": 5.5, "wall_time_sec": 0.5}

    monkeypatch.setattr(f1tenth_gym_runner, "run_f1tenth_race", _fake_run)

    rc1 = f1tenth_gym_runner.main(["--headless", "--slam-racing", "--json"])
    assert rc1 == 0
    assert captured["controller"] == "lqr"
    assert captured["frenet_overtake"] is True
    assert captured["max_steps"] is None

    captured.clear()
    rc2 = f1tenth_gym_runner.main(
        ["--headless", "--slam-racing", "--controller", "pure_pursuit", "--no-frenet-overtake", "--max-steps", "15000", "--json"]
    )
    assert rc2 == 0
    assert captured["controller"] == "pure_pursuit"
    assert captured["frenet_overtake"] is False
    assert captured["max_steps"] == 15000


def test_live_f1tenth_spielberg_slam_lqr_solo_and_two_rivals():
    pytest.importorskip("f1tenth_gym")

    solo = f1tenth_gym_runner.run_f1tenth_race(
        map_name="Spielberg",
        rivals=0,
        target_laps=2,
        max_steps=None,
        max_speed=6.5,
        headless=True,
        seed=42,
        verbose=False,
        slam_racing=True,
        controller="lqr",
        frenet_overtake=True,
    )
    assert solo["ok"] is True
    assert solo["collisions"] == 0
    assert solo["laps_completed"] == 2
    assert len(solo["lap_times_sec"]) == 2
    assert solo["lap_times_sec"][1] < solo["lap_times_sec"][0]

    rivals_rep = f1tenth_gym_runner.run_f1tenth_race(
        map_name="Spielberg",
        rivals=2,
        target_laps=2,
        max_steps=None,
        max_speed=6.5,
        headless=True,
        seed=42,
        verbose=False,
        slam_racing=True,
        controller="lqr",
        frenet_overtake=True,
    )
    assert rivals_rep["ok"] is True
    assert rivals_rep["collisions"] == 0
    assert rivals_rep["laps_completed"] == 2
