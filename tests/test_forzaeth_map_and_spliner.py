import math

import numpy as np
import pytest

from control_modules import (
    DynamicTireLookupTable,
    ForzaETHMAPController,
    FrenetOvertakePlanner,
)


def _step_dynamic_st(
    x: float,
    y: float,
    psi: float,
    beta: float,
    r: float,
    v: float,
    delta: float,
    lut: DynamicTireLookupTable,
    dt: float = 0.01,
) -> tuple[float, float, float, float, float]:
    """Integrate dynamic single-track bicycle model matching DynamicTireLookupTable."""
    C = lut.pacejka_c
    Bf = lut.C_Sf / C
    Br = lut.C_Sr / C
    vx_c = max(0.25, v * math.cos(beta))
    vy_s = v * math.sin(beta)
    af = delta - math.atan2(vy_s + lut.lf * r, vx_c)
    ar = -math.atan2(vy_s - lut.lr * r, vx_c)
    Fyf = lut.mu * lut.F_zf * math.sin(C * math.atan(Bf * af))
    Fyr = lut.mu * lut.F_zr * math.sin(C * math.atan(Br * ar))
    cos_d = math.cos(delta)
    ay = (Fyf * cos_d + Fyr) / lut.m
    r_dot = (lut.lf * Fyf * cos_d - lut.lr * Fyr) / lut.I
    beta_dot = ay / max(0.5, v) - r

    x_next = x + v * math.cos(psi + beta) * dt
    y_next = y + v * math.sin(psi + beta) * dt
    psi_next = psi + r * dt
    beta_next = max(-0.6, min(0.6, beta + beta_dot * dt))
    r_next = r + r_dot * dt
    return x_next, y_next, psi_next, beta_next, r_next


def _make_circle_raceline(radius: float = 15.0, n_pts: int = 240) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def _make_highspeed_s_curve_loop(n_pts: int = 320) -> np.ndarray:
    """Closed high-speed racetrack with sinusoidal S-curve (a_lat < 8 m/s^2 at 10 m/s)."""
    xs_top = np.linspace(0.0, 70.0, 100, endpoint=False)
    ys_top = 3.2 * np.sin(2.0 * math.pi * xs_top / 70.0)

    a_right = np.linspace(-math.pi / 2.0, math.pi / 2.0, 60, endpoint=False)
    xs_r = 70.0 + 14.0 * np.cos(a_right)
    ys_r = 14.0 + 14.0 * np.sin(a_right)

    xs_bot = np.linspace(70.0, 0.0, 100, endpoint=False)
    ys_bot = np.full_like(xs_bot, 28.0)

    a_left = np.linspace(math.pi / 2.0, 3.0 * math.pi / 2.0, 60, endpoint=False)
    xs_l = 14.0 * np.cos(a_left)
    ys_l = 14.0 + 14.0 * np.sin(a_left)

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


def test_dynamic_tire_lut_monotonicity_understeer_symmetry_and_low_speed_fallback():
    lut = DynamicTireLookupTable()
    lut_cached = DynamicTireLookupTable()
    assert lut.v_grid is lut_cached.v_grid

    # 1. Monotonicity up to peak grip & post-peak truncation
    for vx in (2.0, 5.0, 10.0, 14.0):
        ay_peak = lut.max_lat_accel(vx)
        d_peak = lut.delta_peak(vx)
        assert ay_peak > 1.0
        assert 0.05 < d_peak <= 0.4189 + 1e-9

        a_samples = np.linspace(0.0, ay_peak, 25)
        steers = [lut.lookup_steer(vx, float(a)) for a in a_samples]
        assert steers[0] == pytest.approx(0.0, abs=1e-9)
        for i in range(len(steers) - 1):
            assert steers[i + 1] >= steers[i] - 1e-9
        # Saturates at delta_peak and never commands post-peak drift angles
        assert lut.lookup_steer(vx, ay_peak + 8.0) == pytest.approx(d_peak, abs=1e-4)

    # 2. Understeer compensation at v=10 m/s, a_lat=6 m/s^2 (higher steer than kinematic Ackermann)
    delta_dyn = lut.lookup_steer(10.0, 6.0)
    delta_kin = math.atan(lut.L * 6.0 / (10.0 ** 2))
    assert delta_dyn > delta_kin + 0.010

    # 3. Odd symmetry
    for vx in (0.5, 4.0, 10.0):
        for ay in (0.5, 3.0, 7.0):
            assert lut.lookup_steer(vx, -ay) == pytest.approx(-lut.lookup_steer(vx, ay), abs=1e-9)

    # 4. Low-speed kinematic Ackermann fallback (< 0.8 m/s) & NaN safety
    d_low = lut.lookup_steer(0.4, 0.5)
    expected_low = math.atan(lut.L * 0.5 / (0.4 ** 2))
    assert d_low == pytest.approx(min(0.4189, expected_low), abs=1e-3)
    assert lut.lookup_steer(float("nan"), 2.0) == 0.0
    assert lut.lookup_steer(5.0, float("inf")) == 0.0


def test_forzaeth_map_controller_10mps_circle_scurve_and_nan_safety():
    lut = DynamicTireLookupTable()
    ctrl = ForzaETHMAPController(tire_lut=lut)
    s_min, s_max = -0.4189, 0.4189
    wheelbase = lut.L

    # 1. Closed-loop circular tracking at 10 m/s with initial lateral + heading error
    radius = 16.0
    circle = _make_circle_raceline(radius=radius, n_pts=240)
    speeds_circle = np.full(len(circle), 10.0, dtype=np.float64)

    x, y, psi = radius + 0.50, 0.0, math.pi / 2.0 + 0.14
    beta, r = 0.0, 0.0
    v = 10.0
    dt = 0.01
    ey_hist = []
    for _ in range(500):
        st, tv, dbg = ctrl.compute_control(
            x, y, psi, v, circle, speeds_circle, wheelbase, s_min, s_max, dt=dt
        )
        assert s_min <= st <= s_max
        assert math.isfinite(st) and math.isfinite(tv) and tv > 0.0
        ey_hist.append(abs(dbg["e_y"]))
        x, y, psi, beta, r = _step_dynamic_st(x, y, psi, beta, r, v, st, lut, dt=dt)

    assert ey_hist[0] > 0.40
    assert np.mean(ey_hist[-100:]) < 0.08

    # 2. High-speed S-curve tracking at 10 m/s
    scurve = _make_highspeed_s_curve_loop()
    speeds_sc = np.full(len(scurve), 10.0, dtype=np.float64)
    x, y, psi = 1.0, 0.35, 0.18
    beta, r = 0.0, 0.0
    ey_sc = []
    for _ in range(650):
        st, tv, dbg = ctrl.compute_control(
            x, y, psi, v, scurve, speeds_sc, wheelbase, s_min, s_max, dt=dt
        )
        assert s_min <= st <= s_max
        assert math.isfinite(st) and math.isfinite(tv)
        ey_sc.append(abs(dbg["e_y"]))
        x, y, psi, beta, r = _step_dynamic_st(x, y, psi, beta, r, v, st, lut, dt=dt)

    assert np.mean(ey_sc[-150:]) < 0.16

    # 3. Straight-line speed is not artificially throttled below opt_speeds when |e_y| is small
    _, tv_clean, _ = ctrl.compute_control(
        35.0, 28.0, math.pi, 10.0, scurve, speeds_sc, wheelbase, s_min, s_max
    )
    assert tv_clean == pytest.approx(10.0, abs=1e-6)

    # Large lateral error smoothly scales speed down
    _, tv_off, _ = ctrl.compute_control(
        35.0, 28.9, math.pi, 10.0, scurve, speeds_sc, wheelbase, s_min, s_max
    )
    assert tv_off < tv_clean

    # 4. NaN / degenerate raceline safety
    st_nan, tv_nan, _ = ctrl.compute_control(
        float("nan"), 0.0, 0.0, 5.0, circle, speeds_circle, wheelbase, s_min, s_max
    )
    assert st_nan == 0.0 and tv_nan == 0.0
    st_bad, tv_bad, _ = ctrl.compute_control(
        0.0, 0.0, 0.0, float("nan"), np.zeros((2, 2)), speeds_circle, wheelbase, s_min, s_max
    )
    assert math.isfinite(st_bad) and math.isfinite(tv_bad)


def test_forzaeth_predictive_spliner_avoids_cutin_rival_and_rejoins_cleanly():
    planner = FrenetOvertakePlanner(num_candidates=7, s_horizon_m=5.5, max_offset_slew_m=1.0)
    angles = np.linspace(-math.radians(135.0), math.radians(135.0), 270, dtype=np.float64)
    scan_wide = np.full_like(angles, 8.0)
    left_mask = angles > math.radians(18.0)
    right_mask = angles < -math.radians(18.0)
    scan_wide[left_mask] = np.minimum(8.0, 1.80 / np.maximum(0.15, np.sin(angles[left_mask])))
    scan_wide[right_mask] = np.minimum(8.0, 1.80 / np.maximum(0.15, np.sin(-angles[right_mask])))

    # Crossing / cut-in rival starting slightly right (ry=-0.55m) cutting into center/left
    # (vy_rel=+0.70 m/s, vx_rel=-1.6 m/s). Over t_k in (0.15..1.25s), rival intercepts ego's
    # path at y=+0.08..+0.33m, so predictive spliner must pass on the right (d < -0.35m).
    d_cut, spd_cut, dbg_cut = planner.plan(
        ego_x=0.0,
        ego_y=0.0,
        ego_theta=0.0,
        ego_speed=5.5,
        raceline=None,
        scan=scan_wide,
        scan_angles=angles,
        rivals=[(2.0, -0.55, -1.6, 0.70)],
        half_width_m=1.50,
    )
    assert dbg_cut["active"] is True
    assert d_cut < -0.35, f"Expected right-side pass behind left-cutting rival, got d={d_cut}"
    # Passing corridor clearance >= 0.72 m keeps speed_scale in [0.95, 1.0]
    assert dbg_cut["min_rival_dist"] >= 0.72
    assert 0.95 <= spd_cut <= 1.0

    # Once rival falls behind (rx < -0.15), planner deactivates and smoothly rejoins raceline
    slew_planner = FrenetOvertakePlanner(num_candidates=7, s_horizon_m=5.5, max_offset_slew_m=0.05)
    for _ in range(18):
        slew_planner.plan(
            ego_x=0.0,
            ego_y=0.0,
            ego_theta=0.0,
            ego_speed=5.5,
            raceline=None,
            scan=scan_wide,
            scan_angles=angles,
            rivals=[(2.0, -0.55, -1.6, 0.70)],
            half_width_m=1.50,
        )
    assert abs(slew_planner.prev_d) > 0.40

    d_rejoin = slew_planner.prev_d
    for _ in range(25):
        d_rejoin, spd_rejoin, dbg_rejoin = slew_planner.plan(
            ego_x=3.0,
            ego_y=0.0,
            ego_theta=0.0,
            ego_speed=6.0,
            raceline=None,
            scan=scan_wide,
            scan_angles=angles,
            rivals=[(-0.22, -0.55, -1.2, 0.0)],
            half_width_m=1.50,
        )
    assert dbg_rejoin["active"] is False
    assert abs(d_rejoin) < 0.05
    assert spd_rejoin == pytest.approx(1.0)
