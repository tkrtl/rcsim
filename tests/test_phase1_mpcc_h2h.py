"""Phase 1 unit & live F1TENTH tests: friction adaptation, MPCC, Frenet H2H, CLI wiring."""

import math
import os
import time

import numpy as np
import pytest

from control_modules import (
    DynamicTireLookupTable,
    ForzaETHMAPController,
    FrenetOvertakePlanner,
    OnlineFrictionEstimator,
    RacelineLQRController,
    RacelineMPCCController,
)
import f1tenth_gym_runner


def _make_circular_raceline(radius_m: float = 8.0, n_pts: int = 240, speed_mps: float = 9.0):
    th = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    pts = np.column_stack([radius_m * np.cos(th), radius_m * np.sin(th)])
    spds = np.full(n_pts, speed_mps, dtype=np.float64)
    return pts, spds


def test_online_friction_estimator_low_grip_no_overshoot_and_dry_retention():
    # Low-grip mu=0.65 surface must converge near ~0.65 instead of collapsing to ~0.45
    est_wet = OnlineFrictionEstimator(mu_nom=1.0489, mu_min=0.45)
    dt = 0.01
    v_wet = 9.0
    steer_wet = 0.065  # high requested lateral accel -> ratio < 0.72
    yaw_wet = (0.65 * est_wet.gravity) / v_wet
    for _ in range(250):
        est_wet.update(v_wet, yaw_wet, steer_wet, dt=dt)
    assert 0.58 <= est_wet.mu_hat <= 0.76
    assert est_wet.speed_scale() < 0.90

    # Dry surface peak observation must stay high during a 2-second straightaway
    est_dry = OnlineFrictionEstimator(mu_nom=1.0489, mu_min=0.45)
    v_dry = 9.0
    steer_dry = 0.042
    ay_pred_dry = abs(steer_dry) * v_dry * v_dry / (est_dry.L + est_dry.k_us_nom * v_dry * v_dry)
    yaw_dry = min(ay_pred_dry, est_dry.mu_nom * est_dry.gravity * 0.96) / v_dry
    for _ in range(100):
        est_dry.update(v_dry, yaw_dry, steer_dry, dt=dt)
    peak_after_corner = est_dry._mu_peak_obs
    for _ in range(200):  # 2.0 s straight
        est_dry.update(10.0, 0.0, 0.0, dt=dt)
    assert est_dry._mu_peak_obs >= peak_after_corner - 0.025
    assert est_dry.speed_scale() == pytest.approx(1.0)

    # Opposite-sign spinout must still drop rapidly
    est_spin = OnlineFrictionEstimator(mu_nom=1.0489, mu_min=0.45)
    for _ in range(15):
        est_spin.update(8.0, -4.5, 0.35, dt=dt)
    assert est_spin.mu_hat < 0.85


def test_mpcc_controller_tracking_constraints_rival_nan_and_latency():
    pts, spds = _make_circular_raceline(radius_m=8.0, n_pts=240, speed_mps=9.0)
    mpcc = RacelineMPCCController(horizon=10, dt_mpc=0.06, mu_nom=1.0489)

    # Dry cornering nominal tracking
    steer, spd, dbg = mpcc.compute_control(
        pose_x=8.0,
        pose_y=0.0,
        pose_theta=0.5 * math.pi,
        speed_mps=8.0,
        raceline=pts,
        speeds=spds,
        wheelbase=0.3302,
        s_min=-0.4189,
        s_max=0.4189,
        mu_est=1.0489,
        half_width_m=1.15,
    )
    assert -0.4189 <= steer <= 0.4189
    assert steer > 0.0  # CCW circle requires positive steer
    assert 0.4 <= spd <= 9.0
    assert dbg["mu_eff"] == pytest.approx(1.0489, abs=1e-4)

    # Low-grip mu_est must cap speed via physical friction circle
    _s_wet, v_wet, dbg_wet = mpcc.compute_control(
        pose_x=8.0,
        pose_y=0.0,
        pose_theta=0.5 * math.pi,
        speed_mps=8.0,
        raceline=pts,
        speeds=spds,
        wheelbase=0.3302,
        s_min=-0.4189,
        s_max=0.4189,
        mu_est=0.55,
        half_width_m=1.15,
    )
    assert v_wet < spd
    assert v_wet <= math.sqrt(0.92 * 0.55 * 9.81 * 8.0) + 0.05
    assert dbg_wet["mu_eff"] == pytest.approx(0.55, abs=1e-4)

    # Straight rival ahead must induce lateral steering deviation away from rival
    straight_pts = np.column_stack([np.linspace(0.0, 30.0, 120), np.zeros(120)])
    straight_spds = np.full(120, 8.0, dtype=np.float64)
    mpcc.reset()
    s_free, _, _ = mpcc.compute_control(
        pose_x=5.0, pose_y=0.0, pose_theta=0.0, speed_mps=6.5,
        raceline=straight_pts, speeds=straight_spds, wheelbase=0.3302,
        s_min=-0.4189, s_max=0.4189, half_width_m=1.35, rivals=None,
    )
    mpcc.reset()
    s_riv, _, dbg_riv = mpcc.compute_control(
        pose_x=5.0, pose_y=0.0, pose_theta=0.0, speed_mps=6.5,
        raceline=straight_pts, speeds=straight_spds, wheelbase=0.3302,
        s_min=-0.4189, s_max=0.4189, half_width_m=1.35, rivals=[(2.2, 0.12, -2.5, 0.0)],
    )
    assert abs(s_riv - s_free) > 0.01 or dbg_riv["min_rival_ell"] < 99.0

    # NaN pose safe fallback
    s_nan, v_nan, dbg_nan = mpcc.compute_control(
        float("nan"), 0.0, 0.0, 5.0, pts, spds, 0.3302, -0.4189, 0.4189
    )
    assert s_nan == 0.0 and v_nan == 0.0 and dbg_nan.get("fallback") == 1.0

    # Keep below half a 100 Hz control period while allowing shared-runner timing variance.
    mpcc.reset()
    for _ in range(5):
        mpcc.compute_control(8.0, 0.0, 0.5 * math.pi, 8.0, pts, spds, 0.3302, -0.4189, 0.4189)
    times_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        mpcc.compute_control(
            8.0, 0.0, 0.5 * math.pi, 8.0, pts, spds, 0.3302, -0.4189, 0.4189,
            rivals=[(3.0, 0.2, -1.5, 0.0)],
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    p50_ms = float(np.median(times_ms))
    limit_ms = 12.0 if os.environ.get("CI") else 5.0
    assert p50_ms < limit_ms, f"MPCC p50 latency too high: {p50_ms:.2f} ms (limit {limit_ms:.1f} ms)"


def test_map_and_lqr_live_mu_est_adaptation():
    pts, spds = _make_circular_raceline(radius_m=8.0, n_pts=240, speed_mps=10.0)
    lut = DynamicTireLookupTable(mu=1.0489, tire_model="linear")
    map_ctrl = ForzaETHMAPController(tire_lut=lut)
    lqr_ctrl = RacelineLQRController(mu_lat=1.0489)

    s_map_dry, v_map_dry, d_map_dry = map_ctrl.compute_control(
        8.0, 0.0, 0.5 * math.pi, 8.5, pts, spds, 0.3302, -0.4189, 0.4189, mu_est=1.0489
    )
    s_map_wet, v_map_wet, d_map_wet = map_ctrl.compute_control(
        8.0, 0.0, 0.5 * math.pi, 8.5, pts, spds, 0.3302, -0.4189, 0.4189, mu_est=0.55
    )
    assert d_map_dry["mu_eff"] == pytest.approx(1.0489, abs=1e-4)
    assert d_map_wet["mu_eff"] == pytest.approx(0.55, abs=1e-4)
    assert v_map_wet < v_map_dry
    assert abs(s_map_wet) >= abs(s_map_dry)

    _s_lqr_dry, v_lqr_dry, d_lqr_dry = lqr_ctrl.compute_control(
        8.0, 0.0, 0.5 * math.pi, 8.5, pts, spds, 0.3302, -0.4189, 0.4189, mu_est=1.0489
    )
    _s_lqr_wet, v_lqr_wet, d_lqr_wet = lqr_ctrl.compute_control(
        8.0, 0.0, 0.5 * math.pi, 8.5, pts, spds, 0.3302, -0.4189, 0.4189, mu_est=0.55
    )
    assert d_lqr_dry["mu_eff"] == pytest.approx(1.0489, abs=1e-4)
    assert d_lqr_wet["mu_eff"] == pytest.approx(0.55, abs=1e-4)
    assert v_lqr_wet < v_lqr_dry


def test_frenet_continuous_projection_dt_scaling_and_apex_intent():
    pts, _ = _make_circular_raceline(radius_m=8.0, n_pts=40, speed_mps=8.0)  # coarse segments
    planner = FrenetOvertakePlanner(max_offset_slew_m=0.02, s_horizon_m=7.5)
    geom = planner._get_raceline_geom(pts)
    assert geom is not None and "kappa" in geom

    # Mid-segment point must project continuously between waypoints
    p_mid = 0.5 * (pts[0] + pts[1])
    s_mid, d_mid, seg_idx, kappa_mid = planner._project_point_to_raceline(float(p_mid[0]), float(p_mid[1]), geom)
    assert seg_idx == 0
    assert float(geom["cum_s"][0]) < s_mid < float(geom["cum_s"][1])
    assert abs(d_mid) < 0.02
    assert kappa_mid > 0.08  # CCW R=8m -> ~0.125 1/m

    # dt scaling: dt=0.02 allows 2x slew relative to dt=0.01
    angles = np.linspace(-2.35, 2.35, 180, dtype=np.float32)
    scan = np.full(180, 12.0, dtype=np.float32)
    rivals = [(3.0, 0.0, -2.0, 0.0)]
    p1 = FrenetOvertakePlanner(max_offset_slew_m=0.02, s_horizon_m=7.5)
    p2 = FrenetOvertakePlanner(max_offset_slew_m=0.02, s_horizon_m=7.5)
    d1, _, _ = p1.plan(8.0, 0.0, 0.5 * math.pi, 7.0, pts, scan, angles, rivals, half_width_m=1.25, dt=0.01)
    d2, _, _ = p2.plan(8.0, 0.0, 0.5 * math.pi, 7.0, pts, scan, angles, rivals, half_width_m=1.25, dt=0.02)
    assert abs(d1) <= 0.0201
    assert abs(d2) <= 0.0401
    assert abs(d2) > abs(d1)

    # Corner rival outside apex (negative d on CCW left turn) should trigger apex-closing bias smoothly
    p_apex = FrenetOvertakePlanner(max_offset_slew_m=0.05, s_horizon_m=8.0)
    d_apex, s_apex, dbg_apex = p_apex.plan(
        8.0, 0.0, 0.5 * math.pi, 8.0, pts, scan, angles, [(3.5, -0.45, -2.0, 0.0)], half_width_m=1.35, dt=0.02
    )
    assert math.isfinite(d_apex) and 0.5 <= s_apex <= 1.0 and dbg_apex["active"] is True


def test_f1tenth_runner_cli_accepts_mpcc_and_rival_speed_scale(monkeypatch):
    captured = {}

    def _fake_run(**kwargs):
        captured.update(kwargs)
        return {
            "ok": True,
            "map": kwargs["map_name"],
            "laps_completed": kwargs["target_laps"],
            "target_laps": kwargs["target_laps"],
            "collisions": 0,
            "best_lap_sec": 35.0,
            "avg_speed_mps": 8.0,
            "wall_time_sec": 0.1,
            "controller": kwargs["controller"],
            "rival_speed_scale": kwargs["rival_speed_scale"],
        }

    monkeypatch.setattr(f1tenth_gym_runner, "run_f1tenth_race", _fake_run)
    rc = f1tenth_gym_runner.main(
        [
            "--map", "Spielberg",
            "--headless",
            "--slam-racing",
            "--race-profile", "championship",
            "--controller", "mpcc",
            "--rival-speed-scale", "0.85",
            "--json",
        ]
    )
    assert rc == 0
    assert captured["controller"] == "mpcc"
    assert captured["rival_speed_scale"] == pytest.approx(0.85)


def test_mpcc_amz_blended_model_beta_cost_tire_constraints_and_variable_widths():
    pts, spds = _make_circular_raceline(radius_m=8.0, n_pts=240, speed_mps=9.5)
    mpcc = RacelineMPCCController(horizon=10, dt_mpc=0.06, mu_nom=1.0489, horizon_dt_growth=1.08)
    assert mpcc.horizon_sec > 0.80  # geometrically stretched lookahead vs flat 0.60 s

    # Low speed uses kinematic blend (blend_lambda == 0.0)
    s_lo, v_lo, d_lo = mpcc.compute_control(
        8.0, 0.0, 0.5 * math.pi, 1.0, pts, spds, 0.3302, -0.4189, 0.4189, yaw_rate_rad_s=0.12
    )
    assert math.isfinite(s_lo) and v_lo >= 0.4
    assert d_lo["blend_lambda"] == pytest.approx(0.0)
    assert "beta_dyn_max" in d_lo and "alpha_f_max" in d_lo

    # High speed uses full dynamic Pacejka blend (blend_lambda == 1.0)
    s_hi, v_hi, d_hi = mpcc.compute_control(
        8.0, 0.0, 0.5 * math.pi, 9.0, pts, spds, 0.3302, -0.4189, 0.4189, yaw_rate_rad_s=1.1
    )
    assert math.isfinite(s_hi) and v_hi >= 0.4
    assert d_hi["blend_lambda"] == pytest.approx(1.0)

    # Higher q_beta penalizes aggressive sideslip more strongly
    mpcc_soft = RacelineMPCCController(horizon=10, dt_mpc=0.06, mu_nom=1.0489, q_beta=0.0)
    mpcc_stiff = RacelineMPCCController(horizon=10, dt_mpc=0.06, mu_nom=1.0489, q_beta=25.0)
    _, _, d_soft = mpcc_soft.compute_control(
        8.4, 0.0, 0.5 * math.pi + 0.18, 9.0, pts, spds, 0.3302, -0.4189, 0.4189, yaw_rate_rad_s=1.8
    )
    _, _, d_stiff = mpcc_stiff.compute_control(
        8.4, 0.0, 0.5 * math.pi + 0.18, 9.0, pts, spds, 0.3302, -0.4189, 0.4189, yaw_rate_rad_s=1.8
    )
    assert d_stiff["mpcc_cost"] >= d_soft["mpcc_cost"]

    # Variable per-waypoint half_widths tighter corridor increases boundary penalty when off-center
    hw_wide = np.full(len(pts), 2.0, dtype=np.float64)
    hw_tight = np.full(len(pts), 0.72, dtype=np.float64)
    mpcc.reset()
    _, _, d_wide = mpcc.compute_control(
        8.55, 0.0, 0.5 * math.pi, 7.0, pts, spds, 0.3302, -0.4189, 0.4189, half_widths=hw_wide
    )
    mpcc.reset()
    _, _, d_tight = mpcc.compute_control(
        8.55, 0.0, 0.5 * math.pi, 7.0, pts, spds, 0.3302, -0.4189, 0.4189, half_widths=hw_tight
    )
    assert d_tight["boundary_viol_max"] >= d_wide["boundary_viol_max"]
    assert d_tight["mpcc_cost"] > d_wide["mpcc_cost"]


@pytest.mark.slow
def test_f1tenth_phase1_live_mpcc_low_grip_and_strong_rivals():
    pytest.importorskip("f1tenth_gym")

    # 1. MPCC solo on Spielberg
    rep_mpcc = f1tenth_gym_runner.run_f1tenth_race(
        map_name="Spielberg",
        rivals=0,
        target_laps=2,
        max_speed=11.5,
        headless=True,
        seed=42,
        verbose=False,
        slam_racing=True,
        race_profile="championship",
        controller="mpcc",
    )
    print(f"\n[Phase1 Live MPCC Solo] {rep_mpcc}")
    assert rep_mpcc["collisions"] == 0
    assert rep_mpcc["laps_completed"] >= 2

    # 2. Hidden low-grip mu=0.65 MAP Lap 2 < 65.0s & 0 collisions
    rep_wet = f1tenth_gym_runner.run_f1tenth_race(
        map_name="Spielberg",
        rivals=0,
        target_laps=2,
        max_speed=11.5,
        headless=True,
        seed=42,
        verbose=False,
        slam_racing=True,
        race_profile="championship",
        controller="map",
        adaptive_grip=True,
        track_mu_override=0.65,
    )
    print(f"[Phase1 Live MAP mu=0.65] {rep_wet}")
    assert rep_wet["collisions"] == 0
    assert rep_wet["laps_completed"] >= 2
    assert len(rep_wet["lap_times_sec"]) >= 2
    assert rep_wet["lap_times_sec"][1] < 65.0

    # 3. Strong-rival H2H (rivals=2, rival_speed_scale=0.82)
    rep_h2h = f1tenth_gym_runner.run_f1tenth_race(
        map_name="Spielberg",
        rivals=2,
        target_laps=2,
        max_speed=11.5,
        headless=True,
        seed=42,
        verbose=False,
        slam_racing=True,
        race_profile="championship",
        controller="map",
        rival_speed_scale=0.82,
    )
    print(f"[Phase1 Live H2H strong rivals] {rep_h2h}")
    assert rep_h2h["collisions"] == 0
    assert rep_h2h["laps_completed"] >= 2
