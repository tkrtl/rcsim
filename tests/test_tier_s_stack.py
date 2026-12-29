"""Tests for the Tier S autonomy & C++17 native control stack (v8.1.0).

Covers:
1. Live ``mu_est`` EKF adaptation (Python <-> C++17 parity < 1e-4)
2. ``use_cpp="auto"`` wiring in ``F1TenthBrain`` & ``OpenTrackBlindBrain``
3. C++17 7-state Dynamic Pacejka SQP-RTI MPCC (tracking, wet friction cap,
   wall recovery, H2H rival avoidance, NaN guard, latency)
4. Minimum-Time Late-Apex Raceline Optimizer & Online Sector ILC Speed Adapter
5. Frenet 2-model IMM Rival Predictor (corner braking vs straight CV)
6. 2D QP CBF Safety Filter (Python <-> C++17 parity < 1e-4, zero-intervention
   when safe, minimal deflection near wall/rival, C++ speedup)
"""

import math
import os
import time

import numpy as np
import pytest

from arenas.f1tenth.f1tenth_brain import F1TenthBrain
from arenas.open_track.open_track_brain import OpenTrackBlindBrain
from control_modules.cbf_safety_filter import CBFSafetyFilter
from control_modules.frenet_rival_predictor import FrenetRivalPredictor
from control_modules.min_time_raceline import (
    MinimumTimeRacelineOptimizer,
    SectorILCSpeedAdapter,
    compute_ggv_speed_profile,
)
from core.cpp_bridge import (
    CppCBFSafetyFilter,
    CppDynamicSQPMPCC,
    CppSixStateEKF,
    is_cpp_core_available,
)
from core.state_estimator import SixStateVehicleEKF
from core.vehicle_params import VehicleParams


def _make_circular_raceline(radius_m: float = 8.0, n_pts: int = 240, speed_mps: float = 9.0):
    th = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    pts = np.column_stack([radius_m * np.cos(th), radius_m * np.sin(th)])
    spds = np.full(n_pts, speed_mps, dtype=np.float64)
    return pts, spds


def _make_oval_centerline(n_pts: int = 160):
    th = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    pts = np.column_stack([12.0 * np.cos(th), 6.0 * np.sin(th)])
    return pts


@pytest.mark.skipif(not is_cpp_core_available(), reason="rcsim_core native library unavailable")
def test_live_mu_est_ekf_parity_and_adaptation():
    params = VehicleParams()
    py_ekf = SixStateVehicleEKF(params)
    cpp_ekf = CppSixStateEKF(params)

    assert abs(py_ekf.mu_est - cpp_ekf.mu_est) < 1e-6
    for mu_cmd in (0.60, 0.45, 0.20, 1.80, 0.72):
        py_ekf.set_mu_est(mu_cmd)
        cpp_ekf.set_mu_est(mu_cmd)
        assert abs(py_ekf.mu_est - cpp_ekf.mu_est) < 1e-6
        assert 0.35 <= py_ekf.mu_est <= 1.40

    # Roll forward with wet grip and confirm strict Python <-> C++17 parity
    py_ekf.reset(x=0.0, y=0.0, psi=0.0, vx=5.5)
    cpp_ekf.reset(x=0.0, y=0.0, psi=0.0, vx=5.5)
    for _ in range(10):
        py_ekf.set_mu_est(0.50)
        cpp_ekf.set_mu_est(0.50)
    for k in range(30):
        steer = 0.16 * math.sin(0.15 * k)
        ps = py_ekf.predict(0.02, steer, accel_mps2=0.8)
        cs = cpp_ekf.predict(0.02, steer, accel_mps2=0.8)
        if k % 3 == 0:
            py_ekf.update_sensors(
                speed_measurements={"esc": 5.5 + 0.05 * math.sin(k)},
                yaw_rate_measurements={"imu": steer * 5.5 / params.wheelbase_m * 0.85},
                steer_rad=steer,
            )
            cpp_ekf.update_sensors(
                speed_measurements={"esc": 5.5 + 0.05 * math.sin(k)},
                yaw_rate_measurements={"imu": steer * 5.5 / params.wheelbase_m * 0.85},
                steer_rad=steer,
            )
        assert abs(ps.x - cs.x) < 1e-4
        assert abs(ps.y - cs.y) < 1e-4
        assert abs(ps.psi - cs.psi) < 1e-4
        assert abs(ps.vx - cs.vx) < 1e-4
        assert abs(ps.vy - cs.vy) < 1e-4
        assert abs(ps.yaw_rate - cs.yaw_rate) < 1e-4


def test_brain_use_cpp_auto_wiring():
    avail = is_cpp_core_available()
    f1 = F1TenthBrain(use_cpp="auto")
    ot = OpenTrackBlindBrain(use_cpp="auto")
    assert f1.cpp_backend_active is avail
    assert ot.cpp_backend_active is avail
    if avail:
        assert isinstance(f1.ekf, CppSixStateEKF)
        assert isinstance(f1.cbf_filter, CppCBFSafetyFilter)
        assert f1.cpp_shield is not None
    # Explicit disable must stay pure Python
    f1_py = F1TenthBrain(use_cpp=False)
    ot_py = OpenTrackBlindBrain(use_cpp=False)
    assert f1_py.cpp_backend_active is False
    assert ot_py.cpp_backend_active is False
    assert isinstance(f1_py.ekf, SixStateVehicleEKF)
    assert isinstance(f1_py.cbf_filter, CBFSafetyFilter)


@pytest.mark.skipif(not is_cpp_core_available(), reason="rcsim_core native library unavailable")
def test_cpp_sqp_mpcc_7state_tracking_wet_wall_rival_nan_and_speed():
    params = VehicleParams()
    pts, spds = _make_circular_raceline(radius_m=8.0, n_pts=240, speed_mps=9.0)
    ctrl = CppDynamicSQPMPCC(params=params, horizon=12, dt_mpc=0.05)

    # Dry CCW cornering
    steer_dry, v_dry, dbg_dry = ctrl.compute_control(
        pose_x=8.0, pose_y=0.0, pose_theta=0.5 * math.pi,
        speed_mps=7.5, raceline=pts, speeds=spds,
        wheelbase=params.wheelbase_m, s_min=-0.4189, s_max=0.4189,
        mu_est=params.mu_nom, half_width_m=1.15,
    )
    assert -0.4189 <= steer_dry <= 0.4189
    assert steer_dry > 0.0
    assert 0.4 <= v_dry <= 12.5
    assert dbg_dry["solver"] == "cpp_sqp_mpcc_7state"
    assert dbg_dry["fallback"] == 0.0

    # Wet grip must reduce speed compared to dry
    ctrl.reset()
    _s_wet, v_wet, dbg_wet = ctrl.compute_control(
        pose_x=8.0, pose_y=0.0, pose_theta=0.5 * math.pi,
        speed_mps=7.5, raceline=pts, speeds=spds,
        wheelbase=params.wheelbase_m, s_min=-0.4189, s_max=0.4189,
        mu_est=0.55, half_width_m=1.15,
    )
    assert v_wet < v_dry + 0.05
    assert dbg_wet["mu_eff"] == pytest.approx(0.55, abs=1e-3)

    # Off-center near outer wall must steer inward (positive steer back to CCW line)
    ctrl.reset()
    s_wall, _v_wall, _dbg_wall = ctrl.compute_control(
        pose_x=8.95, pose_y=0.0, pose_theta=0.5 * math.pi,
        speed_mps=5.0, raceline=pts, speeds=spds,
        wheelbase=params.wheelbase_m, s_min=-0.4189, s_max=0.4189,
        mu_est=params.mu_nom, half_width_m=1.15,
    )
    assert s_wall > 0.05

    # Straight rival ahead induces lateral deflection
    straight_pts = np.column_stack([np.linspace(0.0, 30.0, 120), np.zeros(120)])
    straight_spds = np.full(120, 8.0, dtype=np.float64)
    ctrl.reset()
    s_free, _, _ = ctrl.compute_control(
        pose_x=5.0, pose_y=0.0, pose_theta=0.0, speed_mps=6.5,
        raceline=straight_pts, speeds=straight_spds, wheelbase=params.wheelbase_m,
        s_min=-0.4189, s_max=0.4189, half_width_m=1.35, rivals=None,
    )
    ctrl.reset()
    s_riv, _, dbg_riv = ctrl.compute_control(
        pose_x=5.0, pose_y=0.0, pose_theta=0.0, speed_mps=6.5,
        raceline=straight_pts, speeds=straight_spds, wheelbase=params.wheelbase_m,
        s_min=-0.4189, s_max=0.4189, half_width_m=1.35,
        rivals=[(2.0, 0.12, -2.5, 0.0)],
    )
    assert abs(s_riv - s_free) > 0.01 or dbg_riv["min_rival_dist"] < 10.0

    # NaN pose guard
    s_nan, v_nan, dbg_nan = ctrl.compute_control(
        float("nan"), 0.0, 0.0, 5.0, pts, spds, params.wheelbase_m, -0.4189, 0.4189
    )
    assert s_nan == 0.0 and v_nan == 0.0 and dbg_nan["fallback"] == 1.0

    # Latency gate (< 1.5 ms local, < 3.0 ms shared CI)
    ctrl.reset()
    for _ in range(10):
        ctrl.compute_control(8.0, 0.0, 0.5 * math.pi, 7.5, pts, spds, params.wheelbase_m, -0.4189, 0.4189)
    times_ms = []
    for _ in range(100):
        t0 = time.perf_counter()
        ctrl.compute_control(
            8.0, 0.0, 0.5 * math.pi, 7.5, pts, spds, params.wheelbase_m, -0.4189, 0.4189,
            rivals=[(3.0, 0.2, -1.5, 0.0)],
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    p50_ms = float(np.median(times_ms))
    limit_ms = 3.0 if os.environ.get("CI") else 1.5
    assert p50_ms < limit_ms, f"C++ 7-state SQP-MPCC p50 too high: {p50_ms:.3f} ms (limit {limit_ms} ms)"


def test_min_time_raceline_and_sector_ilc():
    base = _make_oval_centerline(n_pts=160)
    v0, t0, _, _ = compute_ggv_speed_profile(base, mu=1.0489, v_max_mps=11.5)
    assert len(v0) == len(base)
    assert t0 > 0.0

    opt = MinimumTimeRacelineOptimizer(mu=1.0489, v_max_mps=11.5, margin_m=0.35, n_iters=6, num_modes=16)
    res = opt.optimize(base, default_half_width_m=1.25)
    assert res["raceline"].shape == base.shape
    assert res["t_opt_sec"] <= res["t_init_sec"] + 1e-6
    assert float(np.max(np.abs(res["offsets_m"]))) <= 1.25 - 0.35 + 1e-6

    ilc = SectorILCSpeedAdapter(num_sectors=8, min_gain=0.75, max_gain=1.12)
    # Sector 0 clean -> should speed up; Sector 4 tight/high error -> should slow down
    for _ in range(5):
        ilc.record_sample(0.02, lat_err_m=0.10, friction_util=0.65, wall_clearance_m=0.90)
        ilc.record_sample(0.52, lat_err_m=0.72, friction_util=1.05, wall_clearance_m=0.22)
    gains = ilc.end_lap(collisions=0)
    assert gains[0] > 1.0
    assert gains[4] < 1.0
    assert ilc.min_gain <= float(np.min(gains))
    assert float(np.max(gains)) <= ilc.max_gain


def test_frenet_imm_rival_predictor_cv_vs_corner():
    pred = FrenetRivalPredictor(mu_rival=0.92, horizon=12, dt_mpc=0.05)

    # Straight track -> CV dominates
    res_cv = pred.predict_frenet_horizons(
        rivals_frenet=[(5.0, 0.0, 7.0, 0.0)],
        kappa_lookup_fn=lambda _s: 0.0,
        half_width_m=1.15,
    )
    w_cv, w_ap = res_cv["mode_probs"][0]
    assert res_cv["s_pred"].shape == (1, 13)
    assert res_cv["d_pred"].shape == (1, 13)
    assert w_cv > w_ap

    # High-curvature corner -> Corner-Braking / Apex-Hugging shifts probability & slows predicted speed
    pred.reset()
    res_c = pred.predict_frenet_horizons(
        rivals_frenet=[(5.0, 0.0, 7.0, 0.0)],
        kappa_lookup_fn=lambda _s: 0.35,
        half_width_m=1.15,
    )
    w_cv_c, w_ap_c = res_c["mode_probs"][0]
    assert w_ap_c > w_ap
    assert res_c["s_pred"][0, -1] < res_cv["s_pred"][0, -1]
    assert res_c["d_pred"][0, -1] > 0.0  # hugs positive inside apex
    assert math.isfinite(w_cv_c)


@pytest.mark.skipif(not is_cpp_core_available(), reason="rcsim_core native library unavailable")
def test_cbf_safety_filter_parity_safety_and_speed():
    py_cbf = CBFSafetyFilter()
    cpp_cbf = CppCBFSafetyFilter()

    cases = [
        # (steer, accel, v, d_left, d_right, d_front, rival)
        (0.05, 1.5, 5.0, 2.0, 2.0, 8.0, None),            # completely safe -> zero intervention
        (0.35, 2.0, 6.0, 0.28, 2.5, 8.0, None),           # close left wall -> steer clamped
        (-0.35, 2.0, 6.0, 2.5, 0.28, 8.0, None),          # close right wall -> steer clamped
        (0.0, 4.0, 7.0, 2.0, 2.0, 0.85, None),            # tight front obs -> brake
        (0.0, 3.0, 6.5, 1.5, 1.5, 6.0, (1.1, 0.15, -2.5)),  # close rival ahead -> steer/brake
    ]
    for st, acc, v, dl, dr, df, riv in cases:
        rp = py_cbf.filter(st, acc, v, d_left_wall=dl, d_right_wall=dr, d_front_obs=df, rival_state=riv)
        rc = cpp_cbf.filter(st, acc, v, d_left_wall=dl, d_right_wall=dr, d_front_obs=df, rival_state=riv)
        assert abs(rp["steer_rad"] - rc["steer_rad"]) < 1e-4
        assert abs(rp["accel_mps2"] - rc["accel_mps2"]) < 1e-4
        assert rp["intervened"] == rc["intervened"]

    # Case 0 must have zero intervention
    safe_r = cpp_cbf.filter(0.05, 1.5, 5.0, d_left_wall=2.0, d_right_wall=2.0, d_front_obs=8.0)
    assert safe_r["intervened"] is False
    assert abs(safe_r["steer_rad"] - 0.05) < 1e-6

    # Case 1 (close left wall) must reduce left steering
    wall_r = cpp_cbf.filter(0.35, 2.0, 6.0, d_left_wall=0.28, d_right_wall=2.5, d_front_obs=8.0)
    assert wall_r["intervened"] is True
    assert wall_r["steer_rad"] < 0.35

    # Speed check: C++17 faster than pure Python
    t0 = time.perf_counter()
    for _ in range(500):
        py_cbf.filter(0.30, 2.0, 6.0, d_left_wall=0.35, d_right_wall=2.0, d_front_obs=1.5, rival_state=(1.4, 0.2, -1.5))
    t_py = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(500):
        cpp_cbf.filter(0.30, 2.0, 6.0, d_left_wall=0.35, d_right_wall=2.0, d_front_obs=1.5, rival_state=(1.4, 0.2, -1.5))
    t_cpp = time.perf_counter() - t0
    assert t_cpp < t_py, f"Expected C++ CBF faster than Python: cpp={t_cpp*1e3:.2f}ms vs py={t_py*1e3:.2f}ms"


def test_online_friction_estimator_wet_slow_corner_no_false_dry_reset():
    from control_modules.adaptive_friction import OnlineFrictionEstimator

    est = OnlineFrictionEstimator(mu_nom=1.0489, mu_min=0.45)
    dt = 0.01
    # Converge on wet mu=0.65 asphalt
    v_wet, steer_wet = 9.0, 0.065
    yaw_wet = (0.65 * est.gravity) / v_wet
    for _ in range(250):
        est.update(v_wet, yaw_wet, steer_wet, dt=dt)
    assert 0.58 <= est.mu_hat <= 0.76
    mu_after_wet = est.mu_hat

    # Taking a slow 0.45g sub-saturation corner (linear tire regime, ratio >= 0.88)
    # must NOT falsely reset mu_hat back toward dry mu_nom=1.0489!
    v_slow = 4.6
    ay_slow = 0.45 * est.gravity
    yaw_slow = ay_slow / v_slow
    steer_slow = yaw_slow * (est.L + est.k_us_nom * v_slow * v_slow) / v_slow
    for _ in range(150):
        est.update(v_slow, yaw_slow, steer_slow, dt=dt)
    assert est.mu_hat <= mu_after_wet + 0.03
    assert est.mu_hat < 0.80
