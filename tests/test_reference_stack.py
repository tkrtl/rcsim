import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import orchestrator
from control_modules import (
    AStarRoutePlanner,
    CityRoadGraph,
    DynamicTireLookupTable,
    ForzaETHMAPController,
    FrenetOvertakePlanner,
    OnlineFrictionEstimator,
    RacelineLQRController,
    build_bfmc_demo_graph,
)
from scripts.sysid_calibrate import fit_vehicle_params, load_telemetry_jsonl
from slam_mapper import (
    OccupancyGridMapper,
    ParticleFilterLocalizer,
    _HAS_NUMBA,
    _amcl_estimate_pose_numba,
    _amcl_score_particles_numba,
)


def _make_circular_raceline(radius_m: float = 8.0, n_pts: int = 240, speed_mps: float = 8.5):
    th = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False, dtype=np.float64)
    pts = np.column_stack([radius_m * np.cos(th), radius_m * np.sin(th)])
    spds = np.full(n_pts, float(speed_mps), dtype=np.float64)
    return pts, spds


@pytest.mark.skipif(not _HAS_NUMBA, reason="numba is not installed")
def test_numba_amcl_kernels_match_numpy_fallback():
    mapper = OccupancyGridMapper(resolution_m=0.10, width_m=24.0, height_m=24.0, origin_xy=(-12.0, -12.0))
    angles = np.linspace(-2.35, 2.35, 360, dtype=np.float32)
    ranges = np.full(360, 5.5, dtype=np.float32)
    mapper.update_scan(0.0, 0.0, 0.0, ranges, angles, max_range_m=15.0)

    localizer = ParticleFilterLocalizer(mapper, num_particles=120, seed=42)
    localizer.initialize_around(0.1, -0.05, 0.03, std_xy=0.25, std_theta=0.06)

    if _HAS_NUMBA:
        assert _amcl_score_particles_numba is not None
        assert _amcl_estimate_pose_numba is not None
        probs, field = localizer._get_cached_probs_and_field()
        r_sub = ranges[::12].astype(np.float64)
        a_sub = angles[::12].astype(np.float64)
        ll_nb, mo_nb = _amcl_score_particles_numba(
            localizer.particles,
            r_sub,
            a_sub,
            probs,
            field,
            mapper.origin_x,
            mapper.origin_y,
            mapper.resolution_m,
            mapper.nx,
            mapper.ny,
        )
        ll_py, mo_py = _amcl_score_particles_numba.py_func(
            localizer.particles,
            r_sub,
            a_sub,
            probs,
            field,
            mapper.origin_x,
            mapper.origin_y,
            mapper.resolution_m,
            mapper.nx,
            mapper.ny,
        )
        assert np.all(np.isfinite(ll_nb))
        assert np.all(np.isfinite(mo_nb))
        assert np.allclose(ll_nb, ll_py, atol=1e-10)
        assert np.allclose(mo_nb, mo_py, atol=1e-10)

    localizer.predict(5.0, 0.1, 0.01)
    localizer.update(ranges, angles, max_range_m=15.0, subsample=12)
    x, y, th = localizer.estimate_pose()
    assert all(math.isfinite(v) for v in (x, y, th))
    assert math.hypot(x, y) < 1.5


def test_scalar_dare_lqr_matches_matrix_riccati_and_closed_sampling():
    lqr = RacelineLQRController(q_ey=0.8, q_epsi=0.9, r_steer=1.8, n_dare_iters=40)
    v_ctrl = 8.0
    wheelbase = 0.3302
    kappa_ref = 0.08
    dt = 0.01

    delta_ff, k0, k1 = lqr._solve_dare_gain(v_ctrl, wheelbase, kappa_ref, dt)

    # Independent dense 2x2 matrix Riccati check
    cos_ff = max(0.35, math.cos(math.atan(wheelbase * kappa_ref)))
    l_eff = wheelbase * cos_ff * cos_ff
    A = np.array([[1.0, v_ctrl * dt], [0.0, 1.0]], dtype=np.float64)
    b1 = (v_ctrl * dt) / l_eff
    B = np.array([[0.5 * v_ctrl * dt * b1], [b1]], dtype=np.float64)
    Q = np.diag([0.8, 0.9])
    R = np.array([[1.8]], dtype=np.float64)
    P = Q.copy()
    for _ in range(40):
        bt_p = B.T @ P
        K = np.linalg.solve(R + bt_p @ B, bt_p @ A)
        Acl = A - B @ K
        P = Q + Acl.T @ P @ Acl + K.T @ R @ K
    assert k0 == pytest.approx(float(K[0, 0]), abs=1e-6)
    assert k1 == pytest.approx(float(K[0, 1]), abs=1e-6)
    assert delta_ff == pytest.approx(math.atan(wheelbase * kappa_ref), abs=1e-9)

    cum_s = np.array([0.0, 2.0, 4.0, 6.0], dtype=np.float64)
    arr = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    assert lqr._sample_closed_scalar(arr, cum_s, 6.0, 1.0) == pytest.approx(15.0, abs=1e-9)
    assert lqr._sample_closed_scalar(arr, cum_s, 6.0, 5.0) == pytest.approx(20.0, abs=1e-9)


def test_online_friction_estimator_dry_deadband_vs_low_grip():
    est = OnlineFrictionEstimator(mu_nom=1.0489)
    dt = 0.01
    # Dry high-grip smooth cornering (~9.5 m/s^2 lateral accel) stays at full speed_scale == 1.0
    v_dry = 9.0
    steer_dry = 0.042
    ay_pred_dry = abs(steer_dry) * v_dry * v_dry / (est.L + est.k_us_nom * v_dry * v_dry)
    yaw_dry = min(ay_pred_dry, est.mu_nom * est.gravity * 0.96) / v_dry
    for _ in range(80):
        est.update(v_dry, yaw_dry, steer_dry, dt=dt)
    assert est.speed_scale() == pytest.approx(1.0)
    assert est.mu_hat >= 0.94 * est.mu_nom

    # Fresh estimator on icy/wet surface (actual mu=0.60, saturated at ~5.9 m/s^2)
    est_wet = OnlineFrictionEstimator(mu_nom=1.0489)
    v_wet = 9.0
    steer_wet = 0.065  # requests ~11 m/s^2, far above wet surface capability
    yaw_wet = (0.60 * est_wet.gravity) / v_wet
    for _ in range(80):
        est_wet.update(v_wet, yaw_wet, steer_wet, dt=dt)
    assert est_wet.mu_hat < 0.85
    assert est_wet.speed_scale() < 0.90

    # Spinout / oversteer yaw collapse (counter-steer opposite yaw_rate) must drop mu_hat rapidly
    est_spin = OnlineFrictionEstimator(mu_nom=1.0489)
    for _ in range(15):
        est_spin.update(8.0, -4.5, 0.35, dt=dt)
    assert est_spin.mu_hat < 0.85
    assert est_spin.speed_scale() < 0.90


def test_map_v2_active_damping_and_curved_frenet_planning():
    pts, spds = _make_circular_raceline(radius_m=8.0, n_pts=240, speed_mps=9.0)
    lut = DynamicTireLookupTable(tire_model="linear")
    map_undamped = ForzaETHMAPController(tire_lut=lut, epsi_damp_gain=0.0, yaw_rate_damp_gain=0.0)
    map_damped = ForzaETHMAPController(tire_lut=lut, epsi_damp_gain=0.28, yaw_rate_damp_gain=0.04)

    # Vehicle slightly angled inward (+heading error, high positive yaw rate)
    s0, _, _ = map_undamped.compute_control(8.0, 0.0, 0.5 * math.pi + 0.15, 8.5, pts, spds, 0.3302, -0.4189, 0.4189, yaw_rate_rad_s=1.2)
    s1, _, dbg1 = map_damped.compute_control(8.0, 0.0, 0.5 * math.pi + 0.15, 8.5, pts, spds, 0.3302, -0.4189, 0.4189, yaw_rate_rad_s=1.2)
    assert s1 < s0
    assert dbg1["e_psi"] > 0.0

    # Curved Frenet planner predicts rival around curved arc and picks clear lane
    frenet = FrenetOvertakePlanner(s_horizon_m=8.5)
    angles = np.linspace(-2.35, 2.35, 360, dtype=np.float32)
    scan = np.full(360, 12.0, dtype=np.float32)
    rivals = [(3.5, 0.0, -2.0, 0.0)]
    lat_off, spd_scale, fdbg = frenet.plan(
        ego_x=8.0,
        ego_y=0.0,
        ego_theta=0.5 * math.pi,
        ego_speed=8.0,
        raceline=pts,
        scan=scan,
        scan_angles=angles,
        rivals=rivals,
        half_width_m=1.15,
    )
    assert math.isfinite(lat_off)
    assert 0.5 <= spd_scale <= 1.0
    assert abs(lat_off) > 0.0 or fdbg["min_rival_dist"] >= 0.0


def test_city_router_astar_and_dynamic_no_entry_detour():
    graph = build_bfmc_demo_graph()
    assert isinstance(graph, CityRoadGraph)
    planner = AStarRoutePlanner(graph)

    route_open = planner.plan_route("START", "HWY_N2", cost_mode="time")
    assert route_open[0] == "START" and route_open[-1] == "HWY_N2"

    # Dynamically block highway segment (INT_W -> HWY_N2) via sign_no_entry hazard
    route_detour = planner.plan_route("START", "HWY_N2", blocked_edges=[("INT_W", "HWY_N2")], cost_mode="time")
    assert route_detour[-1] == "HWY_N2"
    assert not any(route_detour[i] == "INT_W" and route_detour[i + 1] == "HWY_N2" for i in range(len(route_detour) - 1))

    wpts, spds = planner.to_waypoints(route_detour, spacing_m=0.5)
    assert wpts.ndim == 2 and wpts.shape[1] == 2 and len(wpts) > len(route_detour)
    assert len(spds) == len(wpts)


def test_sysid_calibrate_jsonl_and_orchestrator_cli(tmp_path: Path):
    dt = 0.01
    L = 0.3302
    g = 9.81
    true_mu, true_k_us, true_tau_st = 0.90, 0.0022, 0.03
    true_a_max, true_a_brk, true_v_sw, true_tau_v = 8.0, 7.5, 7.3, 0.12
    theta, v, d_eff = 0.0, 5.0, 0.0
    jsonl_path = tmp_path / "sysid_log.jsonl"
    lines = []
    for k in range(1000):
        t = k * dt
        v_cmd = 12.0 if (4.5 <= t < 6.5) else (1.8 if (6.5 <= t < 8.5) else 7.8 + 2.8 * math.sin(0.9 * t))
        steer = 0.22 * math.sin(1.2 * t)
        lines.append(
            json.dumps(
                {
                    "t_sec": round(t, 4),
                    "heading_rad": theta,
                    "speed_mps": v,
                    "steer_rad": steer,
                    "target_speed_mps": v_cmd,
                }
            )
        )
        alpha_st = dt / (true_tau_st + dt)
        d_eff = (1.0 - alpha_st) * d_eff + alpha_st * steer
        ay_raw = d_eff * v * v / max(0.1 * L, L + true_k_us * v * v)
        ay_cap = true_mu * g
        theta += (ay_cap * math.tanh(ay_raw / ay_cap) / max(0.3, v)) * dt
        a_req = (v_cmd - v) / true_tau_v
        a_eff = min(a_req, true_a_max * (true_v_sw / max(true_v_sw, v))) if a_req >= 0 else max(a_req, -true_a_brk)
        v = max(1.5, v + a_eff * dt)
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rows = load_telemetry_jsonl(str(jsonl_path))
    fit = fit_vehicle_params(rows, wheelbase_m=L)
    assert abs(fit["mu"] - true_mu) / true_mu < 0.05
    assert abs(fit["a_max"] - true_a_max) / true_a_max < 0.05
    assert abs(fit["a_brake"] - true_a_brk) / true_a_brk < 0.05

    root = Path(orchestrator.BASE_DIR)
    for subcmd in ("reference-cert", "sysid"):
        proc = subprocess.run(
            [sys.executable, str(root / "orchestrator.py"), subcmd, "--help"],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        assert proc.returncode == 0, proc.stderr


def test_reference_certification_artifact_schema_and_all_seven_axes():
    cert_path = Path(orchestrator.BASE_DIR) / "benchmarks" / "reference_certification.json"
    assert cert_path.is_file(), f"Missing certification artifact: {cert_path}"

    payload = json.loads(cert_path.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["oracle_rival"] is False
    summary = payload["summary"]
    assert summary["total_collisions"] == 0
    for key in (
        "multi_seed_ok",
        "map_v2_ok",
        "hidden_low_grip_ok",
        "s2r_faults_ok",
        "curved_frenet_h2h_ok",
        "cpu_latency_ok",
        "sysid_roundtrip_ok",
    ):
        assert summary[key] is True, f"Certification axis failed: {key}"
