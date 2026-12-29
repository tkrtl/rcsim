import math
import os
import time

import numpy as np
import pytest

import slam_mapper
from slam_mapper import (
    _compute_speed_profile,
    compute_theoretical_lap_sec,
    optimize_raceline_and_speed,
    resample_closed_polyline,
)
from track_and_physics import RaceTrack


def _build_tight_corner_circuit() -> np.ndarray:
    """Closed circuit with long straights, two hairpins, and a chicane."""
    pts = []
    for x in np.linspace(0.0, 12.0, 26, endpoint=False):
        pts.append((x, 0.0))
    for a in np.linspace(-math.pi / 2.0, math.pi / 2.0, 20, endpoint=False):
        pts.append((12.0 + 1.8 * math.cos(a), 1.8 + 1.8 * math.sin(a)))
    for x in np.linspace(12.0, 0.0, 26, endpoint=False):
        y = 3.6 - 1.1 * math.exp(-((x - 6.0) / 1.6) ** 2)
        pts.append((x, y))
    for a in np.linspace(math.pi / 2.0, 3.0 * math.pi / 2.0, 20, endpoint=False):
        pts.append((1.8 * math.cos(a), 1.8 + 1.8 * math.sin(a)))
    return np.asarray(pts, dtype=np.float64)


def test_min_curv_qp_outperforms_grad_and_solves_n420_under_half_second():
    tight = _build_tight_corner_circuit()
    rt = RaceTrack()
    rt_420 = resample_closed_polyline(rt.cl_arr, num_points=420)

    for label, pts in [("tight_circuit", tight), ("RaceTrack", rt.cl_arr), ("RaceTrack_420", rt_420)]:
        res_grad = optimize_raceline_and_speed(
            pts,
            half_width_m=1.15,
            margin_m=0.28,
            mu_lat=0.85,
            a_brake=5.0,
            a_accel=4.5,
            v_max=8.0,
            iters=25,
            solver="grad",
            return_metrics=True,
        )
        t0 = time.perf_counter()
        res_qp = optimize_raceline_and_speed(
            pts,
            half_width_m=1.15,
            margin_m=0.28,
            mu_lat=0.85,
            a_brake=5.0,
            a_accel=4.5,
            v_max=8.0,
            iters=25,
            solver="qp",
            return_metrics=True,
        )
        elapsed_s = time.perf_counter() - t0

        assert res_grad["solver_used"] == "grad"
        assert res_qp["solver_used"] == "qp"
        assert float(res_qp["opt_mean_curv"]) < float(res_grad["opt_mean_curv"]), label
        assert float(res_qp["theoretical_lap_sec"]) < float(res_grad["theoretical_lap_sec"]), label
        assert float(res_qp["peak_curv_opt"]) < float(res_qp["peak_curv_orig"]), label
        assert res_qp["theoretical_lap_sec"] == pytest.approx(
            compute_theoretical_lap_sec(res_qp["raceline"], res_qp["speeds"]),
            rel=1e-12,
        )
        if len(pts) == 420:
            limit_s = 2.0 if os.environ.get("CI") else 0.5
            assert elapsed_s < limit_s, f"N=420 Min-Curvature QP solve took {elapsed_s:.3f}s (>= {limit_s}s)"


def test_min_curv_qp_box_bounds_symmetric_and_asymmetric():
    circuit = _build_tight_corner_circuit()
    n = len(circuit)

    # Symmetric bounds
    half_w, margin = 1.15, 0.28
    sym_bound = half_w - margin
    res_sym = optimize_raceline_and_speed(circuit, half_width_m=half_w, margin_m=margin, solver="qp")
    assert set(res_sym.keys()) == {
        "offsets",
        "raceline",
        "speeds",
        "curvature",
        "orig_mean_curv",
        "opt_mean_curv",
    }
    assert np.all(res_sym["offsets"] >= -sym_bound - 1e-9)
    assert np.all(res_sym["offsets"] <= sym_bound + 1e-9)

    # Asymmetric per-waypoint bounds including tight bottleneck segments
    left_w = np.linspace(0.42, 1.35, n, dtype=np.float64)
    right_w = np.linspace(1.45, 0.40, n, dtype=np.float64)
    left_w[10:15] = 0.20  # narrower than margin -> max_offset == 0.0
    right_w[40:45] = 0.25  # narrower than margin -> min_offset == 0.0
    max_off = np.maximum(0.0, left_w - margin)
    min_off = -np.maximum(0.0, right_w - margin)

    res_asym = optimize_raceline_and_speed(
        circuit,
        margin_m=margin,
        left_half_widths=left_w,
        right_half_widths=right_w,
        solver="qp",
        return_metrics=True,
    )
    assert res_asym["solver_used"] == "qp"
    assert np.all(res_asym["offsets"] <= max_off + 1e-9)
    assert np.all(res_asym["offsets"] >= min_off - 1e-9)
    assert float(res_asym["opt_mean_curv"]) < float(res_asym["orig_mean_curv"])


def test_min_curv_qp_cw_ccw_symmetry():
    circuit = _build_tight_corner_circuit()
    rt_420 = resample_closed_polyline(RaceTrack().cl_arr, num_points=420)

    for pts in (circuit, rt_420):
        res_ccw = optimize_raceline_and_speed(pts, solver="qp", return_metrics=True)
        res_cw = optimize_raceline_and_speed(pts[::-1], solver="qp", return_metrics=True)
        assert res_cw["opt_mean_curv"] == pytest.approx(res_ccw["opt_mean_curv"], rel=1e-5)
        assert res_cw["peak_curv_opt"] == pytest.approx(res_ccw["peak_curv_opt"], rel=1e-5)
        assert np.allclose(res_cw["offsets"], -res_ccw["offsets"][::-1], atol=1e-6)
        assert np.allclose(res_cw["raceline"], res_ccw["raceline"][::-1], atol=1e-6)

    # Asymmetric widths reversed consistently with loop reversal
    n = len(circuit)
    left_w = np.linspace(0.55, 1.30, n, dtype=np.float64)
    right_w = np.linspace(1.25, 0.50, n, dtype=np.float64)
    asym_ccw = optimize_raceline_and_speed(
        circuit, left_half_widths=left_w, right_half_widths=right_w, solver="qp"
    )
    asym_cw = optimize_raceline_and_speed(
        circuit[::-1], left_half_widths=right_w[::-1], right_half_widths=left_w[::-1], solver="qp"
    )
    assert asym_cw["opt_mean_curv"] == pytest.approx(asym_ccw["opt_mean_curv"], rel=1e-5)
    assert np.allclose(asym_cw["offsets"], -asym_ccw["offsets"][::-1], atol=1e-6)


def test_compute_speed_profile_v_switch_motor_power_tapering():
    # Large gentle loop with a tight chicane segment to force acceleration from low corner speed
    n = 120
    theta = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    radius = 25.0
    loop = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1)
    kappa = np.full(n, 0.002, dtype=np.float64)
    kappa[0:6] = 0.85  # corner at start forces v ~ 3.1 m/s before accelerating along gentle arc

    mu_lat = 0.85
    a_brake = 5.0
    a_accel = 4.5
    v_max = 12.0
    v_switch = 7.319

    spd_untapered = _compute_speed_profile(
        loop, kappa, mu_lat=mu_lat, a_brake=a_brake, a_accel=a_accel, v_max=v_max, v_switch=None
    )
    spd_tapered = _compute_speed_profile(
        loop, kappa, mu_lat=mu_lat, a_brake=a_brake, a_accel=a_accel, v_max=v_max, v_switch=v_switch
    )

    # Below v_switch, acceleration is full; above v_switch in the acceleration ramp
    # (before hitting v_max or braking zone), tapered speeds are strictly lower.
    assert np.all(spd_tapered <= spd_untapered + 1e-12)
    accel_above_mask = (
        (np.roll(spd_tapered, 1) > v_switch)
        & (spd_tapered > np.roll(spd_tapered, 1))
        & (spd_tapered < v_max - 1e-6)
    )
    assert np.any(accel_above_mask)
    assert np.all(spd_tapered[accel_above_mask] < spd_untapered[accel_above_mask])

    # Verify each forward transition obeys Kamm + v_switch power tapering
    mu_g = mu_lat * 9.81
    for i in range(n):
        nxt = (i + 1) % n
        ds = float(np.linalg.norm(loop[nxt] - loop[i]))
        v_i = float(spd_tapered[i])
        lat_ratio = min(1.0, (v_i * v_i * float(kappa[i])) / mu_g)
        a_acc_eff = a_accel * (v_switch / max(v_switch, v_i))
        a_lon_avail = a_acc_eff * math.sqrt(max(0.05, 1.0 - lat_ratio * lat_ratio))
        assert spd_tapered[nxt] ** 2 <= v_i ** 2 + 2.0 * a_lon_avail * ds + 1e-6

    # Also verify end-to-end optimize_raceline_and_speed passes v_switch through
    rt = RaceTrack()
    res_fast = optimize_raceline_and_speed(rt.cl_arr, v_max=12.0, v_switch=None, return_metrics=True)
    res_motor = optimize_raceline_and_speed(rt.cl_arr, v_max=12.0, v_switch=v_switch, return_metrics=True)
    assert float(np.mean(res_motor["speeds"])) < float(np.mean(res_fast["speeds"]))
    assert float(res_motor["theoretical_lap_sec"]) > float(res_fast["theoretical_lap_sec"])


def test_min_curv_qp_fallback_and_validation(monkeypatch):
    circuit = _build_tight_corner_circuit()

    with pytest.raises(ValueError):
        optimize_raceline_and_speed(circuit, solver="invalid_solver")

    with pytest.raises(ValueError):
        optimize_raceline_and_speed(circuit, v_switch=0.0)

    monkeypatch.setattr(slam_mapper, "_HAS_SCIPY_OPTIMIZE", False)
    res_fb = optimize_raceline_and_speed(circuit, solver="qp", return_metrics=True)
    assert res_fb["solver_used"] == "grad"
    assert float(res_fb["opt_mean_curv"]) < float(res_fb["orig_mean_curv"])
