import math
import os
import time

import numpy as np

from control_modules.four_state_dare_lqr import FourStateDARELQRController, solve_dare_4x4


def test_solve_dare_4x4_gains_positive_and_fast():
    L = 0.33
    dt = 0.033
    v = 3.0
    A = np.array(
        [
            [1.0, dt, 0.0, 0.0],
            [0.0, 0.0, v, 0.0],
            [0.0, 0.0, 1.0, dt],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    B = np.array([[0.0], [0.0], [0.0], [v / L]], dtype=np.float64)
    Q = np.diag([10.0, 0.35, 9.0, 0.30])
    R = 5.5

    K = solve_dare_4x4(A, B, Q, R)
    assert K.shape == (4,)
    assert np.all(np.isfinite(K))
    assert np.all(K > 0.0), f"Expected all positive Single-Ackermann LQR gains, got {K}"

    ctrl = FourStateDARELQRController(wheelbase_m=L)
    # Warm up
    for _ in range(5):
        ctrl.compute(0.0, 0.0, 0.0, v, dt)
    times_ms = []
    for _ in range(100):
        t0 = time.perf_counter()
        ctrl.compute(0.08, -0.05, 0.25, v, dt)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    limit_ms = 3.0 if os.environ.get("CI") else 1.0
    assert float(np.median(times_ms)) < limit_ms


def test_four_state_dare_lqr_signs_acquisition_and_speed_gate():
    ctrl = FourStateDARELQRController(wheelbase_m=0.33)

    # Road center is LEFT of car (lat_err_m > 0 -> car is RIGHT -> steer LEFT > 0)
    out_l = ctrl.compute(lat_err_m=0.20, heading_err_rad=0.0, curvature_1pm=0.0, speed_mps=3.0, dt=0.03)
    assert out_l["steer_rad"] > 0.0
    assert out_l["e_y"] < 0.0

    # Road points RIGHT (heading_err_rad < 0 -> car points LEFT -> steer RIGHT < 0)
    ctrl.reset()
    out_r = ctrl.compute(lat_err_m=0.0, heading_err_rad=-0.18, curvature_1pm=0.0, speed_mps=3.0, dt=0.03)
    assert out_r["steer_rad"] < 0.0
    assert out_r["e_psi"] > 0.0

    # Left curvature feedforward (kappa > 0 -> delta_ff > 0)
    ctrl.reset()
    out_ff = ctrl.compute(lat_err_m=0.0, heading_err_rad=0.0, curvature_1pm=0.45, speed_mps=3.0, dt=0.03)
    assert out_ff["delta_ff"] > 0.0 and out_ff["steer_rad"] > 0.0

    # Large lateral error triggers smooth asymptotic path acquisition
    ctrl.reset()
    out_acq = ctrl.compute(lat_err_m=-0.45, heading_err_rad=0.0, curvature_1pm=0.0, speed_mps=3.0, dt=0.03)
    assert out_acq["acquisition_active"] is True
    assert out_acq["steer_rad"] < 0.0  # road is right -> steer right

    # Spurious positive (LEFT) yaw rate while driving straight -> ESC damps RIGHT (< 0)
    ctrl.reset()
    out_yd = ctrl.compute(
        lat_err_m=0.0,
        heading_err_rad=0.0,
        curvature_1pm=0.0,
        speed_mps=3.0,
        dt=0.03,
        yaw_rate_rad_s=1.2,
    )
    assert out_yd["delta_fb"] < 0.0

    # Error-gated speed cap drops monotonically as error rises
    ctrl.reset()
    v_clean = ctrl.compute(lat_err_m=0.0, heading_err_rad=0.0, curvature_1pm=0.0, speed_mps=3.0, dt=0.03)["v_cap_mps"]
    ctrl.reset()
    v_err = ctrl.compute(lat_err_m=0.35, heading_err_rad=0.20, curvature_1pm=0.45, speed_mps=3.0, dt=0.03)["v_cap_mps"]
    assert v_err < v_clean


def test_four_state_dare_lqr_closed_loop_hairpin_stability():
    """Kinematic closed-loop check on a tight R=1.58m Turn 1 hairpin + straight."""
    L = 0.33
    dt = 0.025
    ctrl = FourStateDARELQRController(wheelbase_m=L)

    e_y = 0.12
    e_psi = 0.0
    v = 2.6
    steers = []
    eys = []
    for step in range(360):
        # Straight -> tight R=1.58m LEFT hairpin (kappa=+0.63) -> straight
        if 80 <= step < 220:
            kappa = 1.0 / 1.58
        else:
            kappa = 0.0

        # Convert car-error (+left) into BevWhiteLineTracker convention (+road left)
        out = ctrl.compute(
            lat_err_m=-e_y,
            heading_err_rad=-e_psi,
            curvature_1pm=kappa,
            speed_mps=v,
            dt=dt,
            max_steer_rad=math.radians(24.0),
        )
        delta = out["steer_rad"]
        v = min(out["v_cap_mps"], 3.0)
        e_y += v * math.sin(e_psi) * dt
        e_psi += v * (math.tan(delta) / L - kappa) * dt
        steers.append(delta)
        eys.append(e_y)

    assert max(abs(x) for x in eys) < 0.25, f"Max |e_y| too high: {max(abs(x) for x in eys):.3f} m"
    # Check straight-exit damping: last 40 steps near zero lateral error
    assert abs(eys[-1]) < 0.06, f"Failed to settle on straight exit: e_y={eys[-1]:.3f} m"
    st = np.asarray(steers[230:])
    zc = int(np.sum((st[:-1] * st[1:]) < -(math.radians(1.5) ** 2)))
    assert zc <= 2, f"Too many oscillations on straight exit: {zc}"


def test_four_state_dare_lqr_far_heading_preview_speed_cap():
    ctrl = FourStateDARELQRController(wheelbase_m=0.33)
    v_straight = ctrl.compute(
        lat_err_m=0.0,
        heading_err_rad=0.0,
        curvature_1pm=0.0,
        speed_mps=3.0,
        dt=0.03,
        far_heading_err_rad=0.0,
    )["v_cap_mps"]
    assert v_straight >= 3.2

    ctrl.reset()
    v_hairpin_ahead = ctrl.compute(
        lat_err_m=0.0,
        heading_err_rad=0.0,
        curvature_1pm=0.0,
        speed_mps=3.0,
        dt=0.03,
        far_heading_err_rad=0.60,
    )["v_cap_mps"]
    assert v_straight - v_hairpin_ahead >= 0.6
