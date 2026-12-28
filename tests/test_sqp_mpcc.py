"""Unit tests for the real C-core OSQP SQP-RTI MPCC controller."""

import math
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time

import numpy as np

import control_modules.sqp_mpcc_controller as sqp_mod
from control_modules.sqp_mpcc_controller import SQPMPCCController


def _make_circle(radius_m: float = 8.0, n_pts: int = 240, speed_mps: float = 9.0):
    th = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    pts = np.column_stack([radius_m * np.cos(th), radius_m * np.sin(th)])
    spds = np.full(n_pts, speed_mps, dtype=np.float64)
    return pts, spds


def test_sqp_mpcc_osqp_tracking_wet_cap_and_latency():
    pts, spds = _make_circle(8.0, 240, 9.0)
    ctrl = SQPMPCCController(horizon=12, dt_mpc=0.05, mu_nom=1.0489)

    steer, spd, dbg = ctrl.compute_control(
        pose_x=8.0,
        pose_y=0.0,
        pose_theta=0.5 * math.pi,
        speed_mps=7.5,
        raceline=pts,
        speeds=spds,
        wheelbase=0.3302,
        s_min=-0.4189,
        s_max=0.4189,
        dt=0.05,
        mu_est=1.0489,
        half_width_m=1.15,
    )
    assert dbg["solver"] == "osqp"
    assert dbg["fallback"] == 0.0
    assert -0.4189 <= steer <= 0.4189
    assert steer > 0.0
    assert 1.0 <= spd <= 9.0

    # Wet surface mu=0.55 caps speed strictly below dry
    _sw, v_wet, dbg_wet = ctrl.compute_control(
        pose_x=8.0,
        pose_y=0.0,
        pose_theta=0.5 * math.pi,
        speed_mps=7.5,
        raceline=pts,
        speeds=spds,
        wheelbase=0.3302,
        s_min=-0.4189,
        s_max=0.4189,
        dt=0.05,
        mu_est=0.55,
        half_width_m=1.15,
    )
    assert dbg_wet["solver"] == "osqp"
    assert v_wet < spd
    assert v_wet <= math.sqrt(0.92 * 0.55 * 9.81 * 8.0) + 0.1

    # Warm-started latency check (< 5 ms p50)
    ctrl.reset()
    for _ in range(5):
        ctrl.compute_control(8.0, 0.0, 0.5 * math.pi, 7.5, pts, spds, 0.3302, -0.4189, 0.4189, dt=0.02)
    times = []
    for _ in range(30):
        t0 = time.perf_counter()
        ctrl.compute_control(
            8.0, 0.0, 0.5 * math.pi, 7.5, pts, spds, 0.3302, -0.4189, 0.4189, dt=0.02,
            rivals=[(3.0, 0.2, -1.5, 0.0)],
        )
        times.append((time.perf_counter() - t0) * 1000.0)
    p50_ms = float(np.median(times))
    limit_ms = 12.0 if os.environ.get("CI") else 5.0
    assert p50_ms < limit_ms, f"SQP-MPCC OSQP p50 latency too high: {p50_ms:.2f} ms (limit {limit_ms:.1f} ms)"


def test_sqp_mpcc_soft_corridor_slack_and_rival_halfspace():
    straight = np.column_stack([np.linspace(0.0, 40.0, 160), np.zeros(160)])
    spds = np.full(160, 7.0, dtype=np.float64)
    ctrl = SQPMPCCController(horizon=12, dt_mpc=0.05)

    # Start outside nominal left margin (y=+1.05 > usable 0.83) -> soft slack keeps QP feasible & steers RIGHT (< 0)
    s_wall, v_wall, dbg_wall = ctrl.compute_control(
        pose_x=5.0, pose_y=1.05, pose_theta=0.0, speed_mps=5.0,
        raceline=straight, speeds=spds, wheelbase=0.3302,
        s_min=-0.4189, s_max=0.4189, dt=0.05, half_width_m=1.15,
    )
    assert dbg_wall["solver"] == "osqp"
    assert dbg_wall["max_slack"] > 0.0
    assert s_wall < 0.0
    assert v_wall >= 1.0

    # H2H rival slightly left of center ahead -> car steers RIGHT (< free steer)
    ctrl.reset()
    s_free, _, _ = ctrl.compute_control(
        pose_x=5.0, pose_y=0.0, pose_theta=0.0, speed_mps=6.0,
        raceline=straight, speeds=spds, wheelbase=0.3302,
        s_min=-0.4189, s_max=0.4189, dt=0.05, half_width_m=1.35, rivals=None,
    )
    ctrl.reset()
    s_riv, _, dbg_riv = ctrl.compute_control(
        pose_x=5.0, pose_y=0.0, pose_theta=0.0, speed_mps=6.0,
        raceline=straight, speeds=spds, wheelbase=0.3302,
        s_min=-0.4189, s_max=0.4189, dt=0.05, half_width_m=1.35,
        rivals=[(2.2, 0.12, -2.5, 0.0)],
    )
    assert dbg_riv["solver"] == "osqp"
    assert s_riv < s_free - 0.02


def test_sqp_mpcc_nan_and_no_osqp_fallback(monkeypatch):
    pts, spds = _make_circle(8.0, 120, 7.0)
    ctrl = SQPMPCCController()

    s_nan, v_nan, dbg_nan = ctrl.compute_control(float("nan"), 0.0, 0.0, 5.0, pts, spds, 0.3302, -0.4189, 0.4189)
    assert s_nan == 0.0 and v_nan == 0.0 and dbg_nan["fallback"] == 1.0

    monkeypatch.setattr(sqp_mod, "_HAS_OSQP", False)
    s_fb, v_fb, dbg_fb = ctrl.compute_control(8.0, 0.0, 0.5 * math.pi, 6.0, pts, spds, 0.3302, -0.4189, 0.4189)
    assert dbg_fb["solver"] == "fallback_no_osqp"
    assert math.isfinite(s_fb) and v_fb > 0.0
    assert ctrl.fallback_count >= 2


def test_sqp_mpcc_strict_isolation_no_cv2_or_onnx():
    repo_root = Path(__file__).resolve().parent.parent
    probe = textwrap.dedent(
        """
        import sys
        from control_modules.sqp_mpcc_controller import SQPMPCCController
        _ = SQPMPCCController()
        bad = [m for m in ("cv2", "onnxruntime", "control_modules.city_router") if m in sys.modules]
        assert not bad, f"Unexpected heavy imports: {bad}"
        print("OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert "OK" in proc.stdout
