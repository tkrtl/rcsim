import math

import numpy as np

from sim_to_real_harness import (
    DynamicSlipEstimator,
    SensorLatencyBuffer,
    apply_servo_imperfections,
    corrupt_lidar_scan,
    run_sim_to_real_stress_test,
)


def test_sensor_latency_buffer_exact_delay_gating():
    buf = SensorLatencyBuffer(delay_sec=0.05)
    timestamps = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10]

    # Streaming push/pop at dt=0.02s with 50ms delay -> first eligible item at t=0.06
    stream_outputs = []
    for t in timestamps:
        buf.push(t, f"scan@{t:.2f}")
        stream_outputs.append(buf.pop_delayed(t))

    assert stream_outputs == [None, None, None, "scan@0.00", "scan@0.02", "scan@0.04"]
    # Future items (0.06, 0.08, 0.10) remain preserved in FIFO order
    assert len(buf) == 3

    # Advancing past all remaining timestamps returns newest and clears queue
    assert buf.pop_delayed(0.15) == "scan@0.10"
    assert len(buf) == 0
    assert buf.pop_delayed(0.20, default="EMPTY") == "EMPTY"

    # Batch push across t=0.00..0.10: verify exact cutoff (including 0.09 - 0.05 == 0.04)
    batch_buf = SensorLatencyBuffer(delay_sec=0.05)
    for t in timestamps:
        batch_buf.push(t, round(t, 2))

    assert batch_buf.pop_delayed(0.00) is None
    assert batch_buf.pop_delayed(0.04) is None
    assert len(batch_buf) == 6
    assert batch_buf.pop_delayed(0.05) == 0.00
    assert len(batch_buf) == 5
    # 0.09 - 0.05 = 0.04 -> discards older expired 0.02, returns 0.04, preserves 0.06..0.10
    assert batch_buf.pop_delayed(0.09) == 0.04
    assert len(batch_buf) == 3
    assert batch_buf.pop_delayed(0.11) == 0.06
    assert len(batch_buf) == 2


def test_corrupt_lidar_scan_determinism_and_bounds():
    clean = np.linspace(0.2, 11.5, 270, dtype=np.float32)
    clean_snapshot = clean.copy()

    out1 = corrupt_lidar_scan(
        clean,
        dropout_prob=0.05,
        noise_std_m=0.04,
        max_range_m=12.0,
        rng=np.random.default_rng(123),
    )
    out2 = corrupt_lidar_scan(
        clean,
        dropout_prob=0.05,
        noise_std_m=0.04,
        max_range_m=12.0,
        rng=np.random.default_rng(123),
    )
    out3 = corrupt_lidar_scan(
        clean,
        dropout_prob=0.05,
        noise_std_m=0.04,
        max_range_m=12.0,
        rng=np.random.default_rng(456),
    )

    assert np.array_equal(clean, clean_snapshot)
    assert out1.shape == clean.shape
    assert np.array_equal(out1, out2)
    assert not np.array_equal(out1, out3)
    assert np.all(np.isfinite(out1))
    assert np.all((out1 >= 0.05) & (out1 <= 12.0))

    # Statistical check on noise std and clipping floor/ceiling
    mid_ranges = np.full(10000, 4.0, dtype=np.float64)
    noisy_only = corrupt_lidar_scan(
        mid_ranges,
        dropout_prob=0.0,
        noise_std_m=0.04,
        max_range_m=12.0,
        rng=np.random.default_rng(7),
    )
    assert abs(float(np.mean(noisy_only)) - 4.0) < 0.005
    assert 0.035 < float(np.std(noisy_only)) < 0.045

    dropped = corrupt_lidar_scan(
        mid_ranges,
        dropout_prob=0.10,
        noise_std_m=0.0,
        max_range_m=10.3,
        rng=np.random.default_rng(9),
    )
    assert np.all((dropped >= 0.05) & (dropped <= 10.3))
    drop_frac = float(np.mean(dropped == 10.3))
    assert 0.08 < drop_frac < 0.12

    extreme = np.array([0.0, 0.01, 15.0, np.nan, np.inf], dtype=np.float64)
    clipped = corrupt_lidar_scan(extreme, dropout_prob=0.0, noise_std_m=0.0, max_range_m=12.0)
    assert np.all((clipped >= 0.05) & (clipped <= 12.0))


def test_apply_servo_imperfections_deadband_lag_and_slew():
    # Deadband hold when |cmd - prev| < deadband_rad
    held = apply_servo_imperfections(
        prev_steer=0.12,
        cmd_steer=0.125,
        dt=0.02,
        deadband_rad=0.008,
        lag_tau_sec=0.04,
        max_rate_rad_s=3.5,
    )
    assert held == 0.12

    held_neg = apply_servo_imperfections(
        prev_steer=-0.10,
        cmd_steer=-0.107,
        dt=0.02,
        deadband_rad=0.008,
    )
    assert held_neg == -0.10

    # Non-positive dt holds prev_steer
    assert apply_servo_imperfections(0.05, 0.30, dt=0.0) == 0.05

    # Slew rate cap enforced on large step command
    dt = 0.02
    max_rate = 3.5
    stepped = apply_servo_imperfections(
        prev_steer=0.0,
        cmd_steer=0.45,
        dt=dt,
        deadband_rad=0.008,
        lag_tau_sec=0.01,
        max_rate_rad_s=max_rate,
    )
    assert math.isclose(stepped, max_rate * dt, rel_tol=0.0, abs_tol=1e-12)

    # First-order lag moves smoothly between prev and cmd without overshoot
    lagged = apply_servo_imperfections(
        prev_steer=0.0,
        cmd_steer=0.10,
        dt=0.02,
        deadband_rad=0.008,
        lag_tau_sec=0.04,
        max_rate_rad_s=3.5,
    )
    assert 0.0 < lagged < 0.10
    assert abs(lagged - 0.0) / 0.02 <= max_rate + 1e-12


def test_dynamic_slip_estimator_understeer_detection_and_bounds():
    est = DynamicSlipEstimator(wheelbase_m=0.32, understeer_gradient=0.015, max_gain=1.25)

    speed = 4.0
    cmd_steer = 0.25
    expected_yaw = (speed / 0.32) * math.tan(cmd_steer)

    # 1. Zero slip (measured == expected) -> no gain boost
    nominal = est.update(cmd_steer, speed, expected_yaw)
    assert math.isclose(nominal["expected_yaw_rate_rad_s"], expected_yaw, rel_tol=1e-9)
    assert nominal["slip_residual_ratio"] == 0.0
    assert nominal["compensation_gain"] == 1.0
    assert math.isclose(est.slip_compensated_steer(cmd_steer, speed, expected_yaw), cmd_steer, rel_tol=1e-9)

    # 2. Moderate and severe understeer above 1.5 m/s -> clean monotonic compensation increase
    mild = est.update(cmd_steer, speed, 0.70 * expected_yaw)
    severe = est.update(cmd_steer, speed, 0.30 * expected_yaw)
    assert 0.0 < mild["slip_residual_ratio"] < severe["slip_residual_ratio"]
    assert 1.0 < mild["compensation_gain"] < severe["compensation_gain"] <= 1.25

    steer_mild = est.slip_compensated_steer(cmd_steer, speed, 0.70 * expected_yaw)
    steer_severe = est.slip_compensated_steer(cmd_steer, speed, 0.30 * expected_yaw)
    assert cmd_steer < steer_mild < steer_severe <= 0.454

    # 3. Symmetric right turn understeer (negative steer & negative yaw rate, smaller magnitude)
    right_steer = est.slip_compensated_steer(-cmd_steer, speed, -0.50 * expected_yaw)
    assert -0.454 <= right_steer < -cmd_steer

    # 4. Below 1.5 m/s threshold -> no amplification even if measured yaw is lower
    low_speed = est.update(cmd_steer, 1.2, 0.2)
    assert low_speed["compensation_gain"] == 1.0
    assert math.isclose(est.slip_compensated_steer(cmd_steer, 1.2, 0.2), cmd_steer, rel_tol=1e-9)

    # 5. Output strictly bounded to max_steer_rad
    bounded = est.slip_compensated_steer(0.45, 6.0, 0.1, max_steer_rad=0.454)
    assert bounded == 0.454


def test_run_sim_to_real_stress_test_passes_with_latency_noise_and_deadband():
    report = run_sim_to_real_stress_test(
        delay_sec=0.05,
        dropout_prob=0.05,
        noise_std_m=0.04,
        deadband_rad=0.008,
        sim_sec=20.0,
        dt=0.02,
        seed=42,
    )

    expected_keys = {
        "ok",
        "collisions",
        "laps_completed",
        "avg_speed_mps",
        "steer_rms_rate_deg_s",
        "sim_time_sec",
    }
    assert set(report.keys()) >= expected_keys
    assert report["ok"] is True
    assert report["collisions"] == 0
    assert report["laps_completed"] >= 1
    assert report["avg_speed_mps"] > 2.0
    assert 0.0 < report["steer_rms_rate_deg_s"] < 65.0
    assert report["sim_time_sec"] >= 19.9
