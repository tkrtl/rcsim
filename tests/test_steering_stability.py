import math
import re
from pathlib import Path

import cv2
import numpy as np

from config import load_config
from core_racing_brain import CoreRacingBrain
from fusion_and_controller import SensorFusionAndController
from track_and_physics import AckermannVehicle, LiDAR2D, RaceTrack, RealismConfig


def _angles_270() -> np.ndarray:
    return np.linspace(-math.radians(135.0), math.radians(135.0), 270, dtype=np.float32)


def _compute_steer_oscillation_metrics(steers: list[float], dt: float) -> tuple[int, float]:
    st = np.array(steers, dtype=np.float64)
    dst = np.diff(st) / dt
    rms_rate_deg = math.degrees(float(np.sqrt(np.mean(dst ** 2))))
    zero_cross = int(np.sum((st[:-1] * st[1:]) < -(math.radians(1.5) ** 2)))
    return zero_cross, rms_rate_deg


def test_empty_straight_oscillation_damped_fusion_and_core():
    cfg = load_config()
    rcfg = RealismConfig.from_config(cfg)
    rcfg.mode = "realistic"
    track = RaceTrack(cfg=cfg)
    dt = 0.02
    steps = 1000
    obstacles = []

    # 1. SensorFusionAndController
    rng_fusion = np.random.default_rng(42)
    veh_fusion = AckermannVehicle(x=3.5, y=2.2, heading=0.0, cfg=cfg, realism=rcfg)
    lidar_fusion = LiDAR2D(cfg=cfg, realism=rcfg)
    controller = SensorFusionAndController(cfg=cfg)
    fusion_steers = []
    fusion_cmd_steers = []

    for _ in range(steps):
        ranges, _, _ = lidar_fusion.scan(
            veh_fusion.x,
            veh_fusion.y,
            veh_fusion.heading,
            track.wall_segments,
            obstacles,
            realism=rcfg,
            rng=rng_fusion,
        )
        controller.update_controller(
            dt=dt,
            vehicle=veh_fusion,
            lidar_ranges=ranges,
            fused_objects=[],
            is_autonomous=True,
            track=track,
            obstacles=obstacles,
        )
        veh_fusion.update(dt, track, obstacles=obstacles)
        fusion_steers.append(float(veh_fusion.steer))
        fusion_cmd_steers.append(float(veh_fusion.target_steer))

    f_zero_cross, f_rms_rate_deg = _compute_steer_oscillation_metrics(fusion_steers, dt)
    fc_zero_cross, fc_rms_rate_deg = _compute_steer_oscillation_metrics(fusion_cmd_steers, dt)
    assert veh_fusion.collision_count == 0
    assert f_zero_cross <= 10
    assert f_rms_rate_deg < 60.0
    assert fc_zero_cross <= 10
    assert fc_rms_rate_deg < 60.0

    # 2. CoreRacingBrain
    rng_core = np.random.default_rng(42)
    veh_core = AckermannVehicle(x=3.5, y=2.2, heading=0.0, cfg=cfg, realism=rcfg)
    lidar_core = LiDAR2D(cfg=cfg, realism=rcfg)
    core_steers = []
    core_cmd_steers = []

    brain = CoreRacingBrain(cfg=cfg, async_inference=False)
    try:
        for _ in range(steps):
            ranges, _, _ = lidar_core.scan(
                veh_core.x,
                veh_core.y,
                veh_core.heading,
                track.wall_segments,
                obstacles,
                realism=rcfg,
                rng=rng_core,
            )
            out = brain.compute_lidar_camera_control(
                ranges=ranges,
                angle_min=float(lidar_core.relative_angles[0]),
                angle_max=float(lidar_core.relative_angles[-1]),
                current_speed_mps=veh_core.speed,
                camera_frame_bgr=None,
                dt=dt,
            )
            veh_core.target_steer = float(out.steering_rad)
            veh_core.target_speed = float(out.target_speed_mps)
            veh_core.emergency_brake = bool(out.emergency_brake)
            veh_core.update(dt, track, obstacles=obstacles)
            core_steers.append(float(veh_core.steer))
            core_cmd_steers.append(float(out.steering_rad))
    finally:
        brain.close()

    c_zero_cross, c_rms_rate_deg = _compute_steer_oscillation_metrics(core_steers, dt)
    cc_zero_cross, cc_rms_rate_deg = _compute_steer_oscillation_metrics(core_cmd_steers, dt)
    assert veh_core.collision_count == 0
    assert c_zero_cross <= 10
    assert c_rms_rate_deg < 60.0
    assert cc_zero_cross <= 10
    assert cc_rms_rate_deg < 60.0


def test_core_corridor_bias_narrow_symmetry_and_continuity():
    angles = _angles_270()
    left_mask = (angles >= math.radians(20.0)) & (angles <= math.radians(65.0))
    right_mask = (angles >= -math.radians(65.0)) & (angles <= -math.radians(20.0))

    # a) Narrow corridor symmetry: right wall much closer than left -> steer LEFT (> 0)
    brain = CoreRacingBrain(async_inference=False)
    try:
        ranges_sym = np.full(270, 8.0, dtype=np.float32)
        ranges_sym[left_mask] = 0.68
        ranges_sym[right_mask] = 0.35
        out_sym = brain.compute_lidar_camera_control(
            ranges=ranges_sym,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=2.0,
            camera_frame_bgr=None,
            dt=0.02,
        )
        assert out_sym.steering_rad > 0.0
    finally:
        brain.close()

    # b) 0.70m threshold continuity across d_left=0.695m vs d_left=0.705m (d_right=1.50m)
    brain_a = CoreRacingBrain(async_inference=False)
    brain_b = CoreRacingBrain(async_inference=False)
    try:
        ranges_a = np.full(270, 8.0, dtype=np.float32)
        ranges_a[left_mask] = 0.695
        ranges_a[right_mask] = 1.50

        ranges_b = np.full(270, 8.0, dtype=np.float32)
        ranges_b[left_mask] = 0.705
        ranges_b[right_mask] = 1.50

        out_a = brain_a.compute_lidar_camera_control(
            ranges=ranges_a,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=2.0,
            camera_frame_bgr=None,
            dt=0.02,
        )
        out_b = brain_b.compute_lidar_camera_control(
            ranges=ranges_b,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=2.0,
            camera_frame_bgr=None,
            dt=0.02,
        )
        assert abs(math.degrees(out_b.steering_rad - out_a.steering_rad)) < 1.0
    finally:
        brain_a.close()
        brain_b.close()


def test_core_dt_normalized_ema_and_slew_limit():
    angles = _angles_270()
    left_mask = (angles >= math.radians(20.0)) & (angles <= math.radians(65.0))
    right_mask = (angles >= -math.radians(65.0)) & (angles <= -math.radians(20.0))

    # a) 50 Hz (10 steps @ dt=0.02) vs 100 Hz (20 steps @ dt=0.01) EMA invariance over 0.20s
    asym_ranges = np.full(270, 8.0, dtype=np.float32)
    asym_ranges[left_mask] = 2.20
    asym_ranges[right_mask] = 0.85

    brain_50 = CoreRacingBrain(async_inference=False)
    brain_100 = CoreRacingBrain(async_inference=False)
    try:
        steer_50hz = 0.0
        for _ in range(10):
            out_50 = brain_50.compute_lidar_camera_control(
                ranges=asym_ranges,
                angle_min=float(angles[0]),
                angle_max=float(angles[-1]),
                current_speed_mps=0.5,
                camera_frame_bgr=None,
                dt=0.02,
            )
            steer_50hz = float(out_50.steering_rad)

        steer_100hz = 0.0
        for _ in range(20):
            out_100 = brain_100.compute_lidar_camera_control(
                ranges=asym_ranges,
                angle_min=float(angles[0]),
                angle_max=float(angles[-1]),
                current_speed_mps=0.5,
                camera_frame_bgr=None,
                dt=0.01,
            )
            steer_100hz = float(out_100.steering_rad)

        assert math.radians(5.0) < abs(steer_50hz) < brain_50.max_steer_rad
        assert abs(steer_50hz - steer_100hz) < math.radians(2.5)
    finally:
        brain_50.close()
        brain_100.close()

    # b) Warm slew-rate enforcement on open range (r_min >= 0.95, not overtake_active)
    brain_slew = CoreRacingBrain(async_inference=False)
    try:
        straight_ranges = np.full(270, 8.0, dtype=np.float32)
        out_prev = brain_slew.compute_lidar_camera_control(
            ranges=straight_ranges,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=2.0,
            camera_frame_bgr=None,
            dt=0.02,
        )
        steer_prev = float(out_prev.steering_rad)
        assert brain_slew._has_prev_steer is True
        assert abs(steer_prev) < 1e-3

        turn_ranges = np.full(270, 1.05, dtype=np.float32)
        turn_ranges[(angles >= -math.radians(11.0)) & (angles <= math.radians(11.0))] = 3.5
        turn_ranges[(angles >= math.radians(25.0)) & (angles <= math.radians(65.0))] = 8.0
        out_next = brain_slew.compute_lidar_camera_control(
            ranges=turn_ranges,
            angle_min=float(angles[0]),
            angle_max=float(angles[-1]),
            current_speed_mps=2.0,
            camera_frame_bgr=None,
            dt=0.02,
        )
        steer_next = float(out_next.steering_rad)
        assert steer_next > math.radians(2.0)
        assert abs(steer_next - steer_prev) <= (brain_slew.max_steer_rate_rad_s * 0.02 + 1e-4)
    finally:
        brain_slew.close()


def test_donkey_control_slew_limit_and_reset_clears_state():
    brain = CoreRacingBrain(async_inference=False)
    try:
        neutral_frame = np.zeros((120, 160, 3), dtype=np.uint8)
        out1 = brain.compute_donkey_control(neutral_frame, current_speed=1.5, dt=0.05)
        assert brain._donkey_has_prev_step is True

        frame = np.full((120, 160, 3), 55, dtype=np.uint8)
        cv2.line(frame, (138, 118), (112, 65), (0, 220, 240), 4)
        out2 = brain.compute_donkey_control(frame, current_speed=1.5, dt=0.05)

        assert abs(out2.steering_norm) > 0.05
        assert abs(out2.steering_norm - out1.steering_norm) <= (5.4 * 0.05 + 1e-4)

        out3 = brain.compute_donkey_control(neutral_frame, current_speed=1.5, cte=-0.05, dt=0.05)
        assert abs(out3.steering_norm - out2.steering_norm) <= (3.2 * 0.05 + 1e-4)

        brain.reset_launch_grace(2.2)
        assert brain._donkey_prev_steer == 0.0
        assert brain.prev_cte == 0.0
        assert brain._donkey_has_prev_step is False
        assert brain._donkey_has_prev_vis is False
        assert brain._overtake_side == 0.0
    finally:
        brain.close()


def test_web_index_steering_stability_guards():
    index_path = Path(__file__).resolve().parent.parent / "web" / "index.html"
    html = index_path.read_text(encoding="utf-8")

    # 1. Cyclic OPT_OFFSETS smoothing loop before computeRacingLine()
    smooth_match = re.search(
        r"(?:const|let)\s+OPT_OFFSETS\s*=\s*new\s+Float32Array\([\s\S]*?"
        r"for\s*\(\s*let\s+pass\s*=\s*0[\s\S]*?"
        r"\(i\s*-\s*1\s*\+\s*nOff\)\s*%\s*nOff[\s\S]*?"
        r"\(i\s*\+\s*1\)\s*%\s*nOff[\s\S]*?"
        r"OPT_OFFSETS\.set\(prev\)",
        html,
    )
    assert smooth_match is not None, "Cyclic OPT_OFFSETS smoothing loop missing"
    compute_line_match = re.search(r"function\s+computeRacingLine\s*\(\s*\)", html)
    assert compute_line_match is not None
    assert smooth_match.end() < compute_line_match.start()
    assert re.search(r"computeRacingLine\s*\(\s*\)\s*;", html) is not None

    # 2. Read-only disparity computation using rawFtgRanges (ego) and rawRivalRanges (rival)
    assert re.search(
        r"const\s+rawFtgRanges\s*=\s*lidarData\.ranges\s*;[\s\S]*?"
        r"let\s+ftgRanges\s*=\s*new\s+Float32Array\(rawFtgRanges\)\s*;[\s\S]*?"
        r"let\s+diff\s*=\s*rawFtgRanges\[i\s*\+\s*1\]\s*-\s*rawFtgRanges\[i\]\s*;[\s\S]*?"
        r"let\s+rClose\s*=\s*Math\.min\(rawFtgRanges\[i\],\s*rawFtgRanges\[i\s*\+\s*1\]\)",
        html,
    ) is not None
    assert re.search(r"\brawFtgRanges\s*\[[^\]]+\]\s*=", html) is None

    assert re.search(
        r"const\s+rawRivalRanges\s*=\s*rivalLidar\.ranges\s*;[\s\S]*?"
        r"let\s+ftgRanges\s*=\s*new\s+Float32Array\(rawRivalRanges\)\s*;[\s\S]*?"
        r"let\s+diff\s*=\s*rawRivalRanges\[i\s*\+\s*1\]\s*-\s*rawRivalRanges\[i\]\s*;[\s\S]*?"
        r"let\s+rClose\s*=\s*Math\.min\(rawRivalRanges\[i\],\s*rawRivalRanges\[i\s*\+\s*1\]\)",
        html,
    ) is not None
    assert re.search(r"\brawRivalRanges\s*\[[^\]]+\]\s*=", html) is None

    # 3 & 4. Repulsion filter if (o.cls > 3) continue; paired with smooth Math.tanh(lat / 0.14)
    repulsion_blocks = re.findall(
        r"let\s+netLatPush\s*=\s*0\.0\s*;[\s\S]*?netLatPush\s*=\s*Math\.max\(-1\.0,\s*Math\.min\(1\.0,\s*netLatPush\)\)",
        html,
    )
    assert len(repulsion_blocks) == 2
    for block in repulsion_blocks:
        assert "if (o.cls > 3) continue;" in block
        assert "Math.tanh(lat / 0.14)" in block

    # 5. Continuous arc-length lookahead sampleCenterlineAhead and no Math.round(L_d / 0.71)
    assert re.search(r"function\s+sampleCenterlineAhead\s*\(\s*startIdx\s*,\s*arcDist\s*\)", html) is not None
    assert len(re.findall(r"sampleCenterlineAhead\s*\(\s*closestIdx\s*,\s*L_d\s*\)", html)) >= 2
    assert "Math.round(L_d / 0.71)" not in html
    assert "L_d / 0.71" not in html

    # 6. dt-normalized Math.exp(-dtc / STEER_TAU_SEC) and MAX_STEER_SLEW_RAD_S in applySteerFilterAndSlew
    assert re.search(r"const\s+STEER_TAU_SEC\s*=", html) is not None
    assert re.search(r"const\s+MAX_STEER_SLEW_RAD_S\s*=", html) is not None
    slew_fn_match = re.search(
        r"function\s+applySteerFilterAndSlew\s*\(\s*prevSteer\s*,\s*targetSteer\s*,\s*maxSteer\s*,\s*dtc\s*\)\s*\{([\s\S]*?)\n\}",
        html,
    )
    assert slew_fn_match is not None
    slew_body = slew_fn_match.group(1)
    assert "Math.exp(-dtc / STEER_TAU_SEC)" in slew_body
    assert "MAX_STEER_SLEW_RAD_S" in slew_body
    assert len(re.findall(r"applySteerFilterAndSlew\s*\(", html)) >= 3
