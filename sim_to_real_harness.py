"""
Sim-to-Real stress harness: sensor latency buffering, LiDAR dropout/noise
corruption, servo deadband/lag/slew imperfections, and slip-aware steering
compensation for evaluating closed-loop RC autonomy under realistic actuation
and sensing degradations.
"""

from collections import deque
import math
from typing import Any, Deque, Dict, Optional, Sequence, Set, Tuple, Union

import numpy as np

from config import load_config
from core_racing_brain import CoreRacingBrain
from track_and_physics import AckermannVehicle, LiDAR2D, RaceTrack, RealismConfig


class SensorLatencyBuffer:
    """FIFO timestamped buffer modeling transport/processing delay on sensor payloads."""

    def __init__(self, delay_sec: float = 0.05) -> None:
        self.delay_sec: float = max(0.0, float(delay_sec))
        self._queue: Deque[Tuple[float, Any]] = deque()

    def push(self, t_sec: float, payload: Any) -> None:
        """Enqueue a payload tagged with its capture timestamp (seconds)."""
        self._queue.append((float(t_sec), payload))

    def pop_delayed(self, t_sec: float, default: Any = None) -> Any:
        """
        Return the newest payload whose timestamp <= t_sec - delay_sec.
        Older superseded payloads are discarded while future payloads remain queued.
        """
        # Small tolerance avoids IEEE-754 miss at exact boundary differences (e.g. 0.09 - 0.05).
        cutoff = float(t_sec) - self.delay_sec + 1e-9
        result = default
        while self._queue and self._queue[0][0] <= cutoff:
            _, result = self._queue.popleft()
        return result

    def __len__(self) -> int:
        return len(self._queue)

    def clear(self) -> None:
        self._queue.clear()


def corrupt_lidar_scan(
    ranges: Union[np.ndarray, Sequence[float]],
    dropout_prob: float = 0.05,
    noise_std_m: float = 0.04,
    max_range_m: float = 12.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Inject zero-mean Gaussian range noise clipped to [0.05, max_range_m] and
    random beam dropouts (set to max_range_m) deterministically via `rng`.
    """
    max_r = max(0.05, float(max_range_m))
    out = np.asarray(ranges, dtype=np.float64).copy()
    if out.size == 0:
        return out

    out = np.where(np.isfinite(out), out, max_r)
    generator = rng if rng is not None else np.random.default_rng()

    std = max(0.0, float(noise_std_m))
    if std > 0.0:
        out = out + generator.normal(0.0, std, size=out.shape)
    out = np.clip(out, 0.05, max_r)

    p_drop = float(np.clip(dropout_prob, 0.0, 1.0))
    if p_drop > 0.0:
        drop_mask = generator.random(out.shape) < p_drop
        out[drop_mask] = max_r
    return out


def apply_servo_imperfections(
    prev_steer: float,
    cmd_steer: float,
    dt: float,
    deadband_rad: float = 0.008,
    lag_tau_sec: float = 0.04,
    max_rate_rad_s: float = 3.5,
) -> float:
    """
    Simulate RC steering servo stiction/deadband, first-order lag, and slew limit.
    """
    prev = float(prev_steer)
    dt_f = float(dt)
    if dt_f <= 0.0:
        return prev

    diff = float(cmd_steer) - prev
    if abs(diff) < max(0.0, float(deadband_rad)):
        return prev

    tau = max(0.0, float(lag_tau_sec))
    alpha = dt_f / (tau + dt_f) if tau > 0.0 else 1.0
    delta = alpha * diff

    max_step = max(0.0, float(max_rate_rad_s)) * dt_f
    if abs(delta) > max_step:
        delta = math.copysign(max_step, delta)
    return prev + delta


class DynamicSlipEstimator:
    """
    Estimates understeer slip deficit against the Ackermann kinematic yaw rate
    and provides bounded slip-aware steering compensation above 1.5 m/s.
    """

    def __init__(
        self,
        wheelbase_m: float = 0.32,
        understeer_gradient: float = 0.015,
        max_gain: float = 1.25,
    ) -> None:
        self.wheelbase_m: float = max(1e-3, float(wheelbase_m))
        self.understeer_gradient: float = max(0.0, float(understeer_gradient))
        self.max_gain: float = max(1.0, float(max_gain))
        self.last_estimate: Optional[Dict[str, float]] = None

    def update(
        self,
        cmd_steer_rad: float,
        speed_mps: float,
        measured_yaw_rate_rad_s: float,
    ) -> Dict[str, float]:
        """Compute expected kinematic yaw rate, understeer slip residual, and gain."""
        steer = max(-1.4, min(1.4, float(cmd_steer_rad)))
        speed = float(speed_mps)
        meas_yaw = float(measured_yaw_rate_rad_s)
        expected_yaw = (speed / self.wheelbase_m) * math.tan(steer)

        if abs(expected_yaw) < 1e-3 or abs(speed) <= 0.1:
            slip_residual_ratio = 0.0
        else:
            turn_sign = 1.0 if expected_yaw >= 0.0 else -1.0
            deficit = max(0.0, abs(expected_yaw) - meas_yaw * turn_sign)
            slip_residual_ratio = min(1.5, deficit / max(abs(expected_yaw), 0.25))

        if speed > 1.5 and slip_residual_ratio > 0.0:
            gain = 1.0 + self.understeer_gradient * (speed * speed) * slip_residual_ratio
            gain = min(self.max_gain, max(1.0, gain))
        else:
            gain = 1.0

        result = {
            "expected_yaw_rate_rad_s": float(expected_yaw),
            "measured_yaw_rate_rad_s": float(meas_yaw),
            "slip_residual_ratio": float(slip_residual_ratio),
            "compensation_gain": float(gain),
            "understeer_detected": 1.0 if (speed > 1.5 and gain > 1.0) else 0.0,
        }
        self.last_estimate = result
        return result

    def slip_compensated_steer(
        self,
        cmd_steer_rad: float,
        speed_mps: float,
        measured_yaw_rate_rad_s: float,
        max_steer_rad: float = 0.454,
    ) -> float:
        """Return bounded slip-compensated steering angle when understeer occurs > 1.5 m/s."""
        est = self.update(cmd_steer_rad, speed_mps, measured_yaw_rate_rad_s)
        max_s = max(0.0, float(max_steer_rad))
        compensated = float(cmd_steer_rad) * est["compensation_gain"]
        return float(max(-max_s, min(max_s, compensated)))


def _crossed_start_line(
    prev_xy: Tuple[float, float],
    curr_xy: Tuple[float, float],
    start_line: Tuple[Tuple[float, float], Tuple[float, float]],
) -> bool:
    """Detect forward crossing across the vertical start/finish segment."""
    (x1, y1), (x2, y2) = start_line
    if abs(x2 - x1) > abs(y2 - y1):
        return False
    px, py = prev_xy
    cx, cy = curr_xy
    if not (px < x1 <= cx):
        return False
    denom = (cx - px) if abs(cx - px) > 1e-9 else 1e-9
    y_cross = py + (cy - py) * ((x1 - px) / denom)
    return min(y1, y2) <= y_cross <= max(y1, y2)


def _sector_index(
    track: RaceTrack,
    x: float,
    y: float,
    heading: float,
    total_len: float,
) -> int:
    s_m, _, _, _ = track.get_progress_s(x, y, heading)
    return min(3, max(0, int((float(s_m) / max(1e-6, total_len)) * 4.0)))


def _advance_sector(curr_sector: int, prev_sector: int, visited: Set[int]) -> int:
    if curr_sector != prev_sector:
        if curr_sector == (prev_sector + 1) % 4:
            visited.add(curr_sector)
        elif curr_sector == (prev_sector - 1) % 4:
            visited.discard(prev_sector)
        else:
            visited.clear()
            visited.add(curr_sector)
    return curr_sector


def run_sim_to_real_stress_test(
    delay_sec: float = 0.05,
    dropout_prob: float = 0.05,
    noise_std_m: float = 0.04,
    deadband_rad: float = 0.008,
    sim_sec: float = 20.0,
    dt: float = 0.02,
    seed: int = 42,
    use_slip_compensation: bool = True,
) -> Dict[str, Any]:
    """
    Execute a closed-loop Sim-to-Real stress test under sensor latency, LiDAR
    noise/dropout, realistic vehicle tire/ESC/servo physics, and extra servo
    stiction/lag perturbations.
    """
    dt_f = float(dt)
    sim_sec_f = float(sim_sec)
    if dt_f <= 0.0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if sim_sec_f < 0.0:
        raise ValueError(f"sim_sec must be >= 0, got {sim_sec}")

    cfg = load_config()
    track = RaceTrack(cfg=cfg)
    realism_cfg = RealismConfig.from_config(cfg)
    realism_cfg.mode = "realistic"

    vehicle = AckermannVehicle(x=3.5, y=2.2, heading=0.0, cfg=cfg, realism=realism_cfg)
    lidar = LiDAR2D(cfg=cfg, realism=RealismConfig(mode="ideal"))
    brain = CoreRacingBrain(cfg=cfg, strict_sensor_only=True, async_inference=False)
    brain.reset_launch_grace(2.2)

    rng = np.random.default_rng(int(seed))
    latency_buffer = SensorLatencyBuffer(delay_sec=delay_sec)
    slip_estimator = DynamicSlipEstimator(wheelbase_m=vehicle.L)

    total_len = max(1e-6, float(track.total_track_length))
    prev_xy = (vehicle.x, vehicle.y)
    prev_sector = _sector_index(track, vehicle.x, vehicle.y, vehicle.heading, total_len)
    sectors_visited: Set[int] = {prev_sector}

    laps_completed = 0
    last_lap_ts = 0.0
    sim_time = 0.0
    distance_m = 0.0
    prev_actuated_steer = 0.0
    last_delayed_ranges: Optional[np.ndarray] = None
    steer_history = []
    num_steps = int(round(sim_sec_f / dt_f))

    try:
        for _ in range(num_steps):
            raw_ranges, _, _ = lidar.scan(
                vehicle.x,
                vehicle.y,
                vehicle.heading,
                track.wall_segments,
                [],
                rng=rng,
            )
            corrupted_ranges = corrupt_lidar_scan(
                raw_ranges,
                dropout_prob=dropout_prob,
                noise_std_m=noise_std_m,
                max_range_m=lidar.max_range,
                rng=rng,
            )
            latency_buffer.push(sim_time, corrupted_ranges)
            if last_delayed_ranges is None:
                last_delayed_ranges = corrupted_ranges
            delayed_ranges = latency_buffer.pop_delayed(sim_time, default=last_delayed_ranges)
            last_delayed_ranges = delayed_ranges

            ctrl = brain.compute_lidar_camera_control(
                ranges=delayed_ranges,
                angle_min=float(lidar.relative_angles[0]),
                angle_max=float(lidar.relative_angles[-1]),
                current_speed_mps=vehicle.speed,
                camera_frame_bgr=None,
                dt=dt_f,
            )

            cmd_steer = float(ctrl.steering_rad)
            if use_slip_compensation:
                imu = vehicle.read_imu(rng=rng)
                cmd_steer = slip_estimator.slip_compensated_steer(
                    cmd_steer,
                    vehicle.speed,
                    imu["yaw_rate_rps"],
                    max_steer_rad=vehicle.max_steer,
                )

            actuated_steer = apply_servo_imperfections(
                prev_actuated_steer,
                cmd_steer,
                dt=dt_f,
                deadband_rad=deadband_rad,
            )
            prev_actuated_steer = actuated_steer

            vehicle.target_steer = actuated_steer
            vehicle.target_speed = float(ctrl.target_speed_mps)
            vehicle.emergency_brake = bool(ctrl.emergency_brake)
            vehicle.update(dt_f, track)

            steer_history.append(float(vehicle.steer))
            distance_m += abs(vehicle.speed) * dt_f
            sim_time += dt_f

            curr_sector = _sector_index(track, vehicle.x, vehicle.y, vehicle.heading, total_len)
            prev_sector = _advance_sector(curr_sector, prev_sector, sectors_visited)

            curr_xy = (vehicle.x, vehicle.y)
            if (
                _crossed_start_line(prev_xy, curr_xy, track.start_line)
                and sectors_visited == {0, 1, 2, 3}
                and (sim_time - last_lap_ts) > 5.0
            ):
                laps_completed += 1
                last_lap_ts = sim_time
                sectors_visited = {curr_sector}
            prev_xy = curr_xy
    finally:
        brain.close()

    collisions = int(vehicle.collision_count) + int(vehicle.obstacle_collision_count)
    avg_speed_mps = (distance_m / sim_time) if sim_time > 0.0 else 0.0
    if len(steer_history) >= 2:
        steer_rates = np.diff(np.asarray(steer_history, dtype=np.float64)) / dt_f
        steer_rms_rate_deg_s = math.degrees(float(np.sqrt(np.mean(steer_rates * steer_rates))))
    else:
        steer_rms_rate_deg_s = 0.0

    return {
        "ok": bool(collisions == 0),
        "collisions": collisions,
        "laps_completed": int(laps_completed),
        "avg_speed_mps": round(avg_speed_mps, 3),
        "steer_rms_rate_deg_s": round(steer_rms_rate_deg_s, 3),
        "sim_time_sec": round(sim_time, 3),
    }
