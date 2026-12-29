"""
Sim-to-Real stress harness: sensor latency buffering, LiDAR dropout/noise
corruption, servo deadband/lag/slew imperfections, and slip-aware steering
compensation for evaluating closed-loop RC autonomy under realistic actuation
and sensing degradations.
"""

from collections import deque
import math
from typing import Any, Deque, Dict, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np

from config import load_config
from core.fault_and_delay import MultiSensorFaultDetector, ObservationDelayCompensator  # noqa: F401
from core_racing_brain import CoreRacingBrain
from track_and_physics import AckermannVehicle, LiDAR2D, Obstacle, RaceTrack, RealismConfig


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
    Estimates understeer slip deficit and oversteer excess yaw against a
    servo-lag-compensated Ackermann kinematic yaw rate, providing bounded
    slip-aware steering compensation and symmetric countersteer damping above 1.5 m/s.
    """

    def __init__(
        self,
        wheelbase_m: float = 0.32,
        understeer_gradient: float = 0.015,
        max_gain: float = 1.25,
        servo_tau_sec: float = 0.03,
        min_gain: float = 0.55,
        oversteer_damping: float = 0.35,
        countersteer_gain: float = 0.06,
    ) -> None:
        self.wheelbase_m: float = max(1e-3, float(wheelbase_m))
        self.understeer_gradient: float = max(0.0, float(understeer_gradient))
        self.max_gain: float = max(1.0, float(max_gain))
        self.servo_tau_sec: float = max(0.0, float(servo_tau_sec))
        self.min_gain: float = min(1.0, max(0.1, float(min_gain)))
        self.oversteer_damping: float = max(0.0, float(oversteer_damping))
        self.countersteer_gain: float = max(0.0, float(countersteer_gain))
        self._filtered_steer: float = 0.0
        self.last_estimate: Optional[Dict[str, float]] = None

    def reset(self) -> None:
        self._filtered_steer = 0.0
        self.last_estimate = None

    def update(
        self,
        cmd_steer_rad: float,
        speed_mps: float,
        measured_yaw_rate_rad_s: float,
        dt: Optional[float] = None,
    ) -> Dict[str, float]:
        """Compute servo-lag-compensated expected yaw rate, slip residual, and gain/damping."""
        steer = max(-1.4, min(1.4, float(cmd_steer_rad)))
        if dt is not None and float(dt) > 0.0 and self.servo_tau_sec > 0.0:
            alpha = 1.0 - math.exp(-float(dt) / self.servo_tau_sec)
            self._filtered_steer += alpha * (steer - self._filtered_steer)
            eff_steer = self._filtered_steer
        else:
            self._filtered_steer = steer
            eff_steer = steer

        speed = float(speed_mps)
        meas_yaw = float(measured_yaw_rate_rad_s)
        expected_yaw = (speed / self.wheelbase_m) * math.tan(eff_steer)

        slip_residual_ratio = 0.0
        oversteer_ratio = 0.0
        gain = 1.0
        countersteer_rad = 0.0
        understeer_detected = False
        oversteer_detected = False

        abs_exp = abs(expected_yaw)
        abs_meas = abs(meas_yaw)
        same_or_zero = (abs_exp < 1e-3) or (meas_yaw * expected_yaw >= 0.0)

        if abs_exp >= 1e-3 and abs(speed) > 0.1 and same_or_zero and abs_meas <= abs_exp:
            turn_sign = 1.0 if expected_yaw >= 0.0 else -1.0
            deficit = max(0.0, abs_exp - meas_yaw * turn_sign)
            slip_residual_ratio = min(1.5, deficit / max(abs_exp, 0.25))
            if speed > 1.5 and slip_residual_ratio > 0.0:
                gain = min(
                    self.max_gain,
                    max(1.0, 1.0 + self.understeer_gradient * (speed * speed) * slip_residual_ratio),
                )
                understeer_detected = gain > 1.0
        elif speed > 1.5 and (not same_or_zero or abs_meas > abs_exp + 1e-3):
            excess = abs(meas_yaw - expected_yaw) if not same_or_zero else (abs_meas - abs_exp)
            oversteer_ratio = min(1.5, excess / max(abs_exp, 0.25))
            gain = max(self.min_gain, min(1.0, 1.0 - self.oversteer_damping * oversteer_ratio))
            countersteer_raw = -self.countersteer_gain * (meas_yaw - expected_yaw) / max(1.0, speed)
            countersteer_rad = max(-0.18, min(0.18, countersteer_raw))
            oversteer_detected = True

        result = {
            "expected_yaw_rate_rad_s": float(expected_yaw),
            "measured_yaw_rate_rad_s": float(meas_yaw),
            "effective_steer_rad": float(eff_steer),
            "slip_residual_ratio": float(slip_residual_ratio),
            "oversteer_ratio": float(oversteer_ratio),
            "compensation_gain": float(gain),
            "countersteer_rad": float(countersteer_rad),
            "understeer_detected": 1.0 if understeer_detected else 0.0,
            "oversteer_detected": 1.0 if oversteer_detected else 0.0,
        }
        self.last_estimate = result
        return result

    def slip_compensated_steer(
        self,
        cmd_steer_rad: float,
        speed_mps: float,
        measured_yaw_rate_rad_s: float,
        max_steer_rad: float = 0.454,
        dt: Optional[float] = None,
    ) -> float:
        """Return bounded slip-compensated or oversteer-damped steering angle above 1.5 m/s."""
        est = self.update(cmd_steer_rad, speed_mps, measured_yaw_rate_rad_s, dt=dt)
        max_s = max(0.0, float(max_steer_rad))
        compensated = float(cmd_steer_rad) * est["compensation_gain"] + est["countersteer_rad"]
        return float(max(-max_s, min(max_s, compensated)))


def _crossed_start_line(
    prev_xy: Tuple[float, float],
    curr_xy: Tuple[float, float],
    start_line: Tuple[Tuple[float, float], Tuple[float, float]],
) -> bool:
    """Detect directed forward crossing across an arbitrary oriented start/finish segment."""
    (x1, y1), (x2, y2) = start_line
    sx = float(x2) - float(x1)
    sy = float(y2) - float(y1)
    dx = float(curr_xy[0]) - float(prev_xy[0])
    dy = float(curr_xy[1]) - float(prev_xy[1])

    # Positive cross product (d x s > 0) matches forward crossing of (inner -> outer) segments.
    denom = dx * sy - dy * sx
    if denom <= 1e-9:
        return False

    rx = float(x1) - float(prev_xy[0])
    ry = float(y1) - float(prev_xy[1])
    t = (rx * sy - ry * sx) / denom
    u = (rx * dy - ry * dx) / denom
    return (1e-9 < t <= 1.0 + 1e-9) and (-1e-9 <= u <= 1.0 + 1e-9)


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


def corrupt_camera_frame(
    frame_bgr: Optional[np.ndarray],
    drop_prob: float = 0.10,
    blur_sigma: float = 0.0,
    brightness_jitter: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> Optional[np.ndarray]:
    """
    Simulate realistic camera frame drops, optical defocus blur, and exposure
    brightness jitter deterministically via ``rng``. Returns ``None`` when dropped.
    """
    if frame_bgr is None:
        return None
    generator = rng if rng is not None else np.random.default_rng()
    p_drop = float(np.clip(drop_prob, 0.0, 1.0))
    if p_drop > 0.0 and float(generator.random()) < p_drop:
        return None

    out = np.asarray(frame_bgr, dtype=np.uint8).copy()
    sigma = max(0.0, float(blur_sigma))
    if sigma > 0.0:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma, sigmaY=sigma)
    b_jit = max(0.0, float(brightness_jitter))
    if b_jit > 0.0:
        delta = float(generator.normal(0.0, b_jit))
        out = np.clip(out.astype(np.float32) + delta, 0.0, 255.0).astype(np.uint8)
    return out


def corrupt_wheel_encoder_speed(
    true_speed_mps: float,
    slip_scale: float = 1.0,
    noise_std_mps: float = 0.05,
    dropout_prob: float = 0.02,
    prev_speed_mps: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """
    Simulate wheel-encoder slip scaling, Gaussian velocity noise, and packet-freeze
    dropouts returning ``prev_speed_mps``.
    """
    generator = rng if rng is not None else np.random.default_rng()
    p_drop = float(np.clip(dropout_prob, 0.0, 1.0))
    if p_drop > 0.0 and float(generator.random()) < p_drop:
        return float(prev_speed_mps)

    val = float(true_speed_mps) * float(slip_scale)
    std = max(0.0, float(noise_std_mps))
    if std > 0.0:
        val += float(generator.normal(0.0, std))
    if float(true_speed_mps) >= 0.0:
        val = max(0.0, val)
    return float(val)


class _NoOpDetector:
    """Lightweight stub detector for non-ONNX stress tests."""

    active_provider: str = "NONE"
    last_infer_ms: float = 0.0
    has_stage2_cls: bool = False

    def infer(self, frame_bgr: Any) -> list:
        _ = frame_bgr
        return []

    def detect(self, frame_bgr: Any) -> list:
        return self.infer(frame_bgr)

    @staticmethod
    def get_intrinsics(img_w: int, img_h: int) -> Tuple[float, float]:
        fx = (float(img_w) / 2.0) / math.tan(math.radians(87.0 / 2.0))
        return fx, float(img_w) / 2.0


def run_sim_to_real_stress_test(
    delay_sec: float = 0.05,
    dropout_prob: float = 0.05,
    noise_std_m: float = 0.04,
    deadband_rad: float = 0.008,
    sim_sec: float = 20.0,
    dt: float = 0.02,
    seed: int = 42,
    use_slip_compensation: bool = True,
    with_obstacles: bool = False,
    with_camera: bool = False,
    camera_delay_sec: float = 0.08,
    camera_drop_prob: float = 0.12,
    camera_blur_sigma: float = 0.0,
    encoder_slip_scale: float = 1.0,
    encoder_noise_std_mps: float = 0.0,
    encoder_dropout_prob: float = 0.0,
    use_onnx: bool = True,
) -> Dict[str, Any]:
    """
    Execute a closed-loop Sim-to-Real stress test under sensor latency, LiDAR
    noise/dropout, realistic vehicle tire/ESC/servo physics, extra servo
    stiction/lag perturbations, and optional multi-sensor camera/encoder/obstacle faults.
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
    brain = CoreRacingBrain(
        cfg=cfg,
        strict_sensor_only=True,
        async_inference=False,
        detector=None if use_onnx else _NoOpDetector(),
    )
    brain.reset_launch_grace(2.2)

    obstacles = []
    if with_obstacles:
        cl = track.cl_arr
        n_cl = len(cl)
        for k, frac in enumerate((0.18, 0.36, 0.58, 0.78)):
            idx = int(frac * n_cl) % n_cl
            tx, ty = float(track.tangents[idx, 0]), float(track.tangents[idx, 1])
            nx, ny = -ty, tx
            lat_off = 0.45 if (k % 2) == 0 else -0.45
            ox = float(cl[idx, 0]) + lat_off * nx
            oy = float(cl[idx, 1]) + lat_off * ny
            if math.hypot(ox - 3.5, oy - 2.2) > 4.0:
                obstacles.append(Obstacle(100 + k, 2, x=ox, y=oy))

    renderer = None
    cam_buffer = SensorLatencyBuffer(delay_sec=camera_delay_sec) if with_camera else None
    if with_camera:
        from camera_3d_renderer import Camera3DRenderer

        renderer = Camera3DRenderer(cfg=cfg)
    cam_rendered = 0
    cam_dropped = 0
    last_cam_frame: Optional[np.ndarray] = None

    encoder_faults_active = (
        abs(float(encoder_slip_scale) - 1.0) > 1e-9
        or float(encoder_noise_std_mps) > 0.0
        or float(encoder_dropout_prob) > 0.0
    )
    prev_enc_speed = 0.0

    rng = np.random.default_rng(int(seed))
    latency_buffer = SensorLatencyBuffer(delay_sec=delay_sec)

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
        for step_idx in range(num_steps):
            raw_ranges, _, _ = lidar.scan(
                vehicle.x,
                vehicle.y,
                vehicle.heading,
                track.wall_segments,
                obstacles,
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

            delayed_cam_frame: Optional[np.ndarray] = None
            if renderer is not None and cam_buffer is not None:
                if (step_idx % 2) == 0:
                    cam_raw, _ = renderer.render(
                        vehicle.x,
                        vehicle.y,
                        vehicle.heading,
                        track,
                        obstacles,
                        realism=realism_cfg,
                        rng=rng,
                        speed_mps=vehicle.speed,
                        yaw_rate_rps=vehicle.yaw_rate_rps,
                        pitch_offset_deg=vehicle.camera_pitch_offset_deg,
                    )
                    cam_rendered += 1
                    cam_corrupted = corrupt_camera_frame(
                        cam_raw,
                        drop_prob=camera_drop_prob,
                        blur_sigma=camera_blur_sigma,
                        brightness_jitter=4.0 if camera_drop_prob > 0.0 else 0.0,
                        rng=rng,
                    )
                    if cam_corrupted is None:
                        cam_dropped += 1
                    cam_buffer.push(sim_time, cam_corrupted)
                delayed_cam_frame = cam_buffer.pop_delayed(sim_time, default=last_cam_frame)
                last_cam_frame = delayed_cam_frame

            reported_speed = float(vehicle.speed)
            if encoder_faults_active:
                reported_speed = corrupt_wheel_encoder_speed(
                    reported_speed,
                    slip_scale=encoder_slip_scale,
                    noise_std_mps=encoder_noise_std_mps,
                    dropout_prob=encoder_dropout_prob,
                    prev_speed_mps=prev_enc_speed,
                    rng=rng,
                )
                prev_enc_speed = reported_speed

            imu_yaw_rate: Optional[float] = None
            if use_slip_compensation:
                imu = vehicle.read_imu(rng=rng)
                imu_yaw_rate = float(imu["yaw_rate_rps"])

            ctrl = brain.compute_lidar_camera_control(
                ranges=delayed_ranges,
                angle_min=float(lidar.relative_angles[0]),
                angle_max=float(lidar.relative_angles[-1]),
                current_speed_mps=reported_speed,
                camera_frame_bgr=delayed_cam_frame,
                dt=dt_f,
                yaw_rate_rad_s=imu_yaw_rate,
            )

            cmd_steer = float(ctrl.steering_rad)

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
            vehicle.update(dt_f, track, obstacles=obstacles)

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
        "multi_sensor_faults": {
            "with_obstacles": bool(with_obstacles),
            "obstacles_count": len(obstacles),
            "with_camera": bool(with_camera),
            "camera_frames_rendered": int(cam_rendered),
            "camera_frames_dropped": int(cam_dropped),
            "encoder_faults_active": bool(encoder_faults_active),
        },
    }

