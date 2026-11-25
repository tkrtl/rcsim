#!/usr/bin/env python3
"""
Resmi F1TENTH Gym (f1tenth_gym v1.0.0) Native Windows 11 & AI Rakip Yarış Koşucusu.

Resmi F1 pistlerinde (Spielberg, Monza, Austin, Budapest vb.) 1080 ışınlı 270°
2B LiDAR verisiyle `CoreRacingBrain` otonom yarış çekirdeğini koşturur; isteğe bağlı
Pure-Pursuit AI rakiplerle kafa kafaya (head-to-head) geçiş senaryoları sunar.
"""

import argparse
import json
import math
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import configure_windows_console_utf8, has_gui_display, load_config
from core_racing_brain import CoreRacingBrain
from perception_tracker import LidarRivalTracker

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover - f1tenth_gym opsiyonel dış kurulum
    gym = None


def compute_pure_pursuit_control(
    pose_x: float,
    pose_y: float,
    pose_theta: float,
    xs: np.ndarray,
    ys: np.ndarray,
    vxs: Optional[np.ndarray],
    wheelbase: float = 0.3302,
    lookahead_m: float = 1.15,
    s_min: float = -0.4189,
    s_max: float = 0.4189,
    max_speed: float = 4.6,
    scan: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """AI rakip araçlar için pist merkez/yarış çizgisi üzerinde Pure-Pursuit kontrolü üretir."""
    n = len(xs)
    if n < 2:
        return 0.0, 2.0

    dx_all = xs - pose_x
    dy_all = ys - pose_y
    d2 = dx_all * dx_all + dy_all * dy_all
    closest_idx = int(np.argmin(d2))

    target_idx = closest_idx
    min_d = math.sqrt(float(d2[closest_idx]))
    if min_d <= lookahead_m:
        for offset in range(1, n):
            cand = (closest_idx + offset) % n
            if math.hypot(float(xs[cand] - pose_x), float(ys[cand] - pose_y)) >= lookahead_m:
                target_idx = cand
                break

    gx = float(xs[target_idx]) - pose_x
    gy = float(ys[target_idx]) - pose_y
    cos_t = math.cos(pose_theta)
    sin_t = math.sin(pose_theta)
    local_x = cos_t * gx + sin_t * gy
    local_y = -sin_t * gx + cos_t * gy
    dist2 = max(1e-4, local_x * local_x + local_y * local_y)
    curvature = (2.0 * local_y) / dist2
    steer = float(np.clip(math.atan(wheelbase * curvature), s_min, s_max))

    base_v = float(vxs[target_idx]) * 0.72 if (vxs is not None and len(vxs) == n) else max_speed
    target_spd = min(max_speed, max(1.4, base_v) * math.exp(-0.9 * abs(steer)))

    if scan is not None and len(scan) > 20:
        mid = len(scan) // 2
        span = max(3, len(scan) // 16)
        front_min = float(np.min(scan[max(0, mid - span) : min(len(scan), mid + span + 1)]))
        if front_min < 1.1:
            target_spd = min(target_spd, max(0.8, 1.5 * front_min))

    return steer, target_spd


def _nearest_rival_rel_xy(
    ego_x: float,
    ego_y: float,
    ego_theta: float,
    poses_x: np.ndarray,
    poses_y: np.ndarray,
    ego_idx: int = 0,
) -> Optional[Tuple[float, float]]:
    if len(poses_x) <= 1:
        return None
    best_dist = float("inf")
    best_rel: Optional[Tuple[float, float]] = None
    cos_t = math.cos(ego_theta)
    sin_t = math.sin(ego_theta)
    for idx in range(len(poses_x)):
        if idx == ego_idx:
            continue
        dx = float(poses_x[idx]) - ego_x
        dy = float(poses_y[idx]) - ego_y
        dist = math.hypot(dx, dy)
        if dist < best_dist:
            best_dist = dist
            rel_x = cos_t * dx + sin_t * dy
            rel_y = -sin_t * dx + cos_t * dy
            best_rel = (rel_x, rel_y)
    return best_rel


def _ensure_f1tenth_map_compat(map_name: str) -> None:
    """
    api.f1tenth.org arşivleri `<Map>.yaml` adıyla açılır; `f1tenth_gym` v1.0.0 ise
    `<Map>_map.yaml` bekler. Eksikse yerel uyumluluk kopyası oluşturur.
    """
    try:
        from f1tenth_gym.envs.track.utils import find_track_dir
    except Exception:
        return
    try:
        track_dir = find_track_dir(map_name)
    except Exception:
        return
    expected_yaml = track_dir / f"{track_dir.stem}_map.yaml"
    if expected_yaml.exists():
        return
    for cand in (track_dir / f"{track_dir.stem}.yaml", track_dir / f"{map_name}.yaml"):
        if cand.exists():
            shutil.copyfile(str(cand), str(expected_yaml))
            return


def run_f1tenth_race(
    map_name: str = "Spielberg",
    rivals: int = 0,
    target_laps: int = 2,
    max_steps: int = 12000,
    max_speed: float = 6.5,
    headless: bool = False,
    seed: int = 42,
    verbose: bool = True,
    oracle_rival: bool = False,
) -> Dict[str, Any]:
    """Resmi F1TENTH Gym ortamında yarış koşturur ve özet metrik sözlüğü döndürür."""
    if gym is None:
        raise RuntimeError("gymnasium kurulu değil. Kurulum: .\\.venv\\Scripts\\python.exe scripts\\install_official_sims.py --f1tenth")

    try:
        import f1tenth_gym  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "f1tenth_gym kurulu değil. Kurulum: .\\.venv\\Scripts\\python.exe scripts\\install_official_sims.py --f1tenth"
        ) from exc

    cfg = load_config()
    _ensure_f1tenth_map_compat(map_name)
    num_agents = 1 + max(0, int(rivals))
    use_gui = (not headless) and has_gui_display()
    render_mode = "human" if use_gui else None
    timestep = 0.01

    env = gym.make(
        "f1tenth_gym:f1tenth-v0",
        config={
            "map": map_name,
            "num_agents": num_agents,
            "timestep": timestep,
            "integrator": "rk4",
            "control_input": ["speed", "steering_angle"],
            "model": "st",
            "observation_config": {"type": "original"},
            "reset_config": {"type": "rl_random_static"},
            "seed": int(seed),
        },
        render_mode=render_mode,
    )

    unwrapped = env.unwrapped
    params = dict(getattr(unwrapped, "params", {}) or {})
    s_min = float(params.get("s_min", -0.4189))
    s_max = float(params.get("s_max", 0.4189))
    v_min = float(params.get("v_min", -5.0))
    v_max_env = float(params.get("v_max", 20.0))
    wheelbase = float(params.get("lf", 0.15875)) + float(params.get("lr", 0.17145))

    scan_sim = unwrapped.sim.agents[0].scan_simulator
    scan_fov_rad = float(getattr(scan_sim, "fov", 4.7))
    scan_max_range = float(getattr(scan_sim, "max_range", 30.0))

    brain = CoreRacingBrain(
        v_max_mps=min(float(max_speed), v_max_env),
        max_steer_rad=abs(s_max),
        max_lidar_range_m=min(15.0, scan_max_range),
        async_inference=False,
        cfg=cfg,
    )
    lidar_rival_tracker = None if oracle_rival else LidarRivalTracker()
    scan_angles: Optional[np.ndarray] = None

    track = getattr(unwrapped, "track", None)
    if use_gui and track is not None and getattr(track, "raceline", None) is not None:
        try:
            unwrapped.add_render_callback(track.raceline.render_waypoints)
        except Exception:
            pass

    line = None
    if track is not None:
        line = getattr(track, "raceline", None) or getattr(track, "centerline", None)
    rival_xs = np.asarray(line.xs, dtype=np.float32) if line is not None else np.zeros(0, dtype=np.float32)
    rival_ys = np.asarray(line.ys, dtype=np.float32) if line is not None else np.zeros(0, dtype=np.float32)
    rival_vxs = np.asarray(line.vxs, dtype=np.float32) if (line is not None and getattr(line, "vxs", None) is not None) else None

    obs, _info = env.reset(seed=int(seed))
    if use_gui:
        env.render()

    t_wall0 = time.perf_counter()
    steps = 0
    sim_time = 0.0
    ego_collisions = 0
    ego_laps = 0
    prev_lap_time = 0.0
    lap_durations: List[float] = []
    speeds: List[float] = []
    last_log_step = 0

    try:
        while steps < int(max_steps):
            scans = obs["scans"]
            poses_x = obs["poses_x"]
            poses_y = obs["poses_y"]
            poses_theta = obs["poses_theta"]
            vels_x = obs["linear_vels_x"]
            lap_counts = obs["lap_counts"]
            lap_times = obs["lap_times"]
            collisions = obs["collisions"]

            ego_scan = np.asarray(scans[0], dtype=np.float32)
            ego_speed = float(vels_x[0])
            speeds.append(ego_speed)
            if oracle_rival:
                opp_rel = _nearest_rival_rel_xy(
                    float(poses_x[0]),
                    float(poses_y[0]),
                    float(poses_theta[0]),
                    poses_x,
                    poses_y,
                    ego_idx=0,
                )
            else:
                if scan_angles is None or len(scan_angles) != len(ego_scan):
                    scan_angles = np.linspace(
                        -0.5 * scan_fov_rad, 0.5 * scan_fov_rad, len(ego_scan), dtype=np.float32
                    )
                ego_yaw_rate = float(obs["ang_vels_z"][0]) if "ang_vels_z" in obs else 0.0
                opp_rel = lidar_rival_tracker.update(
                    ego_scan,
                    scan_angles,
                    current_speed_mps=ego_speed,
                    yaw_rate_rad_s=ego_yaw_rate,
                    dt=timestep,
                )

            ctrl = brain.compute_lidar_camera_control(
                ranges=ego_scan,
                angle_min=-0.5 * scan_fov_rad,
                angle_max=0.5 * scan_fov_rad,
                current_speed_mps=ego_speed,
                camera_frame_bgr=None,
                opponent_rel_xy=opp_rel,
                dt=timestep,
            )

            actions = np.zeros((num_agents, 2), dtype=np.float32)
            actions[0, 0] = float(np.clip(ctrl.steering_rad, s_min, s_max))
            actions[0, 1] = float(np.clip(ctrl.target_speed_mps, max(-1.5, v_min), min(max_speed, v_max_env)))

            for r_idx in range(1, num_agents):
                r_scan = np.asarray(scans[r_idx], dtype=np.float32)
                r_steer, r_spd = compute_pure_pursuit_control(
                    pose_x=float(poses_x[r_idx]),
                    pose_y=float(poses_y[r_idx]),
                    pose_theta=float(poses_theta[r_idx]),
                    xs=rival_xs,
                    ys=rival_ys,
                    vxs=rival_vxs,
                    wheelbase=wheelbase,
                    s_min=s_min,
                    s_max=s_max,
                    max_speed=min(4.8, max_speed * 0.72),
                    scan=r_scan,
                )
                actions[r_idx, 0] = r_steer
                actions[r_idx, 1] = r_spd

            obs, reward, done, truncated, _info = env.step(actions)
            steps += 1
            sim_time += float(reward)

            if use_gui:
                try:
                    env.render()
                except Exception:
                    break

            cur_laps = int(obs["lap_counts"][0])
            cur_lap_t = float(obs["lap_times"][0])
            if cur_laps > ego_laps:
                lap_dur = cur_lap_t - prev_lap_time if cur_lap_t > prev_lap_time else sim_time
                prev_lap_time = cur_lap_t
                lap_durations.append(round(lap_dur, 3))
                ego_laps = cur_laps
                if verbose:
                    print(f"[F1TENTH] {map_name} | Tur {ego_laps}/{target_laps} tamamlandı ({lap_dur:.2f}s)")

            if float(obs["collisions"][0]) > 0.0:
                ego_collisions += 1
                if verbose:
                    print(f"[F1TENTH] {map_name} | Çarpışma tespit edildi (adim={steps}, sim_t={sim_time:.2f}s)")
                break

            if verbose and (steps - last_log_step) >= 200:
                last_log_step = steps
                print(
                    f"[F1TENTH] t={sim_time:5.1f}s | Tur: {ego_laps}/{target_laps} | "
                    f"Hiz: {ego_speed:.2f} m/s | Steer: {math.degrees(ctrl.steering_rad):+.1f}d | {ctrl.status_text}"
                )

            if ego_laps >= int(target_laps) or bool(done) or bool(truncated):
                break
    finally:
        brain.close()
        env.close()

    wall_time = round(time.perf_counter() - t_wall0, 3)
    best_lap = min(lap_durations) if lap_durations else None
    report = {
        "ok": bool(ego_collisions == 0 and ego_laps >= int(target_laps)),
        "map": map_name,
        "rivals": max(0, int(rivals)),
        "target_laps": int(target_laps),
        "laps_completed": int(ego_laps),
        "lap_times_sec": lap_durations,
        "best_lap_sec": best_lap,
        "collisions": int(ego_collisions),
        "steps": int(steps),
        "sim_time_sec": round(sim_time, 3),
        "avg_speed_mps": round(float(np.mean(speeds)) if speeds else 0.0, 3),
        "max_speed_mps": round(float(np.max(speeds)) if speeds else 0.0, 3),
        "wall_time_sec": wall_time,
        "headless": not use_gui,
    }
    return report


def main(argv: Optional[List[str]] = None) -> int:
    configure_windows_console_utf8()
    parser = argparse.ArgumentParser(description="Resmi F1TENTH Gym (Spielberg, Monza, Austin vb.) yarış koşucusu")
    parser.add_argument("--map", default="Spielberg", help="Resmi F1TENTH pisti (örn. Spielberg, Monza, Austin, Budapest)")
    parser.add_argument("--rivals", type=int, default=0, help="Pure-Pursuit AI rakip araç sayısı (0..2)")
    parser.add_argument("--laps", type=int, default=2, help="Hedef tur sayısı (varsayılan: 2)")
    parser.add_argument("--max-steps", type=int, default=12000, help="Azami simülasyon adımı (varsayılan: 12000 = 120s)")
    parser.add_argument("--max-speed", type=float, default=6.5, help="Azami hedef hız m/s")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true", help="Pencere açmadan maksimum hızda koştur")
    parser.add_argument("--oracle-rival", action="store_true", help="Rakip pozisyonu için saf LiDAR yerine simülatör oracle poses_x/poses_y kullan")
    parser.add_argument("--json", action="store_true", help="Sonucu JSON yazdır")
    args = parser.parse_args(argv)

    rep = run_f1tenth_race(
        map_name=args.map,
        rivals=args.rivals,
        target_laps=args.laps,
        max_steps=args.max_steps,
        max_speed=args.max_speed,
        headless=args.headless,
        seed=args.seed,
        verbose=not args.json,
        oracle_rival=args.oracle_rival,
    )
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print("=" * 72)
        print(
            f" F1TENTH GYM OZET | ok={rep['ok']} | map={rep['map']} | "
            f"laps={rep['laps_completed']}/{rep['target_laps']} | col={rep['collisions']} | "
            f"best_lap={rep['best_lap_sec']}s | avg_v={rep['avg_speed_mps']} m/s | wall={rep['wall_time_sec']}s"
        )
        print("=" * 72)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
