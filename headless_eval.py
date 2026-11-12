"""
Headless pist değerlendirme aracı: tur süresi, en iyi tur, ortalama hız ve
bariyer çarpışma sayısını kamera/Pygame olmadan raporlar.

Kullanım:
    python headless_eval.py --seconds 60
    python headless_eval.py --seconds 30 --json
"""

import argparse
import json
import math

import numpy as np

from config import load_config
from fusion_and_controller import SensorFusionAndController
from track_and_physics import AckermannVehicle, LiDAR2D, RaceTrack


def _crossed_start_line(prev_xy, curr_xy, start_line):
    """x=3.5 dikey başlangıç çizgisini ileri yönde kesmeyi tespit eder."""
    (x1, y1), (x2, y2) = start_line
    if abs(x2 - x1) > abs(y2 - y1):
        return False
    line_x = x1
    y_lo, y_hi = min(y1, y2), max(y1, y2)
    px, py = prev_xy
    cx, cy = curr_xy
    if not (px < line_x <= cx):
        return False
    denom = (cx - px) if abs(cx - px) > 1e-9 else 1e-9
    y_cross = py + (cy - py) * ((line_x - px) / denom)
    return y_lo <= y_cross <= y_hi


def run_headless_evaluation(
    max_seconds=None,
    dt=None,
    max_steps=None,
    target_laps=None,
    cfg=None,
    verbose=False,
):
    """Saf LiDAR + FTG kontrolcüsü ile pisti simüle eder ve metrik raporu döndürür."""
    cfg = cfg or load_config()
    eval_cfg = cfg.get("evaluation", {})
    max_seconds = float(eval_cfg.get("max_seconds", 60.0) if max_seconds is None else max_seconds)
    dt = float(eval_cfg.get("dt_sec", 0.02) if dt is None else dt)

    track = RaceTrack(cfg=cfg)
    vehicle = AckermannVehicle(x=3.5, y=2.2, heading=0.0, cfg=cfg)
    lidar = LiDAR2D(cfg=cfg)
    controller = SensorFusionAndController(cfg=cfg)
    obstacles = []

    lap_times = []
    last_lap_ts = 0.0
    prev_xy = (vehicle.x, vehicle.y)
    sim_time = 0.0
    distance_m = 0.0
    steps = 0
    max_steps = int(max_steps) if max_steps is not None else int(max_seconds / dt) + 1

    while steps < max_steps and sim_time < max_seconds:
        ranges, _, _ = lidar.scan(
            vehicle.x, vehicle.y, vehicle.heading, track.wall_segments, obstacles
        )
        controller.update_controller(
            dt=dt,
            vehicle=vehicle,
            lidar_ranges=ranges,
            fused_objects=[],
            is_autonomous=True,
            track=track,
            obstacles=obstacles,
            camera_frame_bgr=None,
            white_line_mode=False,
        )
        vehicle.update(dt, track)

        sim_time += dt
        steps += 1
        distance_m += abs(vehicle.speed) * dt

        curr_xy = (vehicle.x, vehicle.y)
        if _crossed_start_line(prev_xy, curr_xy, track.start_line) and sim_time - last_lap_ts > 5.0:
            lap_duration = sim_time - last_lap_ts
            lap_times.append(round(lap_duration, 3))
            last_lap_ts = sim_time
            if verbose:
                print(
                    f"[headless] Tur {len(lap_times)}: {lap_duration:.2f}s "
                    f"(t={sim_time:.2f}s) | Çarpışma: {vehicle.collision_count}"
                )
            if target_laps is not None and len(lap_times) >= int(target_laps):
                prev_xy = curr_xy
                break
        prev_xy = curr_xy

    best_lap = min(lap_times) if lap_times else None
    avg_lap = (sum(lap_times) / len(lap_times)) if lap_times else None
    return {
        "sim_time_sec": round(sim_time, 3),
        "steps": steps,
        "distance_m": round(distance_m, 2),
        "laps_completed": len(lap_times),
        "lap_times_sec": lap_times,
        "best_lap_sec": round(best_lap, 3) if best_lap is not None else None,
        "average_lap_sec": round(avg_lap, 3) if avg_lap is not None else None,
        "collisions": int(vehicle.collision_count),
        "average_speed_mps": round(distance_m / sim_time, 3) if sim_time > 0 else 0.0,
        "finished": bool(lap_times),
    }


def main():
    parser = argparse.ArgumentParser(description="Headless RC pist değerlendirmesi")
    parser.add_argument("--seconds", type=float, default=None, help="Maksimum simülasyon süresi (saniye)")
    parser.add_argument("--steps", type=int, default=None, help="Maksimum adım sayısı")
    parser.add_argument("--laps", type=int, default=None, help="Belirtilen tur sayısında dur")
    parser.add_argument("--json", action="store_true", help="Raporu JSON olarak yazdır")
    parser.add_argument("--verbose", action="store_true", help="Her turda ilerleme yazdır")
    args = parser.parse_args()

    report = run_headless_evaluation(
        max_seconds=args.seconds,
        max_steps=args.steps,
        target_laps=args.laps,
        verbose=args.verbose,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("=" * 62)
        print(" HEADLESS PİST DEĞERLENDİRME RAPORU")
        print("=" * 62)
        for key, value in report.items():
            print(f" {key:22s}: {value}")
        print("=" * 62)


if __name__ == "__main__":
    main()
