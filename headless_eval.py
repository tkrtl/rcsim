"""
Headless pist değerlendirme aracı: tur süresi, en iyi tur, ortalama hız,
yarışma puanı/derecesi ve bariyer/engel çarpışma sayısını farklı algılama
ve kontrol modlarında raporlar.

Kullanım:
    python headless_eval.py --seconds 60
    python headless_eval.py --seconds 30 --with-obstacles --with-camera
    python headless_eval.py --seconds 30 --brain core --with-obstacles
    python headless_eval.py --seconds 30 --white-line-mode --json
    python headless_eval.py --profile bfmc_smart_city --realism realistic --laps 1 --json
"""

import argparse
import json
import math
import os

import numpy as np

from competition_env import (
    COMPETITION_PROFILES,
    CompetitionProfile,
    CompetitionReferee,
    build_competition_scenario,
)
from config import configure_windows_console_utf8, load_config
from core_racing_brain import CoreRacingBrain
from fusion_and_controller import SensorFusionAndController, YOLOInferenceEngine
from track_and_physics import AckermannVehicle, LiDAR2D, Obstacle, RaceTrack, RealismConfig


def spawn_default_race_obstacles(track=None):
    """Pist üzerindeki varsayılan yarış engelleri, tabelalar ve dinamik katılımcıları oluşturur."""
    _ = track
    return [
        Obstacle(1, 0, x=12.0, y=2.2, heading=0.0, is_dynamic=True, meta={"wp_idx": 3, "speed": 2.2}),
        Obstacle(2, 1, x=8.5, y=2.0),
        Obstacle(3, 1, x=24.5, y=5.5),
        Obstacle(4, 1, x=13.5, y=7.6),
        Obstacle(5, 2, x=17.0, y=2.6),
        Obstacle(6, 2, x=17.2, y=1.8),
        Obstacle(7, 2, x=22.0, y=8.6),
        Obstacle(
            8,
            3,
            x=19.5,
            y=8.8,
            is_dynamic=True,
            meta={"patrol_dist": 1.6, "patrol_dir": 1, "patrol_origin": (19.5, 8.8)},
        ),
        Obstacle(9, 4, x=10.0, y=8.2),
        Obstacle(10, 5, x=20.2, y=9.6),
        Obstacle(11, 13, x=19.5, y=8.9),
        Obstacle(12, 8, x=6.0, y=1.4),
        Obstacle(13, 9, x=23.5, y=1.6),
        Obstacle(14, 7, x=15.5, y=8.0),
        Obstacle(15, 6, x=4.8, y=9.4),
        Obstacle(
            16,
            14,
            x=25.6,
            y=3.6,
            is_dynamic=True,
            meta={"light_state": "red", "cycle_timer": 0.0},
        ),
    ]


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


def _sector_index_for_pose(track, x: float, y: float, heading: float, total_len: float) -> int:
    s_m, _, _, _ = track.get_progress_s(x, y, heading)
    return min(3, max(0, int((float(s_m) / max(1e-6, total_len)) * 4.0)))


def _update_ordered_sectors(curr_sector: int, prev_sector: int, sectors_visited: set) -> int:
    """Sıralı 4 sektör tur doğrulaması; geri geçişte sahte tur sayımını engeller."""
    if curr_sector != prev_sector:
        if curr_sector == (prev_sector + 1) % 4:
            sectors_visited.add(curr_sector)
        elif curr_sector == (prev_sector - 1) % 4:
            sectors_visited.discard(prev_sector)
        else:
            sectors_visited.clear()
            sectors_visited.add(curr_sector)
    return curr_sector


def run_headless_evaluation(
    max_seconds=None,
    dt=None,
    max_steps=None,
    target_laps=None,
    cfg=None,
    verbose=False,
    with_obstacles=False,
    with_camera=False,
    white_line_mode=False,
    brain_type="fusion",
    use_onnx=False,
    profile="default",
    realism=None,
    seed=42,
    randomize=False,
):
    """Belirtilen kontrolcü ve senaryo ile pisti headless olarak simüle eder ve metrik raporu döndürür."""
    brain_key = str(brain_type or "fusion").strip().lower()
    if brain_key not in ("fusion", "core"):
        raise ValueError(f"Desteklenmeyen brain_type: {brain_type} (fusion veya core olmalı)")

    profile_key = str(profile or "default").strip().lower()
    if profile_key != "default" and profile_key not in COMPETITION_PROFILES:
        valid = ", ".join(("default", *sorted(COMPETITION_PROFILES)))
        raise ValueError(f"Desteklenmeyen profile: {profile} (geçerli: {valid})")

    if realism is None:
        resolved_realism = "ideal" if profile_key == "default" else "realistic"
    else:
        resolved_realism = str(realism).strip().lower()
    if resolved_realism not in ("ideal", "realistic"):
        raise ValueError(f"Desteklenmeyen realism: {resolved_realism} (ideal veya realistic olmalı)")

    cfg = cfg or load_config()
    eval_cfg = cfg.get("evaluation", {})
    max_seconds = float(eval_cfg.get("max_seconds", 60.0) if max_seconds is None else max_seconds)
    dt = float(eval_cfg.get("dt_sec", 0.02) if dt is None else dt)

    if profile_key != "default":
        scenario = build_competition_scenario(
            profile_name=profile_key,
            realism_mode=resolved_realism,
            seed=int(seed),
            randomize=bool(randomize),
            cfg=cfg,
        )
        track = scenario.track
        obstacles = scenario.obstacles
        realism_cfg = scenario.realism
        referee = scenario.referee
        rng = scenario.rng
        sx, sy, sh = scenario.spawn_pose
        vehicle = AckermannVehicle(x=sx, y=sy, heading=sh, cfg=cfg, realism=realism_cfg)
        effective_white_line = bool(white_line_mode or scenario.white_line_mode)
        lighting_preset = scenario.lighting_preset
        has_parking_bay = bool(scenario.profile.has_parking_bay)
        with_obstacles_flag = bool(with_obstacles or obstacles)
    else:
        track = RaceTrack(cfg=cfg)
        obstacles = spawn_default_race_obstacles(track) if with_obstacles else []
        realism_cfg = RealismConfig.from_config(cfg)
        realism_cfg.mode = resolved_realism
        rng = np.random.default_rng(int(seed))
        vehicle = AckermannVehicle(x=3.5, y=2.2, heading=0.0, cfg=cfg, realism=realism_cfg)
        effective_white_line = bool(white_line_mode)
        lighting_preset = realism_cfg.lighting_preset
        has_parking_bay = False
        with_obstacles_flag = bool(with_obstacles)
        default_profile = CompetitionProfile(
            name="default",
            display_name="Default Legacy Track",
            description="Standard 1:10 enclosed RC track",
            is_two_lane=False,
            white_line_mode=effective_white_line,
            right_lane_enforced=False,
            has_traffic_light=bool(with_obstacles),
            has_pedestrian=bool(with_obstacles),
            has_stop_sign=bool(with_obstacles),
            has_parking_bay=False,
            has_highway_zone=False,
            has_no_entry_zone=False,
        )
        referee = CompetitionReferee(profile=default_profile, track=track, obstacles=obstacles, cfg=cfg)

    lidar = LiDAR2D(cfg=cfg, realism=realism_cfg)

    # use_onnx=True ise kamera otomatik açılır ve GT kutuları pure_onnx=True ile gizlenir
    use_cam_render = bool(with_camera or effective_white_line or use_onnx)
    renderer = None
    if use_cam_render:
        from camera_3d_renderer import Camera3DRenderer

        renderer = Camera3DRenderer(cfg=cfg)

    controller = None
    yolo_engine = None
    brain = None
    if brain_key == "fusion":
        fx = renderer.fx if renderer is not None else None
        cx = renderer.cx if renderer is not None else None
        controller = SensorFusionAndController(fx=fx, cx=cx, cfg=cfg)
        if use_onnx:
            yolo_engine = YOLOInferenceEngine(cfg=cfg)
    else:
        brain = CoreRacingBrain(cfg=cfg, async_inference=False)
        brain.reset_launch_grace(2.2)

    lap_times = []
    last_lap_ts = 0.0
    prev_xy = (vehicle.x, vehicle.y)
    total_len = max(1e-6, float(track.total_track_length))
    prev_sector = _sector_index_for_pose(track, vehicle.x, vehicle.y, vehicle.heading, total_len)
    sectors_visited = {prev_sector}
    sim_time = 0.0
    distance_m = 0.0
    max_speed_mps = 0.0
    steps = 0
    max_steps = int(max_steps) if max_steps is not None else int(max_seconds / dt) + 1

    try:
        while steps < max_steps and sim_time < max_seconds:
            for obs in obstacles:
                try:
                    obs.update(dt, track, obstacles=obstacles, ego_vehicle=vehicle)
                except TypeError:
                    obs.update(dt, track, obstacles=obstacles)

            active_obstacles = [
                obs for obs in obstacles if not (effective_white_line and obs.cls_id == 2)
            ]
            ranges, _, _ = lidar.scan(
                vehicle.x,
                vehicle.y,
                vehicle.heading,
                track.wall_segments,
                active_obstacles,
                realism=realism_cfg,
                rng=rng,
            )

            cam_frame_bgr = None
            projected_boxes = []
            if renderer is not None:
                cam_frame_bgr, projected_boxes = renderer.render(
                    vehicle.x,
                    vehicle.y,
                    vehicle.heading,
                    track,
                    active_obstacles,
                    white_line_mode=effective_white_line,
                    realism=realism_cfg,
                    rng=rng,
                    speed_mps=vehicle.speed,
                    yaw_rate_rps=vehicle.yaw_rate_rps,
                    pitch_offset_deg=vehicle.camera_pitch_offset_deg,
                    lighting_preset=lighting_preset,
                )

            telemetry = None
            if brain_key == "fusion":
                fused_objects = []
                if use_cam_render:
                    if yolo_engine is not None and cam_frame_bgr is not None:
                        dets = yolo_engine.detect(
                            cam_frame_bgr,
                            projected_boxes,
                            pure_onnx=bool(use_onnx),
                        )
                    else:
                        dets = [
                            [
                                int(u1),
                                int(v1),
                                int(u2),
                                int(v2),
                                round(max(0.84, min(0.98, 0.97 - float(dist_m) * 0.015)), 2),
                                int(cid),
                            ]
                            for (u1, v1, u2, v2, cid, _obj_id, dist_m) in projected_boxes
                        ]
                    fused_objects = controller.fuse_camera_lidar(
                        dets, ranges, apply_tracking=True
                    )

                telemetry = controller.update_controller(
                    dt=dt,
                    vehicle=vehicle,
                    lidar_ranges=ranges,
                    fused_objects=fused_objects,
                    is_autonomous=True,
                    track=track,
                    obstacles=active_obstacles,
                    camera_frame_bgr=cam_frame_bgr,
                    white_line_mode=effective_white_line,
                    strict_stop_hold=(profile_key != "default"),
                    parking_maneuver_enabled=(profile_key != "default" and has_parking_bay),
                )
            else:
                ctrl = brain.compute_lidar_camera_control(
                    ranges=ranges,
                    angle_min=float(lidar.relative_angles[0]),
                    angle_max=float(lidar.relative_angles[-1]),
                    current_speed_mps=vehicle.speed,
                    camera_frame_bgr=cam_frame_bgr,
                    dt=dt,
                )
                vehicle.target_steer = float(ctrl.steering_rad)
                vehicle.target_speed = float(ctrl.target_speed_mps)
                vehicle.emergency_brake = bool(ctrl.emergency_brake)
                telemetry = {"active_sign_rule": ctrl.status_text}

            vehicle.update(dt, track, obstacles=active_obstacles)
            referee.step(dt, vehicle, track, active_obstacles, telemetry)

            sim_time += dt
            steps += 1
            distance_m += abs(vehicle.speed) * dt
            if vehicle.speed > max_speed_mps:
                max_speed_mps = float(vehicle.speed)

            curr_sector = _sector_index_for_pose(track, vehicle.x, vehicle.y, vehicle.heading, total_len)
            prev_sector = _update_ordered_sectors(curr_sector, prev_sector, sectors_visited)

            curr_xy = (vehicle.x, vehicle.y)
            if (
                _crossed_start_line(prev_xy, curr_xy, track.start_line)
                and sectors_visited == {0, 1, 2, 3}
                and sim_time - last_lap_ts > 5.0
            ):
                lap_duration = sim_time - last_lap_ts
                lap_times.append(round(lap_duration, 3))
                last_lap_ts = sim_time
                sectors_visited = {curr_sector}
                if verbose:
                    print(
                        f"[headless:{brain_key}] Tur {len(lap_times)}: {lap_duration:.2f}s "
                        f"(t={sim_time:.2f}s) | Duvar: {vehicle.collision_count} | Engel: {vehicle.obstacle_collision_count}"
                    )
                if target_laps is not None and len(lap_times) >= int(target_laps):
                    prev_xy = curr_xy
                    break
            prev_xy = curr_xy
    finally:
        if brain is not None:
            brain.close()

    ref_report = referee.get_report()
    best_lap = min(lap_times) if lap_times else None
    avg_lap = (sum(lap_times) / len(lap_times)) if lap_times else None
    wall_collisions = int(vehicle.collision_count)
    obstacle_collisions = int(vehicle.obstacle_collision_count)
    total_collisions = wall_collisions + obstacle_collisions
    active_provider = None
    if yolo_engine is not None:
        active_provider = getattr(yolo_engine, "active_provider", None)
    elif brain is not None and getattr(brain, "detector", None) is not None:
        active_provider = getattr(brain.detector, "active_provider", None)

    return {
        "profile": profile_key,
        "realism_mode": resolved_realism,
        "brain_type": brain_key,
        "with_obstacles": with_obstacles_flag,
        "with_camera": bool(use_cam_render),
        "white_line_mode": bool(effective_white_line),
        "use_onnx": bool(use_onnx),
        "active_provider": active_provider,
        "sim_time_sec": round(sim_time, 3),
        "steps": steps,
        "distance_m": round(distance_m, 2),
        "laps_completed": len(lap_times),
        "lap_times_sec": lap_times,
        "best_lap_sec": round(best_lap, 3) if best_lap is not None else None,
        "average_lap_sec": round(avg_lap, 3) if avg_lap is not None else None,
        "wall_collisions": wall_collisions,
        "obstacle_collisions": obstacle_collisions,
        "collisions": total_collisions,
        "average_speed_mps": round(distance_m / sim_time, 3) if sim_time > 0 else 0.0,
        "max_speed_mps": round(max_speed_mps, 3),
        "finished": bool(lap_times),
        "competition_score": ref_report["score"],
        "grade": ref_report["grade"],
        "violations": ref_report["violation_counts"],
        "bonuses": ref_report["compliance_counts"],
        "flags": ref_report["flags"],
        "disqualified": ref_report["disqualified"],
        "sector_times": ref_report["sector_times"],
        "right_lane_pct": ref_report["right_lane_adherence_pct"],
    }


def main():
    configure_windows_console_utf8()
    parser = argparse.ArgumentParser(description="Headless RC pist değerlendirmesi")
    parser.add_argument("--seconds", type=float, default=None, help="Maksimum simülasyon süresi (saniye)")
    parser.add_argument("--dt", type=float, default=None, help="Simülasyon zaman adımı (saniye)")
    parser.add_argument("--steps", type=int, default=None, help="Maksimum adım sayısı")
    parser.add_argument("--laps", type=int, default=None, help="Belirtilen tur sayısında dur")
    parser.add_argument(
        "--profile",
        choices=("default", *sorted(COMPETITION_PROFILES)),
        default="default",
        help="Yarışma profili seçimi",
    )
    parser.add_argument(
        "--realism",
        choices=("ideal", "realistic"),
        default=None,
        help="Fizik ve sensör gerçekçilik modu",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministik rastgelelik tohumu")
    parser.add_argument("--randomize", action="store_true", help="Domain randomization uygula")
    parser.add_argument("--with-obstacles", action="store_true", help="Pist engelleri, tabelalar ve dinamik araçlarla değerlendir")
    parser.add_argument("--with-camera", action="store_true", help="3B kamera görüntüsü + açısal füzyon ile değerlendir")
    parser.add_argument("--white-line-mode", action="store_true", help="Dubasız BEV beyaz şerit takip modu")
    parser.add_argument("--brain", choices=("fusion", "core"), default="fusion", help="Kontrolcü beyni seçimi")
    parser.add_argument("--use-onnx", action="store_true", help="Kamera modunda gerçek ONNX YOLO çıkarımı çalıştır (pure_onnx=True)")
    parser.add_argument("--json", action="store_true", help="Raporu JSON olarak yazdır")
    parser.add_argument("--json-out", default=None, help="Raporu belirtilen JSON dosyasına kaydet")
    parser.add_argument("--verbose", action="store_true", help="Her turda ilerleme yazdır")
    args = parser.parse_args()

    report = run_headless_evaluation(
        max_seconds=args.seconds,
        dt=args.dt,
        max_steps=args.steps,
        target_laps=args.laps,
        verbose=args.verbose,
        with_obstacles=args.with_obstacles,
        with_camera=args.with_camera,
        white_line_mode=args.white_line_mode,
        brain_type=args.brain,
        use_onnx=args.use_onnx,
        profile=args.profile,
        realism=args.realism,
        seed=args.seed,
        randomize=args.randomize,
    )
    if args.json_out:
        out_abs = os.path.abspath(args.json_out)
        out_dir = os.path.dirname(out_abs)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_abs, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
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
