"""
Otonom 1:10 RC Araç Simülatörü - Pist Fiziği, Ackermann Araç Dinamiği ve 2B LiDAR Raycaster
28.5m x 11.0m RoboRacer / F1TENTH / BFMC yarış pisti geometrisi, dinamik rakip araçlar,
Ackermann Kinematik/Dinamik Bisiklet Modeli ve vektörize 270-ışınlı 2D LiDAR simülasyonu.
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Optional
import numpy as np

from config import load_config


DEFAULT_OBSTACLE_DIMS = {
    0: (0.28, 0.46, 0.16),   # rc_car
    1: (0.32, 0.32, 0.28),   # box_obstacle
    2: (0.18, 0.18, 0.26),   # traffic_cone
    3: (0.22, 0.18, 0.36),   # pedestrian
    4: (0.14, 0.04, 0.30),   # sign_stop
    5: (0.14, 0.04, 0.30),   # sign_crosswalk
    6: (0.14, 0.04, 0.30),   # sign_parking
    7: (0.14, 0.04, 0.30),   # sign_priority
    8: (0.14, 0.04, 0.30),   # sign_highway_entry
    9: (0.14, 0.04, 0.30),   # sign_highway_exit
    10: (0.14, 0.04, 0.30),  # sign_no_entry
    11: (0.14, 0.14, 0.42),  # traffic_light
    12: (0.10, 1.00, 0.01),  # road_line_marking
    13: (1.20, 0.60, 0.01),  # zebra_crossing
    14: (0.14, 0.14, 0.42),  # light_red
    15: (0.14, 0.14, 0.42),  # light_yellow
    16: (0.14, 0.14, 0.42),  # light_green
}


@dataclass
class RealismConfig:
    """1:10 RC araç fiziği ve sensör gürültüsü gerçekçilik yapılandırması."""

    mode: str = "ideal"
    tire_grip_mu: float = 0.85
    cornering_stiffness: float = 18.0
    esc_lag_sec: float = 0.06
    servo_latency_sec: float = 0.03
    servo_deadband_deg: float = 0.35
    lidar_noise_std_m: float = 0.015
    lidar_dropout_prob: float = 0.015
    imu_gyro_noise_rps: float = 0.012
    encoder_slip_std: float = 0.025
    camera_lens_k1: float = -0.12
    camera_noise_std: float = 3.5
    camera_motion_blur: bool = True
    lighting_preset: str = "daylight_hall"
    pitch_squat_deg_per_g: float = 2.2

    @classmethod
    def from_config(cls, cfg=None) -> "RealismConfig":
        """Yapılandırma sözlüğünden `realism` bölümünü okuyarak RealismConfig üretir."""
        resolved = cfg if cfg is not None else load_config()
        raw = resolved.get("realism", {}) or {}
        return cls(
            mode=str(raw.get("mode", "realistic")),
            tire_grip_mu=float(raw.get("tire_grip_mu", 0.85)),
            cornering_stiffness=float(raw.get("cornering_stiffness", 18.0)),
            esc_lag_sec=float(raw.get("esc_lag_sec", 0.06)),
            servo_latency_sec=float(raw.get("servo_latency_sec", 0.03)),
            servo_deadband_deg=float(raw.get("servo_deadband_deg", 0.35)),
            lidar_noise_std_m=float(raw.get("lidar_noise_std_m", 0.015)),
            lidar_dropout_prob=float(raw.get("lidar_dropout_prob", 0.015)),
            imu_gyro_noise_rps=float(raw.get("imu_gyro_noise_rps", 0.012)),
            encoder_slip_std=float(raw.get("encoder_slip_std", 0.025)),
            camera_lens_k1=float(raw.get("camera_lens_k1", -0.12)),
            camera_noise_std=float(raw.get("camera_noise_std", 3.5)),
            camera_motion_blur=bool(raw.get("camera_motion_blur", True)),
            lighting_preset=str(raw.get("lighting_preset", "daylight_hall")),
            pitch_squat_deg_per_g=float(raw.get("pitch_squat_deg_per_g", 2.2)),
        )


def _resolve_realism_arg(realism) -> RealismConfig:
    if realism is None:
        return RealismConfig(mode="ideal")
    if isinstance(realism, RealismConfig):
        return realism
    if isinstance(realism, dict):
        return RealismConfig.from_config({"realism": realism})
    raise TypeError(f"Unsupported realism type: {type(realism)!r}")


class Obstacle:
    """Pist üzerindeki statik veya dinamik engel nesnesi."""

    def __init__(
        self,
        obj_id,
        cls_id,
        x,
        y,
        width=None,
        length=None,
        height=None,
        heading=0.0,
        vx=0.0,
        vy=0.0,
        is_dynamic=False,
        meta=None,
        lane_offset_m=None,
        obey_traffic=None,
    ):
        self.obj_id = obj_id
        self.cls_id = int(cls_id)  # 0: rc_car, 1: box, 2: cone, 3: pedestrian, 4..16: signs/lights/markings
        self.x = float(x)
        self.y = float(y)

        def_w, def_l, def_h = DEFAULT_OBSTACLE_DIMS.get(self.cls_id, (0.35, 0.35, 0.35))
        self.width = float(def_w if width is None else width)
        self.length = float(def_l if length is None else length)
        self.height = float(def_h if height is None else height)

        self.heading = float(heading)
        self.vx = float(vx)
        self.vy = float(vy)
        self.is_dynamic = bool(is_dynamic)
        self.meta = meta if meta is not None else {}

        self.lane_offset_m = float(
            self.meta.get("lane_offset_m", 0.0) if lane_offset_m is None else lane_offset_m
        )
        self.obey_traffic = bool(
            self.meta.get("obey_traffic", False) if obey_traffic is None else obey_traffic
        )

        # Fiziksel yarıçap ve direk/direksiz LiDAR kesit yarıçapı
        self.radius = max(self.width, self.length) / 2.0
        self.lidar_radius = 0.05 if (4 <= self.cls_id <= 11 or self.cls_id in (14, 15, 16)) else self.radius
        self._ai_driver = None

    def _should_opponent_yield(self, track, obstacles, dt) -> bool:
        """`obey_traffic=True` olan rakip RC araç için kırmızı ışık / yaya / dur çizgisi kontrolü."""
        if not self.obey_traffic:
            return False

        hold_timer = float(self.meta.get("stop_hold_timer", 0.0))
        stop_cooldown = float(self.meta.get("stop_cooldown", 0.0))
        if stop_cooldown > 0.0:
            self.meta["stop_cooldown"] = max(0.0, stop_cooldown - dt)
        if hold_timer > 0.0:
            hold_timer = max(0.0, hold_timer - dt)
            self.meta["stop_hold_timer"] = hold_timer
            if hold_timer == 0.0:
                self.meta["stop_cooldown"] = 5.0
            return True

        cos_h = math.cos(self.heading)
        sin_h = math.sin(self.heading)

        # Dur çizgisi kontrolü
        if track is not None and getattr(track, "stop_lines", None) and self.meta.get("stop_cooldown", 0.0) <= 0.0:
            for line in track.stop_lines:
                (x1, y1), (x2, y2) = line[:2]
                mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                dx, dy = mx - self.x, my - self.y
                fwd = dx * cos_h + dy * sin_h
                lat = abs(-dx * sin_h + dy * cos_h)
                if 0.05 <= fwd <= 0.65 and lat <= 0.85:
                    self.meta["stop_hold_timer"] = 2.5
                    return True

        # Ön konide kırmızı trafik ışığı veya yaya kontrolü
        if obstacles:
            for other in obstacles:
                if other is self:
                    continue
                is_red_light = other.cls_id == 14 or (
                    other.cls_id == 11 and isinstance(other.meta, dict) and other.meta.get("light_state") == "red"
                )
                is_ped = other.cls_id == 3
                if not (is_red_light or is_ped):
                    continue
                dx = other.x - self.x
                dy = other.y - self.y
                fwd = dx * cos_h + dy * sin_h
                lat = abs(-dx * sin_h + dy * cos_h)
                max_d = 1.9 if is_red_light else 1.5
                max_lat = 0.9 if is_red_light else 0.55
                if 0.0 < fwd <= max_d and lat <= max_lat:
                    return True

        return False

    def update(self, dt, track=None, obstacles=None, ego_vehicle=None):
        """Dinamik engellerin hareketini ve hız bileşenlerini (vx, vy) günceller."""
        if not self.is_dynamic or dt <= 0.0:
            if not self.is_dynamic:
                self.vx = 0.0
                self.vy = 0.0
            return

        prev_x, prev_y = self.x, self.y

        if self.cls_id == 0:  # Rakip RC Araç
            if bool(self.meta.get("ai_driven", False)) and track is not None:
                if self._ai_driver is None:
                    self._ai_driver = AIRivalDriver(self, track)
                rival_obstacles = [o for o in (obstacles or ()) if o is not self]
                if ego_vehicle is not None:
                    ego_h = float(ego_vehicle.heading)
                    ego_v = float(getattr(ego_vehicle, "speed", 0.0))
                    rival_obstacles.append(
                        Obstacle(
                            obj_id=-1,
                            cls_id=0,
                            x=float(ego_vehicle.x),
                            y=float(ego_vehicle.y),
                            width=float(getattr(ego_vehicle, "width", 0.28)),
                            length=float(getattr(ego_vehicle, "length", 0.46)),
                            heading=ego_h,
                            vx=ego_v * math.cos(ego_h),
                            vy=ego_v * math.sin(ego_h),
                            is_dynamic=True,
                            meta={"is_ego": True},
                        )
                    )
                self._ai_driver.step(dt, self, track, rival_obstacles)
                return

            if track is not None and len(track.centerline) > 2:
                wp_idx = int(self.meta.get("wp_idx", 0)) % len(track.centerline)

                def _target_for(idx):
                    wp = track.centerline[idx]
                    if abs(self.lane_offset_m) > 1e-6 and hasattr(track, "tangents"):
                        tx, ty = float(track.tangents[idx][0]), float(track.tangents[idx][1])
                        return (wp[0] - ty * self.lane_offset_m, wp[1] + tx * self.lane_offset_m)
                    return wp

                target_wp = _target_for(wp_idx)
                dx = target_wp[0] - self.x
                dy = target_wp[1] - self.y
                dist = math.hypot(dx, dy)
                speed = float(self.meta.get("speed", 2.2))

                if dist < 0.8:
                    wp_idx = (wp_idx + 1) % len(track.centerline)
                    self.meta["wp_idx"] = wp_idx
                    target_wp = _target_for(wp_idx)
                    dx = target_wp[0] - self.x
                    dy = target_wp[1] - self.y

                if self._should_opponent_yield(track, obstacles, dt):
                    speed = 0.0
                if ego_vehicle is not None and speed > 0.0:
                    edx = float(ego_vehicle.x) - self.x
                    edy = float(ego_vehicle.y) - self.y
                    cos_h = math.cos(self.heading)
                    sin_h = math.sin(self.heading)
                    e_fwd = edx * cos_h + edy * sin_h
                    e_lat = abs(-edx * sin_h + edy * cos_h)
                    if 0.0 < e_fwd <= 1.35 and e_lat <= 0.65:
                        ego_v = max(0.0, float(getattr(ego_vehicle, "speed", 0.0)))
                        speed = 0.0 if e_fwd <= 0.85 else min(speed, ego_v)

                target_heading = math.atan2(dy, dx)
                diff = (target_heading - self.heading + math.pi) % (2.0 * math.pi) - math.pi
                self.heading += diff * min(1.0, 5.0 * dt)
                self.heading = (self.heading + math.pi) % (2.0 * math.pi) - math.pi
                self.x += speed * math.cos(self.heading) * dt
                self.y += speed * math.sin(self.heading) * dt

            self.vx = (self.x - prev_x) / dt
            self.vy = (self.y - prev_y) / dt

        elif self.cls_id == 3:  # Dinamik Yaya (İstenen birim vektör ekseninde salınım)
            p_dist = abs(float(self.meta.get("patrol_dist", 1.8)))
            half_dist = 0.5 * p_dist
            p_dir = 1 if self.meta.get("patrol_dir", 1) >= 0 else -1
            p_origin = self.meta.get("patrol_origin", (self.x, self.y))
            speed = float(self.meta.get("speed", 0.45))

            ux = float(self.meta.get("patrol_ux", 0.0))
            uy = float(self.meta.get("patrol_uy", 1.0))
            norm = math.hypot(ux, uy)
            if norm > 1e-9:
                ux /= norm
                uy /= norm
            else:
                ux, uy = 0.0, 1.0

            s_curr = (self.x - p_origin[0]) * ux + (self.y - p_origin[1]) * uy
            s_next = s_curr + p_dir * speed * dt

            if half_dist > 1e-6:
                if s_next >= half_dist:
                    overshoot = s_next - half_dist
                    s_next = max(-half_dist, half_dist - overshoot)
                    p_dir = -1
                elif s_next <= -half_dist:
                    overshoot = -half_dist - s_next
                    s_next = min(half_dist, -half_dist + overshoot)
                    p_dir = 1
            else:
                s_next = 0.0

            self.meta["patrol_dir"] = p_dir
            self.x = p_origin[0] + s_next * ux
            self.y = p_origin[1] + s_next * uy
            self.heading = math.atan2(p_dir * uy, p_dir * ux)
            self.vx = (self.x - prev_x) / dt
            self.vy = (self.y - prev_y) / dt

        elif self.cls_id in (11, 14, 15, 16):  # Dinamik Trafik Işığı Döngüsü (Kırmızı -> Yeşil -> Sarı)
            timer = float(self.meta.get("cycle_timer", 0.0)) + dt
            phase = timer % 10.5
            self.meta["cycle_timer"] = timer
            if phase < 4.0:
                self.meta["light_state"] = "red"
                self.cls_id = 14
            elif phase < 9.0:
                self.meta["light_state"] = "green"
                self.cls_id = 16
            else:
                self.meta["light_state"] = "yellow"
                self.cls_id = 15
            self.vx = 0.0
            self.vy = 0.0


def _raycast_single(origin_x, origin_y, ray_dx, ray_dy, max_range, wall_segments, obstacles):
    """Tek bir ToF/lazer ışını için duvar ve engel mesafesini hesaplar."""
    best = float(max_range)
    if wall_segments:
        for (x1, y1), (x2, y2) in wall_segments:
            sx = x2 - x1
            sy = y2 - y1
            denom = ray_dx * sy - ray_dy * sx
            if abs(denom) <= 1e-6:
                continue
            dx1 = x1 - origin_x
            dy1 = y1 - origin_y
            t = (dx1 * sy - dy1 * sx) / denom
            u = (dx1 * ray_dy - dy1 * ray_dx) / denom
            if 0.02 < t < best and 0.0 <= u <= 1.0:
                best = t

    if obstacles:
        for obs in obstacles:
            if obs.cls_id in (12, 13):
                continue
            ox = obs.x - origin_x
            oy = obs.y - origin_y
            obs_r = float(getattr(obs, "lidar_radius", obs.radius))
            dist_sq = ox * ox + oy * oy
            if dist_sq > (best + obs_r) ** 2:
                continue
            proj = ox * ray_dx + oy * ray_dy
            if proj <= 0.02:
                continue
            perp_sq = dist_sq - proj * proj
            r_sq = obs_r * obs_r
            if 0.0 <= perp_sq <= r_sq:
                d_hit = proj - math.sqrt(max(0.0, r_sq - perp_sq))
                if 0.02 < d_hit < best:
                    best = d_hit
    return best


class AckermannVehicle:
    """
    1:10 Ölçekli Otonom RC Araç Kinematik / Gerçekçi Dinamik Bisiklet Modeli.
    Dingil mesafesi L = 0.32m, maksimum direksiyon açısı ±26°, maksimum ivme 4.5 m/s².
    """

    def __init__(self, x=3.5, y=2.2, heading=0.0, cfg=None, realism=None):
        vehicle_cfg = (cfg or load_config()).get("vehicle", {})

        # Araç Geometrik Parametreleri
        self.L = float(vehicle_cfg.get("wheelbase_m", 0.32))
        self.width = float(vehicle_cfg.get("width_m", 0.28))
        self.length = float(vehicle_cfg.get("length_m", 0.46))
        self.radius = float(vehicle_cfg.get("radius_m", 0.18))

        # Gerçekçilik yapılandırması (varsayılan ideal -> deterministik birim testler)
        self.realism = _resolve_realism_arg(realism)
        self.realism_mode = self.realism.mode
        self._rng = np.random.default_rng()

        # Aktüatör ve Dinamik Limitler
        self.max_steer = math.radians(float(vehicle_cfg.get("max_steer_deg", 26.0)))
        self.max_speed = float(vehicle_cfg.get("max_speed_mps", 10.0))
        self.max_accel = float(vehicle_cfg.get("max_accel_mps2", 4.5))
        self.max_decel = float(vehicle_cfg.get("max_decel_mps2", 8.5))
        self.max_steer_rate = math.radians(float(vehicle_cfg.get("max_steer_rate_dps", 160.0)))

        # Durum ve telemetri değişkenleri
        self.reset(x=x, y=y, heading=heading)

    def _hull_points(self, x=None, y=None, heading=None):
        """Aracı çevreleyen 3-daireli kapsül gövde merkez noktalarını ve yarıçapını döndürür."""
        cx = self.x if x is None else x
        cy = self.y if y is None else y
        hdg = self.heading if heading is None else heading
        car_half_w = self.width * 0.5
        offset_l = max(0.05, self.length * 0.5 - car_half_w)
        cos_h = math.cos(hdg)
        sin_h = math.sin(hdg)
        points = (
            (cx + offset_l * cos_h, cy + offset_l * sin_h),
            (cx, cy),
            (cx - offset_l * cos_h, cy - offset_l * sin_h),
        )
        return points, car_half_w, cos_h, sin_h

    @staticmethod
    def _accumulate_push(push_x, push_y, nx, ny, overlap):
        """Çoklu temaslarda çift itme / köşe salınımını önleyerek normal itmeyi biriktirir."""
        already_pushed = push_x * nx + push_y * ny
        needed = overlap - already_pushed
        if needed > 0.0:
            push_x += nx * needed
            push_y += ny * needed
        return push_x, push_y

    def _is_on_zebra_crossing(self, track, obstacles) -> bool:
        """Aracın boyalı yaya geçidi (zebra) üzerinde olup olmadığını kontrol eder."""
        if obstacles:
            for obs in obstacles:
                if obs.cls_id == 13:
                    if math.hypot(self.x - obs.x, self.y - obs.y) <= max(0.70, obs.radius):
                        return True
        if track is not None and getattr(track, "crosswalk_zones", None):
            for zone in track.crosswalk_zones:
                if isinstance(zone, dict):
                    zx, zy = float(zone.get("x", 0.0)), float(zone.get("y", 0.0))
                    zr = float(zone.get("radius", 0.75))
                elif len(zone) >= 2:
                    zx, zy = float(zone[0]), float(zone[1])
                    zr = float(zone[2]) if len(zone) >= 3 else 0.75
                else:
                    continue
                if math.hypot(self.x - zx, self.y - zy) <= zr:
                    return True
        return False

    def update(self, dt, track=None, obstacles=None):
        """Zaman adımı dt boyunca Ackermann kinematiğini / gerçekçi dinamiğini entegre eder."""
        if dt <= 0.0:
            if track is not None:
                self.resolve_wall_collision(track)
            if obstacles is not None:
                obs_hit = self.resolve_obstacle_collision(obstacles)
                if obs_hit and track is not None:
                    prev_wall_collided = bool(self.collided)
                    prev_pen = float(self.last_wall_penetration_m)
                    self.resolve_wall_collision(track)
                    if prev_wall_collided and not self.collided:
                        self.collided = True
                        self.last_wall_penetration_m = prev_pen
            return

        is_realistic = self.realism.mode == "realistic"
        self._sim_time += dt

        # 1. Direksiyon Açısı Aktüatör Simülasyonu (Zaman-enterpolasyonlu gecikme halkası + Ölü bant + Hız sınırı)
        if is_realistic:
            self._steer_buffer.append((self._sim_time, float(self.target_steer)))
            cutoff = self._sim_time - max(0.0, self.realism.servo_latency_sec)
            while len(self._steer_buffer) > 1 and self._steer_buffer[1][0] <= cutoff:
                self._steer_buffer.popleft()
            if len(self._steer_buffer) >= 2 and self._steer_buffer[0][0] < cutoff < self._steer_buffer[1][0]:
                t0, s0 = self._steer_buffer[0]
                t1, s1 = self._steer_buffer[1]
                interp_alpha = (cutoff - t0) / max(1e-9, t1 - t0)
                desired_steer = s0 + interp_alpha * (s1 - s0)
            else:
                desired_steer = self._steer_buffer[0][1]
            deadband_rad = math.radians(max(0.0, self.realism.servo_deadband_deg))
            steer_diff = desired_steer - self.steer
            if abs(steer_diff) < deadband_rad:
                steer_diff = 0.0
        else:
            steer_diff = self.target_steer - self.steer

        if not math.isfinite(float(steer_diff)):
            steer_diff = 0.0
        max_delta_steer = self.max_steer_rate * dt
        if abs(steer_diff) > max_delta_steer:
            self.steer += math.copysign(max_delta_steer, steer_diff)
        elif steer_diff != 0.0:
            self.steer += steer_diff
        if not math.isfinite(float(self.steer)):
            self.steer = 0.0
        self.steer = max(-self.max_steer, min(self.max_steer, self.steer))

        # 2. Hızlanma / Frenleme / Geri Vites Dinamiği
        prev_speed = self.speed
        active_brake_decel = min(self.max_decel, 5.0)
        rev_accel = 0.65 * self.max_accel

        if self.emergency_brake:
            self._esc_filtered_target = 0.0
            if self.speed > 0.0:
                self.speed = max(0.0, self.speed - self.max_decel * dt)
            elif self.speed < 0.0:
                self.speed = min(0.0, self.speed + self.max_decel * dt)
        else:
            if is_realistic and self.realism.esc_lag_sec > 0.0:
                alpha_esc = dt / (self.realism.esc_lag_sec + dt)
                self._esc_filtered_target += alpha_esc * (self.target_speed - self._esc_filtered_target)
                cmd_speed = self._esc_filtered_target
            else:
                cmd_speed = self.target_speed

            if self.speed > 0.0:
                if cmd_speed >= self.speed:
                    acc = min(self.max_accel, (cmd_speed - self.speed) / dt)
                    self.speed += acc * dt
                else:
                    brake_rate = (
                        active_brake_decel
                        if cmd_speed <= 0.05
                        else min(active_brake_decel, max(1.8, 2.5 * (self.speed - cmd_speed)))
                    )
                    stop_floor = max(0.0, cmd_speed)
                    self.speed = max(stop_floor, self.speed - brake_rate * dt)
            elif self.speed < 0.0:
                if cmd_speed <= self.speed:
                    acc = min(rev_accel, (self.speed - cmd_speed) / dt)
                    self.speed -= acc * dt
                else:
                    brake_rate = (
                        active_brake_decel
                        if cmd_speed >= -0.05
                        else min(active_brake_decel, max(1.8, 2.5 * (cmd_speed - self.speed)))
                    )
                    stop_ceil = min(0.0, cmd_speed)
                    self.speed = min(stop_ceil, self.speed + brake_rate * dt)
            else:
                if cmd_speed > 0.0:
                    acc = min(self.max_accel, cmd_speed / dt)
                    self.speed += acc * dt
                elif cmd_speed < 0.0:
                    acc = min(rev_accel, -cmd_speed / dt)
                    self.speed -= acc * dt

            if is_realistic and abs(self.speed) > 1e-4:
                drag_dv = (0.15 + 0.015 * (self.speed * self.speed)) * dt
                if abs(self.speed) <= drag_dv and abs(cmd_speed) < 0.05:
                    self.speed = 0.0
                else:
                    self.speed -= math.copysign(min(abs(self.speed), drag_dv), self.speed)

        self.speed = max(-2.5, min(self.max_speed, self.speed))

        if is_realistic:
            mu = max(0.05, float(self.realism.tire_grip_mu))
            if self._is_on_zebra_crossing(track, obstacles):
                mu *= 0.82
            max_total_accel = max(0.05 * 9.81, mu * 9.81)

            # Coupled longitudinal / lateral friction ellipse: F_x and F_y both bounded by mu * g
            raw_long_accel = (self.speed - prev_speed) / dt
            a_lat_demand = prev_speed * ((prev_speed / self.L) * math.tan(self.steer))
            if self.emergency_brake:
                a_long_avail = max_total_accel
            else:
                lat_cap_sq = min(a_lat_demand * a_lat_demand, 0.80 * max_total_accel * max_total_accel)
                a_long_avail = math.sqrt(max(0.0, max_total_accel * max_total_accel - lat_cap_sq))
            if abs(raw_long_accel) > a_long_avail:
                clamped_long = math.copysign(a_long_avail, raw_long_accel)
                self.speed = max(-2.5, min(self.max_speed, prev_speed + clamped_long * dt))
                self.long_accel_mps2 = clamped_long
            else:
                self.long_accel_mps2 = raw_long_accel
        else:
            self.long_accel_mps2 = (self.speed - prev_speed) / dt

        # 3. Ackermann Bisiklet Modeli + Gerçekçi Yanal Lastik Kayması ve Sürtünme Elipsi
        yaw_rate_kin = (self.speed / self.L) * math.tan(self.steer)

        if is_realistic:
            long_sq = min(self.long_accel_mps2 * self.long_accel_mps2, max_total_accel * max_total_accel)
            a_lat_avail = math.sqrt(max(0.0, max_total_accel * max_total_accel - long_sq))

            a_lat_req = self.speed * yaw_rate_kin
            if a_lat_avail > 1e-4:
                # Smooth C1 linear-to-saturated lateral tire grip curve bounded by a_lat_avail
                u_lat = abs(a_lat_req) / a_lat_avail
                if u_lat <= 0.65:
                    sat_ratio = u_lat
                else:
                    sat_ratio = 0.65 + 0.35 * math.tanh((u_lat - 0.65) / 0.35)
                a_lat_actual = math.copysign(a_lat_avail * sat_ratio, a_lat_req)
                excess_ratio = max(0.0, (abs(a_lat_req) - abs(a_lat_actual)) / max(0.25, a_lat_avail))
            else:
                a_lat_actual = 0.0
                excess_ratio = abs(a_lat_req) / 0.25

            self.lat_accel_mps2 = a_lat_actual
            yaw_rate_eff = (a_lat_actual / self.speed) if abs(self.speed) > 0.1 else yaw_rate_kin
            self.yaw_rate_rps = yaw_rate_eff

            if abs(self.speed) > 0.1:
                c_alpha = max(1.0, float(self.realism.cornering_stiffness) * mu)
                target_slip = math.atan2(a_lat_actual, c_alpha)
                target_slip += math.copysign(min(0.25, 0.15 * excess_ratio), a_lat_actual)
                target_slip = max(-0.45, min(0.45, target_slip))
            else:
                target_slip = 0.0
            self.slip_angle_rad += (dt / (0.05 + dt)) * (target_slip - self.slip_angle_rad)

            # Boylamsal ivme -> kamera yunuslama (squat / dive) açısı
            target_pitch = (self.long_accel_mps2 / 9.81) * float(self.realism.pitch_squat_deg_per_g)
            target_pitch = max(-4.0, min(4.0, target_pitch))
            self.camera_pitch_offset_deg += (dt / (0.04 + dt)) * (target_pitch - self.camera_pitch_offset_deg)

            vel_heading = self.heading - self.slip_angle_rad
            self.x += self.speed * math.cos(vel_heading) * dt
            self.y += self.speed * math.sin(vel_heading) * dt
            self.heading += yaw_rate_eff * dt
        else:
            self.yaw_rate_rps = yaw_rate_kin
            self.lat_accel_mps2 = self.speed * yaw_rate_kin
            self.slip_angle_rad = 0.0
            self.camera_pitch_offset_deg = 0.0
            self.x += self.speed * math.cos(self.heading) * dt
            self.y += self.speed * math.sin(self.heading) * dt
            self.heading += yaw_rate_kin * dt

        self.heading = (self.heading + math.pi) % (2.0 * math.pi) - math.pi

        # 4. Pist Bariyerleri ve Fiziksel Engeller ile Çarpışma Çözümleme
        if track is not None:
            self.resolve_wall_collision(track)
        if obstacles is not None:
            obs_hit = self.resolve_obstacle_collision(obstacles)
            if obs_hit and track is not None:
                prev_wall_collided = bool(self.collided)
                prev_pen = float(self.last_wall_penetration_m)
                self.resolve_wall_collision(track)
                if prev_wall_collided and not self.collided:
                    self.collided = True
                    self.last_wall_penetration_m = prev_pen

    def _inward_segment_normal(self, track, dx, dy, seg_len, proj_x, proj_y):
        """Segment merkezine düşen çakışma durumunda gerçek pist-içi normal vektörü döndürür."""
        n1x, n1y = -dy / seg_len, dx / seg_len
        cl_arr = getattr(track, "cl_arr", None)
        if cl_arr is not None and len(cl_arr) > 0:
            d2 = (cl_arr[:, 0] - proj_x) ** 2 + (cl_arr[:, 1] - proj_y) ** 2
            idx = int(np.argmin(d2))
            to_cl_x = float(cl_arr[idx, 0]) - proj_x
            to_cl_y = float(cl_arr[idx, 1]) - proj_y
            if to_cl_x * n1x + to_cl_y * n1y < 0.0:
                return -n1x, -n1y
        return n1x, n1y

    def resolve_wall_collision(self, track):
        """
        Aracın pist dışına çıkmasını engelleyen 3-noktalı kapsül bariyer çarpışma fiziği.
        Yükselen temas kenarında sayaçları günceller; geri viteste hız işareti tersine dönmez.
        """
        prev_collided = bool(self.collided)
        check_points, car_half_w, cos_h, sin_h = self._hull_points()

        hit_this_step = False
        push_x = 0.0
        push_y = 0.0
        max_penetration = 0.0
        worst_v_dot_n = 0.0
        impact_normal = None
        distinct_blocking_normals = []

        cl_arr = getattr(track, "cl_arr", None)
        has_cl = cl_arr is not None and len(cl_arr) > 0
        outward_guard_max = max(0.8, float(getattr(track, "track_width", 2.4)) * 0.45)

        def _apply_contact(nx, ny, overlap):
            nonlocal hit_this_step, push_x, push_y, max_penetration
            nonlocal worst_v_dot_n, impact_normal
            hit_this_step = True
            push_x, push_y = self._accumulate_push(push_x, push_y, nx, ny, overlap)
            if overlap > max_penetration:
                max_penetration = overlap
            v_dot_n = self.speed * (cos_h * nx + sin_h * ny)
            if v_dot_n < worst_v_dot_n:
                worst_v_dot_n = v_dot_n
                impact_normal = (nx, ny)
            elif impact_normal is None:
                impact_normal = (nx, ny)
            if v_dot_n < 0.0:
                if not any(nx * ox + ny * oy > 0.95 for ox, oy in distinct_blocking_normals):
                    distinct_blocking_normals.append((nx, ny))

        for px, py in check_points:
            point_hit = False
            best_d = 1e9
            best_seg = None
            point_contacts = []

            for (x1, y1), (x2, y2) in track.wall_segments:
                dx = x2 - x1
                dy = y2 - y1
                l2 = dx * dx + dy * dy
                if l2 < 1e-6:
                    continue

                t_raw = ((px - x1) * dx + (py - y1) * dy) / l2
                t = max(0.0, min(1.0, t_raw))
                proj_x = x1 + t * dx
                proj_y = y1 + t * dy

                dist = math.hypot(px - proj_x, py - proj_y)
                if dist < best_d:
                    best_d = dist
                    best_seg = (dx, dy, l2, proj_x, proj_y)

                if dist < car_half_w:
                    point_hit = True
                    inx, iny = self._inward_segment_normal(track, dx, dy, math.sqrt(l2), proj_x, proj_y)
                    if dist > 1e-4:
                        rx = (px - proj_x) / dist
                        ry = (py - proj_y) / dist
                        if has_cl and (rx * inx + ry * iny) < -0.25:
                            point_contacts.append((dist, inx, iny, car_half_w + dist, 0.0 < t_raw < 1.0))
                        else:
                            point_contacts.append((dist, rx, ry, car_half_w - dist, 0.0 < t_raw < 1.0))
                    else:
                        point_contacts.append((dist, inx, iny, car_half_w, 0.0 < t_raw < 1.0))

            if point_contacts:
                min_contact_d = min(c[0] for c in point_contacts)
                for dist, cnx, cny, overlap, is_interior in point_contacts:
                    # Drop tessellation vertex artifacts from adjacent collinear segments when closer contact exists
                    if not is_interior and dist > min_contact_d + 1e-3:
                        continue
                    _apply_contact(cnx, cny, overlap)

            if not point_hit and has_cl and best_seg is not None and best_d < outward_guard_max:
                dx, dy, l2, proj_x, proj_y = best_seg
                inx, iny = self._inward_segment_normal(track, dx, dy, math.sqrt(l2), proj_x, proj_y)
                signed_d = (px - proj_x) * inx + (py - proj_y) * iny
                if signed_d < car_half_w:
                    _apply_contact(inx, iny, car_half_w - signed_d)

        self.collided = bool(hit_this_step)
        self.last_wall_penetration_m = float(max_penetration) if hit_this_step else 0.0

        if hit_this_step:
            self.x += push_x
            self.y += push_y

            if len(distinct_blocking_normals) >= 2 and any(
                distinct_blocking_normals[0][0] * nx + distinct_blocking_normals[0][1] * ny < 0.35
                for nx, ny in distinct_blocking_normals[1:]
            ):
                # Köşede iki farklı duvara aynı anda saplanma -> tam duruş
                self.speed = 0.0
            elif worst_v_dot_n < 0.0 and impact_normal is not None:
                nx, ny = impact_normal
                h_dot_n = cos_h * nx + sin_h * ny
                tangent_factor = math.sqrt(max(0.0, 1.0 - h_dot_n * h_dot_n))
                self.speed = self.speed * tangent_factor * 0.70
                if abs(self.speed) < 1e-4:
                    self.speed = 0.0

            if not prev_collided:
                self.collision_count += 1
                if max_penetration >= 0.05 or abs(worst_v_dot_n) >= 1.5:
                    self.wall_crash_count += 1
                else:
                    self.wall_graze_count += 1

    def resolve_obstacle_collision(self, obstacles):
        """
        Fiziksel engellerle (0: rakip araç, 1: kutu, 2: koni, 3: yaya) daire/kapsül çarpışma çözümü.
        Her engel için yalnızca yükselen temas kenarında `obstacle_collision_count` artar.
        """
        prev_contacts = set(self.collided_obstacles)
        current_contacts = set()
        if not obstacles:
            self.collided_obstacles = current_contacts
            return False

        check_points, car_half_w, cos_h, sin_h = self._hull_points()
        push_x = 0.0
        push_y = 0.0
        worst_v_dot_n = 0.0
        impact_normal = None
        hit_any = False

        for obs in obstacles:
            if obs.cls_id not in (0, 1, 2, 3):
                continue

            obs_key = obs.obj_id if getattr(obs, "obj_id", None) is not None else id(obs)

            # Rakip araç uzun kapsül olarak, kutu/koni/yaya daire olarak modellenir
            if obs.cls_id == 0 and obs.length > obs.width * 1.2:
                obs_r = obs.width * 0.5
                obs_off = max(0.0, obs.length * 0.5 - obs_r)
                oc, os_ = math.cos(obs.heading), math.sin(obs.heading)
                obs_pts = (
                    (obs.x + obs_off * oc, obs.y + obs_off * os_),
                    (obs.x, obs.y),
                    (obs.x - obs_off * oc, obs.y - obs_off * os_),
                )
            else:
                obs_r = float(getattr(obs, "radius", max(obs.width, obs.length) * 0.5))
                obs_pts = ((obs.x, obs.y),)

            min_dist = car_half_w + obs_r
            obs_hit = False
            for px, py in check_points:
                for ox, oy in obs_pts:
                    dx = px - ox
                    dy = py - oy
                    dist = math.hypot(dx, dy)
                    if dist < min_dist:
                        hit_any = True
                        obs_hit = True
                        overlap = min_dist - dist
                        if dist > 1e-4:
                            nx = dx / dist
                            ny = dy / dist
                        else:
                            cdx, cdy = self.x - obs.x, self.y - obs.y
                            cd = math.hypot(cdx, cdy)
                            if cd > 1e-4:
                                nx, ny = cdx / cd, cdy / cd
                            else:
                                nx, ny = -cos_h, -sin_h

                        push_x, push_y = self._accumulate_push(push_x, push_y, nx, ny, overlap)
                        v_dot_n = self.speed * (cos_h * nx + sin_h * ny)
                        if v_dot_n < worst_v_dot_n:
                            worst_v_dot_n = v_dot_n
                            impact_normal = (nx, ny)
                        elif impact_normal is None:
                            impact_normal = (nx, ny)

            if obs_hit:
                current_contacts.add(obs_key)
                if obs_key not in prev_contacts:
                    self.obstacle_collision_count += 1
                    self.last_obstacle_hit_cls = int(obs.cls_id)

        if hit_any:
            self.x += push_x
            self.y += push_y
            if worst_v_dot_n < 0.0 and impact_normal is not None:
                nx, ny = impact_normal
                h_dot_n = cos_h * nx + sin_h * ny
                tangent_factor = max(0.0, 1.0 - h_dot_n * h_dot_n)
                self.speed = self.speed * tangent_factor * 0.65
                if abs(self.speed) < 1e-4:
                    self.speed = 0.0

        self.collided_obstacles = current_contacts
        return hit_any

    def read_imu(self, rng=None):
        """Ölçekli IMU sensör ölçümünü (yaw rate, ivmeler ve kamera pitch ofseti) döndürür."""
        yaw_rate = float(self.yaw_rate_rps)
        lat_a = float(self.lat_accel_mps2)
        long_a = float(self.long_accel_mps2)
        if self.realism.mode == "realistic":
            r = rng if rng is not None else self._rng
            yaw_rate += float(r.normal(0.0, self.realism.imu_gyro_noise_rps))
            lat_a += float(r.normal(0.0, 0.05))
            long_a += float(r.normal(0.0, 0.05))
        return {
            "yaw_rate_rps": yaw_rate,
            "lat_accel_mps2": lat_a,
            "long_accel_mps2": long_a,
            "pitch_deg": float(self.camera_pitch_offset_deg),
        }

    def read_wheel_speed(self, rng=None) -> float:
        """Tekerlek enkoder hızını (gerçekçi modda kayma gürültüsü ile) döndürür."""
        if self.realism.mode != "realistic" or abs(self.speed) < 1e-4:
            return float(self.speed)
        r = rng if rng is not None else self._rng
        slip_noise = float(r.normal(0.0, self.realism.encoder_slip_std))
        return float(self.speed * (1.0 + slip_noise))

    def read_parking_tof(self, track=None, obstacles=None, max_range_m=2.0, rng=None):
        """Kısa menzilli sağ-ön, sağ-arka ve arka park ToF mesafelerini (metre) döndürür."""
        wall_segments = track.wall_segments if track is not None else []
        cos_h = math.cos(self.heading)
        sin_h = math.sin(self.heading)
        # Sağ birim vektör: (sin(h), -cos(h)), Arka birim vektör: (-cos(h), -sin(h))
        right_dx, right_dy = sin_h, -cos_h
        rear_dx, rear_dy = -cos_h, -sin_h
        half_w = self.width * 0.5
        half_l = self.length * 0.5
        sensor_fwd = max(0.08, half_l - 0.11)

        rf_ox = self.x + sensor_fwd * cos_h + half_w * right_dx
        rf_oy = self.y + sensor_fwd * sin_h + half_w * right_dy
        rr_ox = self.x - sensor_fwd * cos_h + half_w * right_dx
        rr_oy = self.y - sensor_fwd * sin_h + half_w * right_dy
        rear_ox = self.x - half_l * cos_h
        rear_oy = self.y - half_l * sin_h

        d_rf = _raycast_single(rf_ox, rf_oy, right_dx, right_dy, max_range_m, wall_segments, obstacles)
        d_rr = _raycast_single(rr_ox, rr_oy, right_dx, right_dy, max_range_m, wall_segments, obstacles)
        d_rear = _raycast_single(rear_ox, rear_oy, rear_dx, rear_dy, max_range_m, wall_segments, obstacles)

        if self.realism.mode == "realistic":
            r = rng if rng is not None else self._rng
            d_rf = float(np.clip(d_rf + r.normal(0.0, 0.008), 0.02, max_range_m))
            d_rr = float(np.clip(d_rr + r.normal(0.0, 0.008), 0.02, max_range_m))
            d_rear = float(np.clip(d_rear + r.normal(0.0, 0.008), 0.02, max_range_m))

        return {
            "right_front_m": float(d_rf),
            "right_rear_m": float(d_rr),
            "rear_m": float(d_rear),
        }

    def reset(self, x=3.5, y=2.2, heading=0.0):
        self.x = float(x)
        self.y = float(y)
        self.heading = float(heading)
        self.speed = 0.0
        self.steer = 0.0
        self.target_speed = 0.0
        self.target_steer = 0.0
        self.emergency_brake = False
        self.collision_count = 0
        self.collided = False
        self.last_wall_penetration_m = 0.0
        self.wall_graze_count = 0
        self.wall_crash_count = 0
        self.obstacle_collision_count = 0
        self.collided_obstacles = set()
        self.last_obstacle_hit_cls = None
        self.camera_pitch_offset_deg = 0.0
        self.slip_angle_rad = 0.0
        self.lat_accel_mps2 = 0.0
        self.long_accel_mps2 = 0.0
        self.yaw_rate_rps = 0.0
        self._sim_time = 0.0
        self._esc_filtered_target = 0.0
        self._steer_buffer = deque([(0.0, 0.0)])


class RaceTrack:
    """
    28.5m x 11.0m Kapalı Alan Yarış Pisti (RoboRacer / F1TENTH / BFMC Geometrisi).
    Dış duvarlar, iç ada duvarları, yarış çizgisi (centerline), şerit çizgileri,
    apex kerb (bordür) koordinatları ve opsiyonel yarışma bölgesi eklentilerini içerir.
    """

    def __init__(
        self,
        width_m=None,
        height_m=None,
        cfg=None,
        control_points=None,
        lane_width_m=None,
        is_two_lane=False,
        dashed_segments_mask=None,
        parking_bays=None,
        stop_lines=None,
        crosswalk_zones=None,
        highway_zones=None,
        no_entry_zones=None,
    ):
        resolved_cfg = cfg if cfg is not None else load_config()
        self.cfg = resolved_cfg
        track_cfg = resolved_cfg.get("track", {})
        self.width_m = float(track_cfg.get("width_m", 28.5)) if width_m is None else float(width_m)
        self.height_m = float(track_cfg.get("height_m", 11.0)) if height_m is None else float(height_m)

        # 1. Merkez Yarış Çizgisi (Centerline Waypoints)
        default_control_points = [
            (3.5, 2.2), (8.0, 2.2), (14.0, 2.2), (20.0, 2.2), (24.0, 2.4),
            (26.2, 3.5), (26.6, 5.5), (26.2, 7.5), (24.0, 8.8), (20.5, 9.0),
            (16.5, 8.5), (14.0, 7.2), (11.5, 8.8), (8.0, 9.0), (4.5, 8.8),
            (2.2, 7.5), (1.8, 5.5), (2.2, 3.5),
        ]
        raw_centerline = list(control_points) if control_points is not None else default_control_points
        self.control_points = list(raw_centerline)
        self.centerline = self._smooth_polyline(raw_centerline, num_subdivisions=4)
        self.cl_arr = np.array(self.centerline, dtype=np.float32)
        self._precompute_arc_lengths()

        # 2. Dış ve İç Pist Sınır Duvarları + Opsiyonel İki Şeritli Yarışma Uzantıları
        self.lane_width_m = float(track_cfg.get("lane_width_m", 2.4)) if lane_width_m is None else float(lane_width_m)
        self.track_width = self.lane_width_m
        self.is_two_lane = bool(is_two_lane)
        self.dashed_segments_mask = dashed_segments_mask
        self.parking_bays = list(parking_bays) if parking_bays is not None else []
        self.stop_lines = list(stop_lines) if stop_lines is not None else []
        self.crosswalk_zones = list(crosswalk_zones) if crosswalk_zones is not None else []
        self.highway_zones = list(highway_zones) if highway_zones is not None else []
        self.no_entry_zones = list(no_entry_zones) if no_entry_zones is not None else []

        self.outer_walls = []
        self.inner_walls = []
        self._build_boundary_walls()

        # 3. Apex Kerb Çizgileri (Viraj Bordürleri)
        self.kerbs = self._generate_apex_kerbs()

        # 4. Bitiş / Başlangıç Çizgisi
        if control_points is None:
            self.start_line = ((3.5, 1.0), (3.5, 3.4))
        else:
            self.start_line = (self.inner_polygon[0], self.outer_polygon[0])

    def _precompute_arc_lengths(self):
        """Merkez çizgisi boyunca gerçek yay uzunluklarını hesaplar."""
        n = len(self.centerline)
        dists = np.zeros(n, dtype=np.float32)
        for i in range(n):
            p0 = self.centerline[i]
            p1 = self.centerline[(i + 1) % n]
            dists[i] = math.hypot(p1[0] - p0[0], p1[1] - p0[1])

        self.cum_arc_lengths = np.concatenate([[0.0], np.cumsum(dists)]).astype(np.float32)
        self.cum_lengths = self.cum_arc_lengths
        self.total_track_length = float(self.cum_arc_lengths[-1])
        self._compute_curvatures()

    def _compute_curvatures(self):
        """Her nokta için birim teğet ve tek-adımlı ortalama yay uzunluğuyla eğriliği hesaplar."""
        n = len(self.centerline)
        self.tangents = np.zeros((n, 2), dtype=np.float32)
        self.curvatures = np.zeros(n, dtype=np.float32)
        self.signed_curvatures = np.zeros(n, dtype=np.float32)

        for i in range(n):
            p_prev = self.centerline[(i - 1) % n]
            p_curr = self.centerline[i]
            p_next = self.centerline[(i + 1) % n]

            dx = p_next[0] - p_prev[0]
            dy = p_next[1] - p_prev[1]
            chord = math.hypot(dx, dy) + 1e-6
            self.tangents[i] = [dx / chord, dy / chord]

            dx_prev = p_curr[0] - p_prev[0]
            dy_prev = p_curr[1] - p_prev[1]
            ds_prev = math.hypot(dx_prev, dy_prev)

            dx_next = p_next[0] - p_curr[0]
            dy_next = p_next[1] - p_curr[1]
            ds_next = math.hypot(dx_next, dy_next)

            h_prev = math.atan2(dy_prev, dx_prev)
            h_next = math.atan2(dy_next, dx_next)
            dh = (h_next - h_prev + math.pi) % (2.0 * math.pi) - math.pi
            ds_mean = 0.5 * (ds_prev + ds_next)
            signed_k = dh / (ds_mean + 1e-6)
            self.signed_curvatures[i] = signed_k
            self.curvatures[i] = abs(signed_k)

    def _smooth_polyline(self, pts, num_subdivisions=4):
        """Noktaları Chaikin algoritması ile akıcı bir eğriye dönüştürür."""
        current = pts[:]
        for _ in range(num_subdivisions):
            refined = []
            n = len(current)
            for i in range(n):
                p0 = current[i]
                p1 = current[(i + 1) % n]
                q = (0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1])
                r = (0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1])
                refined.extend([q, r])
            current = refined
        return current

    def _build_boundary_walls(self):
        """Centerline üzerinden normal vektörlerle dış ve iç bariyer çizgilerini hesaplar."""
        n = len(self.centerline)
        outer_pts = []
        inner_pts = []
        half_w = self.track_width / 2.0

        for i in range(n):
            p_prev = self.centerline[(i - 1) % n]
            p_next = self.centerline[(i + 1) % n]
            dx = p_next[0] - p_prev[0]
            dy = p_next[1] - p_prev[1]
            length = math.hypot(dx, dy)
            if length < 1e-5:
                nx, ny = 0.0, 1.0
            else:
                nx = -dy / length
                ny = dx / length

            p_curr = self.centerline[i]
            outer_pts.append((p_curr[0] + nx * half_w, p_curr[1] + ny * half_w))
            inner_pts.append((p_curr[0] - nx * half_w, p_curr[1] - ny * half_w))

        self.outer_polygon = outer_pts
        self.inner_polygon = inner_pts
        self.wall_segments = []

        for i in range(n):
            p1 = outer_pts[i]
            p2 = outer_pts[(i + 1) % n]
            self.outer_walls.append((p1, p2))
            self.wall_segments.append((p1, p2))

        for i in range(n):
            p1 = inner_pts[i]
            p2 = inner_pts[(i + 1) % n]
            self.inner_walls.append((p1, p2))
            self.wall_segments.append((p1, p2))

    def _generate_apex_kerbs(self):
        """Yüksek eğrilikli (curv > 0.25) viraj içlerindeki apex bordür çizgilerini belirler."""
        kerbs = []
        n = len(self.centerline)
        for i in range(n):
            if self.curvatures[i] > 0.25:
                wall = self.outer_polygon if self.signed_curvatures[i] >= 0.0 else self.inner_polygon
                kerbs.append((wall[i], wall[(i + 1) % n]))
        return kerbs

    def _closest_idx(self, x, y, car_heading=None):
        dists = np.hypot(self.cl_arr[:, 0] - x, self.cl_arr[:, 1] - y)
        if car_heading is not None:
            car_tan = np.array([math.cos(car_heading), math.sin(car_heading)], dtype=np.float32)
            dots = np.sum(self.tangents * car_tan, axis=1)
            effective_dists = dists + np.where(dots > 0.0, 0.0, 8.0)
            closest_idx = int(np.argmin(effective_dists))
        else:
            closest_idx = int(np.argmin(dists))
        return closest_idx, float(dists[closest_idx])

    def get_progress_s(self, x, y, heading=None):
        """
        Pist üzerindeki kesintisiz yay ilerlemesini ve şerit/yön hizalamasını döndürür:
        `(s_m, lat_err_m, heading_alignment, idx)`.
        """
        n = len(self.centerline)
        idx, _ = self._closest_idx(x, y, car_heading=heading)
        p0 = self.centerline[idx]
        p1 = self.centerline[(idx + 1) % n]
        seg_dx = p1[0] - p0[0]
        seg_dy = p1[1] - p0[1]
        seg_len = math.hypot(seg_dx, seg_dy) + 1e-6

        proj = ((x - p0[0]) * seg_dx + (y - p0[1]) * seg_dy) / seg_len
        proj_clamped = max(0.0, min(seg_len, proj))
        s_m = (float(self.cum_lengths[idx]) + proj_clamped) % max(1e-6, self.total_track_length)

        nx = -seg_dy / seg_len
        ny = seg_dx / seg_len
        lat_err_m = float((x - p0[0]) * nx + (y - p0[1]) * ny)

        if heading is not None:
            tx, ty = float(self.tangents[idx][0]), float(self.tangents[idx][1])
            heading_alignment = float(math.cos(heading) * tx + math.sin(heading) * ty)
        else:
            heading_alignment = 1.0

        return (float(s_m), lat_err_m, heading_alignment, idx)

    def get_curvature_ahead(self, cl_idx: int, lookahead_m: float = 3.5) -> dict:
        """Return peak/mean curvature and safe corner speed over `lookahead_m` ahead of `cl_idx`."""
        n = len(self.curvatures)
        if n == 0:
            return {"max_curvature": 0.0, "mean_curvature": 0.0, "safe_corner_speed": 10.0}
        idx0 = int(cl_idx) % n
        s0 = float(self.cum_lengths[idx0])
        window_m = max(0.5, float(lookahead_m))
        curv_slice = [abs(float(self.curvatures[idx0]))]
        for k in range(1, n):
            idx_k = (idx0 + k) % n
            s_k = float(self.cum_lengths[idx_k])
            ds = (s_k - s0) if s_k >= s0 else (self.total_track_length - s0 + s_k)
            curv_slice.append(abs(float(self.curvatures[idx_k])))
            if ds >= window_m:
                break
        max_curv = float(max(curv_slice))
        mean_curv = float(sum(curv_slice) / len(curv_slice))
        realism_cfg = (self.cfg.get("realism") or {}) if isinstance(getattr(self, "cfg", None), dict) else {}
        tire_mu = max(0.05, float(realism_cfg.get("tire_grip_mu", 0.85)))
        safe_corner_speed = math.sqrt((tire_mu * 9.81) / max(0.04, max_curv))
        return {
            "max_curvature": max_curv,
            "mean_curvature": mean_curv,
            "safe_corner_speed": safe_corner_speed,
        }

    def get_closest_centerline_info(self, x, y, lookahead_m=2.5, car_heading=None):
        """
        Aracın (x, y) konumuna göre pist merkez çizgisi ve hedef rota parametrelerini
        gerçek metrik yay uzunluğu (arc-length) ve yön uyumu ile hesaplar.
        """
        cl = self.centerline
        n = len(cl)
        closest_idx, d_cl = self._closest_idx(x, y, car_heading=car_heading)

        # İşaretli yanal hata (lateral error: sol pozitif, sağ negatif)
        p0 = cl[closest_idx]
        p1 = cl[(closest_idx + 1) % n]
        seg_dx = p1[0] - p0[0]
        seg_dy = p1[1] - p0[1]
        seg_len = math.hypot(seg_dx, seg_dy) + 1e-6
        nx = -seg_dy / seg_len
        ny = seg_dx / seg_len
        lat_error = float((x - p0[0]) * nx + (y - p0[1]) * ny)

        # Gerçek metrik yay uzunluğu entegrasyonu ile lookahead waypoint
        closest_s = float(self.cum_lengths[closest_idx])
        target_s = (closest_s + max(1.2, float(lookahead_m))) % self.total_track_length
        target_idx = int(np.searchsorted(self.cum_lengths, target_s)) % n
        lookahead_wp = cl[target_idx]

        dx = lookahead_wp[0] - x
        dy = lookahead_wp[1] - y
        goal_heading = math.atan2(dy, dx)

        # `self.cum_lengths` boyunca gerçek metrik lookahead_m penceresinde tepe eğrilik
        window_m = max(0.5, float(lookahead_m))
        curv_slice = [float(self.curvatures[closest_idx])]
        for k in range(1, n):
            idx_k = (closest_idx + k) % n
            s_k = float(self.cum_lengths[idx_k])
            ds = (s_k - closest_s) if s_k >= closest_s else (self.total_track_length - closest_s + s_k)
            curv_slice.append(float(self.curvatures[idx_k]))
            if ds >= window_m:
                break

        max_curv = float(max(curv_slice))
        is_approaching_curve = max_curv > 0.20
        realism_cfg = (self.cfg.get("realism") or {}) if isinstance(getattr(self, "cfg", None), dict) else {}
        tire_mu = max(0.05, float(realism_cfg.get("tire_grip_mu", 0.85)))
        safe_corner_speed = math.sqrt((tire_mu * 9.81) / max(0.04, max_curv))

        return {
            "closest_idx": closest_idx,
            "lateral_error": lat_error,
            "dist_to_centerline": d_cl,
            "lookahead_idx": target_idx,
            "lookahead_wp": lookahead_wp,
            "goal_heading": goal_heading,
            "is_approaching_curve": is_approaching_curve,
            "max_curv": max_curv,
            "safe_corner_speed": safe_corner_speed,
        }


class LiDAR2D:
    """
    2B LiDAR Sensör Simülatörü (NumPy vektörize raycaster).
    Araç kamerası ile eş-eksenli, 270° görüş açısı, 270 lazer ışını, 12m maksimum menzil.
    Pist duvarları, statik engeller ve hareketli araçlarla kesişim hesaplar.
    """

    def __init__(self, fov_deg=None, num_rays=None, max_range=None, cfg=None, realism=None):
        lidar_cfg = (cfg or load_config()).get("lidar", {})
        self.fov_rad = math.radians(float(lidar_cfg.get("fov_deg", 270.0)) if fov_deg is None else float(fov_deg))
        self.num_rays = int(lidar_cfg.get("num_rays", 270)) if num_rays is None else int(num_rays)
        self.max_range = float(lidar_cfg.get("max_range_m", 12.0)) if max_range is None else float(max_range)
        # Aracın ileri eksenine göre yerel açı dizisi: [-135° .. +135°]
        self.relative_angles = np.linspace(-self.fov_rad / 2.0, self.fov_rad / 2.0, self.num_rays)

        self.realism = _resolve_realism_arg(realism)
        self.realism_mode = self.realism.mode
        self._rng = np.random.default_rng()
        self._wall_cache_key = None
        self._wall_cache_data = None

    def _get_cached_walls(self, wall_segments):
        if hasattr(wall_segments, "wall_segments"):
            wall_segments = wall_segments.wall_segments
        key = (id(wall_segments), len(wall_segments))
        if self._wall_cache_key == key and self._wall_cache_data is not None:
            return self._wall_cache_data

        if len(wall_segments) == 0:
            empty = np.zeros((0, 2), dtype=np.float64)
            empty_1d = np.zeros((0,), dtype=np.float64)
            data = (empty, empty_1d, empty_1d, empty_1d, empty_1d, empty_1d, empty_1d)
        else:
            arr = np.asarray(wall_segments, dtype=np.float64)  # (M, 2, 2)
            p1 = arr[:, 0, :]
            p2 = arr[:, 1, :]
            sx = p2[:, 0] - p1[:, 0]
            sy = p2[:, 1] - p1[:, 1]
            seg_min_x = np.minimum(p1[:, 0], p2[:, 0])
            seg_max_x = np.maximum(p1[:, 0], p2[:, 0])
            seg_min_y = np.minimum(p1[:, 1], p2[:, 1])
            seg_max_y = np.maximum(p1[:, 1], p2[:, 1])
            data = (p1, sx, sy, seg_min_x, seg_max_x, seg_min_y, seg_max_y)

        self._wall_cache_key = key
        self._wall_cache_data = data
        return data

    def scan(
        self,
        car_x,
        car_y,
        car_heading,
        wall_segments,
        obstacles,
        realism: Optional[RealismConfig] = None,
        rng=None,
    ):
        """
        Vektörize raycasting motoru: tüm ışınların en yakın kesişim mesafelerini hesaplar.
        Geriye: ranges (metre), angles (radyan, global eksen), hit_points [(x, y), ...] döndürür.
        """
        global_angles = (car_heading + self.relative_angles + math.pi) % (2.0 * math.pi) - math.pi
        ray_dx = np.cos(global_angles)
        ray_dy = np.sin(global_angles)

        ranges = np.full(self.num_rays, self.max_range, dtype=np.float64)

        # 1. Duvar Segmentleri ile Vektörize Işın Kesişimi (Sınır kutusu budamalı)
        p1, sx, sy, seg_min_x, seg_max_x, seg_min_y, seg_max_y = self._get_cached_walls(wall_segments)
        if len(p1) > 0:
            box_r = self.max_range + 1.0
            near_mask = (
                (seg_max_x >= car_x - box_r)
                & (seg_min_x <= car_x + box_r)
                & (seg_max_y >= car_y - box_r)
                & (seg_min_y <= car_y + box_r)
            )
            if np.any(near_mask):
                p1_n = p1[near_mask]
                sx_n = sx[near_mask][:, None]
                sy_n = sy[near_mask][:, None]
                dx1 = (p1_n[:, 0] - car_x)[:, None]
                dy1 = (p1_n[:, 1] - car_y)[:, None]

                rdx = ray_dx[None, :]
                rdy = ray_dy[None, :]
                denom = rdx * sy_n - rdy * sx_n
                valid = np.abs(denom) > 1e-6
                safe_denom = np.where(valid, denom, 1.0)

                t = (dx1 * sy_n - dy1 * sx_n) / safe_denom
                u = (dx1 * rdy - dy1 * rdx) / safe_denom
                hit = valid & (t > 0.05) & (t < self.max_range) & (u >= 0.0) & (u <= 1.0)
                t_masked = np.where(hit, t, self.max_range)
                ranges = np.minimum(ranges, np.min(t_masked, axis=0))

        # 2. Engeller ile Işın Kesişimi (Asfalt boyaları hariç; rc_car için 3-daireli kapsül)
        if obstacles:
            for obs in obstacles:
                if obs.cls_id in (12, 13):
                    continue
                if obs.cls_id == 0:
                    obs_w = float(getattr(obs, "width", 0.28))
                    obs_l = float(getattr(obs, "length", 0.46))
                    obs_r = obs_w * 0.5
                    obs_off = max(0.0, obs_l * 0.5 - obs_r)
                    if obs_off > 1e-4:
                        oc, os_ = math.cos(obs.heading), math.sin(obs.heading)
                        centers = (
                            (obs.x + obs_off * oc, obs.y + obs_off * os_),
                            (obs.x, obs.y),
                            (obs.x - obs_off * oc, obs.y - obs_off * os_),
                        )
                    else:
                        centers = ((obs.x, obs.y),)
                else:
                    obs_r = float(getattr(obs, "lidar_radius", obs.radius))
                    centers = ((obs.x, obs.y),)

                r_sq = obs_r * obs_r
                for cx, cy in centers:
                    ox = cx - car_x
                    oy = cy - car_y
                    dist_to_obs = math.hypot(ox, oy)
                    if dist_to_obs > self.max_range + obs_r:
                        continue

                    proj = ox * ray_dx + oy * ray_dy
                    perp_sq = (dist_to_obs * dist_to_obs) - (proj * proj)

                    obs_hit_mask = (proj > 0.05) & (perp_sq >= 0.0) & (perp_sq <= r_sq)
                    if np.any(obs_hit_mask):
                        d_hit = proj[obs_hit_mask] - np.sqrt(np.maximum(0.0, r_sq - perp_sq[obs_hit_mask]))
                        closer_mask = (d_hit > 0.05) & (d_hit < ranges[obs_hit_mask])
                        indices = np.where(obs_hit_mask)[0][closer_mask]
                        ranges[indices] = d_hit[closer_mask]

        # 3. Gerçekçi LiDAR Sensör Gürültüsü ve Işın Düşümü (Dropout)
        active_realism = _resolve_realism_arg(realism) if realism is not None else self.realism
        if active_realism.mode == "realistic":
            r = rng if rng is not None else self._rng
            if active_realism.lidar_noise_std_m > 0.0:
                hit_mask = ranges < (self.max_range - 1e-4)
                if np.any(hit_mask):
                    noise = r.normal(0.0, active_realism.lidar_noise_std_m, size=int(np.sum(hit_mask)))
                    ranges[hit_mask] = np.clip(ranges[hit_mask] + noise, 0.05, self.max_range)
            if active_realism.lidar_dropout_prob > 0.0:
                drop_mask = r.random(self.num_rays) < active_realism.lidar_dropout_prob
                ranges[drop_mask] = self.max_range

        ranges_f32 = ranges.astype(np.float32)
        hit_x = car_x + ranges_f32 * ray_dx
        hit_y = car_y + ranges_f32 * ray_dy
        hit_points = np.stack([hit_x, hit_y], axis=1)

        return ranges_f32, global_angles, hit_points


class AIRivalDriver:
    """
    Otonom AI-Model Sürüşlü Rakip RC Araç Sürücüsü.
    Her dinamik rakip RC araç (cls_id == 0, is_dynamic=True, meta['ai_driven']=True) için
    bağımsız AckermannVehicle fiziği + 135-ışınlı 270° LiDAR2D + Disparity Extender +
    Safety Bubble + Follow-The-Gap + şerit/merkez çizgi saf takip (Pure-Pursuit) +
    TTC frenleme ve trafik kuralı (kırmızı ışık / yaya / dur tabelası) uyumu sağlar.
    """

    def __init__(self, obs: Obstacle, track: RaceTrack, cfg=None):
        self.cfg = cfg
        self.cruise_speed = max(0.4, float(obs.meta.get("speed", 2.2)))
        self.vehicle = AckermannVehicle(
            x=float(obs.x),
            y=float(obs.y),
            heading=float(obs.heading),
            cfg=cfg,
            realism=RealismConfig(mode="ideal"),
        )
        self.vehicle.max_speed = max(self.cruise_speed * 1.25, 3.5)
        self.vehicle.speed = float(obs.meta.get("init_speed", 0.0))
        self.lidar = LiDAR2D(
            fov_deg=270.0,
            num_rays=135,
            max_range=10.0,
            cfg=cfg,
            realism=RealismConfig(mode="ideal"),
        )
        self._wp_idx = int(obs.meta.get("wp_idx", 0))
        self._filtered_steer = 0.0
        self._filtered_speed = float(self.vehicle.speed)
        self._recovery_timer = 0.0
        self._recovery_dir = 1.0
        self._stuck_timer = 0.0
        self.last_ranges = None
        self.last_ego_min_dist = None
        self.last_yielding = False
        self.last_steer_rad = 0.0
        self.last_target_speed = 0.0

    def _find_closest_wp_idx(self, track: RaceTrack) -> int:
        cl = track.cl_arr
        n = len(cl)
        if n == 0:
            return 0
        # Yerel pencere araması + sapma büyükse global geri dönüş
        prev = int(self._wp_idx) % n
        offsets = np.arange(-8, 30)
        cand = (prev + offsets) % n
        dx = cl[cand, 0] - self.vehicle.x
        dy = cl[cand, 1] - self.vehicle.y
        d2 = dx * dx + dy * dy
        best_local = int(np.argmin(d2))
        if float(d2[best_local]) <= 2.25:  # <= 1.5m
            self._wp_idx = int(cand[best_local])
            return self._wp_idx

        all_dx = cl[:, 0] - self.vehicle.x
        all_dy = cl[:, 1] - self.vehicle.y
        all_d2 = all_dx * all_dx + all_dy * all_dy
        self._wp_idx = int(np.argmin(all_d2))
        return self._wp_idx

    def _compute_pure_pursuit_angle(self, track: RaceTrack, cl_idx: int, lane_offset_m: float) -> float:
        n = len(track.centerline)
        if n < 3:
            return 0.0
        lookahead_m = float(np.clip(1.0 + 0.35 * abs(self.vehicle.speed), 1.1, 2.3))
        cum = getattr(track, "cum_arc_lengths", None)
        total_len = float(getattr(track, "total_track_length", 1.0))
        if cum is not None and len(cum) > n and total_len > 1e-3:
            target_s = (float(cum[cl_idx]) + lookahead_m) % total_len
            la_idx = int(np.searchsorted(cum[:-1], target_s)) % n
        else:
            la_idx = (cl_idx + 5) % n

        wp = track.centerline[la_idx]
        tx, ty = float(track.tangents[la_idx][0]), float(track.tangents[la_idx][1])
        norm = math.hypot(tx, ty) or 1.0
        tx /= norm
        ty /= norm
        # Sol normal: (-ty, tx); sağ şerit lane_offset_m < 0
        gx = float(wp[0]) - ty * float(lane_offset_m)
        gy = float(wp[1]) + tx * float(lane_offset_m)
        dx = gx - self.vehicle.x
        dy = gy - self.vehicle.y
        desired_h = math.atan2(dy, dx)
        alpha = (desired_h - self.vehicle.heading + math.pi) % (2.0 * math.pi) - math.pi
        return float(alpha)

    def _compute_ftg_steer(
        self,
        ranges: np.ndarray,
        pp_angle: float,
        preferred_side: float = 0.0,
    ) -> tuple[float, float, float]:
        """Disparity Extender + Safety Bubble + Follow-The-Gap direksiyon açısı hesaplar."""
        angles = self.lidar.relative_angles
        front_mask = np.abs(angles) <= math.radians(85.0)
        f_angles = angles[front_mask]
        f_ranges = ranges[front_mask].astype(np.float64).copy()
        n_f = len(f_ranges)
        if n_f < 5:
            return pp_angle, float(self.lidar.max_range), float(self.lidar.max_range)

        angle_inc = abs(float(f_angles[1] - f_angles[0])) if n_f > 1 else math.radians(2.0)

        # Ham ileri koridor açıklıkları (TTC & harmanlama için)
        narrow_mask = np.abs(f_angles) <= math.radians(16.0)
        wide_mask = np.abs(f_angles) <= math.radians(36.0)
        front_clear = float(np.min(f_ranges[narrow_mask])) if np.any(narrow_mask) else float(np.min(f_ranges))
        wide_clear = float(np.min(f_ranges[wide_mask])) if np.any(wide_mask) else front_clear

        # 1. Disparity Extender (önce keskin derinlik sıçramalarında gövde genişliğini uzat; 0.0 kenar yayılmasını önle)
        disp_thresh = 0.28
        ext_r = 0.28
        proc = f_ranges.copy()
        for i in range(n_f - 1):
            d0 = f_ranges[i]
            d1 = f_ranges[i + 1]
            if abs(d1 - d0) > disp_thresh:
                d_near = min(d0, d1)
                span = max(2, int(math.ceil(math.asin(min(1.0, ext_r / max(0.18, d_near))) / max(1e-4, angle_inc))))
                if d0 < d1:
                    hi = min(n_f, i + 1 + span)
                    proc[i + 1 : hi] = np.minimum(proc[i + 1 : hi], d0)
                else:
                    lo = max(0, i + 1 - span)
                    proc[lo : i + 1] = np.minimum(proc[lo : i + 1], d1)

        # 2. Safety Bubble (en yakın ham engele güvenli yarıçap tamponu)
        min_idx = int(np.argmin(f_ranges))
        min_d = float(f_ranges[min_idx])
        if min_d < 2.2:
            bubble_r = 0.34
            half_ang = math.asin(min(1.0, bubble_r / max(0.15, min_d)))
            bubble_rays = max(2, int(math.ceil(half_ang / max(1e-4, angle_inc))))
            b_lo = max(0, min_idx - bubble_rays)
            b_hi = min(n_f, min_idx + bubble_rays + 1)
            proc[b_lo:b_hi] = 0.0

        # 3. Follow-The-Gap (en geniş / en derin geçilebilir boşluk)
        gap_thresh = max(0.70, min(1.75, float(np.max(proc)) * 0.42))
        free = proc >= gap_thresh
        best_start, best_end, best_score = 0, 0, -1.0
        i = 0
        while i < n_f:
            if not free[i]:
                i += 1
                continue
            j = i
            while j < n_f and free[j]:
                j += 1
            seg = proc[i:j]
            width = j - i
            mean_d = float(np.mean(seg))
            mid_ang = float(f_angles[(i + j - 1) // 2])
            align_bonus = 1.0 - 0.35 * min(1.0, abs(mid_ang - pp_angle) / math.radians(70.0))
            side_bonus = 1.0 + 0.28 * preferred_side * (1.0 if mid_ang > 0.0 else -1.0)
            score = (width * (0.45 + 0.55 * min(mean_d, 4.5))) * max(0.25, align_bonus) * max(0.5, side_bonus)
            if score > best_score:
                best_score = score
                best_start, best_end = i, j
            i = j

        if best_score > 0.0 and best_end > best_start:
            seg = proc[best_start:best_end]
            deep_idx = best_start + int(np.argmax(seg))
            mid_idx = (best_start + best_end - 1) // 2
            # Geniş boşlukta Pure-Pursuit açısına yakın güvenli ışını tercih et
            target_idx = int(round(0.55 * mid_idx + 0.45 * deep_idx))
            gap_angle = float(f_angles[target_idx])
        else:
            gap_angle = float(f_angles[int(np.argmax(proc))])

        return gap_angle, front_clear, wide_clear

    def _should_yield_traffic(
        self,
        dt: float,
        obs: Obstacle,
        track: RaceTrack,
        rival_obstacles: list,
    ) -> bool:
        """obey_traffic=True iken kırmızı ışık (11/14), yaya (3) ve dur tabelası/çizgisine (4) uyar."""
        if not obs.obey_traffic:
            return False

        hold_timer = float(obs.meta.get("stop_hold_timer", 0.0))
        stop_cooldown = float(obs.meta.get("stop_cooldown", 0.0))
        if stop_cooldown > 0.0:
            obs.meta["stop_cooldown"] = max(0.0, stop_cooldown - dt)
        if hold_timer > 0.0:
            hold_timer = max(0.0, hold_timer - dt)
            obs.meta["stop_hold_timer"] = hold_timer
            if hold_timer == 0.0:
                obs.meta["stop_cooldown"] = 6.0
            return True

        cos_h = math.cos(self.vehicle.heading)
        sin_h = math.sin(self.vehicle.heading)

        # 1. Zemin dur çizgisi kontrolü
        if getattr(track, "stop_lines", None) and obs.meta.get("stop_cooldown", 0.0) <= 0.0:
            for line in track.stop_lines:
                (x1, y1), (x2, y2) = line[:2]
                mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                dx, dy = mx - self.vehicle.x, my - self.vehicle.y
                fwd = dx * cos_h + dy * sin_h
                lat = abs(-dx * sin_h + dy * cos_h)
                if 0.05 <= fwd <= 0.95 and lat <= 0.95:
                    obs.meta["stop_hold_timer"] = 2.5
                    return True

        # 2. Kırmızı trafik ışığı (cls 11/14), yaya (cls 3) ve dur tabelası (cls 4) kontrolü
        for other in rival_obstacles:
            dx = other.x - self.vehicle.x
            dy = other.y - self.vehicle.y
            fwd = dx * cos_h + dy * sin_h
            lat = abs(-dx * sin_h + dy * cos_h)

            is_red_light = other.cls_id == 14 or (
                other.cls_id == 11
                and isinstance(other.meta, dict)
                and other.meta.get("light_state") == "red"
            )
            if is_red_light and 0.0 < fwd <= 2.3 and lat <= 1.25:
                return True

            if other.cls_id == 3 and -0.15 <= fwd <= 2.2 and lat <= 0.95:
                return True

            if (
                other.cls_id == 4
                and obs.meta.get("stop_cooldown", 0.0) <= 0.0
                and 0.15 <= fwd <= 1.55
                and lat <= 1.25
            ):
                obs.meta["stop_hold_timer"] = 2.5
                return True

        return False

    def step(
        self,
        dt: float,
        obs: Obstacle,
        track: RaceTrack,
        rival_obstacles: list,
    ) -> None:
        """LiDAR taraması, otonom kontrol ve Ackermann fiziği ile rakip aracı bir adım ilerletir."""
        prev_x = float(obs.x)
        prev_y = float(obs.y)

        # Dışarıdan konumu güncellendiyse iç aracı senkronize et
        if math.hypot(self.vehicle.x - prev_x, self.vehicle.y - prev_y) > 0.25:
            self.vehicle.x = prev_x
            self.vehicle.y = prev_y
            self.vehicle.heading = float(obs.heading)

        self.cruise_speed = max(0.4, float(obs.meta.get("speed", self.cruise_speed)))
        self.vehicle.max_speed = max(self.cruise_speed * 1.25, 3.5)

        # 1. LiDAR Taraması (135 ışın, 270°, 10m; duvarlar + tüm diğer engeller + ego araç)
        ranges, _, _ = self.lidar.scan(
            self.vehicle.x,
            self.vehicle.y,
            self.vehicle.heading,
            track.wall_segments,
            rival_obstacles,
        )
        self.last_ranges = ranges

        # Ego aracın mesafesini ve öndeki fiziksel engel (kutu/araç/koni) tehdidini değerlendir
        cos_h = math.cos(self.vehicle.heading)
        sin_h = math.sin(self.vehicle.heading)
        ego_min_d = None
        blocking_obs = None
        blocking_fwd = 99.0
        blocking_lat = 0.0

        for other in rival_obstacles:
            dx = other.x - self.vehicle.x
            dy = other.y - self.vehicle.y
            d_euclid = math.hypot(dx, dy)
            if isinstance(other.meta, dict) and other.meta.get("is_ego"):
                ego_min_d = d_euclid if ego_min_d is None else min(ego_min_d, d_euclid)
            if other.cls_id in (0, 1, 2):
                fwd = dx * cos_h + dy * sin_h
                lat_left = -dx * sin_h + dy * cos_h
                obs_r = float(getattr(other, "radius", 0.20))
                if 0.05 < fwd < 2.8 and abs(lat_left) < (0.38 + obs_r):
                    if fwd < blocking_fwd:
                        blocking_fwd = fwd
                        blocking_lat = lat_left
                        blocking_obs = other
        self.last_ego_min_dist = ego_min_d

        # 2. Trafik Kurallarına Uyum Kontrolü (kırmızı ışık, yaya, dur tabelası/çizgisi)
        yielding = self._should_yield_traffic(dt, obs, track, rival_obstacles)
        self.last_yielding = yielding

        # 3. Merkez Çizgi / Şerit Ofseti Pure-Pursuit + FTG Harmanlama
        cl_idx = self._find_closest_wp_idx(track)
        pp_angle = self._compute_pure_pursuit_angle(track, cl_idx, float(obs.lane_offset_m))

        # Önde engel varsa daha geniş LiDAR boşluğu olan tarafı seç (+1 sol, -1 sağ)
        preferred_side = 0.0
        if blocking_obs is not None:
            ang = self.lidar.relative_angles
            left_mean = float(np.mean(ranges[(ang >= math.radians(15.0)) & (ang <= math.radians(65.0))]))
            right_mean = float(np.mean(ranges[(ang <= math.radians(-15.0)) & (ang >= math.radians(-65.0))]))
            if abs(left_mean - right_mean) > 0.25:
                preferred_side = 1.0 if left_mean > right_mean else -1.0
            else:
                # Sağ şeritteyse (lane_offset < 0) sola kaç, değilse engelin tersine kaç
                preferred_side = 1.0 if (obs.lane_offset_m < -0.15 or blocking_lat <= 0.0) else -1.0

        gap_angle, front_clear, wide_clear = self._compute_ftg_steer(
            ranges, pp_angle, preferred_side=preferred_side
        )

        # Dinamik harmanlama: açık yolda şerit takibi, engel/virajda FTG kaçınma
        if blocking_obs is not None or front_clear < 2.2 or wide_clear < 0.95:
            ftg_w = 0.92 if (blocking_obs is not None and blocking_fwd < 2.0) or front_clear < 1.35 else 0.72
        else:
            ftg_w = 0.22
        raw_angle = (1.0 - ftg_w) * pp_angle + ftg_w * gap_angle

        # Yakın engel için ek yanal kaçınma dürtüsü
        if blocking_obs is not None and blocking_fwd < 2.2:
            evade_strength = float(np.clip((2.2 - blocking_fwd) / 1.6, 0.25, 1.0))
            evade_angle = preferred_side * math.radians(22.0) * evade_strength
            raw_angle = 0.55 * raw_angle + 0.45 * evade_angle

        steer_cmd = float(np.clip(raw_angle * 0.95, -self.vehicle.max_steer, self.vehicle.max_steer))
        alpha_s = 1.0 - math.exp(-12.0 * dt)
        self._filtered_steer += alpha_s * (steer_cmd - self._filtered_steer)
        steer_out = float(np.clip(self._filtered_steer, -self.vehicle.max_steer, self.vehicle.max_steer))

        # 4. TTC Frenleme, Viraj Hızı ve Sıkışma Kurtarma
        corridor_mask = np.abs(self.lidar.relative_angles - steer_out * 0.5) <= math.radians(14.0)
        d_corridor = float(np.min(ranges[corridor_mask])) if np.any(corridor_mask) else front_clear
        ttc = d_corridor / max(0.25, abs(self.vehicle.speed))

        curv_info = track.get_curvature_ahead(cl_idx, lookahead_m=3.5) if hasattr(track, "get_curvature_ahead") else {}
        safe_corner_v = float(curv_info.get("safe_corner_speed", self.cruise_speed))
        v_steer = self.cruise_speed / (1.0 + 1.15 * abs(steer_out))
        target_speed = min(self.cruise_speed, safe_corner_v, v_steer)
        emergency_brake = False

        if d_corridor < 1.35:
            target_speed = min(target_speed, max(0.45, self.cruise_speed * (d_corridor / 1.35)))

        if yielding:
            target_speed = 0.0
            emergency_brake = True
            self._recovery_timer = 0.0
            self._stuck_timer = 0.0
        elif self._recovery_timer > 0.0:
            self._recovery_timer = max(0.0, self._recovery_timer - dt)
            target_speed = -0.85
            steer_out = -self._recovery_dir * self.vehicle.max_steer * 0.8
            if d_corridor > 1.25:
                self._recovery_timer = 0.0
        else:
            if d_corridor < 0.36 or (ttc < 0.38 and d_corridor < 0.72):
                target_speed = 0.0
                emergency_brake = True
                self._stuck_timer += dt
                if self._stuck_timer >= 0.45:
                    ang = self.lidar.relative_angles
                    l_avg = float(np.mean(ranges[(ang >= math.radians(20.0)) & (ang <= math.radians(80.0))]))
                    r_avg = float(np.mean(ranges[(ang <= math.radians(-20.0)) & (ang >= math.radians(-80.0))]))
                    self._recovery_dir = 1.0 if l_avg >= r_avg else -1.0
                    self._recovery_timer = 0.65
                    self._stuck_timer = 0.0
            else:
                self._stuck_timer = max(0.0, self._stuck_timer - dt)

        if not yielding and not emergency_brake and self._recovery_timer <= 0.0:
            if target_speed > self._filtered_speed:
                alpha_v = 1.0 - math.exp(-12.0 * dt)
                self._filtered_speed += alpha_v * (target_speed - self._filtered_speed)
                target_speed = self._filtered_speed
            else:
                self._filtered_speed = float(target_speed)
        else:
            self._filtered_speed = float(target_speed)

        # 5. Gerçek Ackermann Fiziği ve Duvar/Engel Çarpışma Çözümlemesi
        self.vehicle.target_steer = steer_out
        self.vehicle.target_speed = float(target_speed)
        self.vehicle.emergency_brake = bool(emergency_brake)

        physical_obs = [o for o in rival_obstacles if o.cls_id in (0, 1, 2, 3)]
        self.vehicle.update(dt, track=track, obstacles=physical_obs)

        obs.x = float(self.vehicle.x)
        obs.y = float(self.vehicle.y)
        obs.heading = float(self.vehicle.heading)
        obs.vx = (obs.x - prev_x) / dt
        obs.vy = (obs.y - prev_y) / dt
        obs.meta["wp_idx"] = int(self._wp_idx)

        self.last_steer_rad = steer_out
        self.last_target_speed = float(target_speed)
