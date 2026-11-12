"""
Otonom 1:10 RC Araç Simülatörü - Pist Fiziği, Ackermann Araç Dinamiği ve 2B LiDAR Raycaster
28.5m x 11.0m RoboRacer / F1TENTH yarış pisti geometrisi, dinamik rakip araçlar,
Ackermann Kinematik Bisiklet Modeli ve 270-ışınlı 2D LiDAR simülasyonu.
"""

import math
import numpy as np

from config import load_config


class Obstacle:
    """Pist üzerindeki statik veya dinamik engel nesnesi."""
    def __init__(self, obj_id, cls_id, x, y, width=0.35, length=0.35, height=0.35,
                 heading=0.0, vx=0.0, vy=0.0, is_dynamic=False, meta=None):
        self.obj_id = obj_id
        self.cls_id = cls_id  # 0: rc_car, 1: box, 2: cone, 3: pedestrian, 4: sign
        self.x = x
        self.y = y
        self.width = width
        self.length = length
        self.height = height
        self.heading = heading
        self.vx = vx
        self.vy = vy
        self.is_dynamic = is_dynamic
        self.meta = meta or {}
        # Etki yarıçapı (LiDAR ve çarpışma için)
        self.radius = max(width, length) / 2.0

    def update(self, dt, track=None):
        """Dinamik engellerin hareketini günceller."""
        if not self.is_dynamic:
            return

        if self.cls_id == 0:  # Rakip RC Araç
            # Yol merkez çizgisi (centerline) boyunca yarış çizgisi takibi
            if track is not None and len(track.centerline) > 2:
                wp_idx = self.meta.get("wp_idx", 0)
                target_wp = track.centerline[wp_idx]
                dx = target_wp[0] - self.x
                dy = target_wp[1] - self.y
                dist = math.hypot(dx, dy)
                speed = self.meta.get("speed", 2.2)  # m/s

                if dist < 0.8:
                    wp_idx = (wp_idx + 1) % len(track.centerline)
                    self.meta["wp_idx"] = wp_idx
                    target_wp = track.centerline[wp_idx]
                    dx = target_wp[0] - self.x
                    dy = target_wp[1] - self.y

                target_heading = math.atan2(dy, dx)
                # Yumuşak açı takibi
                diff = (target_heading - self.heading + math.pi) % (2 * math.pi) - math.pi
                self.heading += diff * min(1.0, 5.0 * dt)
                self.x += speed * math.cos(self.heading) * dt
                self.y += speed * math.sin(self.heading) * dt

        elif self.cls_id == 3:  # Dinamik Yaya (Yaya geçidinde ileri-geri salınım)
            p_dist = self.meta.get("patrol_dist", 1.8)
            p_dir = self.meta.get("patrol_dir", 1)
            p_origin = self.meta.get("patrol_origin", (self.x, self.y))
            speed = 0.45  # 0.45 m/s yavaş yürüme hızı

            # Yaya geçidi dikey ekseninde hareket
            self.y += p_dir * speed * dt
            if abs(self.y - p_origin[1]) > p_dist / 2.0:
                self.meta["patrol_dir"] = -p_dir

        elif self.cls_id in (11, 14, 15, 16):  # Dinamik Trafik Işığı Döngüsü (Kırmızı -> Yeşil -> Sarı)
            timer = self.meta.get("cycle_timer", 0.0) + dt
            # 10.5 saniyelik periyot: 0..4.0s Kırmızı (14), 4.0..9.0s Yeşil (16), 9.0..10.5s Sarı (15)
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


class AckermannVehicle:
    """
    1:10 Ölçekli Otonom RC Araç Kinematik Bisiklet Modeli (Kinematic Bicycle Model).
    Dingil mesafesi L = 0.32m, maksimum direksiyon açısı ±26°, maksimum ivme 4.5 m/s².
    """
    def __init__(self, x=3.5, y=2.2, heading=0.0, cfg=None):
        vehicle_cfg = (cfg or load_config()).get("vehicle", {})

        # Araç Geometrik Parametreleri (config.yaml)
        self.L = float(vehicle_cfg.get("wheelbase_m", 0.32))
        self.width = float(vehicle_cfg.get("width_m", 0.28))
        self.length = float(vehicle_cfg.get("length_m", 0.46))
        self.radius = float(vehicle_cfg.get("radius_m", 0.18))

        # Durum Değişkenleri
        self.x = x             # X konumu (metre)
        self.y = y             # Y konumu (metre)
        self.heading = heading # Araç yönelimi / yaw (radyan)
        self.speed = 0.0       # Çizgisel hız (m/s)
        self.steer = 0.0       # Ön tekerlek direksiyon açısı (radyan)

        # Aktüatör ve Dinamik Limitler (config.yaml)
        self.max_steer = math.radians(float(vehicle_cfg.get("max_steer_deg", 26.0)))
        self.max_speed = float(vehicle_cfg.get("max_speed_mps", 10.0))
        self.max_accel = float(vehicle_cfg.get("max_accel_mps2", 4.5))
        self.max_decel = float(vehicle_cfg.get("max_decel_mps2", 8.5))
        self.max_steer_rate = math.radians(float(vehicle_cfg.get("max_steer_rate_dps", 160.0)))

        # Kontrol Komutları
        self.target_speed = 0.0
        self.target_steer = 0.0
        self.emergency_brake = False

        # Headless değerlendirme için çarpışma sayacı
        self.collision_count = 0

    def update(self, dt, track=None):
        """Zaman adımı dt boyunca Ackermann kinematiğini sayısal entegre eder."""
        # 1. Direksiyon Açısı Aktüatör Simülasyonu (Servo Tepki Sınırı)
        steer_diff = self.target_steer - self.steer
        max_delta_steer = self.max_steer_rate * dt
        if abs(steer_diff) > max_delta_steer:
            self.steer += math.copysign(max_delta_steer, steer_diff)
        else:
            self.steer = self.target_steer
        self.steer = max(-self.max_steer, min(self.max_steer, self.steer))

        # 2. Hızlanma / Frenleme Dinamiği
        if self.emergency_brake:
            # Acil refleks freni (tam kuvvet 8.5 m/s²)
            if self.speed > 0:
                self.speed = max(0.0, self.speed - self.max_decel * dt)
            elif self.speed < 0:
                self.speed = min(0.0, self.speed + self.max_decel * dt)
        else:
            speed_diff = self.target_speed - self.speed
            if speed_diff > 0:
                acc = min(self.max_accel, speed_diff / dt if dt > 0 else 0)
                self.speed += acc * dt
            else:
                # Normal yumuşak frenleme / motor kompresyonu (sert tekerlek kitlemesi yok!)
                smooth_decel = min(3.0, max(1.2, 1.8 * abs(speed_diff)))
                dec = min(smooth_decel, -speed_diff / dt if dt > 0 else 0)
                self.speed -= dec * dt

        self.speed = max(-2.5, min(self.max_speed, self.speed))

        # 3. Ackermann Bisiklet Modeli Diferansiyel Denklemleri
        # x_dot = v * cos(psi)
        # y_dot = v * sin(psi)
        # psi_dot = (v / L) * tan(delta)
        self.x += self.speed * math.cos(self.heading) * dt
        self.y += self.speed * math.sin(self.heading) * dt
        self.heading += (self.speed / self.L) * math.tan(self.steer) * dt
        self.heading = (self.heading + math.pi) % (2 * math.pi) - math.pi

        # 4. Pist Sınır Bariyerleri ile Fiziksel Çarpışma Çözümleme
        if track is not None:
            self.resolve_wall_collision(track)

    def resolve_wall_collision(self, track):
        """
        Aracın pist dışına çıkmasını kesin olarak engelleyen çok noktalı (ön/orta/arka)
        bariyer çarpışma fiziği.
        """
        car_half_w = self.width / 2.0 + 0.03  # 0.17 metre çarpışma kalkanı
        offset_l = self.L / 2.0 + 0.05        # 0.21 metre ön/arka tampon mesafesi

        cos_h = math.cos(self.heading)
        sin_h = math.sin(self.heading)

        check_points = [
            (self.x + offset_l * cos_h, self.y + offset_l * sin_h),  # Ön tampon
            (self.x, self.y),                                        # Araç merkezi
            (self.x - offset_l * cos_h, self.y - offset_l * sin_h),  # Arka tampon
        ]

        collided = False
        for px, py in check_points:
            for (x1, y1), (x2, y2) in track.wall_segments:
                dx = x2 - x1
                dy = y2 - y1
                l2 = dx * dx + dy * dy
                if l2 < 1e-6:
                    continue

                t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
                proj_x = x1 + t * dx
                proj_y = y1 + t * dy

                dist = math.hypot(px - proj_x, py - proj_y)
                if dist < car_half_w:
                    collided = True
                    overlap = car_half_w - dist
                    if dist > 1e-4:
                        nx = (px - proj_x) / dist
                        ny = (py - proj_y) / dist
                    else:
                        nx, ny = 1.0, 0.0

                    self.x += nx * overlap
                    self.y += ny * overlap

                    v_dot_n = self.speed * (cos_h * nx + sin_h * ny)
                    if v_dot_n < 0:
                        self.speed = max(0.2, self.speed * 0.85)

        if collided:
            self.collision_count += 1

    def reset(self, x=3.5, y=2.2, heading=0.0):
        self.x = x
        self.y = y
        self.heading = heading
        self.speed = 0.0
        self.steer = 0.0
        self.target_speed = 0.0
        self.target_steer = 0.0
        self.emergency_brake = False
        self.collision_count = 0


class RaceTrack:
    """
    28.5m x 11.0m Kapalı Alan Yarış Pisti (RoboRacer / F1TENTH / CAuDri-Challenge Geometrisi).
    Dış duvarlar, iç ada duvarları, yarış çizgisi (centerline), şerit çizgileri
    ve apex kerb (bordür) koordinatlarını içerir.
    """
    def __init__(self, width_m=None, height_m=None, cfg=None):
        track_cfg = (cfg or load_config()).get("track", {})
        self.width_m = float(track_cfg.get("width_m", 28.5)) if width_m is None else float(width_m)
        self.height_m = float(track_cfg.get("height_m", 11.0)) if height_m is None else float(height_m)

        # 1. Merkez Yarış Çizgisi (Centerline Waypoints)
        # 28.5x11m alana optimize edilmiş akıcı şikanlı yarış çizgisi
        raw_centerline = [
            (3.5, 2.2), (8.0, 2.2), (14.0, 2.2), (20.0, 2.2), (24.0, 2.4),
            (26.2, 3.5), (26.6, 5.5), (26.2, 7.5), (24.0, 8.8), (20.5, 9.0),
            (16.5, 8.5), (14.0, 7.2), (11.5, 8.8), (8.0, 9.0), (4.5, 8.8),
            (2.2, 7.5), (1.8, 5.5), (2.2, 3.5)
        ]
        self.centerline = self._smooth_polyline(raw_centerline, num_subdivisions=4)
        self.cl_arr = np.array(self.centerline, dtype=np.float32)
        self._precompute_arc_lengths()

        # 2. Dış ve İç Pist Sınır Duvarları (Paralel Ofsetler)
        self.track_width = float(track_cfg.get("lane_width_m", 2.4))  # Ortalama pist genişliği (metre)
        self.outer_walls = []
        self.inner_walls = []
        self._build_boundary_walls()

        # 3. Apex Kerb Çizgileri (Viraj Bordürleri)
        self.kerbs = self._generate_apex_kerbs()

        # 4. Bitiş / Başlangıç Çizgisi
        self.start_line = ((3.5, 1.0), (3.5, 3.4))

    def _precompute_arc_lengths(self):
        """Merkez çizgisi boyunca gerçek yay uzunluklarını, teğet ve eğrilikleri hesaplar."""
        n = len(self.centerline)
        dists = np.zeros(n, dtype=np.float32)
        for i in range(n):
            p0 = self.centerline[i]
            p1 = self.centerline[(i + 1) % n]
            dists[i] = math.hypot(p1[0] - p0[0], p1[1] - p0[1])

        self.cum_arc_lengths = np.concatenate([[0.0], np.cumsum(dists)]).astype(np.float32)
        self.total_track_length = float(self.cum_arc_lengths[-1])

        # Her nokta için birim teğet ve açısal eğrilik
        self.tangents = np.zeros((n, 2), dtype=np.float32)
        self.curvatures = np.zeros(n, dtype=np.float32)
        for i in range(n):
            p_prev = self.centerline[(i - 1) % n]
            p_next = self.centerline[(i + 1) % n]
            dx = p_next[0] - p_prev[0]
            dy = p_next[1] - p_prev[1]
            seg_len = math.hypot(dx, dy) + 1e-6
            self.tangents[i] = [dx / seg_len, dy / seg_len]

            h_prev = math.atan2(self.centerline[i][1] - p_prev[1], self.centerline[i][0] - p_prev[0])
            h_next = math.atan2(p_next[1] - self.centerline[i][1], p_next[0] - self.centerline[i][0])
            dh = (h_next - h_prev + math.pi) % (2 * math.pi) - math.pi
            self.curvatures[i] = abs(dh) / (seg_len + 1e-6)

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
                # Sola dik normal vektör
                nx = -dy / length
                ny = dx / length

            p_curr = self.centerline[i]
            # Dış duvar (+normal)
            outer_pts.append((p_curr[0] + nx * half_w, p_curr[1] + ny * half_w))
            # İç duvar (-normal)
            inner_pts.append((p_curr[0] - nx * half_w, p_curr[1] - ny * half_w))

        # Duvar segmentlerini oluştur (Line Segments: [((x1, y1), (x2, y2)), ...])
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
        """Viraj içlerindeki kırmızı-beyaz apex bordür çizgilerini belirler."""
        kerbs = []
        n = len(self.inner_polygon)
        # Eğriliğin yüksek olduğu viraj bölgeleri
        for i in range(0, n, 4):
            p1 = self.inner_polygon[i]
            p2 = self.inner_polygon[(i + 3) % n]
            kerbs.append((p1, p2))
        return kerbs

    def get_closest_centerline_info(self, x, y, lookahead_m=2.5, car_heading=None):
        """
        Aracın (x, y) konumuna göre pist merkez çizgisi ve hedef rota parametrelerini
        gerçek metrik yay uzunluğu (arc-length) ve yön uyumu ile hesaplar.
        """
        cl = self.centerline
        n = len(cl)
        dists = np.hypot(self.cl_arr[:, 0] - x, self.cl_arr[:, 1] - y)

        if car_heading is not None:
            car_tan = np.array([math.cos(car_heading), math.sin(car_heading)], dtype=np.float32)
            dots = np.sum(self.tangents * car_tan, axis=1)
            effective_dists = dists + np.where(dots > 0.0, 0.0, 8.0)
            closest_idx = int(np.argmin(effective_dists))
        else:
            closest_idx = int(np.argmin(dists))

        d_cl = float(dists[closest_idx])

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
        closest_s = float(self.cum_arc_lengths[closest_idx])
        target_s = (closest_s + max(1.2, float(lookahead_m))) % self.total_track_length
        target_idx = int(np.searchsorted(self.cum_arc_lengths, target_s)) % n
        lookahead_wp = cl[target_idx]

        dx = lookahead_wp[0] - x
        dy = lookahead_wp[1] - y
        goal_heading = math.atan2(dy, dx)

        # İleri viraj eğriliği ve dinamik apeks hız limiti hesabı
        window_steps = max(6, int(lookahead_m / 0.15))
        curv_slice = [self.curvatures[(closest_idx + k) % n] for k in range(window_steps)]
        max_curv = float(np.max(curv_slice))
        is_approaching_curve = (max_curv > 0.20)
        safe_corner_speed = math.sqrt(4.5 / max(0.04, max_curv))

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
    2B LiDAR Sensör Simülatörü.
    Araç kamerası ile eş-eksenli (co-aligned), 270° görüş açısı,
    270 lazer ışını, 12 metre maksimum menzil.
    Pist duvarları, statik engeller ve hareketli araçlarla kesişim hesaplar.
    """
    def __init__(self, fov_deg=None, num_rays=None, max_range=None, cfg=None):
        lidar_cfg = (cfg or load_config()).get("lidar", {})
        self.fov_rad = math.radians(float(lidar_cfg.get("fov_deg", 270.0)) if fov_deg is None else float(fov_deg))
        self.num_rays = int(lidar_cfg.get("num_rays", 270)) if num_rays is None else int(num_rays)
        self.max_range = float(lidar_cfg.get("max_range_m", 12.0)) if max_range is None else float(max_range)
        # Aracın ileri eksenine göre yerel açı dizisi: [-135° .. +135°]
        self.relative_angles = np.linspace(-self.fov_rad / 2.0, self.fov_rad / 2.0, self.num_rays)

    def scan(self, car_x, car_y, car_heading, wall_segments, obstacles):
        """
        Raycasting motoru: 270 ışının en yakın kesişim mesafelerini hesaplar.
        Geriye: ranges (metre), angles (radyan, global eksen), hit_points [(x, y), ...] döndürür.
        """
        # Işınların global açıları
        global_angles = (car_heading + self.relative_angles + math.pi) % (2 * math.pi) - math.pi
        ray_dx = np.cos(global_angles)
        ray_dy = np.sin(global_angles)

        # Başlangıçta tüm mesafeler maksimum
        ranges = np.full(self.num_rays, self.max_range, dtype=np.float32)

        # 1. Duvar Segmentleri ile Işın Kesişimi
        # p1=(x1, y1), p2=(x2, y2)
        # Ray: (car_x, car_y) + t * (dx, dy)
        for (x1, y1), (x2, y2) in wall_segments:
            # Segment vektörü
            sx = x2 - x1
            sy = y2 - y1

            # Vektörel determinant kontrolü (2D Ray-Segment Intersection)
            # t = ((x1 - car_x)*sy - (y1 - car_y)*sx) / (ray_dx*sy - ray_dy*sx)
            # u = ((x1 - car_x)*ray_dy - (y1 - car_y)*ray_dx) / (ray_dx*sy - ray_dy*sx)
            denom = ray_dx * sy - ray_dy * sx
            valid_mask = np.abs(denom) > 1e-6

            dx1 = x1 - car_x
            dy1 = y1 - car_y
            t = (dx1 * sy - dy1 * sx) / np.where(valid_mask, denom, 1.0)
            u = (dx1 * ray_dy - dy1 * ray_dx) / np.where(valid_mask, denom, 1.0)

            hit_mask = valid_mask & (t > 0.05) & (t < ranges) & (u >= 0.0) & (u <= 1.0)
            ranges[hit_mask] = t[hit_mask]

        # 2. Engeller ile Işın Kesişimi (Dairesel Çarpışma Hacmi)
        for obs in obstacles:
            if obs.cls_id in (12, 13):
                # Asfalt üzerindeki şerit ve yaya geçidi boyaları 2B LiDAR ışınlarını fiziksel olarak kesmez
                continue
            ox = obs.x - car_x
            oy = obs.y - car_y
            dist_to_obs = math.hypot(ox, oy)
            if dist_to_obs > self.max_range + obs.radius:
                continue

            # Işın yönü boyunca izdüşüm: dot = ox * ray_dx + oy * ray_dy
            proj = ox * ray_dx + oy * ray_dy
            # Dik uzaklık karesi: perp_sq = dist_to_obs^2 - proj^2
            perp_sq = (dist_to_obs * dist_to_obs) - (proj * proj)
            r_sq = obs.radius * obs.radius

            obs_hit_mask = (proj > 0.05) & (perp_sq >= 0.0) & (perp_sq <= r_sq)
            if np.any(obs_hit_mask):
                d_hit = proj[obs_hit_mask] - np.sqrt(np.maximum(0.0, r_sq - perp_sq[obs_hit_mask]))
                closer_mask = (d_hit > 0.05) & (d_hit < ranges[obs_hit_mask])
                # Maskeleme güncellemesi
                indices = np.where(obs_hit_mask)[0][closer_mask]
                ranges[indices] = d_hit[closer_mask]

        # 3. Kesişim Noktalarının Hesaplanması
        hit_x = car_x + ranges * ray_dx
        hit_y = car_y + ranges * ray_dy
        hit_points = np.stack([hit_x, hit_y], axis=1)

        return ranges, global_angles, hit_points
