"""
Otonom 1:10 RC Araç Simülatörü - 3B Perspektif Kamera Render Motoru
Intel RealSense D435i spesifikasyonu: 640x640 çözünürlük, 87° HFOV, yerden 15cm yükseklik.
Gerçekçi asfalt pist, şerit çizgileri, Z-sıralı güvenlik duvarları, 1D yatay derinlik tamponu ile
gerçek oklüzyon, zemine izdüşümlü yaya geçidi/dur çizgisi/park alanları ve gerçekçi kamera
optiği/aydınlatma efektleri ile 3B perspektif render gerçekleştirir.
"""

import os
import math
import cv2
import numpy as np

from config import load_config, resolve_path, imread_unicode


class Camera3DRenderer:
    """
    Aracın ön tamponuna monte edilmiş Intel RealSense D435i kamerayı simüle eder.
    640x640 BGR görüntü üretir ve tespit edilen nesnelerin izdüşüm kutularını saklar.
    """

    def __init__(
        self,
        width=None,
        height=None,
        hfov_deg=None,
        cam_height=None,
        pitch_deg=None,
        asset_dir="assets",
        cfg=None,
    ):
        cam_cfg = (cfg or load_config()).get("camera", {})
        self.width = int(cam_cfg.get("width", 640)) if width is None else int(width)
        self.height = int(cam_cfg.get("height", 640)) if height is None else int(height)
        self.cam_height = (
            float(cam_cfg.get("mount_height_m", 0.15))
            if cam_height is None
            else float(cam_height)
        )
        pitch = float(cam_cfg.get("pitch_deg", -6.5)) if pitch_deg is None else float(pitch_deg)
        self.pitch_rad = math.radians(pitch)

        # Kamera İçsel Parametreleri (Intrinsics, config.yaml)
        self.hfov_rad = math.radians(
            float(cam_cfg.get("hfov_deg", 87.0)) if hfov_deg is None else float(hfov_deg)
        )
        configured_w = int(cam_cfg.get("width", self.width))
        configured_h = int(cam_cfg.get("height", self.height))
        matches_config = self.width == configured_w and self.height == configured_h
        self.fx = (
            float(cam_cfg.get("fx") or ((self.width / 2.0) / math.tan(self.hfov_rad / 2.0)))
            if matches_config
            else (self.width / 2.0) / math.tan(self.hfov_rad / 2.0)
        )
        self.fy = float(cam_cfg.get("fy") or self.fx) if matches_config else self.fx
        self.cx = float(cam_cfg.get("cx", self.width / 2.0)) if matches_config else self.width / 2.0
        self.cy = float(cam_cfg.get("cy", self.height / 2.0)) if matches_config else self.height / 2.0

        # Ufuk Çizgisi v Koordinatı: v_horiz = cy + fy * tan(pitch)
        self.v_horizon = int(self.cy + self.fy * math.tan(self.pitch_rad))

        # Sprite ve Doku Görsellerini Yükle
        self.asset_dir = resolve_path(asset_dir)
        self.sprites = {}
        self.sprite_alpha_bounds = {}
        self.sprite_alpha_ratios = {}
        self.wall_texture = None
        self._wall_band_scales = (1.15, 1.0, 0.72)
        self._load_assets()

        # Önbellekler (Arka plan şablonları, optik bozulma LUT, aydınlatma maskeleri, gürültü havuzu)
        self._bg_template_cache = {}
        self._lens_lut_cache = {}
        self._lighting_mask_cache = {}
        self._realism_buf = None
        self._noise_buf = None
        self._noise_pool = None
        self._noise_pool_std = None
        self._noise_pool_scaled = None
        self._default_rng = np.random.default_rng()

        # Projeksiyon Çıktıları (YOLO ve Füzyon İçin)
        self.projected_boxes = []  # [(u1, v1, u2, v2, cls_id, obj_id, dist_m), ...]
        self._bg_template = self._build_background_template()

    @staticmethod
    def _cache_get_lru(cache, key):
        if key not in cache:
            return None
        val = cache.pop(key)
        cache[key] = val
        return val

    @staticmethod
    def _cache_put_bounded(cache, key, value, max_entries=64):
        if key in cache:
            cache.pop(key)
        elif len(cache) >= max_entries:
            cache.pop(next(iter(cache)))
        cache[key] = value
        return value

    def _build_background_template(self, v_horizon=None):
        """Sabit tavan/ufuk/asfalt arka plan şablonunu önbellekten döndürür veya vektörel üretir."""
        raw_vh = self.v_horizon if v_horizon is None else int(v_horizon)
        v_h = max(100, min(self.height - 100, raw_vh))
        cached = self._cache_get_lru(self._bg_template_cache, v_h)
        if cached is not None:
            return cached.copy()

        bg = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        ys_top = np.arange(v_h, dtype=np.float64)
        c_top = (25.0 + 35.0 * (ys_top / float(v_h))).astype(np.int32)
        bg[:v_h, :, 0] = (c_top + 5)[:, None]
        bg[:v_h, :, 1] = c_top[:, None]
        bg[:v_h, :, 2] = (c_top - 2)[:, None]

        for light_x in [self.width // 4, self.width // 2, 3 * self.width // 4]:
            cv2.line(
                bg,
                (light_x, 0),
                (int(self.cx + (light_x - self.cx) * 0.25), v_h),
                (230, 240, 255),
                2,
                cv2.LINE_AA,
            )
        cv2.rectangle(bg, (0, v_h - 18), (self.width, v_h), (50, 50, 55), -1)

        ys_bot = np.arange(v_h, self.height, dtype=np.float64)
        progress = (ys_bot - v_h) / float(self.height - v_h)
        asphalt_val = (45.0 + 35.0 * np.power(progress, 1.3)).astype(np.int32)
        bg[v_h:, :, 0] = (asphalt_val + 2)[:, None]
        bg[v_h:, :, 1] = asphalt_val[:, None]
        bg[v_h:, :, 2] = (asphalt_val - 2)[:, None]

        self._cache_put_bounded(self._bg_template_cache, v_h, bg, max_entries=64)
        return bg.copy()

    def _load_assets(self):
        """assets/ klasöründeki RGBA sprite ve dokuları Unicode güvenli olarak hafızaya yükler."""
        sprite_files = {
            0: ("rc_car_alpha.png", "rc_car.png"),
            1: ("box_obstacle_alpha.png", "box_obstacle.png"),
            2: ("traffic_cone_alpha.png", "traffic_cone.png"),
            3: ("pedestrian_alpha.png", "pedestrian.png"),
            4: ("traffic_sign_alpha.png", "sign_stop.png"),
            5: ("sign_crosswalk.png", "sign_crosswalk.png"),
            6: ("sign_parking.png", "traffic_sign_park.png"),
            7: ("sign_priority.png", "sign_priority.png"),
            8: ("sign_highway_entry.png", "sign_highway_entry.png"),
            9: ("sign_highway_exit.png", "sign_highway_exit.png"),
            10: ("sign_no_entry.png", "sign_no_entry.png"),
            11: ("traffic_light.png", "light_red.png"),
            13: ("zebra_crossing.png", "zebra_crossing.png"),
            14: ("light_red.png", "traffic_light.png"),
            15: ("light_yellow.png", "traffic_light.png"),
            16: ("light_green.png", "traffic_light.png"),
        }
        for cls_id, (alpha_file, fallback_file) in sprite_files.items():
            alpha_path = os.path.join(self.asset_dir, alpha_file)
            fallback_path = os.path.join(self.asset_dir, fallback_file)
            chosen_path = alpha_path if os.path.exists(alpha_path) else fallback_path
            if os.path.exists(chosen_path):
                img = imread_unicode(chosen_path, cv2.IMREAD_UNCHANGED)
                if img is not None and img.ndim == 3 and img.shape[2] == 4:
                    sh, sw = img.shape[:2]
                    ys, xs = np.where(img[:, :, 3] > 20)
                    if len(xs) > 0 and len(ys) > 0:
                        ax1, ay1 = int(xs.min()), int(ys.min())
                        ax2, ay2 = int(xs.max()), int(ys.max())
                        self.sprite_alpha_bounds[cls_id] = (ax1, ay1, ax2, ay2)
                        self.sprite_alpha_ratios[cls_id] = (
                            ax1 / float(sw),
                            ay1 / float(sh),
                            (ax2 + 1) / float(sw),
                            (ay2 + 1) / float(sh),
                        )
                    else:
                        self.sprite_alpha_bounds[cls_id] = (0, 0, max(0, sw - 1), max(0, sh - 1))
                        self.sprite_alpha_ratios[cls_id] = (0.0, 0.0, 1.0, 1.0)
                    self.sprites[cls_id] = img
                else:
                    print(f"[!] Uyarı: {chosen_path} 4-kanallı RGBA olarak yüklenemedi.")

        wall_path = os.path.join(self.asset_dir, "wall_barrier.png")
        wall_img = imread_unicode(wall_path, cv2.IMREAD_COLOR) if os.path.exists(wall_path) else None
        if wall_img is not None and wall_img.ndim == 3 and wall_img.shape[0] >= 3:
            self.wall_texture = wall_img
            row_luma = np.mean(wall_img.astype(np.float32), axis=(1, 2))
            mean_luma = max(1.0, float(np.mean(row_luma)))
            h_tex = len(row_luma)
            self._wall_band_scales = (
                float(np.clip(np.mean(row_luma[: h_tex // 3]) / mean_luma, 0.78, 1.35)),
                float(np.clip(np.mean(row_luma[h_tex // 3 : 2 * h_tex // 3]) / mean_luma, 0.78, 1.30)),
                float(np.clip(np.mean(row_luma[2 * h_tex // 3 :]) / mean_luma, 0.55, 1.15)),
            )
        else:
            self.wall_texture = None

    @staticmethod
    def _world_to_cam(x_w, y_w, car_x, car_y, cos_h, sin_h):
        """Dünya noktasını kamera düzlemindeki (x_cam, z_cam) koordinatlarına dönüştürür."""
        dx = x_w - car_x
        dy = y_w - car_y
        z_cam = dx * cos_h + dy * sin_h
        x_cam = dx * sin_h - dy * cos_h
        return x_cam, z_cam

    def _clip_segment_near_plane(self, x1, z1, x2, z2, z_near=0.22):
        """Kamera uzayındaki 2B doğru parçasını z_cam = z_near yakın düzlemine kırpar."""
        if z1 <= z_near and z2 <= z_near:
            return None
        if z1 <= z_near:
            t = (z_near - z1) / max(1e-6, z2 - z1)
            x1 = x1 + t * (x2 - x1)
            z1 = z_near
        elif z2 <= z_near:
            t = (z_near - z2) / max(1e-6, z1 - z2)
            x2 = x2 + t * (x1 - x2)
            z2 = z_near
        return (x1, z1), (x2, z2)

    def _clip_polygon_near_plane(self, pts_cam, z_near=0.22):
        """Sutherland-Hodgman algoritmasıyla kamera uzayı çokgenini z_cam >= z_near düzlemine kırpar."""
        if not pts_cam:
            return []
        output = []
        prev_x, prev_z = pts_cam[-1]
        prev_in = prev_z >= z_near
        for curr_x, curr_z in pts_cam:
            curr_in = curr_z >= z_near
            if curr_in != prev_in:
                t = (z_near - prev_z) / (curr_z - prev_z if abs(curr_z - prev_z) > 1e-6 else 1e-6)
                ix = prev_x + t * (curr_x - prev_x)
                output.append((ix, z_near))
            if curr_in:
                output.append((curr_x, curr_z))
            prev_x, prev_z, prev_in = curr_x, curr_z, curr_in
        return output

    def _project_cam_point(self, x_cam, z_cam, z_w, pitch_rad=None):
        """Kamera uzayındaki (x_cam, z_cam, z_w) noktasını piksel (u, v, z_cam)'e izdüşürür."""
        p_rad = self.pitch_rad if pitch_rad is None else pitch_rad
        delta_h = z_w - self.cam_height
        cos_p = math.cos(p_rad)
        sin_p = math.sin(p_rad)
        y_pitch = delta_h * cos_p - z_cam * sin_p
        z_pitched = delta_h * sin_p + z_cam * cos_p

        if z_pitched <= 0.15:
            return None, None, z_cam

        u = self.cx + self.fx * (x_cam / z_pitched)
        v = self.cy - self.fy * (y_pitch / z_pitched)
        return int(u), int(v), z_cam

    def project_point(
        self,
        x_w,
        y_w,
        z_w,
        car_x,
        car_y,
        car_heading,
        cos_h=None,
        sin_h=None,
        pitch_rad=None,
    ):
        """
        Dünya koordinatındaki (x_w, y_w, z_w) noktasını kamera piksel (u, v) ve derinlik Z'ye dönüştürür.
        """
        if cos_h is None:
            cos_h = math.cos(car_heading)
        if sin_h is None:
            sin_h = math.sin(car_heading)
        x_cam, z_cam = self._world_to_cam(x_w, y_w, car_x, car_y, cos_h, sin_h)
        return self._project_cam_point(x_cam, z_cam, z_w, pitch_rad=pitch_rad)

    def _project_ground_cam_point(self, x_cam, z_cam, v_horizon=None):
        """Kamera uzayındaki zemin noktasını alt yarı düzleme (v > v_horizon) izdüşürür."""
        if z_cam <= 0.2199:
            return None, None, z_cam
        raw_vh = self.v_horizon if v_horizon is None else int(v_horizon)
        v_h = max(100, min(self.height - 100, raw_vh))
        u = int(self.cx + self.fx * (x_cam / z_cam))
        v = int(v_h + (self.height - v_h) * (0.68 / (z_cam + 0.46)))
        return u, v, z_cam

    def _project_ground_line_point(
        self,
        x_w,
        y_w,
        car_x,
        car_y,
        car_heading,
        cos_h=None,
        sin_h=None,
        v_horizon=None,
    ):
        """
        Yol yüzeyi üzerindeki (z_w = 0) şerit noktalarını kameranın alt yarı düzlemine
        (v_horizon .. height) perspektif olarak izdüşürür.
        """
        if cos_h is None:
            cos_h = math.cos(car_heading)
        if sin_h is None:
            sin_h = math.sin(car_heading)
        x_cam, z_cam = self._world_to_cam(x_w, y_w, car_x, car_y, cos_h, sin_h)
        return self._project_ground_cam_point(x_cam, z_cam, v_horizon=v_horizon)

    def render(
        self,
        car_x,
        car_y,
        car_heading,
        track,
        obstacles,
        white_line_mode=False,
        realism=None,
        rng=None,
        speed_mps: float = 0.0,
        yaw_rate_rps: float = 0.0,
        pitch_offset_deg: float = 0.0,
        lighting_preset: str = None,
    ):
        """
        640x640 birinci şahıs perspektif kamera görüntüsünü render eder.
        Döndürür: frame_bgr (640x640x3 uint8), self.projected_boxes
        """
        self.projected_boxes = []
        cos_h = math.cos(car_heading)
        sin_h = math.sin(car_heading)

        eff_pitch_rad = self.pitch_rad + math.radians(float(pitch_offset_deg))
        if abs(pitch_offset_deg) > 1e-4:
            eff_v_horizon = int(self.cy + self.fy * math.tan(eff_pitch_rad))
            v_h = max(100, min(self.height - 100, eff_v_horizon))
            cached_bg = self._cache_get_lru(self._bg_template_cache, v_h)
            frame = (
                cached_bg.copy()
                if cached_bg is not None
                else self._build_background_template(v_horizon=v_h)
            )
        else:
            eff_v_horizon = self.v_horizon
            frame = self._bg_template.copy()

        # 3. Pist Sınır Duvarlarını Z-sıralı olarak çiz ve 1D derinlik tamponu oluştur
        wall_zbuf = None
        if not white_line_mode:
            wall_zbuf = self._render_track_walls(
                frame,
                car_x,
                car_y,
                car_heading,
                track,
                cos_h=cos_h,
                sin_h=sin_h,
                pitch_rad=eff_pitch_rad,
            )

        # 4. Yol Şerit Çizgilerini Çiz (Sınır çizgileri, düz/kesikli orta çizgi, dur çizgisi, park alanları)
        self._render_lane_markings(
            frame,
            car_x,
            car_y,
            car_heading,
            track,
            white_line_mode=white_line_mode,
            cos_h=cos_h,
            sin_h=sin_h,
            v_horizon=eff_v_horizon,
        )

        # 5. 3B Nesneler (Yaya geçitleri zemine, diğer engeller billboard olarak; duvar oklüzyonu ile)
        visible_obstacles = []
        for obs in obstacles:
            if white_line_mode and obs.cls_id == 2:
                continue
            _, z_cam = self._world_to_cam(obs.x, obs.y, car_x, car_y, cos_h, sin_h)
            if 0.30 <= z_cam <= 14.0:
                visible_obstacles.append((z_cam, obs))

        # Derinliğe göre azalan sırada sırala (farthest first)
        visible_obstacles.sort(key=lambda item: item[0], reverse=True)

        for z_cam, obs in visible_obstacles:
            if obs.cls_id == 13:
                self._render_ground_zebra_crossing(
                    frame,
                    car_x,
                    car_y,
                    obs,
                    z_cam,
                    cos_h=cos_h,
                    sin_h=sin_h,
                    v_horizon=eff_v_horizon,
                    wall_zbuf=wall_zbuf,
                )
            else:
                self._render_obstacle_billboard(
                    frame,
                    car_x,
                    car_y,
                    car_heading,
                    obs,
                    z_cam,
                    cos_h=cos_h,
                    sin_h=sin_h,
                    pitch_rad=eff_pitch_rad,
                    wall_zbuf=wall_zbuf,
                )

        # 6. Gerçekçi Kamera Optiği ve Aydınlatma Efektleri
        if realism is not None and getattr(realism, "mode", "ideal") == "realistic":
            frame = self._apply_realism_effects(
                frame,
                realism=realism,
                rng=rng,
                speed_mps=speed_mps,
                yaw_rate_rps=yaw_rate_rps,
                lighting_preset=lighting_preset,
                v_horizon=eff_v_horizon,
            )

        return frame, self.projected_boxes

    def _render_track_walls(
        self,
        frame,
        car_x,
        car_y,
        car_heading,
        track,
        cos_h=None,
        sin_h=None,
        pitch_rad=None,
    ):
        """Pist sınır duvarlarını yakın düzleme kırpıp Z-sıralı çizer ve 1D derinlik tamponu döndürür."""
        if cos_h is None:
            cos_h = math.cos(car_heading)
        if sin_h is None:
            sin_h = math.sin(car_heading)

        wall_zbuf = np.full(self.width, np.inf, dtype=np.float32)
        all_walls = track.outer_walls + track.inner_walls
        if not all_walls:
            return wall_zbuf

        wall_arr = np.asarray(all_walls, dtype=np.float64)
        p1_a = wall_arr[:, 0, :]
        p2_a = wall_arr[:, 1, :]
        d1_sq = (p1_a[:, 0] - car_x) ** 2 + (p1_a[:, 1] - car_y) ** 2
        d2_sq = (p2_a[:, 0] - car_x) ** 2 + (p2_a[:, 1] - car_y) ** 2
        near_mask = np.minimum(d1_sq, d2_sq) <= (12.5 * 12.5)
        if not np.any(near_mask):
            return wall_zbuf

        p1_a = p1_a[near_mask]
        p2_a = p2_a[near_mask]
        dx1 = p1_a[:, 0] - car_x
        dy1 = p1_a[:, 1] - car_y
        dx2 = p2_a[:, 0] - car_x
        dy2 = p2_a[:, 1] - car_y

        z1 = dx1 * cos_h + dy1 * sin_h
        x1 = dx1 * sin_h - dy1 * cos_h
        z2 = dx2 * cos_h + dy2 * sin_h
        x2 = dx2 * sin_h - dy2 * cos_h

        z_near = 0.25
        keep = ~((z1 <= z_near) & (z2 <= z_near))
        if not np.any(keep):
            return wall_zbuf
        x1, z1, x2, z2 = x1[keep], z1[keep], x2[keep], z2[keep]

        m1 = z1 <= z_near
        if np.any(m1):
            t1 = (z_near - z1[m1]) / np.maximum(1e-6, z2[m1] - z1[m1])
            x1[m1] = x1[m1] + t1 * (x2[m1] - x1[m1])
            z1[m1] = z_near
        m2 = z2 <= z_near
        if np.any(m2):
            t2 = (z_near - z2[m2]) / np.maximum(1e-6, z1[m2] - z2[m2])
            x2[m2] = x2[m2] + t2 * (x1[m2] - x2[m2])
            z2[m2] = z_near

        p_rad = self.pitch_rad if pitch_rad is None else pitch_rad
        cos_p = math.cos(p_rad)
        sin_p = math.sin(p_rad)
        wall_height = 0.40

        dh_b = -self.cam_height
        dh_t = wall_height - self.cam_height
        yp_b1 = dh_b * cos_p - z1 * sin_p
        zp_b1 = dh_b * sin_p + z1 * cos_p
        yp_b2 = dh_b * cos_p - z2 * sin_p
        zp_b2 = dh_b * sin_p + z2 * cos_p
        yp_t1 = dh_t * cos_p - z1 * sin_p
        zp_t1 = dh_t * sin_p + z1 * cos_p
        yp_t2 = dh_t * cos_p - z2 * sin_p
        zp_t2 = dh_t * sin_p + z2 * cos_p

        valid = (zp_b1 > 0.15) & (zp_b2 > 0.15) & (zp_t1 > 0.15) & (zp_t2 > 0.15)
        if not np.any(valid):
            return wall_zbuf

        x1, z1 = x1[valid], z1[valid]
        x2, z2 = x2[valid], z2[valid]
        zp_b1, yp_b1 = zp_b1[valid], yp_b1[valid]
        zp_b2, yp_b2 = zp_b2[valid], yp_b2[valid]
        zp_t1, yp_t1 = zp_t1[valid], yp_t1[valid]
        zp_t2, yp_t2 = zp_t2[valid], yp_t2[valid]

        u1_b = (self.cx + self.fx * (x1 / zp_b1)).astype(np.int32)
        v1_b = (self.cy - self.fy * (yp_b1 / zp_b1)).astype(np.int32)
        u2_b = (self.cx + self.fx * (x2 / zp_b2)).astype(np.int32)
        v2_b = (self.cy - self.fy * (yp_b2 / zp_b2)).astype(np.int32)
        u1_t = (self.cx + self.fx * (x1 / zp_t1)).astype(np.int32)
        v1_t = (self.cy - self.fy * (yp_t1 / zp_t1)).astype(np.int32)
        u2_t = (self.cx + self.fx * (x2 / zp_t2)).astype(np.int32)
        v2_t = (self.cy - self.fy * (yp_t2 / zp_t2)).astype(np.int32)

        u_max = np.maximum(np.maximum(u1_b, u2_b), np.maximum(u1_t, u2_t))
        u_min = np.minimum(np.minimum(u1_b, u2_b), np.minimum(u1_t, u2_t))
        onscreen = (u_max >= -100) & (u_min <= self.width + 100)
        if not np.any(onscreen):
            return wall_zbuf

        avg_z = 0.5 * (z1[onscreen] + z2[onscreen])
        order = np.argsort(-avg_z)

        avg_z_l = avg_z[order].tolist()
        u1_bl = u1_b[onscreen][order].tolist()
        v1_bl = v1_b[onscreen][order].tolist()
        z1_l = z1[onscreen][order].tolist()
        u2_bl = u2_b[onscreen][order].tolist()
        v2_bl = v2_b[onscreen][order].tolist()
        z2_l = z2[onscreen][order].tolist()
        u1_tl = u1_t[onscreen][order].tolist()
        v1_tl = v1_t[onscreen][order].tolist()
        u2_tl = u2_t[onscreen][order].tolist()
        v2_tl = v2_t[onscreen][order].tolist()

        top_scale, mid_scale, bot_scale = self._wall_band_scales
        poly_pts = np.empty((4, 2), dtype=np.int32)
        top_poly = np.empty((4, 2), dtype=np.int32)
        bot_poly = np.empty((4, 2), dtype=np.int32)

        for avg_z_i, u1_bi, v1_bi, z1_i, u2_bi, v2_bi, z2_i, u1_ti, v1_ti, u2_ti, v2_ti in zip(
            avg_z_l, u1_bl, v1_bl, z1_l, u2_bl, v2_bl, z2_l, u1_tl, v1_tl, u2_tl, v2_tl
        ):
            fog = max(0.25, min(1.0, 1.0 - (avg_z_i / 14.0)))
            s_mid = fog * mid_scale
            s_top = fog * top_scale
            s_bot = fog * bot_scale
            mid_col = (
                min(255, max(0, int(35.0 * s_mid))),
                min(255, max(0, int(45.0 * s_mid))),
                min(255, max(0, int(175.0 * s_mid))),
            )
            top_col = (
                min(255, max(0, int(35.0 * s_top))),
                min(255, max(0, int(45.0 * s_top))),
                min(255, max(0, int(175.0 * s_top))),
            )
            bot_col = (
                min(255, max(0, int(35.0 * s_bot))),
                min(255, max(0, int(45.0 * s_bot))),
                min(255, max(0, int(175.0 * s_bot))),
            )

            poly_pts[0] = (u1_bi, v1_bi)
            poly_pts[1] = (u2_bi, v2_bi)
            poly_pts[2] = (u2_ti, v2_ti)
            poly_pts[3] = (u1_ti, v1_ti)
            cv2.fillPoly(frame, [poly_pts], mid_col)

            u1_hi = int(round(u1_ti + 0.28 * (u1_bi - u1_ti)))
            v1_hi = int(round(v1_ti + 0.28 * (v1_bi - v1_ti)))
            u2_hi = int(round(u2_ti + 0.28 * (u2_bi - u2_ti)))
            v2_hi = int(round(v2_ti + 0.28 * (v2_bi - v2_ti)))
            top_poly[0] = (u1_hi, v1_hi)
            top_poly[1] = (u2_hi, v2_hi)
            top_poly[2] = (u2_ti, v2_ti)
            top_poly[3] = (u1_ti, v1_ti)
            cv2.fillPoly(frame, [top_poly], top_col)

            u1_lo = int(round(u1_ti + 0.75 * (u1_bi - u1_ti)))
            v1_lo = int(round(v1_ti + 0.75 * (v1_bi - v1_ti)))
            u2_lo = int(round(u2_ti + 0.75 * (u2_bi - u2_ti)))
            v2_lo = int(round(v2_ti + 0.75 * (v2_bi - v2_ti)))
            bot_poly[0] = (u1_bi, v1_bi)
            bot_poly[1] = (u2_bi, v2_bi)
            bot_poly[2] = (u2_lo, v2_lo)
            bot_poly[3] = (u1_lo, v1_lo)
            cv2.fillPoly(frame, [bot_poly], bot_col)

            cv2.polylines(frame, [poly_pts], True, (20, 20, 25), 1)

            if u1_bi <= u2_bi:
                u_l, z_l = u1_bi, z1_i
                u_r, z_r = u2_bi, z2_i
            else:
                u_l, z_l = u2_bi, z2_i
                u_r, z_r = u1_bi, z1_i

            if u_r < 0 or u_l >= self.width:
                continue
            xs = 0 if u_l < 0 else u_l
            xe = (self.width - 1) if u_r >= self.width else u_r
            if xe < xs:
                continue
            if u_r == u_l:
                z_val = np.float32(min(z_l, z_r))
                wall_zbuf[xs : xe + 1] = np.minimum(wall_zbuf[xs : xe + 1], z_val)
            else:
                cols = np.arange(xs, xe + 1, dtype=np.float32)
                t = (cols - float(u_l)) / float(u_r - u_l)
                inv_z = (1.0 - t) / max(0.05, z_l) + t / max(0.05, z_r)
                z_interp = 1.0 / np.maximum(inv_z, 1e-4)
                wall_zbuf[xs : xe + 1] = np.minimum(wall_zbuf[xs : xe + 1], z_interp)

        return wall_zbuf

    def _draw_clipped_ground_segment(
        self,
        frame,
        p1,
        p2,
        car_x,
        car_y,
        cos_h,
        sin_h,
        v_horizon,
        color,
        base_width_px,
        min_thick=2,
        z_near=0.22,
    ):
        """Dünya uzayındaki zemin çizgi segmentini yakın düzleme kırparak çizer."""
        x1_cam, z1_cam = self._world_to_cam(p1[0], p1[1], car_x, car_y, cos_h, sin_h)
        x2_cam, z2_cam = self._world_to_cam(p2[0], p2[1], car_x, car_y, cos_h, sin_h)
        clipped = self._clip_segment_near_plane(x1_cam, z1_cam, x2_cam, z2_cam, z_near=z_near)
        if clipped is None:
            return
        (cx1, cz1), (cx2, cz2) = clipped
        u1, v1, z1 = self._project_ground_cam_point(cx1, cz1, v_horizon=v_horizon)
        u2, v2, z2 = self._project_ground_cam_point(cx2, cz2, v_horizon=v_horizon)
        if None in (u1, u2, v1, v2):
            return
        avg_z = 0.5 * (z1 + z2)
        thick = max(min_thick, int(base_width_px / max(0.65, avg_z)))
        cv2.line(frame, (u1, v1), (u2, v2), color, thick, cv2.LINE_AA)

    @staticmethod
    def _extract_segments_from_track_item(item, track):
        """track.stop_lines veya track.parking_bays elemanlarını [(p1, p2), ...] segment listesine çevirir."""
        if isinstance(item, dict):
            if "segments" in item:
                return list(item["segments"])
            if "corners" in item:
                corners = item["corners"]
                m = len(corners)
                return [(corners[k], corners[(k + 1) % m]) for k in range(m)] if m >= 2 else []
            if "p1" in item and "p2" in item:
                return [(item["p1"], item["p2"])]
            if "x" in item and "y" in item:
                x, y = float(item["x"]), float(item["y"])
                h = float(item.get("heading", 0.0))
                w = float(item.get("width", 1.0))
                nx, ny = -math.sin(h), math.cos(h)
                return [((x - nx * w * 0.5, y - ny * w * 0.5), (x + nx * w * 0.5, y + ny * w * 0.5))]
            return []

        if isinstance(item, (int, np.integer)):
            pts = getattr(track, "centerline", [])
            n = len(pts)
            if n < 2:
                return []
            idx = int(item) % n
            p0 = pts[idx]
            p1 = pts[(idx + 1) % n]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            seg_len = math.hypot(dx, dy) + 1e-6
            # Sağ şerit normali: (+dy, -dx) / len
            rx, ry = dy / seg_len, -dx / seg_len
            half_w = float(getattr(track, "track_width", 2.4)) * 0.42
            return [((p0[0] + rx * 0.08, p0[1] + ry * 0.08), (p0[0] + rx * half_w, p0[1] + ry * half_w))]

        if isinstance(item, (list, tuple)) and len(item) >= 2:
            if isinstance(item[0], (list, tuple, np.ndarray)) and len(item[0]) >= 2:
                if len(item) == 2:
                    return [((float(item[0][0]), float(item[0][1])), (float(item[1][0]), float(item[1][1])))]
                m = len(item)
                return [
                    ((float(item[k][0]), float(item[k][1])), (float(item[(k + 1) % m][0]), float(item[(k + 1) % m][1])))
                    for k in range(m)
                ]
        return []

    def _draw_clipped_ground_segments_batch(
        self,
        frame,
        p1_arr,
        p2_arr,
        car_x,
        car_y,
        cos_h,
        sin_h,
        v_horizon,
        color,
        base_width_px,
        min_thick=2,
        z_near=0.22,
    ):
        """Dünya uzayındaki zemin çizgi segmentlerini toplu/vektörel kırpıp izdüşürerek çizer."""
        if p1_arr is None or len(p1_arr) == 0:
            return
        dx1 = p1_arr[:, 0] - car_x
        dy1 = p1_arr[:, 1] - car_y
        dx2 = p2_arr[:, 0] - car_x
        dy2 = p2_arr[:, 1] - car_y

        z1 = dx1 * cos_h + dy1 * sin_h
        x1 = dx1 * sin_h - dy1 * cos_h
        z2 = dx2 * cos_h + dy2 * sin_h
        x2 = dx2 * sin_h - dy2 * cos_h

        keep = ~((z1 <= z_near) & (z2 <= z_near))
        if not np.any(keep):
            return
        x1, z1, x2, z2 = x1[keep], z1[keep], x2[keep], z2[keep]

        m1 = z1 <= z_near
        if np.any(m1):
            t1 = (z_near - z1[m1]) / np.maximum(1e-6, z2[m1] - z1[m1])
            x1[m1] = x1[m1] + t1 * (x2[m1] - x1[m1])
            z1[m1] = z_near

        m2 = z2 <= z_near
        if np.any(m2):
            t2 = (z_near - z2[m2]) / np.maximum(1e-6, z1[m2] - z2[m2])
            x2[m2] = x2[m2] + t2 * (x1[m2] - x2[m2])
            z2[m2] = z_near

        valid = (z1 > 0.2199) & (z2 > 0.2199)
        if not np.any(valid):
            return
        x1, z1, x2, z2 = x1[valid], z1[valid], x2[valid], z2[valid]

        raw_vh = self.v_horizon if v_horizon is None else int(v_horizon)
        v_h = max(100, min(self.height - 100, raw_vh))
        span_v = float(self.height - v_h)

        u1 = (self.cx + self.fx * (x1 / z1)).astype(np.int32)
        v1 = (v_h + span_v * (0.68 / (z1 + 0.46))).astype(np.int32)
        u2 = (self.cx + self.fx * (x2 / z2)).astype(np.int32)
        v2 = (v_h + span_v * (0.68 / (z2 + 0.46))).astype(np.int32)

        onscreen = ~(
            ((u1 < -100) & (u2 < -100))
            | ((u1 > self.width + 100) & (u2 > self.width + 100))
        )
        if not np.any(onscreen):
            return

        avg_z = 0.5 * (z1[onscreen] + z2[onscreen])
        thick = np.maximum(
            int(min_thick),
            (float(base_width_px) / np.maximum(0.65, avg_z)).astype(np.int32),
        )

        for u1_i, v1_i, u2_i, v2_i, t_i in zip(
            u1[onscreen].tolist(),
            v1[onscreen].tolist(),
            u2[onscreen].tolist(),
            v2[onscreen].tolist(),
            thick.tolist(),
        ):
            cv2.line(frame, (u1_i, v1_i), (u2_i, v2_i), color, t_i, cv2.LINE_AA)

    def _render_lane_markings(
        self,
        frame,
        car_x,
        car_y,
        car_heading,
        track,
        white_line_mode=False,
        cos_h=None,
        sin_h=None,
        v_horizon=None,
    ):
        """Pist şerit çizgilerini, düz/kesikli orta hattı, dur çizgilerini ve park alanlarını çizer."""
        if cos_h is None:
            cos_h = math.cos(car_heading)
        if sin_h is None:
            sin_h = math.sin(car_heading)

        pts = track.centerline
        outer_pts = getattr(track, "outer_polygon", [])
        inner_pts = getattr(track, "inner_polygon", [])
        n = len(pts)

        c_arr = np.asarray(pts, dtype=np.float64) if n >= 2 else None
        c_next = np.roll(c_arr, -1, axis=0) if c_arr is not None else None
        if c_arr is not None:
            d1_sq = (c_arr[:, 0] - car_x) ** 2 + (c_arr[:, 1] - car_y) ** 2
            d2_sq = (c_next[:, 0] - car_x) ** 2 + (c_next[:, 1] - car_y) ** 2
            keep_center = np.minimum(d1_sq, d2_sq) <= (11.5 * 11.5)
        else:
            keep_center = None

        # 1. Sol ve Sağ Düz Beyaz Şerit Sınır Çizgileri (BEV IPM Şerit Takipçisi İçin)
        if c_arr is not None and len(outer_pts) == n and len(inner_pts) == n and np.any(keep_center):
            inset = 0.28
            sub_steps = 5
            base_w = 22.0 if white_line_mode else 14.0
            c1_k = c_arr[keep_center]
            c2_k = c_next[keep_center]
            t0 = np.arange(sub_steps, dtype=np.float64) / float(sub_steps)
            t1 = np.arange(1, sub_steps + 1, dtype=np.float64) / float(sub_steps)

            sp1_parts = []
            sp2_parts = []
            for poly in (outer_pts, inner_pts):
                b_arr = np.asarray(poly, dtype=np.float64)
                b_next = np.roll(b_arr, -1, axis=0)
                l1 = (1.0 - inset) * b_arr[keep_center] + inset * c1_k
                l2 = (1.0 - inset) * b_next[keep_center] + inset * c2_k
                dl = l2 - l1
                sp1_parts.append((l1[:, None, :] + dl[:, None, :] * t0[None, :, None]).reshape(-1, 2))
                sp2_parts.append((l1[:, None, :] + dl[:, None, :] * t1[None, :, None]).reshape(-1, 2))

            self._draw_clipped_ground_segments_batch(
                frame,
                np.concatenate(sp1_parts, axis=0),
                np.concatenate(sp2_parts, axis=0),
                car_x,
                car_y,
                cos_h,
                sin_h,
                v_horizon,
                (248, 250, 252),
                base_w,
                min_thick=3,
            )

        # 2. Orta Şerit Çizgisi (Kesikli veya Sollama Yasağı İçin Düz Çift Beyaz Çizgi)
        if not white_line_mode and c_arr is not None and np.any(keep_center):
            dashed_mask = getattr(track, "dashed_segments_mask", None)
            has_mask = dashed_mask is not None and len(dashed_mask) == n
            center_col = (210, 210, 218)
            solid_col = (242, 245, 250)
            even_mask = (np.arange(n) % 2) == 0

            if has_mask:
                d_mask = np.asarray(dashed_mask, dtype=bool)
                dash_sel = keep_center & d_mask & even_mask
                solid_sel = keep_center & (~d_mask)
            else:
                dash_sel = keep_center & even_mask
                solid_sel = None

            if np.any(dash_sel):
                self._draw_clipped_ground_segments_batch(
                    frame,
                    c_arr[dash_sel],
                    c_next[dash_sel],
                    car_x,
                    car_y,
                    cos_h,
                    sin_h,
                    v_horizon,
                    center_col,
                    10.0,
                    min_thick=2,
                )

            if solid_sel is not None and np.any(solid_sel):
                p1_s = c_arr[solid_sel]
                p2_s = c_next[solid_sel]
                delta = p2_s - p1_s
                seg_len = np.hypot(delta[:, 0], delta[:, 1]) + 1e-6
                normals = np.stack([-delta[:, 1] / seg_len, delta[:, 0] / seg_len], axis=1)
                off = 0.042
                sp1_solid = np.concatenate([p1_s - off * normals, p1_s + off * normals], axis=0)
                sp2_solid = np.concatenate([p2_s - off * normals, p2_s + off * normals], axis=0)
                self._draw_clipped_ground_segments_batch(
                    frame,
                    sp1_solid,
                    sp2_solid,
                    car_x,
                    car_y,
                    cos_h,
                    sin_h,
                    v_horizon,
                    solid_col,
                    8.5,
                    min_thick=2,
                )

        # 3. Dur Çizgileri (Stop Bars) ve 4. Park Cepleri / Çizgileri (Parking Bays)
        for attr_name, color, base_w, min_t in (
            ("stop_lines", (248, 250, 252), 26.0, 4),
            ("parking_bays", (242, 246, 252), 11.0, 2),
        ):
            items = getattr(track, attr_name, None)
            if not items:
                continue
            segs = []
            for item in items:
                segs.extend(self._extract_segments_from_track_item(item, track))
            if not segs:
                continue
            seg_arr = np.asarray(segs, dtype=np.float64)
            p1_a = seg_arr[:, 0, :]
            p2_a = seg_arr[:, 1, :]
            sd1 = (p1_a[:, 0] - car_x) ** 2 + (p1_a[:, 1] - car_y) ** 2
            sd2 = (p2_a[:, 0] - car_x) ** 2 + (p2_a[:, 1] - car_y) ** 2
            keep_s = np.minimum(sd1, sd2) <= (12.0 * 12.0)
            if np.any(keep_s):
                self._draw_clipped_ground_segments_batch(
                    frame,
                    p1_a[keep_s],
                    p2_a[keep_s],
                    car_x,
                    car_y,
                    cos_h,
                    sin_h,
                    v_horizon,
                    color,
                    base_w,
                    min_thick=min_t,
                )

    def _is_occluded_by_wall(self, u1, u2, z_cam, wall_zbuf):
        """Engelin yatay [u1, u2] aralığının >= %80'i duvar arkasındaysa True döndürür."""
        if wall_zbuf is None:
            return False
        s1 = max(0, int(u1))
        s2 = min(self.width - 1, int(u2))
        if s2 < s1:
            return False
        span_z = wall_zbuf[s1 : s2 + 1]
        return float(np.mean(z_cam > (span_z + 0.15))) >= 0.80

    def _render_ground_zebra_crossing(
        self,
        frame,
        car_x,
        car_y,
        obs,
        z_cam,
        cos_h,
        sin_h,
        v_horizon,
        wall_zbuf=None,
    ):
        """Yaya geçidini (cls_id=13) zemin düzleminde obs.heading hizasında beyaz şeritler olarak çizer."""
        heading = float(getattr(obs, "heading", 0.0))
        fwd_x, fwd_y = math.cos(heading), math.sin(heading)
        lat_x, lat_y = -fwd_y, fwd_x

        stripe_len = 0.65   # Yol boyunca uzunluk (metre)
        half_len = stripe_len * 0.5
        num_stripes = 5
        stripe_w = 0.15
        gap_w = 0.15
        total_w = num_stripes * stripe_w + (num_stripes - 1) * gap_w

        # İlk olarak genel sınır kutusunun duvar oklüzyonunu kontrol et
        footprint_cam = []
        for s_l in (-half_len, half_len):
            for s_w in (-total_w * 0.5, total_w * 0.5):
                wx = obs.x + s_l * fwd_x + s_w * lat_x
                wy = obs.y + s_l * fwd_y + s_w * lat_y
                footprint_cam.append(self._world_to_cam(wx, wy, car_x, car_y, cos_h, sin_h))

        clipped_fp = self._clip_polygon_near_plane(footprint_cam, z_near=0.22)
        if len(clipped_fp) < 3:
            return

        fp_us = []
        for cx, cz in clipped_fp:
            u, v, _ = self._project_ground_cam_point(cx, cz, v_horizon=v_horizon)
            if u is not None:
                fp_us.append(u)
        if not fp_us:
            return
        if self._is_occluded_by_wall(min(fp_us), max(fp_us), z_cam, wall_zbuf):
            return

        # Şeritleri zemin üzerine perspektif çokgenler olarak çiz
        all_u = []
        all_v = []
        start_lat = -total_w * 0.5
        for idx in range(num_stripes):
            w0 = start_lat + idx * (stripe_w + gap_w)
            w1 = w0 + stripe_w
            corners_w = [
                (obs.x - half_len * fwd_x + w0 * lat_x, obs.y - half_len * fwd_y + w0 * lat_y),
                (obs.x + half_len * fwd_x + w0 * lat_x, obs.y + half_len * fwd_y + w0 * lat_y),
                (obs.x + half_len * fwd_x + w1 * lat_x, obs.y + half_len * fwd_y + w1 * lat_y),
                (obs.x - half_len * fwd_x + w1 * lat_x, obs.y - half_len * fwd_y + w1 * lat_y),
            ]
            poly_cam = [self._world_to_cam(wx, wy, car_x, car_y, cos_h, sin_h) for wx, wy in corners_w]
            poly_clipped = self._clip_polygon_near_plane(poly_cam, z_near=0.22)
            if len(poly_clipped) < 3:
                continue

            screen_pts = []
            for cx, cz in poly_clipped:
                u, v, _ = self._project_ground_cam_point(cx, cz, v_horizon=v_horizon)
                if u is not None and v is not None:
                    screen_pts.append([u, v])
                    all_u.append(u)
                    all_v.append(v)

            if len(screen_pts) >= 3:
                cv2.fillPoly(frame, [np.array(screen_pts, dtype=np.int32)], (245, 248, 250))

        if not all_u or not all_v:
            return

        u_min, u_max = min(all_u), max(all_u)
        v_min, v_max = min(all_v), max(all_v)
        if u_max < 0 or u_min >= self.width or v_max < 0 or v_min >= self.height:
            return

        clamped_u_min = max(0, u_min)
        clamped_v_min = max(0, v_min)
        clamped_u_max = min(self.width - 1, u_max)
        clamped_v_max = min(self.height - 1, v_max)
        if (clamped_u_max - clamped_u_min > 8) and (clamped_v_max - clamped_v_min > 4):
            self.projected_boxes.append((
                clamped_u_min,
                clamped_v_min,
                clamped_u_max,
                clamped_v_max,
                obs.cls_id,
                obs.obj_id,
                float(z_cam),
            ))

    def _render_obstacle_billboard(
        self,
        frame,
        car_x,
        car_y,
        car_heading,
        obs,
        z_cam,
        cos_h=None,
        sin_h=None,
        pitch_rad=None,
        wall_zbuf=None,
    ):
        """
        Tek bir engeli gerçekçi 1:10 ölçekte 3B perspektifle boyutlandırıp, duvar oklüzyonu
        kontrolünden sonra zemin gölgesiyle birlikte float32 alpha-blend eder.
        """
        # YOLO11s eğitim geometrisine kalibreli 1:10 Fiziksel Genişlik ve Yükseklik Parametreleri (metre)
        dim_map = {
            0: (0.46, 0.28),   # rc_car
            1: (0.34, 0.34),   # box_obstacle
            2: (0.28, 0.40),   # traffic_cone
            3: (0.40, 0.80),   # pedestrian
            4: (0.36, 0.66),   # sign_stop
            5: (0.36, 0.66),   # sign_crosswalk
            6: (0.36, 0.66),   # sign_parking
            7: (0.36, 0.66),   # sign_priority
            8: (0.36, 0.66),   # sign_highway_entry
            9: (0.36, 0.66),   # sign_highway_exit
            10: (0.36, 0.66),  # sign_no_entry
            11: (0.34, 0.78),  # traffic_light
            14: (0.34, 0.78),  # light_red
            15: (0.34, 0.78),  # light_yellow
            16: (0.34, 0.78),  # light_green
        }
        _, obj_h_m = dim_map.get(obs.cls_id, (0.36, 0.66))

        u_base, v_base, _ = self.project_point(
            obs.x, obs.y, 0.0, car_x, car_y, car_heading,
            cos_h=cos_h, sin_h=sin_h, pitch_rad=pitch_rad,
        )
        u_top, v_top, _ = self.project_point(
            obs.x, obs.y, obj_h_m, car_x, car_y, car_heading,
            cos_h=cos_h, sin_h=sin_h, pitch_rad=pitch_rad,
        )

        if u_base is None or u_top is None:
            return

        proj_h = abs(v_base - v_top)
        if proj_h < 8:
            return

        sprite_cls = obs.cls_id
        if obs.cls_id == 11 and hasattr(obs, "meta") and isinstance(obs.meta, dict):
            l_state = obs.meta.get("light_state", "red")
            sprite_cls = {"red": 14, "yellow": 15, "green": 16}.get(l_state, 11)
        if sprite_cls not in self.sprites:
            sprite_cls = 4
        sprite_rgba = self.sprites.get(sprite_cls, None)
        if sprite_rgba is None:
            return

        sh, sw = sprite_rgba.shape[:2]
        aspect = sw / float(sh)
        proj_w = max(1, int(proj_h * aspect))

        u_min = int(u_base - proj_w // 2)
        u_max = u_min + proj_w
        v_min = int(v_top)
        v_max = int(v_base)

        if u_max < 0 or u_min >= self.width or v_max < 0 or v_min >= self.height:
            return

        rx1, ry1, rx2, ry2 = self.sprite_alpha_ratios.get(sprite_cls, (0.0, 0.0, 1.0, 1.0))
        tight_u_min = int(round(u_min + rx1 * (u_max - u_min)))
        tight_v_min = int(round(v_min + ry1 * (v_max - v_min)))
        tight_u_max = int(round(u_min + rx2 * (u_max - u_min)))
        tight_v_max = int(round(v_min + ry2 * (v_max - v_min)))

        # 1D Duvar Derinlik Tamponu Oklüzyon Kontrolü
        if self._is_occluded_by_wall(tight_u_min, tight_u_max, z_cam, wall_zbuf):
            return

        # Gerçekçi Yer Temas Gölgesi (Contact Shadow)
        tight_w = max(1, tight_u_max - tight_u_min)
        shadow_rx = max(5, tight_w // 3)
        shadow_ry = max(2, proj_h // 12)
        cv2.ellipse(frame, (u_base, min(v_base, tight_v_max) - 1), (shadow_rx, shadow_ry), 0, 0, 360, (20, 20, 20), -1)

        # Sprite Yeniden Boyutlandırma ve float32 Alpha Kompozisyonu
        scaled_sprite = cv2.resize(sprite_rgba, (proj_w, proj_h), interpolation=cv2.INTER_LINEAR)

        src_x1 = max(0, -u_min)
        src_y1 = max(0, -v_min)
        src_x2 = proj_w - max(0, u_max - self.width)
        src_y2 = proj_h - max(0, v_max - self.height)

        dst_x1 = max(0, u_min)
        dst_y1 = max(0, v_min)
        dst_x2 = min(self.width, u_max)
        dst_y2 = min(self.height, v_max)

        if src_x2 <= src_x1 or src_y2 <= src_y1 or dst_x2 <= dst_x1 or dst_y2 <= dst_y1:
            return

        sprite_crop = scaled_sprite[src_y1:src_y2, src_x1:src_x2]
        frame_roi = frame[dst_y1:dst_y2, dst_x1:dst_x2]

        alpha = sprite_crop[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
        color = sprite_crop[:, :, :3].astype(np.float32)
        roi_f = frame_roi.astype(np.float32)

        blended = np.clip(color * alpha + roi_f * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
        frame[dst_y1:dst_y2, dst_x1:dst_x2] = blended

        clamped_u_min = max(0, tight_u_min)
        clamped_v_min = max(0, tight_v_min)
        clamped_u_max = min(self.width - 1, tight_u_max)
        clamped_v_max = min(self.height - 1, tight_v_max)

        if (clamped_u_max - clamped_u_min > 8) and (clamped_v_max - clamped_v_min > 8):
            self.projected_boxes.append((
                clamped_u_min,
                clamped_v_min,
                clamped_u_max,
                clamped_v_max,
                obs.cls_id,
                obs.obj_id,
                float(z_cam),
            ))

    def _get_lighting_masks(self, v_horizon):
        """Aydınlatma ön ayarları için çözünürlük bazlı sınırlı önbelleklenmiş float32 maskeleri döndürür."""
        v_h = max(100, min(self.height - 100, int(v_horizon)))
        key = (self.width, self.height, v_h)
        cached = self._cache_get_lru(self._lighting_mask_cache, key)
        if cached is not None:
            return cached

        ys = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 1.0, self.width, dtype=np.float32)[None, :]

        # Yumuşak radyal köşe vinyeti
        dx = (xs - 0.5) * 2.0
        dy = (ys - 0.5) * 2.0
        r2 = np.clip(dx * dx + dy * dy, 0.0, 2.0)
        vignette = (1.04 - 0.14 * r2)[:, :, None]

        # Salon ışığı ve parlama bandı (alt asfalt üzerinde)
        vh_norm = v_h / float(self.height)
        glare_y = np.exp(-(((ys - (vh_norm + 0.22)) / 0.14) ** 2))
        glare_x = np.exp(-(((xs - 0.5) / 0.34) ** 2))
        hall_reflect = (glare_y * glare_x * 22.0)[:, :, None]
        glare_band = (glare_y * (0.45 + 0.55 * glare_x) * 78.0)[:, :, None]

        # Mesafe sisi (ufuk çizgisinde en yoğun)
        fog_alpha = np.where(
            ys >= vh_norm,
            0.55 * np.exp(-((ys - vh_norm) / 0.28)),
            0.35 * np.exp(-((vh_norm - ys) / 0.35)),
        ).astype(np.float32)[:, :, None]
        dim_tint = np.array([1.03, 0.99, 0.94], dtype=np.float32).reshape(1, 1, 3)
        fog_bgr = np.array([205.0, 200.0, 195.0], dtype=np.float32).reshape(1, 1, 3)
        hw3 = (self.height, self.width, 3)

        masks = {
            "vignette": np.broadcast_to(vignette, hw3).copy(),
            "hall_reflect": np.broadcast_to(hall_reflect, hw3).copy(),
            "glare_band": np.broadcast_to(glare_band, hw3).copy(),
            "fog_alpha": fog_alpha,
            "fog_inv_alpha": np.broadcast_to((1.0 - fog_alpha).astype(np.float32), hw3).copy(),
            "fog_contrib": np.broadcast_to((fog_bgr * fog_alpha).astype(np.float32), hw3).copy(),
            "dim_scale": (0.62 * vignette * dim_tint).astype(np.float32),
        }
        return self._cache_put_bounded(self._lighting_mask_cache, key, masks, max_entries=64)

    def _get_lens_distortion_lut(self, k1):
        """(W, H, k1) anahtarı ile sabit-nokta CV_16SC2 cv2.remap LUT önbelleği."""
        key = (self.width, self.height, round(float(k1), 6))
        cached = self._cache_get_lru(self._lens_lut_cache, key)
        if cached is not None:
            return cached

        grid_y, grid_x = np.mgrid[0 : self.height, 0 : self.width].astype(np.float32)
        xn = (grid_x - float(self.cx)) / max(1.0, float(self.fx))
        yn = (grid_y - float(self.cy)) / max(1.0, float(self.fy))
        r2 = xn * xn + yn * yn
        denom = np.maximum(0.40, 1.0 + float(k1) * r2)
        map_x = ((xn / denom) * float(self.fx) + float(self.cx)).astype(np.float32)
        map_y = ((yn / denom) * float(self.fy) + float(self.cy)).astype(np.float32)
        map_16s, map_u16 = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)
        return self._cache_put_bounded(
            self._lens_lut_cache, key, (map_16s, map_u16), max_entries=64
        )

    def _apply_realism_effects(
        self,
        frame,
        realism,
        rng=None,
        speed_mps=0.0,
        yaw_rate_rps=0.0,
        lighting_preset=None,
        v_horizon=None,
    ):
        """Aydınlatma ön ayarları, radyal lens bozulması, hareket bulanıklığı ve CMOS gürültüsü uygular."""
        preset = lighting_preset or getattr(realism, "lighting_preset", "daylight_hall") or "daylight_hall"
        masks = self._get_lighting_masks(self.v_horizon if v_horizon is None else v_horizon)

        if self._realism_buf is None or self._realism_buf.shape != frame.shape:
            self._realism_buf = np.empty(frame.shape, dtype=np.float32)
        buf = self._realism_buf
        np.copyto(buf, frame, casting="unsafe")

        if preset == "daylight_hall":
            cv2.multiply(buf, masks["vignette"], dst=buf)
            cv2.add(buf, masks["hall_reflect"], dst=buf)
        elif preset == "glare":
            cv2.multiply(buf, 1.05, dst=buf)
            cv2.add(buf, masks["glare_band"], dst=buf)
        elif preset == "dim_indoor":
            cv2.multiply(buf, masks["dim_scale"], dst=buf)
        elif preset == "fog":
            cv2.multiply(buf, masks["fog_inv_alpha"], dst=buf)
            cv2.add(buf, masks["fog_contrib"], dst=buf)

        np.clip(buf, 0.0, 255.0, out=buf)
        out = buf.astype(np.uint8)

        # Radyal lens bozulması (önbelleklenmiş CV_16SC2 sabit-nokta remap LUT)
        k1 = float(getattr(realism, "camera_lens_k1", -0.12))
        effective_k1 = max(-0.045, min(0.045, k1 * 0.35))
        if abs(effective_k1) > 1e-5:
            map_16s, map_u16 = self._get_lens_distortion_lut(effective_k1)
            out = cv2.remap(out, map_16s, map_u16, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # Hız / yaw-rate yönlü hareket bulanıklığı
        if getattr(realism, "camera_motion_blur", True):
            blur_mag = abs(float(yaw_rate_rps)) * 2.2 + max(0.0, abs(float(speed_mps)) - 1.5) * 0.45
            ksize = int(min(5, round(blur_mag)))
            if ksize >= 2:
                ksize = ksize if (ksize % 2 == 1) else ksize + 1
                ksize = min(5, ksize)
                kernel = np.zeros((ksize, ksize), dtype=np.float32)
                if abs(float(yaw_rate_rps)) >= 0.30:
                    kernel[ksize // 2, :] = 1.0 / float(ksize)
                else:
                    np.fill_diagonal(kernel, 1.0 / float(ksize))
                out = cv2.filter2D(out, -1, kernel)

        # CMOS okuma Gauss gürültüsü (önceden üretilmiş float32 gürültü havuzu + deterministik kaydırma)
        noise_std = float(getattr(realism, "camera_noise_std", 0.0))
        if noise_std > 0.0:
            active_rng = rng if rng is not None else self._default_rng
            if hasattr(active_rng, "integers"):
                h, w = out.shape[:2]
                if self._noise_pool is None or self._noise_pool.shape != out.shape:
                    pool_rng = np.random.default_rng(20260401)
                    self._noise_pool = pool_rng.standard_normal(out.shape, dtype=np.float32)
                    self._noise_pool_std = None
                    self._noise_pool_scaled = None
                if self._noise_pool_std != noise_std or self._noise_pool_scaled is None:
                    self._noise_pool_scaled = self._noise_pool * np.float32(noise_std)
                    self._noise_pool_std = noise_std
                if self._noise_buf is None or self._noise_buf.shape != out.shape:
                    self._noise_buf = np.empty(out.shape, dtype=np.float32)
                scaled = self._noise_pool_scaled
                nbuf = self._noise_buf
                dy = int(active_rng.integers(0, h))
                dx = int(active_rng.integers(0, w))
                np.copyto(buf, out, casting="unsafe")
                if dy > 0 and dx > 0:
                    nbuf[: h - dy, : w - dx] = scaled[dy:, dx:]
                    nbuf[: h - dy, w - dx :] = scaled[dy:, :dx]
                    nbuf[h - dy :, : w - dx] = scaled[:dy, dx:]
                    nbuf[h - dy :, w - dx :] = scaled[:dy, :dx]
                elif dy > 0:
                    nbuf[: h - dy] = scaled[dy:]
                    nbuf[h - dy :] = scaled[:dy]
                elif dx > 0:
                    nbuf[:, : w - dx] = scaled[:, dx:]
                    nbuf[:, w - dx :] = scaled[:, :dx]
                else:
                    np.copyto(nbuf, scaled)
                cv2.add(buf, nbuf, dst=buf)
                np.clip(buf, 0.0, 255.0, out=buf)
                out = buf.astype(np.uint8)
            else:
                if hasattr(active_rng, "standard_normal"):
                    try:
                        noise = active_rng.standard_normal(out.shape, dtype=np.float32) * noise_std
                    except TypeError:
                        noise = active_rng.standard_normal(out.shape).astype(np.float32) * noise_std
                else:
                    noise = active_rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
                np.copyto(buf, out, casting="unsafe")
                buf += noise
                np.clip(buf, 0.0, 255.0, out=buf)
                out = buf.astype(np.uint8)

        return out
