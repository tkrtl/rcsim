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

        # Önbellekler (Optik bozulma LUT, aydınlatma maskeleri, yedek RNG)
        self._lens_lut_cache = {}
        self._lighting_mask_cache = {}
        self._default_rng = np.random.default_rng()

        # Projeksiyon Çıktıları (YOLO ve Füzyon İçin)
        self.projected_boxes = []  # [(u1, v1, u2, v2, cls_id, obj_id, dist_m), ...]
        self._bg_template = self._build_background_template()

    def _build_background_template(self, v_horizon=None):
        """Sabit tavan/ufuk/asfalt arka plan şablonunu üretir."""
        bg = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        raw_vh = self.v_horizon if v_horizon is None else int(v_horizon)
        v_h = max(100, min(self.height - 100, raw_vh))
        for y in range(v_h):
            factor = y / float(v_h)
            c = int(25 + 35 * factor)
            bg[y, :] = (c + 5, c, c - 2)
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
        for y in range(v_h, self.height):
            progress = (y - v_h) / float(self.height - v_h)
            asphalt_val = int(45 + 35 * (progress ** 1.3))
            bg[y, :] = (asphalt_val + 2, asphalt_val, asphalt_val - 2)
        return bg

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
            frame = self._build_background_template(v_horizon=eff_v_horizon)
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

        all_walls = track.outer_walls + track.inner_walls
        wall_height = 0.40  # 40 cm bariyer yüksekliği
        wall_quads = []

        for p1, p2 in all_walls:
            d1 = math.hypot(p1[0] - car_x, p1[1] - car_y)
            d2 = math.hypot(p2[0] - car_x, p2[1] - car_y)
            if min(d1, d2) > 12.5:
                continue

            x1_cam, z1_cam = self._world_to_cam(p1[0], p1[1], car_x, car_y, cos_h, sin_h)
            x2_cam, z2_cam = self._world_to_cam(p2[0], p2[1], car_x, car_y, cos_h, sin_h)
            clipped = self._clip_segment_near_plane(x1_cam, z1_cam, x2_cam, z2_cam, z_near=0.25)
            if clipped is None:
                continue
            (cx1, cz1), (cx2, cz2) = clipped

            u1_b, v1_b, _ = self._project_cam_point(cx1, cz1, 0.0, pitch_rad=pitch_rad)
            u2_b, v2_b, _ = self._project_cam_point(cx2, cz2, 0.0, pitch_rad=pitch_rad)
            u1_t, v1_t, _ = self._project_cam_point(cx1, cz1, wall_height, pitch_rad=pitch_rad)
            u2_t, v2_t, _ = self._project_cam_point(cx2, cz2, wall_height, pitch_rad=pitch_rad)

            if None in (u1_b, u2_b, u1_t, u2_t):
                continue

            if (
                max(u1_b, u2_b, u1_t, u2_t) < -100
                or min(u1_b, u2_b, u1_t, u2_t) > self.width + 100
            ):
                continue

            avg_z = 0.5 * (cz1 + cz2)
            wall_quads.append((avg_z, u1_b, v1_b, cz1, u2_b, v2_b, cz2, u1_t, v1_t, u2_t, v2_t))

        # En uzaktan en yakına sırala (Painter's Algorithm)
        wall_quads.sort(key=lambda item: item[0], reverse=True)

        wall_zbuf = np.full(self.width, np.inf, dtype=np.float32)
        base_color = np.array([35.0, 45.0, 175.0], dtype=np.float32)
        top_scale, mid_scale, bot_scale = self._wall_band_scales

        for avg_z, u1_b, v1_b, z1, u2_b, v2_b, z2, u1_t, v1_t, u2_t, v2_t in wall_quads:
            fog = max(0.25, min(1.0, 1.0 - (avg_z / 14.0)))
            mid_col = np.clip(base_color * (fog * mid_scale), 0.0, 255.0).astype(np.uint8).tolist()
            top_col = np.clip(base_color * (fog * top_scale), 0.0, 255.0).astype(np.uint8).tolist()
            bot_col = np.clip(base_color * (fog * bot_scale), 0.0, 255.0).astype(np.uint8).tolist()

            poly_pts = np.array([[u1_b, v1_b], [u2_b, v2_b], [u2_t, v2_t], [u1_t, v1_t]], np.int32)
            cv2.fillPoly(frame, [poly_pts], mid_col)

            # Dikey doku / aydınlatma varyasyonu (üst şerit + alt etek gölgesi)
            u1_hi = int(round(u1_t + 0.28 * (u1_b - u1_t)))
            v1_hi = int(round(v1_t + 0.28 * (v1_b - v1_t)))
            u2_hi = int(round(u2_t + 0.28 * (u2_b - u2_t)))
            v2_hi = int(round(v2_t + 0.28 * (v2_b - v2_t)))
            top_poly = np.array([[u1_hi, v1_hi], [u2_hi, v2_hi], [u2_t, v2_t], [u1_t, v1_t]], np.int32)
            cv2.fillPoly(frame, [top_poly], top_col)

            u1_lo = int(round(u1_t + 0.75 * (u1_b - u1_t)))
            v1_lo = int(round(v1_t + 0.75 * (v1_b - v1_t)))
            u2_lo = int(round(u2_t + 0.75 * (u2_b - u2_t)))
            v2_lo = int(round(v2_t + 0.75 * (v2_b - v2_t)))
            bot_poly = np.array([[u1_b, v1_b], [u2_b, v2_b], [u2_lo, v2_lo], [u1_lo, v1_lo]], np.int32)
            cv2.fillPoly(frame, [bot_poly], bot_col)

            cv2.polylines(frame, [poly_pts], True, (20, 20, 25), 1)

            # 1D yatay derinlik tamponunu güncelle (perspektif doğru 1/z interpolasyonu)
            if u1_b <= u2_b:
                u_l, z_l = u1_b, z1
                u_r, z_r = u2_b, z2
            else:
                u_l, z_l = u2_b, z2
                u_r, z_r = u1_b, z1

            if u_r < 0 or u_l >= self.width:
                continue
            xs = max(0, int(u_l))
            xe = min(self.width - 1, int(u_r))
            if xe < xs:
                continue
            if u_r == u_l:
                z_val = np.float32(min(z_l, z_r))
                wall_zbuf[xs : xe + 1] = np.minimum(wall_zbuf[xs : xe + 1], z_val)
            else:
                cols = np.arange(xs, xe + 1, dtype=np.float32)
                t = np.clip((cols - float(u_l)) / float(u_r - u_l), 0.0, 1.0)
                inv_z = (1.0 - t) / max(0.05, float(z_l)) + t / max(0.05, float(z_r))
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

        # 1. Sol ve Sağ Düz Beyaz Şerit Sınır Çizgileri (BEV IPM Şerit Takipçisi İçin)
        if len(outer_pts) == n and len(inner_pts) == n:
            inset = 0.28
            sub_steps = 5
            base_w = 22.0 if white_line_mode else 14.0
            for i in range(n):
                c1 = pts[i]
                c2 = pts[(i + 1) % n]
                if min(math.hypot(c1[0] - car_x, c1[1] - car_y), math.hypot(c2[0] - car_x, c2[1] - car_y)) > 11.5:
                    continue

                for poly in (outer_pts, inner_pts):
                    b1 = poly[i]
                    b2 = poly[(i + 1) % n]
                    lx1 = (1.0 - inset) * b1[0] + inset * c1[0]
                    ly1 = (1.0 - inset) * b1[1] + inset * c1[1]
                    lx2 = (1.0 - inset) * b2[0] + inset * c2[0]
                    ly2 = (1.0 - inset) * b2[1] + inset * c2[1]

                    for s in range(sub_steps):
                        t0 = s / float(sub_steps)
                        t1 = (s + 1) / float(sub_steps)
                        sp1 = (lx1 + (lx2 - lx1) * t0, ly1 + (ly2 - ly1) * t0)
                        sp2 = (lx1 + (lx2 - lx1) * t1, ly1 + (ly2 - ly1) * t1)
                        self._draw_clipped_ground_segment(
                            frame,
                            sp1,
                            sp2,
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
        if not white_line_mode and n >= 2:
            dashed_mask = getattr(track, "dashed_segments_mask", None)
            has_mask = dashed_mask is not None and len(dashed_mask) == n
            center_col = (210, 210, 218)
            solid_col = (242, 245, 250)

            for i in range(n):
                p1 = pts[i]
                p2 = pts[(i + 1) % n]
                if min(math.hypot(p1[0] - car_x, p1[1] - car_y), math.hypot(p2[0] - car_x, p2[1] - car_y)) > 11.5:
                    continue

                if has_mask:
                    is_dashed = bool(dashed_mask[i])
                    if is_dashed:
                        if i % 2 == 0:
                            self._draw_clipped_ground_segment(
                                frame, p1, p2, car_x, car_y, cos_h, sin_h, v_horizon,
                                center_col, 10.0, min_thick=2,
                            )
                    else:
                        # Sollama yasak bölgesi: çift düz beyaz çizgi
                        dx = p2[0] - p1[0]
                        dy = p2[1] - p1[1]
                        seg_len = math.hypot(dx, dy) + 1e-6
                        nx, ny = -dy / seg_len, dx / seg_len
                        off = 0.042
                        for sign in (-1.0, 1.0):
                            sp1 = (p1[0] + sign * off * nx, p1[1] + sign * off * ny)
                            sp2 = (p2[0] + sign * off * nx, p2[1] + sign * off * ny)
                            self._draw_clipped_ground_segment(
                                frame, sp1, sp2, car_x, car_y, cos_h, sin_h, v_horizon,
                                solid_col, 8.5, min_thick=2,
                            )
                else:
                    if i % 2 == 0:
                        self._draw_clipped_ground_segment(
                            frame, p1, p2, car_x, car_y, cos_h, sin_h, v_horizon,
                            center_col, 10.0, min_thick=2,
                        )

        # 3. Dur Çizgileri (Stop Bars)
        stop_lines = getattr(track, "stop_lines", None)
        if stop_lines:
            for item in stop_lines:
                for sp1, sp2 in self._extract_segments_from_track_item(item, track):
                    if min(math.hypot(sp1[0] - car_x, sp1[1] - car_y), math.hypot(sp2[0] - car_x, sp2[1] - car_y)) > 12.0:
                        continue
                    self._draw_clipped_ground_segment(
                        frame, sp1, sp2, car_x, car_y, cos_h, sin_h, v_horizon,
                        (248, 250, 252), 26.0, min_thick=4,
                    )

        # 4. Park Cepleri / Çizgileri (Parking Bays)
        parking_bays = getattr(track, "parking_bays", None)
        if parking_bays:
            for item in parking_bays:
                for sp1, sp2 in self._extract_segments_from_track_item(item, track):
                    if min(math.hypot(sp1[0] - car_x, sp1[1] - car_y), math.hypot(sp2[0] - car_x, sp2[1] - car_y)) > 12.0:
                        continue
                    self._draw_clipped_ground_segment(
                        frame, sp1, sp2, car_x, car_y, cos_h, sin_h, v_horizon,
                        (242, 246, 252), 11.0, min_thick=2,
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
        """Aydınlatma ön ayarları için çözünürlük bazlı önbelleklenmiş float32 maskeleri döndürür."""
        v_h = max(100, min(self.height - 100, int(v_horizon)))
        key = (self.width, self.height, v_h)
        if key in self._lighting_mask_cache:
            return self._lighting_mask_cache[key]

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

        masks = {
            "vignette": vignette,
            "hall_reflect": hall_reflect,
            "glare_band": glare_band,
            "fog_alpha": fog_alpha,
        }
        self._lighting_mask_cache[key] = masks
        return masks

    def _get_lens_distortion_lut(self, k1):
        """(W, H, k1) anahtarı ile radyal lens bozulması cv2.remap LUT önbelleği."""
        key = (self.width, self.height, round(float(k1), 6))
        if key in self._lens_lut_cache:
            return self._lens_lut_cache[key]

        grid_y, grid_x = np.mgrid[0 : self.height, 0 : self.width].astype(np.float32)
        xn = (grid_x - float(self.cx)) / max(1.0, float(self.fx))
        yn = (grid_y - float(self.cy)) / max(1.0, float(self.fy))
        r2 = xn * xn + yn * yn
        denom = np.maximum(0.40, 1.0 + float(k1) * r2)
        map_x = (xn / denom) * float(self.fx) + float(self.cx)
        map_y = (yn / denom) * float(self.fy) + float(self.cy)
        lut = (map_x.astype(np.float32), map_y.astype(np.float32))
        self._lens_lut_cache[key] = lut
        return lut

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
        frame_f = frame.astype(np.float32)

        if preset == "daylight_hall":
            frame_f = frame_f * masks["vignette"] + masks["hall_reflect"]
        elif preset == "glare":
            frame_f = frame_f * 1.05 + masks["glare_band"]
        elif preset == "dim_indoor":
            tint = np.array([1.03, 0.99, 0.94], dtype=np.float32).reshape(1, 1, 3)
            frame_f = frame_f * (0.62 * masks["vignette"] * tint)
        elif preset == "fog":
            fog_bgr = np.array([205.0, 200.0, 195.0], dtype=np.float32).reshape(1, 1, 3)
            fa = masks["fog_alpha"]
            frame_f = frame_f * (1.0 - fa) + fog_bgr * fa

        out = np.clip(frame_f, 0.0, 255.0).astype(np.uint8)

        # Radyal lens bozulması (önbelleklenmiş remap LUT, küçük tabela detaylarını koruyan yumuşak ölçek)
        k1 = float(getattr(realism, "camera_lens_k1", -0.12))
        effective_k1 = max(-0.045, min(0.045, k1 * 0.35))
        if abs(effective_k1) > 1e-5:
            map_x, map_y = self._get_lens_distortion_lut(effective_k1)
            out = cv2.remap(out, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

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

        # CMOS okuma Gauss gürültüsü
        noise_std = float(getattr(realism, "camera_noise_std", 0.0))
        if noise_std > 0.0:
            active_rng = rng if rng is not None else self._default_rng
            if hasattr(active_rng, "standard_normal"):
                try:
                    noise = active_rng.standard_normal(out.shape, dtype=np.float32) * noise_std
                except TypeError:
                    noise = active_rng.standard_normal(out.shape).astype(np.float32) * noise_std
            else:
                noise = active_rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
            out = np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

        return out
