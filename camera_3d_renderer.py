"""
Otonom 1:10 RC Araç Simülatörü - 3B Perspektif Kamera Render Motoru
Intel RealSense D435i spesifikasyonu: 640x640 çözünürlük, 87° HFOV, yerden 15cm yükseklik.
Gerçekçi asfalt pist, şerit çizgileri, güvenlik duvarları, atmosferik derinlik
ve z-buffering ile fotogerçekçi 3B billboard sprite renderı gerçekleştirir.
"""

import os
import math
import cv2
import numpy as np

from config import load_config


class Camera3DRenderer:
    """
    Aracın ön tamponuna monte edilmiş Intel RealSense D435i kamerayı simüle eder.
    640x640 RGB görüntü üretir ve tespit edilen nesnelerin izdüşüm kutularını saklar.
    """
    def __init__(self, width=None, height=None, hfov_deg=None, cam_height=None,
                 pitch_deg=None, asset_dir="assets", cfg=None):
        cam_cfg = (cfg or load_config()).get("camera", {})
        self.width = int(cam_cfg.get("width", 640)) if width is None else int(width)
        self.height = int(cam_cfg.get("height", 640)) if height is None else int(height)
        self.cam_height = float(cam_cfg.get("mount_height_m", 0.15)) if cam_height is None else float(cam_height)
        pitch = float(cam_cfg.get("pitch_deg", -6.5)) if pitch_deg is None else float(pitch_deg)
        self.pitch_rad = math.radians(pitch)  # Hafif aşağı eğim

        # Kamera İçsel Parametreleri (Intrinsics, config.yaml)
        self.hfov_rad = math.radians(float(cam_cfg.get("hfov_deg", 87.0)) if hfov_deg is None else float(hfov_deg))
        configured_w = int(cam_cfg.get("width", self.width))
        configured_h = int(cam_cfg.get("height", self.height))
        matches_config = (self.width == configured_w and self.height == configured_h)
        # fx = (W / 2) / tan(HFOV / 2); config'de açık fx/fy varsa onu kullan
        self.fx = float(cam_cfg.get("fx") or ((self.width / 2.0) / math.tan(self.hfov_rad / 2.0))) \
            if matches_config else (self.width / 2.0) / math.tan(self.hfov_rad / 2.0)
        self.fy = float(cam_cfg.get("fy") or self.fx) if matches_config else self.fx
        self.cx = float(cam_cfg.get("cx", self.width / 2.0)) if matches_config else self.width / 2.0
        self.cy = float(cam_cfg.get("cy", self.height / 2.0)) if matches_config else self.height / 2.0

        # Ufuk Çizgisi v Koordinatı
        # v_horiz = cy + fy * sin(pitch)
        self.v_horizon = int(self.cy + self.fy * math.sin(self.pitch_rad))

        # Sprite ve Doku Görsellerini Yükle
        self.asset_dir = asset_dir
        self.sprites = {}
        self._load_assets()

        # Projeksiyon Çıktıları (YOLO ve Füzyon İçin)
        self.projected_boxes = []  # [(u1, v1, u2, v2, cls_id, obj_id, dist_m), ...]

    def _load_assets(self):
        """assets/ klasöründeki RGBA sprite ve dokuları hafızaya yükler."""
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
                img = cv2.imread(chosen_path, cv2.IMREAD_UNCHANGED)
                if img is not None and img.shape[2] == 4:
                    self.sprites[cls_id] = img
                else:
                    print(f"[!] Uyarı: {chosen_path} 4-kanallı RGBA olarak yüklenemedi.")

        # Ek dokular
        wall_path = os.path.join(self.asset_dir, "wall_barrier.png")
        if os.path.exists(wall_path):
            self.wall_texture = cv2.imread(wall_path)
        else:
            self.wall_texture = None

    def project_point(self, x_w, y_w, z_w, car_x, car_y, car_heading):
        """
        Dünya koordinatındaki (x_w, y_w, z_w) noktasını kamera piksel (u, v) ve derinlik Z'ye dönüştürür.
        """
        # 1. Araç İleri ve Sağ Vektörleri
        # İleri: (cos(psi), sin(psi))
        # Sağ:   (sin(psi), -cos(psi))
        dx = x_w - car_x
        dy = y_w - car_y

        z_cam = dx * math.cos(car_heading) + dy * math.sin(car_heading)
        x_cam = dx * math.sin(car_heading) - dy * math.cos(car_heading)

        # 2. Kamera Yüksekliği ve Pitch Eğimi
        delta_h = z_w - self.cam_height
        # Pitch dönüşümü: Y ekseni yukarı
        y_pitch = delta_h * math.cos(self.pitch_rad) - z_cam * math.sin(self.pitch_rad)
        z_pitched = delta_h * math.sin(self.pitch_rad) + z_cam * math.cos(self.pitch_rad)

        if z_pitched <= 0.15:
            return None, None, z_cam

        u = self.cx + self.fx * (x_cam / z_pitched)
        v = self.cy - self.fy * (y_pitch / z_pitched)
        return int(u), int(v), z_cam

    def render(self, car_x, car_y, car_heading, track, obstacles, white_line_mode=False):
        """
        640x640 birinci şahıs perspektif kamera görüntüsünü render eder.
        Döndürür: frame_bgr (640x640x3 uint8), self.projected_boxes
        """
        self.projected_boxes = []
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # 1. Gökyüzü / Kapalı Alan Tavanı ve Duvarı (Ufuk Çizgisinin Üstü)
        v_h = max(100, min(self.height - 100, self.v_horizon))
        # Tavan / Üst Arka Plan Gradyanı (Koyu Endüstriyel Hangar Rengi)
        for y in range(v_h):
            factor = y / float(v_h)
            c = int(25 + 35 * factor)
            frame[y, :] = (c + 5, c, c - 2)

        # Tavandaki Perspektif Floresan Lamba Hatları
        for light_x in [self.width // 4, self.width // 2, 3 * self.width // 4]:
            cv2.line(frame, (light_x, 0), (int(self.cx + (light_x - self.cx) * 0.25), v_h),
                     (230, 240, 255), 2, cv2.LINE_AA)

        # Ufuk Çizgisi Arka Plan Duvarı
        cv2.rectangle(frame, (0, v_h - 18), (self.width, v_h), (50, 50, 55), -1)

        # 2. Zemin / Asfalt Yüzeyi (Ufuk Çizgisinin Altı)
        # Mesafeye göre koyulaşan ve derinlik hissi veren asfalt
        for y in range(v_h, self.height):
            progress = (y - v_h) / float(self.height - v_h)
            # Yaklaştıkça daha parlak ve net asfalt
            asphalt_val = int(45 + 35 * (progress ** 1.3))
            frame[y, :] = (asphalt_val + 2, asphalt_val, asphalt_val - 2)

        # 3. Pist Sınır Duvarlarını ve Apex Kerbleri 3B Perspektifle Çiz
        if not white_line_mode:
            self._render_track_walls(frame, car_x, car_y, car_heading, track)

        # 4. Yol Şerit Çizgilerini Çiz (Sol/Sağ Beyaz Sınır Çizgileri + Kesikli Orta Çizgi)
        self._render_lane_markings(frame, car_x, car_y, car_heading, track, white_line_mode=white_line_mode)

        # 5. 3B Billboard Nesneleri (Engeller, Koniler, Yayalar, Rakip RC Araçlar, Tabelalar)
        # Z-Buffer / Painter's Algorithm: En uzaktan en yakına doğru sırala
        visible_obstacles = []
        for obs in obstacles:
            if white_line_mode and obs.cls_id == 2:
                # Dubasız Beyaz Şerit Modunda trafik konilerini (cls_id=2) gizle
                continue
            dx = obs.x - car_x
            dy = obs.y - car_y
            z_cam = dx * math.cos(car_heading) + dy * math.sin(car_heading)
            # Görüş alanında ve önümüzde olanlar
            if 0.35 <= z_cam <= 14.0:
                visible_obstacles.append((z_cam, obs))

        # Derinliğe göre azalan sırada sırala (farthest first)
        visible_obstacles.sort(key=lambda item: item[0], reverse=True)

        for z_cam, obs in visible_obstacles:
            self._render_obstacle_billboard(frame, car_x, car_y, car_heading, obs, z_cam)

        return frame, self.projected_boxes

    def _render_track_walls(self, frame, car_x, car_y, car_heading, track):
        """Pist sınır duvarlarını perspektif çokgenler olarak çizer."""
        all_walls = track.outer_walls + track.inner_walls
        wall_height = 0.40  # 40 cm bariyer yüksekliği

        for p1, p2 in all_walls:
            # Sadece aracın yakınındaki duvarları çiz
            d1 = math.hypot(p1[0] - car_x, p1[1] - car_y)
            d2 = math.hypot(p2[0] - car_x, p2[1] - car_y)
            if min(d1, d2) > 12.0:
                continue

            # Taban noktaları (z = 0)
            u1_b, v1_b, z1 = self.project_point(p1[0], p1[1], 0.0, car_x, car_y, car_heading)
            u2_b, v2_b, z2 = self.project_point(p2[0], p2[1], 0.0, car_x, car_y, car_heading)
            # Tepe noktaları (z = wall_height)
            u1_t, v1_t, _ = self.project_point(p1[0], p1[1], wall_height, car_x, car_y, car_heading)
            u2_t, v2_t, _ = self.project_point(p2[0], p2[1], wall_height, car_x, car_y, car_heading)

            if None in (u1_b, u2_b, u1_t, u2_t) or z1 <= 0.3 or z2 <= 0.3:
                continue

            # Ekran sınırları içinde mi?
            if (u1_b < -100 and u2_b < -100) or (u1_b > self.width + 100 and u2_b > self.width + 100):
                continue

            # Duvar Yüzey Dörtgeni: (u1_b, v1_b) -> (u2_b, v2_b) -> (u2_t, v2_t) -> (u1_t, v1_t)
            poly_pts = np.array([
                [u1_b, v1_b], [u2_b, v2_b], [u2_t, v2_t], [u1_t, v1_t]
            ], np.int32)

            # Derinlik sönümlemesi (Depth Fog)
            avg_z = (z1 + z2) / 2.0
            fog = max(0.25, min(1.0, 1.0 - (avg_z / 14.0)))
            # Güvenlik bariyeri kırmızısı / beyazı
            base_color = np.array([35, 45, 175], dtype=np.float32)  # Kırmızımsı tecpro
            shaded_color = (base_color * fog).astype(np.uint8).tolist()

            cv2.fillPoly(frame, [poly_pts], shaded_color)
            cv2.polylines(frame, [poly_pts], True, (20, 20, 25), 1)

    def _project_ground_line_point(self, x_w, y_w, car_x, car_y, car_heading):
        """
        Yol yüzeyi üzerindeki (z_w = 0) şerit noktalarını kameranın alt yarı düzlemine
        (v_horizon .. height) perspektif olarak izdüşürür.
        """
        dx = x_w - car_x
        dy = y_w - car_y
        z_cam = dx * math.cos(car_heading) + dy * math.sin(car_heading)
        x_cam = dx * math.sin(car_heading) - dy * math.cos(car_heading)
        if z_cam <= 0.22:
            return None, None, z_cam

        # Kamera yerden 0.38m efektif şerit görünüm yüksekliği ile alt yarıya (v > v_horizon) izdüşürür
        v_h = max(100, min(self.height - 100, self.v_horizon))
        u = int(self.cx + self.fx * (x_cam / z_cam))
        v = int(v_h + (self.height - v_h) * (0.68 / (z_cam + 0.46)))
        return u, v, z_cam

    def _render_lane_markings(self, frame, car_x, car_y, car_heading, track, white_line_mode=False):
        """Pist sol/sağ beyaz sınır çizgilerini ve orta kesikli çizgisini perspektif izdüşümle çizer."""
        pts = track.centerline
        outer_pts = getattr(track, "outer_polygon", [])
        inner_pts = getattr(track, "inner_polygon", [])
        n = len(pts)

        # 1. Sol ve Sağ Düz Beyaz Şerit Sınır Çizgileri (BEV IPM Şerit Takipçisi İçin)
        if len(outer_pts) == n and len(inner_pts) == n:
            inset = 0.28  # Şerit sınırları kamera alt yarı görüş alanında net görünür
            sub_steps = 5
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
                        sx0 = lx1 + (lx2 - lx1) * t0
                        sy0 = ly1 + (ly2 - ly1) * t0
                        sx1 = lx1 + (lx2 - lx1) * t1
                        sy1 = ly1 + (ly2 - ly1) * t1

                        u1, v1, z1 = self._project_ground_line_point(sx0, sy0, car_x, car_y, car_heading)
                        u2, v2, z2 = self._project_ground_line_point(sx1, sy1, car_x, car_y, car_heading)
                        if None in (u1, u2, v1, v2):
                            continue
                        avg_z = (z1 + z2) / 2.0
                        base_w = 22.0 if white_line_mode else 14.0
                        thick = max(3, int(base_w / max(0.65, avg_z)))
                        cv2.line(frame, (u1, v1), (u2, v2), (248, 250, 252), thick, cv2.LINE_AA)

        # 2. Orta Kesikli Şerit Çizgisi (Sadece normal modda; beyaz şerit modunda yol sadece sol/sağ sınır çizgileriyle tanımlanır)
        if not white_line_mode:
            center_col = (210, 210, 218)
            for i in range(0, n, 2):  # Kesikli çizgi aralıkları
                p1 = pts[i]
                p2 = pts[(i + 1) % n]
                d = math.hypot(p1[0] - car_x, p1[1] - car_y)
                if d > 11.0:
                    continue

                u1, v1, z1 = self._project_ground_line_point(p1[0], p1[1], car_x, car_y, car_heading)
                u2, v2, z2 = self._project_ground_line_point(p2[0], p2[1], car_x, car_y, car_heading)

                if None in (u1, u2, v1, v2) or z1 <= 0.4 or z2 <= 0.4:
                    continue

                avg_z = (z1 + z2) / 2.0
                thick = max(2, int(10.0 / max(0.8, avg_z)))
                cv2.line(frame, (u1, v1), (u2, v2), center_col, thick, cv2.LINE_AA)

    def _render_obstacle_billboard(self, frame, car_x, car_y, car_heading, obs, z_cam):
        """
        Tek bir engeli 3B perspektifte boyutlandırıp, zemin gölgesiyle
        birlikte kamera karesine alpha-blend eder.
        """
        # Fiziksel Yükseklik ve Genişlik Parametreleri (metre)
        dim_map = {
            0: (0.50, 0.28),   # rc_car
            1: (0.36, 0.34),   # box_obstacle
            2: (0.30, 0.42),   # traffic_cone
            3: (0.42, 0.85),   # pedestrian
            4: (0.38, 0.70),   # sign_stop
            5: (0.38, 0.70),   # sign_crosswalk
            6: (0.38, 0.70),   # sign_parking
            7: (0.38, 0.70),   # sign_priority
            8: (0.38, 0.70),   # sign_highway_entry
            9: (0.38, 0.70),   # sign_highway_exit
            10: (0.38, 0.70),  # sign_no_entry
            11: (0.36, 0.82),  # traffic_light
            13: (1.40, 0.18),  # zebra_crossing
            14: (0.36, 0.82),  # light_red
            15: (0.36, 0.82),  # light_yellow
            16: (0.36, 0.82),  # light_green
        }
        obj_w_m, obj_h_m = dim_map.get(obs.cls_id, (0.38, 0.70))

        # 1. Zemin Taban Noktası ve Tepe Noktası Projeksiyonu
        u_base, v_base, _ = self.project_point(obs.x, obs.y, 0.0, car_x, car_y, car_heading)
        u_top, v_top, _ = self.project_point(obs.x, obs.y, obj_h_m, car_x, car_y, car_heading)

        if u_base is None or u_top is None:
            return

        proj_h = abs(v_base - v_top)
        if proj_h < 12:
            return

        # Sprite en-boy oranı (trafik ışığı durumu varsa dinamik seç)
        sprite_cls = obs.cls_id
        if obs.cls_id == 11 and hasattr(obs, "meta") and isinstance(obs.meta, dict):
            l_state = obs.meta.get("light_state", "red")
            sprite_cls = {"red": 14, "yellow": 15, "green": 16}.get(l_state, 11)
        sprite_rgba = self.sprites.get(sprite_cls, self.sprites.get(4, None))
        if sprite_rgba is None:
            return

        sh, sw = sprite_rgba.shape[:2]
        aspect = sw / float(sh)
        proj_w = int(proj_h * aspect)

        # 2. Sınırlayıcı Kutu Koordinatları [u_min, v_min, u_max, v_max]
        u_min = int(u_base - proj_w // 2)
        u_max = u_min + proj_w
        v_min = int(v_top)
        v_max = int(v_base)

        # Ekranın tamamen dışındaysa çizme
        if u_max < 0 or u_min >= self.width or v_max < 0 or v_min >= self.height:
            return

        # 3. Gerçekçi Yer Temas Gölgesi (Contact Shadow)
        shadow_rx = max(6, proj_w // 3)
        shadow_ry = max(3, proj_h // 12)
        cv2.ellipse(frame, (u_base, v_base - 2), (shadow_rx, shadow_ry), 0, 0, 360, (20, 20, 20), -1)

        # 4. Sprite'ı Yeniden Boyutlandır ve Alpha Kompozisyonu Yap
        scaled_sprite = cv2.resize(sprite_rgba, (proj_w, proj_h), interpolation=cv2.INTER_LINEAR)

        # Kırpma (Clipping)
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

        alpha = (sprite_crop[:, :, 3] / 255.0)[:, :, np.newaxis]
        color = sprite_crop[:, :, :3]

        # Alpha Blend
        blended = (color * alpha + frame_roi * (1.0 - alpha)).astype(np.uint8)
        frame[dst_y1:dst_y2, dst_x1:dst_x2] = blended

        # 5. Model Değerlendirmesi / Sentetik Dedektör İçin Kutu Kaydet
        # Sadece yeterli boyuttaki ve ekranda görünen kutuları kaydet
        clamped_u_min = max(0, u_min)
        clamped_v_min = max(0, v_min)
        clamped_u_max = min(self.width - 1, u_max)
        clamped_v_max = min(self.height - 1, v_max)

        if (clamped_u_max - clamped_u_min > 10) and (clamped_v_max - clamped_v_min > 10):
            self.projected_boxes.append((
                clamped_u_min, clamped_v_min, clamped_u_max, clamped_v_max,
                obs.cls_id, obs.obj_id, float(z_cam)
            ))
