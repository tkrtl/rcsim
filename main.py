#!/usr/bin/env python3
"""
1:10 Ölçekli Otonom RC Araç Yarış ve Sensör Füzyonu Simülatörü
Cascade YOLO11 (models/best_detector.onnx + models/best_sign_cls.onnx), 3B Perspektif Kamera,
2B LiDAR Raycasting, Follow-The-Gap Engel Kaçınma, Yarışma Hakemi ve 16-Bayt ESP32 UART Haberleşmesi.
"""

import os
import sys

# Eğer sistem python3 ile çağrıldıysa (Linux) otomatik olarak GPU destekli ai_env sanal ortamına geç
if sys.platform != "win32":
    AI_ENV_DIR = "/home/taha/ai_env"
    AI_ENV_PYTHON = "/home/taha/ai_env/bin/python"
    if os.path.exists(AI_ENV_PYTHON) and os.path.abspath(sys.prefix) != os.path.abspath(AI_ENV_DIR):
        os.execv(AI_ENV_PYTHON, [AI_ENV_PYTHON] + sys.argv)

import math
import time
import argparse
import pygame
import numpy as np
import cv2

# Modüler Simülatör Bileşenleri
from config import configure_windows_console_utf8, load_config
from telemetry_recorder import TelemetryRecorder, load_telemetry_log
from competition_env import (
    COMPETITION_PROFILES,
    LIGHTING_PRESETS,
    CompetitionProfile,
    CompetitionReferee,
    build_competition_scenario,
)
from perception_tracker import AsyncInferenceWorker
from asset_generator import build_all_assets
from track_and_physics import AckermannVehicle, RaceTrack, LiDAR2D, Obstacle, RealismConfig
from camera_3d_renderer import Camera3DRenderer
from fusion_and_controller import (
    SensorFusionAndController,
    YOLOInferenceEngine,
    TARGET_CLASSES,
    CLASS_COLORS
)


class SimulatorApp:
    PROFILE_ORDER = ("bfmc_smart_city", "roboracer_f1tenth", "carolo_cup")

    def __init__(
        self,
        model_path=None,
        conf_thresh=None,
        serial_port=None,
        profile="bfmc_smart_city",
        realism_mode="realistic",
        seed=42,
        pure_onnx=False,
        smoke_steps=0,
        strict_sensor_only=False,
        record_telemetry_path=None,
        replay_telemetry_path=None,
    ):
        configure_windows_console_utf8()
        cfg = load_config()
        model_cfg = cfg.get("models", {})
        perc_cfg = cfg.get("perception", {})
        self.cfg = cfg
        model_path = model_path or model_cfg.get("detector", "models/best_detector.onnx")
        conf_thresh = float(model_cfg.get("confidence_threshold", 0.35) if conf_thresh is None else conf_thresh)

        self.profile_name = str(profile or "bfmc_smart_city").strip().lower()
        self.realism_mode = str(realism_mode or "realistic").strip().lower()
        self.seed = int(seed)
        self.strict_sensor_only = bool(strict_sensor_only)
        self.pure_onnx = True if self.strict_sensor_only else bool(pure_onnx)
        self.smoke_steps = max(0, int(smoke_steps))
        self.record_telemetry_path = record_telemetry_path
        self.replay_telemetry_path = replay_telemetry_path
        self._telemetry_recorder = TelemetryRecorder(self.record_telemetry_path) if self.record_telemetry_path else None
        self._replay_records = load_telemetry_log(self.replay_telemetry_path) if self.replay_telemetry_path else None
        self._replay_idx = 0

        # 1. Dokuları ve Varlıkları Kontrol Et / Üret
        build_all_assets("assets")

        # 2. Pygame Başlatma
        pygame.init()
        pygame.font.init()
        self.screen_w = 1520
        self.screen_h = 840
        self.screen = pygame.display.set_mode((self.screen_w, self.screen_h))
        pygame.display.set_caption("1:10 Otonom RC Araç Yarış & Sensör Füzyon Simülatörü (Cascade 14-Sınıf YOLO11 + BEV IPM + LiDAR + ESP32)")

        self.clock = pygame.time.Clock()
        self.font_small = pygame.font.SysFont("monospace", 12)
        self.font_med = pygame.font.SysFont("monospace", 14, bold=True)
        self.font_large = pygame.font.SysFont("monospace", 18, bold=True)
        self.font_huge = pygame.font.SysFont("monospace", 24, bold=True)

        # 2B Harita Koordinat Dönüşüm Parametreleri (Sağ Panel: x=672, y=16, w=832, h=640)
        self.map_x = 672
        self.map_y = 16
        self.map_w = 832
        self.map_h = 640

        # Render Önbellekleri (Statik pist yüzeyi, LiDAR SRCALPHA yüzeyi, kamera yüzeyi, araç/tekerlek sprite'ları)
        self._cached_map_bg = None
        self._cached_map_key = None
        self._lidar_surf = pygame.Surface((self.screen_w, self.screen_h), pygame.SRCALPHA)
        self._cam_surface = pygame.Surface((640, 640))
        self._car_body_cache = {}
        self._wheel_rot_cache = {}

        # 3. Pist, Yarışma Profili, Fizik ve Sensörler
        self.obstacles = []
        self._load_scenario(self.profile_name)
        sx, sy, sh = self.spawn_pose
        self.vehicle = AckermannVehicle(x=sx, y=sy, heading=sh, cfg=cfg, realism=self.realism)
        self.lidar = LiDAR2D(cfg=cfg, realism=self.realism)
        self.camera_renderer = Camera3DRenderer(cfg=cfg)

        # 4. Çift Kademeli (Cascade) YOLO11 Motoru ve Füzyon + BEV Kontrolcüsü
        self.yolo_engine = YOLOInferenceEngine(model_path=model_path, conf_thresh=conf_thresh, cfg=cfg)
        self.controller = SensorFusionAndController(
            fx=self.camera_renderer.fx,
            cx=self.camera_renderer.cx,
            serial_port=serial_port,
            cfg=cfg,
            strict_sensor_only=self.strict_sensor_only,
        )
        self.serial_connected = bool(
            self.controller.serial_conn is not None
            and getattr(self.controller.serial_conn, "is_open", True)
        )
        self.serial_error = (
            f"Port açılamadı: {serial_port}"
            if (serial_port and str(serial_port).lower() != "none" and not self.serial_connected)
            else None
        )
        self._detector_worker = AsyncInferenceWorker(
            infer_fn=lambda payload: self.yolo_engine.detect(
                payload[0], payload[1], pure_onnx=self.pure_onnx
            ),
            enabled=bool(perc_cfg.get("async_inference", True)),
            stale_after_sec=float(perc_cfg.get("stale_after_ms", 650)) / 1000.0,
            name="rc-sim-pygame-yolo-infer",
        )
        self._detector_primed = False
        self._last_detection_seq = -1
        self._last_fused_objects = None
        self._last_ref_state = self.referee.get_hud_state()

        # 6. Kullanıcı Etkileşim Durumları
        self.is_autonomous = True
        self.draw_lidar_rays = True
        self.selected_tool_cls = 1    # Varsayılan: 1 (Karton Kutu)
        self.next_obj_id = 100
        self.manual_reverse_hold = 0.0

        # Performans Sayaçları
        self.fps = 0.0
        self.sim_time = 0.0

    def _update_map_projection(self):
        self.scale = min(
            self.map_w / (self.track.width_m + 1.5),
            self.map_h / (self.track.height_m + 1.5),
        )
        self.origin_x = self.map_x + (self.map_w - self.track.width_m * self.scale) / 2.0
        self.origin_y = self.map_y + (self.map_h - self.track.height_m * self.scale) / 2.0

    def _load_scenario(self, profile_name: str, keep_lighting: bool = False):
        prev_lighting = getattr(self, "lighting_preset", None)
        if profile_name != "default":
            if profile_name not in COMPETITION_PROFILES:
                raise ValueError(f"Bilinmeyen yarışma profili: {profile_name}")
            scenario = build_competition_scenario(
                profile_name=profile_name,
                realism_mode=self.realism_mode,
                seed=self.seed,
                cfg=self.cfg,
            )
            self.track = scenario.track
            self.obstacles = scenario.obstacles
            self.realism = scenario.realism
            self.referee = scenario.referee
            self.rng = scenario.rng
            self.white_line_mode = bool(scenario.white_line_mode)
            self.spawn_pose = tuple(scenario.spawn_pose)
            self.lighting_preset = scenario.lighting_preset
            self.has_parking_bay = bool(scenario.profile.has_parking_bay)
        else:
            self.track = RaceTrack(cfg=self.cfg)
            self._init_default_obstacles()
            self.realism = RealismConfig(mode=self.realism_mode)
            self.rng = np.random.default_rng(self.seed)
            self.white_line_mode = False
            self.spawn_pose = (3.5, 2.2, 0.0)
            self.lighting_preset = self.realism.lighting_preset
            self.has_parking_bay = False
            default_profile = CompetitionProfile(
                name="default",
                display_name="Default Legacy Track",
                description="Standard 1:10 enclosed RC track",
                is_two_lane=False,
                right_lane_enforced=False,
            )
            self.referee = CompetitionReferee(
                profile=default_profile,
                track=self.track,
                obstacles=self.obstacles,
                cfg=self.cfg,
            )

        if keep_lighting and prev_lighting in LIGHTING_PRESETS:
            self.lighting_preset = prev_lighting
            self.realism.lighting_preset = prev_lighting

        self.profile_name = profile_name
        self._update_map_projection()

    def _switch_profile(self, profile_name: str):
        self._load_scenario(profile_name)
        sx, sy, sh = self.spawn_pose
        self.vehicle.realism = self.realism
        self.vehicle.realism_mode = self.realism.mode
        self.vehicle.reset(x=sx, y=sy, heading=sh)
        self.lidar.realism = self.realism
        self.controller.reset()
        self.referee.reset(self.obstacles)
        self.manual_reverse_hold = 0.0
        self._detector_primed = False
        self._last_detection_seq = -1
        self._last_fused_objects = None
        self._last_ref_state = self.referee.get_hud_state()

    def _init_default_obstacles(self):
        """Pist üzerine başlangıç engelleri, spesifik trafik tabelaları/ışıkları ve dinamik rakip araçları yerleştirir."""
        self.obstacles = [
            # 0: Rakip Dinamik RC Araç (Pistte yarış çizgisi takip eder)
            Obstacle(1, 0, x=12.0, y=2.2, heading=0.0, is_dynamic=True, meta={"wp_idx": 3, "speed": 2.2}),
            # 1: Karton Kutu Engeller
            Obstacle(2, 1, x=8.5, y=2.0),
            Obstacle(3, 1, x=24.5, y=5.5),
            Obstacle(4, 1, x=13.5, y=7.6),
            # 2: Yarış Konileri (Şikanlarda ve viraj çıkışında - [L] tuşuyla gizlenebilir)
            Obstacle(5, 2, x=17.0, y=2.6),
            Obstacle(6, 2, x=17.2, y=1.8),
            Obstacle(7, 2, x=22.0, y=8.6),
            # 3: Yaya (Dinamik - yaya geçidinde hareketli)
            Obstacle(8, 3, x=19.5, y=8.8, is_dynamic=True, meta={"patrol_dist": 1.6, "patrol_dir": 1, "patrol_origin": (19.5, 8.8)}),
            # 4: sign_stop (DUR Tabelası < 1.8m -> 3.0s duruş + 5.0s cooldown)
            Obstacle(9, 4, x=10.0, y=8.2),
            # 5: sign_crosswalk & 13: zebra_crossing (< 2.5m -> Hızı %40'a düşür)
            Obstacle(10, 5, x=20.2, y=9.6),
            Obstacle(11, 13, x=19.5, y=8.9),
            # 8: sign_highway_entry (Otoyol Girişi -> throttle_max = 0.85)
            Obstacle(12, 8, x=6.0, y=1.4),
            # 9: sign_highway_exit (Otoyol Çıkışı -> throttle_max = 0.50)
            Obstacle(13, 9, x=23.5, y=1.6),
            # 7: sign_priority (Geçiş Üstünlüğü -> Kavşakta durmadan geç)
            Obstacle(14, 7, x=15.5, y=8.0),
            # 6: sign_parking (Park Tabelası -> Uygun boşlukta park modunu tetikle)
            Obstacle(15, 6, x=4.8, y=9.4),
            # 14/15/16: Dinamik Trafik Işığı (Kırmızı -> Yeşil -> Sarı Döngülü)
            Obstacle(16, 14, x=25.6, y=3.6, is_dynamic=True, meta={"light_state": "red", "cycle_timer": 0.0}),
        ]

    def world_to_screen(self, wx, wy):
        """Metrik dünya koordinatını (m) 2B harita pikseline çevirir."""
        # Y ekseni ekranda aşağı doğru artar
        sx = int(self.origin_x + wx * self.scale)
        sy = int(self.origin_y + (self.track.height_m - wy) * self.scale)
        return sx, sy

    def screen_to_world(self, sx, sy):
        """2B harita pikselini metrik dünya koordinatına (m) çevirir."""
        wx = (sx - self.origin_x) / self.scale
        wy = self.track.height_m - ((sy - self.origin_y) / self.scale)
        return wx, wy

    def handle_input(self, dt):
        """Klavye ve fare girdilerini yönetir."""
        keys = pygame.key.get_pressed()

        # Manuel Sürüş Kontrolleri (Otonom Mod Kapalıyken) - Fren Her Zaman Gaza Üstündür
        if not self.is_autonomous:
            pure_brake = keys[pygame.K_b] or keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]
            s_down = keys[pygame.K_s] or keys[pygame.K_DOWN]
            w_down = keys[pygame.K_w] or keys[pygame.K_UP]

            if pure_brake:
                # B / Shift: Kesin fren (asla geri veya gaza geçmez)
                self.manual_reverse_hold = 0.0
                self.vehicle.emergency_brake = True
                self.vehicle.target_speed = 0.0
            elif s_down:
                # S / Aşağı ok: İleri giderken önce 0'a kadar saf fren uygular, durunca kısa beklemeden sonra geri vitese geçer
                if self.vehicle.speed > 0.12:
                    self.manual_reverse_hold = 0.0
                    self.vehicle.emergency_brake = True
                    self.vehicle.target_speed = 0.0
                else:
                    self.manual_reverse_hold += dt
                    if self.manual_reverse_hold >= 0.25:
                        self.vehicle.emergency_brake = False
                        self.vehicle.target_speed = max(-2.5, self.vehicle.target_speed - 5.5 * dt)
                    else:
                        self.vehicle.emergency_brake = True
                        self.vehicle.target_speed = 0.0
            elif w_down:
                self.manual_reverse_hold = 0.0
                self.vehicle.emergency_brake = False
                self.vehicle.target_speed = min(self.vehicle.max_speed, self.vehicle.target_speed + 6.0 * dt)
            else:
                self.manual_reverse_hold = 0.0
                self.vehicle.emergency_brake = False
                # Gaz bırakıldığında doğal yavaşlama
                if self.vehicle.target_speed > 0:
                    self.vehicle.target_speed = max(0.0, self.vehicle.target_speed - 4.0 * dt)
                elif self.vehicle.target_speed < 0:
                    self.vehicle.target_speed = min(0.0, self.vehicle.target_speed + 4.0 * dt)

            # Direksiyon Sol / Sağ
            if keys[pygame.K_a] or keys[pygame.K_LEFT]:
                self.vehicle.target_steer = min(self.vehicle.max_steer, self.vehicle.target_steer + 2.5 * dt)
            elif keys[pygame.K_d] or keys[pygame.K_RIGHT]:
                self.vehicle.target_steer = max(-self.vehicle.max_steer, self.vehicle.target_steer - 2.5 * dt)
            else:
                # Direksiyon yay etkisiyle merkeze döner
                if abs(self.vehicle.target_steer) > 0.02:
                    self.vehicle.target_steer -= math.copysign(3.0 * dt, self.vehicle.target_steer)
                else:
                    self.vehicle.target_steer = 0.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False

                elif event.key == pygame.K_SPACE:
                    self.is_autonomous = not self.is_autonomous
                    self.manual_reverse_hold = 0.0
                    print(f"[*] Sürüş Modu Değiştirildi: {'OTONOM (AI + FTG)' if self.is_autonomous else 'MANUEL (WASD + B/Shift Fren)'}")

                elif event.key == pygame.K_r:
                    # Aracı, kontrolcüyü, engelleri ve yarışma hakemini sıfırla
                    self._load_scenario(self.profile_name, keep_lighting=True)
                    sx, sy, sh = self.spawn_pose
                    self.vehicle.reset(x=sx, y=sy, heading=sh)
                    self.controller.reset()
                    self.referee.reset(self.obstacles)
                    self.manual_reverse_hold = 0.0
                    self._detector_primed = False
                    self._last_detection_seq = -1
                    self._last_fused_objects = None
                    self._last_ref_state = self.referee.get_hud_state()
                    print(f"[+] Araç, kontrolcü ve hakem sıfırlandı ({self.profile_name}).")

                elif event.key == pygame.K_c:
                    # [C] Tuşu: Yarışma profilini değiştir (bfmc_smart_city -> roboracer_f1tenth -> carolo_cup)
                    if self.profile_name in self.PROFILE_ORDER:
                        next_idx = (self.PROFILE_ORDER.index(self.profile_name) + 1) % len(self.PROFILE_ORDER)
                    else:
                        next_idx = 0
                    next_profile = self.PROFILE_ORDER[next_idx]
                    self._switch_profile(next_profile)
                    print(f"[*] Yarışma Profili Değiştirildi [C]: {next_profile}")

                elif event.key == pygame.K_n:
                    # [N] Tuşu: Aydınlatma önayarını değiştir (daylight_hall -> glare -> dim_indoor -> fog)
                    idx = LIGHTING_PRESETS.index(self.lighting_preset) if self.lighting_preset in LIGHTING_PRESETS else -1
                    self.lighting_preset = LIGHTING_PRESETS[(idx + 1) % len(LIGHTING_PRESETS)]
                    self.realism.lighting_preset = self.lighting_preset
                    print(f"[*] Aydınlatma Önayar Değiştirildi [N]: {self.lighting_preset}")

                elif event.key == pygame.K_l:
                    # [L] Tuşu: Dubaları gizleyip sadece beyaz şerit çizgisiyle (BevWhiteLineTracker) sürüşü test et
                    self.white_line_mode = not self.white_line_mode
                    print(
                        f"[*] Pist Modu Değiştirildi [L]: "
                        f"{'DUBASIZ BEYAZ SERIT MODU (BEV IPM AKTIF)' if self.white_line_mode else 'STANDART DUBALI PIST MODU'}"
                    )

                elif event.key == pygame.K_v:
                    # [V] Tuşu: LiDAR Işın Çizimini Aç/Kapat
                    self.draw_lidar_rays = not self.draw_lidar_rays

                # Engel ve Semantik Tabela Türü Seçimi (1..9, 0)
                elif event.key == pygame.K_1:
                    self.selected_tool_cls = 0   # rc_car
                elif event.key == pygame.K_2:
                    self.selected_tool_cls = 1   # box_obstacle
                elif event.key == pygame.K_3:
                    self.selected_tool_cls = 2   # traffic_cone
                elif event.key == pygame.K_4:
                    self.selected_tool_cls = 3   # pedestrian
                elif event.key == pygame.K_5:
                    self.selected_tool_cls = 4   # sign_stop
                elif event.key == pygame.K_6:
                    self.selected_tool_cls = 5   # sign_crosswalk
                elif event.key == pygame.K_7:
                    self.selected_tool_cls = 6   # sign_parking
                elif event.key == pygame.K_8:
                    self.selected_tool_cls = 8   # sign_highway_entry
                elif event.key == pygame.K_9:
                    self.selected_tool_cls = 10  # sign_no_entry
                elif event.key == pygame.K_0:
                    self.selected_tool_cls = 14  # light_red (Dinamik Trafik Işığı)

            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = pygame.mouse.get_pos()
                # 2B Harita Alanı İçinde mi?
                if (self.map_x <= mx <= self.map_x + self.map_w) and (self.map_y <= my <= self.map_y + self.map_h):
                    wx, wy = self.screen_to_world(mx, my)

                    if event.button == 1:  # Sol Tık: Engel/Tabela Ekle
                        self.next_obj_id += 1
                        is_dyn = (self.selected_tool_cls in (0, 3, 11, 14, 15, 16))
                        meta = {}
                        if self.selected_tool_cls == 0:
                            meta = {"wp_idx": 0, "speed": 2.2}
                        elif self.selected_tool_cls == 3:
                            meta = {"patrol_dist": 1.6, "patrol_dir": 1, "patrol_origin": (wx, wy)}
                        elif self.selected_tool_cls in (11, 14, 15, 16):
                            meta = {"light_state": "red", "cycle_timer": 0.0}

                        new_obs = Obstacle(
                            obj_id=self.next_obj_id,
                            cls_id=self.selected_tool_cls,
                            x=wx, y=wy,
                            is_dynamic=is_dyn,
                            meta=meta
                        )
                        self.obstacles.append(new_obs)
                        cls_label = TARGET_CLASSES.get(self.selected_tool_cls, f"cls_{self.selected_tool_cls}")
                        print(f"[+] Engel/Tabela Eklendi: {cls_label} @ ({wx:.2f}m, {wy:.2f}m)")

                    elif event.button == 3:  # Sağ Tık: En Yakın Engeli Sil
                        if self.obstacles:
                            closest_obs = min(self.obstacles, key=lambda o: math.hypot(o.x - wx, o.y - wy))
                            dist = math.hypot(closest_obs.x - wx, closest_obs.y - wy)
                            if dist < 1.6:
                                self.obstacles.remove(closest_obs)
                                print(f"[-] Engel Silindi: {TARGET_CLASSES.get(closest_obs.cls_id, 'obj')} (Mesafe: {dist:.2f}m)")

        return True

    def run(self):
        running = True
        ticks = 0
        try:
            while running:
                if self.smoke_steps > 0:
                    if ticks >= self.smoke_steps:
                        break
                    dt = 0.02
                    self.fps = 50.0
                else:
                    dt = self.clock.tick(60) / 1000.0  # 60 FPS hedefi
                    dt = min(0.05, max(0.001, dt))     # Kararlılık koruması
                    self.fps = self.clock.get_fps()
                self.sim_time += dt
                ticks += 1

                # 1. Kullanıcı Girdilerini İşle
                if not self.handle_input(dt):
                    break

                # Replay modu: kaydedilmiş JSONL karesinden araç pozisyonunu oynat
                if self._replay_records is not None:
                    if self._replay_idx >= len(self._replay_records):
                        break
                    rec = self._replay_records[self._replay_idx]
                    self._replay_idx += 1
                    self.vehicle.x = float(rec.get("x", self.vehicle.x))
                    self.vehicle.y = float(rec.get("y", self.vehicle.y))
                    self.vehicle.heading = float(rec.get("heading_rad", rec.get("heading", self.vehicle.heading)))
                    self.vehicle.speed = float(rec.get("speed_mps", rec.get("speed", 0.0)))
                    self.vehicle.steer = float(rec.get("steer_rad", rec.get("steer", 0.0)))
                    self.vehicle.target_speed = float(rec.get("target_speed_mps", rec.get("targetSpeed", self.vehicle.speed)))

                    active_obstacles = [o for o in self.obstacles if not (self.white_line_mode and o.cls_id == 2)]
                    lidar_ranges, lidar_angles, hit_points = self.lidar.scan(
                        self.vehicle.x,
                        self.vehicle.y,
                        self.vehicle.heading,
                        self.track.wall_segments,
                        active_obstacles,
                        realism=self.realism,
                        rng=self.rng,
                    )
                    cam_frame_bgr, _ = self.camera_renderer.render(
                        self.vehicle.x,
                        self.vehicle.y,
                        self.vehicle.heading,
                        self.track,
                        active_obstacles,
                        white_line_mode=self.white_line_mode,
                        realism=self.realism,
                        rng=self.rng,
                        speed_mps=self.vehicle.speed,
                        yaw_rate_rps=0.0,
                        pitch_offset_deg=0.0,
                        lighting_preset=self.lighting_preset,
                    )
                    replay_min_front = float(rec.get("min_front_dist_m", rec.get("minFront", 12.0)))
                    replay_status = str(rec.get("status", "REPLAY"))
                    telemetry = {
                        "speed_ms": self.vehicle.speed,
                        "speed_kmh": self.vehicle.speed * 3.6,
                        "target_speed_ms": self.vehicle.target_speed,
                        "steer_deg": math.degrees(self.vehicle.steer),
                        "steer_mrad": int(round(self.vehicle.steer * 1000.0)),
                        "ttc_sec": replay_min_front / max(0.1, abs(self.vehicle.speed)),
                        "min_front_dist_m": replay_min_front,
                        "emergency_brake": False,
                        "is_stopped": abs(self.vehicle.speed) < 0.05,
                        "is_approaching_curve": False,
                        "sector_free_mask": 0xFFFF,
                        "uart_hex": "AA 55 00 00 00 00 00 00 00 00 00 FF FF 00 00 00",
                        "active_sign_rule": f"REPLAY [{self._replay_idx}/{len(self._replay_records)}]: {replay_status}",
                        "throttle_max": 0.50,
                        "is_on_track": True,
                        "lat_err_m": 0.0,
                        "d_left_m": 1.2,
                        "d_right_m": 1.2,
                        "lookahead_wp": None,
                    }
                    self._render_gui(cam_frame_bgr, [], lidar_ranges, hit_points, telemetry)
                    continue

                # 2. Dinamik Engelleri, Trafik Işıklarını ve Rakip Araçları Güncelle
                for obs in self.obstacles:
                    try:
                        obs.update(dt, self.track, obstacles=self.obstacles, ego_vehicle=self.vehicle)
                    except TypeError:
                        obs.update(dt, self.track, obstacles=self.obstacles)

                # Beyaz şerit test modunda ([L]) konileri (cls_id=2) sensör ve çarpışma taramasından filtrele
                active_obstacles = [o for o in self.obstacles if not (self.white_line_mode and o.cls_id == 2)]

                # 3. 2B LiDAR Raycasting (270 Işın)
                lidar_ranges, lidar_angles, hit_points = self.lidar.scan(
                    self.vehicle.x,
                    self.vehicle.y,
                    self.vehicle.heading,
                    self.track.wall_segments,
                    active_obstacles,
                    realism=self.realism,
                    rng=self.rng,
                )

                # 4. 3B Perspektif Kamera Render Motoru (640x640)
                cam_frame_bgr, projected_boxes = self.camera_renderer.render(
                    self.vehicle.x,
                    self.vehicle.y,
                    self.vehicle.heading,
                    self.track,
                    active_obstacles,
                    white_line_mode=self.white_line_mode,
                    realism=self.realism,
                    rng=self.rng,
                    speed_mps=self.vehicle.speed,
                    yaw_rate_rps=self.vehicle.yaw_rate_rps,
                    pitch_offset_deg=self.vehicle.camera_pitch_offset_deg,
                    lighting_preset=self.lighting_preset,
                )

                # 5. Çift Kademeli (Cascade) 12/14 Sınıf YOLO11 Çıkarımı (asenkron)
                gt_boxes = None if self.strict_sensor_only else projected_boxes
                detections_fresh = False
                if self._detector_worker.enabled:
                    self._detector_worker.submit((cam_frame_bgr, gt_boxes))
                    detections, _age_sec, seq = self._detector_worker.latest_with_seq()
                    if detections is None and not self._detector_primed:
                        detections = self.yolo_engine.detect(
                            cam_frame_bgr, gt_boxes, pure_onnx=self.pure_onnx
                        )
                        self._detector_primed = True
                        detections_fresh = True
                        self._last_detection_seq = seq
                    elif detections is not None:
                        if seq != self._last_detection_seq:
                            self._last_detection_seq = seq
                            detections_fresh = True
                    elif self._detector_primed:
                        # Çıkarım bayatladı: onaylı temporal track'leri her kare sıfırlamadan bayat tespiti düşür
                        detections = []
                        self._last_fused_objects = []
                    detections = detections or []
                else:
                    detections = self.yolo_engine.detect(
                        cam_frame_bgr, gt_boxes, pure_onnx=self.pure_onnx
                    )
                    detections_fresh = True

                # 6. Kamera-LiDAR Açısal Füzyon (aynı async sonucu tekrar işleyip hit şişirme)
                if detections_fresh or self._last_fused_objects is None:
                    self._last_fused_objects = self.controller.fuse_camera_lidar(detections, lidar_ranges)
                fused_objects = self._last_fused_objects

                # 7. Follow-The-Gap + BEV Beyaz Şerit + Semantik Tabela Kontrolcüsü ve ESP32 16-Bayt Paketi
                telemetry = self.controller.update_controller(
                    dt=dt,
                    vehicle=self.vehicle,
                    lidar_ranges=lidar_ranges,
                    fused_objects=fused_objects,
                    is_autonomous=self.is_autonomous,
                    track=None if self.strict_sensor_only else self.track,
                    obstacles=None if self.strict_sensor_only else active_obstacles,
                    camera_frame_bgr=cam_frame_bgr,
                    white_line_mode=self.white_line_mode,
                    strict_stop_hold=(self.profile_name != "default"),
                    parking_maneuver_enabled=(self.profile_name != "default" and self.has_parking_bay),
                )

                # 8. Ackermann Araç Fiziğini, Duvar ve Engel Çarpışmalarını Sayısal Entegre Et
                self.vehicle.update(dt, self.track, obstacles=active_obstacles)

                # 9. Yarışma Hakemi Adımı
                self._last_ref_state = self.referee.step(
                    dt, self.vehicle, self.track, active_obstacles, telemetry
                )

                if self._telemetry_recorder is not None:
                    self._telemetry_recorder.record(
                        t_sec=self.sim_time,
                        x=self.vehicle.x,
                        y=self.vehicle.y,
                        heading_rad=self.vehicle.heading,
                        speed_mps=self.vehicle.speed,
                        steer_rad=self.vehicle.steer,
                        target_speed_mps=self.vehicle.target_speed,
                        min_front_dist_m=float(telemetry.get("min_front_dist_m", 12.0)),
                        status=str(telemetry.get("active_sign_rule", "OK")),
                    )

                # 10. Tüm Panelleri Çiz ve Ekranı Güncelle
                self._render_gui(cam_frame_bgr, fused_objects, lidar_ranges, hit_points, telemetry)
        finally:
            # Temizlik (Telemetri kaydı ve ESP32 güvenli duruşu dahil)
            if self._telemetry_recorder is not None:
                try:
                    self._telemetry_recorder.close()
                except Exception:
                    pass
            self._detector_worker.stop()
            if self.controller.serial_conn is not None:
                try:
                    self.controller._build_esp32_packet(
                        is_autonomous=False,
                        has_obstacle=False,
                        emergency_brake=True,
                        target_speed=0.0,
                        steer=0.0,
                        min_dist_m=0.0,
                        obs_angle_deg=0.0,
                        sector_mask=0,
                    )
                except Exception:
                    pass
                try:
                    self.controller.serial_conn.close()
                except Exception:
                    pass
                self.serial_connected = False
            pygame.quit()
        return 0

    def _render_gui(self, cam_frame_bgr, fused_objects, lidar_ranges, hit_points, telemetry):
        """Pygame Split-Screen Dashboard arayüzünü çizer."""
        self.screen.fill((16, 18, 24))  # Koyu modern arayüz arka planı

        # =========================================================================
        # 1. SOL PANEL: 640x640 KAMERA GÖRÜNTÜSÜ + CANLI YOLO11n ÇIKARIMI
        # =========================================================================
        cam_vis = cam_frame_bgr.copy()

        # Tespit Edilen Nesne Kutularını ve Füzyon Etiketlerini Çiz
        for obj in fused_objects:
            u1, v1, u2, v2 = obj["bbox"]
            cls_id = obj["cls_id"]
            color = CLASS_COLORS.get(cls_id, (0, 255, 0))

            # Bounding Box
            cv2.rectangle(cam_vis, (u1, v1), (u2, v2), color, 2)

            # Bilgi Rozeti (Sınıf, Güven, Açı, Mesafe)
            badge_text = f"{obj['cls_name']} {int(obj['conf']*100)}% | {obj['dist_m']:.2f}m ({obj['theta_deg']:+.1f}deg)"
            font_scale = 0.45
            thickness = 1
            (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

            badge_y = max(th + 6, v1 - 6)
            cv2.rectangle(cam_vis, (u1, badge_y - th - 4), (u1 + tw + 8, badge_y + 4), (15, 15, 18), -1)
            cv2.rectangle(cam_vis, (u1, badge_y - th - 4), (u1 + tw + 8, badge_y + 4), color, 1)
            cv2.putText(cam_vis, badge_text, (u1 + 4, badge_y - 1), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)

        # Kamera Görüşüne Merkez Nişangah (Crosshair) ve Ufuk Çizgisi Ekle
        cx, cy = self.camera_renderer.cx, self.camera_renderer.cy
        vh = self.camera_renderer.v_horizon
        cv2.line(cam_vis, (int(cx - 15), int(cy)), (int(cx + 15), int(cy)), (180, 180, 180), 1)
        cv2.line(cam_vis, (int(cx), int(cy - 15)), (int(cx), int(cy + 15)), (180, 180, 180), 1)
        cv2.line(cam_vis, (0, vh), (self.camera_renderer.width, vh), (80, 80, 90), 1)

        # BEV Kuşbakışı Beyaz Şerit Takipçisi Küçük Penceresi (Sağ Üst Köşe Inset)
        bev_vis = telemetry.get("bev_vis", None)
        if bev_vis is not None and (self.white_line_mode or telemetry.get("bev_valid", False)):
            inset_w, inset_h = 180, 135
            bev_small = cv2.resize(bev_vis, (inset_w, inset_h), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(bev_small, (0, 0), (inset_w - 1, inset_h - 1), (80, 240, 130), 2)
            cv2.putText(
                bev_small,
                f"BEV IPM: {telemetry.get('bev_mode', '')[:16]}",
                (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (80, 255, 140),
                1,
                cv2.LINE_AA,
            )
            cam_h, cam_w = cam_vis.shape[:2]
            x_end = max(inset_w + 10, cam_w - 10)
            x_start = x_end - inset_w
            if cam_h >= 36 + inset_h and cam_w >= inset_w + 10:
                cam_vis[36 : 36 + inset_h, x_start:x_end] = bev_small

        # Semantik Tabela / Işık Durum Makinesi Bilgi Bandı
        sign_rule_txt = f"KARAR: {telemetry.get('active_sign_rule', 'NORMAL SURUS')} | THROTTLE_MAX={telemetry.get('throttle_max', 0.50):.2f}"
        cv2.rectangle(cam_vis, (12, 568), (628, 596), (22, 26, 40), -1)
        cv2.rectangle(cam_vis, (12, 568), (628, 596), (90, 180, 255), 1)
        cv2.putText(cam_vis, sign_rule_txt[:74], (20, 587), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 220, 255), 1, cv2.LINE_AA)

        # Pist Sınırları ve Şerit Bilgisi HUD Rozeti
        on_track = telemetry.get("is_on_track", True)
        lat_err = telemetry.get("lat_err_m", 0.0)
        d_l = telemetry.get("d_left_m", 1.2)
        d_r = telemetry.get("d_right_m", 1.2)
        bev_badge = "BEV-BEYAZ SERIT" if self.white_line_mode else ("GUVENLI (SERITTE)" if on_track else "SINIRDA")
        track_hud_text = f"PIST: {bev_badge} | Sapma: {lat_err:+.2f}m | Sol: {d_l:.1f}m Sag: {d_r:.1f}m"
        hud_bg = (15, 38, 20) if on_track else (45, 18, 15)
        hud_fg = (90, 240, 130) if on_track else (255, 120, 80)
        cv2.rectangle(cam_vis, (12, 600), (628, 628), hud_bg, -1)
        cv2.rectangle(cam_vis, (12, 600), (628, 628), hud_fg, 1)
        cv2.putText(cam_vis, track_hud_text, (20, 620), cv2.FONT_HERSHEY_SIMPLEX, 0.44, hud_fg, 1, cv2.LINE_AA)

        # BGR'den RGB Pygame Surface'a Dönüştür (önbellekli yüzey)
        cam_rgb = cv2.cvtColor(cam_vis, cv2.COLOR_BGR2RGB)
        cam_transposed = np.transpose(cam_rgb, (1, 0, 2))
        if cam_transposed.shape[:2] == self._cam_surface.get_size():
            pygame.surfarray.blit_array(self._cam_surface, cam_transposed)
            self.screen.blit(self._cam_surface, (16, 16))
        else:
            cam_surface = pygame.surfarray.make_surface(cam_transposed)
            self.screen.blit(cam_surface, (16, 16))

        # Kamera Paneli Çerçevesi ve Başlığı
        pygame.draw.rect(self.screen, (60, 68, 85), (16, 16, 640, 640), 2)
        cls_tag = "+Stage2Cls" if getattr(self.yolo_engine, "has_stage2_cls", False) else ""
        model_status_str = (
            f"MODEL: [Cascade {len(self.yolo_engine.stage1_names)}c{cls_tag}: {os.path.basename(self.yolo_engine.model_path)}]"
            if self.yolo_engine.is_real_model
            else "MODEL: [SENTETIK/FALLBACK DEDEKTOR]"
        )
        status_color = (80, 240, 120) if self.yolo_engine.is_real_model else (240, 190, 40)
        lbl_cam = self.font_med.render(f"CANLI KAMERA (640x640) | {model_status_str}", True, status_color)
        self.screen.blit(lbl_cam, (22, 22))

        # =========================================================================
        # 2. SAĞ PANEL: 2B KUŞBAKIŞI PİST + 2B LİDAR + FOLLOW-THE-GAP YÖRÜNGESİ
        # =========================================================================
        map_rect = pygame.Rect(self.map_x, self.map_y, self.map_w, self.map_h)
        map_key = (id(self.track), round(self.scale, 6), round(self.origin_x, 3), round(self.origin_y, 3))
        if self._cached_map_bg is None or self._cached_map_key != map_key:
            bg = pygame.Surface((self.map_w, self.map_h))
            bg.fill((22, 26, 35))
            off_x, off_y = -self.map_x, -self.map_y
            for (x1, y1), (x2, y2) in self.track.outer_walls:
                sx1, sy1 = self.world_to_screen(x1, y1)
                sx2, sy2 = self.world_to_screen(x2, y2)
                pygame.draw.line(bg, (160, 170, 190), (sx1 + off_x, sy1 + off_y), (sx2 + off_x, sy2 + off_y), 3)
            for (x1, y1), (x2, y2) in self.track.inner_walls:
                sx1, sy1 = self.world_to_screen(x1, y1)
                sx2, sy2 = self.world_to_screen(x2, y2)
                pygame.draw.line(bg, (160, 170, 190), (sx1 + off_x, sy1 + off_y), (sx2 + off_x, sy2 + off_y), 3)
            cl_pts = [(pt[0] + off_x, pt[1] + off_y) for pt in (self.world_to_screen(px, py) for px, py in self.track.centerline)]
            if len(cl_pts) > 2:
                pygame.draw.lines(bg, (60, 70, 90), True, cl_pts, 1)
            (sl_x1, sl_y1), (sl_x2, sl_y2) = self.track.start_line
            p1 = self.world_to_screen(sl_x1, sl_y1)
            p2 = self.world_to_screen(sl_x2, sl_y2)
            pygame.draw.line(bg, (240, 240, 240), (p1[0] + off_x, p1[1] + off_y), (p2[0] + off_x, p2[1] + off_y), 3)
            self._cached_map_bg = bg
            self._cached_map_key = map_key

        self.screen.blit(self._cached_map_bg, (self.map_x, self.map_y))

        # 2B LiDAR Işınları ve Çarpışma Noktalarını Çiz (L Tuşu ile Aç/Kapat)
        car_sx, car_sy = self.world_to_screen(self.vehicle.x, self.vehicle.y)
        if self.draw_lidar_rays:
            self._lidar_surf.fill((0, 0, 0, 0))
            # Her 3 ışında bir çiz (görsel netlik ve yüksek FPS için)
            for i in range(0, len(hit_points), 3):
                hx, hy = hit_points[i]
                hsx, hsy = self.world_to_screen(hx, hy)
                pygame.draw.line(self._lidar_surf, (30, 200, 240, 40), (car_sx, car_sy), (hsx, hsy), 1)
                pygame.draw.circle(self._lidar_surf, (240, 70, 70, 180), (hsx, hsy), 2)
            self.screen.blit(self._lidar_surf, (0, 0))

        # FTG Hedef Boşluk Açısı Yönelme Oku (Follow-The-Gap Target Vector)
        if self.is_autonomous and not self.vehicle.emergency_brake:
            target_angle = self.vehicle.heading + self.vehicle.target_steer
            target_len = 2.8  # metre
            ftg_x = self.vehicle.x + target_len * math.cos(target_angle)
            ftg_y = self.vehicle.y + target_len * math.sin(target_angle)
            ftg_sx, ftg_sy = self.world_to_screen(ftg_x, ftg_y)
            pygame.draw.line(self.screen, (40, 255, 140), (car_sx, car_sy), (ftg_sx, ftg_sy), 3)
            pygame.draw.circle(self.screen, (40, 255, 140), (ftg_sx, ftg_sy), 5)

        # Pist Merkez Çizgisi Hedef Takip Waypoint'i (Hedef Nişangah)
        if self.is_autonomous and telemetry.get("lookahead_wp") is not None:
            lwp_x, lwp_y = telemetry["lookahead_wp"]
            lw_sx, lw_sy = self.world_to_screen(lwp_x, lwp_y)
            pygame.draw.circle(self.screen, (255, 215, 0), (lw_sx, lw_sy), 7, 2)
            pygame.draw.circle(self.screen, (255, 215, 0), (lw_sx, lw_sy), 2)

        # Pist Üzerindeki Engelleri ve Spesifik Tabelaları Çiz
        for obs in self.obstacles:
            if self.white_line_mode and obs.cls_id == 2:
                continue
            osx, osy = self.world_to_screen(obs.x, obs.y)
            r_px = max(4, int(obs.radius * self.scale))
            bgr_col = CLASS_COLORS.get(obs.cls_id, (200, 200, 200))
            rgb_col = (bgr_col[2], bgr_col[1], bgr_col[0])

            if obs.cls_id == 0:  # Rakip RC Araç
                pygame.draw.circle(self.screen, rgb_col, (osx, osy), r_px + 2)
                arrow_x = int(osx + (r_px + 6) * math.cos(obs.heading))
                arrow_y = int(osy - (r_px + 6) * math.sin(obs.heading))
                pygame.draw.line(self.screen, (255, 255, 255), (osx, osy), (arrow_x, arrow_y), 2)
            elif obs.cls_id == 1:  # Kutu Engel
                rect = pygame.Rect(osx - r_px, osy - r_px, 2 * r_px, 2 * r_px)
                pygame.draw.rect(self.screen, rgb_col, rect)
                pygame.draw.rect(self.screen, (40, 40, 40), rect, 1)
            elif obs.cls_id == 2:  # Koni
                pygame.draw.circle(self.screen, rgb_col, (osx, osy), r_px)
                pygame.draw.circle(self.screen, (255, 255, 255), (osx, osy), max(2, r_px // 2))
            elif obs.cls_id == 3:  # Yaya
                pygame.draw.circle(self.screen, rgb_col, (osx, osy), r_px)
                pygame.draw.circle(self.screen, (20, 20, 20), (osx, osy), r_px, 1)
            elif obs.cls_id in (11, 14, 15, 16):  # Trafik Işığı
                pygame.draw.rect(self.screen, (25, 25, 30), (osx - 6, osy - 9, 12, 18), border_radius=2)
                pygame.draw.circle(self.screen, rgb_col, (osx, osy), 5)
            else:  # Spesifik Trafik Levhaları & Zebra Geçidi (4..10, 12, 13)
                pygame.draw.circle(self.screen, rgb_col, (osx, osy), r_px + 1)
                pygame.draw.circle(self.screen, (255, 255, 255), (osx, osy), r_px + 1, 1)

        # 1:10 Ölçekli Kendi RC Aracımızı Çiz (Ackermann Şasi + Tekerlekler)
        self._render_vehicle_2d(car_sx, car_sy)

        # Harita Çerçevesi ve Başlığı
        pygame.draw.rect(self.screen, (60, 68, 85), map_rect, 2)
        map_mode_tag = "DUBASIZ BEYAZ SERIT MODU [L]" if self.white_line_mode else "2B LIDAR (270° FOV) & FTG + BEV"
        lbl_map = self.font_med.render(f"2B KUŞBAKIŞI PİST (28.5m x 11m) | {map_mode_tag}", True, (210, 220, 235))
        self.screen.blit(lbl_map, (self.map_x + 10, self.map_y + 10))

        # Fare İmleci Seçili Nesne Bilgisi
        mx, my = pygame.mouse.get_pos()
        if (self.map_x <= mx <= self.map_x + self.map_w) and (self.map_y <= my <= self.map_y + self.map_h):
            sel_name = TARGET_CLASSES.get(self.selected_tool_cls, "")
            cursor_lbl = self.font_small.render(f"Sol Tık: [{sel_name}] Ekle | Sağ Tık: Sil", True, (255, 220, 100))
            self.screen.blit(cursor_lbl, (mx + 12, my - 16))

        # =========================================================================
        # 3. ALT TELEMETRİ VE ESP32 UART MONİTÖR PANELİ
        # =========================================================================
        panel_y = 668
        panel_h = 160
        panel_rect = pygame.Rect(16, panel_y, self.screen_w - 32, panel_h)
        pygame.draw.rect(self.screen, (20, 24, 32), panel_rect)
        pygame.draw.rect(self.screen, (60, 68, 85), panel_rect, 2)

        # SÜTUN 1: Araç Hız, Direksiyon ve TTC Göstergeleri
        x_col1 = 30
        mode_str = "OTONOM (AI + FTG)" if self.is_autonomous else "MANUEL (WASD)"
        mode_col = (60, 230, 120) if self.is_autonomous else (80, 200, 255)
        self.screen.blit(self.font_large.render(f"MOD: {mode_str}", True, mode_col), (x_col1, panel_y + 12))

        # Hız Çubuğu
        spd_text = f"Hız: {telemetry['speed_ms']:4.1f} m/s ({telemetry['speed_kmh']:4.1f} km/h) | Hedef: {telemetry['target_speed_ms']:4.1f} m/s"
        self.screen.blit(self.font_med.render(spd_text, True, (220, 225, 235)), (x_col1, panel_y + 38))
        spd_ratio = max(0.0, min(1.0, abs(telemetry['speed_ms']) / self.vehicle.max_speed))
        pygame.draw.rect(self.screen, (40, 45, 55), (x_col1, panel_y + 58, 260, 10))
        pygame.draw.rect(self.screen, (50, 170, 255), (x_col1, panel_y + 58, int(260 * spd_ratio), 10))

        # Direksiyon Çubuğu
        steer_text = f"Direksiyon: {telemetry['steer_deg']:+5.1f}° ({telemetry['steer_mrad']:+5d} mrad)"
        self.screen.blit(self.font_med.render(steer_text, True, (220, 225, 235)), (x_col1, panel_y + 74))
        pygame.draw.rect(self.screen, (40, 45, 55), (x_col1, panel_y + 94, 260, 10))
        steer_offset = int((self.vehicle.steer / self.vehicle.max_steer) * 130)
        steer_bar_x = x_col1 + 130 + (0 if steer_offset >= 0 else steer_offset)
        pygame.draw.rect(self.screen, (255, 180, 50), (steer_bar_x, panel_y + 94, abs(steer_offset), 10))
        pygame.draw.line(self.screen, (200, 200, 200), (x_col1 + 130, panel_y + 92), (x_col1 + 130, panel_y + 106), 2)

        # FPS ve Sim Süresi
        self.screen.blit(self.font_small.render(f"FPS: {self.fps:4.1f} | Sim: {self.sim_time:5.1f}s", True, (140, 150, 165)), (x_col1, panel_y + 115))

        # SÜTUN 2: TTC ve Güvenlik Refleks Durumu
        x_col2 = 340
        ttc = telemetry["ttc_sec"]
        ttc_col = (60, 230, 100) if ttc > 1.2 else ((240, 200, 50) if ttc >= 0.35 else (255, 50, 50))

        self.screen.blit(self.font_med.render("GÜVENLİK SİSTEMİ & TTC REFLEKS:", True, (200, 210, 225)), (x_col2, panel_y + 12))
        self.screen.blit(self.font_large.render(f"TTC: {ttc:4.2f} sn", True, ttc_col), (x_col2, panel_y + 36))
        self.screen.blit(self.font_med.render(f"Ön Engel: {telemetry['min_front_dist_m']:4.2f} m", True, (200, 210, 225)), (x_col2, panel_y + 64))

        if telemetry["emergency_brake"]:
            blink = int(time.time() * 4) % 2 == 0
            if blink:
                pygame.draw.rect(self.screen, (220, 30, 30), (x_col2, panel_y + 90, 230, 26))
                self.screen.blit(self.font_med.render("ACİL FREN DEVREDE!", True, (255, 255, 255)), (x_col2 + 10, panel_y + 94))
        elif telemetry["is_stopped"]:
            pygame.draw.rect(self.screen, (220, 140, 30), (x_col2, panel_y + 90, 230, 26))
            self.screen.blit(self.font_med.render("LEVHA/YAYA DURUŞU (3sn)", True, (255, 255, 255)), (x_col2 + 10, panel_y + 94))
        elif telemetry.get("is_approaching_curve", False):
            pygame.draw.rect(self.screen, (40, 90, 140), (x_col2, panel_y + 90, 230, 26))
            self.screen.blit(self.font_med.render("VİRAJ YAVAŞLAMASI", True, (140, 220, 255)), (x_col2 + 10, panel_y + 94))
        else:
            pygame.draw.rect(self.screen, (30, 80, 50), (x_col2, panel_y + 90, 230, 26))
            self.screen.blit(self.font_med.render("PİST İÇİNDE (GÜVENLİ)", True, (100, 255, 140)), (x_col2 + 10, panel_y + 94))

        # SÜTUN 3: 16 Sektörlük Koridor Maskesi (Bar Radar Grafiği)
        x_col3 = 610
        self.screen.blit(self.font_med.render("16 SEKTÖR AÇIK/KAPALI KORİDOR RADARI (180°):", True, (200, 210, 225)), (x_col3, panel_y + 12))
        mask_val = telemetry["sector_free_mask"]
        self.screen.blit(self.font_small.render(f"Mask: 0x{mask_val:04X} (Bit=1: Açık, Bit=0: Engel)", True, (150, 160, 180)), (x_col3, panel_y + 32))

        # 16 Adet Sektör Çubuğu Çiz
        bar_w = 14
        bar_gap = 3
        for s in range(16):
            bx = x_col3 + s * (bar_w + bar_gap)
            is_free = (mask_val & (1 << s)) != 0
            b_col = (50, 220, 100) if is_free else (240, 50, 50)
            pygame.draw.rect(self.screen, b_col, (bx, panel_y + 54, bar_w, 24))
            pygame.draw.rect(self.screen, (20, 20, 20), (bx, panel_y + 54, bar_w, 24), 1)
            # Sektör numarası
            num_surf = self.font_small.render(f"{s}", True, (220, 220, 220))
            self.screen.blit(num_surf, (bx + 1, panel_y + 82))

        self.screen.blit(self.font_small.render("[-90° Sağ] ------------------ [0°] ------------------ [+90° Sol]", True, (130, 140, 160)), (x_col3, panel_y + 102))

        # SÜTUN 4: Canlı ESP32 16-Bayt UART HEX Monitörü
        x_col4 = 920
        self.serial_connected = bool(
            self.controller.serial_conn is not None
            and getattr(self.controller.serial_conn, "is_open", True)
        )
        if self.serial_connected:
            serial_status = f"ESP32 BAGLI: {self.controller.serial_port}"
            port_col = (60, 240, 140)
        elif getattr(self, "serial_error", None):
            serial_status = f"ESP32 HATA: {self.serial_error}"
            port_col = (255, 95, 95)
        else:
            serial_status = "ESP32: SIMULASYON MODU"
            port_col = (255, 190, 40)
        self.screen.blit(self.font_med.render(f"CANLI UART MONİTÖRÜ (16-Bayt İkili Paket) | {serial_status}", True, port_col), (x_col4, panel_y + 12))

        # HEX Dökümü
        hex_box = pygame.Rect(x_col4, panel_y + 36, 560, 32)
        pygame.draw.rect(self.screen, (10, 12, 16), hex_box)
        pygame.draw.rect(self.screen, (50, 60, 75), hex_box, 1)
        hex_surf = self.font_large.render(telemetry["uart_hex"], True, (80, 230, 255))
        self.screen.blit(hex_surf, (x_col4 + 8, panel_y + 41))

        # Protokol Çözümlemesi
        p_info = f"Header:AA55 | Seq:{self.controller.seq_id:3d} | Spd:{telemetry['speed_ms']*1000:+5.0f}mm/s | Steer:{telemetry['steer_mrad']:+5d}mrad"
        self.screen.blit(self.font_small.render(p_info, True, (160, 175, 195)), (x_col4, panel_y + 74))

        # Kontrol Kısayolları Bilgi Şeridi
        shortcuts = "[SPACE]:Oto/Man | [L]:BEV | [C]:Profil | [N]:Işık | [1..0]:Engel | [V]:LiDAR | [R]:Sıfırla"
        self.screen.blit(self.font_small.render(shortcuts, True, (240, 220, 120)), (x_col4, panel_y + 102))

        # Yarışma Puan / Derece / Tur / Sektör / Ceza / Bayrak Şeridi
        ref_state = getattr(self, "_last_ref_state", None) or self.referee.get_hud_state()
        penalties = sum(self.referee.violation_counts.values())
        comp_bg = (45, 18, 22) if ref_state.get("disqualified") else (16, 28, 42)
        comp_fg = (255, 100, 100) if ref_state.get("disqualified") else (120, 235, 185)
        comp_rect = pygame.Rect(24, panel_y + 130, self.screen_w - 48, 24)
        pygame.draw.rect(self.screen, comp_bg, comp_rect)
        pygame.draw.rect(self.screen, (55, 80, 110), comp_rect, 1)
        dq_tag = " | [DQ]" if ref_state.get("disqualified") else ""
        comp_text = (
            f"PROFIL: {self.profile_name} ({self.realism_mode}) | ISIK: {self.lighting_preset} | "
            f"PUAN: {ref_state.get('score', 100.0):.1f} ({ref_state.get('grade', 'A')}) | "
            f"TUR: {ref_state.get('laps_completed', 0)} | SEKTOR: S{int(ref_state.get('current_sector', 0)) + 1}/4 | "
            f"CEZA: {penalties} | BAYRAK: {ref_state.get('flags', 0)}/{ref_state.get('max_flags_dq', 3)}{dq_tag}"
        )
        self.screen.blit(self.font_small.render(comp_text, True, comp_fg), (32, panel_y + 135))

        pygame.display.flip()

    def _render_vehicle_2d(self, car_sx, car_sy):
        """2B Haritada aracı Ackermann direksiyon tekerlekleriyle birlikte çizer (önbellekli sprite)."""
        c_len = max(12, int(self.vehicle.length * self.scale))
        c_wid = max(8, int(self.vehicle.width * self.scale))
        wheel_len = max(6, int(0.12 * self.scale))
        wheel_wid = max(3, int(0.05 * self.scale))

        body_key = (c_len, c_wid)
        base_car_surf = self._car_body_cache.get(body_key)
        if base_car_surf is None:
            base_car_surf = pygame.Surface((c_len + 16, c_wid + 16), pygame.SRCALPHA)
            center_x = (c_len + 16) // 2
            center_y = (c_wid + 16) // 2
            body_rect = pygame.Rect(center_x - c_len // 2, center_y - c_wid // 2, c_len, c_wid)
            pygame.draw.rect(base_car_surf, (20, 140, 255), body_rect, border_radius=3)
            pygame.draw.rect(base_car_surf, (255, 255, 255), body_rect, 1, border_radius=3)
            pygame.draw.circle(base_car_surf, (255, 240, 100), (center_x + c_len // 2 - 1, center_y - c_wid // 3), 2)
            pygame.draw.circle(base_car_surf, (255, 240, 100), (center_x + c_len // 2 - 1, center_y + c_wid // 3), 2)
            self._car_body_cache[body_key] = base_car_surf

        car_surf = base_car_surf.copy()
        center_x = (c_len + 16) // 2
        center_y = (c_wid + 16) // 2
        steer_deg_int = int(round(math.degrees(self.vehicle.steer)))

        def _get_wheel_sprite(angle_deg_int: int):
            w_key = (wheel_len, wheel_wid, angle_deg_int)
            cached = self._wheel_rot_cache.get(w_key)
            if cached is not None:
                return cached
            w_surf = pygame.Surface((wheel_len + 4, wheel_wid + 4), pygame.SRCALPHA)
            pygame.draw.rect(w_surf, (30, 30, 30), (2, 2, wheel_len, wheel_wid))
            rot_w = w_surf if angle_deg_int == 0 else pygame.transform.rotate(w_surf, angle_deg_int)
            if len(self._wheel_rot_cache) > 256:
                self._wheel_rot_cache.clear()
            self._wheel_rot_cache[w_key] = rot_w
            return rot_w

        front_wheel = _get_wheel_sprite(steer_deg_int)
        rear_wheel = _get_wheel_sprite(0)
        car_surf.blit(front_wheel, front_wheel.get_rect(center=(center_x + c_len // 2 - 4, center_y - c_wid // 2)))
        car_surf.blit(front_wheel, front_wheel.get_rect(center=(center_x + c_len // 2 - 4, center_y + c_wid // 2)))
        car_surf.blit(rear_wheel, rear_wheel.get_rect(center=(center_x - c_len // 2 + 4, center_y - c_wid // 2)))
        car_surf.blit(rear_wheel, rear_wheel.get_rect(center=(center_x - c_len // 2 + 4, center_y + c_wid // 2)))

        # Şasiyi Araç Yaw Açısına Göre Döndür
        heading_deg = math.degrees(self.vehicle.heading)
        rotated_car = pygame.transform.rotate(car_surf, heading_deg)
        self.screen.blit(rotated_car, rotated_car.get_rect(center=(car_sx, car_sy)))


def main(argv=None):
    configure_windows_console_utf8()
    parser = argparse.ArgumentParser(description="1:10 Otonom RC Araç Yarış ve Sensör Füzyonu Simülatörü")
    cfg = load_config()
    parser.add_argument("--model", type=str, default=cfg["models"]["detector"], help="1. Kademe YOLO11 model dosya yolu (.onnx veya .pt)")
    parser.add_argument("--conf", type=float, default=cfg["models"]["confidence_threshold"], help="YOLO güven eşiği (0.0 - 1.0)")
    parser.add_argument("--serial-port", type=str, default=None, help="ESP32 seri portu (ör. /dev/ttyUSB0 veya COM3)")
    parser.add_argument(
        "--profile",
        choices=("default", "bfmc_smart_city", "roboracer_f1tenth", "carolo_cup"),
        default="bfmc_smart_city",
        help="Yarışma profili",
    )
    parser.add_argument(
        "--realism",
        choices=("realistic", "ideal"),
        default="realistic",
        help="Fizik ve sensör gerçekçilik modu",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministik rastgelelik tohumu")
    parser.add_argument("--pure-onnx", action="store_true", help="Canlı simülasyonda GT yedeklemesini kapat")
    parser.add_argument(
        "--strict-sensor-only",
        action="store_true",
        help="Saf sensör modu: harita/engel oracle'ını kapat ve pure-onnx çıkarımı zorla",
    )
    parser.add_argument("--smoke-steps", type=int, default=0, help=">0 ise N sabit adımlık duman testi çalıştırıp çık")
    parser.add_argument("--record-telemetry", type=str, default=None, help="JSONL telemetri kayıt dosya yolu")
    parser.add_argument("--replay-telemetry", type=str, default=None, help="JSONL telemetri tekrar oynatma dosya yolu")
    args = parser.parse_args(argv)

    app = SimulatorApp(
        model_path=args.model,
        conf_thresh=args.conf,
        serial_port=args.serial_port,
        profile=args.profile,
        realism_mode=args.realism,
        seed=args.seed,
        pure_onnx=args.pure_onnx,
        smoke_steps=args.smoke_steps,
        strict_sensor_only=args.strict_sensor_only,
        record_telemetry_path=args.record_telemetry,
        replay_telemetry_path=args.replay_telemetry,
    )
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
