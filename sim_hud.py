"""
OpenCV tabanlı canlı telemetri/HUD penceresi.

Kamera üzerindeki 14 sınıflı tespit kutularını, BEV şerit eğrilerini,
LiDAR koridorunu, 16-sektör koridor radarını, hız/direksiyon sparkline'ını,
aktif durum makinesi modunu, FPS ve gecikmeyi tek pencerede birleştirir.
DonkeyCar TCP 9091 ve AutoDRIVE Socket.IO 4567 köprüleri tarafından ortak kullanılır.
"""

from collections import deque
import math
import os
import sys

import cv2
import numpy as np

from core_racing_brain import ControlOutput
from fusion_and_controller import CLASS_COLORS


def _ascii(text):
    translation = str.maketrans(
        {
            "ç": "c", "Ç": "C", "ğ": "g", "Ğ": "G", "ı": "i", "İ": "I",
            "ö": "o", "Ö": "O", "ş": "s", "Ş": "S", "ü": "u", "Ü": "U",
        }
    )
    return str(text).translate(translation).encode("ascii", errors="ignore").decode("ascii")


def _letterbox(image, width, height, fill=(24, 28, 38)):
    canvas = np.full((height, width, 3), fill, dtype=np.uint8)
    if image is None or image.size == 0:
        return canvas
    src_h, src_w = image.shape[:2]
    scale = min(width / float(src_w), height / float(src_h))
    new_w = max(1, int(src_w * scale))
    new_h = max(1, int(src_h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    x0 = (width - new_w) // 2
    y0 = (height - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


class OpenCVHUD:
    """DonkeyCar ve AutoDRIVE için ortak canlı OpenCV telemetri paneli."""

    def __init__(self, enabled=True, window_name="RC Autonomous Racing HUD", width=1280, height=720):
        self.window_name = window_name
        self.width = max(640, int(width))
        self.height = max(480, int(height))
        self.enabled = bool(enabled) and self._display_available()
        self._window_created = False
        self._closed = False
        self._lidar_trig_cache = {}
        self._sparkline_history = deque(maxlen=120)
        self._layout = self._compute_layout(self.width, self.height)
        self._bg_canvas = self._build_static_background()
        if enabled and not self.enabled:
            print("[HUD] Görüntü ortamı bulunamadı; OpenCV HUD devre dışı.")

    @staticmethod
    def _display_available():
        return bool(
            os.environ.get("DISPLAY")
            or os.environ.get("WAYLAND_DISPLAY")
            or sys.platform in ("win32", "darwin")
        )

    @staticmethod
    def _compute_layout(width: int, height: int) -> dict:
        sx = width / 1280.0
        sy = height / 720.0
        top_h = max(32, int(round(42 * sy)))
        gap = max(4, int(round(6 * min(sx, sy))))

        cam_w = max(320, int(round(640 * sx)))
        cam_h = max(240, int(round(480 * sy)))
        cam_x, cam_y = 0, top_h + 1

        right_x = cam_w + gap
        right_total_w = max(260, width - right_x - gap)
        half_w = max(120, (right_total_w - gap) // 2)
        top_panel_h = max(180, int(round(300 * sy)))
        top_panel_y = top_h + gap

        lidar_rect = (right_x, top_panel_y, half_w, top_panel_h)
        bev_rect = (right_x + half_w + gap, top_panel_y, right_total_w - half_w - gap, top_panel_h)

        tel_y = top_panel_y + top_panel_h + gap
        tel_h = max(140, height - tel_y - gap)
        tel_rect = (right_x, tel_y, right_total_w, tel_h)

        bot_left_y = cam_y + cam_h + gap
        bot_left_h = max(80, height - bot_left_y - gap)
        bot_left_rect = (gap, bot_left_y, cam_w - 2 * gap, bot_left_h)

        return {
            "sx": sx,
            "sy": sy,
            "top_h": top_h,
            "gap": gap,
            "cam": (cam_x, cam_y, cam_w, cam_h),
            "lidar": lidar_rect,
            "bev": bev_rect,
            "tel": tel_rect,
            "bot_left": bot_left_rect,
        }

    def _build_static_background(self) -> np.ndarray:
        canvas = np.full((self.height, self.width, 3), (15, 19, 28), dtype=np.uint8)
        lay = self._layout
        top_h = lay["top_h"]
        cv2.rectangle(canvas, (0, 0), (self.width, top_h), (9, 13, 22), -1)
        cv2.line(canvas, (0, top_h), (self.width, top_h), (42, 56, 78), 1)

        # LiDAR static background & range rings
        lx, ly, lw, lh = lay["lidar"]
        l_panel = canvas[ly : ly + lh, lx : lx + lw]
        l_panel[:] = (12, 16, 24)
        cv2.rectangle(l_panel, (0, 0), (lw - 1, lh - 1), (48, 64, 88), 1)
        cv2.putText(l_panel, "LIDAR KORIDORU", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 200, 70), 1, cv2.LINE_AA)
        cx, cy = lw // 2, lh - max(18, int(28 * lay["sy"]))
        max_r_px = max(40, min(lw, lh) - max(36, int(58 * min(lay["sx"], lay["sy"]))))
        for ring_m in (2, 4, 6, 8, 10):
            radius = int((ring_m / 10.0) * max_r_px)
            cv2.circle(l_panel, (cx, cy), radius, (40, 52, 70), 1, cv2.LINE_AA)

        # BEV static panel
        bx, by, bw, bh = lay["bev"]
        b_panel = canvas[by : by + bh, bx : bx + bw]
        b_panel[:] = (12, 16, 24)
        cv2.rectangle(b_panel, (0, 0), (bw - 1, bh - 1), (48, 64, 88), 1)
        cv2.putText(b_panel, "BEV SERIT / IPM", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 200, 70), 1, cv2.LINE_AA)

        # Telemetry static panel
        tx, ty, tw, th = lay["tel"]
        t_panel = canvas[ty : ty + th, tx : tx + tw]
        t_panel[:] = (12, 16, 24)
        cv2.rectangle(t_panel, (0, 0), (tw - 1, th - 1), (48, 64, 88), 1)

        # Bottom-left 16-sector corridor + sparkline panel
        blx, bly, blw, blh = lay["bot_left"]
        bl_panel = canvas[bly : bly + blh, blx : blx + blw]
        bl_panel[:] = (12, 16, 24)
        cv2.rectangle(bl_panel, (0, 0), (blw - 1, blh - 1), (48, 64, 88), 1)

        return canvas

    def _get_lidar_trig(self, n: int, fov_deg: float):
        key = (int(n), round(float(fov_deg), 3))
        cached = self._lidar_trig_cache.get(key)
        if cached is not None:
            return cached
        half_fov = math.radians(float(fov_deg)) * 0.5
        angles = np.linspace(-half_fov, half_fov, n, dtype=np.float32)
        cos_a = np.cos(angles).astype(np.float32)
        sin_a = np.sin(angles).astype(np.float32)
        self._lidar_trig_cache[key] = (angles, cos_a, sin_a)
        return angles, cos_a, sin_a

    def _ensure_window(self):
        if self._window_created:
            return
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.width, self.height)
        self._window_created = True

    def compose_frame(
        self,
        frame_bgr,
        ctrl: ControlOutput,
        mode_name,
        speed_mps,
        infer_ms,
        fps=0.0,
        lidar_ranges=None,
        bev_info=None,
        cte_m=0.0,
        lidar_fov_deg=270.0,
    ) -> np.ndarray:
        """(self.height, self.width) BGR HUD tuvalini pencere gerektirmeden offscreen olarak oluşturur."""
        self._sparkline_history.append(
            (float(speed_mps), float(ctrl.target_speed_mps), float(ctrl.steering_rad))
        )
        canvas = self._bg_canvas.copy()
        self._draw_top_bar(canvas, mode_name, speed_mps, infer_ms, fps, ctrl)
        self._draw_camera(canvas, frame_bgr, ctrl)
        self._draw_lidar(canvas, lidar_ranges, ctrl, lidar_fov_deg)
        self._draw_bev(canvas, bev_info, ctrl)
        self._draw_telemetry(canvas, ctrl, speed_mps, cte_m, fps)
        self._draw_corridor_and_sparkline(canvas, lidar_ranges, lidar_fov_deg, ctrl)
        return canvas

    def render(
        self,
        frame_bgr,
        ctrl: ControlOutput,
        mode_name,
        speed_mps,
        infer_ms,
        fps=0.0,
        lidar_ranges=None,
        bev_info=None,
        cte_m=0.0,
        lidar_fov_deg=270.0,
    ):
        if not self.enabled or self._closed:
            return True

        try:
            self._ensure_window()
            canvas = self.compose_frame(
                frame_bgr=frame_bgr,
                ctrl=ctrl,
                mode_name=mode_name,
                speed_mps=speed_mps,
                infer_ms=infer_ms,
                fps=fps,
                lidar_ranges=lidar_ranges,
                bev_info=bev_info,
                cte_m=cte_m,
                lidar_fov_deg=lidar_fov_deg,
            )
            cv2.imshow(self.window_name, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                return False
            try:
                if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    return False
            except cv2.error:
                return False
        except cv2.error as exc:
            print(f"[HUD] OpenCV penceresi kullanılamıyor: {exc}")
            self.enabled = False
        return True

    def _draw_top_bar(self, canvas, mode_name, speed_mps, infer_ms, fps, ctrl):
        top_h = self._layout["top_h"]
        fscale = max(0.42, min(0.75, 0.62 * min(self._layout["sx"], self._layout["sy"])))
        color = (80, 220, 150) if not ctrl.emergency_brake else (70, 80, 255)
        y_text = int(round(top_h * 0.67))
        cv2.putText(
            canvas,
            f"{_ascii(mode_name).upper()} | {speed_mps:.2f} m/s | YOLO {infer_ms:.1f} ms | FPS {fps:.1f}",
            (12, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            fscale,
            color,
            1,
            cv2.LINE_AA,
        )
        state = "ACIL FREN" if ctrl.emergency_brake else ("KURTARMA" if ctrl.in_recovery else "OTONOM")
        cv2.putText(
            canvas,
            f"MOD: {state}",
            (max(12, self.width - int(230 * self._layout["sx"])), y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            fscale,
            (255, 190, 60) if not ctrl.emergency_brake else (80, 80, 255),
            1,
            cv2.LINE_AA,
        )

    def _draw_camera(self, canvas, frame_bgr, ctrl):
        x0, y0, width, height = self._layout["cam"]
        cam = _letterbox(frame_bgr, width, height)
        cv2.rectangle(canvas, (x0, y0), (x0 + width - 1, y0 + height - 1), (40, 54, 74), 1)

        if frame_bgr is not None and frame_bgr.size > 0:
            src_h, src_w = frame_bgr.shape[:2]
            scale = min(width / float(src_w), height / float(src_h))
            new_w = int(src_w * scale)
            new_h = int(src_h * scale)
            off_x = (width - new_w) // 2
            off_y = (height - new_h) // 2
        else:
            scale, off_x, off_y = 1.0, 0, 0

        for det in ctrl.detections:
            x1 = int(det.x1 * scale) + off_x
            y1 = int(det.y1 * scale) + off_y
            x2 = int(det.x2 * scale) + off_x
            y2 = int(det.y2 * scale) + off_y
            color = CLASS_COLORS.get(det.cls_id, (40, 220, 255))
            cv2.rectangle(cam, (x1, y1), (x2, y2), color, 2)
            label = f"{_ascii(det.cls_name)} {int(det.conf * 100)}% {det.est_dist_m:.1f}m"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            bx1 = max(0, min(width - tw - 10, x1))
            by2 = max(th + 8, y1)
            by1 = max(0, by2 - th - 8)
            bx2 = min(width - 1, bx1 + tw + 8)
            cv2.rectangle(cam, (bx1, by1), (bx2, by2), color, -1)
            cv2.putText(
                cam,
                label,
                (bx1 + 4, by2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (8, 12, 18),
                1,
                cv2.LINE_AA,
            )

        cv2.rectangle(cam, (0, 0), (width, 28), (8, 12, 20), -1)
        cv2.putText(
            cam,
            "KAMERA + 14 SINIF CASCADE YOLO + 2. KADEME SINIFLANDIRICI",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (90, 230, 160),
            1,
            cv2.LINE_AA,
        )
        canvas[y0 : y0 + height, x0 : x0 + width] = cam

    def _draw_lidar(self, canvas, lidar_ranges, ctrl, fov_deg):
        x0, y0, width, height = self._layout["lidar"]
        panel = canvas[y0 : y0 + height, x0 : x0 + width]

        cx, cy = width // 2, height - max(18, int(28 * self._layout["sy"]))
        max_r_px = max(40, min(width, height) - max(36, int(58 * min(self._layout["sx"], self._layout["sy"]))))

        if lidar_ranges is not None and len(lidar_ranges) >= 10:
            arr = np.asarray(lidar_ranges, dtype=np.float32)
            n = int(arr.shape[0])
            _angles, cos_a, sin_a = self._get_lidar_trig(n, fov_deg)
            valid = np.isfinite(arr)
            if np.any(valid):
                d = np.clip(arr[valid], 0.05, 10.0)
                scale_px = (d / 10.0) * float(max_r_px)
                px = np.rint(cx - sin_a[valid] * scale_px).astype(np.int32)
                py = np.rint(cy - cos_a[valid] * scale_px).astype(np.int32)
                px = np.clip(px, 1, width - 2)
                py = np.clip(py, 1, height - 2)

                # Vectorized ray segments + corridor contour via cv2.polylines
                n_pts = int(px.shape[0])
                segs = np.empty((n_pts, 2, 2), dtype=np.int32)
                segs[:, 0, 0] = cx
                segs[:, 0, 1] = cy
                segs[:, 1, 0] = px
                segs[:, 1, 1] = py
                cv2.polylines(panel, list(segs), False, (28, 58, 46), 1)

                contour = np.column_stack((px, py)).reshape(-1, 1, 2)
                cv2.polylines(panel, [contour], False, (60, 190, 100), 2, cv2.LINE_AA)

                danger_mask = d < 1.6
                if np.any(danger_mask):
                    d_pts = np.column_stack((px[danger_mask], py[danger_mask]))
                    panel[d_pts[:, 1], d_pts[:, 0]] = (50, 70, 240)
                    panel[np.clip(d_pts[:, 1] - 1, 0, height - 1), d_pts[:, 0]] = (50, 70, 240)
                    panel[np.clip(d_pts[:, 1] + 1, 0, height - 1), d_pts[:, 0]] = (50, 70, 240)

        arrow_len = max(40, int(round(120 * min(self._layout["sx"], self._layout["sy"]))))
        vx = int(cx - math.sin(ctrl.steering_rad * 1.9) * arrow_len)
        vy = int(cy - math.cos(ctrl.steering_rad * 1.9) * arrow_len)
        cv2.arrowedLine(panel, (cx, cy), (vx, vy), (255, 220, 0), 3, tipLength=0.18)
        cv2.circle(panel, (cx, cy), 6, (255, 180, 40), -1)

    def _draw_bev(self, canvas, bev_info, ctrl):
        x0, y0, width, height = self._layout["bev"]
        panel = canvas[y0 : y0 + height, x0 : x0 + width]

        info = bev_info if isinstance(bev_info, dict) else {}
        bev_vis = info.get("bev_vis")
        inner_w = max(80, width - 20)
        inner_h = max(80, height - 58)
        if bev_vis is not None and getattr(bev_vis, "size", 0) > 0:
            view = _letterbox(bev_vis, inner_w, inner_h, fill=(8, 10, 16))
            src_h, src_w = bev_vis.shape[:2]
            vscale = min(inner_w / float(src_w), inner_h / float(src_h))
            off_x = int((inner_w - src_w * vscale) / 2.0)
            off_y = int((inner_h - src_h * vscale) / 2.0)
        else:
            view = np.full((inner_h, inner_w, 3), (8, 10, 16), dtype=np.uint8)
            src_h, src_w = 240, 320
            vscale, off_x, off_y = 1.0, 0, 0

        view_h, view_w = view.shape[:2]
        for key, color in (("left_fit", (80, 240, 120)), ("right_fit", (80, 240, 120)), ("center_fit", (255, 80, 240))):
            fit = info.get(key)
            if fit is None:
                continue
            try:
                ys = np.arange(0, src_h, 3, dtype=np.float32)
                xs = np.polyval(np.asarray(fit, dtype=np.float32), ys)
                pxs = np.rint(xs * vscale + off_x).astype(np.int32)
                pys = np.rint(ys * vscale + off_y).astype(np.int32)
                valid = (pxs >= 0) & (pxs < view_w) & (pys >= 0) & (pys < view_h)
                if int(np.sum(valid)) > 1:
                    pts = np.column_stack((pxs[valid], pys[valid]))
                    cv2.polylines(view, [pts], False, color, 2, cv2.LINE_AA)
            except Exception:
                continue

        mode = _ascii(info.get("mode", "NO_LINE"))
        valid = bool(info.get("valid", False))
        lat_err = float(info.get("lat_err_m", 0.0) or 0.0)
        cv2.rectangle(view, (4, view_h - 26), (view_w - 4, view_h - 4), (12, 16, 22), -1)
        cv2.putText(
            view,
            f"{mode} | {'VALID' if valid else 'NO LINE'} | LAT {lat_err:+.2f}m",
            (8, view_h - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (90, 230, 160) if valid else (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        panel[28 : 28 + view_h, 10 : 10 + view_w] = view

    def _draw_telemetry(self, canvas, ctrl, speed_mps, cte_m, fps):
        x0, y0, width, height = self._layout["tel"]
        panel = canvas[y0 : y0 + height, x0 : x0 + width]
        sy = self._layout["sy"]
        sx = self._layout["sx"]
        fscale = max(0.38, min(0.55, 0.50 * min(sx, sy)))

        status_txt = _ascii(ctrl.status_text)
        if len(status_txt) > 48:
            status_txt = status_txt[:45] + "..."
        lines = [
            ("HIZ", f"{speed_mps:.2f} m/s  HEDEF {ctrl.target_speed_mps:.2f} m/s", (90, 230, 160)),
            ("DIREKSIYON", f"{math.degrees(ctrl.steering_rad):+.1f} deg  NORM {ctrl.steering_norm:+.2f}", (255, 210, 80)),
            ("GAZ / FREN", f"Throttle {ctrl.throttle_norm:+.2f}  Brake {ctrl.brake_norm:.2f}", (200, 220, 240)),
            ("TTC / MESAFE", f"TTC {ctrl.ttc_sec:.2f}s  MIN {ctrl.min_front_dist_m:.2f}m", (200, 220, 240)),
            ("CTE / FPS", f"CTE {cte_m:+.2f}m  FPS {fps:.1f}", (200, 220, 240)),
            ("DURUM", status_txt, (80, 80, 255) if ctrl.emergency_brake else (225, 235, 245)),
        ]
        step_y = max(22, int(round((height - 48) / max(1, len(lines)))))
        y = max(24, int(round(32 * sy)))
        val_x = max(110, int(round(150 * sx)))
        for title, value, color in lines:
            cv2.putText(panel, title, (16, y), cv2.FONT_HERSHEY_SIMPLEX, fscale, (140, 160, 190), 1, cv2.LINE_AA)
            cv2.putText(panel, value, (val_x, y), cv2.FONT_HERSHEY_SIMPLEX, fscale, color, 1, cv2.LINE_AA)
            y += step_y

        cv2.putText(
            panel,
            "Q / ESC: kapat",
            (max(12, width - 150), max(16, height - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (110, 125, 150),
            1,
            cv2.LINE_AA,
        )

    def _draw_corridor_and_sparkline(self, canvas, lidar_ranges, fov_deg, ctrl):
        x0, y0, width, height = self._layout["bot_left"]
        panel = canvas[y0 : y0 + height, x0 : x0 + width]
        if width < 160 or height < 60:
            return

        # Left half: 16-sector corridor radar bar (-90..+90 deg)
        sec_w = max(100, int(width * 0.48))
        cv2.putText(
            panel,
            "16 SEKTOR KORIDOR RADARI (180 deg)",
            (10, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (180, 205, 235),
            1,
            cv2.LINE_AA,
        )

        sector_mins = np.full(16, 12.0, dtype=np.float32)
        if lidar_ranges is not None and len(lidar_ranges) >= 10:
            arr = np.asarray(lidar_ranges, dtype=np.float32)
            angles, _c, _s = self._get_lidar_trig(int(arr.shape[0]), fov_deg)
            deg = np.degrees(angles)
            front = (deg >= -90.0) & (deg <= 90.0) & np.isfinite(arr)
            if np.any(front):
                s_idx = np.clip(((deg[front] + 90.0) / (180.0 / 16.0)).astype(np.int32), 0, 15)
                np.minimum.at(sector_mins, s_idx, np.clip(arr[front], 0.0, 12.0))

        bar_area_x = 10
        bar_area_y = 26
        bar_area_h = max(24, height - 42)
        bar_total_w = max(80, sec_w - 18)
        bar_step = bar_total_w / 16.0
        bar_w = max(4, int(bar_step) - 3)

        for s in range(16):
            d = float(sector_mins[s])
            req = 0.70 if (s <= 1 or s >= 14) else (2.20 if 6 <= s <= 9 else 1.50)
            ratio = max(0.08, min(1.0, d / 6.0))
            bh = max(4, int(round(bar_area_h * ratio)))
            bx1 = bar_area_x + int(round(s * bar_step))
            by1 = bar_area_y + bar_area_h - bh
            by2 = bar_area_y + bar_area_h
            col = (50, 220, 110) if d >= req else ((50, 190, 250) if d >= req * 0.7 else (60, 70, 245))
            cv2.rectangle(panel, (bx1, by1), (bx1 + bar_w, by2), col, -1)
            cv2.rectangle(panel, (bx1, bar_area_y), (bx1 + bar_w, by2), (38, 48, 66), 1)

        # Right half: scrolling sparkline (speed, target speed, steer)
        sp_x0 = sec_w + 10
        sp_w = max(80, width - sp_x0 - 10)
        sp_y0 = 24
        sp_h = max(28, height - 34)
        cv2.putText(
            panel,
            "HIZ / HEDEF / DIREKSIYON SPARKLINE",
            (sp_x0, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (180, 205, 235),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(panel, (sp_x0, sp_y0), (sp_x0 + sp_w, sp_y0 + sp_h), (8, 11, 18), -1)
        cv2.rectangle(panel, (sp_x0, sp_y0), (sp_x0 + sp_w, sp_y0 + sp_h), (40, 54, 74), 1)
        mid_y = sp_y0 + sp_h // 2
        cv2.line(panel, (sp_x0, mid_y), (sp_x0 + sp_w, mid_y), (28, 38, 52), 1)

        if len(self._sparkline_history) >= 2:
            hist = np.asarray(self._sparkline_history, dtype=np.float32)
            m = int(hist.shape[0])
            xs = np.rint(sp_x0 + np.linspace(2, sp_w - 2, m)).astype(np.int32)
            v_max = 10.0
            y_spd = np.rint(sp_y0 + sp_h - 3 - np.clip(hist[:, 0] / v_max, 0.0, 1.0) * (sp_h - 6)).astype(np.int32)
            y_tgt = np.rint(sp_y0 + sp_h - 3 - np.clip(hist[:, 1] / v_max, 0.0, 1.0) * (sp_h - 6)).astype(np.int32)
            y_str = np.rint(mid_y - np.clip(hist[:, 2] / 0.55, -1.0, 1.0) * (sp_h * 0.42)).astype(np.int32)

            cv2.polylines(panel, [np.column_stack((xs, y_tgt))], False, (240, 180, 70), 1, cv2.LINE_AA)
            cv2.polylines(panel, [np.column_stack((xs, y_spd))], False, (90, 230, 160), 2, cv2.LINE_AA)
            cv2.polylines(panel, [np.column_stack((xs, y_str))], False, (70, 200, 255), 1, cv2.LINE_AA)

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._window_created:
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                pass
            self._window_created = False
