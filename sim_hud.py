"""
OpenCV tabanlı canlı telemetri/HUD penceresi.

Kamera üzerindeki 14 sınıflı tespit kutularını, BEV şerit eğrilerini,
LiDAR koridorunu, aktif durum makinesi modunu, FPS ve gecikmeyi tek
pencerede birleştirir. DonkeyCar TCP 9091 ve AutoDRIVE Socket.IO 4567
köprüleri tarafından ortak kullanılır.
"""

import math
import os
import sys

import cv2
import numpy as np

from core_racing_brain import ControlOutput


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
        self.width = max(1280, int(width))
        self.height = max(720, int(height))
        self.enabled = bool(enabled) and self._display_available()
        self._window_created = False
        self._closed = False
        if enabled and not self.enabled:
            print("[HUD] Görüntü ortamı bulunamadı; OpenCV HUD devre dışı.")

    @staticmethod
    def _display_available():
        return bool(
            os.environ.get("DISPLAY")
            or os.environ.get("WAYLAND_DISPLAY")
            or sys.platform in ("win32", "darwin")
        )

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
        """1280x720 BGR HUD tuvalini pencere gerektirmeden offscreen olarak oluşturur."""
        canvas = np.full((self.height, self.width, 3), (15, 19, 28), dtype=np.uint8)
        self._draw_top_bar(canvas, mode_name, speed_mps, infer_ms, fps, ctrl)
        self._draw_camera(canvas, frame_bgr, ctrl)
        self._draw_lidar(canvas, lidar_ranges, ctrl, lidar_fov_deg)
        self._draw_bev(canvas, bev_info, ctrl)
        self._draw_telemetry(canvas, ctrl, speed_mps, cte_m, fps)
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
        cv2.rectangle(canvas, (0, 0), (self.width, 42), (9, 13, 22), -1)
        color = (80, 220, 150) if not ctrl.emergency_brake else (70, 80, 255)
        cv2.putText(
            canvas,
            f"{_ascii(mode_name).upper()} | {speed_mps:.2f} m/s | YOLO {infer_ms:.1f} ms | FPS {fps:.1f}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            1,
            cv2.LINE_AA,
        )
        state = "ACIL FREN" if ctrl.emergency_brake else ("KURTARMA" if ctrl.in_recovery else "OTONOM")
        cv2.putText(
            canvas,
            f"MOD: {state}",
            (self.width - 230, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 190, 60) if not ctrl.emergency_brake else (80, 80, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.line(canvas, (0, 42), (self.width, 42), (42, 56, 78), 1)

    def _draw_camera(self, canvas, frame_bgr, ctrl):
        x0, y0, width, height = 0, 43, 640, 480
        cam = _letterbox(frame_bgr, width, height)
        cv2.rectangle(canvas, (x0, y0), (x0 + width, y0 + height), (40, 54, 74), 1)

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
            color = (40, 220, 255) if det.cls_id < 4 else (255, 150, 50)
            if det.cls_id == 4:
                color = (40, 40, 245)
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
        x0, y0, width, height = 644, 50, 312, 300
        panel = canvas[y0 : y0 + height, x0 : x0 + width]
        panel[:] = (12, 16, 24)
        cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (48, 64, 88), 1)
        cv2.putText(panel, "LIDAR KORIDORU", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 200, 70), 1, cv2.LINE_AA)

        cx, cy = width // 2, height - 28
        max_r_px = min(width, height) - 58
        for ring_m in (2, 4, 6, 8, 10):
            radius = int((ring_m / 10.0) * max_r_px)
            cv2.circle(panel, (cx, cy), radius, (40, 52, 70), 1, cv2.LINE_AA)

        if lidar_ranges is not None and len(lidar_ranges) >= 10:
            n = len(lidar_ranges)
            angles = np.linspace(-math.radians(fov_deg) / 2.0, math.radians(fov_deg) / 2.0, n)
            for value, angle in zip(np.asarray(lidar_ranges, dtype=np.float32), angles):
                if not np.isfinite(value):
                    continue
                d = min(10.0, max(0.05, float(value)))
                px = int(cx - math.sin(angle) * (d / 10.0) * max_r_px)
                py = int(cy - math.cos(angle) * (d / 10.0) * max_r_px)
                color = (50, 70, 240) if d < 1.6 else (60, 190, 100)
                cv2.line(panel, (cx, cy), (px, py), (28, 58, 46), 1)
                cv2.circle(panel, (px, py), 2, color, -1)

        vx = int(cx - math.sin(ctrl.steering_rad * 1.9) * 120)
        vy = int(cy - math.cos(ctrl.steering_rad * 1.9) * 120)
        cv2.arrowedLine(panel, (cx, cy), (vx, vy), (255, 220, 0), 3, tipLength=0.18)
        cv2.circle(panel, (cx, cy), 6, (255, 180, 40), -1)

    def _draw_bev(self, canvas, bev_info, ctrl):
        x0, y0, width, height = 964, 50, 312, 300
        panel = canvas[y0 : y0 + height, x0 : x0 + width]
        panel[:] = (12, 16, 24)
        cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (48, 64, 88), 1)
        cv2.putText(panel, "BEV SERIT / IPM", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 200, 70), 1, cv2.LINE_AA)

        info = bev_info if isinstance(bev_info, dict) else {}
        bev_vis = info.get("bev_vis")
        if bev_vis is not None and getattr(bev_vis, "size", 0) > 0:
            view = _letterbox(bev_vis, width - 20, height - 58, fill=(8, 10, 16))
            src_h, src_w = bev_vis.shape[:2]
            vscale = min((width - 20) / float(src_w), (height - 58) / float(src_h))
            off_x = int(((width - 20) - src_w * vscale) / 2.0)
            off_y = int(((height - 58) - src_h * vscale) / 2.0)
        else:
            view = np.full((height - 58, width - 20, 3), (8, 10, 16), dtype=np.uint8)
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
                points = []
                for xx, yy in zip(xs, ys):
                    px = int(xx * vscale + off_x)
                    py = int(yy * vscale + off_y)
                    if 0 <= px < view_w and 0 <= py < view_h:
                        points.append((px, py))
                if len(points) > 1:
                    cv2.polylines(view, [np.array(points, dtype=np.int32)], False, color, 2, cv2.LINE_AA)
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
        x0, y0, width, height = 644, 356, 632, 354
        panel = canvas[y0 : y0 + height, x0 : x0 + width]
        panel[:] = (12, 16, 24)
        cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (48, 64, 88), 1)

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
        y = 34
        for title, value, color in lines:
            cv2.putText(panel, title, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (140, 160, 190), 1, cv2.LINE_AA)
            cv2.putText(panel, value, (150, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)
            y += 46

        cv2.putText(
            panel,
            "Q / ESC: kapat",
            (width - 150, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (110, 125, 150),
            1,
            cv2.LINE_AA,
        )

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
