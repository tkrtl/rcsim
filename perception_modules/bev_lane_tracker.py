"""Kuşbakışı (BEV IPM) Beyaz/Sarı Şerit Takipçisi."""

import math

import cv2
import numpy as np

from config import load_config


class BevWhiteLineTracker:
    """
    Duba Olmayan Pistler İçin Kuşbakışı (BEV IPM) Beyaz/Sarı Şerit Takipçisi:
    - Kamera görüntüsünün alt yarısını cv2.getPerspectiveTransform ile Kuşbakışı (Bird's-Eye-View) düzleme çevirir.
    - HLS renk uzayında Beyaz/Sarı maskesi + Sobel kenar filtresi + 9 Kayan Pencere (Sliding Window)
      ile sol ve sağ şeritlere 2. derece polinom (np.polyfit) uydurur.
    - Tek Çizgi Kurtarma: Keskin virajda tek bir beyaz çizgi görünüyorsa, görünen çizgiyi şerit
      genişliğinin yarısı kadar (±W_lane / 2) merkeze öteleyerek sanal orta hattı korur.
    """

    def __init__(self, bev_w=320, bev_h=240, nwindows=9, margin=36, minpix=22, nominal_lane_width_px=190.0, cfg=None):
        self.bev_w = bev_w
        self.bev_h = bev_h
        self.nwindows = nwindows
        self.margin = margin
        self.minpix = minpix
        self.lane_width_px = nominal_lane_width_px
        self.cfg = cfg
        track_cfg = (load_config() if cfg is None else cfg).get("track", {})
        self.lane_width_m = float(track_cfg.get("lane_width_m", 2.4))
        self._cached_src_hw = None
        self.M = None
        self.Minv = None
        self.last_debug_bev = None
        self._prev_bev_steer: float = 0.0
        self._bev_miss_count: int = 0
        self._has_bev_prev: bool = False
        create_clahe = getattr(cv2, "createCLAHE", None)
        self._clahe = create_clahe(clipLimit=2.2, tileGridSize=(8, 8)) if callable(create_clahe) else None
        self._horiz_morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 1))

    def reset(self):
        self.last_debug_bev = None
        self._prev_bev_steer = 0.0
        self._bev_miss_count = 0
        self._has_bev_prev = False

    def _invalid_result(self, bev_vis=None):
        self._bev_miss_count += 1
        if self._bev_miss_count >= 3:
            self._prev_bev_steer = 0.0
            self._has_bev_prev = False
        return {
            "valid": False,
            "steer_rad": 0.0,
            "lat_err_m": 0.0,
            "heading_err_rad": 0.0,
            "mode": "NO_LINE",
            "left_fit": None,
            "right_fit": None,
            "center_fit": None,
            "bev_vis": bev_vis,
        }

    def _ensure_ipm_matrices(self, img_h, img_w):
        if self._cached_src_hw == (img_h, img_w) and self.M is not None:
            return
        self._cached_src_hw = (img_h, img_w)
        # Kamera görüntüsünün alt yarısındaki yamuk (trapezoid) bölge -> BEV dikdörtgen düzlemi
        y_top = float(img_h) * 0.50
        y_bot = float(img_h) * 0.94
        src_pts = np.float32([
            [img_w * 0.34, y_top],  # Üst Sol
            [img_w * 0.66, y_top],  # Üst Sağ
            [img_w * 0.98, y_bot],  # Alt Sağ
            [img_w * 0.02, y_bot],  # Alt Sol
        ])
        dst_pad = self.bev_w * 0.20
        dst_pts = np.float32([
            [dst_pad, 0.0],
            [self.bev_w - dst_pad, 0.0],
            [self.bev_w - dst_pad, float(self.bev_h)],
            [dst_pad, float(self.bev_h)],
        ])
        self.M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        self.Minv = cv2.getPerspectiveTransform(dst_pts, src_pts)

    @staticmethod
    def _scaled_sobel_x(lum: np.ndarray, min_grad: float = 1e-5) -> np.ndarray:
        """L kanalı üzerinde normalize edilmiş mutlak Sobel X dikey kenar yanıtı döndürür."""
        sobelx = np.abs(cv2.Sobel(lum, cv2.CV_64F, 1, 0, ksize=3))
        max_s = float(np.max(sobelx))
        if max_s > min_grad:
            return np.uint8(255.0 * sobelx / max_s)
        return np.zeros_like(lum)

    def _compute_hls_sobel_mask(self, bev_bgr):
        """
        Satır bazlı 1B yatay morfolojik top-hat + yerel kutu-bulanıklaştırma (L - box_blur(L, (31, 1)))
        arka plan çıkarmasıyla gölge kenarlarını ve parlama şeritlerini bastırarak Beyaz/Sarı şerit maskesi üretir.
        """
        hls = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HLS)
        H = hls[:, :, 0]
        L = hls[:, :, 1]
        S = hls[:, :, 2]

        L_f = L.astype(np.float32)
        local_bg = cv2.boxFilter(L_f, -1, (31, 1), borderType=cv2.BORDER_REPLICATE)
        local_diff = L_f - local_bg
        tophat_1d = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, self._horiz_morph_kernel)
        s_tophat_1d = cv2.morphologyEx(S, cv2.MORPH_TOPHAT, self._horiz_morph_kernel)

        # Beyaz şerit: dar parlak sırt (tophat + yerel arka plan farkı; diyagonal gölge/parlama basamakları ~0 kalır)
        white_mask = (tophat_1d >= 16) & (local_diff >= 10.0) & (L >= 65) & ((S <= 105) | (tophat_1d >= 36))
        # Sarı şerit: HLS sarı renk + dar şerit top-hat sırtı
        yellow_mask = (H >= 12) & (H <= 42) & (S >= 65) & (L >= 65) & ((tophat_1d >= 10) | (s_tophat_1d >= 18))

        combined = np.zeros_like(L, dtype=np.uint8)
        combined[white_mask | yellow_mask] = 255

        # Zorlu aydınlatma uyarlaması: karanlık iç mekan (mean_L < 85) veya düşük kontrastlı parlama (p95 - p15 < 55)
        if self._clahe is not None and L.size > 0:
            w_bev = L.shape[1]
            x0 = int(w_bev * 0.20)
            x1 = max(x0 + 1, int(w_bev * 0.80))
            roi_L = L[:, x0:x1]
            mean_L = float(np.mean(roi_L))
            p5_L, p15_L, p50_L, p95_L, p_hi_L = [
                float(v) for v in np.percentile(roi_L, (5.0, 15.0, 50.0, 95.0, 99.5))
            ]
            has_signal = (p_hi_L - p5_L) >= 22.0 and max(p_hi_L - p50_L, p95_L - p15_L) >= 20.0
            if has_signal and (mean_L < 85.0 or (p95_L - p15_L) < 55.0):
                span = max(32.0, p_hi_L - p5_L)
                L_stretch = np.clip((L_f - p5_L) * (255.0 / span), 0.0, 255.0).astype(np.uint8)
                L_eq = self._clahe.apply(L_stretch)
                L_eq_f = L_eq.astype(np.float32)
                eq_diff = L_eq_f - cv2.boxFilter(L_eq_f, -1, (31, 1), borderType=cv2.BORDER_REPLICATE)
                eq_tophat = cv2.morphologyEx(L_eq, cv2.MORPH_TOPHAT, self._horiz_morph_kernel)
                adaptive_white = (eq_tophat >= 24) & (eq_diff >= 14.0) & (L_eq >= 120) & (L >= 35) & (S <= 115)
                combined[adaptive_white] = 255

        return combined

    def _suppress_horizontal_crossings(self, binary: np.ndarray) -> np.ndarray:
        """Zebra geçitlerini ve dur çizgilerini (> %35 şerit doluluğu veya >= 4 şerit) bastırıp dikey şeridi korur."""
        fill_thresh = max(32, int(round(0.35 * max(90.0, self.lane_width_px))))
        row_counts = np.sum(binary > 0, axis=1)
        high_fill = row_counts > fill_thresh
        if np.any(high_fill):
            binary[high_fill, :] = 0

        candidate_rows = np.where((row_counts >= 16) & (~high_fill))[0]
        for y in candidate_rows:
            xs = np.where(binary[y] > 0)[0]
            if len(xs) < 16:
                continue
            splits = np.where(np.diff(xs) > 3)[0] + 1
            n_wide = sum(1 for seg in np.split(xs, splits) if len(seg) >= 4)
            if n_wide >= 4:
                binary[y, :] = 0
        return binary

    @staticmethod
    def _normal_offset_center_fit(single_fit: np.ndarray, offset_sign: float, lane_width_px: float, bev_h: int) -> np.ndarray:
        """Keskin virajlarda yatay yerine eğri normali boyunca ±0.5*W*hypot(1, dx/dy) merkez ötelemesi uygular."""
        y_samples = np.linspace(0.0, float(max(1, bev_h - 1)), 16, dtype=np.float64)
        dx_dy = 2.0 * float(single_fit[0]) * y_samples + float(single_fit[1])
        x_center = np.polyval(single_fit, y_samples) + float(offset_sign) * 0.5 * float(lane_width_px) * np.hypot(1.0, dx_dy)
        return np.polyfit(y_samples, x_center, 2)

    def process_frame(self, frame_bgr, max_steer_rad=0.4538, speed_mps: float = 2.0):
        """
        Kamera karesinden BEV IPM şerit takibi yapar.
        Döndürür: dict {
            "valid": bool,
            "steer_rad": float,
            "lat_err_m": float,
            "heading_err_rad": float,
            "mode": str ("BOTH_LINES" | "SINGLE_LEFT_RECOVERY" | "SINGLE_RIGHT_RECOVERY" | "NO_LINE"),
            "left_fit": np.ndarray | None,
            "right_fit": np.ndarray | None,
            "center_fit": np.ndarray | None,
            "bev_vis": np.ndarray (BGR debug görüntüsü)
        }
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return self._invalid_result()

        img_h, img_w = frame_bgr.shape[:2]
        self._ensure_ipm_matrices(img_h, img_w)

        # 1. Kuşbakışı (Bird's-Eye-View) Perspektif Dönüşümü
        bev_bgr = cv2.warpPerspective(
            frame_bgr, self.M, (self.bev_w, self.bev_h), flags=cv2.INTER_LINEAR
        )

        # 2. Satır Bazlı Top-Hat / Yerel Arka Plan Çıkarma + Zebra/Dur Çizgisi Bastırma
        binary = self._suppress_horizontal_crossings(self._compute_hls_sobel_mask(bev_bgr))
        bev_vis = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

        # 3. Alt Yarı Histogramı ve 9 Kayan Pencere (Sliding Window) Başlangıç Noktaları
        histogram = np.sum(binary[self.bev_h // 2 :, :] > 0, axis=0)
        midpoint = self.bev_w // 2
        leftx_base = int(np.argmax(histogram[:midpoint]))
        rightx_base = int(np.argmax(histogram[midpoint:])) + midpoint

        left_peak = int(histogram[leftx_base])
        right_peak = int(histogram[rightx_base])

        window_height = self.bev_h // self.nwindows
        nonzero = binary.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        leftx_current = leftx_base
        rightx_current = rightx_base

        left_lane_inds = []
        right_lane_inds = []

        track_left = left_peak >= 8
        track_right = right_peak >= 8

        for window in range(self.nwindows):
            win_y_low = self.bev_h - (window + 1) * window_height
            win_y_high = self.bev_h - window * window_height

            if track_left:
                win_xleft_low = max(0, leftx_current - self.margin)
                win_xleft_high = min(self.bev_w, leftx_current + self.margin)
                cv2.rectangle(bev_vis, (win_xleft_low, win_y_low), (win_xleft_high, win_y_high), (0, 255, 0), 1)
                good_left_inds = (
                    (nonzeroy >= win_y_low)
                    & (nonzeroy < win_y_high)
                    & (nonzerox >= win_xleft_low)
                    & (nonzerox < win_xleft_high)
                ).nonzero()[0]
                left_lane_inds.append(good_left_inds)
                if len(good_left_inds) > self.minpix:
                    leftx_current = int(np.mean(nonzerox[good_left_inds]))

            if track_right:
                win_xright_low = max(0, rightx_current - self.margin)
                win_xright_high = min(self.bev_w, rightx_current + self.margin)
                cv2.rectangle(bev_vis, (win_xright_low, win_y_low), (win_xright_high, win_y_high), (0, 200, 255), 1)
                good_right_inds = (
                    (nonzeroy >= win_y_low)
                    & (nonzeroy < win_y_high)
                    & (nonzerox >= win_xright_low)
                    & (nonzerox < win_xright_high)
                ).nonzero()[0]
                right_lane_inds.append(good_right_inds)
                if len(good_right_inds) > self.minpix:
                    rightx_current = int(np.mean(nonzerox[good_right_inds]))

        left_lane_inds = np.concatenate(left_lane_inds) if left_lane_inds else np.array([], dtype=np.int64)
        right_lane_inds = np.concatenate(right_lane_inds) if right_lane_inds else np.array([], dtype=np.int64)

        left_fit = None
        right_fit = None

        # 4. Sol ve Sağ Şeritlere 2. Derece Polinom (np.polyfit) Uydurma
        if len(left_lane_inds) >= 35:
            leftx = nonzerox[left_lane_inds]
            lefty = nonzeroy[left_lane_inds]
            if np.ptp(lefty) >= 20:
                left_fit = np.polyfit(lefty, leftx, 2)
                bev_vis[lefty, leftx] = [255, 90, 50]

        if len(right_lane_inds) >= 35:
            rightx = nonzerox[right_lane_inds]
            righty = nonzeroy[right_lane_inds]
            if np.ptp(righty) >= 20:
                right_fit = np.polyfit(righty, rightx, 2)
                bev_vis[righty, rightx] = [50, 90, 255]

        # 5. Tek Çizgi Kurtarma (Eğri Normali Boyunca ±0.5*W*hypot(1, dx/dy) Merkeze Öteleme)
        y_eval = float(self.bev_h * 0.75)

        if left_fit is not None and right_fit is not None:
            xl_eval = np.polyval(left_fit, y_eval)
            xr_eval = np.polyval(right_fit, y_eval)
            est_w = xr_eval - xl_eval
            if 60.0 < est_w < 380.0:
                self.lane_width_px = 0.85 * self.lane_width_px + 0.15 * float(est_w)
                center_fit = 0.5 * (left_fit + right_fit)
                mode = "BOTH_LINES"
            else:
                if len(left_lane_inds) >= len(right_lane_inds):
                    center_fit = self._normal_offset_center_fit(left_fit, +1.0, self.lane_width_px, self.bev_h)
                    mode = "SINGLE_LEFT_RECOVERY"
                else:
                    center_fit = self._normal_offset_center_fit(right_fit, -1.0, self.lane_width_px, self.bev_h)
                    mode = "SINGLE_RIGHT_RECOVERY"
        elif left_fit is not None:
            center_fit = self._normal_offset_center_fit(left_fit, +1.0, self.lane_width_px, self.bev_h)
            mode = "SINGLE_LEFT_RECOVERY"
        elif right_fit is not None:
            center_fit = self._normal_offset_center_fit(right_fit, -1.0, self.lane_width_px, self.bev_h)
            mode = "SINGLE_RIGHT_RECOVERY"
        else:
            self.last_debug_bev = bev_vis
            return self._invalid_result(bev_vis=bev_vis)

        # Görselleştirme eğrilerini çiz
        ploty = np.linspace(0, self.bev_h - 1, self.bev_h // 4, dtype=np.float32)
        if left_fit is not None:
            pts_l = np.stack([np.clip(np.polyval(left_fit, ploty), 0, self.bev_w - 1), ploty], axis=1).astype(np.int32)
            cv2.polylines(bev_vis, [pts_l], False, (255, 200, 0), 2)
        if right_fit is not None:
            pts_r = np.stack([np.clip(np.polyval(right_fit, ploty), 0, self.bev_w - 1), ploty], axis=1).astype(np.int32)
            cv2.polylines(bev_vis, [pts_r], False, (0, 200, 255), 2)

        pts_c = np.stack([np.clip(np.polyval(center_fit, ploty), 0, self.bev_w - 1), ploty], axis=1).astype(np.int32)
        cv2.polylines(bev_vis, [pts_c], False, (50, 255, 80), 2)

        # 6. Sanal Orta Hattan Dinamik Lookahead + Hız-Normalize Stanley Direksiyon Hesabı
        m_per_px = self.lane_width_m / max(90.0, self.lane_width_px)
        dx_dy_near = 2.0 * float(center_fit[0]) * y_eval + float(center_fit[1])
        kappa_px = abs(2.0 * float(center_fit[0])) / max(1.0, (1.0 + dx_dy_near * dx_dy_near) ** 1.5)
        kappa_m = kappa_px / max(1e-4, m_per_px)
        v_eff = max(1.0, abs(float(speed_mps)))
        ld_m = float(np.clip(0.95 + 0.28 * abs(float(speed_mps)) - 0.32 * min(1.5, kappa_m), 0.70, 2.40))
        y_look = float(np.clip(y_eval - (ld_m / max(1e-4, m_per_px)), self.bev_h * 0.16, self.bev_h * 0.55))

        x_near = float(np.polyval(center_fit, y_eval))
        x_far = float(np.polyval(center_fit, y_look))
        car_center_x = self.bev_w / 2.0

        lat_err_m = (car_center_x - x_near) * m_per_px
        dx_px = x_near - x_far
        dy_px = max(20.0, y_eval - y_look)
        heading_err_rad = math.atan2(dx_px, dy_px)

        stanley_lat = math.atan2(0.85 * lat_err_m, v_eff)
        raw_steer = 0.65 * heading_err_rad + stanley_lat
        steer_rad = float(np.clip(raw_steer, -max_steer_rad, max_steer_rad))
        if self._bev_miss_count == 0 and self._has_bev_prev:
            steer_rad = 0.55 * steer_rad + 0.45 * self._prev_bev_steer
        self._has_bev_prev = True
        self._bev_miss_count = 0
        self._prev_bev_steer = steer_rad
        self.last_debug_bev = bev_vis

        return {
            "valid": True,
            "steer_rad": steer_rad,
            "lat_err_m": round(float(lat_err_m), 3),
            "heading_err_rad": round(float(heading_err_rad), 3),
            "mode": mode,
            "left_fit": left_fit,
            "right_fit": right_fit,
            "center_fit": center_fit,
            "bev_vis": bev_vis,
        }
