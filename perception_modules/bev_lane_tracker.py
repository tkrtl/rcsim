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
        self.nominal_lane_width_px = float(nominal_lane_width_px)
        self.lane_width_px = self.nominal_lane_width_px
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
        self._prev_left_x_base = None
        self._prev_right_x_base = None
        self._line_lock_age: int = 0
        self._both_lock_count: int = 0
        self._filt_y_e: float = 0.0
        self._filt_psi_e: float = 0.0
        self._filt_far_psi_e: float = 0.0
        self._filt_kappa: float = 0.0
        self._has_clothoid_state: bool = False
        self._prev_mode: str = "NO_LINE"
        self._last_center_x_eval = None
        self._single_offset_bias_px: float = 0.0
        create_clahe = getattr(cv2, "createCLAHE", None)
        self._clahe = create_clahe(clipLimit=2.2, tileGridSize=(8, 8)) if callable(create_clahe) else None
        self._horiz_morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 1))
        self._vert_morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 31))
        self._horiz_min_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (37, 1))
        self._vert_min_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 37))
        self._cached_valid_warp = None
        self._kerb_dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 11))

    def reset(self):
        self.last_debug_bev = None
        self._prev_bev_steer = 0.0
        self._bev_miss_count = 0
        self._has_bev_prev = False
        self.lane_width_px = self.nominal_lane_width_px
        self._prev_left_x_base = None
        self._prev_right_x_base = None
        self._line_lock_age = 0
        self._both_lock_count = 0
        self._filt_y_e = 0.0
        self._filt_psi_e = 0.0
        self._filt_far_psi_e = 0.0
        self._filt_kappa = 0.0
        self._has_clothoid_state = False
        self._prev_mode = "NO_LINE"
        self._last_center_x_eval = None
        self._single_offset_bias_px = 0.0

    def _invalid_result(self, bev_vis=None):
        self._bev_miss_count += 1
        self._line_lock_age += 1
        if self._bev_miss_count >= 3:
            self._prev_bev_steer = 0.0
            self._has_bev_prev = False
            self._has_clothoid_state = False
            self._prev_left_x_base = None
            self._prev_right_x_base = None
            self._prev_mode = "NO_LINE"
            self._last_center_x_eval = None
            self._single_offset_bias_px = 0.0
            self._filt_far_psi_e = 0.0
        return {
            "valid": False,
            "steer_rad": 0.0,
            "lat_err_m": 0.0,
            "heading_err_rad": 0.0,
            "far_heading_err_rad": 0.0,
            "curvature_1pm": 0.0,
            "mode": "NO_LINE",
            "left_fit": None,
            "right_fit": None,
            "center_fit": None,
            "bev_vis": bev_vis,
        }

    def _ensure_ipm_matrices(self, img_h, img_w):
        if self._cached_src_hw == (img_h, img_w) and self.M is not None and self._cached_valid_warp is not None:
            return
        self._cached_src_hw = (img_h, img_w)
        # Kamera görüntüsünün alt yarısındaki yamuk (trapezoid) bölge -> BEV dikdörtgen düzlemi
        y_top = float(img_h) * 0.50
        y_bot = float(img_h) * 0.94
        src_pts = np.float32([
            [img_w * 0.30, y_top],  # Üst Sol
            [img_w * 0.70, y_top],  # Üst Sağ
            [img_w * 0.98, y_bot],  # Alt Sağ
            [img_w * 0.02, y_bot],  # Alt Sol
        ])
        dst_pad = self.bev_w * 0.28
        dst_pts = np.float32([
            [dst_pad, 0.0],
            [self.bev_w - dst_pad, 0.0],
            [self.bev_w - dst_pad, float(self.bev_h)],
            [dst_pad, float(self.bev_h)],
        ])
        self.M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        self.Minv = cv2.getPerspectiveTransform(dst_pts, src_pts)
        ones = np.full((img_h, img_w), 255, dtype=np.uint8)
        raw_valid_warp = cv2.warpPerspective(ones, self.M, (self.bev_w, self.bev_h), flags=cv2.INTER_NEAREST)
        self._cached_valid_warp = (
            cv2.erode(raw_valid_warp, np.ones((5, 5), dtype=np.uint8)) > 0
        )

    def _compute_hls_sobel_mask(self, bev_bgr):
        """
        2B yönlü morfolojik top-hat + yerel kutu-bulanıklaştırma arka plan çıkarması
        ve asfalt-komşuluk minimum filtresiyle gölge, parlama ve güneşli çakılı bastırarak
        Beyaz/Sarı şerit maskesi üretir.
        """
        hls = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HLS)
        H = hls[:, :, 0]
        L = hls[:, :, 1]
        S = hls[:, :, 2]

        valid_warp = (
            self._cached_valid_warp
            if (self._cached_valid_warp is not None and self._cached_valid_warp.shape == L.shape)
            else np.ones_like(L, dtype=bool)
        )

        L_f = L.astype(np.float32)
        bg_h = cv2.boxFilter(L_f, -1, (31, 1), borderType=cv2.BORDER_REPLICATE)
        bg_v = cv2.boxFilter(L_f, -1, (1, 31), borderType=cv2.BORDER_REPLICATE)
        local_diff = np.maximum(L_f - bg_h, L_f - bg_v)
        th_h = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, self._horiz_morph_kernel)
        th_v = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, self._vert_morph_kernel)
        tophat_max = np.maximum(th_h, th_v)
        s_tophat_1d = cv2.morphologyEx(S, cv2.MORPH_TOPHAT, self._horiz_morph_kernel)

        # Asfalt-komşuluk kontrolü (yamuk dışı siyah sınırı 200 ile doldur ki sahte koyu asfalt oluşmasın)
        L_pad = np.where(valid_warp, L, 200).astype(np.uint8)
        min_2d = np.minimum(
            cv2.erode(L_pad, self._horiz_min_kernel),
            cv2.erode(L_pad, self._vert_min_kernel),
        )
        asphalt_adj = min_2d <= 152

        # Yeşil çim / pist dışı yüzeyi baskılama (Unity çimi: H≈56, S≈47–60, L≈86–138)
        green_grass = (H >= 34) & (H <= 88) & (S >= 28)

        # Beyaz şerit: asfalta komşu dar parlak sırt
        white_mask = (
            valid_warp
            & (tophat_max >= 16)
            & (local_diff >= 10.0)
            & (L >= 65)
            & asphalt_adj
            & (~green_grass)
            & ((S <= 75) | (tophat_max >= 36))
        )
        # Sarı şerit: gerçek HLS sarı renk (yeşil çim H>=34 hariç) + asfalta komşu dar sırt
        yellow_mask = (
            valid_warp
            & (H >= 12)
            & (H <= 33)
            & (S >= 65)
            & (L >= 65)
            & asphalt_adj
            & ((tophat_max >= 10) | (s_tophat_1d >= 18))
        )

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
                median_roi_S = float(np.median(S[:, x0:x1]))
                span = max(32.0, p_hi_L - p5_L)
                L_stretch = np.clip((L_f - p5_L) * (255.0 / span), 0.0, 255.0).astype(np.uint8)
                L_eq = self._clahe.apply(L_stretch)
                L_eq_f = L_eq.astype(np.float32)
                eq_diff = np.maximum(
                    L_eq_f - cv2.boxFilter(L_eq_f, -1, (31, 1), borderType=cv2.BORDER_REPLICATE),
                    L_eq_f - cv2.boxFilter(L_eq_f, -1, (1, 31), borderType=cv2.BORDER_REPLICATE),
                )
                eq_tophat = np.maximum(
                    cv2.morphologyEx(L_eq, cv2.MORPH_TOPHAT, self._horiz_morph_kernel),
                    cv2.morphologyEx(L_eq, cv2.MORPH_TOPHAT, self._vert_morph_kernel),
                )
                adaptive_white = (
                    valid_warp
                    & (eq_tophat >= 24)
                    & (eq_diff >= 14.0)
                    & (L_eq >= 120)
                    & (L >= 35)
                    & (asphalt_adj | (median_roi_S <= 15.0))
                    & (S <= 115)
                    & (~green_grass)
                )
                combined[adaptive_white] = 255

        # Pist dışı çim koruması: orta yol bölgesinin > %55'i yeşil çim ise sahte çizgi üretme
        w_bev = L.shape[1]
        gx0 = int(w_bev * 0.25)
        gx1 = max(gx0 + 1, int(w_bev * 0.75))
        if float(np.mean(green_grass[:, gx0:gx1])) > 0.55:
            return np.zeros_like(L, dtype=np.uint8)

        # Kırmızı-beyaz kerb bastırma: kırmızı kerb taşları arasındaki beyaz kerb bloklarını maskele
        red_kerb = ((H <= 12) | (H >= 165)) & (S >= 85) & (L >= 40)
        if int(np.count_nonzero(red_kerb)) >= 40:
            kerb_zone = cv2.dilate(red_kerb.astype(np.uint8) * 255, self._kerb_dilate_kernel) > 0
            suppressed = combined.copy()
            suppressed[kerb_zone] = 0
            if int(np.count_nonzero(suppressed)) >= 45:
                combined = suppressed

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
    def _fit_lane_poly(ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        span_y = float(np.ptp(ys))
        if span_y < 75.0 or len(ys) < 55:
            p1 = np.polyfit(ys, xs, 1)
            return np.array([0.0, float(p1[0]), float(p1[1])], dtype=np.float64)
        p2 = np.polyfit(ys, xs, 2)
        if abs(float(p2[0])) > 0.012:
            p1 = np.polyfit(ys, xs, 1)
            return np.array([0.0, float(p1[0]), float(p1[1])], dtype=np.float64)
        return p2.astype(np.float64)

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

        # 3. Alt Yarı Histogramı ve İz-Kapılı (Track-Gated) Başlangıç Noktaları
        histogram = np.sum(binary[self.bev_h // 2 :, :] > 0, axis=0)
        midpoint = self.bev_w // 2
        use_gated = (
            self._prev_left_x_base is not None
            and self._prev_right_x_base is not None
            and self._line_lock_age <= 4
        )
        if use_gated:
            l_lo = max(0, int(self._prev_left_x_base) - 48)
            l_hi = min(self.bev_w, int(self._prev_left_x_base) + 49)
            r_lo = max(0, int(self._prev_right_x_base) - 48)
            r_hi = min(self.bev_w, int(self._prev_right_x_base) + 49)
            leftx_base = l_lo + int(np.argmax(histogram[l_lo:l_hi])) if l_hi > l_lo else int(np.argmax(histogram[:midpoint]))
            rightx_base = r_lo + int(np.argmax(histogram[r_lo:r_hi])) if r_hi > r_lo else int(np.argmax(histogram[midpoint:])) + midpoint
            if histogram[leftx_base] >= 8 and histogram[rightx_base] >= 8 and (rightx_base - leftx_base) < 45:
                leftx_base = int(np.argmax(histogram[:midpoint]))
                rightx_base = int(np.argmax(histogram[midpoint:])) + midpoint
        else:
            leftx_base = int(np.argmax(histogram[:midpoint]))
            rightx_base = int(np.argmax(histogram[midpoint:])) + midpoint

        left_peak = int(histogram[leftx_base])
        right_peak = int(histogram[rightx_base])

        # Üst-orta bant kurtarma: yalnızca kendi dış yan bandında (0–40% sol, 60–100% sağ) ara
        left_from_upper = False
        right_from_upper = False
        if left_peak < 8 or right_peak < 8:
            y_mid_lo = self.bev_h // 6
            y_mid_hi = (3 * self.bev_h) // 4
            hist_mid = np.sum(binary[y_mid_lo:y_mid_hi, :] > 0, axis=0)
            left_outer_hi = max(1, int(self.bev_w * 0.40))
            right_outer_lo = min(self.bev_w - 1, int(self.bev_w * 0.60))
            if left_peak < 8:
                l_mid_idx = int(np.argmax(hist_mid[:left_outer_hi]))
                l_mid_peak = int(hist_mid[l_mid_idx])
                if l_mid_peak >= 8:
                    leftx_base = l_mid_idx
                    left_peak = l_mid_peak
                    left_from_upper = True
            if right_peak < 8:
                r_mid_idx = int(np.argmax(hist_mid[right_outer_lo:])) + right_outer_lo
                r_mid_peak = int(hist_mid[r_mid_idx])
                if r_mid_peak >= 8:
                    rightx_base = r_mid_idx
                    right_peak = r_mid_peak
                    right_from_upper = True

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
        left_recentered = not left_from_upper
        right_recentered = not right_from_upper
        left_dx = 0
        right_dx = 0
        left_has_prev_win = False
        right_has_prev_win = False
        upper_minpix = max(6, self.minpix // 2)

        for window in range(self.nwindows):
            win_y_low = self.bev_h - (window + 1) * window_height
            win_y_high = self.bev_h - window * window_height

            if track_left:
                if window > 0 and left_recentered:
                    leftx_current = int(np.clip(leftx_current + left_dx, 0, self.bev_w - 1))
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
                if len(good_left_inds) > self.minpix or (not left_recentered and len(good_left_inds) >= upper_minpix):
                    prev_leftx = leftx_current
                    new_leftx = int(np.mean(nonzerox[good_left_inds]))
                    if left_recentered and left_has_prev_win:
                        left_dx = int(np.clip(new_leftx - prev_leftx, -28, 28))
                    leftx_current = new_leftx
                    left_recentered = True
                    left_has_prev_win = True
                else:
                    left_dx = int(left_dx * 0.5)

            if track_right:
                if window > 0 and right_recentered:
                    rightx_current = int(np.clip(rightx_current + right_dx, 0, self.bev_w - 1))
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
                if len(good_right_inds) > self.minpix or (not right_recentered and len(good_right_inds) >= upper_minpix):
                    prev_rightx = rightx_current
                    new_rightx = int(np.mean(nonzerox[good_right_inds]))
                    if right_recentered and right_has_prev_win:
                        right_dx = int(np.clip(new_rightx - prev_rightx, -28, 28))
                    rightx_current = new_rightx
                    right_recentered = True
                    right_has_prev_win = True
                else:
                    right_dx = int(right_dx * 0.5)

        left_lane_inds = np.concatenate(left_lane_inds) if left_lane_inds else np.array([], dtype=np.int64)
        right_lane_inds = np.concatenate(right_lane_inds) if right_lane_inds else np.array([], dtype=np.int64)

        if left_lane_inds.size > 0 and right_lane_inds.size > 0:
            shared = np.intersect1d(left_lane_inds, right_lane_inds)
            if shared.size > 0.4 * min(left_lane_inds.size, right_lane_inds.size):
                if float(np.median(nonzerox[shared])) < midpoint:
                    right_lane_inds = np.array([], dtype=np.int64)
                else:
                    left_lane_inds = np.array([], dtype=np.int64)

        left_fit = None
        right_fit = None

        # 4. Sol ve Sağ Şeritlere Aralık-Duyarlı Polinom Uydurma
        if len(left_lane_inds) >= 35:
            leftx = nonzerox[left_lane_inds]
            lefty = nonzeroy[left_lane_inds]
            if np.ptp(lefty) >= 20 and len(np.unique(lefty)) >= 3:
                left_fit = self._fit_lane_poly(lefty, leftx)
                bev_vis[lefty, leftx] = [255, 90, 50]

        if len(right_lane_inds) >= 35:
            rightx = nonzerox[right_lane_inds]
            righty = nonzeroy[right_lane_inds]
            if np.ptp(righty) >= 20 and len(np.unique(righty)) >= 3:
                right_fit = self._fit_lane_poly(righty, rightx)
                bev_vis[righty, rightx] = [50, 90, 255]

        # 5. Tek Çizgi Kurtarma (Eğri Normali Boyunca ±0.5*W*hypot(1, dx/dy) Merkeze Öteleme)
        y_eval = float(self.bev_h * 0.75)

        if left_fit is not None and right_fit is not None:
            xl_eval = np.polyval(left_fit, y_eval)
            xr_eval = np.polyval(right_fit, y_eval)
            est_w = xr_eval - xl_eval
            if 48.0 < est_w < 350.0:
                alpha_w = 0.45 if self._both_lock_count < 8 else 0.15
                self.lane_width_px = (1.0 - alpha_w) * self.lane_width_px + alpha_w * float(est_w)
                self._both_lock_count += 1
                self._prev_left_x_base = int(np.clip(xl_eval, 0, self.bev_w - 1))
                self._prev_right_x_base = int(np.clip(xr_eval, 0, self.bev_w - 1))
                center_fit = 0.5 * (left_fit + right_fit)
                mode = "BOTH_LINES"
            else:
                if len(left_lane_inds) >= len(right_lane_inds):
                    xl_val = float(np.polyval(left_fit, y_eval))
                    self._prev_left_x_base = int(np.clip(xl_val, 0, self.bev_w - 1))
                    self._prev_right_x_base = int(np.clip(xl_val + self.lane_width_px, 0, self.bev_w - 1))
                    center_fit = self._normal_offset_center_fit(left_fit, +1.0, self.lane_width_px, self.bev_h)
                    mode = "SINGLE_LEFT_RECOVERY"
                else:
                    xr_val = float(np.polyval(right_fit, y_eval))
                    self._prev_right_x_base = int(np.clip(xr_val, 0, self.bev_w - 1))
                    self._prev_left_x_base = int(np.clip(xr_val - self.lane_width_px, 0, self.bev_w - 1))
                    center_fit = self._normal_offset_center_fit(right_fit, -1.0, self.lane_width_px, self.bev_h)
                    mode = "SINGLE_RIGHT_RECOVERY"
        elif left_fit is not None:
            xl_val = float(np.polyval(left_fit, y_eval))
            self._prev_left_x_base = int(np.clip(xl_val, 0, self.bev_w - 1))
            self._prev_right_x_base = int(np.clip(xl_val + self.lane_width_px, 0, self.bev_w - 1))
            center_fit = self._normal_offset_center_fit(left_fit, +1.0, self.lane_width_px, self.bev_h)
            mode = "SINGLE_LEFT_RECOVERY"
        elif right_fit is not None:
            xr_val = float(np.polyval(right_fit, y_eval))
            self._prev_right_x_base = int(np.clip(xr_val, 0, self.bev_w - 1))
            self._prev_left_x_base = int(np.clip(xr_val - self.lane_width_px, 0, self.bev_w - 1))
            center_fit = self._normal_offset_center_fit(right_fit, -1.0, self.lane_width_px, self.bev_h)
            mode = "SINGLE_RIGHT_RECOVERY"
        else:
            self.last_debug_bev = bev_vis
            return self._invalid_result(bev_vis=bev_vis)

        self._line_lock_age = 0

        # Görünür piksel aralığını hesapla (boş alt pencerelere ekstrapolasyon yapmayı önler)
        if mode == "BOTH_LINES":
            y_vis_arr = np.concatenate([nonzeroy[left_lane_inds], nonzeroy[right_lane_inds]])
        elif mode == "SINGLE_LEFT_RECOVERY":
            y_vis_arr = nonzeroy[left_lane_inds]
        else:
            y_vis_arr = nonzeroy[right_lane_inds]
        if y_vis_arr.size > 0:
            y_vis_min = float(np.min(y_vis_arr))
            y_vis_max = float(np.max(y_vis_arr))
        else:
            y_vis_min = 0.25 * float(self.bev_h)
            y_vis_max = float(y_eval)
        y_eval_hdg = float(np.clip(0.55 * y_vis_max + 0.45 * y_vis_min, 0.25 * self.bev_h, 0.72 * self.bev_h))
        y_lat_lo = min(float(self.bev_h - 1), y_vis_min + 10.0)
        y_lat_hi = max(y_lat_lo, min(float(self.bev_h - 1), y_vis_max + 12.0))
        y_eval_lat = float(np.clip(y_eval, y_lat_lo, y_lat_hi))

        # Darbesiz (bumpless) BOTH_LINES <-> SINGLE_* geçiş ofset ankrajı (keskin virajda devre dışı)
        dx_dy_raw = 2.0 * float(center_fit[0]) * y_eval_hdg + float(center_fit[1])
        x_near_raw = float(np.polyval(center_fit, y_eval_lat))
        if mode == "BOTH_LINES":
            self._single_offset_bias_px *= 0.5
        elif mode in ("SINGLE_LEFT_RECOVERY", "SINGLE_RIGHT_RECOVERY"):
            if abs(dx_dy_raw) > 0.25:
                self._single_offset_bias_px = 0.0
            elif self._prev_mode != mode and self._last_center_x_eval is not None:
                self._single_offset_bias_px = float(
                    np.clip(self._last_center_x_eval - x_near_raw, -45.0, 45.0)
                )
            else:
                self._single_offset_bias_px *= 0.75
            if abs(self._single_offset_bias_px) > 1e-4:
                center_fit = center_fit.copy()
                center_fit[2] += self._single_offset_bias_px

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

        # 6. 4-Durumlu Zamansal Klotoid Filtresi + Kritik Sönümlü (zeta=0.85) Bisiklet Yasası
        m_per_px = self.lane_width_m / max(60.0, self.lane_width_px)
        x_near = float(np.polyval(center_fit, y_eval_lat))
        self._last_center_x_eval = x_near
        car_center_x = self.bev_w / 2.0
        y_e_raw = (car_center_x - x_near) * m_per_px
        dx_dy_near = 2.0 * float(center_fit[0]) * y_eval_hdg + float(center_fit[1])
        psi_e_raw = math.atan(dx_dy_near)
        y_eval_far = float(
            np.clip(
                y_vis_min + 0.18 * max(0.0, y_vis_max - y_vis_min),
                0.12 * self.bev_h,
                y_eval_hdg,
            )
        )
        dx_dy_far = 2.0 * float(center_fit[0]) * y_eval_far + float(center_fit[1])
        far_psi_raw = math.atan(dx_dy_far)
        kappa_raw = float(
            np.clip(
                (-2.0 * float(center_fit[0]))
                / (max(1.0, (1.0 + dx_dy_near * dx_dy_near) ** 1.5) * max(1e-4, m_per_px)),
                -1.5,
                1.5,
            )
        )

        if not self._has_clothoid_state:
            self._filt_y_e = y_e_raw
            self._filt_psi_e = psi_e_raw
            self._filt_far_psi_e = far_psi_raw
            self._filt_kappa = kappa_raw
            self._has_clothoid_state = True
        else:
            mode_switched = mode != self._prev_mode
            dy = y_e_raw - self._filt_y_e
            dpsi = psi_e_raw - self._filt_psi_e
            dfar = far_psi_raw - self._filt_far_psi_e
            dk = kappa_raw - self._filt_kappa
            if mode_switched:
                dy = float(np.clip(dy, -0.14, 0.14))
                dpsi = float(np.clip(dpsi, -0.10, 0.10))
                dfar = float(np.clip(dfar, -0.15, 0.15))
                dk = float(np.clip(dk, -0.18, 0.18))
            else:
                dy = float(np.clip(dy, -0.35, 0.35))
                dpsi = float(np.clip(dpsi, -0.25, 0.25))
                dfar = float(np.clip(dfar, -0.30, 0.30))
                dk = float(np.clip(dk, -0.35, 0.35))
            alpha_c = 0.35 if mode_switched else 0.55
            self._filt_y_e += alpha_c * dy
            self._filt_psi_e += alpha_c * dpsi
            self._filt_far_psi_e += alpha_c * dfar
            self._filt_kappa += 0.45 * dk

        self._prev_mode = mode
        y_f = self._filt_y_e
        psi_f = self._filt_psi_e
        kappa_f = self._filt_kappa

        v_eff = max(1.0, abs(float(speed_mps)))
        wb_m = 0.33
        L_d = float(np.clip(0.82 + 0.22 * v_eff - 0.30 * min(1.2, abs(kappa_f)), 0.72, 2.20))
        y_eff = y_f * min(1.0, abs(y_f) / 0.04)
        raw_steer = math.atan(wb_m * kappa_f + (wb_m / (L_d * L_d)) * y_eff + (2.0 * 0.85 * wb_m / L_d) * psi_f)
        steer_rad = float(np.clip(raw_steer, -max_steer_rad, max_steer_rad))
        if self._bev_miss_count == 0 and self._has_bev_prev:
            steer_rad = 0.72 * steer_rad + 0.28 * self._prev_bev_steer
        self._has_bev_prev = True
        self._bev_miss_count = 0
        self._prev_bev_steer = steer_rad
        self.last_debug_bev = bev_vis

        return {
            "valid": True,
            "steer_rad": steer_rad,
            "lat_err_m": round(float(y_f), 3),
            "heading_err_rad": round(float(psi_f), 3),
            "far_heading_err_rad": round(float(self._filt_far_psi_e), 3),
            "curvature_1pm": round(float(kappa_f), 4),
            "mode": mode,
            "left_fit": left_fit,
            "right_fit": right_fit,
            "center_fit": center_fit,
            "bev_vis": bev_vis,
        }
