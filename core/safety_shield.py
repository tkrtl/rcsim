"""
Pure-NumPy 2D LiDAR Reactive Navigation (FTG + Disparity Extender) & TTC Safety Shield.

Contains zero camera, OpenCV, ONNX, or city-traffic dependencies. Shared by
``arenas/f1tenth/`` and any future pure-LiDAR racing node.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.types import ControlOutput
from core.vehicle_params import VehicleParams


class LidarSafetyShield:
    """Pure-LiDAR reactive controller, curved-corridor TTC brake, and recovery FSM."""

    def __init__(
        self,
        params: Optional[VehicleParams] = None,
        v_min_mps: float = 1.2,
        v_max_mps: Optional[float] = None,
        max_steer_rad: Optional[float] = None,
        max_lidar_range_m: float = 15.0,
        safety_margin_m: float = 0.08,
        disparity_thresh_m: float = 0.30,
        ttc_brake_sec: float = 0.28,
        k_steer: float = 2.4,
        d_lookahead_m: float = 4.5,
        max_steer_rate_rad_s: float = 2.8,
        car_width_m: Optional[float] = None,
        car_length_m: Optional[float] = None,
        tire_grip_mu: Optional[float] = None,
    ) -> None:
        self.params = params if params is not None else VehicleParams()
        self.wheelbase_m = max(0.15, float(self.params.wheelbase_m))
        self.car_width_m = max(0.15, float(self.params.car_width_m if car_width_m is None else car_width_m))
        self.car_length_m = max(0.20, float(self.params.car_length_m if car_length_m is None else car_length_m))
        self.tire_grip_mu = max(0.15, float(self.params.mu_nom if tire_grip_mu is None else tire_grip_mu))
        self.esc_lag_sec = max(0.0, float(self.params.esc_lag_sec))
        self.max_steer_rad = abs(float(self.params.max_steer_rad if max_steer_rad is None else max_steer_rad))
        self.max_steer_rate_rad_s = max(0.5, float(max_steer_rate_rad_s))
        self.v_min_mps = max(0.2, float(v_min_mps))
        self.v_max_mps = max(self.v_min_mps, float(self.params.v_max_mps if v_max_mps is None else v_max_mps))
        self.max_lidar_range_m = max(2.0, float(max_lidar_range_m))
        self.safety_margin_m = max(0.02, float(safety_margin_m))
        self.disparity_thresh_m = max(0.05, float(disparity_thresh_m))
        self.ttc_brake_sec = max(0.15, float(ttc_brake_sec))
        self.k_steer = max(0.1, float(k_steer))
        self.d_lookahead_m = max(1.0, float(d_lookahead_m))

        self.prev_steer_rad: float = 0.0
        self.last_cmd_throttle: float = 0.0
        self._has_prev_steer: bool = False
        self._prev_raw_steer_rad: float = 0.0
        self._steer_deriv_lpf: float = 0.0
        self._clock: float = 0.0

        # Recovery FSM state
        self.stall_accum_sec: float = 0.0
        self.recovery_remaining_sec: float = 0.0
        self._recovery_elapsed_sec: float = 0.0
        self._recovery_yaw_accum: float = 0.0
        self.recovery_cooldown_until: float = 0.0
        self.recovery_steer_sign: float = 1.0

    def reset(self) -> None:
        self.prev_steer_rad = 0.0
        self.last_cmd_throttle = 0.0
        self._has_prev_steer = False
        self._prev_raw_steer_rad = 0.0
        self._steer_deriv_lpf = 0.0
        self._clock = 0.0
        self.stall_accum_sec = 0.0
        self.recovery_remaining_sec = 0.0
        self._recovery_elapsed_sec = 0.0
        self._recovery_yaw_accum = 0.0
        self.recovery_cooldown_until = 0.0
        self.recovery_steer_sign = 1.0

    def preprocess_scan(
        self,
        ranges: np.ndarray,
        angle_min: float,
        angle_max: float,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        """Clean invalid LiDAR rays and apply edge-preserving median + MA smoothing."""
        num_rays = len(ranges)
        if num_rays < 10:
            return None
        angles = np.linspace(float(angle_min), float(angle_max), num_rays, dtype=np.float32)
        angle_inc = abs(float(angle_max) - float(angle_min)) / max(1, num_rays - 1)

        clean = np.array(ranges, dtype=np.float32)
        invalid = ~np.isfinite(clean) | (clean <= 0.03)
        clean[invalid] = self.max_lidar_range_m
        clean = np.clip(clean, 0.05, self.max_lidar_range_m)

        med_pad = np.pad(clean, (1, 1), mode="edge")
        med = np.median(np.stack((med_pad[:-2], med_pad[1:-1], med_pad[2:]), axis=0), axis=0).astype(np.float32)
        ma_w = 3 if len(clean) <= 360 else 5
        kernel = np.ones(ma_w, dtype=np.float32) / ma_w
        padded = np.pad(med, (ma_w // 2, ma_w // 2), mode="edge")
        proc = np.convolve(padded, kernel, mode="valid")
        return proc, angles, angle_inc

    @staticmethod
    def apply_disparity_extender(
        raw_ranges: np.ndarray,
        out_ranges: np.ndarray,
        angle_inc: float,
        half_width_m: float,
        disparity_thresh_m: float,
    ) -> None:
        """Read-only disparity scan extending close edges into ``out_ranges``."""
        n_fov = len(raw_ranges)
        if n_fov < 2:
            return
        diffs = np.diff(raw_ranges)
        step_angle = max(1e-4, float(angle_inc))
        for idx in np.where(np.abs(diffs) > disparity_thresh_m)[0]:
            if diffs[idx] > 0:
                r_near = max(0.15, float(raw_ranges[idx]))
                n_ext = max(1, int(math.ceil(math.atan2(half_width_m, r_near) / step_angle)))
                out_ranges[idx + 1 : min(n_fov, idx + 1 + n_ext)] = np.minimum(
                    out_ranges[idx + 1 : min(n_fov, idx + 1 + n_ext)], r_near
                )
            else:
                r_near = max(0.15, float(raw_ranges[idx + 1]))
                n_ext = max(1, int(math.ceil(math.atan2(half_width_m, r_near) / step_angle)))
                out_ranges[max(0, idx + 1 - n_ext) : idx + 1] = np.minimum(
                    out_ranges[max(0, idx + 1 - n_ext) : idx + 1], r_near
                )

    @staticmethod
    def mask_rivals_in_scan(
        proc_ranges: np.ndarray,
        angles: np.ndarray,
        rivals_rel_xy: List[Tuple[float, float]],
    ) -> float:
        """Carve opponent footprints into ``proc_ranges`` and return margin scale."""
        margin_scale = 1.0
        for ox, oy in rivals_rel_xy:
            opp_dist = math.hypot(float(ox), float(oy))
            if float(ox) > -0.25 and 0.2 < opp_dist < 5.0:
                opp_angle = math.atan2(float(oy), float(ox))
                opp_sector = np.abs(angles - opp_angle) < math.atan2(0.28, opp_dist)
                proc_ranges[opp_sector] = np.minimum(proc_ranges[opp_sector], opp_dist)
                margin_scale = max(margin_scale, 1.35)
        return margin_scale

    @staticmethod
    def estimate_corridor_clearance(proc_ranges: np.ndarray, angles: np.ndarray) -> Dict[str, float]:
        front_mask = (angles >= -math.radians(11.0)) & (angles <= math.radians(11.0))
        d_front = float(np.percentile(proc_ranges[front_mask], 20)) if np.any(front_mask) else 6.0

        left_mask = (angles >= math.radians(20.0)) & (angles <= math.radians(65.0))
        right_mask = (angles >= -math.radians(65.0)) & (angles <= -math.radians(20.0))
        d_left = float(np.percentile(proc_ranges[left_mask], 20)) if np.any(left_mask) else 1.2
        d_right = float(np.percentile(proc_ranges[right_mask], 20)) if np.any(right_mask) else 1.2

        corridor_w = max(0.5, d_left + d_right)
        center_bias = math.radians(5.0) * ((d_left - d_right) / corridor_w)
        left_rep = math.radians(16.0) * (max(0.0, (0.70 - d_left) / 0.70) ** 1.25)
        right_rep = math.radians(16.0) * (max(0.0, (0.70 - d_right) / 0.70) ** 1.25)
        corridor_bias = center_bias + (right_rep - left_rep)

        lf_mask = (angles >= math.radians(45.0)) & (angles <= math.radians(105.0))
        rf_mask = (angles >= -math.radians(105.0)) & (angles <= -math.radians(45.0))
        d_lf = float(np.percentile(proc_ranges[lf_mask], 15)) if np.any(lf_mask) else 3.0
        d_rf = float(np.percentile(proc_ranges[rf_mask], 15)) if np.any(rf_mask) else 3.0
        d_flank = min(d_lf, d_rf)

        fq_mask = (angles >= -math.radians(45.0)) & (angles <= math.radians(45.0))
        d_front_q = float(np.percentile(proc_ranges[fq_mask], 10)) if np.any(fq_mask) else 3.0

        eff_l = min(d_left, d_lf) if np.any(lf_mask) else d_left
        eff_r = min(d_right, d_rf) if np.any(rf_mask) else d_right
        return {
            "d_front_center": d_front,
            "d_left": d_left,
            "d_right": d_right,
            "corridor_bias": corridor_bias,
            "d_flank": d_flank,
            "d_front_q": d_front_q,
            "corridor_width_m": max(0.5, eff_l + eff_r),
        }

    @staticmethod
    def find_max_gap(
        open_mask: np.ndarray,
        ranges: np.ndarray,
        angles: Optional[np.ndarray] = None,
        ref_angle: Optional[float] = None,
    ) -> Tuple[int, int]:
        if len(open_mask) == 0:
            return 0, -1
        if not np.any(open_mask):
            idx = int(np.argmax(ranges))
            return idx, idx

        best_start = 0
        best_end = len(open_mask) - 1
        best_score = -1.0
        use_ref = angles is not None and ref_angle is not None and len(angles) == len(open_mask)

        cur_start: Optional[int] = None
        for i, is_open in enumerate(open_mask):
            if is_open and cur_start is None:
                cur_start = i
            elif not is_open and cur_start is not None:
                end_idx = i - 1
                mean_depth = float(np.mean(np.minimum(ranges[cur_start:i], 6.0)))
                score = (i - cur_start) * (0.6 + 0.4 * mean_depth)
                if use_ref and angles is not None and ref_angle is not None:
                    mid_ang = 0.5 * (float(angles[cur_start]) + float(angles[end_idx]))
                    score *= math.exp(-0.55 * abs(mid_ang - float(ref_angle)))
                    if abs(mid_ang) > math.radians(65.0):
                        score *= math.exp(-1.8 * (abs(mid_ang) - math.radians(65.0)))
                if score > best_score:
                    best_score = score
                    best_start, best_end = cur_start, end_idx
                cur_start = None

        if cur_start is not None:
            end_idx = len(open_mask) - 1
            mean_depth = float(np.mean(np.minimum(ranges[cur_start:], 6.0)))
            score = (len(open_mask) - cur_start) * (0.6 + 0.4 * mean_depth)
            if use_ref and angles is not None and ref_angle is not None:
                mid_ang = 0.5 * (float(angles[cur_start]) + float(angles[end_idx]))
                score *= math.exp(-0.55 * abs(mid_ang - float(ref_angle)))
                if abs(mid_ang) > math.radians(65.0):
                    score *= math.exp(-1.8 * (abs(mid_ang) - math.radians(65.0)))
            if score > best_score:
                best_score = score
                best_start, best_end = cur_start, end_idx

        if best_score < 0.0:
            idx = int(np.argmax(ranges))
            return idx, idx
        return best_start, best_end

    def select_gap_steering(
        self,
        fov_angles: np.ndarray,
        fov_ranges: np.ndarray,
        masked_ranges: np.ndarray,
        fov_limit: float,
        r_min: float,
        min_idx: int,
        d_front_center: float,
        d_left: float,
        d_right: float,
        corridor_bias: float,
        d_flank: float = 3.0,
    ) -> Tuple[float, float, bool]:
        open_mask = masked_ranges > 1.50
        if not np.any(open_mask):
            open_mask = masked_ranges >= max(0.35, 0.60 * float(np.max(masked_ranges)))

        passable_width_m = 0.0
        is_blockade = False
        if not np.any(open_mask):
            is_blockade = d_front_center < 2.0
            raw_steer = float(fov_angles[int(np.argmax(masked_ranges))]) + corridor_bias * 0.5
            if r_min < 1.35:
                ab = float(fov_angles[min_idx])
                if abs(ab) < math.radians(25.0):
                    side = (1.0 if ab >= 0.0 else -1.0) if abs(ab) >= math.radians(3.0) else (1.0 if d_left < d_right else -1.0)
                    raw_steer -= side * math.radians(16.0) * min(1.0, (1.35 - r_min) / 0.65)
            return raw_steer, passable_width_m, is_blockade

        ref_ang = 0.5 * self.prev_steer_rad
        b0, b1 = self.find_max_gap(open_mask, masked_ranges, angles=fov_angles, ref_angle=ref_ang)
        gap_slice = masked_ranges[b0 : b1 + 1]
        if len(gap_slice) <= 0:
            return float(fov_angles[int(np.argmax(fov_ranges))]) + corridor_bias, 0.0, False

        gap_angles = fov_angles[b0 : b1 + 1]
        gap_depth = min(6.0, float(np.median(gap_slice)))
        if b0 > 0 and b1 < len(fov_ranges) - 1:
            r_lo, r_hi = max(0.10, float(fov_ranges[b0 - 1])), max(0.10, float(fov_ranges[b1 + 1]))
            a_lo, a_hi = float(fov_angles[b0 - 1]), float(fov_angles[b1 + 1])
            passable_width_m = min(
                12.0,
                math.hypot(r_hi * math.cos(a_hi) - r_lo * math.cos(a_lo), r_hi * math.sin(a_hi) - r_lo * math.sin(a_lo)),
            )
        else:
            half_span = min(abs(float(fov_angles[b1] - fov_angles[b0])) / 2.0, math.radians(75.0))
            passable_width_m = min(12.0, 2.0 * gap_depth * math.sin(half_span))

        if passable_width_m < 0.78 and d_front_center < 2.0:
            raw_steer = corridor_bias
            if r_min < 1.35:
                ab = float(fov_angles[min_idx])
                if abs(ab) < math.radians(25.0):
                    side = (1.0 if ab >= 0.0 else -1.0) if abs(ab) >= math.radians(3.0) else (1.0 if d_left < d_right else -1.0)
                    raw_steer -= side * math.radians(16.0) * min(1.0, (1.35 - r_min) / 0.65)
            return raw_steer, passable_width_m, True

        capped = np.minimum(gap_slice, 6.0)
        w_depths = capped * (1.0 - 0.18 * (np.abs(gap_angles - ref_ang) / fov_limit))
        seed = int(np.argmax(w_depths))
        thresh = 0.94 * float(np.max(w_depths))
        lo = seed
        while lo > 0 and w_depths[lo - 1] >= thresh:
            lo -= 1
        hi = seed
        while hi + 1 < len(w_depths) and w_depths[hi + 1] >= thresh:
            hi += 1
        pw = w_depths[lo : hi + 1]
        best_ang = float(np.sum(gap_angles[lo : hi + 1] * pw) / np.sum(pw)) if float(np.sum(pw)) > 1e-6 else float(gap_angles[seed])

        c_sq = capped * capped
        wc = c_sq * c_sq * c_sq
        wc_sum = float(np.sum(wc))
        gap_center_ang = float(np.sum(gap_angles * wc) / wc_sum) if wc_sum > 1e-6 else 0.5 * (float(gap_angles[0]) + float(gap_angles[-1]))
        base_steer = 0.60 * best_ang + 0.40 * gap_center_ang

        bias_eff = corridor_bias
        if d_flank < 0.55 and abs(d_left - d_right) > 0.05:
            rep = math.radians(5.0) * ((0.55 - d_flank) / 0.55)
            bias_eff += rep if d_left > d_right else -rep
        if min(d_left, d_right, d_flank) >= 0.55 and gap_depth > 2.2 and (base_steer * bias_eff < 0.0):
            att = float(np.clip((abs(base_steer) - math.radians(5.0)) / math.radians(10.0), 0.0, 1.0))
            bias_eff *= 1.0 - 0.70 * att
        return base_steer + bias_eff, passable_width_m, is_blockade

    def estimate_curved_corridor_clearance(
        self,
        proc_ranges: np.ndarray,
        angles: np.ndarray,
        steer_rad: float,
        r_min: float,
    ) -> Tuple[float, float, float]:
        corridor_half = math.radians(11.0)
        c_mask = (angles >= steer_rad - corridor_half) & (angles <= steer_rad + corridor_half)
        c_rngs = proc_ranges[c_mask]
        d_corridor = float(np.percentile(c_rngs, 20)) if len(c_rngs) > 0 else r_min
        cone_min = float(np.min(c_rngs)) if len(c_rngs) > 0 else r_min
        d_min_corridor = cone_min
        d_curve_open = min(6.0, d_corridor)
        if len(proc_ranges) > 0:
            front_oh = 0.5 * self.car_length_m
            kappa = math.tan(steer_rad) / self.wheelbase_m
            fwd = (angles >= -math.radians(55.0)) & (angles <= math.radians(55.0))
            if np.any(fwd):
                rp, ap = proc_ranges[fwd], angles[fwd]
                xp, yp = rp * np.cos(ap), rp * np.sin(ap)
                if abs(kappa) > 1e-3:
                    rad_r = 1.0 / kappa
                    arc_err = np.abs(np.hypot(xp, yp - rad_r) - abs(rad_r))
                    outer_r = math.hypot(front_oh, abs(rad_r) + 0.5 * self.car_width_m + 0.04)
                    oh_extra = max(0.0, outer_r - (abs(rad_r) + 0.5 * self.car_width_m + 0.04))
                else:
                    arc_err = np.abs(yp - 0.5 * kappa * xp * xp)
                    oh_extra = 0.0
                tube_hw = 0.5 * self.car_width_m + 0.02 + (oh_extra if abs(steer_rad) > 0.08 else 0.0)
                if abs(steer_rad) > 0.06:
                    in_tube = (xp > 0.05) & (rp < 2.2) & (arc_err < tube_hw)
                    if np.any(in_tube):
                        d_min_corridor = float(np.min(rp[in_tube]))
                in_pred = (xp > 0.15) & (arc_err < (0.30 + oh_extra))
                if np.any(in_pred):
                    d_curve_open = min(6.0, float(np.min(rp[in_pred])))
        return d_corridor, d_min_corridor, d_curve_open

    def compute_ttc_and_brake(
        self,
        d_min_corridor: float,
        current_speed_mps: float,
        passable_width_m: float,
        dt: float,
    ) -> Tuple[float, bool]:
        v_eff = max(0.10, abs(float(current_speed_mps)))
        ttc_sec = float(d_min_corridor) / v_eff
        v_pos = max(0.0, float(current_speed_mps))
        d_stop = v_pos * (self.esc_lag_sec + float(dt)) + (v_pos * v_pos) / (2.0 * 8.0) + 0.25
        d_gate = max(0.58, d_stop)
        is_emergency = False
        if ttc_sec < self.ttc_brake_sec and current_speed_mps > 0.5:
            if d_min_corridor < d_gate or (passable_width_m < 0.55 and d_min_corridor < max(0.68, d_stop)):
                is_emergency = True
        elif d_min_corridor < 0.27:
            is_emergency = True
        return ttc_sec, is_emergency

    def compute_safe_speed(
        self,
        steer_rad: float,
        current_speed_mps: float,
        d_corridor: float,
        d_curve_open: float,
        d_flank: float,
        d_front_q: float,
        corridor_width_m: float,
        r_min: float,
        passable_width_m: float,
        is_blockade: bool,
        dt: float,
        mu_override: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        dt_safe = max(0.002, min(0.20, float(dt)))
        lag_sec = self.esc_lag_sec + dt_safe
        lag_dist = max(0.0, float(current_speed_mps)) * lag_sec

        dist_factor = min(1.0, max(0.20, d_corridor / self.d_lookahead_m))
        if passable_width_m >= 0.85 and d_corridor > 2.4 and r_min > 1.0:
            dist_factor = max(dist_factor, 0.72)
        steer_factor = math.exp(-self.k_steer * abs(steer_rad))

        if is_blockade:
            v_target = 1.20
        else:
            v_target = self.v_min_mps + (self.v_max_mps - self.v_min_mps) * steer_factor * dist_factor

        v_target = min(v_target, math.sqrt(2.0 * 3.5 * max(0.10, d_corridor - 0.42 - lag_dist)))

        # Width-adaptive curved braking
        w = float(corridor_width_m)
        if w < 2.40:
            t = float(np.clip((w - 1.20) / 1.20, 0.0, 1.0))
            er = float(np.clip((d_curve_open - 1.25) / 0.85, 0.0, 1.0))
            c_dec, c_mar, trig = 3.80 - 1.15 * (1.0 - t) * er, 0.55 + 0.22 * (1.0 - t) * er, 4.50 + 0.65 * (1.0 - t) + lag_dist
        else:
            t = float(np.clip((w - 2.40) / 1.20, 0.0, 1.0))
            op = float(np.clip((d_curve_open - 1.95) / 0.65, 0.0, 1.0))
            c_dec, c_mar, trig = 3.80 + 1.20 * t * op, 0.55 - 0.10 * t * op, 4.50 - 0.90 * t + lag_dist
        if d_curve_open < trig:
            v_target = min(v_target, math.sqrt(2.0 * c_dec * max(0.25, d_curve_open - c_mar - lag_dist)))

        if d_front_q < 1.35 and d_flank < 0.70:
            f_cap = min(2.85, 1.85 + 1.35 * max(0.0, d_front_q - 0.35))
            if d_flank < 0.50:
                f_cap = min(f_cap, 2.30)
            v_target = min(v_target, f_cap)

        # Friction-circle lateral grip cap
        mu_eff = max(0.15, float(self.tire_grip_mu if mu_override is None else mu_override))
        kappa = abs(math.tan(float(steer_rad))) / self.wheelbase_m
        a_max = max(1.0, mu_eff * self.params.gravity)
        v_ss = math.sqrt(a_max / max(0.05, kappa))
        v_eff = min(v_target, v_ss)
        dt_eff = max(0.18, dt_safe + self.esc_lag_sec)
        if v_eff < current_speed_mps - 0.05:
            a_lon = min(0.80 * a_max, (current_speed_mps - v_eff) / dt_eff)
        elif v_eff > current_speed_mps + 0.05:
            a_lon = min(4.5, (v_eff - current_speed_mps) / max(0.20, dt_eff))
        else:
            a_lon = 0.0
        long_sq = min(a_lon * a_lon, 0.70 * a_max * a_max)
        v_grip = math.sqrt(math.sqrt(max(0.5, a_max * a_max - long_sq)) / max(0.05, kappa))
        v_target = float(np.clip(min(v_target, v_grip), 0.0, self.v_max_mps))

        speed_err = v_target - current_speed_mps
        if v_target <= 0.05:
            throttle_norm, brake_norm = 0.0, float(np.clip(0.35 + max(0.0, current_speed_mps) / 4.0, 0.35, 0.95))
        elif v_target < current_speed_mps - 0.35:
            throttle_norm, brake_norm = 0.0, float(np.clip((current_speed_mps - v_target) / 4.0, 0.15, 0.90))
        else:
            throttle_norm = float(np.clip((v_target / max(1.0, self.v_max_mps)) * 0.55 + 0.18 * speed_err, 0.10, 0.95))
            brake_norm = 0.0
        self.last_cmd_throttle = throttle_norm
        return v_target, throttle_norm, brake_norm

    def step_recovery_fsm(
        self,
        dt: float,
        proc_ranges: np.ndarray,
        angles: np.ndarray,
        current_speed_mps: float,
    ) -> Optional[ControlOutput]:
        now = self._clock
        if self.recovery_remaining_sec > 0.0:
            self.recovery_remaining_sec -= dt
            self._recovery_elapsed_sec += dt
            fc = (angles >= -math.radians(15.0)) & (angles <= math.radians(15.0))
            front_clr = float(np.percentile(proc_ranges[fc], 20)) if np.any(fc) else 0.0
            if (self._recovery_elapsed_sec >= 0.25 and front_clr > 1.35) or self.recovery_remaining_sec <= 0.0:
                self.recovery_remaining_sec = 0.0
                self._recovery_elapsed_sec = 0.0
                self._recovery_yaw_accum = 0.0
                self.recovery_cooldown_until = now + 1.6
                if front_clr > 1.35:
                    return None
            if self._recovery_yaw_accum >= math.radians(28.0):
                rev_steer = 0.0
            else:
                rev_steer = self.recovery_steer_sign * (0.55 * self.max_steer_rad)
                self._recovery_yaw_accum += abs(float(current_speed_mps) / self.wheelbase_m * math.tan(rev_steer)) * dt
            self.last_cmd_throttle = -0.42
            return ControlOutput(
                steering_rad=rev_steer,
                steering_norm=float(np.clip(rev_steer / self.max_steer_rad, -1.0, 1.0)),
                target_speed_mps=-0.85,
                throttle_norm=-0.42,
                brake_norm=0.0,
                ttc_sec=9.9,
                min_front_dist_m=float(np.min(proc_ranges)),
                emergency_brake=False,
                in_recovery=True,
                status_text=f"F1TENTH RECOVERY: {self.recovery_remaining_sec:.1f}s",
            )

        min_any = float(np.min(proc_ranges))
        scraping = min_any < 0.36 and current_speed_mps < 1.25
        stalled = abs(current_speed_mps) < 0.22 and min_any < 0.65
        if (
            now >= self.recovery_cooldown_until
            and (self.last_cmd_throttle > 0.08 or (self.last_cmd_throttle < -0.5 and min_any < 0.55))
            and (stalled or scraping)
        ):
            self.stall_accum_sec += dt * (2.0 if scraping else 1.0)
            if self.stall_accum_sec >= 0.45:
                self.stall_accum_sec = 0.0
                self.recovery_remaining_sec = 0.60
                self._recovery_elapsed_sec = 0.0
                self._recovery_yaw_accum = 0.0
                lm = float(np.mean(proc_ranges[angles > 0.15])) if np.any(angles > 0.15) else 1.0
                rm = float(np.mean(proc_ranges[angles < -0.15])) if np.any(angles < -0.15) else 1.0
                self.recovery_steer_sign = -1.0 if lm >= rm else 1.0
                self.last_cmd_throttle = -0.42
                rev_steer = self.recovery_steer_sign * (0.55 * self.max_steer_rad)
                return ControlOutput(
                    steering_rad=rev_steer,
                    steering_norm=float(np.clip(rev_steer / self.max_steer_rad, -1.0, 1.0)),
                    target_speed_mps=-0.85,
                    throttle_norm=-0.42,
                    brake_norm=0.0,
                    ttc_sec=9.9,
                    min_front_dist_m=min_any,
                    emergency_brake=False,
                    in_recovery=True,
                    status_text="F1TENTH STALL -> RECOVERY STARTED",
                )
        else:
            self.stall_accum_sec = max(0.0, self.stall_accum_sec - 1.5 * dt)
        return None

    def _smooth_and_limit_steer(self, raw_steer_rad: float, dt: float, r_min: float = 2.0) -> Tuple[float, float]:
        dt_safe = max(0.002, min(0.20, float(dt)))
        if self._has_prev_steer:
            raw_ds = float(np.clip((raw_steer_rad - self._prev_raw_steer_rad) / dt_safe, -8.0, 8.0))
            self._steer_deriv_lpf += (1.0 - math.exp(-dt_safe / 0.08)) * (raw_ds - self._steer_deriv_lpf)
            if r_min > 0.9:
                raw_steer_rad += float(np.clip(0.045 * self._steer_deriv_lpf, -math.radians(3.5), math.radians(3.5)))
        else:
            self._steer_deriv_lpf = 0.0
        self._prev_raw_steer_rad = raw_steer_rad
        target = float(np.clip(raw_steer_rad, -self.max_steer_rad, self.max_steer_rad))
        tau_steer = 0.030 if r_min < 0.95 else 0.065
        if r_min < 0.65:
            slew_mult = 2.30
        elif r_min < 0.90:
            slew_mult = 1.50
        else:
            slew_mult = 1.0
        max_delta = self.max_steer_rate_rad_s * slew_mult * dt_safe
        if not self._has_prev_steer:
            ema_cold = 0.80 if r_min < 0.95 else 0.75
            steer = float(np.clip(ema_cold * target, -self.max_steer_rad, self.max_steer_rad))
            self._has_prev_steer = True
        else:
            alpha = 1.0 - math.exp(-dt_safe / tau_steer)
            steer = self.prev_steer_rad + alpha * (target - self.prev_steer_rad)
            steer = float(np.clip(steer, self.prev_steer_rad - max_delta, self.prev_steer_rad + max_delta))
        steer = float(np.clip(steer, -self.max_steer_rad, self.max_steer_rad))
        self.prev_steer_rad = steer
        return steer, float(np.clip(steer / max(0.05, self.max_steer_rad), -1.0, 1.0))

    def compute_reactive_control(
        self,
        ranges: np.ndarray,
        angle_min: float,
        angle_max: float,
        current_speed_mps: float,
        dt: float = 0.02,
        rivals_rel_xy: Optional[List[Tuple[float, float]]] = None,
        mu_override: Optional[float] = None,
    ) -> ControlOutput:
        """Full pure-LiDAR reactive FTG + disparity extender + TTC safety loop."""
        dt_safe = max(0.002, min(0.20, float(dt)))
        self._clock += dt_safe
        prep = self.preprocess_scan(ranges, angle_min, angle_max)
        if prep is None:
            return ControlOutput(
                steering_rad=0.0,
                steering_norm=0.0,
                target_speed_mps=0.0,
                throttle_norm=0.0,
                brake_norm=0.5,
                ttc_sec=0.0,
                min_front_dist_m=0.0,
                emergency_brake=True,
                in_recovery=False,
                status_text="F1TENTH INVALID SCAN",
            )
        proc, angles, angle_inc = prep
        margin_scale = self.mask_rivals_in_scan(proc, angles, rivals_rel_xy) if rivals_rel_xy else 1.0

        rec = self.step_recovery_fsm(dt_safe, proc, angles, current_speed_mps)
        if rec is not None:
            return rec

        fov_limit = math.radians(78.0)
        fov_idx = np.where((angles >= -fov_limit) & (angles <= fov_limit))[0]
        fov_ranges = proc[fov_idx].copy()
        fov_angles = angles[fov_idx]
        raw_fov = fov_ranges.copy()

        base_hw = 0.5 * self.car_width_m + self.safety_margin_m
        eff_hw = min(
            0.38,
            max(base_hw, min(0.34, base_hw + 0.06 + 0.012 * max(0.0, float(current_speed_mps)))) * margin_scale,
        )
        self.apply_disparity_extender(raw_fov, fov_ranges, angle_inc, eff_hw, self.disparity_thresh_m)

        min_idx = int(np.argmin(raw_fov))
        r_min = max(0.12, float(raw_fov[min_idx]))
        masked = fov_ranges.copy()
        if r_min < 0.90:
            b_scale = float(np.clip((0.90 - r_min) / 0.25, 0.0, 1.0))
            eff_bw = 0.21 * b_scale
            if eff_bw >= 0.02:
                b_ang = math.asin(min(0.90, eff_bw / r_min))
                b_rays = max(1, int(math.ceil(b_ang / max(1e-4, angle_inc))))
                masked[max(0, min_idx - b_rays) : min(len(masked), min_idx + b_rays + 1)] = 0.0

        cor = self.estimate_corridor_clearance(proc, angles)
        raw_steer, passable_w, is_blockade = self.select_gap_steering(
            fov_angles=fov_angles,
            fov_ranges=fov_ranges,
            masked_ranges=masked,
            fov_limit=fov_limit,
            r_min=r_min,
            min_idx=min_idx,
            d_front_center=cor["d_front_center"],
            d_left=cor["d_left"],
            d_right=cor["d_right"],
            corridor_bias=cor["corridor_bias"],
            d_flank=cor["d_flank"],
        )
        steer_rad, steer_norm = self._smooth_and_limit_steer(raw_steer, dt_safe, r_min=r_min)
        d_cor, d_min_cor, d_curve_open = self.estimate_curved_corridor_clearance(proc, angles, steer_rad, r_min)
        ttc_sec, is_emergency = self.compute_ttc_and_brake(d_min_cor, current_speed_mps, passable_w, dt_safe)
        if is_emergency:
            self.last_cmd_throttle = -1.0
            return ControlOutput(
                steering_rad=round(steer_rad, 4),
                steering_norm=round(steer_norm, 4),
                target_speed_mps=0.0,
                throttle_norm=-1.0,
                brake_norm=1.0,
                ttc_sec=round(ttc_sec, 2),
                min_front_dist_m=round(d_min_cor, 2),
                emergency_brake=True,
                in_recovery=False,
                status_text=f"F1TENTH TTC BRAKE ({ttc_sec:.2f}s, {d_min_cor:.2f}m)",
            )

        v_target, thr, brk = self.compute_safe_speed(
            steer_rad=steer_rad,
            current_speed_mps=current_speed_mps,
            d_corridor=d_cor,
            d_curve_open=d_curve_open,
            d_flank=cor["d_flank"],
            d_front_q=cor["d_front_q"],
            corridor_width_m=cor["corridor_width_m"],
            r_min=r_min,
            passable_width_m=passable_w,
            is_blockade=is_blockade,
            dt=dt_safe,
            mu_override=mu_override,
        )
        status = f"F1TENTH FTG (GAP={passable_w:.2f}m)" if not is_blockade else "F1TENTH FTG (BLOCKADE)"
        return ControlOutput(
            steering_rad=round(steer_rad, 4),
            steering_norm=round(steer_norm, 4),
            target_speed_mps=round(v_target, 3),
            throttle_norm=round(thr, 4),
            brake_norm=round(brk, 4),
            ttc_sec=round(ttc_sec, 2),
            min_front_dist_m=round(d_min_cor, 2),
            emergency_brake=False,
            in_recovery=False,
            status_text=status,
        )
