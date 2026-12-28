"""
Isolated DonkeyCar Virtual Race League Brain (SDSandbox TCP 9091).

ZERO MPCC / SQP / MAP / 4S-DARE-LQR / ``CityRoadGraph`` / ``slam_mapper`` /
``onnxruntime`` (unless caller explicitly injects a pluggable ``detector``).

Stack:
- Standalone monocular symmetric 2D ridge painted-lane tracker (yellow/white)
- ``BevWhiteLineTracker`` fallback when ridge lines drop below 3 rows
- Optional ``LidarSafetyShield`` obstacle avoidance + stall/hit recovery
- Optional pluggable ``detector=None`` hook for YOLO/custom sign detection
"""

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import load_config
from core.safety_shield import LidarSafetyShield
from core.types import ControlOutput, VisualDetection
from core.vehicle_params import VehicleParams
from perception_modules.bev_lane_tracker import BevWhiteLineTracker


class _NullDetector:
    active_provider: str = "NONE"
    last_infer_ms: float = 0.0
    has_stage2_cls: bool = False


class DonkeyBrain:
    """Lean monocular-first autonomous brain for DonkeyCar / SDSandbox TCP 9091."""

    def __init__(
        self,
        v_max_mps: Optional[float] = None,
        max_steer_rad: Optional[float] = None,
        cfg: Optional[Dict[str, Any]] = None,
        detector: Optional[Any] = None,
        strict_sensor_only: bool = True,
    ) -> None:
        self.cfg: Dict[str, Any] = load_config() if cfg is None else cfg
        veh_cfg = self.cfg.get("vehicle", {}) or {}
        ctrl_cfg = self.cfg.get("control", {}) or {}

        self.wheelbase_m = max(0.15, float(veh_cfg.get("wheelbase_m", 0.32)))
        self.max_steer_rad = (
            abs(float(max_steer_rad))
            if max_steer_rad is not None
            else math.radians(
                min(
                    float(veh_cfg.get("max_steer_deg", 26.0)),
                    float(ctrl_cfg.get("max_steer_deg", 26.0)),
                )
            )
        )
        self.v_min_mps = float(ctrl_cfg.get("v_min_mps", 1.2))
        self.v_max_mps = float(ctrl_cfg.get("v_max_mps", 6.5) if v_max_mps is None else v_max_mps)
        self.throttle_max = float(ctrl_cfg.get("throttle_max", 0.50))
        self.strict_sensor_only = bool(strict_sensor_only)

        self.detector = detector if detector is not None else _NullDetector()
        self.bev_tracker = BevWhiteLineTracker(cfg=self.cfg)
        self.last_bev_info: Optional[Dict[str, Any]] = None
        params = VehicleParams(
            wheelbase_m=self.wheelbase_m,
            max_steer_rad=self.max_steer_rad,
            v_max_mps=self.v_max_mps,
        )
        self.safety_shield = LidarSafetyShield(
            params=params,
            v_min_mps=self.v_min_mps,
            v_max_mps=self.v_max_mps,
            max_steer_rad=self.max_steer_rad,
        )

        self._prev_steer_norm: float = 0.0
        self._prev_vis_steer: float = 0.0
        self._prev_cte: float = 0.0
        self.last_cmd_throttle: float = 0.0
        self._stall_accum_sec: float = 0.0
        self._recovery_remaining_sec: float = 0.0
        self._recovery_cooldown_until: float = 0.0
        self._recovery_steer_sign: float = 1.0
        self._clock: float = 0.0
        self._last_step_ts: float = time.monotonic()
        self._launch_grace_until: float = 0.0

    def reset_launch_grace(self, duration_sec: float = 2.0) -> None:
        self._launch_grace_until = self._clock + max(0.0, float(duration_sec))
        self._stall_accum_sec = 0.0

    def reset(self) -> None:
        self.safety_shield.reset()
        self.last_bev_info = None
        self._prev_steer_norm = 0.0
        self._prev_vis_steer = 0.0
        self._prev_cte = 0.0
        self.last_cmd_throttle = 0.0
        self._stall_accum_sec = 0.0
        self._recovery_remaining_sec = 0.0
        self._recovery_cooldown_until = 0.0
        self._recovery_steer_sign = 1.0
        self._clock = 0.0
        self._last_step_ts = time.monotonic()
        self._launch_grace_until = 0.0

    def close(self) -> None:
        closer: Optional[Callable[[], Any]] = getattr(self.detector, "close", None)
        if callable(closer):
            closer()

    @staticmethod
    def _symmetric_ridge_2d(img_f: np.ndarray, dx: int, dy: int) -> np.ndarray:
        """Two-sided horizontal/vertical ridge filter isolating thin painted lane lines."""
        h, w = img_f.shape
        fl_l = np.pad(img_f, ((0, 0), (dx, 0)), mode="edge")[:, :w]
        fl_r = np.pad(img_f, ((0, 0), (0, dx)), mode="edge")[:, dx:]
        ridge_h = np.minimum(img_f - fl_l, img_f - fl_r)

        fl_u = np.pad(img_f, ((dy, 0), (0, 0)), mode="edge")[:h, :]
        fl_d = np.pad(img_f, ((0, dy), (0, 0)), mode="edge")[dy:, :]
        ridge_v = np.minimum(img_f - fl_u, img_f - fl_d)
        return np.maximum(ridge_h, ridge_v)

    def _extract_lane_vision(
        self,
        frame_bgr: Optional[np.ndarray],
        bev_res: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, float, float]:
        if frame_bgr is None or frame_bgr.size == 0:
            self.last_bev_info = None
            return 0.0, 0.0, 0.0

        if bev_res is None:
            bev_res = self.bev_tracker.process_frame(frame_bgr, max_steer_rad=self.max_steer_rad)
        self.last_bev_info = bev_res

        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        rb = frame_bgr[:, :, 2].astype(np.float32) - frame_bgr[:, :, 0].astype(np.float32)

        dx_s = max(3, int(round(w * 0.025)))
        dx_l = max(6, int(round(w * 0.056)))
        dy_s = max(3, int(round(h * 0.035)))
        rg_g = np.maximum(self._symmetric_ridge_2d(gray, dx_s, dy_s), self._symmetric_ridge_2d(gray, dx_l, dy_s + 2))
        rg_rb = np.maximum(self._symmetric_ridge_2d(rb, dx_s, dy_s), self._symmetric_ridge_2d(rb, dx_l, dy_s + 2))

        yellow = (rg_rb >= 24.0) & (rb >= 52.0) & (s_ch >= 85) & (v_ch >= 85) & (h_ch >= 14) & (h_ch <= 36)

        y_h = h * 0.36
        y_top = max(8, int(h * 0.42))
        y_bot = min(h - 3, int(h * 0.92))
        step = max(2, int(round(h * 0.017)))
        mid_x = w * 0.5
        max_blob_w = max(8, int(w * 0.16))

        y_road_pts = 0
        for y in range(int(h * 0.54), y_bot, step):
            ys_row = np.where(yellow[y])[0]
            if len(ys_row) == 0:
                continue
            sp = np.where(np.diff(ys_row) > 3)[0] + 1
            for c in np.split(ys_row, sp):
                if 2 <= len(c) <= max_blob_w:
                    cx = float(np.mean(c))
                    if y >= int(h * 0.64) or cx < w * 0.85:
                        y_road_pts += len(c)
        has_yellow_lane = y_road_pts >= 55

        is_green = (h_ch >= 35) & (h_ch <= 90) & (s_ch >= 52)
        if has_yellow_lane:
            white = (~yellow) & (~is_green) & (
                ((rg_g >= 18.0) & (gray >= 82.0) & (s_ch <= 105))
                | ((v_ch >= 210) & (s_ch <= 48) & (rg_g >= 10.0))
            )
        else:
            white = (~yellow) & (~is_green) & (rg_g >= 35.0) & (v_ch >= 165) & (s_ch <= 55)

        mask = (white | yellow).astype(np.uint8) * 255
        for y in range(h):
            xs = np.where(mask[y] > 0)[0]
            if len(xs) == 0:
                continue
            if len(xs) > int(w * 0.34):
                mask[y, :] = 0
                continue
            splits = np.where(np.diff(xs) > 3)[0] + 1
            if sum(1 for c in np.split(xs, splits) if len(c) >= 4) >= 5:
                mask[y, :] = 0

        k_prior = (2.30 if has_yellow_lane else 4.35) * (w / 160.0)
        k_min = (1.60 if has_yellow_lane else 2.60) * (w / 160.0)
        k_max = (3.40 if has_yellow_lane else 5.20) * (w / 160.0)

        prev_xl: Optional[float] = None
        prev_xr: Optional[float] = None
        prev_y_l: Optional[int] = None
        prev_y_r: Optional[int] = None
        raw_rows: List[Tuple[int, Optional[float], Optional[float], float]] = []

        for y in range(y_bot, y_top - 1, -step):
            frac = (y - y_top) / max(1.0, float(y_bot - y_top))
            nom_w_prior = k_prior * max(5.0, float(y) - y_h)
            xs = np.where(mask[y] > 0)[0]
            if len(xs) == 0:
                continue
            splits = np.where(np.diff(xs) > 3)[0] + 1
            clusters = [c for c in np.split(xs, splits) if 2 <= len(c) <= max_blob_w]
            if not clusters:
                continue

            ys_c: List[float] = []
            ws_c: List[float] = []
            for c in clusters:
                cx = float(np.mean(c))
                if float(np.mean(yellow[y, c])) > 0.35:
                    ys_c.append(cx)
                else:
                    ws_c.append(cx)

            xl: Optional[float] = None
            xr: Optional[float] = None
            if has_yellow_lane:
                if ys_c:
                    if prev_xl is not None:
                        dy_l = min(3, max(1, (prev_y_l - y) // step)) if prev_y_l is not None else 1
                        cands = [x for x in ys_c if (prev_xl - 14 * dy_l) <= x <= (prev_xl + 16 * dy_l)]
                        xl = min(cands, key=lambda x: abs(x - (prev_xl + 3.0 * dy_l))) if cands else None
                    else:
                        xl = max(ys_c)
                ref_l = xl if xl is not None else prev_xl
                min_gap = max(14.0, nom_w_prior * 0.45)
                right_ws = [
                    x
                    for x in ws_c
                    if (ref_l is None and x >= mid_x * 0.75) or (ref_l is not None and x > ref_l + min_gap)
                ]
                if right_ws:
                    if prev_xr is not None:
                        dy_r = min(3, max(1, (prev_y_r - y) // step)) if prev_y_r is not None else 1
                        rc = [x for x in right_ws if (prev_xr - 14 * dy_r) <= x <= (prev_xr + 14 * dy_r)]
                        xr = min(rc, key=lambda x: abs(x - (prev_xr - 3.0 * dy_r))) if rc else None
                    else:
                        xr = min(right_ws)
            else:
                all_ws = sorted(ws_c)
                min_gap = max(14.0, nom_w_prior * 0.35)
                if prev_xl is not None:
                    dy_l = min(2, max(1, (prev_y_l - y) // step)) if prev_y_l is not None else 1
                    cands = [
                        x
                        for x in all_ws
                        if (prev_xl - 14 * dy_l) <= x <= (prev_xl + 16 * dy_l)
                        and (prev_xr is None or x < prev_xr - min_gap)
                    ]
                    if cands:
                        xl = min(cands, key=lambda x: abs(x - (prev_xl + 4.0 * dy_l)))
                if prev_xr is not None:
                    dy_r = min(2, max(1, (prev_y_r - y) // step)) if prev_y_r is not None else 1
                    ref_xl = xl if xl is not None else prev_xl
                    cands = [
                        x
                        for x in all_ws
                        if (prev_xr - 16 * dy_r) <= x <= (prev_xr + 14 * dy_r)
                        and (ref_xl is None or x > ref_xl + min_gap)
                    ]
                    if cands:
                        xr = min(cands, key=lambda x: abs(x - (prev_xr - 4.0 * dy_r)))
                if y >= int(h * 0.54):
                    if xl is None and prev_xl is None:
                        lefts = [x for x in all_ws if x < mid_x and (xr is None or x < xr - min_gap)]
                        if lefts:
                            xl = max(lefts)
                    if xr is None and prev_xr is None:
                        rights = [x for x in all_ws if x >= mid_x and (xl is None or x > xl + min_gap)]
                        if rights:
                            xr = min(rights)

            if xl is not None:
                prev_xl, prev_y_l = xl, y
            if xr is not None:
                prev_xr, prev_y_r = xr, y
            if xl is not None or xr is not None:
                raw_rows.append((y, xl, xr, frac))

        both_ks = [
            (xr - xl) / max(5.0, float(y) - y_h)
            for (y, xl, xr, _) in raw_rows
            if xl is not None and xr is not None and (xr - xl) >= 12.0
        ]
        k_eff = float(np.clip(np.median(both_ks), k_min, k_max)) if len(both_ks) >= 2 else k_prior

        u_rows: List[Tuple[int, float, float, float]] = []
        for y, xl, xr, frac in raw_rows:
            nom_w = max(20.0 * (w / 160.0), k_eff * max(5.0, float(y) - y_h))
            if xl is not None and xr is not None and (xr - xl) >= max(12.0, nom_w * 0.35):
                xc, w_row = 0.5 * (xl + xr), 2.0
            elif xl is not None:
                xc, w_row = xl + 0.5 * nom_w, 1.25
            elif xr is not None:
                xc, w_row = xr - 0.5 * nom_w, 1.25
            else:
                continue
            u_err = float(np.clip((mid_x - xc) / nom_w, -1.6, 1.6))
            look_w = 0.65 + 2.2 * ((1.0 - frac) ** 1.4)
            u_rows.append((y, u_err, w_row, w_row * look_w))

        if len(u_rows) < 3:
            if bev_res.get("valid"):
                bev_steer_norm = float(np.clip(bev_res["steer_rad"] / max(0.20, self.max_steer_rad), -1.0, 1.0))
                bev_turn_sev = (
                    abs(math.degrees(float(bev_res.get("heading_err_rad", 0.0))))
                    + abs(float(bev_res.get("lat_err_m", 0.0))) * 18.0
                )
                return bev_steer_norm, bev_turn_sev, 0.80
            return 0.0, 0.0, 0.0

        us = np.array([r[1] for r in u_rows], dtype=np.float32)
        if len(us) >= 5:
            us_f = us.copy()
            us_f[1:-1] = np.median(np.stack([us[:-2], us[1:-1], us[2:]], axis=0), axis=0)
            us_f[-1] = float(np.clip(us_f[-1], us_f[-2] - 0.40, us_f[-2] + 0.40))
        else:
            us_f = us
        w_rows = np.array([r[2] for r in u_rows], dtype=np.float32)
        ws = np.array([r[3] for r in u_rows], dtype=np.float32)
        u_weighted = float(np.sum(us_f * ws) / np.sum(ws))

        n_top = max(2, len(u_rows) // 4)
        n_bot = max(2, len(u_rows) // 3)
        u_top = float(np.sum(us_f[-n_top:] * w_rows[-n_top:]) / max(1e-6, float(np.sum(w_rows[-n_top:]))))
        u_bot = float(np.sum(us_f[:n_bot] * w_rows[:n_bot]) / max(1e-6, float(np.sum(w_rows[:n_bot]))))
        u_curve = float(np.clip(u_top - u_bot, -0.55, 0.55))

        u_comb = u_weighted + 0.32 * u_curve
        eff_gain = 0.72 + 0.66 * float(np.clip((abs(u_comb) - 0.10) / 0.30, 0.0, 1.0))
        base_steer = float(np.clip(eff_gain * u_comb, -1.0, 1.0))
        max_abs_top2 = float(np.median(np.abs(us_f[-3:]))) if len(us_f) >= 3 else float(np.mean(np.abs(us_f[-2:])))
        turn_sev = max(
            abs(u_weighted) * 70.0,
            abs(u_top) * 90.0,
            abs(u_curve) * 95.0,
            max_abs_top2 * 100.0,
        )
        vis_conf = 1.0 if len(u_rows) >= 4 else 0.75
        return base_steer, turn_sev, vis_conf

    def compute_donkey_control(
        self,
        frame_bgr: Optional[np.ndarray],
        current_speed: float = 0.0,
        cte: float = 0.0,
        lidar_ranges: Optional[List[float]] = None,
        hit_obstacle: str = "none",
        dt: Optional[float] = None,
        use_cte_rescue: Optional[bool] = None,
        opponents_rel_xy: Optional[List[Tuple[float, float]]] = None,
        strict_stop_hold: Optional[bool] = None,
    ) -> ControlOutput:
        del strict_stop_hold
        use_cte = (not self.strict_sensor_only) if use_cte_rescue is None else bool(use_cte_rescue)
        wall_now = time.monotonic()
        if dt is None:
            dt_safe = max(0.01, min(0.20, wall_now - self._last_step_ts))
        else:
            dt_safe = max(0.002, min(0.20, float(dt)))
        self._last_step_ts = wall_now
        self._clock += dt_safe
        now = self._clock

        valid_frame = frame_bgr if (frame_bgr is not None and frame_bgr.size > 0) else None
        detections: List[VisualDetection] = []
        if valid_frame is not None and hasattr(self.detector, "detect"):
            detections = list(self.detector.detect(valid_frame) or [])

        bev_res = (
            self.bev_tracker.process_frame(valid_frame, max_steer_rad=self.max_steer_rad)
            if valid_frame is not None
            else None
        )
        vis_steer, vis_turn_sev, vis_conf = self._extract_lane_vision(valid_frame, bev_res=bev_res)

        if self._recovery_remaining_sec > 0.0:
            self._recovery_remaining_sec -= dt_safe
            if self._recovery_remaining_sec <= 0.0:
                self._recovery_remaining_sec = 0.0
                self._recovery_cooldown_until = now + 1.6
            self.last_cmd_throttle = -0.45
            rec_norm = round(0.65 * self._recovery_steer_sign, 4)
            return ControlOutput(
                steering_rad=round(rec_norm * self.max_steer_rad, 4),
                steering_norm=rec_norm,
                target_speed_mps=-1.0,
                throttle_norm=-0.45,
                brake_norm=0.0,
                ttc_sec=5.0,
                min_front_dist_m=1.0,
                emergency_brake=False,
                in_recovery=True,
                status_text="DONKEY KURTARMA (GERI MANEVRA)",
                detections=detections,
            )

        in_launch_grace = now < self._launch_grace_until
        has_hit = bool(hit_obstacle and hit_obstacle != "none")
        if (
            now >= self._recovery_cooldown_until
            and (has_hit or ((not in_launch_grace) and self.last_cmd_throttle > 0.08 and abs(current_speed) < 0.20))
        ):
            self._stall_accum_sec += dt_safe
            if self._stall_accum_sec >= 0.6 or has_hit:
                self._stall_accum_sec = 0.0
                self._recovery_remaining_sec = 1.0
                self._recovery_steer_sign = (1.0 if cte >= 0 else -1.0) if use_cte else (
                    -1.0 if self._prev_vis_steer >= 0.0 else 1.0
                )
                self.last_cmd_throttle = -0.45
                rec_norm = round(0.65 * self._recovery_steer_sign, 4)
                return ControlOutput(
                    steering_rad=round(rec_norm * self.max_steer_rad, 4),
                    steering_norm=rec_norm,
                    target_speed_mps=-1.0,
                    throttle_norm=-0.45,
                    brake_norm=0.0,
                    ttc_sec=5.0,
                    min_front_dist_m=0.5,
                    emergency_brake=False,
                    in_recovery=True,
                    status_text="DONKEY CARPISMA/TAKILMA KURTARMA",
                    detections=detections,
                )
        else:
            self._stall_accum_sec = 0.0 if in_launch_grace else max(0.0, self._stall_accum_sec - 1.5 * dt_safe)

        steer_cmd = vis_steer
        min_front = 6.0
        ttc_sec = 9.9
        status_text = "DONKEY RIDGE/BEV"
        if lidar_ranges is not None and len(lidar_ranges) >= 18:
            n_rays = len(lidar_ranges)
            half_fov = math.radians(90.0) if n_rays <= 100 else math.radians(135.0)
            l_out = self.safety_shield.compute_reactive_control(
                ranges=np.asarray(lidar_ranges, dtype=np.float32),
                angle_min=-half_fov,
                angle_max=half_fov,
                current_speed_mps=float(current_speed),
                dt=dt_safe,
                rivals_rel_xy=opponents_rel_xy,
            )
            min_front = float(l_out.min_front_dist_m)
            ttc_sec = float(l_out.ttc_sec)
            if l_out.emergency_brake:
                self.last_cmd_throttle = -1.0
                return ControlOutput(
                    steering_rad=l_out.steering_rad,
                    steering_norm=l_out.steering_norm,
                    target_speed_mps=0.0,
                    throttle_norm=-1.0,
                    brake_norm=1.0,
                    ttc_sec=ttc_sec,
                    min_front_dist_m=min_front,
                    emergency_brake=True,
                    in_recovery=False,
                    status_text=f"DONKEY TTC BRAKE ({ttc_sec:.2f}s)",
                    detections=detections,
                )
            if vis_conf > 0.0 and min_front > 1.35:
                steer_cmd = 0.78 * vis_steer + 0.22 * l_out.steering_norm
            elif min_front <= 1.35:
                steer_cmd = 0.35 * vis_steer + 0.65 * l_out.steering_norm
                status_text = "DONKEY LIDAR AVOID"
            else:
                steer_cmd = l_out.steering_norm
                status_text = "DONKEY LIDAR FTG"
        elif use_cte:
            d_cte = float(np.clip((float(cte) - self._prev_cte) / max(0.02, dt_safe), -2.5, 2.5))
            self._prev_cte = float(cte)
            cte_steer = float(np.clip(-0.35 * float(cte) - 0.12 * d_cte, -1.0, 1.0))
            steer_cmd = 0.65 * vis_steer + 0.35 * cte_steer if vis_conf > 0.0 else cte_steer
            status_text = "DONKEY RIDGE+CTE"

        if vis_conf > 0.0:
            self._prev_vis_steer = vis_steer
        elif not use_cte and (lidar_ranges is None or len(lidar_ranges) < 18):
            steer_cmd = 0.85 * self._prev_steer_norm
            status_text = "DONKEY HOLD (NO_LINE)"

        steer_norm = float(np.clip(0.72 * steer_cmd + 0.28 * self._prev_steer_norm, -1.0, 1.0))
        self._prev_steer_norm = steer_norm
        steer_rad = steer_norm * self.max_steer_rad

        sev_factor = float(np.clip(1.0 - vis_turn_sev / 120.0, 0.38, 1.0))
        target_speed = max(self.v_min_mps, min(self.v_max_mps, self.v_max_mps * sev_factor))
        if abs(steer_norm) > 0.45:
            target_speed = min(target_speed, 3.4)
        speed_err = target_speed - float(current_speed)
        if speed_err < -0.5:
            throttle_norm = 0.0
            brake_norm = float(np.clip(-0.35 * speed_err, 0.10, 0.75))
        else:
            throttle_norm = float(
                np.clip((target_speed / max(1.0, self.v_max_mps)) * self.throttle_max + 0.12 * speed_err, 0.08, self.throttle_max)
            )
            brake_norm = 0.0
        self.last_cmd_throttle = throttle_norm
        return ControlOutput(
            steering_rad=round(steer_rad, 4),
            steering_norm=round(steer_norm, 4),
            target_speed_mps=round(target_speed, 3),
            throttle_norm=round(throttle_norm, 4),
            brake_norm=round(brake_norm, 4),
            ttc_sec=round(ttc_sec, 2),
            min_front_dist_m=round(min_front, 2),
            emergency_brake=False,
            in_recovery=False,
            status_text=status_text,
            detections=detections,
        )
