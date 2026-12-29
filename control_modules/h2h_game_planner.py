"""
Game-Theoretic Stackelberg / Iterated Best-Response (IBR) H2H Racing Planner.

Models head-to-head racing as a noncooperative 2-player dynamic mini-game
over a 1.6 s receding horizon in Frenet (s, d) coordinates.

Evaluates 4 tactical maneuvers + baseline hold against a reactive defensive
rival best-response model:
- ``HOLD_LINE``: Follow optimal raceline when clear.
- ``INSIDE_DIVE``: Late-braking / tighter inside arc attack when the inside gap is open.
- ``SWITCHBACK``: Feint outside on corner entry to force the rival wide/inside, then cut
  back inside for superior exit traction.
- ``OUTSIDE_CARRY``: Maintain higher outer-arc momentum when rival commits hard inside.
- ``DEFENSIVE_BLOCK``: Close the inside door smoothly when a rival is closing from behind.

Pure Python/NumPy — zero ``cv2``, ``onnxruntime``, or ``city_router`` imports.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class GameTheoreticH2HPlanner:
    """Noncooperative Stackelberg / IBR tactical planner for aggressive H2H racing."""

    def __init__(
        self,
        horizon_sec: float = 1.6,
        dt: float = 0.10,
        car_width_m: float = 0.31,
        car_length_m: float = 0.58,
        wall_margin_m: float = 0.36,
        max_lat_slew_mps: float = 1.35,
        hysteresis_bonus: float = 0.45,
        rival_block_gain: float = 0.55,
    ) -> None:
        self.horizon_sec = max(0.6, float(horizon_sec))
        self.dt = max(0.05, float(dt))
        self.n_steps = max(4, int(round(self.horizon_sec / self.dt)))
        self.car_width_m = max(0.18, float(car_width_m))
        self.car_length_m = max(0.25, float(car_length_m))
        self.wall_margin_m = max(0.20, float(wall_margin_m))
        self.max_lat_slew_mps = max(0.3, float(max_lat_slew_mps))
        self.hysteresis_bonus = max(0.0, float(hysteresis_bonus))
        self.rival_block_gain = float(np.clip(rival_block_gain, 0.0, 1.0))

        self._active_maneuver: str = "HOLD_LINE"
        self._last_lat_offset: float = 0.0
        self.maneuver_counts: Dict[str, int] = {
            "HOLD_LINE": 0,
            "INSIDE_DIVE": 0,
            "SWITCHBACK": 0,
            "OUTSIDE_CARRY": 0,
            "DEFENSIVE_BLOCK": 0,
        }
        self.overtake_attempts: int = 0
        self._prev_ahead_count: int = 0

    def reset(self) -> None:
        self._active_maneuver = "HOLD_LINE"
        self._last_lat_offset = 0.0
        for k in self.maneuver_counts:
            self.maneuver_counts[k] = 0
        self.overtake_attempts = 0
        self._prev_ahead_count = 0

    def _simulate_candidate(
        self,
        name: str,
        d_target_fn: Any,
        v_scale: float,
        ego_ey: float,
        ego_speed: float,
        rival: Tuple[float, float, float, float],
        max_left: float,
        max_right: float,
        kappa_ahead: float,
    ) -> Tuple[float, float, float]:
        """Simulate ego strategy vs reactive defensive rival best-response.

        Returns ``(score, final_d_target, min_ell_clearance)``.
        """
        rx, ry, vxr, vyr = float(rival[0]), float(rival[1]), float(rival[2]), float(rival[3])
        es, ed = 0.0, float(ego_ey)
        rs, rd = rx, float(ego_ey + ry)
        v_ego = max(0.8, float(ego_speed)) * float(v_scale)
        v_riv = max(0.5, float(ego_speed) + vxr)
        rv_lat = float(vyr)

        min_ell = 99.0
        wall_pen = 0.0
        a_lon_lat = 1.05  # longitudinal safety semi-axis (m)
        b_lat = max(0.52, self.car_width_m + 0.21)

        for step in range(1, self.n_steps + 1):
            frac = float(step) / float(self.n_steps)
            d_goal = _clamp(float(d_target_fn(frac)), -max_right, max_left)
            ed_next = ed + _clamp(d_goal - ed, -self.max_lat_slew_mps * self.dt, self.max_lat_slew_mps * self.dt)
            ed_next = _clamp(ed_next, -max_right, max_left)
            es += v_ego * self.dt
            ed = ed_next

            # Reactive rival best-response: defends only while clearly ahead (F1TENTH sportsmanship: no side-ramming alongside)
            if 0.65 < (rs - es) < 6.0 and name != "DEFENSIVE_BLOCK":
                # Rival commits slightly harder to inside apex when curving
                apex_bias = math.copysign(0.18, kappa_ahead) if abs(kappa_ahead) > 0.08 else 0.0
                block_goal = _clamp(
                    (1.0 - self.rival_block_gain) * (rd + rv_lat * self.dt) + self.rival_block_gain * (ed + apex_bias),
                    -max_right * 0.85,
                    max_left * 0.85,
                )
                rd += _clamp(block_goal - rd, -0.55 * self.dt, 0.55 * self.dt)
            else:
                rd = _clamp(rd + rv_lat * self.dt * 0.8, -max_right * 0.9, max_left * 0.9)
            rs += v_riv * self.dt

            ds = es - rs
            dd = ed - rd
            ell = math.sqrt((ds / a_lon_lat) ** 2 + (dd / b_lat) ** 2)
            if ell < min_ell:
                min_ell = ell

            # Wall proximity penalty
            left_clr = max_left - ed
            right_clr = max_right + ed
            if left_clr < 0.08:
                wall_pen += (0.08 - left_clr) * 8.0
            if right_clr < 0.08:
                wall_pen += (0.08 - right_clr) * 8.0

        # Game-theoretic payoff: progress gain + overtake completion - collision risk - effort
        progress_gain = es - rs
        overtake_bonus = 2.8 if (rx > 0.0 and progress_gain > 0.45) else (1.0 if progress_gain > -0.3 else 0.0)
        if min_ell < 1.0:
            risk_pen = 18.0 * (1.0 - min_ell) ** 2 + 8.0
        elif min_ell < 1.25:
            risk_pen = 3.5 * (1.25 - min_ell) ** 2
        else:
            risk_pen = 0.0

        # Speed-carry bonus favors switchback/outside momentum on curved approaches
        curve_bonus = 0.0
        if name == "SWITCHBACK" and abs(kappa_ahead) > 0.08:
            curve_bonus = 0.75
        elif name == "OUTSIDE_CARRY" and abs(kappa_ahead) > 0.06:
            curve_bonus = 0.50
        elif name == "INSIDE_DIVE" and abs(kappa_ahead) > 0.06:
            curve_bonus = 0.55

        d_end = _clamp(float(d_target_fn(1.0)), -max_right, max_left)
        smooth_pen = 0.45 * abs(d_end - self._last_lat_offset)
        hyst = self.hysteresis_bonus if name == self._active_maneuver else 0.0
        score = progress_gain + overtake_bonus + curve_bonus + hyst - risk_pen - wall_pen - smooth_pen
        return score, d_end, min_ell

    def plan(
        self,
        ego_ey: float,
        ego_speed_mps: float,
        rivals_rel: Sequence[Tuple[float, float, float, float]],
        half_width_m: float = 1.15,
        left_half_width_m: Optional[float] = None,
        right_half_width_m: Optional[float] = None,
        kappa_ahead: float = 0.0,
        dt: float = 0.02,
    ) -> Tuple[float, float, str, Dict[str, Any]]:
        """Select optimal Stackelberg H2H maneuver and return ``(lat_offset_m, speed_scale, maneuver, debug)``."""
        dt_s = _clamp(float(dt), 0.005, 0.15)
        wl = float(half_width_m if left_half_width_m is None else left_half_width_m)
        wr = float(half_width_m if right_half_width_m is None else right_half_width_m)
        max_left = max(0.0, wl - self.wall_margin_m)
        max_right = max(0.0, wr - self.wall_margin_m)

        # Track closest threatening rival ahead or closely chasing behind
        ahead = [r for r in rivals_rel if -0.4 <= float(r[0]) <= 10.5 and abs(float(r[1])) <= 2.4]
        behind = [r for r in rivals_rel if -4.5 <= float(r[0]) < -0.4 and abs(float(r[1])) <= 1.8 and float(r[2]) > 0.25]

        cur_ahead = len(ahead)
        if cur_ahead > self._prev_ahead_count:
            self.overtake_attempts += 1
        self._prev_ahead_count = cur_ahead

        best_name = "HOLD_LINE"
        best_target = 0.0
        best_speed_scale = 1.0
        best_min_ell = 99.0
        best_score = 0.0

        if ahead:
            riv = min(ahead, key=lambda r: math.hypot(float(r[0]), float(r[1])))
            rx, ry = float(riv[0]), float(riv[1])
            inside_sign = (1.0 if kappa_ahead >= 0.0 else -1.0) if abs(kappa_ahead) > 0.04 else (-1.0 if ry >= 0.0 else 1.0)
            outside_sign = -inside_sign
            pass_mag = min(0.78, max(max_left, max_right))
            inside_d = _clamp(inside_sign * pass_mag, -max_right, max_left)
            outside_d = _clamp(outside_sign * pass_mag, -max_right, max_left)

            # Evaluate 4 tactical strategies against reactive blocking rival
            candidates: List[Tuple[str, Any, float]] = [
                ("HOLD_LINE", lambda _f: 0.0, 0.92),
                ("INSIDE_DIVE", lambda f, d=inside_d: (0.4 + 0.6 * f) * d, 1.00),
                ("OUTSIDE_CARRY", lambda f, d=outside_d: (0.5 + 0.5 * f) * d, 0.98),
                # Switchback: fake outside in first 45% of horizon, then cut back sharply inside
                (
                    "SWITCHBACK",
                    lambda f, o=outside_d, ins=inside_d: o if f < 0.45 else (o + (ins - o) * min(1.0, (f - 0.45) / 0.40)),
                    1.02,
                ),
            ]
            # Extra inside-blocking awareness: if rival is already committed inside, prefer switchback/outside
            rival_blocks_inside = (ry * inside_sign) > -0.10 and rx < 5.0
            best_score = -1e18
            for name, fn, v_sc in candidates:
                sc, d_end, m_ell = self._simulate_candidate(
                    name, fn, v_sc, ego_ey, ego_speed_mps, riv, max_left, max_right, kappa_ahead
                )
                if rival_blocks_inside and name in ("SWITCHBACK", "OUTSIDE_CARRY"):
                    sc += 0.35
                if sc > best_score:
                    best_score = sc
                    best_name = name
                    best_target = d_end
                    best_speed_scale = v_sc
                    best_min_ell = m_ell
        elif behind:
            # Defensive block: close the inside door smoothly when rival is faster & closing behind
            inside_sign = (1.0 if kappa_ahead >= 0.0 else -1.0) if abs(kappa_ahead) > 0.04 else (
                1.0 if float(behind[0][1]) >= 0.0 else -1.0
            )
            block_mag = min(0.42, max_left if inside_sign > 0 else max_right)
            best_name = "DEFENSIVE_BLOCK"
            best_target = _clamp(inside_sign * block_mag, -max_right, max_left)
            best_speed_scale = 1.0
            best_score = 1.0
            best_min_ell = math.hypot(float(behind[0][0]), float(behind[0][1]))
        else:
            best_name = "HOLD_LINE"
            best_target = 0.0
            best_speed_scale = 1.0

        # Rate-limit output offset smoothly over actual control dt
        max_step = self.max_lat_slew_mps * dt_s
        out_off = _clamp(self._last_lat_offset + _clamp(best_target - self._last_lat_offset, -max_step, max_step), -max_right, max_left)
        self._last_lat_offset = out_off
        self._active_maneuver = best_name
        self.maneuver_counts[best_name] = self.maneuver_counts.get(best_name, 0) + 1

        return (
            float(out_off),
            float(best_speed_scale),
            best_name,
            {
                "score": round(float(best_score), 3),
                "min_ell": round(float(best_min_ell), 3),
                "target_offset_m": round(float(best_target), 3),
                "applied_offset_m": round(float(out_off), 3),
            },
        )

    def snapshot(self) -> Dict[str, Any]:
        return {
            "active_maneuver": self._active_maneuver,
            "overtake_attempts": int(self.overtake_attempts),
            "maneuver_counts": dict(self.maneuver_counts),
        }
