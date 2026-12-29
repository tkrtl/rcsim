"""
Minimum-Time Late-Apex Raceline Optimizer & Online Sector ILC Speed Adapter.

Pure NumPy/SciPy (zero cv2 / onnxruntime / city_router).
- ``MinimumTimeRacelineOptimizer``: smooth projected coordinate optimization
  minimizing total forward-backward GGV lap time T = sum(ds_i / v_i) subject to
  per-waypoint corridor bounds, discovering genuine late-apex lines.
- ``SectorILCSpeedAdapter``: lap-by-lap Iterative Learning Control (ILC) that
  adapts per-sector speed multipliers safely inside [0.75, 1.12] based on real
  lateral error, friction utilization, and wall clearance.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _closed_curvature_and_ds(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return segment lengths ``ds``, signed curvature ``kappa``, and unit normals."""
    prev_p = np.roll(pts, 1, axis=0)
    next_p = np.roll(pts, -1, axis=0)
    d_fwd = next_p - pts
    ds_fwd = np.maximum(1e-4, np.hypot(d_fwd[:, 0], d_fwd[:, 1]))
    tang = next_p - prev_p
    t_len = np.maximum(1e-4, np.hypot(tang[:, 0], tang[:, 1]))
    tx = tang[:, 0] / t_len
    ty = tang[:, 1] / t_len
    normals = np.column_stack([-ty, tx])

    v1 = pts - prev_p
    v2 = next_p - pts
    l1 = np.maximum(1e-4, np.hypot(v1[:, 0], v1[:, 1]))
    l2 = np.maximum(1e-4, np.hypot(v2[:, 0], v2[:, 1]))
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    d12 = np.maximum(1e-4, np.hypot(next_p[:, 0] - prev_p[:, 0], next_p[:, 1] - prev_p[:, 1]))
    kappa = (2.0 * cross) / np.maximum(1e-6, l1 * l2 * d12)
    kappa = np.clip(kappa, -2.5, 2.5)
    return ds_fwd, kappa, normals


def compute_ggv_speed_profile(
    pts: np.ndarray,
    mu: float = 1.0489,
    a_max_mps2: float = 9.0,
    a_brake_mps2: float = 9.5,
    v_max_mps: float = 12.5,
    v_min_mps: float = 1.2,
    gravity: float = 9.81,
    friction_margin: float = 0.94,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Exact forward-backward friction-ellipse GGV speed profile on a closed loop."""
    ds, kappa, _ = _closed_curvature_and_ds(pts)
    a_lat_max = max(1.0, float(friction_margin) * float(mu) * float(gravity))
    v = np.minimum(float(v_max_mps), np.sqrt(a_lat_max / np.maximum(0.02, np.abs(kappa))))
    v = np.maximum(float(v_min_mps), v)
    n = len(pts)

    # Two wrapped forward-backward passes converge exactly on closed tracks
    for _ in range(2):
        # Forward (acceleration) pass
        for i in range(n):
            j = (i + 1) % n
            a_lat = v[i] * v[i] * abs(float(kappa[i]))
            a_long = math.sqrt(max(0.25, a_lat_max * a_lat_max - a_lat * a_lat))
            a_acc = min(float(a_max_mps2), a_long)
            v_next = math.sqrt(max(0.0, v[i] * v[i] + 2.0 * a_acc * float(ds[i])))
            if v_next < v[j]:
                v[j] = v_next
        # Backward (braking) pass
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            a_lat = v[j] * v[j] * abs(float(kappa[j]))
            a_long = math.sqrt(max(0.25, a_lat_max * a_lat_max - a_lat * a_lat))
            a_brk = min(float(a_brake_mps2), a_long)
            v_prev = math.sqrt(max(0.0, v[j] * v[j] + 2.0 * a_brk * float(ds[i])))
            if v_prev < v[i]:
                v[i] = v_prev

    v = np.clip(v, float(v_min_mps), float(v_max_mps))
    v_mid = 0.5 * (v + np.roll(v, -1))
    lap_time_sec = float(np.sum(ds / np.maximum(0.5, v_mid)))
    return v, lap_time_sec, ds, kappa


class MinimumTimeRacelineOptimizer:
    """Optimizes closed-loop raceline lateral offsets directly for minimum GGV lap time."""

    def __init__(
        self,
        mu: float = 1.0489,
        a_max_mps2: float = 9.0,
        a_brake_mps2: float = 9.5,
        v_max_mps: float = 12.5,
        margin_m: float = 0.34,
        smooth_weight: float = 0.15,
        n_iters: int = 8,
        num_modes: int = 24,
        friction_margin: float = 0.90,
    ) -> None:
        self.mu = float(mu)
        self.a_max_mps2 = float(a_max_mps2)
        self.a_brake_mps2 = float(a_brake_mps2)
        self.v_max_mps = float(v_max_mps)
        self.margin_m = max(0.15, float(margin_m))
        self.smooth_weight = max(0.0, float(smooth_weight))
        self.n_iters = max(1, int(n_iters))
        self.num_modes = max(4, int(num_modes))
        self.friction_margin = float(np.clip(friction_margin, 0.5, 1.0))

    def evaluate_lap_time(self, pts: np.ndarray, mu: Optional[float] = None) -> float:
        _, t_lap, _, _ = compute_ggv_speed_profile(
            pts,
            mu=self.mu if mu is None else float(mu),
            a_max_mps2=self.a_max_mps2,
            a_brake_mps2=self.a_brake_mps2,
            v_max_mps=self.v_max_mps,
            friction_margin=self.friction_margin,
        )
        return float(t_lap)

    def optimize(
        self,
        base_raceline: np.ndarray,
        half_widths_left: Optional[np.ndarray] = None,
        half_widths_right: Optional[np.ndarray] = None,
        default_half_width_m: float = 1.15,
        initial_offsets: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        pts0 = np.asarray(base_raceline, dtype=np.float64)[:, :2].copy()
        n = len(pts0)
        if n < 12:
            v0, t0, _, k0 = compute_ggv_speed_profile(
                pts0, mu=self.mu, a_max_mps2=self.a_max_mps2,
                a_brake_mps2=self.a_brake_mps2, v_max_mps=self.v_max_mps,
                friction_margin=self.friction_margin,
            )
            wl_s = np.full(n, float(default_half_width_m), dtype=np.float64) if half_widths_left is None else np.asarray(half_widths_left, dtype=np.float64)
            wr_s = np.full(n, float(default_half_width_m), dtype=np.float64) if half_widths_right is None else np.asarray(half_widths_right, dtype=np.float64)
            return {
                "raceline": pts0,
                "speeds": v0,
                "curvature": k0,
                "offsets_m": np.zeros(n, dtype=np.float64),
                "residual_left_hw": np.maximum(0.20, wl_s),
                "residual_right_hw": np.maximum(0.20, wr_s),
                "t_init_sec": t0,
                "t_opt_sec": t0,
                "delta_sec": 0.0,
            }

        _, _, normals = _closed_curvature_and_ds(pts0)
        wl = np.full(n, float(default_half_width_m), dtype=np.float64) if half_widths_left is None else np.asarray(half_widths_left, dtype=np.float64)
        wr = np.full(n, float(default_half_width_m), dtype=np.float64) if half_widths_right is None else np.asarray(half_widths_right, dtype=np.float64)
        max_l = np.maximum(0.0, wl - self.margin_m)
        max_r = np.maximum(0.0, wr - self.margin_m)

        # Optimize smooth periodic Gaussian bump basis along the track (late-apex shifts)
        if initial_offsets is not None and len(initial_offsets) == n:
            offsets = np.clip(np.asarray(initial_offsets, dtype=np.float64), -max_r, max_l)
            best_pts = pts0 + normals * offsets[:, None]
        else:
            offsets = np.zeros(n, dtype=np.float64)
            best_pts = pts0

        v_init, t_init, _, k_init = compute_ggv_speed_profile(
            best_pts, mu=self.mu, a_max_mps2=self.a_max_mps2,
            a_brake_mps2=self.a_brake_mps2, v_max_mps=self.v_max_mps,
            friction_margin=self.friction_margin,
        )

        best_v = v_init
        best_k = k_init
        best_t = t_init

        idx = np.arange(n, dtype=np.float64)
        centers = np.linspace(0.0, float(n), self.num_modes, endpoint=False)
        sigma = max(2.5, float(n) / (1.8 * self.num_modes))
        basis: List[np.ndarray] = []
        for c in centers:
            d_cyc = np.abs(idx - c)
            d_cyc = np.minimum(d_cyc, float(n) - d_cyc)
            basis.append(np.exp(-0.5 * (d_cyc / sigma) ** 2))

        step_amp = 0.22
        for _ in range(self.n_iters):
            improved_any = False
            for b in basis:
                for sign in (1.0, -1.0):
                    cand_off = np.clip(offsets + sign * step_amp * b, -max_r, max_l)
                    cand_pts = pts0 + normals * cand_off[:, None]
                    v_c, t_c, _, k_c = compute_ggv_speed_profile(
                        cand_pts, mu=self.mu, a_max_mps2=self.a_max_mps2,
                        a_brake_mps2=self.a_brake_mps2, v_max_mps=self.v_max_mps,
                        friction_margin=self.friction_margin,
                    )
                    smooth_pen = self.smooth_weight * float(np.mean(np.diff(np.append(cand_off, cand_off[0])) ** 2))
                    if (t_c + smooth_pen) < (best_t - 1e-4) and t_c <= best_t:
                        offsets = cand_off
                        best_pts = cand_pts
                        best_v = v_c
                        best_k = k_c
                        best_t = t_c
                        improved_any = True
            if not improved_any:
                step_amp *= 0.5
                if step_amp < 0.02:
                    break

        return {
            "raceline": best_pts,
            "speeds": best_v,
            "curvature": best_k,
            "offsets_m": offsets,
            "residual_left_hw": np.maximum(0.20, wl - offsets),
            "residual_right_hw": np.maximum(0.20, wr + offsets),
            "t_init_sec": round(t_init, 4),
            "t_opt_sec": round(best_t, 4),
            "delta_sec": round(best_t - t_init, 4),
        }


class SectorILCSpeedAdapter:
    """Lap-by-lap sector-level Iterative Learning Control (ILC) speed scaler."""

    def __init__(
        self,
        num_sectors: int = 12,
        min_gain: float = 0.75,
        max_gain: float = 1.12,
        step_up: float = 0.035,
        step_down: float = 0.07,
    ) -> None:
        self.num_sectors = max(4, int(num_sectors))
        self.min_gain = float(min_gain)
        self.max_gain = float(max_gain)
        self.step_up = float(step_up)
        self.step_down = float(step_down)
        self.gains = np.ones(self.num_sectors, dtype=np.float64)
        self.laps_learned: int = 0
        self.reset_lap_stats()

    def reset(self) -> None:
        self.gains[:] = 1.0
        self.laps_learned = 0
        self.reset_lap_stats()

    def reset_lap_stats(self) -> None:
        self._ey_samples: List[List[float]] = [[] for _ in range(self.num_sectors)]
        self._util_samples: List[List[float]] = [[] for _ in range(self.num_sectors)]
        self._min_clr = np.full(self.num_sectors, 9.9, dtype=np.float64)
        self._counts = np.zeros(self.num_sectors, dtype=np.int64)

    def _sector_idx(self, s_frac: float) -> int:
        f = float(s_frac) % 1.0
        return min(self.num_sectors - 1, max(0, int(f * self.num_sectors)))

    def record_sample(
        self,
        s_frac: float,
        lat_err_m: float,
        friction_util: float,
        wall_clearance_m: float,
    ) -> None:
        k = self._sector_idx(s_frac)
        self._counts[k] += 1
        self._ey_samples[k].append(abs(float(lat_err_m)))
        self._util_samples[k].append(max(0.0, float(friction_util)))
        self._min_clr[k] = min(self._min_clr[k], max(0.0, float(wall_clearance_m)))

    def end_lap(self, collisions: int = 0) -> np.ndarray:
        """Update per-sector gains safely using robust 95th-percentile margins."""
        for k in range(self.num_sectors):
            if self._counts[k] == 0:
                continue
            p95_ey = float(np.percentile(self._ey_samples[k], 95))
            p95_util = float(np.percentile(self._util_samples[k], 95))
            if collisions > 0 or self._min_clr[k] < 0.25 or p95_ey > 0.60 or p95_util > 1.15:
                self.gains[k] -= self.step_down
            elif p95_ey < 0.35 and p95_util < 0.98 and self._min_clr[k] > 0.38:
                self.gains[k] += self.step_up
            self.gains[k] = float(np.clip(self.gains[k], self.min_gain, self.max_gain))
        self.laps_learned += 1
        self.reset_lap_stats()
        return self.gains.copy()

    def speed_multiplier(self, s_frac: float) -> float:
        """Smoothly interpolated multiplier between adjacent sectors."""
        pos = (float(s_frac) % 1.0) * self.num_sectors
        i0 = int(math.floor(pos)) % self.num_sectors
        i1 = (i0 + 1) % self.num_sectors
        frac = pos - math.floor(pos)
        return float((1.0 - frac) * self.gains[i0] + frac * self.gains[i1])

    def snapshot(self) -> Dict[str, Any]:
        return {
            "num_sectors": self.num_sectors,
            "laps_learned": self.laps_learned,
            "gains": [round(float(g), 4) for g in self.gains],
        }
