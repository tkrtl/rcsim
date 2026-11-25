"""
2D LiDAR Occupancy-Grid SLAM Mapper, AMCL Particle Filter Localizer,
and Dynamic Minimum-Curvature Raceline & Speed Optimizer.
"""

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap angles in radians to [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _discrete_curvature(pts: np.ndarray) -> np.ndarray:
    """Compute signed discrete curvature kappa along a closed (N, 2) polyline."""
    p_prev = np.roll(pts, 1, axis=0)
    p_next = np.roll(pts, -1, axis=0)
    v_prev = pts - p_prev
    v_next = p_next - pts
    ds_prev = np.linalg.norm(v_prev, axis=1)
    ds_next = np.linalg.norm(v_next, axis=1)
    cross = v_prev[:, 0] * v_next[:, 1] - v_prev[:, 1] * v_next[:, 0]
    dot = v_prev[:, 0] * v_next[:, 0] + v_prev[:, 1] * v_next[:, 1]
    dtheta = np.arctan2(cross, dot)
    ds_mean = np.maximum(0.5 * (ds_prev + ds_next), 1e-6)
    return dtheta / ds_mean


def _cyclic_smooth(arr: np.ndarray, passes: int = 1) -> np.ndarray:
    """Apply cyclic [0.25, 0.50, 0.25] smoothing kernel over a 1D closed array."""
    out = arr.copy()
    for _ in range(passes):
        out = 0.25 * np.roll(out, 1) + 0.50 * out + 0.25 * np.roll(out, -1)
    return out


def _curvature_energy_gradient(
    centerline: np.ndarray,
    normals: np.ndarray,
    offsets: np.ndarray,
    eps: float = 1e-4,
) -> np.ndarray:
    """
    Compute finite-difference gradient of discrete curvature energy
    sum(|kappa| + 0.35 * kappa^2) wrt lateral offsets in 4-color parallel batches.
    """
    n = len(centerline)
    grad = np.zeros(n, dtype=np.float64)

    # Disjoint index groups with stride 4 guarantee non-overlapping 3-point stencils
    for start in range(4):
        idx = np.arange(start, n, 4)
        if len(idx) == 0:
            continue
        if len(idx) > 1 and ((idx[-1] + 2) % n >= start) and (idx[-1] >= n - 2):
            groups = (idx[:-1], idx[-1:])
        else:
            groups = (idx,)

        for g_idx in groups:
            if len(g_idx) == 0:
                continue
            off_p = offsets.copy()
            off_m = offsets.copy()
            off_p[g_idx] += eps
            off_m[g_idx] -= eps

            kp = _discrete_curvature(centerline + off_p[:, None] * normals)
            km = _discrete_curvature(centerline + off_m[:, None] * normals)

            ep = np.sqrt(kp * kp + 1e-6) + 0.35 * (kp * kp)
            em = np.sqrt(km * km + 1e-6) + 0.35 * (km * km)

            idx_prev = (g_idx - 1) % n
            idx_next = (g_idx + 1) % n
            delta_e = (ep[idx_prev] + ep[g_idx] + ep[idx_next]) - (
                em[idx_prev] + em[g_idx] + em[idx_next]
            )
            grad[g_idx] = delta_e / (2.0 * eps)

    return grad


class OccupancyGridMapper:
    """
    Vectorized 2D log-odds occupancy grid mapper for 2D LiDAR scans.
    Grid arrays are indexed as `[gy, gx]` with shape `(ny, nx)`.
    """

    def __init__(
        self,
        resolution_m: float = 0.10,
        width_m: float = 40.0,
        height_m: float = 40.0,
        origin_xy: Tuple[float, float] = (-5.0, -5.0),
        l_occ: float = 0.85,
        l_free: float = -0.45,
        l_min: float = -4.0,
        l_max: float = 4.0,
    ):
        if resolution_m <= 0.0 or width_m <= 0.0 or height_m <= 0.0:
            raise ValueError("resolution_m, width_m, and height_m must be positive")
        if l_min >= l_max:
            raise ValueError("l_min must be strictly less than l_max")

        self.resolution_m = float(resolution_m)
        self.width_m = float(width_m)
        self.height_m = float(height_m)
        self.origin_x = float(origin_xy[0])
        self.origin_y = float(origin_xy[1])
        self.origin_xy = (self.origin_x, self.origin_y)

        self.l_occ = float(l_occ)
        self.l_free = float(l_free)
        self.l_min = float(l_min)
        self.l_max = float(l_max)

        self.nx = int(math.ceil(self.width_m / self.resolution_m - 1e-9))
        self.ny = int(math.ceil(self.height_m / self.resolution_m - 1e-9))
        self.log_odds = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.visited = np.zeros((self.ny, self.nx), dtype=bool)
        self._version: int = 0

    @property
    def version(self) -> int:
        """Monotonic mutation counter incremented whenever the grid map changes."""
        return self._version

    def reset(self) -> None:
        """Clear occupancy log-odds and visited flags and advance the map version."""
        self.log_odds.fill(0.0)
        self.visited.fill(False)
        self._version += 1

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates `(x, y)` in meters to grid indices `(gx, gy)`."""
        gx = int(math.floor((float(x) - self.origin_x) / self.resolution_m))
        gy = int(math.floor((float(y) - self.origin_y) / self.resolution_m))
        return (gx, gy)

    def _world_to_grid_batch(self, xs, ys) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized conversion of world coordinate arrays `(xs, ys)` to `(gx, gy)`."""
        xs_arr = np.asarray(xs, dtype=np.float64)
        ys_arr = np.asarray(ys, dtype=np.float64)
        gx = np.floor((xs_arr - self.origin_x) / self.resolution_m).astype(np.int32)
        gy = np.floor((ys_arr - self.origin_y) / self.resolution_m).astype(np.int32)
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        """Convert grid cell indices `(gx, gy)` to cell-center world coordinates `(x, y)`."""
        x = self.origin_x + (float(gx) + 0.5) * self.resolution_m
        y = self.origin_y + (float(gy) + 0.5) * self.resolution_m
        return (x, y)

    def _in_bounds_mask(self, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
        return (gx >= 0) & (gx < self.nx) & (gy >= 0) & (gy < self.ny)

    def update_scan(
        self,
        x: float,
        y: float,
        heading: float,
        ranges: np.ndarray,
        angles: np.ndarray,
        max_range_m: float = 12.0,
    ) -> None:
        """
        Integrate a 2D LiDAR scan from pose `(x, y, heading)` using vectorized ray marching.
        `angles` are relative ray bearings (e.g. `LiDAR2D.relative_angles`).
        """
        ranges_arr = np.asarray(ranges, dtype=np.float64).ravel()
        angles_arr = np.asarray(angles, dtype=np.float64).ravel()
        if ranges_arr.size == 0 or angles_arr.size == 0:
            return
        if ranges_arr.size != angles_arr.size:
            raise ValueError("ranges and angles must have the same length")

        valid = np.isfinite(ranges_arr) & np.isfinite(angles_arr) & (ranges_arr > 0.01)
        if not np.any(valid):
            return

        r_valid = np.minimum(ranges_arr[valid], float(max_range_m))
        a_world = float(heading) + angles_arr[valid]
        cos_a = np.cos(a_world)
        sin_a = np.sin(a_world)

        is_hit = ranges_arr[valid] < (float(max_range_m) - 0.15)
        free_mask = np.zeros((self.ny, self.nx), dtype=bool)
        occ_mask = np.zeros((self.ny, self.nx), dtype=bool)

        if np.any(is_hit):
            hx = float(x) + r_valid[is_hit] * cos_a[is_hit]
            hy = float(y) + r_valid[is_hit] * sin_a[is_hit]
            gx_h, gy_h = self._world_to_grid_batch(hx, hy)
            inb_h = self._in_bounds_mask(gx_h, gy_h)
            occ_mask[gy_h[inb_h], gx_h[inb_h]] = True

        # Stop free-space samples slightly before hit points so boundary walls aren't erased
        free_end = np.where(is_hit, np.maximum(0.0, r_valid - 0.75 * self.resolution_m), r_valid)
        max_d = float(np.max(free_end))
        if max_d > 0.0:
            step = 0.5 * self.resolution_m
            d_steps = np.arange(0.0, max_d, step, dtype=np.float64)
            ray_idx, step_idx = np.nonzero(d_steps[None, :] < free_end[:, None])
            if ray_idx.size > 0:
                fx = float(x) + d_steps[step_idx] * cos_a[ray_idx]
                fy = float(y) + d_steps[step_idx] * sin_a[ray_idx]
                gx_f, gy_f = self._world_to_grid_batch(fx, fy)
                inb_f = self._in_bounds_mask(gx_f, gy_f)
                free_mask[gy_f[inb_f], gx_f[inb_f]] = True

        free_mask &= ~occ_mask
        mutated = False
        if np.any(free_mask):
            self.log_odds[free_mask] = np.clip(
                self.log_odds[free_mask] + self.l_free, self.l_min, self.l_max
            )
            self.visited[free_mask] = True
            mutated = True
        if np.any(occ_mask):
            self.log_odds[occ_mask] = np.clip(
                self.log_odds[occ_mask] + self.l_occ, self.l_min, self.l_max
            )
            self.visited[occ_mask] = True
            mutated = True
        if mutated:
            self._version += 1

    def occupancy_probabilities(self) -> np.ndarray:
        """Return cell occupancy probabilities in `[0, 1]`."""
        return 1.0 / (1.0 + np.exp(-self.log_odds))

    def extract_free_mask(self, thresh: float = 0.40) -> np.ndarray:
        """Return boolean mask of confident free interior cells among visited cells."""
        probs = self.occupancy_probabilities()
        visited = self.visited | (self.log_odds != 0.0)
        return (probs < float(thresh)) & visited


class ParticleFilterLocalizer:
    """
    2D Monte Carlo Localization (AMCL) particle filter using a smoothed
    occupancy likelihood field and low-variance systematic resampling.
    """

    def __init__(self, grid_mapper: OccupancyGridMapper, num_particles: int = 150, seed: int = 42):
        if num_particles <= 0:
            raise ValueError("num_particles must be positive")
        self.grid_mapper = grid_mapper
        self.num_particles = int(num_particles)
        self.rng = np.random.default_rng(seed)
        self.particles = np.zeros((self.num_particles, 3), dtype=np.float64)
        self.weights = np.full(self.num_particles, 1.0 / self.num_particles, dtype=np.float64)
        self._likelihood_cache_key: Optional[Tuple[Any, ...]] = None
        self._cached_probs: Optional[np.ndarray] = None
        self._cached_field: Optional[np.ndarray] = None
        self._cache_hits: int = 0
        self._cache_misses: int = 0

    def initialize_around(
        self,
        x: float,
        y: float,
        heading: float,
        std_xy: float = 0.35,
        std_theta: float = 0.15,
    ) -> None:
        """Initialize particles with Gaussian scatter around `(x, y, heading)`."""
        n = self.num_particles
        self.particles[:, 0] = float(x) + self.rng.normal(0.0, float(std_xy), size=n)
        self.particles[:, 1] = float(y) + self.rng.normal(0.0, float(std_xy), size=n)
        theta = float(heading) + self.rng.normal(0.0, float(std_theta), size=n)
        self.particles[:, 2] = _wrap_angle(theta)
        self.weights.fill(1.0 / n)

    def predict(
        self,
        v_mps: float,
        yaw_rate_rad_s: float,
        dt: float,
        pos_noise_xy: float = 0.02,
        pos_noise_theta: float = 0.015,
    ) -> None:
        """Propagate particle poses forward with unicycle kinematics and Gaussian motion noise."""
        if dt <= 0.0:
            return
        n = self.num_particles
        theta = self.particles[:, 2]
        dist = float(v_mps) * float(dt)
        self.particles[:, 0] += dist * np.cos(theta) + self.rng.normal(0.0, float(pos_noise_xy), size=n)
        self.particles[:, 1] += dist * np.sin(theta) + self.rng.normal(0.0, float(pos_noise_xy), size=n)
        theta_next = (
            theta
            + float(yaw_rate_rad_s) * float(dt)
            + self.rng.normal(0.0, float(pos_noise_theta), size=n)
        )
        self.particles[:, 2] = _wrap_angle(theta_next)

    @staticmethod
    def _build_likelihood_field(probs: np.ndarray) -> np.ndarray:
        """Build smooth occupancy likelihood field combining exact cells, 3x3 dilation, and 5x5 blur."""
        ny, nx = probs.shape
        # Only cells above 0.50 represent occupied obstacles; unvisited (0.50) and free stay 0.0
        occ = np.clip((probs - 0.50) * 2.0, 0.0, 1.0)

        pad1 = np.pad(occ, 1, mode="constant", constant_values=0.0)
        dil = np.zeros_like(occ)
        for dy in range(3):
            for dx in range(3):
                dil = np.maximum(dil, pad1[dy : dy + ny, dx : dx + nx])

        kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
        pad_x = np.pad(dil, ((0, 0), (2, 2)), mode="constant", constant_values=0.0)
        horiz = sum(kernel[j] * pad_x[:, j : j + nx] for j in range(5))
        pad_y = np.pad(horiz, ((2, 2), (0, 0)), mode="constant", constant_values=0.0)
        blurred = sum(kernel[j] * pad_y[j : j + ny, :] for j in range(5))

        return 0.40 * occ + 0.35 * dil + 0.25 * blurred

    def _likelihood_cache_signature(self) -> Tuple[Any, ...]:
        mapper = self.grid_mapper
        version = getattr(mapper, "_version", getattr(mapper, "version", None))
        return (
            id(mapper),
            version,
            mapper.log_odds.shape,
            mapper.resolution_m,
            mapper.origin_xy,
            mapper.l_min,
            mapper.l_max,
        )

    def _get_cached_probs_and_field(self) -> Tuple[np.ndarray, np.ndarray]:
        key = self._likelihood_cache_signature()
        if (
            self._likelihood_cache_key == key
            and self._cached_probs is not None
            and self._cached_field is not None
        ):
            self._cache_hits += 1
            return self._cached_probs, self._cached_field

        self._cache_misses += 1
        probs = self.grid_mapper.occupancy_probabilities()
        field = self._build_likelihood_field(probs)
        self._likelihood_cache_key = key
        self._cached_probs = probs
        self._cached_field = field
        return probs, field

    def _systematic_resample(self) -> None:
        """Perform low-variance systematic resampling and reset particle weights."""
        n = self.num_particles
        positions = (self.rng.random() + np.arange(n, dtype=np.float64)) / n
        cumsum = np.cumsum(self.weights)
        cumsum[-1] = 1.0
        indices = np.searchsorted(cumsum, positions)
        self.particles = self.particles[indices].copy()
        self.weights.fill(1.0 / n)

    def update(
        self,
        ranges: np.ndarray,
        angles: np.ndarray,
        max_range_m: float = 12.0,
        subsample: int = 18,
    ) -> None:
        """
        Score particles against the occupancy likelihood field using subsampled LiDAR
        hit endpoints and perform low-variance resampling when `n_eff < 0.65 * N`.
        """
        ranges_arr = np.asarray(ranges, dtype=np.float64).ravel()
        angles_arr = np.asarray(angles, dtype=np.float64).ravel()
        if ranges_arr.size == 0 or ranges_arr.size != angles_arr.size:
            return

        hit_mask = (
            np.isfinite(ranges_arr)
            & np.isfinite(angles_arr)
            & (ranges_arr > 0.05)
            & (ranges_arr < (float(max_range_m) - 0.15))
        )
        if not np.any(hit_mask):
            return

        r_hits = ranges_arr[hit_mask]
        a_hits = angles_arr[hit_mask]
        sub = max(1, int(subsample))
        stride = 1 if sub <= 1 else max(1, min(sub, len(r_hits) // min(len(r_hits), 12)))
        r_sub = r_hits[::stride]
        a_sub = a_hits[::stride]

        probs, field = self._get_cached_probs_and_field()

        world_angles = self.particles[:, 2:3] + a_sub[None, :]
        end_x = self.particles[:, 0:1] + r_sub[None, :] * np.cos(world_angles)
        end_y = self.particles[:, 1:2] + r_sub[None, :] * np.sin(world_angles)

        gx, gy = self.grid_mapper._world_to_grid_batch(end_x, end_y)
        inb = self.grid_mapper._in_bounds_mask(gx, gy)
        scores = np.zeros_like(end_x, dtype=np.float64)
        scores[inb] = field[gy[inb], gx[inb]]

        # Penalize particles whose own center falls outside bounds or inside occupied walls
        pgx, pgy = self.grid_mapper._world_to_grid_batch(self.particles[:, 0], self.particles[:, 1])
        pinb = self.grid_mapper._in_bounds_mask(pgx, pgy)
        pose_prior = np.full(self.num_particles, 0.05, dtype=np.float64)
        pose_prior[pinb] = np.where(probs[pgy[pinb], pgx[pinb]] < 0.55, 1.0, 0.05)

        beam_likelihood = 0.90 * scores + 0.10
        log_likelihood = 0.35 * np.sum(np.log(beam_likelihood), axis=1) + np.log(pose_prior)

        log_w = np.log(np.maximum(self.weights, 1e-300)) + log_likelihood
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        w_sum = float(np.sum(w))
        if not math.isfinite(w_sum) or w_sum <= 0.0:
            self.weights.fill(1.0 / self.num_particles)
            return
        self.weights = w / w_sum

        n_eff = 1.0 / float(np.sum(self.weights * self.weights))
        if n_eff < 0.65 * self.num_particles:
            self._systematic_resample()

    def estimate_pose(self) -> Tuple[float, float, float]:
        """Return weighted circular mean `(mean_x, mean_y, mean_theta)`."""
        w_sum = float(np.sum(self.weights))
        if w_sum <= 0.0:
            w = np.full(self.num_particles, 1.0 / self.num_particles, dtype=np.float64)
        else:
            w = self.weights / w_sum

        mean_x = float(np.sum(w * self.particles[:, 0]))
        mean_y = float(np.sum(w * self.particles[:, 1]))
        sin_mean = float(np.sum(w * np.sin(self.particles[:, 2])))
        cos_mean = float(np.sum(w * np.cos(self.particles[:, 2])))
        mean_theta = float(math.atan2(sin_mean, cos_mean))
        return (mean_x, mean_y, mean_theta)


def _compute_speed_profile(
    raceline: np.ndarray,
    abs_curvature: np.ndarray,
    mu_lat: float,
    a_brake: float,
    a_accel: float,
    v_max: float,
) -> np.ndarray:
    """Compute lateral-grip and forward/backward acceleration-limited closed-loop speeds."""
    n = len(raceline)
    v_grip = np.sqrt((float(mu_lat) * 9.81) / np.maximum(0.05, abs_curvature))
    speeds = np.minimum(float(v_max), v_grip).astype(np.float64)

    next_pts = np.roll(raceline, -1, axis=0)
    seg_ds = np.linalg.norm(next_pts - raceline, axis=1)

    two_a_brake = 2.0 * max(0.0, float(a_brake))
    two_a_accel = 2.0 * max(0.0, float(a_accel))

    # 2 full closed-loop backward braking passes
    for _ in range(2):
        for i in range(n - 1, -1, -1):
            nxt = (i + 1) % n
            v_allow = math.sqrt(speeds[nxt] * speeds[nxt] + two_a_brake * float(seg_ds[i]))
            if v_allow < speeds[i]:
                speeds[i] = v_allow

    # 2 full closed-loop forward acceleration passes
    for _ in range(2):
        for i in range(n):
            nxt = (i + 1) % n
            v_allow = math.sqrt(speeds[i] * speeds[i] + two_a_accel * float(seg_ds[i]))
            if v_allow < speeds[nxt]:
                speeds[nxt] = v_allow

    return speeds


def optimize_raceline_and_speed(
    centerline,
    half_width_m: float = 1.15,
    margin_m: float = 0.28,
    mu_lat: float = 0.85,
    a_brake: float = 5.0,
    a_accel: float = 4.5,
    v_max: float = 8.0,
    iters: int = 25,
) -> Dict[str, np.ndarray]:
    """
    Optimize bounded lateral offsets along a closed `(N, 2)` centerline to minimize
    discrete curvature energy and compute a closed-loop kinematic speed profile.
    """
    cl = np.asarray(centerline, dtype=np.float64)
    if cl.ndim != 2 or cl.shape[1] != 2 or cl.shape[0] < 4:
        raise ValueError("centerline must have shape (N, 2) with N >= 4")

    n = cl.shape[0]
    tangents = np.roll(cl, -1, axis=0) - np.roll(cl, 1, axis=0)
    t_norms = np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)
    t_unit = tangents / t_norms
    normals = np.stack([-t_unit[:, 1], t_unit[:, 0]], axis=1)

    orig_curv = np.abs(_discrete_curvature(cl))
    orig_mean_curv = float(np.mean(orig_curv))

    max_offset = max(0.0, float(half_width_m) - float(margin_m))
    offsets = np.zeros(n, dtype=np.float64)
    best_offsets = offsets.copy()
    best_mean_curv = orig_mean_curv

    if max_offset > 0.0 and int(iters) > 0:
        grad_smooth_passes = max(3, min(14, n // 15))
        step_sizes = (0.35, 0.18, 0.09, 0.045, 0.02, 0.008, 0.003, 0.001)

        for _ in range(int(iters)):
            grad = _curvature_energy_gradient(cl, normals, offsets)
            grad_smooth = _cyclic_smooth(grad, passes=grad_smooth_passes)
            g_max = float(np.max(np.abs(grad_smooth)))
            if g_max < 1e-9:
                break
            direction = -grad_smooth / g_max

            cur_k = np.abs(_discrete_curvature(cl + offsets[:, None] * normals))
            cur_obj = float(np.mean(cur_k) + 0.35 * np.mean(cur_k * cur_k))

            accepted = False
            for step in step_sizes:
                cand = np.clip(offsets + step * direction, -max_offset, max_offset)
                cand = np.clip(_cyclic_smooth(cand, passes=1), -max_offset, max_offset)
                k_cand = np.abs(_discrete_curvature(cl + cand[:, None] * normals))
                cand_obj = float(np.mean(k_cand) + 0.35 * np.mean(k_cand * k_cand))
                if cand_obj < cur_obj - 1e-8:
                    offsets = cand
                    accepted = True
                    cand_mean = float(np.mean(k_cand))
                    if cand_mean < best_mean_curv:
                        best_mean_curv = cand_mean
                        best_offsets = offsets.copy()
                    break
            if not accepted:
                break

    final_k = np.abs(_discrete_curvature(cl + offsets[:, None] * normals))
    if float(np.mean(final_k)) > best_mean_curv + 1e-4:
        offsets = best_offsets

    raceline = cl + offsets[:, None] * normals
    curvature = np.abs(_discrete_curvature(raceline))
    opt_mean_curv = float(np.mean(curvature))
    speeds = _compute_speed_profile(
        raceline=raceline,
        abs_curvature=curvature,
        mu_lat=mu_lat,
        a_brake=a_brake,
        a_accel=a_accel,
        v_max=v_max,
    )

    return {
        "offsets": offsets,
        "raceline": raceline,
        "speeds": speeds,
        "curvature": curvature,
        "orig_mean_curv": np.float64(orig_mean_curv),
        "opt_mean_curv": np.float64(opt_mean_curv),
    }
