"""
2D LiDAR Occupancy-Grid SLAM Mapper, AMCL Particle Filter Localizer,
and Dynamic Minimum-Curvature Raceline & Speed Optimizer.
"""

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from numba import njit as _numba_njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _numba_njit = None
    _HAS_NUMBA = False

try:
    from scipy.optimize import Bounds as _ScipyBounds
    from scipy.optimize import minimize as _scipy_minimize

    _HAS_SCIPY_OPTIMIZE = True
except ImportError:  # pragma: no cover
    _ScipyBounds = None
    _scipy_minimize = None
    _HAS_SCIPY_OPTIMIZE = False


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Wrap angles in radians to [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


if _HAS_NUMBA:

    @_numba_njit(cache=True)
    def _amcl_score_particles_numba(
        particles: np.ndarray,
        r_sub: np.ndarray,
        a_sub: np.ndarray,
        probs: np.ndarray,
        field: np.ndarray,
        origin_x: float,
        origin_y: float,
        resolution_m: float,
        nx: int,
        ny: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fused Numba kernel for metric likelihood-field beam scoring + pose prior."""
        n_p = particles.shape[0]
        m_r = r_sub.shape[0]
        log_likelihood = np.empty(n_p, dtype=np.float64)
        mean_obs_like = np.empty(n_p, dtype=np.float64)
        log_p_bad = math.log(0.05)

        for i in range(n_p):
            px = particles[i, 0]
            py = particles[i, 1]
            pth = particles[i, 2]
            pgx = int(math.floor((px - origin_x) / resolution_m))
            pgy = int(math.floor((py - origin_y) / resolution_m))
            if 0 <= pgx < nx and 0 <= pgy < ny and probs[pgy, pgx] < 0.55:
                pose_prior = 1.0
                log_prior = 0.0
            else:
                pose_prior = 0.05
                log_prior = log_p_bad

            sum_log = 0.0
            for j in range(m_r):
                wa = pth + a_sub[j]
                ex = px + r_sub[j] * math.cos(wa)
                ey = py + r_sub[j] * math.sin(wa)
                gx = int(math.floor((ex - origin_x) / resolution_m))
                gy = int(math.floor((ey - origin_y) / resolution_m))
                sc = field[gy, gx] if (0 <= gx < nx and 0 <= gy < ny) else 0.0
                sum_log += math.log(0.90 * sc + 0.10)

            log_likelihood[i] = 0.35 * sum_log + log_prior
            mean_obs_like[i] = math.exp(sum_log / float(m_r)) * pose_prior

        return log_likelihood, mean_obs_like

    @_numba_njit(cache=True)
    def _amcl_estimate_pose_numba(
        particles: np.ndarray,
        w: np.ndarray,
        r2: float,
    ) -> Tuple[float, float, float]:
        """Fused Numba kernel for best-cluster weighted circular pose mean."""
        n_p = particles.shape[0]
        two_pi = 2.0 * math.pi
        best_i = 0
        best_cw = -1.0

        for i in range(n_p):
            xi = particles[i, 0]
            yi = particles[i, 1]
            thi = particles[i, 2]
            cw = 0.0
            for j in range(n_p):
                dx = xi - particles[j, 0]
                dy = yi - particles[j, 1]
                if dx * dx + dy * dy <= r2:
                    dth = ((thi - particles[j, 2] + math.pi) % two_pi) - math.pi
                    if abs(dth) <= 0.65:
                        cw += w[j]
            if cw > best_cw:
                best_cw = cw
                best_i = i

        bx = particles[best_i, 0]
        by = particles[best_i, 1]
        bth = particles[best_i, 2]
        w_sub_sum = 0.0
        sx = 0.0
        sy = 0.0
        ssin = 0.0
        scos = 0.0
        for j in range(n_p):
            dx = bx - particles[j, 0]
            dy = by - particles[j, 1]
            if dx * dx + dy * dy <= r2:
                dth = ((bth - particles[j, 2] + math.pi) % two_pi) - math.pi
                if abs(dth) <= 0.65:
                    wj = w[j]
                    w_sub_sum += wj
                    sx += wj * particles[j, 0]
                    sy += wj * particles[j, 1]
                    ssin += wj * math.sin(particles[j, 2])
                    scos += wj * math.cos(particles[j, 2])

        if w_sub_sum > 0.0:
            inv = 1.0 / w_sub_sum
            return sx * inv, sy * inv, math.atan2(ssin * inv, scos * inv)

        sx = 0.0
        sy = 0.0
        ssin = 0.0
        scos = 0.0
        for j in range(n_p):
            wj = w[j]
            sx += wj * particles[j, 0]
            sy += wj * particles[j, 1]
            ssin += wj * math.sin(particles[j, 2])
            scos += wj * math.cos(particles[j, 2])
        return sx, sy, math.atan2(ssin, scos)
else:  # pragma: no cover
    _amcl_score_particles_numba = None
    _amcl_estimate_pose_numba = None


def deskew_lidar_scan(
    ranges: np.ndarray,
    angles: np.ndarray,
    vx_mps: float,
    yaw_rate_rad_s: float,
    scan_duration_sec: float = 0.05,
    max_range_m: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized midpoint-referenced SE(2) LiDAR scan motion deskewing.

    Transforms each ray acquired at offset ``tau`` in ``[-T/2, +T/2]`` into the
    scan midpoint vehicle frame to remove straight-wall bending under rotation
    and high speed. Invalid and max-range beams are returned unchanged.
    """
    r_arr = np.asarray(ranges, dtype=np.float64).ravel().copy()
    a_arr = np.asarray(angles, dtype=np.float64).ravel().copy()
    if r_arr.size == 0 or r_arr.size != a_arr.size:
        return r_arr, a_arr
    dur = float(scan_duration_sec)
    vx = float(vx_mps) if math.isfinite(float(vx_mps)) else 0.0
    yr = float(yaw_rate_rad_s) if math.isfinite(float(yaw_rate_rad_s)) else 0.0
    if dur <= 1e-6 or (abs(vx) <= 1e-4 and abs(yr) <= 1e-4):
        return r_arr, a_arr

    valid = np.isfinite(r_arr) & np.isfinite(a_arr) & (r_arr > 0.01) & (r_arr < float(max_range_m) - 1e-3)
    if not np.any(valid):
        return r_arr, a_arr

    n_rays = r_arr.size
    tau = np.linspace(-0.5, 0.5, n_rays, dtype=np.float64) * dur
    rv = r_arr[valid]
    av = a_arr[valid]
    tv = tau[valid]

    px = rv * np.cos(av)
    py = rv * np.sin(av)

    dth = yr * tv
    th_half = 0.5 * dth
    dx = vx * tv * np.cos(th_half)
    dy = vx * tv * np.sin(th_half)

    cos_t = np.cos(dth)
    sin_t = np.sin(dth)
    mx = dx + cos_t * px - sin_t * py
    my = dy + sin_t * px + cos_t * py

    r_arr[valid] = np.hypot(mx, my)
    a_arr[valid] = np.arctan2(my, mx)
    return r_arr, a_arr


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

    def ensure_bounds(
        self,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
        pad_m: float = 2.0,
    ) -> bool:
        """
        Dynamically expand the occupancy grid when world coordinates `(min_x..max_x, min_y..max_y)`
        exceed current bounds, preserving exact cell-center alignment and incrementing `_version`.
        """
        min_xf = float(min_x)
        min_yf = float(min_y)
        max_xf = float(max_x)
        max_yf = float(max_y)
        if min_xf > max_xf:
            min_xf, max_xf = max_xf, min_xf
        if min_yf > max_yf:
            min_yf, max_yf = max_yf, min_yf

        cur_min_x = self.origin_x
        cur_max_x = self.origin_x + self.nx * self.resolution_m
        cur_min_y = self.origin_y
        cur_max_y = self.origin_y + self.ny * self.resolution_m

        if (
            min_xf >= cur_min_x
            and max_xf < cur_max_x
            and min_yf >= cur_min_y
            and max_yf < cur_max_y
        ):
            return False

        pad = max(0.0, float(pad_m))
        add_left = (
            max(0, int(math.ceil((self.origin_x - (min_xf - pad)) / self.resolution_m)))
            if min_xf < cur_min_x
            else 0
        )
        add_right = (
            max(0, int(math.floor(((max_xf + pad) - self.origin_x) / self.resolution_m)) + 1 - self.nx)
            if max_xf >= cur_max_x
            else 0
        )
        add_bottom = (
            max(0, int(math.ceil((self.origin_y - (min_yf - pad)) / self.resolution_m)))
            if min_yf < cur_min_y
            else 0
        )
        add_top = (
            max(0, int(math.floor(((max_yf + pad) - self.origin_y) / self.resolution_m)) + 1 - self.ny)
            if max_yf >= cur_max_y
            else 0
        )

        if add_left == 0 and add_right == 0 and add_bottom == 0 and add_top == 0:
            return False

        new_nx = self.nx + add_left + add_right
        new_ny = self.ny + add_bottom + add_top
        new_origin_x = self.origin_x - add_left * self.resolution_m
        new_origin_y = self.origin_y - add_bottom * self.resolution_m

        new_log_odds = np.zeros((new_ny, new_nx), dtype=np.float64)
        new_visited = np.zeros((new_ny, new_nx), dtype=bool)
        new_log_odds[add_bottom : add_bottom + self.ny, add_left : add_left + self.nx] = self.log_odds
        new_visited[add_bottom : add_bottom + self.ny, add_left : add_left + self.nx] = self.visited

        self.origin_x = new_origin_x
        self.origin_y = new_origin_y
        self.origin_xy = (self.origin_x, self.origin_y)
        self.nx = new_nx
        self.ny = new_ny
        self.width_m = self.nx * self.resolution_m
        self.height_m = self.ny * self.resolution_m
        self.log_odds = new_log_odds
        self.visited = new_visited
        self._version += 1
        return True

    def update_scan(
        self,
        x: float,
        y: float,
        heading: float,
        ranges: np.ndarray,
        angles: np.ndarray,
        max_range_m: float = 12.0,
        vx_mps: float = 0.0,
        yaw_rate_rad_s: float = 0.0,
        scan_duration_sec: float = 0.0,
    ) -> None:
        """
        Integrate a 2D LiDAR scan from pose `(x, y, heading)` using vectorized ray marching.
        `angles` are relative ray bearings (e.g. `LiDAR2D.relative_angles`).
        When `scan_duration_sec > 0`, applies midpoint SE(2) motion deskewing first.
        """
        if not (math.isfinite(float(x)) and math.isfinite(float(y)) and math.isfinite(float(heading))):
            return
        if abs(float(x)) > 5000.0 or abs(float(y)) > 5000.0:
            return
        ranges_arr = np.asarray(ranges, dtype=np.float64).ravel()
        angles_arr = np.asarray(angles, dtype=np.float64).ravel()
        if ranges_arr.size == 0 or angles_arr.size == 0:
            return
        if ranges_arr.size != angles_arr.size:
            raise ValueError("ranges and angles must have the same length")
        if float(scan_duration_sec) > 1e-6 and (abs(float(vx_mps)) > 1e-3 or abs(float(yaw_rate_rad_s)) > 1e-3):
            ranges_arr, angles_arr = deskew_lidar_scan(
                ranges_arr,
                angles_arr,
                vx_mps=vx_mps,
                yaw_rate_rad_s=yaw_rate_rad_s,
                scan_duration_sec=scan_duration_sec,
                max_range_m=max_range_m,
            )

        valid = np.isfinite(ranges_arr) & np.isfinite(angles_arr) & (ranges_arr > 0.01)
        if not np.any(valid):
            return

        r_valid = np.minimum(ranges_arr[valid], float(max_range_m))
        a_world = float(heading) + angles_arr[valid]
        cos_a = np.cos(a_world)
        sin_a = np.sin(a_world)

        end_x = float(x) + r_valid * cos_a
        end_y = float(y) + r_valid * sin_a
        self.ensure_bounds(
            min(float(x), float(np.min(end_x))),
            min(float(y), float(np.min(end_y))),
            max(float(x), float(np.max(end_x))),
            max(float(y), float(np.max(end_y))),
        )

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
    2D Augmented Monte Carlo Localization (AMCL) particle filter using a metric-scale
    Euclidean distance transform likelihood field, low-variance systematic resampling
    with adaptive post-resample jitter, and Augmented-MCL kidnapped-robot recovery.
    """

    def __init__(
        self,
        grid_mapper: OccupancyGridMapper,
        num_particles: int = 150,
        seed: int = 42,
        sigma_hit_m: float = 0.15,
        alpha_slow: float = 0.01,
        alpha_fast: float = 0.25,
    ):
        if num_particles <= 0:
            raise ValueError("num_particles must be positive")
        self.grid_mapper = grid_mapper
        self.num_particles = int(num_particles)
        self.sigma_hit_m = max(1e-3, float(sigma_hit_m))
        self.alpha_slow = float(np.clip(alpha_slow, 1e-5, 1.0))
        self.alpha_fast = float(np.clip(alpha_fast, 1e-4, 1.0))
        self.w_slow: float = 0.0
        self.w_fast: float = 0.0
        self._w_initialized: bool = False
        self.kidnap_recovery_count: int = 0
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
        self.w_slow = 0.0
        self.w_fast = 0.0
        self._w_initialized = False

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
    def _build_likelihood_field(
        probs: np.ndarray,
        resolution_m: float = 0.10,
        sigma_hit_m: float = 0.15,
    ) -> np.ndarray:
        """
        Build metric-scale occupancy likelihood field using `cv2.distanceTransform`
        with Gaussian decay `exp(-0.5 * (dist_m / sigma_hit_m)^2)`.
        """
        occ_mask = probs > 0.55
        if not np.any(occ_mask):
            return np.zeros_like(probs, dtype=np.float64)

        inv_occ = np.where(occ_mask, np.uint8(0), np.uint8(1))
        dist_px = cv2.distanceTransform(inv_occ, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        dist_m = dist_px.astype(np.float64) * max(1e-4, float(resolution_m))
        sigma = max(1e-3, float(sigma_hit_m))
        return np.exp(-0.5 * (dist_m / sigma) ** 2)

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
            self.sigma_hit_m,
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
        if self._build_likelihood_field is ParticleFilterLocalizer._build_likelihood_field:
            field = self._build_likelihood_field(
                probs,
                resolution_m=self.grid_mapper.resolution_m,
                sigma_hit_m=self.sigma_hit_m,
            )
        else:
            field = self._build_likelihood_field(probs)
        self._likelihood_cache_key = key
        self._cached_probs = probs
        self._cached_field = field
        return probs, field

    def _reseed_free_space_particles(
        self,
        indices: np.ndarray,
        r_sub: Optional[np.ndarray] = None,
        a_sub: Optional[np.ndarray] = None,
        field: Optional[np.ndarray] = None,
    ) -> int:
        """
        Re-seed selected particle indices into confident free grid cells (`extract_free_mask`).
        When scan rays and likelihood field are available, scores candidate headings per
        sampled free cell to accelerate kidnapped-robot convergence.
        """
        k = len(indices)
        if k <= 0:
            return 0
        free_mask = self.grid_mapper.extract_free_mask(thresh=0.40)
        fy, fx = np.nonzero(free_mask)
        if len(fx) == 0:
            return 0

        res = self.grid_mapper.resolution_m
        ox = self.grid_mapper.origin_x
        oy = self.grid_mapper.origin_y

        if r_sub is not None and a_sub is not None and field is not None and len(r_sub) > 0:
            n_cells = min(len(fx), max(k * 2, 160))
            pick = self.rng.integers(0, len(fx), size=n_cells)
            cx = ox + (fx[pick].astype(np.float64) + self.rng.uniform(0.0, 1.0, size=n_cells)) * res
            cy = oy + (fy[pick].astype(np.float64) + self.rng.uniform(0.0, 1.0, size=n_cells)) * res

            n_hdg = 8
            base_hdg = np.linspace(-math.pi, math.pi, n_hdg, endpoint=False) + self.rng.uniform(
                -math.pi / n_hdg, math.pi / n_hdg, size=n_cells
            )[:, None]
            cand_x = np.repeat(cx, n_hdg)
            cand_y = np.repeat(cy, n_hdg)
            cand_h = base_hdg.ravel()

            stride = max(1, len(r_sub) // 8)
            rq = r_sub[::stride]
            aq = a_sub[::stride]
            wa = cand_h[:, None] + aq[None, :]
            ex = cand_x[:, None] + rq[None, :] * np.cos(wa)
            ey = cand_y[:, None] + rq[None, :] * np.sin(wa)
            gx, gy = self.grid_mapper._world_to_grid_batch(ex, ey)
            inb = self.grid_mapper._in_bounds_mask(gx, gy)
            sc = np.zeros_like(ex, dtype=np.float64)
            sc[inb] = field[gy[inb], gx[inb]]
            cand_scores = np.sum(np.log(0.90 * sc + 0.10), axis=1).reshape(n_cells, n_hdg)

            best_h_idx = np.argmax(cand_scores, axis=1)
            best_cell_scores = cand_scores[np.arange(n_cells), best_h_idx]
            top_cells = np.argsort(best_cell_scores)[-k:]
            if len(top_cells) < k:
                top_cells = np.resize(top_cells, k)

            self.particles[indices, 0] = cx[top_cells]
            self.particles[indices, 1] = cy[top_cells]
            self.particles[indices, 2] = _wrap_angle(base_hdg[top_cells, best_h_idx[top_cells]])
            return k

        pick = self.rng.integers(0, len(fx), size=k)
        self.particles[indices, 0] = ox + (fx[pick].astype(np.float64) + self.rng.uniform(0.0, 1.0, size=k)) * res
        self.particles[indices, 1] = oy + (fy[pick].astype(np.float64) + self.rng.uniform(0.0, 1.0, size=k)) * res
        self.particles[indices, 2] = self.rng.uniform(-math.pi, math.pi, size=k)
        return k

    def _systematic_resample(
        self,
        n_eff: Optional[float] = None,
        p_rand: float = 0.0,
        r_sub: Optional[np.ndarray] = None,
        a_sub: Optional[np.ndarray] = None,
        field: Optional[np.ndarray] = None,
    ) -> None:
        """
        Perform low-variance systematic resampling, adaptive post-resample jitter,
        and Augmented-MCL free-space re-seeding when `p_rand > 0`.
        """
        n = self.num_particles
        positions = (self.rng.random() + np.arange(n, dtype=np.float64)) / n
        cumsum = np.cumsum(self.weights)
        cumsum[-1] = 1.0
        indices = np.searchsorted(cumsum, positions)
        self.particles = self.particles[indices].copy()

        # Adaptive post-resample jitter inversely scaled by effective sample diversity
        n_eff_ratio = float(n_eff) / n if n_eff is not None else 0.5
        collapse = max(0.0, min(1.0, 1.0 - n_eff_ratio))
        jitter_xy = 0.012 + 0.032 * collapse
        jitter_th = 0.010 + 0.025 * collapse
        self.particles[:, 0] += self.rng.normal(0.0, jitter_xy, size=n)
        self.particles[:, 1] += self.rng.normal(0.0, jitter_xy, size=n)
        self.particles[:, 2] = _wrap_angle(
            self.particles[:, 2] + self.rng.normal(0.0, jitter_th, size=n)
        )

        if p_rand > 0.0:
            rand_mask = self.rng.random(n) < min(0.65, float(p_rand))
            rand_indices = np.nonzero(rand_mask)[0]
            if len(rand_indices) > 0:
                reseeded = self._reseed_free_space_particles(
                    rand_indices, r_sub=r_sub, a_sub=a_sub, field=field
                )
                if reseeded > 0:
                    self.kidnap_recovery_count += 1

        self.weights.fill(1.0 / n)

    def update(
        self,
        ranges: np.ndarray,
        angles: np.ndarray,
        max_range_m: float = 12.0,
        subsample: int = 18,
        ignore_sectors: Optional[Any] = None,
        ignore_mask: Optional[np.ndarray] = None,
    ) -> None:
        """
        Score particles against the metric occupancy likelihood field using subsampled
        LiDAR hit endpoints, update Augmented-MCL `w_slow`/`w_fast` recovery trackers,
        and perform low-variance systematic resampling when needed.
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
        if ignore_mask is not None:
            im = np.asarray(ignore_mask, dtype=bool).ravel()
            if im.shape == ranges_arr.shape:
                hit_mask &= ~im
        if ignore_sectors is not None:
            ign_arr = np.asarray(ignore_sectors)
            if ign_arr.dtype == bool and ign_arr.ravel().shape == ranges_arr.shape:
                hit_mask &= ~ign_arr.ravel()
            else:
                for sec in ignore_sectors:
                    a_lo, a_hi = float(sec[0]), float(sec[1])
                    if a_lo <= a_hi:
                        hit_mask &= ~((angles_arr >= a_lo) & (angles_arr <= a_hi))
                    else:
                        hit_mask &= ~((angles_arr >= a_lo) | (angles_arr <= a_hi))

        if not np.any(hit_mask):
            return

        r_hits = ranges_arr[hit_mask]
        a_hits = angles_arr[hit_mask]
        sub = max(1, int(subsample))
        stride = 1 if sub <= 1 else max(1, min(sub, len(r_hits) // min(len(r_hits), 12)))
        r_sub = r_hits[::stride]
        a_sub = a_hits[::stride]

        probs, field = self._get_cached_probs_and_field()

        use_cpp_amcl = False
        try:
            from core.cpp_bridge import cpp_amcl_score_particles, is_cpp_core_available

            use_cpp_amcl = is_cpp_core_available()
        except Exception:
            use_cpp_amcl = False

        if use_cpp_amcl:
            gm = self.grid_mapper
            log_likelihood, mean_obs_like = cpp_amcl_score_particles(
                self.particles,
                r_sub,
                a_sub,
                probs,
                field,
                float(gm.origin_x),
                float(gm.origin_y),
                float(gm.resolution_m),
            )
        elif _HAS_NUMBA:
            gm = self.grid_mapper
            log_likelihood, mean_obs_like = _amcl_score_particles_numba(
                self.particles,
                np.ascontiguousarray(r_sub, dtype=np.float64),
                np.ascontiguousarray(a_sub, dtype=np.float64),
                probs,
                field,
                float(gm.origin_x),
                float(gm.origin_y),
                float(gm.resolution_m),
                int(gm.nx),
                int(gm.ny),
            )
        else:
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
            log_beam = np.log(beam_likelihood)
            log_likelihood = 0.35 * np.sum(log_beam, axis=1) + np.log(pose_prior)
            mean_obs_like = np.exp(np.mean(log_beam, axis=1)) * pose_prior

        log_w = np.log(np.maximum(self.weights, 1e-300)) + log_likelihood
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        w_sum = float(np.sum(w))
        if not math.isfinite(w_sum) or w_sum <= 0.0:
            self.weights.fill(1.0 / self.num_particles)
            return
        self.weights = w / w_sum

        # Normalized observation quality in (0, 1] for Augmented-MCL w_slow / w_fast
        w_avg = float(np.sum(self.weights * mean_obs_like))
        if not self._w_initialized:
            self.w_slow = w_avg
            self.w_fast = w_avg
            self._w_initialized = True
        else:
            self.w_slow += self.alpha_slow * (w_avg - self.w_slow)
            self.w_fast += self.alpha_fast * (w_avg - self.w_fast)

        p_rand = 0.0
        if self.w_slow > 1e-6:
            ratio_drop = max(0.0, 1.0 - self.w_fast / self.w_slow)
            if ratio_drop > 0.22 and self.w_fast < 0.68:
                p_rand = min(0.65, ratio_drop)

        n_eff = 1.0 / float(np.sum(self.weights * self.weights))
        if n_eff < 0.65 * self.num_particles or p_rand > 0.0:
            self._systematic_resample(
                n_eff=n_eff, p_rand=p_rand, r_sub=r_sub, a_sub=a_sub, field=field
            )

    def estimate_pose(self, cluster_radius_m: float = 0.75) -> Tuple[float, float, float]:
        """Return best-cluster weighted circular mean `(mean_x, mean_y, mean_theta)`."""
        w_sum = float(np.sum(self.weights))
        if not math.isfinite(w_sum) or w_sum <= 0.0:
            w = np.full(self.num_particles, 1.0 / self.num_particles, dtype=np.float64)
        else:
            w = self.weights / w_sum

        n = self.num_particles
        r2 = float(cluster_radius_m) * float(cluster_radius_m)
        if _HAS_NUMBA and n <= 800:
            return _amcl_estimate_pose_numba(self.particles, w, r2)
        if n <= 800:
            dx = self.particles[:, 0:1] - self.particles[:, 0:1].T
            dy = self.particles[:, 1:2] - self.particles[:, 1:2].T
            dth = _wrap_angle(self.particles[:, 2:3] - self.particles[:, 2:3].T)
            in_cluster = (dx * dx + dy * dy <= r2) & (np.abs(dth) <= 0.65)
            cluster_weights = in_cluster @ w
            best_idx = int(np.argmax(cluster_weights))
            mask = in_cluster[best_idx]
        else:
            best_idx = int(np.argmax(w))
            dx = self.particles[:, 0] - self.particles[best_idx, 0]
            dy = self.particles[:, 1] - self.particles[best_idx, 1]
            dth = _wrap_angle(self.particles[:, 2] - self.particles[best_idx, 2])
            mask = (dx * dx + dy * dy <= r2) & (np.abs(dth) <= 0.65)

        if np.any(mask):
            w_sub = w[mask]
            w_sub_sum = float(np.sum(w_sub))
            wc = w_sub / w_sub_sum if w_sub_sum > 0.0 else np.full(int(np.sum(mask)), 1.0 / int(np.sum(mask)))
            pts = self.particles[mask]
        else:
            wc = w
            pts = self.particles

        mean_x = float(np.sum(wc * pts[:, 0]))
        mean_y = float(np.sum(wc * pts[:, 1]))
        sin_mean = float(np.sum(wc * np.sin(pts[:, 2])))
        cos_mean = float(np.sum(wc * np.cos(pts[:, 2])))
        mean_theta = float(math.atan2(sin_mean, cos_mean))
        return (mean_x, mean_y, mean_theta)


def resample_closed_polyline(
    pts: np.ndarray,
    num_points: Optional[int] = None,
    min_spacing_m: float = 1e-4,
) -> np.ndarray:
    """
    Deduplicate near-zero segments and uniformly re-sample a closed `(N, 2)`
    polyline by cumulative arc-length, guaranteeing strictly positive spacing.
    """
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        raise ValueError("pts must have shape (N, 2) with N >= 3")

    kept = [arr[0]]
    for i in range(1, len(arr)):
        if math.hypot(float(arr[i, 0] - kept[-1][0]), float(arr[i, 1] - kept[-1][1])) > min_spacing_m:
            kept.append(arr[i])
    if len(kept) > 1 and math.hypot(float(kept[0][0] - kept[-1][0]), float(kept[0][1] - kept[-1][1])) <= min_spacing_m:
        kept.pop()
    if len(kept) < 3:
        raise ValueError("polyline must contain at least 3 distinct points")

    clean = np.asarray(kept, dtype=np.float64)
    closed = np.vstack([clean, clean[0:1]])
    seg_ds = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_ds)])
    total_len = float(cum_s[-1])
    if total_len <= 1e-6:
        raise ValueError("closed polyline total length must be positive")

    target_n = len(arr) if num_points is None else max(4, int(num_points))
    s_samples = np.linspace(0.0, total_len, target_n, endpoint=False)
    rx = np.interp(s_samples, cum_s, closed[:, 0])
    ry = np.interp(s_samples, cum_s, closed[:, 1])
    return np.stack([rx, ry], axis=1)


def compute_theoretical_lap_sec(raceline: np.ndarray, speeds: np.ndarray) -> float:
    """Compute theoretical closed-loop lap time in seconds from raceline geometry and speed profile."""
    pts = np.asarray(raceline, dtype=np.float64)
    spd = np.asarray(speeds, dtype=np.float64)
    seg_ds = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    v_avg = 0.5 * (spd + np.roll(spd, -1))
    return float(np.sum(seg_ds / np.maximum(v_avg, 1e-6)))


def _signed_polygon_area(pts: np.ndarray) -> float:
    """Compute signed shoelace area (>0 for CCW, <0 for CW) of a closed `(N, 2)` loop."""
    nxt = np.roll(pts, -1, axis=0)
    return 0.5 * float(np.sum(pts[:, 0] * nxt[:, 1] - nxt[:, 0] * pts[:, 1]))


def _min_curv_obj_and_grad(
    alpha: np.ndarray,
    centerline: np.ndarray,
    normals: np.ndarray,
    lam_smooth: float,
    lam_center: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """
    Evaluate closed-loop minimum-curvature energy and its exact analytical
    gradient with respect to lateral offsets `alpha`:
        J(alpha) = sum_i kappa_i(alpha)^2 * ds_i + lam_smooth * sum_i (alpha_{i+1} - 2*alpha_i + alpha_{i-1})^2
                   + lam_center * sum_i alpha_i^2.
    """
    pts = centerline + alpha[:, None] * normals
    u = pts - np.roll(pts, 1, axis=0)
    w = np.roll(pts, -1, axis=0) - pts

    a2 = np.maximum(u[:, 0] * u[:, 0] + u[:, 1] * u[:, 1], 1e-12)
    b2 = np.maximum(w[:, 0] * w[:, 0] + w[:, 1] * w[:, 1], 1e-12)
    a = np.sqrt(a2)
    b = np.sqrt(b2)
    s_bar = np.maximum(0.5 * (a + b), 1e-6)

    cross = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
    dot = u[:, 0] * w[:, 0] + u[:, 1] * w[:, 1]
    theta = np.arctan2(cross, dot)

    e_curv = float(np.sum((theta * theta) / s_bar))

    coef1 = (2.0 * theta) / s_bar
    coef2 = (theta * theta) / (s_bar * s_bar)
    dtheta_du = np.stack([u[:, 1], -u[:, 0]], axis=1) / a2[:, None]
    dtheta_dw = np.stack([-w[:, 1], w[:, 0]], axis=1) / b2[:, None]
    ds_du = u / (2.0 * a[:, None])
    ds_dw = w / (2.0 * b[:, None])

    dE_du = coef1[:, None] * dtheta_du - coef2[:, None] * ds_du
    dE_dw = coef1[:, None] * dtheta_dw - coef2[:, None] * ds_dw
    grad_pts = dE_du - dE_dw + np.roll(dE_dw, 1, axis=0) - np.roll(dE_du, -1, axis=0)
    grad_curv = np.sum(grad_pts * normals, axis=1)

    diff2 = np.roll(alpha, -1) - 2.0 * alpha + np.roll(alpha, 1)
    e_smooth = float(lam_smooth) * float(np.sum(diff2 * diff2))
    grad_smooth = 2.0 * float(lam_smooth) * (np.roll(diff2, 1) - 2.0 * diff2 + np.roll(diff2, -1))

    e_center = float(lam_center) * float(np.sum(alpha * alpha))
    grad_center = 2.0 * float(lam_center) * alpha

    return e_curv + e_smooth + e_center, grad_curv + grad_smooth + grad_center


def _solve_min_curv_qp_offsets(
    cl: np.ndarray,
    normals: np.ndarray,
    min_offsets: np.ndarray,
    max_offsets: np.ndarray,
    iters: int,
    orig_mean_curv: float = float("inf"),
) -> np.ndarray:
    """
    Solve bounded closed-loop minimum-curvature offsets via coarse-to-fine
    two-pass iterative L-BFGS-B optimization.
    """
    n = len(cl)
    alpha0 = np.zeros(n, dtype=np.float64)

    if n > 120:
        stride = max(2, n // 80)
        idx_c = np.arange(0, n, stride)
        if len(idx_c) >= 6:
            cl_c = cl[idx_c]
            t_c = np.roll(cl_c, -1, axis=0) - np.roll(cl_c, 1, axis=0)
            t_c /= np.maximum(np.linalg.norm(t_c, axis=1, keepdims=True), 1e-9)
            n_c = np.stack([-t_c[:, 1], t_c[:, 0]], axis=1)
            bounds_c = _ScipyBounds(min_offsets[idx_c], max_offsets[idx_c])
            res_c = _scipy_minimize(
                _min_curv_obj_and_grad,
                np.zeros(len(idx_c), dtype=np.float64),
                args=(cl_c, n_c, 0.04, 1e-4),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_c,
                options={"maxiter": 80, "maxcor": 15, "ftol": 1e-8},
            )
            xp = np.append(idx_c, n)
            fp = np.append(res_c.x, res_c.x[0])
            alpha0 = np.clip(np.interp(np.arange(n), xp, fp), min_offsets, max_offsets)

    bounds = _ScipyBounds(min_offsets, max_offsets)
    maxiter_1 = min(150, max(80, int(iters) * 3))
    maxiter_2 = min(200, max(100, int(iters) * 4))

    res1 = _scipy_minimize(
        _min_curv_obj_and_grad,
        alpha0,
        args=(cl, normals, 0.05, 0.0),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter_1, "maxcor": 20, "ftol": 1e-9},
    )
    res2 = _scipy_minimize(
        _min_curv_obj_and_grad,
        np.clip(res1.x, min_offsets, max_offsets),
        args=(cl, normals, 0.008, 0.0),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter_2, "maxcor": 20, "ftol": 1e-10},
    )

    alpha_p2 = np.clip(res2.x, min_offsets, max_offsets)
    e_orig, _ = _min_curv_obj_and_grad(np.zeros(n, dtype=np.float64), cl, normals, 0.0, 0.0)
    e_p2, _ = _min_curv_obj_and_grad(alpha_p2, cl, normals, 0.0, 0.0)
    if e_p2 < e_orig:
        return alpha_p2
    alpha_p1 = np.clip(res1.x, min_offsets, max_offsets)
    e_p1, _ = _min_curv_obj_and_grad(alpha_p1, cl, normals, 0.0, 0.0)
    return alpha_p1 if e_p1 < e_orig else np.zeros(n, dtype=np.float64)


def _solve_grad_offsets(
    cl: np.ndarray,
    normals: np.ndarray,
    min_offsets: np.ndarray,
    max_offsets: np.ndarray,
    iters: int,
    orig_mean_curv: float,
) -> np.ndarray:
    """Fallback smoothed-gradient descent curvature optimizer."""
    n = len(cl)
    offsets = np.zeros(n, dtype=np.float64)
    best_offsets = offsets.copy()
    best_mean_curv = orig_mean_curv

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
            cand = np.clip(offsets + step * direction, min_offsets, max_offsets)
            cand = np.clip(_cyclic_smooth(cand, passes=1), min_offsets, max_offsets)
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
    return offsets


def _compute_speed_profile(
    raceline: np.ndarray,
    abs_curvature: np.ndarray,
    mu_lat: float,
    a_brake: float,
    a_accel: float,
    v_max: float,
    v_switch: Optional[float] = None,
) -> np.ndarray:
    """
    Compute Kamm friction-circle coupled lateral-grip and forward/backward
    acceleration-limited closed-loop speeds, with optional motor power tapering
    above `v_switch`.
    """
    if v_switch is not None and float(v_switch) <= 0.0:
        raise ValueError("v_switch must be positive when provided")

    n = len(raceline)
    mu_g = max(1e-3, float(mu_lat) * 9.81)
    v_grip = np.sqrt(mu_g / np.maximum(1e-4, abs_curvature))
    speeds = np.minimum(float(v_max), v_grip).astype(np.float64)

    next_pts = np.roll(raceline, -1, axis=0)
    seg_ds = np.maximum(np.linalg.norm(next_pts - raceline, axis=1), 1e-6)

    a_brk_max = max(0.0, float(a_brake))
    a_acc_max = max(0.0, float(a_accel))
    v_switch_val = float(v_switch) if v_switch is not None else None

    # 2 full closed-loop backward braking passes with Kamm friction-circle coupling
    for _ in range(2):
        for i in range(n - 1, -1, -1):
            nxt = (i + 1) % n
            v_nxt = float(speeds[nxt])
            k_seg = float(abs_curvature[nxt])
            lat_ratio = min(1.0, (v_nxt * v_nxt * k_seg) / mu_g)
            a_lon_avail = a_brk_max * math.sqrt(max(0.05, 1.0 - lat_ratio * lat_ratio))
            v_allow = math.sqrt(v_nxt * v_nxt + 2.0 * a_lon_avail * float(seg_ds[i]))
            if v_allow < speeds[i]:
                speeds[i] = v_allow

    # 2 full closed-loop forward acceleration passes with Kamm friction-circle + motor power taper
    for _ in range(2):
        for i in range(n):
            nxt = (i + 1) % n
            v_i = float(speeds[i])
            k_seg = float(abs_curvature[i])
            lat_ratio = min(1.0, (v_i * v_i * k_seg) / mu_g)
            a_acc_eff = a_acc_max
            if v_switch_val is not None:
                a_acc_eff = a_acc_max * (v_switch_val / max(v_switch_val, v_i))
            a_lon_avail = a_acc_eff * math.sqrt(max(0.05, 1.0 - lat_ratio * lat_ratio))
            v_allow = math.sqrt(v_i * v_i + 2.0 * a_lon_avail * float(seg_ds[i]))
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
    left_half_widths: Optional[Sequence[float]] = None,
    right_half_widths: Optional[Sequence[float]] = None,
    resample_raceline: bool = False,
    solver: str = "qp",
    v_switch: Optional[float] = None,
    return_metrics: bool = False,
) -> Dict[str, Any]:
    """
    Optimize bounded (symmetric or per-waypoint asymmetric) lateral offsets along a
    closed `(N, 2)` centerline to minimize curvature energy via iterative
    L-BFGS-B (`solver="qp"`) or smoothed-gradient fallback (`solver="grad"`),
    and compute a Kamm friction-circle coupled closed-loop speed profile.
    """
    solver_norm = str(solver).strip().lower()
    if solver_norm not in ("qp", "grad"):
        raise ValueError(f"Unsupported solver {solver!r}; expected 'qp' or 'grad'")

    cl_in = np.asarray(centerline, dtype=np.float64)
    if cl_in.ndim != 2 or cl_in.shape[1] != 2 or cl_in.shape[0] < 4:
        raise ValueError("centerline must have shape (N, 2) with N >= 4")

    n = cl_in.shape[0]
    if left_half_widths is not None:
        left_w = np.asarray(left_half_widths, dtype=np.float64).ravel()
        if left_w.shape != (n,):
            raise ValueError(f"left_half_widths must have length {n}, got {left_w.shape}")
    else:
        left_w = np.full(n, float(half_width_m), dtype=np.float64)

    if right_half_widths is not None:
        right_w = np.asarray(right_half_widths, dtype=np.float64).ravel()
        if right_w.shape != (n,):
            raise ValueError(f"right_half_widths must have length {n}, got {right_w.shape}")
    else:
        right_w = np.full(n, float(half_width_m), dtype=np.float64)

    # Canonicalize winding order (CCW) before optimization so CW/CCW loops produce
    # identical minimum-curvature geometry; flip offsets & raceline back afterward.
    reversed_winding = _signed_polygon_area(cl_in) < -1e-9
    if reversed_winding:
        cl = cl_in[::-1].copy()
        left_work = right_w[::-1].copy()
        right_work = left_w[::-1].copy()
    else:
        cl = cl_in.copy()
        left_work = left_w
        right_work = right_w

    raw_seg_ds = np.linalg.norm(np.roll(cl, -1, axis=0) - cl, axis=1)
    if float(np.min(raw_seg_ds)) <= 1e-5:
        cl = resample_closed_polyline(cl, num_points=n)

    max_offsets = np.maximum(0.0, left_work - float(margin_m))
    min_offsets = -np.maximum(0.0, right_work - float(margin_m))

    tangents = np.roll(cl, -1, axis=0) - np.roll(cl, 1, axis=0)
    t_norms = np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)
    t_unit = tangents / t_norms
    normals = np.stack([-t_unit[:, 1], t_unit[:, 0]], axis=1)

    orig_curv = np.abs(_discrete_curvature(cl))
    orig_mean_curv = float(np.mean(orig_curv))
    peak_curv_orig = float(np.max(orig_curv))

    use_qp = solver_norm == "qp" and _HAS_SCIPY_OPTIMIZE
    solver_used = "qp" if use_qp else "grad"

    offsets = np.zeros(n, dtype=np.float64)
    if (np.any(max_offsets > 0.0) or np.any(min_offsets < 0.0)) and int(iters) > 0:
        if use_qp:
            offsets = _solve_min_curv_qp_offsets(
                cl, normals, min_offsets, max_offsets, int(iters), orig_mean_curv=orig_mean_curv
            )
        else:
            offsets = _solve_grad_offsets(
                cl, normals, min_offsets, max_offsets, int(iters), orig_mean_curv
            )

    raceline = cl + offsets[:, None] * normals
    rl_seg_ds = np.linalg.norm(np.roll(raceline, -1, axis=0) - raceline, axis=1)
    med_ds = float(np.median(rl_seg_ds)) if len(rl_seg_ds) > 0 else 0.0
    if resample_raceline or float(np.min(rl_seg_ds)) <= 1e-4 or (med_ds > 1e-5 and float(np.min(rl_seg_ds)) < 0.08 * med_ds):
        raceline = resample_closed_polyline(raceline, num_points=n)

    if reversed_winding:
        offsets = -offsets[::-1].copy()
        raceline = raceline[::-1].copy()

    curvature = np.abs(_discrete_curvature(raceline))
    opt_mean_curv = float(np.mean(curvature))
    peak_curv_opt = float(np.max(curvature))
    speeds = _compute_speed_profile(
        raceline=raceline,
        abs_curvature=curvature,
        mu_lat=mu_lat,
        a_brake=a_brake,
        a_accel=a_accel,
        v_max=v_max,
        v_switch=v_switch,
    )

    result: Dict[str, Any] = {
        "offsets": offsets,
        "raceline": raceline,
        "speeds": speeds,
        "curvature": curvature,
        "orig_mean_curv": np.float64(orig_mean_curv),
        "opt_mean_curv": np.float64(opt_mean_curv),
    }
    if return_metrics:
        result.update(
            {
                "solver_used": solver_used,
                "theoretical_lap_sec": compute_theoretical_lap_sec(raceline, speeds),
                "peak_curv_orig": np.float64(peak_curv_orig),
                "peak_curv_opt": np.float64(peak_curv_opt),
            }
        )
    return result


from slam_graph import PoseGraphSLAM, ScanMatcher2D  # noqa: E402, F401
