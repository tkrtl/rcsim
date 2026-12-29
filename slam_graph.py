"""
2D Hybrid Point-to-Line / Point-to-Point ICP Scan-Matcher,
SE(2) Pose-Graph Loop-Closure SLAM, and Rigid Trajectory Alignment (ATE).

Pure NumPy + SciPy implementation with graceful dense fallback when
``scipy.sparse`` is unavailable. Designed for noisy-odometry / zero-GT
Lap-1 mapping and loop-closure map rebuilding before Phase-2 AMCL racing.
"""

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.spatial import cKDTree as _cKDTree
except ImportError:  # pragma: no cover
    _cKDTree = None

try:
    from scipy import sparse as _sp_sparse
    from scipy.sparse.linalg import spsolve as _sp_spsolve

    _HAS_SPARSE = True
except ImportError:  # pragma: no cover
    _sp_sparse = None
    _sp_spsolve = None
    _HAS_SPARSE = False


Pose2D = Tuple[float, float, float]
Edge2D = Tuple[int, int, Pose2D, Tuple[float, float, float]]


def _wrap_angle_scalar(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def se2_compose(p1: Pose2D, p2: Pose2D) -> Pose2D:
    """Compose SE(2) poses ``p1 (+) p2``."""
    x1, y1, th1 = float(p1[0]), float(p1[1]), float(p1[2])
    x2, y2, th2 = float(p2[0]), float(p2[1]), float(p2[2])
    c = math.cos(th1)
    s = math.sin(th1)
    return (x1 + c * x2 - s * y2, y1 + s * x2 + c * y2, _wrap_angle_scalar(th1 + th2))


def se2_relative(p_from: Pose2D, p_to: Pose2D) -> Pose2D:
    """Compute relative SE(2) transform ``inv(p_from) (+) p_to`` in ``p_from`` frame."""
    x1, y1, th1 = float(p_from[0]), float(p_from[1]), float(p_from[2])
    x2, y2, th2 = float(p_to[0]), float(p_to[1]), float(p_to[2])
    dx = x2 - x1
    dy = y2 - y1
    c = math.cos(th1)
    s = math.sin(th1)
    return (c * dx + s * dy, -s * dx + c * dy, _wrap_angle_scalar(th2 - th1))


def align_trajectory_se2_ate(est_xy: np.ndarray, gt_xy: np.ndarray) -> float:
    """
    Compute optimal 2D rigid Kabsch/Procrustes aligned ATE RMSE (meters)
    with ``det(R) = +1`` (rotation + translation, no reflection).
    """
    a = np.asarray(est_xy, dtype=np.float64)
    b = np.asarray(gt_xy, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != 2 or b.shape[1] != 2:
        return float("inf")
    n = min(len(a), len(b))
    if n < 2:
        return 0.0
    a = a[:n]
    b = b[:n]
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("inf")

    mu_a = np.mean(a, axis=0)
    mu_b = np.mean(b, axis=0)
    ac = a - mu_a
    bc = b - mu_b

    cov = ac.T @ bc
    u, _s, vt = np.linalg.svd(cov)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0.0:
        vt_fix = vt.copy()
        vt_fix[-1, :] *= -1.0
        r = vt_fix.T @ u.T
    aligned = (ac @ r.T) + mu_b
    err2 = np.sum((aligned - b) ** 2, axis=1)
    return float(math.sqrt(float(np.mean(err2))))


def scan_to_points_local(
    ranges: np.ndarray,
    angles: np.ndarray,
    max_range_m: float = 15.0,
    min_range_m: float = 0.10,
    max_points: int = 220,
) -> np.ndarray:
    """Filter finite LiDAR hits and stride uniformly to ``<= max_points`` local ``(K, 2)`` points."""
    r_arr = np.asarray(ranges, dtype=np.float64).ravel()
    a_arr = np.asarray(angles, dtype=np.float64).ravel()
    if r_arr.size == 0 or r_arr.size != a_arr.size:
        return np.zeros((0, 2), dtype=np.float64)
    valid = (
        np.isfinite(r_arr)
        & np.isfinite(a_arr)
        & (r_arr > float(min_range_m))
        & (r_arr < float(max_range_m) - 0.15)
    )
    if not np.any(valid):
        return np.zeros((0, 2), dtype=np.float64)
    rv = r_arr[valid]
    av = a_arr[valid]
    if len(rv) > int(max_points) > 0:
        idx = np.linspace(0, len(rv) - 1, int(max_points), dtype=np.int32)
        rv = rv[idx]
        av = av[idx]
    return np.column_stack([rv * np.cos(av), rv * np.sin(av)])


def _transform_points_2d(pts: np.ndarray, pose: Pose2D) -> np.ndarray:
    c = math.cos(float(pose[2]))
    s = math.sin(float(pose[2]))
    x = pts[:, 0]
    y = pts[:, 1]
    return np.column_stack([float(pose[0]) + c * x - s * y, float(pose[1]) + s * x + c * y])


def _estimate_normals(pts: np.ndarray, max_neighbor_dist_m: float = 0.55) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate local unit normals from ordered 2D scan points using adjacent neighbor
    segments when both neighbor gaps are smaller than ``max_neighbor_dist_m``.
    """
    n = len(pts)
    normals = np.zeros((n, 2), dtype=np.float64)
    has_normal = np.zeros(n, dtype=bool)
    if n < 3:
        return normals, has_normal

    d_prev = np.linalg.norm(pts[1:-1] - pts[:-2], axis=1)
    d_next = np.linalg.norm(pts[2:] - pts[1:-1], axis=1)
    chord = pts[2:] - pts[:-2]
    chord_len = np.linalg.norm(chord, axis=1)
    ok = (d_prev < max_neighbor_dist_m) & (d_next < max_neighbor_dist_m) & (chord_len > 1e-6)
    if np.any(ok):
        idx = np.flatnonzero(ok) + 1
        cl = chord_len[ok]
        tx = chord[ok, 0] / cl
        ty = chord[ok, 1] / cl
        normals[idx, 0] = -ty
        normals[idx, 1] = tx
        has_normal[idx] = True
    return normals, has_normal


def _query_nn(dst_pts: np.ndarray, src_world: np.ndarray, tree: Any = None) -> Tuple[np.ndarray, np.ndarray]:
    if tree is not None:
        dists, idx = tree.query(src_world, k=1)
        return np.asarray(dists, dtype=np.float64), np.asarray(idx, dtype=np.int32)
    diff = src_world[:, None, :] - dst_pts[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    idx = np.argmin(d2, axis=1)
    dists = np.sqrt(d2[np.arange(len(src_world)), idx])
    return dists, idx.astype(np.int32)


def _has_corner_geometry(
    normals: np.ndarray,
    has_normal: np.ndarray,
    min_eig_ratio: float = 0.12,
) -> bool:
    """Return True only when scan normals span 2D directions (rejects straight corridors)."""
    if normals is None or has_normal is None:
        return False
    valid = np.asarray(has_normal, dtype=bool)
    if int(np.sum(valid)) < 12:
        return False
    n_mat = np.asarray(normals, dtype=np.float64)[valid]
    gram = n_mat.T @ n_mat
    eigs = np.linalg.eigvalsh(gram)
    eig_min = float(max(0.0, eigs[0]))
    eig_max = float(max(eigs[1], 1e-9))
    return (eig_min / eig_max) >= float(min_eig_ratio)


class ScanMatcher2D:
    """Hybrid point-to-line + point-to-point Gauss-Newton 2D ICP with odometry prior."""

    def __init__(
        self,
        max_iters: int = 20,
        tol: float = 1e-4,
        max_corr_dist_m: float = 0.85,
        fine_corr_dist_m: float = 0.45,
        huber_delta_m: float = 0.12,
        min_inliers: int = 18,
        prior_weight_xy: float = 2.5,
        prior_weight_th: float = 0.4,
        p2p_corner_weight: float = 0.0,
        max_trans_corr_m: float = 0.65,
        max_rot_corr_rad: float = 0.35,
    ) -> None:
        self.max_iters = max(1, int(max_iters))
        self.tol = max(1e-7, float(tol))
        self.max_corr_dist_m = max(0.05, float(max_corr_dist_m))
        self.fine_corr_dist_m = max(0.05, float(fine_corr_dist_m))
        self.huber_delta_m = max(0.01, float(huber_delta_m))
        self.min_inliers = max(4, int(min_inliers))
        self.prior_weight_xy = max(0.0, float(prior_weight_xy))
        self.prior_weight_th = max(0.0, float(prior_weight_th))
        self.p2p_corner_weight = max(0.0, float(p2p_corner_weight))
        self.max_trans_corr_m = max(0.05, float(max_trans_corr_m))
        self.max_rot_corr_rad = max(0.02, float(max_rot_corr_rad))

    def match(
        self,
        src_pts: np.ndarray,
        dst_pts: np.ndarray,
        init_pose: Pose2D = (0.0, 0.0, 0.0),
        dst_normals: Optional[np.ndarray] = None,
        dst_has_normal: Optional[np.ndarray] = None,
        max_corr_override: Optional[float] = None,
        enforce_gate: bool = True,
        use_cpp: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Align local ``src_pts`` onto world ``dst_pts`` starting from ``init_pose``."""
        init_p: Pose2D = (float(init_pose[0]), float(init_pose[1]), _wrap_angle_scalar(float(init_pose[2])))
        fail_out: Dict[str, Any] = {
            "pose": init_p,
            "raw_pose": init_p,
            "rmse": float("inf"),
            "inlier_ratio": 0.0,
            "inliers": 0,
            "iters": 0,
            "converged": False,
            "fitness_ok": False,
        }
        if not all(math.isfinite(v) for v in init_p):
            return fail_out

        src = np.asarray(src_pts, dtype=np.float64)
        dst = np.asarray(dst_pts, dtype=np.float64)
        if src.ndim != 2 or dst.ndim != 2 or src.shape[1] != 2 or dst.shape[1] != 2:
            return fail_out
        src_ok = np.all(np.isfinite(src), axis=1)
        dst_ok = np.all(np.isfinite(dst), axis=1)
        src = src[src_ok]
        dst = dst[dst_ok]
        if len(src) < self.min_inliers or len(dst) < self.min_inliers:
            return fail_out

        # Fast compiled C++17 PL-ICP path (auto-enabled when native library is built)
        allow_cpp = bool(getattr(self, "use_cpp", True)) if use_cpp is None else bool(use_cpp)
        if allow_cpp:
            try:
                from core.cpp_bridge import cpp_pl_icp_match, is_cpp_core_available

                if is_cpp_core_available():
                    d_nrm_c = np.asarray(dst_normals, dtype=np.float64)[dst_ok] if (dst_normals is not None and dst_has_normal is not None and len(dst_normals) == len(dst_ok)) else None
                    d_has_c = np.asarray(dst_has_normal, dtype=bool)[dst_ok] if (dst_normals is not None and dst_has_normal is not None and len(dst_normals) == len(dst_ok)) else None
                    return cpp_pl_icp_match(
                        src, dst, init_p,
                        max_iters=self.max_iters,
                        tol=self.tol,
                        max_corr_dist_m=self.max_corr_dist_m,
                        fine_corr_dist_m=self.fine_corr_dist_m,
                        huber_delta_m=self.huber_delta_m,
                        min_inliers=self.min_inliers,
                        prior_weight_xy=self.prior_weight_xy,
                        prior_weight_th=self.prior_weight_th,
                        p2p_corner_weight=self.p2p_corner_weight,
                        max_trans_corr_m=self.max_trans_corr_m,
                        max_rot_corr_rad=self.max_rot_corr_rad,
                        dst_normals=d_nrm_c,
                        dst_has_normal=d_has_c,
                        max_corr_override=max_corr_override,
                        enforce_gate=enforce_gate,
                    )
            except Exception:
                pass

        if dst_normals is not None and dst_has_normal is not None and len(dst_normals) == len(dst_ok):
            d_nrm = np.asarray(dst_normals, dtype=np.float64)[dst_ok]
            d_has = np.asarray(dst_has_normal, dtype=bool)[dst_ok]
        else:
            d_nrm, d_has = _estimate_normals(dst)

        tree = _cKDTree(dst) if _cKDTree is not None else None
        tx, ty, th = init_p
        init_x, init_y, init_th = init_p
        converged = False
        iters_done = 0

        for it in range(self.max_iters):
            iters_done = it + 1
            c = math.cos(th)
            s = math.sin(th)
            pw_x = tx + c * src[:, 0] - s * src[:, 1]
            pw_y = ty + s * src[:, 0] + c * src[:, 1]
            pw = np.column_stack([pw_x, pw_y])

            dists, idx = _query_nn(dst, pw, tree=tree)
            if max_corr_override is not None:
                corr_lim = float(max_corr_override) if it < 4 else min(float(max_corr_override), self.fine_corr_dist_m)
            else:
                corr_lim = self.max_corr_dist_m if it < 4 else self.fine_corr_dist_m
            in_mask = dists < corr_lim
            n_in = int(np.sum(in_mask))
            if n_in < self.min_inliers:
                break

            px = src[in_mask, 0]
            py = src[in_mask, 1]
            wx = pw_x[in_mask]
            wy = pw_y[in_mask]
            qi = idx[in_mask]
            qx = dst[qi, 0]
            qy = dst[qi, 1]
            has_n = d_has[qi]
            nrm = d_nrm[qi]

            # Derivatives of transformed point wrt theta
            dwx_dth = -s * px - c * py
            dwy_dth = c * px - s * py

            H = np.zeros((3, 3), dtype=np.float64)
            b = np.zeros(3, dtype=np.float64)

            # 1. Point-to-line residuals for points with valid local normals
            if np.any(has_n):
                nx = nrm[has_n, 0]
                ny = nrm[has_n, 1]
                r_pl = nx * (wx[has_n] - qx[has_n]) + ny * (wy[has_n] - qy[has_n])
                abs_r = np.abs(r_pl)
                w_pl = np.where(abs_r <= self.huber_delta_m, 1.0, self.huber_delta_m / np.maximum(abs_r, 1e-9))
                j_th = nx * dwx_dth[has_n] + ny * dwy_dth[has_n]
                j_pl = np.column_stack([nx, ny, j_th])
                wj = w_pl[:, None] * j_pl
                H += wj.T @ j_pl
                b += wj.T @ r_pl

            # 2. Point-to-point fallback/weight only when explicitly enabled or lacking wall normals
            if self.p2p_corner_weight > 0.0 or int(np.sum(has_n)) < self.min_inliers:
                rx = wx - qx
                ry = wy - qy
                r_mag = np.hypot(rx, ry)
                w_huber = np.where(r_mag <= self.huber_delta_m, 1.0, self.huber_delta_m / np.maximum(r_mag, 1e-9))
                w_p2p = w_huber * np.where(has_n, self.p2p_corner_weight, 1.0)
                if np.any(w_p2p > 0.0):
                    w_x = w_p2p
                    H[0, 0] += float(np.sum(w_x))
                    H[0, 2] += float(np.sum(w_x * dwx_dth))
                    H[2, 0] = H[0, 2]
                    H[2, 2] += float(np.sum(w_x * dwx_dth * dwx_dth))
                    b[0] += float(np.sum(w_x * rx))
                    b[2] += float(np.sum(w_x * dwx_dth * rx))
                    H[1, 1] += float(np.sum(w_x))
                    H[1, 2] += float(np.sum(w_x * dwy_dth))
                    H[2, 1] = H[1, 2]
                    H[2, 2] += float(np.sum(w_x * dwy_dth * dwy_dth))
                    b[1] += float(np.sum(w_x * ry))
                    b[2] += float(np.sum(w_x * dwy_dth * ry))

            # 3. Corridor-safe odometry prior anchored at init_pose
            H[0, 0] += self.prior_weight_xy
            H[1, 1] += self.prior_weight_xy
            H[2, 2] += self.prior_weight_th
            b[0] += self.prior_weight_xy * (tx - init_x)
            b[1] += self.prior_weight_xy * (ty - init_y)
            b[2] += self.prior_weight_th * _wrap_angle_scalar(th - init_th)

            # Levenberg-Marquardt damping
            H[0, 0] += 1e-4
            H[1, 1] += 1e-4
            H[2, 2] += 1e-4

            try:
                delta = np.linalg.solve(H, -b)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(delta)):
                break

            dx = float(np.clip(delta[0], -0.35, 0.35))
            dy = float(np.clip(delta[1], -0.35, 0.35))
            dth = float(np.clip(delta[2], -0.25, 0.25))
            tx += dx
            ty += dy
            th = _wrap_angle_scalar(th + dth)

            if math.hypot(dx, dy) < self.tol and abs(dth) < self.tol:
                converged = True
                break

        # Final correspondence metrics at converged pose
        pw_f = _transform_points_2d(src, (tx, ty, th))
        dists_f, _ = _query_nn(dst, pw_f, tree=tree)
        eval_lim = self.fine_corr_dist_m if max_corr_override is None else max(self.fine_corr_dist_m, float(max_corr_override) * 0.5)
        in_f = dists_f < max(eval_lim, self.fine_corr_dist_m)
        n_in_f = int(np.sum(in_f))
        inlier_ratio = float(n_in_f) / max(1, len(src))
        rmse = float(math.sqrt(float(np.mean(dists_f[in_f] ** 2)))) if n_in_f > 0 else float("inf")

        if enforce_gate:
            gate_ok = (
                math.hypot(tx - init_x, ty - init_y) <= self.max_trans_corr_m
                and abs(_wrap_angle_scalar(th - init_th)) <= self.max_rot_corr_rad
            )
        else:
            gate_ok = True

        fitness_ok = bool(n_in_f >= self.min_inliers and inlier_ratio >= 0.45 and rmse <= 0.25 and gate_ok)
        raw_p: Pose2D = (float(tx), float(ty), float(th))
        out_p: Pose2D = raw_p if fitness_ok else init_p
        return {
            "pose": out_p,
            "raw_pose": raw_p,
            "rmse": float(rmse),
            "inlier_ratio": float(inlier_ratio),
            "inliers": n_in_f,
            "iters": int(iters_done),
            "converged": bool(converged and fitness_ok),
            "fitness_ok": fitness_ok,
        }


class PoseGraphSLAM:
    """
    Keyframe-based 2D ICP frontend + loop-closure detector + SE(2) Gauss-Newton /
    Levenberg-Marquardt pose-graph optimizer + occupancy grid map rebuild.
    """

    def __init__(
        self,
        grid_mapper: Any,
        init_pose: Pose2D = (0.0, 0.0, 0.0),
        keyframe_dist_m: float = 0.60,
        keyframe_angle_rad: float = 0.18,
        submap_window: int = 6,
        loop_min_gap: int = 30,
        loop_search_radius_m: float = 4.5,
        loop_min_inlier_ratio: float = 0.52,
        loop_max_rmse_m: float = 0.18,
        scan_matcher: Optional[ScanMatcher2D] = None,
    ) -> None:
        self.grid_mapper = grid_mapper
        self.current_pose: Pose2D = (float(init_pose[0]), float(init_pose[1]), _wrap_angle_scalar(float(init_pose[2])))
        self.odom_pose: Pose2D = self.current_pose
        self.keyframe_dist_m = max(0.10, float(keyframe_dist_m))
        self.keyframe_angle_rad = max(0.05, float(keyframe_angle_rad))
        self.submap_window = max(1, int(submap_window))
        self.loop_min_gap = max(5, int(loop_min_gap))
        self.loop_search_radius_m = max(1.0, float(loop_search_radius_m))
        self.loop_min_inlier_ratio = float(loop_min_inlier_ratio)
        self.loop_max_rmse_m = max(0.04, float(loop_max_rmse_m))
        self.scan_matcher = scan_matcher if scan_matcher is not None else ScanMatcher2D()

        self.nodes: List[Dict[str, Any]] = []
        self.odom_edges: List[Edge2D] = []
        self.loop_edges: List[Edge2D] = []
        self._loop_pairs: set = set()
        self.icp_accepted: int = 0
        self.icp_rejected: int = 0
        self.total_travel_m: float = 0.0
        self.last_opt_stats: Dict[str, Any] = {}

    def _build_submap(self, indices: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts_list: List[np.ndarray] = []
        nrm_list: List[np.ndarray] = []
        has_list: List[np.ndarray] = []
        for idx in indices:
            if idx < 0 or idx >= len(self.nodes):
                continue
            nd = self.nodes[idx]
            sp = nd["scan_pts"]
            if len(sp) == 0:
                continue
            p = nd["pose"]
            c = math.cos(p[2])
            s = math.sin(p[2])
            wp = np.column_stack([p[0] + c * sp[:, 0] - s * sp[:, 1], p[1] + s * sp[:, 0] + c * sp[:, 1]])
            ln = nd["scan_normals"]
            wn = np.column_stack([c * ln[:, 0] - s * ln[:, 1], s * ln[:, 0] + c * ln[:, 1]])
            pts_list.append(wp)
            nrm_list.append(wn)
            has_list.append(nd["scan_has_normal"])
        if not pts_list:
            return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=bool)
        return np.vstack(pts_list), np.vstack(nrm_list), np.concatenate(has_list)

    def _match_against_submap_multi_yaw(
        self,
        src_pts: np.ndarray,
        center_idx: int,
        init_pose: Pose2D,
        yaw_offsets: Sequence[float] = (0.0, -0.18, 0.18, -0.36, 0.36),
    ) -> Dict[str, Any]:
        lo = max(0, int(center_idx) - 2)
        hi = min(len(self.nodes), int(center_idx) + 3)
        sub_pts, sub_nrm, sub_has = self._build_submap(range(lo, hi))
        best: Dict[str, Any] = {"fitness_ok": False, "rmse": float("inf"), "inlier_ratio": 0.0, "pose": init_pose}
        if len(sub_pts) < self.scan_matcher.min_inliers:
            return best

        for dyaw in yaw_offsets:
            hyp: Pose2D = (init_pose[0], init_pose[1], _wrap_angle_scalar(init_pose[2] + float(dyaw)))
            res_coarse = self.scan_matcher.match(
                src_pts,
                sub_pts,
                init_pose=hyp,
                dst_normals=sub_nrm,
                dst_has_normal=sub_has,
                max_corr_override=1.25,
                enforce_gate=False,
            )
            res = self.scan_matcher.match(
                src_pts,
                sub_pts,
                init_pose=res_coarse["raw_pose"],
                dst_normals=sub_nrm,
                dst_has_normal=sub_has,
                max_corr_override=0.45,
                enforce_gate=False,
            )
            score_cur = (res["inlier_ratio"] - 2.0 * res["rmse"]) if res["rmse"] < 1e3 else -1e9
            score_best = (best["inlier_ratio"] - 2.0 * best["rmse"]) if best["rmse"] < 1e3 else -1e9
            if score_cur > score_best:
                best = res
            if res["fitness_ok"] and res["inlier_ratio"] >= self.loop_min_inlier_ratio and res["rmse"] <= self.loop_max_rmse_m:
                break
        return best

    def _try_detect_loop_for_node(self, node_id: int) -> bool:
        if node_id < self.loop_min_gap + 5 or self.total_travel_m < 18.0:
            return False
        cur = self.nodes[node_id]
        src_pts = cur["scan_pts"]
        if len(src_pts) < self.scan_matcher.min_inliers:
            return False
        if not _has_corner_geometry(cur["scan_normals"], cur["scan_has_normal"]):
            return False

        cx, cy, _cth = cur["pose"]
        max_cand = node_id - self.loop_min_gap
        best_cand = -1
        best_dist = self.loop_search_radius_m
        for cid in range(0, max_cand):
            nd = self.nodes[cid]
            d = math.hypot(cx - nd["pose"][0], cy - nd["pose"][1])
            if d < best_dist:
                best_dist = d
                best_cand = cid
        if best_cand < 0 or (best_cand, node_id) in self._loop_pairs:
            return False

        res = self._match_against_submap_multi_yaw(src_pts, best_cand, cur["pose"])
        if (
            res["fitness_ok"]
            and res["inlier_ratio"] >= max(0.65, self.loop_min_inlier_ratio)
            and res["rmse"] <= min(0.12, self.loop_max_rmse_m)
        ):
            rel = se2_relative(self.nodes[best_cand]["pose"], res["raw_pose"])
            self.loop_edges.append((best_cand, node_id, rel, (40.0, 40.0, 80.0)))
            self._loop_pairs.add((best_cand, node_id))
            return True
        return False

    def step(
        self,
        v_mps: float,
        yaw_rate_rad_s: float,
        dt: float,
        ranges: np.ndarray,
        angles: np.ndarray,
        max_range_m: float = 15.0,
    ) -> Pose2D:
        """Integrate odometry step, insert ICP-corrected keyframes, and update map."""
        v_f = float(v_mps) if math.isfinite(float(v_mps)) else 0.0
        yr_f = float(yaw_rate_rad_s) if math.isfinite(float(yaw_rate_rad_s)) else 0.0
        dt_f = float(dt) if (math.isfinite(float(dt)) and float(dt) > 0.0) else 0.0

        if dt_f > 0.0:
            ds = v_f * dt_f
            dth = yr_f * dt_f
            self.total_travel_m += abs(ds)

            # Midpoint unicycle integration on pure odometry tracker
            ox, oy, oth = self.odom_pose
            o_mid = oth + 0.5 * dth
            self.odom_pose = (ox + ds * math.cos(o_mid), oy + ds * math.sin(o_mid), _wrap_angle_scalar(oth + dth))

            # Midpoint unicycle integration on live SLAM pose
            px, py, pth = self.current_pose
            p_mid = pth + 0.5 * dth
            self.current_pose = (px + ds * math.cos(p_mid), py + ds * math.sin(p_mid), _wrap_angle_scalar(pth + dth))

        need_kf = len(self.nodes) == 0
        if not need_kf:
            lp = self.nodes[-1]["pose"]
            dist_kf = math.hypot(self.current_pose[0] - lp[0], self.current_pose[1] - lp[1])
            ang_kf = abs(_wrap_angle_scalar(self.current_pose[2] - lp[2]))
            need_kf = (dist_kf >= self.keyframe_dist_m) or (ang_kf >= self.keyframe_angle_rad)

        if not need_kf:
            return self.current_pose

        scan_pts = scan_to_points_local(ranges, angles, max_range_m=max_range_m)
        scan_nrm, scan_has = _estimate_normals(scan_pts)

        if len(self.nodes) > 0:
            if len(scan_pts) >= self.scan_matcher.min_inliers:
                start_idx = max(0, len(self.nodes) - self.submap_window)
                sub_pts, sub_nrm, sub_has = self._build_submap(range(start_idx, len(self.nodes)))
                res = self.scan_matcher.match(
                    scan_pts,
                    sub_pts,
                    init_pose=self.current_pose,
                    dst_normals=sub_nrm,
                    dst_has_normal=sub_has,
                )
                if res["fitness_ok"]:
                    self.current_pose = res["pose"]
                    self.icp_accepted += 1
                    info_diag = (28.0, 28.0, 55.0)
                else:
                    self.icp_rejected += 1
                    info_diag = (8.0, 8.0, 15.0)
            else:
                info_diag = (8.0, 8.0, 15.0)

            prev_id = len(self.nodes) - 1
            rel = se2_relative(self.nodes[prev_id]["pose"], self.current_pose)
            self.odom_edges.append((prev_id, len(self.nodes), rel, info_diag))

        new_id = len(self.nodes)
        self.nodes.append(
            {
                "id": new_id,
                "pose": self.current_pose,
                "odom_pose": self.odom_pose,
                "scan_pts": scan_pts,
                "scan_normals": scan_nrm,
                "scan_has_normal": scan_has,
                "ranges": np.asarray(ranges, dtype=np.float32).copy(),
                "angles": np.asarray(angles, dtype=np.float32).copy(),
                "travel_m": float(self.total_travel_m),
            }
        )

        if self.grid_mapper is not None:
            self.grid_mapper.update_scan(
                self.current_pose[0],
                self.current_pose[1],
                self.current_pose[2],
                ranges,
                angles,
                max_range_m=max_range_m,
            )

        if (new_id % 8) == 0 and len(self.nodes) > self.loop_min_gap + 5 and self.total_travel_m >= 18.0:
            self._try_detect_loop_for_node(new_id)

        return self.current_pose

    def close_lap_loop(self) -> int:
        """
        Verify and add 1 high-confidence single-anchor loop-closure edge linking
        the end of Lap 1 back to anchor node 0 (submap ``nodes[0..4]``).
        """
        n = len(self.nodes)
        if n <= self.loop_min_gap + 2:
            return 0
        last_id = n - 1
        if (0, last_id) in self._loop_pairs:
            return 0
        src_pts = self.nodes[last_id]["scan_pts"]
        if len(src_pts) < self.scan_matcher.min_inliers:
            return 0

        yaw_offsets = (0.0, -0.22, 0.22, -0.44, 0.44)
        best_c: Optional[Dict[str, Any]] = None
        for hyp_pose in (self.nodes[last_id]["pose"], self.nodes[0]["pose"]):
            res = self._match_against_submap_multi_yaw(src_pts, 0, hyp_pose, yaw_offsets=yaw_offsets)
            if best_c is None or (res["inlier_ratio"] - 2.0 * res["rmse"]) > (
                best_c["inlier_ratio"] - 2.0 * best_c["rmse"]
            ):
                best_c = res
            if (
                res["fitness_ok"]
                and res["inlier_ratio"] >= self.loop_min_inlier_ratio
                and res["rmse"] <= self.loop_max_rmse_m
            ):
                break
        if (
            best_c is not None
            and best_c["fitness_ok"]
            and best_c["inlier_ratio"] >= self.loop_min_inlier_ratio
            and best_c["rmse"] <= self.loop_max_rmse_m
        ):
            rel = se2_relative(self.nodes[0]["pose"], best_c["raw_pose"])
            self.loop_edges.append((0, last_id, rel, (80.0, 80.0, 160.0)))
            self._loop_pairs.add((0, last_id))
            return 1
        return 0

    def _compute_graph_cost(self, poses: np.ndarray, all_edges: Sequence[Edge2D]) -> float:
        cost = 0.0
        for i, j, z, info in all_edges:
            xi, yi, thi = float(poses[i, 0]), float(poses[i, 1]), float(poses[i, 2])
            xj, yj, thj = float(poses[j, 0]), float(poses[j, 1]), float(poses[j, 2])
            dx = xj - xi
            dy = yj - yi
            c = math.cos(thi)
            s = math.sin(thi)
            ex = c * dx + s * dy - z[0]
            ey = -s * dx + c * dy - z[1]
            eth = _wrap_angle_scalar(_wrap_angle_scalar(thj - thi) - z[2])
            cost += info[0] * ex * ex + info[1] * ey * ey + info[2] * eth * eth
        return float(cost)

    def optimize_pose_graph(self, max_iters: int = 25) -> Dict[str, Any]:
        """Optimize SE(2) node poses with sparse Gauss-Newton / Levenberg-Marquardt."""
        t0 = time.perf_counter()
        n = len(self.nodes)
        all_edges: List[Edge2D] = list(self.odom_edges) + list(self.loop_edges)
        if n < 2 or not all_edges:
            return {
                "ok": True,
                "nodes": n,
                "odom_edges": len(self.odom_edges),
                "loop_edges": len(self.loop_edges),
                "initial_cost": 0.0,
                "final_cost": 0.0,
                "iters": 0,
                "solve_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        dim = 3 * n
        poses = np.array([nd["pose"] for nd in self.nodes], dtype=np.float64)
        init_cost = self._compute_graph_cost(poses, all_edges)
        cur_cost = init_cost
        lam = 1e-3
        iters_done = 0

        for it in range(max(1, int(max_iters))):
            iters_done = it + 1
            b = np.zeros(dim, dtype=np.float64)
            if _HAS_SPARSE:
                rows: List[int] = []
                cols: List[int] = []
                vals: List[float] = []
            else:
                h_dense = np.zeros((dim, dim), dtype=np.float64)

            for i, j, z, info in all_edges:
                xi, yi, thi = float(poses[i, 0]), float(poses[i, 1]), float(poses[i, 2])
                xj, yj, thj = float(poses[j, 0]), float(poses[j, 1]), float(poses[j, 2])
                dx = xj - xi
                dy = yj - yi
                c = math.cos(thi)
                s = math.sin(thi)
                hx = c * dx + s * dy
                hy = -s * dx + c * dy
                hth = _wrap_angle_scalar(thj - thi)
                e = np.array([hx - z[0], hy - z[1], _wrap_angle_scalar(hth - z[2])], dtype=np.float64)

                a_mat = np.array([[-c, -s, hy], [s, -c, -hx], [0.0, 0.0, -1.0]], dtype=np.float64)
                b_mat = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                om = np.diag(np.asarray(info, dtype=np.float64))

                at_om = a_mat.T @ om
                bt_om = b_mat.T @ om
                h_ii = at_om @ a_mat
                h_ij = at_om @ b_mat
                h_jj = bt_om @ b_mat
                si = 3 * i
                sj = 3 * j

                b[si : si + 3] += at_om @ e
                b[sj : sj + 3] += bt_om @ e

                if _HAS_SPARSE:
                    for r_off in range(3):
                        ri = si + r_off
                        rj = sj + r_off
                        for c_off in range(3):
                            ci = si + c_off
                            cj = sj + c_off
                            v_ii = float(h_ii[r_off, c_off])
                            v_ij = float(h_ij[r_off, c_off])
                            v_jj = float(h_jj[r_off, c_off])
                            if v_ii != 0.0:
                                rows.append(ri)
                                cols.append(ci)
                                vals.append(v_ii)
                            if v_ij != 0.0:
                                rows.append(ri)
                                cols.append(cj)
                                vals.append(v_ij)
                                rows.append(cj)
                                cols.append(ri)
                                vals.append(v_ij)
                            if v_jj != 0.0:
                                rows.append(rj)
                                cols.append(cj)
                                vals.append(v_jj)
                else:
                    h_dense[si : si + 3, si : si + 3] += h_ii
                    h_dense[si : si + 3, sj : sj + 3] += h_ij
                    h_dense[sj : sj + 3, si : sj + 3] += h_ij.T
                    h_dense[sj : sj + 3, sj : sj + 3] += h_jj

            # Strongly anchor node 0 to remove global gauge freedom
            anchor = 1e6
            if _HAS_SPARSE:
                rows.extend([0, 1, 2])
                cols.extend([0, 1, 2])
                vals.extend([anchor, anchor, anchor])
                h_csr = _sp_sparse.coo_matrix((vals, (rows, cols)), shape=(dim, dim)).tocsr()
                diag_vec = np.maximum(h_csr.diagonal(), 1.0)
                h_lm = h_csr + _sp_sparse.diags(lam * diag_vec, format="csr")
                delta = _sp_spsolve(h_lm, -b)
            else:
                h_dense[0, 0] += anchor
                h_dense[1, 1] += anchor
                h_dense[2, 2] += anchor
                diag_vec = np.maximum(np.diag(h_dense), 1.0)
                h_lm = h_dense + np.diag(lam * diag_vec)
                delta, *_ = np.linalg.lstsq(h_lm, -b, rcond=None)

            delta = np.asarray(delta, dtype=np.float64)
            if not np.all(np.isfinite(delta)):
                break

            cand_poses = poses + delta.reshape(n, 3)
            cand_poses[:, 2] = (cand_poses[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
            cand_cost = self._compute_graph_cost(cand_poses, all_edges)

            if cand_cost <= cur_cost + 1e-9:
                poses = cand_poses
                step_norm = float(np.max(np.abs(delta)))
                cur_cost = cand_cost
                lam = max(1e-6, lam * 0.35)
                if step_norm < 1e-4:
                    break
            else:
                lam = min(1e4, lam * 5.0)
                if lam >= 1e4:
                    break

        for i in range(n):
            self.nodes[i]["pose"] = (float(poses[i, 0]), float(poses[i, 1]), _wrap_angle_scalar(float(poses[i, 2])))
        self.current_pose = self.nodes[-1]["pose"]

        stats = {
            "ok": True,
            "nodes": n,
            "odom_edges": len(self.odom_edges),
            "loop_edges": len(self.loop_edges),
            "initial_cost": round(float(init_cost), 4),
            "final_cost": round(float(cur_cost), 4),
            "iters": int(iters_done),
            "solve_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        self.last_opt_stats = stats
        return stats

    def rebuild_occupancy_grid(self, max_range_m: float = 15.0) -> None:
        """Reset occupancy grid and re-integrate all keyframe scans at optimized poses."""
        if self.grid_mapper is None or not self.nodes:
            return
        self.grid_mapper.reset()
        xs = [float(nd["pose"][0]) for nd in self.nodes]
        ys = [float(nd["pose"][1]) for nd in self.nodes]
        pad = float(max_range_m) + 2.0
        if hasattr(self.grid_mapper, "ensure_bounds"):
            self.grid_mapper.ensure_bounds(min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
        for nd in self.nodes:
            p = nd["pose"]
            self.grid_mapper.update_scan(p[0], p[1], p[2], nd["ranges"], nd["angles"], max_range_m=max_range_m)

    def finalize_loop_closure_and_rebuild(self, max_range_m: float = 15.0) -> Dict[str, Any]:
        """Close Lap-1 loop, optimize pose graph if loop edges exist, and rebuild the grid map."""
        new_loops = self.close_lap_loop()
        if len(self.loop_edges) > 0:
            opt_stats = self.optimize_pose_graph(max_iters=25)
        else:
            opt_stats = {
                "ok": False,
                "nodes": len(self.nodes),
                "odom_edges": len(self.odom_edges),
                "loop_edges": 0,
                "initial_cost": 0.0,
                "final_cost": 0.0,
                "iters": 0,
                "solve_ms": 0.0,
            }
        t_rb0 = time.perf_counter()
        self.rebuild_occupancy_grid(max_range_m=max_range_m)
        rebuild_ms = round((time.perf_counter() - t_rb0) * 1000.0, 3)

        return {
            "keyframes": len(self.nodes),
            "icp_accepted": int(self.icp_accepted),
            "icp_rejected": int(self.icp_rejected),
            "loop_closures": int(len(self.loop_edges)),
            "lap_loop_added": int(new_loops),
            "initial_cost": float(opt_stats.get("initial_cost", 0.0)),
            "final_cost": float(opt_stats.get("final_cost", 0.0)),
            "solve_ms": float(opt_stats.get("solve_ms", 0.0)),
            "rebuild_ms": float(rebuild_ms),
        }

    def get_trajectory_xy(self) -> np.ndarray:
        """Return optimized SLAM keyframe trajectory ``(N, 2)``."""
        if not self.nodes:
            return np.zeros((0, 2), dtype=np.float64)
        return np.array([[nd["pose"][0], nd["pose"][1]] for nd in self.nodes], dtype=np.float64)

    def get_odom_trajectory_xy(self) -> np.ndarray:
        """Return raw noisy dead-reckoning odometry trajectory ``(N, 2)``."""
        if not self.nodes:
            return np.zeros((0, 2), dtype=np.float64)
        return np.array([[nd["odom_pose"][0], nd["odom_pose"][1]] for nd in self.nodes], dtype=np.float64)
