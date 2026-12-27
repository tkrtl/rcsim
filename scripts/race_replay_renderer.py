#!/usr/bin/env python3
"""
Reusable Race Replay MP4 & 3x2 Keyframe Filmstrip Renderer.

Supports:
  1. Official F1TENTH Gym live race capture via a thin read-only wrapper on
     ``f1tenth_gym_runner.gym.make`` / ``env.step`` (leaving production racing
     code 100% untouched) producing 960x720 split-view frames:
       - Left (560x720): Full circuit map, speed-colored trail, ego/rivals, HUD
       - Right (400x720): Ego-centered 16m x 16m tactical LiDAR & steering view
  2. Live Unity DonkeyCar / AutoDRIVE HUD frame capture -> MP4 + 3x2 filmstrip.
"""

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import configure_windows_console_utf8, imwrite_unicode
import f1tenth_gym_runner


def _ascii(text: Any) -> str:
    trans = str.maketrans(
        {
            "ç": "c", "Ç": "C", "ğ": "g", "Ğ": "G",
            "ı": "i", "İ": "I", "ö": "o", "Ö": "O",
            "ş": "s", "Ş": "S", "ü": "u", "Ü": "U",
        }
    )
    return str(text).translate(trans).encode("ascii", errors="ignore").decode("ascii")


def _speed_to_bgr(speed_mps: float, max_speed: float = 11.5) -> Tuple[int, int, int]:
    ratio = float(np.clip(abs(float(speed_mps)) / max(1.0, float(max_speed)), 0.0, 1.0))
    if ratio < 0.5:
        t = ratio * 2.0
        return (int(235 * (1.0 - t) + 70 * t), int(145 * (1.0 - t) + 230 * t), int(45 * (1.0 - t) + 95 * t))
    t = (ratio - 0.5) * 2.0
    return (int(70 * (1.0 - t) + 35 * t), int(230 * (1.0 - t) + 175 * t), int(95 * (1.0 - t) + 255 * t))


def _put_label(img: np.ndarray, text: str, xy: Tuple[int, int], scale: float = 0.52, color: Tuple[int, int, int] = (235, 240, 248), thick: int = 1) -> None:
    cv2.putText(img, _ascii(text), xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (10, 12, 16), thick + 2, cv2.LINE_AA)
    cv2.putText(img, _ascii(text), xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def compose_filmstrip_grid(
    frames_bgr: Sequence[np.ndarray],
    captions: Sequence[str],
    out_png_path: str | Path,
    cols: int = 3,
    rows: int = 2,
    tile_size: Tuple[int, int] = (640, 360),
) -> str:
    """Arrange up to ``cols * rows`` labeled frames into a single PNG diagnostic sheet."""
    out_path = Path(out_png_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tw, th = int(tile_size[0]), int(tile_size[1])
    c_n, r_n = max(1, int(cols)), max(1, int(rows))
    canvas = np.full((r_n * th, c_n * tw, 3), (18, 22, 28), dtype=np.uint8)

    n_slots = c_n * r_n
    for slot in range(n_slots):
        col = slot % c_n
        row = slot // c_n
        x0, y0 = col * tw, row * th
        if slot < len(frames_bgr) and frames_bgr[slot] is not None:
            tile = cv2.resize(frames_bgr[slot], (tw - 6, th - 6), interpolation=cv2.INTER_AREA)
            canvas[y0 + 3 : y0 + th - 3, x0 + 3 : x0 + tw - 3] = tile
        else:
            _put_label(canvas, "NO FRAME", (x0 + tw // 2 - 48, y0 + th // 2), 0.6, (120, 128, 140))

        cv2.rectangle(canvas, (x0 + 2, y0 + 2), (x0 + tw - 3, y0 + th - 3), (58, 68, 84), 1)
        if slot < len(captions) and captions[slot]:
            cv2.rectangle(canvas, (x0 + 4, y0 + th - 30), (x0 + tw - 4, y0 + th - 4), (12, 16, 22), -1)
            _put_label(canvas, captions[slot], (x0 + 10, y0 + th - 11), 0.45, (235, 244, 255), 1)

    ok = imwrite_unicode(str(out_path), canvas)
    if not ok:
        raise RuntimeError(f"Failed to write filmstrip PNG: {out_path}")
    return str(out_path)


def write_mp4_video(
    frames_bgr: Sequence[np.ndarray],
    out_mp4_path: str | Path,
    fps: float = 12.0,
) -> Optional[str]:
    """Encode a sequence of BGR frames to an MP4 (``mp4v``) file."""
    valid = [f for f in frames_bgr if f is not None and f.ndim == 3]
    if not valid:
        return None
    out_path = Path(out_mp4_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = valid[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, max(1.0, float(fps)), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_path}")
    try:
        for fr in valid:
            if fr.shape[:2] != (h, w):
                fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
            writer.write(fr)
    finally:
        writer.release()
    return str(out_path)


def render_unity_capture_artifacts(
    frames_bgr: Sequence[np.ndarray],
    captions: Sequence[str],
    out_mp4: Optional[str | Path],
    out_filmstrip: Optional[str | Path],
    fps: float = 10.0,
) -> Dict[str, Optional[str]]:
    """Save MP4 video + 3x2 labeled filmstrip from captured live Unity camera/HUD frames."""
    mp4_saved: Optional[str] = None
    png_saved: Optional[str] = None
    if out_mp4 and frames_bgr:
        mp4_saved = write_mp4_video(frames_bgr, out_mp4, fps=fps)
    if out_filmstrip and frames_bgr:
        n = len(frames_bgr)
        if n <= 6:
            pick = list(range(n))
        else:
            pick = [int(round(i * (n - 1) / 5.0)) for i in range(6)]
        sel_frames = [frames_bgr[i] for i in pick]
        sel_caps = [captions[i] if i < len(captions) else f"frame {i}" for i in pick]
        png_saved = compose_filmstrip_grid(sel_frames, sel_caps, out_filmstrip, cols=3, rows=2, tile_size=(640, 360))
    return {"mp4_path": mp4_saved, "filmstrip_path": png_saved}


def _extract_track_polylines(unwrapped_env: Any) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract track centerline and optional inner/outer walls offline for replay visualization only."""
    track = getattr(unwrapped_env, "track", None)
    if track is None:
        return np.zeros((0, 2), dtype=np.float64), None, None
    line = getattr(track, "centerline", None) or getattr(track, "raceline", None)
    if line is None or getattr(line, "xs", None) is None:
        return np.zeros((0, 2), dtype=np.float64), None, None
    xs = np.asarray(line.xs, dtype=np.float64)
    ys = np.asarray(line.ys, dtype=np.float64)
    cl = np.column_stack([xs, ys])
    w_left = getattr(line, "w_lefts", None)
    w_right = getattr(line, "w_rights", None)
    if w_left is not None and w_right is not None and len(cl) >= 4:
        wl = np.asarray(w_left, dtype=np.float64)
        wr = np.asarray(w_right, dtype=np.float64)
        tan = np.roll(cl, -1, axis=0) - np.roll(cl, 1, axis=0)
        tn = np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-6)
        nrm = np.column_stack([-tan[:, 1] / tn[:, 0], tan[:, 0] / tn[:, 0]])
        left_wall = cl + wl[:, None] * nrm
        right_wall = cl - wr[:, None] * nrm
        return cl, left_wall, right_wall
    return cl, None, None


def _draw_f1tenth_frame(
    sample: Dict[str, Any],
    trail_pts: Sequence[Tuple[float, float, float]],
    centerline: np.ndarray,
    left_wall: Optional[np.ndarray],
    right_wall: Optional[np.ndarray],
    world_bounds: Tuple[float, float, float, float],
    title: str,
    max_speed: float = 11.5,
) -> np.ndarray:
    """Render a 960x720 split-view F1TENTH frame (full circuit left, 16m ego tactical zoom right)."""
    frame = np.full((720, 960, 3), (16, 20, 26), dtype=np.uint8)
    left_w, right_x0, right_w, full_h = 560, 560, 400, 720

    # --- LEFT PANEL: Full circuit map ---
    min_x, max_x, min_y, max_y = world_bounds
    span_x = max(5.0, max_x - min_x)
    span_y = max(5.0, max_y - min_y)
    pad = 36.0
    scale = min((left_w - 2.0 * pad) / span_x, (full_h - 110.0 - 2.0 * pad) / span_y)
    cx_w = 0.5 * (min_x + max_x)
    cy_w = 0.5 * (min_y + max_y)
    cx_px = left_w * 0.5
    cy_px = 58.0 + (full_h - 70.0) * 0.5

    def _to_map_px(x: float, y: float) -> Tuple[int, int]:
        return (int(round(cx_px + (x - cx_w) * scale)), int(round(cy_px - (y - cy_w) * scale)))

    if len(centerline) >= 3:
        cl_px = np.array([_to_map_px(float(p[0]), float(p[1])) for p in centerline], dtype=np.int32)
        cv2.polylines(frame, [cl_px], True, (46, 54, 68), 6, cv2.LINE_AA)
    if left_wall is not None and right_wall is not None:
        lw_px = np.array([_to_map_px(float(p[0]), float(p[1])) for p in left_wall], dtype=np.int32)
        rw_px = np.array([_to_map_px(float(p[0]), float(p[1])) for p in right_wall], dtype=np.int32)
        cv2.polylines(frame, [lw_px], True, (150, 162, 180), 2, cv2.LINE_AA)
        cv2.polylines(frame, [rw_px], True, (150, 162, 180), 2, cv2.LINE_AA)

    if len(trail_pts) >= 2:
        for i in range(1, len(trail_pts)):
            p0 = _to_map_px(trail_pts[i - 1][0], trail_pts[i - 1][1])
            p1 = _to_map_px(trail_pts[i][0], trail_pts[i][1])
            cv2.line(frame, p0, p1, _speed_to_bgr(trail_pts[i][2], max_speed), 2, cv2.LINE_AA)

    poses_x = sample["poses_x"]
    poses_y = sample["poses_y"]
    poses_th = sample["poses_theta"]
    for idx in range(1, len(poses_x)):
        rp = _to_map_px(float(poses_x[idx]), float(poses_y[idx]))
        cv2.circle(frame, rp, 5, (70, 95, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, rp, 6, (240, 245, 255), 1, cv2.LINE_AA)

    ex, ey, eth = float(poses_x[0]), float(poses_y[0]), float(poses_th[0])
    ep = _to_map_px(ex, ey)
    cv2.circle(frame, ep, 6, (0, 235, 160), -1, cv2.LINE_AA)
    head_p = _to_map_px(ex + 1.4 * math.cos(eth), ey + 1.4 * math.sin(eth))
    cv2.arrowedLine(frame, ep, head_p, (255, 255, 255), 2, tipLength=0.35)

    # Top header bar on left panel
    cv2.rectangle(frame, (0, 0), (left_w, 50), (24, 30, 40), -1)
    _put_label(frame, title, (14, 24), 0.56, (120, 235, 255), 1)
    _put_label(
        frame,
        f"t={sample['sim_t']:.2f}s | Lap={sample['lap']} | v={sample['speed']:.2f} m/s | col={sample['collisions']}",
        (14, 43),
        0.44,
        (220, 228, 240),
        1,
    )

    # Speed legend bar
    for k in range(120):
        cv2.line(frame, (16 + k, full_h - 18), (16 + k, full_h - 10), _speed_to_bgr(max_speed * k / 119.0, max_speed), 1)
    _put_label(frame, f"0 -> {max_speed:.1f} m/s", (146, full_h - 10), 0.38, (180, 192, 208), 1)

    # --- RIGHT PANEL: Ego-centered 16m x 16m tactical zoom ---
    cv2.rectangle(frame, (right_x0, 0), (960, full_h), (12, 16, 22), -1)
    cv2.line(frame, (right_x0, 0), (right_x0, full_h), (64, 76, 94), 2)
    z_cx = right_x0 + right_w // 2
    z_cy = 340
    z_px_per_m = 22.0  # ~18m wide box centered on ego (rotated so ego points UP)

    # Subtle range rings (2m, 4m, 6m, 8m)
    for rm in (2, 4, 6, 8):
        rr = int(round(rm * z_px_per_m))
        cv2.circle(frame, (z_cx, z_cy), rr, (32, 38, 48), 1, cv2.LINE_AA)
        _put_label(frame, f"{rm}m", (z_cx + 4, z_cy - rr + 12), 0.34, (90, 102, 118), 1)

    def _ego_local_to_px(lx: float, ly: float) -> Tuple[int, int]:
        # ego forward (+lx) -> UP (-y), ego left (+ly) -> LEFT (-x)
        return (int(round(z_cx - ly * z_px_per_m)), int(round(z_cy - lx * z_px_per_m)))

    # Project LiDAR scan rays in ego frame
    scan = sample["scan"]
    fov = float(sample["fov"])
    if scan is not None and len(scan) > 0:
        n_r = len(scan)
        stride = max(1, n_r // 180)
        angles = np.linspace(-0.5 * fov, 0.5 * fov, n_r)[::stride]
        rngs = np.asarray(scan, dtype=np.float64)[::stride]
        for r_val, a_val in zip(rngs, angles):
            if not math.isfinite(r_val) or r_val <= 0.05:
                continue
            r_c = min(10.0, float(r_val))
            lx = r_c * math.cos(float(a_val))
            ly = r_c * math.sin(float(a_val))
            pt = _ego_local_to_px(lx, ly)
            if right_x0 + 4 <= pt[0] <= 956 and 52 <= pt[1] <= 560:
                if (r_val < 0.85):
                    col = (40, 75, 255)
                elif (r_val < 2.2):
                    col = (40, 195, 255)
                else:
                    col = (60, 140, 110)
                cv2.line(frame, (z_cx, z_cy), pt, (26, 40, 44), 1, cv2.LINE_AA)
                cv2.circle(frame, pt, 2, col, -1, cv2.LINE_AA)

    # Project nearby rivals into ego tactical frame
    cos_t = math.cos(eth)
    sin_t = math.sin(eth)
    min_riv_d = float("inf")
    for idx in range(1, len(poses_x)):
        dx = float(poses_x[idx]) - ex
        dy = float(poses_y[idx]) - ey
        lx = cos_t * dx + sin_t * dy
        ly = -sin_t * dx + cos_t * dy
        d = math.hypot(dx, dy)
        if d < min_riv_d:
            min_riv_d = d
        if abs(lx) <= 9.5 and abs(ly) <= 8.5:
            rp = _ego_local_to_px(lx, ly)
            cv2.circle(frame, rp, 8, (60, 80, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, rp, 9, (255, 235, 235), 1, cv2.LINE_AA)
            _put_label(frame, f"R{idx}", (rp[0] - 8, rp[1] - 11), 0.36, (255, 190, 190), 1)

    # Draw ego chassis box (0.58m x 0.31m) + commanded steer vector
    half_l = int(round(0.29 * z_px_per_m))
    half_w = int(round(0.155 * z_px_per_m))
    cv2.rectangle(frame, (z_cx - half_w, z_cy - half_l), (z_cx + half_w, z_cy + half_l), (0, 235, 160), -1)
    cv2.rectangle(frame, (z_cx - half_w, z_cy - half_l), (z_cx + half_w, z_cy + half_l), (255, 255, 255), 1)
    st_rad = float(sample["steer_cmd"])
    steer_end = _ego_local_to_px(2.4 * math.cos(st_rad), 2.4 * math.sin(st_rad))
    cv2.arrowedLine(frame, (z_cx, z_cy), steer_end, (60, 235, 255), 2, tipLength=0.25)

    # Right panel header & footer telemetry box
    cv2.rectangle(frame, (right_x0 + 1, 0), (960, 50), (24, 30, 40), -1)
    _put_label(frame, "TACTICAL EGO VIEW (LIDAR)", (right_x0 + 14, 24), 0.50, (120, 255, 190), 1)
    _put_label(frame, "heading=UP | yellow=steer cmd | red=rival", (right_x0 + 14, 43), 0.38, (185, 196, 212), 1)

    cv2.rectangle(frame, (right_x0 + 10, 568), (950, 678), (22, 28, 36), -1)
    cv2.rectangle(frame, (right_x0 + 10, 568), (950, 678), (58, 68, 84), 1)
    min_scan = float(sample["min_scan"])
    riv_txt = f"{min_riv_d:.2f} m" if math.isfinite(min_riv_d) else "N/A"
    _put_label(frame, f"Speed    : {sample['speed']:.2f} m/s (cmd {sample['speed_cmd']:.2f})", (right_x0 + 20, 590), 0.44, (235, 240, 248), 1)
    _put_label(frame, f"Steer    : {math.degrees(st_rad):+.1f} deg", (right_x0 + 20, 612), 0.44, (235, 240, 248), 1)
    _put_label(frame, f"MinLiDAR : {min_scan:.2f} m | Rival: {riv_txt}", (right_x0 + 20, 634), 0.44, (235, 240, 248), 1)
    _put_label(frame, f"Step     : {sample['step']} | Lap {sample['lap']} | col={sample['collisions']}", (right_x0 + 20, 656), 0.44, (120, 255, 190) if sample["collisions"] == 0 else (60, 80, 255), 1)
    return frame


def render_f1tenth_race_replay(
    map_name: str = "Spielberg",
    controller: str = "map",
    rivals: int = 0,
    rival_speed_scale: float = 0.68,
    max_speed: float = 11.5,
    target_laps: int = 2,
    seed: int = 42,
    race_profile: str = "championship",
    use_icp_slam: bool = False,
    odom_v_noise_std: float = 0.0,
    odom_yaw_noise_std: float = 0.0,
    odom_yaw_bias_rps: float = 0.0,
    track_mu_override: Optional[float] = None,
    out_mp4: Optional[str | Path] = None,
    out_filmstrip: Optional[str | Path] = None,
    capture_every_steps: int = 12,
    title: Optional[str] = None,
) -> Dict[str, Any]:
    """Run real F1TENTH Gym race unmodified via read-only capture wrapper and render MP4 + 3x2 filmstrip."""
    import gymnasium as gym

    orig_make = f1tenth_gym_runner.gym.make
    captured_samples: List[Dict[str, Any]] = []
    track_geom: Dict[str, Any] = {"cl": np.zeros((0, 2), dtype=np.float64), "lw": None, "rw": None, "fov": 4.7}
    step_counter = [0]
    sim_t = [0.0]
    every = max(1, int(capture_every_steps))

    class _ReadOnlyCaptureEnv:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        @property
        def unwrapped(self) -> Any:
            return self._inner.unwrapped

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def reset(self, *args: Any, **kwargs: Any) -> Any:
            obs, info = self._inner.reset(*args, **kwargs)
            cl, lw, rw = _extract_track_polylines(self._inner.unwrapped)
            track_geom["cl"] = cl
            track_geom["lw"] = lw
            track_geom["rw"] = rw
            try:
                track_geom["fov"] = float(getattr(self._inner.unwrapped.sim.agents[0].scan_simulator, "fov", 4.7))
            except Exception:
                track_geom["fov"] = 4.7
            return obs, info

        def step(self, action: Any) -> Any:
            obs, reward, done, truncated, info = self._inner.step(action)
            step_counter[0] += 1
            sim_t[0] += float(reward)
            col_now = int(float(obs["collisions"][0]) > 0.0)
            if (step_counter[0] % every) == 0 or col_now > 0 or bool(done) or bool(truncated):
                scan0 = np.asarray(obs["scans"][0], dtype=np.float32)
                finite = scan0[np.isfinite(scan0)]
                min_s = float(np.min(finite)) if finite.size > 0 else 15.0
                lap_now = int(obs["lap_counts"][0])
                raw_laps = getattr(self._inner.unwrapped, "lap_counts", None)
                if isinstance(raw_laps, (list, tuple, np.ndarray)) and len(raw_laps) > 0:
                    lap_now = max(lap_now, int(raw_laps[0]))
                captured_samples.append(
                    {
                        "step": int(step_counter[0]),
                        "sim_t": float(sim_t[0]),
                        "lap": lap_now,
                        "speed": float(obs["linear_vels_x"][0]),
                        "steer_cmd": float(action[0, 0]),
                        "speed_cmd": float(action[0, 1]),
                        "poses_x": np.asarray(obs["poses_x"], dtype=np.float32).copy(),
                        "poses_y": np.asarray(obs["poses_y"], dtype=np.float32).copy(),
                        "poses_theta": np.asarray(obs["poses_theta"], dtype=np.float32).copy(),
                        "scan": scan0[::4].copy(),
                        "fov": float(track_geom["fov"]),
                        "min_scan": min_s,
                        "collisions": col_now,
                    }
                )
            return obs, reward, done, truncated, info

        def close(self) -> Any:
            return self._inner.close()

    def _wrapped_make(*args: Any, **kwargs: Any) -> Any:
        return _ReadOnlyCaptureEnv(orig_make(*args, **kwargs))

    f1tenth_gym_runner.gym.make = _wrapped_make
    try:
        rep = f1tenth_gym_runner.run_f1tenth_race(
            map_name=map_name,
            rivals=rivals,
            target_laps=target_laps,
            max_speed=max_speed,
            headless=True,
            seed=seed,
            verbose=False,
            oracle_rival=False,
            slam_racing=True,
            controller=controller,
            frenet_overtake=True,
            race_profile=race_profile,
            adaptive_grip=True,
            track_mu_override=track_mu_override,
            rival_speed_scale=rival_speed_scale,
            use_icp_slam=use_icp_slam,
            odom_v_noise_std=odom_v_noise_std,
            odom_yaw_noise_std=odom_yaw_noise_std,
            odom_yaw_bias_rps=odom_yaw_bias_rps,
        )
    finally:
        f1tenth_gym_runner.gym.make = orig_make
    _ = gym

    cl = track_geom["cl"]
    lw = track_geom["lw"]
    rw = track_geom["rw"]
    all_pts = [cl] if len(cl) > 0 else []
    if lw is not None:
        all_pts.append(lw)
    if rw is not None:
        all_pts.append(rw)
    if all_pts:
        cat = np.vstack(all_pts)
        bounds = (float(np.min(cat[:, 0])), float(np.max(cat[:, 0])), float(np.min(cat[:, 1])), float(np.max(cat[:, 1])))
    elif captured_samples:
        xs = [float(s["poses_x"][0]) for s in captured_samples]
        ys = [float(s["poses_y"][0]) for s in captured_samples]
        bounds = (min(xs) - 2.0, max(xs) + 2.0, min(ys) - 2.0, max(ys) + 2.0)
    else:
        bounds = (-10.0, 10.0, -10.0, 10.0)

    label = title or f"F1TENTH {map_name} | {controller.upper()} | rivals={rivals}"
    if use_icp_slam:
        label += " | ICP-SLAM"

    rendered_frames: List[np.ndarray] = []
    captions: List[str] = []
    trail: List[Tuple[float, float, float]] = []
    for s in captured_samples:
        trail.append((float(s["poses_x"][0]), float(s["poses_y"][0]), float(s["speed"])))
        fr = _draw_f1tenth_frame(s, trail, cl, lw, rw, bounds, label, max_speed=max_speed)
        rendered_frames.append(fr)
        captions.append(f"t={s['sim_t']:.1f}s L{s['lap']} v={s['speed']:.1f}m/s minR={s['min_scan']:.2f}m")

    mp4_saved: Optional[str] = None
    png_saved: Optional[str] = None
    if out_mp4 and rendered_frames:
        mp4_saved = write_mp4_video(rendered_frames, out_mp4, fps=12.0)
    if out_filmstrip and rendered_frames:
        n = len(rendered_frames)
        # Pick 5 evenly spread keyframes + the tightest-clearance/overtake moment
        if n <= 6:
            pick = list(range(n))
        else:
            even = [int(round(i * (n - 1) / 4.0)) for i in range(5)]
            crit = int(np.argmin([s["min_scan"] for s in captured_samples]))
            pick = sorted(set(even + [crit]))
            while len(pick) < 6:
                for cand in range(n):
                    if cand not in pick:
                        pick.append(cand)
                        break
            pick = sorted(pick[:6])
        png_saved = compose_filmstrip_grid(
            [rendered_frames[i] for i in pick],
            [captions[i] for i in pick],
            out_filmstrip,
            cols=3,
            rows=2,
            tile_size=(640, 360),
        )

    rep_out = dict(rep)
    rep_out["replay"] = {
        "frames_rendered": len(rendered_frames),
        "mp4_path": mp4_saved,
        "filmstrip_path": png_saved,
    }
    return rep_out


def main(argv: Optional[Sequence[str]] = None) -> int:
    configure_windows_console_utf8()
    parser = argparse.ArgumentParser(description="F1TENTH race replay MP4 & filmstrip renderer")
    parser.add_argument("--map", default="Spielberg")
    parser.add_argument("--controller", default="map", choices=("lqr", "map", "mpcc", "pure_pursuit"))
    parser.add_argument("--rivals", type=int, default=0)
    parser.add_argument("--rival-speed-scale", type=float, default=0.68)
    parser.add_argument("--max-speed", type=float, default=11.5)
    parser.add_argument("--laps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--icp-slam", action="store_true")
    parser.add_argument("--odom-v-noise", type=float, default=0.0)
    parser.add_argument("--odom-yaw-noise", type=float, default=0.0)
    parser.add_argument("--odom-yaw-bias", type=float, default=0.0)
    parser.add_argument("--out-mp4", default=None)
    parser.add_argument("--out-filmstrip", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    rep = render_f1tenth_race_replay(
        map_name=args.map,
        controller=args.controller,
        rivals=args.rivals,
        rival_speed_scale=args.rival_speed_scale,
        max_speed=args.max_speed,
        target_laps=args.laps,
        seed=args.seed,
        use_icp_slam=args.icp_slam,
        odom_v_noise_std=args.odom_v_noise,
        odom_yaw_noise_std=args.odom_yaw_noise,
        odom_yaw_bias_rps=args.odom_yaw_bias,
        out_mp4=args.out_mp4,
        out_filmstrip=args.out_filmstrip,
    )
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print(
            f"[REPLAY] {rep['map']} ({rep['controller']}) ok={rep['ok']} col={rep['collisions']} "
            f"laps={rep['lap_times_sec']} frames={rep['replay']['frames_rendered']} "
            f"mp4={rep['replay']['mp4_path']} png={rep['replay']['filmstrip_path']}"
        )
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
