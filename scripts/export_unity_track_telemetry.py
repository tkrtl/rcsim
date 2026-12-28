#!/usr/bin/env python3
"""
Extract authentic real-world racetrack telemetry (default: Nürburgring GP-Strecke from
TUMFTM/racetrack-database) and export a 1:10 scale Unity 6.7 package dataset.

Outputs (under --out-dir, default unity_tracks/Nuerburgring_GP_1_10):
  - Assets/RCSimNurb/Resources/<slug>_1_10.json   (Unity JsonUtility compatible)
  - telemetry/<slug>_1_10.csv                     (full engineering telemetry CSV)
  - telemetry/<slug>_1_10_summary.json            (summary stats & corner list)
  - telemetry/<slug>_1_10_preview.png             (dark-motorsport visual preview)

NOTE: The exported GGV reference speed profile and centerline are strictly for
Unity track construction and offline benchmarking — never sent to the blind car.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

DEFAULT_TUMFTM_URL = (
    "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks/Nuerburgring.csv"
)
DEFAULT_OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unity_tracks",
    "Nuerburgring_GP_1_10",
)


def _fetch_or_read_csv_text(source: str) -> str:
    if os.path.isfile(source):
        with open(source, "r", encoding="utf-8") as f:
            return f.read()
    req = urllib.request.Request(source, headers={"User-Agent": "rcsim-unity-track-exporter"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def parse_tumftm_csv(text: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse TUMFTM racetrack-database CSV: x_m, y_m, w_tr_right_m, w_tr_left_m."""
    xs: List[float] = []
    ys: List[float] = []
    w_right: List[float] = []
    w_left: List[float] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            x, y, wr, wl = (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
        except ValueError:
            continue
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(wr) and math.isfinite(wl)):
            continue
        xs.append(x)
        ys.append(y)
        w_right.append(max(0.5, wr))
        w_left.append(max(0.5, wl))

    if len(xs) < 20:
        raise ValueError(f"Expected >= 20 valid centerline rows, got {len(xs)}")

    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    wr_arr = np.asarray(w_right, dtype=np.float64)
    wl_arr = np.asarray(w_left, dtype=np.float64)

    # Remove duplicate closing sample if present
    if math.hypot(x_arr[-1] - x_arr[0], y_arr[-1] - y_arr[0]) < 1e-3:
        x_arr = x_arr[:-1]
        y_arr = y_arr[:-1]
        wr_arr = wr_arr[:-1]
        wl_arr = wl_arr[:-1]

    return x_arr, y_arr, wr_arr, wl_arr


def _smooth_periodic(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    out = arr.astype(np.float64).copy()
    for _ in range(max(0, passes)):
        out = 0.25 * np.roll(out, 1) + 0.5 * out + 0.25 * np.roll(out, -1)
    return out


def _compute_ggv_speed_profile(
    ds: np.ndarray,
    curvature: np.ndarray,
    v_max: float = 10.0,
    mu: float = 0.95,
    a_acc: float = 4.5,
    a_brk: float = 6.5,
    g: float = 9.81,
) -> np.ndarray:
    """Closed-loop forward-backward friction-circle speed profile (benchmark telemetry only)."""
    n = len(ds)
    a_lat_max = mu * g
    v_lat = np.minimum(v_max, np.sqrt(a_lat_max / np.maximum(np.abs(curvature), 1e-6)))

    v = v_lat.copy()
    # Two wrapped passes ensure periodic continuity across Start/Finish
    for _ in range(2):
        for i in range(n):
            j = (i + 1) % n
            step = max(1e-4, float(ds[i]))
            ay = float(v[i] * v[i] * abs(curvature[i]))
            rem = max(0.0, 1.0 - (ay / max(1e-6, a_lat_max)) ** 2)
            a_long_avail = a_acc * math.sqrt(rem)
            v_next = math.sqrt(max(0.0, v[i] * v[i] + 2.0 * a_long_avail * step))
            if v_next < v[j]:
                v[j] = v_next
            v[j] = min(v[j], v_lat[j])
    for _ in range(2):
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            step = max(1e-4, float(ds[i]))
            ay = float(v[j] * v[j] * abs(curvature[j]))
            rem = max(0.0, 1.0 - (ay / max(1e-6, a_lat_max)) ** 2)
            a_brk_avail = a_brk * math.sqrt(rem)
            v_prev = math.sqrt(max(0.0, v[j] * v[j] + 2.0 * a_brk_avail * step))
            if v_prev < v[i]:
                v[i] = v_prev
            v[i] = min(v[i], v_lat[i])
    return v


def build_unity_telemetry(
    raw_x: np.ndarray,
    raw_y: np.ndarray,
    raw_wr: np.ndarray,
    raw_wl: np.ndarray,
    track_name: str = "Nurburgring GP-Strecke (1:10)",
    scale: float = 0.10,
    min_width_m: float = 1.60,
    elevation_delta_m: float = 3.50,
    v_max_mps: float = 10.0,
    mu: float = 0.95,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Transform 1:1 TUMFTM right-handed XY track into Unity 1:10 XZ (+Z forward, +X right)."""
    n = len(raw_x)
    sx = raw_x * float(scale)
    sy = raw_y * float(scale)
    wr_raw_scaled = raw_wr * float(scale)
    wl_raw_scaled = raw_wl * float(scale)

    # Initial forward tangent (smooth slightly over 2 steps)
    dx0 = float(sx[1] - sx[0])
    dy0 = float(sy[1] - sy[0])
    ang0 = math.atan2(dy0, dx0)
    ca = math.cos(ang0)
    sa = math.sin(ang0)

    rel_x = sx - float(sx[0])
    rel_y = sy - float(sy[0])
    # Unity +Z = initial forward tangent; Unity +X = right-hand normal of initial tangent
    z_m = rel_x * ca + rel_y * sa
    x_m = rel_x * sa - rel_y * ca

    # Smooth periodic arc-length & tangents
    dx_next = np.roll(x_m, -1) - x_m
    dz_next = np.roll(z_m, -1) - z_m
    ds = np.hypot(dx_next, dz_next)
    s_m = np.concatenate(([0.0], np.cumsum(ds[:-1])))
    total_length_m = float(np.sum(ds))

    # Central-difference unit tangents in Unity XZ plane
    tx_raw = np.roll(x_m, -1) - np.roll(x_m, 1)
    tz_raw = np.roll(z_m, -1) - np.roll(z_m, 1)
    t_norm = np.maximum(1e-9, np.hypot(tx_raw, tz_raw))
    tx = tx_raw / t_norm
    tz = tz_raw / t_norm

    # Unity heading: 0 = +Z, +pi/2 = +X (right), -pi/2 = -X (left)
    heading_rad = np.arctan2(tx, tz)
    heading_unwrap = np.unwrap(heading_rad)
    # Close loop wrap difference cleanly for finite-difference curvature
    d_head = np.roll(heading_rad, -1) - np.roll(heading_rad, 1)
    d_head = (d_head + math.pi) % (2.0 * math.pi) - math.pi
    ds_span = np.maximum(1e-5, np.roll(ds, 1) + ds)
    curvature = _smooth_periodic(d_head / ds_span, passes=2)

    # Smooth closed-loop harmonic 1:10 elevation profile mimicking GP-Strecke (~3.5 m vertical delta)
    phase = 2.0 * math.pi * s_m / max(1e-6, total_length_m)
    y_raw = (
        0.55 * np.sin(phase - 0.35)
        + 0.30 * np.sin(2.0 * phase + 0.90)
        + 0.15 * np.cos(3.0 * phase - 0.60)
    )
    y_span = max(1e-6, float(np.max(y_raw) - np.min(y_raw)))
    # Anchor Start/Finish at y_elev = 0.0
    y_elev_m = (y_raw - float(y_raw[0])) * (float(elevation_delta_m) / y_span)

    # Right-hand normal for +Z forward is (+1, 0) -> (tz, -tx)
    nx_r = tz
    nz_r = -tx

    # Enforce RC-safe minimum track width while keeping original width asymmetry
    w_left_m = wl_raw_scaled.copy()
    w_right_m = wr_raw_scaled.copy()
    for i in range(n):
        tot = w_left_m[i] + w_right_m[i]
        if tot < min_width_m:
            pad = 0.5 * (min_width_m - tot)
            w_left_m[i] += pad
            w_right_m[i] += pad
    total_width_m = w_left_m + w_right_m

    left_x = x_m - nx_r * w_left_m
    left_z = z_m - nz_r * w_left_m
    right_x = x_m + nx_r * w_right_m
    right_z = z_m + nz_r * w_right_m

    v_ref_mps = _compute_ggv_speed_profile(ds, curvature, v_max=v_max_mps, mu=mu)
    ggv_lap_time_s = float(np.sum(ds / np.maximum(0.5, 0.5 * (v_ref_mps + np.roll(v_ref_mps, -1)))))

    # Sectors 1, 2, 3 split by arc length
    sectors = np.where(s_m < total_length_m / 3.0, 1, np.where(s_m < 2.0 * total_length_m / 3.0, 2, 3))

    waypoints: List[Dict[str, Any]] = []
    for i in range(n):
        waypoints.append(
            {
                "idx": int(i),
                "s_m": round(float(s_m[i]), 4),
                "x_m": round(float(x_m[i]), 4),
                "y_elev_m": round(float(y_elev_m[i]), 4),
                "z_m": round(float(z_m[i]), 4),
                "heading_rad": round(float(heading_rad[i]), 5),
                "curvature_1pm": round(float(curvature[i]), 5),
                "raw_w_left_m": round(float(wl_raw_scaled[i]), 4),
                "raw_w_right_m": round(float(wr_raw_scaled[i]), 4),
                "w_left_m": round(float(w_left_m[i]), 4),
                "w_right_m": round(float(w_right_m[i]), 4),
                "total_width_m": round(float(total_width_m[i]), 4),
                "left_x": round(float(left_x[i]), 4),
                "left_z": round(float(left_z[i]), 4),
                "right_x": round(float(right_x[i]), 4),
                "right_z": round(float(right_z[i]), 4),
                "v_ref_mps": round(float(v_ref_mps[i]), 3),
                "sector": int(sectors[i]),
            }
        )

    max_abs_k = float(np.max(np.abs(curvature)))
    min_radius_m = float(1.0 / max(max_abs_k, 1e-6))

    # Extract top sharpest distinct corners (minimum spacing 18 m)
    order = np.argsort(-np.abs(curvature))
    sharp_corners: List[Dict[str, Any]] = []
    chosen_s: List[float] = []
    for idx in order:
        si = float(s_m[idx])
        if any(min(abs(si - cs), total_length_m - abs(si - cs)) < 18.0 for cs in chosen_s):
            continue
        k = float(curvature[idx])
        if abs(k) < 0.08:
            break
        chosen_s.append(si)
        sharp_corners.append(
            {
                "idx": int(idx),
                "s_m": round(si, 2),
                "direction": "RIGHT" if k > 0 else "LEFT",
                "curvature_1pm": round(k, 4),
                "radius_m": round(1.0 / abs(k), 2),
                "v_ref_mps": round(float(v_ref_mps[idx]), 2),
                "sector": int(sectors[idx]),
            }
        )
        if len(sharp_corners) >= 8:
            break

    # Sector length breakdown
    sector_lengths = {
        f"S{sec}": round(float(np.sum(ds[sectors == sec])), 2) for sec in (1, 2, 3)
    }

    unity_root: Dict[str, Any] = {
        "trackName": track_name,
        "scale": round(float(scale), 4),
        "totalLengthM": round(total_length_m, 3),
        "minWidthM": round(float(np.min(total_width_m)), 3),
        "maxWidthM": round(float(np.max(total_width_m)), 3),
        "maxAbsCurvature": round(max_abs_k, 5),
        "minCornerRadiusM": round(min_radius_m, 3),
        "numPoints": int(n),
        "waypoints": waypoints,
    }

    summary: Dict[str, Any] = {
        "track_name": track_name,
        "source_points": int(n),
        "scale": round(float(scale), 4),
        "length_1to1_m": round(total_length_m / max(1e-6, float(scale)), 2),
        "length_1to10_m": round(total_length_m, 2),
        "raw_width_1to10_m": {
            "min": round(float(np.min(wl_raw_scaled + wr_raw_scaled)), 3),
            "mean": round(float(np.mean(wl_raw_scaled + wr_raw_scaled)), 3),
            "max": round(float(np.max(wl_raw_scaled + wr_raw_scaled)), 3),
        },
        "unity_width_1to10_m": {
            "floor_m": round(float(min_width_m), 3),
            "min": round(float(np.min(total_width_m)), 3),
            "mean": round(float(np.mean(total_width_m)), 3),
            "max": round(float(np.max(total_width_m)), 3),
        },
        "max_abs_curvature_1pm": round(max_abs_k, 5),
        "min_corner_radius_m": round(min_radius_m, 3),
        "elevation_delta_1to10_m": round(float(np.max(y_elev_m) - np.min(y_elev_m)), 3),
        "ggv_ref": {
            "v_max_mps": float(v_max_mps),
            "mu": float(mu),
            "v_min_mps": round(float(np.min(v_ref_mps)), 2),
            "v_mean_mps": round(float(np.mean(v_ref_mps)), 2),
            "theoretical_lap_sec": round(ggv_lap_time_s, 2),
        },
        "sectors_m": sector_lengths,
        "sharpest_corners": sharp_corners,
        "bounds_xz_m": {
            "min_x": round(float(np.min(np.minimum(left_x, right_x))), 2),
            "max_x": round(float(np.max(np.maximum(left_x, right_x))), 2),
            "min_z": round(float(np.min(np.minimum(left_z, right_z))), 2),
            "max_z": round(float(np.max(np.maximum(left_z, right_z))), 2),
        },
        "closed_loop_gap_m": round(float(math.hypot(x_m[-1] - x_m[0], z_m[-1] - z_m[0])), 3),
    }

    _ = heading_unwrap  # kept explicit for clarity
    return unity_root, summary, waypoints


def _speed_to_bgr(v: float, v_min: float, v_max: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, (v - v_min) / max(1e-6, v_max - v_min)))
    # Dark-motorsport ramp: red/orange (slow) -> cyan -> emerald (fast)
    if t < 0.5:
        u = t * 2.0
        b = int(45 + u * (255 - 45))
        g = int(85 + u * (216 - 85))
        r = int(255 + u * (0 - 255))
    else:
        u = (t - 0.5) * 2.0
        b = int(255 + u * (129 - 255))
        g = int(216 + u * (235 - 216))
        r = int(0 + u * (16 - 0))
    return (b, g, r)


def render_preview_png(
    unity_root: Dict[str, Any],
    summary: Dict[str, Any],
    out_path: str,
) -> None:
    """Render a crisp 1600x920 dark-motorsport telemetry preview PNG using OpenCV."""
    W, H = 1600, 920
    img = np.full((H, W, 3), (18, 22, 30), dtype=np.uint8)
    wps = unity_root["waypoints"]
    n = len(wps)

    # Header bar
    cv2.rectangle(img, (0, 0), (W, 74), (26, 32, 44), -1)
    cv2.line(img, (0, 74), (W, 74), (0, 216, 255), 2)
    cv2.putText(
        img,
        f"{unity_root['trackName']}  |  UNITY 6.7 BLIND 1:10 TRACK TELEMETRY",
        (28, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.86,
        (240, 246, 252),
        2,
        cv2.LINE_AA,
    )
    stats_line = (
        f"Length: {summary['length_1to10_m']:.1f} m (1:1 {summary['length_1to1_m']:.0f} m)  |  "
        f"Width: {summary['unity_width_1to10_m']['min']:.2f}-{summary['unity_width_1to10_m']['max']:.2f} m  |  "
        f"Min R: {summary['min_corner_radius_m']:.2f} m  |  "
        f"GGV Ref Lap: {summary['ggv_ref']['theoretical_lap_sec']:.2f} s @ {summary['ggv_ref']['v_max_mps']:.1f} m/s  |  "
        f"Pts: {n}"
    )
    cv2.putText(
        img,
        stats_line,
        (28, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (148, 174, 204),
        1,
        cv2.LINE_AA,
    )

    # Track layout panel (left)
    px0, py0, pw, ph = 32, 98, 990, 560
    cv2.rectangle(img, (px0, py0), (px0 + pw, py0 + ph), (24, 29, 39), -1)
    cv2.rectangle(img, (px0, py0), (px0 + pw, py0 + ph), (52, 63, 82), 1)

    xs = np.array([w["x_m"] for w in wps], dtype=np.float64)
    zs = np.array([w["z_m"] for w in wps], dtype=np.float64)
    lx = np.array([w["left_x"] for w in wps], dtype=np.float64)
    lz = np.array([w["left_z"] for w in wps], dtype=np.float64)
    rx = np.array([w["right_x"] for w in wps], dtype=np.float64)
    rz = np.array([w["right_z"] for w in wps], dtype=np.float64)
    vs = np.array([w["v_ref_mps"] for w in wps], dtype=np.float64)
    ks = np.array([w["curvature_1pm"] for w in wps], dtype=np.float64)
    ws = np.array([w["total_width_m"] for w in wps], dtype=np.float64)
    ss = np.array([w["s_m"] for w in wps], dtype=np.float64)
    secs = np.array([w["sector"] for w in wps], dtype=np.int32)

    min_x = float(np.min(np.minimum(lx, rx)))
    max_x = float(np.max(np.maximum(lx, rx)))
    min_z = float(np.min(np.minimum(lz, rz)))
    max_z = float(np.max(np.maximum(lz, rz)))
    pad = 42.0
    span_x = max(1e-3, max_x - min_x)
    span_z = max(1e-3, max_z - min_z)
    scale_px = min((pw - 2 * pad) / span_x, (ph - 2 * pad) / span_z)
    cx_w = 0.5 * (min_x + max_x)
    cz_w = 0.5 * (min_z + max_z)

    def to_pt(xw: float, zw: float) -> Tuple[int, int]:
        u = int(round(px0 + pw * 0.5 + (xw - cx_w) * scale_px))
        v = int(round(py0 + ph * 0.5 - (zw - cz_w) * scale_px))
        return (u, v)

    # Subtle grid
    for gx in range(px0 + 60, px0 + pw, 90):
        cv2.line(img, (gx, py0), (gx, py0 + ph), (33, 39, 51), 1)
    for gy in range(py0 + 60, py0 + ph, 90):
        cv2.line(img, (px0, gy), (px0 + pw, gy), (33, 39, 51), 1)

    # Track ribbon edges
    l_pts = np.array([to_pt(float(lx[i]), float(lz[i])) for i in range(n)], dtype=np.int32)
    r_pts = np.array([to_pt(float(rx[i]), float(rz[i])) for i in range(n)], dtype=np.int32)
    cv2.polylines(img, [l_pts], True, (80, 92, 112), 2, cv2.LINE_AA)
    cv2.polylines(img, [r_pts], True, (80, 92, 112), 2, cv2.LINE_AA)

    # Centerline colored by GGV reference speed
    v_min = float(np.min(vs))
    v_max = float(np.max(vs))
    for i in range(n):
        j = (i + 1) % n
        col = _speed_to_bgr(float(vs[i]), v_min, v_max)
        cv2.line(img, to_pt(float(xs[i]), float(zs[i])), to_pt(float(xs[j]), float(zs[j])), col, 4, cv2.LINE_AA)

    # Start / Finish marker & heading arrow (+Z up on chart)
    p0 = to_pt(float(xs[0]), float(zs[0]))
    p_arrow = to_pt(float(xs[min(12, n - 1)]), float(zs[min(12, n - 1)]))
    cv2.circle(img, p0, 10, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, p0, 7, (0, 200, 100), -1, cv2.LINE_AA)
    cv2.arrowedLine(img, p0, p_arrow, (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)
    cv2.putText(img, "S/F (+Z)", (p0[0] + 14, p0[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)

    # Sector markers
    for sec in (2, 3):
        hits = np.where(secs == sec)[0]
        if hits.size > 0:
            si = int(hits[0])
            ps = to_pt(float(xs[si]), float(zs[si]))
            cv2.circle(img, ps, 6, (255, 200, 60), -1, cv2.LINE_AA)
            cv2.putText(img, f"S{sec}", (ps[0] + 10, ps[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 215, 90), 1, cv2.LINE_AA)

    # Right panel: sharpest corners table + color legend
    rx0, ry0, rw, rh = 1048, 98, 520, 560
    cv2.rectangle(img, (rx0, ry0), (rx0 + rw, ry0 + rh), (24, 29, 39), -1)
    cv2.rectangle(img, (rx0, ry0), (rx0 + rw, ry0 + rh), (52, 63, 82), 1)
    cv2.putText(img, "SHARPEST CORNERS (1:10 SCALE)", (rx0 + 20, ry0 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 216, 255), 2, cv2.LINE_AA)
    cv2.putText(img, " s (m)    Dir     R (m)    k (1/m)   v_ref", (rx0 + 20, ry0 + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 160, 185), 1, cv2.LINE_AA)
    cv2.line(img, (rx0 + 18, ry0 + 78), (rx0 + rw - 18, ry0 + 78), (52, 63, 82), 1)
    y_row = ry0 + 106
    for c in summary["sharpest_corners"]:
        dcol = (90, 175, 255) if c["direction"] == "RIGHT" else (120, 255, 160)
        line = f"{c['s_m']:6.1f}   {c['direction']:<5s}   {c['radius_m']:5.2f}    {c['curvature_1pm']:+6.3f}   {c['v_ref_mps']:4.2f} m/s"
        cv2.putText(img, line, (rx0 + 20, y_row), cv2.FONT_HERSHEY_SIMPLEX, 0.49, dcol, 1, cv2.LINE_AA)
        y_row += 34

    # Sector & bounds info
    cv2.line(img, (rx0 + 18, ry0 + 392), (rx0 + rw - 18, ry0 + 392), (52, 63, 82), 1)
    cv2.putText(img, "SECTORS & GEOMETRY", (rx0 + 20, ry0 + 422), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 216, 255), 1, cv2.LINE_AA)
    sec_d = summary["sectors_m"]
    cv2.putText(img, f"S1: {sec_d['S1']:.1f} m  |  S2: {sec_d['S2']:.1f} m  |  S3: {sec_d['S3']:.1f} m", (rx0 + 20, ry0 + 452), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 230, 240), 1, cv2.LINE_AA)
    cv2.putText(img, f"Closed-loop gap: {summary['closed_loop_gap_m']:.3f} m  |  Elev delta: {summary['elevation_delta_1to10_m']:.2f} m", (rx0 + 20, ry0 + 480), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (170, 188, 210), 1, cv2.LINE_AA)

    # Speed color bar
    bar_x0, bar_y0, bar_w, bar_h = rx0 + 24, ry0 + 508, rw - 48, 16
    for i in range(bar_w):
        vv = v_min + (v_max - v_min) * (i / max(1, bar_w - 1))
        cv2.line(img, (bar_x0 + i, bar_y0), (bar_x0 + i, bar_y0 + bar_h), _speed_to_bgr(vv, v_min, v_max), 1)
    cv2.rectangle(img, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (80, 96, 118), 1)
    cv2.putText(img, f"{v_min:.1f} m/s", (bar_x0, bar_y0 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 205, 222), 1, cv2.LINE_AA)
    cv2.putText(img, f"{v_max:.1f} m/s (GGV ref)", (bar_x0 + bar_w - 135, bar_y0 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 205, 222), 1, cv2.LINE_AA)

    # Bottom strip: curvature & track width telemetry vs s
    bx0, by0, bw, bh = 32, 682, W - 64, 208
    cv2.rectangle(img, (bx0, by0), (bx0 + bw, by0 + bh), (24, 29, 39), -1)
    cv2.rectangle(img, (bx0, by0), (bx0 + bw, by0 + bh), (52, 63, 82), 1)
    cv2.putText(img, "CURVATURE (1/m, cyan) & TRACK WIDTH (m, amber) vs ARC LENGTH s (m)", (bx0 + 18, by0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (215, 226, 238), 1, cv2.LINE_AA)

    gx0, gy0, gw, gh = bx0 + 52, by0 + 44, bw - 82, bh - 70
    mid_y = gy0 + gh // 2
    cv2.line(img, (gx0, mid_y), (gx0 + gw, mid_y), (60, 74, 94), 1)
    s_tot = max(1e-3, float(unity_root["totalLengthM"]))
    k_lim = max(0.35, float(np.max(np.abs(ks))) * 1.15)
    w_min_p = max(0.0, float(np.min(ws)) - 0.25)
    w_max_p = float(np.max(ws)) + 0.25

    k_pts = []
    w_pts = []
    for i in range(n):
        xx = int(round(gx0 + (float(ss[i]) / s_tot) * gw))
        yk = int(round(mid_y - (float(ks[i]) / k_lim) * (gh * 0.45)))
        yw = int(round((gy0 + gh) - ((float(ws[i]) - w_min_p) / max(1e-3, w_max_p - w_min_p)) * gh))
        k_pts.append((xx, yk))
        w_pts.append((xx, yw))

    cv2.polylines(img, [np.array(w_pts, dtype=np.int32)], False, (70, 190, 255), 2, cv2.LINE_AA)
    cv2.polylines(img, [np.array(k_pts, dtype=np.int32)], False, (255, 216, 0), 2, cv2.LINE_AA)
    cv2.putText(img, f"+{k_lim:.2f}", (bx0 + 6, gy0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 216, 0), 1, cv2.LINE_AA)
    cv2.putText(img, f"-{k_lim:.2f}", (bx0 + 6, gy0 + gh), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 216, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "0 m", (gx0, gy0 + gh + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 175, 195), 1, cv2.LINE_AA)
    cv2.putText(img, f"{s_tot:.0f} m", (gx0 + gw - 44, gy0 + gh + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 175, 195), 1, cv2.LINE_AA)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"Failed to encode preview PNG: {out_path}")
    with open(out_path, "wb") as f:
        f.write(buf.tobytes())


def export_track_package(
    source: str = DEFAULT_TUMFTM_URL,
    out_dir: str = DEFAULT_OUT_DIR,
    slug: str = "nuerburgring_gp",
    track_name: str = "Nurburgring GP-Strecke (1:10)",
    scale: float = 0.10,
    min_width_m: float = 1.60,
    elevation_delta_m: float = 3.50,
    v_max_mps: float = 10.0,
    mu: float = 0.95,
) -> Dict[str, Any]:
    text = _fetch_or_read_csv_text(source)
    raw_x, raw_y, raw_wr, raw_wl = parse_tumftm_csv(text)
    unity_root, summary, waypoints = build_unity_telemetry(
        raw_x,
        raw_y,
        raw_wr,
        raw_wl,
        track_name=track_name,
        scale=scale,
        min_width_m=min_width_m,
        elevation_delta_m=elevation_delta_m,
        v_max_mps=v_max_mps,
        mu=mu,
    )

    res_dir = os.path.join(out_dir, "Assets", "RCSimNurb", "Resources")
    tel_dir = os.path.join(out_dir, "telemetry")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(tel_dir, exist_ok=True)

    json_path = os.path.join(res_dir, f"{slug}_1_10.json")
    csv_path = os.path.join(tel_dir, f"{slug}_1_10.csv")
    summary_path = os.path.join(tel_dir, f"{slug}_1_10_summary.json")
    preview_path = os.path.join(tel_dir, f"{slug}_1_10_preview.png")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(unity_root, f, separators=(",", ":"))

    fieldnames = list(waypoints[0].keys())
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(waypoints)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    render_preview_png(unity_root, summary, preview_path)

    return {
        "json_path": json_path,
        "csv_path": csv_path,
        "summary_path": summary_path,
        "preview_path": preview_path,
        "summary": summary,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export TUMFTM racetrack telemetry for Unity 6.7 1:10 blind tests.")
    parser.add_argument("--input", default=DEFAULT_TUMFTM_URL, help="Local CSV path or raw GitHub URL")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output Unity track package root directory")
    parser.add_argument("--slug", default="nuerburgring_gp", help="File prefix slug")
    parser.add_argument("--name", default="Nurburgring GP-Strecke (1:10)", help="Track display name")
    parser.add_argument("--scale", type=float, default=0.10, help="Scale factor (default 0.10 for 1:10)")
    parser.add_argument("--min-width-m", type=float, default=1.60, help="Minimum track width floor in meters")
    parser.add_argument("--elevation-delta-m", type=float, default=3.50, help="1:10 smooth elevation delta in meters")
    parser.add_argument("--v-max", type=float, default=10.0, help="GGV reference max speed (m/s)")
    parser.add_argument("--mu", type=float, default=0.95, help="GGV reference friction coefficient")
    args = parser.parse_args(argv)

    result = export_track_package(
        source=args.input,
        out_dir=args.out_dir,
        slug=args.slug,
        track_name=args.name,
        scale=args.scale,
        min_width_m=args.min_width_m,
        elevation_delta_m=args.elevation_delta_m,
        v_max_mps=args.v_max,
        mu=args.mu,
    )
    print(json.dumps(result["summary"], indent=2))
    print("Files written:")
    for key in ("json_path", "csv_path", "summary_path", "preview_path"):
        print(" ", result[key])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
