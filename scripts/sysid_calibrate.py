#!/usr/bin/env python3
"""
Automated Vehicle System Identification (SysID) from Telemetry JSONL Logs.

Fits effective tire friction (`mu`), linear understeer gradient (`K_us`),
front/rear cornering stiffnesses (`C_Sf`, `C_Sr`), steering servo lag
(`tau_steer`), longitudinal drive/brake limits (`a_max`, `a_brake`, `v_switch`),
and speed actuation lag (`tau_vel`) from real or simulated telemetry logs.
"""

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import configure_windows_console_utf8


def load_telemetry_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load TelemetryRecorder or Web UI JSONL records sorted by timestamp."""
    from telemetry_recorder import normalize_telemetry_record

    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            rows.append(normalize_telemetry_record(json.loads(text)))
    rows.sort(key=lambda r: float(r.get("t_sec", 0.0)))
    return rows


def _unwrap_heading(headings: np.ndarray) -> np.ndarray:
    return np.unwrap(np.asarray(headings, dtype=np.float64))


def fit_vehicle_params(
    rows: Sequence[Dict[str, Any]],
    wheelbase_m: float = 0.3302,
    lf_m: Optional[float] = None,
    lr_m: Optional[float] = None,
    mass_kg: float = 3.74,
    gravity: float = 9.81,
    mu_prior: float = 1.0489,
) -> Dict[str, Any]:
    """
    Identify physical single-track lateral and longitudinal parameters from
    a sequence of telemetry dicts containing `t_sec`, `heading_rad`,
    `speed_mps`, `steer_rad`, and `target_speed_mps`.
    """
    if len(rows) < 25:
        raise ValueError(f"Need at least 25 telemetry samples for SysID, got {len(rows)}")

    t = np.asarray([float(r["t_sec"]) for r in rows], dtype=np.float64)
    theta = _unwrap_heading(np.asarray([float(r["heading_rad"]) for r in rows], dtype=np.float64))
    v = np.asarray([float(r["speed_mps"]) for r in rows], dtype=np.float64)
    steer = np.asarray([float(r["steer_rad"]) for r in rows], dtype=np.float64)
    v_cmd = np.asarray([float(r.get("target_speed_mps", r["speed_mps"])) for r in rows], dtype=np.float64)

    dt = np.diff(t)
    dt_safe = np.maximum(dt, 1e-4)
    r_meas = np.diff(theta) / dt_safe
    v_mid = 0.5 * (v[:-1] + v[1:])
    steer_mid = 0.5 * (steer[:-1] + steer[1:])
    a_meas = np.diff(v) / dt_safe

    valid_lat = (
        np.isfinite(r_meas)
        & np.isfinite(v_mid)
        & np.isfinite(steer_mid)
        & (dt > 1e-4)
        & (dt < 0.25)
        & (np.abs(v_mid) > 1.2)
    )
    if int(np.sum(valid_lat)) < 15:
        raise ValueError("Insufficient moving samples (|v| > 1.2 m/s) for lateral SysID fit")

    L = max(0.05, float(wheelbase_m))
    lf = float(lf_m) if lf_m is not None else 0.481 * L
    lr = float(lr_m) if lr_m is not None else (L - lf)
    m = max(0.2, float(mass_kg))
    g = max(1.0, float(gravity))

    # 1. Fit lateral understeer gradient K_us and steering actuator lag tau_steer
    # Using exact discrete first-order filtered steering delta_eff[k] and steady-state yaw rate
    # r_pred = delta_eff * v / (L + K_us * v^2), saturated by mu_eff * g / v.
    def _simulate_yaw_rate(params_lat: np.ndarray) -> np.ndarray:
        k_us, tau_st, mu_lat = float(params_lat[0]), float(params_lat[1]), float(params_lat[2])
        r_pred = np.zeros_like(r_meas)
        s0 = float(steer_mid[0])
        d_eff = s0 if math.isfinite(s0) else 0.0
        for i in range(len(r_meas)):
            dti = float(dt_safe[i])
            alpha = dti / (tau_st + dti)
            si = float(steer_mid[i])
            if math.isfinite(si):
                d_eff = (1.0 - alpha) * d_eff + alpha * si
            vi = float(v_mid[i])
            if not math.isfinite(vi):
                continue
            denom = max(0.1 * L, L + k_us * vi * vi)
            ay_raw = d_eff * vi * vi / denom
            ay_cap = mu_lat * g
            ay_eff = ay_cap * math.tanh(ay_raw / max(1e-3, ay_cap))
            r_pred[i] = ay_eff / max(0.3, abs(vi))
        return r_pred

    # Estimate initial mu from top-percentile lateral acceleration observed in log
    ay_obs = np.abs(v_mid[valid_lat] * r_meas[valid_lat])
    mu_init = float(np.clip(np.percentile(ay_obs, 99) / g, 0.35, 1.50))
    mu_init = max(mu_init, 0.45 * float(mu_prior))

    res_lat = least_squares(
        lambda x: _simulate_yaw_rate(x)[valid_lat] - r_meas[valid_lat],
        x0=np.array([0.002, 0.025, mu_init], dtype=np.float64),
        bounds=(np.array([-0.03, 0.001, 0.30]), np.array([0.08, 0.25, 1.60])),
        max_nfev=80,
    )
    k_us_fit = float(res_lat.x[0])
    tau_steer_fit = float(res_lat.x[1])
    mu_fit = float(res_lat.x[2])
    r_pred_all = _simulate_yaw_rate(res_lat.x)
    yaw_rmse = float(np.sqrt(np.mean((r_pred_all[valid_lat] - r_meas[valid_lat]) ** 2)))

    # Map understeer gradient K_us to effective linear cornering stiffnesses (C_Sf, C_Sr)
    # Using K_us = m/L * (lr / Cf_tot - lf / Cr_tot) with balanced rear bias
    f_zf = m * g * (lr / L)
    f_zr = m * g * (lf / L)
    c_mean = 5.0
    # Adjust front cornering stiffness around c_mean to match k_us_fit
    cr_tot = mu_fit * (c_mean * 1.08) * f_zr
    inv_cf_tot = (k_us_fit * L / m + lf / max(1.0, cr_tot)) / max(1e-4, lr)
    inv_cf_tot = max(1.0 / (mu_fit * 12.0 * f_zf), min(1.0 / (mu_fit * 1.5 * f_zf), inv_cf_tot))
    c_sf_fit = float((1.0 / inv_cf_tot) / max(1e-3, mu_fit * f_zf))
    c_sr_fit = float(cr_tot / max(1e-3, mu_fit * f_zr))

    # 2. Fit longitudinal motor/brake dynamics: a_max, a_brake, v_switch, tau_vel
    valid_lon = (
        np.isfinite(a_meas)
        & np.isfinite(v[:-1])
        & np.isfinite(v[1:])
        & np.isfinite(v_cmd[:-1])
        & (dt > 1e-4)
        & (dt < 0.25)
    )

    def _simulate_speed(params_lon: np.ndarray) -> np.ndarray:
        a_acc, a_brk, v_sw, tau_v = (
            float(params_lon[0]),
            float(params_lon[1]),
            float(params_lon[2]),
            float(params_lon[3]),
        )
        v_sim = np.empty_like(v)
        v0 = float(v[0])
        v_sim[0] = v0 if math.isfinite(v0) else 0.0
        for i in range(len(dt_safe)):
            dti = float(dt_safe[i])
            vi = float(v_sim[i])
            vc = float(v_cmd[i])
            if not math.isfinite(vc):
                v_sim[i + 1] = vi
                continue
            if dti >= 0.25 and math.isfinite(float(v[i + 1])):
                v_sim[i + 1] = float(v[i + 1])
                continue
            dv = vc - vi
            a_req = dv / max(1e-3, tau_v)
            if a_req >= 0.0:
                a_cap = a_acc * (v_sw / max(v_sw, abs(vi)))
                a_eff = min(a_req, a_cap)
            else:
                a_eff = max(a_req, -a_brk)
            v_sim[i + 1] = max(-5.0, vi + a_eff * dti)
        return v_sim

    a_pos_obs = a_meas[valid_lon & (a_meas > 0.3)]
    a_neg_obs = -a_meas[valid_lon & (a_meas < -0.3)]
    a_acc_0 = float(np.percentile(a_pos_obs, 95)) if len(a_pos_obs) >= 5 else 8.0
    a_brk_0 = float(np.percentile(a_neg_obs, 95)) if len(a_neg_obs) >= 5 else 8.5

    if int(np.sum(valid_lon)) >= 5:
        res_lon = least_squares(
            lambda x: (_simulate_speed(x)[1:] - v[1:])[valid_lon],
            x0=np.array([np.clip(a_acc_0, 2.0, 14.0), np.clip(a_brk_0, 2.0, 14.0), 7.3, 0.06], dtype=np.float64),
            bounds=(np.array([1.5, 1.5, 2.5, 0.005]), np.array([15.0, 15.0, 15.0, 0.5])),
            max_nfev=60,
        )
        v_sim_fit = _simulate_speed(res_lon.x)
        speed_rmse = float(np.sqrt(np.mean((v_sim_fit[1:][valid_lon] - v[1:][valid_lon]) ** 2)))
    else:
        res_lon = type("ResLon", (), {"x": np.array([a_acc_0, a_brk_0, 7.3, 0.06], dtype=np.float64)})()
        speed_rmse = 0.0

    return {
        "samples_total": int(len(rows)),
        "samples_moving": int(np.sum(valid_lat)),
        "wheelbase_m": round(L, 5),
        "mass_kg": round(m, 4),
        "mu": round(mu_fit, 4),
        "K_us": round(k_us_fit, 6),
        "C_Sf": round(c_sf_fit, 4),
        "C_Sr": round(c_sr_fit, 4),
        "tau_steer_sec": round(tau_steer_fit, 4),
        "a_max": round(float(res_lon.x[0]), 4),
        "a_brake": round(float(res_lon.x[1]), 4),
        "v_switch": round(float(res_lon.x[2]), 4),
        "tau_vel_sec": round(float(res_lon.x[3]), 4),
        "diagnostics": {
            "yaw_rate_rmse_rps": round(yaw_rmse, 4),
            "speed_rmse_mps": round(speed_rmse, 4),
            "peak_lat_accel_mps2": round(float(np.percentile(ay_obs, 99)), 3),
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    configure_windows_console_utf8()
    parser = argparse.ArgumentParser(description="Fit vehicle physics parameters (SysID) from telemetry JSONL")
    parser.add_argument("--in", dest="input_path", required=True, help="Input telemetry JSONL path")
    parser.add_argument("--out", dest="output_path", default=None, help="Optional output JSON file")
    parser.add_argument("--wheelbase", type=float, default=0.3302, help="Vehicle wheelbase in meters")
    parser.add_argument("--mass", type=float, default=3.74, help="Vehicle mass in kg")
    parser.add_argument("--mu-prior", type=float, default=1.0489, help="Nominal friction prior")
    parser.add_argument("--json", action="store_true", help="Print full JSON result")
    args = parser.parse_args(argv)

    rows = load_telemetry_jsonl(args.input_path)
    fitted = fit_vehicle_params(
        rows,
        wheelbase_m=args.wheelbase,
        mass_kg=args.mass,
        mu_prior=args.mu_prior,
    )
    if args.output_path:
        out_p = Path(args.output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(fitted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(fitted, ensure_ascii=False, indent=2))
    else:
        print(
            f"[SYSID] samples={fitted['samples_moving']} | mu={fitted['mu']} | "
            f"C_Sf={fitted['C_Sf']} | C_Sr={fitted['C_Sr']} | tau_steer={fitted['tau_steer_sec']}s | "
            f"a_max={fitted['a_max']} | a_brake={fitted['a_brake']} | v_switch={fitted['v_switch']} | "
            f"yaw_rmse={fitted['diagnostics']['yaw_rate_rmse_rps']} rps | "
            f"v_rmse={fitted['diagnostics']['speed_rmse_mps']} m/s"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
