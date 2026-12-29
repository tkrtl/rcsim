"""
Curved-Track Frenet Interacting Multiple Model (IMM) Rival Trajectory Predictor.

Blends two physical racing motion models in Frenet (s, d) coordinates:
- Model 0 (CV): Constant along-track velocity with damped lateral drift.
- Model 1 (Corner-Braking / Apex-Hugging): Decelerates toward the GGV corner
  speed cap sqrt(mu_rival * g / |kappa(s)|) and shifts laterally toward the
  inside apex of upcoming curves.

Pure Python/NumPy (zero cv2 / onnxruntime / city_router).
"""

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


class FrenetRivalPredictor:
    """2-model IMM predictor producing multi-step Frenet rival trajectories."""

    def __init__(
        self,
        mu_rival: float = 0.92,
        gravity: float = 9.81,
        horizon: int = 12,
        dt_mpc: float = 0.05,
        apex_shift_m: float = 0.25,
    ) -> None:
        self.mu_rival = max(0.3, float(mu_rival))
        self.gravity = max(1.0, float(gravity))
        self.horizon = max(2, int(horizon))
        self.dt_mpc = max(0.02, float(dt_mpc))
        self.apex_shift_m = float(apex_shift_m)
        # Transition probabilities for [CV, Corner-Apex]
        self._trans = np.array([[0.90, 0.10], [0.15, 0.85]], dtype=np.float64)
        self._probs: Dict[int, np.ndarray] = {}

    def reset(self) -> None:
        self._probs.clear()

    def _update_mode_probs(self, rival_id: int, kappa_ahead: float, speed_mps: float) -> Tuple[float, float]:
        p = self._probs.get(rival_id, np.array([0.55, 0.45], dtype=np.float64))
        p_pred = self._trans.T @ p
        # Likelihood: strong curvature or high speed approaching curve favors Corner-Apex model
        v_corner = math.sqrt(self.mu_rival * self.gravity / max(0.03, abs(kappa_ahead)))
        curve_pressure = min(1.0, abs(kappa_ahead) / 0.25)
        overspeed = 1.0 if (speed_mps > 0.85 * v_corner and abs(kappa_ahead) > 0.10) else 0.0
        lik_cv = max(0.15, 0.85 - 0.55 * curve_pressure - 0.25 * overspeed)
        lik_apex = max(0.15, 0.25 + 0.65 * curve_pressure + 0.40 * overspeed)
        p_post = np.array([p_pred[0] * lik_cv, p_pred[1] * lik_apex], dtype=np.float64)
        p_post /= max(1e-9, float(np.sum(p_post)))
        self._probs[rival_id] = p_post
        return float(p_post[0]), float(p_post[1])

    def predict_frenet_horizons(
        self,
        rivals_frenet: Sequence[Tuple[float, float, float, float]],
        kappa_lookup_fn: Any,
        half_width_m: float = 1.15,
    ) -> Dict[str, Any]:
        """
        Predict ``(s_pred, d_pred)`` arrays of shape ``(R, horizon + 1)``.
        Each element of ``rivals_frenet`` is ``(s, d, v_s, v_d)``.
        """
        r_count = len(rivals_frenet)
        h1 = self.horizon + 1
        s_out = np.zeros((r_count, h1), dtype=np.float64)
        d_out = np.zeros((r_count, h1), dtype=np.float64)
        probs_out: List[Tuple[float, float]] = []

        max_d = max(0.25, float(half_width_m) - 0.25)
        dt = self.dt_mpc

        for ri, (s0, d0, vs0, vd0) in enumerate(rivals_frenet):
            k_ahead = float(kappa_lookup_fn(float(s0) + max(1.0, float(vs0) * 0.35)))
            w_cv, w_apex = self._update_mode_probs(ri, k_ahead, max(0.0, float(vs0)))
            probs_out.append((round(w_cv, 3), round(w_apex, 3)))

            s_cv, d_cv, v_cv = float(s0), float(d0), float(vs0)
            s_ap, d_ap, v_ap = float(s0), float(d0), float(vs0)
            vd_cv = float(vd0)
            vd_ap = float(vd0)

            s_out[ri, 0] = float(s0)
            d_out[ri, 0] = float(d0)
            for k in range(1, h1):
                # Model 0: Constant-velocity along track
                s_cv += v_cv * dt
                vd_cv *= 0.88
                d_cv = float(np.clip(d_cv + vd_cv * dt, -max_d, max_d))

                # Model 1: Corner-braking & apex-hugging
                kk = float(kappa_lookup_fn(s_ap + max(0.6, v_ap * 0.25)))
                v_cap = math.sqrt(self.mu_rival * self.gravity / max(0.03, abs(kk)))
                if v_ap > v_cap:
                    v_ap = max(v_cap, v_ap - 6.5 * dt)
                else:
                    v_ap = min(v_cap, v_ap + 1.5 * dt)
                s_ap += v_ap * dt
                d_apex_tgt = math.copysign(min(max_d, self.apex_shift_m * min(1.0, abs(kk) / 0.20)), kk) if abs(kk) > 0.08 else d_ap
                vd_ap = 0.70 * vd_ap + 0.30 * (d_apex_tgt - d_ap) * 2.0
                d_ap = float(np.clip(d_ap + vd_ap * dt, -max_d, max_d))

                s_out[ri, k] = w_cv * s_cv + w_apex * s_ap
                d_out[ri, k] = w_cv * d_cv + w_apex * d_ap

        return {
            "s_pred": s_out,
            "d_pred": d_out,
            "mode_probs": probs_out,
        }

    def predict_ego_relative(
        self,
        rivals_rel: Sequence[Tuple[float, float, float, float]],
        ego_speed_mps: float,
        ego_kappa_1pm: float = 0.0,
        half_width_m: float = 1.15,
    ) -> List[Tuple[float, float, float, float]]:
        """Convenience wrapper returning predicted rival horizon endpoints in ego-relative XY."""
        if not rivals_rel:
            return []
        frenet_in = [
            (float(rx), float(ry), float(ego_speed_mps) + float(rvx), float(rvy))
            for rx, ry, rvx, rvy in rivals_rel
        ]
        res = self.predict_frenet_horizons(
            frenet_in,
            kappa_lookup_fn=lambda _s: float(ego_kappa_1pm),
            half_width_m=half_width_m,
        )
        out: List[Tuple[float, float, float, float]] = []
        s_p, d_p = res["s_pred"], res["d_pred"]
        for ri, (_rx, _ry, rvx, rvy) in enumerate(rivals_rel):
            # Keep current relative pos with IMM-adjusted effective velocity
            t_tot = max(self.dt_mpc, self.horizon * self.dt_mpc)
            eff_rvx = (float(s_p[ri, -1] - s_p[ri, 0]) / t_tot) - float(ego_speed_mps)
            eff_rvy = float(d_p[ri, -1] - d_p[ri, 0]) / t_tot
            out.append((float(s_p[ri, 0]), float(d_p[ri, 0]), 0.5 * float(rvx) + 0.5 * eff_rvx, 0.5 * float(rvy) + 0.5 * eff_rvy))
        return out
