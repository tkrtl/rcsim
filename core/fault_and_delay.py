"""
Pure-Python sensor fault detection and observation delay compensation.

Informed by AMZ Driverless (Kabzan et al., arXiv:1905.05150, 2019):
- Sec. 4.1.2, Eq. (4) & Table 2: two-stage Chi-square + variance drift isolator
  and ZSMU recommendation.
- Sec. 4.2, Fig. 22: odometry-integrated observation delay compensation.
"""

from collections import deque
import math
from typing import Any, Deque, Dict, Optional, Tuple


class MultiSensorFaultDetector:
    """
    Two-stage sensor fault detector inspired by AMZ Driverless (Kabzan et al.,
    arXiv:1905.05150, Sec. 4.1.2, Eq. 4 & Table 2):
      1. Chi-square innovation gate rejects sudden spikes against predicted state.
      2. Variance-based drift isolation progressively drops the worst outlier when
         sum((z_i - mu_z)^2) exceeds ``variance_thresh``.
      3. Recommends ZSMU (Zero Slip Measurement Update) kinematic fallback when
         <= 1 sensor remains valid at low speed (< ``zsmu_speed_limit_mps``).
    """

    def __init__(
        self,
        chi2_thresh: float = 9.21,
        variance_thresh: float = 0.35,
        zsmu_speed_limit_mps: float = 6.0,
    ) -> None:
        self.chi2_thresh = max(0.5, float(chi2_thresh))
        self.variance_thresh = max(1e-4, float(variance_thresh))
        self.zsmu_speed_limit_mps = max(0.5, float(zsmu_speed_limit_mps))
        self.total_rejected_spikes: int = 0
        self.total_rejected_drifts: int = 0

    def filter_measurements(
        self,
        measurements: Dict[str, float],
        predicted: Optional[float] = None,
        innovation_var: float = 0.25,
        speed_mps: float = 0.0,
    ) -> Dict[str, Any]:
        """Filter redundant scalar sensor readings and isolate spike/drift faults."""
        var_safe = max(1e-6, float(innovation_var))
        valid: Dict[str, float] = {}
        rejected_spike: Dict[str, float] = {}
        rejected_drift: Dict[str, float] = {}

        # Stage 1: Chi-square innovation spike rejection
        for name, raw_val in measurements.items():
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                rejected_spike[name] = float("nan")
                continue
            if not math.isfinite(val):
                rejected_spike[name] = val
                continue
            if predicted is not None and math.isfinite(float(predicted)):
                chi2 = ((val - float(predicted)) ** 2) / var_safe
                if chi2 > self.chi2_thresh:
                    rejected_spike[name] = val
                    self.total_rejected_spikes += 1
                    continue
            valid[name] = val

        # Stage 2: AMZ Eq. (4) progressive variance-based drift isolation
        while len(valid) >= 2:
            vals = list(valid.values())
            mean_v = sum(vals) / float(len(vals))
            sse = sum((v - mean_v) ** 2 for v in vals)
            if sse <= self.variance_thresh:
                break
            if len(valid) == 2:
                if predicted is not None and math.isfinite(float(predicted)):
                    worst_name = max(valid, key=lambda k: abs(valid[k] - float(predicted)))
                else:
                    # Without a prior prediction, flag disagreement conservatively without guessing
                    break
            else:
                worst_name = max(valid, key=lambda k: (valid[k] - mean_v) ** 2)
            rejected_drift[worst_name] = valid.pop(worst_name)
            self.total_rejected_drifts += 1

        if valid:
            fused = float(sum(valid.values()) / float(len(valid)))
        elif predicted is not None and math.isfinite(float(predicted)):
            fused = float(predicted)
        else:
            fused = 0.0

        zsmu_rec = (len(valid) <= 1) and (abs(float(speed_mps)) < self.zsmu_speed_limit_mps)
        return {
            "fused": fused,
            "accepted": valid,
            "rejected_spike": rejected_spike,
            "rejected_drift": rejected_drift,
            "zsmu_recommended": bool(zsmu_rec),
        }


class ObservationDelayCompensator:
    """
    Odometry-integrated observation delay compensator inspired by AMZ Driverless
    (Kabzan et al., arXiv:1905.05150, Sec. 4.2, Fig. 22).

    Maintains a timestamped ring buffer of ``(t_sec, vx_mps, yaw_rate_rad_s)``
    to propagate delayed lane/perception measurements forward into the current
    vehicle frame.
    """

    def __init__(self, max_samples: int = 128, max_delay_sec: float = 0.5) -> None:
        self.max_delay_sec = max(0.02, float(max_delay_sec))
        self._history: Deque[Tuple[float, float, float]] = deque(maxlen=max(16, int(max_samples)))

    def reset(self) -> None:
        self._history.clear()

    def record(self, t_sec: float, vx_mps: float, yaw_rate_rad_s: float) -> None:
        """Append an odometry velocity/yaw sample tagged with monotonic time."""
        t_f = float(t_sec)
        vx_f = float(vx_mps) if math.isfinite(float(vx_mps)) else 0.0
        yr_f = float(yaw_rate_rad_s) if math.isfinite(float(yaw_rate_rad_s)) else 0.0
        if self._history and t_f < self._history[-1][0]:
            self._history.clear()
        self._history.append((t_f, vx_f, yr_f))

    def integrate_delta_pose(self, t_obs: float, t_now: float) -> Tuple[float, float, float]:
        """Integrate ``(dx, dy, dtheta)`` in the observation frame over ``[t_obs, t_now]``."""
        if len(self._history) < 2:
            return 0.0, 0.0, 0.0
        t1 = float(t_now)
        t0 = max(float(t_obs), t1 - self.max_delay_sec)
        if t1 <= t0 + 1e-6:
            return 0.0, 0.0, 0.0

        dx = 0.0
        dy = 0.0
        dtheta = 0.0
        samples = list(self._history)
        for i in range(len(samples) - 1):
            ta, vxa, yra = samples[i]
            tb, vxb, yrb = samples[i + 1]
            if tb <= t0 or ta >= t1:
                continue
            seg_a = max(ta, t0)
            seg_b = min(tb, t1)
            dt_seg = seg_b - seg_a
            if dt_seg <= 1e-9:
                continue
            span = max(1e-9, tb - ta)
            tm = 0.5 * (seg_a + seg_b)
            frac = max(0.0, min(1.0, (tm - ta) / span))
            vx_m = vxa + frac * (vxb - vxa)
            yr_m = yra + frac * (yrb - yra)
            th_mid = dtheta + 0.5 * yr_m * dt_seg
            dx += vx_m * math.cos(th_mid) * dt_seg
            dy += vx_m * math.sin(th_mid) * dt_seg
            dtheta += yr_m * dt_seg
        return dx, dy, dtheta

    def compensate_lane_error(
        self,
        lat_err_m: float,
        heading_err_rad: float,
        curvature_1pm: float,
        t_obs: float,
        t_now: float,
    ) -> Tuple[float, float]:
        """
        Propagate BEV lane error (``+lat_err_m`` = road center LEFT,
        ``+heading_err_rad`` = road tangent LEFT) forward across ``[t_obs, t_now]``.
        """
        dx, dy, dtheta = self.integrate_delta_pose(t_obs, t_now)
        ds = math.hypot(dx, dy)
        if ds <= 1e-5 and abs(dtheta) <= 1e-5:
            return float(lat_err_m), float(heading_err_rad)

        kappa = float(curvature_1pm)
        h_old = float(heading_err_rad)
        h_new = h_old - (dtheta - ds * kappa)
        h_mid = 0.5 * (h_old + h_new)
        lat_new = float(lat_err_m) + ds * math.sin(h_mid)
        lat_new = float(max(-2.5, min(2.5, lat_new)))
        h_new = float(max(-1.2, min(1.2, h_new)))
        return lat_new, h_new
