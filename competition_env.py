"""
Authoritative European 1:10 RC Autonomous Competition Scenario & Rule Referee Engine.

Supports three canonical European 1:10 autonomous competition tracks and rule sets:
  - ``bfmc_smart_city``: Bosch Future Mobility Challenge (BFMC) Urban Smart City
  - ``roboracer_f1tenth``: RoboRacer / F1TENTH Europe Time-Trial & Head-to-Head
  - ``carolo_cup``: TU Braunschweig Carolo-Cup Urban White-Line Challenge

Provides deterministic ``DomainRandomizer`` sim-to-real perturbations, scenario
construction via ``build_competition_scenario(...)``, and stateful rule enforcement
via ``CompetitionReferee``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from config import load_config
from track_and_physics import AckermannVehicle, Obstacle, RaceTrack, RealismConfig


LIGHTING_PRESETS: Tuple[str, ...] = ("daylight_hall", "glare", "dim_indoor", "fog")
DEFAULT_SPAWN_POSE: Tuple[float, float, float] = (3.5, 2.2, 0.0)


@dataclass(frozen=True)
class CompetitionProfile:
    """Declarative specification of a European 1:10 RC autonomous competition profile."""

    name: str
    display_name: str
    description: str
    track_width_m: float = 28.5
    track_height_m: float = 11.0
    lane_width_m: float = 2.4
    is_two_lane: bool = True
    white_line_mode: bool = False
    stop_hold_required_sec: float = 3.0
    stop_speed_thresh_mps: float = 0.15
    max_flags_dq: int = 3
    graze_threshold_m: float = 0.05
    num_sectors: int = 4
    split_sectors: int = 3
    city_min_speed_mps: float = 0.20
    highway_min_speed_mps: float = 0.40
    crosswalk_max_speed_mps: float = 3.0
    right_lane_enforced: bool = True
    has_traffic_light: bool = True
    has_pedestrian: bool = True
    has_stop_sign: bool = True
    has_parking_bay: bool = True
    has_highway_zone: bool = True
    has_no_entry_zone: bool = True
    default_lighting_preset: str = "daylight_hall"
    spawn_pose: Tuple[float, float, float] = DEFAULT_SPAWN_POSE


COMPETITION_PROFILES: Dict[str, CompetitionProfile] = {
    "bfmc_smart_city": CompetitionProfile(
        name="bfmc_smart_city",
        display_name="BFMC Smart City (Bosch Future Mobility Challenge)",
        description=(
            "Two-lane urban 1:10 smart city track with dashed/solid passing rules, "
            "STOP sign + ground bar, 3-state traffic light, perpendicular crosswalk "
            "pedestrian, highway entry/exit corridor, priority/no-entry junction, "
            "active parallel parking bay, and slower dynamic traffic."
        ),
        track_width_m=28.5,
        track_height_m=11.0,
        lane_width_m=2.4,
        is_two_lane=True,
        white_line_mode=False,
        stop_hold_required_sec=3.0,
        stop_speed_thresh_mps=0.15,
        max_flags_dq=3,
        graze_threshold_m=0.05,
        num_sectors=4,
        split_sectors=3,
        city_min_speed_mps=0.20,
        highway_min_speed_mps=0.40,
        crosswalk_max_speed_mps=3.0,
        right_lane_enforced=True,
        has_traffic_light=True,
        has_pedestrian=True,
        has_stop_sign=True,
        has_parking_bay=True,
        has_highway_zone=True,
        has_no_entry_zone=True,
        default_lighting_preset="daylight_hall",
        spawn_pose=DEFAULT_SPAWN_POSE,
    ),
    "roboracer_f1tenth": CompetitionProfile(
        name="roboracer_f1tenth",
        display_name="RoboRacer / F1TENTH Europe Time-Trial & Head-to-Head",
        description=(
            "High-speed enclosed racing track with dynamic 2.4 m/s opponent RC car, "
            "apex cones/chicanes, 3-sector split timing, and wall graze (<0.05m) vs "
            "hard crash 3-flag disqualification tracking."
        ),
        track_width_m=28.5,
        track_height_m=11.0,
        lane_width_m=2.4,
        is_two_lane=False,
        white_line_mode=False,
        stop_hold_required_sec=3.0,
        stop_speed_thresh_mps=0.15,
        max_flags_dq=3,
        graze_threshold_m=0.05,
        num_sectors=4,
        split_sectors=3,
        city_min_speed_mps=0.20,
        highway_min_speed_mps=0.40,
        crosswalk_max_speed_mps=4.5,
        right_lane_enforced=False,
        has_traffic_light=False,
        has_pedestrian=False,
        has_stop_sign=False,
        has_parking_bay=False,
        has_highway_zone=False,
        has_no_entry_zone=False,
        default_lighting_preset="daylight_hall",
        spawn_pose=DEFAULT_SPAWN_POSE,
    ),
    "carolo_cup": CompetitionProfile(
        name="carolo_cup",
        display_name="TU Braunschweig Carolo-Cup Urban & White-Line",
        description=(
            "Pure white-line lane tracking (no rendered solid barriers) with two-lane "
            "dashed overtaking zones, lane-blocked obstacles, pedestrian crosswalk, "
            "STOP sign + stop bar, and parallel parking bay."
        ),
        track_width_m=28.5,
        track_height_m=11.0,
        lane_width_m=2.4,
        is_two_lane=True,
        white_line_mode=True,
        stop_hold_required_sec=3.0,
        stop_speed_thresh_mps=0.15,
        max_flags_dq=3,
        graze_threshold_m=0.05,
        num_sectors=4,
        split_sectors=3,
        city_min_speed_mps=0.20,
        highway_min_speed_mps=0.40,
        crosswalk_max_speed_mps=3.0,
        right_lane_enforced=True,
        has_traffic_light=False,
        has_pedestrian=True,
        has_stop_sign=True,
        has_parking_bay=True,
        has_highway_zone=False,
        has_no_entry_zone=False,
        default_lighting_preset="daylight_hall",
        spawn_pose=DEFAULT_SPAWN_POSE,
    ),
}


class CompetitionTrafficLight(Obstacle):
    """3-state competition traffic light supporting BFMC red (4.5s) -> green (5.5s) -> yellow (1.8s)."""

    def __init__(
        self,
        obj_id: int,
        x: float,
        y: float,
        heading: float = 0.0,
        red_sec: float = 4.5,
        green_sec: float = 5.5,
        yellow_sec: float = 1.8,
        cycle_timer: float = 0.0,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        merged_meta = dict(meta or {})
        merged_meta["red_sec"] = float(red_sec)
        merged_meta["green_sec"] = float(green_sec)
        merged_meta["yellow_sec"] = float(yellow_sec)
        merged_meta["cycle_period"] = float(red_sec) + float(green_sec) + float(yellow_sec)
        merged_meta["cycle_timer"] = float(cycle_timer)
        super().__init__(
            obj_id=obj_id,
            cls_id=14,
            x=x,
            y=y,
            heading=heading,
            is_dynamic=True,
            meta=merged_meta,
        )
        self._sync_state_from_timer()

    def _sync_state_from_timer(self) -> None:
        red_sec = max(0.1, float(self.meta.get("red_sec", 4.5)))
        green_sec = max(0.1, float(self.meta.get("green_sec", 5.5)))
        yellow_sec = max(0.1, float(self.meta.get("yellow_sec", 1.8)))
        period = red_sec + green_sec + yellow_sec
        self.meta["cycle_period"] = period
        phase = float(self.meta.get("cycle_timer", 0.0)) % period
        if phase < red_sec:
            self.meta["light_state"] = "red"
            self.cls_id = 14
        elif phase < red_sec + green_sec:
            self.meta["light_state"] = "green"
            self.cls_id = 16
        else:
            self.meta["light_state"] = "yellow"
            self.cls_id = 15

    def update(self, dt, track=None, obstacles=None, ego_vehicle=None) -> None:
        if not self.is_dynamic or dt <= 0.0:
            self._sync_state_from_timer()
            self.vx = 0.0
            self.vy = 0.0
            return
        self.meta["cycle_timer"] = float(self.meta.get("cycle_timer", 0.0)) + float(dt)
        self._sync_state_from_timer()
        self.vx = 0.0
        self.vy = 0.0


def _wrap_angle(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def _signed_arc_delta(s_curr: float, s_ref: float, total_len: float) -> float:
    """Signed shortest offset along a closed track loop: negative=upstream, positive=downstream."""
    if total_len <= 1e-6:
        return 0.0
    half = 0.5 * total_len
    return ((s_curr - s_ref + half) % total_len) - half


def _arc_distance(s_a: float, s_b: float, total_len: float) -> float:
    return abs(_signed_arc_delta(s_a, s_b, total_len))


def _closest_idx_unweighted(track: RaceTrack, x: float, y: float) -> int:
    cl_arr = getattr(track, "cl_arr", None)
    if cl_arr is not None and len(cl_arr) > 0:
        d2 = (cl_arr[:, 0] - x) ** 2 + (cl_arr[:, 1] - y) ** 2
        return int(np.argmin(d2))
    best_i = 0
    best_d2 = float("inf")
    for i, (px, py) in enumerate(track.centerline):
        d2 = (px - x) ** 2 + (py - y) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_i = i
    return best_i


def _track_pose_at_index(
    track: RaceTrack,
    idx: int,
    lat_offset_m: float = 0.0,
) -> Tuple[float, float, float, float, float]:
    """
    Returns (x, y, heading_rad, tx, ty) at track centerline index `idx`.
    Positive `lat_offset_m` shifts LEFT of travel direction; negative shifts RIGHT.
    """
    n = len(track.centerline)
    idx_mod = int(idx) % n
    cx, cy = track.centerline[idx_mod]
    tx, ty = float(track.tangents[idx_mod][0]), float(track.tangents[idx_mod][1])
    norm = math.hypot(tx, ty)
    if norm > 1e-9:
        tx /= norm
        ty /= norm
    else:
        tx, ty = 1.0, 0.0
    x = float(cx) - ty * float(lat_offset_m)
    y = float(cy) + tx * float(lat_offset_m)
    heading = math.atan2(ty, tx)
    return x, y, heading, tx, ty


def _index_for_arc_s(track: RaceTrack, target_s: float) -> int:
    s_mod = float(target_s) % max(1e-6, float(track.total_track_length))
    idx = int(np.searchsorted(track.cum_arc_lengths, s_mod, side="right")) - 1
    return max(0, min(len(track.centerline) - 1, idx))


def _make_right_lane_stop_line(
    track: RaceTrack,
    idx: int,
    full_width: bool = False,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    half_w = float(getattr(track, "lane_width_m", 2.4)) * 0.5
    right_outer = -(half_w - 0.14)
    left_edge = (half_w - 0.14) if full_width else -0.05
    p1x, p1y, _, _, _ = _track_pose_at_index(track, idx, lat_offset_m=left_edge)
    p2x, p2y, _, _, _ = _track_pose_at_index(track, idx, lat_offset_m=right_outer)
    return ((round(p1x, 4), round(p1y, 4)), (round(p2x, 4), round(p2y, 4)))


def _make_parking_bay(
    track: RaceTrack,
    idx: int,
    lat_center: float = -0.92,
    bay_length: float = 0.92,
    bay_width: float = 0.46,
) -> Dict[str, Any]:
    cx, cy, heading, tx, ty = _track_pose_at_index(track, idx, lat_offset_m=lat_center)
    lx, ly = -ty, tx
    hl = 0.5 * bay_length
    hw = 0.5 * bay_width
    corners = [
        (round(cx - hl * tx - hw * lx, 4), round(cy - hl * ty - hw * ly, 4)),
        (round(cx + hl * tx - hw * lx, 4), round(cy + hl * ty - hw * ly, 4)),
        (round(cx + hl * tx + hw * lx, 4), round(cy + hl * ty + hw * ly, 4)),
        (round(cx - hl * tx + hw * lx, 4), round(cy - hl * ty + hw * ly, 4)),
    ]
    return {
        "corners": corners,
        "x": round(cx, 4),
        "y": round(cy, 4),
        "heading": round(heading, 5),
        "length": float(bay_length),
        "width": float(bay_width),
        "s_m": float(track.cum_arc_lengths[int(idx) % len(track.centerline)]),
    }


def _build_dashed_segments_mask(
    track: RaceTrack,
    solid_windows_s: Sequence[Tuple[float, float]],
    max_curve_for_dashed: float = 0.12,
) -> List[bool]:
    """Marks straight, non-intersection segments as dashed (overtaking legal) and curves/hazards solid."""
    n = len(track.centerline)
    total_len = max(1e-6, float(track.total_track_length))
    mask: List[bool] = []
    for i in range(n):
        if float(track.curvatures[i]) >= max_curve_for_dashed:
            mask.append(False)
            continue
        s_i = float(track.cum_arc_lengths[i])
        in_solid = any(_arc_distance(s_i, s_center, total_len) <= half_span for s_center, half_span in solid_windows_s)
        mask.append(not in_solid)
    return mask


def _extract_stop_line_points(item: Any, track: Optional[RaceTrack] = None) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    if isinstance(item, dict):
        if "p1" in item and "p2" in item:
            p1, p2 = item["p1"], item["p2"]
            return ((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])))
        if "segments" in item and item["segments"]:
            p1, p2 = item["segments"][0]
            return ((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])))
        if "x" in item and "y" in item:
            x, y = float(item["x"]), float(item["y"])
            h = float(item.get("heading", 0.0))
            w = float(item.get("width", 1.0))
            nx, ny = -math.sin(h), math.cos(h)
            return ((x - nx * 0.5 * w, y - ny * 0.5 * w), (x + nx * 0.5 * w, y + ny * 0.5 * w))
        return None
    if isinstance(item, (int, np.integer)) and track is not None and len(track.centerline) >= 2:
        return _make_right_lane_stop_line(track, int(item))
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        p1, p2 = item[0], item[1]
        if isinstance(p1, (list, tuple, np.ndarray)) and isinstance(p2, (list, tuple, np.ndarray)):
            return ((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])))
    return None


class DomainRandomizer:
    """Deterministic sim-to-real perturbation engine seeded via ``np.random.default_rng``."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def apply(
        self,
        track: RaceTrack,
        obstacles: Sequence[Obstacle],
        realism: RealismConfig,
        spawn_pose: Tuple[float, float, float] = DEFAULT_SPAWN_POSE,
    ) -> Dict[str, Any]:
        """
        Applies deterministic perturbations to obstacles, dynamic agents, tire grip,
        camera pitch, and lighting preset. Returns a summary dictionary.
        """
        total_len = max(1e-6, float(track.total_track_length))
        half_lane = float(getattr(track, "lane_width_m", 2.4)) * 0.5
        spawn_x, spawn_y = float(spawn_pose[0]), float(spawn_pose[1])

        jittered_obstacles = 0
        speed_jittered_rivals = 0
        pedestrian_phases: List[float] = []
        traffic_light_phases: List[float] = []

        # Track crosswalk shifts so paired ground zones move consistently with zebra markings
        crosswalk_deltas: List[Tuple[float, float, float, float]] = []

        for obs in obstacles:
            idx = _closest_idx_unweighted(track, obs.x, obs.y)
            tx, ty = float(track.tangents[idx][0]), float(track.tangents[idx][1])
            norm = math.hypot(tx, ty)
            if norm > 1e-9:
                tx /= norm
                ty /= norm
            else:
                tx, ty = 1.0, 0.0
            lx, ly = -ty, tx

            if obs.cls_id == 0 and obs.is_dynamic:
                # Dynamic opponent speed jitter (+-15%) + longitudinal start jitter
                base_speed = float(obs.meta.get("speed", 2.2))
                speed_scale = float(self.rng.uniform(0.85, 1.15))
                obs.meta["speed"] = round(base_speed * speed_scale, 4)
                speed_jittered_rivals += 1

                lon_j = float(self.rng.uniform(-0.25, 0.25))
                lat_j = float(self.rng.uniform(-0.08, 0.08))
                cand_x = obs.x + lon_j * tx + lat_j * lx
                cand_y = obs.y + lon_j * ty + lat_j * ly
                if math.hypot(cand_x - spawn_x, cand_y - spawn_y) > 1.8:
                    obs.x, obs.y = float(cand_x), float(cand_y)
                jittered_obstacles += 1

            elif obs.cls_id == 3 and obs.is_dynamic:
                # Pedestrian patrol phase offset + slight longitudinal/lateral jitter
                lon_j = float(self.rng.uniform(-0.25, 0.25))
                lat_j = float(self.rng.uniform(-0.08, 0.08))
                origin = obs.meta.get("patrol_origin", (obs.x, obs.y))
                new_ox = float(origin[0]) + lon_j * tx + lat_j * lx
                new_oy = float(origin[1]) + lon_j * ty + lat_j * ly
                obs.meta["patrol_origin"] = (new_ox, new_oy)

                p_dist = abs(float(obs.meta.get("patrol_dist", 1.8)))
                phase_s = float(self.rng.uniform(-0.5 * p_dist, 0.5 * p_dist))
                p_dir = int(self.rng.choice([-1, 1]))
                ux = float(obs.meta.get("patrol_ux", lx))
                uy = float(obs.meta.get("patrol_uy", ly))
                u_norm = math.hypot(ux, uy)
                if u_norm > 1e-9:
                    ux /= u_norm
                    uy /= u_norm
                else:
                    ux, uy = lx, ly
                obs.meta["patrol_dir"] = p_dir
                obs.x = new_ox + phase_s * ux
                obs.y = new_oy + phase_s * uy
                obs.heading = math.atan2(p_dir * uy, p_dir * ux)
                pedestrian_phases.append(round(phase_s, 4))
                jittered_obstacles += 1

            elif obs.cls_id in (11, 14, 15, 16) and obs.is_dynamic:
                # Traffic light cycle phase offset
                period = float(obs.meta.get("cycle_period", 11.8))
                phase_t = float(self.rng.uniform(0.0, period))
                obs.meta["cycle_timer"] = phase_t
                obs.update(0.0, track=track, obstacles=obstacles)
                traffic_light_phases.append(round(phase_t, 4))

            elif obs.cls_id in (0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 13):
                lon_j = float(self.rng.uniform(-0.25, 0.25))
                lat_j = float(self.rng.uniform(-0.08, 0.08))
                if obs.meta.get("parking_frame", False):
                    # Preserve bay clearance along road while allowing subtle lateral jitter
                    lon_j = float(self.rng.uniform(-0.05, 0.05))
                    lat_j = float(self.rng.uniform(-0.04, 0.04))

                dx = lon_j * tx + lat_j * lx
                dy = lon_j * ty + lat_j * ly
                cand_x = obs.x + dx
                cand_y = obs.y + dy

                # Clamp inside track boundaries and away from spawn pose
                cl_x, cl_y = track.centerline[idx]
                lat_new = (cand_x - cl_x) * lx + (cand_y - cl_y) * ly
                max_lat = max(0.25, half_lane - float(obs.radius) - 0.04)
                if abs(lat_new) > max_lat:
                    clamped_lat = math.copysign(max_lat, lat_new)
                    corr = clamped_lat - lat_new
                    cand_x += corr * lx
                    cand_y += corr * ly

                if math.hypot(cand_x - spawn_x, cand_y - spawn_y) > 1.8:
                    old_x, old_y = obs.x, obs.y
                    obs.x, obs.y = float(cand_x), float(cand_y)
                    if obs.cls_id == 13:
                        crosswalk_deltas.append((old_x, old_y, obs.x - old_x, obs.y - old_y))
                    jittered_obstacles += 1

        # Keep track.crosswalk_zones aligned with jittered zebra crossings
        if crosswalk_deltas and getattr(track, "crosswalk_zones", None):
            for zone in track.crosswalk_zones:
                if not isinstance(zone, dict):
                    continue
                zx, zy = float(zone.get("x", 0.0)), float(zone.get("y", 0.0))
                for ox, oy, ddx, ddy in crosswalk_deltas:
                    if math.hypot(zx - ox, zy - oy) <= 1.2:
                        zone["x"] = zx + ddx
                        zone["y"] = zy + ddy
                        s_z, _, _, _ = track.get_progress_s(zone["x"], zone["y"], None)
                        zone["s_m"] = float(s_z % total_len)
                        break

        # Tire grip, camera pitch jitter, and lighting preset
        tire_grip_mu = float(self.rng.uniform(0.72, 0.95))
        camera_pitch_jitter_deg = float(self.rng.uniform(-1.0, 1.0))
        lighting_preset = str(self.rng.choice(LIGHTING_PRESETS))

        realism.tire_grip_mu = tire_grip_mu
        realism.lighting_preset = lighting_preset

        return {
            "seed": self.seed,
            "randomized": True,
            "jittered_obstacles": jittered_obstacles,
            "speed_jittered_rivals": speed_jittered_rivals,
            "pedestrian_phases": pedestrian_phases,
            "traffic_light_phases": traffic_light_phases,
            "tire_grip_mu": round(tire_grip_mu, 4),
            "camera_pitch_jitter_deg": round(camera_pitch_jitter_deg, 4),
            "lighting_preset": lighting_preset,
        }


def _populate_bfmc_smart_city(track: RaceTrack) -> List[Obstacle]:
    """Builds full BFMC Smart City track zones, lane masks, signs, lights, pedestrian, and parking bay."""
    obstacles: List[Obstacle] = []
    oid = 1

    # 1. Highway corridor on bottom straight (idx 6..46)
    hw_entry_idx = 6
    hw_exit_idx = 46
    s_hw_start = float(track.cum_arc_lengths[hw_entry_idx])
    s_hw_end = float(track.cum_arc_lengths[hw_exit_idx])
    track.highway_zones = [
        {
            "s_start": s_hw_start,
            "s_end": s_hw_end,
            "min_speed_mps": 0.40,
            "target_min_speed_mps": 2.0,
            "label": "BFMC Highway Straight",
        }
    ]
    hx1, hy1, hh1, _, _ = _track_pose_at_index(track, hw_entry_idx, lat_offset_m=-0.92)
    obstacles.append(Obstacle(oid, 8, hx1, hy1, heading=hh1, meta={"zone": "highway_entry"}))
    oid += 1

    hx2, hy2, hh2, _, _ = _track_pose_at_index(track, hw_exit_idx, lat_offset_m=-0.92)
    obstacles.append(Obstacle(oid, 9, hx2, hy2, heading=hh2, meta={"zone": "highway_exit"}))
    oid += 1

    # Moving slower rc_car inside dashed passing zone on bottom straight
    rival_idx = 18
    rx, ry, rh, _, _ = _track_pose_at_index(track, rival_idx, lat_offset_m=-0.52)
    obstacles.append(
        Obstacle(
            oid,
            0,
            rx,
            ry,
            heading=rh,
            is_dynamic=True,
            lane_offset_m=-0.52,
            obey_traffic=True,
            meta={
                "wp_idx": (rival_idx + 2) % len(track.centerline),
                "speed": 1.35,
                "lane_offset_m": -0.52,
                "obey_traffic": True,
                "ai_driven": True,
            },
        )
    )
    oid += 1

    # 2. 3-state Traffic Light (red 4.5s -> green 5.5s -> yellow 1.8s) + Stop Line at East entry (idx 55)
    tl_stop_idx = 55
    tl_sign_idx = 57
    track.stop_lines.append(_make_right_lane_stop_line(track, tl_stop_idx))
    tlx, tly, tlh, _, _ = _track_pose_at_index(track, tl_sign_idx, lat_offset_m=-0.92)
    obstacles.append(
        CompetitionTrafficLight(
            obj_id=oid,
            x=tlx,
            y=tly,
            heading=tlh,
            red_sec=4.5,
            green_sec=5.5,
            yellow_sec=1.8,
            cycle_timer=0.0,
            meta={"zone": "intersection_1"},
        )
    )
    oid += 1

    # 3. Priority + No-Entry branch on North-East approach
    prio_idx = 118
    px, py, ph, _, _ = _track_pose_at_index(track, prio_idx, lat_offset_m=-0.92)
    obstacles.append(Obstacle(oid, 7, px, py, heading=ph))
    oid += 1

    no_entry_idx = 132
    nex, ney, neh, _, _ = _track_pose_at_index(track, no_entry_idx, lat_offset_m=0.86)
    obstacles.append(Obstacle(oid, 10, nex, ney, heading=neh))
    oid += 1
    track.no_entry_zones = [
        {
            "x": round(nex, 4),
            "y": round(ney, 4),
            "radius": 0.44,
            "s_m": float(track.cum_arc_lengths[no_entry_idx]),
            "label": "Restricted Left Branch",
        }
    ]

    # 4. Crosswalk + Zebra Crossing + Perpendicular-Crossing Pedestrian at idx 146
    cw_sign_idx = 140
    cw_idx = 146
    cwx, cwy, cwh, tx_cw, ty_cw = _track_pose_at_index(track, cw_idx, lat_offset_m=0.0)
    cwsx, cwsy, cwsh, _, _ = _track_pose_at_index(track, cw_sign_idx, lat_offset_m=-0.92)
    obstacles.append(Obstacle(oid, 5, cwsx, cwsy, heading=cwsh))
    oid += 1
    obstacles.append(Obstacle(oid, 13, cwx, cwy, heading=cwh))
    oid += 1

    # Perpendicular patrol vector (-ty, tx) orthogonal to road tangent (tx, ty)
    perp_ux, perp_uy = -ty_cw, tx_cw
    obstacles.append(
        Obstacle(
            oid,
            3,
            cwx,
            cwy,
            heading=math.atan2(perp_uy, perp_ux),
            is_dynamic=True,
            meta={
                "patrol_dist": 1.85,
                "patrol_dir": 1,
                "patrol_origin": (cwx, cwy),
                "patrol_ux": float(perp_ux),
                "patrol_uy": float(perp_uy),
                "speed": 0.45,
            },
        )
    )
    oid += 1
    track.crosswalk_zones = [
        {
            "x": round(cwx, 4),
            "y": round(cwy, 4),
            "radius": 0.90,
            "s_m": float(track.cum_arc_lengths[cw_idx]),
            "max_speed_mps": 3.0,
        }
    ]

    # 5. STOP Sign + Ground Stop Bar at idx 192
    stop_line_idx = 192
    stop_sign_idx = 194
    track.stop_lines.append(_make_right_lane_stop_line(track, stop_line_idx))
    ssx, ssy, ssh, _, _ = _track_pose_at_index(track, stop_sign_idx, lat_offset_m=-0.92)
    obstacles.append(Obstacle(oid, 4, ssx, ssy, heading=ssh, meta={"zone": "stop_bar_1"}))
    oid += 1

    # 6. Parallel Parking Bay beside right lane (sign_parking + 2 parked rc_cars framing open bay)
    park_sign_idx = 200
    park_bay_idx = 206
    psx, psy, psh, _, _ = _track_pose_at_index(track, park_sign_idx, lat_offset_m=-0.95)
    obstacles.append(Obstacle(oid, 6, psx, psy, heading=psh))
    oid += 1

    bay_dict = _make_parking_bay(track, park_bay_idx, lat_center=-0.92, bay_length=0.92, bay_width=0.46)
    track.parking_bays.append(bay_dict)

    # Frame open bay with two static parked RC cars along the right shoulder
    s_bay = bay_dict["s_m"]
    parked_rear_idx = _index_for_arc_s(track, s_bay - 0.72)
    parked_front_idx = _index_for_arc_s(track, s_bay + 0.72)
    for p_idx in (parked_rear_idx, parked_front_idx):
        pcx, pcy, pch, _, _ = _track_pose_at_index(track, p_idx, lat_offset_m=-0.94)
        obstacles.append(
            Obstacle(oid, 0, pcx, pcy, heading=pch, is_dynamic=False, meta={"parking_frame": True})
        )
        oid += 1

    # 7. Static box obstacle in dashed passing zone + shoulder traffic cones
    box_idx = 34
    bx, by, bh, _, _ = _track_pose_at_index(track, box_idx, lat_offset_m=-0.52)
    obstacles.append(Obstacle(oid, 1, bx, by, heading=bh))
    oid += 1

    for cone_idx, lat in ((64, -0.82), (168, 0.80), (242, -0.82)):
        kx, ky, kh, _, _ = _track_pose_at_index(track, cone_idx, lat_offset_m=lat)
        obstacles.append(Obstacle(oid, 2, kx, ky, heading=kh))
        oid += 1

    # 8. Dashed segments mask: dashed on straights, solid around curves/intersections/crosswalks/parking
    solid_windows = [
        (float(track.cum_arc_lengths[tl_stop_idx]), 2.6),
        (float(track.cum_arc_lengths[no_entry_idx]), 2.0),
        (float(track.cum_arc_lengths[cw_idx]), 2.6),
        (float(track.cum_arc_lengths[stop_line_idx]), 2.4),
        (s_bay, 2.2),
    ]
    track.dashed_segments_mask = _build_dashed_segments_mask(track, solid_windows)
    return obstacles


def _populate_roboracer_f1tenth(track: RaceTrack) -> List[Obstacle]:
    """Builds high-speed RoboRacer / F1TENTH Europe racing track with dynamic 2.4 m/s rival and apex markers."""
    obstacles: List[Obstacle] = []
    oid = 1

    # Dynamic opponent RC car running at 2.4 m/s on the racing line ahead of spawn
    opp_idx = 22
    ox, oy, oh, _, _ = _track_pose_at_index(track, opp_idx, lat_offset_m=0.0)
    obstacles.append(
        Obstacle(
            oid,
            0,
            ox,
            oy,
            heading=oh,
            is_dynamic=True,
            lane_offset_m=0.0,
            obey_traffic=False,
            meta={
                "wp_idx": (opp_idx + 2) % len(track.centerline),
                "speed": 2.4,
                "lane_offset_m": 0.0,
                "obey_traffic": False,
                "ai_driven": True,
            },
        )
    )
    oid += 1

    # Chicane boxes on straights (left/right alternate) leaving fast clean racing line
    for box_idx, lat in ((38, -0.55), (146, 0.55)):
        bx, by, bh, _, _ = _track_pose_at_index(track, box_idx, lat_offset_m=lat)
        obstacles.append(Obstacle(oid, 1, bx, by, heading=bh))
        oid += 1

    # Apex cones marking corner kerbs
    for cone_idx, lat in ((72, 0.84), (88, 0.84), (104, 0.84), (168, -0.84), (236, 0.84), (252, 0.84)):
        kx, ky, kh, _, _ = _track_pose_at_index(track, cone_idx, lat_offset_m=lat)
        obstacles.append(Obstacle(oid, 2, kx, ky, heading=kh))
        oid += 1

    track.dashed_segments_mask = None
    return obstacles


def _populate_carolo_cup(track: RaceTrack) -> List[Obstacle]:
    """Builds TU Braunschweig Carolo-Cup white-line two-lane urban course."""
    obstacles: List[Obstacle] = []
    oid = 1

    # 1. Lane-blocked obstacles in dashed overtaking zones requiring legal left-lane pass
    for box_idx, lat in ((22, -0.52), (132, -0.52)):
        bx, by, bh, _, _ = _track_pose_at_index(track, box_idx, lat_offset_m=lat)
        obstacles.append(Obstacle(oid, 1, bx, by, heading=bh, meta={"requires_dashed_overtake": True}))
        oid += 1

    # Slower moving urban car in right lane
    rival_idx = 40
    rx, ry, rh, _, _ = _track_pose_at_index(track, rival_idx, lat_offset_m=-0.52)
    obstacles.append(
        Obstacle(
            oid,
            0,
            rx,
            ry,
            heading=rh,
            is_dynamic=True,
            lane_offset_m=-0.52,
            obey_traffic=True,
            meta={
                "wp_idx": (rival_idx + 2) % len(track.centerline),
                "speed": 1.25,
                "lane_offset_m": -0.52,
                "obey_traffic": True,
                "ai_driven": True,
            },
        )
    )
    oid += 1

    # 2. Crosswalk + Zebra Crossing + Perpendicular-Crossing Pedestrian at idx 148
    cw_sign_idx = 142
    cw_idx = 148
    cwx, cwy, cwh, tx_cw, ty_cw = _track_pose_at_index(track, cw_idx, lat_offset_m=0.0)
    cwsx, cwsy, cwsh, _, _ = _track_pose_at_index(track, cw_sign_idx, lat_offset_m=-0.92)
    obstacles.append(Obstacle(oid, 5, cwsx, cwsy, heading=cwsh))
    oid += 1
    obstacles.append(Obstacle(oid, 13, cwx, cwy, heading=cwh))
    oid += 1

    perp_ux, perp_uy = -ty_cw, tx_cw
    obstacles.append(
        Obstacle(
            oid,
            3,
            cwx,
            cwy,
            heading=math.atan2(perp_uy, perp_ux),
            is_dynamic=True,
            meta={
                "patrol_dist": 1.85,
                "patrol_dir": 1,
                "patrol_origin": (cwx, cwy),
                "patrol_ux": float(perp_ux),
                "patrol_uy": float(perp_uy),
                "speed": 0.45,
            },
        )
    )
    oid += 1
    track.crosswalk_zones = [
        {
            "x": round(cwx, 4),
            "y": round(cwy, 4),
            "radius": 0.90,
            "s_m": float(track.cum_arc_lengths[cw_idx]),
            "max_speed_mps": 3.0,
        }
    ]

    # 3. STOP Sign + Ground Stop Bar at idx 192
    stop_line_idx = 192
    stop_sign_idx = 194
    track.stop_lines.append(_make_right_lane_stop_line(track, stop_line_idx))
    ssx, ssy, ssh, _, _ = _track_pose_at_index(track, stop_sign_idx, lat_offset_m=-0.92)
    obstacles.append(Obstacle(oid, 4, ssx, ssy, heading=ssh, meta={"zone": "stop_bar_carolo"}))
    oid += 1

    # 4. Parallel Parking Bay beside right lane (idx 206)
    park_sign_idx = 200
    park_bay_idx = 206
    psx, psy, psh, _, _ = _track_pose_at_index(track, park_sign_idx, lat_offset_m=-0.95)
    obstacles.append(Obstacle(oid, 6, psx, psy, heading=psh))
    oid += 1

    bay_dict = _make_parking_bay(track, park_bay_idx, lat_center=-0.92, bay_length=0.92, bay_width=0.46)
    track.parking_bays.append(bay_dict)

    s_bay = bay_dict["s_m"]
    for p_idx in (_index_for_arc_s(track, s_bay - 0.72), _index_for_arc_s(track, s_bay + 0.72)):
        pcx, pcy, pch, _, _ = _track_pose_at_index(track, p_idx, lat_offset_m=-0.94)
        obstacles.append(
            Obstacle(oid, 0, pcx, pcy, heading=pch, is_dynamic=False, meta={"parking_frame": True})
        )
        oid += 1

    solid_windows = [
        (float(track.cum_arc_lengths[cw_idx]), 2.6),
        (float(track.cum_arc_lengths[stop_line_idx]), 2.4),
        (s_bay, 2.2),
    ]
    track.dashed_segments_mask = _build_dashed_segments_mask(track, solid_windows)
    return obstacles


_PROFILE_BUILDERS = {
    "bfmc_smart_city": _populate_bfmc_smart_city,
    "roboracer_f1tenth": _populate_roboracer_f1tenth,
    "carolo_cup": _populate_carolo_cup,
}


class CompetitionReferee:
    """
    Authoritative rule referee tracking laps, split times, collisions, flags,
    STOP signs, traffic lights, crosswalks, pedestrians, right-lane adherence,
    wrong-way driving, parking dwell, score, and final grading.
    """

    def __init__(
        self,
        profile: Union[CompetitionProfile, str],
        track: RaceTrack,
        obstacles: Optional[Sequence[Obstacle]] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        if isinstance(profile, str):
            if profile not in COMPETITION_PROFILES:
                valid = ", ".join(sorted(COMPETITION_PROFILES))
                raise ValueError(f"Unknown competition profile '{profile}'. Valid: {valid}")
            self.profile = COMPETITION_PROFILES[profile]
        else:
            self.profile = profile

        self.track = track
        self.cfg = cfg if cfg is not None else load_config()
        comp_cfg = self.cfg.get("competition", {}) or {}

        self.stop_speed_thresh_mps = float(
            getattr(self.profile, "stop_speed_thresh_mps", comp_cfg.get("stop_line_speed_thresh_mps", 0.15))
        )
        self.stop_hold_required_sec = float(
            getattr(self.profile, "stop_hold_required_sec", comp_cfg.get("stop_hold_required_sec", 3.0))
        )
        self.max_flags_dq = int(getattr(self.profile, "max_flags_dq", comp_cfg.get("max_flags_dq", 3)))
        self.graze_threshold_m = float(
            getattr(self.profile, "graze_threshold_m", comp_cfg.get("graze_threshold_m", 0.05))
        )
        self.highway_min_speed_mps = float(
            getattr(self.profile, "highway_min_speed_mps", comp_cfg.get("highway_min_speed_mps", 0.40))
        )
        self.crosswalk_max_speed_mps = float(getattr(self.profile, "crosswalk_max_speed_mps", 3.0))

        self.reset(obstacles=obstacles)

    def reset(self, obstacles: Optional[Sequence[Obstacle]] = None) -> None:
        self.sim_time: float = 0.0
        self.step_count: int = 0
        self.distance_m: float = 0.0
        self.max_speed_mps: float = 0.0

        self.score: float = 100.0
        self.flags: int = 0
        self.disqualified: bool = False
        self._dq_logged: bool = False

        # Ordered 4-sector lap counter & split timing
        self.laps_completed: int = 0
        self.sectors_visited: set[int] = set()
        self._prev_sector: Optional[int] = None
        self._sector_enter_time: float = 0.0
        self._lap_start_time: float = 0.0
        self._current_lap_sector_times: Dict[int, float] = {}
        self.sector_times: List[float] = []
        self.lap_sector_history: List[List[float]] = []
        self.lap_times: List[float] = []
        self.best_lap_sec: Optional[float] = None
        self.split_times: List[float] = []

        # 3-sector split timing (for RoboRacer telemetry)
        self._prev_third: Optional[int] = None
        self._third_enter_time: float = 0.0
        self._current_third_times: Dict[int, float] = {}
        self.three_sector_times: List[float] = []

        # Edge-detection baselines for vehicle counters
        self._prev_wall_graze_count: int = 0
        self._prev_wall_crash_count: int = 0
        self._prev_obs_collision_count: int = 0
        self._prev_collided_obstacles: set[Any] = set()

        # Summary counters
        self.wall_grazes: int = 0
        self.wall_crashes: int = 0
        self.obstacle_collisions: int = 0
        self.stop_sign_compliant_count: int = 0
        self.stop_sign_violation_count: int = 0
        self.red_light_compliant_count: int = 0
        self.red_light_violation_count: int = 0
        self.pedestrian_yield_violation_count: int = 0
        self.wrong_way_violation_count: int = 0
        self.no_entry_violation_count: int = 0
        self.crosswalk_speed_violation_count: int = 0
        self.parking_completed_count: int = 0

        self.violation_counts: Dict[str, int] = {}
        self.compliance_counts: Dict[str, int] = {}

        # Wrong-way & cooldown timers
        self._wrong_way_timer: float = 0.0
        self._wrong_way_cooldown: float = 0.0
        self._ped_yield_cooldown: Dict[Any, float] = {}
        self._no_entry_cooldown: float = 0.0
        self._crosswalk_speed_cooldown: float = 0.0
        self._solid_line_cooldown: float = 0.0
        self._highway_stall_timer: float = 0.0
        self._highway_stall_cooldown: float = 0.0
        self._highway_in_zone: bool = False
        self._highway_speed_samples: List[float] = []

        # Right-lane adherence
        self._right_lane_samples: int = 0
        self._total_lane_samples: int = 0

        # Events ring buffer & full log
        self.recent_events: deque[Dict[str, Any]] = deque(maxlen=8)
        self.event_log: List[Dict[str, Any]] = []

        # Zone geometry & per-zone pass state
        self._stop_zones: List[Dict[str, Any]] = []
        self._traffic_light_zones: List[Dict[str, Any]] = []
        self._parking_states: List[Dict[str, Any]] = []
        self._index_zones(self.track, obstacles or ())

    def _index_zones(self, track: RaceTrack, obstacles: Sequence[Obstacle]) -> None:
        total_len = max(1e-6, float(track.total_track_length))
        obs_list = list(obstacles or ())

        traffic_lights = [o for o in obs_list if o.cls_id in (11, 14, 15, 16)]
        stop_signs = [o for o in obs_list if o.cls_id == 4]
        paired_lights: set[int] = set()
        paired_stops: set[int] = set()

        for raw_line in getattr(track, "stop_lines", None) or ():
            pts = _extract_stop_line_points(raw_line, track)
            if pts is None:
                continue
            (x1, y1), (x2, y2) = pts
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            s_line, _, _, idx_line = track.get_progress_s(mx, my, None)
            tx, ty = float(track.tangents[idx_line][0]), float(track.tangents[idx_line][1])
            norm = math.hypot(tx, ty)
            if norm > 1e-9:
                tx /= norm
                ty /= norm
            else:
                tx, ty = 1.0, 0.0

            # Pair nearest traffic light within 2.6m if any
            best_tl_idx = None
            best_tl_d = 2.6
            for i_tl, tl in enumerate(traffic_lights):
                d = math.hypot(tl.x - mx, tl.y - my)
                if d <= best_tl_d:
                    best_tl_d = d
                    best_tl_idx = i_tl

            if best_tl_idx is not None:
                paired_lights.add(best_tl_idx)
                self._traffic_light_zones.append(
                    {
                        "light_obs": traffic_lights[best_tl_idx],
                        "s_line": float(s_line),
                        "mx": mx,
                        "my": my,
                        "prev_ds": None,
                        "waited_on_red": False,
                        "acted": False,
                    }
                )
                continue

            # Pair nearest STOP sign within 2.6m
            best_ss_idx = None
            best_ss_d = 2.6
            for i_ss, ss in enumerate(stop_signs):
                d = math.hypot(ss.x - mx, ss.y - my)
                if d <= best_ss_d:
                    best_ss_d = d
                    best_ss_idx = i_ss
            if best_ss_idx is not None:
                paired_stops.add(best_ss_idx)

            self._stop_zones.append(
                {
                    "s_line": float(s_line),
                    "mx": mx,
                    "my": my,
                    "zx": mx - 0.60 * tx,
                    "zy": my - 0.60 * ty,
                    "tx": tx,
                    "ty": ty,
                    "entered": False,
                    "min_speed": float("inf"),
                    "hold_sec": 0.0,
                    "awarded": False,
                    "violated": False,
                }
            )

        # Fallback: unpaired traffic lights synthesize a stop line 0.45m upstream
        for i_tl, tl in enumerate(traffic_lights):
            if i_tl in paired_lights:
                continue
            s_tl, _, _, _ = track.get_progress_s(tl.x, tl.y, None)
            s_line = (s_tl - 0.45) % total_len
            idx_line = _index_for_arc_s(track, s_line)
            mx, my, _, _, _ = _track_pose_at_index(track, idx_line, lat_offset_m=-0.45)
            self._traffic_light_zones.append(
                {
                    "light_obs": tl,
                    "s_line": float(s_line),
                    "mx": mx,
                    "my": my,
                    "prev_ds": None,
                    "waited_on_red": False,
                    "acted": False,
                }
            )

        # Fallback: unpaired sign_stop obstacles synthesize a stop line 0.40m upstream
        for i_ss, ss in enumerate(stop_signs):
            if i_ss in paired_stops:
                continue
            s_ss, _, _, _ = track.get_progress_s(ss.x, ss.y, None)
            s_line = (s_ss - 0.40) % total_len
            idx_line = _index_for_arc_s(track, s_line)
            mx, my, _, tx, ty = _track_pose_at_index(track, idx_line, lat_offset_m=-0.45)
            self._stop_zones.append(
                {
                    "s_line": float(s_line),
                    "mx": mx,
                    "my": my,
                    "zx": mx - 0.60 * tx,
                    "zy": my - 0.60 * ty,
                    "tx": tx,
                    "ty": ty,
                    "entered": False,
                    "min_speed": float("inf"),
                    "hold_sec": 0.0,
                    "awarded": False,
                    "violated": False,
                }
            )

        # Parking bays
        for bay in getattr(track, "parking_bays", None) or ():
            if isinstance(bay, dict) and "x" in bay and "y" in bay:
                self._parking_states.append(
                    {
                        "x": float(bay["x"]),
                        "y": float(bay["y"]),
                        "heading": float(bay.get("heading", 0.0)),
                        "length": float(bay.get("length", 0.92)),
                        "width": float(bay.get("width", 0.46)),
                        "dwell_sec": 0.0,
                        "completed": False,
                    }
                )
            elif isinstance(bay, dict) and "corners" in bay and len(bay["corners"]) >= 3:
                pts = bay["corners"]
                cx = sum(float(p[0]) for p in pts) / len(pts)
                cy = sum(float(p[1]) for p in pts) / len(pts)
                dx = float(pts[1][0]) - float(pts[0][0])
                dy = float(pts[1][1]) - float(pts[0][1])
                self._parking_states.append(
                    {
                        "x": cx,
                        "y": cy,
                        "heading": math.atan2(dy, dx),
                        "length": max(0.6, math.hypot(dx, dy)),
                        "width": 0.50,
                        "dwell_sec": 0.0,
                        "completed": False,
                    }
                )

    @property
    def grade(self) -> str:
        return self._compute_grade(self.score, self.disqualified)

    @property
    def right_lane_adherence_pct(self) -> float:
        if self._total_lane_samples <= 0:
            return 100.0
        return 100.0 * (self._right_lane_samples / float(self._total_lane_samples))

    @staticmethod
    def _compute_grade(score: float, disqualified: bool) -> str:
        if disqualified:
            return "F"
        if score >= 115.0:
            return "A+"
        if score >= 95.0:
            return "A"
        if score >= 80.0:
            return "B"
        if score >= 65.0:
            return "C"
        if score >= 50.0:
            return "D"
        return "F"

    def _record_event(
        self,
        event_type: str,
        delta_pts: float,
        message: str,
        is_violation: bool = False,
        is_compliance: bool = False,
        step_events: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.score = max(0.0, min(150.0, self.score + float(delta_pts)))
        if is_violation:
            self.violation_counts[event_type] = self.violation_counts.get(event_type, 0) + 1
        if is_compliance:
            self.compliance_counts[event_type] = self.compliance_counts.get(event_type, 0) + 1
        evt = {
            "t_sec": round(self.sim_time, 3),
            "type": event_type,
            "delta_pts": round(float(delta_pts), 2),
            "score_after": round(self.score, 2),
            "message": message,
        }
        self.recent_events.append(evt)
        self.event_log.append(evt)
        if step_events is not None:
            step_events.append(evt)

    def _add_flag(self, reason: str, step_events: List[Dict[str, Any]]) -> None:
        self.flags += 1
        if self.flags >= self.max_flags_dq and not self.disqualified:
            self.disqualified = True
            if not self._dq_logged:
                self._dq_logged = True
                self._record_event(
                    "DISQUALIFIED",
                    0.0,
                    f"Disqualified after {self.flags}/{self.max_flags_dq} flags ({reason})",
                    step_events=step_events,
                )

    def _track_pose_and_alignment(
        self,
        vehicle: AckermannVehicle,
        track: RaceTrack,
    ) -> Tuple[float, float, float, int]:
        """
        Queries ``track.get_progress_s(vehicle.x, vehicle.y, vehicle.heading)`` and recovers
        geometric track progress if heading-biased closest index jumped across the track oval.
        """
        s_m, lat_err_m, heading_alignment, idx = track.get_progress_s(
            vehicle.x, vehicle.y, vehicle.heading
        )
        half_w = float(getattr(track, "track_width", getattr(track, "lane_width_m", 2.4)))
        if abs(lat_err_m) > half_w and hasattr(track, "cl_arr") and hasattr(track, "tangents"):
            idx_geo = _closest_idx_unweighted(track, vehicle.x, vehicle.y)
            p0 = track.centerline[idx_geo]
            p1 = track.centerline[(idx_geo + 1) % len(track.centerline)]
            sdx, sdy = p1[0] - p0[0], p1[1] - p0[1]
            slen = math.hypot(sdx, sdy) + 1e-6
            proj = max(0.0, min(slen, ((vehicle.x - p0[0]) * sdx + (vehicle.y - p0[1]) * sdy) / slen))
            total_len = max(1e-6, float(track.total_track_length))
            s_geo = (float(track.cum_arc_lengths[idx_geo]) + proj) % total_len
            nx, ny = -sdy / slen, sdx / slen
            lat_geo = float((vehicle.x - p0[0]) * nx + (vehicle.y - p0[1]) * ny)
            if abs(lat_geo) < abs(lat_err_m):
                tx, ty = float(track.tangents[idx_geo][0]), float(track.tangents[idx_geo][1])
                h_align_geo = float(math.cos(vehicle.heading) * tx + math.sin(vehicle.heading) * ty)
                return s_geo, lat_geo, h_align_geo, idx_geo
        return float(s_m), float(lat_err_m), float(heading_alignment), int(idx)

    def _update_sectors_and_laps(
        self,
        s_m: float,
        total_len: float,
        step_events: List[Dict[str, Any]],
    ) -> int:
        # 4-sector lap counter: [0..L/4, L/4..L/2, L/2..3L/4, 3L/4..L]
        curr_sector = min(3, max(0, int((s_m / total_len) * 4.0)))
        if self._prev_sector is None:
            self._prev_sector = curr_sector
            self.sectors_visited.add(curr_sector)
            self._sector_enter_time = 0.0
            self._lap_start_time = 0.0
        elif curr_sector != self._prev_sector:
            if curr_sector == (self._prev_sector + 1) % 4:
                sec_dur = round(max(0.0, self.sim_time - self._sector_enter_time), 4)
                self._current_lap_sector_times[self._prev_sector] = sec_dur
                self.sector_times = [
                    self._current_lap_sector_times[k]
                    for k in sorted(self._current_lap_sector_times)
                ]
                if self._prev_sector in (0, 1, 2):
                    split_elapsed = round(max(0.0, self.sim_time - self._lap_start_time), 4)
                    if len(self.split_times) <= self._prev_sector:
                        self.split_times.append(split_elapsed)
                    else:
                        self.split_times[self._prev_sector] = split_elapsed

                if (
                    self._prev_sector == 3
                    and curr_sector == 0
                    and self.sectors_visited == {0, 1, 2, 3}
                ):
                    lap_dur = round(max(0.0, self.sim_time - self._lap_start_time), 4)
                    self.laps_completed += 1
                    self.lap_times.append(lap_dur)
                    self.best_lap_sec = min(self.lap_times)
                    full_splits = [self._current_lap_sector_times.get(k, 0.0) for k in range(4)]
                    self.lap_sector_history.append(full_splits)
                    self.sector_times = list(full_splits)
                    self._current_lap_sector_times.clear()
                    self._lap_start_time = self.sim_time
                    self.sectors_visited = {0}
                    self._record_event(
                        "LAP_COMPLETED",
                        0.0,
                        f"Lap {self.laps_completed} completed in {lap_dur:.2f}s",
                        step_events=step_events,
                    )
                else:
                    self.sectors_visited.add(curr_sector)
                self._sector_enter_time = self.sim_time
            elif curr_sector == (self._prev_sector - 1) % 4:
                # Reverse crossing across sector boundary: strip backward sector credit
                self.sectors_visited.discard(self._prev_sector)
                self._sector_enter_time = self.sim_time
            else:
                # Non-adjacent jump: reset partial sector state safely
                self.sectors_visited = {curr_sector}
                self._current_lap_sector_times.clear()
                self._sector_enter_time = self.sim_time
            self._prev_sector = curr_sector

        # 3-sector split telemetry [0..L/3, L/3..2L/3, 2L/3..L]
        curr_third = min(2, max(0, int((s_m / total_len) * 3.0)))
        if self._prev_third is None:
            self._prev_third = curr_third
            self._third_enter_time = 0.0
        elif curr_third != self._prev_third:
            if curr_third == (self._prev_third + 1) % 3:
                dur = round(max(0.0, self.sim_time - self._third_enter_time), 4)
                self._current_third_times[self._prev_third] = dur
                self.three_sector_times = [
                    self._current_third_times[k]
                    for k in sorted(self._current_third_times)
                ]
                if self._prev_third == 2 and curr_third == 0:
                    self._current_third_times.clear()
            self._third_enter_time = self.sim_time
            self._prev_third = curr_third

        return curr_sector

    def _update_wrong_way(
        self,
        dt: float,
        vehicle: AckermannVehicle,
        heading_alignment: float,
        step_events: List[Dict[str, Any]],
        controller_telemetry: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._wrong_way_cooldown > 0.0:
            self._wrong_way_cooldown = max(0.0, self._wrong_way_cooldown - dt)

        speed = float(vehicle.speed)
        vel_alignment = heading_alignment * (1.0 if speed >= 0.0 else -1.0)

        telem_exempt = False
        if isinstance(controller_telemetry, dict):
            if bool(controller_telemetry.get("parking_active", False)) or bool(
                controller_telemetry.get("recovery_active", False)
            ):
                telem_exempt = True
            else:
                status_txt = str(controller_telemetry.get("status", "") or "").upper()
                rule_txt = str(controller_telemetry.get("active_sign_rule", "") or "").upper()
                if any(tok in status_txt for tok in ("PARK", "RECOVER", "GERI")) or "PARK" in rule_txt:
                    telem_exempt = True

        # Exempt low-speed reverse maneuvers (parallel parking / brief wall recovery)
        is_exempt_reverse = (speed < 0.0) and (abs(speed) <= 1.45 or telem_exempt)

        if (not is_exempt_reverse) and vel_alignment < -0.35 and abs(speed) > 0.3:
            self._wrong_way_timer += dt
            if self._wrong_way_timer > (1.0 + 1e-6) and self._wrong_way_cooldown <= 1e-6:
                self.wrong_way_violation_count += 1
                self._wrong_way_cooldown = 3.0
                self._record_event(
                    "WRONG_WAY_VIOLATION",
                    -15.0,
                    f"Driving wrong way (align={vel_alignment:.2f}, v={speed:.2f} m/s)",
                    is_violation=True,
                    step_events=step_events,
                )
        else:
            self._wrong_way_timer = 0.0

    def _update_collisions_and_flags(
        self,
        vehicle: AckermannVehicle,
        obstacles: Sequence[Obstacle],
        step_events: List[Dict[str, Any]],
    ) -> None:
        # 1. Wall graze vs wall crash rising edges
        graze_now = int(getattr(vehicle, "wall_graze_count", 0))
        if graze_now < self._prev_wall_graze_count:
            self._prev_wall_graze_count = graze_now
        elif graze_now > self._prev_wall_graze_count:
            delta_g = graze_now - self._prev_wall_graze_count
            self._prev_wall_graze_count = graze_now
            for _ in range(delta_g):
                self.wall_grazes += 1
                self._record_event(
                    "WALL_GRAZE",
                    -2.0,
                    f"Wall graze (<{self.graze_threshold_m:.2f}m)",
                    is_violation=True,
                    step_events=step_events,
                )

        crash_now = int(getattr(vehicle, "wall_crash_count", 0))
        if crash_now < self._prev_wall_crash_count:
            self._prev_wall_crash_count = crash_now
        elif crash_now > self._prev_wall_crash_count:
            delta_c = crash_now - self._prev_wall_crash_count
            self._prev_wall_crash_count = crash_now
            for _ in range(delta_c):
                self.wall_crashes += 1
                self._record_event(
                    "WALL_CRASH",
                    -10.0,
                    "Hard wall crash (+1 flag)",
                    is_violation=True,
                    step_events=step_events,
                )
                self._add_flag("wall crash", step_events)

        # 2. Obstacle collisions (pedestrian, rc_car, cone/box)
        obs_by_key: Dict[Any, Obstacle] = {}
        for obs in obstacles or ():
            key = obs.obj_id if getattr(obs, "obj_id", None) is not None else id(obs)
            obs_by_key[key] = obs
            obs_by_key[id(obs)] = obs

        curr_contacts = set(getattr(vehicle, "collided_obstacles", set()) or set())
        new_contacts = curr_contacts - self._prev_collided_obstacles
        self._prev_collided_obstacles = curr_contacts

        obs_count_now = int(getattr(vehicle, "obstacle_collision_count", 0))
        if obs_count_now < self._prev_obs_collision_count:
            self._prev_obs_collision_count = obs_count_now
        delta_obs = max(0, obs_count_now - self._prev_obs_collision_count)
        self._prev_obs_collision_count = obs_count_now

        hit_classes: List[int] = []
        for key in new_contacts:
            obs = obs_by_key.get(key)
            if obs is not None:
                hit_classes.append(int(obs.cls_id))
        while len(hit_classes) < delta_obs:
            fallback_cls = getattr(vehicle, "last_obstacle_hit_cls", None)
            hit_classes.append(1 if fallback_cls is None else int(fallback_cls))

        for cid in hit_classes:
            self.obstacle_collisions += 1
            if cid == 3:
                self._record_event(
                    "PEDESTRIAN_COLLISION",
                    -25.0,
                    "Collision with pedestrian (+1 flag)",
                    is_violation=True,
                    step_events=step_events,
                )
                self._add_flag("pedestrian collision", step_events)
            elif cid == 0:
                self._record_event(
                    "VEHICLE_COLLISION",
                    -25.0,
                    "Collision with RC vehicle (+1 flag)",
                    is_violation=True,
                    step_events=step_events,
                )
                self._add_flag("vehicle collision", step_events)
            else:
                self._record_event(
                    "OBSTACLE_COLLISION",
                    -10.0,
                    f"Collision with static obstacle (cls={cid})",
                    is_violation=True,
                    step_events=step_events,
                )

    def _update_stop_signs(
        self,
        dt: float,
        vehicle: AckermannVehicle,
        s_m: float,
        total_len: float,
        step_events: List[Dict[str, Any]],
    ) -> None:
        for zone in self._stop_zones:
            ds = _signed_arc_delta(s_m, zone["s_line"], total_len)
            dist_zone = math.hypot(vehicle.x - zone["zx"], vehicle.y - zone["zy"])
            in_zone = dist_zone <= 1.60 or (-1.60 <= ds <= 0.45 and math.hypot(vehicle.x - zone["mx"], vehicle.y - zone["my"]) <= 1.80)

            if in_zone and ds <= 0.65:
                zone["entered"] = True
                zone["min_speed"] = min(zone["min_speed"], abs(vehicle.speed))
                if abs(vehicle.speed) <= self.stop_speed_thresh_mps:
                    zone["hold_sec"] += dt
                    if not zone["awarded"] and zone["hold_sec"] >= (self.stop_hold_required_sec - 0.1):
                        zone["awarded"] = True
                        self.stop_sign_compliant_count += 1
                        self._record_event(
                            "STOP_SIGN_COMPLIANT",
                            +10.0,
                            f"STOP sign hold compliant ({zone['hold_sec']:.2f}s)",
                            is_compliance=True,
                            step_events=step_events,
                        )
            elif zone["entered"] and ds > 0.65:
                if not zone["awarded"] and not zone["violated"]:
                    zone["violated"] = True
                    self.stop_sign_violation_count += 1
                    self._record_event(
                        "STOP_SIGN_VIOLATION",
                        -15.0,
                        f"STOP sign violation (held {zone['hold_sec']:.2f}s / {self.stop_hold_required_sec:.1f}s)",
                        is_violation=True,
                        step_events=step_events,
                    )
                if ds > 2.50:
                    zone["entered"] = False
                    zone["min_speed"] = float("inf")
                    zone["hold_sec"] = 0.0
                    zone["awarded"] = False
                    zone["violated"] = False
            elif ds < -3.0 or ds > 2.50:
                zone["entered"] = False
                zone["min_speed"] = float("inf")
                zone["hold_sec"] = 0.0
                zone["awarded"] = False
                zone["violated"] = False

    def _update_traffic_lights(
        self,
        vehicle: AckermannVehicle,
        s_m: float,
        total_len: float,
        step_events: List[Dict[str, Any]],
    ) -> None:
        for zone in self._traffic_light_zones:
            tl = zone["light_obs"]
            meta = getattr(tl, "meta", {}) or {}
            light_state = str(
                meta.get(
                    "light_state",
                    "red" if tl.cls_id == 14 else ("yellow" if tl.cls_id == 15 else "green"),
                )
            ).lower()

            ds = _signed_arc_delta(s_m, zone["s_line"], total_len)
            prev_ds = zone["prev_ds"]

            if -2.40 <= ds <= 0.35 and light_state == "red" and abs(vehicle.speed) <= 0.25:
                zone["waited_on_red"] = True

            if prev_ds is not None and prev_ds <= 0.0 < ds and (ds - prev_ds) < 4.0:
                if not zone["acted"]:
                    if light_state == "red":
                        zone["acted"] = True
                        self.red_light_violation_count += 1
                        self._record_event(
                            "RED_LIGHT_VIOLATION",
                            -15.0,
                            "Crossed stop line on RED traffic light",
                            is_violation=True,
                            step_events=step_events,
                        )
                    elif light_state == "green" and zone["waited_on_red"]:
                        zone["acted"] = True
                        self.red_light_compliant_count += 1
                        self._record_event(
                            "RED_LIGHT_COMPLIANT",
                            +10.0,
                            "Waited for RED light and proceeded on GREEN",
                            is_compliance=True,
                            step_events=step_events,
                        )

            if ds > 3.0 or ds < -4.0:
                zone["waited_on_red"] = False
                zone["acted"] = False

            zone["prev_ds"] = ds

    def _update_pedestrians(
        self,
        dt: float,
        vehicle: AckermannVehicle,
        obstacles: Sequence[Obstacle],
        step_events: List[Dict[str, Any]],
    ) -> None:
        for key in list(self._ped_yield_cooldown):
            self._ped_yield_cooldown[key] = max(0.0, self._ped_yield_cooldown[key] - dt)

        for obs in obstacles or ():
            if obs.cls_id != 3:
                continue
            key = obs.obj_id if getattr(obs, "obj_id", None) is not None else id(obs)
            dist = math.hypot(vehicle.x - obs.x, vehicle.y - obs.y)
            if dist <= 0.95 and abs(vehicle.speed) > 0.45:
                if self._ped_yield_cooldown.get(key, 0.0) <= 0.0:
                    self.pedestrian_yield_violation_count += 1
                    self._ped_yield_cooldown[key] = 3.0
                    self._record_event(
                        "PEDESTRIAN_YIELD_VIOLATION",
                        -20.0,
                        f"Failed to yield to pedestrian (d={dist:.2f}m, v={vehicle.speed:.2f} m/s)",
                        is_violation=True,
                        step_events=step_events,
                    )

    def _update_zones_and_lanes(
        self,
        dt: float,
        vehicle: AckermannVehicle,
        track: RaceTrack,
        s_m: float,
        lat_err_m: float,
        cl_idx: int,
        step_events: List[Dict[str, Any]],
    ) -> None:
        # 1. No-entry zones
        if self._no_entry_cooldown > 0.0:
            self._no_entry_cooldown = max(0.0, self._no_entry_cooldown - dt)
        for zone in getattr(track, "no_entry_zones", None) or ():
            if isinstance(zone, dict):
                zx, zy, zr = float(zone.get("x", 0.0)), float(zone.get("y", 0.0)), float(zone.get("radius", 0.5))
            elif len(zone) >= 2:
                zx, zy = float(zone[0]), float(zone[1])
                zr = float(zone[2]) if len(zone) >= 3 else 0.5
            else:
                continue
            if math.hypot(vehicle.x - zx, vehicle.y - zy) <= zr and self._no_entry_cooldown <= 0.0:
                self.no_entry_violation_count += 1
                self._no_entry_cooldown = 4.0
                self._record_event(
                    "NO_ENTRY_VIOLATION",
                    -15.0,
                    "Entered NO_ENTRY restricted zone",
                    is_violation=True,
                    step_events=step_events,
                )

        # 2. Crosswalk speed compliance
        if self._crosswalk_speed_cooldown > 0.0:
            self._crosswalk_speed_cooldown = max(0.0, self._crosswalk_speed_cooldown - dt)
        for zone in getattr(track, "crosswalk_zones", None) or ():
            if isinstance(zone, dict):
                zx, zy = float(zone.get("x", 0.0)), float(zone.get("y", 0.0))
                zr = float(zone.get("radius", 0.90))
                max_spd = float(zone.get("max_speed_mps", self.crosswalk_max_speed_mps))
            elif len(zone) >= 2:
                zx, zy = float(zone[0]), float(zone[1])
                zr = float(zone[2]) if len(zone) >= 3 else 0.90
                max_spd = self.crosswalk_max_speed_mps
            else:
                continue
            if math.hypot(vehicle.x - zx, vehicle.y - zy) <= zr:
                if abs(vehicle.speed) > max_spd and self._crosswalk_speed_cooldown <= 0.0:
                    self.crosswalk_speed_violation_count += 1
                    self._crosswalk_speed_cooldown = 4.0
                    self._record_event(
                        "CROSSWALK_SPEED_VIOLATION",
                        -10.0,
                        f"Excessive speed in crosswalk ({abs(vehicle.speed):.2f} > {max_spd:.2f} m/s)",
                        is_violation=True,
                        step_events=step_events,
                    )

        # 3. Highway zones
        if self._highway_stall_cooldown > 0.0:
            self._highway_stall_cooldown = max(0.0, self._highway_stall_cooldown - dt)
        in_highway_now = False
        for hz in getattr(track, "highway_zones", None) or ():
            if isinstance(hz, dict):
                s0 = float(hz.get("s_start", 0.0))
                s1 = float(hz.get("s_end", 0.0))
                if s0 <= s1:
                    inside = s0 <= s_m <= s1
                else:
                    inside = s_m >= s0 or s_m <= s1
                if inside:
                    in_highway_now = True
                    self._highway_speed_samples.append(abs(vehicle.speed))
                    if abs(vehicle.speed) < self.highway_min_speed_mps:
                        self._highway_stall_timer += dt
                        if self._highway_stall_timer > (3.0 + 1e-6) and self._highway_stall_cooldown <= 1e-6:
                            self._highway_stall_cooldown = 5.0
                            self._record_event(
                                "HIGHWAY_MIN_SPEED_VIOLATION",
                                -5.0,
                                f"Highway stall ({abs(vehicle.speed):.2f} < {self.highway_min_speed_mps:.2f} m/s)",
                                is_violation=True,
                                step_events=step_events,
                            )
                    else:
                        self._highway_stall_timer = 0.0
                    break
        if self._highway_in_zone and not in_highway_now and self._highway_speed_samples:
            avg_hw = sum(self._highway_speed_samples) / len(self._highway_speed_samples)
            if avg_hw >= 2.0:
                self._record_event(
                    "HIGHWAY_ZONE_COMPLETED",
                    +5.0,
                    f"Completed highway corridor (avg {avg_hw:.2f} m/s)",
                    is_compliance=True,
                    step_events=step_events,
                )
            self._highway_speed_samples.clear()
            self._highway_stall_timer = 0.0
        self._highway_in_zone = in_highway_now

        # 4. Parking bay dwell (v <= 0.15 m/s inside bay rect for >= 2.0s)
        in_any_bay = False
        for bay in self._parking_states:
            dx = vehicle.x - bay["x"]
            dy = vehicle.y - bay["y"]
            ch, sh = math.cos(bay["heading"]), math.sin(bay["heading"])
            local_fwd = dx * ch + dy * sh
            local_lat = -dx * sh + dy * ch
            inside_bay = (
                abs(local_fwd) <= (0.5 * bay["length"] + 0.12)
                and abs(local_lat) <= (0.5 * bay["width"] + 0.12)
            )
            if inside_bay:
                in_any_bay = True
                if abs(vehicle.speed) <= 0.15:
                    bay["dwell_sec"] += dt
                    if not bay["completed"] and bay["dwell_sec"] >= (2.0 - 1e-6):
                        bay["completed"] = True
                        self.parking_completed_count += 1
                        self._record_event(
                            "PARKING_COMPLETED",
                            +15.0,
                            f"Parallel parking completed ({bay['dwell_sec']:.2f}s dwell)",
                            is_compliance=True,
                            step_events=step_events,
                        )
            else:
                bay["dwell_sec"] = 0.0

        # 5. Right-lane adherence (in two-lane profiles)
        if self._solid_line_cooldown > 0.0:
            self._solid_line_cooldown = max(0.0, self._solid_line_cooldown - dt)
        if self.profile.right_lane_enforced and not in_any_bay and abs(vehicle.speed) > 0.15:
            self._total_lane_samples += 1
            if lat_err_m <= 0.20:
                self._right_lane_samples += 1
            else:
                dashed_mask = getattr(track, "dashed_segments_mask", None)
                if dashed_mask is not None and 0 <= cl_idx < len(dashed_mask):
                    if not bool(dashed_mask[cl_idx]) and lat_err_m > 0.45 and self._solid_line_cooldown <= 0.0:
                        self._solid_line_cooldown = 4.0
                        self._record_event(
                            "SOLID_LINE_CROSSING",
                            -5.0,
                            f"Crossed solid center line into oncoming lane (lat={lat_err_m:+.2f}m)",
                            is_violation=True,
                            step_events=step_events,
                        )

    def step(
        self,
        dt: float,
        vehicle: AckermannVehicle,
        track: RaceTrack,
        obstacles: Optional[Sequence[Obstacle]] = None,
        controller_telemetry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Advances referee evaluation by `dt` seconds and returns updated telemetry/state."""
        dt = max(0.0, float(dt))
        self.sim_time += dt
        self.step_count += 1
        self.distance_m += abs(float(vehicle.speed)) * dt
        self.max_speed_mps = max(self.max_speed_mps, abs(float(vehicle.speed)))

        obs_seq = list(obstacles) if obstacles is not None else []
        total_len = max(1e-6, float(track.total_track_length))
        s_m, lat_err_m, heading_alignment, cl_idx = self._track_pose_and_alignment(vehicle, track)

        step_events: List[Dict[str, Any]] = []
        curr_sector = self._update_sectors_and_laps(s_m, total_len, step_events)
        self._update_wrong_way(
            dt,
            vehicle,
            heading_alignment,
            step_events,
            controller_telemetry=controller_telemetry,
        )
        self._update_collisions_and_flags(vehicle, obs_seq, step_events)
        self._update_stop_signs(dt, vehicle, s_m, total_len, step_events)
        self._update_traffic_lights(vehicle, s_m, total_len, step_events)
        self._update_pedestrians(dt, vehicle, obs_seq, step_events)
        self._update_zones_and_lanes(dt, vehicle, track, s_m, lat_err_m, cl_idx, step_events)

        state = self.get_hud_state()
        state["s_m"] = round(s_m, 3)
        state["lat_err_m"] = round(lat_err_m, 3)
        state["heading_alignment"] = round(heading_alignment, 3)
        state["sector"] = curr_sector
        state["new_events"] = step_events
        if controller_telemetry is not None:
            state["active_sign_rule"] = controller_telemetry.get("active_sign_rule")
        return state

    def get_hud_state(self) -> Dict[str, Any]:
        return {
            "profile": self.profile.name,
            "display_name": self.profile.display_name,
            "sim_time_sec": round(self.sim_time, 3),
            "score": round(self.score, 2),
            "grade": self.grade,
            "laps_completed": self.laps_completed,
            "current_sector": 0 if self._prev_sector is None else int(self._prev_sector),
            "sectors_visited": sorted(self.sectors_visited),
            "sectors_visited_mask": sum(1 << s for s in self.sectors_visited),
            "sector_times": list(self.sector_times),
            "three_sector_times": list(self.three_sector_times),
            "split_times": list(self.split_times),
            "lap_times": list(self.lap_times),
            "best_lap_sec": self.best_lap_sec,
            "flags": self.flags,
            "max_flags_dq": self.max_flags_dq,
            "disqualified": self.disqualified,
            "right_lane_adherence_pct": round(self.right_lane_adherence_pct, 1),
            "wall_grazes": self.wall_grazes,
            "wall_crashes": self.wall_crashes,
            "obstacle_collisions": self.obstacle_collisions,
            "recent_events": list(self.recent_events),
        }

    def get_report(self) -> Dict[str, Any]:
        report = self.get_hud_state()
        report.update(
            {
                "total_steps": self.step_count,
                "distance_m": round(self.distance_m, 2),
                "average_speed_mps": round(self.distance_m / self.sim_time, 3) if self.sim_time > 0.0 else 0.0,
                "max_speed_mps": round(self.max_speed_mps, 3),
                "average_lap_sec": round(sum(self.lap_times) / len(self.lap_times), 4) if self.lap_times else None,
                "lap_sector_history": list(self.lap_sector_history),
                "stop_sign_compliant_count": self.stop_sign_compliant_count,
                "stop_sign_violation_count": self.stop_sign_violation_count,
                "red_light_compliant_count": self.red_light_compliant_count,
                "red_light_violation_count": self.red_light_violation_count,
                "pedestrian_yield_violation_count": self.pedestrian_yield_violation_count,
                "wrong_way_violation_count": self.wrong_way_violation_count,
                "no_entry_violation_count": self.no_entry_violation_count,
                "crosswalk_speed_violation_count": self.crosswalk_speed_violation_count,
                "parking_completed_count": self.parking_completed_count,
                "violation_counts": dict(self.violation_counts),
                "compliance_counts": dict(self.compliance_counts),
                "events": list(self.event_log),
                "white_line_mode": self.profile.white_line_mode,
                "is_two_lane": self.profile.is_two_lane,
                "passed": (not self.disqualified) and (self.score >= 65.0),
            }
        )
        return report


@dataclass
class CompetitionScenario:
    """Bundled competition environment ready for headless simulation, rendering, or interactive driving."""

    profile: CompetitionProfile
    track: RaceTrack
    obstacles: List[Obstacle]
    realism: RealismConfig
    referee: CompetitionReferee
    rng: np.random.Generator
    spawn_pose: Tuple[float, float, float]
    white_line_mode: bool
    seed: int = 42
    randomize: bool = False
    camera_pitch_jitter_deg: float = 0.0
    lighting_preset: str = "daylight_hall"
    randomization_info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile": self.profile,
            "track": self.track,
            "obstacles": self.obstacles,
            "realism": self.realism,
            "referee": self.referee,
            "rng": self.rng,
            "spawn_pose": self.spawn_pose,
            "white_line_mode": self.white_line_mode,
            "seed": self.seed,
            "randomize": self.randomize,
            "camera_pitch_jitter_deg": self.camera_pitch_jitter_deg,
            "lighting_preset": self.lighting_preset,
            "randomization_info": self.randomization_info,
        }

    def keys(self):
        return self.to_dict().keys()

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default) if hasattr(self, key) else default

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)


def build_competition_scenario(
    profile_name: str = "bfmc_smart_city",
    realism_mode: str = "realistic",
    seed: int = 42,
    randomize: bool = False,
    cfg: Optional[Dict[str, Any]] = None,
) -> CompetitionScenario:
    """
    Constructs a complete European 1:10 autonomous competition scenario for the given profile.
    """
    if profile_name not in COMPETITION_PROFILES:
        valid = ", ".join(sorted(COMPETITION_PROFILES))
        raise ValueError(f"Unknown competition profile '{profile_name}'. Valid: {valid}")
    if realism_mode not in ("ideal", "realistic"):
        raise ValueError(f"Unsupported realism_mode '{realism_mode}'. Must be 'ideal' or 'realistic'.")

    resolved_cfg = cfg if cfg is not None else load_config()
    profile = COMPETITION_PROFILES[profile_name]

    track = RaceTrack(
        width_m=profile.track_width_m,
        height_m=profile.track_height_m,
        lane_width_m=profile.lane_width_m,
        is_two_lane=profile.is_two_lane,
        cfg=resolved_cfg,
    )
    obstacles = _PROFILE_BUILDERS[profile.name](track)

    realism = RealismConfig.from_config(resolved_cfg)
    realism.mode = str(realism_mode)
    if not randomize:
        realism.lighting_preset = profile.default_lighting_preset

    camera_pitch_jitter_deg = 0.0
    randomization_info: Dict[str, Any] = {"seed": int(seed), "randomized": False}
    if randomize:
        randomizer = DomainRandomizer(seed=int(seed))
        randomization_info = randomizer.apply(
            track=track,
            obstacles=obstacles,
            realism=realism,
            spawn_pose=profile.spawn_pose,
        )
        camera_pitch_jitter_deg = float(randomization_info.get("camera_pitch_jitter_deg", 0.0))

    referee = CompetitionReferee(
        profile=profile,
        track=track,
        obstacles=obstacles,
        cfg=resolved_cfg,
    )
    rng = np.random.default_rng(int(seed))

    return CompetitionScenario(
        profile=profile,
        track=track,
        obstacles=obstacles,
        realism=realism,
        referee=referee,
        rng=rng,
        spawn_pose=profile.spawn_pose,
        white_line_mode=profile.white_line_mode,
        seed=int(seed),
        randomize=bool(randomize),
        camera_pitch_jitter_deg=camera_pitch_jitter_deg,
        lighting_preset=realism.lighting_preset,
        randomization_info=randomization_info,
    )


__all__ = [
    "COMPETITION_PROFILES",
    "CompetitionProfile",
    "CompetitionReferee",
    "CompetitionScenario",
    "CompetitionTrafficLight",
    "DomainRandomizer",
    "LIGHTING_PRESETS",
    "build_competition_scenario",
]
