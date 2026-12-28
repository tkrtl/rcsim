"""
Isolated Urban Autonomy Arena Brain (BFMC / Carolo-Cup / AutoDRIVE Urban).

Wraps ``CoreRacingBrain`` (14-class YOLO11 + 10-class traffic-sign classifier +
semantic stop/pedestrian/crosswalk/light FSM + BEV lane tracking) with optional
``CityRoadGraph`` / ``LiveCityRouteTracker`` global A* route guidance.
"""

from typing import Any, Dict, Optional

from control_modules.city_router import CityRoadGraph, LiveCityRouteTracker
from core.types import ControlOutput
from core_racing_brain import CoreRacingBrain


class UrbanAutonomyBrain:
    """Urban traffic & semantic autonomy arena wrapping ``CoreRacingBrain``."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        cls_model_path: Optional[str] = None,
        v_max_mps: Optional[float] = None,
        max_lidar_range_m: Optional[float] = None,
        cfg: Optional[Dict[str, Any]] = None,
        skip_warmup: bool = False,
        async_inference: Optional[bool] = None,
        route_tracker: Optional[LiveCityRouteTracker] = None,
    ) -> None:
        self.brain = CoreRacingBrain(
            model_path=model_path,
            cls_model_path=cls_model_path,
            v_max_mps=v_max_mps,
            max_lidar_range_m=max_lidar_range_m,
            cfg=cfg,
            skip_warmup=skip_warmup,
            async_inference=async_inference,
        )
        self.route_tracker: Optional[LiveCityRouteTracker] = route_tracker

    @property
    def detector(self) -> Any:
        return self.brain.detector

    @property
    def last_bev_info(self) -> Any:
        return self.brain.last_bev_info

    def set_city_route(
        self,
        graph: CityRoadGraph,
        start_node: str,
        goal_node: str,
        cost_mode: str = "time",
        spacing_m: float = 0.40,
    ) -> LiveCityRouteTracker:
        """Attach an A* city route tracker to this urban brain."""
        self.route_tracker = LiveCityRouteTracker(
            graph=graph,
            start_node=start_node,
            goal_node=goal_node,
            cost_mode=cost_mode,
            spacing_m=spacing_m,
        )
        return self.route_tracker

    def reset(self) -> None:
        self.brain.reset()

    def close(self) -> None:
        self.brain.close()

    def compute_lidar_camera_control(
        self,
        *args: Any,
        vehicle_pose: Optional[tuple] = None,
        **kwargs: Any,
    ) -> ControlOutput:
        ctrl = self.brain.compute_lidar_camera_control(*args, **kwargs)
        if self.route_tracker is not None and vehicle_pose is not None and len(vehicle_pose) >= 3:
            guidance = self.route_tracker.get_guidance(
                x=float(vehicle_pose[0]),
                y=float(vehicle_pose[1]),
                heading=float(vehicle_pose[2]),
            )
            spd_lim = float(guidance.get("speed_limit_mps", ctrl.target_speed_mps))
            if not ctrl.emergency_brake and not ctrl.in_recovery and ctrl.target_speed_mps > spd_lim:
                ctrl.target_speed_mps = round(spd_lim, 3)
        return ctrl

    def compute_donkey_control(self, *args: Any, **kwargs: Any) -> ControlOutput:
        return self.brain.compute_donkey_control(*args, **kwargs)
