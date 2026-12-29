"""Control and motion-planning modules for autonomous racing (lazy exports for strict arena isolation)."""

_LAZY_EXPORTS = {
    "AStarRoutePlanner": ("control_modules.city_router", "AStarRoutePlanner"),
    "CityRoadGraph": ("control_modules.city_router", "CityRoadGraph"),
    "LiveCityRouteTracker": ("control_modules.city_router", "LiveCityRouteTracker"),
    "build_bfmc_demo_graph": ("control_modules.city_router", "build_bfmc_demo_graph"),
    "build_bfmc_track_graph": ("control_modules.city_router", "build_bfmc_track_graph"),
    "OnlineFrictionEstimator": ("control_modules.adaptive_friction", "OnlineFrictionEstimator"),
    "RacelineLQRController": ("control_modules.lqr_mpc", "RacelineLQRController"),
    "RacelineMPCCController": ("control_modules.mpcc_controller", "RacelineMPCCController"),
    "SQPMPCCController": ("control_modules.sqp_mpcc_controller", "SQPMPCCController"),
    "FrenetOvertakePlanner": ("control_modules.frenet_overtake", "FrenetOvertakePlanner"),
    "FrenetRivalPredictor": ("control_modules.frenet_rival_predictor", "FrenetRivalPredictor"),
    "GameTheoreticH2HPlanner": ("control_modules.h2h_game_planner", "GameTheoreticH2HPlanner"),
    "CBFSafetyFilter": ("control_modules.cbf_safety_filter", "CBFSafetyFilter"),
    "MinimumTimeRacelineOptimizer": ("control_modules.min_time_raceline", "MinimumTimeRacelineOptimizer"),
    "SectorILCSpeedAdapter": ("control_modules.min_time_raceline", "SectorILCSpeedAdapter"),
    "compute_ggv_speed_profile": ("control_modules.min_time_raceline", "compute_ggv_speed_profile"),
    "DynamicTireLookupTable": ("control_modules.map_controller", "DynamicTireLookupTable"),
    "MAPController": ("control_modules.map_controller", "MAPController"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        module = __import__(mod_name, fromlist=[attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = list(_LAZY_EXPORTS.keys())
