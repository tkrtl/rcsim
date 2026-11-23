import math

import pytest

from competition_env import (
    COMPETITION_PROFILES,
    CompetitionReferee,
    CompetitionTrafficLight,
    DomainRandomizer,
    build_competition_scenario,
)
import headless_eval
from track_and_physics import AIRivalDriver, AckermannVehicle, Obstacle, RaceTrack, RealismConfig


def _place_vehicle_on_centerline(vehicle: AckermannVehicle, track: RaceTrack, idx: int, lat_offset_m: float = 0.0, reverse: bool = False) -> None:
    n = len(track.centerline)
    i = int(idx) % n
    cx, cy = track.centerline[i]
    tx, ty = float(track.tangents[i][0]), float(track.tangents[i][1])
    norm = math.hypot(tx, ty) or 1.0
    tx /= norm
    ty /= norm
    vehicle.x = float(cx) - ty * float(lat_offset_m)
    vehicle.y = float(cy) + tx * float(lat_offset_m)
    heading = math.atan2(ty, tx)
    if reverse:
        heading = math.atan2(-math.sin(heading), -math.cos(heading))
    vehicle.heading = heading


def test_all_three_competition_profiles_build_valid_scenarios():
    for profile_name in ("bfmc_smart_city", "roboracer_f1tenth", "carolo_cup"):
        scenario = build_competition_scenario(profile_name=profile_name, realism_mode="realistic", seed=42)
        assert scenario.profile == COMPETITION_PROFILES[profile_name]
        assert isinstance(scenario.track, RaceTrack)
        assert len(scenario.obstacles) > 0
        assert isinstance(scenario.realism, RealismConfig)
        assert scenario.realism.mode == "realistic"
        assert isinstance(scenario.referee, CompetitionReferee)
        assert len(scenario.spawn_pose) == 3

        if profile_name == "carolo_cup":
            assert scenario.white_line_mode is True
            assert scenario.track.is_two_lane is True
        elif profile_name == "bfmc_smart_city":
            assert scenario.white_line_mode is False
            assert scenario.track.is_two_lane is True
        elif profile_name == "roboracer_f1tenth":
            assert scenario.white_line_mode is False
            assert scenario.track.is_two_lane is False


def test_referee_ordered_four_sector_lap_counter_rejects_reverse_crossing():
    scenario = build_competition_scenario("roboracer_f1tenth", realism_mode="ideal")
    track = scenario.track
    referee = scenario.referee
    vehicle = AckermannVehicle(*scenario.spawn_pose, realism=RealismConfig(mode="ideal"))
    n = len(track.centerline)

    # Start in sector 0, reverse across start line into sector 3, then back into sector 0
    _place_vehicle_on_centerline(vehicle, track, 4)
    vehicle.speed = 1.0
    referee.step(0.02, vehicle, track, scenario.obstacles)

    _place_vehicle_on_centerline(vehicle, track, n - 8)
    referee.step(0.02, vehicle, track, scenario.obstacles)

    _place_vehicle_on_centerline(vehicle, track, 4)
    referee.step(0.02, vehicle, track, scenario.obstacles)
    assert referee.laps_completed == 0

    # Genuine forward progression across all 4 sectors: 0 -> 1 -> 2 -> 3 -> 0
    for frac in (0.05, 0.30, 0.55, 0.80, 0.05):
        idx = int(frac * n) % n
        _place_vehicle_on_centerline(vehicle, track, idx)
        referee.step(0.25, vehicle, track, scenario.obstacles)

    assert referee.laps_completed == 1
    assert len(referee.lap_times) == 1
    assert referee.best_lap_sec == referee.lap_times[0]


def test_referee_wrong_way_violation_after_sustained_reverse_heading():
    scenario = build_competition_scenario("bfmc_smart_city", realism_mode="ideal")
    track = scenario.track
    referee = scenario.referee
    vehicle = AckermannVehicle(*scenario.spawn_pose, realism=RealismConfig(mode="ideal"))

    _place_vehicle_on_centerline(vehicle, track, 20, lat_offset_m=-0.45, reverse=True)
    vehicle.speed = 1.2

    for _ in range(6):  # 1.2s > 1.0s threshold
        referee.step(0.2, vehicle, track, scenario.obstacles)

    assert referee.wrong_way_violation_count == 1
    assert referee.score == pytest.approx(85.0)
    assert any(evt["type"] == "WRONG_WAY_VIOLATION" and evt["delta_pts"] == -15.0 for evt in referee.event_log)


def test_referee_stop_sign_compliance_and_violation():
    # 1. Compliance: hold <= 0.15 m/s for >= 3.0s inside stop zone (+10 pts)
    sc_ok = build_competition_scenario("bfmc_smart_city", realism_mode="ideal")
    v_ok = AckermannVehicle(*sc_ok.spawn_pose, realism=RealismConfig(mode="ideal"))
    _place_vehicle_on_centerline(v_ok, sc_ok.track, 190, lat_offset_m=-0.45)
    v_ok.speed = 0.0

    for _ in range(31):
        sc_ok.referee.step(0.1, v_ok, sc_ok.track, sc_ok.obstacles)

    assert sc_ok.referee.stop_sign_compliant_count == 1
    assert sc_ok.referee.stop_sign_violation_count == 0
    assert sc_ok.referee.score == pytest.approx(110.0)

    # 2. Violation: drive past stop line without stopping (-15 pts)
    sc_bad = build_competition_scenario("bfmc_smart_city", realism_mode="ideal")
    v_bad = AckermannVehicle(*sc_bad.spawn_pose, realism=RealismConfig(mode="ideal"))
    v_bad.speed = 2.0
    for idx in (190, 192, 196):
        _place_vehicle_on_centerline(v_bad, sc_bad.track, idx, lat_offset_m=-0.45)
        sc_bad.referee.step(0.05, v_bad, sc_bad.track, sc_bad.obstacles)

    assert sc_bad.referee.stop_sign_violation_count == 1
    assert sc_bad.referee.score == pytest.approx(85.0)


def test_referee_red_light_violation_and_compliance():
    # 1. Violation: cross stop bar while light is red (-15 pts)
    sc_bad = build_competition_scenario("bfmc_smart_city", realism_mode="ideal")
    v_bad = AckermannVehicle(*sc_bad.spawn_pose, realism=RealismConfig(mode="ideal"))
    v_bad.speed = 2.0
    _place_vehicle_on_centerline(v_bad, sc_bad.track, 53, lat_offset_m=-0.45)
    sc_bad.referee.step(0.02, v_bad, sc_bad.track, sc_bad.obstacles)

    _place_vehicle_on_centerline(v_bad, sc_bad.track, 57, lat_offset_m=-0.45)
    sc_bad.referee.step(0.02, v_bad, sc_bad.track, sc_bad.obstacles)

    assert sc_bad.referee.red_light_violation_count == 1
    assert sc_bad.referee.score == pytest.approx(85.0)

    # 2. Compliance: wait on red, then cross stop bar when light turns green (+10 pts)
    sc_ok = build_competition_scenario("bfmc_smart_city", realism_mode="ideal")
    v_ok = AckermannVehicle(*sc_ok.spawn_pose, realism=RealismConfig(mode="ideal"))
    tl = next(o for o in sc_ok.obstacles if isinstance(o, CompetitionTrafficLight))
    assert tl.meta["light_state"] == "red"

    _place_vehicle_on_centerline(v_ok, sc_ok.track, 53, lat_offset_m=-0.45)
    v_ok.speed = 0.0
    sc_ok.referee.step(0.05, v_ok, sc_ok.track, sc_ok.obstacles)

    tl.meta["cycle_timer"] = 5.0
    tl.update(0.0, sc_ok.track, sc_ok.obstacles)
    assert tl.meta["light_state"] == "green"

    v_ok.speed = 1.5
    _place_vehicle_on_centerline(v_ok, sc_ok.track, 57, lat_offset_m=-0.45)
    sc_ok.referee.step(0.05, v_ok, sc_ok.track, sc_ok.obstacles)

    assert sc_ok.referee.red_light_compliant_count == 1
    assert sc_ok.referee.score == pytest.approx(110.0)


def test_referee_pedestrian_collision_and_yield_violation():
    # 1. Pedestrian yield violation (-20 pts): close approach (<0.95m) above 0.45 m/s
    sc_yield = build_competition_scenario("bfmc_smart_city", realism_mode="ideal")
    ped_y = next(o for o in sc_yield.obstacles if o.cls_id == 3)
    v_yield = AckermannVehicle(x=ped_y.x - 0.60, y=ped_y.y, heading=0.0, realism=RealismConfig(mode="ideal"))
    v_yield.speed = 1.2
    sc_yield.referee.step(0.02, v_yield, sc_yield.track, sc_yield.obstacles)

    assert sc_yield.referee.pedestrian_yield_violation_count == 1
    assert sc_yield.referee.score == pytest.approx(80.0)

    # 2. Pedestrian collision (-25 pts, +1 flag)
    sc_hit = build_competition_scenario("bfmc_smart_city", realism_mode="ideal")
    ped_h = next(o for o in sc_hit.obstacles if o.cls_id == 3)
    v_hit = AckermannVehicle(x=ped_h.x - 0.10, y=ped_h.y, heading=0.0, realism=RealismConfig(mode="ideal"))
    v_hit.speed = 0.3
    v_hit.resolve_obstacle_collision(sc_hit.obstacles)
    sc_hit.referee.step(0.02, v_hit, sc_hit.track, sc_hit.obstacles)

    assert sc_hit.referee.obstacle_collisions == 1
    assert sc_hit.referee.flags == 1
    assert sc_hit.referee.score == pytest.approx(75.0)
    assert any(evt["type"] == "PEDESTRIAN_COLLISION" and evt["delta_pts"] == -25.0 for evt in sc_hit.referee.event_log)


def test_referee_roboracer_three_crash_flag_disqualification():
    scenario = build_competition_scenario("roboracer_f1tenth", realism_mode="ideal")
    track = scenario.track
    referee = scenario.referee
    vehicle = AckermannVehicle(*scenario.spawn_pose, realism=RealismConfig(mode="ideal"))

    for _ in range(3):
        # Hard crash into south wall (penetration >= 0.05m or impact >= 1.5 m/s)
        vehicle.x = 3.5
        vehicle.y = 1.10
        vehicle.heading = -math.pi / 2.0
        vehicle.speed = 3.0
        vehicle.target_speed = 3.0
        vehicle.update(0.02, track)
        referee.step(0.02, vehicle, track, scenario.obstacles)

        # Reset clear of walls before next rising edge
        vehicle.x = 3.5
        vehicle.y = 2.2
        vehicle.heading = 0.0
        vehicle.speed = 0.0
        vehicle.resolve_wall_collision(track)

    assert referee.wall_crashes == 3
    assert referee.flags == 3
    assert referee.disqualified is True
    assert referee.grade == "F"


def test_domain_randomizer_determinism_by_seed():
    sc1 = build_competition_scenario("bfmc_smart_city", realism_mode="realistic", seed=123, randomize=True)
    sc2 = build_competition_scenario("bfmc_smart_city", realism_mode="realistic", seed=123, randomize=True)
    sc3 = build_competition_scenario("bfmc_smart_city", realism_mode="realistic", seed=456, randomize=True)

    assert sc1.randomization_info == sc2.randomization_info
    assert [(round(o.x, 6), round(o.y, 6), o.cls_id) for o in sc1.obstacles] == [
        (round(o.x, 6), round(o.y, 6), o.cls_id) for o in sc2.obstacles
    ]
    assert sc1.realism.tire_grip_mu == sc2.realism.tire_grip_mu
    assert sc1.realism.lighting_preset == sc2.realism.lighting_preset

    # Different seeds produce distinct perturbations
    pos1 = [(round(o.x, 6), round(o.y, 6)) for o in sc1.obstacles]
    pos3 = [(round(o.x, 6), round(o.y, 6)) for o in sc3.obstacles]
    assert pos1 != pos3 or sc1.realism.tire_grip_mu != sc3.realism.tire_grip_mu


@pytest.mark.parametrize("profile_name", ["bfmc_smart_city", "roboracer_f1tenth"])
def test_headless_eval_competition_integration(profile_name):
    report = headless_eval.run_headless_evaluation(
        profile=profile_name,
        realism="realistic",
        max_seconds=3.0,
    )
    for key in ("competition_score", "grade", "profile", "realism_mode", "flags"):
        assert key in report
    assert report["profile"] == profile_name
    assert report["realism_mode"] == "realistic"


def test_referee_wrong_way_exempts_low_speed_reverse_and_parking():
    scenario = build_competition_scenario("bfmc_smart_city", realism_mode="ideal")
    track = scenario.track
    referee = scenario.referee
    vehicle = AckermannVehicle(*scenario.spawn_pose, realism=RealismConfig(mode="ideal"))

    # Forward-facing car reversing slowly into a parking bay (|v| <= 1.45 m/s) -> exempt
    _place_vehicle_on_centerline(vehicle, track, 20, lat_offset_m=-0.45, reverse=False)
    vehicle.speed = -0.95
    for _ in range(8):  # 1.6s > 1.0s threshold
        referee.step(0.2, vehicle, track, scenario.obstacles)
    assert referee.wrong_way_violation_count == 0

    # Active parking telemetry exempts even faster reverse
    vehicle.speed = -1.8
    for _ in range(8):
        referee.step(0.2, vehicle, track, scenario.obstacles, controller_telemetry={"parking_active": True})
    assert referee.wrong_way_violation_count == 0


def test_ai_driven_rival_rc_car_avoids_obstacles_and_senses_ego():
    track = RaceTrack(is_two_lane=True)

    # 1. Static box obstacle directly ahead on bottom straight -> AIRivalDriver initializes & avoids collision-free
    rival = Obstacle(
        1,
        0,
        5.0,
        1.75,
        heading=0.0,
        is_dynamic=True,
        lane_offset_m=-0.45,
        obey_traffic=True,
        meta={"ai_driven": True, "speed": 2.4, "obey_traffic": True, "lane_offset_m": -0.45},
    )
    box = Obstacle(2, 1, 8.2, 1.75, heading=0.0, is_dynamic=False)
    obstacles = [rival, box]

    for _ in range(180):  # 3.6s at 50 Hz
        rival.update(0.02, track, obstacles=obstacles, ego_vehicle=None)

    assert isinstance(rival._ai_driver, AIRivalDriver)
    assert rival._ai_driver.vehicle.obstacle_collision_count == 0
    assert rival._ai_driver.vehicle.wall_crash_count == 0
    assert rival.x > box.x + 0.6

    # 2. Red traffic light ahead -> rival yields to stop
    rival_tl = Obstacle(
        10,
        0,
        5.5,
        1.75,
        heading=0.0,
        is_dynamic=True,
        lane_offset_m=-0.45,
        obey_traffic=True,
        meta={"ai_driven": True, "speed": 2.4, "obey_traffic": True, "init_speed": 1.8},
    )
    red_light = Obstacle(11, 14, 7.1, 1.35, heading=0.0, meta={"light_state": "red"})
    for _ in range(50):
        rival_tl.update(0.02, track, obstacles=[rival_tl, red_light])
    assert rival_tl._ai_driver.last_yielding is True
    assert abs(rival_tl._ai_driver.vehicle.speed) <= 0.15

    # 3. Pedestrian ahead -> rival yields cleanly
    rival_ped = Obstacle(
        20,
        0,
        5.5,
        1.75,
        heading=0.0,
        is_dynamic=True,
        lane_offset_m=-0.45,
        obey_traffic=True,
        meta={"ai_driven": True, "speed": 2.4, "obey_traffic": True, "init_speed": 1.6},
    )
    ped = Obstacle(21, 3, 7.0, 1.80, heading=math.pi / 2.0)
    for _ in range(50):
        rival_ped.update(0.02, track, obstacles=[rival_ped, ped])
    assert rival_ped._ai_driver.last_yielding is True
    assert abs(rival_ped._ai_driver.vehicle.speed) <= 0.15

    # 4. Ego vehicle ahead -> rival senses ego via LiDAR & passes without colliding
    rival_ego = Obstacle(
        30,
        0,
        5.0,
        1.75,
        heading=0.0,
        is_dynamic=True,
        lane_offset_m=-0.45,
        obey_traffic=True,
        meta={"ai_driven": True, "speed": 2.4, "obey_traffic": True},
    )
    ego = AckermannVehicle(x=8.2, y=1.75, heading=0.0, realism=RealismConfig(mode="ideal"))
    min_ego_seen = 999.0
    for _ in range(180):
        rival_ego.update(0.02, track, obstacles=[rival_ego], ego_vehicle=ego)
        if rival_ego._ai_driver.last_ego_min_dist is not None:
            min_ego_seen = min(min_ego_seen, rival_ego._ai_driver.last_ego_min_dist)

    assert rival_ego._ai_driver.last_ego_min_dist is not None
    assert min_ego_seen < 3.5
    assert rival_ego._ai_driver.vehicle.obstacle_collision_count == 0
    assert rival_ego.x > ego.x + 0.5
