import copy
import math

import numpy as np
import pytest

import config
from sim_to_real_harness import DynamicSlipEstimator, _crossed_start_line
from slam_mapper import (
    OccupancyGridMapper,
    ParticleFilterLocalizer,
    _compute_speed_profile,
    optimize_raceline_and_speed,
    resample_closed_polyline,
)
from track_and_physics import (
    AIRivalDriver,
    AckermannVehicle,
    LiDAR2D,
    Obstacle,
    RaceTrack,
    RealismConfig,
)


def test_ackermann_interpolated_servo_lag_and_friction_ellipse():
    track = RaceTrack()
    # 1. Time-interpolated servo lag at t - servo_latency_sec (half-dt offset: dt=0.02, latency=0.03)
    realism_lag = RealismConfig(
        mode="realistic",
        servo_latency_sec=0.03,
        servo_deadband_deg=0.0,
        tire_grip_mu=0.85,
    )
    car = AckermannVehicle(x=3.5, y=2.2, heading=0.0, cfg=config.load_config(), realism=realism_lag)
    car.max_steer_rate = 100.0  # remove slew limit so steer tracks interpolated buffer directly
    car.speed = 1.0
    car.target_speed = 1.0

    # Step 1 (t=0.02): target=0.20 -> cutoff=-0.01 -> steer=0.0
    car.target_steer = 0.20
    car.update(0.02, track=track)
    assert math.isclose(car.steer, 0.0, abs_tol=1e-9)

    # Step 2 (t=0.04): target=0.40 -> cutoff=0.01 lies halfway between (0.00, 0.0) and (0.02, 0.20) -> 0.10
    car.target_steer = 0.40
    car.update(0.02, track=track)
    assert math.isclose(car.steer, 0.10, abs_tol=1e-6)

    # Step 3 (t=0.06): target=0.40 -> cutoff=0.03 lies halfway between (0.02, 0.20) and (0.04, 0.40) -> 0.30
    car.update(0.02, track=track)
    assert math.isclose(car.steer, 0.30, abs_tol=1e-6)

    # 2. Coupled longitudinal/lateral friction ellipse (F_x and F_y both bounded by mu * g)
    mu = 0.45
    g_limit = mu * 9.81
    realism_slip = RealismConfig(
        mode="realistic",
        tire_grip_mu=mu,
        servo_latency_sec=0.0,
        servo_deadband_deg=0.0,
        esc_lag_sec=0.0,
    )
    car_grip = AckermannVehicle(x=6.0, y=2.2, heading=0.0, cfg=config.load_config(), realism=realism_slip)
    car_grip.speed = 6.0
    car_grip.steer = 0.35
    car_grip.target_steer = 0.35
    car_grip.emergency_brake = True
    car_grip.update(0.02, track=track)

    assert abs(car_grip.long_accel_mps2) <= g_limit + 1e-6
    assert abs(car_grip.lat_accel_mps2) <= g_limit + 1e-6
    assert math.hypot(car_grip.long_accel_mps2, car_grip.lat_accel_mps2) <= g_limit + 1e-6

    # 3. Smooth linear-to-saturated lateral tire grip transition
    lat_accels = []
    for steer_deg in (2.0, 6.0, 12.0, 20.0, 26.0):
        c = AckermannVehicle(x=6.0, y=2.2, heading=0.0, cfg=config.load_config(), realism=realism_slip)
        c.speed = 4.0
        c.target_speed = 4.0
        c.steer = math.radians(steer_deg)
        c.target_steer = math.radians(steer_deg)
        c.update(0.02, track=track)
        lat_accels.append(c.lat_accel_mps2)
    assert all(0.0 < lat_accels[i] < lat_accels[i + 1] < g_limit for i in range(len(lat_accels) - 1))


def test_wall_collision_sin_damping_post_obstacle_projection_and_track_mu():
    track = RaceTrack()

    # 1. Tangent damping uses |sin(theta)| instead of sin^2(theta)
    car = AckermannVehicle(x=11.0, y=1.08, heading=-math.pi / 4.0, cfg=config.load_config())
    car.speed = 2.0
    car.resolve_wall_collision(track)
    expected_speed = 2.0 * math.sin(math.pi / 4.0) * 0.70
    assert math.isclose(car.speed, expected_speed, rel_tol=1e-4)

    # 2. Quick wall projection after resolve_obstacle_collision keeps car inside track walls
    car_obs = AckermannVehicle(x=5.0, y=1.18, heading=0.0, cfg=config.load_config())
    car_obs.speed = 0.5
    car_obs.target_speed = 0.5
    blocker = Obstacle(99, 1, x=5.0, y=1.42)  # pushes car downward toward south wall (y=1.0)
    car_obs.update(0.02, track=track, obstacles=[blocker])
    assert car_obs.y >= 1.0 + car_obs.width * 0.5 - 1e-3

    # 3. RaceTrack.get_closest_centerline_info scales safe_corner_speed by tire_grip_mu * 9.81
    cfg_low = copy.deepcopy(config.load_config())
    cfg_low["realism"]["tire_grip_mu"] = 0.40
    cfg_high = copy.deepcopy(config.load_config())
    cfg_high["realism"]["tire_grip_mu"] = 1.00
    t_low = RaceTrack(cfg=cfg_low)
    t_high = RaceTrack(cfg=cfg_high)
    # Corner region around idx ~ 75
    cx, cy = t_low.centerline[75]
    info_low = t_low.get_closest_centerline_info(cx, cy, lookahead_m=2.5)
    info_high = t_high.get_closest_centerline_info(cx, cy, lookahead_m=2.5)
    expected_ratio = math.sqrt(0.40 / 1.00)
    assert math.isclose(info_low["safe_corner_speed"] / info_high["safe_corner_speed"], expected_ratio, rel_tol=1e-6)


def test_lidar_3_circle_rc_car_capsule_and_ai_rival_ftg_order():
    lidar = LiDAR2D(fov_deg=90.0, num_rays=91, max_range=10.0)
    # Place rival rc_car (0.28m wide, 0.46m long) at (5.0, 0.0) facing +x (heading=0.0)
    rival = Obstacle(1, 0, x=5.0, y=0.0, width=0.28, length=0.46, heading=0.0)

    # Scan from (0.0, 0.19) pointing +x: ray 0 deg passes at y=0.19m (outside 0.14m half-width, inside old 0.23m radius)
    ranges_side, _, _ = lidar.scan(0.0, 0.19, 0.0, [], [rival])
    center_idx = len(ranges_side) // 2
    assert ranges_side[center_idx] == pytest.approx(10.0, abs=1e-3)

    # Scan from (0.0, 0.0) pointing +x: hits front/rear capsule end at 5.0 - 0.23 = 4.77m
    ranges_headon, _, _ = lidar.scan(0.0, 0.0, 0.0, [], [rival])
    assert ranges_headon[center_idx] == pytest.approx(4.77, abs=0.02)

    # Scan from (5.0, 2.0) pointing -y toward car side: hits at 2.0 - 0.14 = 1.86m (0.28m width)
    ranges_broadside, _, _ = lidar.scan(5.0, 2.0, -math.pi / 2.0, [], [rival])
    assert ranges_broadside[center_idx] == pytest.approx(1.86, abs=0.02)

    # AIRivalDriver: Disparity Extender runs BEFORE Safety Bubble (no 0.0 dilation outward)
    track = RaceTrack()
    obs = Obstacle(2, 0, x=3.5, y=2.2, heading=0.0, is_dynamic=True, meta={"ai_driven": True, "speed": 2.0})
    driver = AIRivalDriver(obs, track)
    syn_ranges = np.full(driver.lidar.num_rays, 8.0, dtype=np.float32)
    # Narrow close obstacle right at center ray -> bubble zeros center, must NOT dilate 0.0 across whole front
    c_idx = driver.lidar.num_rays // 2
    syn_ranges[c_idx] = 0.9
    gap_angle, front_clear, _ = driver._compute_ftg_steer(syn_ranges, pp_angle=0.0)
    assert math.isfinite(gap_angle)
    assert front_clear == pytest.approx(0.9, abs=1e-4)
    assert abs(gap_angle) > math.radians(15.0)


def test_general_crossed_start_line_and_slip_estimator_oversteer_and_lag():
    # 1. Arbitrary / rotated start line intersections
    # Vertical (+x forward)
    assert _crossed_start_line((3.4, 2.2), (3.6, 2.2), ((3.5, 1.0), (3.5, 3.4))) is True
    assert _crossed_start_line((3.6, 2.2), (3.4, 2.2), ((3.5, 1.0), (3.5, 3.4))) is False
    # Exact landing then departing does not double-count
    assert _crossed_start_line((3.4, 2.2), (3.5, 2.2), ((3.5, 1.0), (3.5, 3.4))) is True
    assert _crossed_start_line((3.5, 2.2), (3.6, 2.2), ((3.5, 1.0), (3.5, 3.4))) is False

    # Horizontal (+y forward requires segment from right->left, matching RaceTrack inner->outer)
    horiz_line = ((2.0, 5.0), (0.0, 5.0))
    assert _crossed_start_line((1.0, 4.8), (1.0, 5.2), horiz_line) is True
    assert _crossed_start_line((1.0, 5.2), (1.0, 4.8), horiz_line) is False
    assert _crossed_start_line((3.0, 4.8), (3.0, 5.2), horiz_line) is False  # misses segment span

    # 45-deg rotated track segment
    diag_line = ((1.0, -1.0), (-1.0, 1.0))  # forward motion along (+1, +1)
    assert _crossed_start_line((-0.2, -0.2), (0.2, 0.2), diag_line) is True
    assert _crossed_start_line((0.2, 0.2), (-0.2, -0.2), diag_line) is False

    # 2. DynamicSlipEstimator servo-lagged expected yaw rate when dt is supplied
    est_lag = DynamicSlipEstimator(wheelbase_m=0.32, servo_tau_sec=0.04)
    out_t1 = est_lag.update(0.30, 4.0, 1.0, dt=0.02)
    full_kin = (4.0 / 0.32) * math.tan(0.30)
    assert 0.0 < out_t1["expected_yaw_rate_rad_s"] < full_kin

    # 3. Symmetric oversteer countersteer damping when |meas_yaw| > |expected_yaw|
    est_os = DynamicSlipEstimator(wheelbase_m=0.32, servo_tau_sec=0.0)
    speed = 4.0
    cmd = 0.25
    exp_yaw = (speed / 0.32) * math.tan(cmd)
    left_res = est_os.update(cmd, speed, 1.4 * exp_yaw)
    assert left_res["oversteer_detected"] == 1.0
    assert left_res["compensation_gain"] < 1.0
    left_steer = est_os.slip_compensated_steer(cmd, speed, 1.4 * exp_yaw)
    right_steer = est_os.slip_compensated_steer(-cmd, speed, -1.4 * exp_yaw)
    assert 0.0 < left_steer < cmd
    assert math.isclose(left_steer, -right_steer, rel_tol=1e-9)


def test_occupancy_grid_ensure_bounds_and_augmented_mcl_kidnapped_recovery():
    # 1. Dynamic ensure_bounds preserves aligned world cells and increments _version
    mapper = OccupancyGridMapper(resolution_m=0.10, width_m=10.0, height_m=10.0, origin_xy=(0.0, 0.0))
    angles = np.array([0.0], dtype=np.float64)
    ranges = np.array([3.0], dtype=np.float32)
    mapper.update_scan(2.0, 2.0, 0.0, ranges, angles, max_range_m=12.0)
    gx_old, gy_old = mapper.world_to_grid(5.0, 2.0)
    old_val = float(mapper.log_odds[gy_old, gx_old])
    assert old_val > 0.0
    ver_before = mapper.version

    expanded = mapper.ensure_bounds(-4.0, -3.0, 14.0, 12.0, pad_m=1.0)
    assert expanded is True
    assert mapper.version == ver_before + 1
    assert mapper.origin_x <= -5.0 + 1e-9
    assert mapper.origin_y <= -4.0 + 1e-9
    gx_new, gy_new = mapper.world_to_grid(5.0, 2.0)
    assert mapper.log_odds[gy_new, gx_new] == pytest.approx(old_val)
    assert mapper.visited[gy_new, gx_new]

    # 2. Augmented-MCL kidnapped-robot recovery + ignore_sectors + bimodal estimate_pose
    track = RaceTrack()
    lidar = LiDAR2D()
    track_map = OccupancyGridMapper(resolution_m=0.10, width_m=40.0, height_m=40.0, origin_xy=(-5.0, -5.0))
    cl = track.cl_arr
    for i in range(len(cl)):
        px, py = float(cl[i, 0]), float(cl[i, 1])
        hdg = math.atan2(float(track.tangents[i, 1]), float(track.tangents[i, 0]))
        r_scan, _, _ = lidar.scan(px, py, hdg, track, [])
        track_map.update_scan(px, py, hdg, r_scan, lidar.relative_angles, max_range_m=lidar.max_range)

    pf = ParticleFilterLocalizer(track_map, num_particles=300, seed=7)
    # Converge briefly around idx 25
    idx0 = 25
    x0, y0 = float(cl[idx0, 0]), float(cl[idx0, 1])
    h0 = math.atan2(float(track.tangents[idx0, 1]), float(track.tangents[idx0, 0]))
    pf.initialize_around(x0, y0, h0, std_xy=0.20, std_theta=0.08)
    for step in range(4):
        idx = (idx0 + step) % len(cl)
        tx, ty = float(cl[idx, 0]), float(cl[idx, 1])
        th = math.atan2(float(track.tangents[idx, 1]), float(track.tangents[idx, 0]))
        r_s, _, _ = lidar.scan(tx, ty, th, track, [])
        pf.update(r_s, lidar.relative_angles, max_range_m=lidar.max_range, subsample=12)

    # Kidnap robot to opposite side of track (idx 150)
    kidnap_idx = 150
    dt = 0.10
    prev_x, prev_y, prev_h = float(cl[kidnap_idx, 0]), float(cl[kidnap_idx, 1]), math.atan2(
        float(track.tangents[kidnap_idx, 1]), float(track.tangents[kidnap_idx, 0])
    )
    for step in range(1, 26):
        idx = (kidnap_idx + step * 2) % len(cl)
        nx_p, ny_p = float(cl[idx, 0]), float(cl[idx, 1])
        nh_p = math.atan2(float(track.tangents[idx, 1]), float(track.tangents[idx, 0]))
        ds = math.hypot(nx_p - prev_x, ny_p - prev_y)
        dh = (nh_p - prev_h + math.pi) % (2.0 * math.pi) - math.pi
        prev_x, prev_y, prev_h = nx_p, ny_p, nh_p
        pf.predict(v_mps=ds / dt, yaw_rate_rad_s=dh / dt, dt=dt)
        r_k, _, _ = lidar.scan(nx_p, ny_p, nh_p, track, [])
        pf.update(r_k, lidar.relative_angles, max_range_m=lidar.max_range, subsample=12)

    est_x, est_y, _ = pf.estimate_pose()
    assert pf.kidnap_recovery_count >= 1
    assert math.hypot(est_x - prev_x, est_y - prev_y) < 0.75

    # Bimodal cluster selection in estimate_pose()
    pf_bi = ParticleFilterLocalizer(track_map, num_particles=100, seed=1)
    pf_bi.particles[:75] = [10.0, 2.2, 0.0]
    pf_bi.particles[75:] = [5.0, 8.8, math.pi]
    pf_bi.weights.fill(1.0 / 100.0)
    bx, by, bth = pf_bi.estimate_pose()
    assert math.hypot(bx - 10.0, by - 2.2) < 1e-6
    assert abs(bth) < 1e-6

    # ignore_sectors filters rival beams cleanly
    r_base, _, _ = lidar.scan(x0, y0, h0, track, [])
    rival_mask = np.abs(lidar.relative_angles) < math.radians(15.0)
    r_with_rival = r_base.copy()
    r_with_rival[rival_mask] = 0.6
    pf_ign1 = ParticleFilterLocalizer(track_map, num_particles=60, seed=3)
    pf_ign2 = ParticleFilterLocalizer(track_map, num_particles=60, seed=3)
    pf_ign1.initialize_around(x0, y0, h0, std_xy=0.2, std_theta=0.05)
    pf_ign2.initialize_around(x0, y0, h0, std_xy=0.2, std_theta=0.05)
    pf_ign1.update(r_with_rival, lidar.relative_angles, ignore_sectors=[(-math.radians(15.0), math.radians(15.0))])
    pf_ign2.update(r_with_rival, lidar.relative_angles, ignore_sectors=rival_mask)
    assert np.allclose(pf_ign1.weights, pf_ign2.weights)


def test_kamm_friction_circle_asymmetric_widths_and_arc_resampling():
    # 1. Kamm friction-circle reduces available longitudinal accel when cornering
    n = 40
    theta = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    radius = 2.0
    circle = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1)
    kappa = np.full(n, 1.0 / radius, dtype=np.float64)
    # With high curvature, v_grip = sqrt(0.85 * 9.81 / 0.5) ~ 4.08 m/s
    # On a gentle curve (kappa=0.01), lower floor 1e-4 allows high v_grip (~28.8 m/s, capped by v_max)
    gentle_speeds = _compute_speed_profile(
        circle, np.full(n, 0.01), mu_lat=0.85, a_brake=5.0, a_accel=4.5, v_max=20.0
    )
    assert float(np.min(gentle_speeds)) > 15.0

    # On a combined straight + tight curve transition, Kamm coupling keeps speed <= pure uncoupled pass
    mixed_k = np.full(n, 0.45, dtype=np.float64)
    mixed_k[:10] = 0.01
    mixed_speeds = _compute_speed_profile(
        circle, mixed_k, mu_lat=0.85, a_brake=5.0, a_accel=4.5, v_max=10.0
    )
    for i in range(n):
        nxt = (i + 1) % n
        ds = float(np.linalg.norm(circle[nxt] - circle[i]))
        assert mixed_speeds[nxt] ** 2 <= mixed_speeds[i] ** 2 + 2.0 * 4.5 * ds + 1e-6
        assert mixed_speeds[i] ** 2 <= mixed_speeds[nxt] ** 2 + 2.0 * 5.0 * ds + 1e-6

    # 2. Asymmetric per-waypoint left_half_widths / right_half_widths on sharp circuit
    pts = []
    for x in np.linspace(0.0, 12.0, 26, endpoint=False):
        pts.append((x, 0.0))
    for a in np.linspace(-math.pi / 2.0, math.pi / 2.0, 20, endpoint=False):
        pts.append((12.0 + 1.8 * math.cos(a), 1.8 + 1.8 * math.sin(a)))
    for x in np.linspace(12.0, 0.0, 26, endpoint=False):
        pts.append((x, 3.6 - 1.1 * math.exp(-((x - 6.0) / 1.6) ** 2)))
    for a in np.linspace(math.pi / 2.0, 3.0 * math.pi / 2.0, 20, endpoint=False):
        pts.append((1.8 * math.cos(a), 1.8 + 1.8 * math.sin(a)))
    circuit = np.asarray(pts, dtype=np.float64)
    n_c = len(circuit)
    left_w = np.full(n_c, 0.45, dtype=np.float64)   # narrow left (+offset max 0.17)
    right_w = np.full(n_c, 1.40, dtype=np.float64)  # wide right (-offset min -1.12)
    res_asym = optimize_raceline_and_speed(
        circuit,
        margin_m=0.28,
        left_half_widths=left_w,
        right_half_widths=right_w,
        iters=30,
    )
    assert np.all(res_asym["offsets"] <= 0.17 + 1e-9)
    assert np.all(res_asym["offsets"] >= -1.12 - 1e-9)
    assert float(np.min(res_asym["offsets"])) < -0.18

    # 3. Positive segment spacing & arc-length resampling deduplicates zero-length waypoints
    dup_circle = np.insert(circle, 5, circle[5], axis=0)
    resampled = resample_closed_polyline(dup_circle, num_points=40)
    seg_ds = np.linalg.norm(np.roll(resampled, -1, axis=0) - resampled, axis=1)
    assert resampled.shape == (40, 2)
    assert np.all(seg_ds > 0.1)
    res_dup = optimize_raceline_and_speed(dup_circle, half_width_m=0.8, margin_m=0.2, resample_raceline=True)
    rl_ds = np.linalg.norm(np.roll(res_dup["raceline"], -1, axis=0) - res_dup["raceline"], axis=1)
    assert np.all(rl_ds > 0.1)


def test_rail_rival_yields_to_stationary_ego_ahead():
    track = RaceTrack()
    rival = Obstacle(1, 0, x=12.0, y=2.2, heading=0.0, is_dynamic=True, meta={"wp_idx": 3, "speed": 2.2})
    ego_ahead = AckermannVehicle(x=12.6, y=2.2, heading=0.0, cfg=config.load_config())
    ego_ahead.speed = 0.0
    rival.update(0.05, track=track, obstacles=[rival], ego_vehicle=ego_ahead)
    assert rival.x == pytest.approx(12.0, abs=1e-6)
    assert rival.y == pytest.approx(2.2, abs=1e-6)

    # Offset laterally beyond 0.65m -> rival advances normally
    ego_side = AckermannVehicle(x=12.6, y=3.1, heading=0.0, cfg=config.load_config())
    ego_side.speed = 0.0
    rival.update(0.05, track=track, obstacles=[rival], ego_vehicle=ego_side)
    assert math.hypot(rival.x - 12.0, rival.y - 2.2) > 0.05

    # Ego behind rival -> rival advances normally
    rival_x0, rival_y0 = float(rival.x), float(rival.y)
    ego_behind = AckermannVehicle(x=rival_x0 - 0.8, y=rival_y0, heading=0.0, cfg=config.load_config())
    ego_behind.speed = 0.0
    rival.update(0.05, track=track, obstacles=[rival], ego_vehicle=ego_behind)
    assert math.hypot(rival.x - rival_x0, rival.y - rival_y0) > 0.05
