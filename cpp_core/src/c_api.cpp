#include "rcsim/amcl_localizer.hpp"
#include "rcsim/cbf_safety_filter.hpp"
#include "rcsim/dare_lqr_4state.hpp"
#include "rcsim/ekf_6state.hpp"
#include "rcsim/pl_icp.hpp"
#include "rcsim/safety_shield.hpp"
#include "rcsim/sqp_mpcc_7state.hpp"
#include "rcsim/types.hpp"

#if defined(_WIN32)
#define RCSIM_API extern "C" __declspec(dllexport)
#else
#define RCSIM_API extern "C" __attribute__((visibility("default")))
#endif

RCSIM_API const char* rcsim_version() {
    return "2.0.0-cpp17";
}

// --- SixStateVehicleEKF C-ABI ---
RCSIM_API void* rcsim_ekf_create(const rcsim::VehicleParamsC* params) {
    if (params == nullptr) return nullptr;
    return new rcsim::SixStateVehicleEKF(*params);
}

RCSIM_API void rcsim_ekf_destroy(void* handle) {
    delete static_cast<rcsim::SixStateVehicleEKF*>(handle);
}

RCSIM_API void rcsim_ekf_reset(void* handle, double x, double y, double psi,
                               double vx, double vy, double yaw_rate) {
    if (handle == nullptr) return;
    static_cast<rcsim::SixStateVehicleEKF*>(handle)->reset(x, y, psi, vx, vy, yaw_rate);
}

RCSIM_API void rcsim_ekf_set_mu_est(void* handle, double mu_est) {
    if (handle == nullptr) return;
    static_cast<rcsim::SixStateVehicleEKF*>(handle)->set_mu_est(mu_est);
}

RCSIM_API double rcsim_ekf_get_mu_est(void* handle) {
    if (handle == nullptr) return 1.0;
    return static_cast<rcsim::SixStateVehicleEKF*>(handle)->mu_est();
}

RCSIM_API rcsim::VehicleStateC rcsim_ekf_predict(
    void* handle, double dt, double steer_rad, double accel_mps2) {
    if (handle == nullptr) return rcsim::VehicleStateC{};
    return static_cast<rcsim::SixStateVehicleEKF*>(handle)->predict(dt, steer_rad, accel_mps2);
}

RCSIM_API int32_t rcsim_ekf_update_sensors(
    void* handle,
    const double* speed_vals, int32_t n_speed,
    const double* yaw_vals, int32_t n_yaw,
    double steer_rad,
    const double* pose_meas,
    double r_speed, double r_yaw,
    double r_px, double r_py, double r_ppsi) {
    if (handle == nullptr) return 0;
    return static_cast<rcsim::SixStateVehicleEKF*>(handle)->update_sensors(
        speed_vals, static_cast<std::size_t>(n_speed > 0 ? n_speed : 0),
        yaw_vals, static_cast<std::size_t>(n_yaw > 0 ? n_yaw : 0),
        steer_rad, pose_meas, r_speed, r_yaw, r_px, r_py, r_ppsi);
}

RCSIM_API rcsim::VehicleStateC rcsim_ekf_state(void* handle) {
    if (handle == nullptr) return rcsim::VehicleStateC{};
    return static_cast<rcsim::SixStateVehicleEKF*>(handle)->state();
}

RCSIM_API int32_t rcsim_ekf_faults_rejected(void* handle) {
    if (handle == nullptr) return 0;
    return static_cast<rcsim::SixStateVehicleEKF*>(handle)->total_faults_rejected();
}

RCSIM_API int32_t rcsim_ekf_zsmu_count(void* handle) {
    if (handle == nullptr) return 0;
    return static_cast<rcsim::SixStateVehicleEKF*>(handle)->zsmu_count();
}

RCSIM_API void rcsim_ekf_deskew_scan(
    void* handle, const float* ranges_in, const float* angles_in, int32_t n,
    double scan_duration_sec, float* ranges_out, float* angles_out) {
    if (handle == nullptr || n <= 0) return;
    static_cast<rcsim::SixStateVehicleEKF*>(handle)->deskew_scan(
        ranges_in, angles_in, static_cast<std::size_t>(n), scan_duration_sec, ranges_out, angles_out);
}

// --- FourStateDARELQRController C-ABI ---
RCSIM_API void* rcsim_dare_create(const rcsim::DARELQRConfigC* cfg) {
    if (cfg == nullptr) return nullptr;
    return new rcsim::FourStateDARELQRController(*cfg);
}

RCSIM_API void rcsim_dare_destroy(void* handle) {
    delete static_cast<rcsim::FourStateDARELQRController*>(handle);
}

RCSIM_API void rcsim_dare_reset(void* handle) {
    if (handle == nullptr) return;
    static_cast<rcsim::FourStateDARELQRController*>(handle)->reset();
}

RCSIM_API rcsim::DARELQRResultC rcsim_dare_compute(
    void* handle,
    double lat_err_m, double heading_err_rad, double curvature_1pm,
    double speed_mps, double dt,
    int32_t has_yaw_rate, double yaw_rate_rad_s,
    double max_steer_rad, int32_t single_line_mode,
    int32_t has_far_heading, double far_heading_err_rad) {
    if (handle == nullptr) return rcsim::DARELQRResultC{};
    return static_cast<rcsim::FourStateDARELQRController*>(handle)->compute(
        lat_err_m, heading_err_rad, curvature_1pm, speed_mps, dt,
        has_yaw_rate, yaw_rate_rad_s, max_steer_rad, single_line_mode,
        has_far_heading, far_heading_err_rad);
}

// --- LidarSafetyShield C-ABI ---
RCSIM_API void* rcsim_shield_create(const rcsim::ShieldConfigC* cfg) {
    if (cfg == nullptr) return nullptr;
    return new rcsim::LidarSafetyShield(*cfg);
}

RCSIM_API void rcsim_shield_destroy(void* handle) {
    delete static_cast<rcsim::LidarSafetyShield*>(handle);
}

RCSIM_API void rcsim_shield_reset(void* handle) {
    if (handle == nullptr) return;
    static_cast<rcsim::LidarSafetyShield*>(handle)->reset();
}

RCSIM_API rcsim::ShieldOutputC rcsim_shield_compute(
    void* handle,
    const float* ranges, int32_t num_rays,
    double angle_min, double angle_max,
    double current_speed_mps, double dt,
    const double* rivals_xy, int32_t num_rivals,
    int32_t has_mu_override, double mu_override) {
    if (handle == nullptr || num_rays <= 0) return rcsim::ShieldOutputC{};
    return static_cast<rcsim::LidarSafetyShield*>(handle)->compute_reactive_control(
        ranges, static_cast<std::size_t>(num_rays), angle_min, angle_max,
        current_speed_mps, dt, rivals_xy,
        static_cast<std::size_t>(num_rivals > 0 ? num_rivals : 0),
        has_mu_override, mu_override);
}

// --- DynamicSQPMPCC7State C-ABI ---
RCSIM_API void* rcsim_sqp_mpcc_create(const rcsim::SQPMPCCConfigC* cfg) {
    if (cfg == nullptr) return nullptr;
    return new rcsim::DynamicSQPMPCC7State(*cfg);
}

RCSIM_API void rcsim_sqp_mpcc_destroy(void* handle) {
    delete static_cast<rcsim::DynamicSQPMPCC7State*>(handle);
}

RCSIM_API void rcsim_sqp_mpcc_reset(void* handle) {
    if (handle == nullptr) return;
    static_cast<rcsim::DynamicSQPMPCC7State*>(handle)->reset();
}

RCSIM_API rcsim::SQPMPCCResultC rcsim_sqp_mpcc_solve(
    void* handle,
    double s0, double ey0, double epsi0, double vx0, double vy0, double r0, double delta0,
    double s_min, double s_max, double mu_est, double dt_step,
    const double* ref_kappa, const double* ref_v,
    const double* ref_wl, const double* ref_wr,
    const double* rival_s_pred, const double* rival_d_pred, int32_t n_rivals) {
    if (handle == nullptr) {
        rcsim::SQPMPCCResultC fb{};
        fb.fallback = 1;
        return fb;
    }
    return static_cast<rcsim::DynamicSQPMPCC7State*>(handle)->solve(
        s0, ey0, epsi0, vx0, vy0, r0, delta0, s_min, s_max, mu_est, dt_step,
        ref_kappa, ref_v, ref_wl, ref_wr, rival_s_pred, rival_d_pred, n_rivals);
}

// --- CBFSafetyFilter C-ABI ---
RCSIM_API void* rcsim_cbf_create(const rcsim::CBFConfigC* cfg) {
    if (cfg == nullptr) return nullptr;
    return new rcsim::CBFSafetyFilter(*cfg);
}

RCSIM_API void rcsim_cbf_destroy(void* handle) {
    delete static_cast<rcsim::CBFSafetyFilter*>(handle);
}

RCSIM_API rcsim::CBFResultC rcsim_cbf_filter(
    void* handle,
    double steer_nom, double accel_nom, double speed_mps,
    double s_min, double s_max, double dt, double mu_est,
    double d_left_wall, double d_right_wall, double d_front_obs,
    double rival_dx, double rival_dy, double rival_vx_rel, int32_t has_rival) {
    if (handle == nullptr) return rcsim::CBFResultC{};
    return static_cast<rcsim::CBFSafetyFilter*>(handle)->filter(
        steer_nom, accel_nom, speed_mps, s_min, s_max, dt, mu_est,
        d_left_wall, d_right_wall, d_front_obs,
        rival_dx, rival_dy, rival_vx_rel, has_rival);
}

// --- AMCLocalizer C-ABI ---
RCSIM_API void rcsim_amcl_score_particles(
    const double* particles, int32_t n_particles,
    const double* r_sub, const double* a_sub, int32_t n_rays,
    const double* probs, const double* field,
    double origin_x, double origin_y, double resolution_m,
    int32_t nx, int32_t ny,
    double* out_log_like, double* out_mean_obs) {
    rcsim::amcl_score_particles_batch(
        particles, n_particles, r_sub, a_sub, n_rays, probs, field,
        origin_x, origin_y, resolution_m, nx, ny, out_log_like, out_mean_obs);
}

RCSIM_API void* rcsim_amcl_create(const rcsim::AMCLConfigC* cfg) {
    if (cfg == nullptr) return nullptr;
    return new rcsim::AMCLocalizer(*cfg);
}

RCSIM_API void rcsim_amcl_destroy(void* handle) {
    delete static_cast<rcsim::AMCLocalizer*>(handle);
}

RCSIM_API void rcsim_amcl_set_map(
    void* handle, const double* probs, const double* field,
    int32_t nx, int32_t ny, double origin_x, double origin_y, double resolution_m) {
    if (handle == nullptr) return;
    static_cast<rcsim::AMCLocalizer*>(handle)->set_map(probs, field, nx, ny, origin_x, origin_y, resolution_m);
}

RCSIM_API void rcsim_amcl_set_occ_grid_i8(
    void* handle, const int8_t* occ_i8,
    int32_t nx, int32_t ny, double origin_x, double origin_y, double resolution_m, double sigma_hit_m) {
    if (handle == nullptr) return;
    static_cast<rcsim::AMCLocalizer*>(handle)->set_occupancy_grid_i8(
        occ_i8, nx, ny, origin_x, origin_y, resolution_m, sigma_hit_m);
}

RCSIM_API void rcsim_amcl_init_around(
    void* handle, double x, double y, double theta, double std_xy, double std_theta) {
    if (handle == nullptr) return;
    static_cast<rcsim::AMCLocalizer*>(handle)->initialize_around(x, y, theta, std_xy, std_theta);
}

RCSIM_API void rcsim_amcl_predict(
    void* handle, double v_mps, double yaw_rate_rps, double dt, double pos_noise_xy, double pos_noise_theta) {
    if (handle == nullptr) return;
    static_cast<rcsim::AMCLocalizer*>(handle)->predict(v_mps, yaw_rate_rps, dt, pos_noise_xy, pos_noise_theta);
}

RCSIM_API void rcsim_amcl_update(
    void* handle, const double* ranges, const double* angles, int32_t n_rays,
    double max_range_m, int32_t subsample, const uint8_t* ignore_mask) {
    if (handle == nullptr) return;
    static_cast<rcsim::AMCLocalizer*>(handle)->update(ranges, angles, n_rays, max_range_m, subsample, ignore_mask);
}

RCSIM_API rcsim::AMCLPoseC rcsim_amcl_estimate_pose(void* handle, double cluster_radius_m) {
    if (handle == nullptr) return rcsim::AMCLPoseC{};
    return static_cast<rcsim::AMCLocalizer*>(handle)->estimate_pose(cluster_radius_m);
}

// --- 2D PL-ICP C-ABI ---
RCSIM_API rcsim::PLICPResultC rcsim_pl_icp_match(
    const double* src_xy, int32_t n_src,
    const double* dst_xy, int32_t n_dst,
    const double* dst_normals, const uint8_t* dst_has_normal,
    double init_x, double init_y, double init_theta,
    const rcsim::PLICPConfigC* cfg,
    double max_corr_override, int32_t enforce_gate) {
    if (cfg == nullptr) return rcsim::PLICPResultC{};
    return rcsim::pl_icp_match_2d(
        src_xy, n_src, dst_xy, n_dst, dst_normals, dst_has_normal,
        init_x, init_y, init_theta, *cfg, max_corr_override, enforce_gate);
}
