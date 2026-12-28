#include "rcsim/dare_lqr_4state.hpp"
#include "rcsim/ekf_6state.hpp"
#include "rcsim/safety_shield.hpp"
#include "rcsim/types.hpp"

#if defined(_WIN32)
#define RCSIM_API extern "C" __declspec(dllexport)
#else
#define RCSIM_API extern "C" __attribute__((visibility("default")))
#endif

RCSIM_API const char* rcsim_version() {
    return "1.0.0-cpp17";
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
