#pragma once

#include <array>
#include <cstddef>

#include "rcsim/types.hpp"

namespace rcsim {

struct FaultFilterState {
    double chi2_thresh = 9.21;
    double variance_thresh = 0.35;
    double zsmu_speed_limit_mps = 6.0;
    int32_t total_rejected_spikes = 0;
    int32_t total_rejected_drifts = 0;

    void reset() {
        total_rejected_spikes = 0;
        total_rejected_drifts = 0;
    }

    bool filter(
        const double* values,
        std::size_t n,
        double predicted,
        int has_predicted,
        double innovation_var,
        double speed_mps,
        double* out_fused,
        int* out_accepted_count,
        int* out_zsmu_recommended);
};

class SixStateVehicleEKF {
public:
    explicit SixStateVehicleEKF(const VehicleParamsC& params);

    void reset(double x = 0.0, double y = 0.0, double psi = 0.0,
               double vx = 0.0, double vy = 0.0, double yaw_rate = 0.0);

    VehicleStateC state() const;
    int32_t total_faults_rejected() const;
    int32_t zsmu_count() const { return zsmu_count_; }
    void set_mu_est(double mu_est);
    double mu_est() const { return mu_est_; }

    VehicleStateC predict(double dt, double steer_rad, double accel_mps2 = 0.0);

    int32_t update_sensors(
        const double* speed_vals, std::size_t n_speed,
        const double* yaw_vals, std::size_t n_yaw,
        double steer_rad,
        const double* pose_meas,  // optional 3-array [x, y, psi] or nullptr
        double r_speed = 0.04,
        double r_yaw = 0.02,
        double r_px = 0.04,
        double r_py = 0.04,
        double r_ppsi = 0.02);

    void deskew_scan(
        const float* ranges_in,
        const float* angles_in,
        std::size_t n,
        double scan_duration_sec,
        float* ranges_out,
        float* angles_out) const;

private:
    std::array<double, 6> step_model(
        const std::array<double, 6>& st, double dt, double steer_rad, double accel_mps2) const;
    void kalman_update_scalar(int idx, double meas, double meas_var, bool wrap_angle);

    VehicleParamsC params_;
    FaultFilterState speed_fd_;
    FaultFilterState yaw_fd_;
    double vx_blend_min_ = 1.5;
    double vx_blend_max_ = 3.5;
    std::array<double, 6> q_diag_{0.04, 0.04, 0.02, 0.50, 0.35, 0.40};
    std::array<double, 6> x_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double P_[6][6]{};
    double last_steer_rad_ = 0.0;
    double time_sec_ = 0.0;
    int32_t zsmu_count_ = 0;
    bool initialized_ = false;
    double mu_est_ = 1.0;
};

}  // namespace rcsim
