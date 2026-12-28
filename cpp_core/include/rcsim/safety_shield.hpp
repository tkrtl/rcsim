#pragma once

#include <cstddef>
#include <vector>

#include "rcsim/types.hpp"

namespace rcsim {

class LidarSafetyShield {
public:
    explicit LidarSafetyShield(const ShieldConfigC& cfg);

    void reset();

    ShieldOutputC compute_reactive_control(
        const float* ranges,
        std::size_t num_rays,
        double angle_min,
        double angle_max,
        double current_speed_mps,
        double dt,
        const double* rivals_xy,  // flattened [x0, y0, x1, y1, ...] or nullptr
        std::size_t num_rivals,
        int has_mu_override,
        double mu_override);

private:
    void apply_disparity_extender(
        const float* raw, float* out, std::size_t n,
        double angle_inc, double half_width_m, double disp_thresh) const;

    void find_max_gap(
        const uint8_t* open_mask, const float* ranges, const float* angles,
        std::size_t n, double ref_angle, int* out_start, int* out_end) const;

    double smooth_and_limit_steer(double raw_steer_rad, double dt, double r_min);

    ShieldConfigC cfg_;
    double prev_steer_rad_ = 0.0;
    double last_cmd_throttle_ = 0.0;
    bool has_prev_steer_ = false;
    double prev_raw_steer_rad_ = 0.0;
    double steer_deriv_lpf_ = 0.0;
    double clock_ = 0.0;

    // Recovery FSM
    double stall_accum_sec_ = 0.0;
    double recovery_remaining_sec_ = 0.0;
    double recovery_elapsed_sec_ = 0.0;
    double recovery_yaw_accum_ = 0.0;
    double recovery_cooldown_until_ = 0.0;
    double recovery_steer_sign_ = 1.0;

    // Reusable scratch buffers (zero steady-state heap allocations!)
    std::vector<float> clean_buf_;
    std::vector<float> med_buf_;
    std::vector<float> proc_buf_;
    std::vector<float> angles_buf_;
    std::vector<float> fov_raw_buf_;
    std::vector<float> fov_ext_buf_;
    std::vector<float> fov_ang_buf_;
    std::vector<float> masked_buf_;
    std::vector<uint8_t> open_buf_;
    std::vector<float> pct_buf_;
};

}  // namespace rcsim
