#pragma once

#include "rcsim/types.hpp"

namespace rcsim {

void solve_dare_4x4(
    double dt, double v_m, double g_delta,
    double q00, double q11, double q22, double q33,
    double r_weight, int max_iter, double tol,
    double out_K[4]);

class FourStateDARELQRController {
public:
    explicit FourStateDARELQRController(const DARELQRConfigC& cfg);

    void reset();

    DARELQRResultC compute(
        double lat_err_m,
        double heading_err_rad,
        double curvature_1pm,
        double speed_mps,
        double dt,
        int has_yaw_rate,
        double yaw_rate_rad_s,
        double max_steer_rad,
        int single_line_mode,
        int has_far_heading,
        double far_heading_err_rad);

private:
    DARELQRConfigC cfg_;
    bool has_prev_ = false;
    double prev_ey_ = 0.0;
    double prev_epsi_ = 0.0;
    double ey_dot_f_ = 0.0;
    double epsi_dot_f_ = 0.0;
    double prev_steer_ = 0.0;
    bool acq_active_ = false;
};

}  // namespace rcsim
