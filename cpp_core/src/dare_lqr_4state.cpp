#include "rcsim/dare_lqr_4state.hpp"

#include <algorithm>
#include <cmath>

namespace rcsim {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double wrap_angle(double angle) {
    double r = std::fmod(angle + kPi, 2.0 * kPi);
    if (r < 0.0) {
        r += 2.0 * kPi;
    }
    return r - kPi;
}

inline double clamp_d(double v, double lo, double hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

}  // namespace

void solve_dare_4x4(
    double dt, double v_m, double g_delta,
    double q00, double q11, double q22, double q33,
    double r_weight, int max_iter, double tol,
    double out_K[4]) {
    const double r_val = std::max(1e-6, r_weight);
    const double gg = g_delta * g_delta;

    double p00 = q00, p01 = 0.0, p02 = 0.0, p03 = 0.0;
    double p11 = q11, p12 = 0.0, p13 = 0.0;
    double p22 = q22, p23 = 0.0;
    double p33 = q33;

    for (int it = 0; it < max_iter; ++it) {
        const double atpa_00 = p00;
        const double atpa_01 = p00 * dt;
        const double atpa_02 = p01 * v_m + p02;
        const double atpa_03 = p02 * dt;
        const double atpa_11 = p00 * dt * dt;
        const double atpa_12 = dt * (p01 * v_m + p02);
        const double atpa_13 = p02 * dt * dt;
        const double atpa_22 = v_m * (p11 * v_m + 2.0 * p12) + p22;
        const double atpa_23 = dt * (p12 * v_m + p22);
        const double atpa_33 = p22 * dt * dt;

        const double c0 = p03;
        const double c1 = p03 * dt;
        const double c2 = p13 * v_m + p23;
        const double c3 = p23 * dt;
        const double s_inv = gg / std::max(1e-12, r_val + gg * p33);

        const double np00 = q00 + atpa_00 - s_inv * c0 * c0;
        const double np01 = atpa_01 - s_inv * c0 * c1;
        const double np02 = atpa_02 - s_inv * c0 * c2;
        const double np03 = atpa_03 - s_inv * c0 * c3;
        const double np11 = q11 + atpa_11 - s_inv * c1 * c1;
        const double np12 = atpa_12 - s_inv * c1 * c2;
        const double np13 = atpa_13 - s_inv * c1 * c3;
        const double np22 = q22 + atpa_22 - s_inv * c2 * c2;
        const double np23 = atpa_23 - s_inv * c2 * c3;
        const double np33 = q33 + atpa_33 - s_inv * c3 * c3;

        double diff = std::abs(np00 - p00);
        diff = std::max(diff, std::abs(np01 - p01));
        diff = std::max(diff, std::abs(np02 - p02));
        diff = std::max(diff, std::abs(np03 - p03));
        diff = std::max(diff, std::abs(np11 - p11));
        diff = std::max(diff, std::abs(np12 - p12));
        diff = std::max(diff, std::abs(np13 - p13));
        diff = std::max(diff, std::abs(np22 - p22));
        diff = std::max(diff, std::abs(np23 - p23));
        diff = std::max(diff, std::abs(np33 - p33));

        p00 = np00; p01 = np01; p02 = np02; p03 = np03;
        p11 = np11; p12 = np12; p13 = np13;
        p22 = np22; p23 = np23;
        p33 = np33;
        if (diff < tol) {
            break;
        }
    }

    const double k_scale = g_delta / std::max(1e-9, r_val + gg * p33);
    out_K[0] = k_scale * p03;
    out_K[1] = k_scale * p03 * dt;
    out_K[2] = k_scale * (p13 * v_m + p23);
    out_K[3] = k_scale * p23 * dt;
}

FourStateDARELQRController::FourStateDARELQRController(const DARELQRConfigC& cfg) : cfg_(cfg) {
    cfg_.wheelbase_m = std::max(0.15, cfg_.wheelbase_m);
    cfg_.r_weight = std::max(0.1, cfg_.r_weight);
    cfg_.acq_merge_len_m = std::max(0.4, cfg_.acq_merge_len_m);
    cfg_.max_curve_speed_mps = std::max(1.5, cfg_.max_curve_speed_mps);
    cfg_.a_lat_max_mps2 = std::max(1.5, cfg_.a_lat_max_mps2);
}

void FourStateDARELQRController::reset() {
    has_prev_ = false;
    prev_ey_ = 0.0;
    prev_epsi_ = 0.0;
    ey_dot_f_ = 0.0;
    epsi_dot_f_ = 0.0;
    prev_steer_ = 0.0;
    acq_active_ = false;
}

DARELQRResultC FourStateDARELQRController::compute(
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
    double far_heading_err_rad) {
    const double dt_safe = clamp_d(dt, 0.005, 0.15);
    const double v_m = std::max(0.35, std::abs(speed_mps));
    const double L = cfg_.wheelbase_m;

    const double e_y = clamp_d(-lat_err_m, -2.5, 2.5);
    const double e_psi = clamp_d(-heading_err_rad, -1.2, 1.2);
    const double kappa_ff = clamp_d(curvature_1pm, -1.2, 1.2);
    const bool is_curve = std::abs(kappa_ff) > 0.10;

    if (!acq_active_ && std::abs(e_y) > cfg_.acq_enter_ey_m) {
        acq_active_ = true;
    } else if (acq_active_ && std::abs(e_y) < cfg_.acq_exit_ey_m) {
        acq_active_ = false;
    }

    const double delta_ff = std::atan(L * kappa_ff);
    const double cos_ff = std::cos(delta_ff);
    // Single-Ackermann Jacobian: v / (L * max(0.5, cos^2(delta_ff)))
    const double g_delta = v_m / (L * std::max(0.5, cos_ff * cos_ff));

    const double ey_dot_model = v_m * std::sin(e_psi);
    const double epsi_dot_model = (has_yaw_rate && std::isfinite(yaw_rate_rad_s))
        ? (yaw_rate_rad_s - v_m * kappa_ff)
        : (v_m * (std::tan(prev_steer_) / L - kappa_ff));

    double ey_dot_sample = ey_dot_model;
    double epsi_dot_sample = epsi_dot_model;
    if (has_prev_) {
        const double ey_dot_meas = clamp_d((e_y - prev_ey_) / dt_safe, -3.0, 3.0);
        const double d_psi = wrap_angle(e_psi - prev_epsi_);
        const double epsi_dot_meas = clamp_d(d_psi / dt_safe, -4.0, 4.0);
        const double w_meas = is_curve ? 0.30 : 0.12;
        ey_dot_sample = (1.0 - w_meas) * ey_dot_model + w_meas * ey_dot_meas;
        epsi_dot_sample = (1.0 - w_meas) * epsi_dot_model + w_meas * epsi_dot_meas;
    }

    constexpr double alpha_r = 0.35;
    if (!has_prev_) {
        ey_dot_f_ = ey_dot_sample;
        epsi_dot_f_ = epsi_dot_sample;
    } else {
        ey_dot_f_ += alpha_r * (ey_dot_sample - ey_dot_f_);
        epsi_dot_f_ += alpha_r * (epsi_dot_sample - epsi_dot_f_);
    }

    const double ey_dot = clamp_d(ey_dot_f_, -1.5, 1.5);
    const double epsi_dot = clamp_d(epsi_dot_f_, -2.5, 2.5);
    prev_ey_ = e_y;
    prev_epsi_ = e_psi;
    has_prev_ = true;

    double K[4] = {0.0, 0.0, 0.0, 0.0};
    solve_dare_4x4(dt_safe, v_m, g_delta, cfg_.q0, cfg_.q1, cfg_.q2, cfg_.q3,
                   cfg_.r_weight, 60, 1e-6, K);

    double e_y_eff = e_y;
    double e_psi_ctrl = e_psi;
    double fb_scale = 1.0;
    if (acq_active_ && std::abs(kappa_ff) < 0.22) {
        const double e_psi_target = cfg_.acq_gain * std::atan2(-e_y, cfg_.acq_merge_len_m);
        e_psi_ctrl = e_psi - e_psi_target;
        e_y_eff = 0.45 * e_y;
        fb_scale = 0.78;
    } else {
        fb_scale = is_curve ? cfg_.curve_fb_scale : cfg_.straight_fb_scale;
        if (!is_curve && std::abs(e_y_eff) < 0.03) {
            e_y_eff *= std::abs(e_y_eff) / 0.03;
        }
    }
    if (single_line_mode) {
        fb_scale *= cfg_.single_line_fb_mult;
    }

    const double delta_fb = -fb_scale * (
        K[0] * e_y_eff + K[1] * ey_dot + K[2] * e_psi_ctrl + K[3] * epsi_dot);

    const double max_s = std::max(0.05, max_steer_rad);
    const double steer_rad = clamp_d(delta_ff + delta_fb, -max_s, max_s);
    prev_steer_ = steer_rad;

    double hdg_preview = std::abs(e_psi);
    double k_preview = 0.0;
    if (has_far_heading && std::isfinite(far_heading_err_rad)) {
        const double far_f = clamp_d(far_heading_err_rad, -1.2, 1.2);
        hdg_preview = std::max(std::abs(e_psi), 0.85 * std::abs(far_f));
        k_preview = std::abs(far_f - heading_err_rad) / 1.6;
    }

    const double f_e = clamp_d(1.0 / (1.0 + 1.45 * std::abs(e_y) + 1.35 * hdg_preview), 0.36, 1.0);
    const double k_est = std::max(0.05, std::max(std::abs(kappa_ff), k_preview) + 0.55 * std::abs(e_y) + 0.65 * hdg_preview);
    const double v_curv = std::sqrt(cfg_.a_lat_max_mps2 / k_est);
    double v_cap = std::max(1.55, std::min(cfg_.max_curve_speed_mps * f_e, v_curv));
    if (single_line_mode) {
        v_cap = std::min(v_cap, 2.25);
    }

    DARELQRResultC res{};
    res.steer_rad = steer_rad;
    res.v_cap_mps = v_cap;
    res.K[0] = K[0];
    res.K[1] = K[1];
    res.K[2] = K[2];
    res.K[3] = K[3];
    res.e_y = e_y;
    res.e_psi = e_psi;
    res.delta_ff = delta_ff;
    res.delta_fb = delta_fb;
    res.acquisition_active = acq_active_ ? 1 : 0;
    return res;
}

}  // namespace rcsim
