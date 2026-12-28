#include "rcsim/safety_shield.hpp"

#include <algorithm>
#include <cmath>

namespace rcsim {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double deg2rad(double deg) {
    return deg * (kPi / 180.0);
}

inline double clamp_d(double v, double lo, double hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float median3(float a, float b, float c) {
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    return b;
}

double percentile_linear(std::vector<float>& buf, double q_pct) {
    if (buf.empty()) {
        return 0.0;
    }
    if (buf.size() == 1) {
        return static_cast<double>(buf[0]);
    }
    std::sort(buf.begin(), buf.end());
    const double pos = (clamp_d(q_pct, 0.0, 100.0) / 100.0) * static_cast<double>(buf.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(buf.size() - 1, lo + 1);
    const double frac = pos - static_cast<double>(lo);
    return static_cast<double>(buf[lo]) * (1.0 - frac) + static_cast<double>(buf[hi]) * frac;
}

}  // namespace

LidarSafetyShield::LidarSafetyShield(const ShieldConfigC& cfg) : cfg_(cfg) {
    cfg_.params.wheelbase_m = std::max(0.15, cfg_.params.wheelbase_m);
    cfg_.car_width_m = std::max(0.15, cfg_.car_width_m);
    cfg_.car_length_m = std::max(0.20, cfg_.car_length_m);
    cfg_.tire_grip_mu = std::max(0.15, cfg_.tire_grip_mu);
    cfg_.params.esc_lag_sec = std::max(0.0, cfg_.params.esc_lag_sec);
    cfg_.max_steer_rad = std::abs(cfg_.max_steer_rad);
    cfg_.max_steer_rate_rad_s = std::max(0.5, cfg_.max_steer_rate_rad_s);
    cfg_.v_min_mps = std::max(0.2, cfg_.v_min_mps);
    cfg_.v_max_mps = std::max(cfg_.v_min_mps, cfg_.v_max_mps);
    cfg_.max_lidar_range_m = std::max(2.0, cfg_.max_lidar_range_m);
    cfg_.safety_margin_m = std::max(0.02, cfg_.safety_margin_m);
    cfg_.disparity_thresh_m = std::max(0.05, cfg_.disparity_thresh_m);
    cfg_.ttc_brake_sec = std::max(0.15, cfg_.ttc_brake_sec);
    cfg_.k_steer = std::max(0.1, cfg_.k_steer);
    cfg_.d_lookahead_m = std::max(1.0, cfg_.d_lookahead_m);
}

void LidarSafetyShield::reset() {
    prev_steer_rad_ = 0.0;
    last_cmd_throttle_ = 0.0;
    has_prev_steer_ = false;
    prev_raw_steer_rad_ = 0.0;
    steer_deriv_lpf_ = 0.0;
    clock_ = 0.0;
    stall_accum_sec_ = 0.0;
    recovery_remaining_sec_ = 0.0;
    recovery_elapsed_sec_ = 0.0;
    recovery_yaw_accum_ = 0.0;
    recovery_cooldown_until_ = 0.0;
    recovery_steer_sign_ = 1.0;
}

void LidarSafetyShield::apply_disparity_extender(
    const float* raw, float* out, std::size_t n,
    double angle_inc, double half_width_m, double disp_thresh) const {
    if (n < 2) {
        return;
    }
    const double step_ang = std::max(1e-4, angle_inc);
    for (std::size_t idx = 0; idx + 1 < n; ++idx) {
        const double diff = static_cast<double>(raw[idx + 1]) - static_cast<double>(raw[idx]);
        if (std::abs(diff) <= disp_thresh) {
            continue;
        }
        if (diff > 0.0) {
            const double r_near = std::max(0.15, static_cast<double>(raw[idx]));
            const int n_ext = std::max(1, static_cast<int>(std::ceil(std::atan2(half_width_m, r_near) / step_ang)));
            const std::size_t end_i = std::min(n, idx + 1 + static_cast<std::size_t>(n_ext));
            for (std::size_t j = idx + 1; j < end_i; ++j) {
                out[j] = std::min(out[j], static_cast<float>(r_near));
            }
        } else {
            const double r_near = std::max(0.15, static_cast<double>(raw[idx + 1]));
            const int n_ext = std::max(1, static_cast<int>(std::ceil(std::atan2(half_width_m, r_near) / step_ang)));
            const std::size_t start_i = (idx + 1 > static_cast<std::size_t>(n_ext)) ? (idx + 1 - static_cast<std::size_t>(n_ext)) : 0;
            for (std::size_t j = start_i; j < idx + 1; ++j) {
                out[j] = std::min(out[j], static_cast<float>(r_near));
            }
        }
    }
}

void LidarSafetyShield::find_max_gap(
    const uint8_t* open_mask, const float* ranges, const float* angles,
    std::size_t n, double ref_angle, int* out_start, int* out_end) const {
    if (n == 0) {
        *out_start = 0;
        *out_end = -1;
        return;
    }
    int best_start = 0;
    int best_end = static_cast<int>(n) - 1;
    double best_score = -1.0;
    int cur_start = -1;

    auto eval_gap = [&](int s, int e) {
        double sum = 0.0;
        for (int k = s; k <= e; ++k) {
            sum += std::min(static_cast<double>(ranges[k]), 6.0);
        }
        const int len = e - s + 1;
        const double mean_d = sum / static_cast<double>(len);
        double score = static_cast<double>(len) * (0.6 + 0.4 * mean_d);
        const double mid_ang = 0.5 * (static_cast<double>(angles[s]) + static_cast<double>(angles[e]));
        score *= std::exp(-0.55 * std::abs(mid_ang - ref_angle));
        if (std::abs(mid_ang) > deg2rad(65.0)) {
            score *= std::exp(-1.8 * (std::abs(mid_ang) - deg2rad(65.0)));
        }
        if (score > best_score) {
            best_score = score;
            best_start = s;
            best_end = e;
        }
    };

    for (std::size_t i = 0; i < n; ++i) {
        if (open_mask[i] && cur_start < 0) {
            cur_start = static_cast<int>(i);
        } else if (!open_mask[i] && cur_start >= 0) {
            eval_gap(cur_start, static_cast<int>(i) - 1);
            cur_start = -1;
        }
    }
    if (cur_start >= 0) {
        eval_gap(cur_start, static_cast<int>(n) - 1);
    }

    if (best_score < 0.0) {
        int argmax = 0;
        for (std::size_t i = 1; i < n; ++i) {
            if (ranges[i] > ranges[argmax]) argmax = static_cast<int>(i);
        }
        *out_start = argmax;
        *out_end = argmax;
        return;
    }
    *out_start = best_start;
    *out_end = best_end;
}

double LidarSafetyShield::smooth_and_limit_steer(double raw_steer_rad, double dt, double r_min) {
    const double dt_safe = clamp_d(dt, 0.002, 0.20);
    if (has_prev_steer_) {
        const double raw_ds = clamp_d((raw_steer_rad - prev_raw_steer_rad_) / dt_safe, -8.0, 8.0);
        steer_deriv_lpf_ += (1.0 - std::exp(-dt_safe / 0.08)) * (raw_ds - steer_deriv_lpf_);
        if (r_min > 0.9) {
            raw_steer_rad += clamp_d(0.045 * steer_deriv_lpf_, -deg2rad(3.5), deg2rad(3.5));
        }
    } else {
        steer_deriv_lpf_ = 0.0;
    }
    prev_raw_steer_rad_ = raw_steer_rad;

    const double target = clamp_d(raw_steer_rad, -cfg_.max_steer_rad, cfg_.max_steer_rad);
    const double tau_steer = (r_min < 0.95) ? 0.030 : 0.065;
    double slew_mult = 1.0;
    if (r_min < 0.65) {
        slew_mult = 2.30;
    } else if (r_min < 0.90) {
        slew_mult = 1.50;
    }
    const double max_delta = cfg_.max_steer_rate_rad_s * slew_mult * dt_safe;

    double steer = 0.0;
    if (!has_prev_steer_) {
        const double ema_cold = (r_min < 0.95) ? 0.80 : 0.75;
        steer = clamp_d(ema_cold * target, -cfg_.max_steer_rad, cfg_.max_steer_rad);
        has_prev_steer_ = true;
    } else {
        const double alpha = 1.0 - std::exp(-dt_safe / tau_steer);
        steer = prev_steer_rad_ + alpha * (target - prev_steer_rad_);
        steer = clamp_d(steer, prev_steer_rad_ - max_delta, prev_steer_rad_ + max_delta);
    }
    steer = clamp_d(steer, -cfg_.max_steer_rad, cfg_.max_steer_rad);
    prev_steer_rad_ = steer;
    return steer;
}

ShieldOutputC LidarSafetyShield::compute_reactive_control(
    const float* ranges,
    std::size_t num_rays,
    double angle_min,
    double angle_max,
    double current_speed_mps,
    double dt,
    const double* rivals_xy,
    std::size_t num_rivals,
    int has_mu_override,
    double mu_override) {
    ShieldOutputC out{};
    const double dt_safe = clamp_d(dt, 0.002, 0.20);
    clock_ += dt_safe;

    if (ranges == nullptr || num_rays < 10) {
        out.brake_norm = 0.5;
        out.emergency_brake = 1;
        return out;
    }

    clean_buf_.resize(num_rays);
    med_buf_.resize(num_rays);
    proc_buf_.resize(num_rays);
    angles_buf_.resize(num_rays);

    const double angle_inc = std::abs(angle_max - angle_min) / static_cast<double>(num_rays - 1);
    const float max_r = static_cast<float>(cfg_.max_lidar_range_m);
    for (std::size_t i = 0; i < num_rays; ++i) {
        const float a = static_cast<float>(angle_min + (angle_max - angle_min) * (static_cast<double>(i) / static_cast<double>(num_rays - 1)));
        angles_buf_[i] = a;
        float v = ranges[i];
        if (!std::isfinite(v) || v <= 0.03f) {
            v = max_r;
        }
        clean_buf_[i] = std::max(0.05f, std::min(max_r, v));
    }

    // Edge-padded median3
    for (std::size_t i = 0; i < num_rays; ++i) {
        const float l = clean_buf_[(i > 0) ? (i - 1) : 0];
        const float c = clean_buf_[i];
        const float r = clean_buf_[(i + 1 < num_rays) ? (i + 1) : (num_rays - 1)];
        med_buf_[i] = median3(l, c, r);
    }

    // Edge-padded moving average
    const int ma_w = (num_rays <= 360) ? 3 : 5;
    const int ma_h = ma_w / 2;
    const float inv_w = 1.0f / static_cast<float>(ma_w);
    for (std::size_t i = 0; i < num_rays; ++i) {
        float sum = 0.0f;
        for (int k = -ma_h; k <= ma_h; ++k) {
            const int jj = std::max(0, std::min(static_cast<int>(num_rays) - 1, static_cast<int>(i) + k));
            sum += med_buf_[static_cast<std::size_t>(jj)];
        }
        proc_buf_[i] = sum * inv_w;
    }

    // Rival masking
    double margin_scale = 1.0;
    if (rivals_xy != nullptr && num_rivals > 0) {
        for (std::size_t r = 0; r < num_rivals; ++r) {
            const double ox = rivals_xy[2 * r];
            const double oy = rivals_xy[2 * r + 1];
            const double opp_d = std::hypot(ox, oy);
            if (ox > -0.25 && opp_d > 0.2 && opp_d < 5.0) {
                const double opp_ang = std::atan2(oy, ox);
                const double opp_hw = std::atan2(0.28, opp_d);
                for (std::size_t i = 0; i < num_rays; ++i) {
                    if (std::abs(static_cast<double>(angles_buf_[i]) - opp_ang) < opp_hw) {
                        proc_buf_[i] = std::min(proc_buf_[i], static_cast<float>(opp_d));
                    }
                }
                margin_scale = std::max(margin_scale, 1.35);
            }
        }
    }

    // Recovery FSM
    float min_any = proc_buf_[0];
    for (std::size_t i = 1; i < num_rays; ++i) {
        if (proc_buf_[i] < min_any) min_any = proc_buf_[i];
    }
    if (recovery_remaining_sec_ > 0.0) {
        recovery_remaining_sec_ -= dt_safe;
        recovery_elapsed_sec_ += dt_safe;
        pct_buf_.clear();
        for (std::size_t i = 0; i < num_rays; ++i) {
            if (std::abs(angles_buf_[i]) <= static_cast<float>(deg2rad(15.0))) {
                pct_buf_.push_back(proc_buf_[i]);
            }
        }
        const double front_clr = pct_buf_.empty() ? 0.0 : percentile_linear(pct_buf_, 20.0);
        if ((recovery_elapsed_sec_ >= 0.25 && front_clr > 1.35) || recovery_remaining_sec_ <= 0.0) {
            recovery_remaining_sec_ = 0.0;
            recovery_elapsed_sec_ = 0.0;
            recovery_yaw_accum_ = 0.0;
            recovery_cooldown_until_ = clock_ + 1.6;
            if (front_clr <= 1.35) {
                const double rev_steer = (recovery_yaw_accum_ >= deg2rad(28.0))
                    ? 0.0 : (recovery_steer_sign_ * (0.55 * cfg_.max_steer_rad));
                last_cmd_throttle_ = -0.42;
                out.steering_rad = rev_steer;
                out.steering_norm = clamp_d(rev_steer / cfg_.max_steer_rad, -1.0, 1.0);
                out.target_speed_mps = -0.85;
                out.throttle_norm = -0.42;
                out.ttc_sec = 9.9;
                out.min_front_dist_m = static_cast<double>(min_any);
                out.in_recovery = 1;
                return out;
            }
        } else {
            double rev_steer = 0.0;
            if (recovery_yaw_accum_ < deg2rad(28.0)) {
                rev_steer = recovery_steer_sign_ * (0.55 * cfg_.max_steer_rad);
                recovery_yaw_accum_ += std::abs(current_speed_mps / cfg_.params.wheelbase_m * std::tan(rev_steer)) * dt_safe;
            }
            last_cmd_throttle_ = -0.42;
            out.steering_rad = rev_steer;
            out.steering_norm = clamp_d(rev_steer / cfg_.max_steer_rad, -1.0, 1.0);
            out.target_speed_mps = -0.85;
            out.throttle_norm = -0.42;
            out.ttc_sec = 9.9;
            out.min_front_dist_m = static_cast<double>(min_any);
            out.in_recovery = 1;
            return out;
        }
    }

    const bool scraping = (min_any < 0.36f) && (current_speed_mps < 1.25);
    const bool stalled = (std::abs(current_speed_mps) < 0.22) && (min_any < 0.65f);
    if (clock_ >= recovery_cooldown_until_ &&
        (last_cmd_throttle_ > 0.08 || (last_cmd_throttle_ < -0.5 && min_any < 0.55f)) &&
        (stalled || scraping)) {
        stall_accum_sec_ += dt_safe * (scraping ? 2.0 : 1.0);
        if (stall_accum_sec_ >= 0.45) {
            stall_accum_sec_ = 0.0;
            recovery_remaining_sec_ = 0.60;
            recovery_elapsed_sec_ = 0.0;
            recovery_yaw_accum_ = 0.0;
            double l_sum = 0.0, r_sum = 0.0;
            int l_n = 0, r_n = 0;
            for (std::size_t i = 0; i < num_rays; ++i) {
                if (angles_buf_[i] > 0.15f) { l_sum += proc_buf_[i]; ++l_n; }
                else if (angles_buf_[i] < -0.15f) { r_sum += proc_buf_[i]; ++r_n; }
            }
            const double lm = (l_n > 0) ? (l_sum / l_n) : 1.0;
            const double rm = (r_n > 0) ? (r_sum / r_n) : 1.0;
            recovery_steer_sign_ = (lm >= rm) ? -1.0 : 1.0;
            last_cmd_throttle_ = -0.42;
            const double rev_steer = recovery_steer_sign_ * (0.55 * cfg_.max_steer_rad);
            out.steering_rad = rev_steer;
            out.steering_norm = clamp_d(rev_steer / cfg_.max_steer_rad, -1.0, 1.0);
            out.target_speed_mps = -0.85;
            out.throttle_norm = -0.42;
            out.ttc_sec = 9.9;
            out.min_front_dist_m = static_cast<double>(min_any);
            out.in_recovery = 1;
            return out;
        }
    } else {
        stall_accum_sec_ = std::max(0.0, stall_accum_sec_ - 1.5 * dt_safe);
    }

    // FOV slice
    const double fov_limit = deg2rad(78.0);
    fov_raw_buf_.clear();
    fov_ext_buf_.clear();
    fov_ang_buf_.clear();
    for (std::size_t i = 0; i < num_rays; ++i) {
        if (static_cast<double>(angles_buf_[i]) >= -fov_limit &&
            static_cast<double>(angles_buf_[i]) <= fov_limit) {
            fov_raw_buf_.push_back(proc_buf_[i]);
            fov_ext_buf_.push_back(proc_buf_[i]);
            fov_ang_buf_.push_back(angles_buf_[i]);
        }
    }
    const std::size_t n_fov = fov_raw_buf_.size();
    if (n_fov == 0) {
        out.brake_norm = 0.5;
        out.emergency_brake = 1;
        return out;
    }

    const double base_hw = 0.5 * cfg_.car_width_m + cfg_.safety_margin_m;
    const double eff_hw = std::min(
        0.38,
        std::max(base_hw, std::min(0.34, base_hw + 0.06 + 0.012 * std::max(0.0, current_speed_mps))) * margin_scale);
    apply_disparity_extender(fov_raw_buf_.data(), fov_ext_buf_.data(), n_fov, angle_inc, eff_hw, cfg_.disparity_thresh_m);

    std::size_t min_idx = 0;
    for (std::size_t i = 1; i < n_fov; ++i) {
        if (fov_raw_buf_[i] < fov_raw_buf_[min_idx]) min_idx = i;
    }
    const double r_min = std::max(0.12, static_cast<double>(fov_raw_buf_[min_idx]));

    masked_buf_ = fov_ext_buf_;
    if (r_min < 0.90) {
        const double b_scale = clamp_d((0.90 - r_min) / 0.25, 0.0, 1.0);
        const double eff_bw = 0.21 * b_scale;
        if (eff_bw >= 0.02) {
            const double b_ang = std::asin(std::min(0.90, eff_bw / r_min));
            const int b_rays = std::max(1, static_cast<int>(std::ceil(b_ang / std::max(1e-4, angle_inc))));
            const std::size_t lo = (min_idx > static_cast<std::size_t>(b_rays)) ? (min_idx - static_cast<std::size_t>(b_rays)) : 0;
            const std::size_t hi = std::min(n_fov, min_idx + static_cast<std::size_t>(b_rays) + 1);
            for (std::size_t i = lo; i < hi; ++i) {
                masked_buf_[i] = 0.0f;
            }
        }
    }

    // Corridor clearance
    auto sector_pct = [&](double a_lo_deg, double a_hi_deg, double pct, double fallback) -> double {
        pct_buf_.clear();
        const float lo = static_cast<float>(deg2rad(a_lo_deg));
        const float hi = static_cast<float>(deg2rad(a_hi_deg));
        for (std::size_t i = 0; i < num_rays; ++i) {
            if (angles_buf_[i] >= lo && angles_buf_[i] <= hi) {
                pct_buf_.push_back(proc_buf_[i]);
            }
        }
        return pct_buf_.empty() ? fallback : percentile_linear(pct_buf_, pct);
    };

    const double d_front = sector_pct(-11.0, 11.0, 20.0, 6.0);
    const double d_left = sector_pct(20.0, 65.0, 20.0, 1.2);
    const double d_right = sector_pct(-65.0, -20.0, 20.0, 1.2);
    const double corr_w_raw = std::max(0.5, d_left + d_right);
    const double center_bias = deg2rad(5.0) * ((d_left - d_right) / corr_w_raw);
    const double left_rep = deg2rad(16.0) * std::pow(std::max(0.0, (0.70 - d_left) / 0.70), 1.25);
    const double right_rep = deg2rad(16.0) * std::pow(std::max(0.0, (0.70 - d_right) / 0.70), 1.25);
    const double corridor_bias = center_bias + (right_rep - left_rep);
    const double d_lf = sector_pct(45.0, 105.0, 15.0, 3.0);
    const double d_rf = sector_pct(-105.0, -45.0, 15.0, 3.0);
    const double d_flank = std::min(d_lf, d_rf);
    const double d_front_q = sector_pct(-45.0, 45.0, 10.0, 3.0);
    const double corridor_width_m = std::max(0.5, std::min(d_left, d_lf) + std::min(d_right, d_rf));

    // Gap steering
    open_buf_.resize(n_fov);
    bool any_open = false;
    float max_masked = masked_buf_[0];
    for (std::size_t i = 0; i < n_fov; ++i) {
        if (masked_buf_[i] > max_masked) max_masked = masked_buf_[i];
        const bool ok = masked_buf_[i] > 1.50f;
        open_buf_[i] = ok ? 1 : 0;
        if (ok) any_open = true;
    }
    if (!any_open) {
        const float thr = std::max(0.35f, 0.60f * max_masked);
        for (std::size_t i = 0; i < n_fov; ++i) {
            const bool ok = masked_buf_[i] >= thr;
            open_buf_[i] = ok ? 1 : 0;
            if (ok) any_open = true;
        }
    }

    double raw_steer = 0.0;
    double passable_w = 0.0;
    bool is_blockade = false;
    if (!any_open) {
        is_blockade = (d_front < 2.0);
        std::size_t argm = 0;
        for (std::size_t i = 1; i < n_fov; ++i) {
            if (masked_buf_[i] > masked_buf_[argm]) argm = i;
        }
        raw_steer = static_cast<double>(fov_ang_buf_[argm]) + corridor_bias * 0.5;
        if (r_min < 1.35) {
            const double ab = static_cast<double>(fov_ang_buf_[min_idx]);
            if (std::abs(ab) < deg2rad(25.0)) {
                const double side = (std::abs(ab) >= deg2rad(3.0)) ? ((ab >= 0.0) ? 1.0 : -1.0) : ((d_left < d_right) ? 1.0 : -1.0);
                raw_steer -= side * deg2rad(16.0) * std::min(1.0, (1.35 - r_min) / 0.65);
            }
        }
    } else {
        const double ref_ang = 0.5 * prev_steer_rad_;
        int b0 = 0, b1 = 0;
        find_max_gap(open_buf_.data(), masked_buf_.data(), fov_ang_buf_.data(), n_fov, ref_ang, &b0, &b1);
        const int g_len = b1 - b0 + 1;
        if (g_len <= 0) {
            std::size_t argm = 0;
            for (std::size_t i = 1; i < n_fov; ++i) {
                if (fov_ext_buf_[i] > fov_ext_buf_[argm]) argm = i;
            }
            raw_steer = static_cast<double>(fov_ang_buf_[argm]) + corridor_bias;
        } else {
            pct_buf_.clear();
            for (int k = b0; k <= b1; ++k) {
                pct_buf_.push_back(masked_buf_[static_cast<std::size_t>(k)]);
            }
            const double gap_depth = std::min(6.0, percentile_linear(pct_buf_, 50.0));
            if (b0 > 0 && b1 < static_cast<int>(n_fov) - 1) {
                const double r_lo = std::max(0.10, static_cast<double>(fov_ext_buf_[static_cast<std::size_t>(b0 - 1)]));
                const double r_hi = std::max(0.10, static_cast<double>(fov_ext_buf_[static_cast<std::size_t>(b1 + 1)]));
                const double a_lo = static_cast<double>(fov_ang_buf_[static_cast<std::size_t>(b0 - 1)]);
                const double a_hi = static_cast<double>(fov_ang_buf_[static_cast<std::size_t>(b1 + 1)]);
                passable_w = std::min(12.0, std::hypot(r_hi * std::cos(a_hi) - r_lo * std::cos(a_lo),
                                                       r_hi * std::sin(a_hi) - r_lo * std::sin(a_lo)));
            } else {
                const double half_span = std::min(std::abs(static_cast<double>(fov_ang_buf_[static_cast<std::size_t>(b1)] - fov_ang_buf_[static_cast<std::size_t>(b0)])) * 0.5, deg2rad(75.0));
                passable_w = std::min(12.0, 2.0 * gap_depth * std::sin(half_span));
            }

            if (passable_w < 0.78 && d_front < 2.0) {
                is_blockade = true;
                raw_steer = corridor_bias;
                if (r_min < 1.35) {
                    const double ab = static_cast<double>(fov_ang_buf_[min_idx]);
                    if (std::abs(ab) < deg2rad(25.0)) {
                        const double side = (std::abs(ab) >= deg2rad(3.0)) ? ((ab >= 0.0) ? 1.0 : -1.0) : ((d_left < d_right) ? 1.0 : -1.0);
                        raw_steer -= side * deg2rad(16.0) * std::min(1.0, (1.35 - r_min) / 0.65);
                    }
                }
            } else {
                double max_wd = -1.0;
                int seed = b0;
                double wc_sum = 0.0;
                double wca_sum = 0.0;
                for (int k = b0; k <= b1; ++k) {
                    const double cap = std::min(6.0, static_cast<double>(masked_buf_[static_cast<std::size_t>(k)]));
                    const double ang = static_cast<double>(fov_ang_buf_[static_cast<std::size_t>(k)]);
                    const double wd = cap * (1.0 - 0.18 * (std::abs(ang - ref_ang) / fov_limit));
                    if (wd > max_wd) {
                        max_wd = wd;
                        seed = k;
                    }
                    const double c2 = cap * cap;
                    const double wc = c2 * c2 * c2;
                    wc_sum += wc;
                    wca_sum += wc * ang;
                }
                const double thresh = 0.94 * max_wd;
                int lo = seed;
                int hi = seed;
                while (lo > b0) {
                    const double cap = std::min(6.0, static_cast<double>(masked_buf_[static_cast<std::size_t>(lo - 1)]));
                    const double ang = static_cast<double>(fov_ang_buf_[static_cast<std::size_t>(lo - 1)]);
                    if (cap * (1.0 - 0.18 * (std::abs(ang - ref_ang) / fov_limit)) >= thresh) --lo;
                    else break;
                }
                while (hi < b1) {
                    const double cap = std::min(6.0, static_cast<double>(masked_buf_[static_cast<std::size_t>(hi + 1)]));
                    const double ang = static_cast<double>(fov_ang_buf_[static_cast<std::size_t>(hi + 1)]);
                    if (cap * (1.0 - 0.18 * (std::abs(ang - ref_ang) / fov_limit)) >= thresh) ++hi;
                    else break;
                }
                double pw_sum = 0.0;
                double pwa_sum = 0.0;
                for (int k = lo; k <= hi; ++k) {
                    const double cap = std::min(6.0, static_cast<double>(masked_buf_[static_cast<std::size_t>(k)]));
                    const double ang = static_cast<double>(fov_ang_buf_[static_cast<std::size_t>(k)]);
                    const double wd = cap * (1.0 - 0.18 * (std::abs(ang - ref_ang) / fov_limit));
                    pw_sum += wd;
                    pwa_sum += wd * ang;
                }
                const double best_ang = (pw_sum > 1e-6) ? (pwa_sum / pw_sum) : static_cast<double>(fov_ang_buf_[static_cast<std::size_t>(seed)]);
                const double gap_center_ang = (wc_sum > 1e-6) ? (wca_sum / wc_sum) : (0.5 * (static_cast<double>(fov_ang_buf_[static_cast<std::size_t>(b0)]) + static_cast<double>(fov_ang_buf_[static_cast<std::size_t>(b1)])));
                const double base_steer = 0.60 * best_ang + 0.40 * gap_center_ang;
                double bias_eff = corridor_bias;
                if (d_flank < 0.55 && std::abs(d_left - d_right) > 0.05) {
                    const double rep = deg2rad(5.0) * ((0.55 - d_flank) / 0.55);
                    bias_eff += (d_left > d_right) ? rep : -rep;
                }
                if (std::min(std::min(d_left, d_right), d_flank) >= 0.55 && gap_depth > 2.2 && (base_steer * bias_eff < 0.0)) {
                    const double att = clamp_d((std::abs(base_steer) - deg2rad(5.0)) / deg2rad(10.0), 0.0, 1.0);
                    bias_eff *= (1.0 - 0.70 * att);
                }
                raw_steer = base_steer + bias_eff;
            }
        }
    }

    const double steer_rad = smooth_and_limit_steer(raw_steer, dt_safe, r_min);
    const double steer_norm = clamp_d(steer_rad / std::max(0.05, cfg_.max_steer_rad), -1.0, 1.0);

    // Curved-corridor clearance
    const double corr_half = deg2rad(11.0);
    pct_buf_.clear();
    double cone_min = r_min;
    bool has_cone = false;
    for (std::size_t i = 0; i < num_rays; ++i) {
        const double a = static_cast<double>(angles_buf_[i]);
        if (a >= steer_rad - corr_half && a <= steer_rad + corr_half) {
            pct_buf_.push_back(proc_buf_[i]);
            if (!has_cone || static_cast<double>(proc_buf_[i]) < cone_min) {
                cone_min = static_cast<double>(proc_buf_[i]);
                has_cone = true;
            }
        }
    }
    const double d_corridor = pct_buf_.empty() ? r_min : percentile_linear(pct_buf_, 20.0);
    double d_min_corridor = cone_min;
    double d_curve_open = std::min(6.0, d_corridor);
    {
        const double front_oh = 0.5 * cfg_.car_length_m;
        const double kappa = std::tan(steer_rad) / cfg_.params.wheelbase_m;
        const double fwd_lim = deg2rad(55.0);
        bool any_tube = false;
        double tube_min = 1e9;
        bool any_pred = false;
        double pred_min = 1e9;
        for (std::size_t i = 0; i < num_rays; ++i) {
            const double ap = static_cast<double>(angles_buf_[i]);
            if (ap < -fwd_lim || ap > fwd_lim) continue;
            const double rp = static_cast<double>(proc_buf_[i]);
            const double xp = rp * std::cos(ap);
            const double yp = rp * std::sin(ap);
            double arc_err = 0.0;
            double oh_extra = 0.0;
            if (std::abs(kappa) > 1e-3) {
                const double rad_r = 1.0 / kappa;
                arc_err = std::abs(std::hypot(xp, yp - rad_r) - std::abs(rad_r));
                const double outer_r = std::hypot(front_oh, std::abs(rad_r) + 0.5 * cfg_.car_width_m + 0.04);
                oh_extra = std::max(0.0, outer_r - (std::abs(rad_r) + 0.5 * cfg_.car_width_m + 0.04));
            } else {
                arc_err = std::abs(yp - 0.5 * kappa * xp * xp);
            }
            const double tube_hw = 0.5 * cfg_.car_width_m + 0.02 + ((std::abs(steer_rad) > 0.08) ? oh_extra : 0.0);
            if (std::abs(steer_rad) > 0.06 && xp > 0.05 && rp < 2.2 && arc_err < tube_hw) {
                if (!any_tube || rp < tube_min) { tube_min = rp; any_tube = true; }
            }
            if (xp > 0.15 && arc_err < (0.30 + oh_extra)) {
                if (!any_pred || rp < pred_min) { pred_min = rp; any_pred = true; }
            }
        }
        if (any_tube) d_min_corridor = tube_min;
        if (any_pred) d_curve_open = std::min(6.0, pred_min);
    }

    // TTC brake
    const double v_eff_ttc = std::max(0.10, std::abs(current_speed_mps));
    const double ttc_sec = d_min_corridor / v_eff_ttc;
    const double v_pos = std::max(0.0, current_speed_mps);
    const double d_stop = v_pos * (cfg_.params.esc_lag_sec + dt_safe) + (v_pos * v_pos) / 16.0 + 0.25;
    const double d_gate = std::max(0.58, d_stop);
    bool is_emergency = false;
    if (ttc_sec < cfg_.ttc_brake_sec && current_speed_mps > 0.5) {
        if (d_min_corridor < d_gate || (passable_w < 0.55 && d_min_corridor < std::max(0.68, d_stop))) {
            is_emergency = true;
        }
    } else if (d_min_corridor < 0.27) {
        is_emergency = true;
    }

    out.steering_rad = steer_rad;
    out.steering_norm = steer_norm;
    out.ttc_sec = ttc_sec;
    out.min_front_dist_m = d_min_corridor;
    out.is_blockade = is_blockade ? 1 : 0;
    out.passable_width_m = passable_w;
    if (is_emergency) {
        last_cmd_throttle_ = -1.0;
        out.target_speed_mps = 0.0;
        out.throttle_norm = -1.0;
        out.brake_norm = 1.0;
        out.emergency_brake = 1;
        return out;
    }

    // Safe speed + friction circle
    const double lag_sec = cfg_.params.esc_lag_sec + dt_safe;
    const double lag_dist = std::max(0.0, current_speed_mps) * lag_sec;
    double dist_factor = std::min(1.0, std::max(0.20, d_corridor / cfg_.d_lookahead_m));
    if (passable_w >= 0.85 && d_corridor > 2.4 && r_min > 1.0) {
        dist_factor = std::max(dist_factor, 0.72);
    }
    const double steer_factor = std::exp(-cfg_.k_steer * std::abs(steer_rad));
    double v_target = is_blockade ? 1.20 : (cfg_.v_min_mps + (cfg_.v_max_mps - cfg_.v_min_mps) * steer_factor * dist_factor);
    v_target = std::min(v_target, std::sqrt(2.0 * 3.5 * std::max(0.10, d_corridor - 0.42 - lag_dist)));

    double c_dec = 3.80, c_mar = 0.55, trig = 4.50;
    if (corridor_width_m < 2.40) {
        const double t = clamp_d((corridor_width_m - 1.20) / 1.20, 0.0, 1.0);
        const double er = clamp_d((d_curve_open - 1.25) / 0.85, 0.0, 1.0);
        c_dec = 3.80 - 1.15 * (1.0 - t) * er;
        c_mar = 0.55 + 0.22 * (1.0 - t) * er;
        trig = 4.50 + 0.65 * (1.0 - t) + lag_dist;
    } else {
        const double t = clamp_d((corridor_width_m - 2.40) / 1.20, 0.0, 1.0);
        const double op = clamp_d((d_curve_open - 1.95) / 0.65, 0.0, 1.0);
        c_dec = 3.80 + 1.20 * t * op;
        c_mar = 0.55 - 0.10 * t * op;
        trig = 4.50 - 0.90 * t + lag_dist;
    }
    if (d_curve_open < trig) {
        v_target = std::min(v_target, std::sqrt(2.0 * c_dec * std::max(0.25, d_curve_open - c_mar - lag_dist)));
    }
    if (d_front_q < 1.35 && d_flank < 0.70) {
        double f_cap = std::min(2.85, 1.85 + 1.35 * std::max(0.0, d_front_q - 0.35));
        if (d_flank < 0.50) f_cap = std::min(f_cap, 2.30);
        v_target = std::min(v_target, f_cap);
    }

    const double mu_eff = std::max(0.15, has_mu_override ? mu_override : cfg_.tire_grip_mu);
    const double kappa_s = std::abs(std::tan(steer_rad)) / cfg_.params.wheelbase_m;
    const double a_max = std::max(1.0, mu_eff * cfg_.params.gravity);
    const double v_ss = std::sqrt(a_max / std::max(0.05, kappa_s));
    const double v_eff = std::min(v_target, v_ss);
    const double dt_eff = std::max(0.18, dt_safe + cfg_.params.esc_lag_sec);
    double a_lon = 0.0;
    if (v_eff < current_speed_mps - 0.05) {
        a_lon = std::min(0.80 * a_max, (current_speed_mps - v_eff) / dt_eff);
    } else if (v_eff > current_speed_mps + 0.05) {
        a_lon = std::min(4.5, (v_eff - current_speed_mps) / std::max(0.20, dt_eff));
    }
    const double long_sq = std::min(a_lon * a_lon, 0.70 * a_max * a_max);
    const double v_grip = std::sqrt(std::sqrt(std::max(0.5, a_max * a_max - long_sq)) / std::max(0.05, kappa_s));
    v_target = clamp_d(std::min(v_target, v_grip), 0.0, cfg_.v_max_mps);

    const double speed_err = v_target - current_speed_mps;
    double throttle_norm = 0.0;
    double brake_norm = 0.0;
    if (v_target <= 0.05) {
        brake_norm = clamp_d(0.35 + std::max(0.0, current_speed_mps) / 4.0, 0.35, 0.95);
    } else if (v_target < current_speed_mps - 0.35) {
        brake_norm = clamp_d((current_speed_mps - v_target) / 4.0, 0.15, 0.90);
    } else {
        throttle_norm = clamp_d((v_target / std::max(1.0, cfg_.v_max_mps)) * 0.55 + 0.18 * speed_err, 0.10, 0.95);
    }
    last_cmd_throttle_ = throttle_norm;
    out.target_speed_mps = v_target;
    out.throttle_norm = throttle_norm;
    out.brake_norm = brake_norm;
    return out;
}

}  // namespace rcsim
