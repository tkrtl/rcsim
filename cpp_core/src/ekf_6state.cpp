#include "rcsim/ekf_6state.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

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

bool FaultFilterState::filter(
    const double* values,
    std::size_t n,
    double predicted,
    int has_predicted,
    double innovation_var,
    double speed_mps,
    double* out_fused,
    int* out_accepted_count,
    int* out_zsmu_recommended) {
    if (n == 0 || values == nullptr) {
        *out_fused = has_predicted ? predicted : 0.0;
        *out_accepted_count = 0;
        *out_zsmu_recommended = (std::abs(speed_mps) < zsmu_speed_limit_mps) ? 1 : 0;
        return false;
    }

    const double var_safe = std::max(1e-6, innovation_var);
    std::vector<double> valid;
    valid.reserve(n);

    // Stage 1: Chi-square innovation spike rejection
    for (std::size_t i = 0; i < n; ++i) {
        const double val = values[i];
        if (!std::isfinite(val)) {
            continue;
        }
        if (has_predicted && std::isfinite(predicted)) {
            const double diff = val - predicted;
            const double chi2 = (diff * diff) / var_safe;
            if (chi2 > chi2_thresh) {
                ++total_rejected_spikes;
                continue;
            }
        }
        valid.push_back(val);
    }

    // Stage 2: AMZ Eq. (4) progressive variance-based drift isolation
    while (valid.size() >= 2) {
        double sum = 0.0;
        for (double v : valid) {
            sum += v;
        }
        const double mean_v = sum / static_cast<double>(valid.size());
        double sse = 0.0;
        for (double v : valid) {
            const double d = v - mean_v;
            sse += d * d;
        }
        if (sse <= variance_thresh) {
            break;
        }
        std::size_t worst_idx = 0;
        if (valid.size() == 2) {
            if (has_predicted && std::isfinite(predicted)) {
                worst_idx = (std::abs(valid[1] - predicted) > std::abs(valid[0] - predicted)) ? 1 : 0;
            } else {
                break;
            }
        } else {
            double worst_sq = -1.0;
            for (std::size_t i = 0; i < valid.size(); ++i) {
                const double d = valid[i] - mean_v;
                if (d * d > worst_sq) {
                    worst_sq = d * d;
                    worst_idx = i;
                }
            }
        }
        valid.erase(valid.begin() + static_cast<std::ptrdiff_t>(worst_idx));
        ++total_rejected_drifts;
    }

    if (!valid.empty()) {
        double sum = 0.0;
        for (double v : valid) {
            sum += v;
        }
        *out_fused = sum / static_cast<double>(valid.size());
    } else if (has_predicted && std::isfinite(predicted)) {
        *out_fused = predicted;
    } else {
        *out_fused = 0.0;
    }
    *out_accepted_count = static_cast<int>(valid.size());
    *out_zsmu_recommended =
        (valid.size() <= 1 && std::abs(speed_mps) < zsmu_speed_limit_mps) ? 1 : 0;
    return !valid.empty();
}

SixStateVehicleEKF::SixStateVehicleEKF(const VehicleParamsC& params) : params_(params) {
    speed_fd_.chi2_thresh = 9.21;
    speed_fd_.variance_thresh = 0.45;
    speed_fd_.zsmu_speed_limit_mps = 6.0;
    yaw_fd_.chi2_thresh = 9.21;
    yaw_fd_.variance_thresh = 0.35;
    yaw_fd_.zsmu_speed_limit_mps = 6.0;
    reset();
}

void SixStateVehicleEKF::reset(double x, double y, double psi,
                               double vx, double vy, double yaw_rate) {
    x_ = {x, y, wrap_angle(psi), vx, vy, yaw_rate};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            P_[i][j] = (i == j) ? 0.1 : 0.0;
        }
    }
    speed_fd_.reset();
    yaw_fd_.reset();
    last_steer_rad_ = 0.0;
    time_sec_ = 0.0;
    zsmu_count_ = 0;
    initialized_ = (std::abs(vx) > 1e-6) || (std::abs(yaw_rate) > 1e-6);
    mu_est_ = params_.mu_nom;
}

void SixStateVehicleEKF::set_mu_est(double mu_est) {
    if (!std::isfinite(mu_est)) {
        return;
    }
    const double clamped = clamp_d(mu_est, 0.35, 1.40);
    mu_est_ = 0.75 * mu_est_ + 0.25 * clamped;
}

VehicleStateC SixStateVehicleEKF::state() const {
    return VehicleStateC{x_[0], x_[1], x_[2], x_[3], x_[4], x_[5], last_steer_rad_, time_sec_};
}

int32_t SixStateVehicleEKF::total_faults_rejected() const {
    return speed_fd_.total_rejected_spikes + speed_fd_.total_rejected_drifts +
           yaw_fd_.total_rejected_spikes + yaw_fd_.total_rejected_drifts;
}

std::array<double, 6> SixStateVehicleEKF::step_model(
    const std::array<double, 6>& st, double dt, double steer_rad, double accel_mps2) const {
    const double x = st[0];
    const double y = st[1];
    const double psi = st[2];
    const double vx = st[3];
    const double vy = st[4];
    const double r = st[5];
    const double delta = clamp_d(steer_rad, -params_.max_steer_rad, params_.max_steer_rad);
    const double L = std::max(0.15, params_.lf_m + params_.lr_m);
    const double vx_cap = std::max(25.0, params_.v_max_mps + 5.0);
    const double vx_next = clamp_d(vx + accel_mps2 * dt, -3.0, vx_cap);

    const double tan_d = std::tan(delta);
    const double r_kin = (vx / L) * tan_d;
    const double vy_kin = (params_.lr_m / L) * vx * tan_d;
    const double blend = clamp_d((std::abs(vx) - vx_blend_min_) / (vx_blend_max_ - vx_blend_min_), 0.0, 1.0);

    double vy_dyn = vy_kin;
    double r_dyn = r_kin;
    if (blend > 0.0 && std::abs(vx) > 0.5) {
        const double vx_s = std::copysign(std::max(0.5, std::abs(vx)), vx);
        const double f_zf = params_.mass_kg * params_.gravity * (params_.lr_m / L);
        const double f_zr = params_.mass_kg * params_.gravity * (params_.lf_m / L);
        const double cf = mu_est_ * params_.C_Sf * f_zf;
        const double cr = mu_est_ * params_.C_Sr * f_zr;
        const double m = std::max(0.5, params_.mass_kg);
        const double Iz = std::max(0.01, params_.Iz_kgm2);

        const double alpha_f = delta - (vy + params_.lf_m * r) / vx_s;
        const double alpha_r = -(vy - params_.lr_m * r) / vx_s;
        const double fy_f = cf * clamp_d(alpha_f, -0.45, 0.45);
        const double fy_r = cr * clamp_d(alpha_r, -0.45, 0.45);
        const double cos_d = std::cos(delta);

        const double f_vy = (fy_f * cos_d + fy_r) / m - vx_s * r;
        const double f_r = (params_.lf_m * fy_f * cos_d - params_.lr_m * fy_r) / Iz;

        const double j00 = -(cf * cos_d + cr) / (m * vx_s);
        const double j01 = -(params_.lf_m * cf * cos_d - params_.lr_m * cr) / (m * vx_s) - vx_s;
        const double j10 = -(params_.lf_m * cf * cos_d - params_.lr_m * cr) / (Iz * vx_s);
        const double j11 = -(params_.lf_m * params_.lf_m * cf * cos_d + params_.lr_m * params_.lr_m * cr) / (Iz * vx_s);

        const double a00 = 1.0 - dt * j00;
        const double a01 = -dt * j01;
        const double a10 = -dt * j10;
        const double a11 = 1.0 - dt * j11;
        const double det = a00 * a11 - a01 * a10;
        if (std::abs(det) > 1e-9) {
            const double rhs0 = dt * f_vy;
            const double rhs1 = dt * f_r;
            const double dvy = (a11 * rhs0 - a01 * rhs1) / det;
            const double dr = (-a10 * rhs0 + a00 * rhs1) / det;
            vy_dyn = clamp_d(vy + dvy, -4.0, 4.0);
            r_dyn = clamp_d(r + dr, -8.0, 8.0);
        }
    }

    const double vy_next = (1.0 - blend) * vy_kin + blend * vy_dyn;
    const double r_next = (1.0 - blend) * r_kin + blend * r_dyn;

    const double psi_mid = psi + 0.5 * r_next * dt;
    const double cos_p = std::cos(psi_mid);
    const double sin_p = std::sin(psi_mid);
    const double vx_mid = 0.5 * (vx + vx_next);
    const double vy_mid = 0.5 * (vy + vy_next);
    const double x_next = x + (vx_mid * cos_p - vy_mid * sin_p) * dt;
    const double y_next = y + (vx_mid * sin_p + vy_mid * cos_p) * dt;
    const double psi_next = wrap_angle(psi + r_next * dt);
    return {x_next, y_next, psi_next, vx_next, vy_next, r_next};
}

VehicleStateC SixStateVehicleEKF::predict(double dt, double steer_rad, double accel_mps2) {
    const double dt_safe = clamp_d(dt, 0.0, 0.25);
    last_steer_rad_ = clamp_d(steer_rad, -params_.max_steer_rad, params_.max_steer_rad);
    if (dt_safe <= 1e-9) {
        return state();
    }

    const auto x0 = x_;
    const auto x_pred = step_model(x0, dt_safe, last_steer_rad_, accel_mps2);

    double F[6][6];
    constexpr double eps = 1e-4;
    for (int j = 0; j < 6; ++j) {
        auto xp = x0;
        xp[static_cast<std::size_t>(j)] += eps;
        const auto xj = step_model(xp, dt_safe, last_steer_rad_, accel_mps2);
        for (int i = 0; i < 6; ++i) {
            double diff = xj[static_cast<std::size_t>(i)] - x_pred[static_cast<std::size_t>(i)];
            if (i == 2) {
                diff = wrap_angle(diff);
            }
            F[i][j] = diff / eps;
        }
    }

    double FP[6][6];
    for (int i = 0; i < 6; ++i) {
        for (int k = 0; k < 6; ++k) {
            double sum = 0.0;
            for (int m = 0; m < 6; ++m) {
                sum += F[i][m] * P_[m][k];
            }
            FP[i][k] = sum;
        }
    }
    double P_new[6][6];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            double sum = 0.0;
            for (int k = 0; k < 6; ++k) {
                sum += FP[i][k] * F[j][k];
            }
            if (i == j) {
                sum += q_diag_[static_cast<std::size_t>(i)] * dt_safe;
            }
            P_new[i][j] = sum;
        }
    }
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            P_[i][j] = 0.5 * (P_new[i][j] + P_new[j][i]);
        }
    }

    x_ = x_pred;
    time_sec_ += dt_safe;
    return state();
}

void SixStateVehicleEKF::kalman_update_scalar(int idx, double meas, double meas_var, bool do_wrap) {
    const double r_var = std::max(1e-6, meas_var);
    double innov = meas - x_[static_cast<std::size_t>(idx)];
    if (do_wrap) {
        innov = wrap_angle(innov);
    }
    const double s = P_[idx][idx] + r_var;
    if (s <= 1e-12) {
        return;
    }
    double K[6];
    for (int i = 0; i < 6; ++i) {
        K[i] = P_[i][idx] / s;
        x_[static_cast<std::size_t>(i)] += K[i] * innov;
    }
    x_[2] = wrap_angle(x_[2]);

    double IKH[6][6];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            IKH[i][j] = ((i == j) ? 1.0 : 0.0) - ((j == idx) ? K[i] : 0.0);
        }
    }
    double tmp[6][6];
    for (int i = 0; i < 6; ++i) {
        for (int k = 0; k < 6; ++k) {
            double sum = 0.0;
            for (int m = 0; m < 6; ++m) {
                sum += IKH[i][m] * P_[m][k];
            }
            tmp[i][k] = sum;
        }
    }
    double P_new[6][6];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            double sum = 0.0;
            for (int k = 0; k < 6; ++k) {
                sum += tmp[i][k] * IKH[j][k];
            }
            P_new[i][j] = sum + K[i] * K[j] * r_var;
        }
    }
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            P_[i][j] = 0.5 * (P_new[i][j] + P_new[j][i]);
        }
    }
}

int32_t SixStateVehicleEKF::update_sensors(
    const double* speed_vals, std::size_t n_speed,
    const double* yaw_vals, std::size_t n_yaw,
    double steer_rad,
    const double* pose_meas,
    double r_speed,
    double r_yaw,
    double r_px,
    double r_py,
    double r_ppsi) {
    if (!initialized_) {
        if (pose_meas != nullptr) {
            if (std::isfinite(pose_meas[0])) x_[0] = pose_meas[0];
            if (std::isfinite(pose_meas[1])) x_[1] = pose_meas[1];
            if (std::isfinite(pose_meas[2])) x_[2] = wrap_angle(pose_meas[2]);
        }
        if (speed_vals != nullptr && n_speed > 0) {
            double sum = 0.0;
            int cnt = 0;
            for (std::size_t i = 0; i < n_speed; ++i) {
                if (std::isfinite(speed_vals[i])) {
                    sum += speed_vals[i];
                    ++cnt;
                }
            }
            if (cnt > 0) x_[3] = sum / static_cast<double>(cnt);
        }
        if (yaw_vals != nullptr && n_yaw > 0) {
            double sum = 0.0;
            int cnt = 0;
            for (std::size_t i = 0; i < n_yaw; ++i) {
                if (std::isfinite(yaw_vals[i])) {
                    sum += yaw_vals[i];
                    ++cnt;
                }
            }
            if (cnt > 0) x_[5] = sum / static_cast<double>(cnt);
        }
        initialized_ = true;
        return 0;
    }

    int zsmu_needed = 0;
    if (speed_vals != nullptr && n_speed > 0) {
        double fused = 0.0;
        int n_acc = 0;
        int z_rec = 0;
        const bool ok = speed_fd_.filter(
            speed_vals, n_speed, x_[3], 1, std::max(0.25, P_[3][3] + r_speed), x_[3],
            &fused, &n_acc, &z_rec);
        if (ok && n_acc > 0) {
            kalman_update_scalar(3, fused, r_speed / static_cast<double>(n_acc), false);
        }
        if (z_rec) zsmu_needed = 1;
    }

    if (yaw_vals != nullptr && n_yaw > 0) {
        double fused = 0.0;
        int n_acc = 0;
        int z_rec = 0;
        const double mu_drop = std::max(0.0, params_.mu_nom - mu_est_);
        const double inv_var = std::max(0.35, P_[5][5] + r_yaw + 0.08 * std::abs(x_[3]) + 0.25 * mu_drop);
        const bool ok = yaw_fd_.filter(
            yaw_vals, n_yaw, x_[5], 1, inv_var, x_[3],
            &fused, &n_acc, &z_rec);
        if (ok && n_acc > 0) {
            kalman_update_scalar(5, fused, r_yaw / static_cast<double>(n_acc), false);
        }
        if (z_rec) zsmu_needed = 1;
    }

    if (pose_meas != nullptr) {
        if (std::isfinite(pose_meas[0])) kalman_update_scalar(0, pose_meas[0], r_px, false);
        if (std::isfinite(pose_meas[1])) kalman_update_scalar(1, pose_meas[1], r_py, false);
        if (std::isfinite(pose_meas[2])) kalman_update_scalar(2, pose_meas[2], r_ppsi, true);
    }

    int32_t zsmu_applied = 0;
    if (zsmu_needed && std::abs(x_[3]) < speed_fd_.zsmu_speed_limit_mps) {
        const double L = std::max(0.15, params_.lf_m + params_.lr_m);
        const double d = clamp_d(steer_rad, -params_.max_steer_rad, params_.max_steer_rad);
        const double vy_kin = (params_.lr_m / L) * x_[3] * std::tan(d);
        kalman_update_scalar(4, vy_kin, 0.08, false);
        ++zsmu_count_;
        zsmu_applied = 1;
    }
    return zsmu_applied;
}

void SixStateVehicleEKF::deskew_scan(
    const float* ranges_in,
    const float* angles_in,
    std::size_t n,
    double scan_duration_sec,
    float* ranges_out,
    float* angles_out) const {
    if (ranges_in == nullptr || angles_in == nullptr || ranges_out == nullptr || angles_out == nullptr) {
        return;
    }
    const double vx = x_[3];
    const double yr = x_[5];
    if (scan_duration_sec <= 1e-6 || n < 2 || (std::abs(vx) <= 1e-4 && std::abs(yr) <= 1e-4)) {
        for (std::size_t i = 0; i < n; ++i) {
            ranges_out[i] = ranges_in[i];
            angles_out[i] = angles_in[i];
        }
        return;
    }

    const double inv_n1 = 1.0 / static_cast<double>(n - 1);
    for (std::size_t i = 0; i < n; ++i) {
        const float r_raw = ranges_in[i];
        const float a_raw = angles_in[i];
        if (!std::isfinite(r_raw) || r_raw <= 0.03f) {
            ranges_out[i] = r_raw;
            angles_out[i] = a_raw;
            continue;
        }
        const double t_frac = static_cast<double>(i) * inv_n1;
        const double dt_ray = (-0.5 + t_frac) * scan_duration_sec;
        const double dtheta = yr * dt_ray;
        const double dx = vx * dt_ray * std::cos(0.5 * dtheta);
        const double dy = vx * dt_ray * std::sin(0.5 * dtheta);
        const double rf = static_cast<double>(r_raw);
        const double af = static_cast<double>(a_raw) + dtheta;
        const double xe = dx + rf * std::cos(af);
        const double ye = dy + rf * std::sin(af);
        ranges_out[i] = static_cast<float>(std::hypot(xe, ye));
        angles_out[i] = static_cast<float>(std::atan2(ye, xe));
    }
}

}  // namespace rcsim
