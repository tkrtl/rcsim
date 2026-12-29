#include "rcsim/amcl_localizer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace rcsim {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double wrap_angle(double a) {
    double r = std::fmod(a + kPi, 2.0 * kPi);
    if (r < 0.0) r += 2.0 * kPi;
    return r - kPi;
}

inline double clamp_d(double v, double lo, double hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

}  // namespace

void amcl_score_particles_batch(
    const double* particles,
    int32_t n_particles,
    const double* r_sub,
    const double* a_sub,
    int32_t n_rays,
    const double* probs,
    const double* field,
    double origin_x,
    double origin_y,
    double resolution_m,
    int32_t nx,
    int32_t ny,
    double* out_log_like,
    double* out_mean_obs) {
    if (particles == nullptr || r_sub == nullptr || a_sub == nullptr ||
        probs == nullptr || field == nullptr || out_log_like == nullptr ||
        out_mean_obs == nullptr || n_particles <= 0 || n_rays <= 0 ||
        nx <= 0 || ny <= 0) {
        return;
    }
    const double inv_res = 1.0 / std::max(1e-6, resolution_m);
    const double inv_nr = 1.0 / static_cast<double>(n_rays);

    for (int32_t i = 0; i < n_particles; ++i) {
        const double px = particles[3 * i + 0];
        const double py = particles[3 * i + 1];
        const double pth = particles[3 * i + 2];

        const int32_t pgx = static_cast<int32_t>(std::floor((px - origin_x) * inv_res));
        const int32_t pgy = static_cast<int32_t>(std::floor((py - origin_y) * inv_res));
        double pose_prior = 0.05;
        if (pgx >= 0 && pgx < nx && pgy >= 0 && pgy < ny) {
            if (probs[pgy * nx + pgx] < 0.55) pose_prior = 1.0;
        }

        double sum_log = 0.0;
        for (int32_t j = 0; j < n_rays; ++j) {
            const double wa = pth + a_sub[j];
            const double ex = px + r_sub[j] * std::cos(wa);
            const double ey = py + r_sub[j] * std::sin(wa);
            const int32_t gx = static_cast<int32_t>(std::floor((ex - origin_x) * inv_res));
            const int32_t gy = static_cast<int32_t>(std::floor((ey - origin_y) * inv_res));
            double sc = 0.0;
            if (gx >= 0 && gx < nx && gy >= 0 && gy < ny) {
                sc = field[gy * nx + gx];
            }
            sum_log += std::log(0.90 * sc + 0.10);
        }

        out_log_like[i] = 0.35 * sum_log + std::log(pose_prior);
        out_mean_obs[i] = std::exp(sum_log * inv_nr) * pose_prior;
    }
}

AMCLocalizer::AMCLocalizer(const AMCLConfigC& cfg) : cfg_(cfg) {
    n_ = std::max(16, std::min(2000, static_cast<int32_t>(cfg_.num_particles)));
    cfg_.alpha_slow = clamp_d(cfg_.alpha_slow > 0.0 ? cfg_.alpha_slow : 0.015, 1e-4, 0.5);
    cfg_.alpha_fast = clamp_d(cfg_.alpha_fast > 0.0 ? cfg_.alpha_fast : 0.18, 1e-3, 0.9);
    rng_.seed(cfg_.seed == 0 ? 42ULL : cfg_.seed);

    particles_.assign(static_cast<std::size_t>(n_) * 3, 0.0);
    weights_.assign(static_cast<std::size_t>(n_), 1.0 / static_cast<double>(n_));
    log_w_buf_.assign(static_cast<std::size_t>(n_), 0.0);
    log_l_buf_.assign(static_cast<std::size_t>(n_), 0.0);
    mean_o_buf_.assign(static_cast<std::size_t>(n_), 0.0);
    part_tmp_.assign(static_cast<std::size_t>(n_) * 3, 0.0);
    cumsum_buf_.assign(static_cast<std::size_t>(n_), 0.0);
    r_sub_buf_.reserve(128);
    a_sub_buf_.reserve(128);
}

void AMCLocalizer::set_map(
    const double* probs,
    const double* field,
    int32_t nx,
    int32_t ny,
    double origin_x,
    double origin_y,
    double resolution_m) {
    if (probs == nullptr || field == nullptr || nx <= 0 || ny <= 0) return;
    nx_ = nx;
    ny_ = ny;
    origin_x_ = origin_x;
    origin_y_ = origin_y;
    resolution_m_ = std::max(1e-4, resolution_m);
    const std::size_t total = static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_);
    probs_.assign(probs, probs + total);
    field_.assign(field, field + total);
    free_cells_x_.clear();
    free_cells_y_.clear();
    for (int32_t y = 0; y < ny_; ++y) {
        for (int32_t x = 0; x < nx_; ++x) {
            if (probs_[static_cast<std::size_t>(y) * nx_ + x] < 0.40) {
                free_cells_x_.push_back(x);
                free_cells_y_.push_back(y);
            }
        }
    }
    has_map_ = true;
}

void AMCLocalizer::set_occupancy_grid_i8(
    const int8_t* occ_i8,
    int32_t nx,
    int32_t ny,
    double origin_x,
    double origin_y,
    double resolution_m,
    double sigma_hit_m) {
    if (occ_i8 == nullptr || nx <= 0 || ny <= 0) return;
    const std::size_t total = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    probs_.assign(total, 0.5);
    std::vector<double> dist(total, 1e9);
    free_cells_x_.clear();
    free_cells_y_.clear();

    for (int32_t y = 0; y < ny; ++y) {
        for (int32_t x = 0; x < nx; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * nx + x;
            const int8_t v = occ_i8[idx];
            if (v < 0) {
                probs_[idx] = 0.5;
            } else {
                const double p = clamp_d(static_cast<double>(v) / 100.0, 0.0, 1.0);
                probs_[idx] = p;
                if (p >= 0.55) dist[idx] = 0.0;
                else if (p < 0.40) {
                    free_cells_x_.push_back(x);
                    free_cells_y_.push_back(y);
                }
            }
        }
    }

    // Fast 2-pass chamfer 3-4 distance transform (zero external OpenCV/SciPy dependency!)
    const double res = std::max(1e-4, resolution_m);
    const double d_ortho = res;
    const double d_diag = res * 1.41421356237;
    for (int32_t y = 0; y < ny; ++y) {
        for (int32_t x = 0; x < nx; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * nx + x;
            double d = dist[idx];
            if (x > 0) d = std::min(d, dist[idx - 1] + d_ortho);
            if (y > 0) {
                d = std::min(d, dist[idx - nx] + d_ortho);
                if (x > 0) d = std::min(d, dist[idx - nx - 1] + d_diag);
                if (x + 1 < nx) d = std::min(d, dist[idx - nx + 1] + d_diag);
            }
            dist[idx] = d;
        }
    }
    for (int32_t y = ny - 1; y >= 0; --y) {
        for (int32_t x = nx - 1; x >= 0; --x) {
            const std::size_t idx = static_cast<std::size_t>(y) * nx + x;
            double d = dist[idx];
            if (x + 1 < nx) d = std::min(d, dist[idx + 1] + d_ortho);
            if (y + 1 < ny) {
                d = std::min(d, dist[idx + nx] + d_ortho);
                if (x + 1 < nx) d = std::min(d, dist[idx + nx + 1] + d_diag);
                if (x > 0) d = std::min(d, dist[idx + nx - 1] + d_diag);
            }
            dist[idx] = d;
        }
    }

    const double inv_2s2 = 1.0 / (2.0 * std::max(0.02, sigma_hit_m) * std::max(0.02, sigma_hit_m));
    field_.resize(total);
    for (std::size_t i = 0; i < total; ++i) {
        const double d = dist[i];
        field_[i] = (d > 1e6) ? 0.0 : std::exp(-(d * d) * inv_2s2);
    }

    nx_ = nx;
    ny_ = ny;
    origin_x_ = origin_x;
    origin_y_ = origin_y;
    resolution_m_ = res;
    has_map_ = true;
}

void AMCLocalizer::initialize_around(
    double x, double y, double theta, double std_xy, double std_theta) {
    std::normal_distribution<double> nxy(0.0, std::max(1e-4, std_xy));
    std::normal_distribution<double> nth(0.0, std::max(1e-4, std_theta));
    for (int32_t i = 0; i < n_; ++i) {
        particles_[3 * i + 0] = x + nxy(rng_);
        particles_[3 * i + 1] = y + nxy(rng_);
        particles_[3 * i + 2] = wrap_angle(theta + nth(rng_));
        weights_[i] = 1.0 / static_cast<double>(n_);
    }
    w_slow_ = 0.0;
    w_fast_ = 0.0;
    w_init_ = false;
    kidnap_recoveries_ = 0;
}

void AMCLocalizer::predict(
    double v_mps, double yaw_rate_rps, double dt,
    double pos_noise_xy, double pos_noise_theta) {
    if (!std::isfinite(v_mps) || !std::isfinite(yaw_rate_rps) || !std::isfinite(dt) || dt <= 0.0) {
        return;
    }
    std::normal_distribution<double> nxy(0.0, std::max(1e-5, pos_noise_xy));
    std::normal_distribution<double> nth(0.0, std::max(1e-5, pos_noise_theta));
    const double ds = v_mps * dt;
    const double dth = yaw_rate_rps * dt;
    for (int32_t i = 0; i < n_; ++i) {
        const double th = particles_[3 * i + 2];
        const double th_mid = th + 0.5 * dth;
        particles_[3 * i + 0] += ds * std::cos(th_mid) + nxy(rng_);
        particles_[3 * i + 1] += ds * std::sin(th_mid) + nxy(rng_);
        particles_[3 * i + 2] = wrap_angle(th + dth + nth(rng_));
    }
}

void AMCLocalizer::reseed_free_space(
    const std::vector<int32_t>& indices,
    const double* r_sub, const double* a_sub, int32_t n_sub) {
    if (free_cells_x_.empty() || indices.empty()) return;
    std::uniform_int_distribution<std::size_t> cell_dist(0, free_cells_x_.size() - 1);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);
    std::uniform_real_distribution<double> uni_hdg(-kPi, kPi);
    const double inv_res = 1.0 / std::max(1e-6, resolution_m_);

    for (int32_t idx : indices) {
        const std::size_t ci = cell_dist(rng_);
        const double cx = origin_x_ + (static_cast<double>(free_cells_x_[ci]) + uni01(rng_)) * resolution_m_;
        const double cy = origin_y_ + (static_cast<double>(free_cells_y_[ci]) + uni01(rng_)) * resolution_m_;
        double best_h = uni_hdg(rng_);
        if (r_sub != nullptr && a_sub != nullptr && n_sub >= 4) {
            double best_s = -1e18;
            const int32_t stride = std::max(1, n_sub / 8);
            for (int hi = 0; hi < 8; ++hi) {
                const double h = -kPi + (2.0 * kPi * hi) / 8.0;
                double s_acc = 0.0;
                for (int32_t j = 0; j < n_sub; j += stride) {
                    const double wa = h + a_sub[j];
                    const int32_t gx = static_cast<int32_t>(std::floor((cx + r_sub[j] * std::cos(wa) - origin_x_) * inv_res));
                    const int32_t gy = static_cast<int32_t>(std::floor((cy + r_sub[j] * std::sin(wa) - origin_y_) * inv_res));
                    const double sc = (gx >= 0 && gx < nx_ && gy >= 0 && gy < ny_) ? field_[gy * nx_ + gx] : 0.0;
                    s_acc += std::log(0.90 * sc + 0.10);
                }
                if (s_acc > best_s) {
                    best_s = s_acc;
                    best_h = h;
                }
            }
        }
        particles_[3 * idx + 0] = cx;
        particles_[3 * idx + 1] = cy;
        particles_[3 * idx + 2] = wrap_angle(best_h);
    }
    ++kidnap_recoveries_;
}

void AMCLocalizer::systematic_resample(
    double n_eff, double p_rand,
    const double* r_sub, const double* a_sub, int32_t n_sub) {
    std::uniform_real_distribution<double> uni01(0.0, 1.0);
    double acc = 0.0;
    for (int32_t i = 0; i < n_; ++i) {
        acc += weights_[i];
        cumsum_buf_[i] = acc;
    }
    cumsum_buf_[n_ - 1] = 1.0;

    const double u0 = uni01(rng_) / static_cast<double>(n_);
    int32_t c_idx = 0;
    for (int32_t i = 0; i < n_; ++i) {
        const double pos = u0 + static_cast<double>(i) / static_cast<double>(n_);
        while (c_idx + 1 < n_ && cumsum_buf_[c_idx] < pos) ++c_idx;
        part_tmp_[3 * i + 0] = particles_[3 * c_idx + 0];
        part_tmp_[3 * i + 1] = particles_[3 * c_idx + 1];
        part_tmp_[3 * i + 2] = particles_[3 * c_idx + 2];
    }

    const double collapse = clamp_d(1.0 - n_eff / static_cast<double>(n_), 0.0, 1.0);
    std::normal_distribution<double> jxy(0.0, 0.012 + 0.032 * collapse);
    std::normal_distribution<double> jth(0.0, 0.010 + 0.025 * collapse);
    for (int32_t i = 0; i < n_; ++i) {
        particles_[3 * i + 0] = part_tmp_[3 * i + 0] + jxy(rng_);
        particles_[3 * i + 1] = part_tmp_[3 * i + 1] + jxy(rng_);
        particles_[3 * i + 2] = wrap_angle(part_tmp_[3 * i + 2] + jth(rng_));
    }

    if (p_rand > 0.0 && !free_cells_x_.empty()) {
        std::vector<int32_t> reseed_idx;
        const double p_cap = std::min(0.65, p_rand);
        for (int32_t i = 0; i < n_; ++i) {
            if (uni01(rng_) < p_cap) reseed_idx.push_back(i);
        }
        if (!reseed_idx.empty()) reseed_free_space(reseed_idx, r_sub, a_sub, n_sub);
    }

    std::fill(weights_.begin(), weights_.end(), 1.0 / static_cast<double>(n_));
}

void AMCLocalizer::update(
    const double* ranges,
    const double* angles,
    int32_t n_rays,
    double max_range_m,
    int32_t subsample,
    const uint8_t* ignore_mask) {
    if (!has_map_ || ranges == nullptr || angles == nullptr || n_rays <= 0) return;

    r_sub_buf_.clear();
    a_sub_buf_.clear();
    const double max_ok = max_range_m - 0.15;
    const int32_t stride = std::max(1, subsample);
    int32_t valid_seen = 0;
    for (int32_t i = 0; i < n_rays; ++i) {
        if (ignore_mask != nullptr && ignore_mask[i] != 0) continue;
        const double r = ranges[i];
        const double a = angles[i];
        if (!std::isfinite(r) || !std::isfinite(a) || r <= 0.05 || r >= max_ok) continue;
        if ((valid_seen % stride) == 0) {
            r_sub_buf_.push_back(r);
            a_sub_buf_.push_back(a);
        }
        ++valid_seen;
    }
    const int32_t n_sub = static_cast<int32_t>(r_sub_buf_.size());
    if (n_sub == 0) return;

    amcl_score_particles_batch(
        particles_.data(), n_,
        r_sub_buf_.data(), a_sub_buf_.data(), n_sub,
        probs_.data(), field_.data(),
        origin_x_, origin_y_, resolution_m_, nx_, ny_,
        log_l_buf_.data(), mean_o_buf_.data());

    double max_lw = -std::numeric_limits<double>::infinity();
    for (int32_t i = 0; i < n_; ++i) {
        const double lw = std::log(std::max(weights_[i], 1e-300)) + log_l_buf_[i];
        log_w_buf_[i] = lw;
        if (lw > max_lw) max_lw = lw;
    }
    double w_sum = 0.0;
    for (int32_t i = 0; i < n_; ++i) {
        const double wi = std::exp(log_w_buf_[i] - max_lw);
        weights_[i] = wi;
        w_sum += wi;
    }
    if (!std::isfinite(w_sum) || w_sum <= 0.0) {
        std::fill(weights_.begin(), weights_.end(), 1.0 / static_cast<double>(n_));
        return;
    }
    double w_avg = 0.0;
    double w_sq = 0.0;
    for (int32_t i = 0; i < n_; ++i) {
        weights_[i] /= w_sum;
        w_avg += weights_[i] * mean_o_buf_[i];
        w_sq += weights_[i] * weights_[i];
    }

    if (!w_init_) {
        w_slow_ = w_avg;
        w_fast_ = w_avg;
        w_init_ = true;
    } else {
        w_slow_ += cfg_.alpha_slow * (w_avg - w_slow_);
        w_fast_ += cfg_.alpha_fast * (w_avg - w_fast_);
    }

    double p_rand = 0.0;
    if (w_slow_ > 1e-6) {
        const double ratio_drop = std::max(0.0, 1.0 - w_fast_ / w_slow_);
        if (ratio_drop > 0.22 && w_fast_ < 0.68) p_rand = std::min(0.65, ratio_drop);
    }

    const double n_eff = 1.0 / std::max(1e-12, w_sq);
    if (n_eff < 0.65 * static_cast<double>(n_) || p_rand > 0.0) {
        systematic_resample(n_eff, p_rand, r_sub_buf_.data(), a_sub_buf_.data(), n_sub);
    }
}

AMCLPoseC AMCLocalizer::estimate_pose(double cluster_radius_m) const {
    AMCLPoseC out{};
    out.w_slow = w_slow_;
    out.w_fast = w_fast_;
    out.kidnap_recoveries = kidnap_recoveries_;
    if (n_ <= 0) return out;

    const double r2 = cluster_radius_m * cluster_radius_m;
    int32_t best_i = 0;
    double best_cw = -1.0;
    for (int32_t i = 0; i < n_; ++i) {
        const double xi = particles_[3 * i + 0];
        const double yi = particles_[3 * i + 1];
        const double ti = particles_[3 * i + 2];
        double cw = 0.0;
        for (int32_t j = 0; j < n_; ++j) {
            const double dx = xi - particles_[3 * j + 0];
            const double dy = yi - particles_[3 * j + 1];
            if (dx * dx + dy * dy <= r2 && std::abs(wrap_angle(ti - particles_[3 * j + 2])) <= 0.65) {
                cw += weights_[j];
            }
        }
        if (cw > best_cw) {
            best_cw = cw;
            best_i = i;
        }
    }

    const double bx = particles_[3 * best_i + 0];
    const double by = particles_[3 * best_i + 1];
    const double bt = particles_[3 * best_i + 2];
    double w_tot = 0.0, sx = 0.0, sy = 0.0, ss = 0.0, sc = 0.0;
    for (int32_t j = 0; j < n_; ++j) {
        const double dx = particles_[3 * j + 0] - bx;
        const double dy = particles_[3 * j + 1] - by;
        if (dx * dx + dy * dy <= r2 && std::abs(wrap_angle(particles_[3 * j + 2] - bt)) <= 0.65) {
            const double w = weights_[j];
            w_tot += w;
            sx += w * particles_[3 * j + 0];
            sy += w * particles_[3 * j + 1];
            ss += w * std::sin(particles_[3 * j + 2]);
            sc += w * std::cos(particles_[3 * j + 2]);
        }
    }
    if (w_tot > 0.0) {
        out.x = sx / w_tot;
        out.y = sy / w_tot;
        out.theta = std::atan2(ss / w_tot, sc / w_tot);
    } else {
        out.x = bx;
        out.y = by;
        out.theta = bt;
    }
    return out;
}

}  // namespace rcsim
