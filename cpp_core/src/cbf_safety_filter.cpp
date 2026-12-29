#include "rcsim/cbf_safety_filter.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace rcsim {

namespace {

inline double clamp_d(double v, double lo, double hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

struct HalfSpace2D {
    // a * delta + b * accel >= c
    double a;
    double b;
    double c;
};

}  // namespace

CBFSafetyFilter::CBFSafetyFilter(const CBFConfigC& cfg) : cfg_(cfg) {
    cfg_.wheelbase_m = std::max(0.15, cfg_.wheelbase_m);
    cfg_.car_width_m = std::max(0.15, cfg_.car_width_m);
    cfg_.car_length_m = std::max(0.20, cfg_.car_length_m);
    cfg_.safety_margin_m = std::max(0.02, cfg_.safety_margin_m);
    cfg_.alpha_cbf = std::max(0.2, cfg_.alpha_cbf);
    cfg_.w_steer = std::max(0.1, cfg_.w_steer);
    cfg_.w_accel = std::max(0.05, cfg_.w_accel);
    cfg_.a_max = std::max(0.5, cfg_.a_max);
    cfg_.a_brake = std::max(1.0, cfg_.a_brake);
    cfg_.d_stop_buffer_m = std::max(0.05, cfg_.d_stop_buffer_m);
}

CBFResultC CBFSafetyFilter::filter(
    double steer_nom,
    double accel_nom,
    double speed_mps,
    double s_min,
    double s_max,
    double dt,
    double mu_est,
    double d_left_wall,
    double d_right_wall,
    double d_front_obs,
    double rival_dx,
    double rival_dy,
    double rival_vx_rel,
    int32_t has_rival) {
    CBFResultC res{};
    if (!std::isfinite(steer_nom) || !std::isfinite(accel_nom) || !std::isfinite(speed_mps)) {
        res.steer_rad = 0.0;
        res.accel_mps2 = -cfg_.a_brake;
        res.target_speed_mps = 0.0;
        res.intervened = 1;
        return res;
    }

    const double dt_s = clamp_d(dt, 0.005, 0.15);
    const double v = std::max(0.0, speed_mps);
    const double mu = clamp_d(std::isfinite(mu_est) ? mu_est : 0.85, 0.25, 1.50);
    const double half_w = 0.5 * cfg_.car_width_m + cfg_.safety_margin_m;
    const double half_l = 0.5 * cfg_.car_length_m + cfg_.d_stop_buffer_m;
    const double L = cfg_.wheelbase_m;

    // Physical lateral grip steering envelope (softly applied when moving fast)
    const double eff_a_lat = 0.96 * mu * 9.81;
    double d_lo = std::min(s_min, s_max);
    double d_hi = std::max(s_min, s_max);
    const double a_lo = -std::min(cfg_.a_brake, 1.05 * mu * 9.81);
    const double a_hi = std::min(cfg_.a_max, 1.05 * mu * 9.81);

    const double d0 = clamp_d(steer_nom, d_lo, d_hi);
    const double a0 = clamp_d(accel_nom, a_lo, a_hi);

    // Build linear CBF half-spaces: a_i * delta + b_i * accel >= c_i
    std::array<HalfSpace2D, 6> cons{};
    int n_con = 0;

    // 1) Left corridor wall CBF: prevent steering into left wall when lateral clearance is tight.
    const double h_left = d_left_wall - half_w;
    if (std::isfinite(d_left_wall) && h_left < 0.45 && v > 0.4) {
        const double look = std::max(0.35, v * 0.18);
        const double d_max_left = std::atan((L * std::max(0.0, cfg_.alpha_cbf * h_left)) / (v * look));
        // -delta >= -d_max_left  (limit positive/left steering)
        cons[n_con++] = HalfSpace2D{-1.0, 0.0, -clamp_d(d_max_left, 0.02, std::abs(d_hi))};
    }

    // 2) Right corridor wall CBF: prevent steering into right wall when lateral clearance is tight.
    const double h_right = d_right_wall - half_w;
    if (std::isfinite(d_right_wall) && h_right < 0.45 && v > 0.4) {
        const double look = std::max(0.35, v * 0.18);
        const double d_max_right = std::atan((L * std::max(0.0, cfg_.alpha_cbf * h_right)) / (v * look));
        // +delta >= -d_max_right (limit negative/right steering)
        cons[n_con++] = HalfSpace2D{1.0, 0.0, -clamp_d(d_max_right, 0.02, std::abs(d_lo))};
    }

    // 3) Forward obstacle longitudinal CBF: h = d_front - half_l - v^2 / (2 * a_brk_eff)
    const double a_brk_eff = std::max(2.0, 0.90 * mu * 9.81);
    double min_h = std::min(h_left, h_right);
    if (std::isfinite(d_front_obs)) {
        const double h_front = d_front_obs - half_l - (v * v) / (2.0 * a_brk_eff);
        min_h = std::min(min_h, h_front);
        if (h_front < 0.85 && v > 0.3) {
            // Require a <= a_safe_max -> -a >= -a_safe_max
            const double a_safe = clamp_d(cfg_.alpha_cbf * h_front * 2.5, a_lo, a_hi);
            cons[n_con++] = HalfSpace2D{0.0, -1.0, -a_safe};
        }
    }

    // 4) Dynamic H2H rival CBF (minimal combined steer-away + braking deflection)
    if (has_rival && std::isfinite(rival_dx) && std::isfinite(rival_dy) &&
        rival_dx > 0.05 && rival_dx < 4.5 && std::abs(rival_dy) < 1.2) {
        const double safe_lat = cfg_.car_width_m + 0.18;
        const double gap_lat = std::abs(rival_dy) - safe_lat;
        const double v_close = std::max(0.0, -rival_vx_rel);
        const double d_brake_riv = (v_close * v_close) / (2.0 * a_brk_eff);
        const double h_riv = (rival_dx - half_l - d_brake_riv);
        min_h = std::min(min_h, std::max(h_riv, gap_lat));
        if (gap_lat < 0.12 && h_riv < 1.2) {
            // Push steering smoothly away from rival side + moderate decel if very close
            const double push_sign = (rival_dy >= 0.0) ? -1.0 : 1.0;
            const double urgency = clamp_d((1.2 - h_riv) / 1.2, 0.0, 1.0);
            const double lat_req = 0.08 * urgency + 0.16 * clamp_d((0.12 - gap_lat) / 0.25, 0.0, 1.0);
            // Coupled half-space in (delta, accel)
            cons[n_con++] = HalfSpace2D{push_sign, -0.025 * urgency, lat_req - 0.02};
        }
    }

    // 5) Lateral grip envelope when speed is high (optional soft cap via steering)
    if (v > 3.5) {
        const double d_grip = std::atan(eff_a_lat * L / std::max(1.0, v * v));
        const double d_lim = clamp_d(d_grip * 1.15, 0.10, std::max(std::abs(d_lo), std::abs(d_hi)));
        d_lo = std::max(d_lo, -d_lim);
        d_hi = std::min(d_hi, d_lim);
    }

    // Solve weighted 2D QP via exact scaled alternating projections (Dykstra) -> O(1), zero alloc!
    // Change of variables to Euclidean metric: z0 = sqrt(w_d) * d, z1 = sqrt(w_a) * a
    const double sq_wd = std::sqrt(cfg_.w_steer);
    const double sq_wa = std::sqrt(cfg_.w_accel);
    double d = clamp_d(d0, d_lo, d_hi);
    double a = clamp_d(a0, a_lo, a_hi);

    if (n_con > 0) {
        // Start from nominal in metric coords
        const double z0_nom = sq_wd * d0;
        const double z1_nom = sq_wa * a0;
        double z0 = sq_wd * d;
        double z1 = sq_wa * a;
        std::array<double, 6> dyk_p0{};
        std::array<double, 6> dyk_p1{};
        double bx0 = 0.0, bx1 = 0.0;

        for (int it = 0; it < 20; ++it) {
            bool all_ok = true;
            for (int i = 0; i < n_con; ++i) {
                const double g0 = cons[i].a / sq_wd;
                const double g1 = cons[i].b / sq_wa;
                const double nn = g0 * g0 + g1 * g1;
                if (nn < 1e-12) continue;

                const double tx0 = z0 + dyk_p0[i];
                const double tx1 = z1 + dyk_p1[i];
                const double viol = cons[i].c - (g0 * tx0 + g1 * tx1);
                if (viol > 0.0) {
                    const double step = viol / nn;
                    const double nx0 = tx0 + step * g0;
                    const double nx1 = tx1 + step * g1;
                    dyk_p0[i] = tx0 - nx0;
                    dyk_p1[i] = tx1 - nx1;
                    z0 = nx0;
                    z1 = nx1;
                    all_ok = false;
                } else {
                    dyk_p0[i] = 0.0;
                    dyk_p1[i] = 0.0;
                }
            }
            // Box projection
            const double tx0 = z0 + bx0;
            const double tx1 = z1 + bx1;
            const double nx0 = clamp_d(tx0, sq_wd * d_lo, sq_wd * d_hi);
            const double nx1 = clamp_d(tx1, sq_wa * a_lo, sq_wa * a_hi);
            if (std::abs(nx0 - z0) > 1e-7 || std::abs(nx1 - z1) > 1e-7) all_ok = false;
            bx0 = tx0 - nx0;
            bx1 = tx1 - nx1;
            z0 = nx0;
            z1 = nx1;
            if (it >= 2 && all_ok) break;
        }
        // Final hard priority check against nominal feasibility
        d = clamp_d(z0 / sq_wd, d_lo, d_hi);
        a = clamp_d(z1 / sq_wa, a_lo, a_hi);
        if (!std::isfinite(d) || !std::isfinite(a)) {
            d = d0;
            a = a_lo;
        }
        // Tiny deadzone avoids jitter when nominal already satisfies every constraint
        const double dist_sq = (z0 - z0_nom) * (z0 - z0_nom) + (z1 - z1_nom) * (z1 - z1_nom);
        if (dist_sq < 1e-10) {
            d = d0;
            a = a0;
        }
    }

    const bool intervened = (std::abs(d - steer_nom) > 1e-3) || (std::abs(a - accel_nom) > 1e-2);
    res.steer_rad = d;
    res.accel_mps2 = a;
    res.target_speed_mps = std::max(0.0, v + a * dt_s);
    res.min_barrier_val = min_h;
    res.intervened = intervened ? 1 : 0;
    res.num_constraints = n_con;
    return res;
}

}  // namespace rcsim
