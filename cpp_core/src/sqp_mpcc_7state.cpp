#include "rcsim/sqp_mpcc_7state.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>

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

inline double smooth_hinge_sq(double x, double scale = 1.0) {
    if (x <= 0.0) return 0.0;
    return scale * x * x;
}

// Solve exact 2x2 symmetric PD box-constrained QP:
//   min_{du} 0.5 * du^T H du + g^T du   s.t.  lo <= du <= hi
// Also outputs free-variable indices mask and inverse reduced Hessian for feedback gain K_fb.
inline void solve_box_qp_2x2(
    const std::array<std::array<double, 2>, 2>& H,
    const std::array<double, 2>& g,
    const std::array<double, 2>& lo,
    const std::array<double, 2>& hi,
    std::array<double, 2>& du,
    std::array<bool, 2>& is_free,
    std::array<std::array<double, 2>, 2>& Hff_inv) {
    Hff_inv = {{{{0.0, 0.0}}, {{0.0, 0.0}}}};
    const double h00 = std::max(1e-6, H[0][0]);
    const double h11 = std::max(1e-6, H[1][1]);
    const double h01 = H[0][1];

    // Enumerate the 4 active-set combinations (exact global optimum for 2D strictly convex QP!)
    double best_obj = 1e30;
    std::array<double, 2> best_du{0.0, 0.0};
    std::array<bool, 2> best_free{false, false};

    auto eval_cand = [&](double d0, double d1, bool f0, bool f1) {
        if (d0 < lo[0] - 1e-12 || d0 > hi[0] + 1e-12 || d1 < lo[1] - 1e-12 || d1 > hi[1] + 1e-12) {
            return;
        }
        d0 = clamp_d(d0, lo[0], hi[0]);
        d1 = clamp_d(d1, lo[1], hi[1]);
        const double obj = 0.5 * (h00 * d0 * d0 + 2.0 * h01 * d0 * d1 + h11 * d1 * d1) + g[0] * d0 + g[1] * d1;
        if (obj < best_obj) {
            best_obj = obj;
            best_du = {d0, d1};
            best_free = {f0, f1};
        }
    };

    // 1) Both free
    const double det = h00 * h11 - h01 * h01;
    if (det > 1e-10) {
        const double d0 = -(h11 * g[0] - h01 * g[1]) / det;
        const double d1 = -(-h01 * g[0] + h00 * g[1]) / det;
        eval_cand(d0, d1, true, true);
    }

    // 2) u0 clamped, u1 free
    for (double d0 : {lo[0], hi[0]}) {
        const double d1 = -(g[1] + h01 * d0) / h11;
        eval_cand(d0, d1, false, true);
    }

    // 3) u1 clamped, u0 free
    for (double d1 : {lo[1], hi[1]}) {
        const double d0 = -(g[0] + h01 * d1) / h00;
        eval_cand(d0, d1, true, false);
    }

    // 4) Both clamped (corners)
    for (double d0 : {lo[0], hi[0]}) {
        for (double d1 : {lo[1], hi[1]}) {
            eval_cand(d0, d1, false, false);
        }
    }

    du = best_du;
    is_free = best_free;
    if (best_free[0] && best_free[1] && det > 1e-10) {
        Hff_inv[0][0] = h11 / det;
        Hff_inv[0][1] = -h01 / det;
        Hff_inv[1][0] = -h01 / det;
        Hff_inv[1][1] = h00 / det;
    } else if (best_free[0]) {
        Hff_inv[0][0] = 1.0 / h00;
    } else if (best_free[1]) {
        Hff_inv[1][1] = 1.0 / h11;
    }
}

}  // namespace

DynamicSQPMPCC7State::DynamicSQPMPCC7State(const SQPMPCCConfigC& cfg) : cfg_(cfg) {
    cfg_.lf_m = std::max(0.05, cfg_.lf_m);
    cfg_.lr_m = std::max(0.05, cfg_.lr_m);
    cfg_.mass_kg = std::max(0.5, cfg_.mass_kg);
    cfg_.Iz_kgm2 = std::max(0.005, cfg_.Iz_kgm2);
    cfg_.C_Sf = std::max(0.5, cfg_.C_Sf);
    cfg_.C_Sr = std::max(0.5, cfg_.C_Sr);
    cfg_.pacejka_c = clamp_d(cfg_.pacejka_c, 1.0, 2.2);
    cfg_.mu_nom = clamp_d(cfg_.mu_nom, 0.25, 1.8);
    cfg_.gravity = std::max(1.0, cfg_.gravity);
    cfg_.sv_max = std::max(0.5, cfg_.sv_max);
    cfg_.a_max = std::max(1.0, cfg_.a_max);
    cfg_.a_brake = std::max(1.5, cfg_.a_brake);
    cfg_.dt_mpc = clamp_d(cfg_.dt_mpc, 0.02, 0.12);
    N_ = std::max(4, std::min(kMaxHorizon, static_cast<int>(cfg_.horizon)));
    if (cfg_.sqp_iters <= 0) cfg_.sqp_iters = 3;
    reset();
}

void DynamicSQPMPCC7State::reset() {
    for (int k = 0; k < kMaxHorizon; ++k) {
        u_warm_[k] = {0.0, 0.0};
    }
    has_warm_ = false;
    last_delta_ = 0.0;
}

DynamicSQPMPCC7State::State DynamicSQPMPCC7State::step_dynamics(
    const State& x, const Input& u, double dt, double mu_eff,
    double kappa, double s_min, double s_max) const {
    const double s = x[0];
    const double ey = x[1];
    const double epsi = x[2];
    const double vx = clamp_d(x[3], 0.25, 22.0);
    const double vy = clamp_d(x[4], -4.5, 4.5);
    const double r = clamp_d(x[5], -8.0, 8.0);
    const double delta = clamp_d(x[6], s_min, s_max);

    const double ddelta = clamp_d(u[0], -cfg_.sv_max, cfg_.sv_max);
    const double delta_next = clamp_d(delta + ddelta * dt, s_min, s_max);

    const double L = cfg_.lf_m + cfg_.lr_m;
    const double mu = clamp_d(mu_eff, 0.25, 1.8);
    const double g = cfg_.gravity;

    // Coupled friction-ellipse acceleration clamp
    const double a_lat_est = std::abs(vx * r);
    const double a_tot_max = 0.96 * mu * g;
    const double a_long_lim = std::sqrt(std::max(0.8, a_tot_max * a_tot_max - a_lat_est * a_lat_est));
    const double ax_lo = -std::min(cfg_.a_brake, a_long_lim);
    const double ax_hi = std::min(cfg_.a_max, a_long_lim);
    const double ax = clamp_d(u[1], ax_lo, ax_hi);

    // Smooth kinematic -> dynamic Magic Formula Pacejka blend
    const double lam = clamp_d((vx - 2.0) / 1.5, 0.0, 1.0);
    const double tan_d = std::tan(delta);
    const double vy_kin = (cfg_.lr_m / L) * vx * tan_d;
    const double r_kin = (vx / L) * tan_d;

    double vy_next = vy_kin;
    double r_next = r_kin;
    double vx_next = clamp_d(vx + ax * dt, 0.25, 22.0);

    if (lam > 1e-4) {
        const double vx_s = std::max(0.8, vx);
        const double Fzf = cfg_.mass_kg * g * (cfg_.lr_m / L);
        const double Fzr = cfg_.mass_kg * g * (cfg_.lf_m / L);
        const double alpha_f = clamp_d(delta - (vy + cfg_.lf_m * r) / vx_s, -0.55, 0.55);
        const double alpha_r = clamp_d(-(vy - cfg_.lr_m * r) / vx_s, -0.55, 0.55);

        // Pacejka Magic Formula (B = C_S / C matches small-slip slope mu * C_S * Fz)
        const double C_p = cfg_.pacejka_c;
        const double B_f = cfg_.C_Sf / C_p;
        const double B_r = cfg_.C_Sr / C_p;
        const double Fy_f = mu * Fzf * std::sin(C_p * std::atan(B_f * alpha_f));
        const double Fy_r = mu * Fzr * std::sin(C_p * std::atan(B_r * alpha_r));
        const double cos_d = std::cos(delta);
        const double sin_d = std::sin(delta);

        // Exact 2x2 semi-implicit linear Jacobian stabilizer for (vy, r)
        const double cf_lin = mu * cfg_.C_Sf * Fzf;
        const double cr_lin = mu * cfg_.C_Sr * Fzr;
        const double m = cfg_.mass_kg;
        const double Iz = cfg_.Iz_kgm2;

        const double f_vy = (Fy_f * cos_d + Fy_r) / m - vx_s * r;
        const double f_r = (cfg_.lf_m * Fy_f * cos_d - cfg_.lr_m * Fy_r) / Iz;

        const double j00 = -(cf_lin * cos_d + cr_lin) / (m * vx_s);
        const double j01 = -(cfg_.lf_m * cf_lin * cos_d - cfg_.lr_m * cr_lin) / (m * vx_s) - vx_s;
        const double j10 = -(cfg_.lf_m * cf_lin * cos_d - cfg_.lr_m * cr_lin) / (Iz * vx_s);
        const double j11 = -(cfg_.lf_m * cfg_.lf_m * cf_lin * cos_d + cfg_.lr_m * cfg_.lr_m * cr_lin) / (Iz * vx_s);

        const double a00 = 1.0 - dt * j00;
        const double a01 = -dt * j01;
        const double a10 = -dt * j10;
        const double a11 = 1.0 - dt * j11;
        const double det = a00 * a11 - a01 * a10;

        double vy_dyn = vy_kin;
        double r_dyn = r_kin;
        if (std::abs(det) > 1e-9) {
            const double dvy = (a11 * dt * f_vy - a01 * dt * f_r) / det;
            const double dr = (-a10 * dt * f_vy + a00 * dt * f_r) / det;
            vy_dyn = clamp_d(vy + dvy, -4.5, 4.5);
            r_dyn = clamp_d(r + dr, -8.0, 8.0);
        }
        vy_next = (1.0 - lam) * vy_kin + lam * vy_dyn;
        r_next = (1.0 - lam) * r_kin + lam * r_dyn;

        const double ax_dyn = ax + (vy * r - (Fy_f * sin_d) / m);
        vx_next = clamp_d(vx + ((1.0 - lam) * ax + lam * ax_dyn) * dt, 0.25, 22.0);
    }

    // Curvilinear Frenet frame propagation
    const double denom = std::max(0.35, 1.0 - kappa * ey);
    const double s_dot = (vx * std::cos(epsi) - vy * std::sin(epsi)) / denom;
    const double ey_dot = vx * std::sin(epsi) + vy * std::cos(epsi);
    const double epsi_dot = r - kappa * s_dot;

    return State{
        s + s_dot * dt,
        clamp_d(ey + ey_dot * dt, -6.0, 6.0),
        wrap_angle(epsi + epsi_dot * dt),
        vx_next,
        vy_next,
        r_next,
        delta_next,
    };
}

double DynamicSQPMPCC7State::stage_cost(
    int k, const State& x, const Input& u, double mu_eff,
    double kappa, double v_ref, double wl, double wr,
    const double* riv_s, const double* riv_d, int32_t n_rivals,
    double* out_ey_viol, double* out_min_riv) const {
    const double s = x[0];
    const double ey = x[1];
    const double epsi = x[2];
    const double vx = x[3];
    const double vy = x[4];
    const double r = x[5];
    const double delta = x[6];

    const double mu = clamp_d(mu_eff, 0.25, 1.8);
    const double v_grip = std::sqrt(0.90 * mu * cfg_.gravity / std::max(0.02, std::abs(kappa)));
    const double v_tgt = std::min(v_ref, v_grip);

    double cost = 0.0;
    cost += cfg_.q_ey * ey * ey;
    cost += cfg_.q_epsi * epsi * epsi;
    const double dv = vx - v_tgt;
    cost += cfg_.q_v * dv * dv;

    // Sideslip (beta) & tire slip-angle barriers
    const double vx_s = std::max(0.8, vx);
    const double beta = vy / vx_s;
    cost += cfg_.q_beta * beta * beta;
    const double alpha_f = delta - (vy + cfg_.lf_m * r) / vx_s;
    const double alpha_r = -(vy - cfg_.lr_m * r) / vx_s;
    cost += smooth_hinge_sq(std::abs(alpha_f) - 0.30, 80.0);
    cost += smooth_hinge_sq(std::abs(alpha_r) - 0.30, 80.0);

    // Progress reward along Frenet arc-length
    cost -= 0.45 * s * cfg_.dt_mpc;

    // Soft track boundary corridor barrier
    const double left_lim = std::max(0.15, wl - cfg_.margin_m);
    const double right_lim = std::max(0.15, wr - cfg_.margin_m);
    const double viol_l = std::max(0.0, ey - left_lim);
    const double viol_r = std::max(0.0, -ey - right_lim);
    const double viol = std::max(viol_l, viol_r);
    if (out_ey_viol != nullptr) *out_ey_viol = viol;
    if (viol > 0.0) {
        cost += cfg_.w_bound * (viol * viol + 0.15 * viol);
    }

    // Time-varying H2H rival elliptical barriers
    double min_riv = 99.0;
    if (riv_s != nullptr && riv_d != nullptr && n_rivals > 0) {
        const int stride = N_ + 1;
        for (int ri = 0; ri < n_rivals; ++ri) {
            const double rs = riv_s[ri * stride + k];
            const double rd = riv_d[ri * stride + k];
            if (!std::isfinite(rs) || !std::isfinite(rd)) continue;
            const double ds = s - rs;
            const double dd = ey - rd;
            const double dist = std::hypot(ds, dd);
            if (dist < min_riv) min_riv = dist;
            const double ell = std::sqrt((ds / 1.15) * (ds / 1.15) + (dd / 0.58) * (dd / 0.58));
            if (ell < 1.25) {
                const double pen = 1.25 - ell;
                cost += cfg_.w_rival * (pen * pen);
            }
        }
    }
    if (out_min_riv != nullptr) *out_min_riv = min_riv;

    if (k < N_) {
        cost += cfg_.r_ddelta * u[0] * u[0] + cfg_.r_ax * u[1] * u[1];
    }
    return cost;
}

void DynamicSQPMPCC7State::stage_cost_derivatives(
    int k, const State& x, const Input& u, double mu_eff,
    double kappa, double v_ref, double wl, double wr,
    const double* riv_s, const double* riv_d, int32_t n_rivals,
    double scale_stage,
    State& lx, Input& lu, MatXX& lxx, MatUU& luu) const {
    lx.fill(0.0);
    lu.fill(0.0);
    for (int i = 0; i < kNx; ++i) lxx[i].fill(0.0);
    for (int i = 0; i < kNu; ++i) luu[i].fill(0.0);

    const double s = x[0];
    const double ey = x[1];
    const double epsi = x[2];
    const double vx = x[3];
    const double vy = x[4];
    const double r = x[5];
    const double delta = x[6];
    const double sc = scale_stage;

    const double mu = clamp_d(mu_eff, 0.25, 1.8);
    const double v_grip = std::sqrt(0.90 * mu * cfg_.gravity / std::max(0.02, std::abs(kappa)));
    const double v_tgt = std::min(v_ref, v_grip);

    // Quadratic tracking residuals: ey, epsi, (vx - v_tgt)
    lx[1] += sc * 2.0 * cfg_.q_ey * ey;
    lxx[1][1] += sc * 2.0 * cfg_.q_ey;

    lx[2] += sc * 2.0 * cfg_.q_epsi * epsi;
    lxx[2][2] += sc * 2.0 * cfg_.q_epsi;

    lx[3] += sc * 2.0 * cfg_.q_v * (vx - v_tgt);
    lxx[3][3] += sc * 2.0 * cfg_.q_v;

    // Progress reward
    lx[0] -= sc * 0.45 * cfg_.dt_mpc;

    // Sideslip beta = vy / vx_s (Gauss-Newton)
    const double vx_s = std::max(0.8, vx);
    const double inv_vx = 1.0 / vx_s;
    const double beta = vy * inv_vx;
    const double db_dvx = (vx > 0.8) ? (-vy * inv_vx * inv_vx) : 0.0;
    const double db_dvy = inv_vx;
    const double wb = sc * 2.0 * cfg_.q_beta;
    lx[3] += wb * beta * db_dvx;
    lx[4] += wb * beta * db_dvy;
    lxx[3][3] += wb * db_dvx * db_dvx;
    lxx[3][4] += wb * db_dvx * db_dvy;
    lxx[4][3] += wb * db_dvy * db_dvx;
    lxx[4][4] += wb * db_dvy * db_dvy;

    // Tire slip-angle hinge barriers (Gauss-Newton outer product)
    auto add_slip = [&](double alpha, double da_dvx, double da_dvy, double da_dr, double da_dd) {
        const double abs_a = std::abs(alpha);
        if (abs_a <= 0.30) return;
        const double sgn = (alpha >= 0.0) ? 1.0 : -1.0;
        const double pen = abs_a - 0.30;
        const double wg = sc * 2.0 * 80.0;
        std::array<double, kNx> ga{0.0, 0.0, 0.0, sgn * da_dvx, sgn * da_dvy, sgn * da_dr, sgn * da_dd};
        for (int i = 0; i < kNx; ++i) {
            if (ga[i] == 0.0) continue;
            lx[i] += wg * pen * ga[i];
            for (int j = 0; j < kNx; ++j) {
                if (ga[j] != 0.0) lxx[i][j] += wg * ga[i] * ga[j];
            }
        }
    };
    const double af = delta - (vy + cfg_.lf_m * r) * inv_vx;
    const double daf_dvx = (vx > 0.8) ? ((vy + cfg_.lf_m * r) * inv_vx * inv_vx) : 0.0;
    add_slip(af, daf_dvx, -inv_vx, -cfg_.lf_m * inv_vx, 1.0);
    const double ar = -(vy - cfg_.lr_m * r) * inv_vx;
    const double dar_dvx = (vx > 0.8) ? ((vy - cfg_.lr_m * r) * inv_vx * inv_vx) : 0.0;
    add_slip(ar, dar_dvx, -inv_vx, cfg_.lr_m * inv_vx, 0.0);

    // Soft track boundary barriers
    const double left_lim = std::max(0.15, wl - cfg_.margin_m);
    const double right_lim = std::max(0.15, wr - cfg_.margin_m);
    if (ey > left_lim) {
        const double vl = ey - left_lim;
        lx[1] += sc * cfg_.w_bound * (2.0 * vl + 0.15);
        lxx[1][1] += sc * cfg_.w_bound * 2.0;
    } else if (-ey > right_lim) {
        const double vr = -ey - right_lim;
        lx[1] -= sc * cfg_.w_bound * (2.0 * vr + 0.15);
        lxx[1][1] += sc * cfg_.w_bound * 2.0;
    }

    // Time-varying H2H rival elliptical barriers (Gauss-Newton)
    if (riv_s != nullptr && riv_d != nullptr && n_rivals > 0) {
        const int stride = N_ + 1;
        const double inv_a2 = 1.0 / (1.15 * 1.15);
        const double inv_b2 = 1.0 / (0.58 * 0.58);
        for (int ri = 0; ri < n_rivals; ++ri) {
            const double rs = riv_s[ri * stride + k];
            const double rd = riv_d[ri * stride + k];
            if (!std::isfinite(rs) || !std::isfinite(rd)) continue;
            const double ds = s - rs;
            const double dd = ey - rd;
            const double ell = std::sqrt(ds * ds * inv_a2 + dd * dd * inv_b2 + 1e-12);
            if (ell < 1.25) {
                const double pen = 1.25 - ell;
                const double gs = -(ds * inv_a2) / ell;
                const double gd = -(dd * inv_b2) / ell;
                const double wr_k = sc * 2.0 * cfg_.w_rival;
                lx[0] += wr_k * pen * gs;
                lx[1] += wr_k * pen * gd;
                lxx[0][0] += wr_k * gs * gs;
                lxx[0][1] += wr_k * gs * gd;
                lxx[1][0] += wr_k * gd * gs;
                lxx[1][1] += wr_k * gd * gd;
            }
        }
    }

    // Small state regularization keeps Riccati well-conditioned
    lxx[0][0] += 1e-4;
    lxx[4][4] += 1e-3;
    lxx[5][5] += 1e-3;
    lxx[6][6] += 1e-3;

    if (k < N_) {
        lu[0] = 2.0 * cfg_.r_ddelta * u[0];
        lu[1] = 2.0 * cfg_.r_ax * u[1];
        luu[0][0] = 2.0 * cfg_.r_ddelta;
        luu[1][1] = 2.0 * cfg_.r_ax;
    }
}

void DynamicSQPMPCC7State::linearize_dynamics(
    const State& x, const Input& u, double dt, double mu_eff,
    double kappa, double s_min, double s_max,
    MatXX& A, MatXU& B) const {
    const State f0 = step_dynamics(x, u, dt, mu_eff, kappa, s_min, s_max);
    constexpr std::array<double, kNx> eps_x{1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2, 1e-3};
    for (int j = 0; j < kNx; ++j) {
        State xp = x;
        xp[j] += eps_x[j];
        const State fp = step_dynamics(xp, u, dt, mu_eff, kappa, s_min, s_max);
        const double inv_e = 1.0 / eps_x[j];
        for (int i = 0; i < kNx; ++i) {
            const double diff = (i == 2) ? wrap_angle(fp[i] - f0[i]) : (fp[i] - f0[i]);
            A[i][j] = diff * inv_e;
        }
    }
    constexpr std::array<double, kNu> eps_u{1e-2, 5e-2};
    for (int j = 0; j < kNu; ++j) {
        Input up = u;
        up[j] += eps_u[j];
        const State fp = step_dynamics(x, up, dt, mu_eff, kappa, s_min, s_max);
        const double inv_e = 1.0 / eps_u[j];
        for (int i = 0; i < kNx; ++i) {
            const double diff = (i == 2) ? wrap_angle(fp[i] - f0[i]) : (fp[i] - f0[i]);
            B[i][j] = diff * inv_e;
        }
    }
}

double DynamicSQPMPCC7State::total_cost(
    const std::array<State, kMaxHorizon + 1>& xs,
    const std::array<Input, kMaxHorizon>& us,
    double mu_eff,
    const double* ref_kappa, const double* ref_v,
    const double* ref_wl, const double* ref_wr,
    const double* riv_s, const double* riv_d, int32_t n_rivals,
    double* out_max_viol, double* out_min_riv) const {
    double sum = 0.0;
    double max_viol = 0.0;
    double min_riv = 99.0;
    const Input u_zero{0.0, 0.0};
    for (int k = 0; k <= N_; ++k) {
        double v_k = 0.0, r_k = 99.0;
        const Input& uk = (k < N_) ? us[k] : u_zero;
        double c_k = stage_cost(
            k, xs[k], uk, mu_eff,
            ref_kappa[k], ref_v[k], ref_wl[k], ref_wr[k],
            riv_s, riv_d, n_rivals, &v_k, &r_k);
        if (k == N_) c_k *= 1.6;
        sum += c_k;
        if (v_k > max_viol) max_viol = v_k;
        if (r_k < min_riv) min_riv = r_k;
    }
    if (out_max_viol != nullptr) *out_max_viol = max_viol;
    if (out_min_riv != nullptr) *out_min_riv = min_riv;
    return sum;
}

SQPMPCCResultC DynamicSQPMPCC7State::solve(
    double s0, double ey0, double epsi0, double vx0, double vy0, double r0, double delta0,
    double s_min, double s_max, double mu_est, double dt_step,
    const double* ref_kappa, const double* ref_v,
    const double* ref_wl, const double* ref_wr,
    const double* rival_s_pred, const double* rival_d_pred, int32_t n_rivals) {
    const auto t_start = std::chrono::steady_clock::now();
    SQPMPCCResultC res{};
    if (!std::isfinite(s0) || !std::isfinite(ey0) || !std::isfinite(epsi0) ||
        !std::isfinite(vx0) || !std::isfinite(vy0) || !std::isfinite(r0) ||
        !std::isfinite(delta0) || ref_kappa == nullptr || ref_v == nullptr ||
        ref_wl == nullptr || ref_wr == nullptr) {
        res.steer_rad = 0.0;
        res.target_speed_mps = 0.0;
        res.fallback = 1;
        return res;
    }

    const double mu_eff = clamp_d(std::isfinite(mu_est) ? mu_est : cfg_.mu_nom, 0.25, 1.8);
    const double dt = cfg_.dt_mpc;
    const double d_lo = std::min(s_min, s_max);
    const double d_hi = std::max(s_min, s_max);
    const double L = cfg_.lf_m + cfg_.lr_m;
    const double delta_init = clamp_d(delta0, d_lo, d_hi);
    const State x0{s0, ey0, wrap_angle(epsi0), clamp_d(vx0, 0.25, 22.0), clamp_d(vy0, -4.5, 4.5),
                   clamp_d(r0, -8.0, 8.0), delta_init};

    // Horizon friction-circle speed profile + exact 1-pass backward braking envelope
    const double a_brk_eff = std::min(cfg_.a_brake, 0.88 * mu_eff * cfg_.gravity);
    const double a_acc_eff = std::min(cfg_.a_max, 0.95 * mu_eff * cfg_.gravity);
    const double grip_scale_in = std::sqrt(clamp_d(mu_eff / std::max(0.25, cfg_.mu_nom), 0.30, 1.0));
    std::array<double, kMaxHorizon + 1> v_tgt{};
    for (int k = 0; k <= N_; ++k) {
        const double v_fric = std::sqrt(0.90 * mu_eff * cfg_.gravity / std::max(0.02, std::abs(ref_kappa[k])));
        v_tgt[k] = clamp_d(std::min(ref_v[k] * grip_scale_in, v_fric), 0.35, 22.0);
    }
    for (int k = N_ - 1; k >= 0; --k) {
        const double ds_k = std::max(0.15, v_tgt[k + 1] * dt);
        const double v_brk = std::sqrt(v_tgt[k + 1] * v_tgt[k + 1] + 2.0 * a_brk_eff * ds_k);
        if (v_brk < v_tgt[k]) v_tgt[k] = v_brk;
    }

    const double f_zf = cfg_.mass_kg * cfg_.gravity * (cfg_.lr_m / L);
    const double f_zr = cfg_.mass_kg * cfg_.gravity * (cfg_.lf_m / L);
    const double cf_tot = std::max(1e-6, mu_eff * cfg_.C_Sf * f_zf);
    const double cr_tot = std::max(1e-6, mu_eff * cfg_.C_Sr * f_zr);
    const double k_us = clamp_d((cfg_.mass_kg / L) * (cfg_.lr_m / cf_tot - cfg_.lf_m / cr_tot), -0.02, 0.05);

    std::array<Input, kMaxHorizon> u_nom{};
    double v_sim = x0[3];
    for (int k = 0; k < N_; ++k) {
        const double a_k = clamp_d((v_tgt[k + 1] - v_sim) / dt, -a_brk_eff, a_acc_eff);
        u_nom[k][1] = a_k;
        v_sim = clamp_d(v_sim + a_k * dt, 0.35, 22.0);
    }
    if (has_warm_) {
        for (int k = 0; k < N_ - 1; ++k) u_nom[k][0] = clamp_d(u_warm_[k + 1][0], -cfg_.sv_max, cfg_.sv_max);
        u_nom[N_ - 1][0] = clamp_d(u_warm_[N_ - 1][0], -cfg_.sv_max, cfg_.sv_max);
    } else {
        double d_cur = delta_init;
        double v_ff = x0[3];
        for (int k = 0; k < N_; ++k) {
            const double eff_l = std::max(0.15, L + k_us * v_ff * v_ff);
            const double d_ff = clamp_d(std::atan(eff_l * ref_kappa[k]), d_lo, d_hi);
            u_nom[k][0] = clamp_d((d_ff - d_cur) / dt, -cfg_.sv_max, cfg_.sv_max);
            d_cur = clamp_d(d_cur + u_nom[k][0] * dt, d_lo, d_hi);
            v_ff = clamp_d(v_ff + u_nom[k][1] * dt, 0.35, 22.0);
        }
    }

    std::array<State, kMaxHorizon + 1> xs{};
    xs[0] = x0;
    for (int k = 0; k < N_; ++k) {
        xs[k + 1] = step_dynamics(xs[k], u_nom[k], dt, mu_eff, ref_kappa[k], d_lo, d_hi);
    }

    double max_viol = 0.0;
    double min_riv = 99.0;
    double cur_cost = total_cost(xs, u_nom, mu_eff, ref_kappa, v_tgt.data(), ref_wl, ref_wr,
                                 rival_s_pred, rival_d_pred, n_rivals, &max_viol, &min_riv);

    // Stage-Wise Riccati Box-iLQR / Gauss-Newton SQP (zero heap allocation, O(N))
    const int n_iters = std::max(2, std::min(4, static_cast<int>(cfg_.sqp_iters)));
    double reg = 1e-3;
    int iters_done = 0;

    std::array<MatXX, kMaxHorizon> A_all{};
    std::array<MatXU, kMaxHorizon> B_all{};
    std::array<Input, kMaxHorizon> k_ff{};
    std::array<MatUX, kMaxHorizon> K_fb{};
    std::array<double, 4> alphas{1.0, 0.5, 0.25, 0.1};
    const Input u_zero{0.0, 0.0};

    for (int it = 0; it < n_iters; ++it) {
        // 1. Forward linearization of 7-state Pacejka dynamics along nominal trajectory
        for (int k = 0; k < N_; ++k) {
            linearize_dynamics(xs[k], u_nom[k], dt, mu_eff, ref_kappa[k], d_lo, d_hi, A_all[k], B_all[k]);
        }

        // 2. Terminal value function V_x, V_xx
        State Vx{};
        MatXX Vxx{};
        Input lu_term{};
        MatUU luu_term{};
        stage_cost_derivatives(
            N_, xs[N_], u_zero, mu_eff, ref_kappa[N_], v_tgt[N_], ref_wl[N_], ref_wr[N_],
            rival_s_pred, rival_d_pred, n_rivals, 1.6, Vx, lu_term, Vxx, luu_term);

        // 3. Exact Backward Riccati Recursion with 2x2 Box-QP active-set control projection
        for (int k = N_ - 1; k >= 0; --k) {
            State lx{};
            Input lu{};
            MatXX lxx{};
            MatUU luu{};
            stage_cost_derivatives(
                k, xs[k], u_nom[k], mu_eff, ref_kappa[k], v_tgt[k], ref_wl[k], ref_wr[k],
                rival_s_pred, rival_d_pred, n_rivals, 1.0, lx, lu, lxx, luu);

            const MatXX& A = A_all[k];
            const MatXU& B = B_all[k];

            // Vxx_reg = Vxx + reg * I
            MatXX Vxx_r = Vxx;
            for (int i = 0; i < kNx; ++i) Vxx_r[i][i] += reg;

            // Q_x = lx + A^T * Vx,  Q_u = lu + B^T * Vx
            State Qx = lx;
            Input Qu = lu;
            for (int i = 0; i < kNx; ++i) {
                double s_ax = 0.0;
                for (int m = 0; m < kNx; ++m) s_ax += A[m][i] * Vx[m];
                Qx[i] += s_ax;
            }
            for (int j = 0; j < kNu; ++j) {
                double s_bu = 0.0;
                for (int m = 0; m < kNx; ++m) s_bu += B[m][j] * Vx[m];
                Qu[j] += s_bu;
            }

            // VxxA = Vxx_r * A,  VxxB = Vxx_r * B
            MatXX VxxA{};
            MatXU VxxB{};
            for (int m = 0; m < kNx; ++m) {
                for (int j = 0; j < kNx; ++j) {
                    double acc = 0.0;
                    for (int p = 0; p < kNx; ++p) acc += Vxx_r[m][p] * A[p][j];
                    VxxA[m][j] = acc;
                }
                for (int j = 0; j < kNu; ++j) {
                    double acc = 0.0;
                    for (int p = 0; p < kNx; ++p) acc += Vxx_r[m][p] * B[p][j];
                    VxxB[m][j] = acc;
                }
            }

            // Q_xx = lxx + A^T * VxxA
            MatXX Qxx = lxx;
            for (int i = 0; i < kNx; ++i) {
                for (int j = 0; j < kNx; ++j) {
                    double acc = 0.0;
                    for (int m = 0; m < kNx; ++m) acc += A[m][i] * VxxA[m][j];
                    Qxx[i][j] += acc;
                }
            }
            // Q_ux = B^T * VxxA
            MatUX Qux{};
            for (int i = 0; i < kNu; ++i) {
                for (int j = 0; j < kNx; ++j) {
                    double acc = 0.0;
                    for (int m = 0; m < kNx; ++m) acc += B[m][i] * VxxA[m][j];
                    Qux[i][j] = acc;
                }
            }
            // Q_uu = luu + B^T * VxxB + reg * I
            MatUU Quu = luu;
            for (int i = 0; i < kNu; ++i) {
                for (int j = 0; j < kNu; ++j) {
                    double acc = 0.0;
                    for (int m = 0; m < kNx; ++m) acc += B[m][i] * VxxB[m][j];
                    Quu[i][j] += acc;
                }
                Quu[i][i] += reg;
            }

            // Box-constrained 2x2 QP for feedforward k_ff[k] and active-set feedback K_fb[k]
            const Input du_lo{-cfg_.sv_max - u_nom[k][0], -a_brk_eff - u_nom[k][1]};
            const Input du_hi{cfg_.sv_max - u_nom[k][0], a_acc_eff - u_nom[k][1]};
            Input du_k{};
            std::array<bool, 2> is_free{false, false};
            MatUU Hff_inv{};
            solve_box_qp_2x2(Quu, Qu, du_lo, du_hi, du_k, is_free, Hff_inv);
            k_ff[k] = du_k;

            for (int i = 0; i < kNu; ++i) {
                if (!is_free[i]) {
                    K_fb[k][i].fill(0.0);
                    continue;
                }
                for (int j = 0; j < kNx; ++j) {
                    double acc = 0.0;
                    for (int m = 0; m < kNu; ++m) {
                        if (is_free[m]) acc += Hff_inv[i][m] * Qux[m][j];
                    }
                    K_fb[k][i][j] = -acc;
                }
            }

            // Update value function: Vx = Qx + K^T Quu k + K^T Qu + Qux^T k
            const Input& kk = k_ff[k];
            const MatUX& Kk = K_fb[k];
            Input Quu_k{Quu[0][0] * kk[0] + Quu[0][1] * kk[1],
                        Quu[1][0] * kk[0] + Quu[1][1] * kk[1]};
            for (int i = 0; i < kNx; ++i) {
                double vxi = Qx[i];
                for (int m = 0; m < kNu; ++m) {
                    vxi += Kk[m][i] * (Quu_k[m] + Qu[m]) + Qux[m][i] * kk[m];
                }
                Vx[i] = vxi;
            }
            for (int i = 0; i < kNx; ++i) {
                for (int j = 0; j < kNx; ++j) {
                    double vij = Qxx[i][j];
                    for (int m = 0; m < kNu; ++m) {
                        double quu_kj = Quu[m][0] * Kk[0][j] + Quu[m][1] * Kk[1][j];
                        vij += Kk[m][i] * quu_kj + Kk[m][i] * Qux[m][j] + Qux[m][i] * Kk[m][j];
                    }
                    Vxx[i][j] = vij;
                }
            }
            // Enforce exact symmetry + tiny diagonal safeguard
            for (int i = 0; i < kNx; ++i) {
                for (int j = i + 1; j < kNx; ++j) {
                    const double sym = 0.5 * (Vxx[i][j] + Vxx[j][i]);
                    Vxx[i][j] = sym;
                    Vxx[j][i] = sym;
                }
                if (Vxx[i][i] < 0.0) Vxx[i][i] = 0.0;
            }
        }

        // 4. Closed-loop forward rollout with backtracking line search
        bool accepted = false;
        std::array<Input, kMaxHorizon> u_try{};
        std::array<State, kMaxHorizon + 1> xs_try{};
        xs_try[0] = x0;

        for (double alpha : alphas) {
            for (int k = 0; k < N_; ++k) {
                State dx{};
                for (int i = 0; i < kNx; ++i) {
                    dx[i] = (i == 2) ? wrap_angle(xs_try[k][i] - xs[k][i]) : (xs_try[k][i] - xs[k][i]);
                }
                double du0 = alpha * k_ff[k][0];
                double du1 = alpha * k_ff[k][1];
                for (int i = 0; i < kNx; ++i) {
                    du0 += K_fb[k][0][i] * dx[i];
                    du1 += K_fb[k][1][i] * dx[i];
                }
                u_try[k][0] = clamp_d(u_nom[k][0] + du0, -cfg_.sv_max, cfg_.sv_max);
                u_try[k][1] = clamp_d(u_nom[k][1] + du1, -a_brk_eff, a_acc_eff);
                xs_try[k + 1] = step_dynamics(xs_try[k], u_try[k], dt, mu_eff, ref_kappa[k], d_lo, d_hi);
            }
            double mv = 0.0, mr = 99.0;
            const double c_try = total_cost(xs_try, u_try, mu_eff, ref_kappa, v_tgt.data(), ref_wl, ref_wr,
                                            rival_s_pred, rival_d_pred, n_rivals, &mv, &mr);
            if (std::isfinite(c_try) && c_try < cur_cost - 1e-6) {
                const double rel_imp = (cur_cost - c_try) / std::max(1.0, std::abs(cur_cost));
                u_nom = u_try;
                xs = xs_try;
                cur_cost = c_try;
                max_viol = mv;
                min_riv = mr;
                reg = std::max(1e-5, reg * 0.5);
                accepted = true;
                ++iters_done;
                if (rel_imp < 1e-4) {
                    it = n_iters;  // converged
                }
                break;
            }
        }

        if (!accepted) {
            reg *= 6.0;
            if (reg > 1e5) break;
        }
    }

    u_warm_ = u_nom;
    has_warm_ = true;

    const double dt_out = clamp_d(dt_step, 0.005, 0.15);
    const double steer_raw = clamp_d(xs[0][6] + u_nom[0][0] * dt, d_lo, d_hi);
    const double max_d_step = cfg_.sv_max * dt_out;
    const double steer_out = clamp_d(steer_raw, delta_init - max_d_step, delta_init + max_d_step);
    last_delta_ = steer_out;

    // Speed command follows optimal Box-iLQR longitudinal accel & backward-enveloped v_tgt
    const double a_out = clamp_d(u_nom[0][1], -a_brk_eff, a_acc_eff);
    double v_cap_cmd = v_tgt[0];
    if (max_viol > 0.02) {
        const double damp = clamp_d(1.0 - 0.65 * max_viol, 0.55, 1.0);
        v_cap_cmd *= damp;
    }
    if (std::abs(ey0) > 0.40) {
        const double ey_damp = clamp_d(1.0 - 0.22 * (std::abs(ey0) - 0.40), 0.78, 1.0);
        v_cap_cmd *= ey_damp;
    }
    if (min_riv < 1.25) {
        const double damp_r = clamp_d(min_riv / 1.25, 0.50, 1.0);
        v_cap_cmd *= damp_r;
    }
    const double v_cmd = clamp_d(std::min(vx0 + a_out * std::max(dt_out, 2.0 * dt), v_cap_cmd), 0.35, 22.0);
    const double blend_lam = clamp_d((vx0 - 2.0) / 1.5, 0.0, 1.0);

    const auto t_end = std::chrono::steady_clock::now();
    res.steer_rad = steer_out;
    res.target_speed_mps = v_cmd;
    res.accel_mps2 = a_out;
    res.solve_us = std::chrono::duration<double, std::micro>(t_end - t_start).count();
    res.max_ey_viol = max_viol;
    res.min_rival_dist = min_riv;
    res.blend_lambda = blend_lam;
    res.mu_eff = mu_eff;
    res.sqp_iters = iters_done;
    res.fallback = 0;
    return res;
}

}  // namespace rcsim
