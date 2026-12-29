#include "rcsim/pl_icp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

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

// Fast 3x3 symmetric linear solver via Gaussian elimination with partial pivoting
inline bool solve_3x3(const double H_in[3][3], const double b_in[3], double x_out[3]) {
    double M[3][4];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) M[i][j] = H_in[i][j];
        M[i][3] = b_in[i];
    }
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double max_a = std::abs(M[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            if (std::abs(M[r][col]) > max_a) {
                max_a = std::abs(M[r][col]);
                piv = r;
            }
        }
        if (max_a < 1e-12) return false;
        if (piv != col) {
            for (int c = col; c < 4; ++c) std::swap(M[piv][c], M[col][c]);
        }
        const double inv_p = 1.0 / M[col][col];
        for (int r = col + 1; r < 3; ++r) {
            const double f = M[r][col] * inv_p;
            for (int c = col; c < 4; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int i = 2; i >= 0; --i) {
        double s = M[i][3];
        for (int c = i + 1; c < 3; ++c) s -= M[i][c] * x_out[c];
        x_out[i] = s / M[i][i];
        if (!std::isfinite(x_out[i])) return false;
    }
    return true;
}

// Tiny flat spatial hash for fast nearest-neighbor lookup on ~100..500 2D scan points
struct SpatialGrid2D {
    double cell_size = 0.5;
    static constexpr int32_t kBuckets = 1024;
    std::array<std::vector<int32_t>, kBuckets> buckets;

    static inline uint32_t hash_cell(int32_t cx, int32_t cy) {
        uint32_t h = static_cast<uint32_t>(cx) * 73856093u ^ static_cast<uint32_t>(cy) * 19349663u;
        return h & (kBuckets - 1);
    }

    void build(const std::vector<double>& x, const std::vector<double>& y, double cs) {
        cell_size = std::max(0.15, cs);
        const double inv = 1.0 / cell_size;
        for (auto& b : buckets) b.clear();
        const int32_t n = static_cast<int32_t>(x.size());
        for (int32_t i = 0; i < n; ++i) {
            const int32_t cx = static_cast<int32_t>(std::floor(x[i] * inv));
            const int32_t cy = static_cast<int32_t>(std::floor(y[i] * inv));
            buckets[hash_cell(cx, cy)].push_back(i);
        }
    }

    int32_t query(
        double qx, double qy, double max_d2,
        const std::vector<double>& x, const std::vector<double>& y,
        double& out_d2) const {
        const double inv = 1.0 / cell_size;
        const int32_t cx = static_cast<int32_t>(std::floor(qx * inv));
        const int32_t cy = static_cast<int32_t>(std::floor(qy * inv));
        const int32_t rad = std::min(3, std::max(1, static_cast<int32_t>(std::ceil(std::sqrt(max_d2) * inv))));
        int32_t best = -1;
        double best_d2 = max_d2;
        for (int32_t dy = -rad; dy <= rad; ++dy) {
            for (int32_t dx = -rad; dx <= rad; ++dx) {
                const auto& b = buckets[hash_cell(cx + dx, cy + dy)];
                for (int32_t idx : b) {
                    const double ex = qx - x[idx];
                    const double ey = qy - y[idx];
                    const double d2 = ex * ex + ey * ey;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best = idx;
                    }
                }
            }
        }
        out_d2 = best_d2;
        return best;
    }
};

}  // namespace

PLICPResultC pl_icp_match_2d(
    const double* src_xy,
    int32_t n_src,
    const double* dst_xy,
    int32_t n_dst,
    const double* dst_normals,
    const uint8_t* dst_has_normal,
    double init_x,
    double init_y,
    double init_theta,
    const PLICPConfigC& cfg,
    double max_corr_override,
    int32_t enforce_gate) {
    PLICPResultC out{};
    const double ith = wrap_angle(init_theta);
    out.x = init_x;
    out.y = init_y;
    out.theta = ith;
    out.raw_x = init_x;
    out.raw_y = init_y;
    out.raw_theta = ith;
    out.rmse = 1e9;

    if (!std::isfinite(init_x) || !std::isfinite(init_y) || !std::isfinite(ith) ||
        src_xy == nullptr || dst_xy == nullptr || n_src <= 0 || n_dst <= 0) {
        return out;
    }

    const int32_t min_inl = std::max(4, cfg.min_inliers);
    std::vector<double> sx, sy, dx, dy, dnx, dny;
    std::vector<uint8_t> dhn;
    sx.reserve(n_src);
    sy.reserve(n_src);
    for (int32_t i = 0; i < n_src; ++i) {
        const double x = src_xy[2 * i + 0];
        const double y = src_xy[2 * i + 1];
        if (std::isfinite(x) && std::isfinite(y)) {
            sx.push_back(x);
            sy.push_back(y);
        }
    }
    dx.reserve(n_dst);
    dy.reserve(n_dst);
    const bool has_ext_n = (dst_normals != nullptr && dst_has_normal != nullptr);
    if (has_ext_n) {
        dnx.reserve(n_dst);
        dny.reserve(n_dst);
        dhn.reserve(n_dst);
    }
    for (int32_t i = 0; i < n_dst; ++i) {
        const double x = dst_xy[2 * i + 0];
        const double y = dst_xy[2 * i + 1];
        if (std::isfinite(x) && std::isfinite(y)) {
            dx.push_back(x);
            dy.push_back(y);
            if (has_ext_n) {
                dnx.push_back(dst_normals[2 * i + 0]);
                dny.push_back(dst_normals[2 * i + 1]);
                dhn.push_back(dst_has_normal[i]);
            }
        }
    }

    const int32_t ns = static_cast<int32_t>(sx.size());
    const int32_t nd = static_cast<int32_t>(dx.size());
    if (ns < min_inl || nd < min_inl) return out;

    if (!has_ext_n) {
        dnx.assign(nd, 0.0);
        dny.assign(nd, 0.0);
        dhn.assign(nd, 0);
        for (int32_t i = 1; i + 1 < nd; ++i) {
            const double d_prev = std::hypot(dx[i] - dx[i - 1], dy[i] - dy[i - 1]);
            const double d_next = std::hypot(dx[i + 1] - dx[i], dy[i + 1] - dy[i]);
            const double chx = dx[i + 1] - dx[i - 1];
            const double chy = dy[i + 1] - dy[i - 1];
            const double chl = std::hypot(chx, chy);
            if (d_prev < 0.55 && d_next < 0.55 && chl > 1e-6) {
                dnx[i] = -chy / chl;
                dny[i] = chx / chl;
                dhn[i] = 1;
            }
        }
    }

    const double max_corr = (max_corr_override > 0.0) ? max_corr_override : std::max(0.05, cfg.max_corr_dist_m);
    const double fine_corr = std::min(max_corr, std::max(0.05, cfg.fine_corr_dist_m));
    const double huber = std::max(0.01, cfg.huber_delta_m);

    SpatialGrid2D grid;
    grid.build(dx, dy, std::max(0.35, 0.55 * max_corr));

    double tx = init_x;
    double ty = init_y;
    double th = ith;
    bool converged = false;
    int32_t iters_done = 0;

    std::vector<int32_t> match_idx(ns, -1);
    std::vector<double> match_d2(ns, 0.0);

    const int32_t max_iters = std::max(1, cfg.max_iters);
    for (int32_t it = 0; it < max_iters; ++it) {
        iters_done = it + 1;
        const double c = std::cos(th);
        const double s = std::sin(th);
        const double corr_lim = (it < 4) ? max_corr : fine_corr;
        const double corr_d2 = corr_lim * corr_lim;

        int32_t n_in = 0;
        int32_t n_with_normal = 0;
        for (int32_t i = 0; i < ns; ++i) {
            const double wx = tx + c * sx[i] - s * sy[i];
            const double wy = ty + s * sx[i] + c * sy[i];
            double d2 = 0.0;
            const int32_t qi = grid.query(wx, wy, corr_d2, dx, dy, d2);
            match_idx[i] = qi;
            match_d2[i] = d2;
            if (qi >= 0) {
                ++n_in;
                if (dhn[qi]) ++n_with_normal;
            }
        }
        if (n_in < min_inl) break;

        double H[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
        double b[3] = {0.0, 0.0, 0.0};
        const bool use_p2p = (cfg.p2p_corner_weight > 0.0 || n_with_normal < min_inl);

        for (int32_t i = 0; i < ns; ++i) {
            const int32_t qi = match_idx[i];
            if (qi < 0) continue;
            const double px = sx[i];
            const double py = sy[i];
            const double wx = tx + c * px - s * py;
            const double wy = ty + s * px + c * py;
            const double qx = dx[qi];
            const double qy = dy[qi];
            const double dwx = -s * px - c * py;
            const double dwy = c * px - s * py;

            if (dhn[qi]) {
                const double nx = dnx[qi];
                const double ny = dny[qi];
                const double r_pl = nx * (wx - qx) + ny * (wy - qy);
                const double abs_r = std::abs(r_pl);
                const double w_pl = (abs_r <= huber) ? 1.0 : (huber / std::max(abs_r, 1e-9));
                const double j_th = nx * dwx + ny * dwy;
                H[0][0] += w_pl * nx * nx;
                H[0][1] += w_pl * nx * ny;
                H[0][2] += w_pl * nx * j_th;
                H[1][1] += w_pl * ny * ny;
                H[1][2] += w_pl * ny * j_th;
                H[2][2] += w_pl * j_th * j_th;
                b[0] += w_pl * nx * r_pl;
                b[1] += w_pl * ny * r_pl;
                b[2] += w_pl * j_th * r_pl;
            }
            if (use_p2p) {
                const double rx = wx - qx;
                const double ry = wy - qy;
                const double r_mag = std::hypot(rx, ry);
                const double w_h = (r_mag <= huber) ? 1.0 : (huber / std::max(r_mag, 1e-9));
                const double w_p = w_h * (dhn[qi] ? cfg.p2p_corner_weight : 1.0);
                if (w_p > 0.0) {
                    H[0][0] += w_p;
                    H[0][2] += w_p * dwx;
                    H[1][1] += w_p;
                    H[1][2] += w_p * dwy;
                    H[2][2] += w_p * (dwx * dwx + dwy * dwy);
                    b[0] += w_p * rx;
                    b[1] += w_p * ry;
                    b[2] += w_p * (dwx * rx + dwy * ry);
                }
            }
        }
        H[1][0] = H[0][1];
        H[2][0] = H[0][2];
        H[2][1] = H[1][2];

        // Corridor-safe odometry prior + Levenberg-Marquardt damping
        H[0][0] += cfg.prior_weight_xy + 1e-4;
        H[1][1] += cfg.prior_weight_xy + 1e-4;
        H[2][2] += cfg.prior_weight_th + 1e-4;
        b[0] += cfg.prior_weight_xy * (tx - init_x);
        b[1] += cfg.prior_weight_xy * (ty - init_y);
        b[2] += cfg.prior_weight_th * wrap_angle(th - ith);

        const double neg_b[3] = {-b[0], -b[1], -b[2]};
        double delta[3] = {0.0, 0.0, 0.0};
        if (!solve_3x3(H, neg_b, delta)) break;

        const double d_tx = clamp_d(delta[0], -0.35, 0.35);
        const double d_ty = clamp_d(delta[1], -0.35, 0.35);
        const double d_th = clamp_d(delta[2], -0.25, 0.25);
        tx += d_tx;
        ty += d_ty;
        th = wrap_angle(th + d_th);
        if (std::hypot(d_tx, d_ty) < cfg.tol && std::abs(d_th) < cfg.tol) {
            converged = true;
            break;
        }
    }

    // Final RMSE & inlier ratio
    const double cf = std::cos(th);
    const double sf = std::sin(th);
    const double fc2 = fine_corr * fine_corr;
    int32_t final_in = 0;
    double sum_e2 = 0.0;
    for (int32_t i = 0; i < ns; ++i) {
        const double wx = tx + cf * sx[i] - sf * sy[i];
        const double wy = ty + sf * sx[i] + cf * sy[i];
        double d2 = 0.0;
        const int32_t qi = grid.query(wx, wy, fc2, dx, dy, d2);
        if (qi >= 0) {
            ++final_in;
            sum_e2 += d2;
        }
    }
    const double inl_ratio = static_cast<double>(final_in) / static_cast<double>(ns);
    const double rmse = (final_in > 0) ? std::sqrt(sum_e2 / static_cast<double>(final_in)) : 1e9;

    out.raw_x = tx;
    out.raw_y = ty;
    out.raw_theta = th;
    out.rmse = rmse;
    out.inlier_ratio = inl_ratio;
    out.inliers = final_in;
    out.iters = iters_done;
    out.converged = converged ? 1 : 0;

    const double trans_corr = std::hypot(tx - init_x, ty - init_y);
    const double rot_corr = std::abs(wrap_angle(th - ith));
    const bool gate_ok = (!enforce_gate) ||
        (trans_corr <= cfg.max_trans_corr_m && rot_corr <= cfg.max_rot_corr_rad);
    const bool fitness_ok = (final_in >= min_inl && inl_ratio >= 0.45 && rmse <= 0.25 && gate_ok);

    out.x = fitness_ok ? tx : init_x;
    out.y = fitness_ok ? ty : init_y;
    out.theta = fitness_ok ? th : ith;
    out.converged = (converged && fitness_ok) ? 1 : 0;
    out.fitness_ok = fitness_ok ? 1 : 0;
    return out;
}

}  // namespace rcsim
