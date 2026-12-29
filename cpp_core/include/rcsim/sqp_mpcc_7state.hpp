#pragma once

#include <array>
#include <cstddef>

#include "rcsim/types.hpp"

namespace rcsim {

class DynamicSQPMPCC7State {
public:
    static constexpr int kMaxHorizon = 16;
    static constexpr int kNx = 7;  // [s, e_y, e_psi, vx, vy, r, delta]
    static constexpr int kNu = 2;  // [d_delta, a_x]

    explicit DynamicSQPMPCC7State(const SQPMPCCConfigC& cfg);

    void reset();

    SQPMPCCResultC solve(
        double s0,
        double ey0,
        double epsi0,
        double vx0,
        double vy0,
        double r0,
        double delta0,
        double s_min,
        double s_max,
        double mu_est,
        double dt_step,
        const double* ref_kappa,    // length horizon + 1
        const double* ref_v,        // length horizon + 1
        const double* ref_wl,       // length horizon + 1 (left half-width)
        const double* ref_wr,       // length horizon + 1 (right half-width)
        const double* rival_s_pred, // optional flattened [n_rivals * (horizon + 1)]
        const double* rival_d_pred, // optional flattened [n_rivals * (horizon + 1)]
        int32_t n_rivals);

private:
    using State = std::array<double, kNx>;
    using Input = std::array<double, kNu>;
    using MatXX = std::array<std::array<double, kNx>, kNx>;
    using MatXU = std::array<std::array<double, kNu>, kNx>;
    using MatUX = std::array<std::array<double, kNx>, kNu>;
    using MatUU = std::array<std::array<double, kNu>, kNu>;

    State step_dynamics(
        const State& x, const Input& u, double dt, double mu_eff,
        double kappa, double s_min, double s_max) const;

    double stage_cost(
        int k, const State& x, const Input& u, double mu_eff,
        double kappa, double v_ref, double wl, double wr,
        const double* riv_s, const double* riv_d, int32_t n_rivals,
        double* out_ey_viol, double* out_min_riv) const;

    void stage_cost_derivatives(
        int k, const State& x, const Input& u, double mu_eff,
        double kappa, double v_ref, double wl, double wr,
        const double* riv_s, const double* riv_d, int32_t n_rivals,
        double scale_stage,
        State& lx, Input& lu, MatXX& lxx, MatUU& luu) const;

    void linearize_dynamics(
        const State& x, const Input& u, double dt, double mu_eff,
        double kappa, double s_min, double s_max,
        MatXX& A, MatXU& B) const;

    double total_cost(
        const std::array<State, kMaxHorizon + 1>& xs,
        const std::array<Input, kMaxHorizon>& us,
        double mu_eff,
        const double* ref_kappa, const double* ref_v,
        const double* ref_wl, const double* ref_wr,
        const double* riv_s, const double* riv_d, int32_t n_rivals,
        double* out_max_viol, double* out_min_riv) const;

    SQPMPCCConfigC cfg_;
    int N_ = 12;
    std::array<Input, kMaxHorizon> u_warm_{};
    bool has_warm_ = false;
    double last_delta_ = 0.0;
};

}  // namespace rcsim
