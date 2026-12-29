#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "rcsim/types.hpp"

namespace rcsim {

// Stateless batch scorer matching slam_mapper._amcl_score_particles_numba (< 1e-4 parity).
void amcl_score_particles_batch(
    const double* particles,  // [n_particles * 3] row-major (x, y, theta)
    int32_t n_particles,
    const double* r_sub,      // [n_rays]
    const double* a_sub,      // [n_rays]
    int32_t n_rays,
    const double* probs,      // [ny * nx] row-major
    const double* field,      // [ny * nx] row-major
    double origin_x,
    double origin_y,
    double resolution_m,
    int32_t nx,
    int32_t ny,
    double* out_log_like,     // [n_particles]
    double* out_mean_obs);    // [n_particles]

// Compiled C++17 Likelihood-Field Augmented-MCL localizer (zero steady-state alloc).
class AMCLocalizer {
public:
    explicit AMCLocalizer(const AMCLConfigC& cfg);

    void set_map(
        const double* probs,
        const double* field,
        int32_t nx,
        int32_t ny,
        double origin_x,
        double origin_y,
        double resolution_m);

    // Builds occupancy probabilities & Gaussian likelihood field directly from ROS /map OccupancyGrid.
    void set_occupancy_grid_i8(
        const int8_t* occ_i8,
        int32_t nx,
        int32_t ny,
        double origin_x,
        double origin_y,
        double resolution_m,
        double sigma_hit_m = 0.20);

    bool has_map() const { return has_map_; }

    void initialize_around(
        double x, double y, double theta,
        double std_xy = 0.25, double std_theta = 0.08);

    void predict(
        double v_mps, double yaw_rate_rps, double dt,
        double pos_noise_xy = 0.015, double pos_noise_theta = 0.010);

    void update(
        const double* ranges,
        const double* angles,
        int32_t n_rays,
        double max_range_m = 12.0,
        int32_t subsample = 18,
        const uint8_t* ignore_mask = nullptr);

    AMCLPoseC estimate_pose(double cluster_radius_m = 0.75) const;

    const std::vector<double>& particles() const { return particles_; }
    const std::vector<double>& weights() const { return weights_; }

private:
    void systematic_resample(
        double n_eff, double p_rand,
        const double* r_sub, const double* a_sub, int32_t n_sub);
    void reseed_free_space(
        const std::vector<int32_t>& indices,
        const double* r_sub, const double* a_sub, int32_t n_sub);

    AMCLConfigC cfg_;
    int32_t n_ = 200;
    std::mt19937_64 rng_;
    std::vector<double> particles_;   // [n_ * 3]
    std::vector<double> weights_;     // [n_]
    std::vector<double> log_w_buf_;   // scratch
    std::vector<double> log_l_buf_;   // scratch
    std::vector<double> mean_o_buf_;  // scratch
    std::vector<double> part_tmp_;    // scratch
    std::vector<double> cumsum_buf_;  // scratch
    std::vector<double> r_sub_buf_;   // scratch
    std::vector<double> a_sub_buf_;   // scratch

    std::vector<double> probs_;
    std::vector<double> field_;
    std::vector<int32_t> free_cells_x_;
    std::vector<int32_t> free_cells_y_;
    int32_t nx_ = 0;
    int32_t ny_ = 0;
    double origin_x_ = 0.0;
    double origin_y_ = 0.0;
    double resolution_m_ = 0.15;
    bool has_map_ = false;

    double w_slow_ = 0.0;
    double w_fast_ = 0.0;
    bool w_init_ = false;
    int32_t kidnap_recoveries_ = 0;
};

}  // namespace rcsim
