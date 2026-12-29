#pragma once

#include <cstdint>

namespace rcsim {

struct VehicleParamsC {
    double wheelbase_m;
    double lf_m;
    double lr_m;
    double mass_kg;
    double Iz_kgm2;
    double car_width_m;
    double car_length_m;
    double C_Sf;
    double C_Sr;
    double mu_nom;
    double max_steer_rad;
    double max_steer_rate_rad_s;
    double v_max_mps;
    double esc_lag_sec;
    double gravity;
};

struct VehicleStateC {
    double x;
    double y;
    double psi;
    double vx;
    double vy;
    double yaw_rate;
    double steer_rad;
    double timestamp_sec;
};

struct DARELQRConfigC {
    double wheelbase_m;
    double q0;
    double q1;
    double q2;
    double q3;
    double r_weight;
    double straight_fb_scale;
    double curve_fb_scale;
    double single_line_fb_mult;
    double acq_enter_ey_m;
    double acq_exit_ey_m;
    double acq_gain;
    double acq_merge_len_m;
    double max_curve_speed_mps;
    double a_lat_max_mps2;
};

struct DARELQRResultC {
    double steer_rad;
    double v_cap_mps;
    double K[4];
    double e_y;
    double e_psi;
    double delta_ff;
    double delta_fb;
    int32_t acquisition_active;
};

struct ShieldConfigC {
    VehicleParamsC params;
    double v_min_mps;
    double v_max_mps;
    double max_steer_rad;
    double max_lidar_range_m;
    double safety_margin_m;
    double disparity_thresh_m;
    double ttc_brake_sec;
    double k_steer;
    double d_lookahead_m;
    double max_steer_rate_rad_s;
    double car_width_m;
    double car_length_m;
    double tire_grip_mu;
};

struct ShieldOutputC {
    double steering_rad;
    double steering_norm;
    double target_speed_mps;
    double throttle_norm;
    double brake_norm;
    double ttc_sec;
    double min_front_dist_m;
    int32_t emergency_brake;
    int32_t in_recovery;
    int32_t is_blockade;
    double passable_width_m;
};

struct SQPMPCCConfigC {
    double lf_m;
    double lr_m;
    double mass_kg;
    double Iz_kgm2;
    double C_Sf;
    double C_Sr;
    double pacejka_c;
    double mu_nom;
    double gravity;
    double sv_max;
    double a_max;
    double a_brake;
    double dt_mpc;
    double q_ey;
    double q_epsi;
    double q_v;
    double q_beta;
    double r_ddelta;
    double r_ax;
    double w_bound;
    double w_rival;
    double margin_m;
    int32_t horizon;
    int32_t sqp_iters;
};

struct SQPMPCCResultC {
    double steer_rad;
    double target_speed_mps;
    double accel_mps2;
    double solve_us;
    double max_ey_viol;
    double min_rival_dist;
    double blend_lambda;
    double mu_eff;
    int32_t sqp_iters;
    int32_t fallback;
};

struct CBFConfigC {
    double wheelbase_m;
    double car_width_m;
    double car_length_m;
    double safety_margin_m;
    double alpha_cbf;
    double w_steer;
    double w_accel;
    double a_max;
    double a_brake;
    double d_stop_buffer_m;
};

struct CBFResultC {
    double steer_rad;
    double accel_mps2;
    double target_speed_mps;
    double min_barrier_val;
    int32_t intervened;
    int32_t num_constraints;
};

}  // namespace rcsim
