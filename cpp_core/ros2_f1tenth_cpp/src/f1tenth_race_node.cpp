#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "ackermann_msgs/msg/ackermann_drive_stamped.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"

#include "rcsim/amcl_localizer.hpp"
#include "rcsim/cbf_safety_filter.hpp"
#include "rcsim/ekf_6state.hpp"
#include "rcsim/pl_icp.hpp"
#include "rcsim/safety_shield.hpp"
#include "rcsim/sqp_mpcc_7state.hpp"

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double wrap_angle(double a) {
    double r = std::fmod(a + kPi, 2.0 * kPi);
    if (r < 0.0) r += 2.0 * kPi;
    return r - kPi;
}

rcsim::VehicleParamsC default_f1tenth_params() {
    rcsim::VehicleParamsC p{};
    p.wheelbase_m = 0.3302;
    p.lf_m = 0.15875;
    p.lr_m = 0.17145;
    p.mass_kg = 3.74;
    p.Iz_kgm2 = 0.04712;
    p.car_width_m = 0.31;
    p.car_length_m = 0.58;
    p.C_Sf = 4.718;
    p.C_Sr = 5.4562;
    p.mu_nom = 1.0489;
    p.max_steer_rad = 0.4189;
    p.max_steer_rate_rad_s = 3.2;
    p.v_max_mps = 12.5;
    p.esc_lag_sec = 0.05;
    p.gravity = 9.81;
    return p;
}

inline double yaw_from_quat(double x, double y, double z, double w) {
    return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

struct RacelinePoint {
    double s = 0.0;
    double x = 0.0;
    double y = 0.0;
    double heading = 0.0;
    double kappa = 0.0;
    double v_ref = 6.5;
    double w_l = 1.15;
    double w_r = 1.15;
};

}  // namespace

class F1TenthRaceNodeCpp : public rclcpp::Node {
public:
    F1TenthRaceNodeCpp() : Node("f1tenth_race_node_cpp") {
        params_ = default_f1tenth_params();
        mu_est_ = params_.mu_nom;
        ekf_ = std::make_unique<rcsim::SixStateVehicleEKF>(params_);

        rcsim::ShieldConfigC sc{};
        sc.params = params_;
        sc.v_min_mps = 1.2;
        sc.v_max_mps = 6.5;
        sc.max_steer_rad = params_.max_steer_rad;
        sc.max_lidar_range_m = 15.0;
        sc.safety_margin_m = 0.08;
        sc.disparity_thresh_m = 0.30;
        sc.ttc_brake_sec = 0.28;
        sc.k_steer = 2.4;
        sc.d_lookahead_m = 4.5;
        sc.max_steer_rate_rad_s = 2.8;
        sc.car_width_m = params_.car_width_m;
        sc.car_length_m = params_.car_length_m;
        sc.tire_grip_mu = params_.mu_nom;
        shield_ = std::make_unique<rcsim::LidarSafetyShield>(sc);

        rcsim::SQPMPCCConfigC mc{};
        mc.lf_m = params_.lf_m;
        mc.lr_m = params_.lr_m;
        mc.mass_kg = params_.mass_kg;
        mc.Iz_kgm2 = params_.Iz_kgm2;
        mc.C_Sf = params_.C_Sf;
        mc.C_Sr = params_.C_Sr;
        mc.pacejka_c = 1.55;
        mc.mu_nom = params_.mu_nom;
        mc.gravity = params_.gravity;
        mc.sv_max = params_.max_steer_rate_rad_s;
        mc.a_max = 9.0;
        mc.a_brake = 9.5;
        mc.dt_mpc = 0.05;
        mc.q_ey = 14.0;
        mc.q_epsi = 10.0;
        mc.q_v = 1.2;
        mc.q_beta = 6.0;
        mc.r_ddelta = 0.35;
        mc.r_ax = 0.06;
        mc.w_bound = 260.0;
        mc.w_rival = 180.0;
        mc.margin_m = 0.32;
        mc.horizon = 12;
        mc.sqp_iters = 2;
        sqp_mpcc_ = std::make_unique<rcsim::DynamicSQPMPCC7State>(mc);

        rcsim::CBFConfigC cc{};
        cc.wheelbase_m = params_.wheelbase_m;
        cc.car_width_m = params_.car_width_m;
        cc.car_length_m = params_.car_length_m;
        cc.safety_margin_m = 0.08;
        cc.alpha_cbf = 2.6;
        cc.w_steer = 12.0;
        cc.w_accel = 1.0;
        cc.a_max = 9.0;
        cc.a_brake = 9.5;
        cc.d_stop_buffer_m = 0.25;
        cbf_ = std::make_unique<rcsim::CBFSafetyFilter>(cc);

        rcsim::AMCLConfigC ac{};
        ac.num_particles = 200;
        ac.alpha_slow = 0.015;
        ac.alpha_fast = 0.18;
        ac.seed = 42;
        amcl_ = std::make_unique<rcsim::AMCLocalizer>(ac);

        icp_cfg_.max_iters = 16;
        icp_cfg_.tol = 1e-4;
        icp_cfg_.max_corr_dist_m = 0.85;
        icp_cfg_.fine_corr_dist_m = 0.45;
        icp_cfg_.huber_delta_m = 0.12;
        icp_cfg_.min_inliers = 18;
        icp_cfg_.prior_weight_xy = 2.5;
        icp_cfg_.prior_weight_th = 0.4;
        icp_cfg_.p2p_corner_weight = 0.0;
        icp_cfg_.max_trans_corr_m = 0.65;
        icp_cfg_.max_rot_corr_rad = 0.35;

        const std::string csv_path = declare_parameter<std::string>("raceline_csv", "");
        if (!csv_path.empty()) {
            load_raceline_csv(csv_path);
        }

        drive_pub_ = create_publisher<ackermann_msgs::msg::AckermannDriveStamped>("/drive", 10);
        auto map_qos = rclcpp::QoS(rclcpp::KeepLast(1)).transient_local().reliable();
        map_sub_ = create_subscription<nav_msgs::msg::OccupancyGrid>(
            "/map", map_qos, std::bind(&F1TenthRaceNodeCpp::on_map, this, std::placeholders::_1));
        auto sensor_qos = rclcpp::SensorDataQoS();
        odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
            "/odom", sensor_qos, std::bind(&F1TenthRaceNodeCpp::on_odom, this, std::placeholders::_1));
        imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
            "/imu", sensor_qos, std::bind(&F1TenthRaceNodeCpp::on_imu, this, std::placeholders::_1));
        scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
            "/scan", sensor_qos, std::bind(&F1TenthRaceNodeCpp::on_scan, this, std::placeholders::_1));
    }

private:
    void on_map(const nav_msgs::msg::OccupancyGrid::SharedPtr msg) {
        const auto& info = msg->info;
        if (info.width == 0 || info.height == 0) return;
        amcl_->set_occupancy_grid_i8(
            msg->data.data(),
            static_cast<int32_t>(info.width),
            static_cast<int32_t>(info.height),
            info.origin.position.x,
            info.origin.position.y,
            static_cast<double>(info.resolution),
            0.20);
        amcl_->initialize_around(pose_[0], pose_[1], pose_[2], 0.25, 0.08);
        RCLCPP_INFO(get_logger(), "Loaded /map (%ux%u @ %.3fm) -> C++17 AMCL active",
                    info.width, info.height, info.resolution);
    }
    void load_raceline_csv(const std::string& path) {
        std::ifstream f(path);
        if (!f.is_open()) {
            RCLCPP_WARN(get_logger(), "Could not open raceline CSV: %s (staying in EXPLORATION)", path.c_str());
            return;
        }
        std::string line;
        raceline_.clear();
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::stringstream ss(line);
            std::string tok;
            std::vector<double> vals;
            while (std::getline(ss, tok, ',')) {
                try {
                    vals.push_back(std::stod(tok));
                } catch (...) {
                    vals.clear();
                    break;
                }
            }
            if (vals.size() >= 2) {
                RacelinePoint pt{};
                pt.x = vals[0];
                pt.y = vals[1];
                if (vals.size() >= 3) pt.v_ref = vals[2];
                if (vals.size() >= 4) pt.kappa = vals[3];
                if (vals.size() >= 5) pt.w_l = vals[4];
                if (vals.size() >= 6) pt.w_r = vals[5];
                raceline_.push_back(pt);
            }
        }
        if (raceline_.size() >= 8) {
            double s_acc = 0.0;
            for (std::size_t i = 0; i < raceline_.size(); ++i) {
                const std::size_t j = (i + 1) % raceline_.size();
                const double dx = raceline_[j].x - raceline_[i].x;
                const double dy = raceline_[j].y - raceline_[i].y;
                raceline_[i].s = s_acc;
                raceline_[i].heading = std::atan2(dy, dx);
                s_acc += std::hypot(dx, dy);
            }
            racing_mode_ = true;
            RCLCPP_INFO(get_logger(), "Loaded %zu raceline points -> RACING phase (7-state Pacejka SQP-MPCC + CBF)", raceline_.size());
        }
    }

    void on_odom(const nav_msgs::msg::Odometry::SharedPtr msg) {
        const auto& pos = msg->pose.pose.position;
        const auto& ori = msg->pose.pose.orientation;
        pose_[0] = pos.x;
        pose_[1] = pos.y;
        pose_[2] = yaw_from_quat(ori.x, ori.y, ori.z, ori.w);
        has_pose_ = true;
        speed_mps_ = msg->twist.twist.linear.x;
        if (!has_imu_yaw_) yaw_rate_ = msg->twist.twist.angular.z;
    }

    void on_imu(const sensor_msgs::msg::Imu::SharedPtr msg) {
        yaw_rate_ = msg->angular_velocity.z;
        has_imu_yaw_ = true;
    }

    void on_scan(const sensor_msgs::msg::LaserScan::SharedPtr msg) {
        const double dt = 0.025;
        const std::size_t n = msg->ranges.size();
        scan_r_d_.resize(n);
        scan_a_d_.resize(n);
        scan_local_xy_.clear();
        double d_left = 4.0, d_right = 4.0, d_front = 10.0;
        const std::size_t icp_stride = std::max<std::size_t>(1, n / 180);

        for (std::size_t i = 0; i < n; ++i) {
            const float r = msg->ranges[i];
            const double ang = msg->angle_min + static_cast<double>(i) * msg->angle_increment;
            scan_r_d_[i] = static_cast<double>(r);
            scan_a_d_[i] = ang;
            if (!std::isfinite(r) || r <= 0.05f) continue;
            if (ang > 0.35 && ang < 1.25) d_left = std::min(d_left, static_cast<double>(r));
            if (ang < -0.35 && ang > -1.25) d_right = std::min(d_right, static_cast<double>(r));
            if (std::abs(ang) < 0.22) d_front = std::min(d_front, static_cast<double>(r));
            if ((i % icp_stride) == 0 && r < 14.8f) {
                scan_local_xy_.push_back(static_cast<double>(r) * std::cos(ang));
                scan_local_xy_.push_back(static_cast<double>(r) * std::sin(ang));
            }
        }

        // Pure-C++17 localization: AMCL when /map is loaded, else PL-ICP scan-to-scan refinement
        double meas_pose[3]{pose_[0], pose_[1], pose_[2]};
        bool use_meas_pose = has_pose_;
        if (amcl_->has_map()) {
            amcl_->predict(speed_mps_, yaw_rate_, dt, 0.015, 0.010);
            amcl_->update(scan_r_d_.data(), scan_a_d_.data(), static_cast<int32_t>(n), 15.0, 18, nullptr);
            const auto est = amcl_->estimate_pose(0.75);
            meas_pose[0] = est.x;
            meas_pose[1] = est.y;
            meas_pose[2] = est.theta;
            use_meas_pose = true;
        } else if (!prev_world_xy_.empty() && scan_local_xy_.size() >= 36) {
            const auto icp = rcsim::pl_icp_match_2d(
                scan_local_xy_.data(), static_cast<int32_t>(scan_local_xy_.size() / 2),
                prev_world_xy_.data(), static_cast<int32_t>(prev_world_xy_.size() / 2),
                nullptr, nullptr, pose_[0], pose_[1], pose_[2], icp_cfg_, -1.0, 1);
            if (icp.fitness_ok) {
                meas_pose[0] = icp.x;
                meas_pose[1] = icp.y;
                meas_pose[2] = icp.theta;
                use_meas_pose = true;
            }
        }
        if (scan_local_xy_.size() >= 36) {
            const double c = std::cos(meas_pose[2]);
            const double s = std::sin(meas_pose[2]);
            prev_world_xy_.resize(scan_local_xy_.size());
            for (std::size_t k = 0; k + 1 < scan_local_xy_.size(); k += 2) {
                prev_world_xy_[k] = meas_pose[0] + c * scan_local_xy_[k] - s * scan_local_xy_[k + 1];
                prev_world_xy_[k + 1] = meas_pose[1] + s * scan_local_xy_[k] + c * scan_local_xy_[k + 1];
            }
        }

        ekf_->predict(dt, last_steer_, 0.0);
        const double spds[1] = {speed_mps_};
        const double yrs[1] = {yaw_rate_};
        ekf_->update_sensors(spds, 1, yrs, 1, last_steer_, use_meas_pose ? meas_pose : nullptr);
        ekf_->set_mu_est(mu_est_);
        const auto st = ekf_->state();

        double steer_nom = 0.0;
        double spd_nom = 0.0;
        bool emergency = false;

        if (racing_mode_ && raceline_.size() >= 8) {
            std::size_t best = 0;
            double best_d2 = 1e18;
            for (std::size_t i = 0; i < raceline_.size(); ++i) {
                const double dx = st.x - raceline_[i].x;
                const double dy = st.y - raceline_[i].y;
                const double d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; best = i; }
            }
            const auto& rp = raceline_[best];
            const double nx = -std::sin(rp.heading);
            const double ny = std::cos(rp.heading);
            const double ey0 = (st.x - rp.x) * nx + (st.y - rp.y) * ny;
            const double epsi0 = wrap_angle(st.psi - rp.heading);

            std::array<double, 13> rk{}, rv{}, rwl{}, rwr{};
            for (int k = 0; k < 13; ++k) {
                const std::size_t idx = (best + static_cast<std::size_t>(k * 2)) % raceline_.size();
                rk[k] = raceline_[idx].kappa;
                rv[k] = raceline_[idx].v_ref;
                rwl[k] = raceline_[idx].w_l;
                rwr[k] = raceline_[idx].w_r;
            }
            const auto mpcc_res = sqp_mpcc_->solve(
                rp.s, ey0, epsi0, std::max(0.4, st.vx), st.vy, st.yaw_rate, last_steer_,
                -params_.max_steer_rad, params_.max_steer_rad, mu_est_, dt,
                rk.data(), rv.data(), rwl.data(), rwr.data(), nullptr, nullptr, 0);
            steer_nom = mpcc_res.steer_rad;
            spd_nom = mpcc_res.target_speed_mps;
            emergency = (mpcc_res.fallback != 0);
        } else {
            const auto out = shield_->compute_reactive_control(
                msg->ranges.data(), n, msg->angle_min, msg->angle_max,
                st.vx, dt, nullptr, 0, 1, mu_est_);
            steer_nom = out.steering_rad;
            spd_nom = out.target_speed_mps;
            emergency = (out.emergency_brake != 0);
        }

        const double accel_nom = std::max(-9.5, std::min(9.0, (spd_nom - st.vx) / std::max(0.05, dt)));
        const auto safe = cbf_->filter(
            steer_nom, accel_nom, st.vx, -params_.max_steer_rad, params_.max_steer_rad,
            dt, mu_est_, d_left, d_right, d_front, 0.0, 0.0, 0.0, 0);
        last_steer_ = safe.steer_rad;
        double spd_out = spd_nom;
        if (safe.num_constraints > 0 && safe.accel_mps2 < accel_nom - 0.05) {
            spd_out = std::min(spd_out, std::max(0.0, st.vx + safe.accel_mps2 * 0.08));
        }

        ackermann_msgs::msg::AckermannDriveStamped cmd;
        cmd.header.stamp = now();
        cmd.header.frame_id = "base_link";
        cmd.drive.steering_angle = static_cast<float>(safe.steer_rad);
        cmd.drive.speed = static_cast<float>(emergency ? 0.0 : spd_out);
        drive_pub_->publish(cmd);
    }

    rcsim::VehicleParamsC params_{};
    rcsim::PLICPConfigC icp_cfg_{};
    double mu_est_ = 1.0489;
    bool racing_mode_ = false;
    std::vector<RacelinePoint> raceline_;
    std::vector<double> scan_r_d_;
    std::vector<double> scan_a_d_;
    std::vector<double> scan_local_xy_;
    std::vector<double> prev_world_xy_;
    std::unique_ptr<rcsim::AMCLocalizer> amcl_;
    std::unique_ptr<rcsim::SixStateVehicleEKF> ekf_;
    std::unique_ptr<rcsim::LidarSafetyShield> shield_;
    std::unique_ptr<rcsim::DynamicSQPMPCC7State> sqp_mpcc_;
    std::unique_ptr<rcsim::CBFSafetyFilter> cbf_;
    rclcpp::Publisher<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr drive_pub_;
    rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
    double pose_[3]{0.0, 0.0, 0.0};
    bool has_pose_ = false;
    bool has_imu_yaw_ = false;
    double speed_mps_ = 0.0;
    double yaw_rate_ = 0.0;
    double last_steer_ = 0.0;
};

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<F1TenthRaceNodeCpp>());
    rclcpp::shutdown();
    return 0;
}
