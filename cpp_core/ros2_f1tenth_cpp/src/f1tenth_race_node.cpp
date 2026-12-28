#include <cmath>
#include <memory>
#include <vector>

#include "ackermann_msgs/msg/ackermann_drive_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"

#include "rcsim/ekf_6state.hpp"
#include "rcsim/safety_shield.hpp"

namespace {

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

}  // namespace

class F1TenthRaceNodeCpp : public rclcpp::Node {
public:
    F1TenthRaceNodeCpp() : Node("f1tenth_race_node_cpp") {
        const auto params = default_f1tenth_params();
        ekf_ = std::make_unique<rcsim::SixStateVehicleEKF>(params);

        rcsim::ShieldConfigC sc{};
        sc.params = params;
        sc.v_min_mps = 1.2;
        sc.v_max_mps = 6.5;
        sc.max_steer_rad = params.max_steer_rad;
        sc.max_lidar_range_m = 15.0;
        sc.safety_margin_m = 0.08;
        sc.disparity_thresh_m = 0.30;
        sc.ttc_brake_sec = 0.28;
        sc.k_steer = 2.4;
        sc.d_lookahead_m = 4.5;
        sc.max_steer_rate_rad_s = 2.8;
        sc.car_width_m = params.car_width_m;
        sc.car_length_m = params.car_length_m;
        sc.tire_grip_mu = params.mu_nom;
        shield_ = std::make_unique<rcsim::LidarSafetyShield>(sc);

        drive_pub_ = create_publisher<ackermann_msgs::msg::AckermannDriveStamped>("/drive", 10);
        auto sensor_qos = rclcpp::SensorDataQoS();
        odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
            "/odom", sensor_qos, std::bind(&F1TenthRaceNodeCpp::on_odom, this, std::placeholders::_1));
        imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
            "/imu", sensor_qos, std::bind(&F1TenthRaceNodeCpp::on_imu, this, std::placeholders::_1));
        scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
            "/scan", sensor_qos, std::bind(&F1TenthRaceNodeCpp::on_scan, this, std::placeholders::_1));
    }

private:
    void on_odom(const nav_msgs::msg::Odometry::SharedPtr msg) {
        const auto& pos = msg->pose.pose.position;
        const auto& ori = msg->pose.pose.orientation;
        pose_[0] = pos.x;
        pose_[1] = pos.y;
        pose_[2] = yaw_from_quat(ori.x, ori.y, ori.z, ori.w);
        has_pose_ = true;
        speed_mps_ = msg->twist.twist.linear.x;
        if (!has_imu_yaw_) {
            yaw_rate_ = msg->twist.twist.angular.z;
        }
    }

    void on_imu(const sensor_msgs::msg::Imu::SharedPtr msg) {
        yaw_rate_ = msg->angular_velocity.z;
        has_imu_yaw_ = true;
    }

    void on_scan(const sensor_msgs::msg::LaserScan::SharedPtr msg) {
        const double dt = 0.025;
        ekf_->predict(dt, last_steer_, 0.0);
        const double spds[1] = {speed_mps_};
        const double yrs[1] = {yaw_rate_};
        ekf_->update_sensors(spds, 1, yrs, 1, last_steer_, has_pose_ ? pose_ : nullptr);

        const auto st = ekf_->state();
        const auto out = shield_->compute_reactive_control(
            msg->ranges.data(), msg->ranges.size(),
            msg->angle_min, msg->angle_max,
            st.vx, dt, nullptr, 0, 0, 0.0);
        last_steer_ = out.steering_rad;

        ackermann_msgs::msg::AckermannDriveStamped cmd;
        cmd.header.stamp = now();
        cmd.header.frame_id = "base_link";
        cmd.drive.steering_angle = static_cast<float>(out.steering_rad);
        cmd.drive.speed = static_cast<float>(out.emergency_brake ? 0.0 : out.target_speed_mps);
        drive_pub_->publish(cmd);
    }

    std::unique_ptr<rcsim::SixStateVehicleEKF> ekf_;
    std::unique_ptr<rcsim::LidarSafetyShield> shield_;
    rclcpp::Publisher<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr drive_pub_;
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
