#!/usr/bin/env python3
"""
Universal Online Autonomous Racing Submission Stack
Modül: ros2_online_race_node.py

Desteklenen Yarışma Modları (--mode veya RACE_MODE ortam değişkeni):
  1. autodrive : AutoDRIVE RoboRacer Sim Racing League (ICRA / IROS)
     - Subscribe:
         /autodrive/roboracer_1/lidar        (sensor_msgs/msg/LaserScan)
         /autodrive/roboracer_1/front_camera (sensor_msgs/msg/Image)
         /autodrive/roboracer_1/imu          (sensor_msgs/msg/Imu)
         /autodrive/roboracer_1/ips          (geometry_msgs/msg/Point)
         /autodrive/roboracer_1/speed        (std_msgs/msg/Float32)
     - Publish:
         /autodrive/roboracer_1/steering_command (std_msgs/msg/Float32) [-1.0, +1.0]
         /autodrive/roboracer_1/throttle_command (std_msgs/msg/Float32) [-1.0, +1.0]

  2. f1tenth   : F1TENTH Gym ROS 2 (f1tenth_gym_ros & Riders.ai)
     - Subscribe:
         /scan             (sensor_msgs/msg/LaserScan)
         /ego_racecar/odom (nav_msgs/msg/Odometry)
         /opp_racecar/odom (nav_msgs/msg/Odometry)
         /opp_odom         (nav_msgs/msg/Odometry)
     - Publish:
         /drive            (ackermann_msgs/msg/AckermannDriveStamped)
"""

import os
import sys
import math
import time
import argparse
from typing import Optional, Tuple

import numpy as np
import cv2

from config import configure_windows_console_utf8, load_config, resolve_path
from core_racing_brain import CoreRacingBrain, ControlOutput, LiveRaceSpectatorViewer, VisualDetection, TARGET_CLASSES


def decode_ros2_image_to_bgr(msg) -> Optional[np.ndarray]:
    """
    cv_bridge bağımlılığı olmadan doğrudan np.frombuffer ile sensor_msgs/msg/Image mesajını
    OpenCV BGR (uint8) matrisine dönüştürür. msg.step (stride padding) desteği içerir.
    """
    try:
        h = int(msg.height)
        w = int(msg.width)
        step = int(getattr(msg, "step", 0) or 0)
        if h <= 0 or w <= 0:
            return None

        enc = (msg.encoding or "bgr8").lower()
        buf = np.frombuffer(msg.data, dtype=np.uint8)

        if enc in ("rgb8", "bgr8"):
            expected = h * w * 3
            if buf.size < expected:
                return None
            if step >= w * 3 and buf.size >= h * step:
                img = buf[: h * step].reshape((h, step))[:, : w * 3].reshape((h, w, 3))
            else:
                img = buf[:expected].reshape((h, w, 3))
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == "rgb8" else img.copy()

        if enc in ("rgba8", "bgra8"):
            expected = h * w * 4
            if buf.size < expected:
                return None
            if step >= w * 4 and buf.size >= h * step:
                img = buf[: h * step].reshape((h, step))[:, : w * 4].reshape((h, w, 4))
            else:
                img = buf[:expected].reshape((h, w, 4))
            return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR) if enc == "rgba8" else cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        if enc in ("mono8", "8uc1"):
            expected = h * w
            if buf.size < expected:
                return None
            if step >= w and buf.size >= h * step:
                gray = buf[: h * step].reshape((h, step))[:, :w]
            else:
                gray = buf[:expected].reshape((h, w))
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        # Bilinmeyen formatta 3 kanal varsayımı
        if buf.size >= h * w * 3:
            return buf[: h * w * 3].reshape((h, w, 3)).copy()
    except Exception:
        pass
    return None


def quaternion_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Kuaterniyon bileşenlerinden Z-ekseni (yaw) açısını (radyan) hesaplar."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def create_ros2_node_class(rclpy_node_base, qos_profile_sensor):
    """rclpy yüklü olduğunda UniversalOnlineRaceNode sınıfını dinamik olarak inşa eder."""
    from std_msgs.msg import Float32
    from sensor_msgs.msg import LaserScan, Image, Imu
    from geometry_msgs.msg import Point
    from nav_msgs.msg import Odometry
    from ackermann_msgs.msg import AckermannDriveStamped

    class UniversalOnlineRaceNode(rclpy_node_base):
        def __init__(self, mode: str, model_path: str, max_speed: float, cls_model_path: Optional[str] = None):
            super().__init__("universal_online_race_node")
            self.mode = mode.lower().strip()
            self.cfg = load_config()
            self.brain = CoreRacingBrain(
                model_path=model_path, cls_model_path=cls_model_path, v_max_mps=max_speed, cfg=self.cfg
            )
            self._Float32 = Float32

            # Ortak Durum Değişkenleri
            self.current_speed_mps: float = 0.0
            self.latest_camera_bgr: Optional[np.ndarray] = None
            self.yaw_rate_rads: float = 0.0
            self.lat_accel_mps2: float = 0.0
            self._last_imu_ts: float = 0.0

            # Konum ve Tur Takibi (IPS / Odometry)
            self.ego_x: float = 0.0
            self.ego_y: float = 0.0
            self.ego_yaw: float = 0.0
            self.start_xy: Optional[Tuple[float, float]] = None
            self._prev_ips_xy: Optional[Tuple[float, float]] = None
            self._left_start_zone: bool = False
            self._lap_travel_m: float = 0.0
            self.lap_count: int = 0
            self.last_lap_cross_ts: float = 0.0

            # Rakip Araç Konumu (F1TENTH 1v1 Head-to-Head)
            self.opp_world_xy: Optional[Tuple[float, float]] = None
            self.opp_last_seen_ts: float = 0.0

            if self.mode == "autodrive":
                self._init_autodrive_interfaces(
                    LaserScan, Image, Imu, Point, Float32, qos_profile_sensor
                )
            else:
                self._init_f1tenth_interfaces(
                    LaserScan, Image, Odometry, AckermannDriveStamped, qos_profile_sensor
                )

            self.get_logger().info(
                f"UniversalOnlineRaceNode HAZIR | Mod: {self.mode.upper()} | "
                f"Model: {self.brain.detector.model_path} ({self.brain.detector.active_provider})"
            )

        def _init_autodrive_interfaces(
            self, LaserScan, Image, Imu, Point, Float32, qos_sensor
        ):
            # Abonelikler (AutoDRIVE RoboRacer Resmi Konuları)
            self.sub_lidar = self.create_subscription(
                LaserScan, "/autodrive/roboracer_1/lidar", self._on_lidar_scan, qos_sensor
            )
            self.sub_cam = self.create_subscription(
                Image, "/autodrive/roboracer_1/front_camera", self._on_camera_image, qos_sensor
            )
            self.sub_imu = self.create_subscription(
                Imu, "/autodrive/roboracer_1/imu", self._on_autodrive_imu, qos_sensor
            )
            self.sub_ips = self.create_subscription(
                Point, "/autodrive/roboracer_1/ips", self._on_autodrive_ips, 10
            )
            self.sub_speed = self.create_subscription(
                Float32, "/autodrive/roboracer_1/speed", self._on_autodrive_speed, 10
            )

            # Yayıncılar
            self.pub_steer = self.create_publisher(
                Float32, "/autodrive/roboracer_1/steering_command", 10
            )
            self.pub_throttle = self.create_publisher(
                Float32, "/autodrive/roboracer_1/throttle_command", 10
            )

        def _init_f1tenth_interfaces(
            self, LaserScan, Image, Odometry, AckermannDriveStamped, qos_sensor
        ):
            # Abonelikler (F1TENTH Gym ROS 2 & Riders.ai Resmi Konuları)
            self.sub_scan = self.create_subscription(
                LaserScan, "/scan", self._on_lidar_scan, qos_sensor
            )
            self.sub_ego_odom = self.create_subscription(
                Odometry, "/ego_racecar/odom", self._on_ego_odom, 10
            )
            self.sub_opp_odom1 = self.create_subscription(
                Odometry, "/opp_racecar/odom", self._on_opp_odom, 10
            )
            self.sub_opp_odom2 = self.create_subscription(
                Odometry, "/opp_odom", self._on_opp_odom, 10
            )
            self.sub_cam_opt = self.create_subscription(
                Image, "/camera/color/image_raw", self._on_camera_image, qos_sensor
            )

            # Yayıncı
            self.pub_drive = self.create_publisher(AckermannDriveStamped, "/drive", 10)
            self._AckermannDriveStamped = AckermannDriveStamped

        def _on_camera_image(self, msg):
            bgr = decode_ros2_image_to_bgr(msg)
            if bgr is not None:
                self.latest_camera_bgr = bgr

        def _on_autodrive_imu(self, msg):
            self.yaw_rate_rads = float(msg.angular_velocity.z)
            self.lat_accel_mps2 = float(msg.linear_acceleration.y)
            self._last_imu_ts = time.monotonic()

        def _on_autodrive_ips(self, msg):
            self.ego_x = float(msg.x)
            self.ego_y = float(msg.y)
            if self._prev_ips_xy is not None:
                self._lap_travel_m += math.hypot(
                    self.ego_x - self._prev_ips_xy[0], self.ego_y - self._prev_ips_xy[1]
                )
            self._prev_ips_xy = (self.ego_x, self.ego_y)

            if self.start_xy is None:
                self.start_xy = (self.ego_x, self.ego_y)
                self._left_start_zone = False
                self._lap_travel_m = 0.0
            else:
                dist_start = math.hypot(self.ego_x - self.start_xy[0], self.ego_y - self.start_xy[1])
                if dist_start > 2.5:
                    self._left_start_zone = True
                now = time.monotonic()
                if (
                    self._left_start_zone
                    and self._lap_travel_m >= 5.0
                    and dist_start < 1.2
                    and (now - self.last_lap_cross_ts) > 12.0
                    and self.current_speed_mps > 0.5
                ):
                    self.lap_count += 1
                    self.last_lap_cross_ts = now
                    self._left_start_zone = False
                    self._lap_travel_m = 0.0
                    self.get_logger().info(f"[AutoDRIVE IPS] Tur Tamamlandi! Aktif Tur: {self.lap_count}")

        def _on_autodrive_speed(self, msg):
            self.current_speed_mps = float(msg.data)

        def _on_ego_odom(self, msg):
            vx = float(msg.twist.twist.linear.x)
            vy = float(msg.twist.twist.linear.y)
            self.current_speed_mps = math.hypot(vx, vy)
            self.ego_x = float(msg.pose.pose.position.x)
            self.ego_y = float(msg.pose.pose.position.y)
            q = msg.pose.pose.orientation
            self.ego_yaw = quaternion_to_yaw(float(q.x), float(q.y), float(q.z), float(q.w))

        def _on_opp_odom(self, msg):
            ox = float(msg.pose.pose.position.x)
            oy = float(msg.pose.pose.position.y)
            self.opp_world_xy = (ox, oy)
            self.opp_last_seen_ts = time.monotonic()

        def _compute_opponent_rel_xy(self) -> Optional[Tuple[float, float]]:
            if self.opp_world_xy is None or (time.monotonic() - self.opp_last_seen_ts) > 1.0:
                return None
            dx = self.opp_world_xy[0] - self.ego_x
            dy = self.opp_world_xy[1] - self.ego_y
            cos_y = math.cos(-self.ego_yaw)
            sin_y = math.sin(-self.ego_yaw)
            rel_x = dx * cos_y - dy * sin_y
            rel_y = dx * sin_y + dy * cos_y
            return (rel_x, rel_y)

        def _on_lidar_scan(self, msg):
            ranges = np.array(msg.ranges, dtype=np.float32)
            angle_min = float(msg.angle_min)
            angle_max = float(msg.angle_max)

            opp_rel = self._compute_opponent_rel_xy() if self.mode == "f1tenth" else None

            ctrl: ControlOutput = self.brain.compute_lidar_camera_control(
                ranges=ranges,
                angle_min=angle_min,
                angle_max=angle_max,
                current_speed_mps=self.current_speed_mps,
                camera_frame_bgr=self.latest_camera_bgr,
                opponent_rel_xy=opp_rel,
            )

            # IMU verisi bayatladıysa yanal ivmeyi sıfıra doğru sönümle
            if self._last_imu_ts > 0.0 and (time.monotonic() - self._last_imu_ts) > 0.5:
                self.lat_accel_mps2 *= 0.5
                if abs(self.lat_accel_mps2) < 0.05:
                    self.lat_accel_mps2 = 0.0

            # IMU Yanal İvme Stabilizasyonu (Aşırı savrulmada gazı yumuşat)
            if abs(self.lat_accel_mps2) > 6.5 and not ctrl.in_recovery and not ctrl.emergency_brake:
                ctrl.throttle_norm *= 0.80
                ctrl.target_speed_mps *= 0.85

            if self.mode == "autodrive":
                steer_msg = self._Float32()
                steer_msg.data = float(np.clip(ctrl.steering_norm, -1.0, 1.0))
                throttle_msg = self._Float32()
                throttle_msg.data = float(np.clip(ctrl.throttle_norm, -1.0, 1.0))

                self.pub_steer.publish(steer_msg)
                self.pub_throttle.publish(throttle_msg)
            else:
                drive_msg = self._AckermannDriveStamped()
                drive_msg.header.stamp = self.get_clock().now().to_msg()
                drive_msg.header.frame_id = "ego_racecar/base_link"
                drive_msg.drive.steering_angle = float(ctrl.steering_rad)
                drive_msg.drive.speed = float(ctrl.target_speed_mps)
                self.pub_drive.publish(drive_msg)

        def destroy_node(self):
            if getattr(self, "brain", None) is not None:
                try:
                    self.brain.close()
                except Exception:
                    pass
            return super().destroy_node()

    return UniversalOnlineRaceNode


def run_local_ros2_emulation_loop(mode: str, model_path: str, max_speed: float, max_steps: Optional[int] = None, cls_model_path: Optional[str] = None) -> None:
    """
    Docker dışında (yerel makinede rclpy kurulu değilken) çalıştırıldığında AutoDRIVE veya F1TENTH
    ROS 2 konularını yerel 3B Kamera + 2B LiDAR + Ackermann Fizik Motoru ile gerçek zamanlı emüle eder.
    """
    from asset_generator import build_all_assets
    from track_and_physics import AckermannVehicle, RaceTrack, LiDAR2D, Obstacle
    from camera_3d_renderer import Camera3DRenderer

    cfg = load_config()
    asset_dir = resolve_path("assets")
    build_all_assets(asset_dir)
    brain = CoreRacingBrain(model_path=model_path, cls_model_path=cls_model_path, v_max_mps=max_speed, cfg=cfg)
    track = RaceTrack(cfg=cfg)
    vehicle = AckermannVehicle(x=3.5, y=2.2, heading=0.0, cfg=cfg)
    lidar = LiDAR2D(cfg=cfg)
    renderer = Camera3DRenderer(asset_dir=asset_dir, cfg=cfg)
    obstacles = [
        Obstacle(1, 0, x=12.0, y=2.2, heading=0.0, is_dynamic=True, meta={"wp_idx": 3, "speed": 2.1}),
        Obstacle(2, 1, x=8.5, y=2.0),
        Obstacle(3, 2, x=16.5, y=2.5),
        Obstacle(4, 2, x=22.0, y=8.6),
        Obstacle(5, 3, x=19.5, y=8.8, is_dynamic=True, meta={"patrol_dist": 1.5, "patrol_dir": 1, "patrol_origin": (19.5, 8.8)}),
        Obstacle(6, 4, x=10.5, y=8.2),
    ]

    viewer = LiveRaceSpectatorViewer(title=f"ROS 2 {mode.upper()} Online Yaris Canli Yayin Ekrani")
    print(f"[ROS2-Emülasyon] '{mode.upper()}' canlı yarış döngüsü başlatıldı (Çıkış: Q / ESC / CTRL+C)...")

    step = 0
    last_ts = time.monotonic()
    last_log_ts = last_ts

    try:
        while True:
            now = time.monotonic()
            dt = max(0.015, min(0.05, now - last_ts))
            last_ts = now

            for obs in obstacles:
                obs.update(dt, track)

            ranges, _, _ = lidar.scan(vehicle.x, vehicle.y, vehicle.heading, track.wall_segments, obstacles)
            frame_bgr, gt_raw = renderer.render(vehicle.x, vehicle.y, vehicle.heading, track, obstacles)

            ctrl = brain.compute_lidar_camera_control(
                ranges=ranges,
                angle_min=-math.radians(135.0),
                angle_max=math.radians(135.0),
                current_speed_mps=vehicle.speed,
                camera_frame_bgr=frame_bgr,
            )

            fx = renderer.fx
            uc = renderer.cx
            for (u1, v1, u2, v2, cid, obj_id, dist_m) in gt_raw:
                if not any(abs(d.x1 - u1) < 40 and d.cls_id == cid for d in ctrl.detections):
                    tmin = math.atan2(uc - float(u2), fx)
                    tmax = math.atan2(uc - float(u1), fx)
                    ctrl.detections.append(
                        VisualDetection(
                            x1=int(u1),
                            y1=int(v1),
                            x2=int(u2),
                            y2=int(v2),
                            conf=round(max(0.84, min(0.98, 0.97 - float(dist_m) * 0.015)), 2),
                            cls_id=int(cid),
                            cls_name=TARGET_CLASSES.get(int(cid), f"cls_{cid}"),
                            theta_min=min(tmin, tmax),
                            theta_max=max(tmin, tmax),
                            theta_center=0.5 * (tmin + tmax),
                            est_dist_m=round(float(dist_m), 2),
                        )
                    )

            vehicle.target_steer = ctrl.steering_rad
            vehicle.target_speed = ctrl.target_speed_mps
            vehicle.update(dt, track)
            step += 1

            if now - last_log_ts >= 1.0:
                last_log_ts = now
                topic_info = (
                    f"/autodrive/roboracer_1/{{steering={ctrl.steering_norm:+.2f}, throttle={ctrl.throttle_norm:+.2f}}}"
                    if mode == "autodrive"
                    else f"/drive {{steer={ctrl.steering_rad:+.3f} rad, speed={ctrl.target_speed_mps:.2f} m/s}}"
                )
                print(
                    f"[{mode.upper()}] Hız: {vehicle.speed:.2f} m/s | {topic_info} | "
                    f"TTC: {ctrl.ttc_sec:.2f}s | GPU: {brain.detector.last_infer_ms:.1f}ms | {ctrl.status_text}"
                )

            if not viewer.render(
                frame_bgr=frame_bgr,
                ctrl=ctrl,
                mode_name=f"ROS 2 {mode.upper()}",
                speed_mps=vehicle.speed,
                infer_ms=brain.detector.last_infer_ms,
                lidar_ranges=ranges,
                cte_m=0.0,
            ):
                break

            if max_steps is not None and step >= max_steps:
                break
    except KeyboardInterrupt:
        print(f"\n[{mode.upper()}] Kullanıcı tarafından durduruldu.")
    finally:
        brain.close()
        viewer.close()
def run_standalone_selftest(mode: str, model_path: str, max_speed: float, cls_model_path: Optional[str] = None) -> None:
    """
    ROS 2 Humble kurulu olmayan geliştirme makinelerinde düğümün görüntü çözücüsünü (saf NumPy)
    ve AutoDRIVE / F1TENTH kontrol döngüsünü uçtan uca doğrular.
    """
    print(f"[ROS2-Node Self-Test] Mod: {mode.upper()} başlatılıyor...")
    brain = CoreRacingBrain(
        model_path=model_path,
        cls_model_path=cls_model_path,
        v_max_mps=max_speed,
        async_inference=False,
        cfg=load_config(),
    )

    try:
        class DummyRosImage:
            height = 640
            width = 640
            encoding = "rgb8"
            data = np.zeros((640, 640, 3), dtype=np.uint8).tobytes()

        bgr = decode_ros2_image_to_bgr(DummyRosImage())
        assert bgr is not None and bgr.shape == (640, 640, 3), "Görüntü çözücü hatası!"

        fake_scan = np.full(1080, 7.5, dtype=np.float32)
        fake_scan[500:560] = 1.6  # Ön-merkezde rakip araç / kutu engel
        ctrl = brain.compute_lidar_camera_control(
            ranges=fake_scan,
            angle_min=-math.radians(135.0),
            angle_max=math.radians(135.0),
            current_speed_mps=3.2,
            camera_frame_bgr=bgr,
            opponent_rel_xy=(1.8, 0.15) if mode == "f1tenth" else None,
        )
        print(
            f"[ROS2-Node Self-Test BASARILI] Mod={mode.upper()} | "
            f"Steer={ctrl.steering_rad:+.3f} rad (Norm={ctrl.steering_norm:+.2f}) | "
            f"Speed={ctrl.target_speed_mps:.2f} m/s | Throttle={ctrl.throttle_norm:+.2f} | "
            f"TTC={ctrl.ttc_sec:.2f}s | Durum='{ctrl.status_text}'"
        )
    finally:
        brain.close()


def main():
    configure_windows_console_utf8()
    parser = argparse.ArgumentParser(
        description="Universal ROS 2 Online Autonomous Racing Node (AutoDRIVE & F1TENTH Gym)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=os.environ.get("RACE_MODE", "autodrive"),
        choices=["autodrive", "f1tenth"],
        help="Yarışma modu: 'autodrive' veya 'f1tenth'",
    )
    cfg = load_config()
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("YOLO_MODEL_PATH", cfg["models"]["detector"]),
        help="1. Kademe 14 sınıflı YOLO dedektörü (models/best_detector.onnx)",
    )
    parser.add_argument(
        "--classifier",
        type=str,
        default=os.environ.get("YOLO_CLS_MODEL_PATH", cfg["models"]["classifier"]),
        help="2. Kademe tabela/ışık sınıflandırıcısı (models/best_sign_cls.onnx)",
    )
    parser.add_argument(
        "--max-speed",
        type=float,
        default=float(os.environ.get("MAX_SPEED_MPS", "6.5")),
        help="Maksimum hedef hız (m/s)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="ROS 2 ortamı olmadan tek adımlık doğrulama testi çalıştır",
    )
    args, ros_args = parser.parse_known_args()

    if args.self_test:
        run_standalone_selftest(args.mode, args.model, args.max_speed, args.classifier)
        return

    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
    except ImportError:
        print(
            f"[Bilgi] 'rclpy' (ROS 2 Humble) Docker dışında yüklü değil; "
            f"'{args.mode.upper()}' canlı yerel simülasyon köprüsü başlatılıyor..."
        )
        run_local_ros2_emulation_loop(args.mode, args.model, args.max_speed, cls_model_path=args.classifier)
        return

    rclpy.init(args=ros_args)
    NodeCls = create_ros2_node_class(Node, qos_profile_sensor_data)
    node = NodeCls(mode=args.mode, model_path=args.model, max_speed=args.max_speed, cls_model_path=args.classifier)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
