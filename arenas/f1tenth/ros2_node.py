"""
Lean ROS 2 Node Wrapper for the Isolated F1TENTH Arena (``F1TenthBrain``).

Subscriptions:
- ``/scan`` (``sensor_msgs/LaserScan``)
- ``/odom`` (``nav_msgs/Odometry``)
- ``/imu`` (``sensor_msgs/Imu``)

Publisher:
- ``/drive`` (``ackermann_msgs/AckermannDriveStamped``)

ZERO camera, ZERO OpenCV, ZERO ``onnxruntime``/YOLO, ZERO ``city_router``.
``step_from_messages(...)`` is pure-Python and fully unit-testable without ``rclpy``.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from arenas.f1tenth.f1tenth_brain import F1TenthBrain
from core.types import ControlOutput
from core.vehicle_params import VehicleParams


def _yaw_from_quaternion(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def _extract_odom_pose_speed(odom_msg: Any) -> Tuple[Optional[Tuple[float, float, float]], Optional[float], Optional[float]]:
    if odom_msg is None:
        return None, None, None
    pose_obj = getattr(getattr(odom_msg, "pose", None), "pose", None)
    odom_pose: Optional[Tuple[float, float, float]] = None
    if pose_obj is not None:
        pos = getattr(pose_obj, "position", None)
        ori = getattr(pose_obj, "orientation", None)
        if pos is not None and ori is not None:
            yaw = _yaw_from_quaternion(
                float(getattr(ori, "x", 0.0)),
                float(getattr(ori, "y", 0.0)),
                float(getattr(ori, "z", 0.0)),
                float(getattr(ori, "w", 1.0)),
            )
            odom_pose = (float(getattr(pos, "x", 0.0)), float(getattr(pos, "y", 0.0)), yaw)
    twist_obj = getattr(getattr(odom_msg, "twist", None), "twist", None)
    speed_mps: Optional[float] = None
    yaw_rate: Optional[float] = None
    if twist_obj is not None:
        lin = getattr(twist_obj, "linear", None)
        ang = getattr(twist_obj, "angular", None)
        if lin is not None:
            speed_mps = float(getattr(lin, "x", 0.0))
        if ang is not None:
            yaw_rate = float(getattr(ang, "z", 0.0))
    return odom_pose, speed_mps, yaw_rate


def _extract_imu_yaw_rate(imu_msg: Any) -> Optional[float]:
    if imu_msg is None:
        return None
    av = getattr(imu_msg, "angular_velocity", None)
    if av is None:
        return None
    val = float(getattr(av, "z", 0.0))
    return val if math.isfinite(val) else None


def _msg_stamp_sec(msg: Any) -> Optional[float]:
    hdr = getattr(msg, "header", None)
    stamp = getattr(hdr, "stamp", None)
    if stamp is None:
        return None
    sec = float(getattr(stamp, "sec", 0.0))
    nsec = float(getattr(stamp, "nanosec", 0.0))
    return sec + 1e-9 * nsec


class F1TenthROS2Node:
    """Pure-Python controller wrapper + optional ``rclpy`` ROS 2 node factory."""

    def __init__(
        self,
        params: Optional[VehicleParams] = None,
        params_path: Optional[str] = None,
        v_max_mps: Optional[float] = None,
        scan_duration_sec: float = 0.025,
        default_dt: float = 0.02,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        resolved_params = (
            params if params is not None else VehicleParams.from_yaml(path=params_path)
        )
        self.brain = F1TenthBrain(
            params=resolved_params,
            v_max_mps=v_max_mps,
            cfg=cfg,
        )
        self.scan_duration_sec = max(0.0, float(scan_duration_sec))
        self.default_dt = max(0.002, float(default_dt))
        self._last_scan_ts: Optional[float] = None
        self._last_odom_pose: Optional[Tuple[float, float, float]] = None
        self._last_speed_mps: float = 0.0
        self._last_yaw_rate_rad_s: Optional[float] = None
        self._last_steer_rad: float = 0.0
        self.last_ctrl: Optional[ControlOutput] = None
        self.steps: int = 0

    def reset(self) -> None:
        self.brain.reset()
        self._last_scan_ts = None
        self._last_odom_pose = None
        self._last_speed_mps = 0.0
        self._last_yaw_rate_rad_s = None
        self._last_steer_rad = 0.0
        self.last_ctrl = None
        self.steps = 0

    def update_odom(self, odom_msg: Any) -> None:
        pose, spd, yr = _extract_odom_pose_speed(odom_msg)
        if pose is not None:
            self._last_odom_pose = pose
        if spd is not None and math.isfinite(spd):
            self._last_speed_mps = spd
        if yr is not None and math.isfinite(yr) and self._last_yaw_rate_rad_s is None:
            self._last_yaw_rate_rad_s = yr

    def update_imu(self, imu_msg: Any) -> None:
        yr = _extract_imu_yaw_rate(imu_msg)
        if yr is not None:
            self._last_yaw_rate_rad_s = yr

    def step_from_messages(
        self,
        scan_msg: Any,
        odom_msg: Optional[Any] = None,
        imu_msg: Optional[Any] = None,
        dt: Optional[float] = None,
        rivals_rel_xy: Optional[List[Tuple[float, float]]] = None,
    ) -> ControlOutput:
        """Compute one ``ControlOutput`` directly from ROS 2-like message objects."""
        if odom_msg is not None:
            self.update_odom(odom_msg)
        if imu_msg is not None:
            self.update_imu(imu_msg)

        ranges = np.asarray(getattr(scan_msg, "ranges", ()), dtype=np.float32)
        angle_min = float(getattr(scan_msg, "angle_min", -math.radians(135.0)))
        angle_max = float(getattr(scan_msg, "angle_max", math.radians(135.0)))
        if not np.isfinite(angle_max) or angle_max <= angle_min:
            angle_inc = float(getattr(scan_msg, "angle_increment", 0.0))
            if angle_inc > 0.0 and len(ranges) > 1:
                angle_max = angle_min + angle_inc * (len(ranges) - 1)
            else:
                angle_max = angle_min + math.radians(270.0)

        msg_ts = _msg_stamp_sec(scan_msg)
        if dt is not None:
            dt_eff = max(0.002, min(0.20, float(dt)))
        elif msg_ts is not None and self._last_scan_ts is not None and msg_ts > self._last_scan_ts:
            dt_eff = max(0.002, min(0.20, msg_ts - self._last_scan_ts))
        else:
            dt_eff = self.default_dt
        if msg_ts is not None:
            self._last_scan_ts = msg_ts

        # Use configured scan_duration_sec unless message specifies scan_time
        scan_time = float(getattr(scan_msg, "scan_time", 0.0) or 0.0)
        scan_dur = scan_time if scan_time > 1e-4 else self.scan_duration_sec

        ctrl = self.brain.compute_reactive_control(
            ranges=ranges,
            angle_min=angle_min,
            angle_max=angle_max,
            current_speed_mps=self._last_speed_mps,
            dt=dt_eff,
            yaw_rate_rad_s=self._last_yaw_rate_rad_s,
            odom_pose=self._last_odom_pose,
            opponents_rel_xy=rivals_rel_xy,
            applied_steer_rad=self._last_steer_rad,
            scan_duration_sec=scan_dur,
        )
        self._last_steer_rad = float(ctrl.steering_rad)
        self.last_ctrl = ctrl
        self.steps += 1
        return ctrl

    def build_drive_dict(self, ctrl: ControlOutput) -> Dict[str, float]:
        """Convert ``ControlOutput`` to ``AckermannDriveStamped.drive`` scalar fields."""
        speed = 0.0 if (ctrl.emergency_brake and not ctrl.in_recovery) else float(ctrl.target_speed_mps)
        return {
            "steering_angle": float(ctrl.steering_rad),
            "steering_angle_velocity": 0.0,
            "speed": speed,
            "acceleration": 0.0,
            "jerk": 0.0,
        }


def create_f1tenth_rclpy_node(
    rclpy_node_base: type,
    qos_sensor_data: Any,
    params_path: Optional[str] = None,
    v_max_mps: Optional[float] = None,
    scan_duration_sec: float = 0.025,
) -> type:
    """Create a real ``rclpy`` ROS 2 node class wrapping ``F1TenthROS2Node``."""
    from ackermann_msgs.msg import AckermannDriveStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, LaserScan

    class _F1TenthRclpyNode(rclpy_node_base):
        def __init__(self) -> None:
            super().__init__("f1tenth_arena_node")
            self.wrapper = F1TenthROS2Node(
                params_path=params_path,
                v_max_mps=v_max_mps,
                scan_duration_sec=scan_duration_sec,
            )
            self.drive_pub = self.create_publisher(AckermannDriveStamped, "/drive", 10)
            self.create_subscription(Odometry, "/odom", self.wrapper.update_odom, qos_sensor_data)
            self.create_subscription(Imu, "/imu", self.wrapper.update_imu, qos_sensor_data)
            self.create_subscription(LaserScan, "/scan", self._on_scan, qos_sensor_data)

        def _on_scan(self, scan_msg: Any) -> None:
            ctrl = self.wrapper.step_from_messages(scan_msg)
            drive_vals = self.wrapper.build_drive_dict(ctrl)
            out = AckermannDriveStamped()
            out.header.stamp = self.get_clock().now().to_msg()
            out.header.frame_id = "base_link"
            out.drive.steering_angle = drive_vals["steering_angle"]
            out.drive.speed = drive_vals["speed"]
            self.drive_pub.publish(out)

    return _F1TenthRclpyNode
