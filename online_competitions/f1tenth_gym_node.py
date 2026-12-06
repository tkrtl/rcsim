#!/usr/bin/env python3
"""
==============================================================================
F1TENTH GYM AUTONOMOUS RACING - ROS 2 HUMBLE ADAPTER NODE
==============================================================================
Target Competition:
    F1TENTH Autonomous Racing Gym (`f1tenth_gym_ros`)

Topics Subscribed:
    - /scan                     (sensor_msgs/msg/LaserScan)
    - /ego_racecar/odom         (nav_msgs/msg/Odometry)
    - /opp_racecar/odom         (nav_msgs/msg/Odometry)
    - /opp_odom                 (nav_msgs/msg/Odometry)
    - /camera/color/image_raw   (sensor_msgs/msg/Image)

Topics Published:
    - /drive                    (ackermann_msgs/msg/AckermannDriveStamped)

Architecture:
    Uses the upgraded CoreRacingBrain (2-stage Cascade 12/14-class YOLO +
    10-class Sign/Light Classifier + BEV IPM White Line Tracker + Semantic
    Sign State Machine + Disparity Extender FTG + Pure Pursuit).
==============================================================================
"""

import argparse
import os
import sys

# Ensure parent project root is importable without modifying existing files
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ros2_online_race_node import (
    VALID_RACE_PHASES,
    create_ros2_node_class,
    decode_ros2_image_to_bgr,
    normalize_race_phase,
    quaternion_to_yaw,
    run_local_ros2_emulation_loop,
    run_standalone_selftest,
    spin_ros2_node,
)

try:
    from config import configure_windows_console_utf8
except ImportError:
    configure_windows_console_utf8 = None

__all__ = [
    "create_ros2_node_class",
    "decode_ros2_image_to_bgr",
    "quaternion_to_yaw",
    "run_local_ros2_emulation_loop",
    "run_standalone_selftest",
]


def _resolve_cli_path(path_str: str, initial_cwd: str) -> str:
    if not path_str or os.path.isabs(path_str):
        return path_str
    cwd_candidate = os.path.abspath(os.path.join(initial_cwd, path_str))
    if os.path.exists(cwd_candidate):
        return cwd_candidate
    root_candidate = os.path.abspath(os.path.join(PROJECT_ROOT, path_str))
    if os.path.exists(root_candidate):
        return root_candidate
    return cwd_candidate


def main() -> int:
    if configure_windows_console_utf8 is not None:
        configure_windows_console_utf8()
    initial_cwd = os.getcwd()
    parser = argparse.ArgumentParser(
        description="F1TENTH Gym Autonomous Racing ROS 2 Humble Node (/scan, /ego_racecar/odom -> /drive)"
    )
    parser.add_argument(
        "--detector",
        "--model",
        dest="model",
        type=str,
        default=os.environ.get(
            "YOLO_MODEL_PATH",
            os.path.join(PROJECT_ROOT, "models", "best_detector.onnx"),
        ),
        help="Stage-1 12/14-class YOLO detector path (models/best_detector.onnx)",
    )
    parser.add_argument(
        "--classifier",
        type=str,
        default=os.environ.get(
            "YOLO_CLS_MODEL_PATH",
            os.path.join(PROJECT_ROOT, "models", "best_sign_cls.onnx"),
        ),
        help="Stage-2 10-class Sign/Light classifier path (models/best_sign_cls.onnx)",
    )
    parser.add_argument(
        "--max-speed",
        type=float,
        default=float(os.environ.get("MAX_SPEED_MPS", "7.0")),
        help="Maximum target speed (m/s)",
    )
    parser.add_argument(
        "--race-phase",
        type=str,
        default=os.environ.get("RACE_PHASE", "qualification"),
        choices=list(VALID_RACE_PHASES),
        help="Competition phase: 'qualification' or 'time_attack'",
    )
    parser.add_argument(
        "--use-sim-time",
        action="store_true",
        default=os.environ.get("USE_SIM_TIME", "").strip().lower() in ("1", "true", "yes", "on"),
        help="Enable ROS 2 simulation time (use_sim_time)",
    )
    parser.add_argument(
        "--record-telemetry",
        type=str,
        default=None,
        help="Optional JSONL telemetry output path",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional step limit for local emulation",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline self-test and exit",
    )
    args, ros_args = parser.parse_known_args()
    args.model = _resolve_cli_path(args.model, initial_cwd)
    args.classifier = _resolve_cli_path(args.classifier, initial_cwd)
    race_phase = normalize_race_phase(args.race_phase)

    os.chdir(PROJECT_ROOT)

    if args.self_test:
        run_standalone_selftest(
            "f1tenth",
            args.model,
            args.max_speed,
            args.classifier,
            race_phase=race_phase,
            use_sim_time=bool(args.use_sim_time),
        )
        return 0

    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
    except ImportError:
        print(
            "[F1TENTH Gym Adapter] 'rclpy' (ROS 2 Humble) is not installed outside Docker; "
            "starting live local F1TENTH simulation bridge..."
        )
        run_local_ros2_emulation_loop(
            "f1tenth",
            args.model,
            args.max_speed,
            max_steps=args.max_steps,
            cls_model_path=args.classifier,
            race_phase=race_phase,
            use_sim_time=bool(args.use_sim_time),
            record_telemetry_path=args.record_telemetry,
        )
        return 0

    rclpy.init(args=ros_args)
    NodeCls = create_ros2_node_class(Node, qos_profile_sensor_data)
    node = NodeCls(
        mode="f1tenth",
        model_path=args.model,
        max_speed=args.max_speed,
        cls_model_path=args.classifier,
        race_phase=race_phase,
        use_sim_time=bool(args.use_sim_time),
        record_telemetry_path=args.record_telemetry,
    )
    try:
        spin_ros2_node(node, rclpy)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
