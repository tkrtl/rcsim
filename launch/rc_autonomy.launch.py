"""ROS 2 launch file for rc_autonomous_sim universal competition node."""

from pathlib import Path
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration


def generate_launch_description() -> LaunchDescription:
    pkg_root = str(Path(__file__).resolve().parents[1])
    node_script = str(Path(pkg_root) / "ros2_online_race_node.py")

    mode = LaunchConfiguration("mode")
    race_phase = LaunchConfiguration("race_phase")
    autodrive_ns = LaunchConfiguration("autodrive_ns")
    max_speed = LaunchConfiguration("max_speed")
    use_sim_time = LaunchConfiguration("use_sim_time")
    record_telemetry = LaunchConfiguration("record_telemetry")

    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="f1tenth"),
        DeclareLaunchArgument("race_phase", default_value="qualification"),
        DeclareLaunchArgument("autodrive_ns", default_value="roboracer_1"),
        DeclareLaunchArgument("max_speed", default_value="6.5"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("record_telemetry", default_value=""),
        ExecuteProcess(
            cmd=[
                sys.executable,
                node_script,
                "--mode", mode,
                "--race-phase", race_phase,
                "--autodrive-ns", autodrive_ns,
                "--max-speed", max_speed,
                "--use-sim-time", use_sim_time,
                "--record-telemetry", record_telemetry,
            ],
            output="screen",
        ),
    ])
