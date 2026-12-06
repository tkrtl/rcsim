#!/usr/bin/env python3
"""
==============================================================================
DONKEYCAR VIRTUAL RACE LEAGUE (DIY ROBOCARS) - TCP 9091 JSON CLIENT
==============================================================================
Target Competition:
    sdsandbox / DonkeySim Unity Server (`TCP 9091` newline-delimited JSON)

Protocol:
    - Incoming JSON: `{"msg_type": "telemetry", "image": "<base64_jpg>",
                       "speed": 2.4, "cte": 0.1, "hit": "none", "lidar": [...]}`
    - Outgoing JSON: `{"msg_type": "control", "steering": "0.12",
                       "throttle": "0.65", "brake": "0.0"}`

Architecture:
    Uses the upgraded CoreRacingBrain:
      1. 2-Stage Cascade Detection (`models/best_detector.onnx` 768x768 +
         `models/best_sign_cls.onnx` 128x128 with P_final = 0.55*P_det + 0.45*P_cls)
      2. BEV IPM White Line Tracker (`BevWhiteLineTracker` with 9 sliding
         windows, 2nd-degree polynomial fit, and single-line +-W_lane/2 recovery)
      3. Semantic Sign State Machine (`sign_stop` 3s stop + 5s cooldown,
         `pedestrian`/`light_red` emergency stop, `sign_crosswalk` 40% speed,
         `sign_highway_entry`/`exit` throttle limits, `sign_priority`,
         `sign_parking`, `sign_no_entry`)
==============================================================================
"""

import argparse
import os
import sys

# Ensure parent project root is importable without modifying existing files
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from donkey_online_client import (
    DonkeyOnlineRaceClient,
    EmbeddedDonkeySimServer,
    run_donkey_selftest,
)

try:
    from config import configure_windows_console_utf8
except ImportError:
    configure_windows_console_utf8 = None

__all__ = [
    "DonkeyOnlineRaceClient",
    "EmbeddedDonkeySimServer",
    "run_donkey_selftest",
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
        description="DonkeyCar Virtual Race League TCP 9091 Autonomous JSON Client"
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.environ.get("DONKEY_SIM_HOST", "127.0.0.1"),
        help="DonkeySim server IP address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("DONKEY_SIM_PORT", "9091")),
        help="DonkeySim TCP port (default: 9091)",
    )
    parser.add_argument(
        "--car-name",
        type=str,
        default=os.environ.get("DONKEY_RACER_NAME", "TR_Autonomous_Cascade_AI"),
        help="Competitor label displayed above the car in DonkeySim",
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
        default=float(os.environ.get("MAX_SPEED_MPS", "6.5")),
        help="Maximum target speed (m/s)",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=os.environ.get("DONKEY_SCENE_NAME", "roboracingleague_1"),
        help="Unity DonkeySim scene name (roboracingleague_1, warren, generated_track, waveshare, mini_monaco)",
    )
    parser.add_argument(
        "--max-packets",
        type=int,
        default=None,
        help="Stop after N telemetry packets (optional)",
    )
    parser.add_argument(
        "--show-hud",
        action="store_true",
        help="OpenCV HUD: YOLO boxes, BEV lanes, LiDAR corridor, state machine, FPS",
    )
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        help="Disable Pygame spectator window",
    )
    parser.add_argument(
        "--steering-sign",
        choices=("auto", "unity", "ackermann"),
        default="auto",
        help="Steering/CTE sign convention (auto, unity, ackermann)",
    )
    parser.add_argument(
        "--no-auto-launch",
        action="store_true",
        help="Do not auto-launch local DonkeySim or embedded server when port 9091 is closed",
    )
    parser.add_argument(
        "--record-telemetry",
        type=str,
        default=None,
        help="Optional JSONL telemetry output path",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run end-to-end TCP 9091 JSON protocol self-test and exit",
    )
    args = parser.parse_args()
    args.model = _resolve_cli_path(args.model, initial_cwd)
    args.classifier = _resolve_cli_path(args.classifier, initial_cwd)

    os.chdir(PROJECT_ROOT)

    if args.self_test:
        run_donkey_selftest(args.model, args.classifier)
        return 0

    client = DonkeyOnlineRaceClient(
        host=args.host,
        port=args.port,
        racer_name=args.car_name,
        model_path=args.model,
        cls_model_path=args.classifier,
        max_speed=args.max_speed,
        scene_name=args.scene,
        show_hud=args.show_hud,
        steering_sign=args.steering_sign,
        no_viewer=args.no_viewer,
        record_telemetry_path=args.record_telemetry,
    )
    try:
        client.connect(auto_start_local_sim=(not args.no_auto_launch))
        client.run_loop(max_packets=args.max_packets)
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
