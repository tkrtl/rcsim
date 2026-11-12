#!/home/taha/ai_env/bin/python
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

__all__ = [
    "DonkeyOnlineRaceClient",
    "EmbeddedDonkeySimServer",
    "run_donkey_selftest",
]


def main() -> int:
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
        default=os.path.join(PROJECT_ROOT, "models", "best_sign_cls.onnx"),
        help="Stage-2 10-class Sign/Light classifier path (models/best_sign_cls.onnx)",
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
        "--self-test",
        action="store_true",
        help="Run end-to-end TCP 9091 JSON protocol self-test and exit",
    )
    args = parser.parse_args()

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
        scene_name=args.scene,
    )
    client.connect(auto_start_local_sim=True)
    client.run_loop(max_packets=args.max_packets)
    return 0


if __name__ == "__main__":
    sys.exit(main())
