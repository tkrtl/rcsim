# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [6.0.0] - 2026-11-23

### Added
- **Windows 11 + NVIDIA RTX 4060 (CUDA 12) Runtime & Launchers**:
  - Added [`requirements-windows.txt`](requirements-windows.txt) pinning the Windows Python 3.10 `.venv` stack with `onnxruntime-gpu` and pip-distributed CUDA 12 DLL wheels (`nvidia-cuda-runtime-cu12`, `nvidia-cublas-cu12`, `nvidia-cudnn-cu12`, `nvidia-cufft-cu12`, `nvidia-curand-cu12`, `nvidia-cuda-nvrtc-cu12`)—no separate system CUDA toolkit required.
  - Added automatic Windows CUDA 12 DLL directory registration (`os.add_dll_directory`) in `core_racing_brain.py` / `fusion_and_controller.py`, UTF-8 console initialization (`configure_windows_console_utf8` in `config.py`), and Unicode-safe OpenCV image I/O helpers.
  - Added PowerShell (`run_windows.ps1`) and Command Prompt (`run_windows.bat`) one-command launchers supporting `gui`, `web`, `doctor`, `test`, `eval`, `competition`, `full-verify`, and `visual-eval`.
- **Realistic 1:10 Vehicle Dynamics & AI-Driven Rival RC Cars (`track_and_physics.py`)**:
  - Added `RealismConfig` modeling dynamic tire slip, friction circle limits, ESC/steering servo lag, longitudinal pitch squat/dive, and noisy IMU, wheel-encoder, and parking Time-of-Flight (ToF) sensors.
  - Vectorized `LiDAR2D` raycasting with realistic range noise and dropout modeling, plus physical ego-to-obstacle and rival-to-obstacle collision resolution.
  - Added `AIRivalDriver` giving dynamic rival RC cars (`cls_id == 0`, `is_dynamic=True`, `meta["ai_driven"]=True`) an independent `AckermannVehicle`, dedicated `LiDAR2D`, Disparity Extender + Safety Bubble + Follow-The-Gap + Pure-Pursuit control, TTC braking, traffic-rule obedience (red lights, pedestrians, STOP signs), and active ego-vehicle sensing via `Obstacle.update(..., ego_vehicle=vehicle)`.
- **European 1:10 Autonomous Competition Engine (`competition_env.py`)**:
  - Added three canonical European competition profiles: `bfmc_smart_city` (Bosch Future Mobility Challenge), `roboracer_f1tenth` (RoboRacer / F1TENTH Europe), and `carolo_cup` (TU Braunschweig Carolo-Cup).
  - Added `CompetitionReferee` stateful scoring/penalty enforcement (STOP holds, crosswalk/pedestrian yield, red-light compliance, right-lane & solid-line discipline, highway zone, parallel parking bonus, wall/obstacle collision tracking, and letter grades).
  - Added deterministic `DomainRandomizer` sim-to-real perturbations and lighting presets (`daylight_hall`, `glare`, `dim_indoor`, `fog`), plus `orchestrator.py competition` and `main.py --profile / --realism / --pure-onnx` CLI integration.
  - Added procedural European traffic sign assets (`assets/sign_one_way.png`, `assets/sign_roundabout.png`, `assets/sign_speed_30.png`, `assets/sign_yield.png`).
- **3D Camera Renderer Upgrades (`camera_3d_renderer.py`)**:
  - Added Z-sorted wall rendering with a 1D depth-buffer occlusion pass and near-plane clipping to eliminate visual popping and see-through artifacts.
  - Added perspective-correct flat ground rendering for `zebra_crossing`, STOP bars, and parallel parking bays, plus calibrated ONNX sprite rendering and realistic camera optical effects (glare, dim indoor, fog, pitch shift).
- **Unified Orchestrator, Visual Diagnostics & Expanded Test Suite**:
  - Added `orchestrator.py`, `visual_eval_suite.py` (6-environment 1920x1080 diagnostic sheets), `sim_hud.py`, `run_sim_suite.py`, `autodrive_direct_bridge.py`, and `docker-compose.autodrive.yml`.
  - Expanded pytest coverage from 21 to **83 tests** across `tests/test_windows_and_realism.py`, `tests/test_competition_rules.py`, `tests/test_sim_suite.py`, `tests/test_autodrive_bridge.py`, `tests/test_autodrive_integration.py`, `tests/test_corner_cases.py`, `tests/test_donkey_sim.py`, and `tests/test_onnx_and_avoidance.py`.

### Changed
- **Controller & Semantic Planning (`fusion_and_controller.py`, `core_racing_brain.py`)**:
  - Added two-lane right-side driving context (`_analyze_two_lane_context`) with gentle right-lane bias, curve-adaptive lookahead, and dashed-vs-solid line overtaking/tailing rules.
  - Replaced straight-cone wall TTC checks with a curved Ackermann corridor tube (`y_rel = y_f - 0.5 * kappa * x_f^2`) to eliminate false corner-wall brake stutters.
  - Added closed-loop parallel parking state machine (`_update_closed_loop_parking`: `guide_in` → stationary `hold_parked` → `pull_out` + cooldown) using parking ToF and LiDAR clearance (gated behind `parking_maneuver_enabled`).
  - Added `pure_onnx=True` live inference mode (disabling GT fallback), non-TTC early braking for crosswalks/pedestrians/STOP signs, and `light_yellow` deceleration / gated `light_green` launch logic.
- **Web 3D Simulator (`web/index.html`, `run_web.py`)**:
  - Added live GPU ONNX detection overlay endpoint, live Competition Referee HUD, and Engineering Lab `#chk-ai-rivals` toggle (`🤖 Rakipleri Kendi AI Modelimizle Sür`) backed by isolated per-rival `AckermannCar` instances and `computeRivalAIControl`.
  - Upgraded Web autonomous controller with heading-aligned waypoint lock, inverted-steering reverse recovery, curved Ackermann TTC, and clean parking pull-out.
- **Online Competition Bridges**:
  - Hardened `donkey_online_client.py`, `autodrive_direct_bridge.py`, `ros2_online_race_node.py`, and `online_competitions/` adapters (`autodrive_roboracer_node.py`, `donkeycar_tcp_client.py`, `f1tenth_gym_node.py`) with improved framing, reconnect resilience, and Docker entrypoint hygiene.

### Fixed
- Fixed `AsyncInferenceWorker` (`perception_tracker.py`) sequence ordering and `threading.Condition` synchronization under rapid frame submission and shutdown.
- Fixed `sign_no_entry` LiDAR sector masking order in both `fusion_and_controller.py` and `core_racing_brain.py` so lateral signs no longer trigger phantom close-range wall collisions into the opposite barrier.
- Fixed `CompetitionReferee._update_wrong_way` (`competition_env.py`) to compute velocity-aligned heading and exempt low-speed reversing (`|v| <= 1.45 m/s`) during parallel parking and wall-recovery maneuvers.
- Fixed `bumperCanvas` initialization and HTTP 500 errors in the Web 3D simulator (`web/index.html`, `run_web.py`).
- Fixed `visual_eval_suite.py` AutoDRIVE Socket.IO embedded WSGI server deadlock by subclassing `ThreadingMixIn` (`_ThreadingWSGIServer`), cutting quick AutoDRIVE visual evaluation from >6 min hang to ~9.7 s.

### Verification
- **Unit & Integration Suite**: `83/83` pytest tests passing (`python -m pytest -q`), covering Windows/CUDA DLL safety, realistic dynamics, competition referee rules, AI rival avoidance, perception tracking, ONNX avoidance, DonkeyCar/AutoDRIVE bridges, and headless laps.
- **End-to-End Orchestrator**: `orchestrator.py full-verify --quick` completed with `ok=True` across `doctor`, `test`, 5-scenario `eval` (0 collisions), and DonkeyCar/AutoDRIVE protocol benchmarks.
- **European Competition Benchmark (`--use-onnx`)**: `3/3` profiles (`bfmc_smart_city`, `roboracer_f1tenth`, `carolo_cup`) achieved **100.0 / Grade A** with 0 wall collisions and 0 obstacle collisions under pure ONNX detection and AI-driven rivals.
- **Visual Audit & Web 3D Check**: `visual_eval_suite.py` AutoDRIVE quick pass completed cleanly (`220/220` steps, `COL=0`), and `run_web.py --no-browser` served `/web/` with HTTP 200 and verified JS syntax.

## [5.1.0] - 2026-11-12

Baseline release (commit `1ed9316`).

### Added
- Canonical 2-stage cascade YOLO11 perception pipeline (`models/best_detector.onnx` 768×768 14-class detector + `models/best_sign_cls.onnx` 128×128 10-class traffic sign/light classifier).
- Asynchronous YOLO inference worker (`perception_tracker.py`) and temporal IoU + EMA detection tracker.
- Follow-The-Gap + Disparity Extender + Safety Bubble obstacle avoidance and semantic state machine in `fusion_and_controller.py` and `core_racing_brain.py`.
- 270° 2D LiDAR camera-angle fusion, 16-byte CRC-16/CCITT-FALSE ESP32 UART packet output, Pygame + OpenCV dashboard (`main.py`), Three.js WebGL simulator (`run_web.py`), and ROS 2 / Docker online competition runners.
- Initial 21-test pytest suite and headless lap evaluation (`headless_eval.py`).
