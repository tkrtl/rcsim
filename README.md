<div align="center">

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-00d8ff?style=flat-square" alt="English"></a>
  <a href="README.tr.md"><img src="https://img.shields.io/badge/Dil-T%C3%BCrk%C3%A7e-30363d?style=flat-square" alt="Türkçe"></a>
</p>

<img src="docs/media/hero_banner.png" alt="Autonomous RC Racing Stack Hero Banner" width="100%">

<br/>

<p>
  <a href="https://github.com/tkrtl/rcsim/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/tkrtl/rcsim/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI" alt="CI Status"></a>
  <img src="https://img.shields.io/badge/Release-v8.3.4-1f6feb?style=for-the-badge" alt="v8.3.4">
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/C%2B%2B17-Hot--Core%2072x-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++17 Hot-Core 72x">
  <img src="https://img.shields.io/badge/C%2B%2B17-Box--iLQR%200.14ms-ff6b00?style=for-the-badge" alt="C++17 Box-iLQR 0.14ms">
  <img src="https://img.shields.io/badge/ONNX-CUDA%20Graph%20%7C%20TRT-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/F1TENTH-12.5%20m%2Fs%20Certified-00d8ff?style=for-the-badge" alt="12.5 m/s Certified">
  <img src="https://img.shields.io/badge/25%2F25%20Races-0%20Collisions-10b981?style=for-the-badge" alt="0 Collisions">
  <img src="https://img.shields.io/badge/Pure--Sensor-Zero%20Oracle-a371f7?style=for-the-badge" alt="Pure-Sensor">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-blue?style=for-the-badge" alt="License: GPL v3"></a>
</p>

<p>
  <b><a href="#-live-demos--gallery">Demos</a></b> ·
  <b><a href="#-championship-benchmarks">Benchmarks</a></b> ·
  <b><a href="#-system-architecture">Architecture</a></b> ·
  <b><a href="#-supported-platforms--competitions">Platforms</a></b> ·
  <b><a href="#-quick-start">Quick Start</a></b> ·
  <b><a href="#-technical-reference">Reference</a></b>
</p>

</div>

---

<table>
<tr>
  <td align="center" width="25%">
    <h3>⚡ 12.5 m/s</h3>
    <sub>Certified across Spielberg, Monza, Austin &amp; Budapest — up to <b>11.74 s faster</b> than the F1TENTH Gym reference.</sub>
  </td>
  <td align="center" width="25%">
    <h3>🛡️ 0 Collisions</h3>
    <sub><b>25 / 25</b> certification episodes clean across multi-seed, MPCC, PL-ICP SLAM, strong H2H, hidden low-grip (<code>μ=0.65</code>), BFMC A* &amp; sensor faults.</sub>
  </td>
  <td align="center" width="25%">
    <h3>⏱️ &lt; 0.55 ms</h3>
    <sub>Median CPU control &amp; SLAM loop: MAP v2 <code>0.097 ms</code>, DARE LQR <code>0.107 ms</code>, Numba AMCL <code>0.444 ms</code>.</sub>
  </td>
  <td align="center" width="25%">
    <h3>👁️ 100% Pure-Sensor</h3>
    <sub><code>oracle_rival=false</code> — LiDAR, camera &amp; IMU only. Zero ground-truth leakage, zero per-map hardcoding.</sub>
  </td>
</tr>
</table>

> **Release `v8.3.4`** — built on the **`v8.3.0` Software-Freeze** core (ready for physical 1:10 hardware bring-up; see [`docs/HARDWARE_HANDOFF.md`](docs/HARDWARE_HANDOFF.md)), **`v8.3.1`** live Web 3D ↔ C++17 `F1TenthBrain` bridge, **`v8.3.2`** **Dark Motorsport Pit-Wall 3-column Web 3D cockpit + Launcher GUI hooks**, **`v8.3.3`** **clean RealSense camera rendering, spring-damped chase camera & batched C++17 rival RC cars**, and **`v8.3.4`** **asymmetric corridor half-widths, stall-proof reverse recovery, apex-aligned chicane cones & refreshed RTX 4060 GPU showcase media**. Features **4 strictly isolated competition arenas** (`f1tenth`, `open_track`, `donkey`, `urban`), a **tuned C++17 7-state Pacejka Stage-Wise Riccati Box-iLQR / SQP-MPCC** (**`0.136 ms` p50**, **`0.159 ms` p95**, **`11.38×` faster** than Python OSQP — beating OSQP on Monza `46.00 s` & Austin `51.93 s`), **C++17 AMCL + 2D PL-ICP + 100% pure-C++17 ROS 2 Humble node** (CI-verified `colcon build`), **live-proven Stackelberg/IBR Game-Theoretic H2H Planner** (`533` inside dives, `62` switchbacks, `77` outside carries, `0` col), **4-lap continuous ILC**, **2D QP CBF Safety Filter**, **GGV Minimum-Time Raceline**, **Frenet 2-model IMM Rival Predictor**, **live `μ̂` EKF adaptation**, and **7-kernel C++17 hot-core** (up to **72× faster**).

---

## 🎬 Live Demos &amp; Gallery

<table>
<tr>
  <td width="50%" align="center">
    <img src="docs/media/demo_web3d.gif" alt="v8.3.4 Pit-Wall Web 3D Simulator with live C++17 Box-iLQR INSIDE_DIVE overtake at 8.0 m/s" width="100%">
    <br/><sub><b>Pit-Wall Web 3D (<code>roboracer_f1tenth</code>)</b> — Wide 2-column cockpit (RealSense 640×640 + CUDA YOLO11n at 50 FPS, 2D radar, live <b>C++17 Box-iLQR</b> <code>35–41 µs</code>) with clean <b><code>INSIDE_DIVE</code></b> overtake &amp; <b><code>8.0 m/s</code></b> cornering</sub>
  </td>
  <td width="50%" align="center">
    <img src="docs/media/demo_donkeycar.gif" alt="DonkeyCar Unity live autonomous driving demo" width="100%">
    <br/><sub><b>DonkeyCar Unity (<code>roboracingleague_1</code>)</b> — TCP 9091 live autonomous driving with BEV lane tracking &amp; cone avoidance</sub>
  </td>
</tr>
<tr>
  <td width="50%" align="center">
    <img src="docs/media/demo_autodrive.gif" alt="AutoDRIVE 2026-IROS live bridge and telemetry HUD demo" width="100%">
    <br/><sub><b>AutoDRIVE 2026-IROS (Port 4567)</b> — Live WebSocket bridge at <b>92+ FPS</b> &amp; <b>5.8 ms</b> YOLO11 inference with OpenCV HUD</sub>
  </td>
  <td width="50%" align="center">
    <img src="docs/media/screenshot_launcher.png" alt="v8.3.4 Dark Motorsport Launcher GUI" width="100%">
    <br/><sub><b>Dark Motorsport Launcher (<code>v8.3.4</code>)</b> — One-click Pit-Wall Web 3D presets, C++17 core status, ROS 2, telemetry logging &amp; tests</sub>
  </td>
</tr>
<tr>
  <td colspan="2" align="center">
    <img src="docs/media/screenshot_sim_hud.png" alt="BFMC Smart City 3D Camera, YOLO11, BEV, and LiDAR HUD" width="90%">
    <br/><sub><b>BFMC Smart City HUD</b> — 3D camera + Cascade YOLO11 detection, HLS/Sobel BEV sliding windows, 270° LiDAR corridor &amp; live sparklines</sub>
  </td>
</tr>
</table>

---

## 🏆 Championship Benchmarks

All numbers below are generated directly from [`benchmarks/championship_results.json`](benchmarks/championship_results.json) and [`benchmarks/reference_certification.json`](benchmarks/reference_certification.json) with `oracle_rival=false` and zero collisions.

<p align="center">
  <img src="docs/media/chart_lap_times.png" alt="4-Track F1TENTH Championship Lap Times" width="100%">
</p>

| Track | Lap 1 (SLAM) | Gym Ref | **Lap 2 (12.5 m/s)** | Δ vs Gym Ref | 2-Rival H2H | Multi-Seed Range | MAP v2 (11.5 m/s) | Col |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spielberg** | `65.95 s` | `45.05 s` | **`35.99 s`** | **`-9.06 s`** | `45.72 s` | `35.79–35.99 s` | `37.06 s` | **0** |
| **Monza** | `85.23 s` | `55.68 s` | **`43.94 s`** | **`-11.74 s`** | `48.86 s` | `43.63–44.08 s` | `45.19 s` | **0** |
| **Austin** | `93.99 s` | `59.02 s` | **`51.11 s`** | **`-7.91 s`** | — | `51.11–53.14 s` | `51.74 s` | **0** |
| **Budapest** | `77.76 s` | `53.82 s` | **`45.28 s`** | **`-8.54 s`** | — | `45.28–46.20 s` | `45.77 s` | **0** |

> At an equal **6.5 m/s** baseline (0 collisions), **MAP** leads both **DARE LQR** and **Pure-Pursuit** on Spielberg (`53.52 s` vs `53.75 s` / `53.99 s`) and Monza (`69.01 s` vs `69.24 s` / `69.32 s`).

<p align="center">
  <img src="docs/media/raceline_heatmap.png" alt="Minimum-Curvature QP Optimal Raceline Heatmap on Spielberg and Monza" width="100%">
</p>

<p align="center">
  <img src="docs/media/chart_cpu_latency.png" alt="7-Kernel C++17 Hot-Core Latency & Speedup (1,000 Iterations)" width="100%">
</p>

### 11-Axis World-Reference Certification (`25/25` Races · `0` Collisions)

| # | Axis | Condition | Verified Result | Status |
| :-: | :--- | :--- | :--- | :-: |
| 1 | **Multi-Seed LQR** | 4 tracks × 3 seeds (`42, 7, 101`) @ `12.5 m/s` | `12/12` finished, `0` collisions | ✅ |
| 2 | **MAP v2** | 4 tracks @ `11.5 m/s`, active yaw damping | `4/4` finished, `0` collisions | ✅ |
| 3 | **Hidden Low-Grip** | Spielberg `μ = 0.65` (zero oracle) | `61.49 s`, `μ̂ = 0.491`, `speed_scale = 0.684`, `0` col | ✅ |
| 4 | **Sim-to-Real Faults** | `9.0 m/s`, `2.5 cm` noise, `3%` dropout, `20 ms` delay | `43.98 s`, `0` collisions | ✅ |
| 5 | **Curved Frenet H2H** | 2 pure-sensor AI rivals @ `12.5 m/s` | Spielberg `43.94 s`, Monza `63.75 s`, `0` col | ✅ |
| 6 | **CPU RT Budget** | 250 warm iterations per kernel | MAP `p50 0.095 ms`, LQR `0.107 ms`, AMCL `0.431 ms`, Frenet `0.538 ms`, MPCC `1.360 ms` | ✅ |
| 7 | **SysID Round-Trip** | Automated JSONL telemetry calibration | `μ = 0.8797` (`0.03%` err), `a_max/a_brake/τ_v = 0.0%` err | ✅ |
| 8 | **MPCC Solo** | Spielberg @ `12.5 m/s` (receding-horizon) | `41.36 s`, `p50 = 1.36 ms`, `0` col | ✅ |
| 9 | **PL-ICP + Pose-Graph SLAM** | Noisy-odom Spielberg (zero GT) | `odom ATE 5.45 m → 0.325 m` (`-94%`), `1` loop closure, `42.65 s`, `0` col | ✅ |
| 10 | **Strong-Rival H2H** | 2 pure-sensor AI rivals @ `0.82×` speed (`rival_crashes = {}`) | `50.35 s`, `0` col | ✅ |
| 11 | **BFMC A* & Multi-Sensor S2R** | Live A* routing + camera drops/blur & encoder faults | `0` collisions | ✅ |

---

## 🧩 v8.0.0 — Isolated Arenas, OSQP SQP-MPCC &amp; C++17 Hot-Core

### 4 Strictly Isolated Competition Arenas (Zero Cross-Leakage)

| Arena | Entry Brain | Core Stack | Excluded Bloat (Test-Enforced) | Live Highlight |
| :--- | :--- | :--- | :--- | :--- |
| **`f1tenth`** | `arenas/f1tenth/f1tenth_brain.py` (+ `ros2_node.py`) | 6-State EKF, `LidarSafetyShield`, `OnlineFrictionEstimator`, SQP-MPCC / MPCC / MAP / LQR | No `cv2`, `onnxruntime`, BEV, `city_router` | `18/18` races, `0` col |
| **`open_track`** | `arenas/open_track/open_track_brain.py` | 2D top-hat BEV + Single-Ackermann `4S-DARE-LQR` + `ObservationDelayCompensator` + `LidarSafetyShield` | No YOLO/`onnxruntime`, MPCC, SQP, MAP, `city_router`, Donkey | **Unity 6.7 Nürburgring 45 s:** `97.6%` both-lines, `0.0%` no-line, `0` col, `0` YOLO |
| **`donkey`** | `arenas/donkey/donkey_brain.py` | Symmetric 2D ridge + BEV fallback + optional `LidarSafetyShield` / pluggable detector | No `onnxruntime` (by default), MPCC, SQP, MAP, DARE-LQR, `slam_mapper` | Subprocess isolation verified |
| **`urban`** | `arenas/urban/urban_brain.py` | `CoreRacingBrain` (YOLO11 + sign FSM + BEV) + optional `CityRoadGraph` A* router | Keeps legacy urban &amp; BFMC defaults intact | `5/5` evals `0` col (`110.0 A` BEV) |

### F1TENTH Multi-Map Showdown: MAP vs MPCC vs OSQP SQP-MPCC

Measured from [`benchmarks/f1tenth_sqp_benchmark.json`](benchmarks/f1tenth_sqp_benchmark.json) — standalone **OSQP 1.1.3** solve latency (200 iterations): **`p50 = 1.658 ms`**, **`p95 = 1.983 ms`**, **`p99 = 2.105 ms`**, **`fallback_count = 0`**. All **18/18** races completed 2/2 laps with **0 collisions**.

| Scenario | MAP (Lap 2) | MPCC (Lap 2) | **OSQP SQP-MPCC (Lap 2)** | EKF Fault Rejects |
| :--- | :---: | :---: | :---: | :---: |
| **Spielberg (Dry)** | `38.26 s` | `56.32 s` | **`38.14 s`** | `0 / 0 / 0` |
| **Monza (Dry)** | `51.45 s` | **`44.73 s`** | `46.56 s` | `0 / 0 / 0` |
| **Austin (Dry)** | `59.37 s` | **`53.40 s`** | `54.63 s` | `0 / 0 / 0` |
| **Budapest (Dry)** | `48.83 s` | `59.71 s` | **`47.34 s`** | `0 / 0 / 0` |
| **Spielberg (Wet, `μ=0.65`)** | `68.60 s` | `46.67 s` | **`44.19 s`** | `99 / 90 / 55`* |
| **Spielberg (H2H, 2 Rivals)** | **`44.22 s`** | `47.94 s` | `46.59 s` | `0 / 0 / 0` |

> *Wet-track caveat: On `μ=0.65` Spielberg, the EKF used dry `mu_nom=1.0489`, triggering `55–99` slip-mismatch innovation rejections; all three controllers still completed 2/2 laps with `0` collisions.*

### Compiled C++17 Hot-Core — All 7 Kernels (`cpp_core/` + `core/cpp_bridge.py`, `use_cpp="auto"`)

Build locally with `python cpp_core/build_native.py` (`ziglang` on Windows/Linux/macOS or system `g++`/`clang++`, `-O3 -std=c++17 -Wall -Wextra -Werror`, `rcsim_version() = "2.0.0-cpp17"`, `590.0 KiB`). Measured from [`benchmarks/tier_s_benchmark.json`](benchmarks/tier_s_benchmark.json) over **1,000 iterations** with **`< 1e-4` parity** against Python (`tests/test_cpp_core_parity.py`, `tests/test_tier_s_stack.py`, `tests/test_v82_championship.py`):

| Hot-Path Kernel | Python (µs) | **C++17 (µs)** | **Speedup** |
| :--- | :---: | :---: | :---: |
| **`ekf_predict`** (6-state, live `μ̂`, 2×2 implicit Jacobian) | `115.59 µs` | **`1.61 µs`** | **`71.71×`** |
| **`dare_lqr_4state`** (Single-Ackermann online DARE) | `94.95 µs` | **`4.75 µs`** | **`20.00×`** |
| **`safety_shield_270rays`** (FTG + Disparity + TTC) | `542.61 µs` | **`12.54 µs`** | **`43.29×`** |
| **`sqp_mpcc_7state`** (Riccati Box-iLQR vs Python OSQP `p50`) | `1548.35 µs` | **`136.10 µs`** (`p95: 159.40 µs`) | **`11.38×`** |
| **`cbf_safety_filter`** (2D QP Dykstra wall/rival barrier) | `25.60 µs` | **`2.37 µs`** | **`10.81×`** |
| **`amcl_200particles`** (Likelihood-field scorer vs NumPy) | `190.03 µs` | **`120.84 µs`** | **`1.57×`** |
| **`pl_icp_scan_match`** (2D hybrid PL-ICP vs Python) | `692.70 µs` | **`59.09 µs`** | **`11.72×`** |

### v8.3.0 Software Freeze — Tier S Full-Stack F1TENTH Results (`8/8` Passed · `0` Collisions)

Measured live with tuned `sqp_mpcc_cpp` (Stage-Wise Riccati Box-iLQR) + live `μ̂` EKF + GGV Min-Time Raceline + 95th-percentile 12-Sector ILC + Frenet IMM Rival Predictor + 2D QP CBF + Stackelberg H2H planner ([`benchmarks/tier_s_benchmark.json`](benchmarks/tier_s_benchmark.json)):

| Scenario | Lap 1 (SLAM) | **Best Lap (v8.3.0)** | Δ vs v8.2.0 | Avg / Max Speed | Est. `μ̂` | Notes | Col |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Spielberg (Dry, ILC)** | `65.81 s` | **`38.40 s`** | **`-0.65 s`** | `6.475 / 11.490 m/s` | `0.8370` | Faster than LQR (`38.74 s`) | **0** |
| **Monza (Dry)** | `85.53 s` | **`46.00 s`** | **`-1.64 s`** | `6.708 / 11.500 m/s` | `1.0077` | Faster than OSQP (`46.56 s`) | **0** |
| **Austin (Dry)** | `94.23 s` | **`51.93 s`** | **`-4.87 s`** | `5.617 / 11.499 m/s` | `1.0368` | Faster than OSQP &amp; LQR | **0** |
| **Budapest (Dry)** | `77.97 s` | **`47.62 s`** | **`-5.05 s`** | `6.214 / 10.822 m/s` | `0.7962` | `mt_delta = -0.3688 s` | **0** |
| **Spielberg (Wet, `μ=0.65`)** | `66.04 s` | **`57.31 s`** | `+12.09 s` | `5.525 / 8.876 m/s` | `0.6124` | Pure-sensor low-grip safe | **0** |
| **Spielberg (H2H, 2 Rivals)** | `67.21 s` | **`46.50 s`** | `+0.10 s` | `5.944 / 10.764 m/s` | `0.8021` | Pure-sensor 2-rival pass | **0** |
| **Spielberg (H2H, Blocking, 3 laps)** | `80.32 s` | **`39.02 s`** | *new* | `4.633 / 11.284 m/s` | `0.9274` | `533` Dive · `62` Switch · `77` Out | **0** |
| **Spielberg (4-Lap ILC Proof)** | `65.81 s` | **`38.40 s`** | *new* | `7.213 / 11.490 m/s` | `0.7717` | `[65.81, 38.40, 41.67, 41.79]` | **0** |

> *Architecture &amp; CI note: Python runners use a **hybrid** stack (`use_cpp="auto"` engages all 7 compiled C++17 kernels), while `cpp_core/ros2_f1tenth_cpp/` ships a **100% pure-C++17** ROS 2 Humble node continuously built by the `ros2-cpp-build` CI job (`ros:humble-ros-base` `colcon build`). Physical vehicle bring-up steps live in [`docs/HARDWARE_HANDOFF.md`](docs/HARDWARE_HANDOFF.md).*

---

## 🧠 System Architecture

```mermaid
flowchart LR
  subgraph SENSORS["Sensors"]
    CAM["Camera (RGB / 87° HFOV)"]
    LID["270° 2D LiDAR"]
    IMU["IMU / Odom / Speed"]
  end

  subgraph PERC["Perception & Fusion"]
    YOLO["Cascade YOLO11 (14 + 10 cls)"]
    BEV["BEV Lane Tracker (HLS + Sobel)"]
    RIV["LidarRivalTracker + Despiker"]
  end

  subgraph PLAN["SLAM & Planning"]
    AMCL["Numba Augmented-MCL"]
    QP["Min-Curvature QP + GGV"]
    FRN["Curved Frenet Overtake (7 arcs)"]
    ASTAR["City A* Router (BFMC)"]
  end

  subgraph CTRL["Control & Adaptation"]
    LQR["Scalar DARE LQR (0.107 ms)"]
    MAP["MAP v2 (0.097 ms)"]
    GRIP["Online Friction Estimator"]
    SEM["Semantic Rule FSM"]
  end

  subgraph OUT["Targets"]
    F1["F1TENTH Gym"]
    AD["AutoDRIVE 2026-IROS"]
    DK["DonkeyCar Unity"]
    ROS["ROS 2 Node"]
    HW["ESP32 CRC-16 UART"]
  end

  CAM --> YOLO & BEV
  LID --> RIV & AMCL & FRN
  IMU --> AMCL & GRIP
  YOLO & BEV --> SEM
  AMCL --> QP --> LQR & MAP
  RIV --> FRN --> LQR & MAP
  ASTAR --> LQR
  GRIP --> QP & LQR & MAP
  SEM --> LQR & MAP
  LQR & MAP --> F1 & AD & DK & ROS & HW
```

---

## 🌍 Supported Platforms &amp; Competitions

| Platform / Profile | Protocol / Interface | Key Capabilities |
| :--- | :--- | :--- |
| **F1TENTH Gym** | Native Python (`--slam-racing`) | 2-phase SLAM + Min-Curvature QP + MAP v2 / DARE LQR + 2-rival curved Frenet H2H |
| **AutoDRIVE 2026-IROS** | WebSocket / Socket.IO (`:4567`) | Direct Unity bridge, active negative-throttle braking, 0.30 s LiDAR watchdog |
| **DonkeyCar Unity** | TCP (`:9091`) | Auto-reconnect, `SO_KEEPALIVE`, BEV lane vision + Disparity Extender |
| **ROS 2 Universal Node** | `autodrive` / `f1tenth` | `--race-phase`, `--use-sim-time`, `BEST_EFFORT` QoS, 0.30 s deadman watchdog |
| **Three.js 3D Web Sim** | HTTP/1.1 (`:8080/web/`) | Dark Motorsport **Pit-Wall** 3-column cockpit (docked 3-tab Engineering Panel, docked 2D radar, clean RealSense camera, live C++17 ego `/api/f1tenth_step` & batched C++17 rival shields `/api/f1tenth_rivals_step`), Launcher CLI/preset hooks, 30 Hz JPEG ONNX, Ghost-Car JSONL |
| **`bfmc_smart_city`** | `competition_env.py` | Dual-lane city, dynamic A* detour, stop/light/zebra/pedestrian/parking referee |
| **`roboracer_f1tenth`** | `competition_env.py` | High-speed time trial &amp; H2H AI rivals with smooth tanh/friction-circle physics |
| **`carolo_cup`** | `competition_env.py` | White-line discipline, obstacle pass, zebra &amp; stop-sign compliance |
| **Physical 1:10 RC** | ESP32 Serial (`16-byte CRC-16`) | `sysid` JSONL calibration, hardware-ready safe-stop packet |

---

## 🚀 Quick Start

### Windows 11 + RTX / CUDA 12 (Recommended)

```powershell
# 1. Create Python 3.10 virtual environment
py -3.10 -m venv .venv

# 2. Install Windows GPU dependencies (onnxruntime-gpu with pip CUDA 12 DLLs)
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt

# 3. Verify environment, CUDA provider & ONNX models
.\run_windows.ps1 doctor
```

> **One-click GUI:** Double-click **`START_LAUNCHER.bat`** (or run `.\run_windows.ps1 launcher`) to control every simulator, ROS 2 node, telemetry recorder, and benchmark from the Dark Motorsport launcher.

### Linux / General Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python orchestrator.py doctor
```

### Highlight Commands

```bash
python main.py --profile bfmc_smart_city --realism realistic --pure-onnx
python f1tenth_gym_runner.py --map Spielberg --rivals 2 --slam-racing --race-profile championship
python run_web.py                                    # http://127.0.0.1:8080/web/
python run_web.py --profile roboracer_f1tenth --track-aware
python orchestrator.py reference-cert --save-json benchmarks/reference_certification.json
python orchestrator.py full-verify --quick
```

---

## 📚 Technical Reference

<details>
<summary><b>Canonical ONNX Models &amp; 14 Detection Classes</b></summary>

| File | Role | Input | Classes |
| :--- | :--- | :---: | :---: |
| `models/best_detector.onnx` | Stage-1 primary detector | `768×768` | 14 |
| `models/best_sign_cls.onnx` | Stage-2 sign / traffic-light verifier | `128×128` | 10 |

- **Stage-1 classes:** `0: rc_car`, `1: box_obstacle`, `2: traffic_cone`, `3: pedestrian`, `4: sign_stop`, `5: sign_crosswalk`, `6: sign_parking`, `7: sign_priority`, `8: sign_highway_entry`, `9: sign_highway_exit`, `10: sign_no_entry`, `11: traffic_light`, `12: road_line_marking`, `13: zebra_crossing`
- **Stage-2 light states:** `light_red` (14), `light_yellow` (15), `light_green` (16)
- All modules resolve these paths centrally via `config.yaml` (override with `RC_SIM_CONFIG`).
- Acceleration: async inference worker, `ORT_ENABLE_ALL`, persistent GPU `OrtValue` + `IOBinding` + CUDA Graph, optional FP16 TensorRT engine cache (`RC_SIM_ENABLE_TRT=1`) with automatic CUDA/CPU fallback.

</details>

<details>
<summary><b>Orchestrator, Windows CLI &amp; Evaluation Commands</b></summary>

```powershell
# PowerShell wrappers (CMD equivalent: run_windows.bat)
.\run_windows.ps1 launcher
.\run_windows.ps1 install-sims --all
.\run_windows.ps1 autodrive-live
.\run_windows.ps1 donkey-live --scene roboracingleague_1
.\run_windows.ps1 f1tenth-live --map Spielberg --rivals 1 --slam-racing
.\run_windows.ps1 ros2 --mode autodrive --race-phase qualification --self-test
.\run_windows.ps1 web
.\run_windows.ps1 competition --quick --use-onnx
.\run_windows.ps1 unseen-tracks --quick
.\run_windows.ps1 sim-to-real --json
.\run_windows.ps1 benchmark --frames 100
.\run_windows.ps1 test
.\run_windows.ps1 full-verify --quick
```

```bash
# Central CLI (orchestrator.py)
python orchestrator.py doctor
python orchestrator.py test
python orchestrator.py eval --quick --baseline benchmarks/baseline.json
python orchestrator.py robustness --quick --html eval_outputs/robustness.html
python orchestrator.py f1tenth-bench --quick
python orchestrator.py championship-bench --max-speed 12.5 --save-json benchmarks/championship_results.json
python orchestrator.py reference-cert --save-json benchmarks/reference_certification.json
python orchestrator.py sysid --in logs/run.jsonl
python orchestrator.py competition --use-onnx --realism realistic
python orchestrator.py visual-eval --quick
python orchestrator.py unseen-tracks --quick
python orchestrator.py sim-to-real --json
python orchestrator.py full-verify --quick

# Telemetry & Replay
python main.py --profile carolo_cup --realism realistic --record-telemetry logs/carolo.jsonl
python main.py --replay-telemetry logs/carolo.jsonl
python telemetry_recorder.py logs/carolo.jsonl --html eval_outputs/telemetry_report.html

# Hardware UART (Linux: /dev/ttyUSB0, Windows: COM3)
python main.py --serial-port /dev/ttyUSB0
```

</details>

<details>
<summary><b>Docker &amp; NVIDIA GPU Container Setup</b></summary>

```bash
docker compose up autodrive_agent
docker compose up f1tenth_agent
DONKEY_SIM_HOST=127.0.0.1 docker compose up donkeycar_agent

# AutoDRIVE RoboRacer 2026-IROS Unity WebSocket 4567
python autodrive_direct_bridge.py --mode server --launch-sim --show-hud
docker compose -f docker-compose.autodrive.yml up

# GPU container (build first with: docker compose build)
docker run --rm -it --gpus all --net=host --ipc=host \
  tr_autonomous/universal_racing_stack:latest
```

The image bundles `models/`, `config.yaml`, `control_modules/`, `hardware/`, `perception_modules/`, `scripts/`, bridges, and `assets/`, launching cleanly via `autodrive_devkit.sh` without mutating `~/.bashrc`. See also [ONLINE_YARIS_REHBERI.md](ONLINE_YARIS_REHBERI.md) for detailed Turkish online competition setup.

</details>

<details>
<summary><b>Robustness, Sim-to-Real &amp; Physics Details</b></summary>

- **Realistic 1:10 Physics (`RealismConfig`):** Smooth `tanh` lateral tire saturation, coupled longitudinal/lateral friction ellipse, interpolated ESC/servo lag, pitch squat/dive, IMU/encoder/ToF sensors, 3-circle `rc_car` capsule `LiDAR2D` scan, and post-collision projection.
- **BEV Lane Tracker (`perception_modules/bev_lane_tracker.py`):** 1D horizontal top-hat filtering + horizontal band suppression resistant to diagonal shadows, glare, and zebra crossings (`bev_white_line`: **110.0 / Grade A** referee score).
- **Sim-to-Real Harness (`sim_to_real_harness.py`):** `SensorLatencyBuffer`, LiDAR noise/dropout injection, servo deadband/lag/slew limits, and `DynamicSlipEstimator` (understeer + symmetric oversteer).
- **Domain Randomization Matrix (`scripts/robustness_matrix.py`):** 4 lighting presets (`daylight_hall`, `glare`, `dim_indoor`, `fog`) × `tire_grip_mu ∈ {0.55, 0.75, 0.90}` × `fusion`/`core` with dark-theme HTML heatmaps.
- **ESP32 Serial Bridge (`hardware/esp32_serial.py`):** 16-byte binary UART framing with CRC-16/CCITT-FALSE and automatic safe-stop packets.

</details>

<details>
<summary><b>Repository Structure</b></summary>

```text
rc_autonomous_sim/
├── docs/media/                       # Hero banner, social preview, demo GIFs & benchmark charts
├── core/                             # Zero-bloat shared types, params, EKF, fault/delay, SafetyShield & C++ bridge
├── arenas/                           # Strictly isolated competition brains (f1tenth, open_track, donkey, urban)
├── cpp_core/                         # C++17 hot-core (EKF, 4S-DARE-LQR, SafetyShield, C-ABI & ros2_f1tenth_cpp)
├── unity_tracks/                     # Unity 6.7 Nürburgring GP 1:10 strict-blind track & sensor bridge pack
├── models/
│   ├── best_detector.onnx            # Canonical 14-class Stage-1 YOLO11 detector
│   └── best_sign_cls.onnx            # Canonical 10-class Stage-2 sign/light classifier
├── control_modules/
│   ├── sqp_mpcc_controller.py        # C-core OSQP SQP-RTI MPCC (soft corridor slack & H2H half-space)
│   ├── cbf_safety_filter.py          # 2D QP Control Barrier Function (CBF) safety filter (Python mirror)
│   ├── frenet_rival_predictor.py     # Curved-track 2-model Frenet IMM rival trajectory predictor
│   ├── min_time_raceline.py          # GGV minimum-time late-apex optimizer & 12-sector ILC adapter
│   ├── four_state_dare_lqr.py        # Single-Ackermann 4-state online DARE-LQR controller
│   ├── lqr_mpc.py                    # Zero-alloc scalar DARE LQR controller
│   ├── map_controller.py             # MAP v2 + Dynamic Tire LuT + active yaw damping
│   ├── mpcc_controller.py            # Pure-NumPy receding-horizon MPCC controller
│   ├── frenet_overtake.py            # Cached curved-raceline 7-arc Frenet overtake planner
│   ├── adaptive_friction.py          # Dual-mode pure-sensor OnlineFrictionEstimator
│   ├── h2h_game_planner.py           # Stackelberg/IBR 5-maneuver game-theoretic H2H planner
│   └── city_router.py                # CityRoadGraph & dynamic A* detour planner (BFMC/Carolo-Cup)
├── perception_modules/
│   └── bev_lane_tracker.py           # IPM HLS/Sobel/Top-Hat BEV lane tracker
├── hardware/
│   └── esp32_serial.py               # 16-byte CRC-16/CCITT-FALSE ESP32 UART bridge
├── benchmarks/
│   ├── baseline.json                 # Regression baseline for orchestrator eval
│   ├── championship_results.json     # 4-track + 2-rival pure-sensor championship results
│   ├── cpp_core_speedup.json         # C++17 vs Python 1,000-iter microbenchmark results
│   ├── f1tenth_sqp_benchmark.json    # 18-race MAP vs MPCC vs OSQP SQP-MPCC benchmark
│   ├── tier_s_benchmark.json         # v8.2.0 7-kernel C++17 & 7-race Tier S F1TENTH benchmark
│   └── reference_certification.json  # 11-axis (25 races + CPU + SysID) certification report
├── scripts/
│   ├── tier_s_benchmark.py           # v8.2.0 7-kernel C++17 & 7-race Tier S benchmark runner
│   ├── reference_certification.py    # 11-axis world-reference certification runner
│   ├── sqp_mpcc_benchmark.py         # OSQP latency & 18-race F1TENTH multi-map benchmark
│   ├── export_unity_track_telemetry.py # External CSV -> 1:10 Unity 6.7 track telemetry exporter
│   ├── race_replay_renderer.py       # OpenCV+NumPy MP4 & 3×2 filmstrip replay renderer
│   ├── championship_benchmark.py     # 4-track + 2-rival championship benchmark
│   ├── multi_map_f1tenth_bench.py    # MAP vs LQR vs Pure-Pursuit & Frenet multi-map bench
│   ├── sysid_calibrate.py            # Automated JSONL telemetry SysID parameter fitter
│   ├── robustness_matrix.py          # Domain Randomization lighting × grip matrix & HTML heatmap
│   ├── unseen_track_benchmark.py     # Procedural Fourier tracks pure-LiDAR stress benchmark
│   ├── install_official_sims.py      # DonkeySimWin, AutoDRIVE & F1TENTH Gym installer
│   └── setup_autodrive.py            # AutoDRIVE Docker/Unity setup verifier
├── slam_graph.py                     # 2D PL-ICP scan matching & SE(2) pose-graph SLAM
├── slam_mapper.py                    # OccupancyGridMapper, Numba Augmented-MCL, Min-Curvature QP raceline
├── core_racing_brain.py              # Shared async perception, tracking, semantic FSM & control core
├── fusion_and_controller.py          # Cascade YOLO11, fusion, FTG, semantic FSM & UART controller
├── perception_tracker.py             # AsyncInferenceWorker, TRT FP16 cache, LidarRivalTracker
├── f1tenth_gym_runner.py             # Official F1TENTH Gym 2-phase SLAM & championship runner
├── autodrive_direct_bridge.py        # AutoDRIVE 2026-IROS WebSocket/Socket.IO 4567 bridge
├── donkey_online_client.py           # DonkeyCar TCP 9091 client with auto-reconnect
├── ros2_online_race_node.py          # Universal AutoDRIVE / F1TENTH ROS 2 node
├── competition_env.py                # BFMC / RoboRacer / Carolo-Cup profiles & referee
├── track_and_physics.py              # Track, Ackermann physics, capsule LiDAR & AIRivalDriver
├── camera_3d_renderer.py             # Vectorized 640×640 87° HFOV 3D camera renderer
├── sim_to_real_harness.py            # Latency buffer, sensor faults & DynamicSlipEstimator
├── telemetry_recorder.py             # JSONL recorder, replay & HTML anomaly reporter
├── sim_hud.py                        # Shared OpenCV HUD (YOLO + BEV + LiDAR radar)
├── launcher_gui.py                   # Dark Motorsport Tkinter launcher GUI
├── orchestrator.py                   # Central CLI orchestrator
├── run_web.py / web/                 # Three.js 3D WebGL simulator & Ghost-Car server
├── visual_eval_suite.py              # 6-env 1920×1080 visual diagnostic suite
├── headless_eval.py                  # Headless lap-time & collision evaluator
├── tests/                            # Comprehensive pytest suite (unit + integration + CI)
├── config.yaml / config.py           # Unified configuration & path resolver
├── pyproject.toml                    # Package metadata, Ruff & pytest-xdist config
└── Dockerfile / docker-compose*.yml  # GPU container definitions
```

</details>

---

## 📚 Academic References

All control and planning modules in this repository are **independent Python/NumPy and C++17 implementations** under **GPL-3.0-only** (no third-party source files copied). Algorithmic formulations and benchmark track data are informed by the following published works:

- **MPCC (Model Predictive Contouring Control):** A. Liniger, A. Domahidi, and M. Morari, *"Optimization-Based Autonomous Racing of 1:43 Scale RC Cars,"* *Optimal Control Applications and Methods*, 36(5):628–647, 2015 — [DOI](https://doi.org/10.1002/oca.2123) · [arXiv:1711.07300](https://arxiv.org/abs/1711.07300) · [Reference Repo (Apache-2.0)](https://github.com/alexliniger/MPCC).
- **OSQP Solver (Apache-2.0, GPL-3.0 compatible):** B. Stellato, G. Banjac, P. Goulart, A. Bemporad, and S. Boyd, *"OSQP: an operator splitting solver for quadratic programs,"* *Mathematical Programming Computation*, 12(4):637–672, 2020 — [DOI](https://doi.org/10.1007/s12532-020-00179-2).
- **Real-Time Iteration (RTI) SQP:** M. Diehl, H. G. Bock, J. P. Schlöder, R. Findeisen, Z. Nagy, and F. Allgöwer, *"Real-time optimization and nonlinear model predictive control of processes governed by differential-algebraic equations,"* *Journal of Process Control*, 12(4):577–585, 2002.
- **Full Autonomous Racing System (AMZ Driverless):** J. Kabzan, M. I. Valls, V. J. F. Reijgwart, et al. (incl. A. Liniger, J. Lygeros, R. Siegwart), *"AMZ Driverless: The Full Autonomous Racing System,"* 2019 — [arXiv:1905.05150](https://arxiv.org/abs/1905.05150) *(Sec. 4.1.2 Eq. 4 fault isolation + ZSMU; Sec. 4.2 Fig. 22 observation delay compensation)*.
- **Minimum-Curvature Raceline QP (TUMFTM):** A. Heilmeier, A. Wischnewski, L. Hermansdorfer, J. Betz, M. Lienkamp, and B. Lohmann, *"Minimum curvature trajectory planning and control for an autonomous race car,"* *Vehicle System Dynamics*, 58(10):1497–1527, 2020 — [DOI](https://doi.org/10.1080/00423114.2019.1631455).
- **Minimum-Time Trajectory (TUM):** F. Christ, A. Wischnewski, A. Heilmeier, and B. Lohmann, *"Time-optimal trajectory planning for a race car considering variable tyre-road friction coefficients,"* *Vehicle System Dynamics*, 59(4):588–612, 2021 — [DOI](https://doi.org/10.1080/00423114.2019.1704804).
- **Control Barrier Functions (CBF):** A. D. Ames, S. Coogan, M. Egerstedt, G. Notomista, K. Sreenath, and P. Tabuada, *"Control Barrier Functions: Theory and Applications,"* *IEEE European Control Conference (ECC)*, 2019.
- **Control-Limited DDP / Box-iLQR:** Y. Tassa, N. Mansard, and E. Todorov, *"Control-Limited Differential Dynamic Programming,"* *IEEE ICRA*, 2014.
- **Noncooperative Game Theory for Autonomous Racing:** A. Liniger and J. Lygeros, *"A Noncooperative Game Approach to Autonomous Racing,"* *IEEE Transactions on Control Systems Technology*, 28(3):884–897, 2020.
- **Augmented-MCL / Likelihood-Field Localization:** S. Thrun, W. Burgard, and D. Fox, *Probabilistic Robotics*, MIT Press, 2005 (Ch. 6 &amp; Ch. 8).
- **Interacting Multiple Model (IMM) Filter:** H. A. P. Blom and Y. Bar-Shalom, *"The interacting multiple model algorithm for systems with Markovian switching coefficients,"* *IEEE Transactions on Automatic Control*, 33(8):780–783, 1988.
- **Track Geometry Data (`TUMFTM/racetrack-database`, LGPL-3.0):** Centerline and width data used to derive `unity_tracks/Nuerburgring_GP_1_10/` originates from the Chair of Automotive Technology, Technical University of Munich — [GitHub](https://github.com/TUMFTM/racetrack-database) *(GNU LGPL-3.0, GPL-3.0 compatible. "Nürburgring" and other circuit names are trademarks of their respective owners; used solely for academic/simulation benchmarking with no endorsement or affiliation.)*
- **Model- and Acceleration-based Pursuit (ForzaETH MAP):** J. Becker, N. Imholz, L. Schwarzenbach, E. Ghignone, N. Baumann, and M. Magno, *"Model- and Acceleration-based Pursuit Controller for High-Performance Autonomous Racing,"* *IEEE ICRA*, 2023 — [arXiv:2209.04346](https://arxiv.org/abs/2209.04346).
- **4-State Online DARE-LQR (Single-Ackermann adaptation):** Adapted from Sections 6–11 of [zylyehuo/DARE-LQR](https://github.com/zylyehuo/DARE-LQR) using the front-steer Single-Ackermann Jacobian `v / (L cos²δ_ff)`.
- **PL-ICP &amp; Pose-Graph SLAM:** A. Censi, *"An ICP variant using a point-to-line metric,"* *IEEE ICRA*, 2008; G. Grisetti, R. Kümmerle, C. Stachniss, and W. Burgard, *"A Tutorial on Graph-Based SLAM,"* *IEEE ITS Magazine*, 2(4):31–43, 2010.
- **Follow-The-Gap &amp; Disparity Extender:** V. Sezer and M. Gokasan, *"A novel obstacle avoidance algorithm: 'Follow the Gap Method',"* *Robotics and Autonomous Systems*, 60(9):1123–1134, 2012; N. Otterness (UNC Chapel Hill), *"The Disparity Extender Algorithm, and F1/10,"* 2019.

---

## ⚖️ License &amp; Attribution

Copyright © 2026 **Taha Kıratlı**. Licensed under the **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)** — see **[NOTICE](NOTICE)** for attribution and third-party notices.

- **Attribution required:** Any copy, fork, or presentation must retain copyright and license notices and credit the original author.
- **Copyleft (no closed-source copying):** Modified or derivative versions distributed or deployed as part of another project must also be released under **GPL-3.0** with full source code.
- **Alternative licensing:** For closed-source, proprietary competition, or commercial use, contact the author for written permission.

---

<div align="center">
  <sub>Built for pure-sensor 1:10 autonomous racing · <a href="CHANGELOG.md">Changelog</a> · <a href="README.tr.md">Türkçe Dokümantasyon</a></sub>
</div>
