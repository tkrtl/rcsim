# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [8.3.4] - 2026-12-29

### Fixed
- **Web 3D + C++17 Asymmetric Corridor & Stall-Proof Reverse Recovery (`run_web.py`, `web/index.html`, `tests/test_web_server_and_main.py`)**:
  - Updated `dispatchF1TenthCppStep` and `WebF1TenthBridge._activate_raceline_if_valid()` to pass asymmetric `left_half_widths = halfW - OPT_OFFSETS` and `right_half_widths = halfW + OPT_OFFSETS` (`margin_m = 0.36`) instead of a symmetric `half_width_m = 1.0`, eliminating inner-wall overestimation in tight East S-curves.
  - Added pure-LiDAR raw frontal proximity (`|angle| <= 0.70 rad`) stall detection and automatic reverse recovery (`RECOVERY_SHIELD`, `target_speed_mps = -0.85`, `in_recovery = True`) so the ego car cannot deadlock against cones or walls.
  - Moved `roboracer_f1tenth` S-chicane cones `304` and `305` from dead-center onto the apex edges (`(28.98, 18.38)` and `(25.07, 17.24)`) and added regression tests in `tests/test_web_server_and_main.py`.

### Changed
- **Refreshed RTX 4060 GPU Showcase Media & `8.3.4` Version Sync**:
  - Re-captured `docs/media/demo_web3d.gif` on hardware GPU (**RTX 4060 D3D11**, wide 2-column Pit-Wall cockpit, `640px`, `10 fps`, `1.0×` real-time, `2.40 MB`) showcasing a clean **`INSIDE_DIVE`** rival overtake and **`8.0 m/s`** cornering with `0` collisions, alongside refreshed `hero_banner.png`, `social_preview.png`, `screenshot_launcher.png`, `screenshot_sim_hud.png`, `chart_cpu_latency.png`, `chart_lap_times.png`, and `raceline_heatmap.png`.
  - Synced `pyproject.toml`, `package.xml`, `cpp_core/ros2_f1tenth_cpp/package.xml`, `CITATION.cff`, `NOTICE`, `run_web.py`, `launcher_gui.py`, `web/index.html`, `README.md`, and `README.tr.md` to **`8.3.4`**. (Frozen `benchmarks/tier_s_benchmark.json` remains at `8.3.0` as verified by `tests/test_v82_championship.py`.)

## [8.3.3] - 2026-12-29

### Added
- **Batched C++17 Rival RC Pool (`run_web.py`, `web/index.html`, `tests/test_web_server_and_main.py`)**:
  - Added a per-rival stateful `CppLidarSafetyShield` pool (`rival_shields`) and CSRF-protected **`POST /api/f1tenth_rivals_step`** endpoint solving up to 8 dynamic rival RC cars in one HTTP round-trip (`/api/f1tenth_reset` clears the pool), verified live in Chrome (`21/21` HTTP `200`, `C++17 · 2 Rakip · 170–199µs`).
  - Added the live **`#rival-cpp-badge`** indicator in Card 6 (`6. Dinamik Rakip AI`) with automatic offline JS pure-LiDAR fallback (preserving zero-oracle rival invariants).
  - Added `test_run_web_f1tenth_rivals_cpp_batch_and_csrf` in `tests/test_web_server_and_main.py`.

### Fixed
- **Web 3D Live Driving, Clean Camera & Visual Overhaul (`run_web.py`, `web/index.html`)**:
  - Restored C++17 `LidarSafetyShield` **`-0.85 m/s` reverse recovery** (removed `Math.max(0.0, ...)` clamp, exposed `in_recovery`, added Box-iLQR `RECOVERY_SHIELD` handoff, sent true inter-step `dt`, exact `half_width_m = 1.0 m`, and Web 3D–matched `max_steer_rate_rad_s` / `safety_margin_m`).
  - Added `renderCleanBumperCamera()` hiding LiDAR rays/dots, target ring, raceline, heatmap, and floating badges during RealSense bumper renders and YOLO11n inference, and raised `bumperCam` to `y = 0.18 -> 0.14`.
  - Defaulted floating 3D object badges to hidden (`[V]` / `#chk-floating-labels` in `Analiz` tab) at half scale (`0.46×0.105`), added spring-damped chase camera, `HemisphereLight`, dusk-slate sky (`0x0d1526`), sleek LiDAR points (`size: 0.042`), and staggered `roboracer_f1tenth` apex cones (`304`/`305`).

### Changed
- **Repository-Wide `8.3.3` Version Sync**: Updated `pyproject.toml`, `package.xml`, `cpp_core/ros2_f1tenth_cpp/package.xml`, `CITATION.cff`, `NOTICE`, `run_web.py`, `launcher_gui.py`, `web/index.html`, `README.md`, and `README.tr.md` to **`8.3.3`**. (Frozen `benchmarks/tier_s_benchmark.json` remains at `8.3.0` as verified by `tests/test_v82_championship.py`.)

## [8.3.2] - 2026-12-29

### Added
- **Dark Motorsport Pit-Wall 3-Column Web 3D Cockpit (`web/index.html`)**:
  - Replaced the hidden floating `#engineering-drawer` overlay with a docked right-hand 3-tab **Mühendislik Paneli** (`Kontrol`, `Analiz`, `Kayıt & Araç`) that is **visible by default** and collapses cleanly via `Lab [T]` / `T` / `✕` with `ResizeObserver`-driven Three.js resizing (`642px ↔ 994px` verified live).
  - Docked the **2B Pist Radarı** beneath the live camera feed (`aspect-[220/135]` preserved for pixel-accurate track editing), docked the **Avrupa Yarışma Hakemi (`#referee-hud`)** inside the `Analiz` tab, converted the 13-button obstacle/sign palette into a toggleable **`+ Engel / Levha`** popover, and corrected the oscilloscope legend to match live waveform colors.
  - Added cohesive carbon-slate design tokens (`48px` slim command bar, `92px` 4-column telemetry footer, `tabular-nums` monospace telemetry, visible focus rings, `v8.3.2` header tag) with zero overlapping floating cards and `0` console/network errors in live Chrome verification.
- **Launcher GUI ↔ Pit-Wall Web 3D Hooks (`launcher_gui.py`, `run_web.py`, `web/index.html`)**:
  - Added `--profile`, `--lab-tab`, `--no-cpp`, and `--track-aware` CLI options plus `build_web_url()` in `run_web.py` and matching `URLSearchParams` startup hydration (`profile`, `cpp`, `pure`, `tab`, `lab`) in `web/index.html`.
  - Upgraded the `Web 3B Simülatör` tab in `launcher_gui.py` with profile/tab selectors, `C++17 F1TENTH Köprüsü` and `Saf Sensör (Oraclesiz)` toggles, URL-aware browser launch, and 3 one-click presets (`⚡ F1TENTH C++17 (Box-iLQR)`, `🛡️ F1TENTH Saf Sensör`, `🏙️ BFMC Akıllı Şehir`).
  - Added focused unit tests covering `build_launch_command("web", ...)`, `run_web.build_web_url()`, `run_web.parse_args()`, and `_apply_web_preset()` in `tests/test_launcher_upgrades.py`.

### Changed
- **Repository-Wide `8.3.2` Version Sync**: Updated `pyproject.toml`, `package.xml`, `cpp_core/ros2_f1tenth_cpp/package.xml`, `CITATION.cff`, `NOTICE`, `run_web.py` (`/api/f1tenth_status`), `launcher_gui.py`, `web/index.html`, `README.md`, and `README.tr.md` to **`8.3.2`**. (Frozen `benchmarks/tier_s_benchmark.json` remains at `8.3.0` as verified by `tests/test_v82_championship.py`.)

## [8.3.1] - 2026-12-29

### Added
- **Live Web 3D ↔ C++17 F1TENTH Bridge (`run_web.py`, `web/index.html`, `arenas/f1tenth/f1tenth_brain.py`)**:
  - Connected the Three.js Web 3D showcase (`RoboRacer / F1TENTH` profile) directly to the compiled C++17 **`F1TenthBrain(use_cpp="auto")`** stack (`rcsim_core.dll` EKF + 7-state Riccati Box-iLQR SQP-MPCC + 2D QP CBF + SafetyShield + `LidarRivalTracker` + `GameTheoreticH2HPlanner`) via `GET /api/f1tenth_status`, `POST /api/f1tenth_reset`, and `POST /api/f1tenth_step` (with local CSRF/origin protection and automatic offline JS fallback).
  - Exposed live `last_solve_us`, `last_cbf_intervened`, and `last_mu_hat` diagnostics on `F1TenthBrain` and added the `#f1tenth-cpp-badge` pill + `#chk-f1tenth-cpp-brain` toggle (`normal-case` units `µs`).
  - Verified live in Chrome (`0` JS console errors): **`C++17 SHIELD (SAF) · 49µs · μ̂=1.05 · CBF OK`** in pure-sensor mode and **`C++17 Box-iLQR · 34–38µs · μ̂=1.05 · CBF OK`** in track-aware mode (`SKOR 100`, `CEZALAR 0`, `DUVAR 0`), plus automatic `RECOVERY_SHIELD` handoff when stopped beside tight chicane cones.
  - Added `test_run_web_f1tenth_cpp_bridge_pure_sensor_and_racing` in `tests/test_web_server_and_main.py`.

## [8.3.0] - 2026-12-29 *(Software Freeze)*

### Added
- **Multi-Lap Continuous F1TENTH Racing (`f1tenth_gym_runner.py`)**: Enabled `target_laps > 2` continuation past `f1tenth_gym` v1.0.0's 2-lap `done` flag (stopping only on collision, truncation, or reaching `target_laps`), unlocking multi-lap `ILC` and 3-lap live blocking-rival H2H evaluation.
- **Real Ubuntu ROS 2 Humble CI Build Job (`.github/workflows/ci.yml`, `cpp_core/ros2_f1tenth_cpp/CMakeLists.txt`)**: Added `ros2-cpp-build` running `colcon build --paths cpp_core/ros2_f1tenth_cpp --cmake-args -DCMAKE_BUILD_TYPE=Release` inside `ros:humble-ros-base` and switched `CMakeLists.txt` paths to `${CMAKE_CURRENT_SOURCE_DIR}`.
- **Physical 1:10 Hardware Bring-Up Checklist ([`docs/HARDWARE_HANDOFF.md`](docs/HARDWARE_HANDOFF.md))**: Single-page Turkish guide covering Jetson Orin / ROS 2 Humble setup, wheels-off ESP32 CRC-16 test, `3.0–4.0 m/s` SysID telemetry capture, `scripts/sysid_calibrate.py` → `vehicle_params.yaml` calibration, and race-day pure-C++17 node execution.
- **Freeze Verification Test (`tests/test_v82_championship.py`)**: Added `test_v83_freeze_benchmark_artifact_h2h_and_4lap_ilc` locking `8/8` `0`-collision artifact schema, live H2H maneuver counts (`> 0`), and `4/4` continuous ILC laps (`ilc_laps_learned >= 2`).

### Changed
- **Tuned C++17 Riccati Box-iLQR & Championship Margins (`cpp_core/src/sqp_mpcc_7state.cpp`, `core/cpp_bridge.py`, `f1tenth_gym_runner.py`)**:
  - Updated lateral grip envelope (`0.84 -> 0.90 * mu * g`), longitudinal accel/brake envelopes (`a_brk = 0.88`, `a_acc = 0.95`), softer `ey0` damping (`> 0.40 m`), `2*dt` ESC-lag lookahead step, Python preview `a_brake_eff = 0.88 * mu * g`, and `sqp_mpcc_cpp` championship defaults (`opt_margin_m = 0.46`, `opt_mu_lat = min(0.92, 0.88 * mu_plan)`, `opt_a_brake = min(8.0, 0.84 * a_max)`, `opt_a_accel = min(8.3, 0.87 * a_max)`).
  - Lowered `Spielberg_dry` `39.05 s -> 38.40 s`, `Monza_dry` `47.64 s -> 46.00 s` (`-0.56 s` faster than OSQP), `Austin_dry` `56.80 s -> 51.93 s` (`-4.87 s`, `-2.70 s` faster than OSQP, `-2.07 s` faster than LQR), and `Budapest_dry` `52.67 s -> 47.62 s` (`-5.05 s`, `-1.89 s` faster than LQR) with `0` collisions.
- **Noise-Robust Sector ILC (`control_modules/min_time_raceline.py`)**: Replaced single-sample spike `_peak_ey`/`_peak_util` tracking with 95th-percentile sector statistics (`p95_ey`, `p95_util`) in `SectorILCSpeedAdapter`, stabilizing Lap 3–4 times on Spielberg (`[65.81, 38.40, 41.67, 41.79]`, `0` col).
- **Neutral Engineering Version Bump**: Bumped `pyproject.toml`, `package.xml`, `cpp_core/ros2_f1tenth_cpp/package.xml`, `CITATION.cff`, `NOTICE`, `launcher_gui.py`, `README.md`, and `README.tr.md` to **`8.3.0`**.

### Benchmarks (`benchmarks/tier_s_benchmark.json`)
- **C++17 vs Python 1,000-iter microbenchmarks — all 7 kernels (`rcsim_core.dll` 590.0 KiB, `2.0.0-cpp17`):**
  - `ekf_predict`: `115.59 -> 1.61 µs` (**`71.71×`**)
  - `dare_lqr_4state`: `94.95 -> 4.75 µs` (**`20.00×`**)
  - `safety_shield_270rays`: `542.61 -> 12.54 µs` (**`43.29×`**)
  - `sqp_mpcc_7state` (Box-iLQR vs OSQP `p50`): `1548.35 -> 136.10 µs` (`p95 = 159.40 µs`, **`11.38×`**)
  - `cbf_safety_filter`: `25.60 -> 2.37 µs` (**`10.81×`**)
  - `amcl_200particles` (vs NumPy): `190.03 -> 120.84 µs` (**`1.57×`**)
  - `pl_icp_scan_match` (vs Python): `692.70 -> 59.09 µs` (**`11.72×`**)
- **Live Official F1TENTH Gym Championship Races (`8/8` `ok=True`, `0` collisions, `oracle_rival=false`):**
  - `Spielberg_dry_2lap_ILC`: `38.40 s` (`avg 6.475 / max 11.490 m/s`, `μ̂ = 0.8370`)
  - `Monza_dry_2lap`: `46.00 s` (`avg 6.708 / max 11.500 m/s`, `μ̂ = 1.0077`, `mt_delta = -0.0039 s`)
  - `Austin_dry_2lap`: `51.93 s` (`avg 5.617 / max 11.499 m/s`, `μ̂ = 1.0368`)
  - `Budapest_dry_2lap`: `47.62 s` (`avg 6.214 / max 10.822 m/s`, `μ̂ = 0.7962`, `mt_delta = -0.3688 s`)
  - `Spielberg_wet_mu065`: `57.31 s` (`avg 5.525 / max 8.876 m/s`, `μ̂ = 0.6124`)
  - `Spielberg_H2H_2rivals`: `46.50 s` (`avg 5.944 / max 10.764 m/s`, `μ̂ = 0.8021`)
  - `Spielberg_H2H_BlockingRivals` (`3` laps, `rival_speed_scale=0.68`, `blocking_rivals=true`, `h2h_game=true`): best `39.02 s` (`[80.32, 39.02, 100.39]`, `overtake_attempts = 21`, `INSIDE_DIVE = 533`, `SWITCHBACK = 62`, `OUTSIDE_CARRY = 77`, `HOLD_LINE = 8079`, `0` col)
  - `Spielberg_4lap_ILC_Proof` (`4` laps): `[65.81, 38.40, 41.67, 41.79]` (`ilc_laps_learned = 3`, `avg 7.213 / max 11.490 m/s`, `0` col)

## [8.2.0] - 2026-12-29

### Added
- **Phase A — C++17 Stage-Wise Riccati Box-iLQR / Gauss-Newton SQP-MPCC (`cpp_core/include/rcsim/sqp_mpcc_7state.hpp`, `cpp_core/src/sqp_mpcc_7state.cpp`)**:
  - Replaced 1st-order steepest descent with an exact 2nd-order **Stage-Wise Riccati Box-iLQR / Gauss-Newton SQP** solver (`kNx=7`, `kNu=2`, zero steady-state heap allocation) featuring an exact 4-active-set `solve_box_qp_2x2`, per-stage `A_k (7×7)` / `B_k (7×2)` linearization, Gauss-Newton Hessians (`e_y`, `e_psi`, `v_x`, progress, `β`, slip-angle hinges, soft walls, rival ellipses), closed-loop feedback rollout, and Levenberg-Marquardt damping while preserving the existing C-ABI.
  - Lowered `Spielberg_dry` Lap 2 from `40.55 s -> 39.05 s` (**`-1.50 s`**), `Monza_dry` from `48.31 s -> 47.64 s` (**`-0.67 s`**), `Spielberg_wet_mu065` from `50.13 s -> 45.22 s` (**`-4.91 s`**), and `Spielberg_H2H_2rivals` from `46.72 s -> 46.40 s` (**`-0.32 s`**).
- **Phase B — C++17 AMCL, C++17 2D PL-ICP & 100% Pure-C++17 ROS 2 Node (`cpp_core/src/amcl_localizer.cpp`, `cpp_core/src/pl_icp.cpp`, `cpp_core/ros2_f1tenth_cpp/`)**:
  - Added `amcl_score_particles_batch` (`< 1e-4` numerical parity vs Python) and standalone `AMCLocalizer` (2-pass chamfer distance transform, `w_slow`/`w_fast` kidnap recovery, zero steady-state alloc).
  - Added `pl_icp_match_2d` with `SpatialGrid2D` `O(1)` nearest-neighbor hash grid, Huber-weighted hybrid point-to-line/point-to-point Gauss-Newton 3×3 solver, odometry prior, and fitness gating (`< 5e-3 m` / `< 5e-3 rad` parity vs Python).
  - Added `core/cpp_bridge.py` bindings (`cpp_amcl_score_particles`, `CppAMCLocalizer`, `cpp_pl_icp_match`), bumped `rcsim_version()` to `"2.0.0-cpp17"` (`rcsim_core.dll` `590.0 KiB`, `-O3 -std=c++17 -Wall -Wextra -Werror`, all 8 sources), and wired auto-dispatch into `slam_mapper.py` and `slam_graph.py`.
  - Upgraded `cpp_core/ros2_f1tenth_cpp/src/f1tenth_race_node.cpp` to a **100% pure-C++17** 2-phase node (`AMCLocalizer` + `pl_icp_match_2d` fallback + `SixStateVehicleEKF` + `LidarSafetyShield` / Riccati Box-iLQR `DynamicSQPMPCC7State` + `CBFSafetyFilter`).
- **Phase C — Game-Theoretic Stackelberg/IBR H2H Planner & Blocking Rival AI (`control_modules/h2h_game_planner.py`)**:
  - Added pure Python/NumPy `GameTheoreticH2HPlanner` evaluating `HOLD_LINE`, `INSIDE_DIVE`, `SWITCHBACK`, `OUTSIDE_CARRY`, and `DEFENSIVE_BLOCK` over a `1.6 s` receding horizon against a reactive defensive rival best-response (zero `cv2`/`onnxruntime`/`city_router` imports), with lazy export in `control_modules/__init__.py`.
  - Added `--h2h-game` and `--blocking-rivals` flags to `f1tenth_gym_runner.py` (with `h2h_game` and `blocking_rivals` report fields) and `launcher_gui.py`.
- **Upgraded Dark Motorsport Launcher GUI (`launcher_gui.py`)**:
  - Added Tier S championship preset, `--race-profile`, `--controller`, `--icp-slam`, `--min-time-raceline`, `--ilc`, `--cbf`, `--h2h-game`, `--blocking-rivals`, `--arena` combos (`donkey`/`autodrive`/`ros2`), 3 tools presets (`tier_s_bench`, `tier_s_tests`, `build_cpp`), and `cpp_core_built` status badge.
- **Tests, Wiring & Citations**:
  - Added `tests/test_v82_championship.py` covering Phases A, B, and C, wired `control_modules.h2h_game_planner` into `orchestrator.py` `CORE_MODULES` and `.github/workflows/ci.yml` `py_compile`.
  - Added academic citations for Tassa et al. 2014 (Control-Limited DDP / Box-iLQR), Liniger & Lygeros 2020 (Noncooperative Game Theory for Autonomous Racing), and Thrun, Burgard & Fox 2005 (*Probabilistic Robotics*, Ch. 6 & Ch. 8) to `NOTICE`, `README.md`, and `README.tr.md`.

### Changed
- **Neutral Engineering Naming Refactor**: Renamed external team-prefixed identifiers and tests (`ForzaETHMAPController` → `MAPController`, `_tum_curvature_obj_and_grad` → `_min_curv_obj_and_grad`, `_solve_tum_qp_offsets` → `_solve_min_curv_qp_offsets`, `tests/test_forzaeth_map_and_spliner.py` → `tests/test_map_controller_and_spliner.py`, `tests/test_tum_qp_raceline.py` → `tests/test_min_curv_qp_raceline.py`) and removed third-party team/author names from source docstrings, comments, CLI help text, and README prose/tables while keeping all academic and LGPL-3.0 data attributions cleanly centralized in `NOTICE` and the bottom `Academic References` sections.

### Benchmarks (`benchmarks/tier_s_benchmark.json`)
- **C++17 vs Python 1,000-iter microbenchmarks — all 7 kernels (`rcsim_core.dll` 590.0 KiB, `2.0.0-cpp17`):**
  - `ekf_predict`: `114.45 -> 1.69 µs` (**`67.88×`**)
  - `dare_lqr_4state`: `89.41 -> 4.63 µs` (**`19.29×`**)
  - `safety_shield_270rays`: `538.32 -> 12.90 µs` (**`41.74×`**)
  - `sqp_mpcc_7state` (Riccati Box-iLQR vs Python OSQP): `1512.55 -> 128.05 µs` (`p95 = 282.13 µs`, **`11.81×`**)
  - `cbf_safety_filter`: `24.27 -> 2.46 µs` (**`9.88×`**)
  - `amcl_200particles` (vs vectorized NumPy): `199.42 -> 120.81 µs` (**`1.65×`**)
  - `pl_icp_scan_match` (vs Python `use_cpp=False`): `705.81 -> 63.92 µs` (**`11.04×`**)
- **Live Official F1TENTH Gym Championship Races (`7/7` `ok=True`, `0` collisions, `sqp_mpcc_cpp` Riccati Box-iLQR + `min_time_raceline` + `ILC` + `CBF` + `IMM`):**
  - `Spielberg_dry_2lap_ILC`: `39.05 s` (`avg 6.436 m/s`, `max 11.273 m/s`, `μ̂ = 1.0146`, `-1.50 s` vs v8.1.0)
  - `Monza_dry_2lap`: `47.64 s` (`avg 6.624 m/s`, `max 11.400 m/s`, `μ̂ = 1.0101`, `mt_delta = -0.0036 s`, `-0.67 s` vs v8.1.0)
  - `Austin_dry_2lap`: `56.80 s` (`avg 5.431 m/s`, `max 11.366 m/s`, `μ̂ = 0.9215`)
  - `Budapest_dry_2lap`: `52.67 s` (`avg 5.985 m/s`, `max 10.093 m/s`, `μ̂ = 0.8149`, `mt_delta = -0.2437 s`)
  - `Spielberg_wet_mu065`: `45.22 s` (`avg 6.091 m/s`, `max 10.157 m/s`, `μ̂ = 0.7353`, `-4.91 s` vs v8.1.0)
  - `Spielberg_H2H_2rivals`: `46.40 s` (`avg 5.952 m/s`, `max 11.033 m/s`, `μ̂ = 1.0380`, `-0.32 s` vs v8.1.0)
  - `Spielberg_H2H_BlockingRivals` (`blocking_rivals=true`, `h2h_game=true`, `rival_speed_scale=0.82`): `42.67 s` (`avg 5.663 m/s`, `max 10.373 m/s`, `μ̂ = 0.9319`, `0` col; rivals remained outside the Phase-2 LiDAR trigger window in this seed)

## [8.1.0] - 2026-12-29

### Added
- **C++17 7-State Dynamic Pacejka SQP-RTI MPCC (`cpp_core/src/sqp_mpcc_7state.cpp`, `core/cpp_bridge.py`)**:
  - Zero-steady-state-allocation 7-state `[s, e_y, e_psi, vx, vy, r, delta]` + 2-input `[d_delta, a_x]` nonlinear Pacejka controller smoothly blended across `2.0–3.5 m/s` with coupled friction-ellipse accel clamping, understeer-compensated feedforward, exact 1-pass backward braking envelope, traction-controlled ramp, `10.5 m` closed-loop arc-length preview, soft corridor barriers, slip-angle hinge barriers, and H2H rival elliptical barriers.
  - Standalone latency (1,000 iters, [`benchmarks/tier_s_benchmark.json`](benchmarks/tier_s_benchmark.json)): **`p50 = 124.45 µs` (`0.1245 ms`)**, `p95 = 240.10 µs` (**`12.76×` faster** than Python OSQP `p50 = 1588.20 µs`, `p95 = 1927.84 µs`).
- **2D QP Control Barrier Function (CBF) Safety Filter (`cpp_core/src/cbf_safety_filter.cpp`, `control_modules/cbf_safety_filter.py`)**:
  - Weighted 2D QP solved via Dykstra's alternating projections (zero heap alloc) enforcing wall, longitudinal braking, and H2H rival CBF half-spaces with `< 1e-4` Python↔C++17 parity and **`9.81×` speedup** (`25.53 -> 2.60 µs`).
- **Minimum-Time Late-Apex Raceline Optimizer & Online Sector ILC (`control_modules/min_time_raceline.py`)**:
  - `MinimumTimeRacelineOptimizer` directly minimizes closed-loop GGV lap time `T = sum(ds/v)` over a periodic Gaussian bump basis with centerline-referenced `initial_offsets` and residual wall widths (Budapest theoretical delta **`-0.2437 s`**).
  - `SectorILCSpeedAdapter` adapts 12 per-sector speed multipliers safely inside `[0.75, 1.12]` from lap-end tracking error, friction utilization, and wall clearance.
- **Curved-Track Frenet IMM Rival Predictor (`control_modules/frenet_rival_predictor.py`)**:
  - 2-model Interacting Multiple Model (Constant-Velocity vs Corner-Braking / Apex-Hugging) predictor generating multi-step Frenet rival trajectories for H2H racing.
- **Live `μ̂` EKF Adaptation & `use_cpp="auto"` Wiring**:
  - Added `set_mu_est()` / `mu_est` to both Python (`core/state_estimator.py`) and C++17 (`cpp_core/src/ekf_6state.cpp`) 6-state EKF, widening yaw innovation variance under reduced grip (`< 1e-4` parity).
  - Wired `use_cpp="auto"` into `F1TenthBrain` and `OpenTrackBlindBrain`, plus `sqp_mpcc_cpp`, `--min-time-raceline`, `--ilc`, and `--cbf` in `f1tenth_gym_runner.py`.
- **Upgraded 2-Phase Native C++17 ROS 2 Node (`cpp_core/ros2_f1tenth_cpp/`)**:
  - Compiles `ekf_6state`, `safety_shield`, `sqp_mpcc_7state`, and `cbf_safety_filter`; loads optional `raceline_csv` ROS parameter and switches between `EXPLORATION` (SafetyShield + CBF) and `RACING` (7-state Pacejka SQP-MPCC + CBF).
- **Tier S Benchmark & Regression Suite**:
  - Added `scripts/tier_s_benchmark.py` (`benchmarks/tier_s_benchmark.json`) and `tests/test_tier_s_stack.py`, wired into `orchestrator.py` `CORE_MODULES` and `.github/workflows/ci.yml` `py_compile`.
  - Added academic citations for Ames et al. 2019 (CBF), Blom & Bar-Shalom 1988 (IMM), and Christ et al. 2021 (TUM minimum-time trajectory) in `NOTICE`, `README.md`, and `README.tr.md`.

### Fixed
- **Sub-Saturation Wet-Track Friction Reset (`control_modules/adaptive_friction.py`)**: Fixed `OnlineFrictionEstimator` falsely resetting `mu_hat` back to dry `mu_nom = 1.0489` during slow linear-regime (`0.45 g < 0.65 g`) corners on wet asphalt; upward recovery now requires measured `mu_ay_meas >= 0.85 * mu_hat`. On `Spielberg_wet_mu065` (`μ = 0.6500`), pure-sensor `adaptive_mu_hat` converged to **`0.6509`** (`0.14%` error) and Lap 2 finished in **`50.13 s` (`0` col)** (vs `61.49 s` prior baseline).
- **Spurious CBF Straightaway Throttling**: Clamped `accel_nom` to vehicle limits and gated speed capping strictly on `num_constraints > 0 and accel_mps2 < accel_nom - 0.05` in `f1tenth_gym_runner.py` and `arenas/f1tenth/f1tenth_brain.py`.
- **Min-Time Raceline Reference Frame**: Passed `centerline` + `initial_offsets` (with residual half-widths) instead of double-shifting `opt_raceline` past wall limits.
- **Wave 0 GitHub Actions CI Fixes (`0932de9`)**: Fixed TCP coalescing in `tests/test_unity_track_export.py`, added `_NoOpDetector` + `use_onnx=False` in `sim_to_real_harness.py` / `tests/test_phase3_city_s2r_web.py` (eliminating `gw0` worker crash), and added CI-scoped latency margin in `tests/test_phase1_mpcc_h2h.py`.

### Benchmarks (`benchmarks/tier_s_benchmark.json`)
- **C++17 vs Python 1,000-iter microbenchmarks (`rcsim_core.dll` 551.0 KiB, `-O3 -std=c++17 -Wall -Wextra -Werror`):**
  - `ekf_predict`: `113.43 -> 1.63 µs` (**`69.71×`**)
  - `dare_lqr_4state`: `86.42 -> 4.42 µs` (**`19.54×`**)
  - `safety_shield_270rays`: `530.58 -> 12.14 µs` (**`43.70×`**)
  - `sqp_mpcc_7state` (vs Python OSQP): `1588.20 -> 124.45 µs` (`p95 = 240.10 µs`, **`12.76×`**)
  - `cbf_safety_filter`: `25.53 -> 2.60 µs` (**`9.81×`**)
- **Live Official F1TENTH Gym Championship Races (`6/6` `ok=True`, `0` collisions, `sqp_mpcc_cpp` + `min_time_raceline` + `ILC` + `CBF` + `IMM`):**
  - `Spielberg_dry_2lap_ILC`: `40.55 s` (`avg 6.345 m/s`, `max 10.700 m/s`, `μ̂ = 0.9908`)
  - `Monza_dry_2lap`: `48.31 s` (`avg 6.591 m/s`, `max 11.434 m/s`, `μ̂ = 0.9419`, `mt_delta = -0.0036 s`)
  - `Austin_dry_2lap`: `56.71 s` (`avg 5.433 m/s`, `max 11.500 m/s`, `μ̂ = 0.8777`)
  - `Budapest_dry_2lap`: `50.73 s` (`avg 6.078 m/s`, `max 10.667 m/s`, `μ̂ = 0.7106`, `mt_delta = -0.2437 s`)
  - `Spielberg_wet_mu065`: `50.13 s` (`avg 5.830 m/s`, `max 9.059 m/s`, `μ̂ = 0.6509`)
  - `Spielberg_H2H_2rivals`: `46.72 s` (`avg 5.931 m/s`, `max 10.355 m/s`, `μ̂ = 0.9985`)

## [8.0.0] - 2026-12-29

### Added
- **Shared `core/` Layer & 4 Strictly Isolated Racing Arenas**:
  - Added dependency-clean `core/` (`types.py`, `vehicle_params.py`, `fault_and_delay.py`, `state_estimator.py`, `safety_shield.py`, `cpp_bridge.py`) with zero `cv2` / `onnxruntime` / `city_router` imports.
  - Added `arenas/f1tenth/` (`F1TenthBrain`, `vehicle_params.yaml`, `vision_slot.py`, `ros2_node.py`), `arenas/open_track/` (`OpenTrackBlindBrain`), `arenas/donkey/` (`DonkeyBrain`), and `arenas/urban/` (`UrbanAutonomyBrain`).
  - Converted `control_modules/__init__.py` to full lazy PEP 562 `__getattr__` exports and added subprocess strict-isolation tests (`tests/test_all_arenas_isolation.py`, `6/6` passing).
- **Real C-Core OSQP SQP-RTI MPCC (`control_modules/sqp_mpcc_controller.py`)**:
  - Added linearized Frenet 4-state (`[ey, epsi, v, delta]`) + soft corridor slack + H2H rival half-space SQP-RTI controller backed by `osqp>=0.6.7` (`osqp 1.1.3`).
  - Standalone OSQP solve latency (200 iters): `p50 = 1.658 ms`, `p95 = 1.983 ms`, `p99 = 2.105 ms`, `fallback_count = 0`.
  - Certified `18/18` multi-map F1TENTH races (`benchmarks/f1tenth_sqp_benchmark.json`, `0` collisions across Spielberg/Monza/Austin/Budapest dry, wet `μ=0.65`, and 2-rival H2H; dry/H2H `ekf_faults_rejected = 0`, wet `μ=0.65` with dry `mu_nom` logged `55–99` slip-mismatch rejections with `0` collisions).
- **Unity 6.7 Nürburgring GP 1:10 Blind Track & Single-Ackermann `4S-DARE-LQR`**:
  - Added `scripts/export_unity_track_telemetry.py` and `unity_tracks/Nuerburgring_GP_1_10/` (`strictBlindMode=true`, `V1 Position="0 0 0"`, derived from `TUMFTM/racetrack-database` under LGPL-3.0).
  - Added Single-Ackermann 4-state online DARE-LQR (`control_modules/four_state_dare_lqr.py`, Jacobian `v / (L max(0.5, cos²δ_ff))`) and upgraded `perception_modules/bev_lane_tracker.py` (2D directional top-hat + asphalt-adjacent filter + far-heading preview).
  - Live 45 s Unity 6.7 `OpenTrackBlindBrain` run (`--arena open_track`): `detector_provider="NONE"`, `frames=1220`, `both_lines=97.6%`, `single_line=2.3%`, `no_line=0.0%`, `ftg_runaway=0`, `collisions=0`, `mean_speed=1.989 m/s`, `max_speed=3.126 m/s`, `steer_rms=35.86°/s`, `6/6` filmstrip tiles on asphalt.
- **Optional Compiled C++17 Hybrid Hot-Core (`cpp_core/` & `core/cpp_bridge.py`)**:
  - Implemented zero-steady-state-allocation C++17 `SixStateVehicleEKF`, `FourStateDARELQRController`, and `LidarSafetyShield` with C-ABI (`src/c_api.cpp`), cross-platform `cpp_core/build_native.py` (`ziglang` / `g++` / `clang++`), `CMakeLists.txt`, and `cpp_core/ros2_f1tenth_cpp/` `rclcpp` node skeleton.
  - Verified `< 1e-4` numerical parity vs Python (`tests/test_cpp_core_parity.py`) and 1,000-iter speedups (`benchmarks/cpp_core_speedup.json`): `ekf_predict` `128.64 -> 1.73 µs` (`74.27×`), `dare_lqr_4state` `89.30 -> 4.97 µs` (`17.97×`), `safety_shield_270rays` `579.39 -> 13.37 µs` (`43.33×`). *Note: arena orchestrators currently default to Python while `core/cpp_bridge.py` provides the verified opt-in C++17 bridge.*
- **Governance & Attributions**:
  - Added `OSQP` (Apache-2.0), `TUMFTM/racetrack-database` (LGPL-3.0 + trademark non-affiliation disclaimer), SQP-RTI (Diehl et al. 2002), PL-ICP (Censi 2008), Pose-Graph SLAM (Grisetti et al. 2010), Follow-The-Gap (Sezer & Gokasan 2012), and Disparity Extender (Otterness 2019) to `NOTICE`, `README.md`, and `README.tr.md`.

### Changed
- Wired optional `--arena` flags in `autodrive_direct_bridge.py` (`urban|open_track`), `donkey_online_client.py` (`donkey|urban`), and `ros2_online_race_node.py` (`urban|f1tenth|open_track`), keeping all existing defaults and monkeypatch contracts intact.
- Updated `Dockerfile`, `Dockerfile.autodrive`, `requirements-docker.txt`, `requirements-windows.txt`, and `pyproject.toml` to ship `core/`, `arenas/`, and `osqp>=0.6.7`.
- Updated `.github/workflows/ci.yml` to compile `cpp_core/` natively on Linux (`g++`), expand `py_compile` & Dockerfile lint coverage, and verify `tests/test_cpp_core_parity.py`.

### Fixed
- Fixed GitHub Actions Linux CI runner disk exhaustion (`[Errno 28] No space left on device`) by making optional `ultralytics>=8.3.0` commented out in `requirements.txt`, filtering `ultralytics`/`torch`/`torchvision` in CI, and removing stale `cache: "pip"` + duplicate install steps.
- Fixed license header mismatch in `cpp_core/ros2_f1tenth_cpp/package.xml` (`MIT -> GPL-3.0-only`).
- Fixed `orchestrator.py` `CORE_MODULES` arena paths to point directly to `.py` files (`test_orchestrator_wiring.py`).
- Guarded `test_cpp_core_parity.py` benchmark writes (`tmp_path` by default, `WRITE_CPP_BENCH=1` to update `benchmarks/cpp_core_speedup.json`) and CI-scoped latency bounds in `test_sqp_mpcc.py` / `test_four_state_dare_lqr.py`.

### Verification
- `325/325` non-slow pytest tests passing (`-m "not slow"`), `orchestrator.py doctor` (`47/47` modules OK), `orchestrator.py eval --quick` ideal (`5/5`, `0` col, `bev_white_line 29.60 s / 110.0 A`) & realistic (`5/5`, `0` col, `bev_white_line 32.90 s / 110.0 A`), `ruff` clean, Dockerfile/Compose static lint passing.

## [7.1.0] - 2026-12-28

### Added
- **Receding-Horizon MPCC & 4-Controller Showdown**:
  - Added pure-NumPy receding-horizon MPCC controller (`control_modules/mpcc_controller.py`, CPU `p50 = 1.36 ms`, `p99 = 1.79 ms`, Spielberg Lap 2 `41.36 s`, `0` col).
  - Expanded `scripts/championship_benchmark.py` and `benchmarks/championship_results.json` to a 4-controller showdown (`MAP`, `LQR`, `PP`, `MPCC`).
- **2D PL-ICP & SE(2) Pose-Graph Loop-Closure SLAM**:
  - Added `slam_graph.py` implementing 2D PL-ICP scan matching and SE(2) Gauss-Newton Pose-Graph loop-closure SLAM, wired into `f1tenth_gym_runner.py --icp-slam` (zero-GT noisy-odometry Spielberg: `odom_ate = 5.4477 m -> slam_ate = 0.3250 m`, `-94%` ATE, `loop_closures = 1`, Lap 2 `42.65 s`, `0` col).
- **Live BFMC A* Routing, Multi-Sensor Faults & Pure-LiDAR Web Rival**:
  - Added live BFMC Smart City A* graph routing (`control_modules/city_router.py`), multi-sensor Sim-to-Real fault injection (`sim_to_real_harness.py` camera frame drops/blur and encoder faults), and a 100% pure-LiDAR rival in Three.js Web 3D (`web/index.html`).
- **Replay Renderer & 11-Axis Certification**:
  - Added reusable OpenCV+NumPy MP4 & 3×2 filmstrip race replay renderer (`scripts/race_replay_renderer.py`).
  - Upgraded **11-Axis World-Reference Certification** (`scripts/reference_certification.py` → `benchmarks/reference_certification.json`: `25/25` race episodes, `0` collisions, `12.5 m/s` max speed) and added regression suite `tests/test_phase4_certification_and_replay.py`.

### Changed
- **Adaptive Grip, Frenet Overtake & Strong H2H Rivals**:
  - Wired live `mu_est` online friction adaptation into MAP/LQR controllers, refined dry/wet grip estimation, and upgraded `FrenetOvertakePlanner` with continuous projection, `dt`-scaled slew, and apex intent (Spielberg hidden `μ = 0.65` lap improved `69.38 s -> 61.49 s`, `0` col).
  - Upgraded F1TENTH H2H AI rivals (`f1tenth_gym_runner.py`: speed-adaptive lookahead, `vxs` preview braking, frontal/flank safety, apex-hugging raceline) so strong `0.82×` rivals stay alive across all laps (`rival_crashes = {}`, ego Lap 2 `50.35 s`, `0` col).
- **Web 3D Layout & Packaging**:
  - Polished Three.js Web 3D `1280×800` layout (single-row header, balanced `500/780` split, zero HUD overlaps, 1:10 traffic-facing `DUR` sign, `2.25 m` trigger distance).
  - Added `slam_graph` to `[tool.setuptools] py-modules` in `pyproject.toml`.

### Fixed
- Reverted Copilot PR #1 Frenet rejoin cutoff regression (`-0.25 -> -0.15` in `control_modules/frenet_overtake.py`).
- Tagged `EmbeddedDonkeySimServer` protocol handshake with `"sim_type": "embedded"` (`donkey_online_client.py`) so `DonkeyOnlineRaceClient` auto-selects Ackermann sign for embedded sim (`donkey_tcp_9091 COL: 6 -> 0`) while preserving external Unity steering sign.
- Suppressed close-range clipped traffic-light pole false-positive `pedestrian` detections and added wide-angle U-turn penalty in FTG gap selection (`fusion_and_controller.py`, `core_racing_brain.py`), fixing `bev_white_line_onnx` (`24.1 m / LAPS=0 -> 85.05 m / LAPS=1 / COL=0`) and bringing all 6 realistic `visual_eval_suite.py` environments to `COL=0`.

### Verification
- `291/291` fast pytest tests passing (`-m "not slow"`), Chrome V8 Web JS parity passing, 11-axis certification (`25/25`, `0` col), and 4-track championship benchmark (`0` col).
- Frame-by-frame visual verification across 4 F1TENTH replays, real Unity DonkeyCar (`20 Hz`, `0` hits), real Unity AutoDRIVE (`226 Hz`, `0` col), live Web 3D (`RTX 4060`, `23 FPS`, `0` console/HUD errors), and 6-env realistic `visual_eval_suite`.

## [7.0.1] - 2026-12-27

### Added
- **Hardware Firmware, ROS 2 Package & Open-Source Governance**:
  - Added ESP32 bridge firmware (`hardware/esp32_firmware/rc_bridge_esp32.ino`) with CRC-16/CCITT-FALSE verification, `300 ms` hardware dead-man watchdog, physical E-stop input, and periodic `ENC`/`BAT`/`YAW`/`ESTOP` telemetry TX.
  - Added ROS 2 `ament_python` scaffolding (`package.xml`, `launch/rc_autonomy.launch.py`) plus `/imu`, `/emergency_stop`, and `CameraInfo` (`cv2.undistort`) support in `ros2_online_race_node.py`.
  - Added explicit copyright, copyleft, attribution, and third-party compatibility record (`NOTICE`) alongside verbatim `LICENSE` (GNU GPL-3.0-only).
  - Added `.gitattributes`, `CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff`, `.github/ISSUE_TEMPLATE/`, `.github/PULL_REQUEST_TEMPLATE.md`, and regression suite `tests/test_audit_fixes.py`.

### Fixed
- **GitHub Actions CI Green Across Python 3.10, 3.11 & Tier 2 (`full-verify`)**:
  - Fixed the `python-socketio >= 5.19.1` 6-hour hang at ~81% by passing `always_connect=True` and `to=sid` in `tests/test_autodrive_integration.py` and `visual_eval_suite.py`, and adding `timeout_sec` to `AutoDriveDirectBridge.run()`.
  - Hardened all 3 headless Chrome V8 tests with per-test `--user-data-dir`, Linux CI flags, and `timeout=60`.
  - Added `timeout-minutes` (`25`/`45`), `pytest-timeout>=2.3.0`, `fail-fast: false`, expanded `py_compile` coverage in `.github/workflows/ci.yml`, and CI-scoped timing thresholds (`os.environ.get("CI")`) in `tests/test_renderer_and_trt_perf.py`, `tests/test_slam_mapper.py`, and `tests/test_competition_p0_p1_fixes.py`.
  - Fixed `obstacle_core_realistic` regression in `core_racing_brain.py` (`_step_recovery_fsm`) by keeping the final reverse-clearance pulse when recovery times out with `front_clr <= 1.35`.
- **P0–P3 Safety, Protocol, Web 3D, Docker & Packaging Hardening**:
  - Fixed Web Serial `0xAA 0x55` sync header byte order (`big-endian` wire match with `hardware/esp32_serial.py`), uint16 `sector_mask` clamping, bidirectional RX telemetry parsing, and disconnect `realHardware` reset.
  - Fixed `DynamicSlipEstimator` opposite-sign spinout oversteer classification, `dt=dt_safe` forwarding, `slip_estimator.reset()`, `RaceTrack.get_curvature_ahead()`, `AckermannVehicle` / `OccupancyGridMapper` / `ParticleFilterLocalizer` NaN guards, `BevWhiteLineTracker` width reset & `np.polyfit` uniqueness guard, `scripts/sysid_calibrate.py` Web JSONL/NaN support, and `telemetry_recorder.py` thread-safety & explicit-`None` distance handling.
  - Added `threading.Lock` and graceful safe-stop shutdown commands across `ros2_online_race_node.py`, `autodrive_direct_bridge.py` (with `8 MB` WebSocket frame limit), and `donkey_online_client.py` (plus telemetry-stall watchdog fix).
  - Hardened `run_web.py` (`do_HEAD()` allowlist, `/api/gpu_yolo_infer` CSRF, 30s socket timeout, dataset lock safety, relative stats path), removed hardcoded `/home/taha/ai_env` auto-execs, fixed Docker/Compose/entrypoint traps, pinned `opencv-python-headless<4.12.0` in `requirements-docker.txt`, added `scipy`/`requests`/`pytest-timeout` to manifests, configured `[tool.setuptools]` in `pyproject.toml`, synced `run_windows.bat`/`run_windows.ps1` (14 orchestrator commands), and corrected README CLI flags (`--in`, `--html`, `--max-speed 12.5`).
  - Removed unreferenced `docs/media/screenshot_web3d.png`.

## [7.0.0] - 2026-12-26

### Added
- **World-Reference Pure-Sensor Racing Stack (`12.5 m/s`, `oracle_rival=false`)**:
  - Added Numba `@njit(cache=True)` Augmented-MCL AMCL kernels (`_amcl_score_particles_numba`, `_amcl_estimate_pose_numba`) with NumPy fallback and self-kidnapping guard (`slam_mapper.py`).
  - Added zero-allocation scalar 2×2 DARE `RacelineLQRController` (`control_modules/lqr_mpc.py`) and active yaw/heading-damped `ForzaETHMAPController` v2 (`control_modules/map_controller.py`).
  - Added cached curved-raceline 7-arc `FrenetOvertakePlanner` (`control_modules/frenet_overtake.py`), dual-mode pure-sensor `OnlineFrictionEstimator` (`control_modules/adaptive_friction.py`), and dynamic A* detour planner (`control_modules/city_router.py`).
  - Added automated JSONL vehicle SysID calibration (`scripts/sysid_calibrate.py`) and 7-axis 20-race certification harness (`scripts/reference_certification.py`, `benchmarks/reference_certification.json`), wired into `orchestrator.py` (`reference-cert`, `sysid`).
- **Refreshed 4-Track Championship Benchmarks (`benchmarks/championship_results.json`)**:
  - Certified `12.5 m/s` pure-sensor Lap 2 times with **0 collisions**: Spielberg `35.99 s` (`-9.06 s` vs Gym ref), Monza `43.94 s` (`-11.74 s`), Austin `51.11 s` (`-7.91 s`), Budapest `45.28 s` (`-8.54 s`), plus 2-rival H2H (`Spielberg 45.72 s`, `Monza 48.86 s`), hidden `μ=0.65` low-grip (`69.38 s`), and Sim-to-Real fault stress (`43.41 s`).
  - CPU real-time budget (250 warm iterations): MAP v2 `0.097 ms`, DARE LQR `0.107 ms`, Numba AMCL `0.444 ms`, 2-rival Curved Frenet `0.531 ms` (`p50`).
- **Bilingual Visual GitHub Showcase & Licensing**:
  - Redesigned `README.md` (English) and added `README.tr.md` (Turkish) with 100% real project-rendered assets in `docs/media/` (non-AI hero banner & social preview, live Three.js Web 3D / DonkeyCar / AutoDRIVE demo GIFs, Launcher GUI & BFMC HUD screenshots, benchmark charts, and Spielberg/Monza TUM QP raceline heatmap).
  - Added official GNU General Public License v3.0 (`LICENSE`).

### Fixed
- **Security & Static Analysis Hardening**:
  - Restricted `GITHUB_TOKEN` permissions to `contents: read` at workflow and job levels in `.github/workflows/ci.yml` (CodeQL CWE-275).
  - Fixed duplicate `"map"` dictionary key overwrite in `scripts/multi_map_f1tenth_bench.py` (`"map_controller": map_sum`) and updated `orchestrator.py` summary formatting.
  - Removed unused `s_pred`/`u_pred`/`hermite_pred` dead code in `control_modules/frenet_overtake.py`.
  - Replaced silent `except Exception: pass` blocks in `fusion_and_controller.py`, `core_racing_brain.py`, and `ros2_online_race_node.py` with rate-limited/single-shot warning logs preserving fallback behavior.
  - Added `None` / `UnboundLocalError` runtime safety guards across `fusion_and_controller.py` (`t_steer`, `current_speed`), `run_web.py` (`raw`), and `core_racing_brain.py` (`l_arr`, `l_angles`, `angles`, `ref_angle`).
- **Linux / CPU-Only CI Compatibility**:
  - Added missing `scipy>=1.11.0` dependency to `requirements.txt` and `pyproject.toml`.
  - Fixed CPU-only `ONNXCascadeRunner.preprocess_stage1` parity (`max_diff` `0.5 -> 0.0`) by matching ORT default thread pool and dividing by `np.float32(255.0)`.
  - Added `proc.kill()` fallback after `os.killpg` in POSIX `terminate_process_tree` (`launcher_gui.py`).
  - Fixed optional `numba` `None` fallbacks in `slam_mapper.py`, armed AutoDRIVE WebSocket LiDAR watchdog only after the first telemetry frame (`autodrive_direct_bridge.py`), hardened headless Chrome flags/timeout in `tests/test_competition_compliance.py`, and updated `tests/test_slam_mapper.py`, `tests/test_launcher_gui.py`, `tests/test_renderer_and_trt_perf.py`, `tests/test_reference_stack.py`, and `tests/test_tum_qp_raceline.py` for clean cross-platform CI runs.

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
