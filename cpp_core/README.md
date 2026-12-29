# `cpp_core/` — Compiled C++17 Hybrid Hot-Core

High-frequency, zero-steady-state-allocation C++17 implementations of the three
hot-path robotics modules, exposed via a clean C-ABI shared library (`rcsim_core`)
and wrapped in Python via `core/cpp_bridge.py`:

| Module | Source | Role |
|---|---|---|
| `SixStateVehicleEKF` | `src/ekf_6state.cpp` | 6-state blended kinematic-dynamic bicycle EKF, exact 2×2 implicit `(vy, r)` Jacobian, Joseph-form covariance update, Chi-square + progressive variance fault isolation, ZSMU, midpoint SE(2) LiDAR deskew |
| `FourStateDARELQRController` | `src/dare_lqr_4state.cpp` | Single-Ackermann `v / (L * max(0.5, cos^2(delta_ff)))` 4-state online DARE-LQR with far-heading preview speed cap |
| `LidarSafetyShield` | `src/safety_shield.cpp` | Pure-C++ median+MA filter, read-only disparity extender, FTG gap steering, curved-corridor TTC brake, friction-circle speed cap, recovery FSM |
| C-ABI | `src/c_api.cpp` | Portable `extern "C"` bridge consumed by `ctypes` in `core/cpp_bridge.py` |
| ROS 2 Node | `ros2_f1tenth_cpp/` | Native `rclcpp` F1TENTH racing node (`/scan`, `/odom`, `/imu` → `/drive`) |

## Build (Windows / Linux / macOS — Zero External Visual Studio Needed)

```bash
python cpp_core/build_native.py
```

Uses `ziglang c++ -O3 -std=c++17 -Wall -Wextra -Werror -shared` to emit
`cpp_core/build/rcsim_core.dll` (or `.so` / `.dylib`). A standard `CMakeLists.txt`
is also provided for Linux/ROS 2 Docker builds.

## Parity & Speedup Verification

```bash
python -m pytest tests/test_cpp_core_parity.py -v
```

Measured numbers are saved to `benchmarks/cpp_core_speedup.json`.
