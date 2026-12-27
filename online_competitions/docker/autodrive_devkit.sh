#!/usr/bin/env bash
# ==============================================================================
# AUTODRIVE SIM RACING LEAGUE (ICRA / IROS) - DOCKER & DEVKIT ENTRYPOINT SCRIPT
# ==============================================================================
# IMPORTANT COMPETITION RULE COMPLIANCE:
#   AutoDRIVE competition rules strictly prohibit putting node launch commands
#   inside `~/.bashrc`. All ROS 2 workspace sourcing and autonomous driver node
#   startup commands MUST live inside this `autodrive_devkit.sh` entrypoint.
# ==============================================================================

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONLINE_COMP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${ONLINE_COMP_DIR}/.." && pwd)"

# 1. Source ROS 2 Humble base installation if available inside container/host
if [ -f "/opt/ros/humble/setup.bash" ]; then
    # shellcheck disable=SC1091
    source "/opt/ros/humble/setup.bash"
elif [ -f "/opt/ros/foxy/setup.bash" ]; then
    # shellcheck disable=SC1091
    source "/opt/ros/foxy/setup.bash"
fi

# 2. Source AutoDRIVE Devkit workspace overlay if present
if [ -f "/home/autodrive_devkit/install/setup.bash" ]; then
    # shellcheck disable=SC1091
    source "/home/autodrive_devkit/install/setup.bash"
elif [ -f "${PROJECT_ROOT}/install/setup.bash" ]; then
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/install/setup.bash"
fi

# 3. Select Python interpreter (prefer active virtualenv if set, else system python3)
if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
    PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

NVIDIA_LIBS="$("${PYTHON_BIN}" -c "import glob, os, site; dirs=[]; [dirs.extend(glob.glob(os.path.join(p, 'nvidia', '*', 'lib'))) for p in (site.getsitepackages() if hasattr(site, 'getsitepackages') else [])]; print(':'.join(d for d in sorted(set(dirs)) if os.path.isdir(d)))" 2>/dev/null || true)"
if [ -n "${NVIDIA_LIBS}" ]; then
    export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

export PYTHONPATH="${PROJECT_ROOT}:${ONLINE_COMP_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

RACE_PHASE="${RACE_PHASE:-qualification}"
AUTODRIVE_NS="${AUTODRIVE_NS:-roboracer_1}"
USE_SIM_TIME="${USE_SIM_TIME:-false}"
SIM_TIME_FLAG=""
if [ "${USE_SIM_TIME}" = "true" ] || [ "${USE_SIM_TIME}" = "1" ]; then
    SIM_TIME_FLAG="--use-sim-time"
fi

DETECTOR_PATH="${YOLO_MODEL_PATH:-${PROJECT_ROOT}/models/best_detector.onnx}"
CLASSIFIER_PATH="${YOLO_CLS_MODEL_PATH:-${PROJECT_ROOT}/models/best_sign_cls.onnx}"

echo "=============================================================================="
echo " [AutoDRIVE Devkit Entrypoint] Starting Autonomous RoboRacer Driver"
echo " Project Root : ${PROJECT_ROOT}"
echo " Python Bin   : ${PYTHON_BIN}"
echo " Race Phase   : ${RACE_PHASE}"
echo " AutoDRIVE NS : ${AUTODRIVE_NS}"
echo " use_sim_time : ${USE_SIM_TIME}"
echo " Detector     : ${DETECTOR_PATH}"
echo " Sign Cls     : ${CLASSIFIER_PATH}"
echo "=============================================================================="

# Optional ROS 2 bridge bringup if running inside the official AutoDRIVE container
BRIDGE_PID=""
if [ "${AUTODRIVE_LAUNCH_BRIDGE:-0}" = "1" ] && command -v ros2 >/dev/null 2>&1; then
    echo "[AutoDRIVE Devkit] Launching ros2 autodrive_roboracer bringup in background..."
    ros2 launch autodrive_roboracer bringup_headless.launch.py &
    BRIDGE_PID=$!
    trap 'kill "${BRIDGE_PID}" 2>/dev/null || true' EXIT INT TERM
    sleep 2
fi

# 4. Launch the AutoDRIVE RoboRacer ROS 2 node
if [ -n "${BRIDGE_PID}" ]; then
    "${PYTHON_BIN}" "${ONLINE_COMP_DIR}/autodrive_roboracer_node.py" \
        --detector "${DETECTOR_PATH}" \
        --classifier "${CLASSIFIER_PATH}" \
        --race-phase "${RACE_PHASE}" \
        --autodrive-ns "${AUTODRIVE_NS}" \
        ${SIM_TIME_FLAG} \
        "$@"
    NODE_RC=$?
    exit "${NODE_RC}"
else
    exec "${PYTHON_BIN}" "${ONLINE_COMP_DIR}/autodrive_roboracer_node.py" \
        --detector "${DETECTOR_PATH}" \
        --classifier "${CLASSIFIER_PATH}" \
        --race-phase "${RACE_PHASE}" \
        --autodrive-ns "${AUTODRIVE_NS}" \
        ${SIM_TIME_FLAG} \
        "$@"
fi
