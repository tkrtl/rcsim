#!/usr/bin/env bash
# ==============================================================================
# Universal Online Autonomous Racing Submission Stack - Entrypoint Script
# Dosya: autodrive_devkit.sh
#
# RESMİ AUTODRIVE SIM RACING LEAGUE (ICRA / IROS) HAKEM KURALI UYUMLU:
# - Başlangıç komutları KESİNLİKLE ~/.bashrc içerisine yazılmaz (hakemler
#   konteyner içinde ek bash terminali açtığında düğümler ikinci kez başlamaz).
# - Tüm ROS 2 ortam kurulumları (source /opt/ros/humble/setup.bash, install/setup.bash),
#   ROS_DOMAIN_ID ve düğüm başlatma işlemleri yalnızca bu entrypoint betiğinde yapılır.
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# 1. ROS 2 Humble Kurulumunu Yükle (Mevcutsa)
if [ -f "/opt/ros/humble/setup.bash" ]; then
    # shellcheck disable=SC1091
    source "/opt/ros/humble/setup.bash"
fi

# 2. Yerel Colcon Çalışma Alanı Kurulumunu Yükle (Mevcutsa)
if [ -f "${SCRIPT_DIR}/install/setup.bash" ]; then
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/install/setup.bash"
elif [ -f "/home/autodrive_devkit/install/setup.bash" ]; then
    # shellcheck disable=SC1091
    source "/home/autodrive_devkit/install/setup.bash"
fi

# 3. ROS 2 Haberleşme Ortam Değişkenleri
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export PYTHONUNBUFFERED=1

# 4. Yarışma Modu ve Parametreler
RACE_MODE="${RACE_MODE:-autodrive}"
YOLO_MODEL_PATH="${YOLO_MODEL_PATH:-models/best_detector.onnx}"
YOLO_CLS_MODEL_PATH="${YOLO_CLS_MODEL_PATH:-models/best_sign_cls.onnx}"
MAX_SPEED_MPS="${MAX_SPEED_MPS:-6.5}"
DONKEY_SIM_HOST="${DONKEY_SIM_HOST:-127.0.0.1}"
DONKEY_SIM_PORT="${DONKEY_SIM_PORT:-9091}"
DONKEY_RACER_NAME="${DONKEY_RACER_NAME:-TR_Autonomous_YOLO11n}"

# Komut satırından --mode argümanı verildiyse yakala
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            RACE_MODE="$2"
            shift 2
            ;;
        --model)
            YOLO_MODEL_PATH="$2"
            shift 2
            ;;
        --classifier)
            YOLO_CLS_MODEL_PATH="$2"
            shift 2
            ;;
        --max-speed)
            MAX_SPEED_MPS="$2"
            shift 2
            ;;
        --host)
            DONKEY_SIM_HOST="$2"
            shift 2
            ;;
        --port)
            DONKEY_SIM_PORT="$2"
            shift 2
            ;;
        --scene)
            DONKEY_SCENE_NAME="$2"
            shift 2
            ;;
        --self-test)
            SELF_TEST_FLAG="--self-test"
            shift 1
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift 1
            ;;
    esac
done

# Python Yorumlayıcı Seçimi (Yerel GPU ai_env varsa öncelik ver, yoksa konteyner python3)
if [ -x "/home/taha/ai_env/bin/python" ]; then
    PYTHON_BIN="/home/taha/ai_env/bin/python"
else
    PYTHON_BIN="python3"
fi

echo "======================================================================"
echo " UNIVERSAL ONLINE AUTONOMOUS RACING SUBMISSION STACK"
echo "----------------------------------------------------------------------"
echo " Aktif Yarışma Modu : ${RACE_MODE}"
echo " 1. Kademe Dedektör : ${YOLO_MODEL_PATH}"
echo " 2. Kademe Siniflandirici: ${YOLO_CLS_MODEL_PATH}"
echo " Maksimum Hedef Hız : ${MAX_SPEED_MPS} m/s"
echo " ROS_DOMAIN_ID      : ${ROS_DOMAIN_ID}"
echo "======================================================================"

if [ "${RACE_MODE}" = "donkey" ] || [ "${RACE_MODE}" = "donkeycar" ]; then
    exec "${PYTHON_BIN}" "${SCRIPT_DIR}/donkey_online_client.py" \
        --host "${DONKEY_SIM_HOST}" \
        --port "${DONKEY_SIM_PORT}" \
        --car-name "${DONKEY_RACER_NAME}" \
        --scene "${DONKEY_SCENE_NAME:-roboracingleague_1}" \
        --model "${YOLO_MODEL_PATH}" \
        --classifier "${YOLO_CLS_MODEL_PATH}" \
        ${SELF_TEST_FLAG} "${EXTRA_ARGS[@]}"
else
    exec "${PYTHON_BIN}" "${SCRIPT_DIR}/ros2_online_race_node.py" \
        --mode "${RACE_MODE}" \
        --model "${YOLO_MODEL_PATH}" \
        --classifier "${YOLO_CLS_MODEL_PATH}" \
        --max-speed "${MAX_SPEED_MPS}" \
        ${SELF_TEST_FLAG} "${EXTRA_ARGS[@]}"
fi
