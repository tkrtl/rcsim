# ==============================================================================
# Universal Online Autonomous Racing Submission Stack - Dockerfile
# Desteklenen Yarışmalar:
#   1. AutoDRIVE RoboRacer Sim Racing League (ICRA / IROS)
#   2. F1TENTH Gym ROS 2 & Riders.ai
#   3. DonkeyCar Virtual Race League (SDSandbox TCP 9091)
#
# Kanonik modeller (yeniden eğitilmez, üzerine yazılmaz):
#   models/best_detector.onnx  (14 sınıflı ana dedektör, 768x768)
#   models/best_sign_cls.onnx  (10 sınıflı tabela/ışık doğrulayıcı, 128x128)
# ==============================================================================
FROM ros:humble-ros-base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV ROS_DOMAIN_ID=0
ENV RACE_MODE=autodrive
ENV RACE_PHASE=qualification
ENV AUTODRIVE_NS=roboracer_1
ENV USE_SIM_TIME=false
ENV YOLO_MODEL_PATH=/home/autodrive_devkit/models/best_detector.onnx
ENV YOLO_CLS_MODEL_PATH=/home/autodrive_devkit/models/best_sign_cls.onnx
ENV MAX_SPEED_MPS=6.5

# 1. ROS 2 Humble Mesaj Paketleri ve Sistem Bağımlılıkları (Headless OpenCV - X11/OpenGL şişkinliği yok)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-numpy \
    libglib2.0-0 \
    ros-humble-ackermann-msgs \
    ros-humble-sensor-msgs \
    ros-humble-nav-msgs \
    ros-humble-geometry-msgs \
    ros-humble-std-msgs \
    && rm -rf /var/lib/apt/lists/*

# 2. Python Yapay Zeka ve Görüntü İşleme Paketleri (opencv-python-headless)
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir \
    numpy \
    pyyaml \
    opencv-python-headless \
    onnxruntime-gpu \
    pygame-ce \
    python-socketio \
    websocket-client \
    eventlet \
    nvidia-cuda-runtime-cu12 \
    nvidia-cublas-cu12 \
    nvidia-cudnn-cu12 \
    nvidia-cufft-cu12 \
    nvidia-curand-cu12 \
    nvidia-cuda-nvrtc-cu12

# onnxruntime-gpu CUDA 12 kütüphanelerini pip tekerleklerinden yükler
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/nvidia/cublas/lib:/usr/local/lib/python3.10/dist-packages/nvidia/cudnn/lib:/usr/local/lib/python3.10/dist-packages/nvidia/cuda_runtime/lib:/usr/local/lib/python3.10/dist-packages/nvidia/cufft/lib:/usr/local/lib/python3.10/dist-packages/nvidia/curand/lib:/usr/local/lib/python3.10/dist-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH}

# 3. Çalışma Alanı ve Yarışma Dosyaları
# NOT: Hakem kuralları gereği ~/.bashrc içerisine hiçbir başlangıç komutu EKLENMEZ!
WORKDIR /home/autodrive_devkit

# Tekil yapılandırma ve kanonik modeller
COPY config.yaml /home/autodrive_devkit/config.yaml
COPY config.py /home/autodrive_devkit/config.py
COPY models/ /home/autodrive_devkit/models/

# Ortak yarış çekirdeği, füzyon, takip, SLAM, telemetri ve sim-to-real modülleri
COPY core_racing_brain.py /home/autodrive_devkit/core_racing_brain.py
COPY fusion_and_controller.py /home/autodrive_devkit/fusion_and_controller.py
COPY perception_tracker.py /home/autodrive_devkit/perception_tracker.py
COPY sim_to_real_harness.py /home/autodrive_devkit/sim_to_real_harness.py
COPY telemetry_recorder.py /home/autodrive_devkit/telemetry_recorder.py
COPY slam_mapper.py /home/autodrive_devkit/slam_mapper.py
COPY competition_env.py /home/autodrive_devkit/competition_env.py
COPY orchestrator.py /home/autodrive_devkit/orchestrator.py
COPY headless_eval.py /home/autodrive_devkit/headless_eval.py
COPY visual_eval_suite.py /home/autodrive_devkit/visual_eval_suite.py
COPY f1tenth_gym_runner.py /home/autodrive_devkit/f1tenth_gym_runner.py
COPY sim_hud.py /home/autodrive_devkit/sim_hud.py
COPY autodrive_direct_bridge.py /home/autodrive_devkit/autodrive_direct_bridge.py
COPY run_sim_suite.py /home/autodrive_devkit/run_sim_suite.py

# Yerel emülasyon ve self-test için simülatör bileşenleri
COPY asset_generator.py /home/autodrive_devkit/asset_generator.py
COPY track_and_physics.py /home/autodrive_devkit/track_and_physics.py
COPY camera_3d_renderer.py /home/autodrive_devkit/camera_3d_renderer.py
COPY assets/ /home/autodrive_devkit/assets/

# Yarışma adaptörleri, alt modüller ve entrypoint
COPY online_competitions/ /home/autodrive_devkit/online_competitions/
COPY ros2_online_race_node.py /home/autodrive_devkit/ros2_online_race_node.py
COPY donkey_online_client.py /home/autodrive_devkit/donkey_online_client.py
COPY autodrive_devkit.sh /home/autodrive_devkit/autodrive_devkit.sh

RUN chmod +x /home/autodrive_devkit/autodrive_devkit.sh \
             /home/autodrive_devkit/online_competitions/docker/autodrive_devkit.sh \
             /home/autodrive_devkit/core_racing_brain.py \
             /home/autodrive_devkit/ros2_online_race_node.py \
             /home/autodrive_devkit/donkey_online_client.py

# 4. Resmi AutoDRIVE / ROS 2 Entrypoint
ENTRYPOINT ["/home/autodrive_devkit/autodrive_devkit.sh"]
