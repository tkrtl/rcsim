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

# 1. ROS 2 Humble Mesaj Paketleri ve Sistem Bağımlılıkları (Headless OpenCV - opencv-python-headless)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    libglib2.0-0 \
    ros-humble-ackermann-msgs \
    ros-humble-sensor-msgs \
    ros-humble-nav-msgs \
    ros-humble-geometry-msgs \
    ros-humble-std-msgs \
    && rm -rf /var/lib/apt/lists/*

# 2. Python Yapay Zeka ve Görüntü İşleme Paketleri (opencv-python-headless, pinned numpy<2.0)
WORKDIR /home/autodrive_devkit
COPY requirements-docker.txt /home/autodrive_devkit/requirements-docker.txt
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir -r /home/autodrive_devkit/requirements-docker.txt && \
    python3 -c "import glob, os, site; dirs=[]; [dirs.extend(glob.glob(os.path.join(p, 'nvidia', '*', 'lib'))) for p in site.getsitepackages()]; open('/etc/ld.so.conf.d/nvidia-pip.conf', 'w').write('\n'.join(d for d in sorted(set(dirs)) if os.path.isdir(d)) + '\n')" && \
    ldconfig

# Guarded LD_LIBRARY_PATH (dynamic NVIDIA wheel paths also discovered via ldconfig & entrypoint)
ENV LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# 3. Çalışma Alanı ve Yarışma Dosyaları
# NOT: Hakem kuralları gereği ~/.bashrc içerisine hiçbir başlangıç komutu EKLENMEZ!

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
COPY control_modules/ /home/autodrive_devkit/control_modules/
COPY core/ /home/autodrive_devkit/core/
COPY arenas/ /home/autodrive_devkit/arenas/
COPY hardware/ /home/autodrive_devkit/hardware/
COPY perception_modules/ /home/autodrive_devkit/perception_modules/
COPY scripts/ /home/autodrive_devkit/scripts/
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
             /home/autodrive_devkit/donkey_online_client.py && \
    (id -u autodrive >/dev/null 2>&1 || useradd -m -s /bin/bash autodrive) && \
    chown -R autodrive:autodrive /home/autodrive_devkit

USER autodrive

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python3 -c "import numpy, cv2, onnxruntime; assert int(numpy.__version__.split('.')[0]) < 2" || exit 1

# 4. Resmi AutoDRIVE / ROS 2 Entrypoint
ENTRYPOINT ["/home/autodrive_devkit/autodrive_devkit.sh"]
