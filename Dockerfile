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
ENV YOLO_MODEL_PATH=/home/autodrive_devkit/models/best_detector.onnx
ENV YOLO_CLS_MODEL_PATH=/home/autodrive_devkit/models/best_sign_cls.onnx
ENV MAX_SPEED_MPS=6.5

# 1. ROS 2 Humble Mesaj Paketleri ve Sistem Bağımlılıkları
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-numpy \
    libgl1 \
    libglib2.0-0 \
    ros-humble-ackermann-msgs \
    ros-humble-sensor-msgs \
    ros-humble-nav-msgs \
    ros-humble-geometry-msgs \
    ros-humble-std-msgs \
    && rm -rf /var/lib/apt/lists/*

# 2. Python Yapay Zeka ve Görüntü İşleme Paketleri
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir \
    numpy \
    pyyaml \
    opencv-python-headless \
    onnxruntime-gpu \
    ultralytics

# 3. Çalışma Alanı ve Yarışma Dosyaları
# NOT: Hakem kuralları gereği ~/.bashrc içerisine hiçbir başlangıç komutu EKLENMEZ!
WORKDIR /home/autodrive_devkit

# Tekil yapılandırma ve kanonik modeller
COPY config.yaml /home/autodrive_devkit/config.yaml
COPY config.py /home/autodrive_devkit/config.py
COPY models/ /home/autodrive_devkit/models/

# Ortak yarış çekirdeği + füzyon + takip/asenkron çıkarım
COPY core_racing_brain.py /home/autodrive_devkit/core_racing_brain.py
COPY fusion_and_controller.py /home/autodrive_devkit/fusion_and_controller.py
COPY perception_tracker.py /home/autodrive_devkit/perception_tracker.py

# Yerel emülasyon ve self-test için simülatör bileşenleri
COPY asset_generator.py /home/autodrive_devkit/asset_generator.py
COPY track_and_physics.py /home/autodrive_devkit/track_and_physics.py
COPY camera_3d_renderer.py /home/autodrive_devkit/camera_3d_renderer.py
COPY assets/ /home/autodrive_devkit/assets/

# Yarışma adaptörleri ve entrypoint
COPY ros2_online_race_node.py /home/autodrive_devkit/ros2_online_race_node.py
COPY donkey_online_client.py /home/autodrive_devkit/donkey_online_client.py
COPY autodrive_devkit.sh /home/autodrive_devkit/autodrive_devkit.sh

RUN chmod +x /home/autodrive_devkit/autodrive_devkit.sh \
             /home/autodrive_devkit/core_racing_brain.py \
             /home/autodrive_devkit/ros2_online_race_node.py \
             /home/autodrive_devkit/donkey_online_client.py

# 4. Resmi AutoDRIVE / ROS 2 Entrypoint
ENTRYPOINT ["/home/autodrive_devkit/autodrive_devkit.sh"]
