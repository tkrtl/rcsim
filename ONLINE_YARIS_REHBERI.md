# Universal Online Autonomous Racing Submission Stack - Yarışma Rehberi

Bu proje; Colab'da eğitilmiş kanonik **14 sınıflı YOLO dedektörü**
(`models/best_detector.onnx`) ve **10 sınıflı tabela/ışık sınıflandırıcısını**
(`models/best_sign_cls.onnx`), Kamera + 2B LiDAR füzyonunu ve Follow-The-Gap
kontrolcüsünü üç resmi sanal yarışma platformunda çalıştırır.

## Mimari ve Dosya Yapısı

| Dosya | Açıklama |
| :--- | :--- |
| `models/best_detector.onnx` | 14 sınıflı ana dedektör (768x768), yeniden eğitilmez |
| `models/best_sign_cls.onnx` | 10 sınıflı tabela/ışık doğrulayıcı (128x128), yeniden eğitilmez |
| `config.yaml` / `config.py` | Model yolları, kamera, araç, LiDAR, hız, takip ve semantik eşikler |
| `core_racing_brain.py` | Ortak yarış çekirdeği: cascade YOLO, async çıkarım, temporal tracking, FTG, TTC |
| `perception_tracker.py` | `TemporalDetectionTracker` + `AsyncInferenceWorker` |
| `fusion_and_controller.py` | Kamera-LiDAR füzyonu, durum makinesi, 16 baytlık ESP32 UART |
| `ros2_online_race_node.py` | AutoDRIVE ve F1TENTH ROS 2 düğümü (`cv_bridge` gerektirmez) |
| `donkey_online_client.py` | DonkeyCar TCP 9091 istemcisi + dahili 3B sim sunucusu |
| `autodrive_direct_bridge.py` | AutoDRIVE Unity Socket.IO 4567 doğrudan köprüsü (ROS 2'siz) |
| `sim_hud.py` | Ortak OpenCV HUD: YOLO kutuları, BEV şerit, LiDAR koridor, mod, FPS |
| `run_sim_suite.py` | DonkeyCar/AutoDRIVE canlı test ve 100 karelik protokol benchmark'ı |
| `scripts/setup_autodrive.py` | AutoDRIVE Docker imajı / Unity binary kurulum ve Port 4567 doğrulaması |
| `autodrive_devkit.sh` | `~/.bashrc` dosyasına dokunmayan Docker entrypoint |
| `headless_eval.py` | Tur süresi / en iyi tur / çarpışma raporu |
| `tests/` | CRC, füzyon, FTG, semantik, takipçi, protokol ve headless testleri |

## 1. Docker İmajını Derleme ve Yükleme

```bash
# Kanonik modellerin yerinde olduğunu doğrulayın
ls -lh models/

docker build -t <dockerhub_kullanici_adiniz>/roboracer_submission:latest .
docker login
docker push <dockerhub_kullanici_adiniz>/roboracer_submission:latest
```

Dockerfile `models/`, `config.yaml`, `config.py`, `perception_tracker.py`,
`fusion_and_controller.py`, `core_racing_brain.py`, `slam_mapper.py`,
`competition_env.py`, `orchestrator.py`, `f1tenth_gym_runner.py`,
`telemetry_recorder.py`, `sim_to_real_harness.py`, `sim_hud.py`,
`autodrive_direct_bridge.py`, `run_sim_suite.py`, `control_modules/`,
`hardware/`, `perception_modules/`, `scripts/` ve `assets/` dizinlerini imaja kopyalar.
`YOLO_MODEL_PATH` ve `YOLO_CLS_MODEL_PATH` kanonik yolları gösterir.

GPU kullanımı için `nvidia-container-toolkit` gerekir. İmaj CUDA 12 pip
kütüphanelerini (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`, ...) içerir:

```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
# Arch Linux: sudo pacman -S nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker

docker run --rm -it --gpus all --net=host --ipc=host \
  <dockerhub_kullanici_adiniz>/roboracer_submission:latest
```

Konteyner içi doğrulama: `--mode autodrive --self-test` CUDAExecutionProvider
ile ~5 ms çıkarım gecikmesi raporlar.

## 2. MOD 1: AutoDRIVE RoboRacer Sim Racing League

### ROS 2 Konuları

- Subscribe: `/autodrive/roboracer_1/lidar`, `/autodrive/roboracer_1/front_camera`,
  `/autodrive/roboracer_1/imu`, `/autodrive/roboracer_1/ips`, `/autodrive/roboracer_1/speed`
- Publish: `/autodrive/roboracer_1/steering_command`, `/autodrive/roboracer_1/throttle_command`

### Çalıştırma

```bash
docker compose up autodrive_agent

docker run --rm -it --net=host --ipc=host \
  -e RACE_MODE=autodrive \
  -e ROS_DOMAIN_ID=0 \
  <dockerhub_kullanici_adiniz>/roboracer_submission:latest

./autodrive_devkit.sh --mode autodrive \
  --model models/best_detector.onnx \
  --classifier models/best_sign_cls.onnx \
  --max-speed 6.5
```

`autodrive_devkit.sh` başlangıç komutlarını `~/.bashrc` içine yazmaz; hakemler
ikinci bir terminal açtığında düğümler tekrar başlamaz.

### Doğrudan WebSocket / Socket.IO 4567 Köprüsü (ROS 2'siz, Windows 11 Native)

Resmi **AutoDRIVE RoboRacer 2026-IROS Unity** çalıştırılabilir dosyası Python'a `ws://127.0.0.1:4567/socket.io/?EIO=3&transport=websocket` üzerinden bağlanır ve `"Bridge"` olayında `"V1 Front Camera Image"` (Base64), `"V1 LIDAR Range Array"` (Base64 + GZIP 1080 ışın) ve `"V1 Linear Velocity"` gönderir.

```powershell
# 1. Üç resmi Windows simülatörünü (DonkeySimWin + AutoDRIVE Practice + F1TENTH Gym) tek komutla kurun
.\run_windows.ps1 install-sims --all

# 2. Resmi AutoDRIVE 2026-IROS Unity + Port 4567 WebSocket sunucusunu + HUD'ı başlatın
.\run_windows.ps1 autodrive-live
# veya doğrudan:
.\.venv\Scripts\python.exe autodrive_direct_bridge.py --mode server --launch-sim --show-hud
```

## 3. MOD 2: F1TENTH Gym (Native Windows & ROS 2)

```powershell
# Native Windows F1TENTH Gym (Spielberg, Monza, Austin, Budapest + Pure Pursuit AI Rakip)
.\run_windows.ps1 f1tenth-live --map Spielberg --rivals 1
```

Linux/Docker ROS 2 Modu:
- Subscribe: `/scan`, `/ego_racecar/odom`, `/opp_racecar/odom` veya `/opp_odom`
- Publish: `/drive` (`ackermann_msgs/msg/AckermannDriveStamped`)

```bash
docker compose up f1tenth_agent

./autodrive_devkit.sh --mode f1tenth \
  --model models/best_detector.onnx \
  --classifier models/best_sign_cls.onnx \
  --max-speed 7.5
```

## 4. MOD 3: DonkeyCar Virtual Race League (TCP 9091)

```powershell
# Resmi DonkeySimWin v25.10.06 Unity 3B simülatörü otomatik başlatıp yarışma
.\run_windows.ps1 donkey-live --scene roboracingleague_1

# Uzak online yarışma sunucusuna bağlanma (DIY Robocars / trainmydonkey.com vb.)
.\.venv\Scripts\python.exe donkey_online_client.py --host <YARIS_SUNUCU_IP> --port 9091 --steering-sign unity --show-hud
```

## 5. Hızlı Doğrulama

```bash
# Çekirdek: cascade YOLO + async + tracking + FTG + TTC
python core_racing_brain.py

# ROS 2 düğümü self-test
./autodrive_devkit.sh --mode autodrive --self-test
./autodrive_devkit.sh --mode f1tenth --self-test

# DonkeyCar mock TCP sunucusu ile uçtan uca test
./autodrive_devkit.sh --mode donkeycar --self-test

# Protokol / FPS / gecikme benchmark'ı (100 kare)
python run_sim_suite.py --sim benchmark --frames 100

# Birim testleri ve headless tur değerlendirmesi
python -m pytest -q
python headless_eval.py --seconds 30 --verbose
```

## 6. Yapılandırma Notları

- Tüm eşikler `config.yaml` içindedir; kodda sabit model yolu yoktur.
- `RC_SIM_CONFIG` ile alternatif config dosyası verilebilir.
- Kanonik modeller hiçbir script tarafından yeniden eğitilmez veya üzerine yazılmaz.
- Asenkron çıkarım `perception.async_inference`, temporal tracking
  `perception.tracking.enabled` ile kapatılabilir.
- TTC fren eşiği `control.ttc_brake_sec` (varsayılan 0.28 s).
