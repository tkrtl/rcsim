# Fiziksel 1:10 Araç Açılış ve Devreye Alma Rehberi (`v8.3.0` Software Freeze)

> Bu rehber, yazılım tarafı **`v8.3.0`** olarak dondurulduktan sonra fiziksel 1:10 şasi (Jetson Orin / BAP bütçesi) eline geçtiğinde, koda gömülmeden doğrudan ilk pist sürüşüne çıkabilmen için tek sayfalık kontrol listesidir.

---

## 1. Donanım ve Sistem Ön Kontrolü
- **Bilgisayar:** NVIDIA Jetson Orin Nano / NX — Ubuntu 22.04 LTS + **ROS 2 Humble**
- **Sensörler:**
  - 2D LiDAR → `/scan` (`sensor_msgs/msg/LaserScan`, ~270° FOV, 10–40 Hz)
  - IMU → `/imu` (`sensor_msgs/msg/Imu`, jiroskop `angular_velocity.z`)
  - Odometri / VESC hız → `/odom` (`nav_msgs/msg/Odometry`)
- **Sürüş / Eyleyici:** VESC (`/drive` → `ackermann_msgs/msg/AckermannDriveStamped`) veya ESP32 seri köprü (`hardware/esp32_serial.py`, 16 bayt CRC-16/CCITT-FALSE).
- **Güvenlik:** Donanımsal acil durdurma (RF kill-switch / RC kumanda override) **her zaman** ilk testten önce aktif ve denenmiş olmalı.

```bash
# Jetson üzerinde ROS 2 paket bağımlılıkları
sudo apt-get update && sudo apt-get install -y \
  ros-humble-ackermann-msgs python3-colcon-common-extensions
```

---

## 2. ESP32 Seri Bağlantı & Güvenli Duruş Testi (Tekerlekler Havada!)
```bash
# Aracı sehpanın üstüne al, tekerlekler yere değmesin
python3 - <<'PY'
from hardware.esp32_serial import ESP32SerialBridge
br = ESP32SerialBridge(port="/dev/ttyUSB0", baudrate=115200)
br.send_command(steer_norm=0.0, throttle_norm=0.0, brake_norm=1.0)
print("ESP32 CRC-16 acil durus paketi gonderildi.")
br.close()
PY
```
- Direksiyon merkezleme (`0.0`), tam sol (`+1.0`), tam sağ (`-1.0`) ve acil fren komutlarının doğru yönde tepki verdiğini doğrula.

---

## 3. İlk Güvenli Pist Sürüşü (`3.0–4.0 m/s`) ve Telemetri Kaydı
İlk gün hedefi hız değil, **temiz veri toplamak**:
```bash
# Python ROS 2 düğümü ile güvenli keşif sürüşü + JSONL kayıt
python3 ros2_online_race_node.py \
  --platform f1tenth \
  --race-phase explore \
  --max-speed 3.5 \
  --record-telemetry logs/hw_sysid.jsonl
```
- En az **2–3 temiz tur** (düzlük + hızlanma + frenleme + sağ/sol virajlar) kaydet.
- Düşük hızda duvarlardan ani sapma veya aşırı titreşim varsa `arenas/f1tenth/vehicle_params.yaml` içinde `servo_latency_sec` ve `max_steer_rate_rad_s` değerlerini kontrol et.

---

## 4. Gerçek Araç SysID Kalibrasyonu
Simülasyon varsayılanlarını gerçek lastik/zemin/motor değerlerinle değiştir:
```bash
python3 scripts/sysid_calibrate.py \
  --input logs/hw_sysid.jsonl \
  --output logs/hw_sysid_fit.json
```
Çıktıdaki değerleri [arenas/f1tenth/vehicle_params.yaml](file:///arenas/f1tenth/vehicle_params.yaml) içine geçir:
- `mu_nom` (gerçek zemin–lastik tutuş katsayısı)
- `C_Sf`, `C_Sr` (ön/arka viraj rijitliği)
- `a_max_mps2`, `a_brake_mps2` (gerçek motor/fren ivmesi)
- `esc_lag_sec`, `servo_latency_sec` (eyleyici gecikmeleri)

> Kalibrasyondan sonra hızı kademeli artır: `3.5 m/s → 5.0 m/s → 6.5 m/s → 8.5 m/s → 10+ m/s`.

---

## 5. Jetson'da %100 Saf-C++17 ROS 2 Düğümünü Derleme ve Çalıştırma
```bash
source /opt/ros/humble/setup.bash
colcon build --paths cpp_core/ros2_f1tenth_cpp --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash

# Faz 1: Haritasız keşif (AMCL yoksa otomatik PL-ICP + SafetyShield + CBF)
ros2 run rcsim_f1tenth_cpp f1tenth_race_node

# Faz 2: Optimize yarış çizgisi ile yarış (Riccati Box-iLQR 7-durum Pacejka SQP-MPCC + CBF)
ros2 run rcsim_f1tenth_cpp f1tenth_race_node \
  --ros-args -p raceline_csv:=/path/to/optimized_raceline.csv
```

> `cpp_core/ros2_f1tenth_cpp/` her push'ta GitHub Actions `ros2-cpp-build` job'ı tarafından gerçek `ros:humble-ros-base` container'ında otomatik derlenip doğrulanır.

---

## 6. Yarış Günü Kontrol Listesi
- [ ] Pil voltajı tam, VESC termal/akım limitleri ayarlı.
- [ ] RF kill-switch / RC override test edildi.
- [ ] `/scan`, `/imu`, `/odom` frekansları `ros2 topic hz` ile doğrulandı.
- [ ] `vehicle_params.yaml` güncel `SysID` çıktısını içeriyor.
- [ ] **1. Tur:** Güvenli keşif + harita kaydı (`EXPLORATION`).
- [ ] **2. Tur+:** Optimize çizgi + canlı `μ̂` tutuş adaptasyonu + QP CBF güvenlik filtresi (`RACING`).
- [ ] Pist yüzeyi tozlu/ıslaksa ilk tur sonunda kestirilen `μ̂` değerini logdan doğrula.
