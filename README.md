# 1:10 Ölçekli Otonom RC Araç Yarış ve Sensör Füzyonu Simülatörü

Bu proje; Colab'da 27.000+ görüntüyle eğitilmiş **iki kademeli (cascade) YOLO11**
modellerini, araç üstü **Intel RealSense D435i** kamera perspektifini ve **270° 2B LiDAR**
sensörünü gerçek zamanlı olarak birleştiren modüler bir otonom yarış/sensör füzyonu
test ortamıdır.

## Kanonik Modeller (yeniden eğitilmez, üzerine yazılmaz)

| Dosya | Görev | Girdi | Sınıf |
| :--- | :--- | :--- | :--- |
| `models/best_detector.onnx` | 1. kademe ana dedektör | 768x768 | 14 |
| `models/best_sign_cls.onnx` | 2. kademe tabela/ışık doğrulayıcı | 128x128 | 10 |

Tüm modüller bu iki dosyayı `config.yaml` üzerinden okur. Eski `weights/`, `best.onnx`,
`best.pt`, `yolo11s_best.onnx` ve `yolo11n_.onnx` kopyaları kaldırılmıştır.

### 14 sınıflı ana dedektör

`0: rc_car`, `1: box_obstacle`, `2: traffic_cone`, `3: pedestrian`,
`4: sign_stop`, `5: sign_crosswalk`, `6: sign_parking`, `7: sign_priority`,
`8: sign_highway_entry`, `9: sign_highway_exit`, `10: sign_no_entry`,
`11: traffic_light`, `12: road_line_marking`, `13: zebra_crossing`

2. kademe sınıflandırıcı trafik ışığını `light_red` (14), `light_yellow` (15) ve
`light_green` (16) olarak çözer.

## Öne Çıkan Özellikler

- **Asenkron çıkarım:** YOLO ayrı bir iş parçacığında çalışır; LiDAR + FTG + kontrol
  döngüsü çıkarım gecikmesini beklemez (`perception.async_inference`).
- **Zamansal tespit takibi:** IoU eşleştirme, çoklu-kare onayı, sınıf oylaması ve
  bbox/mesafe EMA ile tek karelik tabela/ışık titremesi filtrelenir
  (`perception.tracking`).
- **Kamera + LiDAR açısal füzyonu:** Sınırlayıcı kutusundan yatay açı aralığı
  hesaplanır, LiDAR sektöründen milimetrik mesafe çıkarılır.
- **Follow-The-Gap + Disparity Extender + Safety Bubble:** Haritasız, ezberlemesiz
  engelden kaçınma; ileri yön önceliği ve koridor merkezleme.
- **Semantik durum makinesi:** DUR 3 sn + 5 sn cooldown, yaya/kırmızı ışık acil duruş,
  yaya geçidi %40 hız, otoyol giriş/çıkış hız limiti, geçiş üstünlüğü, park ve girilmez.
- **TTC acil fren:** Yönelinen koridorda `TTC < 0.28 s` ve mesafe `< 0.80 m` ise fren.
- **16 baytlık ESP32 UART paketi:** CRC-16/CCITT-FALSE ve 16 sektörlük açık koridor maskesi.
- **Headless değerlendirme:** Tur süresi, en iyi tur, ortalama hız ve bariyer çarpışması.
- **Testler:** `pytest` ile CRC, füzyon, FTG, semantik kurallar, takipçi, asenkron
  çıkarım ve headless tur testleri.

## Kurulum

```bash
python3 -m venv ~/ai_env
source ~/ai_env/bin/activate
pip install -r requirements.txt
```

GPU'lu sistemlerde `onnxruntime-gpu`, CPU'da `onnxruntime` yeterlidir. CUDA/cuDNN
kütüphaneleri sanal ortamda yoksa `core_racing_brain.py` bunları sessizce atlar.

## Çalıştırma

```bash
# Pygame + OpenCV dashboard (kanonik model config'ten okunur)
python main.py

# Farklı model / güven eşiği
python main.py --model models/best_detector.onnx --conf 0.40

# Gerçek ESP32 UART çıkışı
python main.py --serial-port /dev/ttyUSB0

# Three.js WebGL test ortamı
python run_web.py
# http://localhost:8080/web/
```

## Yapılandırma

Tekil yapılandırma `config.yaml` dosyasıdır; `config.py` bunu `RC_SIM_CONFIG`
ortam değişkeniyle farklı bir yoldan da okuyabilir. Model yolları, kamera intrinsics,
araç geometrisi, LiDAR, hız limitleri, asenkron çıkarım, takip ve semantik eşikler
burada tutulur. Kodda sabit model yolu veya sihirli eşik yoktur.

## Docker ve Online Yarışlar

```bash
docker compose up autodrive_agent
docker compose up f1tenth_agent
DONKEY_SIM_HOST=127.0.0.1 docker compose up donkeycar_agent
```

Docker imajı `models/`, `config.yaml`, `config.py`, `perception_tracker.py`,
`fusion_and_controller.py`, `core_racing_brain.py` ve `assets/` dosyalarını içerir.
`~/.bashrc` içine başlangıç komutu yazılmaz; tüm başlatma `autodrive_devkit.sh`
entrypoint'indedir.

## Testler ve Headless Değerlendirme

```bash
python -m pytest -q
python core_racing_brain.py
python headless_eval.py --seconds 30 --verbose
python headless_eval.py --seconds 60 --json
```

Örnek headless çıktısı: 30 saniyede 2 tur, ~10.5 sn ilk tur, 0 bariyer çarpışması.

## Dosya Yapısı

```
rc_autonomous_sim/
├── config.yaml               # Tekil yapılandırma
├── config.py                 # Config yükleyici / yol çözümleyici
├── models/
│   ├── best_detector.onnx    # 14 sınıflı kanonik dedektör
│   └── best_sign_cls.onnx    # 10 sınıflı kanonik sınıflandırıcı
├── core_racing_brain.py      # Ortak yarış çekirdeği (async + tracking + semantik)
├── fusion_and_controller.py  # YOLO, füzyon, FTG, durum makinesi, UART
├── perception_tracker.py     # TemporalDetectionTracker + AsyncInferenceWorker
├── track_and_physics.py      # Pist, Ackermann fiziği, çarpışma, LiDAR
├── camera_3d_renderer.py     # 640x640 87° HFOV 3B kamera
├── asset_generator.py        # Prosedürel doku/sprite üretimi
├── main.py                   # Pygame + OpenCV dashboard
├── run_web.py                # Three.js WebGL sunucusu
├── ros2_online_race_node.py  # AutoDRIVE / F1TENTH ROS 2 düğümü
├── donkey_online_client.py   # DonkeyCar TCP 9091 istemcisi
├── headless_eval.py          # Tur süresi / çarpışma raporu
├── tests/                    # pytest testleri
├── online_competitions/      # Yarışma adaptörleri
├── Dockerfile
├── docker-compose.yml
└── autodrive_devkit.sh
```
