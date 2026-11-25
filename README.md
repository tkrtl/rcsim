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

- **Asenkron çıkarım ve GPU hızlandırma:** YOLO ayrı bir iş parçacığında çalışır; LiDAR + FTG + kontrol
  döngüsü çıkarım gecikmesini beklemez (`perception.async_inference`). Windows 11'de RTX 4060 / CUDA 12
  pip wheel DLL'leri (`onnxruntime-gpu`) otomatik yüklenir; `--pure-onnx` ile GT yedeklemesi kapatılabilir.
- **Zamansal tespit takibi:** IoU eşleştirme, çoklu-kare onayı, sınıf oylaması ve
  bbox/mesafe EMA ile tek karelik tabela/ışık titremesi filtrelenir
  (`perception.tracking`).
- **Gerçekçi 1:10 araç dinamiği (`RealismConfig`):** Lastik kayması (tire slip), sürtünme çemberi,
  ESC/servo gecikmesi, hızlanma/fren pitch (squat/dive), IMU, enkoder, park ToF sensörü,
  vektörleştirilmiş gürültülü 2B LiDAR ve fiziksel engel çarpışmaları.
- **Avrupa 1:10 Otonom Yarışma Motoru (`competition_env.py`):** `bfmc_smart_city` (Bosch Future Mobility
  Challenge), `roboracer_f1tenth` (RoboRacer / F1TENTH Europe) ve `carolo_cup` (TU Braunschweig Carolo-Cup)
  profilleri, `CompetitionReferee` canlı hakem puanlaması ve `DomainRandomizer` ışık/ortam varyasyonları.
- **Yapay zeka sürücülü rakip RC araçlar (`AIRivalDriver` & Web `#chk-ai-rivals`):** Dinamik rakip araçlar
  kendi Ackermann fiziği, 2B LiDAR tarayıcısı, FTG/Pure-Pursuit kontrolcüsü ve trafik kuralları ile
  ego aracı algılayıp yarışır ve engellerden kaçar.
- **Kamera + LiDAR açısal füzyonu:** Sınırlayıcı kutusundan yatay açı aralığı
  hesaplanır, LiDAR sektöründen milimetrik mesafe çıkarılır; 3B kamera motoru Z-sıralı duvarlar,
  1B derinlik tamponu (occlusion), düz zemin yaya geçidi/park çizgileri ve optik efektler sunar.
- **Follow-The-Gap + Disparity Extender + Safety Bubble:** İki şeritli sağ şerit sürüşü,
  kesikli/düz çizgi sollama ve takip, pist/koridor genişliğine uyarlanan (width-adaptive)
  eğrisel Ackermann TTC acil freni, canlı `DynamicSlipEstimator` ile önden kayma (understeer)
  telafisi ve kapalı döngü paralel park.
- **2B LiDAR SLAM, AMCL & 2-Fazlı Yarış Çizgisi (`slam_mapper.py`):** Log-odds ızgara
  haritalama (`OccupancyGridMapper`), likelihood-field önbellekli (cache) AMCL parçacık
  filtresi (`ParticleFilterLocalizer`), minimum eğrilikli hız profili çıkarıcı
  (`optimize_raceline_and_speed`) ve F1TENTH Gym 2 fazlı **`--slam-racing`** keşif + optimize
  yarış modu.
- **Sim-to-Real Stres Testi & JSONL Telemetri (`sim_to_real_harness.py`, `telemetry_recorder.py`):**
  `SensorLatencyBuffer` gecikme modeli, LiDAR gürültü/dropout enjeksiyonu, servo ölü-bölge/lag/slew
  limitleri, `--record-telemetry` ile zaman damgalı JSONL kayıt/tekrar oynatma ve
  `scripts/unseen_track_benchmark.py` ile görülmemiş prosedürel Fourier pistlerinde saf LiDAR doğrulaması.
- **ROS 2 Güvenlik Denetçisi & Saf LiDAR Rakip Takibi (`ros2_online_race_node.py`, `perception_tracker.py`):**
  0.30 sn LiDAR sensör zaman aşımı koruma köpeği (watchdog) ve harita/oracle olmadan çalışan
  saf LiDAR rakip takipçisi (`LidarRivalTracker`).
- **Three.js 3B Web Simülatörü (`run_web.py`, `web/index.html`):** 30 Hz GPU ONNX çıkarım
  akışı, saf-sensör AI rakipler (`#chk-ai-rivals`, `#chk-pure-sensor`) ve telemetri JSONL indirme.
- **Semantik durum makinesi:** DUR 3 sn + cooldown, yaya/kırmızı-sarı-yeşil ışık yönetimi,
  yaya geçidi hız sınırı, otoyol giriş/çıkış hız limiti, geçiş üstünlüğü, park ve girilmez.
- **16 baytlık ESP32 UART paketi:** CRC-16/CCITT-FALSE ve 16 sektörlük açık koridor maskesi.
- **Headless ve görsel değerlendirme:** Tur süresi, en iyi tur, ortalama hız, bariyer/engel çarpışması,
  hakem skoru ve 6 ortamlı 1920×1080 görsel tanı raporları.
- **Kapsamlı `pytest` paketi:** Windows/CUDA, gerçekçi fizik, yarışma hakemi, AI rakip sürüşü,
  SLAM/AMCL, Sim-to-Real, görülmemiş prosedürel pistler, CRC, füzyon, FTG, semantik kurallar,
  takipçi, asenkron çıkarım, başlatıcı arayüzü ve DonkeyCar/AutoDRIVE köprü testleri.

## Kurulum

### Windows 11 Hızlı Başlangıç ve RTX 4060 (CUDA 12) GPU Kurulumu

Windows 10/11 üzerinde Python 3.10 sanal ortamı (`.venv`) ve sistem çapında ayrı bir CUDA Toolkit
kurmadan pip üzerinden gelen CUDA 12 DLL'leriyle (`onnxruntime-gpu`) doğrudan RTX 4060 GPU hızlandırması
için:

```powershell
# 1. Python 3.10 sanal ortamını oluşturun
py -3.10 -m venv .venv

# 2. Windows + CUDA 12 GPU bağımlılıklarını kurun
# Not: Aynı .venv içine hem onnxruntime hem onnxruntime-gpu kurmayın.
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt

# 3. Ortam, CUDAExecutionProvider ve ONNX modellerini doğrulayın
.\run_windows.ps1 doctor
```

> **Windows Yardımcıları:** `run_windows.ps1` (PowerShell) ve `run_windows.bat` (CMD), `PYTHONUTF8=1`
> ayarıyla konsol Türkçe karakterlerini ve Unicode dosya yollarını güvenle yönetir; CUDA 12 DLL
> dizinleri çalışma zamanında otomatik kaydedilir.

```powershell
# PowerShell ile tek komutluk başlatıcılar (CMD için run_windows.bat kullanın)
.\run_windows.ps1 launcher
.\run_windows.ps1 install-sims --all
.\run_windows.ps1 autodrive-live
.\run_windows.ps1 donkey-live --scene roboracingleague_1
.\run_windows.ps1 f1tenth-live --map Spielberg --rivals 1 --slam-racing
.\run_windows.ps1 web
.\run_windows.ps1 competition --quick --use-onnx
.\run_windows.ps1 unseen-tracks --quick
.\run_windows.ps1 sim-to-real --json
.\run_windows.ps1 test
.\run_windows.ps1 full-verify --quick
.\run_windows.ps1 visual-eval --quick
```

```cmd
:: Komut İstemi (CMD) eşdeğeri
run_windows.bat launcher
run_windows.bat doctor
run_windows.bat install-sims --all
run_windows.bat autodrive-live
run_windows.bat donkey-live --scene roboracingleague_1
run_windows.bat f1tenth-live --map Spielberg --rivals 1
run_windows.bat unseen-tracks --quick
run_windows.bat sim-to-real --json
```

### Grafik Başlatıcı (`launcher_gui.py` / `START_LAUNCHER.bat`)

Tek pencereden tüm simülatörleri ve test araçlarını yöneten Dark Motorsport Tkinter arayüzü:
- **F1TENTH Gym:** Pist/rakip seçimi, `--headless` ve 2-fazlı **`--slam-racing`** kutucuğu (varsayılan kapalı).
- **Pygame + OpenCV GUI:** Profil/gerçekçilik seçimi, `--pure-onnx`, `--strict-sensor-only` ve isteğe bağlı **`--record-telemetry`** JSONL kayıt yolu.
- **Test & Doğrulama:** `doctor`, `test`, `full_verify`, `competition`, `eval`, `visual_eval`, **`unseen_tracks`**, **`sim_to_real`** ve `install_sims` tek tık hazır düğmeleri.

### Linux / Genel Kurulum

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

# Avrupa yarışma profili, gerçekçi fizik ve saf ONNX / saf sensör / JSONL telemetri kaydı
python main.py --profile bfmc_smart_city --realism realistic --pure-onnx
python main.py --profile roboracer_f1tenth --realism realistic --strict-sensor-only
python main.py --profile carolo_cup --realism realistic --record-telemetry logs/carolo.jsonl

# F1TENTH Gym 2-fazlı SLAM keşif + optimize yarış çizgisi
python f1tenth_gym_runner.py --map Spielberg --rivals 1 --slam-racing

# Farklı model / güven eşiği
python main.py --model models/best_detector.onnx --conf 0.40

# Gerçek ESP32 UART çıkışı (Linux: /dev/ttyUSB0, Windows: COM3)
python main.py --serial-port /dev/ttyUSB0

# Three.js WebGL 3B test ortamı (30 Hz GPU ONNX katmanı, Hakem HUD, saf-sensör AI rakipler ve JSONL indirme)
python run_web.py
# http://localhost:8080/web/
```

## Avrupa 1:10 Otonom Yarışma Modları (`competition_env.py`)

Simülatör, üç standart Avrupa 1:10 otonom araç yarışmasının pist kurallarını, `CompetitionReferee`
hakem motorunu ve `DomainRandomizer` ışık/ortam varyasyonlarını (`daylight_hall`, `glare`,
`dim_indoor`, `fog`) yerel olarak destekler:

| Profil | Yarışma | Temel Kurallar ve Özellikler |
| :--- | :--- | :--- |
| `bfmc_smart_city` | Bosch Future Mobility Challenge (BFMC) | İki şeritli akıllı şehir, kesikli/düz çizgi sollama, DUR (3 sn), 3 renkli trafik ışığı, yaya geçidi + yaya, otoyol giriş/çıkış, öncelik/girilmez kavşak, paralel park cebi ve dinamik AI trafik. |
| `roboracer_f1tenth` | RoboRacer / F1TENTH Europe | Yüksek hızlı zamana karşı ve kafa kafaya (head-to-head) pist sürüşü, aktif AI rakip araçla temiz geçiş ve çarpışmasız tur performansı. |
| `carolo_cup` | TU Braunschweig Carolo-Cup | Beyaz şerit odaklı şehir içi parkur, sağ şerit disiplini, engel geçişi, yaya geçidi ve DUR tabelası kural denetimi. |

```bash
# Tüm 3 Avrupa yarışma profilini saf ONNX dedektör + gerçekçi fizikle değerlendir
python orchestrator.py competition --use-onnx --realism realistic
python orchestrator.py competition --profiles bfmc_smart_city,carolo_cup --quick --use-onnx

# Windows başlatıcı ile
.\run_windows.ps1 competition --quick --use-onnx
```

## Yapay Zeka Sürücülü Rakip RC Araçlar (`AIRivalDriver`)

- **Python Simülasyonu (`track_and_physics.py`, `competition_env.py`):** Tüm Avrupa yarışma
  profillerindeki hareketli rakip RC araçlar (`is_dynamic=True`, `meta["ai_driven"]=True`)
  kendi `AckermannVehicle` fiziği, 135 ışınlı 270° `LiDAR2D` sensörü ve `AIRivalDriver`
  kontrolcüsü (Safety Bubble + Disparity Extender + Follow-The-Gap + Pure-Pursuit + TTC freni)
  ile sürülür. `Obstacle.update(..., ego_vehicle=vehicle)` çağrısıyla ego aracı gerçek zamanlı
  algılar, statik/dinamik engellerden kaçar ve kırmızı ışık, yaya ile DUR tabelasına uyar.
- **3B Web Simülatörü (`web/index.html`):** Mühendislik Laboratuvarı panelindeki
  **`🤖 Rakipleri Kendi AI Modelimizle Sür`** (`#chk-ai-rivals`, varsayılan açık) anahtarı ile
  izole `computeRivalAIControl` + rakip bazlı `AckermannCar` AI sürüşü ile klasik yol noktası
  (waypoint) sürüşü arasında canlı geçiş yapılabilir.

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

# AutoDRIVE RoboRacer 2026-IROS Unity WebSocket 4567 köprüsü + simülatör başlatma
python autodrive_direct_bridge.py --mode server --launch-sim --show-hud
python scripts/install_official_sims.py --check
python f1tenth_gym_runner.py --map Spielberg --rivals 1
docker compose -f docker-compose.autodrive.yml up
```

Docker imajı `models/`, `config.yaml`, `config.py`, `perception_tracker.py`,
`fusion_and_controller.py`, `core_racing_brain.py`, `sim_hud.py`,
`autodrive_direct_bridge.py`, `run_sim_suite.py` ve `assets/` dosyalarını içerir.
`~/.bashrc` içine başlangıç komutu yazılmaz; tüm başlatma `autodrive_devkit.sh`
entrypoint'indedir.

GPU için `nvidia-container-toolkit` kurulu olmalıdır; imaj CUDA 12 pip
kütüphanelerini içerir ve `--gpus all` ile CUDAExecutionProvider seçer:

```bash
sudo pacman -S nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
docker run --rm -it --gpus all --net=host --ipc=host \
  tr_autonomous/universal_racing_stack:latest
```

## Tek Komutluk Orkestratör (`orchestrator.py`)

Ortam/model sağlığı, pytest test paketi, 5 senaryolu headless pist değerlendirmesi,
protokol benchmark'ları ve tüm simülatör/köprü hedeflerinin başlatılması için merkezi CLI:

```bash
# Ortam, bağımlılık, içe aktarma, config, varlık ve ONNX model doğrulaması
python orchestrator.py doctor

# Tüm pytest test paketini çalıştır
python orchestrator.py test

# 5 senaryolu headless değerlendirme (empty_fusion, obstacle_fusion, empty_core, obstacle_core, bev_white_line)
python orchestrator.py eval
python orchestrator.py eval --quick

# Avrupa 1:10 yarışma profilleri (bfmc_smart_city, roboracer_f1tenth, carolo_cup)
python orchestrator.py competition --quick --use-onnx
python orchestrator.py competition --profiles bfmc_smart_city --realism realistic --use-onnx

# 6 ortamlı görsel tanılama paketi (1920x1080 harita + 4x OpenCVHUD kareleri)
python orchestrator.py visual-eval --quick
python orchestrator.py visual-eval --out-dir /tmp/visual_eval

# DonkeyCar + AutoDRIVE protokol benchmark'ları
python orchestrator.py benchmark --frames 50

# Görülmemiş prosedürel Fourier pistlerde saf LiDAR stres benchmark'ı
python orchestrator.py unseen-tracks --quick
python orchestrator.py unseen-tracks --json

# Sim-to-Real gecikme, LiDAR gürültü/dropout, servo ve DynamicSlipEstimator doğrulaması
python orchestrator.py sim-to-real --json

# Uçtan uca doğrulama: doctor -> test -> eval -> benchmark
python orchestrator.py full-verify --quick
python orchestrator.py full-verify --json-out /tmp/verify.json

# Simülatör / köprü hedeflerini tek noktadan başlat (launcher, gui, web, donkey, autodrive, ros2, f1tenth, sim-suite, install-sims)
python orchestrator.py launch gui
python orchestrator.py launch web
python orchestrator.py launch donkey -- --show-hud
python orchestrator.py launch autodrive -- --host 127.0.0.1 --port 4567
python orchestrator.py launch ros2 -- --self-test
python orchestrator.py launch sim-suite -- --sim benchmark --frames 50
```

## Simülatör Test Paketi ve HUD

```bash
# DonkeyCar TCP 9091 canlı test + OpenCV HUD
python3 run_sim_suite.py --sim donkeycar --show-hud

# AutoDRIVE Socket.IO 4567 canlı test + OpenCV HUD
python3 run_sim_suite.py --sim autodrive --show-hud

# 100 karelik protokol / FPS / gecikme doğrulaması
python3 run_sim_suite.py --sim benchmark --frames 100

# Orkestratör modları (doctor, eval, visual-eval, full-verify)
python3 run_sim_suite.py --sim doctor
python3 run_sim_suite.py --sim eval --quick
python3 run_sim_suite.py --sim visual-eval --quick
python3 run_sim_suite.py --sim full-verify --quick
```

HUD; 14 sınıf YOLO kutularını, BEV şerit eğrilerini, LiDAR koridorunu,
durum makinesi modunu, CTE ve FPS değerlerini tek pencerede gösterir.
`--show-hud` verilmezse Pygame split-screen izleyici kullanılır.

## Testler ve Headless Değerlendirme

```bash
python -m pytest -q
python core_racing_brain.py
python headless_eval.py --seconds 30 --verbose
python headless_eval.py --seconds 60 --json
python run_sim_suite.py --sim benchmark --frames 100
```

Örnek headless çıktısı: 30 saniyede 2 tur, ~10.5 sn ilk tur, 0 bariyer çarpışması.
Örnek benchmark: DonkeyCar ~2600 FPS, AutoDRIVE ~6200 FPS protokol çözümü
(uygulama FPS'i model çıkarımına bağlıdır).

## Dosya Yapısı

```
rc_autonomous_sim/
├── config.yaml               # Tekil yapılandırma
├── config.py                 # Config yükleyici / yol çözümleyici
├── models/
│   ├── best_detector.onnx    # 14 sınıflı kanonik dedektör
│   └── best_sign_cls.onnx    # 10 sınıflı kanonik sınıflandırıcı
├── core_racing_brain.py      # Ortak yarış çekirdeği (async + tracking + genişlik-uyarlamalı kavisli fren + slip + semantik)
├── fusion_and_controller.py  # YOLO, füzyon, FTG, durum makinesi, UART
├── perception_tracker.py     # TemporalDetectionTracker, AsyncInferenceWorker, LidarRivalTracker
├── slam_mapper.py            # OccupancyGridMapper, likelihood-cache ParticleFilterLocalizer, optimize_raceline_and_speed
├── telemetry_recorder.py     # JSONL telemetri kaydedici, tekrar oynatma ve özetleyici
├── sim_to_real_harness.py    # SensorLatencyBuffer, corrupt_lidar_scan, servo lag, DynamicSlipEstimator
├── track_and_physics.py      # Pist, gerçekçi Ackermann fiziği, çarpışma, vektörlü LiDAR, AIRivalDriver
├── competition_env.py        # Avrupa 1:10 yarışma profilleri, CompetitionReferee, DomainRandomizer
├── camera_3d_renderer.py     # 640x640 87° HFOV Z-sıralı/depth-buffer 3B kamera
├── asset_generator.py        # Prosedürel doku/sprite üretimi
├── launcher_gui.py           # Dark Motorsport Tkinter Grafik Başlatıcı (--slam-racing, araçlar)
├── START_LAUNCHER.bat        # Windows masaüstü / çift tıklamalı başlatıcı
├── main.py                   # Pygame + OpenCV dashboard (--profile/--realism/--pure-onnx/--strict-sensor-only/--record-telemetry)
├── run_web.py                # Three.js WebGL sunucusu (30 Hz ONNX + Hakem HUD + saf-sensör AI rakipler + JSONL)
├── run_windows.ps1           # Windows PowerShell tek komutluk başlatıcı
├── run_windows.bat           # Windows CMD tek komutluk başlatıcı
├── requirements-windows.txt  # Windows Python 3.10 + CUDA 12 onnxruntime-gpu bağımlılıkları
├── ros2_online_race_node.py  # AutoDRIVE / F1TENTH ROS 2 düğümü (0.30s LiDAR watchdog + saf LiDAR rakip takibi)
├── f1tenth_gym_runner.py     # Resmi F1TENTH Gym koşucusu (--slam-racing 2-fazlı keşif/yarış + AI rakipler)
├── donkey_online_client.py   # DonkeyCar TCP 9091 istemcisi
├── autodrive_direct_bridge.py # AutoDRIVE Socket.IO 4567 doğrudan köprü
├── sim_hud.py                # Ortak OpenCV HUD (kutu + BEV + LiDAR)
├── orchestrator.py           # Merkezi CLI orkestratörü (doctor/test/eval/competition/visual-eval/benchmark/unseen-tracks/sim-to-real/full-verify/launch)
├── visual_eval_suite.py      # 6 ortamlı görsel tanı paketi (1920x1080 harita + 4x OpenCVHUD)
├── run_sim_suite.py          # DonkeyCar/AutoDRIVE canlı test + benchmark + orkestratör köprüsü
├── scripts/install_official_sims.py # DonkeySimWin, AutoDRIVE & F1TENTH Gym kurulumu
├── scripts/setup_autodrive.py # AutoDRIVE Docker/Unity kurulum doğrulama
├── scripts/unseen_track_benchmark.py # Görülmemiş Fourier prosedürel pist saf LiDAR stres benchmark'ı
├── headless_eval.py          # Tur süresi / çarpışma raporu
├── CHANGELOG.md              # Sürüm geçmişi (Keep a Changelog / SemVer)
├── tests/                    # Kapsamlı pytest test paketi
├── online_competitions/      # Yarışma adaptörleri
├── Dockerfile
├── docker-compose.yml
├── docker-compose.autodrive.yml
└── autodrive_devkit.sh
```
