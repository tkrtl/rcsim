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

- **Asenkron çıkarım, TensorRT FP16 önbelleği & GPU hızlandırma:** YOLO ayrı bir iş parçacığında çalışır; LiDAR + FTG + kontrol
  döngüsü çıkarım gecikmesini beklemez (`perception.async_inference`). `ONNXCascadeRunner` ve
  `YOLOInferenceEngine`, `ORT_ENABLE_ALL`, kalıcı GPU `OrtValue` + **`IOBinding`** + **CUDA Graph**
  (`enable_cuda_graph='1'`) ve FP16 **`TensorrtExecutionProvider`** + `.trt_cache/` motor önbelleği
  (`RC_SIM_ENABLE_TRT=1`, başarısız olursa otomatik CUDA/CPU geri dönüşü) ile çıkarımı hızlandırır;
  Windows 11'de RTX 4060 / CUDA 12 pip wheel DLL'leri (`onnxruntime-gpu`) otomatik yüklenir ve
  `--pure-onnx` / `--use-onnx` ile kapalı döngü ONNX doğrulaması yapılır.
- **Vektörize 3B Kamera Render Motoru (`camera_3d_renderer.py`):** `_draw_clipped_ground_segments_batch`
  ve sınırlı LRU şablon/maske/LUT önbellekleriyle 640×640 87° HFOV 3B perspektif render hızlandırılmıştır.
- **Zamansal tespit takibi:** IoU + merkez-mesafe eşleştirme, çoklu-kare onayı, kaçırılan karelerde
  güven sönümleme (`conf *= 0.78`), sınıf oylaması ve bbox/mesafe EMA ile tek karelik tabela/ışık
  titremesi filtrelenir (`perception.tracking`, `perception.stale_decay_sec`).
- **Gerçekçi 1:10 araç dinamiği (`RealismConfig`):** Smooth `tanh` yanal lastik tutuş doygunluğu,
  eşleşik boylamsal/yanal **sürtünme elipsi (friction circle)**, zaman-enterpolasyonlu ESC/servo
  gecikmesi, hızlanma/fren pitch (squat/dive), IMU/enkoder/park ToF sensörü, 3-daireli `rc_car`
  kapsül `LiDAR2D` ışın taraması ve duvar sonrası yeniden projeksiyonlu fiziksel çarpışmalar.
- **Avrupa 1:10 Otonom Yarışma Motoru (`competition_env.py`):** `bfmc_smart_city` (Bosch Future Mobility
  Challenge), `roboracer_f1tenth` (RoboRacer / F1TENTH Europe) ve `carolo_cup` (TU Braunschweig Carolo-Cup)
  profilleri, `CompetitionReferee` canlı hakem puanlaması ve `DomainRandomizer` ışık/ortam varyasyonları.
- **Yapay zeka sürücülü rakip RC araçlar (`AIRivalDriver` & Web `#chk-ai-rivals`):** Dinamik rakip araçlar
  kendi Ackermann fiziği, 2B LiDAR tarayıcısı, Disparity-Extender + Safety-Bubble + FTG/Pure-Pursuit
  kontrolcüsü ve trafik kuralları ile ego aracı algılayıp yarışır ve engellerden kaçar.
- **Kamera + LiDAR açısal füzyonu & `bev_white_line` dayanıklılığı:** Sınırlayıcı kutusundan yatay açı
  aralığı hesaplanır, LiDAR sektöründen mesafe doğrulanır (`lidar_confirmed`), uzun direk trafik ışıkları
  HSV ile kurtarılır; `BevWhiteLineTracker` satır-bazlı 1B yatay top-hat filtresi ve yatay şerit bastırma
  ile çapraz gölge, parlama ve yaya geçidi (zebra) çizgilerine karşı bağışıktır (`perception_modules/bev_lane_tracker.py`).
  `sign_priority` artık `sign_stop` (DUR 3 sn) uyumunu bastırmaz ve yaya geçişi öncelik/durma uyumuyla
  `bev_white_line` senaryosunda **110.0 / Grade A** tam hakem puanına ulaşır.
- **Dünya Referansı Şampiyonluk Otonom Yarış Paketi — TUM Minimum-Curvature QP + ForzaETH MAP v2 + Numba AMCL + Scalar DARE LQR (`slam_mapper.py`, `control_modules/`, `f1tenth_gym_runner.py`, `scripts/championship_benchmark.py`, `scripts/reference_certification.py`):**
  %100 kurala uygun (`oracle_rival=False`, sıfır ground-truth sızıntısı, sıfır haritaya özel ezber) saf-sensör yarış ve doğrulama mimarisi:
  - **Gerçek Zamanlı Çekirdekler & CPU Bütçesi (`250` warm iterasyon, [benchmarks/reference_certification.json](benchmarks/reference_certification.json)):**
    - Numba `@njit` Augmented-MCL (`_amcl_score_particles_numba` / `_amcl_estimate_pose_numba` + self-kidnapping koruması): **`p50=0.4436 ms`** (`p95=0.4798 ms`, `p99=0.5350 ms`)
    - Sıfır-tahsisli Skaler 2×2 DARE `RacelineLQRController` (`control_modules/lqr_mpc.py`): **`p50=0.1066 ms`** (`p95=0.1257 ms`, `p99=0.1428 ms`)
    - Kuadratik frenlemeli & aktif yaw sönümlemeli `ForzaETHMAPController` v2 (`control_modules/map_controller.py`): **`p50=0.0965 ms`** (`p95=0.1110 ms`, `p99=0.1220 ms`)
    - Eğrisel yarış çizgili vektörize 2-rakipli `FrenetOvertakePlanner` (`control_modules/frenet_overtake.py`): **`p50=0.5312 ms`** (`p95=0.6123 ms`, `p99=0.7099 ms`)
  - **TUM Minimum-Curvature QP + GGV + Sürpriz Tutuş & Hata Dayanıklılığı:** Heilmeier et al. kapalı döngü L-BFGS-B QP çözücüsü, `v_switch` motor güç azalması, düzlükte süpürülmüş fiziksel koridor + virajda/trafikte çift-koridor harmanlaması, 3-ışınlı LiDAR uzamsal medyan filtresi, çift-modlu saf-sensör `OnlineFrictionEstimator` (`control_modules/adaptive_friction.py`) ve Phase-2 GGV tutuş kuplajı.
  - **Akıllı Şehir & Otomatik SysID Araçları:** `control_modules/city_router.py` (`CityRoadGraph`, `AStarRoutePlanner`, `build_bfmc_demo_graph`) ile BFMC/Carolo-Cup dinamik A* detour rota planlaması; `scripts/sysid_calibrate.py` (`orchestrator.py sysid`) ile JSONL telemetriden otomatik `mu`/`K_us`/`C_Sf`/`C_Sr`/`a_max`/`a_brake`/`tau_vel` kalibrasyonu (`<= %0.03` sentetik kurtarma hatası).
  - **Doğrulanmış 4 Pist + 2 Rakip `12.5 m/s` Sonuçları ([benchmarks/championship_results.json](benchmarks/championship_results.json)):**
    - `Spielberg`: `65.95s -> 35.99s` (`0` çarpışma, `%45.43` hızlanma, Gym ref `45.049s`'ten `-9.059s` daha hızlı) | 2-Rakip H2H: `45.72s` (`0` çarpışma)
    - `Monza`: `85.23s -> 43.94s` (`0` çarpışma, `%48.45` hızlanma, Gym ref `55.676s`'ten `-11.736s` daha hızlı) | 2-Rakip H2H: `48.86s` (`0` çarpışma)
    - `Austin`: `93.99s -> 51.11s` (`0` çarpışma, `%45.62` hızlanma, Gym ref `59.024s`'ten `-7.914s` daha hızlı)
    - `Budapest`: `77.76s -> 45.28s` (`0` çarpışma, `%41.77` hızlanma, Gym ref `53.822s`'ten `-8.542s` daha hızlı)
    - Eşit `6.5 m/s` standart kıyaslamasında (`0` çarpışma): `ForzaETH MAP` (`Spielberg 53.52s`, `Monza 69.01s`) hem `DARE LQR` (`53.75s` / `69.24s`) hem `Pure-Pursuit` (`53.99s` / `69.32s`) önünde 1. sıradadır.
  - **7 Eksenli Dünya Referansı Sertifikasyonu (`orchestrator.py reference-cert`, `20/20` yarış `0` çarpışma, [benchmarks/reference_certification.json](benchmarks/reference_certification.json)):**
    - Çoklu-Seed LQR `12.5 m/s` (`seed ∈ {42, 7, 101}`, `12/12` `0` çarpışma): `Spielberg 35.79–35.99s`, `Monza 43.63–44.08s`, `Austin 51.11–53.14s`, `Budapest 45.28–46.20s`
    - `MAP v2` `11.5 m/s` (`4/4` `0` çarpışma): `Spielberg 37.06s`, `Monza 45.19s`, `Austin 51.74s`, `Budapest 45.77s`
    - Gizli Düşük Tutuş (`mu=0.65`, sıfır oracle): `69.38s` (`0` çarpışma, `mu_hat=0.4560`, `speed_scale=0.6594`)
    - Sim-to-Real F1TENTH Hata Stresi (`9.0 m/s`, `2.5cm` gürültü + `%3` dropout + `20ms` gecikme): `43.41s` (`0` çarpışma)
    - 2-Rakip Eğrisel Frenet H2H (`oracle_rival=False`): `Spielberg 45.72s`, `Monza 48.86s` (`0` çarpışma) + CPU Gerçek-Zaman Bütçesi **PASS** + SysID Round-Trip **PASS**.
- **DARE LQR + Frenet Sollama & Çoklu Harita F1TENTH (`control_modules/`, `scripts/multi_map_f1tenth_bench.py`):**
  `RacelineLQRController` (`control_modules/lqr_mpc.py`) ayrık-zamanlı Riccati (DARE) çözücüsü, Ackermann
  eğrilik ileri-beslemesi ve yanal tutuş hız sınırı sağlar; `FrenetOvertakePlanner`
  (`control_modules/frenet_overtake.py`) 7 aday yörünge ile çok-rakipli çarpışmasız sollama yapar.
  `scripts/multi_map_f1tenth_bench.py` (ve `orchestrator.py f1tenth-bench` / `championship-bench`) çoklu F1TENTH haritasında
  MAP vs LQR vs Pure-Pursuit ve 2-rakipli Frenet kıyaslamasını otomatik çalıştırır.
- **Follow-The-Gap + Kamm Çemberi + Sürüş Güvenliği:** İki şeritli sağ şerit sürüşü, kesikli/düz çizgi
  sollama/takip, fiziksel yanal lastik tutuş hız sınırı (`v_grip`), hız-duyarlı eğrisel dairesel-yay
  Ackermann TTC freni, sıfır-hız sürünme (creep) giderimi, canlı `DynamicSlipEstimator` (understeer +
  simetrik oversteer telafisi) ve kapalı döngü paralel park.
- **2B LiDAR SLAM, Augmented-MCL & Kamm Yarış Çizgisi (`slam_mapper.py`):** Dinamik genişleyen
  `OccupancyGridMapper.ensure_bounds`, `cv2.distanceTransform` tabanlı metrik likelihood önbellekli
  **Augmented-MCL** (`w_slow`/`w_fast` kaçırılmış-robot kurtarma + sektör/rakip maskeleme), Kamm
  sürtünme-çemberi hız profili çıkarıcı (`optimize_raceline_and_speed`) ve çok-rakipli F1TENTH Gym
  2 fazlı **`--slam-racing`** keşif + optimize yarış modu (270° tam FOV rakip maskeleme).
- **Sim-to-Real, Telemetri & Anomali Raporları (`sim_to_real_harness.py`, `telemetry_recorder.py`):**
  `SensorLatencyBuffer`, LiDAR gürültü/dropout enjeksiyonu, servo ölü-bölge/lag/slew limitleri,
  `--record-telemetry` / `--replay-telemetry` ile JSONL kayıt/tekrar oynatma ve `telemetry_recorder.py`
  CLI / HTML anomali raporlama araçları; `scripts/unseen_track_benchmark.py` ile prosedürel Fourier
  pistlerinde saf LiDAR doğrulaması.
- **ROS 2 Düğümü & Canlı Köprü Sağlamlaştırma (`ros2_online_race_node.py`, `autodrive_direct_bridge.py`, `donkey_online_client.py`):**
  ROS 2 `--race-phase` (`qualification`/`time_attack`), `--autodrive-ns` (`roboracer_1`/`f1tenth_1`),
  `--use-sim-time` saat senkronu, AutoDRIVE aktif negatif-gaz frenleme, `BEST_EFFORT` QoS, 0.30 sn
  LiDAR watchdog, haritasız saf LiDAR rakip takibi (`LidarRivalTracker`) ve DonkeyCar TCP otomatik
  yeniden bağlanma (`SO_KEEPALIVE` + üstel geri çekilme + 2 MB tampon koruması).
- **Three.js 3B Web Simülatörü (`run_web.py`, `web/index.html`):** `HTTP/1.1` + ikili `image/jpeg` blob
  akışı, CSRF/dizin-geçiş koruması, ön-tahsisli `Float32Array` VBO + `InstancedMesh` bellek/VRAM
  iyileştirmeleri, **yarışma 3B pist profilleri** (`resolveTrackProfileId`/`applyTrackProfileCore`),
  **canlı 3B yörünge ısı haritası** (hız/direksiyon/fren/drift VBO), **Ghost-Car JSONL referans
  karşılaştırması** (`Δt`/`ΔHız`/`ΔMesafe` HUD), replay oynatıcı ve saf-sensör AI rakipler.
- **Semantik durum makinesi:** DUR 3 sn + cooldown (`sign_priority` tarafından bastırılmaz),
  yaya/kırmızı-sarı-yeşil ışık yönetimi, yaya geçidi hız sınırı, otoyol giriş/çıkış, geçiş üstünlüğü,
  park ve yaw-takip eden girilmez.
- **Modüler Paketler (`control_modules/`, `hardware/`, `perception_modules/`):** `hardware/esp32_serial.py`
  (`ESP32SerialBridge`, `calculate_crc16_ccitt`) 16 baytlık CRC-16/CCITT-FALSE ESP32 UART paketleyicisini,
  `perception_modules/bev_lane_tracker.py` `BevWhiteLineTracker`'ı ve `control_modules/` DARE LQR + Frenet
  sollama planlayıcısını barındırır.
- **Domain Randomization Dayanıklılık Matrisi & Regresyon Tabanı (`scripts/robustness_matrix.py`, `benchmarks/baseline.json`):**
  4 ışık önayarı (`daylight_hall`, `glare`, `dim_indoor`, `fog`) × lastik tutuşu `tire_grip_mu` `(0.55, 0.75, 0.90)` ×
  `fusion`/`core` matrisi ile JSON/karanlık-tema HTML ısı haritası üretir; `benchmarks/baseline.json`
  regresyon karşılaştırması için canlı referans metriklerini saklar.
- **Paketleme, CI & Kapsamlı `pytest` paketi:** `pyproject.toml` + CI iş akışı, Windows/CUDA, gerçekçi
  fizik, yarışma hakemi, AI rakip sürüşü, SLAM/AMCL, Sim-to-Real, görülmemiş prosedürel pistler, CRC,
  füzyon/BEV/seri port, algılama optimizasyonları, Web/HUD, başlatıcı arayüzü ve köprü testleri.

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
.\run_windows.ps1 ros2 --mode autodrive --race-phase qualification --self-test
.\run_windows.ps1 web
.\run_windows.ps1 competition --quick --use-onnx
.\run_windows.ps1 benchmark --frames 100
.\run_windows.ps1 sim-suite --sim benchmark --frames 100
.\run_windows.ps1 unseen-tracks --quick
.\run_windows.ps1 sim-to-real --json
.\run_windows.ps1 test
.\run_windows.ps1 full-verify --quick
.\run_windows.ps1 visual-eval --quick
```

```cmd
:: Komut İstemi (CMD) eşdeğeri (virgül, '=' ve tırnaklı yollar birebir korunur)
run_windows.bat launcher
run_windows.bat doctor
run_windows.bat install-sims --all
run_windows.bat autodrive-live
run_windows.bat donkey-live --scene roboracingleague_1
run_windows.bat f1tenth-live --map Spielberg --rivals 1
run_windows.bat ros2 --mode autodrive --race-phase qualification --self-test
run_windows.bat benchmark --frames 100
run_windows.bat sim-suite --sim benchmark --frames 100
run_windows.bat competition --profiles bfmc_smart_city,carolo_cup --quick --use-onnx
run_windows.bat unseen-tracks --quick
run_windows.bat sim-to-real --json
```

### Grafik Başlatıcı (`launcher_gui.py` / `START_LAUNCHER.bat`)

Tek pencereden tüm simülatörleri ve test araçlarını yöneten Dark Motorsport Tkinter arayüzü:
- **DonkeyCar / AutoDRIVE / F1TENTH Gym:** Tümünde isteğe bağlı **`--record-telemetry`** JSONL dosya seçici, AutoDRIVE için **`--no-graphics`**, F1TENTH için **`--oracle-rival`** ve 2-fazlı **`--slam-racing`** (varsayılan kapalı).
- **ROS 2 Node (`ros2` sekmesi):** `--mode` (`autodrive`/`f1tenth`), `--race-phase` (`qualification`/`time_attack`), `--autodrive-ns` (`roboracer_1`/`f1tenth_1`), `--max-speed`, `--use-sim-time`, `--self-test` ve `--record-telemetry`.
- **Pygame + OpenCV GUI:** Profil/gerçekçilik seçimi, `--pure-onnx`, `--strict-sensor-only` ve dosya seçicili **`--record-telemetry`**.
- **Test & Doğrulama:** `doctor`, `test`, `full_verify`, `competition`, `eval`, `visual_eval`, **`unseen_tracks`**, **`sim_to_real`** ve `install_sims` tek tık hazır düğmeleri.
- **Canlı Konsol & Güvenli Durdurma:** `ALL`/`INFO`/`WARN`/`ERROR` seviye filtre hapları, metin arama kutusu, oto-kaydırma duraklat/devam düğmesi, **`Logu Dışa Aktar`** kaydı, toplu ekleme (batch insert) ve telemetri/seri duruşun temiz yazılması için zarif süreç ağacı sonlandırma.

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

# Avrupa yarışma profili, gerçekçi fizik ve saf ONNX / saf sensör / JSONL telemetri kaydı & tekrar oynatma
python main.py --profile bfmc_smart_city --realism realistic --pure-onnx
python main.py --profile roboracer_f1tenth --realism realistic --strict-sensor-only
python main.py --profile carolo_cup --realism realistic --record-telemetry logs/carolo.jsonl
python main.py --replay-telemetry logs/carolo.jsonl

# Telemetri özeti ve HTML anomali raporu (telemetry_recorder.py)
python telemetry_recorder.py logs/carolo.jsonl --html-out eval_outputs/telemetry_report.html

# ROS 2 evrensel düğüm (AutoDRIVE qualification/time_attack veya F1TENTH)
python ros2_online_race_node.py --mode autodrive --race-phase qualification --autodrive-ns roboracer_1 --use-sim-time
python ros2_online_race_node.py --mode f1tenth --race-phase time_attack --self-test

# F1TENTH Gym 2-fazlı SLAM keşif + optimize yarış çizgisi (çok-rakipli saf LiDAR)
python f1tenth_gym_runner.py --map Spielberg --rivals 2 --slam-racing

# Farklı model / güven eşiği
python main.py --model models/best_detector.onnx --conf 0.40

# Gerçek ESP32 UART çıkışı (Linux: /dev/ttyUSB0, Windows: COM3)
python main.py --serial-port /dev/ttyUSB0

# Three.js WebGL 3B test ortamı (HTTP/1.1 ikili JPEG 30 Hz GPU ONNX, Hakem HUD, saf-sensör AI rakipler, replay)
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

Docker imajı `models/`, `config.yaml`, `config.py`, `control_modules/`, `hardware/`,
`perception_modules/`, `perception_tracker.py`, `fusion_and_controller.py`,
`core_racing_brain.py`, `sim_hud.py`, `autodrive_direct_bridge.py`, `run_sim_suite.py`
ve `assets/` dosyalarını içerir. `~/.bashrc` içine başlangıç komutu yazılmaz; tüm
başlatma `autodrive_devkit.sh` entrypoint'indedir.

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

# 5 senaryolu headless değerlendirme ve regresyon baseline kaydı/karşılaştırması
python orchestrator.py eval
python orchestrator.py eval --quick --save-baseline benchmarks/baseline.json
python orchestrator.py eval --quick --baseline benchmarks/baseline.json

# Domain Randomization ışık x tire_grip_mu dayanıklılık matrisi & HTML ısı haritası
python orchestrator.py robustness --quick --html eval_outputs/robustness.html
python scripts/robustness_matrix.py --quick --json

# Çoklu F1TENTH haritasında DARE LQR vs Pure-Pursuit & 2-rakipli Frenet benchmark'ı
python orchestrator.py f1tenth-bench --quick
python scripts/multi_map_f1tenth_bench.py --quick --tune --json

# 4 pist + 2-rakipli saf-sensör Şampiyonluk benchmark'ı (--race-profile championship)
python orchestrator.py championship-bench --save-json benchmarks/championship_results.json
python f1tenth_gym_runner.py --map Spielberg --slam-racing --race-profile championship --headless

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
├── control_modules/          # DARE LQR (lqr_mpc.py), ForzaETH MAP & Lastik LuT (map_controller.py), Predictive Spliner (frenet_overtake.py)
├── hardware/                 # ESP32 16-bayt CRC-16 UART seri port köprüsü (esp32_serial.py)
├── perception_modules/       # Kuşbakışı BEV şerit takipçisi (bev_lane_tracker.py)
├── benchmarks/
│   ├── baseline.json             # Canlı regresyon referans metrikleri (orchestrator.py eval --baseline)
│   └── championship_results.json # 4 resmi F1TENTH pisti + 2-rakipli H2H saf-sensör şampiyonluk sonuçları
├── core_racing_brain.py      # Ortak yarış çekirdeği (async + tracking + genişlik-uyarlamalı kavisli fren + slip + semantik)
├── fusion_and_controller.py  # YOLO, füzyon, FTG, durum makinesi, UART
├── perception_tracker.py     # TemporalDetectionTracker, AsyncInferenceWorker, TensorRT FP16 önbelleği, LidarRivalTracker
├── slam_mapper.py            # OccupancyGridMapper, likelihood-cache ParticleFilterLocalizer, optimize_raceline_and_speed
├── telemetry_recorder.py     # JSONL telemetri kaydedici, tekrar oynatma, özet ve CLI/HTML anomali raporu
├── sim_to_real_harness.py    # SensorLatencyBuffer, corrupt_lidar_scan, servo lag, DynamicSlipEstimator
├── track_and_physics.py      # Pist, gerçekçi Ackermann fiziği, çarpışma, vektörlü LiDAR, AIRivalDriver
├── competition_env.py        # Avrupa 1:10 yarışma profilleri, CompetitionReferee, DomainRandomizer
├── camera_3d_renderer.py     # 640x640 87° HFOV vektörize Z-sıralı/depth-buffer 3B kamera
├── asset_generator.py        # Prosedürel doku/sprite üretimi
├── launcher_gui.py           # Dark Motorsport Tkinter Başlatıcı (ros2, telemetri seçici, konsol filtresi/dışa aktarım)
├── START_LAUNCHER.bat        # Windows masaüstü / çift tıklamalı başlatıcı
├── main.py                   # Pygame + OpenCV dashboard (--profile/--realism/--pure-onnx/--strict-sensor-only/--record-telemetry/--replay-telemetry)
├── run_web.py                # Three.js WebGL sunucusu (HTTP/1.1 ikili JPEG ONNX + CSRF koruması + 3B pist/heatmap/Ghost-Car)
├── run_windows.ps1           # Windows PowerShell tek komutluk başlatıcı (ros2/benchmark/sim-suite dahil)
├── run_windows.bat           # Windows CMD tek komutluk başlatıcı (virgül/'='/tırnak koruyan EXTRA_ARGS)
├── pyproject.toml            # Python proje meta verisi, Ruff / Pytest / pytest-xdist yapılandırması
├── requirements-windows.txt  # Windows Python 3.10 + CUDA 12 onnxruntime-gpu bağımlılıkları
├── ros2_online_race_node.py  # AutoDRIVE / F1TENTH ROS 2 düğümü (--race-phase/--autodrive-ns/--use-sim-time + 0.30s watchdog)
├── f1tenth_gym_runner.py     # Resmi F1TENTH Gym koşucusu (--slam-racing + LQR/Frenet + AI rakipler)
├── donkey_online_client.py   # DonkeyCar TCP 9091 istemcisi
├── autodrive_direct_bridge.py # AutoDRIVE Socket.IO 4567 doğrudan köprü
├── sim_hud.py                # Ortak OpenCV HUD (kutu + BEV + LiDAR)
├── orchestrator.py           # Merkezi CLI orkestratörü (doctor/test/eval/competition/visual-eval/benchmark/unseen-tracks/sim-to-real/robustness/f1tenth-bench/championship-bench/reference-cert/sysid/full-verify/launch)
├── visual_eval_suite.py      # 6 ortamlı görsel tanı paketi (1920x1080 harita + 4x OpenCVHUD)
├── run_sim_suite.py          # DonkeyCar/AutoDRIVE canlı test + benchmark + orkestratör köprüsü
├── control_modules/          # Skaler DARE LQR, ForzaETH MAP v2, eğrisel Frenet, adaptif tutuş & şehir A*
│   ├── adaptive_friction.py  # Saf-sensör OnlineFrictionEstimator (understeer + spinout tespiti)
│   └── city_router.py        # CityRoadGraph & dinamik A* rota/detour planlayıcı (BFMC/Carolo-Cup)
├── scripts/install_official_sims.py # DonkeySimWin, AutoDRIVE & F1TENTH Gym kurulumu
├── scripts/setup_autodrive.py # AutoDRIVE Docker/Unity kurulum doğrulama
├── scripts/unseen_track_benchmark.py # Görülmemiş Fourier prosedürel pist saf LiDAR stres benchmark'ı
├── scripts/robustness_matrix.py # Domain Randomization ışık x lastik tutuşu matrisi & HTML heatmap
├── scripts/multi_map_f1tenth_bench.py # Çoklu F1TENTH haritası MAP vs LQR vs Pure-Pursuit & Frenet benchmark'ı
├── scripts/championship_benchmark.py # 4 pist + 2-rakipli saf-sensör Şampiyonluk yarış benchmark'ı
├── scripts/sysid_calibrate.py # JSONL telemetriden otomatik araç fizik SysID kalibrasyonu
├── scripts/reference_certification.py # 7 eksenli Dünya Referansı (20 yarış + CPU + SysID) sertifikasyon paketi
├── benchmarks/reference_certification.json # Doğrulanmış 7 eksenli dünya referansı sertifikasyon çıktısı
├── headless_eval.py          # Tur süresi / çarpışma raporu
├── CHANGELOG.md              # Sürüm geçmişi (Keep a Changelog / SemVer)
├── tests/                    # Kapsamlı pytest test paketi
├── online_competitions/      # Yarışma adaptörleri
├── Dockerfile
├── docker-compose.yml
├── docker-compose.autodrive.yml
└── autodrive_devkit.sh
```
