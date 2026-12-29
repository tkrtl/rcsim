<div align="center">

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-30363d?style=flat-square" alt="English"></a>
  <a href="README.tr.md"><img src="https://img.shields.io/badge/Dil-T%C3%BCrk%C3%A7e-00d8ff?style=flat-square" alt="Türkçe"></a>
</p>

<img src="docs/media/hero_banner.png" alt="Otonom RC Yarış Yığını Kapak Görseli" width="100%">

<br/>

<p>
  <a href="https://github.com/tkrtl/rcsim/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/tkrtl/rcsim/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI" alt="CI Durumu"></a>
  <img src="https://img.shields.io/badge/S%C3%BCr%C3%BCm-v8.3.4-1f6feb?style=for-the-badge" alt="v8.3.4">
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/C%2B%2B17-Hot--Core%2072x-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++17 Hot-Core 72x">
  <img src="https://img.shields.io/badge/C%2B%2B17-Box--iLQR%200.14ms-ff6b00?style=for-the-badge" alt="C++17 Box-iLQR 0.14ms">
  <img src="https://img.shields.io/badge/ONNX-CUDA%20Graph%20%7C%20TRT-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/F1TENTH-12.5%20m%2Fs%20Sertifikal%C4%B1-00d8ff?style=for-the-badge" alt="12.5 m/s Sertifikalı">
  <img src="https://img.shields.io/badge/25%2F25%20Yar%C4%B1%C5%9F-0%20%C3%87arp%C4%B1%C5%9Fma-10b981?style=for-the-badge" alt="0 Çarpışma">
  <img src="https://img.shields.io/badge/Saf--Sens%C3%B6r-S%C4%B1f%C4%B1r%20Oracle-a371f7?style=for-the-badge" alt="Saf-Sensör">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Lisans-GPLv3-blue?style=for-the-badge" alt="Lisans: GPL v3"></a>
</p>

<p>
  <b><a href="#-canl%C4%B1-demolar--galeri">Demolar</a></b> ·
  <b><a href="#-%C5%9Fampiyona-sonu%C3%A7lar%C4%B1">Sonuçlar</a></b> ·
  <b><a href="#-sistem-mimarisi">Mimari</a></b> ·
  <b><a href="#-desteklenen-platformlar--yar%C4%B1%C5%9Fmalar">Platformlar</a></b> ·
  <b><a href="#-h%C4%B1zl%C4%B1-ba%C5%9Flang%C4%B1%C3%A7">Kurulum</a></b> ·
  <b><a href="#-teknik-referans">Referans</a></b>
</p>

</div>

---

<table>
<tr>
  <td align="center" width="25%">
    <h3>⚡ 12.5 m/s</h3>
    <sub>Spielberg, Monza, Austin ve Budapest pistlerinde sertifikalı — F1TENTH Gym referansından <b>11.74 sn'ye kadar daha hızlı</b>.</sub>
  </td>
  <td align="center" width="25%">
    <h3>🛡️ 0 Çarpışma</h3>
    <sub>Çoklu seed, MPCC, PL-ICP SLAM, güçlü H2H, gizli kaygan zemin (<code>μ=0.65</code>), BFMC A* ve sensör arızası dahil <b>25 / 25</b> yarış tertemiz.</sub>
  </td>
  <td align="center" width="25%">
    <h3>⏱️ &lt; 0.55 ms</h3>
    <sub>Medyan CPU kontrol ve SLAM döngüsü: MAP v2 <code>0.097 ms</code>, DARE LQR <code>0.107 ms</code>, Numba AMCL <code>0.444 ms</code>.</sub>
  </td>
  <td align="center" width="25%">
    <h3>👁️ %100 Saf-Sensör</h3>
    <sub><code>oracle_rival=false</code> — yalnızca LiDAR, kamera ve IMU. Sıfır ground-truth sızıntısı, sıfır harita ezberi.</sub>
  </td>
</tr>
</table>

> **`v8.3.4` Sürümü** — fiziksel 1:10 donanım açılışına hazır **`v8.3.0` Software Freeze** çekirdeği (bkz. [`docs/HARDWARE_HANDOFF.md`](docs/HARDWARE_HANDOFF.md)), **`v8.3.1`** canlı Web 3B ↔ C++17 `F1TenthBrain` köprüsü, **`v8.3.2`** **Dark Motorsport Pit-Wall 3 sütunlu Web 3B kokpiti + Launcher GUI entegrasyonu**, **`v8.3.3`** **temiz RealSense kamera renderı, yaylı takip kamerası & toplu C++17 rakip RC araçları** ve **`v8.3.4`** **asimetrik koridor yarı genişlikleri, sıkışma korumalı geri kurtarma, apeks hizalı koniler & yenilenen RTX 4060 GPU vitrin medyası** üzerine kuruludur. **4 tam izole yarış arenası** (`f1tenth`, `open_track`, `donkey`, `urban`), **ince ayarlı C++17 7-durumlu Pacejka Stage-Wise Riccati Box-iLQR / SQP-MPCC** (**`0.136 ms` p50**, **`0.159 ms` p95**, Python OSQP'ye göre **`11.38×` daha hızlı** — Monza `46.00 s` ve Austin `51.93 s`'de OSQP'den hızlı), **C++17 AMCL + 2B PL-ICP + %100 saf-C++17 ROS 2 Humble düğümü** (CI'da `colcon build` doğrulamalı), **canlı kanıtlanmış Stackelberg/IBR H2H Planlayıcı** (`533` içeriden dalış, `62` switchback, `77` dışarıdan geçiş, `0` çrp.), **4-turlu ILC**, **2B QP CBF**, **GGV Minimum-Süre Çizgi**, **Frenet IMM Rakip Tahmincisi**, **canlı `μ̂` EKF adaptasyonu** ve **7 çekirdekli C++17 sıcak çekirdek** (**72×'e kadar daha hızlı**).

---

## 🎬 Canlı Demolar &amp; Galeri

<table>
<tr>
  <td width="50%" align="center">
    <img src="docs/media/demo_web3d.gif" alt="v8.3.4 Pit-Wall Web 3B Simülatörü canlı C++17 Box-iLQR INSIDE_DIVE geçişi ve 8.0 m/s sürüş" width="100%">
    <br/><sub><b>Pit-Wall Web 3B (<code>roboracer_f1tenth</code>)</b> — Geniş 2 sütunlu kokpit (RealSense 640×640 + CUDA YOLO11n 50 FPS, 2B radar, canlı <b>C++17 Box-iLQR</b> <code>35–41 µs</code>), temiz <b><code>INSIDE_DIVE</code></b> geçişi ve <b><code>8.0 m/s</code></b> viraj sürüşü</sub>
  </td>
  <td width="50%" align="center">
    <img src="docs/media/demo_donkeycar.gif" alt="DonkeyCar Unity canlı otonom sürüş demosu" width="100%">
    <br/><sub><b>DonkeyCar Unity (<code>roboracingleague_1</code>)</b> — TCP 9091 canlı otonom sürüş, BEV şerit takibi ve koni kaçınma</sub>
  </td>
</tr>
<tr>
  <td width="50%" align="center">
    <img src="docs/media/demo_autodrive.gif" alt="AutoDRIVE 2026-IROS canlı köprü ve telemetri HUD demosu" width="100%">
    <br/><sub><b>AutoDRIVE 2026-IROS (Port 4567)</b> — <b>92+ FPS</b> ve <b>5.8 ms</b> YOLO11 ile canlı WebSocket köprüsü ve OpenCV HUD</sub>
  </td>
  <td width="50%" align="center">
    <img src="docs/media/screenshot_launcher.png" alt="v8.3.4 Dark Motorsport Başlatıcı Arayüzü" width="100%">
    <br/><sub><b>Dark Motorsport Başlatıcı (<code>v8.3.4</code>)</b> — Tek tık Pit-Wall Web 3B presetleri, C++17 çekirdek durumu, ROS 2, telemetri kaydı ve testler</sub>
  </td>
</tr>
<tr>
  <td colspan="2" align="center">
    <img src="docs/media/screenshot_sim_hud.png" alt="BFMC Akıllı Şehir 3B Kamera, YOLO11, BEV ve LiDAR HUD" width="90%">
    <br/><sub><b>BFMC Akıllı Şehir HUD</b> — 3B kamera + Cascade YOLO11 tespiti, HLS/Sobel BEV şerit pencereleri, 270° LiDAR koridoru ve canlı grafikler</sub>
  </td>
</tr>
</table>

---

## 🏆 Şampiyona Sonuçları

Aşağıdaki tüm metrikler doğrudan [`benchmarks/championship_results.json`](benchmarks/championship_results.json) ve [`benchmarks/reference_certification.json`](benchmarks/reference_certification.json) çıktılarından (`oracle_rival=false`, sıfır çarpışma) alınmıştır.

<p align="center">
  <img src="docs/media/chart_lap_times.png" alt="4 Pist F1TENTH Şampiyona Tur Süreleri" width="100%">
</p>

| Pist | 1. Tur (SLAM) | Gym Ref | **2. Tur (12.5 m/s)** | Gym Ref Farkı | 2 Rakip H2H | Çoklu Seed Aralığı | MAP v2 (11.5 m/s) | Çarpışma |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spielberg** | `65.95 s` | `45.05 s` | **`35.99 s`** | **`-9.06 s`** | `45.72 s` | `35.79–35.99 s` | `37.06 s` | **0** |
| **Monza** | `85.23 s` | `55.68 s` | **`43.94 s`** | **`-11.74 s`** | `48.86 s` | `43.63–44.08 s` | `45.19 s` | **0** |
| **Austin** | `93.99 s` | `59.02 s` | **`51.11 s`** | **`-7.91 s`** | — | `51.11–53.14 s` | `51.74 s` | **0** |
| **Budapest** | `77.76 s` | `53.82 s` | **`45.28 s`** | **`-8.54 s`** | — | `45.28–46.20 s` | `45.77 s` | **0** |

> Eşit **6.5 m/s** standart kıyaslamasında (0 çarpışma) **MAP** hem **DARE LQR** hem **Pure-Pursuit** önünde 1. sıradadır: Spielberg (`53.52 s` / `53.75 s` / `53.99 s`), Monza (`69.01 s` / `69.24 s` / `69.32 s`).

<p align="center">
  <img src="docs/media/raceline_heatmap.png" alt="Spielberg ve Monza Minimum-Curvature QP Optimize Yarış Çizgisi" width="100%">
</p>

<p align="center">
  <img src="docs/media/chart_cpu_latency.png" alt="7 Çekirdekli C++17 Sıcak Çekirdek Gecikme ve Hızlanma (1.000 İterasyon)" width="100%">
</p>

### 11 Eksenli Dünya Referansı Sertifikasyonu (`25/25` Yarış · `0` Çarpışma)

| # | Eksen | Koşul | Doğrulanan Sonuç | Durum |
| :-: | :--- | :--- | :--- | :-: |
| 1 | **Çoklu-Seed LQR** | 4 pist × 3 seed (`42, 7, 101`) @ `12.5 m/s` | `12/12` tamamlandı, `0` çarpışma | ✅ |
| 2 | **MAP v2** | 4 pist @ `11.5 m/s`, aktif yaw sönümleme | `4/4` tamamlandı, `0` çarpışma | ✅ |
| 3 | **Gizli Düşük Tutuş** | Spielberg `μ = 0.65` (sıfır oracle) | `61.49 s`, `μ̂ = 0.491`, `speed_scale = 0.684`, `0` çrp. | ✅ |
| 4 | **Sim-to-Real Arıza** | `9.0 m/s`, `2.5 cm` gürültü, `%3` dropout, `20 ms` gecikme | `43.98 s`, `0` çarpışma | ✅ |
| 5 | **Eğrisel Frenet H2H** | 2 saf-sensör AI rakip @ `12.5 m/s` | Spielberg `43.94 s`, Monza `63.75 s`, `0` çrp. | ✅ |
| 6 | **CPU RT Bütçesi** | Çekirdek başına 250 sıcak iterasyon | MAP `p50 0.095 ms`, LQR `0.107 ms`, AMCL `0.431 ms`, Frenet `0.538 ms`, MPCC `1.360 ms` | ✅ |
| 7 | **SysID Geri-Çatım** | Otomatik JSONL telemetri kalibrasyonu | `μ = 0.8797` (`%0.03` hata), `a_max/a_brake/τ_v = %0.0` | ✅ |
| 8 | **MPCC Solo** | Spielberg @ `12.5 m/s` (kayan ufuklu) | `41.36 s`, `p50 = 1.36 ms`, `0` çrp. | ✅ |
| 9 | **PL-ICP + Pose-Graph SLAM** | Gürültülü odom Spielberg (sıfır GT) | `odom ATE 5.45 m → 0.325 m` (`-%94`), `1` döngü kapanışı, `42.65 s`, `0` çrp. | ✅ |
| 10 | **Güçlü Rakip H2H** | 2 saf-sensör AI rakip @ `0.82×` hız (`rival_crashes = {}`) | `50.35 s`, `0` çrp. | ✅ |
| 11 | **BFMC A* & Çoklu-Sensör S2R** | Canlı A* yönlendirme + kamera düşüşü/bulanıklık & enkoder arızası | `0` çarpışma | ✅ |

---

## 🧩 v8.0.0 — İzole Yarış Arenaları, OSQP SQP-MPCC &amp; C++17 Sıcak Çekirdek

### 4 Tam İzole Yarış Arenası (Sıfır Modül Sızıntısı)

| Arena | Giriş Beyni | Çekirdek Yığın | Dışlanan Şişkinlik (Test Korumalı) | Canlı Sonuç |
| :--- | :--- | :--- | :--- | :--- |
| **`f1tenth`** | `arenas/f1tenth/f1tenth_brain.py` (+ `ros2_node.py`) | 6-Durum EKF, `LidarSafetyShield`, `OnlineFrictionEstimator`, SQP-MPCC / MPCC / MAP / LQR | `cv2`, `onnxruntime`, BEV, `city_router` yok | `18/18` yarış, `0` çarpışma |
| **`open_track`** | `arenas/open_track/open_track_brain.py` | 2B top-hat BEV + Tek-Ackermann `4S-DARE-LQR` + `ObservationDelayCompensator` + `LidarSafetyShield` | YOLO/`onnxruntime`, MPCC, SQP, MAP, `city_router`, Donkey yok | **Unity 6.7 Nürburgring 45 sn:** `%97.6` çift çizgi, `%0.0` çizgisiz, `0` çrp., `0` YOLO |
| **`donkey`** | `arenas/donkey/donkey_brain.py` | Simetrik 2B sırt filtresi + BEV yedeği + opsiyonel `LidarSafetyShield` / takılabilir dedektör | Varsayılan `onnxruntime`, MPCC, SQP, MAP, DARE-LQR, `slam_mapper` yok | Alt süreç izolasyonu doğrulandı |
| **`urban`** | `arenas/urban/urban_brain.py` | `CoreRacingBrain` (YOLO11 + tabela FSM + BEV) + opsiyonel `CityRoadGraph` A* | Mevcut şehir içi &amp; BFMC varsayılanları korundu | `5/5` eval `0` çrp. (`110.0 A` BEV) |

### F1TENTH Çoklu Pist Kıyaslaması: MAP vs MPCC vs OSQP SQP-MPCC

[`benchmarks/f1tenth_sqp_benchmark.json`](benchmarks/f1tenth_sqp_benchmark.json) çıktısı — bağımsız **OSQP 1.1.3** çözüm gecikmesi (200 iterasyon): **`p50 = 1.658 ms`**, **`p95 = 1.983 ms`**, **`p99 = 2.105 ms`**, **`fallback_count = 0`**. Toplam **18/18** yarış **0 çarpışma** ile tamamlandı.

| Senaryo | MAP (2. Tur) | MPCC (2. Tur) | **OSQP SQP-MPCC (2. Tur)** | EKF Red |
| :--- | :---: | :---: | :---: | :---: |
| **Spielberg (Kuru)** | `38.26 s` | `56.32 s` | **`38.14 s`** | `0 / 0 / 0` |
| **Monza (Kuru)** | `51.45 s` | **`44.73 s`** | `46.56 s` | `0 / 0 / 0` |
| **Austin (Kuru)** | `59.37 s` | **`53.40 s`** | `54.63 s` | `0 / 0 / 0` |
| **Budapest (Kuru)** | `48.83 s` | `59.71 s` | **`47.34 s`** | `0 / 0 / 0` |
| **Spielberg (Islak, `μ=0.65`)** | `68.60 s` | `46.67 s` | **`44.19 s`** | `99 / 90 / 55`* |
| **Spielberg (H2H, 2 Rakip)** | **`44.22 s`** | `47.94 s` | `46.59 s` | `0 / 0 / 0` |

> *Islak zemin notu: `μ=0.65` Spielberg testinde EKF kuru `mu_nom=1.0489` ile koştuğu için `55–99` kayma kaynaklı ölçüm reddi oluştu; üç kontrolcü de 2/2 turu `0` çarpışmayla tamamladı.*

### Derlenmiş C++17 Sıcak Çekirdek — 7 Çekirdeğin Tamamı (`cpp_core/` + `core/cpp_bridge.py`, `use_cpp="auto"`)

`python cpp_core/build_native.py` ile yerelde derlenir (Windows/Linux/macOS'ta `ziglang` veya sistem `g++`/`clang++`, `-O3 -std=c++17 -Wall -Wextra -Werror`, `rcsim_version() = "2.0.0-cpp17"`, `590.0 KiB`). [`benchmarks/tier_s_benchmark.json`](benchmarks/tier_s_benchmark.json) üzerinden **1.000 iterasyon** ölçümü, Python ile **`< 1e-4` sayısal parite** (`tests/test_cpp_core_parity.py`, `tests/test_tier_s_stack.py`, `tests/test_v82_championship.py`):

| Çekirdek Modül | Python (µs) | **C++17 (µs)** | **Hızlanma** |
| :--- | :---: | :---: | :---: |
| **`ekf_predict`** (6-durum, canlı `μ̂`, 2×2 implicit Jakobyen) | `115.59 µs` | **`1.61 µs`** | **`71.71×`** |
| **`dare_lqr_4state`** (Tek-Ackermann çevrimiçi DARE) | `94.95 µs` | **`4.75 µs`** | **`20.00×`** |
| **`safety_shield_270rays`** (FTG + Disparity + TTC) | `542.61 µs` | **`12.54 µs`** | **`43.29×`** |
| **`sqp_mpcc_7state`** (Riccati Box-iLQR vs Python OSQP `p50`) | `1548.35 µs` | **`136.10 µs`** (`p95: 159.40 µs`) | **`11.38×`** |
| **`cbf_safety_filter`** (2B QP Dykstra duvar/rakip bariyeri) | `25.60 µs` | **`2.37 µs`** | **`10.81×`** |
| **`amcl_200particles`** (Likelihood-field skorlayıcı vs NumPy) | `190.03 µs` | **`120.84 µs`** | **`1.57×`** |
| **`pl_icp_scan_match`** (2B hibrit PL-ICP vs Python) | `692.70 µs` | **`59.09 µs`** | **`11.72×`** |

### v8.3.0 Software Freeze — Tier S Tam-Yığın F1TENTH Sonuçları (`8/8` Başarılı · `0` Çarpışma)

İnce ayarlı `sqp_mpcc_cpp` (Stage-Wise Riccati Box-iLQR) + canlı `μ̂` EKF + GGV Minimum-Süre Çizgi + 95. yüzdelik 12-Sektör ILC + Frenet IMM Rakip Tahmincisi + 2B QP CBF + Stackelberg H2H planlayıcı ([`benchmarks/tier_s_benchmark.json`](benchmarks/tier_s_benchmark.json)):

| Senaryo | 1. Tur (SLAM) | **En İyi Tur (v8.3.0)** | Δ vs v8.2.0 | Ort. / Maks. Hız | Kest. `μ̂` | Not | Çrp. |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Spielberg (Kuru, ILC)** | `65.81 s` | **`38.40 s`** | **`-0.65 s`** | `6.475 / 11.490 m/s` | `0.8370` | LQR'den (`38.74 s`) hızlı | **0** |
| **Monza (Kuru)** | `85.53 s` | **`46.00 s`** | **`-1.64 s`** | `6.708 / 11.500 m/s` | `1.0077` | OSQP'den (`46.56 s`) hızlı | **0** |
| **Austin (Kuru)** | `94.23 s` | **`51.93 s`** | **`-4.87 s`** | `5.617 / 11.499 m/s` | `1.0368` | OSQP &amp; LQR'den hızlı | **0** |
| **Budapest (Kuru)** | `77.97 s` | **`47.62 s`** | **`-5.05 s`** | `6.214 / 10.822 m/s` | `0.7962` | `mt_delta = -0.3688 s` | **0** |
| **Spielberg (Islak, `μ=0.65`)** | `66.04 s` | **`57.31 s`** | `+12.09 s` | `5.525 / 8.876 m/s` | `0.6124` | Saf-sensör kaygan zemin | **0** |
| **Spielberg (H2H, 2 Rakip)** | `67.21 s` | **`46.50 s`** | `+0.10 s` | `5.944 / 10.764 m/s` | `0.8021` | Saf-sensör 2 rakip geçiş | **0** |
| **Spielberg (H2H, Bloklayan, 3 tur)** | `80.32 s` | **`39.02 s`** | *yeni* | `4.633 / 11.284 m/s` | `0.9274` | `533` Dive · `62` Switch · `77` Out | **0** |
| **Spielberg (4-Tur ILC Kanıtı)** | `65.81 s` | **`38.40 s`** | *yeni* | `7.213 / 11.490 m/s` | `0.7717` | `[65.81, 38.40, 41.67, 41.79]` | **0** |

> *Mimari &amp; CI notu: Python koşucuları **hibrit** çalışır (`use_cpp="auto"` 7 C++17 çekirdeği otomatik etkinleştirir); `cpp_core/ros2_f1tenth_cpp/` ise GitHub Actions `ros2-cpp-build` job'ı ile `ros:humble-ros-base` container'ında derlenen **%100 saf-C++17** ROS 2 Humble düğümüdür. Fiziksel araç devreye alma listesi: [`docs/HARDWARE_HANDOFF.md`](docs/HARDWARE_HANDOFF.md).*

---

## 🧠 Sistem Mimarisi

```mermaid
flowchart LR
  subgraph SENSORS["Sensörler"]
    CAM["Kamera (RGB / 87° HFOV)"]
    LID["270° 2B LiDAR"]
    IMU["IMU / Odom / Hız"]
  end

  subgraph PERC["Algılama & Füzyon"]
    YOLO["Cascade YOLO11 (14 + 10 sınıf)"]
    BEV["BEV Şerit Takibi (HLS + Sobel)"]
    RIV["LidarRivalTracker + Despiker"]
  end

  subgraph PLAN["SLAM & Planlama"]
    AMCL["Numba Augmented-MCL"]
    QP["Min-Curvature QP + GGV"]
    FRN["Eğrisel Frenet Sollama (7 yay)"]
    ASTAR["Şehir A* Yönlendirici (BFMC)"]
  end

  subgraph CTRL["Kontrol & Adaptasyon"]
    LQR["Skaler DARE LQR (0.107 ms)"]
    MAP["MAP v2 (0.097 ms)"]
    GRIP["Canlı Tutuş Kestiricisi"]
    SEM["Semantik Kural Makinesi"]
  end

  subgraph OUT["Hedef Platformlar"]
    F1["F1TENTH Gym"]
    AD["AutoDRIVE 2026-IROS"]
    DK["DonkeyCar Unity"]
    ROS["ROS 2 Düğümü"]
    HW["ESP32 CRC-16 UART"]
  end

  CAM --> YOLO & BEV
  LID --> RIV & AMCL & FRN
  IMU --> AMCL & GRIP
  YOLO & BEV --> SEM
  AMCL --> QP --> LQR & MAP
  RIV --> FRN --> LQR & MAP
  ASTAR --> LQR
  GRIP --> QP & LQR & MAP
  SEM --> LQR & MAP
  LQR & MAP --> F1 & AD & DK & ROS & HW
```

---

## 🌍 Desteklenen Platformlar &amp; Yarışmalar

| Platform / Profil | Protokol / Arayüz | Öne Çıkan Özellikler |
| :--- | :--- | :--- |
| **F1TENTH Gym** | Yerel Python (`--slam-racing`) | 2 fazlı SLAM + Min-Curvature QP + MAP v2 / DARE LQR + 2 rakipli eğrisel Frenet H2H |
| **AutoDRIVE 2026-IROS** | WebSocket / Socket.IO (`:4567`) | Doğrudan Unity köprüsü, negatif gazla aktif frenleme, 0.30 sn LiDAR watchdog |
| **DonkeyCar Unity** | TCP (`:9091`) | Otomatik yeniden bağlanma, `SO_KEEPALIVE`, BEV şerit + Disparity Extender |
| **ROS 2 Evrensel Düğüm** | `autodrive` / `f1tenth` | `--race-phase`, `--use-sim-time`, `BEST_EFFORT` QoS, 0.30 sn deadman watchdog |
| **Three.js 3B Web Sim** | HTTP/1.1 (`:8080/web/`) | Dark Motorsport **Pit-Wall** 3 sütunlu kokpit (sabit 3 sekmeli Mühendislik Paneli, sabit 2B radar, temiz RealSense kamera, canlı C++17 ana araç `/api/f1tenth_step` & toplu C++17 rakip havuzu `/api/f1tenth_rivals_step`), Launcher CLI/preset bağlantıları, 30 Hz JPEG ONNX, Ghost-Car JSONL |
| **`bfmc_smart_city`** | `competition_env.py` | İki şeritli şehir, dinamik A* detour, DUR/ışık/yaya/park canlı hakem |
| **`roboracer_f1tenth`** | `competition_env.py` | Yüksek hızlı zamana karşı ve H2H AI rakipler, tanh/sürtünme elipsi fiziği |
| **`carolo_cup`** | `competition_env.py` | Beyaz şerit disiplini, engel geçişi, yaya geçidi ve DUR tabelası denetimi |
| **Fiziksel 1:10 RC** | ESP32 Seri (`16-bayt CRC-16`) | `sysid` JSONL kalibrasyon aracı, donanıma hazır güvenli duruş paketi |

---

## 🚀 Hızlı Başlangıç

### Windows 11 + RTX / CUDA 12 (Önerilen)

```powershell
# 1. Python 3.10 sanal ortamını oluşturun
py -3.10 -m venv .venv

# 2. Windows GPU bağımlılıklarını kurun (pip CUDA 12 DLL'leriyle onnxruntime-gpu)
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt

# 3. Ortamı, CUDA sağlayıcısını ve ONNX modellerini doğrulayın
.\run_windows.ps1 doctor
```

> **Tek tıkla GUI:** **`START_LAUNCHER.bat`** dosyasına çift tıklayarak (veya `.\run_windows.ps1 launcher`) tüm simülatörleri, ROS 2 düğümünü, telemetri kaydını ve doğrulama araçlarını Dark Motorsport arayüzünden yönetebilirsiniz.

### Linux / Genel Kurulum

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python orchestrator.py doctor
```

### Öne Çıkan Komutlar

```bash
python main.py --profile bfmc_smart_city --realism realistic --pure-onnx
python f1tenth_gym_runner.py --map Spielberg --rivals 2 --slam-racing --race-profile championship
python run_web.py                                    # http://127.0.0.1:8080/web/
python run_web.py --profile roboracer_f1tenth --track-aware
python orchestrator.py reference-cert --save-json benchmarks/reference_certification.json
python orchestrator.py full-verify --quick
```

---

## 📚 Teknik Referans

<details>
<summary><b>Kanonik ONNX Modeller ve 14 Tespit Sınıfı</b></summary>

| Dosya | Görev | Girdi | Sınıf |
| :--- | :--- | :---: | :---: |
| `models/best_detector.onnx` | 1. kademe ana dedektör | `768×768` | 14 |
| `models/best_sign_cls.onnx` | 2. kademe tabela/ışık doğrulayıcı | `128×128` | 10 |

- **1. Kademe sınıflar:** `0: rc_car`, `1: box_obstacle`, `2: traffic_cone`, `3: pedestrian`, `4: sign_stop`, `5: sign_crosswalk`, `6: sign_parking`, `7: sign_priority`, `8: sign_highway_entry`, `9: sign_highway_exit`, `10: sign_no_entry`, `11: traffic_light`, `12: road_line_marking`, `13: zebra_crossing`
- **2. Kademe ışık durumları:** `light_red` (14), `light_yellow` (15), `light_green` (16)
- Tüm modüller bu dosyaları merkezi `config.yaml` (`RC_SIM_CONFIG`) üzerinden okur.
- Hızlandırma: asenkron çıkarım iş parçacığı, `ORT_ENABLE_ALL`, kalıcı GPU `OrtValue` + `IOBinding` + CUDA Graph ve isteğe bağlı FP16 TensorRT motor önbelleği (`RC_SIM_ENABLE_TRT=1`) + otomatik CUDA/CPU geri dönüşü.

</details>

<details>
<summary><b>Orkestratör, Windows CLI ve Değerlendirme Komutları</b></summary>

```powershell
# PowerShell başlatıcıları (CMD eşdeğeri: run_windows.bat)
.\run_windows.ps1 launcher
.\run_windows.ps1 install-sims --all
.\run_windows.ps1 autodrive-live
.\run_windows.ps1 donkey-live --scene roboracingleague_1
.\run_windows.ps1 f1tenth-live --map Spielberg --rivals 1 --slam-racing
.\run_windows.ps1 ros2 --mode autodrive --race-phase qualification --self-test
.\run_windows.ps1 web
.\run_windows.ps1 competition --quick --use-onnx
.\run_windows.ps1 unseen-tracks --quick
.\run_windows.ps1 sim-to-real --json
.\run_windows.ps1 benchmark --frames 100
.\run_windows.ps1 test
.\run_windows.ps1 full-verify --quick
```

```bash
# Merkezi CLI (orchestrator.py)
python orchestrator.py doctor
python orchestrator.py test
python orchestrator.py eval --quick --baseline benchmarks/baseline.json
python orchestrator.py robustness --quick --html eval_outputs/robustness.html
python orchestrator.py f1tenth-bench --quick
python orchestrator.py championship-bench --max-speed 12.5 --save-json benchmarks/championship_results.json
python orchestrator.py reference-cert --save-json benchmarks/reference_certification.json
python orchestrator.py sysid --in logs/run.jsonl
python orchestrator.py competition --use-onnx --realism realistic
python orchestrator.py visual-eval --quick
python orchestrator.py unseen-tracks --quick
python orchestrator.py sim-to-real --json
python orchestrator.py full-verify --quick

# Telemetri ve Replay
python main.py --profile carolo_cup --realism realistic --record-telemetry logs/carolo.jsonl
python main.py --replay-telemetry logs/carolo.jsonl
python telemetry_recorder.py logs/carolo.jsonl --html eval_outputs/telemetry_report.html

# Fiziksel ESP32 UART (Linux: /dev/ttyUSB0, Windows: COM3)
python main.py --serial-port /dev/ttyUSB0
```

</details>

<details>
<summary><b>Docker ve NVIDIA GPU Container Kurulumu</b></summary>

```bash
docker compose up autodrive_agent
docker compose up f1tenth_agent
DONKEY_SIM_HOST=127.0.0.1 docker compose up donkeycar_agent

# AutoDRIVE RoboRacer 2026-IROS Unity WebSocket 4567
python autodrive_direct_bridge.py --mode server --launch-sim --show-hud
docker compose -f docker-compose.autodrive.yml up

# GPU container (önce derleyin: docker compose build)
docker run --rm -it --gpus all --net=host --ipc=host \
  tr_autonomous/universal_racing_stack:latest
```

İmaj `models/`, `config.yaml`, `control_modules/`, `hardware/`, `perception_modules/`, `scripts/`, köprüler ve `assets/` dosyalarını içerir; `~/.bashrc` dosyasını değiştirmeden `autodrive_devkit.sh` ile başlar. Ayrıntılı online yarışma rehberi için [ONLINE_YARIS_REHBERI.md](ONLINE_YARIS_REHBERI.md) dosyasına bakın.

</details>

<details>
<summary><b>Dayanıklılık, Sim-to-Real ve Fizik Ayrıntıları</b></summary>

- **Gerçekçi 1:10 Fizik (`RealismConfig`):** Smooth `tanh` yanal lastik doygunluğu, eşleşik boylamsal/yanal sürtünme elipsi, zaman-enterpolasyonlu ESC/servo gecikmesi, hızlanma/fren pitch (squat/dive), IMU/enkoder/ToF sensörleri, 3-daireli `rc_car` kapsül `LiDAR2D` taraması ve duvar sonrası yeniden projeksiyon.
- **BEV Şerit Takipçisi (`perception_modules/bev_lane_tracker.py`):** Satır-bazlı 1B yatay top-hat filtresi ve yatay şerit bastırma ile çapraz gölge, parlama ve zebra çizgilerine karşı dayanıklıdır (`bev_white_line`: **110.0 / Grade A** hakem puanı).
- **Sim-to-Real Katmanı (`sim_to_real_harness.py`):** `SensorLatencyBuffer`, LiDAR gürültü/dropout enjeksiyonu, servo ölü-bölge/lag/slew limitleri ve `DynamicSlipEstimator` (understeer + simetrik oversteer telafisi).
- **Domain Randomization Matrisi (`scripts/robustness_matrix.py`):** 4 ışık önayarı (`daylight_hall`, `glare`, `dim_indoor`, `fog`) × `tire_grip_mu ∈ {0.55, 0.75, 0.90}` × `fusion`/`core` ile koyu tema HTML ısı haritası.
- **ESP32 Seri Köprü (`hardware/esp32_serial.py`):** CRC-16/CCITT-FALSE doğrulamalı 16 baytlık ikili UART çerçeveleme ve otomatik güvenli duruş paketleri.

</details>

<details>
<summary><b>Dosya Yapısı</b></summary>

```text
rc_autonomous_sim/
├── docs/media/                       # Kapak görseli, social preview, demo GIF'leri ve grafikler
├── core/                             # Sıfır şişkinlikli ortak tipler, EKF, arıza/gecikme, SafetyShield & C++ köprüsü
├── arenas/                           # Tam izole yarış beyinleri (f1tenth, open_track, donkey, urban)
├── cpp_core/                         # C++17 sıcak çekirdek (EKF, 4S-DARE-LQR, SafetyShield, C-ABI & ros2_f1tenth_cpp)
├── unity_tracks/                     # Unity 6.7 Nürburgring GP 1:10 tam kör pist & sensör köprü paketi
├── models/
│   ├── best_detector.onnx            # Kanonik 14 sınıflı 1. kademe YOLO11 dedektör
│   └── best_sign_cls.onnx            # Kanonik 10 sınıflı 2. kademe sınıflandırıcı
├── control_modules/
│   ├── sqp_mpcc_controller.py        # C-core OSQP SQP-RTI MPCC (yumuşak koridor & H2H yarı-uzay)
│   ├── cbf_safety_filter.py          # 2B QP Control Barrier Function (CBF) güvenlik filtresi
│   ├── frenet_rival_predictor.py     # Eğrisel 2-modelli Frenet IMM rakip yörünge tahmincisi
│   ├── min_time_raceline.py          # GGV minimum-süre geç-apex optimizasyonu & 12-sektör ILC
│   ├── four_state_dare_lqr.py        # Tek-Ackermann 4-durumlu çevrimiçi DARE-LQR kontrolcü
│   ├── lqr_mpc.py                    # Tahsisatsız skaler DARE LQR kontrolcüsü
│   ├── map_controller.py             # MAP v2 + Lastik LuT + aktif yaw sönümleme
│   ├── mpcc_controller.py            # Saf-NumPy kayan ufuklu MPCC kontrolcü
│   ├── frenet_overtake.py            # Önbellekli eğrisel 7-yay Frenet sollama planlayıcısı
│   ├── adaptive_friction.py          # Çift modlu saf-sensör OnlineFrictionEstimator
│   ├── h2h_game_planner.py           # Stackelberg/IBR 5 manevralı oyun-teorik H2H planlayıcı
│   └── city_router.py                # CityRoadGraph & dinamik A* detour planlayıcı (BFMC/Carolo-Cup)
├── perception_modules/
│   └── bev_lane_tracker.py           # IPM HLS/Sobel/Top-Hat BEV şerit takipçisi
├── hardware/
│   └── esp32_serial.py               # 16 baytlık CRC-16/CCITT-FALSE ESP32 UART köprüsü
├── benchmarks/
│   ├── baseline.json                 # orchestrator eval regresyon referans tabanı
│   ├── championship_results.json     # 4 pist + 2 rakipli saf-sensör şampiyona sonuçları
│   ├── cpp_core_speedup.json         # C++17 vs Python 1.000 iterasyon hızlanma ölçümü
│   ├── f1tenth_sqp_benchmark.json    # 18 yarışlık MAP vs MPCC vs OSQP SQP-MPCC kıyaslaması
│   ├── tier_s_benchmark.json         # v8.2.0 7 çekirdekli C++17 & 7 yarışlık Tier S F1TENTH raporu
│   └── reference_certification.json  # 11 eksenli (25 yarış + CPU + SysID) sertifikasyon raporu
├── scripts/
│   ├── tier_s_benchmark.py           # v8.2.0 7 çekirdekli C++17 & 7 yarışlık Tier S kıyaslama aracı
│   ├── reference_certification.py    # 11 eksenli dünya referansı sertifikasyon aracı
│   ├── sqp_mpcc_benchmark.py         # OSQP gecikme & 18 yarışlık F1TENTH çoklu pist testi
│   ├── export_unity_track_telemetry.py # Dış CSV -> 1:10 Unity 6.7 pist telemetri aktarıcı
│   ├── race_replay_renderer.py       # OpenCV+NumPy MP4 & 3×2 filmşeridi tekrar oluşturucu
│   ├── championship_benchmark.py     # 4 pist + 2 rakipli şampiyona kıyaslama aracı
│   ├── multi_map_f1tenth_bench.py    # Çoklu harita MAP vs LQR vs Pure-Pursuit & Frenet kıyaslaması
│   ├── sysid_calibrate.py            # JSONL telemetriden otomatik araç fizik SysID kalibrasyonu
│   ├── robustness_matrix.py          # Işık × lastik tutuşu dayanıklılık matrisi & HTML ısı haritası
│   ├── unseen_track_benchmark.py     # Görülmemiş Fourier pistlerde saf LiDAR stres testi
│   ├── install_official_sims.py      # DonkeySimWin, AutoDRIVE & F1TENTH Gym kurulumu
│   └── setup_autodrive.py            # AutoDRIVE Docker/Unity kurulum doğrulayıcı
├── slam_graph.py                     # 2B PL-ICP tarama eşleştirme & SE(2) pose-graph SLAM
├── slam_mapper.py                    # OccupancyGridMapper, Numba Augmented-MCL, Min-Curvature QP raceline
├── core_racing_brain.py              # Ortak asenkron algılama, takip, semantik FSM & kontrol çekirdeği
├── fusion_and_controller.py          # Cascade YOLO11, füzyon, FTG, semantik FSM & UART kontrolcü
├── perception_tracker.py             # AsyncInferenceWorker, TRT FP16 önbelleği, LidarRivalTracker
├── f1tenth_gym_runner.py             # Resmi F1TENTH Gym 2 fazlı SLAM & şampiyona koşucusu
├── autodrive_direct_bridge.py        # AutoDRIVE 2026-IROS WebSocket/Socket.IO 4567 köprüsü
├── donkey_online_client.py           # DonkeyCar TCP 9091 otomatik yeniden bağlanan istemci
├── ros2_online_race_node.py          # Evrensel AutoDRIVE / F1TENTH ROS 2 düğümü
├── competition_env.py                # BFMC / RoboRacer / Carolo-Cup profilleri & hakem motoru
├── track_and_physics.py              # Pist, Ackermann fiziği, kapsül LiDAR & AIRivalDriver
├── camera_3d_renderer.py             # Vektörize 640×640 87° HFOV 3B kamera motoru
├── sim_to_real_harness.py            # Gecikme tamponu, sensör arızaları & DynamicSlipEstimator
├── telemetry_recorder.py             # JSONL kayıt, replay & HTML anomali raporlayıcı
├── sim_hud.py                        # Ortak OpenCV HUD (YOLO + BEV + LiDAR radar)
├── launcher_gui.py                   # Dark Motorsport Tkinter başlatıcı arayüzü
├── orchestrator.py                   # Merkezi CLI orkestratörü
├── run_web.py / web/                 # Three.js 3B WebGL simülatörü & Ghost-Car sunucusu
├── visual_eval_suite.py              # 6 ortamlı 1920×1080 görsel tanı paketi
├── headless_eval.py                  # Headless tur süresi ve çarpışma değerlendirici
├── tests/                            # Kapsamlı pytest test paketi
├── config.yaml / config.py           # Tekil yapılandırma ve yol çözümleyici
├── pyproject.toml                    # Paket meta verisi, Ruff & pytest-xdist ayarları
└── Dockerfile / docker-compose*.yml  # GPU container tanımları
```

</details>

---

## 📚 Akademik Kaynaklar &amp; Atıflar

Bu depodaki tüm kontrol ve planlama modülleri **GPL-3.0-only** lisansı altında geliştirilmiş **bağımsız Python/NumPy ve C++17 uygulamalarıdır** (üçüncü taraf kaynak kodu kopyalanmamıştır). Algoritmik yaklaşımlar ve kıyaslama pist verileri aşağıdaki bilimsel çalışmalara dayanmaktadır:

- **MPCC (Model Predictive Contouring Control):** A. Liniger, A. Domahidi ve M. Morari, *"Optimization-Based Autonomous Racing of 1:43 Scale RC Cars,"* *Optimal Control Applications and Methods*, 36(5):628–647, 2015 — [DOI](https://doi.org/10.1002/oca.2123) · [arXiv:1711.07300](https://arxiv.org/abs/1711.07300) · [Referans Depo (Apache-2.0)](https://github.com/alexliniger/MPCC).
- **OSQP Çözücü (Apache-2.0, GPL-3.0 uyumlu):** B. Stellato, G. Banjac, P. Goulart, A. Bemporad ve S. Boyd, *"OSQP: an operator splitting solver for quadratic programs,"* *Mathematical Programming Computation*, 12(4):637–672, 2020 — [DOI](https://doi.org/10.1007/s12532-020-00179-2).
- **Real-Time Iteration (RTI) SQP:** M. Diehl, H. G. Bock, J. P. Schlöder, R. Findeisen, Z. Nagy ve F. Allgöwer, *"Real-time optimization and nonlinear model predictive control of processes governed by differential-algebraic equations,"* *Journal of Process Control*, 12(4):577–585, 2002.
- **Tam Otonom Yarış Sistemi (AMZ Driverless):** J. Kabzan, M. I. Valls, V. J. F. Reijgwart vd. (A. Liniger, J. Lygeros, R. Siegwart dahil), *"AMZ Driverless: The Full Autonomous Racing System,"* 2019 — [arXiv:1905.05150](https://arxiv.org/abs/1905.05150) *(Böl. 4.1.2 Denk. 4 arıza izolasyonu + ZSMU; Böl. 4.2 Şek. 22 gözlem gecikmesi telafisi)*.
- **Minimum Eğrilikli Yarış Çizgisi QP (TUMFTM):** A. Heilmeier, A. Wischnewski, L. Hermansdorfer, J. Betz, M. Lienkamp ve B. Lohmann, *"Minimum curvature trajectory planning and control for an autonomous race car,"* *Vehicle System Dynamics*, 58(10):1497–1527, 2020 — [DOI](https://doi.org/10.1080/00423114.2019.1631455).
- **Minimum-Süre Yörünge Planlama (TUM):** F. Christ, A. Wischnewski, A. Heilmeier ve B. Lohmann, *"Time-optimal trajectory planning for a race car considering variable tyre-road friction coefficients,"* *Vehicle System Dynamics*, 59(4):588–612, 2021 — [DOI](https://doi.org/10.1080/00423114.2019.1704804).
- **Control Barrier Functions (CBF):** A. D. Ames, S. Coogan, M. Egerstedt, G. Notomista, K. Sreenath ve P. Tabuada, *"Control Barrier Functions: Theory and Applications,"* *IEEE European Control Conference (ECC)*, 2019.
- **Control-Limited DDP / Box-iLQR:** Y. Tassa, N. Mansard ve E. Todorov, *"Control-Limited Differential Dynamic Programming,"* *IEEE ICRA*, 2014.
- **Otonom Yarışta İşbirliksiz Oyun Teorisi:** A. Liniger ve J. Lygeros, *"A Noncooperative Game Approach to Autonomous Racing,"* *IEEE Transactions on Control Systems Technology*, 28(3):884–897, 2020.
- **Augmented-MCL / Likelihood-Field Yerelleştirme:** S. Thrun, W. Burgard ve D. Fox, *Probabilistic Robotics*, MIT Press, 2005 (Böl. 6 &amp; Böl. 8).
- **Interacting Multiple Model (IMM) Filtresi:** H. A. P. Blom ve Y. Bar-Shalom, *"The interacting multiple model algorithm for systems with Markovian switching coefficients,"* *IEEE Transactions on Automatic Control*, 33(8):780–783, 1988.
- **Pist Geometri Verisi (`TUMFTM/racetrack-database`, LGPL-3.0):** `unity_tracks/Nuerburgring_GP_1_10/` paketinde kullanılan merkez çizgisi ve pist genişlik verileri Münih Teknik Üniversitesi (Chair of Automotive Technology, TUMFTM) veritabanından türetilmiştir — [GitHub](https://github.com/TUMFTM/racetrack-database) *(GNU LGPL-3.0, GPL-3.0 uyumlu. "Nürburgring" ve diğer pist adları ilgili sahiplerinin ticari markalarıdır; yalnızca akademik/simülasyon kıyaslaması amacıyla kullanılmıştır, herhangi bir resmi bağ veya onay ifade etmez.)*
- **Model- and Acceleration-based Pursuit (ForzaETH MAP):** J. Becker, N. Imholz, L. Schwarzenbach, E. Ghignone, N. Baumann ve M. Magno, *"Model- and Acceleration-based Pursuit Controller for High-Performance Autonomous Racing,"* *IEEE ICRA*, 2023 — [arXiv:2209.04346](https://arxiv.org/abs/2209.04346).
- **4-Durumlu Çevrimiçi DARE-LQR (Tek-Ackermann uyarlaması):** [zylyehuo/DARE-LQR](https://github.com/zylyehuo/DARE-LQR) (Bölüm 6–11) temel alınarak ön-teker yönlendirmeli Tek-Ackermann Jakobyeni (`v / (L cos²δ_ff)`) ile uyarlanmıştır.
- **PL-ICP &amp; Pose-Graph SLAM:** A. Censi, *"An ICP variant using a point-to-line metric,"* *IEEE ICRA*, 2008; G. Grisetti, R. Kümmerle, C. Stachniss ve W. Burgard, *"A Tutorial on Graph-Based SLAM,"* *IEEE ITS Magazine*, 2(4):31–43, 2010.
- **Follow-The-Gap &amp; Disparity Extender:** V. Sezer ve M. Gokasan, *"A novel obstacle avoidance algorithm: 'Follow the Gap Method',"* *Robotics and Autonomous Systems*, 60(9):1123–1134, 2012; N. Otterness (UNC Chapel Hill), *"The Disparity Extender Algorithm, and F1/10,"* 2019.

---

## ⚖️ Lisans &amp; Atıf

Telif Hakkı © 2026 **Taha Kıratlı**. **[GNU Genel Kamu Lisansı v3.0 (GPL-3.0)](LICENSE)** ile lisanslanmıştır — atıf ve üçüncü taraf bildirimleri için **[NOTICE](NOTICE)** dosyasına bakın.

- **Atıf zorunludur:** Her türlü kopyalama, fork veya sunumda telif/lisans bildirimi ve yazar adı korunmalıdır.
- **Kapalı kaynak kopyalamaya karşı koruma (Copyleft):** Türev veya değiştirilmiş sürümler dağıtıldığında ya da başka bir projeye dahil edildiğinde aynı **GPL-3.0** lisansıyla açık kaynak paylaşılmak zorundadır.
- **Alternatif lisans / özel izin:** Kapalı kaynak, özel yarışma veya ticari kullanım için yazarın yazılı izni gereklidir.

---

<div align="center">
  <sub>Saf-sensör 1:10 otonom yarış için geliştirildi · <a href="CHANGELOG.md">Sürüm Geçmişi</a> · <a href="README.md">English Documentation</a></sub>
</div>
