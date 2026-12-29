# Nürburgring GP-Strecke (1:10) — Unity 6.7 Blind Racing Pack

## Türkçe Kurulum Rehberi (5 Adım)

1. **Unity Hub'da Yeni Proje Aç:**
   - **Unity 6.7 (`6000.x`)** ile **3D (URP)** veya **3D (Built-in Render Pipeline)** şablonu seç *(HDRP seçme)*.
2. **Paketi İçeri Aktar:**
   - `unity_tracks/Nuerburgring_GP_1_10/Assets/RCSimNurb` klasörünü doğrudan Unity projenin `Assets/` klasörünün içine kopyala veya sürükle.
3. **Tek Tıkla Pisti ve 1:10 RC Aracı Oluştur:**
   - Unity üst menüsünden **`RC Sim -> Build Nurburgring GP 1:10`** penceresini aç.
   - Ayarlar:
     - `Barrier Mode = TracksideArmco` (LiDAR + Kamera tam kör yarış) veya `WideRunoff` (geniş kaçış alanlı kamera ağırlıklı test)
     - `Enable 3D Elevation` (`false`: düz 2.5D taban; `true`: ~3.5 m 1:10 eğimli pist)
     - `Strict Blind Mode = true` (**sıfır ground-truth** — Python'a `V1 Position="0 0 0"` gider)
   - **`Build Track & 1:10 RC Car in Scene`** butonuna bas.
4. **Python Otonom Köprüsünü Başlat (İzole `open_track` Arenası — YOLO/ONNX Yok):**
   ```powershell
   cd C:\Users\tkira\Desktop\rc_autonomous_sim
   .\.venv\Scripts\python.exe autodrive_direct_bridge.py --port 4567 --arena open_track --show-hud
   ```
5. **Unity'de `Play` Tuşuna Bas:**
   - Araç otomatik olarak `ws://127.0.0.1:4567` köprüsüne bağlanır ve Nürburgring GP-Strecke'yi **tamamen kör (yalnızca 1080 ışın LiDAR + ön kamera + hız/IMU)** olarak turlar!

---

## English Quick Start

1. Create a **Unity 6.7 (`6000.x`)** project using **3D (URP)** or **3D (Built-in)**.
2. Copy `Assets/RCSimNurb/` into your Unity project's `Assets/` directory.
3. Open **`RC Sim -> Build Nurburgring GP 1:10`**, pick `TracksideArmco` or `WideRunoff`, keep **`Strict Blind Mode`** checked, and click **`Build Track & 1:10 RC Car in Scene`**.
4. Start the Python bridge (isolated `open_track` arena, zero YOLO/ONNX):
   `.\.venv\Scripts\python.exe autodrive_direct_bridge.py --port 4567 --arena open_track --show-hud`
5. Press **Play** in Unity. Zero ground-truth pose or track data ever leaves Unity.

> Re-export or customize track scale/width with:
> `.\.venv\Scripts\python.exe scripts\export_unity_track_telemetry.py --help`

---

## Attribution & License Note

- **Track Geometry Data:** Centerline and track-width coordinates are derived from [**TUMFTM/racetrack-database**](https://github.com/TUMFTM/racetrack-database) (Chair of Automotive Technology, Technical University of Munich), licensed under **GNU LGPL-3.0** (compatible with this repository's `GPL-3.0-only` license).
- **Trademark Disclaimer:** "Nürburgring" and other real-world circuit names are trademarks of their respective owners and are used strictly for academic/simulation benchmarking with no endorsement or affiliation.
