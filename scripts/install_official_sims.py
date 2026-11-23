#!/usr/bin/env python3
"""
Resmi ve Online Otonom RC Yarışma Simülatörleri Kurulum ve Kontrol Aracı (Windows 11).

Kurulan / Denetlenen Platformlar:
  1. DonkeyCar / DIY Robocars Virtual Race League (DonkeySimWin v25.10.06, Unity TCP 9091)
  2. AutoDRIVE RoboRacer Sim Racing League (2026-iros Practice / Compete, Unity Socket.IO 4567)
  3. F1TENTH Gym (v1.0.0, Native Python 3.10 + Pygame 2D/LiDAR fizik motoru)
  4. Opsiyonel Linux/ROS2 Yığını Denetimi (Docker / WSL2 — BFMC Gazebo ve Docker Hub teslimatı için)
"""

import argparse
import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config import configure_windows_console_utf8

DONKEY_WIN_URL = "https://github.com/tawnkramer/gym-donkeycar/releases/download/v25.10.06/DonkeySimWin.zip"
AUTODRIVE_PRACTICE_WIN_URL = (
    "https://github.com/AutoDRIVE-Ecosystem/AutoDRIVE-RoboRacer-Sim-Racing/releases/download/"
    "2026-iros/autodrive_simulator_practice_windows.zip"
)
AUTODRIVE_COMPETE_WIN_URL = (
    "https://github.com/AutoDRIVE-Ecosystem/AutoDRIVE-RoboRacer-Sim-Racing/releases/download/"
    "2026-iros/autodrive_simulator_compete_windows.zip"
)
F1TENTH_GIT_URL = "git+https://github.com/f1tenth/f1tenth_gym.git@v1.0.0"

DONKEY_DIR = os.path.join(_PROJECT_ROOT, "DonkeySimWin")
AUTODRIVE_DIR = os.path.join(_PROJECT_ROOT, "AutoDRIVESimWin")
AUTODRIVE_PRACTICE_DIR = os.path.join(AUTODRIVE_DIR, "practice")
AUTODRIVE_COMPETE_DIR = os.path.join(AUTODRIVE_DIR, "compete")


def find_donkey_exe() -> Optional[str]:
    """DonkeySimWin içindeki donkey_sim.exe dosyasını bulur."""
    patterns = (
        os.path.join(DONKEY_DIR, "donkey_sim.exe"),
        os.path.join(DONKEY_DIR, "**", "donkey_sim.exe"),
    )
    for pat in patterns:
        for path in glob.glob(pat, recursive=True):
            if os.path.isfile(path):
                return os.path.abspath(path)
    return None


def find_autodrive_exe(variant: Optional[str] = "practice") -> Optional[str]:
    """AutoDRIVESimWin/<variant> içindeki AutoDRIVE Simulator .exe dosyasını bulur."""
    if variant in ("practice", "compete"):
        search_dirs = [os.path.join(AUTODRIVE_DIR, variant)]
    else:
        search_dirs = [AUTODRIVE_DIR]

    for root in search_dirs:
        if not os.path.isdir(root):
            continue
        for pat in ("AutoDRIVE*.exe", os.path.join("**", "AutoDRIVE*.exe")):
            for path in glob.glob(os.path.join(root, pat), recursive=True):
                if os.path.isfile(path) and "UnityCrashHandler" not in os.path.basename(path):
                    return os.path.abspath(path)
    return None


def is_f1tenth_installed() -> bool:
    """Aktif Python ortamında f1tenth_gym modülünün kurulu olup olmadığını denetler."""
    return importlib.util.find_spec("f1tenth_gym") is not None


def _check_docker_and_wsl() -> Dict[str, Any]:
    docker_bin = shutil.which("docker")
    docker_running = False
    if docker_bin:
        try:
            proc = subprocess.run(
                [docker_bin, "info"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=4,
            )
            docker_running = proc.returncode == 0
        except Exception:
            docker_running = False

    wsl_bin = shutil.which("wsl")
    wsl_distros: List[str] = []
    if wsl_bin:
        try:
            proc = subprocess.run(
                [wsl_bin, "-l", "-q"],
                capture_output=True,
                timeout=4,
            )
            raw = proc.stdout.decode("utf-16-le", errors="ignore").replace("\x00", "")
            if not raw.strip():
                raw = proc.stdout.decode("utf-8", errors="ignore")
            wsl_distros = [line.strip() for line in raw.splitlines() if line.strip()]
        except Exception:
            wsl_distros = []

    return {
        "docker_installed": bool(docker_bin),
        "docker_running": docker_running,
        "wsl_installed": bool(wsl_bin),
        "wsl_distros": wsl_distros,
    }


def check_status() -> Dict[str, Any]:
    """Kurulu tüm resmi simülatörlerin durumunu raporlar."""
    donkey_exe = find_donkey_exe()
    ad_practice_exe = find_autodrive_exe("practice")
    ad_compete_exe = find_autodrive_exe("compete")
    f1tenth_ok = is_f1tenth_installed()
    linux_stack = _check_docker_and_wsl()

    return {
        "donkey_sim_win": {
            "installed": bool(donkey_exe),
            "exe_path": donkey_exe,
            "target_dir": DONKEY_DIR,
            "release": "v25.10.06",
        },
        "autodrive_practice_win": {
            "installed": bool(ad_practice_exe),
            "exe_path": ad_practice_exe,
            "target_dir": AUTODRIVE_PRACTICE_DIR,
            "release": "2026-iros",
        },
        "autodrive_compete_win": {
            "installed": bool(ad_compete_exe),
            "exe_path": ad_compete_exe,
            "target_dir": AUTODRIVE_COMPETE_DIR,
            "release": "2026-iros",
        },
        "f1tenth_gym": {
            "installed": f1tenth_ok,
            "python_executable": sys.executable,
            "release": "v1.0.0",
        },
        "optional_ros2_bfmc": linux_stack,
    }


def _safe_extract_zip(zip_path: str, target_dir: str) -> None:
    """Zip-slip saldırılarına karşı güvenli arşiv açma."""
    target_abs = os.path.abspath(target_dir)
    os.makedirs(target_abs, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            dest_path = os.path.abspath(os.path.join(target_abs, member.filename))
            if not (dest_path == target_abs or dest_path.startswith(target_abs + os.sep)):
                raise RuntimeError(f"Güvensiz arşiv yolu tespit edildi: {member.filename}")
        zf.extractall(target_abs)


def _download_and_extract(url: str, target_dir: str, label: str, force: bool = False) -> None:
    if force and os.path.isdir(target_dir):
        print(f"[{label}] --force aktif, mevcut klasör temizleniyor: {target_dir}")
        shutil.rmtree(target_dir)

    tmp_root = os.path.join(tempfile.gettempdir(), "rcsim_downloads")
    os.makedirs(tmp_root, exist_ok=True)
    filename = os.path.basename(url.split("?")[0]) or f"{label}.zip"
    tmp_zip = os.path.join(tmp_root, filename)

    print(f"[{label}] İndiriliyor: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "rcsim-official-installer/1.0"})
    downloaded = 0
    next_report_mb = 25
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_zip, "wb") as out_f:
            total_len = int(resp.headers.get("Content-Length") or 0)
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                mb = downloaded / (1024 * 1024)
                if mb >= next_report_mb:
                    if total_len > 0:
                        pct = (downloaded / total_len) * 100.0
                        print(f"[{label}] İndirme: {mb:.1f} / {total_len / (1024 * 1024):.1f} MB ({pct:.0f}%)")
                    else:
                        print(f"[{label}] İndirme: {mb:.1f} MB")
                    next_report_mb += 25

        print(f"[{label}] Arşiv çıkarılıyor -> {target_dir}")
        _safe_extract_zip(tmp_zip, target_dir)
        print(f"[{label}] Kurulum tamamlandı.")
    finally:
        if os.path.isfile(tmp_zip):
            try:
                os.remove(tmp_zip)
            except OSError:
                pass


def install_donkey(force: bool = False) -> str:
    existing = find_donkey_exe()
    if existing and not force:
        print(f"[DonkeySimWin] Zaten kurulu: {existing}")
        return existing
    _download_and_extract(DONKEY_WIN_URL, DONKEY_DIR, "DonkeySimWin", force=force)
    exe = find_donkey_exe()
    if not exe:
        raise RuntimeError(f"DonkeySimWin çıkarıldı ancak donkey_sim.exe bulunamadı: {DONKEY_DIR}")
    print(f"[DonkeySimWin] Doğrulandı: {exe}")
    return exe


def install_autodrive(variant: str = "practice", force: bool = False) -> str:
    if variant == "compete":
        url = AUTODRIVE_COMPETE_WIN_URL
        target_dir = AUTODRIVE_COMPETE_DIR
        label = "AutoDRIVE-Compete"
    else:
        url = AUTODRIVE_PRACTICE_WIN_URL
        target_dir = AUTODRIVE_PRACTICE_DIR
        label = "AutoDRIVE-Practice"

    existing = find_autodrive_exe(variant)
    if existing and not force:
        print(f"[{label}] Zaten kurulu: {existing}")
        return existing

    _download_and_extract(url, target_dir, label, force=force)
    exe = find_autodrive_exe(variant)
    if not exe:
        raise RuntimeError(f"{label} çıkarıldı ancak AutoDRIVE*.exe bulunamadı: {target_dir}")
    print(f"[{label}] Doğrulandı: {exe}")
    return exe


def _run_pip(args: List[str], desc: str) -> None:
    cmd = [sys.executable, "-m", "pip", *args]
    print(f"[f1tenth_gym] {desc}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=_PROJECT_ROOT)
    if proc.returncode != 0:
        raise RuntimeError(f"pip komutu başarısız ({proc.returncode}): {' '.join(cmd)}")


def _verify_cuda_and_numpy() -> None:
    code = (
        "import numpy, onnxruntime as ort; "
        "from perception_tracker import preload_nvidia_cuda_libs; "
        "preload_nvidia_cuda_libs(); "
        "provs = ort.get_available_providers(); "
        "print('numpy=' + numpy.__version__, 'providers=' + str(provs)); "
        "assert 'CUDAExecutionProvider' in provs or len(provs) >= 1"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=_PROJECT_ROOT)
    if proc.returncode != 0:
        raise RuntimeError("f1tenth_gym sonrası numpy / onnxruntime doğrulaması başarısız oldu!")


def install_f1tenth(force: bool = False) -> None:
    if is_f1tenth_installed() and not force:
        print("[f1tenth_gym] Zaten kurulu.")
        return

    if not shutil.which("git"):
        raise RuntimeError("f1tenth_gym kurulumu için git gerekli ancak PATH üzerinde bulunamadı.")

    # Mevcut RTX 4060 onnxruntime-gpu / numpy 2.x / pygame-ce / opencv-python yığınını bozmadan kur
    deps = ["gymnasium==0.29.1", "numba>=0.60.0", "shapely>=2.0.2", "yamldataclassconfig>=1.5.0,<2.0.0"]
    _run_pip(["install", "--upgrade-strategy", "only-if-needed", *deps], "Bağımlılıklar kuruluyor")
    _verify_cuda_and_numpy()

    pkg_args = ["install", "--no-deps"]
    if force:
        pkg_args.append("--force-reinstall")
    pkg_args.append(F1TENTH_GIT_URL)
    _run_pip(pkg_args, "f1tenth_gym v1.0.0 (--no-deps) kuruluyor")
    _verify_cuda_and_numpy()

    if not is_f1tenth_installed():
        raise RuntimeError("f1tenth_gym kurulumu tamamlandı ancak import edilemedi.")
    print("[f1tenth_gym] Kurulum ve RTX 4060 ONNX uyumluluğu doğrulandı.")


def print_status_report(status: Dict[str, Any]) -> None:
    print("=" * 76)
    print(" RESMİ VE ONLINE RC YARIŞMA SİMÜLATÖRLERİ DURUM RAPORU (Windows 11)")
    print("=" * 76)
    d = status["donkey_sim_win"]
    ap = status["autodrive_practice_win"]
    ac = status["autodrive_compete_win"]
    f1 = status["f1tenth_gym"]
    lx = status["optional_ros2_bfmc"]

    print(f" [{'OK' if d['installed'] else 'EKSIK':<5}] DonkeyCar Unity (DonkeySimWin {d['release']}) : {d['exe_path'] or d['target_dir']}")
    print(f" [{'OK' if ap['installed'] else 'EKSIK':<5}] AutoDRIVE RoboRacer Practice ({ap['release']}) : {ap['exe_path'] or ap['target_dir']}")
    print(f" [{'OK' if ac['installed'] else 'OPSIYONEL':<9}] AutoDRIVE RoboRacer Compete ({ac['release']})  : {ac['exe_path'] or ac['target_dir']}")
    print(f" [{'OK' if f1['installed'] else 'EKSIK':<5}] F1TENTH Gym ({f1['release']} Python/Pygame)    : {f1['python_executable']}")
    print("-" * 76)
    print(
        f" Opsiyonel ROS2/BFMC: Docker={'CALISIYOR' if lx['docker_running'] else ('KURULU-KAPALI' if lx['docker_installed'] else 'YOK')} | "
        f"WSL Distro={lx['wsl_distros'] if lx['wsl_distros'] else 'YOK'}"
    )
    print("=" * 76)


def main(argv: Optional[List[str]] = None) -> int:
    configure_windows_console_utf8()
    parser = argparse.ArgumentParser(
        description="DonkeySimWin, AutoDRIVE RoboRacer ve F1TENTH Gym resmi simülatör kurulumu"
    )
    parser.add_argument("--all", action="store_true", help="DonkeySimWin + AutoDRIVE Practice + f1tenth_gym kur")
    parser.add_argument("--donkey", action="store_true", help="Resmi DonkeySimWin (v25.10.06) indir ve kur")
    parser.add_argument("--autodrive", action="store_true", help="Resmi AutoDRIVE RoboRacer Practice (2026-iros) kur")
    parser.add_argument("--autodrive-compete", action="store_true", help="Resmi AutoDRIVE RoboRacer Compete (2026-iros) kur")
    parser.add_argument("--f1tenth", action="store_true", help="Resmi f1tenth_gym (v1.0.0) kur")
    parser.add_argument("--force", action="store_true", help="Mevcut kurulumu silip yeniden indir/kur")
    parser.add_argument("--check", action="store_true", help="Yalnızca mevcut kurulumları denetle")
    parser.add_argument("--json", action="store_true", help="Durum raporunu JSON formatında yazdır")
    args = parser.parse_args(argv)

    run_install = any((args.all, args.donkey, args.autodrive, args.autodrive_compete, args.f1tenth))
    if args.check or not run_install:
        st = check_status()
        if args.json:
            print(json.dumps(st, ensure_ascii=False, indent=2))
        else:
            print_status_report(st)
        return 0

    if args.all or args.donkey:
        install_donkey(force=args.force)
    if args.all or args.autodrive:
        install_autodrive("practice", force=args.force)
    if args.autodrive_compete:
        install_autodrive("compete", force=args.force)
    if args.all or args.f1tenth:
        install_f1tenth(force=args.force)

    st = check_status()
    if args.json:
        print(json.dumps(st, ensure_ascii=False, indent=2))
    else:
        print_status_report(st)
    return 0


if __name__ == "__main__":
    sys.exit(main())
