#!/usr/bin/env python3
"""
AutoDRIVE RoboRacer Simulator kurulum ve Port 4567 bağlantı doğrulama betiği.

Docker varsa resmi imajı çalıştırır:
  autodriveecosystem/autodrive_roboracer_sim:2026-icra-practice

Docker yoksa işletim sistemini tespit eder ve standalone Unity binary
kurulum adımlarını yazdırır.
"""

import argparse
import os
import platform
import shutil
import socket
import subprocess
import sys
import time

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from config import configure_windows_console_utf8
except ImportError:
    configure_windows_console_utf8 = None

IMAGE = "autodriveecosystem/autodrive_roboracer_sim:2026-icra-practice"
CONTAINER = "autodrive_roboracer_sim"
DEFAULT_PORT = 4567


def port_open(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def wait_port(host: str, port: int, timeout_sec: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if port_open(host, port):
            return True
        time.sleep(1.0)
    return False


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(
            ["docker", "info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10
        ).returncode == 0
    except Exception:
        return False


def nvidia_gpu_available() -> bool:
    if shutil.which("nvidia-smi") is None or shutil.which("nvidia-ctk") is None:
        return False
    try:
        info = subprocess.run(
            ["docker", "info"], capture_output=True, text=True, timeout=10
        )
        return "nvidia.com/gpu" in info.stdout
    except Exception:
        return False


def container_exists() -> bool:
    result = subprocess.run(
        ["docker", "ps", "-a", "--filter", f"name=^{CONTAINER}$", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    return CONTAINER in result.stdout.split()


def setup_docker(host: str, port: int, no_pull: bool) -> int:
    if not docker_available():
        print("[!] Docker çalışmıyor veya erişim izni yok.")
        if sys.platform == "win32":
            print("    Windows: Docker Desktop uygulamasını başlatın ve WSL2 backend'inin etkin olduğunu doğrulayın.")
            print("    Kurulum : winget install Docker.DockerDesktop")
            print("    Yerel .venv (Docker olmadan): .\\.venv\\Scripts\\python.exe -m pip install python-socketio websocket-client")
        else:
            print("    Linux/Arch: sudo systemctl enable --now docker")
            print("    Kullanıcı izni : sudo usermod -aG docker $USER && newgrp docker")
        return 2

    if container_exists():
        print(f"[*] Mevcut konteyner başlatılıyor: {CONTAINER}")
        subprocess.run(["docker", "start", CONTAINER], check=False)
    else:
        if not no_pull:
            print(f"[*] İmaj çekiliyor: {IMAGE}")
            subprocess.run(["docker", "pull", IMAGE], check=False)
        if sys.platform == "win32":
            print("    Windows Docker Desktop: WSL2 port yönlendirmesi (-p) kullanılıyor.")
            print("[*] AutoDRIVE simülatör konteyneri başlatılıyor...")
            cmd = ["docker", "run", "-d", "--rm", "--name", CONTAINER, "-p", f"{port}:{port}"]
            if nvidia_gpu_available():
                cmd += ["--gpus", "all"]
            cmd += [IMAGE]
        else:
            print("    GUI erişimi için gerekirse: xhost +local:docker")
            print("[*] AutoDRIVE simülatör konteyneri başlatılıyor...")
            cmd = ["docker", "run", "-d", "--rm", "--name", CONTAINER, "--network", "host"]
            if nvidia_gpu_available():
                cmd += ["--gpus", "all"]
            cmd += [
                "--ipc", "host",
                "-e", f"DISPLAY={os.environ.get('DISPLAY', ':0')}",
                "-v", "/tmp/.X11-unix:/tmp/.X11-unix:rw",
                IMAGE,
            ]
        subprocess.run(cmd, check=False)

    if wait_port(host, port, timeout_sec=35.0):
        print(f"[+] AutoDRIVE Port {port} hazır: {host}:{port}")
        return 0
    print(f"[!] Port {port} açılmadı. 'docker logs {CONTAINER}' ile kontrol edin.")
    print("    Unity sahnesinin WebSocket/Socket.IO sunucusunu başlattığından emin olun.")
    return 3


def native_guide() -> int:
    from autodrive_direct_bridge import find_autodrive_unity_binary

    system = platform.system()
    practice_exe = find_autodrive_unity_binary("practice")
    compete_exe = find_autodrive_unity_binary("compete")
    print("=" * 72)
    print(" AutoDRIVE RoboRacer 2026-IROS Simulator - Standalone Unity Kurulumu")
    print("=" * 72)
    print(f" İşletim sistemi: {system} ({platform.release()})")
    if practice_exe or compete_exe:
        print(f" [+] Kurulu AutoDRIVE Practice Unity : {practice_exe or 'YOK'}")
        print(f" [+] Kurulu AutoDRIVE Compete Unity  : {compete_exe or 'YOK'}")
        print(" Başlatma:")
        print("   .\\run_windows.ps1 autodrive-live")
        print("   veya:")
        print("   .\\.venv\\Scripts\\python.exe autodrive_direct_bridge.py --mode server --launch-sim --show-hud")
    else:
        print(" 1. Otomatik kurulum (Önerilen — Windows 2026-IROS Practice ~184 MB):")
        print("    .\\.venv\\Scripts\\python.exe scripts\\install_official_sims.py --autodrive")
        print(" 2. Resmi sürüm sayfası (Linux/Windows/macOS):")
        print("    https://github.com/AutoDRIVE-Ecosystem/AutoDRIVE-RoboRacer-Sim-Racing/releases/tag/2026-iros")
        if sys.platform == "win32" or system == "Windows":
            print("    Kurulumdan sonra Port 4567 WebSocket köprüsü + Unity otomatik başlatma:")
            print("      .\\run_windows.ps1 autodrive-live")
        elif system == "Linux":
            print("    chmod +x 'AutoDRIVE Simulator.x86_64'")
            print("    python3 autodrive_direct_bridge.py --mode server --launch-sim --show-hud")
        elif system == "Darwin":
            print("    open 'AutoDRIVE Simulator.app'")
    print(" Not: AutoDRIVE Unity açıldığında 127.0.0.1:4567 köprüsüne otomatik bağlanır")
    print("      veya GUI üzerindeki IP/Port -> Connect düğmesiyle bağlanabilirsiniz.")
    print("=" * 72)
    return 0


def main() -> int:
    if configure_windows_console_utf8 is not None:
        configure_windows_console_utf8()
    parser = argparse.ArgumentParser(description="AutoDRIVE Simulator kurulum / bağlantı doğrulama")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--mode", choices=("auto", "docker", "native"), default="auto")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--no-pull", action="store_true")
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()

    if args.stop:
        if docker_available() and container_exists():
            subprocess.run(["docker", "stop", CONTAINER], check=False)
        print("[*] AutoDRIVE simülatör konteyneri durduruldu.")
        return 0

    if port_open(args.host, args.port):
        print(f"[+] Port {args.port} zaten açık: {args.host}:{args.port}")
        return 0

    if args.check_only:
        print(f"[-] Port {args.port} kapalı: {args.host}:{args.port}")
        return 1

    if args.mode == "native":
        return native_guide()

    if args.mode in ("auto", "docker") and docker_available():
        code = setup_docker(args.host, args.port, args.no_pull)
        if code == 0 or args.mode == "docker":
            return code

    if args.mode == "docker":
        return setup_docker(args.host, args.port, args.no_pull)
    return native_guide()


if __name__ == "__main__":
    sys.exit(main())
