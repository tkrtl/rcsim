#!/usr/bin/env python3
"""
1:10 Otonom RC Yarış Simülatörü — Grafik Başlatıcı (Dark Motorsport Tkinter UI).

Sıfır ek bağımlılıkla (yalnızca Python standart kütüphane + Tkinter) projedeki tüm
yerel/resmi simülatörleri, Web 3B ortamını, Pytest/Doctor doğrulamalarını ve
masaüstü kısayolu oluşturmayı tek pencereden yönetir.
"""

from __future__ import annotations

import argparse
from collections import deque
import importlib.util
import json
import os
import queue
import shlex
import signal
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import tkinter as tk
    from tkinter import filedialog, ttk
except ImportError:  # pragma: no cover - headless fallback for minimal Python builds
    tk = None  # type: ignore[assignment]
    filedialog = None  # type: ignore[assignment]
    ttk = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parent
STATE_FILE = PROJECT_ROOT / ".launcher_state.json"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from config import configure_windows_console_utf8
except Exception:  # pragma: no cover - standalone test fallback
    def configure_windows_console_utf8() -> None:
        """Configure stdout/stderr UTF-8 encoding on Windows consoles."""
        for stream in (getattr(sys, "stdout", None), getattr(sys, "stderr", None)):
            if stream is None:
                continue
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                try:
                    reconfigure(encoding="utf-8", errors="replace")
                except Exception:
                    pass


# Dark Motorsport Palette
BG_CANVAS = "#0B0F17"
BG_CARD = "#131A26"
BG_INPUT = "#1B2435"
BG_TERMINAL = "#080C12"
BORDER = "#25334A"
TEXT_PRIMARY = "#F1F5F9"
TEXT_SECONDARY = "#94A3B8"
ACCENT_GREEN = "#10B981"
ACCENT_GREEN_HOVER = "#059669"
ACCENT_CYAN = "#06B6D4"
ACCENT_RED = "#EF4444"
ACCENT_RED_HOVER = "#DC2626"
ACCENT_AMBER = "#F59E0B"

FONT_UI = ("Segoe UI", 10)
FONT_UI_BOLD = ("Segoe UI", 10, "bold")
FONT_TITLE = ("Segoe UI", 14, "bold")
FONT_SECTION = ("Segoe UI", 9, "bold")
FONT_SMALL = ("Segoe UI", 9)
FONT_MONO = ("Consolas", 10)
FONT_MONO_SMALL = ("Consolas", 9)

TAB_DEFINITIONS: Tuple[Tuple[str, str, str], ...] = (
    (
        "web",
        "Web 3B Simülatör",
        "Dark Motorsport Pit-Wall 3B WebGL, canlı C++17 F1TENTH köprüsü ve RTX GPU YOLO11 (run_web.py)",
    ),
    (
        "donkey",
        "DonkeyCar Unity",
        "DonkeySimWin TCP 9091 yerel simülatör veya uzak online yarış sunucusu istemcisi",
    ),
    (
        "autodrive",
        "AutoDRIVE 2026-IROS",
        "AutoDRIVE RoboRacer Unity Socket.IO / WebSocket 4567 köprüsü ve otomatik başlatma",
    ),
    (
        "f1tenth",
        "F1TENTH Gym",
        "Resmi F1 pistlerinde 1080 ışınlı 2B LiDAR + Pure-Pursuit AI rakiplerle yarış",
    ),
    (
        "ros2",
        "ROS 2 Node",
        "AutoDRIVE / F1TENTH evrensel ROS 2 yarış düğümü, zaman senkronu ve watchdog (ros2_online_race_node.py)",
    ),
    (
        "gui",
        "Pygame + OpenCV GUI",
        "Masaüstü 1:10 sensör füzyonu, BEV ve kamera/LiDAR canlı simülatörü (main.py)",
    ),
    (
        "tools",
        "Test & Doğrulama",
        "Tek tıkla sistem sağlık kontrolü, pytest paketi, değerlendirme ve simülatör kurulumu",
    ),
)

TOOLS_ACTIONS: Dict[str, Tuple[str, ...]] = {
    "doctor": ("orchestrator.py", "doctor"),
    "test": ("-m", "pytest", "-v"),
    "full_verify": ("orchestrator.py", "full-verify", "--quick"),
    "competition": ("orchestrator.py", "competition", "--quick", "--use-onnx"),
    "eval": ("orchestrator.py", "eval", "--quick"),
    "visual_eval": ("orchestrator.py", "visual-eval", "--quick"),
    "unseen_tracks": ("orchestrator.py", "unseen-tracks", "--quick"),
    "sim_to_real": ("orchestrator.py", "sim-to-real"),
    "install_sims": ("scripts/install_official_sims.py", "--all"),
    "tier_s_bench": ("scripts/tier_s_benchmark.py",),
    "build_cpp": ("cpp_core/build_native.py",),
    "tier_s_tests": (
        "-m",
        "pytest",
        "tests/test_tier_s_stack.py",
        "tests/test_cpp_core_parity.py",
        "tests/test_all_arenas_isolation.py",
        "-v",
    ),
}

TOOLS_PRESETS: Tuple[Tuple[str, str, str], ...] = (
    ("doctor", "Sağlık Kontrolü (Doctor)", "Ortam, asset & ONNX kontrolü"),
    ("test", "Tam Test Paketi (Pytest)", "Tüm birim & entegrasyon testleri"),
    ("full_verify", "Tam Doğrulama (Full-Verify)", "Doctor -> Test -> Eval -> Benchmark"),
    ("competition", "Avrupa Yarışması (Competition)", "BFMC, RoboRacer, Carolo-Cup (--use-onnx)"),
    ("eval", "Hızlı Pist Eval", "5 senaryolu headless pist değerlendirmesi"),
    ("visual_eval", "Görsel Tanı Raporu", "6 ortamlı 1920x1080 PNG teşhis raporu"),
    ("unseen_tracks", "Görülmemiş Pist Testi", "Fourier pistlerde saf LiDAR (--quick)"),
    ("sim_to_real", "Sim-to-Real Stres Testi", "Gecikme, gürültü, servo & slip doğrulaması"),
    ("install_sims", "Simülatörleri Kur (install-sims)", "DonkeySimWin, AutoDRIVE & F1TENTH kurulumu"),
    ("tier_s_bench", "Tier S Benchmark (C++17 + 6 Yarış)", "5 C++17 çekirdek hızlanma + 6 resmi F1TENTH yarışı"),
    ("tier_s_tests", "Tier S & C++17 Parite Testleri", "C++17 parite, CBF, IMM, ILC & arena izolasyonu"),
    ("build_cpp", "C++17 Çekirdek Derle (rcsim_core)", "5 sıcak çekirdeği -O3 ile yerelde derle"),
)

DONKEY_SCENES = (
    "roboracingleague_1",
    "generated_track",
    "warren",
    "waveshare",
    "mini_monaco",
)
DONKEY_ARENAS = ("default", "donkey", "urban")
DONKEY_STEERING_SIGNS = ("auto", "unity", "ackermann")
AUTODRIVE_MODES = ("server", "client")
AUTODRIVE_ARENAS = ("default", "urban", "open_track")
AUTODRIVE_VARIANTS = ("practice", "compete")
F1TENTH_MAPS = (
    "Spielberg",
    "Monza",
    "Austin",
    "Budapest",
    "Catalunya",
    "Silverstone",
    "Spa",
    "Nuerburgring",
    "YasMarina",
)
F1TENTH_PROFILES = ("standard", "championship")
F1TENTH_CONTROLLERS = ("auto", "sqp_mpcc_cpp", "sqp_mpcc", "mpcc", "map", "lqr", "pure_pursuit")
WEB_PROFILES: Tuple[str, ...] = ("default", "roboracer_f1tenth", "bfmc_smart_city", "carolo_cup")
WEB_LAB_TABS: Tuple[str, ...] = ("kontrol", "analiz", "kayit")
GUI_PROFILES = ("bfmc_smart_city", "roboracer_f1tenth", "carolo_cup", "default")
GUI_REALISMS = ("realistic", "ideal")
ROS2_MODES = ("autodrive", "f1tenth")
ROS2_ARENAS = ("default", "urban", "f1tenth", "open_track")
ROS2_RACE_PHASES = ("qualification", "time_attack")
ROS2_AUTODRIVE_NS = ("roboracer_1", "f1tenth_1")
CONSOLE_MAX_RECORDS = 5000
CONSOLE_LEVELS = ("ALL", "INFO", "WARN", "ERROR")


def classify_log_level_and_tag(text: str, explicit_tag: Optional[str] = None) -> Tuple[str, str]:
    """Normalize console line text/tag into `(level, display_tag)` for filtering and styling."""
    if explicit_tag is not None:
        tag = str(explicit_tag)
        if tag == "error":
            return ("ERROR", "error")
        if tag == "warn":
            return ("WARN", "warn")
        return ("INFO", tag)

    lower = str(text).lower()
    if "error" in lower or "hata" in lower or "traceback" in lower or "[fail]" in lower or "exception" in lower:
        return ("ERROR", "error")
    if "warn" in lower or "uyarı" in lower:
        return ("WARN", "warn")
    if "[pass]" in lower or "tamamlandı" in lower or "başarılı" in lower:
        return ("INFO", "success")
    return ("INFO", "normal")


class ConsoleLogBuffer:
    """Bounded in-memory console log store supporting level filtering, search, and UTF-8 export."""

    def __init__(self, maxlen: int = CONSOLE_MAX_RECORDS) -> None:
        self._records: deque[Tuple[str, str, str]] = deque(maxlen=max(1, int(maxlen)))

    def __len__(self) -> int:
        return len(self._records)

    @property
    def records(self) -> List[Tuple[str, str, str]]:
        return list(self._records)

    def append(self, text: str, explicit_tag: Optional[str] = None) -> Tuple[str, str, str]:
        """Classify and append one raw log line to the bounded deque."""
        level, tag = classify_log_level_and_tag(text, explicit_tag=explicit_tag)
        rec = (str(text), level, tag)
        self._records.append(rec)
        return rec

    def clear(self) -> None:
        self._records.clear()

    @staticmethod
    def matches(record: Tuple[str, str, str], level_filter: str = "ALL", search_query: str = "") -> bool:
        text, level, _tag = record
        lvl = (level_filter or "ALL").strip().upper()
        if lvl != "ALL" and level != lvl:
            return False
        query = (search_query or "").strip().lower()
        if query and query not in text.lower():
            return False
        return True

    def filter_records(
        self,
        level_filter: str = "ALL",
        search_query: str = "",
    ) -> List[Tuple[str, str, str]]:
        return [rec for rec in self._records if self.matches(rec, level_filter, search_query)]

    def export_text(self, level_filter: str = "ALL", search_query: str = "") -> str:
        return "".join(rec[0] for rec in self.filter_records(level_filter, search_query))

    def export_to_file(
        self,
        path: Path | str,
        level_filter: str = "ALL",
        search_query: str = "",
    ) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.export_text(level_filter, search_query), encoding="utf-8")
        return out_path


def terminate_process_tree(
    proc: Any,
    soft_timeout: float = 1.2,
    force_timeout: float = 1.0,
    platform: Optional[str] = None,
) -> bool:
    """Gracefully stop a child process tree before falling back to hard kill."""
    if proc is None:
        return False
    if proc.poll() is not None:
        return True

    plat = platform or sys.platform
    pid = proc.pid
    soft_wait = max(0.1, float(soft_timeout))
    hard_wait = max(0.1, float(force_timeout))

    if plat == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        ctrl_break = getattr(signal, "CTRL_BREAK_EVENT", None)
        if ctrl_break is not None:
            try:
                proc.send_signal(ctrl_break)
            except Exception:
                pass
            probe_wait = min(0.25, soft_wait)
            try:
                proc.wait(timeout=probe_wait)
            except Exception:
                pass
            soft_wait = max(0.1, soft_wait - probe_wait)

        if proc.poll() is None:
            try:
                subprocess.run(
                    ["taskkill", "/T", "/PID", str(pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creationflags,
                    timeout=max(0.5, soft_wait),
                )
            except Exception:
                pass
            try:
                proc.wait(timeout=soft_wait)
            except Exception:
                pass

        if proc.poll() is None:
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creationflags,
                    timeout=max(1.5, hard_wait),
                )
            except Exception:
                pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.wait(timeout=hard_wait)
            except Exception:
                pass
    else:
        try:
            pgid = os.getpgid(pid)
            os.killpg(pgid, signal.SIGTERM)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=soft_wait)
        except Exception:
            pass

        if proc.poll() is None:
            sig_kill = getattr(signal, "SIGKILL", signal.SIGTERM)
            try:
                pgid = os.getpgid(pid)
                os.killpg(pgid, sig_kill)
            except Exception:
                pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.wait(timeout=hard_wait)
            except Exception:
                pass

    return proc.poll() is not None


def _venv_python_candidate(project_root: Path) -> Path:
    root = Path(project_root)
    if sys.platform == "win32":
        return root / ".venv" / "Scripts" / "python.exe"
    return root / ".venv" / "bin" / "python"


def resolve_venv_python(project_root: Path = PROJECT_ROOT) -> str:
    """Return `.venv` Python path if present under `project_root`, otherwise `sys.executable`."""
    cand = _venv_python_candidate(Path(project_root))
    if cand.is_file():
        return str(cand)
    return sys.executable


def _find_donkey_sim_exe(root: Path) -> Optional[Path]:
    direct = root / "DonkeySimWin" / "DonkeySimWin" / "donkey_sim.exe"
    if direct.is_file():
        return direct
    donkey_dir = root / "DonkeySimWin"
    if not donkey_dir.is_dir():
        return None
    alt = donkey_dir / "donkey_sim.exe"
    if alt.is_file():
        return alt
    for match in sorted(donkey_dir.rglob("donkey_sim.exe")):
        if match.is_file():
            return match
    return None


def _find_autodrive_sim_exe(root: Path) -> Optional[Path]:
    autodrive_dir = root / "AutoDRIVESimWin"
    if not autodrive_dir.is_dir():
        return None
    for search_root in (autodrive_dir / "practice", autodrive_dir / "compete", autodrive_dir):
        if not search_root.is_dir():
            continue
        for match in sorted(search_root.rglob("*AutoDRIVE*.exe")):
            if match.is_file() and "UnityCrashHandler" not in match.name:
                return match
    return None


def _find_cpp_core_lib(root: Path) -> Optional[Path]:
    build_dir = root / "cpp_core" / "build"
    if not build_dir.is_dir():
        return None
    for name in ("rcsim_core.dll", "librcsim_core.so", "librcsim_core.dylib"):
        cand = build_dir / name
        if cand.is_file():
            return cand
    return None


def probe_environment(project_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Probe local .venv, ONNX models, official simulators, F1TENTH Gym, C++17 core, and CUDA support."""
    root = Path(project_root)
    venv_cand = _venv_python_candidate(root)
    venv_exists = venv_cand.is_file()
    venv_resolved = str(venv_cand) if venv_exists else sys.executable

    detector_path = root / "models" / "best_detector.onnx"
    classifier_path = root / "models" / "best_sign_cls.onnx"
    donkey_exe = _find_donkey_sim_exe(root)
    autodrive_exe = _find_autodrive_sim_exe(root)
    cpp_lib = _find_cpp_core_lib(root)

    f1tenth_installed = False
    try:
        f1tenth_installed = importlib.util.find_spec("f1tenth_gym") is not None
    except Exception:
        f1tenth_installed = False

    cuda_available = False
    providers: List[str] = []
    try:
        import onnxruntime as ort

        providers = [str(p) for p in ort.get_available_providers()]
        cuda_available = "CUDAExecutionProvider" in providers
    except Exception:
        cuda_available = False
        providers = []

    return {
        "project_root": str(root),
        "venv_python": venv_resolved,
        "venv_python_exists": venv_exists,
        "detector_onnx": detector_path.is_file(),
        "detector_onnx_path": str(detector_path),
        "classifier_onnx": classifier_path.is_file(),
        "classifier_onnx_path": str(classifier_path),
        "cpp_core_built": cpp_lib is not None,
        "cpp_core_path": str(cpp_lib) if cpp_lib is not None else "",
        "donkey_sim_exe": donkey_exe is not None,
        "donkey_sim_exe_path": str(donkey_exe) if donkey_exe is not None else "",
        "autodrive_sim_exe": autodrive_exe is not None,
        "autodrive_sim_exe_path": str(autodrive_exe) if autodrive_exe is not None else "",
        "f1tenth_installed": bool(f1tenth_installed),
        "cuda_available": bool(cuda_available),
        "onnx_providers": providers,
    }


def _coerce_str(value: Any, default: str) -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _coerce_int(value: Any, default: int) -> int:
    if value is None:
        return int(default)
    if isinstance(value, str) and not value.strip():
        return int(default)
    return int(value)


def _coerce_float(value: Any, default: float) -> float:
    if value is None:
        return float(default)
    if isinstance(value, str) and not value.strip():
        return float(default)
    return float(value)


def build_launch_command(
    tab_id: str,
    opts: Dict[str, Any],
    python_exe: Optional[str] = None,
    project_root: Path = PROJECT_ROOT,
) -> List[str]:
    """Build exact subprocess argv for the given launcher tab and option dictionary."""
    root = Path(project_root)
    py = python_exe or resolve_venv_python(root)
    cfg = opts or {}

    if tab_id == "web":
        port = _coerce_int(cfg.get("port"), 8080)
        cmd = [py, str(root / "run_web.py"), "--port", str(port)]
        if not bool(cfg.get("auto_browser", True)):
            cmd.append("--no-browser")
        profile = _coerce_str(cfg.get("profile"), "default")
        if profile and profile != "default":
            cmd.extend(["--profile", profile])
        lab_tab = _coerce_str(cfg.get("lab_tab"), "kontrol")
        if lab_tab and lab_tab != "kontrol":
            cmd.extend(["--lab-tab", lab_tab])
        if not bool(cfg.get("cpp_brain", True)):
            cmd.append("--no-cpp")
        if not bool(cfg.get("pure_sensor", True)):
            cmd.append("--track-aware")
        return cmd

    if tab_id == "donkey":
        host = _coerce_str(cfg.get("host"), "127.0.0.1")
        port = _coerce_int(cfg.get("port"), 9091)
        scene = _coerce_str(cfg.get("scene"), "roboracingleague_1")
        car_name = _coerce_str(cfg.get("car_name"), "TR_Autonomous_YOLO11n")
        max_speed = _coerce_float(cfg.get("max_speed"), 6.5)
        steering_sign = _coerce_str(cfg.get("steering_sign"), "auto")
        cmd = [
            py,
            str(root / "donkey_online_client.py"),
            "--host",
            host,
            "--port",
            str(port),
            "--scene",
            scene,
            "--car-name",
            car_name,
            "--max-speed",
            f"{max_speed:g}",
            "--steering-sign",
            steering_sign,
        ]
        if bool(cfg.get("show_hud", True)):
            cmd.append("--show-hud")
        if bool(cfg.get("no_viewer", False)):
            cmd.append("--no-viewer")
        if bool(cfg.get("remote_mode", False)):
            cmd.append("--no-auto-launch")
        arena = _coerce_str(cfg.get("arena"), "")
        if arena and arena != "default":
            cmd.extend(["--arena", arena])
        record_telemetry = _coerce_str(cfg.get("record_telemetry"), "")
        if record_telemetry:
            cmd.extend(["--record-telemetry", record_telemetry])
        return cmd

    if tab_id == "autodrive":
        mode = _coerce_str(cfg.get("mode"), "server")
        host = _coerce_str(cfg.get("host"), "127.0.0.1")
        port = _coerce_int(cfg.get("port"), 4567)
        variant = _coerce_str(cfg.get("variant"), "practice")
        compute_hz = _coerce_float(cfg.get("compute_hz"), 30.0)
        cmd = [
            py,
            str(root / "autodrive_direct_bridge.py"),
            "--mode",
            mode,
            "--host",
            host,
            "--port",
            str(port),
            "--variant",
            variant,
            "--compute-hz",
            f"{compute_hz:g}",
        ]
        if mode == "server" and bool(cfg.get("launch_sim", True)):
            cmd.append("--launch-sim")
        if bool(cfg.get("show_hud", True)):
            cmd.append("--show-hud")
        if mode == "server" and bool(cfg.get("headless_sim", False)):
            cmd.append("--headless-sim")
        if mode == "server" and bool(cfg.get("no_graphics", False)):
            cmd.append("--no-graphics")
        arena = _coerce_str(cfg.get("arena"), "")
        if arena and arena != "default":
            cmd.extend(["--arena", arena])
        record_telemetry = _coerce_str(cfg.get("record_telemetry"), "")
        if record_telemetry:
            cmd.extend(["--record-telemetry", record_telemetry])
        return cmd

    if tab_id == "f1tenth":
        map_name = _coerce_str(cfg.get("map"), "Spielberg")
        rivals = _coerce_int(cfg.get("rivals"), 1)
        laps = _coerce_int(cfg.get("laps"), 2)
        max_speed = _coerce_float(cfg.get("max_speed"), 6.5)
        cmd = [
            py,
            str(root / "f1tenth_gym_runner.py"),
            "--map",
            map_name,
            "--rivals",
            str(rivals),
            "--laps",
            str(laps),
            "--max-speed",
            f"{max_speed:g}",
        ]
        if bool(cfg.get("headless", False)):
            cmd.append("--headless")
        if bool(cfg.get("slam_racing", False)):
            cmd.append("--slam-racing")
        if bool(cfg.get("oracle_rival", False)):
            cmd.append("--oracle-rival")
        race_profile = _coerce_str(cfg.get("race_profile"), "")
        if race_profile:
            cmd.extend(["--race-profile", race_profile])
        controller = _coerce_str(cfg.get("controller"), "")
        if controller and controller != "auto":
            cmd.extend(["--controller", controller])
        if bool(cfg.get("icp_slam", False)):
            cmd.append("--icp-slam")
        if bool(cfg.get("min_time_raceline", False)):
            cmd.append("--min-time-raceline")
        if bool(cfg.get("ilc", False)):
            cmd.append("--ilc")
        if bool(cfg.get("cbf", False)):
            cmd.append("--cbf")
        if bool(cfg.get("h2h_game", False)):
            cmd.append("--h2h-game")
        if bool(cfg.get("blocking_rivals", False)):
            cmd.append("--blocking-rivals")
        record_telemetry = _coerce_str(cfg.get("record_telemetry"), "")
        if record_telemetry:
            cmd.extend(["--record-telemetry", record_telemetry])
        return cmd

    if tab_id == "ros2":
        mode = _coerce_str(cfg.get("mode"), "autodrive")
        race_phase = _coerce_str(cfg.get("race_phase"), "qualification")
        autodrive_ns = _coerce_str(cfg.get("autodrive_ns"), "roboracer_1")
        max_speed = _coerce_float(cfg.get("max_speed"), 6.5)
        cmd = [
            py,
            str(root / "ros2_online_race_node.py"),
            "--mode",
            mode,
            "--race-phase",
            race_phase,
            "--autodrive-ns",
            autodrive_ns,
            "--max-speed",
            f"{max_speed:g}",
        ]
        if bool(cfg.get("use_sim_time", False)):
            cmd.append("--use-sim-time")
        if bool(cfg.get("self_test", False)):
            cmd.append("--self-test")
        arena = _coerce_str(cfg.get("arena"), "")
        if arena and arena != "default":
            cmd.extend(["--arena", arena])
        record_telemetry = _coerce_str(cfg.get("record_telemetry"), "")
        if record_telemetry:
            cmd.extend(["--record-telemetry", record_telemetry])
        return cmd

    if tab_id == "gui":
        profile = _coerce_str(cfg.get("profile"), "bfmc_smart_city")
        realism = _coerce_str(cfg.get("realism"), "realistic")
        conf = _coerce_float(cfg.get("conf"), 0.35)
        cmd = [
            py,
            str(root / "main.py"),
            "--profile",
            profile,
            "--realism",
            realism,
            "--conf",
            f"{conf:.2f}",
        ]
        if bool(cfg.get("pure_onnx", False)):
            cmd.append("--pure-onnx")
        if bool(cfg.get("strict_sensor_only", False)):
            cmd.append("--strict-sensor-only")
        serial_port = _coerce_str(cfg.get("serial_port"), "")
        if serial_port:
            cmd.extend(["--serial-port", serial_port])
        record_telemetry = _coerce_str(cfg.get("record_telemetry"), "")
        if record_telemetry:
            cmd.extend(["--record-telemetry", record_telemetry])
        return cmd

    if tab_id == "tools":
        action = _coerce_str(cfg.get("action"), "doctor")
        if action not in TOOLS_ACTIONS:
            valid = ", ".join(sorted(TOOLS_ACTIONS))
            raise ValueError(f"Unknown tools action '{action}'. Valid actions: {valid}")
        spec = TOOLS_ACTIONS[action]
        if spec[0] == "-m":
            return [py, *spec]
        script_path = root / Path(spec[0])
        return [py, str(script_path), *spec[1:]]

    raise ValueError(f"Unknown tab_id '{tab_id}'")


def format_command_preview(argv: Sequence[str]) -> str:
    """Format an argument list into a clean shell-quoted preview string."""
    parts = [str(token) for token in argv]
    if not parts:
        return ""
    if os.name == "nt":
        return subprocess.list2cmdline(parts)
    return shlex.join(parts)


def load_launcher_state(state_path: Path = STATE_FILE) -> Dict[str, Any]:
    """Load launcher state JSON safely; return {} when missing or invalid."""
    path = Path(state_path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return {}


def save_launcher_state(state: Dict[str, Any], state_path: Path = STATE_FILE) -> None:
    """Persist launcher state dictionary cleanly as UTF-8 JSON."""
    path = Path(state_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state, ensure_ascii=False, indent=2)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, path)


def _ps_single_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def create_desktop_shortcut(project_root: Path = PROJECT_ROOT) -> Path:
    """Create 'RC Otonom Launcher.lnk' on the Windows Desktop pointing to START_LAUNCHER.bat."""
    if sys.platform != "win32":
        raise RuntimeError("Masaüstü kısayolu yalnızca Windows üzerinde oluşturulabilir.")

    root = Path(project_root).resolve()
    target_bat = root / "START_LAUNCHER.bat"
    if not target_bat.is_file():
        raise FileNotFoundError(f"START_LAUNCHER.bat bulunamadı: {target_bat}")

    py_exe = Path(resolve_venv_python(root))
    icon_loc = f"{py_exe},0" if py_exe.is_file() else "%SystemRoot%\\System32\\shell32.dll,13"

    ps_script = (
        "$ErrorActionPreference = 'Stop'; "
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "$shell = New-Object -ComObject WScript.Shell; "
        "$desktop = $shell.SpecialFolders('Desktop'); "
        "if ([string]::IsNullOrWhiteSpace($desktop)) { "
        "$desktop = [Environment]::GetFolderPath('Desktop') }; "
        "$lnkPath = Join-Path $desktop 'RC Otonom Launcher.lnk'; "
        "$sc = $shell.CreateShortcut($lnkPath); "
        f"$sc.TargetPath = {_ps_single_quote(str(target_bat))}; "
        f"$sc.WorkingDirectory = {_ps_single_quote(str(root))}; "
        "$sc.WindowStyle = 7; "
        "$sc.Description = '1:10 Otonom RC Yaris Simulatoru Baslatici'; "
        f"$sc.IconLocation = {_ps_single_quote(icon_loc)}; "
        "$sc.Save(); "
        "Write-Output $lnkPath"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            ps_script,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
        timeout=15,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Kısayol oluşturma başarısız: {err}")
    lines = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("Kısayol yolu alınamadı.")
    return Path(lines[-1])


def _enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            import ctypes

            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class LauncherApp:
    """Polished Dark Motorsport Tkinter Start Launcher for all simulator & test workflows."""

    def __init__(
        self,
        root: "tk.Tk",
        project_root: Path = PROJECT_ROOT,
        state_path: Path = STATE_FILE,
    ) -> None:
        if tk is None or ttk is None:
            raise RuntimeError("Tkinter is unavailable in this Python environment.")

        self.root = root
        self.project_root = Path(project_root)
        self.state_path = Path(state_path)
        self.python_exe = resolve_venv_python(self.project_root)

        self._closing = False
        self._proc: Optional[subprocess.Popen[str]] = None
        self._proc_lock = threading.Lock()
        self._stop_threads: List[threading.Thread] = []
        self._stopped_pids: set[int] = set()
        self._out_queue: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        self._poll_after_id: Optional[str] = None
        self._trace_suspended = False
        self._log_buffer = ConsoleLogBuffer(maxlen=CONSOLE_MAX_RECORDS)
        self._console_level_filter: str = "ALL"
        self._auto_scroll: bool = True
        self._level_pill_buttons: Dict[str, "tk.Button"] = {}
        self._autoscroll_btn: Optional["tk.Button"] = None

        saved_state = load_launcher_state(self.state_path)
        self._active_tab: str = str(saved_state.get("active_tab", "web"))
        if self._active_tab not in {tab[0] for tab in TAB_DEFINITIONS}:
            self._active_tab = "web"
        self._saved_donkey_remote_host: str = str(saved_state.get("donkey_remote_host", "") or "")

        self._vars: Dict[str, Dict[str, Any]] = {}
        self._tab_buttons: Dict[str, Dict[str, Any]] = {}
        self._tab_frames: Dict[str, "tk.Frame"] = {}
        self._env_badges: Dict[str, "tk.Label"] = {}
        self._tool_preset_buttons: Dict[str, "tk.Button"] = {}
        self._donkey_host_entry: Optional["tk.Entry"] = None
        self._donkey_local_radio: Optional["tk.Radiobutton"] = None
        self._donkey_remote_radio: Optional["tk.Radiobutton"] = None
        self._autodrive_launch_chk: Optional["tk.Checkbutton"] = None
        self._autodrive_headless_chk: Optional["tk.Checkbutton"] = None
        self._autodrive_nographics_chk: Optional["tk.Checkbutton"] = None

        self.cmd_preview_var = tk.StringVar(value="")
        self.status_text_var = tk.StringVar(value="Hazır")
        self._console_search_var = tk.StringVar(value="")
        self._console_search_var.trace_add("write", lambda *_args: self._rebuild_console_view())

        self._configure_window()
        self._configure_ttk_styles()
        self._init_variables(saved_state.get("tabs", {}))
        self._build_layout()
        self._select_tab(self._active_tab)
        self._update_command_preview()
        self._start_env_probe()
        self._schedule_output_poll()

        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _configure_window(self) -> None:
        self.root.title("RC Otonom Yarış Simülatörü — Başlatıcı (v8.3.3)")
        self.root.geometry("1160x800")
        self.root.minsize(980, 680)
        self.root.configure(bg=BG_CANVAS)

    def _configure_ttk_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_INPUT,
            foreground=TEXT_PRIMARY,
            arrowcolor=ACCENT_CYAN,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
            selectbackground=BG_INPUT,
            selectforeground=TEXT_PRIMARY,
            padding=4,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", BG_INPUT), ("disabled", BG_CARD)],
            foreground=[("readonly", TEXT_PRIMARY), ("disabled", TEXT_SECONDARY)],
            selectbackground=[("readonly", BG_INPUT)],
            selectforeground=[("readonly", TEXT_PRIMARY)],
        )
        style.configure(
            "Dark.Vertical.TScrollbar",
            background=BG_INPUT,
            troughcolor=BG_TERMINAL,
            bordercolor=BORDER,
            arrowcolor=TEXT_SECONDARY,
        )
        self.root.option_add("*TCombobox*Listbox.background", BG_INPUT)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT_PRIMARY)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_CYAN)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#080C12")

    def _init_variables(self, saved_tabs: Any) -> None:
        tabs_dict = saved_tabs if isinstance(saved_tabs, dict) else {}

        def _tab(name: str) -> Dict[str, Any]:
            val = tabs_dict.get(name, {})
            return val if isinstance(val, dict) else {}

        web_s = _tab("web")
        self._vars["web"] = {
            "port": tk.StringVar(value=str(web_s.get("port", "8080"))),
            "auto_browser": tk.BooleanVar(value=bool(web_s.get("auto_browser", True))),
            "profile": tk.StringVar(value=str(web_s.get("profile", "default"))),
            "lab_tab": tk.StringVar(value=str(web_s.get("lab_tab", "kontrol"))),
            "cpp_brain": tk.BooleanVar(value=bool(web_s.get("cpp_brain", True))),
            "pure_sensor": tk.BooleanVar(value=bool(web_s.get("pure_sensor", True))),
        }

        dk_s = _tab("donkey")
        remote_init = bool(dk_s.get("remote_mode", False))
        host_init = str(dk_s.get("host", "127.0.0.1") or "127.0.0.1")
        if remote_init and host_init != "127.0.0.1" and not self._saved_donkey_remote_host:
            self._saved_donkey_remote_host = host_init
        self._vars["donkey"] = {
            "remote_mode": tk.BooleanVar(value=remote_init),
            "host": tk.StringVar(value=host_init),
            "port": tk.StringVar(value=str(dk_s.get("port", "9091"))),
            "scene": tk.StringVar(value=str(dk_s.get("scene", "roboracingleague_1"))),
            "car_name": tk.StringVar(value=str(dk_s.get("car_name", "TR_Autonomous_YOLO11n"))),
            "max_speed": tk.StringVar(value=str(dk_s.get("max_speed", "6.5"))),
            "steering_sign": tk.StringVar(value=str(dk_s.get("steering_sign", "auto"))),
            "arena": tk.StringVar(value=str(dk_s.get("arena", "default"))),
            "show_hud": tk.BooleanVar(value=bool(dk_s.get("show_hud", True))),
            "no_viewer": tk.BooleanVar(value=bool(dk_s.get("no_viewer", False))),
            "record_telemetry": tk.StringVar(value=str(dk_s.get("record_telemetry", ""))),
        }

        ad_s = _tab("autodrive")
        self._vars["autodrive"] = {
            "mode": tk.StringVar(value=str(ad_s.get("mode", "server"))),
            "host": tk.StringVar(value=str(ad_s.get("host", "127.0.0.1"))),
            "port": tk.StringVar(value=str(ad_s.get("port", "4567"))),
            "variant": tk.StringVar(value=str(ad_s.get("variant", "practice"))),
            "arena": tk.StringVar(value=str(ad_s.get("arena", "default"))),
            "compute_hz": tk.StringVar(value=str(ad_s.get("compute_hz", "30.0"))),
            "launch_sim": tk.BooleanVar(value=bool(ad_s.get("launch_sim", True))),
            "show_hud": tk.BooleanVar(value=bool(ad_s.get("show_hud", True))),
            "headless_sim": tk.BooleanVar(value=bool(ad_s.get("headless_sim", False))),
            "no_graphics": tk.BooleanVar(value=bool(ad_s.get("no_graphics", False))),
            "record_telemetry": tk.StringVar(value=str(ad_s.get("record_telemetry", ""))),
        }

        f1_s = _tab("f1tenth")
        self._vars["f1tenth"] = {
            "map": tk.StringVar(value=str(f1_s.get("map", "Spielberg"))),
            "rivals": tk.StringVar(value=str(f1_s.get("rivals", "1"))),
            "laps": tk.StringVar(value=str(f1_s.get("laps", "2"))),
            "max_speed": tk.StringVar(value=str(f1_s.get("max_speed", "11.5"))),
            "race_profile": tk.StringVar(value=str(f1_s.get("race_profile", "championship"))),
            "controller": tk.StringVar(value=str(f1_s.get("controller", "sqp_mpcc_cpp"))),
            "headless": tk.BooleanVar(value=bool(f1_s.get("headless", False))),
            "slam_racing": tk.BooleanVar(value=bool(f1_s.get("slam_racing", True))),
            "icp_slam": tk.BooleanVar(value=bool(f1_s.get("icp_slam", False))),
            "min_time_raceline": tk.BooleanVar(value=bool(f1_s.get("min_time_raceline", True))),
            "ilc": tk.BooleanVar(value=bool(f1_s.get("ilc", True))),
            "cbf": tk.BooleanVar(value=bool(f1_s.get("cbf", True))),
            "h2h_game": tk.BooleanVar(value=bool(f1_s.get("h2h_game", False))),
            "blocking_rivals": tk.BooleanVar(value=bool(f1_s.get("blocking_rivals", False))),
            "oracle_rival": tk.BooleanVar(value=bool(f1_s.get("oracle_rival", False))),
            "record_telemetry": tk.StringVar(value=str(f1_s.get("record_telemetry", ""))),
        }

        ros2_s = _tab("ros2")
        self._vars["ros2"] = {
            "mode": tk.StringVar(value=str(ros2_s.get("mode", "autodrive"))),
            "race_phase": tk.StringVar(value=str(ros2_s.get("race_phase", "qualification"))),
            "autodrive_ns": tk.StringVar(value=str(ros2_s.get("autodrive_ns", "roboracer_1"))),
            "arena": tk.StringVar(value=str(ros2_s.get("arena", "default"))),
            "max_speed": tk.StringVar(value=str(ros2_s.get("max_speed", "6.5"))),
            "use_sim_time": tk.BooleanVar(value=bool(ros2_s.get("use_sim_time", False))),
            "self_test": tk.BooleanVar(value=bool(ros2_s.get("self_test", False))),
            "record_telemetry": tk.StringVar(value=str(ros2_s.get("record_telemetry", ""))),
        }

        gui_s = _tab("gui")
        self._vars["gui"] = {
            "profile": tk.StringVar(value=str(gui_s.get("profile", "bfmc_smart_city"))),
            "realism": tk.StringVar(value=str(gui_s.get("realism", "realistic"))),
            "conf": tk.StringVar(value=str(gui_s.get("conf", "0.35"))),
            "pure_onnx": tk.BooleanVar(value=bool(gui_s.get("pure_onnx", False))),
            "strict_sensor_only": tk.BooleanVar(value=bool(gui_s.get("strict_sensor_only", False))),
            "serial_port": tk.StringVar(value=str(gui_s.get("serial_port", ""))),
            "record_telemetry": tk.StringVar(value=str(gui_s.get("record_telemetry", ""))),
        }

        tools_s = _tab("tools")
        action_init = str(tools_s.get("action", "doctor"))
        if action_init not in TOOLS_ACTIONS:
            action_init = "doctor"
        self._vars["tools"] = {
            "action": tk.StringVar(value=action_init),
        }

        for tab_vars in self._vars.values():
            for var in tab_vars.values():
                var.trace_add("write", lambda *_args: self._on_option_changed())

    def _build_layout(self) -> None:
        shell = tk.Frame(self.root, bg=BG_CANVAS)
        shell.pack(fill="both", expand=True)

        # Left sidebar (~264px)
        sidebar = tk.Frame(shell, bg=BG_CARD, width=264)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        tk.Frame(shell, bg=BORDER, width=1).pack(side="left", fill="y")

        self._build_sidebar(sidebar)

        # Right workspace
        main_area = tk.Frame(shell, bg=BG_CANVAS)
        main_area.pack(side="left", fill="both", expand=True, padx=14, pady=14)

        self._build_config_card(main_area)
        self._build_action_bar(main_area)
        self._build_console_card(main_area)

    def _build_sidebar(self, sidebar: "tk.Frame") -> None:
        hdr = tk.Frame(sidebar, bg=BG_CARD, padx=16, pady=16)
        hdr.pack(fill="x")

        badge_row = tk.Frame(hdr, bg=BG_CARD)
        badge_row.pack(fill="x", anchor="w")
        tk.Label(
            badge_row,
            text="1:10 OTONOM RC",
            bg="#0F2E28",
            fg=ACCENT_GREEN,
            font=("Segoe UI", 8, "bold"),
            padx=7,
            pady=2,
        ).pack(side="left")

        tk.Label(
            hdr,
            text="Yarış Başlatıcı",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=FONT_TITLE,
            anchor="w",
        ).pack(fill="x", pady=(8, 2))
        tk.Label(
            hdr,
            text="v8.3.3 · C++17 + Pit-Wall Web 3B + YOLO11",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=FONT_SMALL,
            anchor="w",
        ).pack(fill="x")

        tk.Frame(sidebar, bg=BORDER, height=1).pack(fill="x", padx=12)

        nav_frame = tk.Frame(sidebar, bg=BG_CARD, pady=10)
        nav_frame.pack(fill="x")
        tk.Label(
            nav_frame,
            text="SİMÜLATÖRLER & ARAÇLAR",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
            padx=16,
        ).pack(fill="x", pady=(0, 6))

        for tab_id, title, _desc in TAB_DEFINITIONS:
            row = tk.Frame(nav_frame, bg=BG_CARD, cursor="hand2")
            row.pack(fill="x", padx=8, pady=2)

            bar = tk.Frame(row, bg=BG_CARD, width=4)
            bar.pack(side="left", fill="y")

            lbl = tk.Label(
                row,
                text=title,
                bg=BG_CARD,
                fg=TEXT_SECONDARY,
                font=FONT_UI,
                anchor="w",
                padx=12,
                pady=8,
            )
            lbl.pack(side="left", fill="x", expand=True)

            def _bind_click(widget: Any, tid: str = tab_id) -> None:
                widget.bind("<Button-1>", lambda _e: self._select_tab(tid))

            _bind_click(row)
            _bind_click(bar)
            _bind_click(lbl)
            self._tab_buttons[tab_id] = {"row": row, "bar": bar, "label": lbl}

        tk.Frame(sidebar, bg=BORDER, height=1).pack(fill="x", padx=12, pady=(8, 8))

        # System Status panel
        env_card = tk.Frame(sidebar, bg=BG_CARD, padx=14, pady=4)
        env_card.pack(fill="x")

        env_hdr = tk.Frame(env_card, bg=BG_CARD)
        env_hdr.pack(fill="x", pady=(0, 6))
        tk.Label(
            env_hdr,
            text="SİSTEM DURUMU",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left")
        refresh_btn = tk.Button(
            env_hdr,
            text="Yenile",
            bg=BG_INPUT,
            fg=ACCENT_CYAN,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            font=("Segoe UI", 8, "bold"),
            padx=7,
            pady=1,
            cursor="hand2",
            command=self._start_env_probe,
        )
        refresh_btn.pack(side="right")

        badge_specs = (
            ("venv", ".venv Python"),
            ("onnx", "ONNX Modeller"),
            ("cpp_core", "C++17 Çekirdek"),
            ("cuda", "CUDA GPU"),
            ("donkey", "DonkeySimWin"),
            ("autodrive", "AutoDRIVE Unity"),
            ("f1tenth", "F1TENTH Gym"),
        )
        for key, label_text in badge_specs:
            line = tk.Frame(env_card, bg=BG_CARD)
            line.pack(fill="x", pady=2)
            tk.Label(
                line,
                text=label_text,
                bg=BG_CARD,
                fg=TEXT_SECONDARY,
                font=FONT_SMALL,
                anchor="w",
            ).pack(side="left")
            pill = tk.Label(
                line,
                text="...",
                bg=BG_INPUT,
                fg=TEXT_SECONDARY,
                font=("Segoe UI", 8, "bold"),
                padx=7,
                pady=1,
            )
            pill.pack(side="right")
            self._env_badges[key] = pill

        # Bottom shortcut button
        bottom = tk.Frame(sidebar, bg=BG_CARD, padx=14, pady=14)
        bottom.pack(side="bottom", fill="x")
        self._shortcut_btn = tk.Button(
            bottom,
            text="Masaüstüne Kısayol Oluştur",
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            font=FONT_SMALL,
            pady=8,
            cursor="hand2",
            command=self._on_create_shortcut,
        )
        self._shortcut_btn.pack(fill="x")

    def _make_card(self, parent: "tk.Frame") -> "tk.Frame":
        return tk.Frame(
            parent,
            bg=BG_CARD,
            highlightthickness=1,
            highlightbackground=BORDER,
        )

    def _build_config_card(self, parent: "tk.Frame") -> None:
        card = self._make_card(parent)
        card.pack(fill="x")

        header = tk.Frame(card, bg=BG_CARD, padx=16, pady=12)
        header.pack(fill="x")
        self._card_title_lbl = tk.Label(
            header,
            text="",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 13, "bold"),
            anchor="w",
        )
        self._card_title_lbl.pack(fill="x")
        self._card_desc_lbl = tk.Label(
            header,
            text="",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=FONT_SMALL,
            anchor="w",
        )
        self._card_desc_lbl.pack(fill="x", pady=(2, 0))

        tk.Frame(card, bg=BORDER, height=1).pack(fill="x")

        self._form_host = tk.Frame(card, bg=BG_CARD, padx=16, pady=12)
        self._form_host.pack(fill="x")

        self._tab_frames["web"] = self._build_web_tab(self._form_host)
        self._tab_frames["donkey"] = self._build_donkey_tab(self._form_host)
        self._tab_frames["autodrive"] = self._build_autodrive_tab(self._form_host)
        self._tab_frames["f1tenth"] = self._build_f1tenth_tab(self._form_host)
        self._tab_frames["ros2"] = self._build_ros2_tab(self._form_host)
        self._tab_frames["gui"] = self._build_gui_tab(self._form_host)
        self._tab_frames["tools"] = self._build_tools_tab(self._form_host)

    def _configure_two_col_grid(self, frame: "tk.Frame") -> None:
        frame.columnconfigure(0, weight=1, uniform="form_col")
        frame.columnconfigure(1, weight=1, uniform="form_col")

    def _add_labeled_entry(
        self,
        parent: "tk.Frame",
        row: int,
        col: int,
        label: str,
        var: "tk.StringVar",
    ) -> "tk.Entry":
        cell = tk.Frame(parent, bg=BG_CARD)
        cell.grid(row=row, column=col, sticky="ew", padx=6, pady=5)
        tk.Label(
            cell,
            text=label,
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=FONT_SMALL,
            anchor="w",
        ).pack(fill="x", pady=(0, 3))
        entry = tk.Entry(
            cell,
            textvariable=var,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            insertbackground=ACCENT_CYAN,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor=ACCENT_CYAN,
            font=FONT_UI,
        )
        entry.pack(fill="x", ipady=5, padx=0)
        return entry

    def _add_labeled_combo(
        self,
        parent: "tk.Frame",
        row: int,
        col: int,
        label: str,
        var: "tk.StringVar",
        values: Sequence[str],
        readonly: bool = True,
    ) -> "ttk.Combobox":
        cell = tk.Frame(parent, bg=BG_CARD)
        cell.grid(row=row, column=col, sticky="ew", padx=6, pady=5)
        tk.Label(
            cell,
            text=label,
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=FONT_SMALL,
            anchor="w",
        ).pack(fill="x", pady=(0, 3))
        combo = ttk.Combobox(
            cell,
            textvariable=var,
            values=list(values),
            state="readonly" if readonly else "normal",
            style="Dark.TCombobox",
            font=FONT_UI,
        )
        combo.pack(fill="x")
        return combo

    def _pick_telemetry_file(self, var: "tk.StringVar") -> None:
        if filedialog is None:
            return
        initial_dir = str(self.project_root)
        current = var.get().strip()
        initial_file = "telemetry.jsonl"
        if current:
            cur_path = Path(current)
            if cur_path.parent.is_dir():
                initial_dir = str(cur_path.parent)
            if cur_path.name:
                initial_file = cur_path.name
        chosen = filedialog.asksaveasfilename(
            parent=self.root,
            title="Telemetri JSONL Kayıt Dosyası Seç",
            initialdir=initial_dir,
            initialfile=initial_file,
            defaultextension=".jsonl",
            filetypes=[("JSONL Telemetri", "*.jsonl"), ("Tüm Dosyalar", "*.*")],
        )
        if chosen:
            var.set(chosen)

    def _add_file_picker_entry(
        self,
        parent: "tk.Frame",
        row: int,
        col: int,
        label: str,
        var: "tk.StringVar",
        colspan: int = 1,
    ) -> "tk.Entry":
        cell = tk.Frame(parent, bg=BG_CARD)
        cell.grid(row=row, column=col, columnspan=colspan, sticky="ew", padx=6, pady=5)
        tk.Label(
            cell,
            text=label,
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=FONT_SMALL,
            anchor="w",
        ).pack(fill="x", pady=(0, 3))
        input_row = tk.Frame(cell, bg=BG_CARD)
        input_row.pack(fill="x")
        entry = tk.Entry(
            input_row,
            textvariable=var,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            insertbackground=ACCENT_CYAN,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor=ACCENT_CYAN,
            font=FONT_UI,
        )
        entry.pack(side="left", fill="x", expand=True, ipady=5)
        tk.Button(
            input_row,
            text="Seç...",
            bg=BG_INPUT,
            fg=ACCENT_CYAN,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            font=FONT_SMALL,
            padx=10,
            pady=4,
            cursor="hand2",
            command=lambda target_var=var: self._pick_telemetry_file(target_var),
        ).pack(side="left", padx=(6, 0))
        return entry

    def _add_checkbutton(
        self,
        parent: "tk.Frame",
        label: str,
        var: "tk.BooleanVar",
    ) -> "tk.Checkbutton":
        chk = tk.Checkbutton(
            parent,
            text=label,
            variable=var,
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            activebackground=BG_CARD,
            activeforeground=TEXT_PRIMARY,
            selectcolor=BG_INPUT,
            disabledforeground=TEXT_SECONDARY,
            relief="flat",
            bd=0,
            highlightthickness=0,
            font=FONT_UI,
            cursor="hand2",
        )
        return chk

    def _build_web_tab(self, parent: "tk.Frame") -> "tk.Frame":
        frame = tk.Frame(parent, bg=BG_CARD)
        self._configure_two_col_grid(frame)
        v = self._vars["web"]

        preset_bar = tk.Frame(frame, bg=BG_INPUT, padx=10, pady=6, highlightthickness=1, highlightbackground=BORDER)
        preset_bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=6, pady=(0, 6))
        tk.Label(
            preset_bar,
            text="Hızlı Profil:",
            bg=BG_INPUT,
            fg=TEXT_SECONDARY,
            font=FONT_SMALL,
        ).pack(side="left", padx=(0, 10))
        tk.Button(
            preset_bar,
            text="⚡ F1TENTH C++17 (Box-iLQR)",
            bg="#0C2A33",
            fg=ACCENT_CYAN,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=ACCENT_CYAN,
            font=FONT_SMALL,
            padx=10,
            pady=3,
            cursor="hand2",
            command=lambda: self._apply_web_preset("f1tenth_boxilqr"),
        ).pack(side="left", padx=(0, 8))
        tk.Button(
            preset_bar,
            text="🛡️ F1TENTH Saf Sensör",
            bg="#0F2E28",
            fg=ACCENT_GREEN,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=ACCENT_GREEN,
            font=FONT_SMALL,
            padx=10,
            pady=3,
            cursor="hand2",
            command=lambda: self._apply_web_preset("f1tenth_pure"),
        ).pack(side="left", padx=(0, 8))
        tk.Button(
            preset_bar,
            text="🏙️ BFMC Akıllı Şehir",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            font=FONT_SMALL,
            padx=10,
            pady=3,
            cursor="hand2",
            command=lambda: self._apply_web_preset("bfmc_city"),
        ).pack(side="left")

        self._add_labeled_entry(frame, 1, 0, "HTTP Sunucu Portu", v["port"])

        action_cell = tk.Frame(frame, bg=BG_CARD)
        action_cell.grid(row=1, column=1, sticky="ew", padx=6, pady=5)
        tk.Label(
            action_cell,
            text="Hızlı Tarayıcı Erişimi",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=FONT_SMALL,
            anchor="w",
        ).pack(fill="x", pady=(0, 3))
        tk.Button(
            action_cell,
            text="Tarayıcıda Aç (Pit-Wall Web 3B)",
            bg=BG_INPUT,
            fg=ACCENT_CYAN,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            font=FONT_UI_BOLD,
            pady=5,
            cursor="hand2",
            command=self._open_web_browser,
        ).pack(fill="x")

        self._add_labeled_combo(frame, 2, 0, "Yarışma Pisti Profili (--profile)", v["profile"], WEB_PROFILES)
        self._add_labeled_combo(frame, 2, 1, "Mühendislik Paneli Sekmesi (--lab-tab)", v["lab_tab"], WEB_LAB_TABS)

        flags_row = tk.Frame(frame, bg=BG_CARD)
        flags_row.grid(row=3, column=0, columnspan=2, sticky="w", padx=6, pady=(8, 2))
        self._add_checkbutton(flags_row, "Otomatik tarayıcı aç", v["auto_browser"]).pack(side="left", padx=(0, 16))
        self._add_checkbutton(flags_row, "C++17 F1TENTH Köprüsü", v["cpp_brain"]).pack(side="left", padx=(0, 16))
        self._add_checkbutton(flags_row, "Saf Sensör (Oraclesiz)", v["pure_sensor"]).pack(side="left")
        return frame

    def _apply_web_preset(self, preset: str) -> None:
        v = self._vars["web"]
        self._trace_suspended = True
        try:
            if preset == "f1tenth_boxilqr":
                v["profile"].set("roboracer_f1tenth")
                v["cpp_brain"].set(True)
                v["pure_sensor"].set(False)
                v["lab_tab"].set("kontrol")
            elif preset == "f1tenth_pure":
                v["profile"].set("roboracer_f1tenth")
                v["cpp_brain"].set(True)
                v["pure_sensor"].set(True)
                v["lab_tab"].set("kontrol")
            elif preset == "bfmc_city":
                v["profile"].set("bfmc_smart_city")
                v["cpp_brain"].set(True)
                v["pure_sensor"].set(True)
                v["lab_tab"].set("analiz")
        finally:
            self._trace_suspended = False
        self._update_command_preview()

    def _build_donkey_tab(self, parent: "tk.Frame") -> "tk.Frame":
        frame = tk.Frame(parent, bg=BG_CARD)
        self._configure_two_col_grid(frame)
        v = self._vars["donkey"]

        # Quick Local vs Remote mode selector
        mode_bar = tk.Frame(frame, bg=BG_INPUT, padx=10, pady=8, highlightthickness=1, highlightbackground=BORDER)
        mode_bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=6, pady=(0, 8))

        tk.Label(
            mode_bar,
            text="Bağlantı Modu:",
            bg=BG_INPUT,
            fg=TEXT_SECONDARY,
            font=FONT_SMALL,
        ).pack(side="left", padx=(0, 12))

        self._donkey_local_radio = tk.Radiobutton(
            mode_bar,
            text="Yerel Unity Simülatör (127.0.0.1)",
            variable=v["remote_mode"],
            value=False,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            activebackground=BG_INPUT,
            activeforeground=ACCENT_CYAN,
            selectcolor=BG_CARD,
            font=FONT_UI_BOLD,
            cursor="hand2",
            command=lambda: self._on_donkey_mode_toggle(remote=False),
        )
        self._donkey_local_radio.pack(side="left", padx=(0, 18))

        self._donkey_remote_radio = tk.Radiobutton(
            mode_bar,
            text="Uzak Online Yarış Sunucusu",
            variable=v["remote_mode"],
            value=True,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            activebackground=BG_INPUT,
            activeforeground=ACCENT_CYAN,
            selectcolor=BG_CARD,
            font=FONT_UI_BOLD,
            cursor="hand2",
            command=lambda: self._on_donkey_mode_toggle(remote=True),
        )
        self._donkey_remote_radio.pack(side="left")

        self._donkey_host_entry = self._add_labeled_entry(frame, 1, 0, "Sunucu Host / IP", v["host"])
        self._add_labeled_entry(frame, 1, 1, "TCP Port (varsayılan: 9091)", v["port"])
        self._add_labeled_combo(frame, 2, 0, "Unity Pist (Scene)", v["scene"], DONKEY_SCENES)
        self._add_labeled_entry(frame, 2, 1, "Araç / Takım Adı", v["car_name"])
        self._add_labeled_entry(frame, 3, 0, "Azami Hız (m/s)", v["max_speed"])
        self._add_labeled_combo(frame, 3, 1, "Direksiyon Ekseni", v["steering_sign"], DONKEY_STEERING_SIGNS)
        self._add_labeled_combo(frame, 4, 0, "Beyin Arenası (--arena)", v["arena"], DONKEY_ARENAS)
        self._add_file_picker_entry(
            frame,
            4,
            1,
            "Telemetri JSONL Kaydı (--record-telemetry, opsiyonel)",
            v["record_telemetry"],
        )

        flags_row = tk.Frame(frame, bg=BG_CARD)
        flags_row.grid(row=5, column=0, columnspan=2, sticky="w", padx=6, pady=(6, 0))
        self._add_checkbutton(flags_row, "HUD Aç (--show-hud)", v["show_hud"]).pack(side="left", padx=(0, 18))
        self._add_checkbutton(flags_row, "Spectator Kapat (--no-viewer)", v["no_viewer"]).pack(side="left")
        return frame

    def _build_autodrive_tab(self, parent: "tk.Frame") -> "tk.Frame":
        frame = tk.Frame(parent, bg=BG_CARD)
        self._configure_two_col_grid(frame)
        v = self._vars["autodrive"]

        mode_combo = self._add_labeled_combo(frame, 0, 0, "Köprü Modu", v["mode"], AUTODRIVE_MODES)
        mode_combo.bind("<<ComboboxSelected>>", lambda _e: self._sync_autodrive_controls())
        self._add_labeled_combo(frame, 0, 1, "Simülatör Varyantı", v["variant"], AUTODRIVE_VARIANTS)
        self._add_labeled_entry(frame, 1, 0, "Host / IP", v["host"])
        self._add_labeled_entry(frame, 1, 1, "Port (varsayılan: 4567)", v["port"])
        self._add_labeled_entry(frame, 2, 0, "Kontrol Döngü Frekansı (Hz)", v["compute_hz"])
        self._add_labeled_combo(frame, 2, 1, "Beyin Arenası (--arena)", v["arena"], AUTODRIVE_ARENAS)
        self._add_file_picker_entry(
            frame,
            3,
            0,
            "Telemetri JSONL Kaydı (--record-telemetry, opsiyonel)",
            v["record_telemetry"],
            colspan=2,
        )

        flags_row = tk.Frame(frame, bg=BG_CARD)
        flags_row.grid(row=4, column=0, columnspan=2, sticky="w", padx=6, pady=(8, 0))
        self._autodrive_launch_chk = self._add_checkbutton(
            flags_row,
            "Unity'yi Otomatik Başlat (--launch-sim)",
            v["launch_sim"],
        )
        self._autodrive_launch_chk.pack(side="left", padx=(0, 14))
        self._add_checkbutton(flags_row, "HUD Aç (--show-hud)", v["show_hud"]).pack(side="left", padx=(0, 14))
        self._autodrive_headless_chk = self._add_checkbutton(
            flags_row,
            "Headless Unity (--headless-sim)",
            v["headless_sim"],
        )
        self._autodrive_headless_chk.pack(side="left", padx=(0, 14))
        self._autodrive_nographics_chk = self._add_checkbutton(
            flags_row,
            "Grafiksiz (--no-graphics)",
            v["no_graphics"],
        )
        self._autodrive_nographics_chk.pack(side="left")
        self._sync_autodrive_controls()
        return frame

    def _build_f1tenth_tab(self, parent: "tk.Frame") -> "tk.Frame":
        frame = tk.Frame(parent, bg=BG_CARD)
        self._configure_two_col_grid(frame)
        v = self._vars["f1tenth"]

        preset_bar = tk.Frame(frame, bg=BG_INPUT, padx=10, pady=6, highlightthickness=1, highlightbackground=BORDER)
        preset_bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=6, pady=(0, 6))
        tk.Label(
            preset_bar,
            text="Hızlı Profil:",
            bg=BG_INPUT,
            fg=TEXT_SECONDARY,
            font=FONT_SMALL,
        ).pack(side="left", padx=(0, 10))
        tk.Button(
            preset_bar,
            text="Tier S Preset (C++17 SQP-MPCC)",
            bg="#0F2E28",
            fg=ACCENT_GREEN,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=ACCENT_GREEN,
            font=FONT_SMALL,
            padx=10,
            pady=3,
            cursor="hand2",
            command=lambda: self._apply_f1tenth_preset("tier_s"),
        ).pack(side="left", padx=(0, 8))
        tk.Button(
            preset_bar,
            text="Standart Preset (6.5 m/s LQR)",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            font=FONT_SMALL,
            padx=10,
            pady=3,
            cursor="hand2",
            command=lambda: self._apply_f1tenth_preset("standard"),
        ).pack(side="left")

        self._add_labeled_combo(frame, 1, 0, "Resmi F1 Pisti", v["map"], F1TENTH_MAPS)
        self._add_labeled_combo(frame, 1, 1, "AI Rakip Sayısı", v["rivals"], ("0", "1", "2"))
        self._add_labeled_entry(frame, 2, 0, "Hedef Tur Sayısı", v["laps"])
        self._add_labeled_entry(frame, 2, 1, "Azami Hız (m/s)", v["max_speed"])
        self._add_labeled_combo(frame, 3, 0, "Yarış Profili (--race-profile)", v["race_profile"], F1TENTH_PROFILES)
        self._add_labeled_combo(frame, 3, 1, "Kontrolcü (--controller)", v["controller"], F1TENTH_CONTROLLERS)
        self._add_file_picker_entry(
            frame,
            4,
            0,
            "Telemetri JSONL Kaydı (--record-telemetry, opsiyonel)",
            v["record_telemetry"],
            colspan=2,
        )

        flags_row_a = tk.Frame(frame, bg=BG_CARD)
        flags_row_a.grid(row=5, column=0, columnspan=2, sticky="w", padx=6, pady=(6, 0))
        self._add_checkbutton(flags_row_a, "Headless (--headless)", v["headless"]).pack(side="left", padx=(0, 14))
        self._add_checkbutton(flags_row_a, "2-Fazlı SLAM (--slam-racing)", v["slam_racing"]).pack(side="left", padx=(0, 14))
        self._add_checkbutton(flags_row_a, "2B ICP SLAM (--icp-slam)", v["icp_slam"]).pack(side="left", padx=(0, 14))
        self._add_checkbutton(flags_row_a, "Oracle Rakip (--oracle-rival)", v["oracle_rival"]).pack(side="left")

        flags_row_b = tk.Frame(frame, bg=BG_CARD)
        flags_row_b.grid(row=6, column=0, columnspan=2, sticky="w", padx=6, pady=(4, 0))
        self._add_checkbutton(flags_row_b, "Min-Süre Geç-Apex (--min-time-raceline)", v["min_time_raceline"]).pack(side="left", padx=(0, 14))
        self._add_checkbutton(flags_row_b, "12-Sektör ILC (--ilc)", v["ilc"]).pack(side="left", padx=(0, 12))
        self._add_checkbutton(flags_row_b, "2B QP CBF (--cbf)", v["cbf"]).pack(side="left", padx=(0, 12))
        self._add_checkbutton(flags_row_b, "Oyun-Teorik H2H (--h2h-game)", v["h2h_game"]).pack(side="left", padx=(0, 12))
        self._add_checkbutton(flags_row_b, "Bloklayan Rakip", v["blocking_rivals"]).pack(side="left")
        return frame

    def _apply_f1tenth_preset(self, preset: str) -> None:
        v = self._vars["f1tenth"]
        self._trace_suspended = True
        try:
            if preset == "tier_s":
                v["race_profile"].set("championship")
                v["controller"].set("sqp_mpcc_cpp")
                v["max_speed"].set("11.5")
                v["slam_racing"].set(True)
                v["min_time_raceline"].set(True)
                v["ilc"].set(True)
                v["cbf"].set(True)
                v["icp_slam"].set(False)
                v["headless"].set(False)
            else:
                v["race_profile"].set("standard")
                v["controller"].set("lqr")
                v["max_speed"].set("6.5")
                v["slam_racing"].set(False)
                v["min_time_raceline"].set(False)
                v["ilc"].set(False)
                v["cbf"].set(False)
                v["icp_slam"].set(False)
        finally:
            self._trace_suspended = False
        self._update_command_preview()

    def _build_ros2_tab(self, parent: "tk.Frame") -> "tk.Frame":
        frame = tk.Frame(parent, bg=BG_CARD)
        self._configure_two_col_grid(frame)
        v = self._vars["ros2"]

        self._add_labeled_combo(frame, 0, 0, "Yarışma Modu (--mode)", v["mode"], ROS2_MODES)
        self._add_labeled_combo(frame, 0, 1, "Yarışma Fazı (--race-phase)", v["race_phase"], ROS2_RACE_PHASES)
        self._add_labeled_combo(
            frame,
            1,
            0,
            "AutoDRIVE Ad Alanı (--autodrive-ns)",
            v["autodrive_ns"],
            ROS2_AUTODRIVE_NS,
            readonly=False,
        )
        self._add_labeled_entry(frame, 1, 1, "Azami Hız m/s (--max-speed)", v["max_speed"])
        self._add_labeled_combo(frame, 2, 0, "İzole Arena (--arena)", v["arena"], ROS2_ARENAS)
        self._add_file_picker_entry(
            frame,
            2,
            1,
            "Telemetri JSONL Kaydı (--record-telemetry, opsiyonel)",
            v["record_telemetry"],
        )

        flags_row = tk.Frame(frame, bg=BG_CARD)
        flags_row.grid(row=3, column=0, columnspan=2, sticky="w", padx=6, pady=(8, 0))
        self._add_checkbutton(flags_row, "Simülasyon Saati (--use-sim-time)", v["use_sim_time"]).pack(side="left", padx=(0, 18))
        self._add_checkbutton(flags_row, "Öz-Doğrulama (--self-test)", v["self_test"]).pack(side="left")
        return frame

    def _build_gui_tab(self, parent: "tk.Frame") -> "tk.Frame":
        frame = tk.Frame(parent, bg=BG_CARD)
        self._configure_two_col_grid(frame)
        v = self._vars["gui"]

        self._add_labeled_combo(frame, 0, 0, "Yarışma Profili", v["profile"], GUI_PROFILES)
        self._add_labeled_combo(frame, 0, 1, "Fizik & Sensör Modu", v["realism"], GUI_REALISMS)
        self._add_labeled_entry(frame, 1, 0, "YOLO Güven Eşiği (--conf)", v["conf"])
        self._add_labeled_entry(frame, 1, 1, "ESP32 Seri Port (opsiyonel, ör. COM3)", v["serial_port"])
        self._add_file_picker_entry(
            frame,
            2,
            0,
            "Telemetri JSONL Kaydı (--record-telemetry, opsiyonel)",
            v["record_telemetry"],
            colspan=2,
        )

        flags_row = tk.Frame(frame, bg=BG_CARD)
        flags_row.grid(row=3, column=0, columnspan=2, sticky="w", padx=6, pady=(8, 0))
        self._add_checkbutton(flags_row, "Saf ONNX Çıkarım (--pure-onnx)", v["pure_onnx"]).pack(side="left", padx=(0, 18))
        self._add_checkbutton(flags_row, "Saf Sensör Modu (--strict-sensor-only)", v["strict_sensor_only"]).pack(side="left")
        return frame

    def _build_tools_tab(self, parent: "tk.Frame") -> "tk.Frame":
        frame = tk.Frame(parent, bg=BG_CARD)
        self._configure_two_col_grid(frame)

        for idx, (action_id, label_text, subtitle) in enumerate(TOOLS_PRESETS):
            row_idx = idx // 2
            col_idx = idx % 2
            btn = tk.Button(
                frame,
                text=f"{label_text}\n{subtitle}",
                bg=BG_INPUT,
                fg=TEXT_PRIMARY,
                activebackground=BORDER,
                activeforeground=TEXT_PRIMARY,
                relief="flat",
                bd=0,
                highlightthickness=1,
                highlightbackground=BORDER,
                font=FONT_SMALL,
                justify="left",
                anchor="w",
                padx=10,
                pady=5,
                cursor="hand2",
                command=lambda act=action_id: self._on_tool_preset_click(act),
            )
            btn.grid(row=row_idx, column=col_idx, sticky="ew", padx=5, pady=3)
            self._tool_preset_buttons[action_id] = btn

        self._sync_tool_preset_styles()
        return frame

    def _build_action_bar(self, parent: "tk.Frame") -> None:
        bar = self._make_card(parent)
        bar.pack(fill="x", pady=(10, 10))

        preview_row = tk.Frame(bar, bg=BG_CARD)
        preview_row.pack(fill="x", padx=14, pady=(10, 6))
        tk.Label(
            preview_row,
            text="KOMUT ÖNİZLEME",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left", padx=(0, 10))

        self._preview_entry = tk.Entry(
            preview_row,
            textvariable=self.cmd_preview_var,
            state="readonly",
            readonlybackground=BG_INPUT,
            fg=ACCENT_CYAN,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            font=FONT_MONO_SMALL,
        )
        self._preview_entry.pack(side="left", fill="x", expand=True, ipady=5)

        self._copy_btn = tk.Button(
            preview_row,
            text="Kopyala",
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            font=FONT_SMALL,
            padx=12,
            pady=4,
            cursor="hand2",
            command=self._copy_command_preview,
        )
        self._copy_btn.pack(side="left", padx=(8, 0))

        btn_row = tk.Frame(bar, bg=BG_CARD)
        btn_row.pack(fill="x", padx=14, pady=(4, 10))

        self._start_btn = tk.Button(
            btn_row,
            text="▶ BAŞLAT",
            bg=ACCENT_GREEN,
            fg="#05130E",
            activebackground=ACCENT_GREEN_HOVER,
            activeforeground="#05130E",
            disabledforeground="#1F3B31",
            relief="flat",
            bd=0,
            font=("Segoe UI", 10, "bold"),
            padx=20,
            pady=7,
            cursor="hand2",
            command=self.start_process,
        )
        self._start_btn.pack(side="left")

        self._stop_btn = tk.Button(
            btn_row,
            text="■ DURDUR",
            bg=ACCENT_RED,
            fg=TEXT_PRIMARY,
            activebackground=ACCENT_RED_HOVER,
            activeforeground=TEXT_PRIMARY,
            disabledforeground="#7F4A4A",
            relief="flat",
            bd=0,
            font=("Segoe UI", 10, "bold"),
            padx=18,
            pady=7,
            state="disabled",
            cursor="hand2",
            command=self.stop_process,
        )
        self._stop_btn.pack(side="left", padx=(10, 0))

        tk.Button(
            btn_row,
            text="Logu Temizle",
            bg=BG_INPUT,
            fg=TEXT_SECONDARY,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            font=FONT_UI,
            padx=14,
            pady=7,
            cursor="hand2",
            command=self._clear_console,
        ).pack(side="left", padx=(10, 0))

        self._status_pill = tk.Label(
            btn_row,
            textvariable=self.status_text_var,
            bg="#0F2E28",
            fg=ACCENT_GREEN,
            font=FONT_UI_BOLD,
            padx=14,
            pady=5,
        )
        self._status_pill.pack(side="right")

    def _build_console_card(self, parent: "tk.Frame") -> None:
        card = self._make_card(parent)
        card.pack(fill="both", expand=True)

        hdr = tk.Frame(card, bg=BG_CARD, padx=14, pady=8)
        hdr.pack(fill="x")
        tk.Label(
            hdr,
            text="CANLI ÇIKTI KONSOLU",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left")

        pills_frame = tk.Frame(hdr, bg=BG_CARD)
        pills_frame.pack(side="left", padx=(12, 8))
        for lvl in CONSOLE_LEVELS:
            btn = tk.Button(
                pills_frame,
                text=lvl,
                bg=BG_INPUT,
                fg=TEXT_SECONDARY,
                activebackground=BORDER,
                activeforeground=TEXT_PRIMARY,
                relief="flat",
                bd=0,
                highlightthickness=1,
                highlightbackground=BORDER,
                font=("Segoe UI", 8, "bold"),
                padx=8,
                pady=2,
                cursor="hand2",
                command=lambda level=lvl: self._set_console_level_filter(level),
            )
            btn.pack(side="left", padx=2)
            self._level_pill_buttons[lvl] = btn

        tk.Label(
            hdr,
            text="Ara:",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=FONT_SMALL,
        ).pack(side="left", padx=(6, 4))
        search_entry = tk.Entry(
            hdr,
            textvariable=self._console_search_var,
            width=18,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            insertbackground=ACCENT_CYAN,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor=ACCENT_CYAN,
            font=FONT_SMALL,
        )
        search_entry.pack(side="left", ipady=2)

        self._autoscroll_btn = tk.Button(
            hdr,
            text="Oto-Kaydır: Açık",
            bg="#0F2E28",
            fg=ACCENT_GREEN,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
            cursor="hand2",
            command=self._toggle_auto_scroll,
        )
        self._autoscroll_btn.pack(side="left", padx=(8, 4))

        tk.Button(
            hdr,
            text="Logu Dışa Aktar",
            bg=BG_INPUT,
            fg=ACCENT_CYAN,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER,
            font=("Segoe UI", 8, "bold"),
            padx=9,
            pady=2,
            cursor="hand2",
            command=self._export_console,
        ).pack(side="left", padx=(2, 8))

        self._pid_label = tk.Label(
            hdr,
            text="PID: -",
            bg=BG_CARD,
            fg=TEXT_SECONDARY,
            font=FONT_MONO_SMALL,
        )
        self._pid_label.pack(side="right")

        self._sync_level_pill_styles()

        tk.Frame(card, bg=BORDER, height=1).pack(fill="x")

        body = tk.Frame(card, bg=BG_TERMINAL)
        body.pack(fill="both", expand=True)

        scrollbar = ttk.Scrollbar(body, orient="vertical", style="Dark.Vertical.TScrollbar")
        scrollbar.pack(side="right", fill="y")

        self._console_text = tk.Text(
            body,
            bg=BG_TERMINAL,
            fg=TEXT_PRIMARY,
            insertbackground=ACCENT_CYAN,
            selectbackground="#1E3A5F",
            relief="flat",
            bd=0,
            font=FONT_MONO_SMALL,
            wrap="word",
            padx=10,
            pady=8,
            state="disabled",
            yscrollcommand=scrollbar.set,
        )
        self._console_text.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self._console_text.yview)

        self._console_text.tag_configure("normal", foreground=TEXT_PRIMARY)
        self._console_text.tag_configure("info", foreground=ACCENT_CYAN)
        self._console_text.tag_configure("success", foreground=ACCENT_GREEN)
        self._console_text.tag_configure("warn", foreground=ACCENT_AMBER)
        self._console_text.tag_configure("error", foreground=ACCENT_RED)
        self._console_text.tag_configure("cmd", foreground="#A7F3D0")

        self._append_console(
            "[Başlatıcı] Hazır. Soldan bir simülatör veya doğrulama sekmesi seçip BAŞLAT'a tıklayın.\n",
            tag="info",
        )

    def _select_tab(self, tab_id: str) -> None:
        self._active_tab = tab_id
        for tid, widgets in self._tab_buttons.items():
            is_active = tid == tab_id
            widgets["row"].configure(bg=BG_INPUT if is_active else BG_CARD)
            widgets["bar"].configure(bg=ACCENT_CYAN if is_active else BG_CARD)
            widgets["label"].configure(
                bg=BG_INPUT if is_active else BG_CARD,
                fg=TEXT_PRIMARY if is_active else TEXT_SECONDARY,
                font=FONT_UI_BOLD if is_active else FONT_UI,
            )

        for tid, frame in self._tab_frames.items():
            if tid == tab_id:
                frame.pack(fill="x")
            else:
                frame.pack_forget()

        for tid, title, desc in TAB_DEFINITIONS:
            if tid == tab_id:
                self._card_title_lbl.configure(text=title)
                self._card_desc_lbl.configure(text=desc)
                break

        self._sync_autodrive_controls()
        self._sync_tool_preset_styles()
        self._update_command_preview()

    def _on_donkey_mode_toggle(self, remote: bool) -> None:
        v = self._vars["donkey"]
        self._trace_suspended = True
        try:
            current_host = v["host"].get().strip()
            if remote:
                if current_host and current_host != "127.0.0.1":
                    self._saved_donkey_remote_host = current_host
                v["remote_mode"].set(True)
                v["steering_sign"].set("unity")
                if self._saved_donkey_remote_host:
                    v["host"].set(self._saved_donkey_remote_host)
            else:
                if current_host and current_host != "127.0.0.1":
                    self._saved_donkey_remote_host = current_host
                v["remote_mode"].set(False)
                v["host"].set("127.0.0.1")
                v["steering_sign"].set("auto")
        finally:
            self._trace_suspended = False

        if remote and self._donkey_host_entry is not None:
            self._donkey_host_entry.focus_set()
            self._donkey_host_entry.icursor("end")
        self._update_command_preview()

    def _sync_autodrive_controls(self) -> None:
        if (
            self._autodrive_launch_chk is None
            or self._autodrive_headless_chk is None
            or self._autodrive_nographics_chk is None
        ):
            return
        is_server = self._vars["autodrive"]["mode"].get().strip() == "server"
        state = "normal" if is_server else "disabled"
        self._autodrive_launch_chk.configure(state=state)
        self._autodrive_headless_chk.configure(state=state)
        self._autodrive_nographics_chk.configure(state=state)

    def _sync_tool_preset_styles(self) -> None:
        active_action = self._vars["tools"]["action"].get()
        for act_id, btn in self._tool_preset_buttons.items():
            selected = act_id == active_action
            btn.configure(
                bg="#162838" if selected else BG_INPUT,
                highlightbackground=ACCENT_CYAN if selected else BORDER,
                fg=TEXT_PRIMARY if selected else TEXT_SECONDARY,
            )

    def _on_tool_preset_click(self, action_id: str) -> None:
        self._vars["tools"]["action"].set(action_id)
        self._sync_tool_preset_styles()
        self._update_command_preview()
        if not self.is_running():
            self.start_process()
        else:
            self._append_console(
                f"[Bilgi] Başka bir işlem çalışırken '{action_id}' seçildi; çalıştırmak için önce DURDUR'a tıklayın.\n",
                tag="warn",
            )

    def _on_option_changed(self) -> None:
        if self._trace_suspended:
            return
        dk_vars = self._vars.get("donkey", {})
        if dk_vars and dk_vars["remote_mode"].get():
            host_val = dk_vars["host"].get().strip()
            if host_val and host_val != "127.0.0.1":
                self._saved_donkey_remote_host = host_val
        self._sync_autodrive_controls()
        self._sync_tool_preset_styles()
        self._update_command_preview()

    def _collect_tab_options(self, tab_id: str) -> Dict[str, Any]:
        return {key: var.get() for key, var in self._vars[tab_id].items()}

    def _collect_full_state(self) -> Dict[str, Any]:
        return {
            "active_tab": self._active_tab,
            "donkey_remote_host": self._saved_donkey_remote_host,
            "tabs": {tid: self._collect_tab_options(tid) for tid in self._vars},
        }

    def save_state(self) -> None:
        try:
            save_launcher_state(self._collect_full_state(), self.state_path)
        except Exception:
            pass

    def _update_command_preview(self) -> None:
        try:
            argv = build_launch_command(
                self._active_tab,
                self._collect_tab_options(self._active_tab),
                python_exe=self.python_exe,
                project_root=self.project_root,
            )
            self.cmd_preview_var.set(format_command_preview(argv))
        except ValueError as exc:
            self.cmd_preview_var.set(f"[Geçersiz parametre] {exc}")

    def _copy_command_preview(self) -> None:
        text = self.cmd_preview_var.get()
        if not text:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self._copy_btn.configure(text="Kopyalandı!")
        self.root.after(1400, lambda: self._copy_btn.configure(text="Kopyala") if not self._closing else None)

    def _open_web_browser(self) -> None:
        w = self._vars["web"]
        port_raw = w["port"].get().strip()
        port = int(port_raw) if port_raw.isdigit() else 8080
        profile = w["profile"].get().strip() or "default"
        lab_tab = w["lab_tab"].get().strip() or "kontrol"
        cpp_brain = bool(w["cpp_brain"].get())
        pure_sensor = bool(w["pure_sensor"].get())
        try:
            from run_web import build_web_url

            url = build_web_url(
                port,
                profile=profile,
                cpp_brain=cpp_brain,
                pure_sensor=pure_sensor,
                lab_tab=lab_tab,
            )
        except Exception:
            from urllib.parse import urlencode

            base = f"http://127.0.0.1:{port}/web/"
            params: Dict[str, str] = {}
            if profile != "default":
                params["profile"] = profile
            if not cpp_brain:
                params["cpp"] = "0"
            if not pure_sensor:
                params["pure"] = "0"
            if lab_tab != "kontrol":
                params["tab"] = lab_tab
            url = f"{base}?{urlencode(params)}" if params else base
        webbrowser.open(url)
        self._append_console(f"[Web] Tarayıcı açılıyor: {url}\n", tag="info")

    def _start_env_probe(self) -> None:
        def _worker() -> None:
            env = probe_environment(self.project_root)
            if self._closing:
                return
            try:
                self.root.after(0, lambda: self._apply_env_probe(env))
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True, name="launcher-env-probe").start()

    def _apply_env_probe(self, env: Dict[str, Any]) -> None:
        if self._closing:
            return
        try:
            if not self.root.winfo_exists():
                return
        except Exception:
            return

        def _set_badge(key: str, ok: bool, ok_text: str, fail_text: str) -> None:
            lbl = self._env_badges.get(key)
            if lbl is None:
                return
            if ok:
                lbl.configure(text=ok_text, bg="#0F2E28", fg=ACCENT_GREEN)
            else:
                lbl.configure(text=fail_text, bg="#33260F", fg=ACCENT_AMBER)

        _set_badge("venv", bool(env.get("venv_python_exists")), "Hazır", "Sistem Py")
        onnx_ok = bool(env.get("detector_onnx")) and bool(env.get("classifier_onnx"))
        _set_badge("onnx", onnx_ok, "2/2 Hazır", "Eksik")
        _set_badge("cpp_core", bool(env.get("cpp_core_built")), "Hazır", "Derlenmedi")
        _set_badge("cuda", bool(env.get("cuda_available")), "CUDA", "CPU")
        _set_badge("donkey", bool(env.get("donkey_sim_exe")), "Kurulu", "Yok")
        _set_badge("autodrive", bool(env.get("autodrive_sim_exe")), "Kurulu", "Yok")
        _set_badge("f1tenth", bool(env.get("f1tenth_installed")), "Kurulu", "Yok")

    def _on_create_shortcut(self) -> None:
        self._shortcut_btn.configure(state="disabled", text="Kısayol Oluşturuluyor...")

        def _worker() -> None:
            try:
                lnk_path = create_desktop_shortcut(self.project_root)
                msg = ("success", f"[Kısayol] Masaüstü kısayolu oluşturuldu: {lnk_path}\n")
            except Exception as exc:
                msg = ("error", f"[Kısayol Hata] {exc}\n")

            if self._closing:
                return
            try:
                self.root.after(0, lambda: self._finish_shortcut_ui(msg))
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True, name="launcher-shortcut").start()

    def _finish_shortcut_ui(self, msg: Tuple[str, str]) -> None:
        if self._closing:
            return
        self._shortcut_btn.configure(state="normal", text="Masaüstüne Kısayol Oluştur")
        self._append_console(msg[1], tag=msg[0])

    def _set_status(self, text: str, kind: str) -> None:
        self.status_text_var.set(text)
        palette = {
            "ready": ("#0F2E28", ACCENT_GREEN),
            "running": ("#0D2D38", ACCENT_CYAN),
            "done": ("#0F2E28", ACCENT_GREEN),
            "error": ("#381619", ACCENT_RED),
        }
        bg, fg = palette.get(kind, ("#0F2E28", ACCENT_GREEN))
        self._status_pill.configure(bg=bg, fg=fg)

    def is_running(self) -> bool:
        with self._proc_lock:
            return self._proc is not None and self._proc.poll() is None

    def start_process(self) -> None:
        if self.is_running():
            self._append_console("[Uyarı] Zaten çalışan bir süreç var. Önce DURDUR'a basın.\n", tag="warn")
            return

        try:
            argv = build_launch_command(
                self._active_tab,
                self._collect_tab_options(self._active_tab),
                python_exe=self.python_exe,
                project_root=self.project_root,
            )
        except ValueError as exc:
            self._set_status("Hata", "error")
            self._append_console(f"[Parametre Hatası] {exc}\n", tag="error")
            return

        self.save_state()
        preview = format_command_preview(argv)
        self._append_console(f"\n$ {preview}\n", tag="cmd")

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        popen_kwargs: Dict[str, Any] = {
            "cwd": str(self.project_root),
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            )
        else:
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(argv, **popen_kwargs)
        except Exception as exc:
            self._set_status("Hata", "error")
            self._append_console(f"[Başlatma Hatası] {exc}\n", tag="error")
            return

        with self._proc_lock:
            self._proc = proc

        self._start_btn.configure(state="disabled")
        self._stop_btn.configure(state="normal")
        self._pid_label.configure(text=f"PID: {proc.pid}")
        self._set_status("Çalışıyor", "running")

        threading.Thread(
            target=self._reader_worker,
            args=(proc,),
            daemon=True,
            name=f"launcher-proc-{proc.pid}",
        ).start()

    def _reader_worker(self, proc: "subprocess.Popen[str]") -> None:
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    self._out_queue.put(("line", line))
        except Exception as exc:
            self._out_queue.put(("line", f"[Konsol Okuma Hatası] {exc}\n"))
        finally:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            rc = proc.wait()
            self._out_queue.put(("done", (proc, rc)))

    def _schedule_output_poll(self) -> None:
        if self._closing:
            return
        self._poll_after_id = self.root.after(60, self._poll_output_queue)

    def _poll_output_queue(self) -> None:
        if self._closing:
            return
        batch_records: List[Tuple[str, str, str]] = []
        for _ in range(250):
            try:
                kind, payload = self._out_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "line":
                rec = self._log_buffer.append(str(payload))
                batch_records.append(rec)
            elif kind == "done":
                proc, rc = payload
                with self._proc_lock:
                    is_current = self._proc is proc
                    if is_current:
                        self._proc = None
                    was_stopped = proc.pid in self._stopped_pids
                    self._stopped_pids.discard(proc.pid)
                if is_current:
                    self._start_btn.configure(state="normal")
                    self._stop_btn.configure(state="disabled")
                    self._pid_label.configure(text=f"PID: - (çıkış={rc})")
                    if was_stopped:
                        self._set_status("Hazır", "ready")
                    elif rc == 0:
                        self._set_status("Tamamlandı", "done")
                        batch_records.append(
                            self._log_buffer.append(
                                f"[Süreç tamamlandı: çıkış kodu {rc}]\n",
                                explicit_tag="success",
                            )
                        )
                    else:
                        self._set_status("Hata", "error")
                        batch_records.append(
                            self._log_buffer.append(
                                f"[Süreç sonlandı: çıkış kodu {rc}]\n",
                                explicit_tag="error",
                            )
                        )

        if batch_records:
            self._append_console_batch(batch_records)

        self._schedule_output_poll()

    def _on_process_stopped_ui(self, pid: int) -> None:
        if self._closing:
            return
        self._append_console(f"[Durduruldu] Süreç ağacı sonlandırıldı (PID={pid}).\n", tag="warn")
        if not self.is_running():
            self._set_status("Hazır", "ready")
            self._start_btn.configure(state="normal")
            self._stop_btn.configure(state="disabled")
            self._pid_label.configure(text="PID: -")

    def stop_process(self, quiet: bool = False) -> None:
        with self._proc_lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                return
            self._stopped_pids.add(proc.pid)
            self._stop_threads = [t for t in self._stop_threads if t.is_alive()]

        pid = proc.pid
        if not quiet and not self._closing:
            try:
                self._stop_btn.configure(state="disabled")
                self._set_status("Durduruluyor...", "running")
            except Exception:
                pass

        def _worker() -> None:
            terminate_process_tree(proc, soft_timeout=1.2, force_timeout=1.0)
            if not quiet and not self._closing:
                try:
                    self.root.after(0, lambda p=pid: self._on_process_stopped_ui(p))
                except Exception:
                    pass

        t = threading.Thread(target=_worker, daemon=False, name=f"launcher-stop-{pid}")
        with self._proc_lock:
            self._stop_threads.append(t)
        t.start()

    def wait_for_stop(self, timeout: float = 3.0) -> None:
        """Wait for any in-flight asynchronous process-tree termination threads."""
        with self._proc_lock:
            threads = list(self._stop_threads)
        deadline = max(0.0, float(timeout))
        for t in threads:
            if t.is_alive():
                t.join(timeout=deadline)

    def _sync_level_pill_styles(self) -> None:
        active = self._console_level_filter
        for lvl, btn in self._level_pill_buttons.items():
            selected = lvl == active
            btn.configure(
                bg="#162838" if selected else BG_INPUT,
                fg=ACCENT_CYAN if selected else TEXT_SECONDARY,
                highlightbackground=ACCENT_CYAN if selected else BORDER,
            )

    def _set_console_level_filter(self, level: str) -> None:
        self._console_level_filter = str(level or "ALL").upper()
        self._sync_level_pill_styles()
        self._rebuild_console_view()

    def _toggle_auto_scroll(self) -> None:
        self._auto_scroll = not self._auto_scroll
        if self._autoscroll_btn is not None:
            if self._auto_scroll:
                self._autoscroll_btn.configure(
                    text="Oto-Kaydır: Açık",
                    bg="#0F2E28",
                    fg=ACCENT_GREEN,
                )
            else:
                self._autoscroll_btn.configure(
                    text="Oto-Kaydır: Duraklatıldı",
                    bg="#33260F",
                    fg=ACCENT_AMBER,
                )
        if self._auto_scroll and not self._closing:
            self._console_text.see("end")

    def _export_console(self) -> None:
        if filedialog is None:
            return
        out_path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Konsol Logunu Dışa Aktar",
            initialdir=str(self.project_root),
            initialfile="launcher_console.log",
            defaultextension=".log",
            filetypes=[("Log Dosyası", "*.log"), ("Metin Dosyası", "*.txt"), ("Tüm Dosyalar", "*.*")],
        )
        if not out_path:
            return
        saved = self._log_buffer.export_to_file(
            out_path,
            level_filter=self._console_level_filter,
            search_query=self._console_search_var.get(),
        )
        self._append_console(f"[Konsol] Log dışa aktarıldı: {saved}\n", tag="success")

    def _coalesce_chunks(self, records: Sequence[Tuple[str, str, str]]) -> List[Tuple[str, str]]:
        chunks: List[Tuple[str, str]] = []
        for text, _level, tag in records:
            if chunks and chunks[-1][1] == tag:
                chunks[-1] = (chunks[-1][0] + text, tag)
            else:
                chunks.append((text, tag))
        return chunks

    def _insert_console_chunks(self, chunks: Sequence[Tuple[str, str]], replace: bool = False) -> None:
        if self._closing or not chunks and not replace:
            return
        self._console_text.configure(state="normal")
        if replace:
            self._console_text.delete("1.0", "end")
        for chunk_text, tag in chunks:
            self._console_text.insert("end", chunk_text, tag)
        line_count = int(self._console_text.index("end-1c").split(".")[0])
        if line_count > CONSOLE_MAX_RECORDS:
            self._console_text.delete("1.0", f"{line_count - (CONSOLE_MAX_RECORDS - 500)}.0")
        if self._auto_scroll:
            self._console_text.see("end")
        self._console_text.configure(state="disabled")

    def _rebuild_console_view(self) -> None:
        if self._closing:
            return
        matched = self._log_buffer.filter_records(
            level_filter=self._console_level_filter,
            search_query=self._console_search_var.get(),
        )
        chunks = self._coalesce_chunks(matched)
        self._insert_console_chunks(chunks, replace=True)

    def _append_console_batch(self, records: Sequence[Tuple[str, str, str]]) -> None:
        if self._closing or not records:
            return
        query = self._console_search_var.get()
        matched = [
            rec
            for rec in records
            if ConsoleLogBuffer.matches(rec, self._console_level_filter, query)
        ]
        if not matched:
            return
        self._insert_console_chunks(self._coalesce_chunks(matched), replace=False)

    def _clear_console(self) -> None:
        self._log_buffer.clear()
        self._console_text.configure(state="normal")
        self._console_text.delete("1.0", "end")
        self._console_text.configure(state="disabled")

    def _append_console(self, text: str, tag: str = "normal") -> None:
        if self._closing:
            return
        rec = self._log_buffer.append(text, explicit_tag=tag)
        self._append_console_batch((rec,))

    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._poll_after_id is not None:
            try:
                self.root.after_cancel(self._poll_after_id)
            except Exception:
                pass
            self._poll_after_id = None

        self.stop_process(quiet=True)
        self.save_state()

        try:
            self.root.quit()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="1:10 Otonom RC Yarış Simülatörü Grafik Başlatıcısı")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Ortam ve simülatör durumunu JSON olarak yazdırıp çık",
    )
    parser.add_argument(
        "--smoke-ms",
        type=int,
        default=0,
        help=">0 ise pencereyi belirtilen milisaniye açık tutup temizce kapat",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    configure_windows_console_utf8()
    args = parse_args(argv)

    if args.check:
        report = probe_environment(PROJECT_ROOT)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if tk is None:
        print("[HATA] Tkinter bu Python kurulumunda mevcut değil.", file=sys.stderr)
        return 1

    _enable_windows_dpi_awareness()
    root = tk.Tk()
    app = LauncherApp(root, project_root=PROJECT_ROOT, state_path=STATE_FILE)

    if int(args.smoke_ms) > 0:
        root.update_idletasks()
        root.after(int(args.smoke_ms), app.close)

    try:
        root.mainloop()
    finally:
        app.wait_for_stop(timeout=3.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
