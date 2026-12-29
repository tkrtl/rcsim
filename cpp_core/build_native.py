#!/usr/bin/env python3
"""Compile cpp_core/ into cpp_core/build/rcsim_core.{dll,so,dylib} with zero warnings.

Compiler auto-detection order:
1. ``ziglang`` Python package (zero external toolchain needed on Windows/Linux/macOS)
2. System ``g++`` (Linux CI, Jetson, Docker)
3. System ``clang++``
"""

import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import List

CPP_DIR = Path(__file__).resolve().parent
BUILD_DIR = CPP_DIR / "build"
INCLUDE_DIR = CPP_DIR / "include"
SOURCES = [
    CPP_DIR / "src" / "ekf_6state.cpp",
    CPP_DIR / "src" / "dare_lqr_4state.cpp",
    CPP_DIR / "src" / "safety_shield.cpp",
    CPP_DIR / "src" / "sqp_mpcc_7state.cpp",
    CPP_DIR / "src" / "cbf_safety_filter.cpp",
    CPP_DIR / "src" / "amcl_localizer.cpp",
    CPP_DIR / "src" / "pl_icp.cpp",
    CPP_DIR / "src" / "c_api.cpp",
]


def output_library_path() -> Path:
    system = platform.system().lower()
    if system == "windows":
        return BUILD_DIR / "rcsim_core.dll"
    if system == "darwin":
        return BUILD_DIR / "librcsim_core.dylib"
    return BUILD_DIR / "librcsim_core.so"


def detect_compiler_cmd() -> List[str]:
    if importlib.util.find_spec("ziglang") is not None:
        return [sys.executable, "-m", "ziglang", "c++"]
    for exe in ("g++", "clang++"):
        found = shutil.which(exe)
        if found:
            return [found]
    raise SystemExit(
        "[build_native] No C++17 compiler found. Install `ziglang` or system `g++`/`clang++`."
    )


def build() -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    out_path = output_library_path()

    cmd = detect_compiler_cmd()
    cmd.extend(
        [
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
        ]
    )
    if platform.system().lower() != "windows":
        cmd.append("-fPIC")
    cmd.extend(["-I", str(INCLUDE_DIR)])
    cmd.extend(str(src) for src in SOURCES)
    cmd.extend(["-o", str(out_path)])

    print("[build_native] Running:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, cwd=str(CPP_DIR), capture_output=True, text=True)
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    if res.returncode != 0:
        raise SystemExit(f"[build_native] Build failed (rc={res.returncode})")

    if platform.system().lower() == "windows":
        for ext in ("*.pdb", "*.lib"):
            for leftover in BUILD_DIR.glob(ext):
                try:
                    leftover.unlink()
                except OSError:
                    pass

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"[build_native] OK -> {out_path} ({size_kb:.1f} KiB)", flush=True)
    return out_path


if __name__ == "__main__":
    build()
