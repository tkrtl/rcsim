#!/usr/bin/env python3
"""
Unified orchestration, health check, test, evaluation, benchmark, and launch CLI
for the 1:10 Autonomous RC Simulator.

Subcommands:
    doctor        Validate Python environment, imports, config, assets, and ONNX models
    test          Run the pytest unit/integration test suite
    eval          Run all 5 headless evaluation scenarios (--quick for 1 lap)
    competition   Run European 1:10 competition profiles (BFMC, RoboRacer, Carolo-Cup)
    benchmark     Run DonkeyCar and AutoDRIVE protocol benchmarks (--frames N)
    unseen-tracks Run procedural Fourier unseen-track pure-LiDAR stress benchmark
    sim-to-real   Run Sim-to-Real latency, noise, servo, and slip stress validation
    robustness    Run Domain Randomization lighting x tire grip robustness matrix
    f1tenth-bench Run multi-map F1TENTH Gym LQR vs Pure-Pursuit & Frenet benchmark
    full-verify   Run doctor -> test -> eval -> benchmark end-to-end
    launch        Launch simulator/bridge target (gui, web, donkey, autodrive, ros2, sim-suite)
"""

import argparse
import contextlib
from datetime import datetime, timezone
import importlib
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

LAUNCH_TARGETS: Dict[str, str] = {
    "launcher": "launcher_gui.py",
    "gui": "main.py",
    "web": "run_web.py",
    "donkey": "donkey_online_client.py",
    "autodrive": "autodrive_direct_bridge.py",
    "ros2": "ros2_online_race_node.py",
    "f1tenth": "f1tenth_gym_runner.py",
    "sim-suite": "run_sim_suite.py",
    "install-sims": os.path.join("scripts", "install_official_sims.py"),
}

REQUIRED_PACKAGES = (
    "cv2",
    "numpy",
    "onnxruntime",
    "pygame",
    "yaml",
    "socketio",
    "pytest",
)

CORE_MODULES = (
    "config",
    "asset_generator",
    "track_and_physics",
    "camera_3d_renderer",
    "perception_tracker",
    "fusion_and_controller",
    "core_racing_brain",
    "competition_env",
    "slam_mapper",
    "telemetry_recorder",
    "sim_to_real_harness",
    "headless_eval",
    "visual_eval_suite",
    "sim_hud",
    "run_sim_suite",
    "donkey_online_client",
    "autodrive_direct_bridge",
    "ros2_online_race_node",
    "f1tenth_gym_runner",
    "launcher_gui",
    "scripts.unseen_track_benchmark",
    "scripts.robustness_matrix",
    "scripts.multi_map_f1tenth_bench",
    "scripts.championship_benchmark",
    "scripts.sysid_calibrate",
    "scripts.reference_certification",
    "scripts.install_official_sims",
    "scripts.setup_autodrive",
    "control_modules.lqr_mpc",
    "control_modules.map_controller",
    "control_modules.frenet_overtake",
    "control_modules.adaptive_friction",
    "control_modules.city_router",
    "control_modules.sqp_mpcc_controller",
    "control_modules.min_time_raceline",
    "control_modules.frenet_rival_predictor",
    "control_modules.cbf_safety_filter",
    "control_modules.h2h_game_planner",
    "scripts.tier_s_benchmark",
    "core.types",
    "core.vehicle_params",
    "core.fault_and_delay",
    "core.state_estimator",
    "core.safety_shield",
    "core.cpp_bridge",
    "arenas.f1tenth.f1tenth_brain",
    "arenas.f1tenth.ros2_node",
    "arenas.open_track.open_track_brain",
    "arenas.donkey.donkey_brain",
    "arenas.urban.urban_brain",
    "hardware.esp32_serial",
    "perception_modules.bev_lane_tracker",
)

EXPECTED_ASSETS = (
    "asphalt.png",
    "curb_red_white.png",
    "wall_barrier.png",
    "rc_car.png",
    "box_obstacle.png",
    "traffic_cone.png",
    "pedestrian.png",
    "sign_stop.png",
    "traffic_light.png",
)


def _dim_matches(dim: Any, expected: int) -> bool:
    """Return True if an ONNX tensor dimension matches `expected` or is dynamic (str/None)."""
    if dim is None or isinstance(dim, str):
        return True
    return int(dim) == int(expected)


def _check_onnx_model(
    model_path: str,
    expected_hw: Sequence[int],
    expected_classes: int,
    is_detector: bool,
) -> Dict[str, Any]:
    """Inspect an ONNX model's existence, input size, and class dimension without modifying it."""
    info: Dict[str, Any] = {
        "path": model_path,
        "exists": os.path.isfile(model_path),
        "ok": False,
    }
    if not info["exists"]:
        info["error"] = f"Missing model file: {model_path}"
        return info

    info["size_bytes"] = os.path.getsize(model_path)
    if info["size_bytes"] <= 0:
        info["error"] = f"Empty model file: {model_path}"
        return info

    try:
        import onnxruntime as ort

        session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        in_shape = list(inputs[0].shape) if inputs else []
        out_shape = list(outputs[0].shape) if outputs else []
        info["input_shape"] = in_shape
        info["output_shape"] = out_shape

        exp_h, exp_w = int(expected_hw[0]), int(expected_hw[1])
        hw_ok = (
            len(in_shape) == 4
            and _dim_matches(in_shape[1], 3)
            and _dim_matches(in_shape[2], exp_h)
            and _dim_matches(in_shape[3], exp_w)
        )
        out_dim1 = out_shape[1] if len(out_shape) >= 2 else None
        if isinstance(out_dim1, int):
            # YOLO ONNX output shape is [batch, 4 + num_classes, num_anchors];
            # Classifier ONNX output shape is [batch, num_classes]
            cls_count: Optional[int] = (int(out_dim1) - 4) if is_detector else int(out_dim1)
            cls_ok = cls_count == int(expected_classes)
        elif out_dim1 is None or isinstance(out_dim1, str):
            cls_count = None
            cls_ok = True
        else:
            cls_count = -1
            cls_ok = False

        info["num_classes"] = cls_count
        info["ok"] = bool(hw_ok and cls_ok)
        if not info["ok"]:
            info["error"] = (
                f"Unexpected ONNX signature: input={in_shape} (expected [*, 3, {exp_h}, {exp_w}]), "
                f"classes={cls_count} (expected {expected_classes})"
            )
    except Exception as exc:
        info["error"] = str(exc)
    return info


def run_doctor() -> Dict[str, Any]:
    """Run environment, import, config, asset, ONNX model, and repo hygiene checks."""
    errors: List[str] = []
    checks: Dict[str, Any] = {}

    # 1. Python & dependencies
    pkg_versions: Dict[str, Optional[str]] = {}
    missing_pkgs: List[str] = []
    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            pkg_versions[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception as exc:
            pkg_versions[pkg] = None
            missing_pkgs.append(f"{pkg}: {exc}")

    providers: List[str] = []
    try:
        from perception_tracker import preload_nvidia_cuda_libs

        preload_nvidia_cuda_libs()
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
    except Exception:
        providers = []

    deps_ok = sys.version_info >= (3, 10) and not missing_pkgs
    checks["python_and_deps"] = {
        "ok": deps_ok,
        "executable": sys.executable,
        "python_version": sys.version.split()[0],
        "packages": pkg_versions,
        "onnx_providers": providers,
        "missing": missing_pkgs,
    }
    if not deps_ok:
        errors.append(f"Missing/incompatible Python dependencies: {missing_pkgs}")

    # 2. Core module imports
    failed_imports: Dict[str, str] = {}
    for mod_name in CORE_MODULES:
        try:
            importlib.import_module(mod_name)
        except Exception as exc:
            failed_imports[mod_name] = str(exc)
    imports_ok = len(failed_imports) == 0
    checks["core_imports"] = {
        "ok": imports_ok,
        "modules": list(CORE_MODULES),
        "failed": failed_imports,
    }
    if not imports_ok:
        errors.append(f"Failed core module imports: {failed_imports}")

    # 3. Config loading
    cfg: Dict[str, Any] = {}
    config_ok = False
    cfg_error = None
    cfg_file = None
    try:
        from config import config_path, load_config, resolve_path

        cfg_file = config_path()
        cfg = load_config()
        required_sections = (
            "models",
            "camera",
            "vehicle",
            "lidar",
            "track",
            "control",
            "perception",
            "semantics",
            "evaluation",
        )
        missing_sections = [s for s in required_sections if not isinstance(cfg.get(s), dict)]
        config_ok = os.path.isfile(cfg_file) and len(missing_sections) == 0
        if not config_ok:
            cfg_error = f"config_file_exists={os.path.isfile(cfg_file)}, missing_sections={missing_sections}"
    except Exception as exc:
        cfg_error = str(exc)
        resolve_path = lambda p: p if os.path.isabs(p) else os.path.join(BASE_DIR, p)

    checks["config"] = {
        "ok": config_ok,
        "path": cfg_file,
        "error": cfg_error,
    }
    if not config_ok:
        errors.append(f"Config check failed: {cfg_error}")

    # 4. Resolved assets directory
    assets_dir = resolve_path("assets")
    assets_exists = os.path.isdir(assets_dir)
    missing_assets = [
        name for name in EXPECTED_ASSETS if not os.path.isfile(os.path.join(assets_dir, name))
    ] if assets_exists else list(EXPECTED_ASSETS)
    assets_ok = assets_exists and len(missing_assets) == 0
    checks["assets"] = {
        "ok": assets_ok,
        "resolved_dir": assets_dir,
        "file_count": len(os.listdir(assets_dir)) if assets_exists else 0,
        "missing": missing_assets,
    }
    if not assets_ok:
        errors.append(f"Assets check failed at {assets_dir}: missing={missing_assets}")

    # 5. Canonical ONNX models (14-class 768x768 detector, 10-class 128x128 classifier)
    models_cfg = cfg.get("models", {})
    det_path = resolve_path(models_cfg.get("detector", "models/best_detector.onnx"))
    cls_path = resolve_path(models_cfg.get("classifier", "models/best_sign_cls.onnx"))
    det_imgsz = int(models_cfg.get("detector_imgsz", 768))
    cls_imgsz = int(models_cfg.get("classifier_imgsz", 128))

    det_check = _check_onnx_model(
        det_path, expected_hw=(det_imgsz, det_imgsz), expected_classes=14, is_detector=True
    )
    cls_check = _check_onnx_model(
        cls_path, expected_hw=(cls_imgsz, cls_imgsz), expected_classes=10, is_detector=False
    )
    models_ok = bool(det_check["ok"] and cls_check["ok"])
    checks["models"] = {
        "ok": models_ok,
        "detector": det_check,
        "classifier": cls_check,
    }
    if not det_check["ok"]:
        errors.append(f"Detector ONNX check failed: {det_check.get('error')}")
    if not cls_check["ok"]:
        errors.append(f"Classifier ONNX check failed: {cls_check.get('error')}")

    # 6. No stray duplicate online_competitions/docker/assets
    stray_docker_assets = os.path.join(BASE_DIR, "online_competitions", "docker", "assets")
    no_stray_assets = not os.path.exists(stray_docker_assets)
    checks["no_stray_docker_assets"] = {
        "ok": no_stray_assets,
        "checked_path": stray_docker_assets,
    }
    if not no_stray_assets:
        errors.append(f"Stray duplicate assets directory exists: {stray_docker_assets}")

    overall_ok = all(bool(item.get("ok")) for item in checks.values())
    return {
        "ok": overall_ok,
        "checks": checks,
        "errors": errors,
    }


def run_pytest_suite(extra_args: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Execute the pytest suite using the active Python interpreter."""
    cmd = [sys.executable, "-m", "pytest", "-q", *(extra_args or ())]
    started = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    duration_sec = round(time.perf_counter() - started, 3)
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "command": cmd,
        "duration_sec": duration_sec,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _build_eval_scenarios(quick: bool) -> List[Dict[str, Any]]:
    """Build the 5 canonical headless evaluation scenario configurations."""
    target_laps = 1 if quick else 2
    default_max_sec = 45.0 if quick else 60.0
    bev_max_sec = 45.0 if quick else 65.0
    return [
        {
            "name": "empty_fusion",
            "params": {
                "with_obstacles": False,
                "with_camera": False,
                "white_line_mode": False,
                "brain_type": "fusion",
                "dt": 0.02,
                "target_laps": target_laps,
                "max_seconds": default_max_sec,
            },
        },
        {
            "name": "obstacle_fusion",
            "params": {
                "with_obstacles": True,
                "with_camera": False,
                "white_line_mode": False,
                "brain_type": "fusion",
                "dt": 0.02,
                "target_laps": target_laps,
                "max_seconds": default_max_sec,
            },
        },
        {
            "name": "empty_core",
            "params": {
                "with_obstacles": False,
                "with_camera": False,
                "white_line_mode": False,
                "brain_type": "core",
                "dt": 0.02,
                "target_laps": target_laps,
                "max_seconds": default_max_sec,
            },
        },
        {
            "name": "obstacle_core",
            "params": {
                "with_obstacles": True,
                "with_camera": False,
                "white_line_mode": False,
                "brain_type": "core",
                "dt": 0.02,
                "target_laps": target_laps,
                "max_seconds": default_max_sec,
            },
        },
        {
            "name": "bev_white_line",
            "params": {
                "with_obstacles": True,
                "with_camera": True,
                "white_line_mode": True,
                "brain_type": "fusion",
                "dt": 0.025,
                "target_laps": target_laps,
                "max_seconds": bev_max_sec,
            },
        },
    ]


def _resolve_baseline_path(path_arg: str) -> str:
    """Resolve 'default' or a user-supplied baseline path."""
    raw = str(path_arg).strip()
    if raw.lower() == "default":
        return os.path.join(BASE_DIR, "benchmarks", "baseline.json")
    abs_cwd = os.path.abspath(raw)
    if os.path.exists(abs_cwd) or os.path.isabs(raw):
        return abs_cwd
    candidate = os.path.join(BASE_DIR, raw)
    return candidate if os.path.exists(candidate) else abs_cwd


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> str:
    """Atomically write JSON payload to disk, creating parent directories as needed."""
    out_abs = os.path.abspath(path)
    out_dir = os.path.dirname(out_abs)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{out_abs}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(tmp_path, out_abs)
    return out_abs


def run_eval_suite(
    quick: bool = False,
    realism: Optional[str] = None,
    use_onnx: bool = False,
    baseline: Optional[str] = None,
    save_baseline: Optional[str] = None,
) -> Dict[str, Any]:
    """Run all 5 headless evaluation scenarios and require finished==True and collisions==0."""
    from config import load_config
    from headless_eval import compare_against_baseline, run_headless_evaluation

    resolved_realism: Optional[str] = None
    if realism is not None:
        resolved_realism = str(realism).strip().lower()
        if resolved_realism not in ("ideal", "realistic"):
            raise ValueError(f"Unsupported realism '{realism}'. Must be 'ideal' or 'realistic'.")

    cfg = load_config()
    scenarios = _build_eval_scenarios(quick=quick)
    results: Dict[str, Dict[str, Any]] = {}
    suite_started = time.perf_counter()

    for spec in scenarios:
        name = spec["name"]
        params = dict(spec["params"])
        if resolved_realism is not None:
            params["realism"] = resolved_realism
        if use_onnx:
            params["use_onnx"] = True
        target_laps = int(params["target_laps"])
        t0 = time.perf_counter()
        report = run_headless_evaluation(cfg=cfg, verbose=False, **params)
        wall_sec = round(time.perf_counter() - t0, 3)

        scenario_ok = (
            report.get("finished") is True
            and int(report.get("collisions", -1)) == 0
            and int(report.get("laps_completed", 0)) >= target_laps
        )
        results[name] = {
            **report,
            "dt": params["dt"],
            "target_laps": target_laps,
            "wall_time_sec": wall_sec,
            "ok": bool(scenario_ok),
        }

    overall_ok = all(item["ok"] for item in results.values())
    suite_report: Dict[str, Any] = {
        "ok": overall_ok,
        "quick": bool(quick),
        "realism": resolved_realism or "ideal",
        "use_onnx": bool(use_onnx),
        "target_laps": 1 if quick else 2,
        "duration_sec": round(time.perf_counter() - suite_started, 3),
        "scenarios": results,
    }
    if save_baseline:
        save_target = _resolve_baseline_path(save_baseline)
        baseline_payload = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "quick": bool(quick),
            "realism": suite_report["realism"],
            "use_onnx": bool(use_onnx),
            "target_laps": suite_report["target_laps"],
            "scenarios": results,
        }
        suite_report["saved_baseline_path"] = _atomic_write_json(save_target, baseline_payload)

    if baseline:
        baseline_path = _resolve_baseline_path(baseline)
        with open(baseline_path, "r", encoding="utf-8") as b_handle:
            baseline_data = json.load(b_handle)
        comparison = compare_against_baseline(suite_report, baseline_data)
        suite_report["baseline_path"] = baseline_path
        suite_report["baseline_comparison"] = comparison
        if not comparison["ok"]:
            suite_report["ok"] = False
    return suite_report


def _merge_count_dicts(dicts: Sequence[Dict[str, int]]) -> Dict[str, int]:
    merged: Dict[str, int] = {}
    for item in dicts:
        for key, val in (item or {}).items():
            merged[key] = merged.get(key, 0) + int(val)
    return merged


def run_competition_suite(
    profiles: Optional[Sequence[str]] = None,
    quick: bool = False,
    use_onnx: bool = False,
    seeds: int = 1,
    realism: str = "realistic",
) -> Dict[str, Any]:
    """Run European 1:10 competition profiles (BFMC, RoboRacer, Carolo-Cup) and aggregate referee metrics."""
    from competition_env import COMPETITION_PROFILES, CompetitionReferee
    from config import load_config
    from headless_eval import run_headless_evaluation

    default_order = ("bfmc_smart_city", "roboracer_f1tenth", "carolo_cup")
    if profiles is None:
        profile_list = list(default_order)
    elif isinstance(profiles, str):
        profile_list = [p.strip() for p in profiles.split(",") if p.strip()]
    else:
        profile_list = [str(p).strip() for p in profiles if str(p).strip()]

    if not profile_list:
        profile_list = list(default_order)
    for prof in profile_list:
        if prof not in COMPETITION_PROFILES:
            valid = ", ".join(sorted(COMPETITION_PROFILES))
            raise ValueError(f"Unknown competition profile '{prof}'. Valid: {valid}")

    seeds_count = int(seeds)
    if seeds_count <= 0:
        raise ValueError("seeds must be a positive integer")
    if realism not in ("realistic", "ideal"):
        raise ValueError(f"Unsupported realism '{realism}'. Must be 'realistic' or 'ideal'.")

    cfg = load_config()
    if quick:
        max_seconds = 10.0 if use_onnx else 20.0
        target_laps = 1
        dt = 0.04 if use_onnx else 0.02
    else:
        max_seconds = 45.0
        target_laps = 2
        dt = 0.02

    suite_started = time.perf_counter()
    profile_results: Dict[str, Dict[str, Any]] = {}

    for prof in profile_list:
        t0 = time.perf_counter()
        runs: List[Dict[str, Any]] = []
        for idx in range(seeds_count):
            seed_val = 42 + idx
            rep = run_headless_evaluation(
                max_seconds=max_seconds,
                dt=dt,
                target_laps=target_laps,
                cfg=cfg,
                verbose=False,
                with_obstacles=True,
                with_camera=True,
                brain_type="fusion",
                use_onnx=bool(use_onnx),
                profile=prof,
                realism=realism,
                seed=seed_val,
                randomize=(seeds_count > 1 and idx > 0),
            )
            runs.append(rep)

        wall_sec = round(time.perf_counter() - t0, 3)
        avg_score = round(sum(float(r["competition_score"]) for r in runs) / len(runs), 2)
        any_dq = any(bool(r["disqualified"]) for r in runs)
        grade = CompetitionReferee._compute_grade(avg_score, any_dq)
        best_laps = [r["best_lap_sec"] for r in runs if r.get("best_lap_sec") is not None]
        providers = [r.get("active_provider") for r in runs if r.get("active_provider")]
        active_provider = providers[0] if providers else ("CPUExecutionProvider" if use_onnx else "synthetic")
        total_laps = sum(int(r.get("laps_completed", 0)) for r in runs)
        total_collisions = sum(int(r.get("collisions", 0)) for r in runs)
        total_wall_col = sum(int(r.get("wall_collisions", 0)) for r in runs)
        total_obs_col = sum(int(r.get("obstacle_collisions", 0)) for r in runs)
        total_flags = sum(int(r.get("flags", 0)) for r in runs)
        violations = _merge_count_dicts([r.get("violations", {}) for r in runs])
        bonuses = _merge_count_dicts([r.get("bonuses", {}) for r in runs])
        avg_right_lane = round(sum(float(r.get("right_lane_pct", 100.0)) for r in runs) / len(runs), 1)
        min_dist_req = 10.0 if quick else 25.0
        prof_ok = bool(
            not any_dq
            and avg_score >= 65.0
            and all(float(r.get("distance_m", 0.0)) >= min_dist_req for r in runs)
        )

        profile_results[prof] = {
            "profile": prof,
            "realism": realism,
            "seeds": seeds_count,
            "score": avg_score,
            "grade": grade,
            "laps_completed": total_laps,
            "best_lap_sec": min(best_laps) if best_laps else None,
            "collisions": total_collisions,
            "wall_collisions": total_wall_col,
            "obstacle_collisions": total_obs_col,
            "violations": violations,
            "bonuses": bonuses,
            "flags": total_flags,
            "disqualified": any_dq,
            "right_lane_pct": avg_right_lane,
            "active_provider": active_provider,
            "wall_time_sec": wall_sec,
            "ok": prof_ok,
            "runs": runs,
        }

    overall_ok = all(item["ok"] for item in profile_results.values())
    return {
        "ok": overall_ok,
        "quick": bool(quick),
        "use_onnx": bool(use_onnx),
        "realism": realism,
        "seeds": seeds_count,
        "duration_sec": round(time.perf_counter() - suite_started, 3),
        "profiles": profile_results,
    }


def run_full_benchmarks(frames: int = 50) -> Dict[str, Any]:
    """Wrap run_sim_suite protocol benchmarks without duplicating benchmark logic."""
    if int(frames) <= 0:
        raise ValueError("frames must be a positive integer")

    from run_sim_suite import benchmark_autodrive, benchmark_donkeycar

    started = time.perf_counter()
    donkey = benchmark_donkeycar(int(frames))
    autodrive = benchmark_autodrive(int(frames))
    results = [donkey, autodrive]
    min_fps = 30.0
    ok = all(float(item.get("fps", 0.0)) >= min_fps for item in results)
    return {
        "ok": ok,
        "frames": int(frames),
        "min_fps_threshold": min_fps,
        "duration_sec": round(time.perf_counter() - started, 3),
        "results": results,
    }


def run_visual_eval_suite(
    quick: bool = False,
    out_dir: Optional[str] = None,
    realism: str = "realistic",
    pure_onnx: bool = False,
) -> Dict[str, Any]:
    """Run all 6 visual racing environments and save 1920x1080 diagnostic PNG sheets."""
    from visual_eval_suite import run_visual_eval_suite as _run_visual

    return _run_visual(quick=quick, out_dir=out_dir, realism=realism, pure_onnx=pure_onnx)


def run_unseen_tracks_suite(
    quick: bool = False,
    seeds: Optional[Sequence[int]] = None,
    max_sec: Optional[float] = None,
    dt: float = 0.02,
    record_dir: Optional[str] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run procedural Fourier unseen-track pure-LiDAR benchmark via `scripts/unseen_track_benchmark.py`."""
    from scripts.unseen_track_benchmark import DEFAULT_SEEDS, run_unseen_track_trial

    if seeds is None:
        seed_list = [int(DEFAULT_SEEDS[0])] if quick else [int(s) for s in DEFAULT_SEEDS]
    else:
        seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must not be empty")

    max_sec_val = (25.0 if quick else 45.0) if max_sec is None else float(max_sec)
    dt_val = float(dt)
    if max_sec_val <= 0.0:
        raise ValueError("max_sec must be positive")
    if dt_val <= 0.0:
        raise ValueError("dt must be positive")

    if record_dir:
        os.makedirs(record_dir, exist_ok=True)

    started = time.perf_counter()
    trials: List[Dict[str, Any]] = []
    redirect_ctx = contextlib.redirect_stdout(sys.stderr) if quiet else contextlib.nullcontext()
    with redirect_ctx:
        for seed in seed_list:
            rec_path = os.path.join(record_dir, f"track_seed_{seed}.jsonl") if record_dir else None
            trials.append(
                run_unseen_track_trial(
                    seed=seed,
                    max_sim_sec=max_sec_val,
                    dt=dt_val,
                    record_path=rec_path,
                )
            )

    overall_ok = bool(trials) and all(bool(item.get("ok")) for item in trials)
    return {
        "ok": overall_ok,
        "quick": bool(quick),
        "seeds": seed_list,
        "max_sec": max_sec_val,
        "dt": dt_val,
        "duration_sec": round(time.perf_counter() - started, 3),
        "trials": trials,
    }


def _run_sim_to_real_component_checks() -> Dict[str, Any]:
    """Run fast deterministic sanity checks across `sim_to_real_harness` primitives."""
    import math
    import numpy as np
    from sim_to_real_harness import (
        DynamicSlipEstimator,
        SensorLatencyBuffer,
        apply_servo_imperfections,
        corrupt_lidar_scan,
    )

    buf = SensorLatencyBuffer(delay_sec=0.05)
    buf.push(0.00, "a")
    buf.push(0.02, "b")
    buf.push(0.06, "c")
    latency_ok = (
        buf.pop_delayed(0.04) is None
        and buf.pop_delayed(0.05) == "a"
        and buf.pop_delayed(0.11) == "c"
        and len(buf) == 0
    )

    clean = np.linspace(0.5, 10.0, 90, dtype=np.float64)
    c1 = corrupt_lidar_scan(clean, dropout_prob=0.05, noise_std_m=0.04, max_range_m=12.0, rng=np.random.default_rng(7))
    c2 = corrupt_lidar_scan(clean, dropout_prob=0.05, noise_std_m=0.04, max_range_m=12.0, rng=np.random.default_rng(7))
    lidar_ok = bool(
        c1.shape == clean.shape
        and np.array_equal(c1, c2)
        and np.all(np.isfinite(c1))
        and np.all((c1 >= 0.05) & (c1 <= 12.0))
    )

    held = apply_servo_imperfections(0.12, 0.125, dt=0.02, deadband_rad=0.008)
    slewed = apply_servo_imperfections(0.0, 0.45, dt=0.02, deadband_rad=0.008, lag_tau_sec=0.01, max_rate_rad_s=3.5)
    servo_ok = bool(held == 0.12 and math.isclose(slewed, 3.5 * 0.02, rel_tol=0.0, abs_tol=1e-9))

    est = DynamicSlipEstimator(wheelbase_m=0.32, understeer_gradient=0.015, max_gain=1.25)
    exp_yaw = (4.0 / 0.32) * math.tan(0.25)
    nom = est.update(0.25, 4.0, exp_yaw)
    und = est.update(0.25, 4.0, 0.4 * exp_yaw)
    low = est.update(0.25, 1.2, 0.1)
    bounded = est.slip_compensated_steer(0.45, 6.0, 0.1, max_steer_rad=0.454)
    slip_ok = bool(
        nom["compensation_gain"] == 1.0
        and 1.0 < und["compensation_gain"] <= 1.25
        and low["compensation_gain"] == 1.0
        and bounded <= 0.454
    )

    return {
        "ok": bool(latency_ok and lidar_ok and servo_ok and slip_ok),
        "latency_buffer_ok": bool(latency_ok),
        "lidar_corruption_ok": bool(lidar_ok),
        "servo_imperfections_ok": bool(servo_ok),
        "dynamic_slip_estimator_ok": bool(slip_ok),
    }


def run_sim_to_real_suite(
    quick: bool = False,
    delay_sec: float = 0.05,
    dropout_prob: float = 0.05,
    noise_std_m: float = 0.04,
    deadband_rad: float = 0.008,
    sim_sec: Optional[float] = None,
    dt: float = 0.02,
    seed: int = 42,
    use_slip_compensation: bool = True,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run Sim-to-Real component validations and closed-loop stress test."""
    from sim_to_real_harness import run_sim_to_real_stress_test

    sim_sec_val = (15.0 if quick else 20.0) if sim_sec is None else float(sim_sec)
    if sim_sec_val <= 0.0:
        raise ValueError("sim_sec must be positive")
    if float(dt) <= 0.0:
        raise ValueError("dt must be positive")

    started = time.perf_counter()
    component_checks = _run_sim_to_real_component_checks()
    redirect_ctx = contextlib.redirect_stdout(sys.stderr) if quiet else contextlib.nullcontext()
    with redirect_ctx:
        stress_test = run_sim_to_real_stress_test(
            delay_sec=float(delay_sec),
            dropout_prob=float(dropout_prob),
            noise_std_m=float(noise_std_m),
            deadband_rad=float(deadband_rad),
            sim_sec=sim_sec_val,
            dt=float(dt),
            seed=int(seed),
            use_slip_compensation=bool(use_slip_compensation),
        )

    overall_ok = bool(component_checks.get("ok") and stress_test.get("ok"))
    return {
        "ok": overall_ok,
        "quick": bool(quick),
        "duration_sec": round(time.perf_counter() - started, 3),
        "params": {
            "delay_sec": float(delay_sec),
            "dropout_prob": float(dropout_prob),
            "noise_std_m": float(noise_std_m),
            "deadband_rad": float(deadband_rad),
            "sim_sec": sim_sec_val,
            "dt": float(dt),
            "seed": int(seed),
            "use_slip_compensation": bool(use_slip_compensation),
        },
        "component_checks": component_checks,
        "stress_test": stress_test,
    }


def run_robustness_suite(
    quick: bool = False,
    lighting_presets: Optional[Sequence[str]] = None,
    tire_grip_mus: Optional[Sequence[float]] = None,
    brains: Optional[Sequence[str]] = None,
    with_obstacles: bool = False,
    core_with_camera: bool = False,
    white_line_mode: Optional[bool] = None,
    seed: int = 42,
    html_out: Optional[str] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run Domain Randomization lighting x tire_grip_mu x brain robustness matrix."""
    from scripts.robustness_matrix import run_robustness_matrix, write_robustness_html

    report = run_robustness_matrix(
        quick=quick,
        lighting_presets=lighting_presets,
        tire_grip_mus=tire_grip_mus,
        brains=brains,
        with_obstacles=with_obstacles,
        core_with_camera=core_with_camera,
        white_line_mode=white_line_mode,
        seed=seed,
        quiet=quiet,
    )
    if html_out:
        report["html_path"] = write_robustness_html(report, html_out)
    return report


def run_f1tenth_bench_suite(
    maps: Optional[Sequence[str]] = None,
    quick: bool = False,
    max_speed: float = 6.5,
    seed: int = 42,
    tune: bool = False,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run multi-map F1TENTH Gym LQR vs Pure-Pursuit and 2-rival Frenet overtaking benchmark."""
    from scripts.multi_map_f1tenth_bench import run_benchmark

    started = time.perf_counter()
    map_list = [str(m) for m in maps] if maps else None
    redirect_ctx = contextlib.redirect_stdout(sys.stderr) if quiet else contextlib.nullcontext()
    with redirect_ctx:
        rep = run_benchmark(
            maps=map_list,
            quick=bool(quick),
            max_speed=float(max_speed),
            seed=int(seed),
            tune=bool(tune),
            verbose=not quiet,
        )
    comparisons = list(rep.get("comparisons") or [])
    rivals = list(rep.get("frenet_rivals") or [])
    lqr_ok = bool(comparisons) and all(
        bool((c.get("lqr") or {}).get("ok")) and int((c.get("lqr") or {}).get("collisions", 1)) == 0
        for c in comparisons
    )
    rivals_ok = all(
        bool(r.get("ok")) and int(r.get("collisions", 1)) == 0
        for r in rivals
    )
    return {
        **rep,
        "ok": bool(lqr_ok and rivals_ok),
        "duration_sec": round(time.perf_counter() - started, 3),
    }


def run_championship_bench_suite(
    maps: Optional[Sequence[str]] = None,
    quick: bool = False,
    max_speed: float = 11.5,
    laps: int = 2,
    seed: int = 42,
    save_json: Optional[str] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run the 4-track + 2-rival pure-sensor Championship Autonomous Racing benchmark."""
    from scripts.championship_benchmark import run_championship_benchmark

    started = time.perf_counter()
    map_list = [str(m) for m in maps] if maps else None
    redirect_ctx = contextlib.redirect_stdout(sys.stderr) if quiet else contextlib.nullcontext()
    with redirect_ctx:
        rep = run_championship_benchmark(
            maps=map_list,
            quick=bool(quick),
            max_speed=float(max_speed),
            laps=int(laps),
            seed=int(seed),
            save_json=save_json,
            verbose=not quiet,
        )
    return {
        **rep,
        "duration_sec": round(time.perf_counter() - started, 3),
    }


def run_reference_cert_suite(
    maps: Optional[Sequence[str]] = None,
    quick: bool = False,
    max_speed: float = 12.5,
    seeds: Optional[Sequence[int]] = None,
    save_json: Optional[str] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run the 7-axis World-Reference Autonomous Stack Certification suite."""
    from scripts.reference_certification import run_reference_certification

    started = time.perf_counter()
    map_list = [str(m) for m in maps] if maps else None
    seed_list = [int(s) for s in seeds] if seeds else None
    redirect_ctx = contextlib.redirect_stdout(sys.stderr) if quiet else contextlib.nullcontext()
    with redirect_ctx:
        rep = run_reference_certification(
            maps=map_list,
            quick=bool(quick),
            max_speed=float(max_speed),
            seeds=seed_list,
            save_json=save_json,
            verbose=not quiet,
        )
    return {
        **rep,
        "duration_sec": round(time.perf_counter() - started, 3),
    }


def run_sysid_suite(
    input_path: str,
    output_path: Optional[str] = None,
    wheelbase_m: float = 0.3302,
    mass_kg: float = 3.74,
    mu_prior: float = 1.0489,
) -> Dict[str, Any]:
    """Fit physical vehicle dynamics (mu, K_us, C_Sf/r, a_max, a_brake) from telemetry JSONL."""
    from scripts.sysid_calibrate import fit_vehicle_params, load_telemetry_jsonl

    started = time.perf_counter()
    rows = load_telemetry_jsonl(input_path)
    fitted = fit_vehicle_params(
        rows,
        wheelbase_m=float(wheelbase_m),
        mass_kg=float(mass_kg),
        mu_prior=float(mu_prior),
    )
    if output_path:
        _write_json_out(output_path, fitted)
    return {
        "ok": True,
        **fitted,
        "duration_sec": round(time.perf_counter() - started, 3),
    }


def _run_realistic_eval_gate(quick: bool = False) -> Dict[str, Any]:
    """Run realistic-physics evaluation scenarios that validate fusion and pure-LiDAR stability."""
    from config import load_config
    from headless_eval import run_headless_evaluation

    cfg = load_config()
    target_laps = 1 if quick else 2
    max_sec = 45.0 if quick else 60.0
    specs = [
        {
            "name": "obstacle_fusion_realistic",
            "params": {
                "with_obstacles": True,
                "with_camera": False,
                "white_line_mode": False,
                "brain_type": "fusion",
                "dt": 0.02,
                "target_laps": target_laps,
                "max_seconds": max_sec,
                "realism": "realistic",
            },
        },
        {
            "name": "empty_core_realistic",
            "params": {
                "with_obstacles": False,
                "with_camera": False,
                "white_line_mode": False,
                "brain_type": "core",
                "dt": 0.02,
                "target_laps": target_laps,
                "max_seconds": max_sec,
                "realism": "realistic",
            },
        },
        {
            "name": "obstacle_core_realistic",
            "params": {
                "with_obstacles": True,
                "with_camera": False,
                "white_line_mode": False,
                "brain_type": "core",
                "dt": 0.02,
                "target_laps": target_laps,
                "max_seconds": max_sec,
                "realism": "realistic",
            },
        },
    ]
    if not quick:
        specs.append(
            {
                "name": "bev_white_line_realistic",
                "params": {
                    "with_obstacles": True,
                    "with_camera": True,
                    "white_line_mode": True,
                    "brain_type": "fusion",
                    "dt": 0.025,
                    "target_laps": target_laps,
                    "max_seconds": 65.0,
                    "realism": "realistic",
                },
            }
        )

    results: Dict[str, Dict[str, Any]] = {}
    started = time.perf_counter()
    for spec in specs:
        name = spec["name"]
        params = dict(spec["params"])
        t0 = time.perf_counter()
        report = run_headless_evaluation(cfg=cfg, verbose=False, **params)
        wall_sec = round(time.perf_counter() - t0, 3)
        scenario_ok = (
            report.get("finished") is True
            and int(report.get("collisions", -1)) == 0
            and int(report.get("laps_completed", 0)) >= target_laps
        )
        results[name] = {
            **report,
            "dt": params["dt"],
            "target_laps": target_laps,
            "wall_time_sec": wall_sec,
            "ok": bool(scenario_ok),
        }

    return {
        "ok": all(item["ok"] for item in results.values()),
        "quick": bool(quick),
        "realism": "realistic",
        "target_laps": target_laps,
        "duration_sec": round(time.perf_counter() - started, 3),
        "scenarios": results,
    }


def run_full_verify(
    quick: bool = False,
    json_out: Optional[str] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    """Run doctor, pytest, ideal/realistic eval, sim-to-real, unseen-tracks, and benchmark gates."""
    started = time.perf_counter()
    doctor_res = run_doctor()
    test_res = run_pytest_suite(extra_args=("-m", "not slow") if quick else None)
    eval_res = run_eval_suite(quick=quick)
    eval_realistic_res = _run_realistic_eval_gate(quick=quick)
    s2r_res = run_sim_to_real_suite(quick=True, quiet=True)
    unseen_res = run_unseen_tracks_suite(quick=True, quiet=True)
    bench_res = run_full_benchmarks(frames=50)

    stages: Dict[str, Dict[str, Any]] = {
        "doctor": doctor_res,
        "test": test_res,
        "eval": eval_res,
        "eval_realistic": eval_realistic_res,
        "sim_to_real": s2r_res,
        "unseen_tracks": unseen_res,
        "benchmark": bench_res,
    }
    if not quick and strict:
        stages["competition_onnx"] = run_competition_suite(
            quick=False, use_onnx=True, realism="realistic"
        )
        stages["unseen_tracks_full"] = run_unseen_tracks_suite(quick=False, quiet=True)

    overall_ok = all(bool(stage.get("ok")) for stage in stages.values())
    summary = {
        "ok": overall_ok,
        "quick": bool(quick),
        "strict": bool(strict),
        "duration_sec": round(time.perf_counter() - started, 3),
        "stages": stages,
    }

    if json_out:
        out_abs = os.path.abspath(json_out)
        out_dir = os.path.dirname(out_abs)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_abs, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)

    return summary


def launch_target(target: str, extra_args: Optional[Sequence[str]] = None) -> int:
    """Launch a simulator, web server, bridge, or suite entrypoint via subprocess."""
    key = str(target or "").strip().lower()
    if key not in LAUNCH_TARGETS:
        supported = ", ".join(sorted(LAUNCH_TARGETS))
        raise ValueError(f"Unsupported launch target '{target}'. Supported: {supported}")

    script_path = os.path.join(BASE_DIR, LAUNCH_TARGETS[key])
    if not os.path.isfile(script_path):
        raise FileNotFoundError(f"Target script not found: {script_path}")

    cmd = [sys.executable, script_path, *(extra_args or ())]
    proc = subprocess.run(cmd, cwd=BASE_DIR)
    return int(proc.returncode)


def _print_doctor_summary(report: Dict[str, Any]) -> None:
    print("=" * 68)
    print(f" ORCHESTRATOR DOCTOR | ok={report['ok']}")
    print("=" * 68)
    for name, info in report["checks"].items():
        status = "PASS" if info.get("ok") else "FAIL"
        print(f" [{status}] {name}")
    if report["errors"]:
        print("-" * 68)
        for err in report["errors"]:
            print(f" ERROR: {err}")
    print("=" * 68)


def _print_eval_summary(report: Dict[str, Any]) -> None:
    print("=" * 78)
    print(
        f" ORCHESTRATOR EVAL | ok={report['ok']} | quick={report['quick']} "
        f"| laps>={report['target_laps']} | {report['duration_sec']}s"
    )
    print("-" * 78)
    for name, item in report["scenarios"].items():
        status = "PASS" if item["ok"] else "FAIL"
        print(
            f" [{status}] {name:<16s} finished={item['finished']} "
            f"laps={item['laps_completed']} sim_t={item['sim_time_sec']}s "
            f"collisions={item['collisions']} (wall={item['wall_collisions']}, "
            f"obs={item['obstacle_collisions']}) wall_t={item['wall_time_sec']}s"
        )
    print("=" * 78)


def _print_benchmark_summary(report: Dict[str, Any]) -> None:
    print("=" * 68)
    print(f" ORCHESTRATOR BENCHMARK | ok={report['ok']} | frames={report['frames']}")
    print("-" * 68)
    for item in report["results"]:
        print(
            f" {item['protocol']:<12s} fps={item['fps']:.1f} "
            f"avg_ms={item['avg_ms']:.3f} p95_ms={item['p95_ms']:.3f} "
            f"bytes={item['payload_bytes']}"
        )
    print("=" * 68)


def _print_visual_eval_summary(report: Dict[str, Any]) -> None:
    print("=" * 84)
    print(
        f" ORCHESTRATOR VISUAL-EVAL | ok={report['ok']} | quick={report['quick']} "
        f"| {report['duration_sec']}s"
    )
    print(f" Output Dir: {report['out_dir']}")
    print("-" * 84)
    for name, item in report["environments"].items():
        status = "PASS" if item["ok"] else "FAIL"
        print(
            f" [{status}] {name:<24s} dist={item['distance_m']:>6.2f}m "
            f"laps={item['laps_completed']} col={item['collisions']} "
            f"(wall={item['wall_collisions']}, obs={item['obstacle_collisions']}) "
            f"wall_t={item['wall_time_sec']}s"
        )
    print("=" * 84)


def _print_competition_summary(report: Dict[str, Any]) -> None:
    print("=" * 88)
    print(
        f" ORCHESTRATOR COMPETITION | ok={report['ok']} | realism={report['realism']} "
        f"| onnx={report['use_onnx']} | seeds={report['seeds']} | {report['duration_sec']}s"
    )
    print("-" * 88)
    for name, item in report["profiles"].items():
        status = "PASS" if item["ok"] else "FAIL"
        print(
            f" [{status}] {name:<19s} score={item['score']:>5.1f} ({item['grade']:<2s}) "
            f"laps={item['laps_completed']} col={item['collisions']} flags={item['flags']} "
            f"dq={item['disqualified']} prov={item['active_provider']} wall_t={item['wall_time_sec']}s"
        )
    print("=" * 88)


def _print_unseen_tracks_summary(report: Dict[str, Any]) -> None:
    print("=" * 82)
    print(
        f" ORCHESTRATOR UNSEEN-TRACKS | ok={report['ok']} | quick={report['quick']} "
        f"| seeds={report['seeds']} | {report['duration_sec']}s"
    )
    print("-" * 82)
    for item in report["trials"]:
        status = "PASS" if item.get("ok") else "FAIL"
        print(
            f" [{status}] seed={item['seed']:<3d} laps={item['laps_completed']} "
            f"col={item['collisions']} avg_v={item['avg_speed_mps']:.2f} m/s "
            f"steer_rms={item['steer_rms_rate_deg_s']:.1f} deg/s len={item['track_length_m']:.1f} m"
        )
    print("=" * 82)


def _print_sim_to_real_summary(report: Dict[str, Any]) -> None:
    comp = report["component_checks"]
    st = report["stress_test"]
    print("=" * 78)
    print(
        f" ORCHESTRATOR SIM-TO-REAL | ok={report['ok']} | quick={report['quick']} "
        f"| {report['duration_sec']}s"
    )
    print("-" * 78)
    print(
        f" [{'PASS' if comp.get('ok') else 'FAIL'}] components "
        f"latency={comp.get('latency_buffer_ok')} lidar={comp.get('lidar_corruption_ok')} "
        f"servo={comp.get('servo_imperfections_ok')} slip={comp.get('dynamic_slip_estimator_ok')}"
    )
    print(
        f" [{'PASS' if st.get('ok') else 'FAIL'}] stress_test "
        f"laps={st.get('laps_completed')} col={st.get('collisions')} "
        f"avg_v={st.get('avg_speed_mps', 0.0):.2f} m/s "
        f"steer_rms={st.get('steer_rms_rate_deg_s', 0.0):.1f} deg/s sim_t={st.get('sim_time_sec', 0.0):.1f}s"
    )
    print("=" * 78)


def _print_robustness_summary(report: Dict[str, Any]) -> None:
    from scripts.robustness_matrix import print_robustness_summary

    print_robustness_summary(report)
    if report.get("html_path"):
        print(f" HTML Heatmap: {report['html_path']}")


def _print_f1tenth_bench_summary(report: Dict[str, Any]) -> None:
    print("=" * 88)
    print(
        f" ORCHESTRATOR F1TENTH-BENCH | ok={report['ok']} | quick={report.get('quick')} "
        f"| maps={report.get('selected_maps')} | {report['duration_sec']}s"
    )
    print("-" * 88)
    for entry in report.get("comparisons", []):
        lqr = entry.get("lqr") or {}
        pp = entry.get("pure_pursuit") or {}
        map_ctrl = entry.get("map_controller") or {}
        print(
            f" [CMP] {entry['map']:<10s} | MAP lap2={map_ctrl.get('lap2_sec')}s col={map_ctrl.get('collisions')} | "
            f"LQR lap2={lqr.get('lap2_sec')}s col={lqr.get('collisions')} | "
            f"PP lap2={pp.get('lap2_sec')}s col={pp.get('collisions')} | dLap2={entry.get('lqr_minus_pp_lap2_sec')}s"
        )
    for riv in report.get("frenet_rivals", []):
        status = "PASS" if riv.get("ok") and int(riv.get("collisions", 1)) == 0 else "FAIL"
        print(
            f" [{status}] {riv.get('map', ''):<10s} | 2-rival LQR+Frenet | "
            f"col={riv.get('collisions')} | lap1={riv.get('lap1_sec')}s | lap2={riv.get('lap2_sec')}s"
        )
    print("=" * 88)


def _print_championship_bench_summary(report: Dict[str, Any]) -> None:
    print("=" * 88)
    print(
        f" ORCHESTRATOR CHAMPIONSHIP-BENCH | ok={report['ok']} | quick={report.get('quick')} "
        f"| maps={report.get('selected_maps')} | {report['duration_sec']}s"
    )
    print("-" * 88)
    for row in report.get("controller_showdown", []):
        c = row.get("controllers") or {}
        print(
            f" [SHOWDOWN] {row['map']:<10s} | MAP={(c.get('map') or {}).get('lap2_sec')}s | "
            f"LQR={(c.get('lqr') or {}).get('lap2_sec')}s | "
            f"PP={(c.get('pure_pursuit') or {}).get('lap2_sec')}s | winner={row.get('fastest_controller')}"
        )
    for entry in report.get("championship_time_trial", []):
        status = "PASS" if entry.get("ok") and int(entry.get("collisions", 1)) == 0 else "FAIL"
        print(
            f" [{status}]     {entry['map']:<10s} | lap1={entry.get('lap1_sec')}s -> "
            f"lap2={entry.get('lap2_sec')}s | col={entry.get('collisions')} | ref={entry.get('gym_ref_lap_sec')}s"
        )
    for riv in report.get("head_to_head_rivals", []):
        status = "PASS" if riv.get("ok") and int(riv.get("collisions", 1)) == 0 else "FAIL"
        print(
            f" [{status}]     {riv['map']:<10s} | 2-rival H2H | lap1={riv.get('lap1_sec')}s -> "
            f"lap2={riv.get('lap2_sec')}s | col={riv.get('collisions')}"
        )
    print("=" * 88)


def _print_reference_cert_summary(report: Dict[str, Any]) -> None:
    summary = report.get("summary") or {}
    print("=" * 88)
    print(
        f" ORCHESTRATOR REFERENCE-CERT | ok={report['ok']} | col={summary.get('total_collisions')} "
        f"| v_max={report.get('certified_max_speed_mps')} m/s | {report['duration_sec']}s"
    )
    print("-" * 88)
    for key in (
        "multi_seed_ok",
        "map_v2_ok",
        "hidden_low_grip_ok",
        "s2r_faults_ok",
        "curved_frenet_h2h_ok",
        "cpu_latency_ok",
        "sysid_roundtrip_ok",
    ):
        print(f" [{('PASS' if summary.get(key) else 'FAIL')}] {key}")
    print("=" * 88)


def _write_json_out(path: Optional[str], payload: Dict[str, Any]) -> None:
    if not path:
        return
    out_abs = os.path.abspath(path)
    out_dir = os.path.dirname(out_abs)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_abs, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RC Autonomous Simulator Unified Orchestrator CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Validate environment, imports, config, assets, and ONNX models")
    p_doc.add_argument("--json", action="store_true", help="Print JSON report")

    p_test = sub.add_parser("test", help="Run pytest suite")
    p_test.add_argument("--json", action="store_true", help="Print JSON report")

    p_eval = sub.add_parser("eval", help="Run all 5 headless evaluation scenarios")
    p_eval.add_argument("--quick", action="store_true", help="Run 1 lap per scenario")
    p_eval.add_argument("--realism", choices=("ideal", "realistic"), default=None, help="Physics/sensor realism mode")
    p_eval.add_argument("--use-onnx", action="store_true", help="Run pure ONNX inference in camera scenarios")
    p_eval.add_argument("--baseline", default=None, help="Compare results against baseline JSON file (or 'default' for benchmarks/baseline.json)")
    p_eval.add_argument("--save-baseline", default=None, help="Save evaluation scenarios as baseline JSON file (or 'default')")
    p_eval.add_argument("--json", action="store_true", help="Print JSON report")
    p_eval.add_argument("--json-out", default=None, help="Write JSON report to file")

    p_bench = sub.add_parser("benchmark", help="Run protocol decode/encode benchmarks")
    p_bench.add_argument("--frames", type=int, default=50, help="Frames per protocol (default: 50)")
    p_bench.add_argument("--json", action="store_true", help="Print JSON report")

    p_verify = sub.add_parser("full-verify", help="Run doctor, test, eval, realistic eval, sim-to-real, unseen-tracks, and benchmark")
    p_verify.add_argument("--quick", action="store_true", help="Run fast 1-lap verification gates")
    p_verify.add_argument("--strict", action="store_true", help="Include endurance ONNX competition & full unseen-tracks on non-quick runs")
    p_verify.add_argument("--json", action="store_true", help="Print JSON report")
    p_verify.add_argument("--json-out", default=None, help="Write JSON report to file")

    p_visual = sub.add_parser("visual-eval", help="Run 6-environment visual diagnostic evaluation")
    p_visual.add_argument("--quick", action="store_true", help="Run shorter laps/frames per environment")
    p_visual.add_argument("--realism", choices=("ideal", "realistic"), default="realistic", help="Physics/sensor realism mode")
    p_visual.add_argument("--pure-onnx", action="store_true", help="Run pure ONNX inference in camera environments")
    p_visual.add_argument("--out-dir", default=None, help="Output directory for 1920x1080 PNG sheets")
    p_visual.add_argument("--json", action="store_true", help="Print JSON report")
    p_visual.add_argument("--json-out", default=None, help="Write JSON report to file")

    p_comp = sub.add_parser("competition", help="Run European 1:10 competition profiles suite")
    p_comp.add_argument("--profiles", default=None, help="Comma-separated profiles (default: all 3)")
    p_comp.add_argument("--realism", choices=("realistic", "ideal"), default="realistic", help="Realism mode")
    p_comp.add_argument("--use-onnx", action="store_true", help="Run live pure ONNX detection")
    p_comp.add_argument("--seeds", type=int, default=1, help="Number of deterministic seeds per profile")
    p_comp.add_argument("--quick", action="store_true", help="Run shorter evaluation per profile")
    p_comp.add_argument("--json", action="store_true", help="Print JSON report")
    p_comp.add_argument("--json-out", default=None, help="Write JSON report to file")

    p_unseen = sub.add_parser("unseen-tracks", help="Run unseen procedural Fourier track pure-LiDAR benchmark")
    p_unseen.add_argument("--quick", action="store_true", help="Run single seed (seed 11, 25s) quick stress pass")
    p_unseen.add_argument("--seeds", nargs="+", default=None, help="Track RNG seeds (space or comma separated)")
    p_unseen.add_argument("--max-sec", type=float, default=None, help="Simulation duration per track in seconds")
    p_unseen.add_argument("--dt", type=float, default=0.02, help="Simulation step size in seconds (default: 0.02)")
    p_unseen.add_argument("--record-dir", default=None, help="Optional directory to write per-seed JSONL logs")
    p_unseen.add_argument("--json", action="store_true", help="Print JSON report")
    p_unseen.add_argument("--json-out", default=None, help="Write JSON report to file")

    p_s2r = sub.add_parser("sim-to-real", help="Run Sim-to-Real latency, noise, servo, and slip stress validation")
    p_s2r.add_argument("--quick", action="store_true", help="Run shorter 15s closed-loop stress duration")
    p_s2r.add_argument("--delay-sec", type=float, default=0.05, help="Sensor transport latency in seconds")
    p_s2r.add_argument("--dropout-prob", type=float, default=0.05, help="LiDAR ray dropout probability [0..1]")
    p_s2r.add_argument("--noise-std", type=float, default=0.04, help="LiDAR Gaussian noise std in meters")
    p_s2r.add_argument("--deadband-rad", type=float, default=0.008, help="Servo deadband in radians")
    p_s2r.add_argument("--sim-sec", type=float, default=None, help="Closed-loop stress duration in seconds")
    p_s2r.add_argument("--dt", type=float, default=0.02, help="Simulation step size in seconds (default: 0.02)")
    p_s2r.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    p_s2r.add_argument("--no-slip-comp", action="store_true", help="Disable DynamicSlipEstimator steering compensation")
    p_s2r.add_argument("--json", action="store_true", help="Print JSON report")
    p_s2r.add_argument("--json-out", default=None, help="Write JSON report to file")

    p_rob = sub.add_parser("robustness", help="Run Domain Randomization lighting x tire grip robustness matrix")
    p_rob.add_argument("--quick", action="store_true", help="Fast 4x1x2 CI smoke sweep across all 4 lighting presets")
    p_rob.add_argument("--lighting", nargs="+", default=None, help="Lighting presets subset")
    p_rob.add_argument("--mu", nargs="+", type=float, default=None, help="Tire grip mu values")
    p_rob.add_argument("--brains", nargs="+", default=None, choices=("fusion", "core"), help="Brains to evaluate")
    p_rob.add_argument("--with-obstacles", action="store_true", help="Include obstacles and traffic signs")
    p_rob.add_argument("--core-with-camera", action="store_true", help="Enable camera on CoreRacingBrain cells")
    p_rob.add_argument("--white-line-mode", action="store_true", default=None, help="Force BEV white-line mode for all cells")
    p_rob.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_rob.add_argument("--html", default=None, help="Write standalone dark-theme HTML heatmap report")
    p_rob.add_argument("--json", action="store_true", help="Print JSON report")
    p_rob.add_argument("--json-out", default=None, help="Write JSON report to file")

    p_f1b = sub.add_parser("f1tenth-bench", help="Run multi-map F1TENTH Gym LQR vs Pure-Pursuit & Frenet benchmark")
    p_f1b.add_argument("--maps", nargs="+", default=None, help="Specific map names to evaluate")
    p_f1b.add_argument("--quick", action="store_true", help="Fast smoke benchmark on first 2 installed maps")
    p_f1b.add_argument("--max-speed", type=float, default=6.5, help="Maximum target speed m/s")
    p_f1b.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_f1b.add_argument("--tune", action="store_true", help="Run deterministic zero-collision LQR parameter sweep")
    p_f1b.add_argument("--json", action="store_true", help="Print JSON report")
    p_f1b.add_argument("--json-out", default=None, help="Write JSON report to file")

    p_champ = sub.add_parser("championship-bench", help="Run 4-track + 2-rival pure-sensor Championship Racing benchmark")
    p_champ.add_argument("--maps", nargs="+", default=None, help="Specific map names to evaluate")
    p_champ.add_argument("--quick", action="store_true", help="Fast smoke benchmark (Spielberg + Monza)")
    p_champ.add_argument("--max-speed", type=float, default=11.5, help="Championship max speed m/s")
    p_champ.add_argument("--laps", type=int, default=2, help="Laps per evaluation (default: 2)")
    p_champ.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_champ.add_argument("--save-json", default=None, help="Optional JSON path to save benchmark payload")
    p_champ.add_argument("--json", action="store_true", help="Print JSON report")
    p_champ.add_argument("--json-out", default=None, help="Write JSON report to file")

    p_ref = sub.add_parser("reference-cert", help="Run 7-axis World-Reference Autonomous Stack Certification suite")
    p_ref.add_argument("--maps", nargs="+", default=None, help="Specific map names to evaluate")
    p_ref.add_argument("--quick", action="store_true", help="Quick 2-map x 2-seed smoke certification")
    p_ref.add_argument("--max-speed", type=float, default=12.5, help="Certified top race speed m/s")
    p_ref.add_argument("--seed", nargs="+", type=int, default=None, help="Deterministic RNG seed(s)")
    p_ref.add_argument("--save-json", default=None, help="Optional JSON path to save certification payload")
    p_ref.add_argument("--json", action="store_true", help="Print JSON report")
    p_ref.add_argument("--json-out", default=None, help="Write JSON report to file")

    p_sysid = sub.add_parser("sysid", help="Fit vehicle dynamics (mu, K_us, C_Sf/r, a_max, a_brake) from telemetry JSONL")
    p_sysid.add_argument("--in", dest="input_path", required=True, help="Input telemetry JSONL path")
    p_sysid.add_argument("--out", dest="output_path", default=None, help="Optional JSON path to write fitted parameters")
    p_sysid.add_argument("--wheelbase", type=float, default=0.3302, help="Vehicle wheelbase in meters")
    p_sysid.add_argument("--mass", type=float, default=3.74, help="Vehicle mass in kg")
    p_sysid.add_argument("--mu-prior", type=float, default=1.0489, help="Nominal friction prior")
    p_sysid.add_argument("--json", action="store_true", help="Print JSON report")
    p_sysid.add_argument("--json-out", default=None, help="Write JSON report to file")

    p_launch = sub.add_parser("launch", help="Launch a simulator or bridge target")
    p_launch.add_argument("target", choices=tuple(LAUNCH_TARGETS.keys()), help="Target entrypoint")
    p_launch.add_argument("extra_args", nargs=argparse.REMAINDER, help="Extra arguments forwarded to target")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    from config import configure_windows_console_utf8

    configure_windows_console_utf8()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        with (contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()):
            report = run_doctor()
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_doctor_summary(report)
        return 0 if report["ok"] else 1

    if args.command == "test":
        with (contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()):
            report = run_pytest_suite()
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            if report["stdout"]:
                print(report["stdout"], end="" if report["stdout"].endswith("\n") else "\n")
            if report["stderr"]:
                print(report["stderr"], file=sys.stderr, end="" if report["stderr"].endswith("\n") else "\n")
            print(f"[orchestrator:test] ok={report['ok']} duration={report['duration_sec']}s")
        return 0 if report["ok"] else 1

    if args.command == "eval":
        eval_kwargs: Dict[str, Any] = {"quick": args.quick}
        if args.realism is not None:
            eval_kwargs["realism"] = args.realism
        if args.use_onnx:
            eval_kwargs["use_onnx"] = True
        if args.baseline is not None:
            eval_kwargs["baseline"] = args.baseline
        if args.save_baseline is not None:
            eval_kwargs["save_baseline"] = args.save_baseline
        with (contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()):
            report = run_eval_suite(**eval_kwargs)
        _write_json_out(args.json_out, report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_eval_summary(report)
        return 0 if report["ok"] else 1

    if args.command == "benchmark":
        if args.frames <= 0:
            parser.error("--frames must be positive")
        with (contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()):
            report = run_full_benchmarks(frames=args.frames)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_benchmark_summary(report)
        return 0 if report["ok"] else 1

    if args.command == "full-verify":
        fv_kwargs: Dict[str, Any] = {"quick": args.quick, "json_out": args.json_out}
        if args.strict:
            fv_kwargs["strict"] = True
        with (contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()):
            report = run_full_verify(**fv_kwargs)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_doctor_summary(report["stages"]["doctor"])
            test_stage = report["stages"]["test"]
            if test_stage["stdout"]:
                print(test_stage["stdout"], end="" if test_stage["stdout"].endswith("\n") else "\n")
            _print_eval_summary(report["stages"]["eval"])
            if "eval_realistic" in report["stages"]:
                _print_eval_summary(report["stages"]["eval_realistic"])
            if "sim_to_real" in report["stages"]:
                _print_sim_to_real_summary(report["stages"]["sim_to_real"])
            if "unseen_tracks" in report["stages"]:
                _print_unseen_tracks_summary(report["stages"]["unseen_tracks"])
            if "competition_onnx" in report["stages"]:
                _print_competition_summary(report["stages"]["competition_onnx"])
            if "unseen_tracks_full" in report["stages"]:
                _print_unseen_tracks_summary(report["stages"]["unseen_tracks_full"])
            _print_benchmark_summary(report["stages"]["benchmark"])
            print(f"[orchestrator:full-verify] ok={report['ok']} duration={report['duration_sec']}s")
        return 0 if report["ok"] else 1

    if args.command == "visual-eval":
        with (contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()):
            report = run_visual_eval_suite(
                quick=args.quick,
                out_dir=args.out_dir,
                realism=args.realism,
                pure_onnx=args.pure_onnx,
            )
        _write_json_out(args.json_out, report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_visual_eval_summary(report)
        return 0 if report["ok"] else 1

    if args.command == "competition":
        with (contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()):
            report = run_competition_suite(
                profiles=args.profiles,
                quick=args.quick,
                use_onnx=args.use_onnx,
                seeds=args.seeds,
                realism=args.realism,
            )
        _write_json_out(args.json_out, report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_competition_summary(report)
        return 0 if report["ok"] else 1

    if args.command == "unseen-tracks":
        from scripts.unseen_track_benchmark import _parse_seeds

        parsed_seeds = _parse_seeds(args.seeds) if args.seeds else None
        report = run_unseen_tracks_suite(
            quick=args.quick,
            seeds=parsed_seeds,
            max_sec=args.max_sec,
            dt=args.dt,
            record_dir=args.record_dir,
            quiet=bool(args.json),
        )
        _write_json_out(args.json_out, report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_unseen_tracks_summary(report)
        return 0 if report["ok"] else 1

    if args.command == "sim-to-real":
        report = run_sim_to_real_suite(
            quick=args.quick,
            delay_sec=args.delay_sec,
            dropout_prob=args.dropout_prob,
            noise_std_m=args.noise_std,
            deadband_rad=args.deadband_rad,
            sim_sec=args.sim_sec,
            dt=args.dt,
            seed=args.seed,
            use_slip_compensation=not args.no_slip_comp,
            quiet=bool(args.json),
        )
        _write_json_out(args.json_out, report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_sim_to_real_summary(report)
        return 0 if report["ok"] else 1

    if args.command == "robustness":
        report = run_robustness_suite(
            quick=args.quick,
            lighting_presets=args.lighting,
            tire_grip_mus=args.mu,
            brains=args.brains,
            with_obstacles=args.with_obstacles,
            core_with_camera=args.core_with_camera,
            white_line_mode=args.white_line_mode,
            seed=args.seed,
            html_out=args.html,
            quiet=bool(args.json),
        )
        _write_json_out(args.json_out, report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_robustness_summary(report)
        return 0 if report["ok"] else 1

    if args.command == "f1tenth-bench":
        report = run_f1tenth_bench_suite(
            maps=args.maps,
            quick=args.quick,
            max_speed=args.max_speed,
            seed=args.seed,
            tune=args.tune,
            quiet=bool(args.json),
        )
        _write_json_out(args.json_out, report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_f1tenth_bench_summary(report)
        return 0 if report["ok"] else 1

    if args.command == "championship-bench":
        report = run_championship_bench_suite(
            maps=args.maps,
            quick=args.quick,
            max_speed=args.max_speed,
            laps=args.laps,
            seed=args.seed,
            save_json=args.save_json,
            quiet=bool(args.json),
        )
        _write_json_out(args.json_out, report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_championship_bench_summary(report)
        return 0 if report["ok"] else 1

    if args.command == "reference-cert":
        report = run_reference_cert_suite(
            maps=args.maps,
            quick=args.quick,
            max_speed=args.max_speed,
            seeds=args.seed,
            save_json=args.save_json,
            quiet=bool(args.json),
        )
        _write_json_out(args.json_out, report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_reference_cert_summary(report)
        return 0 if report["ok"] else 1

    if args.command == "sysid":
        with (contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()):
            report = run_sysid_suite(
                input_path=args.input_path,
                output_path=args.output_path,
                wheelbase_m=args.wheelbase,
                mass_kg=args.mass,
                mu_prior=args.mu_prior,
            )
        _write_json_out(args.json_out, report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(
                f"[orchestrator:sysid] ok={report['ok']} | mu={report['mu']} | "
                f"a_max={report['a_max']} | a_brake={report['a_brake']} | "
                f"v_rmse={report['diagnostics']['speed_rmse_mps']} m/s"
            )
        return 0 if report["ok"] else 1

    if args.command == "launch":
        extra = list(args.extra_args or ())
        if extra and extra[0] == "--":
            extra = extra[1:]
        return launch_target(args.target, extra_args=extra)

    return 1


if __name__ == "__main__":
    sys.exit(main())
