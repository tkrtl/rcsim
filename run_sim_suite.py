#!/usr/bin/env python3
"""
Tek komutla simülatör test paketi.

  python3 run_sim_suite.py --sim donkeycar --show-hud
  python3 run_sim_suite.py --sim autodrive --show-hud
  python3 run_sim_suite.py --sim benchmark --frames 100
"""

import argparse
import base64
import json
import statistics
import sys
import time

import cv2
import numpy as np


def _make_jpeg(width=320, height=160) -> str:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, : width // 2] = (40, 40, 40)
    image[:, width // 2 :] = (90, 90, 90)
    cv2.line(image, (width // 2, height), (width // 2, 0), (245, 245, 245), 3)
    ok, buffer = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("JPEG üretilemedi")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def benchmark_donkeycar(frames: int) -> dict:
    from donkey_online_client import DonkeyOnlineRaceClient

    jpeg_b64 = _make_jpeg()
    lidar = [{"d": 2.0 + 0.01 * i, "rx": float(i * 2)} for i in range(90)]
    samples = []
    payload_bytes = 0
    for _ in range(frames):
        started = time.perf_counter()
        frame = DonkeyOnlineRaceClient.decode_base64_image(jpeg_b64)
        ranges = DonkeyOnlineRaceClient._parse_lidar_ranges(lidar)
        packet = DonkeyOnlineRaceClient.build_control_packet(0.12, 0.34, 0.0)
        payload_bytes = len(json.dumps(packet).encode("utf-8"))
        elapsed = (time.perf_counter() - started) * 1000.0
        if frame is None or ranges is None:
            raise RuntimeError("DonkeyCar protokol çözümü başarısız")
        samples.append(elapsed)
    return _summarize("donkeycar", samples, payload_bytes)


def benchmark_autodrive(frames: int) -> dict:
    from autodrive_direct_bridge import (
        build_command_payload,
        decode_base64_image,
        parse_lidar_ranges,
    )

    jpeg_b64 = _make_jpeg()
    lidar = [2.0 + 0.01 * i for i in range(1080)]
    samples = []
    payload_bytes = 0
    for _ in range(frames):
        started = time.perf_counter()
        frame = decode_base64_image({"front_camera_image": jpeg_b64})
        ranges = parse_lidar_ranges({"lidar_range_array": lidar}, max_range=12.0)
        packet = build_command_payload(0.12, 0.34)
        payload_bytes = len(json.dumps(packet).encode("utf-8"))
        elapsed = (time.perf_counter() - started) * 1000.0
        if frame is None or ranges is None or ranges.size != 1080:
            raise RuntimeError("AutoDRIVE protokol çözümü başarısız")
        samples.append(elapsed)
    return _summarize("autodrive", samples, payload_bytes)


def _summarize(name: str, samples, payload_bytes: int) -> dict:
    ordered = sorted(samples)
    avg_ms = statistics.fmean(samples)
    p95_ms = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    return {
        "protocol": name,
        "frames": len(samples),
        "avg_ms": avg_ms,
        "p95_ms": p95_ms,
        "fps": 1000.0 / max(avg_ms, 1e-6),
        "payload_bytes": payload_bytes,
    }


def run_benchmark(frames: int) -> int:
    results = [benchmark_donkeycar(frames), benchmark_autodrive(frames)]
    print("=" * 74)
    print(f"{'Protokol':<14}{'Kare':>6}{'Ort(ms)':>11}{'P95(ms)':>11}{'FPS':>10}{'Paket(B)':>11}")
    print("-" * 74)
    for item in results:
        print(
            f"{item['protocol']:<14}{item['frames']:>6}"
            f"{item['avg_ms']:>11.3f}{item['p95_ms']:>11.3f}"
            f"{item['fps']:>10.1f}{item['payload_bytes']:>11}"
        )
    print("=" * 74)
    if any(item["fps"] < 30.0 for item in results):
        print("[!] En az bir protokol 30 FPS altında; CPU yükünü kontrol edin.")
        return 1
    print("[+] Her iki protokol de 30 FPS üzerinde.")
    return 0


def run_donkeycar(args) -> int:
    from donkey_online_client import DonkeyOnlineRaceClient

    port = args.port or 9091
    client = DonkeyOnlineRaceClient(
        host=args.host,
        port=port,
        model_path=args.model,
        cls_model_path=args.classifier,
        max_speed=args.max_speed,
        show_hud=args.show_hud,
    )
    if not args.show_hud:
        client.viewer.enabled = False
        client.hud.enabled = False
    client.connect(auto_start_local_sim=args.host in ("127.0.0.1", "localhost"))
    try:
        client.run_loop(max_packets=args.frames)
    finally:
        client.close()
    return 0


def run_autodrive(args) -> int:
    mode = getattr(args, "mode", "server") or "server"
    race_phase = getattr(args, "race_phase", "qualification") or "qualification"
    if mode == "server":
        from autodrive_direct_bridge import AutoDriveUnityBridgeServer

        server = AutoDriveUnityBridgeServer(
            host=args.host,
            port=args.port or 4567,
            show_hud=args.show_hud,
            model_path=args.model,
            cls_model_path=args.classifier,
            max_speed=args.max_speed,
            race_phase=race_phase,
        )
        try:
            server.run(max_frames=args.frames)
        finally:
            server.stop()
        return 0

    from autodrive_direct_bridge import AutoDriveDirectBridge

    bridge = AutoDriveDirectBridge(
        host=args.host,
        port=args.port or 4567,
        show_hud=args.show_hud,
        model_path=args.model,
        cls_model_path=args.classifier,
        max_speed=args.max_speed,
        race_phase=race_phase,
    )
    bridge.connect()
    bridge.run(max_frames=args.frames)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DonkeyCar / AutoDRIVE simülatör test paketi")
    parser.add_argument(
        "--sim",
        choices=("donkeycar", "donkey", "autodrive", "benchmark", "doctor", "eval", "visual-eval", "competition", "full-verify"),
        default="benchmark",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--mode", choices=("server", "client"), default="server", help="AutoDRIVE köprü modu (server/client)")
    parser.add_argument("--race-phase", choices=("qualification", "time_attack"), default="qualification", help="AutoDRIVE yarışma fazı")
    parser.add_argument("--show-hud", action="store_true")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--model", default=None, help="models/best_detector.onnx")
    parser.add_argument("--classifier", default=None, help="models/best_sign_cls.onnx")
    parser.add_argument("--max-speed", type=float, default=6.5)
    parser.add_argument("--json", action="store_true", help="Sonucu JSON yazdır")
    parser.add_argument("--quick", action="store_true", help="eval / visual-eval / competition / full-verify için hızlı koşu")
    parser.add_argument("--profiles", default=None, help="competition için virgülle ayrılmış profil listesi")
    parser.add_argument("--realism", choices=("realistic", "ideal"), default=None, help="eval / competition için gerçekçilik modu")
    parser.add_argument("--use-onnx", action="store_true", help="eval / competition için canlı ONNX çıkarımı")
    parser.add_argument("--baseline", default=None, help="eval için baseline regresyon JSON dosyası")
    parser.add_argument("--seeds", type=int, default=1, help="competition için profil başına tohum sayısı")
    parser.add_argument("--out-dir", default=None, help="visual-eval PNG çıktı klasörü")
    parser.add_argument("--json-out", default=None, help="eval / visual-eval / competition / full-verify raporunu JSON dosyasına yaz")
    return parser


def main(argv=None) -> int:
    from config import configure_windows_console_utf8

    configure_windows_console_utf8()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.frames is not None and args.frames <= 0:
        parser.error("--frames pozitif olmalı")

    if args.sim == "benchmark":
        frames = args.frames or 100
        if args.json:
            results = [benchmark_donkeycar(frames), benchmark_autodrive(frames)]
            print(json.dumps(results, ensure_ascii=False, indent=2))
            return 0 if all(item["fps"] >= 30.0 for item in results) else 1
        return run_benchmark(frames)
    if args.sim in ("donkeycar", "donkey"):
        return run_donkeycar(args)
    if args.sim == "autodrive":
        return run_autodrive(args)

    import orchestrator

    if args.sim == "doctor":
        report = orchestrator.run_doctor()
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            orchestrator._print_doctor_summary(report)
        return 0 if report["ok"] else 1
    if args.sim == "eval":
        eval_kwargs = {"quick": args.quick}
        if args.realism is not None:
            eval_kwargs["realism"] = args.realism
        if args.use_onnx:
            eval_kwargs["use_onnx"] = True
        if args.baseline is not None:
            eval_kwargs["baseline"] = args.baseline
        report = orchestrator.run_eval_suite(**eval_kwargs)
        if args.json_out:
            orchestrator._write_json_out(args.json_out, report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            orchestrator._print_eval_summary(report)
        return 0 if report["ok"] else 1
    if args.sim == "visual-eval":
        vis_kwargs = {"quick": args.quick, "out_dir": args.out_dir}
        if args.realism is not None:
            vis_kwargs["realism"] = args.realism
        if args.use_onnx:
            vis_kwargs["pure_onnx"] = True
        report = orchestrator.run_visual_eval_suite(**vis_kwargs)
        if args.json_out:
            orchestrator._write_json_out(args.json_out, report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            orchestrator._print_visual_eval_summary(report)
        return 0 if report["ok"] else 1
    if args.sim == "competition":
        report = orchestrator.run_competition_suite(
            profiles=args.profiles,
            quick=args.quick,
            use_onnx=args.use_onnx,
            seeds=args.seeds,
            realism=args.realism or "realistic",
        )
        if args.json_out:
            orchestrator._write_json_out(args.json_out, report)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            orchestrator._print_competition_summary(report)
        return 0 if report["ok"] else 1
    if args.sim == "full-verify":
        report = orchestrator.run_full_verify(quick=args.quick, json_out=args.json_out)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            orchestrator._print_doctor_summary(report["stages"]["doctor"])
            test_stage = report["stages"].get("test", {})
            if test_stage.get("stdout"):
                print(test_stage["stdout"], end="" if test_stage["stdout"].endswith("\n") else "\n")
            if test_stage.get("stderr"):
                print(test_stage["stderr"], file=sys.stderr, end="" if test_stage["stderr"].endswith("\n") else "\n")
            orchestrator._print_eval_summary(report["stages"]["eval"])
            if "eval_realistic" in report["stages"]:
                orchestrator._print_eval_summary(report["stages"]["eval_realistic"])
            if "sim_to_real" in report["stages"]:
                orchestrator._print_sim_to_real_summary(report["stages"]["sim_to_real"])
            if "unseen_tracks" in report["stages"]:
                orchestrator._print_unseen_tracks_summary(report["stages"]["unseen_tracks"])
            orchestrator._print_benchmark_summary(report["stages"]["benchmark"])
            print(f"[run_sim_suite:full-verify] ok={report['ok']} duration={report['duration_sec']}s")
        return 0 if report["ok"] else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
