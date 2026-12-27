from headless_eval import run_headless_evaluation


def test_headless_eval_completes_lap_without_collisions():
    report = run_headless_evaluation(max_seconds=14.0, target_laps=1)

    assert report["laps_completed"] >= 1
    assert report["finished"] is True
    assert report["collisions"] == 0
    assert report["best_lap_sec"] is not None
    assert 8.0 < report["best_lap_sec"] < 14.0


def test_headless_eval_with_obstacles_fusion_and_core_clean():
    for brain_type in ("fusion", "core"):
        report = run_headless_evaluation(
            max_seconds=35.0,
            target_laps=1,
            with_obstacles=True,
            brain_type=brain_type,
        )
        assert report["brain_type"] == brain_type
        assert report["with_obstacles"] is True
        assert report["finished"] is True
        assert report["laps_completed"] >= 1
        assert report["collisions"] == 0
        assert report["wall_collisions"] == 0
        assert report["obstacle_collisions"] == 0


def test_orchestrator_doctor_ok():
    import orchestrator

    report = orchestrator.run_doctor()
    assert report["ok"] is True
    assert report["errors"] == []
    checks = report["checks"]
    for key in (
        "python_and_deps",
        "core_imports",
        "config",
        "assets",
        "models",
        "no_stray_docker_assets",
    ):
        assert checks[key]["ok"] is True
    assert checks["models"]["detector"]["num_classes"] == 14
    assert checks["models"]["classifier"]["num_classes"] == 10


def test_orchestrator_eval_suite_quick_ok():
    import orchestrator

    report = orchestrator.run_eval_suite(quick=True)
    assert report["ok"] is True
    assert report["quick"] is True
    expected = {
        "empty_fusion",
        "obstacle_fusion",
        "empty_core",
        "obstacle_core",
        "bev_white_line",
    }
    assert set(report["scenarios"].keys()) == expected
    for name, item in report["scenarios"].items():
        assert item["ok"] is True, f"{name} failed: {item}"
        assert item["finished"] is True, f"{name} did not finish"
        assert item["collisions"] == 0, f"{name} had collisions: {item}"


def test_headless_eval_realistic_core_with_obstacles_clean():
    report = run_headless_evaluation(
        max_seconds=45.0,
        target_laps=1,
        with_obstacles=True,
        with_camera=False,
        brain_type="core",
        realism="realistic",
        seed=42,
    )
    assert report["finished"] is True
    assert report["laps_completed"] >= 1
    assert report["collisions"] == 0
    assert report["wall_collisions"] == 0
    assert report["obstacle_collisions"] == 0
