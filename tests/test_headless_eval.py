from headless_eval import run_headless_evaluation


def test_headless_eval_completes_lap_without_collisions():
    report = run_headless_evaluation(max_seconds=14.0, target_laps=1)

    assert report["laps_completed"] >= 1
    assert report["finished"] is True
    assert report["collisions"] == 0
    assert report["best_lap_sec"] is not None
    assert 8.0 < report["best_lap_sec"] < 14.0
