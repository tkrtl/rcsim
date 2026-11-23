import json

import pytest

import run_sim_suite
from run_sim_suite import benchmark_autodrive, benchmark_donkeycar, build_arg_parser


def test_protocol_benchmarks_are_fast_and_well_formed():
    for benchmark, protocol in (
        (benchmark_donkeycar, "donkeycar"),
        (benchmark_autodrive, "autodrive"),
    ):
        result = benchmark(5)
        assert result["protocol"] == protocol
        assert result["frames"] == 5
        assert result["fps"] > 30.0
        assert result["avg_ms"] > 0.0
        assert result["p95_ms"] > 0.0
        assert result["payload_bytes"] > 0


def test_run_sim_suite_arg_parser_choices_and_flags():
    parser = build_arg_parser()
    sim_action = next(a for a in parser._actions if a.dest == "sim")
    assert set(sim_action.choices) == {
        "donkeycar",
        "donkey",
        "autodrive",
        "benchmark",
        "doctor",
        "eval",
        "visual-eval",
        "competition",
        "full-verify",
    }

    parsed = parser.parse_args(["--sim", "eval", "--quick", "--json", "--json-out", "out.json"])
    assert parsed.sim == "eval"
    assert parsed.quick is True
    assert parsed.json is True
    assert parsed.json_out == "out.json"

    with pytest.raises(SystemExit):
        run_sim_suite.main(["--sim", "benchmark", "--frames", "0"])


def test_run_sim_suite_benchmark_json_and_orchestrator_delegation(monkeypatch, tmp_path, capsys):
    import orchestrator

    # Lightweight benchmark JSON CLI check
    rc_bench = run_sim_suite.main(["--sim", "benchmark", "--frames", "5", "--json"])
    assert rc_bench == 0
    bench_out = json.loads(capsys.readouterr().out)
    assert [item["protocol"] for item in bench_out] == ["donkeycar", "autodrive"]

    # Orchestrator benchmark wrapper check
    orch_bench = orchestrator.run_full_benchmarks(frames=5)
    assert orch_bench["ok"] is True
    assert len(orch_bench["results"]) == 2

    # Delegating --sim doctor / eval / full-verify to orchestrator without heavy re-runs
    calls = []

    def fake_doctor():
        calls.append(("doctor",))
        return {"ok": True, "checks": {}, "errors": []}

    def fake_eval(quick=False):
        calls.append(("eval", quick))
        return {"ok": True, "quick": quick, "target_laps": 1, "duration_sec": 0.1, "scenarios": {}}

    def fake_full_verify(quick=False, json_out=None):
        calls.append(("full-verify", quick, json_out))
        return {
            "ok": False,
            "quick": quick,
            "duration_sec": 0.1,
            "stages": {
                "doctor": {"ok": True, "checks": {}, "errors": []},
                "test": {"ok": True},
                "eval": {"ok": False, "quick": quick, "target_laps": 1, "duration_sec": 0.1, "scenarios": {}},
                "benchmark": {"ok": True, "frames": 5, "results": []},
            },
        }

    monkeypatch.setattr(orchestrator, "run_doctor", fake_doctor)
    monkeypatch.setattr(orchestrator, "run_eval_suite", fake_eval)
    monkeypatch.setattr(orchestrator, "run_full_verify", fake_full_verify)

    assert run_sim_suite.main(["--sim", "doctor", "--json"]) == 0
    doc_json = json.loads(capsys.readouterr().out)
    assert doc_json["ok"] is True

    eval_out_path = tmp_path / "eval_report.json"
    assert run_sim_suite.main(["--sim", "eval", "--quick", "--json", "--json-out", str(eval_out_path)]) == 0
    eval_json = json.loads(capsys.readouterr().out)
    assert eval_json["quick"] is True
    assert eval_out_path.is_file()

    assert run_sim_suite.main(["--sim", "full-verify", "--quick", "--json"]) == 1
    fv_json = json.loads(capsys.readouterr().out)
    assert fv_json["ok"] is False

    assert calls == [
        ("doctor",),
        ("eval", True),
        ("full-verify", True, None),
    ]
