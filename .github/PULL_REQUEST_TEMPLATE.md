## Summary
- 

## Validation
- [ ] `python orchestrator.py doctor --json` passes
- [ ] `python -m pytest -n auto -m "not slow" -q` passes
- [ ] `models/*.onnx` untouched (or benchmarked & documented)
- [ ] No new oracle leakage or hardware safety regressions
