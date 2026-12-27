# Contributing to rc_autonomous_sim

Thank you for contributing to `rc_autonomous_sim`!

## Development Setup

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

## Checks Before Opening a Pull Request

1. Run health check: `python orchestrator.py doctor --json`
2. Run fast unit tests: `python -m pytest -n auto -m "not slow" -q`
3. Check formatting/linting: `ruff check <changed-files>`
4. Do not modify `models/*.onnx` without benchmark justification (`benchmarks/reference_certification.json`).
5. Keep all competition rules intact (no oracle peeking in pure-sensor modes, no `~/.bashrc` mutations in Docker entrypoints).

## Pull Request Guidelines

- Use clear conventional commit messages (`fix(...)`, `feat(...)`, `docs(...)`, `chore(...)`).
- Include test results and affected simulation profiles in the PR description.
