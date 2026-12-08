# Changelog

All notable changes to `awnode` are documented in this file.

## [1.0.0] - 2026-12-08

### Added
- `--version` / `-V` CLI flag (`awnode --version`, `python -m awnode --version`) with unit test coverage.
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) running `pytest` across Python 3.10 and 3.12 on `ubuntu-latest`, Python 3.12 on `windows-latest`, plus `ruff` lint and `build`/`twine` packaging verification.

### Fixed
- Stabilized `tests/test_hub_reload.py` for standalone CI environments without a sibling monorepo `awdk` checkout and guarded POSIX-only shebang tests on Windows.

### Highlights since v0.3.0
- Local gateway supporting Local Genesis, Cloud (Elysium), Standalone, and Hybrid modes.
- Machine-wide `awnode hub` MCP router with runtime `toolpacks` reload (`POST /reload`), auth token hardening, and origin checks.
- Signed AitherNet Presence Cards (`awnode presence publish` / `verify` / `withdraw`) with disclosure leak detection.
- Confined local sandboxes (`awnode sandbox`), ComfyUI setup, persistent service installers, device-flow authentication (`awnode login`), and daily PyPI update checks.

## [0.3.0] - 2026-08-22

- Initial `awnode` distribution release (renamed from `aithernode`).
