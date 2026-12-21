# Changelog

All notable changes to `dropcheck` are documented in this file.

## [0.5.1] - 2026-12-21

### Fixed
- **Instant `Ctrl+C` shutdown in `dropcheck ui`**: Hooked `uvicorn.Server.handle_exit` (`timeout_graceful_shutdown=1`) and added an immediate shutdown signal waking all open `GET /api/events` SSE streams (plus `request.is_disconnected()` checks, active job cancellation, and clean thread-pool shutdown via FastAPI lifespan) so a single `Ctrl+C` exits cleanly in <0.3s even with Studio browser tabs open.
- **Cross-browser Studio tooltips (fixes Vivaldi)**: Replaced native HTML `title="..."` tooltips with an instant, viewport-clamped custom popover (`#dc-tooltip`) supporting hover, click-to-pin on `?` buttons, and keyboard focus across Vivaldi, Chrome, Firefox, and Safari.

### Added
- Automated PyPI Trusted Publishing (OIDC) GitHub Actions workflow (`.github/workflows/publish.yml`) triggered on GitHub Releases.

## [0.5.0] - 2026-12-21

### Added
- **Black-Box Bounce Watch & Auto-Ingest Gateway**:
  - Shared atomic, file-locked `WorkspaceStore` (`~/.dropcheck/studio_workspace/snapshots.json`) used consistently across CLI, folder watcher, and Web Studio.
  - `dropcheck watch <folder>` with debounced file/folder stability detection and RIFF/WAVE/FLAC/AIFF header completeness verification so half-written DAW exports are never read; automatically audits new master bounces or stem subfolders and computes bounce-over-bounce regression diffs (`v14 → v15`).
  - `dropcheck audit --save-workspace` (`--label`, `--workspace`) for atomic CLI snapshot persistence and automatic regression diffing against the prior workspace bounce.
  - `POST /api/ingest` (localhost-only, protected by the pure-ASGI `Host`/`Origin`/`Referer`/`Sec-Fetch-Site` guard) for external DAW render hooks and scripts.
  - Live Studio browser updates over SSE (`GET /api/events`) with automatic fallback polling and live bounce ingest notifications.
  - **Auto-Blind-A/B Queue** in Studio Tab 2 (`POST /api/ab/from-snapshots`) with one-click loading and opt-in auto-queue for the latest 2–4 ingested bounces, enforcing strict zero-spoiler invariants before Reveal.
- **Zero-Bloat "Copy for AI Mentor" Button**: Unobtrusive clipboard button on Quick Master, Kick+Bass Phase, and Stem Audit results that copies verified DSP measurements (stripping local directory paths to basenames) plus a concise hardware-synth / real-world analogy mentoring prompt for Claude or ChatGPT with zero AI SDKs or API keys.
- **Public Release Infrastructure**: Added `[project.urls]` metadata in `pyproject.toml`, GitHub Actions CI (`.github/workflows/ci.yml` across Python 3.11–3.13 + `node --check` + wheel asset check), and `CHANGELOG.md`.

### Changed
- `run_mix_audit` now explicitly excludes resolved `master_path` / `premaster_path` files when scanning `stems_dir` so bounce subfolders containing both stems and a master WAV never double-count the master in the stem sum.
- `dropcheck release --target club` (and `--no-codecs`) now displays `skipped (club lossless WAV)` / `skipped (--no-codecs)` instead of `None dBTP`.

## [0.4.0] - 2026-12-20

### Added
- Calibrated Release QC (`20–100 Hz` mono-loss sub safety across 20 commercial masters, discontinuity-based outro fade detection, multi-codec AAC 256k / Ogg Vorbis 160k / Opus 160k round-trip checks).
- Progressive Tab 1 Quick Master results (~6–7s core telemetry followed by live background codec updates) and true `ffmpeg` subprocess cancellation.
- Pure-ASGI localhost `Host`/`Origin`/`Referer`/`Sec-Fetch-Site` security middleware.
- Comb-immune settled-tail root pitch estimator for phase-retriggered `RAND=0` rolling 16th basslines and BPM confidence reporting.

## [0.2.0] - 2026-12-20

### Added
- Offline Local Browser Studio (`dropcheck ui`) with Click-Free Blind A/B Listening Room, Kick+Bass Live Fix Audition, and persistent bounce history.
- Verified stdio MCP server (`dropcheck mcp`) for AI DAW assistants.

## [0.1.0] - 2026-12-20

### Added
- Core DSP metrology engine (`phase`, `stems`, `groove`, `master_qc`, `beatgrid`, `diff`, `blind_ab`), Typer CLI, and closed-form analytical truth tests.
