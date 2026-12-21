# Changelog

All notable changes to `dropcheck` are documented in this file.

## [0.5.2] - 2026-12-21

### Fixed
- **Rolling-16th bass octave-jump bug (`4.56° → 64.71°` on upper-mid carving)**: Replaced leaked FFT peak-picking in `estimate_rolling16_f0_hz` with joint 3-harmonic Hann-weighted least squares (`_wls_harmonic_fit`) + mutually-exclusive post-selection harmonic disambiguation, plus a shared WLS harmonic guard in `analyze_kb_phase`. Eliminates false `f0 → 2*f0` jumps on H2-hot / H3-carved rolling basslines across `C1–G1` while preserving genuine `C1 → C2` octave jumps at `160–174 BPM` and on-pitch `B1/C2/F2` notes.
- **Kick+Bass handoff phase windowing & energy gating**: Switched `handoff_phase_deg` to a one-sided `[boundary, boundary + win_periods/f0)` window to eliminate centered-window centroid bias and `f0`-estimate drift; removed silent clamping/truncation fallbacks; added an `O(window)` `q`-derived local-peak and narrowband `f0` energy gate; aligned `cancels` with valid analyzed beats; and added an explicit `INFO` item on `NO_OVERLAP` so placeholder `0.0° / 0.0 dB` values are never mistaken for measured passes.
- **Constructive phase prescription consistency**: Phase prescriptions no longer claim kick and bass *"push against each other and lose punch"* when measured `handoff_cancel_80ms_db > 0.0 dB`, unifying the `0.0 dB` boundary and downgrading constructive-sum offsets from `CRITICAL` to `WARN`.
- **`--refs` spectral severity balance**: Presence (`1.8–6 kHz`), air (`6–14 kHz`), and `hi_minus_low` now trigger `WARN` (with `n_refs >= 3`) when outside the user's supplied `[ref_min, ref_max]` envelope and `> 6 dB` from the reference median, including a concrete `6–14 kHz` action and explicit `INFO` when envelope metadata is missing.
- **Anti-phase / mono-collapsing stem detection**: Added level-aware full-band and `150–350 Hz` stereo correlation, mono-sum loss, and relative band-energy metrics; music stems with real mono-sum loss `< -4 dB` (covering all `Side/Mid > +6 dB` and unequal-level anti-phase stems without false-warning hard-panned bleed or high-passed low-mid residue) now trigger `stem_phase` `WARN` with clean `> +60 dB / < -60 dB (full mono cancellation)` formatting on polarity flips, and `lowmid_width` `INFO` is now energy-gated.
- **CLI `--version` / `-V` flag**: Added eager `--version` / `-V` callback on the root `dropcheck` command (prints `dropcheck <version>`, exit `0`) while preserving `dropcheck --help`, bare `dropcheck` (exit `2`), and all subcommands.

### Added
- **`dropcheck doctor`**: Fast (~1s), strictly read-only environment and workspace health check covering Python `>= 3.11`, `ffmpeg`, `STREAMING_CODECS` encoders (`aac`, `libvorbis`, `libopus` with `SKIP` and experimental `X`-flag reporting), non-mutating workspace/state validation (matching `WorkspaceStore` quarantine rules, honest `WARN` on Windows), and loopback `127.0.0.1:<port>` probing that detects an already-running `dropcheck Studio` via stateless `/openapi.json`. Supports `--json PATH|-`, `--strict`, `--workspace`, and `--port`.
- **5-DAW Bounce Recipes (`docs/daw-workflows.md`)**: Concise export/watch workflows for Ableton Live, Reaper, Logic Pro, FL Studio, and Bitwig Studio.
- **Repo contributor & review guidelines (`AGENTS.md`)** and 145 new planted-fault DSP and CLI tests (201 total).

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
