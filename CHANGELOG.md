# Changelog

All notable changes to `dropcheck` are documented in this file.

## [0.7.0] - 2026-12-21

### Added
- **Gliding Kick Tail Detection & Tab 3 Multi-Fix Live Audition (`phase.py`, `prescriptions.py`, `web/app.py`, `web/static/*`)**:
  - Added `measure_kick_tail_glide()` (wrap-free, beat-phase-invariant lag-1 analytic phasor across `[bnd, bnd+80 ms]` inside an adaptive H2-suppressing sub-band with energy/share/scatter gates; returns `None` on silent/noisy tails) plus `gliding_kick_tail` and `kick_glide_hz_per_100ms` fields on `PhaseDiagnostic` (`15.0 Hz/100ms` threshold) and an honest `INFO` prescription advising producers to trust `handoff_cancel_80ms_db` + blind ear check over fixed boundary angle.
  - Added `design_allpass_phase_rotator()` (two cascaded 1st-order real causal all-pass SOS sections with unity magnitude `|H(f)| == 1.0` across 0..Nyquist), `apply_allpass_phase_rotation()`, and `render_kb_audition_buffers()`, upgrading Studio Tab 3 (`/api/kb`, `#kb-audition`) to click-free 10 ms crossfade A/B auditioning of 4 pure-linear candidates (`Original`, `Delay Nudge`, `Polarity Flip 180°`, `All-Pass @ f0`) plus `Kick`/`Bass` solos (`Keys 1–6`, `Space`) at one shared linear gain with custom `#dc-tooltip` popovers.
- **EP / Album Mastering Consistency Mode (`album.py`, `cli/main.py`, `mcp/server.py`)**:
  - Added `analyze_album()`, `album_exit_code()`, `dropcheck album <folder>` (`--profile distrokid|club`, `--codecs/--no-codecs`, `--json PATH|-`), and the `check_album` MCP tool. Compares every audio track in a folder strictly against the folder's own median (zero genre curves) across `lufs_i` (`±2.0 LU`), `plr_db` (`±2.5 dB`), `true_peak_dbtp` (`±1.5 dB`), `sub_share_db` (`±3.0 dB`), `hi_minus_low_db` (`±4.0 dB`), and `sub_mono_tier`, while aggregating per-track Release QC, surfacing corrupt/unreadable tracks and digital silence explicitly, handling 1- and 2-track folders honestly, and enforcing `ear_check_required: true`.
- **User-Owned Reference Packs (`ref_packs.py`, `doctor.py`, `cli/main.py`, `web/app.py`, `web/static/*`)**:
  - Added atomic (`tmp` + `fsync` + `os.replace`), cross-platform locked (`fcntl.flock` on POSIX, `msvcrt.locking` on Windows — zero silent no-op locks) local store (`~/.dropcheck/ref_packs.json`, overridable via `DROPCHECK_REF_PACKS_PATH`) for named pointers to the user's own reference folders (`REF_PACKS_VERSION = 1`, zero built-in genre curves, explicit corrupt/newer-version errors without silent resets or mutation).
  - Added `dropcheck refs add/list/remove` (`--overwrite`, `--notes`, `--json PATH|-`) and `--ref-pack <name>` across `release`, `audit`, `kb`, and `watch` (explicit exit `2` on `--refs` + `--ref-pack` conflicts; explicit exit `1` on missing/empty/corrupt packs; Rich `Text`/`Text.assemble` safe under `FORCE_COLOR=1` and Windows bracket/backslash paths).
  - Added localhost-guarded Studio endpoints (`GET /api/ref-packs`, `POST /api/ref-packs`, `DELETE /api/ref-packs/{name}`), `ref_pack` support with strict conflict/error handling in `/api/quick`, `/api/audit`, and `/api/ingest`, and Studio Tab 1 & Tab 4 Reference Pack selector + slide-out manager drawer using custom `#dc-tooltip` (`data-tip`) only.
  - Added strictly read-only `ref_packs` check to `dropcheck doctor` (`PASS` absent/healthy, `WARN` missing/empty/unreadable pack folders naming affected packs, `FAIL` corrupt/newer-version without creating dirs/lockfiles or mutating files).
- **README Hero Screenshots & Documentation (`README.md`)**: Embedded Studio Tab 3 (Kick+Bass Phase Microscope) and Tab 2 (Blind A/B Room) hero screenshots and documented Gliding Kick Tail + Multi-Fix Audition, `dropcheck album`, and `dropcheck refs` / `--ref-pack`.

## [0.6.2] - 2026-12-21

### Fixed
- **FFmpeg native AAC `+5–6 dB` transient blowup (`master_qc.py`, `doctor.py`, `pipeline.py`)**: Dynamically selects the best non-experimental AAC encoder (`aac_at` Apple CoreAudio → `libfdk_aac` → FFmpeg `aac -aac_coder fast -aac_tns 0`) and records `codec_encoders_used` and `codec_encoder_probe_error` transparently in `release_qc`, gate details, and `dropcheck doctor`. Eliminates fake `+7.5–8.6 dBTP` native-AAC encoder blowups on real commercial masters while probing encoders once in progressive Studio mode and propagating `JobCancelledError`.
- **Honest headroom guideline `WARN` vs hard defect `FAIL` (`master_qc.py`, `prescriptions.py`, `cli/main.py`, `web/static/app.js`, `docs/physics-cheatsheet.md`)**: Separated mastering headroom guidelines (`WARN`: `-1.0`/`-0.5` to `0.0 dBTP` source peaks and `0.0` to `+1.5 dBTP` lossy codec ISP overshoot) from hard defects (`FAIL`: `> 0.0 dBTP` source inter-sample clipping, `> +1.5 dBTP` severe codec clipping, sample clipping, DC offset, hard-cut outro, stereo sub collapse) so spotless commercial masters pass with honest amber `WARN` badges and `PASS (with guideline warnings)` banners in CLI and Studio UI.
- **Constructive gliding-kick `phase.status` parity (`phase.py`)**: Aligned top-level `phase.status` with `prescriptions.py` via `is_constructive_handoff_db()` so gliding psytrance kicks with `> 35°` boundary angle yet constructive 80 ms sum (`> 0.0 dB`) and mono sub return `WARN` instead of `FAIL`.
- **`dropcheck kb --drop-bar` window metadata & 1-cent WLS pitch refinement (`pipeline.py`, `beatgrid.py`)**: `run_kb_check()` now emits `"mode": "explicit_bar"`, `"drop_bar"`, and `"drop_bars"` when `--drop-bar` is passed (matching `audit`), and `_refine_around()` adds an 11-point 1-cent micro-refinement locking G1 `49.00 Hz` within `±0.015 Hz`.
- **Multi-window BPM confidence & kick-band impulse gate (`beatgrid.py`)**: Replaced single-window BPM confidence with active multi-window clustering + a 30–160 Hz kick-band impulse gate (`lo_frac`, folded onset crest, pulse width, and track coverage) with DC-removed variance and short-clip lag guards — keeping long-breakdown 4/4 tracks confident (`Stephan Bodzin - Powers of Ten`: `0.81`) while flagging drumless piano/ambient/synthapella tracks honestly unconfident (`0.00`).

### Added
- **Multi-album recursive discovery & dry-run `list` mode in `scripts/door_check.py`**: Automatically distinguishes DAW stem packs from nested multi-track album directories (with `--filter`, `--max-per-dir`, read-only `list`, `case.json` validation during discovery, NFC-normalized cross-platform golden filenames escaping Windows reserved device names, and stale-golden protection whenever discovery errors occur).

## [0.6.1] - 2026-12-21

### Added
- **Studio UI V1/V4 Workspace Polish**: Added V1/V4 status pills (`Cached clip`, `Master updated`, `Clip warn`, `Diff warn`) using custom `#dc-tooltip` popovers (zero native `title` regressions), 1-click `vs Latest` and persistent arbitrary `Compare A vs B` snapshot diffing, inline Tab 2 Auto-Queue error notices with tightest `Adjust Clip Bars` hints, `/api/workspace/snapshots` alias behind the unchanged localhost `Host`/`Origin`/`Referer`/`Sec-Fetch-Site` guard, and strict zero-spoiler redaction on anonymous `/api/ab/from-snapshots` exception paths (both sync and async).

### Fixed
- **Windows Rich markup & backslash paths (`cli/main.py`)**: Replaced inline markup string interpolation in `doctor`, `audit`, `watch`, `_render_watch_event`, `_emit_json`, and `_render_diff_table` with `rich.text.Text` / `Text.assemble(...)` so Windows paths containing `\[` (e.g., `C:\Tracks\[WIP]\ws`) or trailing backslashes (`Z:\`) are never mangled by Rich's markup parser.
- **Cross-platform subprocess liveness check (`cancel.py`, `web/app.py`)**: Added 64-bit-safe Win32 `kernel32` `is_pid_alive(pid)` (`OpenProcess` + `WaitForSingleObject` / `GetExitCodeProcess` with explicit error handling and handle cleanup) alongside POSIX `os.kill(pid, 0)`, fixing Windows CI cancel verification and Studio lockfile liveness checks.
- **macOS Homebrew `ffmpeg` missing-encoder test honesty (`test_web_and_mcp.py`, `test_master_qc_truth.py`)**: Explicitly verifies compiled-in vs unavailable codecs (`status="info"`, `applicable=False`) on macOS builds lacking `libvorbis` while enforcing full AAC/Vorbis/Opus coverage on Linux CI.

## [0.6.0] - 2026-12-21

### Added
- **Indexed Workspace Storage & Retention Cap (`WorkspaceStore`)**: Replaced monolithic `snapshots.json` with `<workspace>/index.json` (v2 lightweight ordered index) + `<workspace>/snapshots/<snap_id>.json` with atomic writes and one-time automatic migration from legacy `snapshots.json` (archived to `snapshots.legacy.json`). Corrupt `index.json` or corrupt legacy `snapshots.json` are quarantined (`index.corrupt-*.json` / `snapshots.corrupt-*.json`) raising `CorruptWorkspaceError`; newer schema versions (`version > INDEX_VERSION`) raise `IncompatibleWorkspaceVersionError` without quarantining or modifying `index.json`; missing/corrupt per-snapshot `snapshots/<id>.json` files are not quarantined — direct reads raise `CorruptWorkspaceError`, while `append_snapshot` records explicit `prev_diff_error` (skipping auto-diff without bricking future ingests) and SSE (`workspace.sse_state()`) surfaces explicit `latest_error`. Added a configurable retention cap (`DEFAULT_MAX_SNAPSHOTS = 200`, overridable via `max_snapshots` or `DROPCHECK_MAX_SNAPSHOTS`) that prunes oldest snapshot JSONs and cached clips automatically without touching user audio files.
- **Active-Drop Clip Caching & Staleness Detection**: When ingesting a snapshot with a live `master_path`, `WorkspaceStore` caches a workspace-relative 24-bit active-drop WAV clip (`clips/<snap_id>.wav`, confined to `<workspace>/clips/` for moved-workspace portability) with mid-decode TOCTOU stat verification (`master_mtime_ns`, `master_size`), explicit `cached_clip_bpm_source` (`report` | `estimated` | `default_132`) + `cached_clip_dur_s` provenance, `JobCancelledError` propagation (never swallowed into `cached_clip_error`), and explicit `cached_clip_error` metadata on failure (surfaced in CLI `audit`/`watch`). Exposes `master_stale`, `ab_source` (`cached_clip` | `live_master` | `None`), and `has_cached_clip` in snapshot summaries; `resolve_ab_audio()` refuses `live_master` fallback whenever a master is stale or superseded by a newer snapshot on the same `master_path` (preventing duplicate v2-vs-v2 Blind A/B playback), avoids storing fabricated BPMs when `bpm_confident` is `False`, and `/api/ab/from-snapshots` guards requested `clip_bars` against `cached_clip_bars` / `cached_clip_dur_s` (returning explicit HTTP 400 if exceeded on a stale/unavailable/shared master). Cached clips are cleaned up on snapshot deletion or retention pruning.
- **Cross-Process Windows File Locking & Multi-OS CI**: Implemented real Windows file locking in `WorkspaceStore` using `msvcrt.locking` (`LK_NBLCK` retry/backoff on lock-contention errnos/WinErrors only + re-entrant lock depth, raising explicitly if unavailable — zero silent no-ops) alongside POSIX `fcntl.flock`, and expanded `.github/workflows/ci.yml` to run on `ubuntu-latest` (Python 3.11–3.13), `macos-latest` (3.12), and `windows-latest` (3.12) with fast PR checks (`-m "not slow"`) and full sweeps on `main`/tags.
- **Tier 1 Synthetic Torture-Test Suite (`tests/_synth.py`, `tests/test_torture_door.py`)**: Added 99 deterministic planted-fault and invariance tests (83 fast PR checks + 16 `@pytest.mark.slow` dense pre-release sweeps, zero copyrighted audio) covering chromatic `C1–G2` Kick+Bass phase handoff, stereo/Haas/anti-phase mono collapse, loudness/True Peak/multi-rate clipping/I/O, and mathematical invariance laws.
- **Tier 2 Local Real-Audio Regression Harness (`scripts/door_check.py`)**: Added a local CLI regression gate for gitignored DAW bounces/stems (`.dropcheck_door/` added to `.gitignore`) supporting `freeze` / `--freeze`, default `check`, `--dir`, `--json PATH|-`, `--profile club|distrokid`, `--codecs` (requires `--profile distrokid`), `--phase-tol`, and `--db-tol`, plus strict `case.json` type validation. Writes deterministic goldens under `<door_dir>/.goldens/<case_id>.json` and fails loudly (exit `1`) on `> 0.5°` circular phase drift (`±180°` wraparound-safe), `> 0.5 Hz` / note pitch drift (`primary_f0_hz`, `primary_note`), `> 0.5 BPM` drift, `beats_analyzed` drift, `> 0.2 dB` loudness / `ho80` (`handoff_cancel_80ms_db`, `kb_cancel_full_db`) / sub-stereo (`side_to_mid_db`, `mono_loss_db`, plus `> 0.02` `corr`) / drop-telemetry (`k0_over_b23_db`, `k_full_mid_db`, `k_low_mid_db`, `hi_minus_low_db`) drift, any severity/status/QC-gate/`seams.n_flagged` flip or added/removed prescription, `profile`/`check_codecs`/`audio_files` mismatch, or missing/orphaned/corrupt goldens (exit `2` on usage errors or missing/empty door folder).

### Fixed
- **Resampling-masked single-sample digital clips (`io.py`, `master_qc.py`)**: Added `probe_sample_rate()` (with `ffmpeg -hide_banner -i` fallback when `ffprobe` is absent for `imageio-ffmpeg`-only installs) and streaming zero-resampling `count_native_clipped_samples()` (using `TemporaryFile` stderr draining, `CancelToken` support, and guaranteed subprocess/pipe cleanup in `finally`), invoked in `check_release_readiness()` whenever `native_sr != sr` so 1-sample `0.0 dBFS` clips in 44.1 kHz or 96 kHz masters are never attenuated below `0.9999` by 48 kHz resampling.
- **Beat-rate comb-tooth octave jumps, 5-harmonic WLS pitch tracking & Windows tempfiles (`beatgrid.py`, `phase.py`, `io.py`)**: Added comb-immune `estimate_beat_f0_hz()` for `offbeat_8th` and `sustained_sub` basslines, upgraded `_estimate_wls_f0_from_segments()` to 5-harmonic WLS with ~4.8 kHz decimation, tightened click-path preroll wrap snapping (`5 ms → 1 ms`), applied post-rounding `-180° → +180°` circular normalization (`_round_signed_deg`), and switched `ebur128(ndarray)` to `TemporaryDirectory` for Windows file-lock safety.
- **`dropcheck doctor` read-only indexed parity & Rich markup escaping (`doctor.py`, `cli/main.py`)**: Extended `doctor` to validate both v2 indexed workspaces (`index.json` + referenced `snapshots/<id>.json`, including newer-version `FAIL`, dual-file `WARN`, and `OSError`-safe path checks) and legacy `snapshots.json` strictly read-only (never migrating, quarantining, or mutating workspace files), and escaped Rich markup while surfacing `cached_clip_error` / `prev_diff_error` in `audit --save-workspace` and `watch`.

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
