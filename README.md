# dropcheck

[![PyPI](https://img.shields.io/pypi/v/dropcheck.svg)](https://pypi.org/project/dropcheck/)
[![CI](https://github.com/burner-of-the-coal/dropcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/burner-of-the-coal/dropcheck/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)
[![License: MIT](https://img.shields.io/badge/license-MIT-10b981.svg)](LICENSE)

**Measure & audition Kick+Bass phase cancellation live — and compare mixes in a Click-Free Blind A/B Listening Room.**

100% local, DAW-agnostic acoustic forensics for 4-on-the-floor electronic music producers (Psytrance, Techno, Trance, House). Zero cloud uploads, zero invented AI "genre curves", zero paid plugin dependencies. Works on WAV/FLAC/MP3/AIFF bounces from Ableton, FL Studio, Logic, Bitwig, or Reaper.

## Studio Screenshots

| Kick & Bass Phase Microscope + Multi-Fix Audition (Tab 3) | Click-Free Blind A/B Listening Room (Tab 2) |
| :---: | :---: |
| ![dropcheck Studio Kick and Bass Phase Microscope](docs/images/studio_kb_phase.png) | ![dropcheck Studio Blind A/B Listening Room](docs/images/studio_blind_ab.png) |

## Why Producers Use `dropcheck`

### 1. Kick & Bass Phase Microscope + 4-Mode Multi-Fix Audition (`dropcheck kb` / Studio Tab 3)
Whole-track correlation meters hide 180° kick-to-bass phase cancellation because kick tail and bass only overlap for ~15–20% of the beat.
- Measures exact phase alignment (`deg`) and 80 ms coherent sum gain (`dB`) right at the **kick-tail → bass handoff boundary** across **Rolling 16th**, **Offbeat 8th**, and **Sustained Sub** styles.
- Auto-detects BPM (with confidence reporting), root pitch (using a comb-immune settled-tail estimator for phase-retriggered `RAND=0` rolling 16th basslines), and **gliding kick tails** (`kick_glide_hz_per_100ms` / `gliding_kick_tail`, advising producers to trust the 80 ms coherent sum + blind ear check over fixed boundary angle), tracks multi-note basslines, and accepts human keys (`Gm`, `F# minor`, `G1`, `49 Hz`).
- Renders the zoomed beat-averaged handoff waveform, gives the exact DAW Track Delay nudge (`ms` / `deg`), AND lets you **click-free A/B audition 4 pure-linear fix candidates (`Original`, `Delay Nudge`, `Polarity Flip 180°`, and unity-magnitude `All-Pass @ f0`) plus Kick/Bass solos live in your browser (`Keys 1–6`, `Space`)** at one shared linear gain (zero EQ coloration) before touching your DAW — ear check required.

### 2. Click-Free Blind A/B Listening Room (`dropcheck ab` / Studio Tab 2)
Even `+0.4 dB` louder sounds "punchier" to human ears, and seeing an artist's filename biases every mixing decision.
- Drop 2+ of your own bounces (`v13` vs `v14`) or commercial references — even at different BPMs (auto-detected per track).
- Slices active drop windows, volume-matches **strictly pure-linear** (`-11.5 LUFS` with automatic uniform headroom trim so dynamic tracks never hard-clip, or `-7.0 LUFS` TP-guarded), and hides every filename.
- Switch anonymously with a **10 ms click-free Web Audio crossfade (`1–9` keys, `Space` play/pause)**, vote `PASS`/`VETO`, and reveal the **Acoustic DNA** of what your ears actually preferred blind.

### 3. Progressive Quick Master & Release Check (`dropcheck release` / Studio Tab 1)
Drop **one** stereo WAV/FLAC/MP3 with zero required settings:
- **~6–7 second instant core telemetry:** EBU R128 loudness (`LUFS` / `LRA` / `PLR`), 4x True Peak, streaming turn-down estimates, `20–100 Hz` mono-loss sub safety (calibrated against 20 commercial masters so warm stereo masters don't false-fail), discontinuity-based track-ending fade detection, and 16-band tonal profile (upgrades to Red/Green diff bars when you drop *your own* reference tracks; prescriptive EQ suggestions require `3+` references).
- **Live background lossy codec round-trips:** Tests real **AAC 256k** (Apple Music / YouTube / Spotify Web), **Ogg Vorbis 160k** (Spotify Desktop / Mobile), and **Opus 160k** (YouTube) post-decode True Peaks in parallel while you read your core results, with instant `ffmpeg` cancellation if you stop early.
- **Honest engineering guidelines:** `-1.0 dBTP` (streaming) and `-0.5 dBTP` (club/DJ WAV) are framed honestly as mastering headroom guidelines to prevent DAC and lossy-encoder inter-sample clipping — not official distributor or CDJ upload rejection rules.

### 4. Deep Stem Audit, Persistent Bounce History & Black-Box Bounce Watch (`dropcheck audit` / `dropcheck watch` / Studio Tab 4)
- Per-stem `20–150 Hz` Parseval sub-rumble check (recognizes `808`, `rumble`, `reese`, `stabs`, etc., plus clickable role overrides in the UI), **Worst Peak Blame** visual bars, lag-aligned master dynamics (explicitly labeled as approximate when comparing stem sum → master without a separate premaster), and **disk-persisted bounce regression diffs** (`v13 → v14` survives restarting the app).
- **Black-Box Bounce Gateway (`dropcheck watch <folder>`, `dropcheck audit --save-workspace`, `POST /api/ingest`):** Drop any DAW export (Ableton `Cmd+Shift+R`, Reaper render, or external audio pipeline) into a watched folder. Debounced file-stability + WAV header checks guarantee half-written files are never read; each finished bounce is auto-audited, diffed against the previous bounce (`v14 → v15`), pushed live to an open Studio tab over SSE, and ready for one-click (or automatic) **Zero-Spoiler Auto-Blind-A/B Queueing** in Tab 2.
- **Zero-Bloat "Copy for AI Mentor" Button:** Copy verified DSP measurements (basenames only, never full local paths) plus a concise hardware-synth / real-world analogy mentoring prompt from Tab 1, Tab 3, or Tab 4 to paste into Claude or ChatGPT — zero API keys or LLM bloat inside `dropcheck`.

### 5. EP / Album Mastering Consistency Mode (`dropcheck album <folder>`)
Compare an entire EP or album folder strictly against **the release's own median** (zero invented genre targets):
- Flags per-track outliers across integrated loudness (`LUFS` ±2.0 LU), dynamics (`PLR` ±2.5 dB), True Peak (`±1.5 dB`), `20–150 Hz` sub share (`±3.0 dB`), `2.5–16 kHz` vs `20–150 Hz` tilt (`±4.0 dB`), and `20–100 Hz` sub mono integrity while aggregating per-track Release QC (`--profile distrokid|club`, `--codecs/--no-codecs`, `--json PATH|-`).
- Surfaces corrupt/unreadable tracks and digital silence explicitly (zero silent skips) and always frames consistency outliers with `ear_check_required` (intentional ambient interludes vs accidental mastering mismatches).

### 6. User-Owned Reference Packs (`dropcheck refs` / `--ref-pack <name>` / Studio Tab 1 & Tab 4)
Save named pointers to **your own** local folders of reference tracks (`~/.dropcheck/ref_packs.json`, zero built-in genre curves) and reuse them everywhere:
- `dropcheck refs add psy-club ~/Music/PsyRefs --notes "142 BPM club masters"`, `dropcheck refs list`, `dropcheck refs remove psy-club`.
- Pass `--ref-pack psy-club` across `release`, `audit`, `kb`, and `watch`, or pick/manage saved packs directly in Studio Tab 1 (Quick Master) and Tab 4 (Stem Audit).
- Validated strictly read-only by `dropcheck doctor` (missing/empty folders warn loudly; corrupt or newer-version files fail cleanly without mutation).

> **Core philosophy:** Measurements catch physical defects and eliminate loudness/sighted bias — they never invent fake "AI target curves" or replace your ears for musicality. See [docs/physics-cheatsheet.md](docs/physics-cheatsheet.md).

## Install & Quickstart

Requires Python 3.11+ and `ffmpeg` on `PATH` (`brew install ffmpeg` on macOS, `apt install ffmpeg` on Linux, or `pip install imageio-ffmpeg`).

```bash
# Instant launch from PyPI (no clone needed)
uvx dropcheck ui             # Launches http://127.0.0.1:8765 (localhost-only, Host/Origin guarded)

# Or install permanently
pipx install dropcheck && dropcheck ui
# pip install dropcheck

# Live zero-drag DAW bounce loop (optional 2nd terminal):
dropcheck watch ~/Bounces --profile club
# Export from any DAW -> auto-audit + regression diff -> live SSE toast -> one-click Blind A/B in Tab 2

# Or use the CLI directly (BPM & Key auto-detect when omitted)
dropcheck kb kick.wav bass.wav --key Gm --bass-style rolling_16th
dropcheck ab create mix_v13.wav mix_v14.wav ref.flac --out ./blind_pack
dropcheck release master.wav --target distrokid
dropcheck album ./my_ep_masters/ --profile distrokid
dropcheck refs add psy-club ~/Music/MyRefs && dropcheck release master.wav --ref-pack psy-club
dropcheck audit --stems ./stems/ --master master.wav --ref-pack psy-club --save-workspace
dropcheck grid 138.0
dropcheck doctor

# From source (development):
git clone https://github.com/burner-of-the-coal/dropcheck.git && cd dropcheck
uv sync --all-extras && uv run dropcheck ui
```

> **Local-only security:** `dropcheck ui` binds strictly to `127.0.0.1` (refusing `0.0.0.0`) and enforces a pure-ASGI localhost `Host` + `Origin` / `Referer` / `Sec-Fetch-Site` allowlist middleware to block cross-origin form POSTs and DNS rebinding attacks. Because the optional advanced fields accept local filesystem paths on your studio machine, always run it locally for single-user use.

## What `dropcheck` Does NOT Do (Known Limits)

- **Never replaces your ears or scores musicality:** Every tool catches objective physical defects (phase cancellation, digital clipping, lossy codec peak overshoot, sub rumble) and removes sighted/loudness bias — your ears always decide what sounds better.
- **Built for 4-on-the-floor electronic music:** Beat-grid tools (Kick+Bass handoff phase, 16-slot groove map) flag low-confidence `non-4/4` / downtempo material rather than forcing a bogus tempo grid.
- **Outro discontinuity floor (`-80 dBFS`):** The track-ending hard-cut detector skips trailing silence below `-80 dBFS` (`1e-4`). A hard cut followed by `-90 dBFS` dither noise will pass cleanly rather than trigger a false FAIL.
- **No cloud uploads or AI genre target curves:** Spectral reference diffs compare strictly against *your own* reference tracks, and prescriptive EQ warnings only engage when you supply `3+` references (1–2 refs display informational observations only).

## Bonus: Pairing With AI DAW Assistants (Verified MCP Server)

`dropcheck` ships an optional stdio MCP server (`dropcheck mcp`) that gives Claude Desktop, Claude Code, Cursor, or Antigravity deterministic, truth-tested acoustic eyes alongside DAW tools like `ableton-mcp` or Producer Pal — with explicit `ear_check_required` guardrails so AI never claims an edit "sounds better" before you verify by ear.

```json
{
  "mcpServers": {
    "dropcheck": {
      "command": "uvx",
      "args": ["--from", "dropcheck[mcp]", "dropcheck", "mcp"]
    }
  }
}
```

*(If running from a local git checkout, use `"command": "uv"`, `"args": ["run", "--directory", "/path/to/dropcheck", "dropcheck", "mcp"]`.)*

Exposed tools: `analyze_kb_phase`, `create_blind_ab`, `reveal_blind_ab`, `quick_master_check`, `audit_mix`, `diff_bounces`, `check_release`, `check_album`, `tempo_grid`.

## Testing

All DSP math, cancellation, localhost security, persistence, and MCP tools are verified against closed-form analytical signals and planted-fault regression tests (zero copyrighted audio in the repository):

```bash
uv run pytest -q
```
