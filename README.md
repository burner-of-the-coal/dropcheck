# dropcheck

**Truth-tested acoustic forensics, offline Local Browser Studio, Blind A/B Listening Room, and Verified MCP Server for electronic music producers.**

100% local, DAW-agnostic, zero cloud uploads, zero paid plugin dependencies. Works on WAV/FLAC/MP3/AIFF bounces from Ableton, FL Studio, Logic, Bitwig, or Reaper.

## Features

- **Kick + Bass Phase Microscope (`dropcheck kb` / Studio Tab 1):** Exact Hann-windowed single-frequency handoff phase (`deg`), `80 ms` handoff sum gain (`dB`), multi-note bassline pitch tracking, zoomed overlaid Kick/Bass/Sum waveform, sub stereo integrity (`20–150 Hz`), and exact DAW nudge offsets (`ms` / `deg`).
- **Per-Stem Mix Forensics (`dropcheck audit` / Studio Tab 2):** Per-stem `20–150 Hz` Parseval sub-leak, **Worst Peak Blame** (exact bar + % share per stem), lag-aligned limiter Peak/RMS GR (exact or auto-estimated gain), 16-band (`1/3-oct`) diff & 5-band × 16-slot beat groove heatmap vs *your own* reference tracks, and bar-boundary seam detection.
- **Bounce Regression Diff (`dropcheck diff` / Studio Snapshots):** Compare bounce `v13` vs `v14` so ear fatigue never breaks phase or headroom you already fixed.
- **Blind A/B Listening Room (`dropcheck ab` / Studio Tab 3):** Shuffled, drop-anchored, strictly pure-linear `-11.5 LUFS` (or `-7.0 LUFS` TP-guarded) listening packs with **gapless synchronized keyboard (`1–9`) Web Audio switching** — then reveals true labels + an **Acoustic DNA diff** of what your ears actually preferred blind.
- **DistroKid / Club Release QC (`dropcheck release`):** Verifies True Peak ceilings (`-1.0 dBTP` DistroKid / `-0.5 dBTP` Club), zero digital clips, mono sub safety, clean outro tail, AND real **AAC 256k + Opus 160k** lossy transcode round-trip peaks via `ffmpeg`.
- **Verified MCP Server (`dropcheck mcp`):** Gives AI DAW assistants (Claude, Gemini, Cursor, `ableton-mcp`, Producer Pal) deterministic, truth-tested acoustic eyes with explicit `ear_check_required` anti-hallucination guardrails.

> **Core philosophy:** Measurements catch physical defects and eliminate loudness/sighted bias—they never replace your ears for musicality. See [docs/physics-cheatsheet.md](docs/physics-cheatsheet.md).

## Install & Quickstart

Requires Python 3.11+ and `ffmpeg` on `PATH` (`brew install ffmpeg` on macOS).

```bash
# Core CLI + Local Browser Studio + MCP Server
uv sync --all-extras

# Launch the 100% local Browser Studio (http://127.0.0.1:8765)
uv run dropcheck ui

# Or use the CLI directly
uv run dropcheck grid 142.0
uv run dropcheck kb kick.wav bass.wav --bpm 142 --key G1
uv run dropcheck audit --stems ./stems/ --master master.wav --bpm 142 --refs ./refs/
uv run dropcheck release master.wav --target distrokid
```

## Pairing With AI DAW Assistants (MCP Server)

Add `dropcheck mcp` to your Claude Desktop, Claude Code, Cursor, or Antigravity MCP config (pairs seamlessly alongside `ableton-mcp`):

```json
{
  "mcpServers": {
    "dropcheck": {
      "command": "uv",
      "args": ["run", "--directory", "/Users/jurgi/dropcheck", "dropcheck", "mcp"]
    }
  }
}
```

Exposed tools: `tempo_grid`, `analyze_kb_phase`, `audit_mix`, `diff_bounces`, `check_release`, `create_blind_ab`, `reveal_blind_ab`.

## Testing

All DSP math, web endpoints, and MCP tools are verified against synthetic closed-form truth signals and planted-fault regression tests (zero copyrighted audio in the repository):

```bash
uv run pytest -q
```
