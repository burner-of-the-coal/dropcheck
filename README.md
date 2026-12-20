# dropcheck

**Truth-tested acoustic forensics, pure-linear blind A/B studio, and release QC for electronic music producers.**

100% local, DAW-agnostic, zero cloud uploads, zero paid plugin dependencies. Works on WAV/FLAC bounces from Ableton, FL Studio, Logic, Bitwig, or Reaper.

## Why dropcheck?

- **Kick + Bass Phase Microscope (`dropcheck kb`)**: Replaces eyeballing oscilloscopes with exact Hann-windowed single-frequency handoff phase (`deg`), `80 ms` handoff sum gain (`dB`), multi-note bassline pitch tracking, sub stereo integrity (`20–150 Hz`), and exact DAW nudge offsets (`ms` / `deg`).
- **Per-Stem Mix Forensics (`dropcheck audit`)**: Tells you *which* stem leaks sub (`20–150 Hz` Parseval DFT), *which* stems collide at your worst limiter peaks (`Peak Blame`), lag-aligned limiter Peak/RMS GR, 16-slot beat groove & `1/3-oct` diff against *your own* reference tracks, and bar-boundary seam detection.
- **Bounce Regression Diff (`dropcheck diff`)**: Compare `v13.json` vs `v14.json` so ear fatigue never silently breaks phase or headroom you already fixed.
- **Blind A/B Studio (`dropcheck ab`)**: Generates shuffled, beat-aligned, strictly pure-linear `-11.5 LUFS` (or `-7.0 LUFS` TP-guarded) listening packs—then reveals the key alongside an **Acoustic DNA diff** of what your ears actually preferred blind.
- **DistroKid / Club Release QC (`dropcheck release`)**: Verifies True Peak ceilings (`-1.0 dBTP` DistroKid / `-0.5 dBTP` club), clipped samples, mono sub safety, outro silence, AND real **AAC 256k / Opus 160k** lossy transcode peak safety via `ffmpeg`.

> **Core philosophy:** Measurements catch physical defects and eliminate loudness/sighted bias—they never replace your ears for musicality.

## Quickstart

Requires Python 3.11+ and `ffmpeg` on PATH (`brew install ffmpeg` on macOS).

```bash
uv sync --extra dev
uv run dropcheck grid 142.0
uv run dropcheck kb kick.wav bass.wav --bpm 142 --key G1
uv run dropcheck audit --stems ./stems/ --master master.wav --bpm 142 --refs ./refs/
uv run dropcheck release master.wav --target distrokid
```

## Testing

All DSP metrics are verified against closed-form synthetic truth signals and planted-fault regression tests (zero copyrighted audio in the repository):

```bash
uv run pytest -q
```
