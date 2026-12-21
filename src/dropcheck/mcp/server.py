"""Verified MCP server giving AI DAW assistants (Claude, Gemini, Cursor, ableton-mcp) truth-tested acoustic eyes.

Supports both `mcp >= 2.0` (`MCPServer`) and `mcp >= 1.0, < 2.0` (`FastMCP`).
Every tool response carries explicit provenance (`verified_truth_tested: True`, `ear_check_required: True`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from dropcheck import __version__
from dropcheck.core.album import analyze_album
from dropcheck.core.beatgrid import tempo_grid_ms
from dropcheck.core.blind_ab import create_blind_session, reveal_blind_session
from dropcheck.core.diff import diff_audits
from dropcheck.core.master_qc import check_release_readiness
from dropcheck.core.pipeline import AUDIO_EXTS, run_kb_check, run_mix_audit, run_quick_master_check

_MCP_INSTRUCTIONS = (
    "dropcheck provides truth-tested physical audio measurements for electronic music mixing and mastering. "
    "Always quote exact measured numbers, units, and prescriptions returned by these tools. "
    "NEVER claim a mix edit 'sounds better' before the human producer verifies it by ear (ideally via create_blind_ab)."
)
_AI_GUIDANCE = (
    "Quote verified numbers only; measurements detect physical defects, not musicality. "
    "Do not claim an edit sounds better before the producer performs a blind ear check."
)


def _stamp(payload: dict) -> dict:
    out = dict(payload)
    out["verified_truth_tested"] = True
    out["ear_check_required"] = True
    out["ai_guidance"] = _AI_GUIDANCE
    return out


def _make_server():
    try:
        from mcp.server.mcpserver import MCPServer
        return MCPServer("dropcheck", version=__version__, instructions=_MCP_INSTRUCTIONS)
    except ImportError:
        from mcp.server.fastmcp import FastMCP  # type: ignore
        return FastMCP("dropcheck", instructions=_MCP_INSTRUCTIONS)


def build_mcp_server():
    """Construct and return the configured dropcheck MCP server instance."""
    mcp = _make_server()

    @mcp.tool()
    def tempo_grid(bpm: float) -> dict:
        """Compute exact tempo-locked pre-delay, delay tap times (ms), and reverb RT60 targets (s) for a BPM."""
        return _stamp(tempo_grid_ms(bpm))

    @mcp.tool()
    def quick_master_check(
        master_path: str,
        target: str = "distrokid",
        bpm: Optional[float] = None,
        refs_dir: Optional[str] = None,
        check_codecs: bool = True,
    ) -> dict:
        """Stereo-first single-file QC: Streaming/Club engineering guidelines (AAC 256k + Ogg Vorbis 160k + Opus 160k round-trip), streaming turn-down, 20-100 Hz mono sub safety, discontinuity outro check, 16-band tonal balance, optional ref diff, and plain-English fixes."""
        res = run_quick_master_check(
            master_path=Path(master_path).expanduser(),
            target=target,
            bpm=bpm,
            refs_dir=Path(refs_dir).expanduser() if refs_dir else None,
            check_codecs=check_codecs,
        )
        return _stamp(res)

    @mcp.tool()
    def analyze_kb_phase(
        kick_path: str,
        bass_path: str,
        bpm: Optional[float] = None,
        key: Optional[str] = None,
        bass_style: str = "rolling_16th",
        drop_bar: Optional[int] = None,
        drop_bars: int = 8,
        refs_dir: Optional[str] = None,
    ) -> dict:
        """Measure Kick+Bass handoff phase (deg), 80 ms sum gain (dB), multi-note bass phase, sub stereo, and exact DAW nudge/phase fix. Supports rolling_16th, offbeat_8th, and sustained_sub."""
        res = run_kb_check(
            kick_path=Path(kick_path).expanduser(),
            bass_path=Path(bass_path).expanduser(),
            bpm=bpm,
            key=key,
            bass_style=bass_style,
            drop_bar=drop_bar,
            drop_bars=drop_bars,
            refs_dir=Path(refs_dir).expanduser() if refs_dir else None,
            include_waveform=False,
        )
        return _stamp(res)

    @mcp.tool()
    def audit_mix(
        bpm: Optional[float] = None,
        stems_dir: Optional[str] = None,
        master_path: Optional[str] = None,
        premaster_path: Optional[str] = None,
        role_overrides: Optional[dict[str, str]] = None,
        bass_style: str = "rolling_16th",
        key: Optional[str] = None,
        drop_bar: Optional[int] = None,
        drop_bars: int = 8,
        refs_dir: Optional[str] = None,
        profile: str = "club",
        limiter_gain_db: Optional[float] = None,
        limiter_ceiling_db: float = 0.0,
    ) -> dict:
        """Run full mix forensics: K+B handoff phase, per-stem sub-leak & clipping, peak-blame attribution, lag-aligned limiter GR, 16-band ref diff, seams, and ranked DAW fix prescriptions."""
        res = run_mix_audit(
            bpm=bpm,
            stems_dir=Path(stems_dir).expanduser() if stems_dir else None,
            master_path=Path(master_path).expanduser() if master_path else None,
            premaster_path=Path(premaster_path).expanduser() if premaster_path else None,
            role_overrides=role_overrides,
            bass_style=bass_style,
            key=key,
            drop_bar=drop_bar,
            drop_bars=drop_bars,
            refs_dir=Path(refs_dir).expanduser() if refs_dir else None,
            profile=profile,
            limiter_gain_db=limiter_gain_db,
            limiter_ceiling_db=limiter_ceiling_db,
        )
        return _stamp(res)

    @mcp.tool()
    def diff_bounces(old_report_path: str, new_report_path: str) -> dict:
        """Compare two saved audit JSON reports (e.g. bounce v13 vs v14) and flag every improved or regressed metric."""
        d_old = json.loads(Path(old_report_path).expanduser().read_text())
        d_new = json.loads(Path(new_report_path).expanduser().read_text())
        return _stamp(diff_audits(d_old, d_new))

    @mcp.tool()
    def check_release(
        master_path: str,
        target: str = "distrokid",
        check_codecs: bool = True,
    ) -> dict:
        """Verify master against Streaming (-1.0 dBTP engineering guideline + AAC 256k / Ogg Vorbis 160k / Opus 160k round-trip clip check) or Club (-0.5 dBTP lossless guideline)."""
        res = check_release_readiness(
            Path(master_path).expanduser(),
            target=target,
            check_codecs=check_codecs,
        )
        return _stamp(res)

    @mcp.tool()
    def check_album(
        folder: str,
        profile: str = "distrokid",
        check_codecs: Optional[bool] = None,
    ) -> dict:
        """Check EP / album mastering consistency strictly against the album's own median (LUFS, PLR, True Peak, 20-150 Hz sub share, hi-low brightness tilt, 20-100 Hz sub-mono tier) plus per-track release QC."""
        res = analyze_album(
            Path(folder).expanduser(),
            profile=profile,
            check_codecs=check_codecs,
        )
        return _stamp(res)

    @mcp.tool()
    def create_blind_ab(
        track_paths: list[str],
        out_dir: str,
        bpm: Optional[float] = None,
        mode: str = "linear115",
        clip_bars: int = 8,
        seed: Optional[int] = None,
    ) -> dict:
        """Create a shuffled, drop-anchored, pure-linear loudness-matched blind A/B folder + scan WAV (zero spoilers returned). Omit bpm to auto-detect tempo per track."""
        tracks: list[tuple[str, Path, float | None]] = []
        for raw in track_paths:
            p = Path(raw).expanduser()
            if p.is_dir():
                for fp in sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() in AUDIO_EXTS):
                    tracks.append((fp.stem, fp, bpm))
            elif p.is_file():
                tracks.append((p.stem, p, bpm))
        res = create_blind_session(
            tracks, out_dir=Path(out_dir).expanduser(), mode=mode, clip_bars=clip_bars, seed=seed
        )
        return _stamp(res)

    @mcp.tool()
    def reveal_blind_ab(session_dir: str, verdicts_path: Optional[str] = None) -> dict:
        """Reveal a blind A/B session's spoiler key and compute Acoustic DNA deltas between blind winners and vetoed clips."""
        res = reveal_blind_session(
            Path(session_dir).expanduser(),
            verdicts_path=Path(verdicts_path).expanduser() if verdicts_path else None,
        )
        return _stamp(res)

    return mcp


def run_stdio_server() -> None:
    """Start the dropcheck MCP server on stdio transport."""
    server = build_mcp_server()
    server.run(transport="stdio")
