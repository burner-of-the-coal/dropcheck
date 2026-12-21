"""Closed-form synthetic planted-outlier and edge-case truth tests for EP / Album Consistency Mode."""

from __future__ import annotations

import asyncio
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from dropcheck.cli.main import app
from dropcheck.core.album import OUTLIER_THRESHOLDS, analyze_album
from dropcheck.core.io import DEFAULT_SR, write_pcm24_wav
from dropcheck.mcp.server import build_mcp_server
from _synth import (
    digital_silence,
    inter_sample_over_signal,
    write_corrupt_audio_files,
)

SR = DEFAULT_SR
runner = CliRunner()
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _synth_ep_track(
    *,
    dur_s: float = 2.0,
    sr: int = SR,
    gain_db: float = 0.0,
    sub_amp: float = 0.22,
    mid_amp: float = 0.14,
    hi_amp: float = 0.07,
    sub_antiphase: bool = False,
    pulsed_crest: bool = False,
    hard_limit_thresh: float | None = None,
    phase_offset: float = 0.0,
) -> np.ndarray:
    """Deterministic multi-band stereo track with controllable loudness, crest/PLR, sub share, tilt, and sub polarity."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = np.ones(n, dtype=np.float64)
    ramp = min(int(0.020 * sr), n // 8)
    env[:ramp] = np.linspace(0.0, 1.0, ramp)
    env[-ramp:] = np.linspace(1.0, 0.0, ramp)

    if pulsed_crest:
        # Periodic transient peaks on top of body -> higher peak-to-loudness ratio (PLR)
        beat_phase = (t * 2.0) % 1.0
        pulse = 0.35 + 1.65 * np.exp(-beat_phase / 0.035)
        env = env * pulse

    sub = sub_amp * np.sin(2.0 * math.pi * 60.0 * t + phase_offset)
    mid = mid_amp * np.sin(2.0 * math.pi * 600.0 * t + 0.3 + phase_offset)
    hi_l = hi_amp * np.sin(2.0 * math.pi * 5000.0 * t + 0.7)
    hi_r = hi_amp * np.cos(2.0 * math.pi * 5000.0 * t + 0.7)

    if sub_antiphase:
        left = (sub + mid + hi_l) * env
        right = (-sub + mid + hi_r) * env
    else:
        left = (sub + mid + hi_l) * env
        right = (sub + mid + hi_r) * env

    arr = np.column_stack([left, right]) * (10.0 ** (gain_db / 20.0))
    if hard_limit_thresh is not None:
        arr = np.clip(arr, -hard_limit_thresh, hard_limit_thresh)
    return arr


def _write_cohesive_ep(folder: Path, n_tracks: int = 4, **track_kwargs) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    # Small natural +/- 0.2 dB variations across cohesive EP tracks
    offsets = (-0.2, 0.0, 0.2, -0.1, 0.1)
    for i in range(n_tracks):
        p = folder / f"0{i + 1}_track.wav"
        kw = dict(track_kwargs)
        kw["gain_db"] = kw.get("gain_db", 0.0) + offsets[i % len(offsets)]
        kw["phase_offset"] = 0.25 * i
        write_pcm24_wav(p, _synth_ep_track(**kw), sr=SR)
        paths.append(p)
    return paths


def _extract_mcp_result(raw) -> dict:
    if getattr(raw, "structured_content", None) and isinstance(raw.structured_content, dict):
        return raw.structured_content
    if hasattr(raw, "content"):
        raw = raw.content
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict):
        return raw[1]
    if isinstance(raw, dict):
        return raw
    items = raw[0] if isinstance(raw, tuple) else raw
    for item in items:
        txt = getattr(item, "text", None)
        if txt:
            return json.loads(txt)
    raise AssertionError(f"Could not decode MCP tool result: {raw!r}")


def test_cohesive_4_track_ep_passes_cleanly(tmp_path: Path):
    ep = tmp_path / "cohesive_ep"
    _write_cohesive_ep(ep, n_tracks=4)

    rep = analyze_album(ep, profile="distrokid", check_codecs=False)
    assert rep["passed"] is True
    assert rep["status"] == "PASS"
    assert rep["comparison_mode"] == "album_median"
    assert rep["n_tracks"] == 4
    assert rep["n_valid"] == 4
    assert rep["n_errors"] == 0
    assert rep["n_release_failed"] == 0
    assert rep["n_outliers"] == 0
    assert rep["ear_check_required"] is True
    assert [t["filename"] for t in rep["tracks"]] == [
        "01_track.wav",
        "02_track.wav",
        "03_track.wav",
        "04_track.wav",
    ]
    assert rep["medians"]["sub_mono_tier"] == "clean"

    # CLI exit 0 on clean pass
    r = runner.invoke(app, ["album", str(ep), "--no-codecs"])
    assert r.exit_code == 0, r.output
    assert "PASS" in _ANSI_RE.sub("", r.output)


def test_planted_lufs_outlier_flagged(tmp_path: Path):
    ep = tmp_path / "lufs_ep"
    _write_cohesive_ep(ep, n_tracks=3)
    # Track 4 is -4.5 dB quieter than matched peers (keeps clean TP headroom)
    write_pcm24_wav(ep / "04_quiet_outlier.wav", _synth_ep_track(gain_db=-4.5), sr=SR)

    rep = analyze_album(ep, profile="distrokid", check_codecs=False)
    assert rep["release_qc_passed"] is True
    assert rep["consistency_passed"] is False
    assert rep["passed"] is False
    assert rep["status"] == "OUTLIERS"

    t4 = next(t for t in rep["tracks"] if t["filename"] == "04_quiet_outlier.wav")
    lufs_outs = [o for o in t4["outliers"] if o["metric"] == "lufs_i"]
    assert len(lufs_outs) == 1
    assert lufs_outs[0]["direction"] == "low"
    assert abs(lufs_outs[0]["delta"] - (-4.5)) <= 0.5

    r = runner.invoke(app, ["album", str(ep), "--no-codecs"])
    assert r.exit_code == 1


def test_planted_plr_outlier_flagged(tmp_path: Path):
    ep = tmp_path / "plr_ep"
    # 3 dynamic pulsed tracks (high PLR) + 1 sustained flat track matched in loudness (low PLR)
    for i in range(3):
        write_pcm24_wav(
            ep / f"0{i + 1}_dynamic.wav",
            _synth_ep_track(pulsed_crest=True, gain_db=-2.0, phase_offset=0.2 * i),
            sr=SR,
        )
    # Match approximate LUFS of the pulsed tracks while keeping flat low crest (crushed/limited PLR)
    write_pcm24_wav(
        ep / "04_crushed.wav",
        _synth_ep_track(pulsed_crest=False, gain_db=-4.5),
        sr=SR,
    )

    rep = analyze_album(ep, profile="distrokid", check_codecs=False)
    assert rep["passed"] is False
    t4 = next(t for t in rep["tracks"] if t["filename"] == "04_crushed.wav")
    plr_outs = [o for o in t4["outliers"] if o["metric"] == "plr_db"]
    assert len(plr_outs) == 1
    assert plr_outs[0]["direction"] == "low"
    assert abs(plr_outs[0]["delta"]) >= OUTLIER_THRESHOLDS["plr_db"]


def test_planted_true_peak_defect_flagged(tmp_path: Path):
    ep = tmp_path / "tp_ep"
    _write_cohesive_ep(ep, n_tracks=3)
    # Inter-sample over track: sample peak -0.1 dBFS, 4x True Peak ~+2.9 dBTP (> 0.0 dBTP hard clip)
    iso = inter_sample_over_signal(dur_s=2.0, sr=SR, sample_peak_dbfs=-0.1)
    write_pcm24_wav(ep / "04_iso_clipped.wav", iso, sr=SR)

    rep = analyze_album(ep, profile="distrokid", check_codecs=False)
    assert rep["passed"] is False
    assert rep["release_qc_passed"] is False
    assert rep["status"] == "FAIL"
    assert any(
        d["filename"] == "04_iso_clipped.wav" and d["gate"] == "true_peak_within_ceiling"
        for d in rep["release_defects"]
    )
    t4 = next(t for t in rep["tracks"] if t["filename"] == "04_iso_clipped.wav")
    assert t4["metrics"]["true_peak_dbtp"] > 0.0
    assert any(o["metric"] == "true_peak_dbtp" and o["direction"] == "high" for o in t4["outliers"])

    r = runner.invoke(app, ["album", str(ep), "--no-codecs"])
    assert r.exit_code == 1


def test_planted_sub_share_outlier_flagged(tmp_path: Path):
    ep = tmp_path / "sub_ep"
    _write_cohesive_ep(ep, n_tracks=3)
    # Track 4 has severely missing 20-150 Hz sub relative to full-band energy
    write_pcm24_wav(
        ep / "04_missing_sub.wav",
        _synth_ep_track(sub_amp=0.02, mid_amp=0.24, hi_amp=0.08),
        sr=SR,
    )

    rep = analyze_album(ep, profile="distrokid", check_codecs=False)
    assert rep["passed"] is False
    t4 = next(t for t in rep["tracks"] if t["filename"] == "04_missing_sub.wav")
    sub_outs = [o for o in t4["outliers"] if o["metric"] == "sub_share_db"]
    assert len(sub_outs) == 1
    assert sub_outs[0]["direction"] == "low"
    assert sub_outs[0]["delta"] <= -OUTLIER_THRESHOLDS["sub_share_db"]


def test_planted_hi_minus_low_brightness_outlier_flagged(tmp_path: Path):
    ep = tmp_path / "bright_ep"
    _write_cohesive_ep(ep, n_tracks=3)
    # Track 4 has +10 dB brighter 5 kHz top end vs 60 Hz sub (while staying within headroom)
    write_pcm24_wav(
        ep / "04_harsh_bright.wav",
        _synth_ep_track(sub_amp=0.20, mid_amp=0.12, hi_amp=0.22, gain_db=-1.0),
        sr=SR,
    )

    rep = analyze_album(ep, profile="distrokid", check_codecs=False)
    assert rep["passed"] is False
    t4 = next(t for t in rep["tracks"] if t["filename"] == "04_harsh_bright.wav")
    hi_outs = [o for o in t4["outliers"] if o["metric"] == "hi_minus_low_db"]
    assert len(hi_outs) == 1
    assert hi_outs[0]["direction"] == "high"
    assert hi_outs[0]["delta"] >= OUTLIER_THRESHOLDS["hi_minus_low_db"]


def test_planted_sub_mono_tier_outlier_flagged(tmp_path: Path):
    ep = tmp_path / "sub_mono_ep"
    _write_cohesive_ep(ep, n_tracks=3)
    # Track 4 has anti-phase stereo sub -> mono collapse (`sub_mono_tier == "fail"`)
    write_pcm24_wav(
        ep / "04_antiphase_sub.wav",
        _synth_ep_track(sub_antiphase=True),
        sr=SR,
    )

    rep = analyze_album(ep, profile="distrokid", check_codecs=False)
    assert rep["passed"] is False
    assert rep["release_qc_passed"] is False
    assert rep["status"] == "FAIL"
    t4 = next(t for t in rep["tracks"] if t["filename"] == "04_antiphase_sub.wav")
    assert t4["metrics"]["sub_mono_tier"] == "fail"
    mono_outs = [o for o in t4["outliers"] if o["metric"] == "sub_mono_tier"]
    assert len(mono_outs) == 1
    assert mono_outs[0]["direction"] == "mono_collapse"
    assert mono_outs[0]["album_median"] == "clean"
    assert any(
        d["filename"] == "04_antiphase_sub.wav" and d["gate"] == "sub_mono_safe"
        for d in rep["release_defects"]
    )


def test_edge_cases_empty_missing_profile_single_two_corrupt_silent(tmp_path: Path):
    # 1. Missing folder -> exit 2
    r_missing = runner.invoke(app, ["album", str(tmp_path / "does_not_exist")])
    assert r_missing.exit_code == 2

    # 2. Empty folder (with non-audio cover.jpg only) -> exit 2
    empty = tmp_path / "empty_ep"
    empty.mkdir()
    (empty / "cover.jpg").write_bytes(b"not audio")
    r_empty = runner.invoke(app, ["album", str(empty)])
    assert r_empty.exit_code == 2

    # 3. Single-track folder -> explicit INFO notice, no fabricated outliers, release QC still runs
    single = tmp_path / "single_ep"
    _write_cohesive_ep(single, n_tracks=1)
    rep1 = analyze_album(single, profile="distrokid", check_codecs=False)
    assert rep1["passed"] is True
    assert rep1["comparison_mode"] == "single_track"
    assert rep1["n_outliers"] == 0
    assert any("1 valid track" in n for n in rep1["notices"])
    assert rep1["tracks"][0]["deltas_vs_median"] is None
    r_single = runner.invoke(app, ["album", str(single), "--no-codecs"])
    assert r_single.exit_code == 0
    assert "INFO:" in _ANSI_RE.sub("", r_single.output)

    # 4. --profile club works without --codecs, and --profile club --codecs is rejected with exit 2
    r_club_ok = runner.invoke(app, ["album", str(single), "--profile", "club"])
    assert r_club_ok.exit_code == 0
    r_club_bad = runner.invoke(app, ["album", str(single), "--profile", "club", "--codecs"])
    assert r_club_bad.exit_code == 2

    # 5. Two-track folder -> honest pairwise midpoint notice & symmetric deltas
    pair = tmp_path / "pair_ep"
    pair.mkdir()
    write_pcm24_wav(pair / "01_a.wav", _synth_ep_track(gain_db=0.0), sr=SR)
    write_pcm24_wav(pair / "02_b.wav", _synth_ep_track(gain_db=-5.0), sr=SR)
    rep2 = analyze_album(pair, profile="club")
    assert rep2["comparison_mode"] == "pairwise_two_tracks"
    assert any("midpoint" in n.lower() for n in rep2["notices"])
    d1 = rep2["tracks"][0]["deltas_vs_median"]["lufs_i"]
    d2 = rep2["tracks"][1]["deltas_vs_median"]["lufs_i"]
    assert abs(d1 + d2) <= 0.05

    # 6. Corrupt WAV mixed with valid tracks -> explicit failure, zero silent skip, exit 1
    corrupt_ep = tmp_path / "corrupt_ep"
    _write_cohesive_ep(corrupt_ep, n_tracks=2)
    corrupt_files = write_corrupt_audio_files(corrupt_ep)
    # Keep only one corrupt WAV to verify mixed valid + corrupt reporting
    for k, fp in corrupt_files.items():
        if k != "garbage":
            fp.unlink()
    rep_c = analyze_album(corrupt_ep, profile="club")
    assert rep_c["passed"] is False
    assert rep_c["status"] == "FAIL"
    assert rep_c["n_tracks"] == 3
    assert rep_c["n_valid"] == 2
    assert rep_c["n_errors"] == 1
    assert any(e["filename"] == "corrupt_garbage.wav" for e in rep_c["errors"])
    r_corrupt = runner.invoke(app, ["album", str(corrupt_ep), "--profile", "club"])
    assert r_corrupt.exit_code == 1

    # 7. Digital silence track -> excluded from medians/outliers, all metrics None, explicit defect + strict JSON
    # 7a. 1 real + 1 silent -> single_track mode, unpolluted median, zero false outliers on real track
    sil_1 = tmp_path / "silent_1_plus_1"
    _write_cohesive_ep(sil_1, n_tracks=1)
    write_pcm24_wav(sil_1 / "02_muted_bounce.wav", digital_silence(dur_s=2.0, sr=SR), sr=SR)
    rep_s1 = analyze_album(sil_1, profile="club")
    assert rep_s1["passed"] is False
    assert rep_s1["status"] == "FAIL"
    assert rep_s1["comparison_mode"] == "single_track"
    assert rep_s1["n_measurable"] == 1
    assert rep_s1["n_outliers"] == 0
    real_t1 = next(t for t in rep_s1["tracks"] if t["filename"] == "01_track.wav")
    sil_t1 = next(t for t in rep_s1["tracks"] if t["filename"] == "02_muted_bounce.wav")
    assert real_t1["outliers"] == []
    assert real_t1["deltas_vs_median"] is None
    assert rep_s1["medians"]["lufs_i"] == real_t1["metrics"]["lufs_i"]
    assert rep_s1["medians"]["sub_mono_tier"] == "clean"
    assert sil_t1["silent"] is True
    assert all(v is None for v in sil_t1["metrics"].values())
    assert sil_t1["deltas_vs_median"] is None
    assert sil_t1["outliers"] == []
    assert any(
        d["filename"] == "02_muted_bounce.wav" and d["gate"] == "digital_silence"
        for d in rep_s1["release_defects"]
    )
    json.dumps(rep_s1, allow_nan=False)

    # 7b. 2 real + 1 silent -> pairwise_two_tracks mode, median strictly from the 2 real tracks, zero bogus outliers
    sil_ep = tmp_path / "silent_ep"
    _write_cohesive_ep(sil_ep, n_tracks=2)
    write_pcm24_wav(sil_ep / "03_muted_bounce.wav", digital_silence(dur_s=2.0, sr=SR), sr=SR)
    rep_s = analyze_album(sil_ep, profile="club")
    assert rep_s["passed"] is False
    assert rep_s["status"] == "FAIL"
    assert rep_s["comparison_mode"] == "pairwise_two_tracks"
    assert rep_s["n_measurable"] == 2
    assert rep_s["n_outliers"] == 0
    real_lufs = [
        t["metrics"]["lufs_i"]
        for t in rep_s["tracks"]
        if t["filename"] != "03_muted_bounce.wav"
    ]
    assert abs(rep_s["medians"]["lufs_i"] - float(np.median(real_lufs))) <= 0.01
    sil_t3 = next(t for t in rep_s["tracks"] if t["filename"] == "03_muted_bounce.wav")
    assert all(v is None for v in sil_t3["metrics"].values())
    assert sil_t3["outliers"] == []
    assert any(
        d["filename"] == "03_muted_bounce.wav" and d["gate"] == "digital_silence"
        for d in rep_s["release_defects"]
    )
    # Strict RFC 8259 JSON serialization (allow_nan=False must succeed)
    json.dumps(rep_s, allow_nan=False)


def test_cli_json_stdout_force_color_and_windows_brackets(tmp_path: Path):
    ep = tmp_path / "[EP] Bracket [bold red] [WIP]"
    ep.mkdir()
    write_pcm24_wav(ep / "01 - Track [WIP] [bold].wav", _synth_ep_track(gain_db=0.0), sr=SR)
    write_pcm24_wav(ep / "02 - Track [Final].wav", _synth_ep_track(gain_db=0.1), sr=SR)
    write_pcm24_wav(ep / "03 - Track [Master].wav", _synth_ep_track(gain_db=-0.1), sr=SR)

    # Pure JSON on stdout with `--json -`
    r_json = runner.invoke(app, ["album", str(ep), "--profile", "club", "--json", "-"])
    assert r_json.exit_code == 0, r_json.output
    parsed = json.loads(r_json.stdout)
    assert parsed["mode"] == "album"
    assert parsed["passed"] is True
    assert parsed["ear_check_required"] is True
    assert parsed["n_tracks"] == 3
    assert parsed["tracks"][0]["filename"] == "01 - Track [WIP] [bold].wav"

    # FORCE_COLOR=1 Rich rendering with literal brackets & markup-like tokens in folder and track names
    r_color = runner.invoke(
        app,
        ["album", str(ep), "--profile", "club"],
        env={"FORCE_COLOR": "1", "COLUMNS": "180"},
    )
    assert r_color.exit_code == 0, r_color.output
    plain = _ANSI_RE.sub("", r_color.output)
    assert "[EP] Bracket [bold red] [WIP]" in plain
    # Table cells may wrap across lines at 80 cols; normalize whitespace to verify literal brackets survived unparsed
    plain_norm = " ".join(plain.split())
    assert "[WIP]" in plain_norm and "[bold]" in plain_norm


def test_mcp_check_album_tool(tmp_path: Path):
    ep = tmp_path / "mcp_ep"
    _write_cohesive_ep(ep, n_tracks=3)
    write_pcm24_wav(ep / "04_loud_outlier.wav", _synth_ep_track(gain_db=-4.0), sr=SR)

    server = build_mcp_server()

    async def _run():
        tools = await server.list_tools()
        names = {t.name for t in tools}
        assert "check_album" in names

        res = _extract_mcp_result(
            await server.call_tool(
                "check_album",
                {"folder": str(ep), "profile": "distrokid", "check_codecs": False},
            )
        )
        assert res["verified_truth_tested"] is True
        assert res["ear_check_required"] is True
        assert res["mode"] == "album"
        assert res["n_tracks"] == 4
        assert res["medians"]["lufs_i"] is not None
        assert any(
            o["filename"] == "04_loud_outlier.wav" and o["metric"] == "lufs_i"
            for o in res["outliers"]
        )

    asyncio.run(_run())
