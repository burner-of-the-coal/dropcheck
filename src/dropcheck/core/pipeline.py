"""High-level orchestration pipeline shared by CLI, future Web Studio, and MCP server."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dropcheck import __version__
from dropcheck.core.beatgrid import (
    bar_sample,
    bars_length_samples,
    find_active_drop_window,
    note_to_hz,
)
from dropcheck.core.groove import compare_to_references, measure_drop_telemetry
from dropcheck.core.io import DEFAULT_SR, ebur128, load_audio
from dropcheck.core.master_qc import detect_boundary_seams, measure_limiter_gr
from dropcheck.core.phase import analyze_kb_phase, extract_handoff_waveform
from dropcheck.core.prescriptions import generate_prescriptions
from dropcheck.core.stems import analyze_stems, classify_stem_role

AUDIO_EXTS = {".wav", ".flac", ".aif", ".aiff", ".mp3", ".m4a", ".ogg", ".opus"}


def _list_audio_files(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in AUDIO_EXTS
    )


def run_kb_check(
    kick_path: str | Path,
    bass_path: str | Path,
    bpm: float,
    key: str | None = None,
    drop_bar: int | None = None,
    drop_bars: int = 8,
    refs_dir: str | Path | None = None,
    track_per_beat_f0: bool = True,
    include_waveform: bool = False,
    sr: int = DEFAULT_SR,
) -> dict:
    """Run focused Kick + Bass phase handoff, sub-stereo, groove, and optional reference check."""
    f0_hz = note_to_hz(key) if key else None
    dur_s = drop_bars * 4.0 * 60.0 / float(bpm)
    start_s = ((drop_bar - 1) * 4.0 * 60.0 / float(bpm)) if drop_bar is not None else None

    k_lr = load_audio(kick_path, sr=sr, start_s=start_s, dur_s=dur_s if start_s is not None else None)
    b_lr = load_audio(bass_path, sr=sr, start_s=start_s, dur_s=dur_s if start_s is not None else None)
    n = min(len(k_lr), len(b_lr))
    k_lr, b_lr = k_lr[:n], b_lr[:n]

    # If user gave full multi-minute stems without --drop-bar, focus automatically on loudest drop window
    win_info: dict = {"mode": "full_clip", "start_s": round(start_s or 0.0, 3), "dur_s": round(n / float(sr), 3)}
    if start_s is None and n > bars_length_samples(drop_bars + 4, bpm=bpm, sr=sr):
        s0, s1, lv = find_active_drop_window(k_lr + b_lr, bpm=bpm, sr=sr, n_bars=drop_bars)
        k_lr, b_lr = k_lr[s0:s1], b_lr[s0:s1]
        win_info = {
            "mode": "auto_active_drop",
            "start_s": round(s0 / float(sr), 3),
            "dur_s": round((s1 - s0) / float(sr), 3),
            "window_lufs": lv,
        }

    phase = analyze_kb_phase(
        k_lr, b_lr, bpm=bpm, sr=sr, f0_hz=f0_hz, track_per_beat_f0=track_per_beat_f0
    )
    kb_sum = k_lr + b_lr
    telem = measure_drop_telemetry(kb_sum, bpm=bpm, sr=sr, aligned_beat0=False)

    ref_cmp: dict = {}
    if refs_dir is not None:
        ref_telem = _analyze_ref_pool(Path(refs_dir), default_bpm=bpm, clip_bars=drop_bars, sr=sr)
        ref_cmp = compare_to_references(telem, ref_telem)

    report = {
        "dropcheck_version": __version__,
        "mode": "kb",
        "kick": str(kick_path),
        "bass": str(bass_path),
        "window": win_info,
        "phase": phase.to_dict(),
        "drop_telemetry": telem,
        "ref_comparison": ref_cmp,
        "ear_check_required": True,
    }
    if include_waveform:
        report["waveform"] = extract_handoff_waveform(k_lr, b_lr, bpm=bpm, sr=sr)
    report["prescriptions"] = generate_prescriptions(report)
    return report


def _analyze_ref_pool(
    refs_dir: Path,
    default_bpm: float,
    clip_bars: int = 8,
    sr: int = DEFAULT_SR,
) -> dict[str, dict]:
    """Load and analyze active drops from a reference folder (optional `bpms.json` per-file BPM overrides)."""
    bpm_map: dict[str, float] = {}
    bpms_file = refs_dir / "bpms.json"
    if bpms_file.exists():
        bpm_map = {str(k): float(v) for k, v in json.loads(bpms_file.read_text()).items()}
    out: dict[str, dict] = {}
    for p in _list_audio_files(refs_dir):
        r_bpm = bpm_map.get(p.name, bpm_map.get(p.stem, default_bpm))
        raw = load_audio(p, sr=sr)
        if len(raw) < int(0.5 * sr):
            continue
        if len(raw) > bars_length_samples(clip_bars + 2, bpm=r_bpm, sr=sr):
            s0, s1, _ = find_active_drop_window(raw, bpm=r_bpm, sr=sr, n_bars=clip_bars)
            seg = raw[s0:s1]
        else:
            seg = raw
        out[p.stem] = measure_drop_telemetry(seg, bpm=r_bpm, sr=sr, aligned_beat0=False)
    return out


def run_mix_audit(
    bpm: float,
    stems_dir: str | Path | None = None,
    master_path: str | Path | None = None,
    premaster_path: str | Path | None = None,
    kick_name: str | None = None,
    bass_name: str | None = None,
    key: str | None = None,
    drop_bar: int | None = None,
    drop_bars: int = 8,
    refs_dir: str | Path | None = None,
    profile: str = "club",
    limiter_gain_db: float | None = None,
    limiter_ceiling_db: float = 0.0,
    sr: int = DEFAULT_SR,
) -> dict:
    """Run full mix forensics across stems, master, optional premaster, and optional reference folder."""
    if stems_dir is None and master_path is None:
        raise ValueError("Provide at least --stems or --master")

    f0_hz = note_to_hz(key) if key else None
    master_ebu = ebur128(master_path).to_dict() if master_path is not None else None

    # Determine active analysis window (start_s, dur_s) before decoding giant 8-minute stems
    dur_s = drop_bars * 4.0 * 60.0 / float(bpm)
    start_s: float | None = ((drop_bar - 1) * 4.0 * 60.0 / float(bpm)) if drop_bar is not None else None
    window_meta: dict = {"mode": "explicit_bar" if drop_bar is not None else "auto", "drop_bars": drop_bars}

    master_full: np.ndarray | None = None
    if master_path is not None and start_s is None:
        master_full = load_audio(master_path, sr=sr)
        if len(master_full) > bars_length_samples(drop_bars + 4, bpm=bpm, sr=sr):
            s0, s1, lv = find_active_drop_window(master_full, bpm=bpm, sr=sr, n_bars=drop_bars)
            start_s = s0 / float(sr)
            dur_s = (s1 - s0) / float(sr)
            window_meta.update({"mode": "auto_active_drop", "window_lufs": lv})
        else:
            start_s = 0.0
            dur_s = len(master_full) / float(sr)
            window_meta["mode"] = "full_clip"

    stems_map: dict[str, np.ndarray] = {}
    if stems_dir is not None:
        sdir = Path(stems_dir)
        files = _list_audio_files(sdir)
        if not files:
            raise FileNotFoundError(f"No audio stems found in {sdir}")
        for fp in files:
            stems_map[fp.stem] = load_audio(
                fp, sr=sr,
                start_s=start_s if start_s is not None else None,
                dur_s=dur_s if start_s is not None else None,
            )
        # If no master was provided and stems are long, auto-slice active drop window now
        n0 = min(len(v) for v in stems_map.values())
        if start_s is None and n0 > bars_length_samples(drop_bars + 4, bpm=bpm, sr=sr):
            summed = np.zeros((n0, 2), dtype=np.float64)
            for v in stems_map.values():
                summed += v[:n0]
            s0, s1, lv = find_active_drop_window(summed, bpm=bpm, sr=sr, n_bars=drop_bars)
            stems_map = {k: v[s0:s1] for k, v in stems_map.items()}
            start_s = s0 / float(sr)
            dur_s = (s1 - s0) / float(sr)
            window_meta.update({"mode": "auto_active_drop", "window_lufs": lv})

    master_win: np.ndarray | None = None
    if master_path is not None:
        if master_full is not None and start_s is not None:
            s0 = int(round(start_s * sr))
            s1 = min(len(master_full), s0 + int(round(dur_s * sr)))
            master_win = master_full[s0:s1]
        else:
            master_win = load_audio(master_path, sr=sr, start_s=start_s, dur_s=dur_s)

    premaster_win: np.ndarray | None = None
    if premaster_path is not None:
        premaster_win = load_audio(premaster_path, sr=sr, start_s=start_s, dur_s=dur_s)
    elif stems_map:
        n_s = min(len(v) for v in stems_map.values())
        premaster_win = np.zeros((n_s, 2), dtype=np.float64)
        for v in stems_map.values():
            premaster_win += v[:n_s]

    window_meta["start_s"] = round(start_s or 0.0, 3)
    window_meta["dur_s"] = round(dur_s, 3)
    if drop_bar is not None:
        window_meta["drop_bar"] = drop_bar

    stems_report: dict | None = None
    phase_report: dict | None = None
    if stems_map:
        explicit_pre = load_audio(premaster_path, sr=sr, start_s=start_s, dur_s=dur_s) if premaster_path else None
        stems_report = analyze_stems(
            stems_map, sr=sr, bpm=bpm, kick_name=kick_name, bass_name=bass_name, premaster_lr=explicit_pre
        )
        # Adjust peak_blame bar offsets if we sliced from drop_bar > 1
        if drop_bar is not None and drop_bar > 1:
            for pb in stems_report.get("peak_blame", []):
                if "bar" in pb:
                    pb["bar"] = round(pb["bar"] + (drop_bar - 1), 3)
                pb["time_s"] = round(pb["time_s"] + (start_s or 0.0), 3)

        k_keys = stems_report["kick_stems"]
        b_keys = stems_report["bass_stems"]
        if k_keys and b_keys:
            n_kb = min(*(len(stems_map[k]) for k in k_keys + b_keys))
            k_sum = sum((stems_map[k][:n_kb] for k in k_keys), np.zeros((n_kb, 2), dtype=np.float64))
            b_sum = sum((stems_map[k][:n_kb] for k in b_keys), np.zeros((n_kb, 2), dtype=np.float64))
            phase_report = analyze_kb_phase(k_sum, b_sum, bpm=bpm, sr=sr, f0_hz=f0_hz).to_dict()

    limiter_report: dict | None = None
    if premaster_win is not None and master_win is not None:
        limiter_report = measure_limiter_gr(
            premaster_win, master_win,
            gain_applied_db=limiter_gain_db,
            output_ceiling_db=limiter_ceiling_db,
            sr=sr,
        )

    eval_buf = master_win if master_win is not None else premaster_win
    assert eval_buf is not None
    telem = measure_drop_telemetry(eval_buf, bpm=bpm, sr=sr, aligned_beat0=(drop_bar is not None))

    seams_buf = master_full if master_full is not None else eval_buf
    n_bars_seams = max(2, int(len(seams_buf) // max(bar_sample(2, bpm=bpm, sr=sr), 1)))
    seams_report = detect_boundary_seams(seams_buf, n_bars=n_bars_seams, bpm=bpm, sr=sr)

    ref_cmp: dict = {}
    if refs_dir is not None:
        ref_telem = _analyze_ref_pool(Path(refs_dir), default_bpm=bpm, clip_bars=drop_bars, sr=sr)
        ref_cmp = compare_to_references(telem, ref_telem)

    report = {
        "dropcheck_version": __version__,
        "mode": "audit",
        "profile": profile,
        "bpm": bpm,
        "master": str(master_path) if master_path else None,
        "stems_dir": str(stems_dir) if stems_dir else None,
        "window": window_meta,
        "master_ebur128": master_ebu,
        "phase": phase_report,
        "stems": stems_report,
        "limiter_gr": limiter_report,
        "drop_telemetry": telem,
        "ref_comparison": ref_cmp,
        "seams": seams_report,
        "ear_check_required": True,
    }
    report["prescriptions"] = generate_prescriptions(report)
    return report
