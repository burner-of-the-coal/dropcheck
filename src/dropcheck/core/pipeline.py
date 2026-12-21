"""High-level orchestration pipeline shared by CLI, Web Studio, and Verified MCP server."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from dropcheck import __version__
from dropcheck.core.beatgrid import (
    bar_sample,
    bars_length_samples,
    estimate_bpm,
    estimate_bpm_with_confidence,
    find_active_drop_window,
    note_to_hz,
)
from dropcheck.core.groove import compare_to_references, measure_drop_telemetry
from dropcheck.core.io import DEFAULT_SR, ebur128, load_audio
from dropcheck.core.master_qc import (
    STREAMING_CODECS,
    apply_codec_results,
    check_release_readiness,
    detect_boundary_seams,
    encoder_choices_from_used,
    measure_limiter_gr,
    run_streaming_codec_checks,
)
from dropcheck.core.phase import (
    analyze_kb_phase,
    extract_handoff_waveform,
    render_kb_preview_buffers,
    resolve_handoff_frac,
)
from dropcheck.core.prescriptions import generate_prescriptions
from dropcheck.core.stems import analyze_stems, classify_stem_role

AUDIO_EXTS = {".wav", ".flac", ".aif", ".aiff", ".mp3", ".m4a", ".ogg", ".opus"}
ProgressCb = Callable[[int, str], None]


def _step(cb: ProgressCb | None, pct: int, msg: str) -> None:
    if cb is not None:
        cb(pct, msg)


def _list_audio_files(folder: Path, exclude_paths: set[Path] | None = None) -> list[Path]:
    excl = {p.resolve() for p in (exclude_paths or set())}
    out: list[Path] = []
    for p in sorted(folder.iterdir()):
        if not (p.is_file() and not p.name.startswith(".") and p.suffix.lower() in AUDIO_EXTS):
            continue
        if excl and p.resolve() in excl:
            continue
        out.append(p)
    return out


def _summarize_tonal_zones(spec16: dict[str, float]) -> list[dict]:
    """Summarize the 16-band Parseval spectrum into 6 plain-English frequency zones (zero invented targets)."""
    zones = [
        ("Deep Sub", "25–45 Hz", ("25-36", "36-45")),
        ("Sub & Bass", "45–150 Hz", ("45-55", "55-68", "68-88", "88-115", "115-150")),
        ("Low-Mid / Mud", "150–450 Hz", ("150-210", "210-300", "300-450")),
        ("Mids / Body", "450–1.8k Hz", ("450-700", "700-1100", "1100-1800")),
        ("Presence / Bite", "1.8–6k Hz", ("1800-3200", "3200-6000")),
        ("Air / Sparkle", "6–14k Hz", ("6000-14000",)),
    ]
    out: list[dict] = []
    for label, rng, keys in zones:
        vals = [spec16[k] for k in keys if k in spec16]
        if vals:
            lin = sum(10.0 ** (v / 10.0) for v in vals) / len(vals)
            db = round(10.0 * float(np.log10(max(lin, 1e-12))), 1)
            out.append({"zone": label, "range": rng, "level_db": db})
    return out


def run_kb_check(
    kick_path: str | Path,
    bass_path: str | Path,
    bpm: float | None = None,
    key: str | None = None,
    drop_bar: int | None = None,
    drop_bars: int = 8,
    refs_dir: str | Path | None = None,
    ref_paths: list[Path] | None = None,
    bass_style: str = "rolling_16th",
    handoff_frac: float | None = None,
    track_per_beat_f0: bool = True,
    include_waveform: bool = False,
    include_preview_buffers: bool = False,
    sr: int = DEFAULT_SR,
    progress_cb: ProgressCb | None = None,
) -> dict:
    """Run focused Kick + Bass phase handoff, sub-stereo, groove, and optional reference check."""
    style_name, eff_frac = resolve_handoff_frac(bass_style=bass_style, handoff_frac=handoff_frac)
    f0_hz = note_to_hz(key) if key else None
    bpm_detected = False
    bpm_conf = 1.0

    _step(progress_cb, 15, "Decoding Kick & Bass audio...")
    if bpm is not None and drop_bar is not None:
        dur_s = drop_bars * 4.0 * 60.0 / float(bpm)
        start_s: float | None = (drop_bar - 1) * 4.0 * 60.0 / float(bpm)
        k_lr = load_audio(kick_path, sr=sr, start_s=start_s, dur_s=dur_s)
        b_lr = load_audio(bass_path, sr=sr, start_s=start_s, dur_s=dur_s)
    else:
        start_s = None
        k_lr = load_audio(kick_path, sr=sr)
        b_lr = load_audio(bass_path, sr=sr)
        if bpm is None:
            _step(progress_cb, 30, "Detecting tempo from Kick stem...")
            est_bpm, est_conf = estimate_bpm_with_confidence(k_lr, sr=sr)
            if est_bpm is None:
                n_kb_est = min(len(k_lr), len(b_lr))
                est_bpm, est_conf = estimate_bpm_with_confidence(k_lr[:n_kb_est] + b_lr[:n_kb_est], sr=sr)
            bpm = est_bpm or 138.0
            bpm_conf = est_conf
            bpm_detected = True
        if drop_bar is not None:
            s0 = bar_sample(drop_bar, bpm=bpm, sr=sr)
            s1 = s0 + bars_length_samples(drop_bars, bpm=bpm, sr=sr)
            start_s = s0 / float(sr)
            k_lr = k_lr[s0:min(len(k_lr), s1)]
            b_lr = b_lr[s0:min(len(b_lr), s1)]

    n = min(len(k_lr), len(b_lr))
    k_lr, b_lr = k_lr[:n], b_lr[:n]

    win_info: dict = {"mode": "full_clip", "start_s": round(start_s or 0.0, 3), "dur_s": round(n / float(sr), 3)}
    if drop_bar is not None:
        win_info = {
            "mode": "explicit_bar",
            "drop_bar": int(drop_bar),
            "drop_bars": int(drop_bars),
            "start_s": round(start_s or 0.0, 3),
            "dur_s": round(n / float(sr), 3),
        }
    if start_s is None and n > bars_length_samples(drop_bars + 4, bpm=bpm, sr=sr):
        _step(progress_cb, 42, "Locating loudest drop window...")
        s0, s1, lv = find_active_drop_window(k_lr + b_lr, bpm=bpm, sr=sr, n_bars=drop_bars)
        k_lr, b_lr = k_lr[s0:s1], b_lr[s0:s1]
        win_info = {
            "mode": "auto_active_drop",
            "start_s": round(s0 / float(sr), 3),
            "dur_s": round((s1 - s0) / float(sr), 3),
            "window_lufs": lv,
        }

    _step(progress_cb, 58, "Measuring kick-to-bass handoff phase & multi-note tracking...")
    phase = analyze_kb_phase(
        k_lr, b_lr, bpm=bpm, sr=sr, f0_hz=f0_hz,
        track_per_beat_f0=track_per_beat_f0,
        bass_style=style_name, handoff_frac=eff_frac,
    )
    kb_sum = k_lr + b_lr
    telem = measure_drop_telemetry(kb_sum, bpm=bpm, sr=sr, aligned_beat0=False)

    ref_cmp: dict = {}
    if refs_dir is not None or ref_paths:
        _step(progress_cb, 74, "Comparing against your reference tracks...")
        ref_telem = _analyze_ref_pool(
            Path(refs_dir) if refs_dir is not None else None,
            default_bpm=bpm, clip_bars=drop_bars, sr=sr, extra_paths=ref_paths,
        )
        ref_cmp = compare_to_references(telem, ref_telem)

    report = {
        "dropcheck_version": __version__,
        "mode": "kb",
        "bpm": round(float(bpm), 2),
        "bpm_detected": bpm_detected,
        "bpm_confidence": bpm_conf,
        "bpm_confident": bool((not bpm_detected) or bpm_conf >= 0.25),
        "bass_style": style_name,
        "handoff_frac": eff_frac,
        "kick": str(kick_path),
        "bass": str(bass_path),
        "window": win_info,
        "phase": phase.to_dict(),
        "drop_telemetry": telem,
        "ref_comparison": ref_cmp,
        "ear_check_required": True,
    }
    if include_waveform:
        _step(progress_cb, 82, "Extracting zoomed primary-pitch handoff waveform...")
        report["waveform"] = extract_handoff_waveform(
            k_lr, b_lr, bpm=bpm, sr=sr, handoff_frac=eff_frac, primary_f0_hz=phase.primary_f0_hz,
        )
    if include_preview_buffers:
        _step(progress_cb, 90, "Rendering Original vs. Phase-Fixed audio loop preview...")
        report["_preview_buffers"] = render_kb_preview_buffers(
            k_lr, b_lr, bpm=bpm, fix_nudge_ms=phase.fix_nudge_ms, sr=sr, n_bars=2
        )
    report["prescriptions"] = generate_prescriptions(report)
    _step(progress_cb, 100, "Complete.")
    return report


def _analyze_ref_pool(
    refs_dir: Path | None,
    default_bpm: float,
    clip_bars: int = 8,
    sr: int = DEFAULT_SR,
    extra_paths: list[Path] | None = None,
    auto_bpm_refs: bool = True,
    progress_cb: ProgressCb | None = None,
    pct_range: tuple[int, int] = (75, 95),
) -> dict[str, dict]:
    """Load and analyze active drops from a reference folder and/or explicit files (per-ref BPM aware)."""
    bpm_map: dict[str, float] = {}
    paths: list[Path] = []
    if refs_dir is not None and refs_dir.exists():
        bpms_file = refs_dir / "bpms.json"
        if bpms_file.exists():
            bpm_map = {str(k): float(v) for k, v in json.loads(bpms_file.read_text()).items()}
        paths.extend(_list_audio_files(refs_dir))
    if extra_paths:
        paths.extend(p for p in extra_paths if p.exists() and p.is_file())

    out: dict[str, dict] = {}
    total = len(paths)
    p0, p1 = pct_range
    for i, p in enumerate(paths):
        if progress_cb and total > 0:
            pct = p0 + int((p1 - p0) * (i / total))
            progress_cb(pct, f"Analyzing reference track {i + 1}/{total}: {p.name}...")
        raw = load_audio(p, sr=sr)
        if len(raw) < int(0.5 * sr):
            continue
        if p.name in bpm_map or p.stem in bpm_map:
            r_bpm = bpm_map.get(p.name, bpm_map.get(p.stem, default_bpm))
        elif auto_bpm_refs:
            r_bpm = estimate_bpm(raw, sr=sr) or default_bpm
        else:
            r_bpm = default_bpm
        if len(raw) > bars_length_samples(clip_bars + 2, bpm=r_bpm, sr=sr):
            s0, s1, _ = find_active_drop_window(raw, bpm=r_bpm, sr=sr, n_bars=clip_bars)
            seg = raw[s0:s1]
        else:
            seg = raw
        out[p.stem] = measure_drop_telemetry(seg, bpm=r_bpm, sr=sr, aligned_beat0=False)
    return out


def run_quick_master_check(
    master_path: str | Path,
    target: str = "distrokid",
    bpm: float | None = None,
    drop_bars: int = 8,
    refs_dir: str | Path | None = None,
    ref_paths: list[Path] | None = None,
    check_codecs: bool = True,
    sr: int = DEFAULT_SR,
    progress_cb: ProgressCb | None = None,
    partial_cb: Callable[[dict], None] | None = None,
) -> dict:
    """Stereo-first single-file check (progressive ~7s core results + background parallel codec round-trips)."""
    p = Path(master_path)
    progressive_codecs = bool(partial_cb is not None and target == "distrokid" and check_codecs)

    _step(progress_cb, 8, f"Decoding {p.name}...")
    full = load_audio(p, sr=sr)

    rel = check_release_readiness(
        p, target=target, sr=sr, check_codecs=check_codecs,
        preloaded_audio=full, progress_cb=progress_cb,
        defer_codecs=progressive_codecs,
    )

    bpm_detected = False
    bpm_conf = 1.0
    if bpm is None:
        _step(progress_cb, 40 if progressive_codecs else 68, "Detecting tempo & finding loudest drop window...")
        est_bpm, est_conf = estimate_bpm_with_confidence(full, sr=sr)
        bpm = est_bpm or 132.0
        bpm_conf = est_conf
        bpm_detected = True

    if len(full) > bars_length_samples(drop_bars + 4, bpm=bpm, sr=sr):
        s0, s1, lv = find_active_drop_window(full, bpm=bpm, sr=sr, n_bars=drop_bars)
        win = full[s0:s1]
        win_meta = {
            "mode": "auto_active_drop",
            "start_s": round(s0 / float(sr), 3),
            "dur_s": round((s1 - s0) / float(sr), 3),
            "window_lufs": lv,
        }
    else:
        win = full
        win_meta = {"mode": "full_clip", "start_s": 0.0, "dur_s": round(len(full) / float(sr), 3)}

    _step(progress_cb, 48 if progressive_codecs else 78, "Computing 16-band tonal profile & dynamics...")
    telem = measure_drop_telemetry(win, bpm=bpm, sr=sr, aligned_beat0=False)
    tonal_zones = _summarize_tonal_zones(telem.get("spec_16band") or {})

    ref_cmp: dict = {}
    if refs_dir is not None or ref_paths:
        ref_telem = _analyze_ref_pool(
            Path(refs_dir) if refs_dir is not None else None,
            default_bpm=bpm, clip_bars=drop_bars, sr=sr, extra_paths=ref_paths,
            progress_cb=progress_cb, pct_range=(52, 60) if progressive_codecs else (82, 96),
        )
        ref_cmp = compare_to_references(telem, ref_telem)

    report = {
        "dropcheck_version": __version__,
        "mode": "quick_master",
        "profile": target,
        "bpm": round(float(bpm), 2),
        "bpm_detected": bpm_detected,
        "bpm_confidence": bpm_conf,
        "bpm_confident": bool((not bpm_detected) or bpm_conf >= 0.25),
        "master": str(p),
        "window": win_meta,
        "master_ebur128": rel["ebur128"],
        "release_qc": rel,
        "drop_telemetry": telem,
        "tonal_zones": tonal_zones,
        "ref_comparison": ref_cmp,
        "ear_check_required": True,
    }
    report["prescriptions"] = generate_prescriptions(report)

    if progressive_codecs and partial_cb is not None:
        # Publish core telemetry immediately (~6-7s), then stream codec round-trip results live!
        _step(progress_cb, 62, "Core checks ready — testing AAC 256k, Ogg Vorbis 160k & Opus 160k in parallel...")
        partial_cb(dict(report))

        total_c = len(STREAMING_CODECS)
        remaining = {key for key, *_ in STREAMING_CODECS}
        label_by_key = {key: label for key, _, _, _, label in STREAMING_CODECS}
        done_count = 0

        probed_encoders = encoder_choices_from_used(rel.get("codec_encoders_used"))

        def _on_codec(key: str, tp: float | None, latest_tps: dict[str, float | None]) -> None:
            nonlocal done_count
            done_count += 1
            remaining.discard(key)
            updated_rel = apply_codec_results(rel, latest_tps, pending_keys=remaining, run_codecs=True)
            report["release_qc"] = updated_rel
            report["prescriptions"] = generate_prescriptions(report)
            pct = 62 + int(36 * (done_count / max(total_c, 1)))
            lbl = label_by_key.get(key, key)
            enc_name = (rel.get("codec_encoders_used") or {}).get(key)
            tp_txt = (
                f"{tp:+.2f} dBTP"
                if tp is not None
                else (f"{enc_name} encode failed" if enc_name else "unavailable")
            )
            if remaining:
                _step(progress_cb, pct, f"{lbl}: {tp_txt} ({done_count}/{total_c} codecs done)...")
                partial_cb(dict(report))
            else:
                _step(progress_cb, 98, f"All {total_c} streaming codec checks finished.")

        final_tps = run_streaming_codec_checks(p, on_codec_done=_on_codec, encoders=probed_encoders)
        report["release_qc"] = apply_codec_results(rel, final_tps, pending_keys=set(), run_codecs=True)
        report["prescriptions"] = generate_prescriptions(report)

    _step(progress_cb, 100, "Complete.")
    return report


def run_mix_audit(
    bpm: float | None = None,
    stems_dir: str | Path | None = None,
    master_path: str | Path | None = None,
    premaster_path: str | Path | None = None,
    kick_name: str | None = None,
    bass_name: str | None = None,
    role_overrides: dict[str, str] | None = None,
    bass_style: str = "rolling_16th",
    key: str | None = None,
    drop_bar: int | None = None,
    drop_bars: int = 8,
    refs_dir: str | Path | None = None,
    ref_paths: list[Path] | None = None,
    profile: str = "club",
    limiter_gain_db: float | None = None,
    limiter_ceiling_db: float = 0.0,
    sr: int = DEFAULT_SR,
    progress_cb: ProgressCb | None = None,
) -> dict:
    """Run full mix forensics across stems, master, optional premaster, and optional references."""
    if stems_dir is None and master_path is None:
        raise ValueError("Provide at least --stems or --master")

    style_name, eff_frac = resolve_handoff_frac(bass_style=bass_style)
    f0_hz = note_to_hz(key) if key else None
    master_ebu = None
    if master_path is not None:
        _step(progress_cb, 12, "Measuring master EBU R128 loudness & True Peak...")
        master_ebu = ebur128(master_path).to_dict()
    bpm_detected = False
    bpm_conf = 1.0

    master_full: np.ndarray | None = None
    if master_path is not None and (bpm is None or drop_bar is None):
        _step(progress_cb, 22, "Decoding master & locating active drop window...")
        master_full = load_audio(master_path, sr=sr)
        if bpm is None:
            est_bpm, est_conf = estimate_bpm_with_confidence(master_full, sr=sr)
            bpm = est_bpm or 132.0
            bpm_conf = est_conf
            bpm_detected = True

    exclude_stems: set[Path] = set()
    if master_path is not None:
        exclude_stems.add(Path(master_path))
    if premaster_path is not None:
        exclude_stems.add(Path(premaster_path))

    stems_map: dict[str, np.ndarray] = {}
    if bpm is None and stems_dir is not None:
        sdir = Path(stems_dir)
        files = _list_audio_files(sdir, exclude_paths=exclude_stems)
        if not files:
            raise FileNotFoundError(f"No audio stems found in {sdir}")
        _step(progress_cb, 22, "Detecting tempo from kick/stems...")
        # Detect BPM from kick stem first if present (avoids loading all 15 full 6-min stems into RAM!)
        kick_candidates = [fp for fp in files if classify_stem_role(fp.stem) == "kick"]
        probe_fp = kick_candidates[0] if kick_candidates else files[0]
        probe_buf = load_audio(probe_fp, sr=sr)
        est_bpm, est_conf = estimate_bpm_with_confidence(probe_buf, sr=sr)
        bpm = est_bpm or 132.0
        bpm_conf = est_conf
        bpm_detected = True
        if drop_bar is None and len(probe_buf) > bars_length_samples(drop_bars + 4, bpm=bpm, sr=sr):
            s0, s1, _ = find_active_drop_window(probe_buf, bpm=bpm, sr=sr, n_bars=drop_bars)
            # Load only the drop window for remaining stems (saves gigabytes of RAM!)
            start_s_probe: float | None = s0 / float(sr)
            dur_s_probe = (s1 - s0) / float(sr)
            stems_map[probe_fp.stem] = probe_buf[s0:s1]
            for idx_f, fp in enumerate(files):
                if fp == probe_fp:
                    continue
                _step(progress_cb, 25 + int(25 * (idx_f / max(len(files), 1))), f"Loading stem {idx_f + 1}/{len(files)}: {fp.name}...")
                stems_map[fp.stem] = load_audio(fp, sr=sr, start_s=start_s_probe, dur_s=dur_s_probe)
            start_s_pre = start_s_probe
            dur_s_pre = dur_s_probe
        else:
            start_s_pre = None
            dur_s_pre = None
    else:
        start_s_pre = None
        dur_s_pre = None

    assert bpm is not None
    dur_s = dur_s_pre if dur_s_pre is not None else (drop_bars * 4.0 * 60.0 / float(bpm))
    start_s: float | None = (
        start_s_pre
        if start_s_pre is not None
        else (((drop_bar - 1) * 4.0 * 60.0 / float(bpm)) if drop_bar is not None else None)
    )
    window_meta: dict = {
        "mode": "explicit_bar" if drop_bar is not None else ("auto_active_drop" if start_s_pre is not None else "auto"),
        "drop_bars": drop_bars,
    }

    if master_full is not None and start_s is None:
        if len(master_full) > bars_length_samples(drop_bars + 4, bpm=bpm, sr=sr):
            s0, s1, lv = find_active_drop_window(master_full, bpm=bpm, sr=sr, n_bars=drop_bars)
            start_s = s0 / float(sr)
            dur_s = (s1 - s0) / float(sr)
            window_meta.update({"mode": "auto_active_drop", "window_lufs": lv})
        else:
            start_s = 0.0
            dur_s = len(master_full) / float(sr)
            window_meta["mode"] = "full_clip"

    if stems_dir is not None and not stems_map:
        sdir = Path(stems_dir)
        files = _list_audio_files(sdir, exclude_paths=exclude_stems)
        if not files:
            raise FileNotFoundError(f"No audio stems found in {sdir}")
        for idx_f, fp in enumerate(files):
            _step(progress_cb, 30 + int(22 * (idx_f / max(len(files), 1))), f"Loading stem {idx_f + 1}/{len(files)}: {fp.name}...")
            stems_map[fp.stem] = load_audio(
                fp, sr=sr,
                start_s=start_s if start_s is not None else None,
                dur_s=dur_s if start_s is not None else None,
            )
    elif stems_map and start_s is not None and start_s_pre is None:
        s0 = int(round(start_s * sr))
        s1 = s0 + int(round(dur_s * sr))
        stems_map = {k: v[s0:min(len(v), s1)] for k, v in stems_map.items()}

    if stems_map and start_s is None:
        n0 = min(len(v) for v in stems_map.values())
        if n0 > bars_length_samples(drop_bars + 4, bpm=bpm, sr=sr):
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

    explicit_pre: np.ndarray | None = None
    premaster_win: np.ndarray | None = None
    if premaster_path is not None:
        explicit_pre = load_audio(premaster_path, sr=sr, start_s=start_s, dur_s=dur_s)
        premaster_win = explicit_pre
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
        _step(progress_cb, 58, "Auditing per-stem sub-rumble, clipping & Peak Blame...")
        stems_report = analyze_stems(
            stems_map, sr=sr, bpm=bpm, kick_name=kick_name, bass_name=bass_name,
            premaster_lr=explicit_pre, role_overrides=role_overrides,
        )
        if drop_bar is not None and drop_bar > 1:
            for pb in stems_report.get("peak_blame", []):
                if "bar" in pb:
                    pb["bar"] = round(pb["bar"] + (drop_bar - 1), 3)
                pb["time_s"] = round(pb["time_s"] + (start_s or 0.0), 3)

        k_keys = stems_report["kick_stems"]
        b_keys = stems_report["bass_stems"]
        if k_keys and b_keys:
            _step(progress_cb, 68, f"Measuring Kick + Bass handoff phase ({style_name})...")
            n_kb = min(*(len(stems_map[k]) for k in k_keys + b_keys))
            k_sum = sum((stems_map[k][:n_kb] for k in k_keys), np.zeros((n_kb, 2), dtype=np.float64))
            b_sum = sum((stems_map[k][:n_kb] for k in b_keys), np.zeros((n_kb, 2), dtype=np.float64))
            phase_report = analyze_kb_phase(
                k_sum, b_sum, bpm=bpm, sr=sr, f0_hz=f0_hz,
                bass_style=style_name, handoff_frac=eff_frac,
            ).to_dict()

    limiter_report: dict | None = None
    if premaster_win is not None and master_win is not None:
        _step(progress_cb, 75, "Measuring lag-aligned master dynamics / limiter GR...")
        limiter_report = measure_limiter_gr(
            premaster_win, master_win,
            gain_applied_db=limiter_gain_db,
            output_ceiling_db=limiter_ceiling_db,
            sr=sr,
        )
        limiter_report["source"] = "explicit_premaster" if premaster_path is not None else "stem_sum_approx"

    _step(progress_cb, 82, "Computing 16-band spectrum, groove & bar seams...")
    eval_buf = master_win if master_win is not None else premaster_win
    assert eval_buf is not None
    telem = measure_drop_telemetry(eval_buf, bpm=bpm, sr=sr, aligned_beat0=(drop_bar is not None))

    seams_buf = master_full if master_full is not None else eval_buf
    n_bars_seams = max(2, int(len(seams_buf) // max(bar_sample(2, bpm=bpm, sr=sr), 1)))
    seams_report = detect_boundary_seams(seams_buf, n_bars=n_bars_seams, bpm=bpm, sr=sr)

    ref_cmp: dict = {}
    if refs_dir is not None or ref_paths:
        ref_telem = _analyze_ref_pool(
            Path(refs_dir) if refs_dir is not None else None,
            default_bpm=bpm, clip_bars=drop_bars, sr=sr, extra_paths=ref_paths,
            progress_cb=progress_cb, pct_range=(85, 97),
        )
        ref_cmp = compare_to_references(telem, ref_telem)

    report = {
        "dropcheck_version": __version__,
        "mode": "audit",
        "profile": profile,
        "bpm": round(float(bpm), 2),
        "bpm_detected": bpm_detected,
        "bpm_confidence": bpm_conf,
        "bpm_confident": bool((not bpm_detected) or bpm_conf >= 0.25),
        "bass_style": style_name,
        "master": str(master_path) if master_path else None,
        "stems_dir": str(stems_dir) if stems_dir else None,
        "window": window_meta,
        "master_ebur128": master_ebu,
        "phase": phase_report,
        "stems": stems_report,
        "limiter_gr": limiter_report,
        "drop_telemetry": telem,
        "tonal_zones": _summarize_tonal_zones(telem.get("spec_16band") or {}),
        "ref_comparison": ref_cmp,
        "seams": seams_report,
        "ear_check_required": True,
    }
    report["prescriptions"] = generate_prescriptions(report)
    _step(progress_cb, 100, "Complete.")
    return report
