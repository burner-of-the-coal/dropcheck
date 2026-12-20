"""Drop-anchored pure-linear Blind A/B session generator, verdict parser, and Acoustic DNA winner miner."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Callable

import numpy as np

from dropcheck.core.beatgrid import (
    bars_length_samples,
    detect_kick_beat_offset,
    estimate_bpm,
    find_active_drop_window,
)
from dropcheck.core.groove import measure_drop_telemetry

DNA_METRIC_LABELS: dict[str, tuple[str, str]] = {
    "k0_over_b23_db": ("Kick Punch vs Bass", "dB"),
    "k_full_mid_db": ("Overall Transient Punch (Crest)", "dB"),
    "k_low_mid_db": ("Sub-Bass Punch (Low Crest)", "dB"),
    "hi_minus_low_db": ("Brightness vs Sub Weight", "dB"),
    "low_pct_st": ("Low-End Energy Share (20–150 Hz)", "%"),
}
from dropcheck.core.io import (
    DEFAULT_SR,
    bs1770_lufs,
    ensure_stereo,
    load_audio,
    write_pcm24_wav,
)


def apply_cosine_fades(
    x_lr: np.ndarray,
    fade_in_ms: float = 4.0,
    fade_out_ms: float = 4.0,
    sr: int = DEFAULT_SR,
) -> np.ndarray:
    """Apply smooth raised-cosine edge fades (use 0.5 ms fade-in on zero-preroll beat-0 clips)."""
    arr = ensure_stereo(x_lr)
    n = len(arr)
    if n == 0:
        return arr
    if fade_in_ms > 0.0:
        n_in = min(n, max(1, int(round(fade_in_ms * 1e-3 * sr))))
        t = np.linspace(0.0, 1.0, n_in, endpoint=True)
        arr[:n_in] *= (0.5 * (1.0 - np.cos(math.pi * t)))[:, None]
    if fade_out_ms > 0.0:
        n_out = min(n, max(1, int(round(fade_out_ms * 1e-3 * sr))))
        t = np.linspace(0.0, 1.0, n_out, endpoint=True)
        arr[-n_out:] *= (0.5 * (1.0 + np.cos(math.pi * t)))[:, None]
    return arr


def linear_match_lufs(
    x_lr: np.ndarray,
    target_lufs: float = -11.50,
    sr: int = DEFAULT_SR,
    anchor_slice: slice | None = None,
) -> tuple[np.ndarray, float, float, float]:
    """Pure linear scalar gain match (ZERO EQ, ZERO limiting, ZERO clipping).

    Returns `(scaled_audio, lufs_in, gain_db, peak_dbfs)`.
    When `anchor_slice` is supplied, loudness is measured strictly on that active drop window and the
    resulting scalar gain is applied identically to the whole clip (preserving break->drop contrast!).
    """
    arr = ensure_stereo(x_lr)
    ref_seg = arr[anchor_slice] if anchor_slice is not None else arr
    lufs_in = bs1770_lufs(ref_seg, sr=sr)
    gain_db = round(float(target_lufs) - lufs_in, 4) if math.isfinite(lufs_in) else 0.0
    scaled = arr * (10.0 ** (gain_db / 20.0))
    pk_db = 20.0 * math.log10(max(float(np.max(np.abs(scaled))), 1e-12))
    return scaled, round(lufs_in, 2) if math.isfinite(lufs_in) else float("-inf"), gain_db, round(pk_db, 2)


def _soft_peak_guard(x_lr: np.ndarray, ceiling_db: float = -0.15) -> tuple[np.ndarray, bool]:
    """0 dB-gain safety guard ONLY if a clip exceeds `ceiling_db` (prevents 24-bit PCM hard clipping)."""
    arr = ensure_stereo(x_lr)
    ceil = 10.0 ** (ceiling_db / 20.0)
    pk = float(np.max(np.abs(arr)))
    if pk <= ceil:
        return arr, False
    knee = ceil * 0.92
    ax = np.abs(arr)
    over = ax > knee
    out = arr.copy()
    span = max(ceil - knee, 1e-9)
    out[over] = np.sign(arr[over]) * (knee + span * np.tanh((ax[over] - knee) / span))
    return np.clip(out, -ceil, ceil), True


def _slice_clip_with_preroll(
    audio: np.ndarray,
    bpm: float,
    clip_bars: int,
    sr: int,
) -> tuple[np.ndarray, float]:
    """Extract an active `clip_bars`-bar drop slice with 8 ms natural preroll when available."""
    need_n = bars_length_samples(clip_bars, bpm=bpm, sr=sr)
    pre_n = int(round(0.008 * sr))
    if len(audio) <= need_n + bars_length_samples(2, bpm=bpm, sr=sr):
        # Short pre-cut excerpt: keep intact, use tiny 0.5 ms fade-in so beat-0 transient survives
        return audio.copy(), 0.0
    s0, s1, _ = find_active_drop_window(audio, bpm=bpm, sr=sr, n_bars=clip_bars)
    if s0 >= pre_n:
        return audio[s0 - pre_n:s1].copy(), 8.0
    # Re-align one beat forward if kick sits right at sample 0 so we get natural preroll
    off = detect_kick_beat_offset(audio[s0:s1], bpm=bpm, sr=sr)
    spb_i = int(round(60.0 * sr / float(bpm)))
    st = s0 + off + spb_i - pre_n
    if st >= 0 and st + need_n + pre_n <= len(audio):
        return audio[st:st + need_n + pre_n].copy(), 8.0
    return audio[s0:s1].copy(), 0.0


def _slot_code(idx: int) -> str:
    """Convert 0-based index to A..Z, AA..AZ."""
    if idx < 26:
        return chr(ord("A") + idx)
    return chr(ord("A") + (idx // 26) - 1) + chr(ord("A") + (idx % 26))


def create_blind_session(
    tracks: list[tuple[str, Path, float | None]],
    out_dir: str | Path,
    mode: str = "linear115",
    clip_bars: int = 8,
    gap_s: float = 0.65,
    seed: int | None = None,
    sr: int = DEFAULT_SR,
    write_scan_wav: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict:
    """Create an anonymous shuffled blind A/B folder + optional scan WAV + sealed spoiler key.

    `tracks` is a list of `(label, audio_path, bpm)` tuples (`bpm=None` auto-detects per track!).
    Modes:
      - `linear115`: strictly pure-linear `-11.50 LUFS` matching (zero limiting, zero clipping). If any
        dynamic track would exceed `-0.15 dBFS` at `-11.50 LUFS`, a single uniform headroom trim is
        applied identically to ALL clips so zero clips hard-clip while preserving exact matched loudness.
      - `drop7`: `-7.00 LUFS` drop check (pure linear with 0 dB-gain `-0.15 dBTP` safety guard if needed).
    """
    if mode not in ("linear115", "drop7"):
        raise ValueError(f"mode must be 'linear115' or 'drop7', got {mode!r}")
    if not tracks:
        raise ValueError("At least one track is required to create a blind session")

    target_lufs = -11.50 if mode == "linear115" else -7.00
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    order = list(range(len(tracks)))
    rng.shuffle(order)

    # Pass 1: Slice and match each track in memory so `linear115` can apply uniform headroom trim if needed
    prepared: list[dict] = []
    total_n = len(order)
    for pos, orig_idx in enumerate(order):
        label, path, raw_bpm = tracks[orig_idx]
        code = _slot_code(pos)
        if progress_cb:
            pct = 12 + int(62 * (pos / max(total_n, 1)))
            progress_cb(pct, f"Slicing & loudness-matching anonymous slot {pos + 1}/{total_n}...")
        raw = load_audio(path, sr=sr)
        bpm_detected = raw_bpm is None
        bpm = float(raw_bpm) if raw_bpm is not None else (estimate_bpm(raw, sr=sr) or 132.0)
        clip, preroll_ms = _slice_clip_with_preroll(raw, bpm=bpm, clip_bars=clip_bars, sr=sr)
        scaled, lufs_in, gain_db, pk_db = linear_match_lufs(clip, target_lufs=target_lufs, sr=sr)
        guard_applied = False
        if mode == "drop7":
            scaled, guard_applied = _soft_peak_guard(scaled, ceiling_db=-0.15)
            pk_db = round(20.0 * math.log10(max(float(np.max(np.abs(scaled))), 1e-12)), 2)
        fade_in_ms = 4.0 if preroll_ms >= 8.0 else 0.5
        scaled = apply_cosine_fades(scaled, fade_in_ms=fade_in_ms, fade_out_ms=4.0, sr=sr)
        prepared.append({
            "pos": pos,
            "code": code,
            "label": label,
            "path": path,
            "bpm": bpm,
            "bpm_detected": bpm_detected,
            "scaled": scaled,
            "lufs_in": lufs_in,
            "gain_db": gain_db,
            "pk_db": pk_db,
            "fade_in_ms": fade_in_ms,
            "guard_applied": guard_applied,
        })

    # Headroom-safe uniform trim in `linear115` so dynamic unmastered tracks NEVER hard-clip in PCM24!
    common_trim_db = 0.0
    if mode == "linear115" and prepared:
        max_pk = max(item["pk_db"] for item in prepared)
        if max_pk > -0.15:
            common_trim_db = round(-0.15 - max_pk, 3)
            trim_lin = 10.0 ** (common_trim_db / 20.0)
            for item in prepared:
                item["scaled"] = item["scaled"] * trim_lin
                item["gain_db"] = round(item["gain_db"] + common_trim_db, 4)
                item["pk_db"] = round(
                    20.0 * math.log10(max(float(np.max(np.abs(item["scaled"]))), 1e-12)), 2
                )

    eff_target_lufs = round(target_lufs + common_trim_db, 2)
    gap = np.zeros((int(round(gap_s * sr)), 2), dtype=np.float64)
    scan_parts: list[np.ndarray] = []
    scan_lines = [
        f"BLIND LISTENING SCAN ({mode}, target={eff_target_lufs:.2f} LUFS, pure linear matching)",
        "Listen blind and record pass/veto or 1-5 ratings in verdicts_template.tsv BEFORE revealing!",
        "",
        "Slot   Start     Dur(s)   Peak(dBFS)",
        "------------------------------------",
    ]
    verdict_lines = [
        "# Blind verdicts: fill status (pass|veto) and optional notes, then run `dropcheck ab reveal`.",
        "slot\tverdict\tnotes",
    ]

    spoiler_entries: list[dict] = []
    cursor_s = 0.0

    for idx_i, item in enumerate(prepared):
        pos = item["pos"]
        code = item["code"]
        scaled = item["scaled"]
        if progress_cb:
            pct = 75 + int(20 * (idx_i / max(total_n, 1)))
            progress_cb(pct, f"Writing WAV & computing DNA for slot {idx_i + 1}/{total_n}...")

        clip_file = out / f"{pos + 1:02d}_{code}.wav"
        write_pcm24_wav(clip_file, scaled, sr=sr)

        dur_s = round(len(scaled) / float(sr), 2)
        mm = int(cursor_s // 60)
        ss = cursor_s - 60 * mm
        scan_lines.append(f"  {code:<4s} {mm:02d}:{ss:04.1f}   {dur_s:6.2f}   {item['pk_db']:+6.2f}")
        verdict_lines.append(f"{code}\t\t")

        if write_scan_wav:
            scan_parts.append(scaled)
            if idx_i < total_n - 1:
                scan_parts.append(gap)

        telem = measure_drop_telemetry(scaled, bpm=item["bpm"], sr=sr, aligned_beat0=False)
        spoiler_entries.append({
            "slot": code,
            "file": clip_file.name,
            "source_label": item["label"],
            "source_path": str(item["path"]),
            "bpm": round(item["bpm"], 2),
            "bpm_detected": item["bpm_detected"],
            "start_in_scan_s": round(cursor_s, 3),
            "dur_s": dur_s,
            "lufs_in": item["lufs_in"],
            "gain_db": item["gain_db"],
            "peak_dbfs": item["pk_db"],
            "fade_in_ms": item["fade_in_ms"],
            "tp_guard_applied": item["guard_applied"],
            "telemetry": telem,
        })
        cursor_s += len(scaled) / float(sr) + (gap_s if idx_i < total_n - 1 else 0.0)

    scan_wav = out / "00_BLIND_SCAN.wav"
    if write_scan_wav and scan_parts:
        write_pcm24_wav(scan_wav, np.vstack(scan_parts), sr=sr)
    (out / "SCAN_TIMESTAMPS.txt").write_text("\n".join(scan_lines) + "\n")
    (out / "verdicts_template.tsv").write_text("\n".join(verdict_lines) + "\n")

    spoiler = {
        "mode": mode,
        "target_lufs": eff_target_lufs,
        "requested_target_lufs": target_lufs,
        "headroom_trim_db": common_trim_db,
        "sr": sr,
        "clip_bars": clip_bars,
        "seed": seed,
        "scan_wav": str(scan_wav) if write_scan_wav else None,
        "entries": spoiler_entries,
    }
    (out / ".spoiler_key.json").write_text(json.dumps(spoiler, indent=2) + "\n")
    return {
        "out_dir": str(out),
        "mode": mode,
        "target_lufs": eff_target_lufs,
        "headroom_trim_db": common_trim_db,
        "n_clips": len(spoiler_entries),
        "scan_wav": str(scan_wav) if write_scan_wav else None,
        "verdicts_template": str(out / "verdicts_template.tsv"),
        "timestamps_txt": str(out / "SCAN_TIMESTAMPS.txt"),
    }


def parse_verdicts_tsv(verdicts_path: str | Path) -> dict[str, dict[str, str]]:
    """Parse tab-separated blind verdicts (`slot<TAB>pass|veto[<TAB>notes]`)."""
    out: dict[str, dict[str, str]] = {}
    for raw in Path(verdicts_path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.lower().startswith("slot\t"):
            continue
        parts = raw.split("\t")
        slot = parts[0].strip().upper()
        verdict = parts[1].strip().lower() if len(parts) > 1 else ""
        notes = parts[2].strip() if len(parts) > 2 else ""
        if slot and verdict in ("pass", "veto", "like", "dislike", "yes", "no"):
            norm = "pass" if verdict in ("pass", "like", "yes") else "veto"
            out[slot] = {"verdict": norm, "notes": notes}
    return out


def reveal_blind_session(
    session_dir: str | Path,
    verdicts_path: str | Path | None = None,
) -> dict:
    """Reveal blind key and compute Acoustic DNA deltas between liked (`pass`) and rejected (`veto`) clips."""
    sdir = Path(session_dir)
    spoiler_file = sdir / ".spoiler_key.json"
    if not spoiler_file.exists():
        raise FileNotFoundError(f"Spoiler key not found in {sdir}")
    spoiler = json.loads(spoiler_file.read_text())
    verdicts = parse_verdicts_tsv(verdicts_path) if verdicts_path is not None else {}

    revealed: list[dict] = []
    liked_t: list[dict] = []
    vetoed_t: list[dict] = []
    for e in spoiler["entries"]:
        v = verdicts.get(e["slot"], {})
        verdict = v.get("verdict")
        row = {
            "slot": e["slot"],
            "source_label": e["source_label"],
            "bpm": e["bpm"],
            "lufs_in": e["lufs_in"],
            "gain_db": e["gain_db"],
            "verdict": verdict,
            "notes": v.get("notes", ""),
            "k0_over_b23_db": e["telemetry"].get("k0_over_b23_db"),
            "k_full_mid_db": e["telemetry"].get("k_full_mid_db"),
            "hi_minus_low_db": e["telemetry"].get("hi_minus_low_db"),
            "low_pct_st": e["telemetry"].get("low_pct_st"),
        }
        revealed.append(row)
        if verdict == "pass":
            liked_t.append(e["telemetry"])
        elif verdict == "veto":
            vetoed_t.append(e["telemetry"])

    dna_diff: dict = {}
    if liked_t and vetoed_t:
        scalar_deltas: dict[str, dict[str, float]] = {}
        plain_deltas: list[dict] = []
        for k in ("k0_over_b23_db", "k_full_mid_db", "k_low_mid_db", "hi_minus_low_db", "low_pct_st"):
            lv = [t[k] for t in liked_t if t.get(k) is not None]
            vv = [t[k] for t in vetoed_t if t.get(k) is not None]
            if lv and vv:
                lm, vm = float(np.median(lv)), float(np.median(vv))
                diff_v = round(lm - vm, 2)
                scalar_deltas[k] = {
                    "liked_median": round(lm, 2),
                    "vetoed_median": round(vm, 2),
                    "liked_minus_vetoed": diff_v,
                }
                lbl, unit = DNA_METRIC_LABELS.get(k, (k, ""))
                plain_deltas.append({
                    "key": k,
                    "label": lbl,
                    "unit": unit,
                    "liked_median": round(lm, 2),
                    "vetoed_median": round(vm, 2),
                    "liked_minus_vetoed": diff_v,
                })
        spec_deltas: dict[str, float] = {}
        for band in liked_t[0].get("spec_16band", {}):
            lv = [t["spec_16band"][band] for t in liked_t if band in t.get("spec_16band", {})]
            vv = [t["spec_16band"][band] for t in vetoed_t if band in t.get("spec_16band", {})]
            if lv and vv:
                spec_deltas[band] = round(float(np.median(lv)) - float(np.median(vv)), 2)
        dna_diff = {
            "n_liked": len(liked_t),
            "n_vetoed": len(vetoed_t),
            "scalar_deltas": scalar_deltas,
            "plain_deltas": plain_deltas,
            "spec_16band_liked_minus_vetoed_db": spec_deltas,
        }

    return {
        "mode": spoiler["mode"],
        "target_lufs": spoiler["target_lufs"],
        "revealed": revealed,
        "acoustic_dna_diff": dna_diff,
    }
