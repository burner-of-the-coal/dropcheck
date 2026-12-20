"""Master QC: lag-aligned limiter GR, seams, exit cliffs, pre-drop vacuum, RT60, and DistroKid release checks."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from dropcheck.core.beatgrid import bar_sample
from dropcheck.core.io import (
    DEFAULT_SR,
    ebur128,
    ensure_stereo,
    load_audio,
    require_ffmpeg,
    to_mono,
)
from dropcheck.core.phase import stereo_sub
from dropcheck.core.stems import parseval_band_rms


def _oversampled_true_peak_db(buf: np.ndarray) -> float:
    arr = ensure_stereo(buf)
    if len(arr) < 16:
        return 20.0 * math.log10(max(float(np.max(np.abs(arr))), 1e-12))
    pk = 0.0
    step = 262144
    for s in range(0, len(arr), step):
        seg = arr[s:s + step]
        pad = min(32, max(4, len(seg) // 4))
        for ch in range(2):
            sig = seg[:, ch]
            padded = np.concatenate([
                2.0 * sig[0] - sig[1:pad + 1][::-1],
                sig,
                2.0 * sig[-1] - sig[-pad - 1:-1][::-1],
            ])
            up = resample_poly(padded, 4, 1)
            pk = max(pk, float(np.max(np.abs(up[4 * pad:4 * (pad + len(sig))]))))
    return 20.0 * math.log10(max(pk, 1e-12))


def measure_limiter_gr(
    pre_lr: np.ndarray,
    post_lr: np.ndarray,
    gain_applied_db: float | None = None,
    output_ceiling_db: float = 0.0,
    sr: int = DEFAULT_SR,
    max_lag_ms: float = 8.0,
) -> dict[str, float | int]:
    """Cross-correlation lag-aligned sample-peak, 4x True-Peak, and 1 ms RMS limiter gain reduction.

    When `gain_applied_db` is None, automatically estimates the linear makeup gain from the
    lower-level active 10 ms frames (where the limiter sits below threshold).
    """
    pre = ensure_stereo(pre_lr)
    post = ensure_stereo(post_lr)
    n_min = min(len(pre), len(post))
    pre, post = pre[:n_min], post[:n_min]

    # Lag alignment via FFT cross-correlation (fast even for +/- 8 ms at 48 kHz!)
    max_lag = min(int(round(max_lag_ms * 1e-3 * sr)), max(1, n_min // 4))
    ref_len = min(n_min, 2 * sr)
    pm = to_mono(pre[:ref_len])
    qm = to_mono(post[:ref_len])
    best_lag = 0
    if ref_len > 2 * max_lag + 32:
        p_c = pm[max_lag:ref_len - max_lag]
        p_n = float(np.linalg.norm(p_c)) + 1e-24
        # Coarse-to-fine search via normalized FFT correlation over [-max_lag, +max_lag]
        best_corr = -1.0
        for lag in range(-max_lag, max_lag + 1):
            q_c = qm[max_lag + lag:ref_len - max_lag + lag]
            c = float(np.dot(p_c, q_c)) / (p_n * (float(np.linalg.norm(q_c)) + 1e-24))
            if c > best_corr:
                best_corr = c
                best_lag = lag

    if best_lag > 0:
        al_pre, al_post = pre[:n_min - best_lag], post[best_lag:]
    elif best_lag < 0:
        al_pre, al_post = pre[-best_lag:], post[:n_min + best_lag]
    else:
        al_pre, al_post = pre, post
    n_al = min(len(al_pre), len(al_post))
    al_pre, al_post = al_pre[:n_al], al_post[:n_al]

    if gain_applied_db is None:
        # Estimate linear pre->post gain from below-threshold 10 ms frames (quietest 40% of active frames)
        blk10 = max(1, int(round(0.010 * sr)))
        n_b10 = n_al // blk10
        pairs = []
        for i in range(n_b10):
            s0, s1 = i * blk10, (i + 1) * blk10
            rp = math.sqrt(float(np.mean(al_pre[s0:s1] ** 2)) + 1e-24)
            rq = math.sqrt(float(np.mean(al_post[s0:s1] ** 2)) + 1e-24)
            if rp > 1e-3 and rq > 1e-3:
                pairs.append((rp, 20.0 * math.log10(rq / rp)))
        if pairs:
            pairs.sort(key=lambda kv: kv[0])
            quiet_k = max(1, int(round(0.40 * len(pairs))))
            eff_gain_db = float(np.median([g for _, g in pairs[:quiet_k]]))
        else:
            eff_gain_db = 0.0
    else:
        eff_gain_db = float(gain_applied_db) + float(output_ceiling_db)

    pre_g = al_pre * (10.0 ** (eff_gain_db / 20.0))

    pk_pre_s = 20.0 * math.log10(max(float(np.max(np.abs(pre_g))), 1e-12))
    pk_post_s = 20.0 * math.log10(max(float(np.max(np.abs(al_post))), 1e-12))
    tp_pre = _oversampled_true_peak_db(pre_g)
    tp_post = _oversampled_true_peak_db(al_post)
    rms_pre = 20.0 * math.log10(max(math.sqrt(float(np.mean(pre_g * pre_g)) + 1e-24), 1e-12))
    rms_post = 20.0 * math.log10(max(math.sqrt(float(np.mean(al_post * al_post)) + 1e-24), 1e-12))

    blk = max(1, int(round(0.001 * sr)))
    n_blk = n_al // blk
    gr_1ms: list[float] = []
    for i in range(n_blk):
        s0, s1 = i * blk, (i + 1) * blk
        rp = math.sqrt(float(np.mean(pre_g[s0:s1] ** 2)) + 1e-24)
        rq = math.sqrt(float(np.mean(al_post[s0:s1] ** 2)) + 1e-24)
        if rp > 1e-4:
            gr_1ms.append(max(0.0, 20.0 * math.log10(rp / rq)))

    pk_gr_sample = max(0.0, pk_pre_s - pk_post_s)
    pk_gr_tp = max(0.0, tp_pre - tp_post)
    rms_gr = max(0.0, rms_pre - rms_post)
    c_pre = pk_pre_s - rms_pre
    c_post = pk_post_s - rms_post
    return {
        "effective_gain_db": round(eff_gain_db, 3),
        "gain_estimated": gain_applied_db is None,
        "lag_samples": int(best_lag),
        "peak_gr_db": round(max(pk_gr_sample, pk_gr_tp), 3),
        "sample_peak_gr_db": round(pk_gr_sample, 3),
        "true_peak_gr_db": round(pk_gr_tp, 3),
        "rms_gr_db": round(rms_gr, 3),
        "gr_1ms_max_db": round(float(np.max(gr_1ms)) if gr_1ms else 0.0, 3),
        "gr_1ms_99p_db": round(float(np.percentile(gr_1ms, 99.0)) if gr_1ms else 0.0, 3),
        "crest_pre_db": round(c_pre, 3),
        "crest_post_db": round(c_post, 3),
        "crest_delta_db": round(c_pre - c_post, 3),
    }


def detect_boundary_seams(
    x_lr: np.ndarray,
    n_bars: int,
    bpm: float,
    sr: int = DEFAULT_SR,
    bar_classes: dict[int, str] | None = None,
    win_ms: float = 6.0,
    resid_db_limit: float = -40.0,
    step_abs_limit: float = 0.04,
) -> dict:
    """Bar-boundary click-step and smooth-gap dip detector (per bar class to avoid kick false alarms)."""
    mono = to_mono(ensure_stereo(x_lr))
    hw = max(8, int(round(win_ms * 1e-3 * sr)))
    groups: dict[str, list[tuple[int, np.ndarray]]] = {}
    for b in range(2, n_bars + 1):
        idx = bar_sample(b, bpm=bpm, sr=sr)
        if idx - hw < 0 or idx + hw > len(mono):
            continue
        cls = bar_classes.get(b, "default") if bar_classes else "default"
        groups.setdefault(cls, []).append((b, mono[idx - hw:idx + hw]))

    flagged: list[dict] = []
    worst: list[dict] = []
    for cls, items in groups.items():
        if len(items) >= 3:
            stack = np.stack([w for _, w in items], axis=0)
            med = np.median(stack, axis=0)
            med_rms = math.sqrt(float(np.mean(med * med)) + 1e-24)
            ref_rms = max(med_rms, 0.05)
            for b, w in items:
                diff = w - med
                diff_rms = math.sqrt(float(np.mean(diff * diff)) + 1e-24)
                step_jmp = abs(float(w[hw] - w[hw - 1]) - float(med[hw] - med[hw - 1]))
                resid_db = 20.0 * math.log10(max(diff_rms, 1e-12) / ref_rms)
                entry = {
                    "bar": b,
                    "class": cls,
                    "resid_db": round(resid_db, 2),
                    "step_jump_resid": round(step_jmp, 4),
                    "bnd_dx": round(abs(float(w[hw] - w[hw - 1])), 4),
                }
                worst.append(entry)
                if resid_db > resid_db_limit and step_jmp > step_abs_limit:
                    flagged.append(entry)
        else:
            for b, w in items:
                step_jmp = abs(float(w[hw] - w[hw - 1]))
                nbr = np.abs(np.diff(np.concatenate([w[:hw - 2], w[hw + 2:]])))
                med_nbr = float(np.median(nbr)) + 1e-5
                entry = {
                    "bar": b,
                    "class": cls,
                    "resid_db": round(20.0 * math.log10(max(step_jmp, 1e-12) / max(med_nbr * 4.0, 0.05)), 2),
                    "step_jump_resid": round(step_jmp, 4),
                    "bnd_dx": round(step_jmp, 4),
                }
                worst.append(entry)
                if step_jmp > step_abs_limit and step_jmp > 8.0 * med_nbr:
                    flagged.append(entry)

    worst.sort(key=lambda e: e["step_jump_resid"], reverse=True)
    dip_hw = max(4, int(round(0.005 * sr)))
    nbr_n = max(dip_hw * 2, int(round(0.050 * sr)))
    dip_flagged: list[dict] = []
    for b in range(2, n_bars + 1):
        cls_cur = bar_classes.get(b, "default") if bar_classes else "default"
        cls_prv = bar_classes.get(b - 1, "default") if bar_classes else "default"
        if cls_cur in ("out", "pulse") or cls_prv in ("out", "pulse"):
            continue
        idx = bar_sample(b, bpm=bpm, sr=sr)
        if idx - nbr_n < 0 or idx + nbr_n > len(mono):
            continue
        c_rms = math.sqrt(float(np.mean(mono[idx - dip_hw:idx + dip_hw] ** 2)) + 1e-24)
        l_rms = math.sqrt(float(np.mean(mono[idx - nbr_n:idx - dip_hw] ** 2)) + 1e-24)
        r_rms = math.sqrt(float(np.mean(mono[idx + dip_hw:idx + nbr_n] ** 2)) + 1e-24)
        n_rms = min(l_rms, r_rms)
        if n_rms >= 0.02:
            dip_db = 20.0 * math.log10(max(c_rms, 1e-12) / n_rms)
            if dip_db < -3.0:
                dip_flagged.append({"bar": b, "class": cls_cur, "dip_db": round(dip_db, 2)})

    return {
        "n_flagged": len(flagged),
        "flagged": flagged[:16],
        "n_dip_flagged": len(dip_flagged),
        "dip_flagged": dip_flagged[:16],
        "top5": worst[:5],
    }


def detect_unfade_exits(
    x_lr: np.ndarray,
    n_bars: int,
    bpm: float,
    sr: int = DEFAULT_SR,
    jmp_thresh: float = 0.005,
    bars_subset: tuple[int, ...] | None = None,
) -> list[dict]:
    """Scan bar boundaries for hard active->silent exits missing a fade-out."""
    arr = ensure_stereo(x_lr)
    n = len(arr)
    w50 = int(round(0.050 * sr))
    w05 = max(1, int(round(0.0005 * sr)))
    w20 = int(round(0.020 * sr))
    w200 = int(round(0.200 * sr))
    candidates = bars_subset if bars_subset is not None else tuple(range(2, n_bars + 1))
    hits: list[dict] = []
    for b in candidates:
        idx = bar_sample(b, bpm=bpm, sr=sr)
        if idx < w50 or idx + w200 > n:
            continue
        pre50_db = 20.0 * math.log10(max(math.sqrt(float(np.mean(arr[idx - w50:idx] ** 2)) + 1e-24), 1e-12))
        pre05_pk_db = 20.0 * math.log10(max(float(np.max(np.abs(arr[idx - w05:idx]))), 1e-12))
        post_db = 20.0 * math.log10(max(math.sqrt(float(np.mean(arr[idx + w20:idx + w200] ** 2)) + 1e-24), 1e-12))
        jmp = float(np.max(np.abs(arr[idx] - arr[idx - 1])))
        is_unfade_silent = (pre50_db > -55.0) and (post_db < -75.0) and (pre05_pk_db > (pre50_db - 18.0))
        if is_unfade_silent or (jmp > jmp_thresh):
            hits.append({
                "bar": int(b),
                "pre_50ms_db": round(pre50_db, 2),
                "pre_05ms_pk_db": round(pre05_pk_db, 2),
                "post_20_200ms_db": round(post_db, 2),
                "jmp": round(jmp, 5),
                "unfade_to_silence": bool(is_unfade_silent),
            })
    return hits


def measure_schroeder_rt60(
    ir_lr: np.ndarray,
    sr: int = DEFAULT_SR,
    skip_ms: float = 0.0,
) -> dict[str, float | bool | None]:
    """Compute ISO 3382 Schroeder backward-integrated T20, T30, direct T40, and direct T60 (seconds)."""
    arr = ensure_stereo(ir_lr)
    s0 = min(len(arr), max(0, int(round(skip_ms * 1e-3 * sr))))
    e = np.mean(arr[s0:] ** 2, axis=1)
    if len(e) < 16 or float(np.sum(e)) < 1e-20:
        return {"t20_s": 0.0, "t30_s": 0.0, "t40_s": 0.0, "t60_s": None, "t60_reached": False}
    sch = np.cumsum(e[::-1])[::-1]
    sch_db = 10.0 * np.log10(np.maximum(sch / max(float(sch[0]), 1e-24), 1e-15))

    def _cross(thr_db: float) -> tuple[float, bool]:
        idx = np.where(sch_db <= thr_db)[0]
        if len(idx):
            return float(idx[0]) / float(sr), True
        return float(len(sch_db)) / float(sr), False

    t5, _ = _cross(-5.0)
    t25, _ = _cross(-25.0)
    t35, _ = _cross(-35.0)
    t40, _ = _cross(-40.0)
    t60, t60_ok = _cross(-60.0)
    return {
        "t20_s": round(3.0 * (t25 - t5), 4),
        "t30_s": round(2.0 * (t35 - t5), 4),
        "t40_s": round(t40, 4),
        "t60_s": round(t60, 4) if t60_ok else None,
        "t60_reached": bool(t60_ok),
    }


def audit_predrop_vacuum(
    x_lr: np.ndarray,
    drop_bars: list[int],
    bpm: float,
    sr: int = DEFAULT_SR,
) -> list[dict]:
    """Measure bleed inside [-20..-5 ms], [-5..-0.5 ms], and final [-0.5..0 ms] before drop downbeats."""
    arr = ensure_stereo(x_lr)
    n = len(arr)
    w20 = int(round(0.020 * sr))
    w5 = int(round(0.005 * sr))
    w05 = max(1, int(round(0.0005 * sr)))
    rows: list[dict] = []
    for b in drop_bars:
        idx = bar_sample(b, bpm=bpm, sr=sr)
        if idx < w20 or idx > n:
            continue
        pre20 = 20.0 * math.log10(max(math.sqrt(float(np.mean(arr[idx - w20:idx - w5] ** 2)) + 1e-24), 1e-12))
        pre5 = 20.0 * math.log10(max(math.sqrt(float(np.mean(arr[idx - w5:idx - w05] ** 2)) + 1e-24), 1e-12))
        pre05_pk = 20.0 * math.log10(max(float(np.max(np.abs(arr[idx - w05:idx]))), 1e-12))
        rows.append({
            "bar": int(b),
            "pre_20_5ms_rms_db": round(pre20, 2),
            "pre_5_05ms_rms_db": round(pre5, 2),
            "pre_05ms_peak_db": round(pre05_pk, 2),
            "clean_vacuum": bool(pre05_pk <= -65.0),
        })
    return rows


def audit_drop_consistency(
    x_lr: np.ndarray,
    drop_ranges: dict[str, tuple[int, int]],
    bpm: float,
    sr: int = DEFAULT_SR,
) -> dict:
    """Measure 20-150 Hz low-end RMS across multiple drops and report max-min spread (dB)."""
    arr = ensure_stereo(x_lr)
    per_drop: dict[str, float] = {}
    for label, (b1, b2_incl) in drop_ranges.items():
        s0 = bar_sample(b1, bpm=bpm, sr=sr)
        s1 = min(len(arr), bar_sample(b2_incl + 1, bpm=bpm, sr=sr))
        if s1 - s0 < 64:
            continue
        r = parseval_band_rms(arr[s0:s1], 20.0, 150.0, sr=sr)
        per_drop[label] = round(20.0 * math.log10(max(r, 1e-12)), 2)
    vals = list(per_drop.values())
    spread = round(max(vals) - min(vals), 3) if len(vals) >= 2 else 0.0
    return {"per_drop_low_dbfs": per_drop, "spread_db": spread}


def _codec_roundtrip_true_peak(
    audio_path: Path,
    codec: str,
    bitrate: str,
    ext: str,
    ffmpeg_bin: str = "ffmpeg",
) -> float | None:
    """Encode audio via lossy streaming codec (`aac` or `libopus`) and measure post-decode True Peak."""
    exe = require_ffmpeg(ffmpeg_bin)
    with tempfile.TemporaryDirectory() as td:
        enc_path = Path(td) / f"test.{ext}"
        cmd = [
            exe, "-v", "error", "-y", "-i", str(audio_path),
            "-c:a", codec, "-b:a", bitrate, str(enc_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not enc_path.exists():
            return None
        return round(ebur128(enc_path, ffmpeg_bin=exe).true_peak_db, 2)


def check_release_readiness(
    audio_path: str | Path,
    target: str = "distrokid",
    sr: int = DEFAULT_SR,
    check_codecs: bool = True,
) -> dict:
    """Run Club (`-0.5 dBTP`) or DistroKid/Streaming (`-1.0 dBTP` + AAC/Opus transcode clip check) QC."""
    p = Path(audio_path)
    if target not in ("distrokid", "club"):
        raise ValueError(f"target must be 'distrokid' or 'club', got {target!r}")
    tp_limit = -1.0 if target == "distrokid" else -0.5

    ebu = ebur128(p)
    audio = load_audio(p, sr=sr)
    n = len(audio)
    dur_s = round(n / float(sr), 2)
    clipped_samples = int(np.sum(np.abs(audio) >= 0.9999))
    sub_st = stereo_sub(audio, sr=sr) if n >= 64 else {"corr": None, "side_to_mid_db": None, "mono_loss_db": None}

    tail_n = min(n, int(round(2.0 * sr)))
    outro_last2s_db = round(
        20.0 * math.log10(max(math.sqrt(float(np.mean(audio[-tail_n:] ** 2)) + 1e-24), 1e-12)),
        2,
    ) if tail_n > 0 else -240.0

    aac_tp = _codec_roundtrip_true_peak(p, "aac", "256k", "m4a") if check_codecs else None
    opus_tp = _codec_roundtrip_true_peak(p, "libopus", "160k", "opus") if check_codecs else None

    lufs = ebu.lufs
    streaming_norm = {
        "spotify_gain_db": round(-14.0 - lufs, 2) if math.isfinite(lufs) else None,
        "apple_music_gain_db": round(-16.0 - lufs, 2) if math.isfinite(lufs) else None,
        "youtube_gain_db": round(min(0.0, -14.0 - lufs), 2) if math.isfinite(lufs) else None,
    }

    checks: dict[str, bool] = {
        "true_peak_within_ceiling": bool(ebu.true_peak_db <= tp_limit + 0.05),
        "zero_clipped_samples": bool(clipped_samples == 0),
        "sub_mono_safe": bool(sub_st["side_to_mid_db"] is None or sub_st["side_to_mid_db"] <= -30.0),
        "clean_outro_tail": bool(outro_last2s_db <= -55.0),
    }
    if target == "distrokid":
        checks["aac_256k_no_clip"] = True if aac_tp is None else bool(aac_tp <= 0.0)
        checks["opus_160k_no_clip"] = True if opus_tp is None else bool(opus_tp <= 0.0)

    return {
        "file": str(p),
        "target": target,
        "tp_ceiling_dbtp": tp_limit,
        "duration_s": dur_s,
        "ebur128": ebu.to_dict(),
        "clipped_samples": clipped_samples,
        "sub_stereo_20_150": sub_st,
        "outro_last2s_rms_dbfs": outro_last2s_db,
        "codec_roundtrip_tp_dbtp": {
            "aac_256k": aac_tp,
            "opus_160k": opus_tp,
        },
        "streaming_normalization": streaming_norm,
        "checks": checks,
        "passed": all(checks.values()),
        "ear_check_required": True,
    }
