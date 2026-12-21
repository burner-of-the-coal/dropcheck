"""Master QC: lag-aligned limiter GR, seams, exit cliffs, pre-drop vacuum, RT60, and release checks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.signal import resample_poly

_log = logging.getLogger(__name__)

from dropcheck.core.beatgrid import bar_sample
from dropcheck.core.cancel import (
    CancelToken,
    JobCancelledError,
    bind_cancel_token,
    get_active_cancel_token,
)
from dropcheck.core.io import (
    DEFAULT_SR,
    count_native_clipped_samples,
    ebur128,
    ensure_stereo,
    load_audio,
    probe_sample_rate,
    require_ffmpeg,
    run_subprocess,
    to_mono,
)
from dropcheck.core.phase import stereo_sub
from dropcheck.core.stems import parseval_band_rms

# Factually accurate lossy streaming codec round-trip matrix:
#   - AAC 256k: Apple Music, YouTube (fallback/iOS), Spotify Web Player
#   - Ogg Vorbis 160k: Spotify Desktop & Mobile (Normal/High tiers; 320k Very High has smaller overshoot)
#   - Opus 160k: YouTube primary web/app delivery
# The second field is the baseline ffmpeg encoder family; for AAC the actual encoder is chosen at run time from
# `AAC_ENCODER_PREFERENCE` (see `select_streaming_encoders`) and recorded in `release_qc["codec_encoders_used"]`.
STREAMING_CODECS: tuple[tuple[str, str, str, str, str], ...] = (
    ("aac_256k", "aac", "256k", "m4a", "AAC 256k (Apple Music / YouTube / Spotify Web)"),
    ("vorbis_160k", "libvorbis", "160k", "ogg", "Ogg Vorbis 160k (Spotify Desktop / Mobile)"),
    ("opus_160k", "libopus", "160k", "opus", "Opus 160k (YouTube)"),
)

# AAC encoder preference, best first: (ffmpeg encoder name, extra ffmpeg args, human description).
# FFmpeg's native `aac` with its default `twoloop` coder + TNS was measured to inject a +4..+6 dB transient
# post-decode True Peak overshoot on hot commercial masters that Apple's own encoder (`aac_at`) does not produce;
# `-aac_coder fast -aac_tns 0` removes most of that encoder artifact, so native `aac` is only used in that mode.
AAC_ENCODER_PREFERENCE: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("aac_at", (), "Apple CoreAudio AAC (AudioToolbox)"),
    ("libfdk_aac", (), "Fraunhofer FDK AAC"),
    ("aac", ("-aac_coder", "fast", "-aac_tns", "0"), "FFmpeg native AAC (-aac_coder fast -aac_tns 0)"),
)

# Release QC tiers (Finding #2): hard technical defects FAIL, mastering headroom guidelines WARN.
TP_METER_TOLERANCE_DB = 0.05  # ffmpeg ebur128 prints True Peak to 0.1 dB; tolerance on the guideline ceiling only
TP_HARD_CLIP_DBTP = 0.0  # source True Peak above this = real inter-sample clipping on playback/DAC -> fail
CODEC_TP_WARN_MAX_DBTP = 1.5  # post-decode overshoot in (0, +1.5] dBTP -> warn; above -> fail
# +1.5 calibrated on 22 commercial masters (Bicep Isles, Jon Hopkins Singularity): every clean -0.4..0.0 dBTP master
# landed at <= +1.4 dBTP after AAC/Vorbis/Opus, while the +2.2..+2.5 dBTP sources (Captain Hook, Noisia, Bicep Siena)
# measured +2.1..+4.3 dBTP post-encode (and already FAIL the source True Peak gate).

# `ffmpeg -encoders` row: type char + 5 flag chars (F S X B D; X = experimental) + name.
_ENCODER_LINE = re.compile(r"^\s*([AVS])([.FSXBD]{5})\s+([^\s=]\S*)")


def parse_ffmpeg_audio_encoders(output: str) -> dict[str, bool]:
    """Parse `ffmpeg -encoders` into `{audio_encoder_name: is_experimental}` using the real `X` flag."""
    found: dict[str, bool] = {}
    for line in output.splitlines():
        m = _ENCODER_LINE.match(line)
        if m and m.group(1) == "A":
            found[m.group(3)] = m.group(2)[2] == "X"
    return found


def select_streaming_encoders(
    available: dict[str, bool],
) -> dict[str, tuple[str, tuple[str, ...]] | None]:
    """Pick the ffmpeg encoder (+ extra args) per `STREAMING_CODECS` key from parsed `ffmpeg -encoders` output.

    Only non-experimental encoders are eligible (ffmpeg refuses experimental ones without `-strict`). AAC follows
    `AAC_ENCODER_PREFERENCE`; Vorbis/Opus require `libvorbis` / `libopus`. `None` = no eligible encoder.
    """
    chosen: dict[str, tuple[str, tuple[str, ...]] | None] = {}
    for key, codec, *_ in STREAMING_CODECS:
        if key == "aac_256k":
            chosen[key] = next(
                ((name, args) for name, args, _desc in AAC_ENCODER_PREFERENCE if available.get(name) is False),
                None,
            )
        else:
            chosen[key] = (codec, ()) if available.get(codec) is False else None
    return chosen


def probe_streaming_encoders(
    ffmpeg_bin: str = "ffmpeg",
    cancel_token: CancelToken | None = None,
) -> tuple[dict[str, tuple[str, tuple[str, ...]] | None], str | None]:
    """Run `ffmpeg -encoders` and select encoders. Returns `(choices, probe_error)`; on error all choices are None."""
    none_choice: dict[str, tuple[str, tuple[str, ...]] | None] = {key: None for key, *_ in STREAMING_CODECS}
    tok = cancel_token or get_active_cancel_token()
    try:
        exe = require_ffmpeg(ffmpeg_bin)
        proc = run_subprocess([exe, "-hide_banner", "-encoders"], text=True, check=False, cancel_token=tok)
    except JobCancelledError:
        raise
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        return none_choice, f"`ffmpeg -encoders` could not run: {exc}"
    if proc.returncode != 0:
        return none_choice, f"`ffmpeg -encoders` exited with code {proc.returncode}"
    available = parse_ffmpeg_audio_encoders(proc.stdout or "")
    if not available:
        return none_choice, "`ffmpeg -encoders` listed no audio encoders (unparseable output)"
    return select_streaming_encoders(available), None


def encoder_choices_from_used(
    encoders_used: dict[str, str | None] | None,
) -> dict[str, tuple[str, tuple[str, ...]] | None]:
    """Reconstruct `(encoder, extra_args)` map from `release_qc['codec_encoders_used']` without re-probing ffmpeg."""
    aac_args = {name: args for name, args, _desc in AAC_ENCODER_PREFERENCE}
    used = encoders_used or {}
    out: dict[str, tuple[str, tuple[str, ...]] | None] = {}
    for key, *_ in STREAMING_CODECS:
        enc = used.get(key)
        if enc is None:
            out[key] = None
        else:
            out[key] = (enc, aac_args.get(enc, ()) if key == "aac_256k" else ())
    return out


def true_peak_tier(tp_dbtp: float, ceiling_dbtp: float) -> str:
    """Source True Peak tier: `pass` within guideline ceiling, `warn` above it but <= 0.0 dBTP, `fail` above 0.0 dBTP."""
    if tp_dbtp <= ceiling_dbtp + TP_METER_TOLERANCE_DB:
        return "pass"
    if tp_dbtp <= TP_HARD_CLIP_DBTP:
        return "warn"
    return "fail"


def codec_tp_tier(tp_dbtp: float) -> str:
    """Post-decode True Peak tier: `pass` <= 0.0, `warn` in (0.0, +1.5], `fail` above +1.5 dBTP."""
    if tp_dbtp <= 0.0:
        return "pass"
    if tp_dbtp <= CODEC_TP_WARN_MAX_DBTP:
        return "warn"
    return "fail"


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

    # Lag alignment via exact FFT cross-correlation over [-max_lag, +max_lag] (~50x faster than Python loop)
    max_lag = min(int(round(max_lag_ms * 1e-3 * sr)), max(1, n_min // 4))
    ref_len = min(n_min, 2 * sr)
    pm = to_mono(pre[:ref_len])
    qm = to_mono(post[:ref_len])
    best_lag = 0
    if ref_len > 2 * max_lag + 32:
        p_c = pm[max_lag:ref_len - max_lag]
        m_len = len(p_c)
        p_n = float(np.linalg.norm(p_c)) + 1e-24
        # Cross-correlation sum_i p_c[i] * qm[i + offset] for offset in [0, 2*max_lag]
        n_fft = 1 << int(math.ceil(math.log2(ref_len + m_len)))
        xc = np.fft.irfft(np.fft.rfft(qm, n=n_fft) * np.conj(np.fft.rfft(p_c, n=n_fft)), n=n_fft)
        dots = xc[:2 * max_lag + 1]
        cs_q2 = np.concatenate([[0.0], np.cumsum(qm * qm)])
        offs = np.arange(0, 2 * max_lag + 1)
        q_norms = np.sqrt(np.maximum(cs_q2[offs + m_len] - cs_q2[offs], 0.0)) + 1e-24
        corrs = dots / (p_n * q_norms)
        best_idx = int(np.argmax(corrs))
        best_lag = best_idx - max_lag

    if best_lag > 0:
        al_pre, al_post = pre[:n_min - best_lag], post[best_lag:]
    elif best_lag < 0:
        al_pre, al_post = pre[-best_lag:], post[:n_min + best_lag]
    else:
        al_pre, al_post = pre, post
    n_al = min(len(al_pre), len(al_post))
    al_pre, al_post = al_pre[:n_al], al_post[:n_al]

    if gain_applied_db is None:
        # Vectorized 10 ms frame RMS estimation from below-threshold active frames (quietest 40%)
        blk10 = max(1, int(round(0.010 * sr)))
        n_b10 = n_al // blk10
        if n_b10 > 0:
            p10 = al_pre[:n_b10 * blk10].reshape(n_b10, blk10, 2)
            q10 = al_post[:n_b10 * blk10].reshape(n_b10, blk10, 2)
            rp10 = np.sqrt(np.mean(p10 * p10, axis=(1, 2)) + 1e-24)
            rq10 = np.sqrt(np.mean(q10 * q10, axis=(1, 2)) + 1e-24)
            active = (rp10 > 1e-3) & (rq10 > 1e-3)
            if np.any(active):
                rp_a = rp10[active]
                g_a = 20.0 * np.log10(rq10[active] / rp_a)
                order = np.argsort(rp_a)
                quiet_k = max(1, int(round(0.40 * len(order))))
                eff_gain_db = float(np.median(g_a[order[:quiet_k]]))
            else:
                eff_gain_db = 0.0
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

    # Vectorized 1 ms RMS gain-reduction statistics (~100x faster than Python loop)
    blk = max(1, int(round(0.001 * sr)))
    n_blk = n_al // blk
    if n_blk > 0:
        pb = pre_g[:n_blk * blk].reshape(n_blk, blk, 2)
        qb = al_post[:n_blk * blk].reshape(n_blk, blk, 2)
        rp = np.sqrt(np.mean(pb * pb, axis=(1, 2)) + 1e-24)
        rq = np.sqrt(np.mean(qb * qb, axis=(1, 2)) + 1e-24)
        mask = rp > 1e-4
        gr_1ms_arr = np.maximum(0.0, 20.0 * np.log10(rp[mask] / rq[mask])) if np.any(mask) else np.zeros(0)
    else:
        gr_1ms_arr = np.zeros(0)

    pk_gr_sample = max(0.0, pk_pre_s - pk_post_s)
    pk_gr_tp = max(0.0, tp_pre - tp_post)
    rms_gr = max(0.0, rms_pre - rms_post)
    c_pre = pk_pre_s - rms_pre
    c_post = pk_post_s - rms_post
    return {
        "effective_gain_db": round(eff_gain_db, 3),
        "gain_estimated": gain_applied_db is None,
        "ceiling_used": gain_applied_db is not None,
        "source": "explicit_premaster",
        "lag_samples": int(best_lag),
        "peak_gr_db": round(max(pk_gr_sample, pk_gr_tp), 3),
        "sample_peak_gr_db": round(pk_gr_sample, 3),
        "true_peak_gr_db": round(pk_gr_tp, 3),
        "rms_gr_db": round(rms_gr, 3),
        "gr_1ms_max_db": round(float(np.max(gr_1ms_arr)) if len(gr_1ms_arr) else 0.0, 3),
        "gr_1ms_99p_db": round(float(np.percentile(gr_1ms_arr, 99.0)) if len(gr_1ms_arr) else 0.0, 3),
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


def _measure_exit_metrics(arr: np.ndarray, cut_idx: int, sr: int) -> dict[str, float]:
    """Measure pre-cut 50 ms / 5 ms RMS, final 0.5 ms peak, and sample jump at `cut_idx`."""
    n = len(arr)
    w50 = max(1, int(round(0.050 * sr)))
    w5 = max(1, int(round(0.005 * sr)))
    w05 = max(1, int(round(0.0005 * sr)))
    s50 = max(0, cut_idx - w50)
    s5 = max(0, cut_idx - w5)
    s05 = max(0, cut_idx - w05)
    pre50_db = 20.0 * math.log10(max(math.sqrt(float(np.mean(arr[s50:cut_idx] ** 2)) + 1e-24), 1e-12))
    pre5_db = 20.0 * math.log10(max(math.sqrt(float(np.mean(arr[s5:cut_idx] ** 2)) + 1e-24), 1e-12))
    pre05_pk_db = 20.0 * math.log10(max(float(np.max(np.abs(arr[s05:cut_idx]))), 1e-12))
    if cut_idx < n:
        jmp = float(np.max(np.abs(arr[cut_idx] - arr[cut_idx - 1])))
    else:
        jmp = float(np.max(np.abs(arr[-1])))
    return {
        "pre_50ms_db": round(pre50_db, 2),
        "pre_5ms_db": round(pre5_db, 2),
        "pre_05ms_pk_db": round(pre05_pk_db, 2),
        "jmp": round(jmp, 5),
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
    w20 = int(round(0.020 * sr))
    w200 = int(round(0.200 * sr))
    candidates = bars_subset if bars_subset is not None else tuple(range(2, n_bars + 1))
    hits: list[dict] = []
    for b in candidates:
        idx = bar_sample(b, bpm=bpm, sr=sr)
        if idx < w50 or idx + w200 > n:
            continue
        m = _measure_exit_metrics(arr, idx, sr=sr)
        post_db = 20.0 * math.log10(max(math.sqrt(float(np.mean(arr[idx + w20:idx + w200] ** 2)) + 1e-24), 1e-12))
        is_unfade_silent = (
            (m["pre_50ms_db"] > -55.0)
            and (post_db < -75.0)
            and (m["pre_05ms_pk_db"] > (m["pre_50ms_db"] - 18.0))
        )
        if is_unfade_silent or (m["jmp"] > jmp_thresh):
            hits.append({
                "bar": int(b),
                "pre_50ms_db": m["pre_50ms_db"],
                "pre_05ms_pk_db": m["pre_05ms_pk_db"],
                "post_20_200ms_db": round(post_db, 2),
                "jmp": m["jmp"],
                "unfade_to_silence": bool(is_unfade_silent),
            })
    return hits


def detect_outro_abrupt_exit(x_lr: np.ndarray, sr: int = DEFAULT_SR) -> dict:
    """Detect true hard cuts or discontinuities at a track's ending without false-failing smooth fades.

    Uses the same physical pre-cut RMS/peak/step discontinuity metrics as `detect_unfade_exits`:
      - Skips trailing digital silence (< -80 dBFS) to locate the effective audio end `end_idx`.
      - Flags an internal hard cut before trailing silence when active audio (`> -45 dBFS`) drops
        to silence without fading (`pre_05ms_pk_db > pre_50ms_db - 15 dB` and `> -42 dBFS`) or with
        a step jump `> 0.015` (`-36.5 dBFS`).
      - Flags an abrupt EOF hard cut when audio runs to EOF with a step jump `> 0.015` OR loud
        un-faded signal right up to the final 0.5 ms (`pre_50ms_db > -35 dBFS`, `pre_5ms_db > pre_50ms_db - 6 dB`,
        `pre_05ms_pk_db > pre_50ms_db - 10 dB`, and `pre_05ms_pk_db > -35 dBFS`).
      - Smooth reverb/ambient fade-outs pass even when overall last-2s RMS is loud (> -28 dBFS).
    """
    arr = ensure_stereo(x_lr)
    n = len(arr)
    if n < 16:
        return {
            "abrupt_exit": False,
            "reason": "too_short",
            "trailing_silence_ms": 0.0,
            "pre_50ms_db": -240.0,
            "pre_5ms_db": -240.0,
            "pre_05ms_pk_db": -240.0,
            "exit_jump": 0.0,
        }

    # Scan backward in 2-second chunks to find last active sample (>= -80 dBFS) without allocating full-track abs()
    chunk = max(1, int(round(2.0 * sr)))
    end_idx: int | None = None
    pos = n
    while pos > 0:
        s0 = max(0, pos - chunk)
        abs_chunk = np.max(np.abs(arr[s0:pos]), axis=1)
        active = np.where(abs_chunk >= 1e-4)[0]
        if len(active) > 0:
            end_idx = s0 + int(active[-1]) + 1
            break
        pos = s0

    if end_idx is None:
        return {
            "abrupt_exit": False,
            "reason": "silent",
            "trailing_silence_ms": round(n * 1000.0 / float(sr), 1),
            "pre_50ms_db": -240.0,
            "pre_5ms_db": -240.0,
            "pre_05ms_pk_db": -240.0,
            "exit_jump": 0.0,
        }

    trail_ms = round((n - end_idx) * 1000.0 / float(sr), 1)
    m = _measure_exit_metrics(arr, end_idx, sr=sr)
    pre50 = m["pre_50ms_db"]
    pre5 = m["pre_5ms_db"]
    pk05 = m["pre_05ms_pk_db"]
    jmp = m["jmp"]

    if trail_ms >= 20.0:
        unfade_cut = (pre50 > -45.0) and (pk05 > (pre50 - 15.0)) and (pk05 > -42.0)
        hard_step = jmp > 0.015
        abrupt = bool(unfade_cut or hard_step)
        reason = "hard_cut_before_silence" if abrupt else "clean_fade_to_silence"
    else:
        hard_step = jmp > 0.015
        unfade_eof = (
            (pre50 > -35.0)
            and (pre5 > (pre50 - 6.0))
            and (pk05 > (pre50 - 10.0))
            and (pk05 > -35.0)
        )
        abrupt = bool(hard_step or unfade_eof)
        if abrupt:
            reason = "hard_cut_at_eof"
        elif pk05 <= -55.0:
            reason = "clean_fade_to_eof"
        else:
            reason = "quiet_tail_or_fade"

    return {
        "abrupt_exit": abrupt,
        "reason": reason,
        "trailing_silence_ms": trail_ms,
        "pre_50ms_db": pre50,
        "pre_5ms_db": pre5,
        "pre_05ms_pk_db": pk05,
        "exit_jump": jmp,
    }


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


EncoderChoice = tuple[str, tuple[str, ...]]


def _encoder_desc(name: str | None) -> str:
    """Human description of an ffmpeg encoder name used for a streaming codec gate."""
    for enc, _args, desc in AAC_ENCODER_PREFERENCE:
        if enc == name:
            return f"{enc}: {desc}"
    return str(name)


def _codec_roundtrip_true_peak(
    audio_path: Path,
    codec: str,
    bitrate: str,
    ext: str,
    ffmpeg_bin: str = "ffmpeg",
    cancel_token: CancelToken | None = None,
    extra_args: tuple[str, ...] = (),
) -> float | None:
    """Encode audio via a lossy streaming encoder (e.g. `aac_at`, `libvorbis`, `libopus`) and measure post-decode True Peak.

    Strips embedded album-art video streams (`-vn -sn -dn`) and resamples to 48 kHz stereo (`-ar 48000 -ac 2`)
    so commercial FLACs with cover art and 96/192 kHz hi-res masters encode cleanly just like streaming pipelines.
    `extra_args` are encoder options placed after `-c:a` (e.g. `-aac_coder fast -aac_tns 0` for native `aac`).
    Returns None when the encode fails (the caller reports it explicitly).
    """
    exe = require_ffmpeg(ffmpeg_bin)
    tok = cancel_token or get_active_cancel_token()
    with bind_cancel_token(tok):
        with tempfile.TemporaryDirectory() as td:
            enc_path = Path(td) / f"test.{ext}"
            cmd = [
                exe, "-v", "error", "-y", "-i", str(audio_path),
                "-vn", "-sn", "-dn",
                "-ar", "48000", "-ac", "2",
                "-c:a", codec, *extra_args, "-b:a", bitrate, str(enc_path),
            ]
            proc = run_subprocess(cmd, text=True, check=False, cancel_token=tok)
            if proc.returncode != 0 or not enc_path.exists():
                return None
            return round(ebur128(enc_path, ffmpeg_bin=exe).true_peak_db, 2)


def run_streaming_codec_checks(
    audio_path: str | Path,
    *,
    on_codec_done: Callable[[str, float | None, dict[str, float | None]], None] | None = None,
    cancel_token: CancelToken | None = None,
    ffmpeg_bin: str = "ffmpeg",
    encoders: dict[str, EncoderChoice | None] | None = None,
    probe_meta: dict[str, object] | None = None,
) -> dict[str, float | None]:
    """Run parallel AAC 256k, Ogg Vorbis 160k, and Opus 160k round-trip True Peak checks.

    `encoders` maps codec key -> `(ffmpeg encoder, extra args)`. Keys without an eligible encoder are not encoded; they
    report None immediately (and still fire `on_codec_done`). When `encoders` is omitted, probes `ffmpeg -encoders`:
    callers that need structured probe diagnostics (`encoders_used` and `probe_error`) should pass either pre-probed
    `encoders=` or `probe_meta={}`; if `probe_meta` is omitted and probing fails, a warning is logged.
    """
    p = Path(audio_path)
    tok = cancel_token or get_active_cancel_token()
    if tok is not None:
        tok.check()
    probe_err: str | None = None
    if encoders is None:
        encoders, probe_err = probe_streaming_encoders(ffmpeg_bin, cancel_token=tok)
    if probe_meta is not None:
        probe_meta["encoders_used"] = {
            key: (encoders[key][0] if encoders.get(key) is not None else None)
            for key, *_ in STREAMING_CODECS
        }
        probe_meta["probe_error"] = probe_err
    elif probe_err is not None:
        _log.warning("Streaming codec encoder probe failed (pass probe_meta={} to capture): %s", probe_err)

    results: dict[str, float | None] = {key: None for key, *_ in STREAMING_CODECS}
    runnable = [
        (key, encoders[key], bitrate, ext)
        for key, _codec, bitrate, ext, _ in STREAMING_CODECS
        if encoders.get(key) is not None
    ]
    for key, *_ in STREAMING_CODECS:
        if encoders.get(key) is None and on_codec_done is not None:
            on_codec_done(key, None, dict(results))
    if not runnable:
        return results
    with ThreadPoolExecutor(max_workers=len(runnable)) as pool:
        fut_to_key = {
            pool.submit(_codec_roundtrip_true_peak, p, enc[0], bitrate, ext, ffmpeg_bin, tok, tuple(enc[1])): key
            for key, enc, bitrate, ext in runnable
        }
        try:
            for fut in as_completed(fut_to_key):
                key = fut_to_key[fut]
                tp = fut.result()
                results[key] = tp
                if on_codec_done is not None:
                    on_codec_done(key, tp, dict(results))
        except Exception:
            for f in fut_to_key:
                f.cancel()
            raise
    return results


def _build_codec_gate_entries(
    codec_tps: dict[str, float | None],
    *,
    run_codecs: bool,
    pending_keys: set[str],
    encoders_used: dict[str, str | None] | None,
    probe_error: str | None,
) -> tuple[dict[str, bool], list[dict]]:
    """Codec gates: post-decode TP <= 0.0 pass, (0.0, +1.5] warn, > +1.5 fail; `checks[id] = status != 'fail'`."""
    checks_c: dict[str, bool] = {}
    details_c: list[dict] = []
    for key, codec, _, _, label in STREAMING_CODECS:
        gate_id = f"{key}_no_clip"
        enc = (encoders_used or {}).get(key)
        enc_txt = f" via {_encoder_desc(enc)}" if enc else ""
        if key in pending_keys:
            checks_c[gate_id] = True
            details_c.append({
                "id": gate_id,
                "label": label,
                "passed": True,
                "status": "pending",
                "applicable": True,
                "encoder": enc,
                "detail": f"Encoding{enc_txt} & measuring post-decode True Peak in background...",
            })
            continue
        tp = codec_tps.get(key)
        if tp is None:
            checks_c[gate_id] = True
            if not run_codecs:
                why = "Codec check skipped"
            elif probe_error:
                why = f"Encoder unavailable: {probe_error}"
            elif encoders_used is None:
                why = "Encoder unavailable or encode failed in local ffmpeg (encoder selection not recorded)"
            elif enc is None:
                family = "AAC (aac_at / libfdk_aac / aac)" if key == "aac_256k" else codec
                why = f"Encoder unavailable in local ffmpeg: no non-experimental {family} encoder listed by `ffmpeg -encoders`"
            else:
                why = f"Encode / decode with {_encoder_desc(enc)} failed in local ffmpeg — no measurement"
            details_c.append({
                "id": gate_id,
                "label": label,
                "passed": True,
                "status": "info",
                "applicable": False,
                "encoder": enc,
                "detail": why,
            })
            continue
        tier = codec_tp_tier(tp)
        ok = tier != "fail"
        checks_c[gate_id] = ok
        if tier == "pass":
            msg = "within 0.0 dBTP"
        elif tier == "warn":
            msg = (
                f"mild lossy inter-sample overshoot (0.0 to +{CODEC_TP_WARN_MAX_DBTP:.1f} dBTP), typical of "
                "-0.1..-0.3 dBTP commercial masters; pull the limiter ceiling toward -1.0 dBTP to eliminate"
            )
        else:
            msg = (
                f"heavy post-encode clipping risk (> +{CODEC_TP_WARN_MAX_DBTP:.1f} dBTP); lower the master True Peak "
                "ceiling for the streaming master"
            )
        details_c.append({
            "id": gate_id,
            "label": label,
            "passed": ok,
            "status": tier,
            "applicable": True,
            "encoder": enc,
            "detail": f"Post-encode True Peak = {tp:+.2f} dBTP{enc_txt} — {msg}",
        })
    return checks_c, details_c


def apply_codec_results(
    rel: dict,
    codec_tps: dict[str, float | None],
    *,
    pending_keys: set[str] | None = None,
    run_codecs: bool = True,
    encoders_used: dict[str, str | None] | None = None,
    probe_error: str | None = None,
) -> dict:
    """Merge streaming codec round-trip results into an existing `check_release_readiness` dict.

    `encoders_used` (codec key -> ffmpeg encoder name) defaults to `rel["codec_encoders_used"]`. Overall `passed`
    fails only on gates whose status is `fail` (`warn` / `info` / `pending` do not fail the release).
    """
    pending = set(pending_keys or ())
    updated = dict(rel)
    merged_tps = {key: codec_tps.get(key) for key, *_ in STREAMING_CODECS}
    updated["codec_roundtrip_tp_dbtp"] = merged_tps
    enc_used = encoders_used if encoders_used is not None else rel.get("codec_encoders_used")
    if enc_used is not None:
        updated["codec_encoders_used"] = {key: enc_used.get(key) for key, *_ in STREAMING_CODECS}
    eff_probe_err = probe_error if probe_error is not None else rel.get("codec_encoder_probe_error")
    if eff_probe_err is not None or "codec_encoder_probe_error" in rel:
        updated["codec_encoder_probe_error"] = eff_probe_err

    codec_gate_ids = {f"{key}_no_clip" for key, *_ in STREAMING_CODECS}
    base_checks = {k: v for k, v in (rel.get("checks") or {}).items() if k not in codec_gate_ids}
    base_details = [g for g in (rel.get("gate_details") or []) if g.get("id") not in codec_gate_ids]

    if rel.get("target") == "distrokid":
        c_checks, c_details = _build_codec_gate_entries(
            merged_tps,
            run_codecs=run_codecs,
            pending_keys=pending,
            encoders_used=enc_used,
            probe_error=eff_probe_err,
        )
        base_checks.update(c_checks)
        base_details.extend(c_details)

    updated["checks"] = base_checks
    updated["gate_details"] = base_details
    updated["codecs_pending"] = bool(rel.get("target") == "distrokid" and len(pending) > 0)
    updated["codecs_checked"] = bool(
        run_codecs and any(merged_tps.get(key) is not None for key, *_ in STREAMING_CODECS)
    )
    updated["passed"] = all(base_checks.values())
    return updated


def check_release_readiness(
    audio_path: str | Path,
    target: str = "distrokid",
    sr: int = DEFAULT_SR,
    check_codecs: bool = True,
    preloaded_audio: np.ndarray | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
    defer_codecs: bool = False,
) -> dict:
    """Run Streaming (`-1.0 dBTP` engineering guideline + parallel AAC/Vorbis/Opus check) or Club (`-0.5 dBTP` guideline) QC.

    Empirically calibrated against 20 diverse commercial masters (psytrance, progressive, 24-bit remasters, live & LP):
      - Engineering ceilings: `-1.0 dBTP` (streaming) and `-0.5 dBTP` (club/DJ WAV) are mastering headroom guidelines
        (with a `+0.05 dB` ffmpeg ebur128 rounding tolerance) to prevent DAC/codec inter-sample clipping, not official
        distributor or CDJ rejection rules. Hard technical defects FAIL; guideline misses WARN (`true_peak_tier`):
          * `pass`: `tp <= ceiling (+0.05)`
          * `warn`: `ceiling < tp <= 0.0 dBTP` (fine for playback, minor lossy inter-sample overshoot risk)
          * `fail`: `tp > 0.0 dBTP` (real inter-sample clipping)
      - Lossy round-trip gates (`aac_256k` / `vorbis_160k` / `opus_160k`): post-decode `tp <= 0.0` pass,
        `0.0 < tp <= +1.5` warn, `tp > +1.5` fail. The AAC encoder is picked from `AAC_ENCODER_PREFERENCE`
        (`aac_at` -> `libfdk_aac` -> native `aac -aac_coder fast -aac_tns 0`) and recorded in `codec_encoders_used`.
      - `checks[gate] = status != "fail"`; `core_passed` / `passed` fail only on `fail` (never on `warn` / `info`).
      - Sub-bass mono gate (`20–100 Hz`) uses a single coherent physical metric — `mono_loss_db`
        (algebraically 1-to-1 with `Side/Mid` via `mono_loss_db = -10*log10(1 + 10**(sm_db/10))`), gated by
        meaningful sub energy (`sub_20_100_dbfs > -48 dBFS` and within `32 dB` of fullband RMS):
          * `clean` (PASS): `mono_loss_db >= -0.25 dB` (`Side/Mid <= -12.3 dB`)
          * `warn`  (PASS + INFO warmth note): `-1.00 dB <= mono_loss_db < -0.25 dB` (`Side/Mid` in `(-12.3, -5.9] dB`)
          * `fail`  (FAIL): `mono_loss_db < -1.00 dB` (`Side/Mid > -5.9 dB`, losing >20% sub power in mono) or `corr < 0.0`
      - Track ending check (`detect_outro_abrupt_exit`) detects real discontinuities / unfaded hard cuts on full tracks
        (`>= 30s`) in streaming mode so loud smooth reverb/ambient fade-outs pass while true hard cuts fail.
      - Club target skips lossy codec transcoding (Club WAVs are lossless).
      - When `defer_codecs=True`, returns core checks immediately with `codecs_pending=True` so callers can stream
        live codec updates in the background via `run_streaming_codec_checks` + `apply_codec_results`.
    """
    p = Path(audio_path)
    if target not in ("distrokid", "club"):
        raise ValueError(f"target must be 'distrokid' or 'club', got {target!r}")
    tp_limit = -1.0 if target == "distrokid" else -0.5

    if progress_cb:
        progress_cb(18, "Measuring EBU R128 loudness & True Peak...")
    ebu = ebur128(p)

    if preloaded_audio is not None:
        audio = ensure_stereo(preloaded_audio)
    else:
        if progress_cb:
            progress_cb(30, "Decoding audio for peak, sub-mono & exit analysis...")
        audio = load_audio(p, sr=sr)

    n = len(audio)
    dur_s = round(n / float(sr), 2)
    native_sr = probe_sample_rate(p)
    if native_sr is not None and native_sr == sr:
        clipped_samples = int(np.sum(np.abs(audio) >= 0.9999))
    else:
        # Avoid resampling attenuation hiding single-sample clips in 44.1 / 88.2 / 96 kHz sources
        clipped_samples = count_native_clipped_samples(p)
    sub_st_150 = stereo_sub(audio, sr=sr, band=(20.0, 150.0)) if n >= 64 else {"corr": None, "side_to_mid_db": None, "mono_loss_db": None}
    sub_st_100 = stereo_sub(audio, sr=sr, band=(20.0, 100.0)) if n >= 64 else {"corr": None, "side_to_mid_db": None, "mono_loss_db": None}

    full_rms = math.sqrt(float(np.mean(audio * audio)) + 1e-24) if n > 0 else 0.0
    # Exact parallelogram stereo RMS of 20-100 Hz from stereo_sub (avoids slow full-track non-pow2 rfft)
    sub100_rms = math.hypot(
        float(sub_st_100.get("mid_rms") or 0.0),
        float(sub_st_100.get("side_rms") or 0.0),
    )
    sub100_dbfs = 20.0 * math.log10(max(sub100_rms, 1e-12))
    sub100_rel_db = 20.0 * math.log10(max(sub100_rms, 1e-12) / max(full_rms, 1e-12)) if full_rms > 0.0 else -240.0

    tail_n = min(n, int(round(2.0 * sr)))
    outro_last2s_db = round(
        20.0 * math.log10(max(math.sqrt(float(np.mean(audio[-tail_n:] ** 2)) + 1e-24), 1e-12)),
        2,
    ) if tail_n > 0 else -240.0
    outro_exit = detect_outro_abrupt_exit(audio, sr=sr)

    lufs = ebu.lufs
    streaming_norm = {
        "spotify_gain_db": round(-14.0 - lufs, 2) if math.isfinite(lufs) else None,
        "apple_music_gain_db": round(-16.0 - lufs, 2) if math.isfinite(lufs) else None,
        "youtube_gain_db": round(min(0.0, -14.0 - lufs), 2) if math.isfinite(lufs) else None,
    }

    # Single coherent physical sub-bass mono gate on true sub band (20-100 Hz)
    sm100 = sub_st_100.get("side_to_mid_db")
    corr100 = sub_st_100.get("corr")
    loss100 = sub_st_100.get("mono_loss_db")
    has_sub = bool(loss100 is not None and sub100_dbfs > -48.0 and sub100_rel_db > -32.0)
    if not has_sub:
        sub_mono_safe = True
        sub_mono_tier = "no_sub"
    elif (loss100 < -1.00) or (corr100 is not None and corr100 < 0.0):
        sub_mono_safe = False
        sub_mono_tier = "fail"
    elif loss100 < -0.25:
        sub_mono_safe = True
        sub_mono_tier = "warn"
    else:
        sub_mono_safe = True
        sub_mono_tier = "clean"

    # Real discontinuity / abrupt-exit outro gate (replaces naive -28 dBFS level heuristic)
    outro_applicable = bool(target == "distrokid" and dur_s >= 30.0)
    outro_abrupt_cut = bool(outro_exit["abrupt_exit"])
    outro_quiet_ambience = bool((not outro_abrupt_cut) and outro_last2s_db > -55.0)

    tp_tier = true_peak_tier(ebu.true_peak_db, tp_limit)
    tp_ok = tp_tier != "fail"
    clips_ok = bool(clipped_samples == 0)
    outro_ok = (not outro_abrupt_cut) if outro_applicable else True

    checks: dict[str, bool] = {
        "true_peak_within_ceiling": tp_ok,
        "zero_clipped_samples": clips_ok,
        "sub_mono_safe": bool(sub_mono_safe),
        "clean_outro_tail": outro_ok,
    }

    if sub_mono_tier == "no_sub":
        sub_detail = "Minimal 20–100 Hz sub-bass energy detected — mono safe"
    elif sub_mono_tier == "clean":
        sub_detail = f"20–100 Hz mono loss = {loss100:+.2f} dB (Side/Mid {sm100:+.1f} dB, corr {corr100:+.2f}) — tight mono lock"
    elif sub_mono_tier == "warn":
        sub_detail = f"20–100 Hz mono loss = {loss100:+.2f} dB (Side/Mid {sm100:+.1f} dB, corr {corr100:+.2f}) — safe, mild stereo warmth"
    else:
        sub_detail = f"20–100 Hz mono loss = {loss100:+.2f} dB (Side/Mid {sm100:+.1f} dB, corr {corr100:+.2f}) — exceeds 1.0 dB mono-collapse threshold"

    if not outro_applicable:
        outro_detail = (
            f"Info only: DJ/Club WAVs often end on a beat (last 2s RMS = {outro_last2s_db:+.1f} dBFS)"
            if target == "club"
            else f"Skipped on short excerpt ({dur_s:.1f}s < 30s)"
        )
    elif outro_abrupt_cut:
        where = "before trailing silence" if outro_exit["reason"] == "hard_cut_before_silence" else "at end of file"
        outro_detail = (
            f"Unfaded hard cut {where} (final 50 ms = {outro_exit['pre_50ms_db']:+.1f} dBFS, "
            f"0.5 ms peak = {outro_exit['pre_05ms_pk_db']:+.1f} dBFS, jump = {outro_exit['exit_jump']:.4f})"
        )
    elif outro_quiet_ambience:
        outro_detail = (
            f"Smooth fade / tail detected (final 0.5 ms peak = {outro_exit['pre_05ms_pk_db']:+.1f} dBFS, "
            f"jump = {outro_exit['exit_jump']:.4f}; last 2s RMS = {outro_last2s_db:+.1f} dBFS)"
        )
    else:
        outro_detail = (
            f"Clean fade to silence (trailing silence {outro_exit['trailing_silence_ms']:.0f} ms, "
            f"last 2s RMS = {outro_last2s_db:+.1f} dBFS)"
        )

    tp_label = (
        "True Peak Headroom Guideline (Streaming <= -1.0 dBTP)"
        if target == "distrokid"
        else "True Peak Headroom Guideline (Club / DJ WAV <= -0.5 dBTP)"
    )
    if tp_tier == "pass":
        tp_detail = (
            f"{ebu.true_peak_db:+.2f} dBTP (engineering guideline <= {tp_limit:.1f} dBTP, +0.05 dB meter tolerance, to leave headroom for "
            f"{'lossy encoders & DACs' if target == 'distrokid' else 'CDJ/DAC reconstruction'})"
        )
    elif tp_tier == "warn":
        tp_detail = (
            f"{ebu.true_peak_db:+.2f} dBTP — above the {tp_limit:.1f} dBTP headroom guideline but not clipping "
            f"(<= 0.0 dBTP): fine for playback, minor inter-sample overshoot risk after "
            f"{'lossy encoding' if target == 'distrokid' else 'CDJ/DAC reconstruction or later lossy encoding'}"
        )
    else:
        tp_detail = (
            f"{ebu.true_peak_db:+.2f} dBTP — inter-sample peaks exceed 0.0 dBTP (real clipping on DAC / lossy playback); "
            f"engineering guideline <= {tp_limit:.1f} dBTP"
        )

    gate_details: list[dict] = [
        {
            "id": "true_peak_within_ceiling",
            "label": tp_label,
            "passed": tp_ok,
            "status": tp_tier,
            "applicable": True,
            "detail": tp_detail,
        },
        {
            "id": "zero_clipped_samples",
            "label": "Zero Full-Scale Digital Clips in Source",
            "passed": clips_ok,
            "status": "pass" if clips_ok else "fail",
            "applicable": True,
            "detail": "0 samples at 0.0 dBFS" if clipped_samples == 0 else f"{clipped_samples} samples hit 0.0 dBFS",
        },
        {
            "id": "sub_mono_safe",
            "label": "Sub-Bass Mono Compatibility (20–100 Hz)",
            "passed": bool(sub_mono_safe),
            "status": "pass" if sub_mono_safe else "fail",
            "applicable": True,
            "detail": sub_detail,
        },
        {
            "id": "clean_outro_tail",
            "label": "Track Ending Discontinuity / Fade-Out",
            "passed": outro_ok,
            "status": ("pass" if outro_ok else "fail") if outro_applicable else "info",
            "applicable": outro_applicable,
            "detail": outro_detail,
        },
    ]

    run_codecs = bool(check_codecs and target == "distrokid")
    if run_codecs:
        encoder_choices, probe_err = probe_streaming_encoders(cancel_token=get_active_cancel_token())
    else:
        encoder_choices, probe_err = {key: None for key, *_ in STREAMING_CODECS}, None
    base_rel: dict = {
        "file": str(p),
        "target": target,
        "tp_ceiling_dbtp": tp_limit,
        "true_peak_tier": tp_tier,
        "duration_s": dur_s,
        "ebur128": ebu.to_dict(),
        "clipped_samples": clipped_samples,
        "sub_stereo_20_100": sub_st_100,
        "sub_stereo_20_150": sub_st_150,
        "sub_mono_tier": sub_mono_tier,
        "outro_last2s_rms_dbfs": outro_last2s_db,
        "outro_exit": outro_exit,
        "outro_check_applicable": outro_applicable,
        "outro_quiet_ambience": outro_quiet_ambience,
        "core_passed": all(checks.values()),
        "codecs_checked": False,
        "codecs_pending": False,
        "codec_roundtrip_tp_dbtp": {key: None for key, *_ in STREAMING_CODECS},
        # ffmpeg encoder actually used per codec key (None = not run: club / --no-codecs / no eligible encoder)
        "codec_encoders_used": {
            key: (choice[0] if choice is not None else None) for key, choice in encoder_choices.items()
        },
        "codec_encoder_probe_error": probe_err,
        "streaming_normalization": streaming_norm,
        "checks": checks,
        "gate_details": gate_details,
        "passed": all(checks.values()),
        "ear_check_required": True,
    }

    if run_codecs and defer_codecs:
        return apply_codec_results(
            base_rel,
            {key: None for key, *_ in STREAMING_CODECS},
            pending_keys={key for key, *_ in STREAMING_CODECS},
            run_codecs=True,
        )

    if run_codecs:
        if progress_cb:
            progress_cb(50, "Testing AAC 256k, Ogg Vorbis 160k & Opus 160k in parallel...")
        codec_tps = run_streaming_codec_checks(p, encoders=encoder_choices)
        return apply_codec_results(base_rel, codec_tps, pending_keys=set(), run_codecs=True)

    return apply_codec_results(
        base_rel,
        {key: None for key, *_ in STREAMING_CODECS},
        pending_keys=set(),
        run_codecs=False,
    )
