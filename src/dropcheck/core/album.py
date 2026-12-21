"""EP / Album Mastering Consistency Mode.

Strictly black-box, DAW-agnostic album consistency checker with zero invented genre curves.
Every audio track in a folder is measured and compared strictly against the album's own median
across LUFS, PLR, True Peak, 20-150 Hz sub share, 2.5-16 kHz vs 20-150 Hz brightness tilt,
and calibrated 20-100 Hz sub-bass mono safety tier, alongside per-track release QC.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.fft import next_fast_len, rfft, rfftfreq

from dropcheck import __version__
from dropcheck.core.cancel import (
    CancelToken,
    JobCancelledError,
    bind_cancel_token,
    get_active_cancel_token,
)
from dropcheck.core.io import DEFAULT_SR, ensure_stereo, load_audio
from dropcheck.core.master_qc import check_release_readiness
from dropcheck.core.pipeline import AUDIO_EXTS, ProgressCb
from dropcheck.core.stems import parseval_band_rms

VALID_PROFILES: tuple[str, ...] = ("distrokid", "club")

# Engineering-calibrated album consistency outlier thresholds strictly vs the folder's own median.
# Never compared against genre curves or fixed musical targets.
OUTLIER_THRESHOLDS: dict[str, float] = {
    "lufs_i": 2.0,          # +/- 2.0 LU integrated loudness deviation from album median
    "plr_db": 2.5,          # +/- 2.5 dB Peak-to-Loudness Ratio deviation from album median
    "true_peak_dbtp": 1.5,  # +/- 1.5 dB True Peak deviation from album median
    "sub_share_db": 3.0,    # +/- 3.0 dB (2x power share) 20-150 Hz energy share vs full-band RMS
    "hi_minus_low_db": 4.0, # +/- 4.0 dB (2500-16000 Hz minus 20-150 Hz) brightness tilt deviation
}

_SUB_TIER_RANK: dict[str, int] = {
    "no_sub": 0,
    "clean": 0,
    "warn": 1,
    "fail": 2,
}

EAR_CHECK_GUIDANCE = (
    "Album-median comparisons flag statistical outliers strictly against this folder's own tracks "
    "(zero genre target curves). Quiet ambient intros, interludes, acoustic tracks, or intentionally "
    "dynamic arrangements will legitimately differ from the album median — always audition track "
    "transitions in sequence and verify by ear."
)

_SILENCE_RMS = 1e-12


def _finite_float(val: Any, ndigits: int = 2) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy scalars and replace non-finite floats with None for strict JSON."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _list_album_tracks(folder: Path) -> list[Path]:
    """Return sorted supported audio files directly inside `folder` (excluding hidden dotfiles)."""
    return sorted(
        (
            p
            for p in folder.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in AUDIO_EXTS
        ),
        key=lambda p: p.name,
    )


def _measure_band_rms_pair(
    audio_lr: np.ndarray,
    sr: int = DEFAULT_SR,
) -> tuple[float, float, float]:
    """Compute `(full_rms, rms_20_150, rms_2500_16000)` via exact Parseval DFT.

    Uses `parseval_band_rms` directly for short signals (`<= 262144` samples) and a single
    zero-padded `scipy.fft.next_fast_len` Parseval pass for long full-length masters so prime
    track lengths stay O(N log N) and exact to Parseval energy conservation.
    """
    arr = ensure_stereo(audio_lr)
    n = len(arr)
    if n < 16:
        return 0.0, 0.0, 0.0
    full_rms = math.sqrt(float(np.mean(arr * arr)))
    if full_rms <= _SILENCE_RMS:
        return 0.0, 0.0, 0.0

    if n <= 262144:
        lo_rms = parseval_band_rms(arr, 20.0, 150.0, sr=sr)
        hi_rms = parseval_band_rms(arr, 2500.0, 16000.0, sr=sr)
        return full_rms, lo_rms, hi_rms

    m = int(next_fast_len(n, real=True))
    freqs = rfftfreq(m, 1.0 / float(sr))
    weights = np.full(len(freqs), 2.0, dtype=np.float64)
    weights[0] = 1.0
    if m % 2 == 0:
        weights[-1] = 1.0
    m_lo = (freqs >= 20.0) & (freqs < 150.0)
    m_hi = (freqs >= 2500.0) & (freqs < 16000.0)
    w_lo = weights[m_lo]
    w_hi = weights[m_hi]
    has_lo = bool(np.any(m_lo))
    has_hi = bool(np.any(m_hi))

    scale = 1.0 / (float(m) * float(n))
    p_lo = 0.0
    p_hi = 0.0
    for ch in range(2):
        spec = rfft(arr[:, ch], n=m)
        if has_lo:
            s_lo = spec[m_lo]
            p_lo += float(np.sum(w_lo * (s_lo.real * s_lo.real + s_lo.imag * s_lo.imag))) * scale
        if has_hi:
            s_hi = spec[m_hi]
            p_hi += float(np.sum(w_hi * (s_hi.real * s_hi.real + s_hi.imag * s_hi.imag))) * scale

    lo_rms = math.sqrt(max(0.5 * p_lo, 1e-24))
    hi_rms = math.sqrt(max(0.5 * p_hi, 1e-24))
    return full_rms, lo_rms, hi_rms


def _median_or_none(vals: list[float], ndigits: int = 2) -> float | None:
    if not vals:
        return None
    return round(float(np.median(vals)), ndigits)


def _spread_or_none(vals: list[float], ndigits: int = 2) -> dict[str, float] | None:
    if not vals:
        return None
    lo = float(np.min(vals))
    hi = float(np.max(vals))
    return {
        "min": round(lo, ndigits),
        "max": round(hi, ndigits),
        "range": round(hi - lo, ndigits),
    }


def _median_sub_mono_tier(tiers: list[str]) -> str | None:
    if not tiers:
        return None
    ranks = [_SUB_TIER_RANK.get(t, 0) for t in tiers]
    med = float(np.median(ranks))
    if med >= 1.5:
        return "fail"
    if med >= 0.75:
        return "warn"
    if any(t == "clean" for t in tiers):
        return "clean"
    return "no_sub"


def _format_outlier_detail(
    metric: str,
    val: float,
    med: float,
    delta: float,
    thresh: float,
) -> str:
    if metric == "lufs_i":
        side = "louder" if delta > 0 else "quieter"
        return f"Integrated loudness {val:.2f} LUFS is {abs(delta):.2f} LU {side} than album median {med:.2f} LUFS (threshold +/-{thresh:.1f} LU)"
    if metric == "plr_db":
        side = "more dynamic" if delta > 0 else "more compressed/limited"
        return f"PLR {val:.2f} dB is {abs(delta):.2f} dB {side} than album median {med:.2f} dB (threshold +/-{thresh:.1f} dB)"
    if metric == "true_peak_dbtp":
        side = "hotter" if delta > 0 else "lower"
        return f"True Peak {val:+.2f} dBTP is {abs(delta):.2f} dB {side} than album median {med:+.2f} dBTP (threshold +/-{thresh:.1f} dB)"
    if metric == "sub_share_db":
        side = "heavier" if delta > 0 else "lighter"
        return f"20-150 Hz sub share {val:+.2f} dB re full-band is {abs(delta):.2f} dB {side} than album median {med:+.2f} dB (threshold +/-{thresh:.1f} dB)"
    if metric == "hi_minus_low_db":
        side = "brighter" if delta > 0 else "darker"
        return f"Brightness tilt (hi-low) {val:+.2f} dB is {abs(delta):.2f} dB {side} than album median {med:+.2f} dB (threshold +/-{thresh:.1f} dB)"
    return f"{metric}={val} deviates by {delta:+.2f} from album median {med} (threshold +/-{thresh})"


def analyze_album(
    folder: str | Path,
    *,
    profile: str = "distrokid",
    check_codecs: bool | None = None,
    sr: int = DEFAULT_SR,
    cancel_token: CancelToken | None = None,
    progress_cb: ProgressCb | None = None,
) -> dict[str, Any]:
    """Analyze an EP/album folder for mastering consistency vs its own median and per-track release QC.

    Raises:
        FileNotFoundError: `folder` does not exist.
        NotADirectoryError: `folder` is not a directory.
        ValueError: invalid `profile`, `check_codecs=True` with `profile='club'`, or 0 audio files in `folder`.
    """
    if profile not in VALID_PROFILES:
        raise ValueError(f"profile must be one of {VALID_PROFILES}, got {profile!r}")
    if check_codecs is True and profile == "club":
        raise ValueError(
            "check_codecs=True requires profile='distrokid' "
            "(club WAVs are lossless and skip lossy streaming codec checks)"
        )
    eff_check_codecs = (profile == "distrokid") if check_codecs is None else bool(check_codecs)

    root = Path(folder).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Album folder not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a directory for album check, got file: {root}")

    files = _list_album_tracks(root)
    if not files:
        exts = ", ".join(sorted(AUDIO_EXTS))
        raise ValueError(f"No supported audio files ({exts}) found in {root}")

    tok = cancel_token or get_active_cancel_token()
    n_tracks = len(files)
    tracks: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    release_defects: list[dict[str, str]] = []
    notices: list[str] = []

    with bind_cancel_token(tok):
        for idx, fp in enumerate(files, start=1):
            if tok is not None:
                tok.check()
            if progress_cb is not None:
                pct = int(90 * ((idx - 1) / max(n_tracks, 1)))
                progress_cb(pct, f"Analyzing track {idx}/{n_tracks}: {fp.name}...")

            try:
                audio = load_audio(fp, sr=sr)
                if len(audio) == 0:
                    raise ValueError("Decoded 0 audio samples (empty or unreadable audio stream)")
                rel = check_release_readiness(
                    fp,
                    target=profile,
                    sr=sr,
                    check_codecs=eff_check_codecs,
                    preloaded_audio=audio,
                )
                full_rms, lo_rms, hi_rms = _measure_band_rms_pair(audio, sr=sr)
            except JobCancelledError:
                raise
            except Exception as exc:
                err_msg = str(exc).strip() or exc.__class__.__name__
                errors.append({"filename": fp.name, "path": str(fp), "error": err_msg})
                tracks.append({
                    "index": idx,
                    "filename": fp.name,
                    "stem": fp.stem,
                    "path": str(fp),
                    "status": "error",
                    "error": err_msg,
                    "duration_s": None,
                    "metrics": None,
                    "deltas_vs_median": None,
                    "outliers": [],
                    "release_qc_passed": False,
                    "release_qc_warnings": [],
                    "release_qc_failures": [f"decode_error: {err_msg}"],
                    "release_qc": None,
                })
                continue

            ebu = rel.get("ebur128") or {}
            lufs_i = _finite_float(ebu.get("lufs"), 2)
            lra_lu = _finite_float(ebu.get("lra"), 2)
            tp_dbtp = _finite_float(ebu.get("true_peak_db"), 2)
            # Zero silent fallback: ffmpeg ebur128 reports I=-70.0 / Peak=-inf on digital silence
            is_silent = (full_rms <= _SILENCE_RMS) or (lufs_i is None) or (tp_dbtp is None)
            if is_silent:
                lufs_i = None
                lra_lu = None
                plr_db = None
                tp_dbtp = None
                sub_share_db = None
                sub_share_pct = None
                hi_minus_low_db = None
                sub_mono_tier: str | None = None
                sub_mono_loss_db = None
                sub_corr_20_100 = None
            else:
                plr_db = round(tp_dbtp - lufs_i, 2)
                sub_share_db = round(20.0 * math.log10(max(lo_rms, 1e-12) / full_rms), 2)
                sub_share_pct = round(100.0 * (lo_rms * lo_rms) / (full_rms * full_rms), 1)
                hi_minus_low_db = round(20.0 * math.log10(max(hi_rms, 1e-12) / max(lo_rms, 1e-12)), 2)
                sub100 = rel.get("sub_stereo_20_100") or {}
                sub_mono_tier = str(rel.get("sub_mono_tier") or "no_sub")
                sub_mono_loss_db = _finite_float(sub100.get("mono_loss_db"), 2)
                sub_corr_20_100 = _finite_float(sub100.get("corr"), 4)

            gate_details = rel.get("gate_details") or []
            rel_failures: list[str] = []
            rel_warnings: list[str] = []
            for g in gate_details:
                st = g.get("status")
                gid = str(g.get("id") or "gate")
                detail = str(g.get("detail") or "")
                if st == "fail":
                    rel_failures.append(f"{gid}: {detail}")
                    release_defects.append({"filename": fp.name, "gate": gid, "detail": detail})
                elif st == "warn":
                    rel_warnings.append(f"{gid}: {detail}")

            if is_silent:
                sil_detail = "Track contains digital silence (no measurable integrated loudness or spectral energy)"
                rel_failures.append(f"digital_silence: {sil_detail}")
                release_defects.append({"filename": fp.name, "gate": "digital_silence", "detail": sil_detail})
                notices.append(f"{fp.name}: digital silence detected — excluded from album medians and flagged.")

            rel_passed = bool(rel.get("passed")) and (not is_silent)
            tracks.append({
                "index": idx,
                "filename": fp.name,
                "stem": fp.stem,
                "path": str(fp),
                "status": "ok",
                "silent": bool(is_silent),
                "error": None,
                "duration_s": _finite_float(rel.get("duration_s"), 2),
                "metrics": {
                    "lufs_i": lufs_i,
                    "lra_lu": lra_lu,
                    "plr_db": plr_db,
                    "true_peak_dbtp": tp_dbtp,
                    "sub_share_db": sub_share_db,
                    "sub_share_pct": sub_share_pct,
                    "hi_minus_low_db": hi_minus_low_db,
                    "sub_mono_tier": sub_mono_tier,
                    "sub_mono_loss_db": sub_mono_loss_db,
                    "sub_corr_20_100": sub_corr_20_100,
                },
                "deltas_vs_median": None,
                "outliers": [],
                "release_qc_passed": rel_passed,
                "release_qc_warnings": rel_warnings,
                "release_qc_failures": rel_failures,
                "release_qc": _sanitize_json(rel),
            })

    valid_tracks = [t for t in tracks if t["status"] == "ok"]
    measurable_tracks = [t for t in valid_tracks if not t.get("silent")]
    n_valid = len(valid_tracks)
    n_measurable = len(measurable_tracks)
    n_errors = len(errors)

    def _collect(key: str) -> list[float]:
        out: list[float] = []
        for t in measurable_tracks:
            v = (t.get("metrics") or {}).get(key)
            if v is not None:
                out.append(float(v))
        return out

    lufs_vals = _collect("lufs_i")
    plr_vals = _collect("plr_db")
    tp_vals = _collect("true_peak_dbtp")
    sub_db_vals = _collect("sub_share_db")
    sub_pct_vals = _collect("sub_share_pct")
    hi_lo_vals = _collect("hi_minus_low_db")
    mono_loss_vals = _collect("sub_mono_loss_db")
    mono_tiers = [
        str((t.get("metrics") or {}).get("sub_mono_tier"))
        for t in measurable_tracks
        if (t.get("metrics") or {}).get("sub_mono_tier") is not None
    ]

    medians: dict[str, Any] = {
        "lufs_i": _median_or_none(lufs_vals, 2),
        "plr_db": _median_or_none(plr_vals, 2),
        "true_peak_dbtp": _median_or_none(tp_vals, 2),
        "sub_share_db": _median_or_none(sub_db_vals, 2),
        "sub_share_pct": _median_or_none(sub_pct_vals, 1),
        "hi_minus_low_db": _median_or_none(hi_lo_vals, 2),
        "sub_mono_loss_db": _median_or_none(mono_loss_vals, 2),
        "sub_mono_tier": _median_sub_mono_tier(mono_tiers),
    }
    spreads: dict[str, Any] = {
        "lufs_i": _spread_or_none(lufs_vals, 2),
        "plr_db": _spread_or_none(plr_vals, 2),
        "true_peak_dbtp": _spread_or_none(tp_vals, 2),
        "sub_share_db": _spread_or_none(sub_db_vals, 2),
        "hi_minus_low_db": _spread_or_none(hi_lo_vals, 2),
    }

    if n_measurable == 0:
        comparison_mode = "no_valid_tracks"
        if n_valid == 0:
            notices.append("No tracks decoded successfully; album-median consistency comparison could not run.")
        else:
            notices.append("No measurable (non-silent) tracks found; album-median consistency comparison could not run.")
    elif n_measurable == 1:
        comparison_mode = "single_track"
        notices.append(
            "Only 1 valid track with measurable audio found; album-median consistency comparison requires at least 2 tracks "
            "(3+ recommended for robust outlier isolation). Release QC was run on this track."
        )
    elif n_measurable == 2:
        comparison_mode = "pairwise_two_tracks"
        notices.append(
            "Only 2 valid tracks with measurable audio found; the album median is the exact midpoint between both tracks "
            "(deltas are symmetric +/- half-difference). Add 3+ tracks for robust single-outlier isolation."
        )
    else:
        comparison_mode = "album_median"

    all_outliers: list[dict[str, Any]] = []
    numeric_keys = ("lufs_i", "plr_db", "true_peak_dbtp", "sub_share_db", "hi_minus_low_db")

    if n_measurable >= 2:
        med_tier = medians["sub_mono_tier"]
        for t in measurable_tracks:
            m = t["metrics"]
            deltas: dict[str, float | None] = {}
            t_outliers: list[dict[str, Any]] = []

            for key in numeric_keys:
                val = m.get(key)
                med = medians.get(key)
                if val is None or med is None:
                    deltas[key] = None
                    continue
                delta = round(float(val) - float(med), 2)
                deltas[key] = delta
                thresh = OUTLIER_THRESHOLDS[key]
                if abs(delta) >= thresh:
                    entry = {
                        "metric": key,
                        "value": float(val),
                        "album_median": float(med),
                        "delta": delta,
                        "threshold": thresh,
                        "direction": "high" if delta > 0 else "low",
                        "detail": _format_outlier_detail(key, float(val), float(med), delta, thresh),
                    }
                    t_outliers.append(entry)
                    all_outliers.append({"filename": t["filename"], **entry})

            tr_tier = m.get("sub_mono_tier")
            if tr_tier == "fail" and med_tier != "fail":
                loss_val = m.get("sub_mono_loss_db")
                corr_val = m.get("sub_corr_20_100")
                loss_txt = f"{loss_val:+.2f} dB" if loss_val is not None else "n/a"
                corr_txt = f"{corr_val:+.2f}" if corr_val is not None else "n/a"
                entry = {
                    "metric": "sub_mono_tier",
                    "value": "fail",
                    "album_median": str(med_tier),
                    "delta": None,
                    "threshold": "fail_vs_album",
                    "direction": "mono_collapse",
                    "detail": (
                        f"20-100 Hz sub-bass mono safety is FAIL (mono loss {loss_txt}, corr {corr_txt}) "
                        f"while album median tier is '{med_tier}'"
                    ),
                }
                t_outliers.append(entry)
                all_outliers.append({"filename": t["filename"], **entry})

            t["deltas_vs_median"] = deltas
            t["outliers"] = t_outliers

    n_release_passed = sum(1 for t in tracks if t["release_qc_passed"] is True)
    n_release_failed = sum(1 for t in tracks if t["release_qc_passed"] is False)
    n_release_warnings = sum(len(t["release_qc_warnings"]) for t in valid_tracks)
    n_outlier_tracks = sum(1 for t in valid_tracks if t["outliers"])
    n_outliers = len(all_outliers)

    release_qc_passed = (n_errors == 0) and (n_release_failed == 0)
    consistency_passed = (n_errors == 0) and (n_outliers == 0)
    passed = release_qc_passed and consistency_passed

    if not release_qc_passed:
        status = "FAIL"
    elif not consistency_passed:
        status = "OUTLIERS"
    elif n_release_warnings > 0:
        status = "PASS_WITH_WARNINGS"
    else:
        status = "PASS"

    if progress_cb is not None:
        progress_cb(100, "Complete.")

    return _sanitize_json({
        "dropcheck_version": __version__,
        "mode": "album",
        "folder": str(root),
        "profile": profile,
        "check_codecs": eff_check_codecs,
        "comparison_mode": comparison_mode,
        "status": status,
        "passed": passed,
        "release_qc_passed": release_qc_passed,
        "consistency_passed": consistency_passed,
        "n_tracks": n_tracks,
        "n_valid": n_valid,
        "n_measurable": n_measurable,
        "n_errors": n_errors,
        "n_release_passed": n_release_passed,
        "n_release_failed": n_release_failed,
        "n_release_warnings": n_release_warnings,
        "n_outlier_tracks": n_outlier_tracks,
        "n_outliers": n_outliers,
        "thresholds": {
            "lufs_i": OUTLIER_THRESHOLDS["lufs_i"],
            "plr_db": OUTLIER_THRESHOLDS["plr_db"],
            "true_peak_dbtp": OUTLIER_THRESHOLDS["true_peak_dbtp"],
            "sub_share_db": OUTLIER_THRESHOLDS["sub_share_db"],
            "hi_minus_low_db": OUTLIER_THRESHOLDS["hi_minus_low_db"],
            "sub_mono_tier": "fail_vs_album",
        },
        "medians": medians,
        "spreads": spreads,
        "tracks": tracks,
        "outliers": all_outliers,
        "release_defects": release_defects,
        "errors": errors,
        "notices": notices,
        "ear_check_required": True,
        "ear_check_guidance": EAR_CHECK_GUIDANCE,
    })


def album_exit_code(report: dict[str, Any]) -> int:
    """Return CLI exit code for an album report: 0 = pass/warnings-only, 1 = defects/outliers/errors."""
    return 0 if report.get("passed") is True else 1
