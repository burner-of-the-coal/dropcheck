"""16-band spectral tilt, 5-band 16-slot beat groove profile, punch telemetry, and reference DNA diff."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, sosfiltfilt

from dropcheck.core.beatgrid import detect_kick_beat_offset
from dropcheck.core.io import DEFAULT_SR, bs1770_lufs, ensure_stereo, to_mono
from dropcheck.core.stems import parseval_band_rms

MIX_BANDS_16: tuple[tuple[int, int], ...] = (
    (25, 36), (36, 45), (45, 55), (55, 68), (68, 88), (88, 115), (115, 150),
    (150, 210), (210, 300), (300, 450), (450, 700), (700, 1100),
    (1100, 1800), (1800, 3200), (3200, 6000), (6000, 14000),
)
ENV5_BANDS: tuple[tuple[int, int], ...] = (
    (40, 90), (90, 220), (220, 600), (600, 2500), (2500, 10000),
)


def _zp_bandpass_1d(x: np.ndarray, lo_hz: float, hi_hz: float, sr: int, order: int = 4) -> np.ndarray:
    hi_eff = min(hi_hz, 0.47 * sr)
    sos = butter(order, [lo_hz, hi_eff], btype="bandpass", fs=float(sr), output="sos")
    padlen = min(3 * (2 * len(sos) + 1), max(0, len(x) - 2))
    if padlen < 3:
        return x.copy()
    return sosfiltfilt(sos, x, padtype="odd", padlen=padlen)


def spec_16band_db(x_lr: np.ndarray, sr: int = DEFAULT_SR) -> dict[str, float]:
    """16-band (~1/3-octave) Parseval RMS profile normalized to total stereo RMS (dB), single-FFT fast path."""
    arr = ensure_stereo(x_lr)
    n = len(arr)
    rms_all = math.sqrt(float(np.mean(arr * arr)) + 1e-24)
    if n < 16:
        return {f"{lo}-{hi}": -240.0 for lo, hi in MIX_BANDS_16}
    freqs = np.fft.rfftfreq(n, 1.0 / float(sr))
    weights = np.full(len(freqs), 2.0, dtype=np.float64)
    weights[0] = 1.0
    if n % 2 == 0:
        weights[-1] = 1.0
    mag2 = (np.abs(np.fft.rfft(arr[:, 0])) ** 2 + np.abs(np.fft.rfft(arr[:, 1])) ** 2) * (0.5 * weights) / (float(n) * float(n))
    out: dict[str, float] = {}
    for lo, hi in MIX_BANDS_16:
        mask = (freqs >= float(lo)) & (freqs < float(hi))
        pwr = float(np.sum(mag2[mask])) if np.any(mask) else 1e-24
        r = math.sqrt(max(pwr, 1e-24))
        out[f"{lo}-{hi}"] = round(20.0 * math.log10(max(r, 1e-12) / rms_all), 2)
    return out


def env5_16slot(
    x_lr: np.ndarray,
    bpm: float,
    sr: int = DEFAULT_SR,
    aligned_beat0: bool = False,
) -> dict[str, list[float]]:
    """5-band × 16-slot beat-folded groove envelope (slots 0..3 Kick | 4..7 Ktail+N1 | 8..11 N2 | 12..15 N3)."""
    mono = to_mono(x_lr)
    spb = 60.0 * sr / float(bpm)
    off = 0 if aligned_beat0 else detect_kick_beat_offset(ensure_stereo(x_lr), bpm=bpm, sr=sr)
    n_beats = int((len(mono) - off) // spb)
    beats = [
        off + int(round(bi * spb))
        for bi in range(n_beats)
        if off + int(round((bi + 1) * spb)) <= len(mono)
    ]
    if not beats:
        return {}
    rms_all = math.sqrt(float(np.mean(mono * mono)) + 1e-24)
    out: dict[str, list[float]] = {}
    for lo, hi in ENV5_BANDS:
        xf = _zp_bandpass_1d(mono, float(lo), float(hi), sr=sr, order=2)
        slots = np.zeros(16, dtype=np.float64)
        for s in beats:
            for sl in range(16):
                a = s + int(round(sl * spb / 16.0))
                b = s + int(round((sl + 1) * spb / 16.0))
                if b > a:
                    slots[sl] += float(np.mean(xf[a:b] ** 2))
        slots = np.sqrt(slots / len(beats) + 1e-24) / rms_all
        out[f"{lo}-{hi}"] = [round(20.0 * math.log10(max(v, 1e-12)), 1) for v in slots]
    return out


def measure_drop_telemetry(
    x_lr: np.ndarray,
    bpm: float,
    sr: int = DEFAULT_SR,
    aligned_beat0: bool = False,
) -> dict:
    """Compute 4-band dominance, M/S width, K_full/K_low crest, K0/B23 kick authority, and 16-slot groove."""
    arr = ensure_stereo(x_lr)
    left, right = arr[:, 0], arr[:, 1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    tot_st = math.sqrt(0.5 * (float(np.mean(left * left)) + float(np.mean(right * right))) + 1e-24)
    tot_m = math.sqrt(float(np.mean(mid * mid)) + 1e-24)
    pk_m = float(np.max(np.abs(mid)))

    ref_lo_st = parseval_band_rms(arr, 20.0, 150.0, sr=sr)
    ref_lo_m = parseval_band_rms(np.column_stack([mid, mid]), 20.0, 150.0, sr=sr)

    def _bstats(lo: float, hi: float) -> dict[str, float]:
        r_st = parseval_band_rms(arr, lo, hi, sr=sr)
        r_m = parseval_band_rms(np.column_stack([mid, mid]), lo, hi, sr=sr)
        r_s = parseval_band_rms(np.column_stack([side, side]), lo, hi, sr=sr)
        return {
            "st_re_low_db": round(20.0 * math.log10(max(r_st, 1e-12) / max(ref_lo_st, 1e-12)), 2),
            "mid_re_low_db": round(20.0 * math.log10(max(r_m, 1e-12) / max(ref_lo_m, 1e-12)), 2),
            "s_minus_m_db": round(20.0 * math.log10(max(r_s, 1e-12) / max(r_m, 1e-12)), 2),
        }

    mlo = _zp_bandpass_1d(mid, 20.0, 150.0, sr=sr, order=4)
    mlm = _zp_bandpass_1d(mid, 150.0, 650.0, sr=sr, order=4)
    slm = _zp_bandpass_1d(side, 150.0, 650.0, sr=sr, order=4)
    mhm = _zp_bandpass_1d(mid, 650.0, 2500.0, sr=sr, order=4)
    shm = _zp_bandpass_1d(side, 650.0, 2500.0, sr=sr, order=4)
    mhi = _zp_bandpass_1d(mid, 2500.0, 16000.0, sr=sr, order=4)
    shi = _zp_bandpass_1d(side, 2500.0, 16000.0, sr=sr, order=4)

    k_low = 20.0 * math.log10(max(float(np.max(np.abs(mlo))), 1e-12) / max(math.sqrt(float(np.mean(mlo * mlo))), 1e-12))
    k_full = 20.0 * math.log10(max(pk_m, 1e-12) / max(tot_m, 1e-12))

    spb = 60.0 * sr / float(bpm)
    spb_i = int(round(spb))
    off = 0 if aligned_beat0 else detect_kick_beat_offset(arr, bpm=bpm, sr=sr)
    ref_p = float(np.mean(mlo * mlo)) + 1e-24

    def _q_rms(sig2: np.ndarray) -> list[float]:
        qs = [0.0, 0.0, 0.0, 0.0]
        cnt = 0
        for b in range(int((len(mid) - off) // spb)):
            s0 = off + int(round(b * spb))
            if s0 + spb_i <= len(mid):
                for q in range(4):
                    a = s0 + int(round(q * spb / 4.0))
                    c = s0 + int(round((q + 1) * spb / 4.0))
                    if c > a:
                        qs[q] += float(np.mean(sig2[a:c]))
                cnt += 1
        return [round(10.0 * math.log10(max(v / max(cnt, 1), 1e-24) / ref_p), 2) for v in qs]

    ql = _q_rms(mlo * mlo)
    qlm = _q_rms(mlm * mlm + slm * slm)
    qhm = _q_rms(mhm * mhm + shm * shm)
    qhi = _q_rms(mhi * mhi + shi * shi)

    b_hi = _bstats(2500.0, 16000.0)
    lufs = bs1770_lufs(arr, sr=sr)
    return {
        "lufs": round(lufs, 2) if math.isfinite(lufs) else None,
        "low_pct_st": round(100.0 * (ref_lo_st ** 2) / (tot_st ** 2), 1),
        "low_pct_mid": round(100.0 * (ref_lo_m ** 2) / (tot_m ** 2), 1),
        "k_full_mid_db": round(k_full, 2),
        "k_low_mid_db": round(k_low, 2),
        "k0_over_b23_db": round(ql[0] - 0.5 * (ql[2] + ql[3]), 2),
        "k01_over_b23_db": round(0.5 * (ql[0] + ql[1]) - 0.5 * (ql[2] + ql[3]), 2),
        "q_low": ql,
        "duck_lm_on_k_db": round(qlm[0] - 0.5 * (qlm[2] + qlm[3]), 2),
        "duck_hm_on_k_db": round(qhm[0] - 0.5 * (qhm[2] + qhm[3]), 2),
        "duck_hi_on_k_db": round(qhi[0] - 0.5 * (qhi[2] + qhi[3]), 2),
        "hi_minus_low_db": b_hi["st_re_low_db"],
        "bands": {
            "20-150": _bstats(20.0, 150.0),
            "150-400": _bstats(150.0, 400.0),
            "150-650": _bstats(150.0, 650.0),
            "650-2500": _bstats(650.0, 2500.0),
            "2500-16000": b_hi,
        },
        "spec_16band": spec_16band_db(arr, sr=sr),
        "env5_16slot": env5_16slot(arr, bpm=bpm, sr=sr, aligned_beat0=aligned_beat0),
    }


def compare_to_references(target: dict, refs: dict[str, dict]) -> dict:
    """Compare target drop telemetry against the median/spread of a user's reference track pool."""
    if not refs:
        return {}
    ref_list = list(refs.values())
    spec_med: dict[str, float] = {}
    spec_diff: dict[str, float] = {}
    spec_min: dict[str, float] = {}
    spec_max: dict[str, float] = {}
    spec_tgt: dict[str, float] = {}
    spec_n: dict[str, int] = {}
    for band in target.get("spec_16band", {}):
        vals = [r["spec_16band"][band] for r in ref_list if band in r.get("spec_16band", {})]
        if vals:
            m = float(np.median(vals))
            spec_med[band] = round(m, 2)
            spec_min[band] = round(float(np.min(vals)), 2)
            spec_max[band] = round(float(np.max(vals)), 2)
            spec_tgt[band] = round(float(target["spec_16band"][band]), 2)
            spec_n[band] = len(vals)
            spec_diff[band] = round(float(target["spec_16band"][band]) - m, 2)

    def _med_diff(key: str) -> dict[str, float] | None:
        tv = target.get(key)
        vals = [r[key] for r in ref_list if r.get(key) is not None]
        if tv is None or not vals:
            return None
        m = float(np.median(vals))
        return {
            "target": round(float(tv), 2),
            "ref_median": round(m, 2),
            "ref_min": round(float(np.min(vals)), 2),
            "ref_max": round(float(np.max(vals)), 2),
            "n_refs": len(vals),
            "delta": round(float(tv) - m, 2),
        }

    # RMS spectral distance across all 16 bands
    sq = [v * v for v in spec_diff.values()]
    spec_rms_err = round(math.sqrt(sum(sq) / max(len(sq), 1)), 2)

    return {
        "n_refs": len(refs),
        "ref_names": sorted(refs.keys()),
        "spec_rms_err_db": spec_rms_err,
        "spec_16band_ref_median": spec_med,
        "spec_16band_ref_min": spec_min,
        "spec_16band_ref_max": spec_max,
        "spec_16band_target": spec_tgt,
        "spec_16band_n_refs": spec_n,
        "spec_16band_diff_db": spec_diff,
        "k0_over_b23_db": _med_diff("k0_over_b23_db"),
        "k_full_mid_db": _med_diff("k_full_mid_db"),
        "k_low_mid_db": _med_diff("k_low_mid_db"),
        "hi_minus_low_db": _med_diff("hi_minus_low_db"),
        "low_pct_st": _med_diff("low_pct_st"),
    }
