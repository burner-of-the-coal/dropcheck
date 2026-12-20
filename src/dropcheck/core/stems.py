"""Per-stem spectral sub-leak, stereo M/S hygiene, peak-blame attribution, and stem-sum null checks."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from dropcheck.core.io import DEFAULT_SR, ensure_stereo

_ROLE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("kick", ("kick", "kck", "bd", "01_k")),
    ("bass", ("bass", "sub", "bs", "02_b")),
    ("tops", ("top", "drum", "perc", "hat", "clap", "snare", "ride", "shaker")),
    ("leads", ("lead", "synth", "arp", "acid", "melod", "hook", "stab", "pluck")),
    ("vocals", ("voc", "vox", "voice", "chant", "choir")),
    ("tails", ("tail", "return", "reverb", "verb", "delay", "send")),
    ("fx", ("fx", "riser", "impact", "pad", "atmos", "sweep", "sfx")),
)


def classify_stem_role(stem_name: str) -> str:
    """Infer stem role from filename stem (case-insensitive); returns 'other' if unknown."""
    low = stem_name.lower()
    for role, kws in _ROLE_KEYWORDS:
        if any(k in low for k in kws):
            return role
    return "other"


def parseval_band_rms(x: np.ndarray, lo_hz: float, hi_hz: float, sr: int = DEFAULT_SR) -> float:
    """Exact Parseval DFT RMS inside [lo_hz, hi_hz), stereo power-averaged (immune to filter edge leaks)."""
    arr = ensure_stereo(x)
    n = len(arr)
    if n < 16:
        return 1e-12
    freqs = np.fft.rfftfreq(n, 1.0 / float(sr))
    mask = (freqs >= lo_hz) & (freqs < hi_hz)
    if not np.any(mask):
        return 1e-12
    weights = np.full(len(freqs), 2.0, dtype=np.float64)
    weights[0] = 1.0
    if n % 2 == 0:
        weights[-1] = 1.0
    w_m = weights[mask]
    pwr = 0.0
    for ch in range(2):
        mag2 = np.abs(np.fft.rfft(arr[:, ch])[mask]) ** 2
        pwr += float(np.sum(w_m * mag2)) / (float(n) * float(n))
    return math.sqrt(max(0.5 * pwr, 1e-24))


def parseval_sub_leak_db(
    music_lr: np.ndarray,
    ref_sub_lr: np.ndarray,
    sr: int = DEFAULT_SR,
    band: tuple[float, float] = (20.0, 150.0),
) -> float:
    """Exact 20-150 Hz Parseval DFT RMS of `music_lr` relative to `ref_sub_lr` in dB."""
    m_sub = parseval_band_rms(music_lr, band[0], band[1], sr=sr)
    r_sub = parseval_band_rms(ref_sub_lr, band[0], band[1], sr=sr)
    if r_sub <= 1e-12:
        return -200.0
    return 20.0 * math.log10(max(m_sub, 1e-12) / r_sub)


def ms_band_stats(
    x_lr: np.ndarray,
    lo_hz: float,
    hi_hz: float,
    sr: int = DEFAULT_SR,
) -> dict[str, float | None]:
    """Zero-phase band-limited Mid/Side balance, correlation, and mono-sum loss."""
    arr = ensure_stereo(x_lr)
    hi_eff = min(hi_hz, 0.47 * sr)
    sos = butter(2, [lo_hz, hi_eff], btype="bandpass", fs=float(sr), output="sos")
    padlen = min(3 * (2 * len(sos) + 1), max(0, len(arr) - 2))
    xf = sosfiltfilt(sos, arr, axis=0, padtype="odd", padlen=padlen) if padlen >= 3 else arr
    left, right = xf[:, 0], xf[:, 1]
    l_p = float(np.mean(left * left))
    r_p = float(np.mean(right * right))
    if max(math.sqrt(l_p), math.sqrt(r_p)) <= 1e-12:
        return {"sm_db": None, "corr": None, "mono_loss_db": None}
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    m_p = float(np.mean(mid * mid))
    s_p = float(np.mean(side * side))
    denom = math.sqrt(l_p * r_p)
    corr = float(np.mean(left * right) / denom) if denom > 1e-24 else 0.0
    corr = max(-1.0, min(1.0, corr))
    lr_p = 0.5 * (l_p + r_p)
    return {
        "sm_db": round(10.0 * math.log10(max(s_p, 1e-24) / max(m_p, 1e-24)), 2),
        "corr": round(corr, 5),
        "mono_loss_db": round(10.0 * math.log10(max(m_p, 1e-24) / max(lr_p, 1e-24)), 2),
    }


@dataclass(frozen=True)
class StemStats:
    name: str
    role: str
    peak_dbfs: float
    rms_dbfs: float
    clipped_samples: int
    sub_leak_db: float | None
    lowmid_re_kb_db: float | None
    lowmid_sm_db: float | None
    mid_re_kb_db: float | None
    high_re_kb_db: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def attribute_peak_blame(
    stems: dict[str, np.ndarray],
    sr: int = DEFAULT_SR,
    bpm: float | None = None,
    top_k: int = 5,
    min_sep_ms: float = 120.0,
) -> list[dict]:
    """Locate the top-K temporally separated peaks in the linear stem sum and attribute per-stem shares."""
    if not stems:
        return []
    names = list(stems.keys())
    n = min(len(ensure_stereo(v)) for v in stems.values())
    if n == 0:
        return []
    arrs = {k: ensure_stereo(stems[k])[:n] for k in names}
    total = np.zeros((n, 2), dtype=np.float64)
    for v in arrs.values():
        total += v

    abs_max_per_frame = np.max(np.abs(total), axis=1)
    sep_n = max(1, int(round(min_sep_ms * 1e-3 * sr)))
    work = abs_max_per_frame.copy()
    events: list[dict] = []

    for _ in range(max(1, int(top_k))):
        idx = int(np.argmax(work))
        val = float(work[idx])
        if val <= 1e-9:
            break
        ch = int(np.argmax(np.abs(total[idx])))
        signed_sum = float(total[idx, ch])
        sign = 1.0 if signed_sum >= 0.0 else -1.0
        contribs: dict[str, float] = {}
        pos_shares: dict[str, float] = {}
        denom = abs(signed_sum) + 1e-12
        for k in names:
            v_k = float(arrs[k][idx, ch])
            contribs[k] = round(v_k, 5)
            pos_shares[k] = round(100.0 * (v_k * sign) / denom, 1)
        ranked = sorted(pos_shares.items(), key=lambda kv: kv[1], reverse=True)
        ev: dict = {
            "sample": idx,
            "time_s": round(idx / float(sr), 3),
            "channel": "L" if ch == 0 else "R",
            "peak_linear": round(abs(signed_sum), 5),
            "peak_dbfs": round(20.0 * math.log10(max(abs(signed_sum), 1e-12)), 2),
            "shares_pct": dict(ranked),
            "values": contribs,
        }
        if bpm is not None and bpm > 0.0:
            bar_pos = 1.0 + (idx / float(sr)) / (4.0 * 60.0 / float(bpm))
            ev["bar"] = round(bar_pos, 3)
        events.append(ev)
        lo = max(0, idx - sep_n)
        hi = min(n, idx + sep_n + 1)
        work[lo:hi] = 0.0

    return events


def stem_sum_null_db(stems: dict[str, np.ndarray], premaster_lr: np.ndarray) -> float:
    """Measure RMS difference (dB re premaster RMS) between linear stem sum and premaster bounce."""
    pre = ensure_stereo(premaster_lr)
    n = min(len(pre), *(len(ensure_stereo(v)) for v in stems.values()))
    if n == 0:
        return -200.0
    total = np.zeros((n, 2), dtype=np.float64)
    for v in stems.values():
        total += ensure_stereo(v)[:n]
    diff = total - pre[:n]
    ref_rms = math.sqrt(float(np.mean(pre[:n] ** 2)) + 1e-24)
    err_rms = math.sqrt(float(np.mean(diff ** 2)) + 1e-24)
    return round(20.0 * math.log10(max(err_rms, 1e-12) / max(ref_rms, 1e-12)), 2)


def analyze_stems(
    stems: dict[str, np.ndarray],
    sr: int = DEFAULT_SR,
    bpm: float | None = None,
    kick_name: str | None = None,
    bass_name: str | None = None,
    premaster_lr: np.ndarray | None = None,
    top_k_peaks: int = 5,
) -> dict:
    """Run full per-stem sub-leak, low-mid hygiene, clipping, peak-blame, and optional null audit."""
    if not stems:
        raise ValueError("No stems provided")
    n = min(len(ensure_stereo(v)) for v in stems.values())
    arrs = {k: ensure_stereo(v)[:n] for k, v in stems.items()}
    roles = {k: classify_stem_role(k) for k in arrs}
    if kick_name and kick_name in arrs:
        roles[kick_name] = "kick"
    if bass_name and bass_name in arrs:
        roles[bass_name] = "bass"

    low_keys = [k for k, r in roles.items() if r in ("kick", "bass")]
    kb_sum = np.zeros((n, 2), dtype=np.float64)
    for k in low_keys:
        kb_sum += arrs[k]
    if not low_keys:
        for v in arrs.values():
            kb_sum += v
    kb_low_rms = parseval_band_rms(kb_sum, 20.0, 150.0, sr=sr)

    music_sum = np.zeros((n, 2), dtype=np.float64)
    non_low_keys = [k for k in arrs if k not in low_keys]
    for k in non_low_keys:
        music_sum += arrs[k]

    per_stem: list[dict] = []
    for k, x in arrs.items():
        role = roles[k]
        pk = float(np.max(np.abs(x)))
        rms = math.sqrt(float(np.mean(x * x)) + 1e-24)
        clipped = int(np.sum(np.abs(x) >= 0.9999))
        is_low = role in ("kick", "bass")
        sub_leak = None if is_low else round(parseval_sub_leak_db(x, kb_sum, sr=sr), 2)

        def _rel(lo: float, hi: float) -> float:
            r = parseval_band_rms(x, lo, hi, sr=sr)
            return round(20.0 * math.log10(max(r, 1e-12) / max(kb_low_rms, 1e-12)), 2)

        lm_ms = ms_band_stats(x, 150.0, 350.0, sr=sr)
        st = StemStats(
            name=k,
            role=role,
            peak_dbfs=round(20.0 * math.log10(max(pk, 1e-12)), 2),
            rms_dbfs=round(20.0 * math.log10(max(rms, 1e-12)), 2),
            clipped_samples=clipped,
            sub_leak_db=sub_leak,
            lowmid_re_kb_db=_rel(150.0, 400.0),
            lowmid_sm_db=lm_ms["sm_db"],
            mid_re_kb_db=_rel(400.0, 2500.0),
            high_re_kb_db=_rel(2500.0, 16000.0),
        )
        per_stem.append(st.to_dict())

    all_music_sub_leak = round(parseval_sub_leak_db(music_sum, kb_sum, sr=sr), 2) if non_low_keys else None
    peaks = attribute_peak_blame(arrs, sr=sr, bpm=bpm, top_k=top_k_peaks)
    out: dict = {
        "n_stems": len(arrs),
        "kick_stems": [k for k, r in roles.items() if r == "kick"],
        "bass_stems": [k for k, r in roles.items() if r == "bass"],
        "all_music_sub_leak_db": all_music_sub_leak,
        "stems": per_stem,
        "peak_blame": peaks,
    }
    if premaster_lr is not None:
        out["stem_sum_null_db"] = stem_sum_null_db(arrs, premaster_lr)
    return out
