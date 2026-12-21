"""Kick-bass phase handoff, cancellation, and sub-bass stereo coherence forensics.

Core formulas (`stereo_sub`, `kb_cancellation_db`, `handoff_phase_deg`) follow the exact
closed-form definitions verified by mutation + analytical truth tests.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import butter, hilbert, sosfilt, sosfiltfilt
from scipy.signal.windows import hann

from dropcheck.core.beatgrid import (
    HARMONIC_GUARD_POWER_RATIO,
    detect_kick_beat_offset,
    estimate_beat_f0_hz,
    estimate_f0_hz,
    estimate_rolling16_f0_hz,
    hz_to_note,
    subharmonic_power_ratio,
)
from dropcheck.core.io import DEFAULT_SR, ensure_stereo, to_mono

_SILENCE_RMS = 1e-12
_PWR_FLOOR = 1e-24
_PHASE_MIN_AMP = 1e-12
_PHASE_WINDOW_GATE_DB = -40.0  # in-window RMS must be within 40 dB of the signal's own local peak to carry a phase
_PHASE_REF_LOOKBACK_S = 0.150  # local-peak reference reaches this far before the window (covers the kick attack)
_PHASE_MIN_TONALITY = 0.10  # |single-bin DFT| / window RMS: pure tone = 0.707, white noise ~0.02-0.03 (>= 3.5 sigma apart)

# Steeply gliding kick tail detection across the 80 ms handoff window [bnd, bnd + 80 ms].
# 15.0 Hz / 100 ms == 12.0 Hz pitch glide across 80 ms (~173 deg quadratic phase sweep across the handoff),
# leaving >5x margin above steady kicks (~0-2.5 Hz/100ms) while cleanly flagging 15-20+ Hz / 80 ms psytrance/techno glides.
GLIDING_KICK_TAIL_HZ_PER_100MS = 15.0
_GLIDE_MIN_SUB_SHARE = 0.25   # sub-band [20, 145] Hz RMS must be >= 25% of raw tail RMS (rejects broadband noise)
_GLIDE_MAX_RMSE_HZ = 6.0      # median per-beat linear-fit residual RMSE must be <= 6 Hz (rejects bandlimited noise)
_GLIDE_MAX_BEAT_SLOPE_STD = 12.0  # beat-to-beat slope scatter cap when >= 3 beats available
_GLIDE_MIN_TIME_STD_S = 0.012 # weighted energy time spread must span >= 12 ms std dev (rejects tiny blips)

BASS_STYLE_HANDOFF: dict[str, float] = {
    "rolling_16th": 0.25,   # Psytrance / Hard Techno 16th-note rolling bass (K-B-B-B)
    "offbeat_8th": 0.50,    # House / Trance / Peak Techno offbeat 8th bass
    "sustained_sub": 0.125, # Sustained / sidechained sub-bass under kick tail
}


def resolve_handoff_frac(bass_style: str = "rolling_16th", handoff_frac: float | None = None) -> tuple[str, float]:
    """Return `(normalized_style, handoff_frac)` for 4-on-the-floor kick-to-bass handoff timing."""
    if handoff_frac is not None:
        hf = float(handoff_frac)
        if not (0.05 <= hf <= 0.85):
            raise ValueError(f"handoff_frac must be in [0.05, 0.85], got {hf}")
        for k, v in BASS_STYLE_HANDOFF.items():
            if abs(v - hf) < 1e-4:
                return k, hf
        return "custom", hf
    key = str(bass_style or "rolling_16th").strip().lower()
    if key not in BASS_STYLE_HANDOFF:
        raise ValueError(f"Unknown bass_style {bass_style!r}; expected one of {sorted(BASS_STYLE_HANDOFF)}")
    return key, BASS_STYLE_HANDOFF[key]


def _bandpass(x: np.ndarray, sr: int, lo_hz: float, hi_hz: float, order: int = 4) -> np.ndarray:
    if not (0.0 < lo_hz < hi_hz < 0.5 * sr):
        raise ValueError(f"Invalid band ({lo_hz}, {hi_hz}) for sr={sr}")
    sos = butter(int(order), [lo_hz, hi_hz], btype="bandpass", fs=float(sr), output="sos")
    arr = np.asarray(x, dtype=np.float64)
    padlen = min(3 * (2 * len(sos) + 1), max(0, arr.shape[0] - 2))
    if padlen < 3:
        raise ValueError(f"Array too short for zero-phase filtering: {arr.shape[0]}")
    return sosfiltfilt(sos, arr, axis=0, padlen=padlen)


def stereo_sub(
    x_lr: np.ndarray,
    sr: int = DEFAULT_SR,
    band: tuple[float, float] = (20.0, 150.0),
) -> dict[str, float | None]:
    """Band-limited stereo coherence, side-to-mid ratio, L/R balance, and mono-sum loss."""
    arr = np.asarray(x_lr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) stereo array, got shape {arr.shape}")
    if arr.shape[0] < 16:
        raise ValueError(f"Array too short for zero-phase filtering: {arr.shape[0]}")
    y = _bandpass(arr, sr, band[0], band[1], order=4)
    left, right = y[:, 0], y[:, 1]
    l_p = float(np.mean(left * left))
    r_p = float(np.mean(right * right))
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    mid_p = float(np.mean(mid * mid))
    side_p = float(np.mean(side * side))
    mid_rms = math.sqrt(mid_p)
    side_rms = math.sqrt(side_p)
    if max(math.sqrt(l_p), math.sqrt(r_p)) <= _SILENCE_RMS:
        return {
            "corr": None,
            "side_to_mid_db": None,
            "lr_diff_db": None,
            "mono_loss_db": None,
            "mid_rms": mid_rms,
            "side_rms": side_rms,
        }
    denom = math.sqrt(l_p * r_p)
    corr = float(np.mean(left * right) / denom) if denom > _PWR_FLOOR else 0.0
    corr = max(-1.0, min(1.0, corr))
    side_to_mid_db = 10.0 * math.log10(max(side_p, _PWR_FLOOR) / max(mid_p, _PWR_FLOOR))
    lr_diff_db = 10.0 * math.log10(max(l_p, _PWR_FLOOR) / max(r_p, _PWR_FLOOR))
    lr_avg_p = 0.5 * (l_p + r_p)
    mono_loss_db = 10.0 * math.log10(max(mid_p, _PWR_FLOOR) / max(lr_avg_p, _PWR_FLOOR))
    return {
        "corr": round(corr, 6),
        "side_to_mid_db": round(side_to_mid_db, 2),
        "lr_diff_db": round(lr_diff_db, 2),
        "mono_loss_db": round(mono_loss_db, 3),
        "mid_rms": mid_rms,
        "side_rms": side_rms,
    }


def kb_cancellation_db(
    k: np.ndarray,
    b: np.ndarray,
    sr: int = DEFAULT_SR,
    band: tuple[float, float] = (20.0, 150.0),
) -> float | None:
    """Kick+bass coherent sum vs incoherent power sum inside `band`, in dB.

    For equal-level sines separated by phase `phi`, equals `10 * log10(1 + cos(phi))`.
    """
    ka = np.asarray(k, dtype=np.float64)
    ba = np.asarray(b, dtype=np.float64)
    if ka.ndim != 1 or ba.ndim != 1 or ka.shape[0] != ba.shape[0]:
        raise ValueError(f"Expected equal-length 1D arrays, got {ka.shape} and {ba.shape}")
    if ka.shape[0] < 16:
        raise ValueError(f"Array too short for zero-phase filtering: {ka.shape[0]}")
    kf = _bandpass(ka, sr, band[0], band[1], order=4)
    bf = _bandpass(ba, sr, band[0], band[1], order=4)
    p_incoh = float(np.mean(kf * kf)) + float(np.mean(bf * bf))
    if p_incoh <= _PWR_FLOOR:
        return None
    p_sum = float(np.mean((kf + bf) * (kf + bf)))
    return 10.0 * math.log10(max(p_sum, _PWR_FLOOR) / p_incoh)


def handoff_phase_deg(
    k: np.ndarray,
    b: np.ndarray,
    sr: int,
    boundary: int,
    f0_hz: float,
    win_periods: float = 3.0,
    ref_lookback_samples: int | None = None,
) -> float | None:
    """Signed phase difference (bass minus kick) at `f0_hz` starting at sample `boundary`, in (-180, 180] deg.

    Uses a Hann-windowed single-frequency DFT over the one-sided span `[boundary, boundary + win_periods / f0_hz)`
    -- the region where the bass note and kick tail genuinely overlap. A window *centered* on `boundary` is
    avoided on purpose: the bass is silent in its first half, so kick and bass would be weighted with different
    time centroids and the measured angle would drift by ~4-5 deg per Hz of `f0_hz` estimation error (and
    by ~2.5 deg of constant bias), making the result depend on onset-alignment jitter (e.g. leading
    silence/preroll changing the f0 estimate). With identical one-sided weights on both signals, any
    kernel-frequency error cancels in the kick/bass phase difference to first order.

    Never fabricates an angle: returns `None` (no measurement) when
      * the full window is not available in the arrays (truncated tail);
      * either signal is too quiet inside the window relative to its own LOCAL peak (taken over
        `[boundary - lookback, window end)`, never the whole file, where `lookback` is
        `ref_lookback_samples` if given else `_PHASE_REF_LOOKBACK_S = 150 ms`; callers like
        `analyze_kb_phase` pass `max(150 ms, q + 20 ms)` so slower BPMs / `offbeat_8th` cover the kick
        attack): window RMS more than `_PHASE_WINDOW_GATE_DB` below it, e.g. a tight/gated kick already
        decayed to its floor, or a bass that is not playing;
      * either signal has no real narrow-band content at `f0_hz`: the single-frequency DFT magnitude must be at
        least `_PHASE_MIN_TONALITY` of the window RMS (broadband noise / reverb tails give ~0.03 and would
        otherwise yield a random angle).
    Raises `ValueError` for invalid arguments, including a negative `boundary`. Cost is O(window), independent
    of file length.
    """
    ka = np.asarray(k, dtype=np.float64)
    ba = np.asarray(b, dtype=np.float64)
    if ka.ndim != 1 or ba.ndim != 1 or ka.shape[0] != ba.shape[0]:
        raise ValueError(f"Expected equal-length 1D arrays, got {ka.shape} and {ba.shape}")
    if f0_hz <= 0.0 or sr <= 0.0 or win_periods <= 0.0:
        raise ValueError(f"f0_hz, sr, win_periods must be positive: {f0_hz}, {sr}, {win_periods}")
    if int(boundary) < 0:
        raise ValueError(f"boundary must be >= 0, got {boundary}")
    if ref_lookback_samples is not None and int(ref_lookback_samples) < 0:
        raise ValueError(f"ref_lookback_samples must be >= 0, got {ref_lookback_samples}")
    win_n = max(4, int(round(win_periods * sr / float(f0_hz))))
    i0 = int(boundary)
    i1 = i0 + win_n
    if i1 > ka.shape[0]:
        return None  # full overlap window not available (truncated tail): no angle rather than a fake one
    kw = ka[i0:i1]
    bw = ba[i0:i1]
    lookback = int(round(_PHASE_REF_LOOKBACK_S * sr)) if ref_lookback_samples is None else int(ref_lookback_samples)
    ref_lo = max(0, i0 - lookback)
    gate = 10.0 ** (_PHASE_WINDOW_GATE_DB / 20.0)
    for sig, win in ((ka, kw), (ba, bw)):
        local_pk = float(np.max(np.abs(sig[ref_lo:i1])))
        if local_pk <= _PHASE_MIN_AMP or math.sqrt(float(np.mean(win * win))) < gate * local_pk:
            return None
    w = hann(win_n, sym=False)
    t = (np.arange(i0, i1, dtype=np.float64) - float(boundary)) / float(sr)
    kern = w * np.exp(-2j * np.pi * float(f0_hz) * t)
    w_sum = float(np.sum(w))
    zk = np.sum(kw * kern) / w_sum
    zb = np.sum(bw * kern) / w_sum
    if abs(zk) <= _PHASE_MIN_AMP or abs(zb) <= _PHASE_MIN_AMP:
        return None
    for z, win in ((zk, kw), (zb, bw)):
        if abs(z) < _PHASE_MIN_TONALITY * math.sqrt(float(np.mean(win * win))):
            return None  # no real f0 line in this window (noise / reverb tail): not a phase measurement
    deg = math.degrees(math.atan2((zb * np.conj(zk)).imag, (zb * np.conj(zk)).real))
    return 180.0 if deg <= -180.0 + 1e-9 else float(deg)


def _round_signed_deg(deg: float, ndigits: int) -> float:
    """Round signed phase angle into `(-180.0, 180.0]`, normalizing `-180.0` to `+180.0` and `-0.0` to `+0.0`."""
    val = round(float(deg), ndigits)
    if val <= -180.0:
        return 180.0
    return 0.0 if val == 0.0 else val


def is_constructive_handoff_db(ho_cancel_db: float) -> bool:
    """True when the serialized 80 ms handoff sum is strictly constructive (> 0.0 dB).

    Matches the `ho_db <= 0.0` vs `> 0.0` split in `prescriptions.generate_prescriptions` (which reads
    `round(ho_cancel, 3)` from the report), keeping `phase.status` (`WARN` vs `FAIL` when `abs_ph > 35°`
    and sub is mono) in exact parity with prescription severity.
    """
    return round(float(ho_cancel_db), 3) > 0.0


def _estimate_kick_tail_fdom(wins: list[np.ndarray], sr: int) -> float | None:
    """Estimate dominant kick-tail fundamental in [24, 135] Hz via phase-invariant Hann power spectrum."""
    if not wins:
        return None
    n = len(wins[0])
    if n < 16:
        return None
    nfft = max(2048, 1 << ((n - 1).bit_length() + 2))
    w = hann(n, sym=False)
    acc_p = np.zeros(nfft // 2 + 1, dtype=np.float64)
    for x in wins:
        if len(x) != n:
            continue
        spec = np.fft.rfft(x * w, n=nfft)
        acc_p += spec.real * spec.real + spec.imag * spec.imag
    freqs = np.fft.rfftfreq(nfft, 1.0 / float(sr))
    mask = (freqs >= 24.0) & (freqs <= 135.0)
    if not np.any(mask):
        return None
    idx_band = np.flatnonzero(mask)
    p_band = acc_p[idx_band]
    pk_val = float(np.max(p_band))
    if pk_val <= _PWR_FLOOR:
        return None
    bi = int(np.argmax(p_band))
    f_pk = float(freqs[idx_band[bi]])
    # Subharmonic guard: if f_pk/2 >= 25 Hz holds >= 25% of peak power, f_pk is H2 rather than H1
    if f_pk >= 52.0:
        half_f = 0.5 * f_pk
        sub_mask = (freqs >= half_f - 6.0) & (freqs <= half_f + 6.0)
        if np.any(sub_mask) and float(np.max(acc_p[sub_mask])) >= 0.25 * pk_val:
            sub_idx = np.flatnonzero(sub_mask)
            f_pk = float(freqs[sub_idx[int(np.argmax(acc_p[sub_idx]))]])
    return f_pk


def measure_kick_tail_glide(
    km: np.ndarray,
    boundaries: list[int],
    sr: int = DEFAULT_SR,
    window_s: float = 0.080,
    ref_lookback_samples: int | None = None,
) -> float | None:
    """Measure kick-tail instantaneous pitch slope across `[bnd, bnd + window_s]` in signed Hz / 100 ms.

    Uses a phase-invariant, wrap-free complex lag-1 analytic phasor (`z[n+1] * conj(z[n])`) inside an
    adaptive sub-band `[20, min(145, max(72, 1.62 * f_dom))] Hz` padded around each beat boundary so
    zero-phase filtering and Hilbert transform have zero edge ringing and H2/H3 distortion cannot
    alias into spurious slope.

    Never fabricates a slope: returns `None` when kick tail energy in `[bnd, bnd + window_s]` is
    silent/gated (< -40 dB re local peak), too brief to span the window, broadband noise, or
    incoherent band-limited noise.
    """
    arr = np.asarray(km, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D mono kick array, got shape {arr.shape}")
    if sr <= 0 or window_s <= 0.0:
        raise ValueError(f"sr and window_s must be positive: sr={sr}, window_s={window_s}")
    ho_n = int(round(float(window_s) * float(sr)))
    if ho_n < 64 or arr.shape[0] < ho_n or not boundaries:
        return None

    pad = int(round(0.080 * float(sr)))
    lookback = int(round(_PHASE_REF_LOOKBACK_S * float(sr))) if ref_lookback_samples is None else int(ref_lookback_samples)
    hi_wide = min(145.0, 0.45 * float(sr))
    if hi_wide <= 25.0:
        return None
    sos_wide = butter(4, [20.0, hi_wide], btype="bandpass", fs=float(sr), output="sos")
    gate = 10.0 ** (_PHASE_WINDOW_GATE_DB / 20.0)

    valid_beats: list[tuple[int, int, int]] = []
    wide_wins: list[np.ndarray] = []
    for raw_bnd in boundaries:
        bnd = int(raw_bnd)
        if bnd < 0 or bnd + ho_n > arr.shape[0]:
            continue
        ref_lo = max(0, bnd - lookback)
        local_pk = float(np.max(np.abs(arr[ref_lo:bnd + ho_n])))
        raw_win = arr[bnd:bnd + ho_n]
        raw_rms = math.sqrt(float(np.mean(raw_win * raw_win)))
        if local_pk <= _PHASE_MIN_AMP or raw_rms < gate * local_pk:
            continue
        p0 = max(0, bnd - pad)
        p1 = min(arr.shape[0], bnd + ho_n + pad)
        seg = arr[p0:p1]
        padlen = min(3 * (2 * len(sos_wide) + 1), max(0, seg.shape[0] - 2))
        if padlen < 3:
            continue
        filt_w = sosfiltfilt(sos_wide, seg, padlen=padlen)
        o0 = bnd - p0
        w_seg = filt_w[o0:o0 + ho_n]
        sub_rms = math.sqrt(float(np.mean(w_seg * w_seg)))
        if sub_rms < gate * local_pk or sub_rms < _GLIDE_MIN_SUB_SHARE * raw_rms:
            continue
        valid_beats.append((bnd, p0, p1))
        wide_wins.append(w_seg)

    if not valid_beats:
        return None

    f_dom = _estimate_kick_tail_fdom(wide_wins, sr)
    if f_dom is None:
        return None

    hi_cut = min(hi_wide, max(72.0, 1.62 * f_dom))
    sos_adapt = butter(4, [20.0, hi_cut], btype="bandpass", fs=float(sr), output="sos")

    n_blocks = 40
    blk_edges = np.linspace(0, ho_n - 1, n_blocks + 1, dtype=int)
    t_centers = 0.5 * (blk_edges[:-1] + blk_edges[1:]) / float(sr)

    per_beat_slopes: list[float] = []
    per_beat_rmses: list[float] = []
    d_acc = np.zeros(n_blocks, dtype=np.complex128)

    for bnd, p0, p1 in valid_beats:
        seg = arr[p0:p1]
        padlen = min(3 * (2 * len(sos_adapt) + 1), max(0, seg.shape[0] - 2))
        if padlen < 3:
            continue
        filt = sosfiltfilt(sos_adapt, seg, padlen=padlen)
        z_full = hilbert(filt)
        o0 = bnd - p0
        z = z_full[o0:o0 + ho_n]
        d = z[1:] * np.conj(z[:-1])
        d_beat = np.empty(n_blocks, dtype=np.complex128)
        for bi_k in range(n_blocks):
            a = int(blk_edges[bi_k])
            b = max(a + 1, int(blk_edges[bi_k + 1]))
            d_beat[bi_k] = np.sum(d[a:b])
        d_acc += d_beat

        f_b = (float(sr) / (2.0 * math.pi)) * np.angle(d_beat)
        w_b = np.abs(d_beat)
        ws = float(np.sum(w_b))
        if ws > _PWR_FLOOR:
            wn = w_b / ws
            tb = float(np.sum(wn * t_centers))
            fb = float(np.sum(wn * f_b))
            vt = float(np.sum(wn * (t_centers - tb) ** 2))
            if vt >= (_GLIDE_MIN_TIME_STD_S ** 2):
                sl = float(np.sum(wn * (t_centers - tb) * (f_b - fb)) / vt)
                resid = f_b - (fb + sl * (t_centers - tb))
                rmse = math.sqrt(float(np.sum(wn * resid * resid)))
                per_beat_slopes.append(sl * 0.100)
                per_beat_rmses.append(rmse)

    if not per_beat_slopes:
        return None
    if float(np.median(per_beat_rmses)) > _GLIDE_MAX_RMSE_HZ:
        return None
    if len(per_beat_slopes) >= 3 and float(np.std(per_beat_slopes)) > _GLIDE_MAX_BEAT_SLOPE_STD:
        return None

    freqs = (float(sr) / (2.0 * math.pi)) * np.angle(d_acc)
    mag_acc = np.abs(d_acc)
    max_mag = float(np.max(mag_acc))
    if max_mag <= _PWR_FLOOR:
        return None
    kern = np.ones(5, dtype=np.float64) / 5.0
    w_raw = np.convolve(mag_acc, kern, mode="same")
    w_raw = np.where(mag_acc >= 0.01 * max_mag, w_raw, 0.0)
    w_sum = float(np.sum(w_raw))
    if w_sum <= _PWR_FLOOR:
        return None
    w = w_raw / w_sum
    t_bar = float(np.sum(w * t_centers))
    f_bar = float(np.sum(w * freqs))
    var_t = float(np.sum(w * (t_centers - t_bar) ** 2))
    if var_t < (_GLIDE_MIN_TIME_STD_S ** 2):
        return None
    slope_100ms = float(np.sum(w * (t_centers - t_bar) * (freqs - f_bar)) / var_t) * 0.100
    if not math.isfinite(slope_100ms):
        return None
    return 0.0 if abs(slope_100ms) < 1e-9 else slope_100ms


def design_allpass_phase_rotator(sr: int, f0_hz: float, shift_deg: float) -> np.ndarray:
    """Design a real, causal, unity-magnitude all-pass filter (SOS) rotating phase at `f0_hz` by `shift_deg`.

    Cascades two identical 1st-order all-pass sections:
        H(z) = ((a + z^-1) / (1 + a z^-1))^2,  a in (-1, 1)
    Properties:
      * Exact flat unity magnitude `|H(e^{jw})| == 1.0` across all frequencies 0..Nyquist (zero EQ coloration).
      * `H(1) = +1` (0 deg at DC) and `H(-1) = +1` (0 deg at Nyquist -> upper harmonics preserve polarity).
      * Exact analytical phase at `f0_hz` equals `shift_deg` (mod 360 deg) for any `shift_deg`.
    """
    if int(sr) <= 0:
        raise ValueError(f"sr must be positive, got {sr}")
    f0 = float(f0_hz)
    if not math.isfinite(f0) or not (0.0 < f0 < 0.5 * float(sr)):
        raise ValueError(f"f0_hz must be finite and in (0, sr/2), got f0_hz={f0_hz}, sr={sr}")
    s_deg = float(shift_deg)
    if not math.isfinite(s_deg):
        raise ValueError(f"shift_deg must be finite, got {shift_deg}")

    deg = ((s_deg + 180.0) % 360.0) - 180.0
    if abs(deg) < 1e-6:
        return np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

    phi_total = deg if deg < 0.0 else (deg - 360.0)
    phi_1_rad = math.radians(abs(phi_total) * 0.5)
    w0 = 2.0 * math.pi * f0 / float(sr)
    k = math.tan(0.5 * phi_1_rad) / math.tan(0.5 * w0)
    a = (1.0 - k) / (1.0 + k)
    return np.array(
        [
            [a, 1.0, 0.0, 1.0, a, 0.0],
            [a, 1.0, 0.0, 1.0, a, 0.0],
        ],
        dtype=np.float64,
    )


def apply_allpass_phase_rotation(
    x: np.ndarray,
    sr: int,
    f0_hz: float,
    shift_deg: float,
    *,
    circular: bool = False,
) -> np.ndarray:
    """Apply pure-linear unity-magnitude all-pass phase rotation at `f0_hz` along axis 0.

    When `circular=True`, performs a periodic steady-state warm-up pass so beat-locked audition loops
    have zero startup transient and wrap cleanly without clicks.
    """
    arr = np.asarray(x, dtype=np.float64)
    sos = design_allpass_phase_rotator(sr, f0_hz, shift_deg)
    if arr.size == 0:
        return arr.copy()
    if not circular:
        return sosfilt(sos, arr, axis=0)
    zi_shape = (sos.shape[0], 2) if arr.ndim == 1 else (sos.shape[0], 2, arr.shape[1])
    zi = np.zeros(zi_shape, dtype=np.float64)
    warm = arr
    if arr.shape[0] < int(sr):
        reps = int(math.ceil(float(sr) / max(1, arr.shape[0])))
        warm = np.concatenate([arr] * reps, axis=0)
    _, zi = sosfilt(sos, warm, axis=0, zi=zi)
    y, _ = sosfilt(sos, arr, axis=0, zi=zi)
    return y


@dataclass(frozen=True)
class PhaseDiagnostic:
    bpm: float
    primary_f0_hz: float
    primary_note: str
    beats_analyzed: int
    handoff_phase_deg: float
    handoff_phase_signed_deg: float
    handoff_phase_max_deg: float
    handoff_cancel_80ms_db: float
    kb_cancel_full_db: float
    fix_shift_deg: float
    fix_nudge_ms: float
    sub_stereo: dict[str, float | None]
    per_note_phase_deg: dict[str, dict[str, float | int]]
    status: str
    bass_style: str = "rolling_16th"
    handoff_frac: float = 0.25
    key_detected: bool = False
    gliding_kick_tail: bool = False
    kick_glide_hz_per_100ms: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def analyze_kb_phase(
    k_lr: np.ndarray,
    b_lr: np.ndarray,
    bpm: float,
    sr: int = DEFAULT_SR,
    f0_hz: float | None = None,
    track_per_beat_f0: bool = True,
    handoff_frac: float | None = None,
    bass_style: str = "rolling_16th",
    win_periods: float = 3.0,
) -> PhaseDiagnostic:
    """Measure full Kick+Bass handoff phase, 80 ms cancellation, sub stereo, and DAW fix offsets.

    Supports 4-on-the-floor rolling 16th (`0.25`), offbeat 8th (`0.50`), and sustained sub (`0.125`)
    bass patterns, plus multi-note basslines: when `track_per_beat_f0` is True, beats whose bass
    fundamental shifts more than 0.4 semitones away from `f0_hz` are analyzed at their actual pitch.
    """
    style_name, eff_frac = resolve_handoff_frac(bass_style=bass_style, handoff_frac=handoff_frac)
    k_st = ensure_stereo(k_lr)
    b_st = ensure_stereo(b_lr)
    n = min(len(k_st), len(b_st))
    k_st, b_st = k_st[:n], b_st[:n]
    km = np.ascontiguousarray(to_mono(k_st), dtype=np.float64)
    bm = np.ascontiguousarray(to_mono(b_st), dtype=np.float64)
    kb_st = k_st + b_st
    sub_st = stereo_sub(kb_st, sr=sr)

    # Anchor kick onset strictly on solo kick stem (immune to louder basslines or limiter latency)
    k0 = detect_kick_beat_offset(k_st, bpm=bpm, sr=sr)
    if k0 < 0:
        raise ValueError(f"detect_kick_beat_offset returned a negative offset: {k0}")
    spb = 60.0 * sr / float(bpm)
    q = int(round(spb * float(eff_frac)))
    ref_lookback = max(int(round(_PHASE_REF_LOOKBACK_S * sr)), q + int(round(0.020 * sr)))

    key_detected = f0_hz is None
    if f0_hz is not None:
        primary_f0 = float(f0_hz)
    elif style_name == "rolling_16th":
        primary_f0 = (
            estimate_rolling16_f0_hz(bm, bpm=bpm, beat_offset=k0, sr=sr)
            or estimate_f0_hz(bm, sr=sr)
            or estimate_f0_hz(km, sr=sr)
            or 49.0
        )
    else:
        primary_f0 = (
            estimate_beat_f0_hz(bm, bpm=bpm, beat_offset=k0, sr=sr, handoff_frac=eff_frac)
            or estimate_f0_hz(bm, sr=sr)
            or estimate_f0_hz(km, sr=sr)
            or 49.0
        )

    n_beats = int((n - k0) / spb)
    ho_n = int(round(0.080 * sr))

    phases: list[float] = []
    cancels: list[float] = []
    per_note_angles: dict[str, list[float]] = {}
    per_note_cancels: dict[str, list[float]] = {}
    kick_boundaries: list[int] = []

    for bi in range(n_beats):
        beat_start = int(round(k0 + bi * spb))
        boundary = beat_start + q
        if boundary + ho_n <= n:
            kick_boundaries.append(boundary)
        b_end = min(n, boundary + ho_n)
        if b_end - boundary < int(0.030 * sr):
            continue
        k_raw = km[boundary:b_end]
        b_raw = bm[boundary:b_end]
        ek = float(np.sum(k_raw * k_raw))
        eb = float(np.sum(b_raw * b_raw))
        if ek < 1e-12 or eb < 1e-12:
            continue
        e_sum = float(np.sum((k_raw + b_raw) ** 2))
        c_db = 10.0 * math.log10(max(e_sum, _PWR_FLOOR) / (ek + eb))

        beat_f0 = primary_f0
        if track_per_beat_f0:
            b_next = min(n, beat_start + int(round(spb)))
            b_mid = beat_start + int(round(0.45 * spb))
            if style_name == "rolling_16th":
                est = estimate_rolling16_f0_hz(bm[beat_start:b_next], bpm=bpm, beat_offset=0, sr=sr)
            else:
                # Inspect the settled intra-beat bass segment cleanly (comb- & H2-jump immune)
                est = (
                    estimate_beat_f0_hz(bm[beat_start:b_next], bpm=bpm, beat_offset=0, sr=sr, handoff_frac=eff_frac)
                    or estimate_f0_hz(bm[b_mid:b_next], sr=sr)
                )
            if est is not None:
                semis = abs(12.0 * math.log2(est / primary_f0))
                if semis > 0.40:
                    # Defense-in-depth harmonic guard: if `est` sits near 2x or 3x `primary_f0` while the
                    # beat's settled bass tail still carries real `primary_f0` energy, `est` is an overtone
                    # (e.g. hot H2 after upper-mid EQ carving), NOT a bass note jump -> keep `primary_f0`.
                    is_harmonic_lock = False
                    if any(abs(12.0 * math.log2(est / (m * primary_f0))) <= 0.80 for m in (2.0, 3.0)):
                        if style_name == "rolling_16th":
                            t16 = spb / 4.0
                            slices = [
                                bm[
                                    beat_start + int(round((ni + 0.50) * t16)):
                                    min(n, beat_start + int(round((ni + 0.94) * t16)))
                                ]
                                for ni in (2, 3)
                            ]
                        else:
                            slices = [bm[b_mid:b_next]]
                        if subharmonic_power_ratio(slices, primary_f0, est, sr=sr) >= HARMONIC_GUARD_POWER_RATIO:
                            is_harmonic_lock = True
                    if not is_harmonic_lock:
                        beat_f0 = est

        deg = handoff_phase_deg(
            km, bm, sr, boundary, beat_f0, win_periods=win_periods, ref_lookback_samples=ref_lookback
        )
        if deg is not None:
            cancels.append(c_db)  # cancellation population == beats that also yielded a valid phase
            phases.append(float(deg))
            note_key = hz_to_note(beat_f0)
            per_note_angles.setdefault(note_key, []).append(float(deg))
            per_note_cancels.setdefault(note_key, []).append(c_db)

    kb_cancel_full = kb_cancellation_db(km, bm, sr=sr)
    if kb_cancel_full is None:
        kb_cancel_full = 0.0

    if phases:
        rads = np.radians(np.asarray(phases, dtype=np.float64))
        circ_signed_raw = math.degrees(math.atan2(float(np.sum(np.sin(rads))), float(np.sum(np.cos(rads)))))
        circ_signed = _round_signed_deg(circ_signed_raw, 3)
        ph_max = float(np.max(np.abs(phases)))
    else:
        circ_signed = 0.0
        ph_max = 0.0

    ho_cancel = float(np.median(cancels)) if cancels else 0.0
    per_note_summary: dict[str, dict[str, float | int]] = {}
    for nk, angs in sorted(per_note_angles.items()):
        rr = np.radians(np.asarray(angs, dtype=np.float64))
        cm_raw = math.degrees(math.atan2(float(np.sum(np.sin(rr))), float(np.sum(np.cos(rr)))))
        cm = _round_signed_deg(cm_raw, 2)
        per_note_summary[nk] = {
            "beats": len(angs),
            "phase_deg": round(abs(cm), 2),
            "phase_signed_deg": cm,
            "cancel_80ms_db": round(float(np.median(per_note_cancels[nk])), 2),
        }

    # Positive signed_deg means bass leads kick -> delay bass by positive ms or shift bass phase by -signed_deg
    fix_shift_deg = round(-circ_signed, 2)
    fix_nudge_ms = round((circ_signed / 360.0) * (1000.0 / primary_f0), 3)

    abs_ph = abs(circ_signed)
    sm_db = sub_st["side_to_mid_db"]
    if not phases:
        status = "NO_OVERLAP"
    elif abs_ph <= 15.0 and is_constructive_handoff_db(ho_cancel) and (sm_db is None or sm_db <= -40.0):
        status = "PASS"
    elif abs_ph <= 35.0 and ho_cancel >= -0.5 and (sm_db is None or sm_db <= -30.0):
        status = "WARN"
    elif is_constructive_handoff_db(ho_cancel) and (sm_db is None or sm_db <= -30.0):
        # Large boundary angle but the measured 80 ms handoff still sums constructively (> 0.0 dB, e.g.
        # a gliding kick tail whose instantaneous phase drifts across the handoff): an alignment check,
        # not a cancellation defect. Shares exact `> 0.0 dB` parity with `prescriptions.py`.
        status = "WARN"
    else:
        status = "FAIL"

    kick_glide_raw = measure_kick_tail_glide(
        km, kick_boundaries, sr=sr, window_s=0.080, ref_lookback_samples=ref_lookback
    )
    if kick_glide_raw is not None:
        kick_glide = round(float(kick_glide_raw), 2)
        if kick_glide == 0.0:
            kick_glide = 0.0
    else:
        kick_glide = None
    is_gliding_tail = bool(kick_glide is not None and abs(kick_glide) >= GLIDING_KICK_TAIL_HZ_PER_100MS)

    return PhaseDiagnostic(
        bpm=round(float(bpm), 3),
        primary_f0_hz=round(primary_f0, 2),
        primary_note=hz_to_note(primary_f0),
        beats_analyzed=len(phases),
        handoff_phase_deg=round(abs_ph, 3),
        handoff_phase_signed_deg=circ_signed,
        handoff_phase_max_deg=round(ph_max, 3),
        handoff_cancel_80ms_db=round(ho_cancel, 3),
        kb_cancel_full_db=round(float(kb_cancel_full), 3),
        fix_shift_deg=fix_shift_deg,
        fix_nudge_ms=fix_nudge_ms,
        sub_stereo=sub_st,
        per_note_phase_deg=per_note_summary,
        status=status,
        bass_style=style_name,
        handoff_frac=round(eff_frac, 4),
        key_detected=key_detected,
        gliding_kick_tail=is_gliding_tail,
        kick_glide_hz_per_100ms=kick_glide,
    )


def render_kb_preview_buffers(
    k_lr: np.ndarray,
    b_lr: np.ndarray,
    bpm: float,
    fix_nudge_ms: float,
    sr: int = DEFAULT_SR,
    n_bars: int = 2,
) -> dict[str, np.ndarray]:
    """Render seamless beat-locked, identically scaled loop buffers for live browser phase auditioning.

    Produces four aligned stereo buffers (`original`, `fixed`, `kick`, `bass`) scaled by the exact
    same linear gain factor so comparing Original vs. Phase-Fixed has zero loudness-bias cheating.
    """
    k_st = ensure_stereo(k_lr)
    b_st = ensure_stereo(b_lr)
    n = min(len(k_st), len(b_st))
    k_st, b_st = k_st[:n], b_st[:n]

    spb = 60.0 * sr / float(bpm)
    k0 = detect_kick_beat_offset(k_st, bpm=bpm, sr=sr)
    max_beats = max(1, int((n - k0) // spb))
    use_beats = min(max_beats, max(1, int(n_bars) * 4))
    loop_n = min(n - k0, int(round(use_beats * spb)))
    if loop_n < 256:
        k_loop = k_st.copy()
        b_loop = b_st.copy()
    else:
        k_loop = k_st[k0:k0 + loop_n].copy()
        b_loop = b_st[k0:k0 + loop_n].copy()

    nudge_smp = int(round(float(fix_nudge_ms) * 1e-3 * sr))
    # Circular shift keeps seamless beat-locked looping with zero boundary gap
    b_fixed = np.roll(b_loop, nudge_smp, axis=0) if len(b_loop) > 0 else b_loop.copy()
    orig_sum = k_loop + b_loop
    fixed_sum = k_loop + b_fixed

    # Apply tiny 0.5 ms edge fade on loop wrap to guarantee zero click on wrap
    fade_n = min(len(k_loop) // 8, max(1, int(round(0.0005 * sr))))
    if fade_n > 1:
        fi = np.linspace(0.0, 1.0, fade_n)[:, None]
        fo = np.linspace(1.0, 0.0, fade_n)[:, None]
        for buf in (orig_sum, fixed_sum, k_loop, b_loop):
            buf[:fade_n] *= fi
            buf[-fade_n:] *= fo

    # Shared linear scale so Original vs. Fixed never clips and has zero artificial makeup boost
    pk = max(
        float(np.max(np.abs(orig_sum))),
        float(np.max(np.abs(fixed_sum))),
        float(np.max(np.abs(k_loop))),
        float(np.max(np.abs(b_loop))),
        1e-9,
    )
    target_pk = 10.0 ** (-1.5 / 20.0)
    scale = target_pk / pk
    return {
        "original": orig_sum * scale,
        "fixed": fixed_sum * scale,
        "kick": k_loop * scale,
        "bass": b_loop * scale,
    }


def render_kb_audition_buffers(
    k_lr: np.ndarray,
    b_lr: np.ndarray,
    bpm: float,
    fix_nudge_ms: float,
    fix_shift_deg: float,
    f0_hz: float,
    sr: int = DEFAULT_SR,
    n_bars: int = 2,
) -> dict[str, np.ndarray]:
    """Render 4 pure-linear multi-fix A/B audition candidates plus Kick/Bass solos at identical linear gain.

    Candidates (zero EQ coloration, zero nonlinear limiting/compression, single shared scalar gain):
      * `original`: unmodified Kick + Bass sum
      * `delay_nudge`: pure-linear circular time shift of bass by `fix_nudge_ms`
      * `polarity_flip`: pure-linear `-1.0` sign inversion on bass
      * `allpass`: pure-linear unity-magnitude (`|H(f)| == 1.0`) all-pass phase rotation of bass by
        `fix_shift_deg` at `f0_hz`
      * `kick`, `bass`: solo stems at the same shared linear gain
    """
    k_st = ensure_stereo(k_lr)
    b_st = ensure_stereo(b_lr)
    n = min(len(k_st), len(b_st))
    k_st, b_st = k_st[:n], b_st[:n]

    spb = 60.0 * sr / float(bpm)
    k0 = detect_kick_beat_offset(k_st, bpm=bpm, sr=sr)
    max_beats = max(1, int((n - k0) // spb))
    use_beats = min(max_beats, max(1, int(n_bars) * 4))
    loop_n = min(n - k0, int(round(use_beats * spb)))
    if loop_n < 256:
        k_loop = k_st.copy()
        b_loop = b_st.copy()
    else:
        k_loop = k_st[k0:k0 + loop_n].copy()
        b_loop = b_st[k0:k0 + loop_n].copy()

    nudge_smp = int(round(float(fix_nudge_ms) * 1e-3 * sr))
    b_delay = np.roll(b_loop, nudge_smp, axis=0) if len(b_loop) > 0 else b_loop.copy()
    b_polarity = -1.0 * b_loop
    b_allpass = apply_allpass_phase_rotation(b_loop, sr=sr, f0_hz=f0_hz, shift_deg=fix_shift_deg, circular=True)

    orig_sum = k_loop + b_loop
    delay_sum = k_loop + b_delay
    polarity_sum = k_loop + b_polarity
    allpass_sum = k_loop + b_allpass

    # Tiny 0.5 ms edge fade on loop wrap guarantees zero click on seamless loop wrap
    fade_n = min(len(k_loop) // 8, max(1, int(round(0.0005 * sr))))
    if fade_n > 1:
        fi = np.linspace(0.0, 1.0, fade_n)[:, None]
        fo = np.linspace(1.0, 0.0, fade_n)[:, None]
        for buf in (orig_sum, delay_sum, polarity_sum, allpass_sum, k_loop, b_loop):
            buf[:fade_n] *= fi
            buf[-fade_n:] *= fo

    # Single shared linear gain across ALL 4 candidates + solos so comparison has zero loudness bias
    pk = max(
        float(np.max(np.abs(orig_sum))),
        float(np.max(np.abs(delay_sum))),
        float(np.max(np.abs(polarity_sum))),
        float(np.max(np.abs(allpass_sum))),
        float(np.max(np.abs(k_loop))),
        float(np.max(np.abs(b_loop))),
        1e-9,
    )
    target_pk = 10.0 ** (-1.5 / 20.0)
    scale = target_pk / pk
    return {
        "original": orig_sum * scale,
        "delay_nudge": delay_sum * scale,
        "polarity_flip": polarity_sum * scale,
        "allpass": allpass_sum * scale,
        "kick": k_loop * scale,
        "bass": b_loop * scale,
    }


def _peak_downsample(arr: np.ndarray, n_points: int) -> list[float]:
    """Peak-preserving signed downsample so crisp 2–10 kHz kick clicks never alias away."""
    m = len(arr)
    pts = max(32, int(n_points))
    if m <= pts:
        return [round(float(v), 4) for v in arr]
    edges = np.linspace(0, m, pts + 1, dtype=int)
    out = np.empty(pts, dtype=np.float64)
    for i in range(pts):
        seg = arr[edges[i]:max(edges[i] + 1, edges[i + 1])]
        out[i] = seg[int(np.argmax(np.abs(seg)))]
    return [round(float(v), 4) for v in out]


def extract_handoff_waveform(
    k_lr: np.ndarray,
    b_lr: np.ndarray,
    bpm: float,
    sr: int = DEFAULT_SR,
    handoff_frac: float = 0.25,
    n_points: int = 360,
    primary_f0_hz: float | None = None,
) -> dict:
    """Compute a beat-averaged zoomed mono waveform of Kick, Bass, and Sum across one full beat.

    When `primary_f0_hz` is known on a multi-note bassline, averages only beats playing the primary
    pitch (within ±0.4 semitones) so shifted bass notes don't destructively average into flat mush.
    Uses peak-preserving signed downsampling so sharp kick click transients remain visible.
    """
    k_st = ensure_stereo(k_lr)
    b_st = ensure_stereo(b_lr)
    n = min(len(k_st), len(b_st))
    km = to_mono(k_st[:n])
    bm = to_mono(b_st[:n])

    spb = 60.0 * sr / float(bpm)
    spb_i = max(16, int(round(spb)))
    k0 = detect_kick_beat_offset(k_st[:n], bpm=bpm, sr=sr)
    n_beats = int((n - k0) // spb)

    acc_k = np.zeros(spb_i, dtype=np.float64)
    acc_b = np.zeros(spb_i, dtype=np.float64)
    used = 0
    for bi in range(n_beats):
        s0 = k0 + int(round(bi * spb))
        if s0 + spb_i <= n:
            seg_k = km[s0:s0 + spb_i]
            seg_b = bm[s0:s0 + spb_i]
            if float(np.max(np.abs(seg_k))) <= 1e-4:
                continue
            if primary_f0_hz is not None:
                est = estimate_f0_hz(seg_b[int(round(0.45 * spb_i)):], sr=sr)
                if est is not None and abs(12.0 * math.log2(est / float(primary_f0_hz))) > 0.45:
                    continue
            acc_k += seg_k
            acc_b += seg_b
            used += 1
    if used == 0:
        # Fallback if pitch filter excluded all beats
        for bi in range(n_beats):
            s0 = k0 + int(round(bi * spb))
            if s0 + spb_i <= n and float(np.max(np.abs(km[s0:s0 + spb_i]))) > 1e-4:
                acc_k += km[s0:s0 + spb_i]
                acc_b += bm[s0:s0 + spb_i]
                used += 1
    if used == 0:
        span = min(n, spb_i)
        acc_k[:span] = km[:span]
        acc_b[:span] = bm[:span]
        used = 1
    acc_k /= used
    acc_b /= used
    acc_sum = acc_k + acc_b

    scale = max(float(np.max(np.abs(acc_k))), float(np.max(np.abs(acc_b))), float(np.max(np.abs(acc_sum))), 1e-9)
    beat_ms = 60000.0 / float(bpm)
    pts = max(32, int(n_points))
    t_ms = np.linspace(0.0, beat_ms, pts)
    return {
        "beat_ms": round(beat_ms, 2),
        "boundary_ms": round(beat_ms * float(handoff_frac), 2),
        "beats_averaged": used,
        "t_ms": [round(float(v), 2) for v in t_ms],
        "kick": _peak_downsample(acc_k / scale, pts),
        "bass": _peak_downsample(acc_b / scale, pts),
        "sum": _peak_downsample(acc_sum / scale, pts),
    }
