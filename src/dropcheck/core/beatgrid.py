"""Exact musical time-grid math, pitch parsing, beat-0 alignment, and active-drop window detection."""

from __future__ import annotations

import math
import re

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt
from scipy.signal.windows import hann

from dropcheck.core.io import DEFAULT_SR, bs1770_lufs, ensure_stereo, to_mono

_NOTE_OFFSETS = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
    "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8,
    "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11,
}
_NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_NOTE_RE = re.compile(r"^([A-Ga-g])([#bB]?)(-?\d+)$")


def bar_sample(bar_1based: int, bpm: float, sr: int = DEFAULT_SR) -> int:
    """Exact rounded sample index of the downbeat of a 1-based bar (zero cumulative drift)."""
    if bpm <= 0.0:
        raise ValueError(f"bpm must be positive, got {bpm}")
    return int(round((bar_1based - 1) * 4.0 * 60.0 * sr / float(bpm)))


def bars_length_samples(n_bars: int, bpm: float, sr: int = DEFAULT_SR) -> int:
    return bar_sample(n_bars + 1, bpm=bpm, sr=sr)


def tempo_grid_ms(bpm: float) -> dict[str, float]:
    """Return exact musical time divisions (ms) and RT60 targets (s) derived strictly from `bpm`."""
    if bpm <= 0.0:
        raise ValueError(f"bpm must be positive, got {bpm}")
    beat_ms = 60000.0 / float(bpm)
    bar_ms = 4.0 * beat_ms
    return {
        "bpm": round(float(bpm), 4),
        "beat_ms": round(beat_ms, 3),
        "bar_ms": round(bar_ms, 3),
        "div_1_64_ms": round(bar_ms / 64.0, 3),
        "div_1_32_ms": round(bar_ms / 32.0, 3),
        "div_1_16_ms": round(bar_ms / 16.0, 3),
        "div_1_8_ms": round(bar_ms / 8.0, 3),
        "div_3_16_ms": round(3.0 * bar_ms / 16.0, 3),
        "div_1_4_ms": round(beat_ms, 3),
        "rt60_half_bar_s": round(0.5 * bar_ms * 1e-3, 4),
        "rt60_1bar_s": round(1.0 * bar_ms * 1e-3, 4),
        "rt60_2bar_s": round(2.0 * bar_ms * 1e-3, 4),
        "rt60_4bar_s": round(4.0 * bar_ms * 1e-3, 4),
    }


def note_to_hz(note_or_hz: str | float | int) -> float:
    """Parse a note name (e.g. 'G1', 'F#1', 'Bb1') or numeric Hz into exact A4=440 Hz frequency."""
    if isinstance(note_or_hz, (int, float)):
        hz = float(note_or_hz)
        if hz <= 0.0:
            raise ValueError(f"Frequency must be positive, got {hz}")
        return hz
    s = str(note_or_hz).strip()
    try:
        hz = float(s)
        if hz <= 0.0:
            raise ValueError(f"Frequency must be positive, got {hz}")
        return hz
    except ValueError:
        pass
    m = _NOTE_RE.match(s)
    if not m:
        raise ValueError(f"Could not parse note or Hz: {note_or_hz!r} (examples: 'G1', 'F#1', '49.0')")
    letter, acc, oct_s = m.group(1).upper(), m.group(2).upper(), int(m.group(3))
    key = letter + acc
    if key not in _NOTE_OFFSETS:
        raise ValueError(f"Unknown pitch class: {key!r}")
    midi = (oct_s + 1) * 12 + _NOTE_OFFSETS[key]
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def hz_to_note(hz: float) -> str:
    """Convert frequency in Hz to nearest equal-tempered note name (e.g. 49.0 -> 'G1')."""
    if hz <= 0.0:
        return "?"
    midi = int(round(69.0 + 12.0 * math.log2(hz / 440.0)))
    name = _NOTE_NAMES[midi % 12]
    octave = (midi // 12) - 1
    return f"{name}{octave}"


def estimate_f0_hz(
    x_mono: np.ndarray,
    sr: int = DEFAULT_SR,
    lo_hz: float = 30.0,
    hi_hz: float = 115.0,
) -> float | None:
    """Parabolic-interpolated Hann-windowed FFT fundamental estimator inside [lo_hz, hi_hz]."""
    arr = to_mono(x_mono)
    n = len(arr)
    if n < 256 or float(np.sqrt(np.mean(arr ** 2))) < 1e-5:
        return None
    n_fft = max(16384, 1 << int(math.ceil(math.log2(max(n * 4, 16384)))))
    w = hann(n, sym=False)
    spec = np.abs(np.fft.rfft(arr * w, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(sr))
    mask = (freqs >= lo_hz) & (freqs <= hi_hz)
    idxs = np.where(mask)[0]
    if len(idxs) < 3:
        return None
    sub_spec = spec[idxs]
    rel_pk = int(np.argmax(sub_spec))
    pk = int(idxs[rel_pk])
    # Require clear tonal prominence over median floor in the sub band
    if float(spec[pk]) < 2.5 * float(np.median(sub_spec) + 1e-12):
        return None
    if 0 < pk < len(spec) - 1:
        y0, y1, y2 = math.log(spec[pk - 1] + 1e-24), math.log(spec[pk] + 1e-24), math.log(spec[pk + 1] + 1e-24)
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = max(-0.5, min(0.5, delta))
        return float((pk + delta) * sr / n_fft)
    return float(freqs[pk])


def detect_kick_beat_offset(x_lr: np.ndarray, bpm: float, sr: int = DEFAULT_SR) -> int:
    """Find sample offset (in `[0, spb)`) of kick attack beat-0 by folding low body + click energy.

    Uses 20-150 Hz low-body peak to anchor the kick body, then scans 15-80 ms earlier for the
    1.5-10 kHz click transient (falls back to low-body rise edge on pure sub kicks without click).
    """
    mono = to_mono(x_lr)
    spb = 60.0 * sr / float(bpm)
    spb_i = int(round(spb))
    if len(mono) < spb_i or spb_i < 64:
        return 0
    sos_lo = butter(4, [20.0, 150.0], btype="bandpass", fs=float(sr), output="sos")
    padlen = min(3 * (2 * len(sos_lo) + 1), max(0, len(mono) - 2))
    mlo = sosfiltfilt(sos_lo, mono, padlen=padlen) if padlen >= 3 else mono
    sos_tk = butter(4, [1500.0, min(10000.0, 0.45 * sr)], btype="bandpass", fs=float(sr), output="sos")
    tk = sosfilt(sos_tk, mono) ** 2

    fold_lo = np.zeros(spb_i, dtype=np.float64)
    fold_tk = np.zeros(spb_i, dtype=np.float64)
    n_beats = int(len(mono) // spb)
    for b in range(n_beats):
        s0 = int(round(b * spb))
        if s0 + spb_i <= len(mono):
            fold_lo += mlo[s0:s0 + spb_i] ** 2
            fold_tk += tk[s0:s0 + spb_i]
    k30 = max(3, int(round(0.030 * sr)))
    sm = np.convolve(
        np.concatenate([fold_lo[-k30:], fold_lo, fold_lo[:k30]]),
        np.ones(k30) / k30,
        mode="same",
    )[k30:-k30]
    pk_body = int(np.argmax(sm))
    lo_d = min(int(round(0.005 * sr)), spb_i // 4)
    hi_d = min(int(round(0.130 * sr)), int(round(0.45 * spb_i)))
    cand = [(pk_body - d) % spb_i for d in range(lo_d, max(lo_d + 1, hi_d))]
    tk_max = float(np.max(fold_tk))
    tk_med = float(np.median(fold_tk) + 1e-12)
    tk_cand_max = float(np.max(fold_tk[cand])) if cand else 0.0

    def _wrap_near_zero(idx_raw: int) -> int:
        off = int(idx_raw % spb_i)
        return 0 if off >= spb_i - int(round(0.005 * sr)) else off

    if tk_max > 1e-10 and tk_cand_max > 2.5 * tk_med and tk_cand_max >= 0.15 * tk_max:
        best_atk = max(cand, key=lambda idx: float(fold_tk[idx]))
        return _wrap_near_zero(best_atk - int(round(0.0004 * sr)))

    # Bass-heavy mix fallback: if pk_body landed on a clickless bass swell, locate the beat's
    # sharpest click transient that is immediately followed by 20-150 Hz kick-body energy.
    if tk_max > 1e-10 and tk_max > 10.0 * tk_med:
        body_lo = int(round(0.008 * sr))
        body_hi = min(int(round(0.075 * sr)), spb_i // 3)
        fold_lo_dbl = np.concatenate([fold_lo, fold_lo])
        cs = np.concatenate([[0.0], np.cumsum(fold_lo_dbl)])
        top_idx = np.where(fold_tk >= 0.25 * tk_max)[0]
        if len(top_idx):
            best_atk = max(
                (int(i) for i in top_idx),
                key=lambda i: float(fold_tk[i]) * float(cs[i + body_hi] - cs[i + body_lo]),
            )
            return _wrap_near_zero(best_atk - int(round(0.0004 * sr)))

    # Pure-sub kick fallback: walk backward from pk_body to where smoothed body first rises past 15% of peak
    thr = 0.15 * float(sm[pk_body])
    for d in range(1, min(int(round(0.100 * sr)), spb_i // 2)):
        idx = (pk_body - d) % spb_i
        if sm[idx] <= thr:
            return _wrap_near_zero(idx)
    return _wrap_near_zero(pk_body - int(round(0.025 * sr)))


def find_active_drop_window(
    x_lr: np.ndarray,
    bpm: float,
    sr: int = DEFAULT_SR,
    n_bars: int = 8,
    step_bars: int = 2,
) -> tuple[int, int, float]:
    """Return `(start_sample, end_sample, lufs)` of the loudest sustained `n_bars` drop window."""
    arr = ensure_stereo(x_lr)
    win_n = bars_length_samples(n_bars, bpm=bpm, sr=sr)
    if len(arr) <= win_n:
        return 0, len(arr), bs1770_lufs(arr, sr=sr)
    off = detect_kick_beat_offset(arr, bpm=bpm, sr=sr)
    step_n = max(1, bars_length_samples(step_bars, bpm=bpm, sr=sr))
    best_s = off
    best_lufs = float("-inf")
    s = off
    while s + win_n <= len(arr):
        lv = bs1770_lufs(arr[s:s + win_n], sr=sr)
        if lv > best_lufs:
            best_lufs = lv
            best_s = s
        s += step_n
    return int(best_s), int(best_s + win_n), round(float(best_lufs), 3)
