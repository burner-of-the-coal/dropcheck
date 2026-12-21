"""Exact musical time-grid math, pitch parsing, beat-0 alignment, and active-drop window detection."""

from __future__ import annotations

import math
import re

import numpy as np
from scipy.signal import butter, lfilter, resample_poly, sosfilt, sosfiltfilt
from scipy.signal.windows import hann

from dropcheck.core.io import DEFAULT_SR, _kweight_coeffs, bs1770_lufs, ensure_stereo, to_mono

_NOTE_OFFSETS = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
    "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8,
    "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11,
}
_NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_NOTE_RE = re.compile(r"^([A-Ga-g])([#bB]?)(-?\d+)$")
_NOTE_HUMAN_RE = re.compile(r"^([A-Ga-g])([#b]?)(?:\s*(?:minor|major|min|maj|m))?$", re.IGNORECASE)

# Shared harmonic / sub-harmonic disambiguation thresholds (power ratios, used by beatgrid & phase)
SUBHARMONIC_POWER_RATIO: float = 0.15       # >= -8.2 dB H1/H2 power -> true fundamental, not an octave jump
HARMONIC_GUARD_POWER_RATIO: float = 0.04    # >= -14.0 dB primary_f0/est power -> overtone lock, keep primary_f0


def _wls_harmonic_fit(
    y_w: np.ndarray,
    tt: np.ndarray,
    sw: np.ndarray,
    f_hz: float,
    n_harm: int = 3,
    sr: float = DEFAULT_SR,
) -> tuple[float, list[float]]:
    """Joint Hann-weighted least-squares fit of DC + harmonics 1..n_harm of `f_hz` on `(L, M)` matrix `y_w`.

    Returns `(explained_energy, [p_h1, p_h2, ...])` where `explained_energy = ||y_w||_F^2 - ||y_w - A C||_F^2`.
    """
    eff_harm = sum(1 for k in range(1, n_harm + 1) if k * f_hz < 0.45 * sr)
    if eff_harm == 0:
        return -float("inf"), [0.0] * n_harm
    e1 = np.exp(1j * (2.0 * np.pi * f_hz) * tt)
    a = np.empty((len(tt), 1 + 2 * eff_harm), dtype=np.float64)
    a[:, 0] = sw
    ek = e1
    for k in range(eff_harm):
        a[:, 1 + 2 * k] = ek.real * sw
        a[:, 2 + 2 * k] = ek.imag * sw
        if k + 1 < eff_harm:
            ek = ek * e1
    g_raw = a.T @ a
    g = g_raw.copy()
    reg = 1e-6 * float(np.mean(np.diag(g_raw)))
    g[np.diag_indices_from(g)] += reg
    rhs = a.T @ y_w
    coef = np.linalg.solve(g, rhs)
    explained = float(np.sum(coef * (2.0 * rhs - g_raw @ coef)))
    harm_p = [float(np.sum(coef[1 + 2 * k] ** 2 + coef[2 + 2 * k] ** 2)) for k in range(eff_harm)]
    if eff_harm < n_harm:
        harm_p.extend([0.0] * (n_harm - eff_harm))
    return explained, harm_p


def subharmonic_power_ratio(
    segments: list[np.ndarray],
    f_sub: float,
    f_dom: float,
    sr: int = DEFAULT_SR,
) -> float:
    """Joint Hann-weighted LS power ratio `P(f_sub) / P(f_dom)` across settled segments.

    Fits `[1, cos/sin(f_sub), cos/sin(f_dom)]` simultaneously so Hann main-lobe leakage from a pure
    `f_dom` note cannot fake `f_sub` energy (even at 160–174 BPM for C1/C2 where `f_dom - f_sub < 2`
    Hann bins), while a genuine `f_sub` + hot `f_dom` overtone retains its true power ratio.
    """
    p_sub = 0.0
    p_dom = 0.0
    for seg in segments:
        if len(seg) < 64:
            continue
        w = hann(len(seg), sym=False)
        sw = np.sqrt(w)
        tt = np.arange(len(seg), dtype=np.float64) / float(sr)
        p1 = 2.0 * np.pi * f_sub * tt
        p2 = 2.0 * np.pi * f_dom * tt
        basis = np.column_stack([np.ones_like(tt), np.cos(p1), np.sin(p1), np.cos(p2), np.sin(p2)])
        a = basis * sw[:, None]
        g = a.T @ a
        g[np.diag_indices_from(g)] += 1e-6 * float(np.mean(np.diag(g)))
        coef = np.linalg.solve(g, a.T @ (seg * sw))
        p_sub += float(coef[1] ** 2 + coef[2] ** 2)
        p_dom += float(coef[3] ** 2 + coef[4] ** 2)
    return p_sub / max(p_dom, 1e-24)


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
    """Parse a note name (e.g. 'G1', 'Gm', 'F# minor', 'Bb') or numeric Hz into exact A4=440 Hz frequency.

    Octave-less key names (e.g. 'G', 'Gm', 'F# minor') default to octave 1 (C1=32.7 Hz .. B1=61.7 Hz),
    the standard sub-bass fundamental octave for 4-on-the-floor electronic club music.
    """
    if isinstance(note_or_hz, (int, float)):
        hz = float(note_or_hz)
        if hz <= 0.0:
            raise ValueError(f"Frequency must be positive, got {hz}")
        return hz
    s = str(note_or_hz).strip()
    if s.lower().endswith("hz"):
        s = s[:-2].strip()
    try:
        hz = float(s)
        if hz <= 0.0:
            raise ValueError(f"Frequency must be positive, got {hz}")
        return hz
    except ValueError:
        pass
    m = _NOTE_RE.match(s)
    if m:
        letter, acc, oct_s = m.group(1).upper(), m.group(2).upper(), int(m.group(3))
    else:
        mh = _NOTE_HUMAN_RE.match(s)
        if not mh:
            raise ValueError(
                f"Could not parse note or Hz: {note_or_hz!r} (examples: 'G1', 'Gm', 'F# minor', '49.0')"
            )
        letter, acc, oct_s = mh.group(1).upper(), mh.group(2).upper(), 1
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
    sub_med = float(np.median(sub_spec) + 1e-12)
    rel_pk = int(np.argmax(sub_spec))
    pk = int(idxs[rel_pk])
    # Require clear tonal prominence over median floor in the sub band
    if float(spec[pk]) < 2.5 * sub_med:
        return None
    # Sub-harmonic guard: if the winning peak is an octave/twelfth harmonic (2*f0 or 3*f0) of a
    # genuinely tonal fundamental peak inside [lo_hz, hi_hz], prefer the fundamental (prevents
    # H2-hot sawtooth basses from octave-jumping when upper-mids/harmonics are EQ'd).
    f_pk = float(freqs[pk])
    s_pk = float(spec[pk])
    for div in (3, 2):
        f_sub = f_pk / float(div)
        if not (lo_hz <= f_sub <= hi_hz):
            continue
        semi = 2.0 ** (0.6 / 12.0)
        sub_mask = (freqs[idxs] >= f_sub / semi) & (freqs[idxs] <= f_sub * semi)
        cand = np.where(sub_mask)[0]
        if len(cand) == 0:
            continue
        best_j = int(cand[int(np.argmax(spec[idxs[cand]]))])
        sub_idx = int(idxs[best_j])
        is_local_pk = (
            0 < sub_idx < len(spec) - 1
            and spec[sub_idx] >= spec[sub_idx - 1]
            and spec[sub_idx] >= spec[sub_idx + 1]
        )
        if is_local_pk and float(spec[sub_idx]) >= math.sqrt(SUBHARMONIC_POWER_RATIO) * s_pk and float(spec[sub_idx]) >= 2.5 * sub_med:
            pk = sub_idx
            break
    if 0 < pk < len(spec) - 1:
        y0, y1, y2 = math.log(spec[pk - 1] + 1e-24), math.log(spec[pk] + 1e-24), math.log(spec[pk + 1] + 1e-24)
        denom = y0 - 2.0 * y1 + y2
        if y1 >= y0 and y1 >= y2 and denom < -1e-12:
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
            return float((pk + delta) * sr / n_fft)
    return float(freqs[pk])


def _estimate_wls_f0_from_segments(
    segs: list[np.ndarray],
    sr: int = DEFAULT_SR,
    lo_hz: float = 30.0,
    hi_hz: float = 115.0,
    n_harm: int = 5,
) -> float | None:
    """Shared joint Hann-weighted multi-harmonic WLS fundamental estimator over settled equal-length segments."""
    if not segs:
        return None
    seg_len = len(segs[0])
    if seg_len < 256:
        return None

    y_mat = np.column_stack(segs)
    # Decimate cleanly into a ~4.8 kHz working band (Nyquist ~2.4 kHz >> 5 * 115 Hz = 575 Hz)
    # so WLS harmonic sweeps stay ~8-10x faster at 44.1/48/96 kHz with zero aliasing or edge bias.
    dec = max(1, min(int(sr // 4800), seg_len // 128))
    if dec > 1 and (hi_hz * n_harm) < 0.35 * (float(sr) / float(dec)):
        y_mat = resample_poly(y_mat, 1, dec, axis=0, padtype="line")
        sr_eff = float(sr) / float(dec)
        seg_len_eff = y_mat.shape[0]
    else:
        sr_eff = float(sr)
        seg_len_eff = seg_len

    w = hann(seg_len_eff, sym=False)
    n_fft = max(2048, 1 << int(math.ceil(math.log2(max(seg_len_eff * 8, 2048)))))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr_eff)
    acc_pwr = np.sum(np.abs(np.fft.rfft(y_mat * w[:, None], n=n_fft, axis=0)) ** 2, axis=1)
    idxs = np.where((freqs >= lo_hz) & (freqs <= hi_hz))[0]
    if len(idxs) < 3:
        return None
    sub_pwr = acc_pwr[idxs]
    broad_mask = (freqs >= lo_hz) & (freqs <= max(400.0, hi_hz * 3.0))
    broad_med = float(np.median(acc_pwr[broad_mask])) if np.any(broad_mask) else float(np.median(sub_pwr))
    if float(np.max(sub_pwr)) < 3.0 * (broad_med + 1e-24):
        return None

    # Joint multi-harmonic Hann-weighted least-squares model fit across all settled segments at once.
    # Argmax is intentionally unguarded so an H2-hot note above hi_hz / 2 (e.g. B1/C2/F2 with 2*f0 > 115 Hz)
    # never slides off pitch to a detuned neighbor; harmonic disambiguation runs strictly post-selection.
    sw = np.sqrt(w)
    y_w = y_mat * sw[:, None]
    tt = np.arange(seg_len_eff, dtype=np.float64) / sr_eff

    n_semi = int(math.ceil(12.0 * math.log2(hi_hz / lo_hz) * 2.0)) + 1
    coarse = lo_hz * (2.0 ** (np.arange(n_semi) / 24.0))
    coarse = coarse[coarse <= hi_hz]

    best_f: float | None = None
    best_fe = -float("inf")
    for f_cand in coarse:
        fe, _ = _wls_harmonic_fit(y_w, tt, sw, float(f_cand), n_harm=n_harm, sr=sr_eff)
        if fe > best_fe:
            best_fe = fe
            best_f = float(f_cand)
    if best_f is None:
        return None

    def _refine_around(f_center: float) -> tuple[float, float, list[float]]:
        fine = f_center * (2.0 ** (np.linspace(-0.6, 0.6, 25) / 12.0))
        fine = fine[(fine >= lo_hz) & (fine <= hi_hz)]
        best_fe_loc = -float("inf")
        best_f_loc = f_center
        best_hp_loc = [0.0] * n_harm
        for f_cand in fine:
            fe, hp = _wls_harmonic_fit(y_w, tt, sw, float(f_cand), n_harm=n_harm, sr=sr_eff)
            if fe > best_fe_loc:
                best_fe_loc = fe
                best_f_loc = float(f_cand)
                best_hp_loc = hp
        # 1-cent micro-refinement: 11 points spanning +/-5 cents (one 5-cent step either side) around the
        # 5-cent optimum, so the result is no longer quantized to the 5-cent lattice (max error 0.5 cent,
        # ~0.014 Hz at G1 = 49.00 Hz, instead of up to 2.5 cents / ~0.07 Hz).
        f_mid = best_f_loc
        micro = f_mid * (2.0 ** (np.linspace(-0.05, 0.05, 11) / 12.0))
        micro = micro[(micro >= lo_hz) & (micro <= hi_hz)]
        for f_cand in micro:
            if float(f_cand) == f_mid:
                continue
            fe, hp = _wls_harmonic_fit(y_w, tt, sw, float(f_cand), n_harm=n_harm, sr=sr_eff)
            if fe > best_fe_loc:
                best_fe_loc = fe
                best_f_loc = float(f_cand)
                best_hp_loc = hp
        return best_f_loc, best_fe_loc, best_hp_loc

    best_f2, _, best_hp2 = _refine_around(best_f)

    # Post-selection harmonic disambiguation (mutually exclusive):
    # 1. If H1 is weak relative to dominant overtones (< SUBHARMONIC_POWER_RATIO), climb up to the
    #    strongest overtone (2*f..n_harm*f) that lies inside [lo_hz, hi_hz]; otherwise keep best_f2.
    # 2. If H1 is healthy, check sub-harmonics f/2 and f/3 (catches carved-harmonic / hot-overtone
    #    basses where a higher-octave fit beats f0) and snap down to the highest-explained-energy fundamental.
    max_over = max(best_hp2[1:]) if len(best_hp2) > 1 else 0.0
    if best_hp2[0] < SUBHARMONIC_POWER_RATIO * max_over:
        mult_order = sorted(range(2, len(best_hp2) + 1), key=lambda m: best_hp2[m - 1], reverse=True)
        for mult in mult_order:
            if best_hp2[0] >= SUBHARMONIC_POWER_RATIO * best_hp2[mult - 1]:
                continue
            f_up = best_f2 * float(mult)
            if lo_hz <= f_up <= hi_hz:
                up_f, _, _ = _refine_around(f_up)
                return up_f
        return best_f2

    best_sub_f: float | None = None
    best_sub_fe = -float("inf")
    for div in (2, 3):
        f_sub = best_f2 / float(div)
        if not (lo_hz <= f_sub <= hi_hz):
            continue
        sub_f, sub_fe, sub_hp = _refine_around(f_sub)
        sub_max_over = max(sub_hp[1:]) if len(sub_hp) > 1 else 0.0
        if sub_hp[0] < SUBHARMONIC_POWER_RATIO * sub_max_over:
            continue
        if subharmonic_power_ratio(segs, sub_f, best_f2, sr=sr) < SUBHARMONIC_POWER_RATIO:
            continue
        if sub_fe > best_sub_fe:
            best_sub_fe = sub_fe
            best_sub_f = sub_f
    if best_sub_f is not None:
        return best_sub_f
    return best_f2


def estimate_rolling16_f0_hz(
    x_mono: np.ndarray,
    bpm: float,
    beat_offset: int = 0,
    sr: int = DEFAULT_SR,
    lo_hz: float = 30.0,
    hi_hz: float = 115.0,
) -> float | None:
    """Comb-immune fundamental estimator for phase-retriggered (`RAND=0`) rolling 16th basslines.

    A multi-beat FFT of identical phase-reset 16th notes only has comb teeth at `k * f_16th`
    (e.g. `5 * 9.467 = 47.33 Hz` at 142 BPM, missing `G1 = 49.00 Hz`), and downward filter-envelope
    sweeps add phase lag during the first half of each note. This estimator extracts the settled
    second half (`[0.50..0.94]`) of individual N2 & N3 16th notes (zero phase-reset boundaries inside
    any window), gates out broadband noise via FFT prominence, then fits a joint 5-harmonic
    Hann-weighted least-squares model (`_wls_harmonic_fit`) across all segments simultaneously with
    post-selection upward/downward harmonic disambiguation (immune to Hann main-lobe H1/H2 pulling on
    short windows and to H2/H4 octave jumps when upper-mids are carved).
    """
    arr = to_mono(x_mono)
    n = len(arr)
    if n < 512 or bpm <= 0.0 or lo_hz <= 0.0 or hi_hz <= lo_hz or float(np.sqrt(np.mean(arr * arr))) < 1e-5:
        return None
    spb = 60.0 * sr / float(bpm)
    t16 = spb / 4.0
    n_beats = max(1, int((n - beat_offset) // spb))
    seg_len = int(round(0.44 * t16))
    if seg_len < 256:
        return None
    segs: list[np.ndarray] = []

    for bi in range(n_beats):
        s0 = int(beat_offset) + int(round(bi * spb))
        for ni in (2, 3):  # N2 and N3 16th notes (cleanest, clear of kick tail)
            a = s0 + int(round((ni + 0.50) * t16))
            c = a + seg_len
            if a < 0 or c > n:
                continue
            seg = arr[a:c] - float(np.mean(arr[a:c]))
            if float(np.sqrt(np.mean(seg * seg))) < 1e-5:
                continue
            segs.append(seg)

    return _estimate_wls_f0_from_segments(segs, sr=sr, lo_hz=lo_hz, hi_hz=hi_hz, n_harm=5)


def estimate_beat_f0_hz(
    x_mono: np.ndarray,
    bpm: float,
    beat_offset: int = 0,
    sr: int = DEFAULT_SR,
    handoff_frac: float = 0.50,
    lo_hz: float = 30.0,
    hi_hz: float = 115.0,
) -> float | None:
    """Comb-immune fundamental estimator for beat-synchronous offbeat-8th / sustained-sub basslines.

    Extracts the settled intra-beat bass slice `[seg_start..0.94] * spb` (clear of beat-reset
    boundaries that otherwise create `k * f_beat` comb teeth in a whole-clip FFT) and runs the same
    joint 5-harmonic Hann-weighted least-squares model as `estimate_rolling16_f0_hz`.
    """
    arr = to_mono(x_mono)
    n = len(arr)
    if n < 512 or bpm <= 0.0 or lo_hz <= 0.0 or hi_hz <= lo_hz or float(np.sqrt(np.mean(arr * arr))) < 1e-5:
        return None
    spb = 60.0 * sr / float(bpm)
    n_beats = max(1, int((n - beat_offset) // spb))
    seg_start = min(0.86, max(float(handoff_frac) + 0.05, 0.45))
    seg_end = 0.94
    seg_len = int(round((seg_end - seg_start) * spb))
    if seg_len < 256:
        return None
    segs: list[np.ndarray] = []

    for bi in range(n_beats):
        s0 = int(beat_offset) + int(round(bi * spb))
        a = s0 + int(round(seg_start * spb))
        c = a + seg_len
        if a < 0 or c > n:
            continue
        seg = arr[a:c] - float(np.mean(arr[a:c]))
        if float(np.sqrt(np.mean(seg * seg))) < 1e-5:
            continue
        segs.append(seg)

    return _estimate_wls_f0_from_segments(segs, sr=sr, lo_hz=lo_hz, hi_hz=hi_hz, n_harm=5)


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

    def _wrap_near_zero(idx_raw: int, tol_s: float = 0.001) -> int:
        off = int(idx_raw % spb_i)
        return 0 if off >= spb_i - int(round(tol_s * sr)) else off

    if tk_max > 1e-10 and tk_cand_max > 2.5 * tk_med and tk_cand_max >= 0.15 * tk_max:
        best_atk = max(cand, key=lambda idx: float(fold_tk[idx]))
        return _wrap_near_zero(best_atk - int(round(0.0004 * sr)), tol_s=0.001)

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
            return _wrap_near_zero(best_atk - int(round(0.0004 * sr)), tol_s=0.001)

    # Pure-sub kick fallback: walk backward from pk_body to where smoothed body first rises past 15% of peak
    thr = 0.15 * float(sm[pk_body])
    for d in range(1, min(int(round(0.100 * sr)), spb_i // 2)):
        idx = (pk_body - d) % spb_i
        if sm[idx] <= thr:
            return _wrap_near_zero(idx, tol_s=0.003)
    return _wrap_near_zero(pk_body - int(round(0.025 * sr)), tol_s=0.003)


# 4/4 pulse-lock confidence constants (see `estimate_bpm_with_confidence`). Each one is a measured property of the
# audio, never a genre/song target: they gate *whether a kick-driven pulse exists*, not what it should sound like.
_BPM_WIN_S: float = 24.0             # analysis window length (s); hop is half a window
_BPM_ACTIVE_DB: float = 30.0         # windows > 30 dB below the loudest window are silence / fade tails, not content
_PULSE_ACF_MIN: float = 0.28         # beat-lag onset autocorrelation a window needs to count as pulse-locked
_KICK_BAND_ENERGY_MIN: float = 0.01  # 30-160 Hz energy >= 1% (-20 dB) of window energy (blocks treble filter leakage)
_KICK_CREST_MIN: float = 2.5         # beat-folded 30-160 Hz onset-flux crest (peak / mean): impulsive, beat-locked attack
_KICK_PULSE_WIDTH_MAX: float = 0.20  # max fraction of beat where folded 30-160 Hz onset flux >= 50% peak (FWHM <= 1/5 beat)
_TEMPO_CLUSTER_TOL: float = 0.012    # windows within +/-1.2 % BPM belong to the same tempo (allows slow drift)
_PULSE_COVERAGE_LO: float = 0.20     # pulse coverage at/below which confidence is 0 (an isolated drum section)
_PULSE_COVERAGE_HI: float = 0.35     # pulse coverage at/above which confidence is the full median window lock


def _bpm_window_pulse(
    o_lo: np.ndarray,
    o_hi: np.ndarray,
    eff_env_sr: float,
    min_bpm: float,
    max_bpm: float,
) -> tuple[float, float, float, float] | None:
    """Score one analysis window: `(bpm, acf_conf, kick_crest, kick_width)` or `None` (no pulse).

    `o_lo` / `o_hi` are std-normalized positive-flux onset envelopes of the 30-160 Hz (26 ms RMS) and
    1.5-8 kHz (8 ms RMS) bands at `eff_env_sr`.
    """
    if not (math.isfinite(min_bpm) and math.isfinite(max_bpm)) or min_bpm <= 0.0 or max_bpm < min_bpm:
        raise ValueError(f"Invalid BPM range: min_bpm={min_bpm}, max_bpm={max_bpm}")
    m_len = min(len(o_lo), len(o_hi))
    if m_len < int(round(2.5 * eff_env_sr)):
        return None
    o_lo, o_hi = o_lo[:m_len], o_hi[:m_len]

    hi_peakiness = float(np.max(o_hi)) if len(o_hi) else 0.0
    if hi_peakiness > 4.0:
        env = 0.40 * o_lo + 0.60 * o_hi
    else:
        env = 0.80 * o_lo + 0.20 * o_hi
    if float(np.std(env)) < 1e-6:
        return None
    env = env - float(np.mean(env))

    n_fft = 1 << int(math.ceil(math.log2(len(env) * 2)))
    spec = np.fft.rfft(env, n=n_fft)
    acf_raw = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:len(env)]
    if acf_raw[0] <= 1e-12:
        return None
    counts = np.arange(len(env), 0, -1, dtype=np.float64)
    acf = (acf_raw / counts) / (acf_raw[0] / float(len(env)))

    if len(acf) < 3:
        return None
    # acf_max3[l] = max(acf[max(1, l - 1) .. l + 1]): +/-1 lag tolerance for every harmonic lag
    acf_max3 = np.maximum(
        np.maximum(np.concatenate([[acf[0]], acf[:-1]]), acf), np.concatenate([acf[1:], [acf[-1]]])
    )
    acf_max3[1] = max(float(acf[1]), float(acf[2]))

    harmonics = np.array([1, 2, 3, 4, 5, 6, 8, 12, 16], dtype=np.float64)
    h_weights = np.array([1.0, 0.90, 0.70, 0.85, 0.45, 0.45, 0.65, 0.40, 0.30], dtype=np.float64)
    max_valid_lag = int(0.75 * len(env))

    def _score_bpms(cands: np.ndarray) -> np.ndarray:
        spb_f = 60.0 * eff_env_sr / cands
        lags = np.rint(harmonics[None, :] * spb_f[:, None]).astype(np.int64)
        valid = lags < max_valid_lag
        vals = acf_max3[np.clip(lags, 1, len(acf_max3) - 1)]
        num = np.sum(np.where(valid, h_weights[None, :] * vals, 0.0), axis=1)
        den = np.sum(np.where(valid, h_weights[None, :], 0.0), axis=1)
        prior = np.exp(-0.5 * (np.log2(cands / 132.0) / 0.50) ** 2)
        return np.where(den > 0.0, (num / np.maximum(den, 1e-12)) * prior, -1e9)

    coarse_bpms = np.arange(float(min_bpm), float(max_bpm) + 0.01, 0.25)
    if len(coarse_bpms) == 0:
        return None
    coarse_sc = _score_bpms(coarse_bpms)
    ci = int(np.argmax(coarse_sc))
    best_bpm, best_sc = float(coarse_bpms[ci]), float(coarse_sc[ci])
    if best_sc <= -1e8:
        return None

    fine_lo = max(float(min_bpm), best_bpm - 0.60)
    fine_hi = min(float(max_bpm), best_bpm + 0.60)
    fine_bpms = np.arange(fine_lo, fine_hi + 0.001, 0.02)
    if len(fine_bpms):
        fine_sc = _score_bpms(fine_bpms)
        fi = int(np.argmax(fine_sc))
        if float(fine_sc[fi]) > best_sc:
            best_bpm = float(fine_bpms[fi])

    lag1 = int(round(60.0 * eff_env_sr / best_bpm))
    lo_i = max(1, lag1 - 2)
    hi_i = min(len(acf) - 1, lag1 + 2)
    if lo_i > hi_i:
        return None
    peak_acf = float(np.max(acf[lo_i:hi_i + 1]))
    if peak_acf < 0.08:
        return None

    nearest_half = round(best_bpm * 2.0) / 2.0
    out_bpm = float(nearest_half) if abs(best_bpm - nearest_half) <= 0.12 else round(float(best_bpm), 2)

    # Kick-band impulse gate: fold the 30-160 Hz onset-flux envelope over every beat at `out_bpm`
    # (using the snapped tempo avoids 0.05-0.12 BPM ACF rounding drift from smearing the 50-beat fold).
    # A 4/4 kick is an impulsive, beat-locked low-band attack; sustained/swelling bass, pads, arps and
    # piano give a flat (low-crest) and/or smeared (wide-FWHM) onset fold.
    spb_f = 60.0 * eff_env_sr / out_bpm
    nb = int(round(spb_f))
    starts = np.rint(np.arange(int(m_len // spb_f) + 1) * spb_f).astype(np.int64)
    starts = starts[starts + nb <= m_len]
    if len(starts) < 2 or nb < 4:
        return None
    grid = starts[:, None] + np.arange(nb)[None, :]
    fold_on = np.mean(o_lo[grid], axis=0)
    on_pk = float(np.max(fold_on))
    on_mean = float(np.mean(fold_on))
    crest = on_pk / on_mean if on_mean > 1e-12 else 0.0
    width = float(np.mean(fold_on >= 0.5 * on_pk)) if on_pk > 1e-12 else 1.0

    return out_bpm, max(0.0, min(1.0, peak_acf)), crest, width


def estimate_bpm_with_confidence(
    x_lr: np.ndarray,
    sr: int = DEFAULT_SR,
    min_bpm: float = 95.0,
    max_bpm: float = 175.0,
) -> tuple[float | None, float]:
    """Return `(bpm, confidence)` where `confidence` in `[0, 1]` reflects sustained 4-on-the-floor kick-pulse lock.

    Each 24 s window (half-window hop, covering the whole file; windows > 30 dB below the loudest one are
    silence/fades and are skipped) is scored with a 26 ms smoothed 30-160 Hz onset envelope (immune to 40-60 Hz
    sub carrier ripple) paired with an 8 ms 1.5-8 kHz click envelope at a 500 Hz frame rate, comparing candidate
    BPMs directly across multi-beat lags (k = 1..16) without integer-lag harmonic rounding drift.

    A window is *pulse-locked* only when its beat-lag autocorrelation is >= 0.28 AND it passes a kick-band impulse
    gate: the 30-160 Hz band must carry >= 1 % (-20 dB) of the window's energy (blocking filter leakage from
    treble-only piano/hi-hat/vocal tracks), its beat-folded onset flux must peak >= 2.5x its mean, and its
    >= 50 %-peak onset width must stay <= 20 % of a beat (an impulsive, beat-synchronous kick attack). Drumless
    pads, arps, sustained/swelling basslines, synthapellas and solo piano fail this gate even when their notes
    are on-grid, so they cannot fake a 4/4 lock from hi-band note attacks or broad synth swells.

    The BPM is the dominant tempo (+/-1.2 %) among pulse-locked windows. Confidence is the median window lock of
    that tempo, scaled by its *coverage* (share of active windows): 0 at <= 20 % (an isolated drum section in an
    otherwise rubato / beatless piece), full at >= 35 % — so a 4/4 track is not diluted by a long beatless
    breakdown, and a loud beatless climax cannot hide the drums. With no pulse-locked window the best-scoring
    window's BPM is still returned, explicitly with confidence `0.0` (never a fabricated lock).
    """
    if not (math.isfinite(min_bpm) and math.isfinite(max_bpm)) or min_bpm <= 0.0 or max_bpm < min_bpm:
        raise ValueError(f"Invalid BPM range: min_bpm={min_bpm}, max_bpm={max_bpm}")
    mono = to_mono(x_lr)
    n = len(mono)
    if n < int(round(3.0 * sr)) or not np.all(np.isfinite(mono)) or float(np.std(mono)) < 1e-5:
        return None, 0.0
    mono = mono - float(np.mean(mono))

    sos_lo = butter(4, [30.0, 160.0], btype="bandpass", fs=float(sr), output="sos")
    sos_hi = butter(4, [1500.0, min(8000.0, 0.45 * sr)], btype="bandpass", fs=float(sr), output="sos")
    lo = sosfilt(sos_lo, mono)
    hi = sosfilt(sos_hi, mono)

    env_sr = 500.0
    hop = max(1, int(round(sr / env_sr)))
    eff_env_sr = float(sr) / float(hop)

    def _rms_env(sig: np.ndarray, win_ms: float) -> np.ndarray:
        w_n = max(3, int(round(win_ms * 1e-3 * sr)))
        cs = np.concatenate([[0.0], np.cumsum(sig * sig)])
        idx = np.arange(0, len(sig) - w_n, hop)
        return np.sqrt(np.maximum((cs[idx + w_n] - cs[idx]) / float(w_n), 0.0) + 1e-24)

    def _onset(rms: np.ndarray) -> np.ndarray:
        if len(rms) < 32:
            return np.zeros(0, dtype=np.float64)
        d = np.maximum(0.0, rms[3:] - rms[:-3])
        std = float(np.std(d))
        return (d / std) if std > 1e-9 else np.zeros_like(d)

    r_lo_all = _rms_env(lo, 26.0)
    r_hi_all = _rms_env(hi, 8.0)

    win_n = int(round(_BPM_WIN_S * sr))
    if n > win_n:
        step = max(1, win_n // 2)
        starts = list(range(0, n - win_n + 1, step))
        # Only append a final tail-aligned window when it covers at least half a stride of new audio,
        # avoiding double-weighting the last 24 s in track coverage for a tiny tail sliver.
        if (n - win_n) - starts[-1] >= step // 2:
            starts.append(n - win_n)
    else:
        starts = [0]
        win_n = n
    # Use DC-removed window AC variance (`np.var`) so a DC offset never shrinks `lo_frac` or marks silent DC active.
    cs_lo_pwr = np.concatenate([[0.0], np.cumsum(lo * lo)])
    win_e = [float(np.var(mono[s:s + win_n])) for s in starts]
    win_db = [10.0 * math.log10(max(e, 1e-24)) for e in win_e]
    loudest_db = max(win_db)
    # Same frame count per window as a standalone analysis of that window (identical result for short clips)
    n_fr_lo = len(range(0, win_n - max(3, int(round(26.0e-3 * sr))), hop))
    n_fr_hi = len(range(0, win_n - max(3, int(round(8.0e-3 * sr))), hop))

    results: list[tuple[float, float, float, float, float] | None] = []
    for s, we, wdb in zip(starts, win_e, win_db):
        if wdb < loudest_db - _BPM_ACTIVE_DB:
            continue
        f0 = s // hop
        r_lo_w = r_lo_all[f0:f0 + n_fr_lo]
        r_hi_w = r_hi_all[f0:f0 + n_fr_hi]
        o_lo_w = _onset(r_lo_w)
        o_hi_w = _onset(r_hi_w)
        res = _bpm_window_pulse(o_lo_w, o_hi_w, eff_env_sr, float(min_bpm), float(max_bpm))
        if res is None:
            results.append(None)
        else:
            lo_frac = ((cs_lo_pwr[s + win_n] - cs_lo_pwr[s]) / float(win_n)) / max(we, 1e-24)
            results.append((*res, float(lo_frac)))

    scored = [r for r in results if r is not None]
    if not scored:
        return None, 0.0
    pulse = [
        r for r in scored
        if (
            r[1] >= _PULSE_ACF_MIN
            and r[2] >= _KICK_CREST_MIN
            and r[3] <= _KICK_PULSE_WIDTH_MAX
            and r[4] >= _KICK_BAND_ENERGY_MIN
        )
    ]
    if not pulse:
        best_any = max(scored, key=lambda r: r[1])
        return best_any[0], 0.0

    best_cluster: list[tuple[float, float, float, float, float]] = []
    best_cluster_sc = -1.0
    for ref in pulse:
        members = [r for r in pulse if abs(r[0] - ref[0]) <= _TEMPO_CLUSTER_TOL * ref[0]]
        sc = sum(r[1] for r in members)
        if sc > best_cluster_sc:
            best_cluster_sc = sc
            best_cluster = members
    coverage = len(best_cluster) / float(len(results))
    ramp = (coverage - _PULSE_COVERAGE_LO) / (_PULSE_COVERAGE_HI - _PULSE_COVERAGE_LO)
    ramp = max(0.0, min(1.0, ramp))
    out_bpm = max(best_cluster, key=lambda r: r[1])[0]
    conf = float(np.median([r[1] for r in best_cluster])) * ramp
    return out_bpm, round(max(0.0, min(1.0, conf)), 3)


def estimate_bpm(
    x_lr: np.ndarray,
    sr: int = DEFAULT_SR,
    min_bpm: float = 95.0,
    max_bpm: float = 175.0,
) -> float | None:
    """Estimate tempo (BPM) for 4-on-the-floor electronic audio via smooth multi-beat onset comb."""
    bpm, _ = estimate_bpm_with_confidence(x_lr, sr=sr, min_bpm=min_bpm, max_bpm=max_bpm)
    return bpm


def find_active_drop_window(
    x_lr: np.ndarray,
    bpm: float,
    sr: int = DEFAULT_SR,
    n_bars: int = 8,
    step_bars: int = 2,
) -> tuple[int, int, float]:
    """Return `(start_sample, end_sample, lufs)` of the loudest sustained `n_bars` drop window.

    Uses single-pass K-weighting + cumulative block energies for exact BS.1770-4 gating at ~30x speed.
    """
    arr = ensure_stereo(x_lr)
    win_n = bars_length_samples(n_bars, bpm=bpm, sr=sr)
    if len(arr) <= win_n:
        return 0, len(arr), round(float(bs1770_lufs(arr, sr=sr)), 3)
    off = detect_kick_beat_offset(arr, bpm=bpm, sr=sr)
    step_n = max(1, bars_length_samples(step_bars, bpm=bpm, sr=sr))

    # Single-pass K-weight filtering over the entire clip
    (b1, a1), (b2, a2) = _kweight_coeffs(float(sr))
    y = lfilter(b2, a2, lfilter(b1, a1, arr, axis=0), axis=0)
    pwr = y[:, 0] ** 2 + y[:, 1] ** 2
    cs = np.concatenate([[0.0], np.cumsum(pwr)])
    blk_w = int(round(0.400 * sr))
    hop = max(1, int(round(0.100 * sr)))

    def _window_lufs(s0: int, s1: int) -> float:
        if s1 - s0 < blk_w:
            return float("-inf")
        starts = np.arange(s0, s1 - blk_w + 1, hop)
        z = (cs[starts + blk_w] - cs[starts]) / float(blk_w)
        l_blk = -0.691 + 10.0 * np.log10(np.maximum(z, 1e-24))
        k1 = l_blk > -70.0
        if not np.any(k1):
            return float("-inf")
        gamma = -0.691 + 10.0 * math.log10(float(np.mean(z[k1]))) - 10.0
        k2 = k1 & (l_blk > gamma)
        if not np.any(k2):
            k2 = k1
        return -0.691 + 10.0 * math.log10(float(np.mean(z[k2])))

    best_s = off
    best_lufs = float("-inf")
    s = off
    while s + win_n <= len(arr):
        lv = _window_lufs(s, s + win_n)
        if lv > best_lufs:
            best_lufs = lv
            best_s = s
        s += step_n
    return int(best_s), int(best_s + win_n), round(float(best_lufs), 3)
