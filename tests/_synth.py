"""Shared deterministic synthetic audio generator for dropcheck QA and torture tests.

All signals are purely analytic or fixed-seed NumPy arrays (zero copyrighted audio).
"""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import tempfile
import wave

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from dropcheck.core.io import DEFAULT_SR, ensure_stereo, require_ffmpeg, run_subprocess, write_pcm24_wav

# Complete chromatic sub/bass range C1 (32.70 Hz) through G2 (98.00 Hz)
NOTES_C1_TO_G2: tuple[tuple[str, float], ...] = (
    ("C1", 32.7032),
    ("C#1", 34.6478),
    ("D1", 36.7081),
    ("Eb1", 38.8909),
    ("E1", 41.2034),
    ("F1", 43.6535),
    ("F#1", 46.2493),
    ("G1", 48.9994),
    ("Ab1", 51.9131),
    ("A1", 55.0000),
    ("Bb1", 58.2705),
    ("B1", 61.7354),
    ("C2", 65.4064),
    ("C#2", 69.2957),
    ("D2", 73.4162),
    ("Eb2", 77.7817),
    ("E2", 82.4069),
    ("F2", 87.3071),
    ("F#2", 92.4986),
    ("G2", 97.9989),
)

NOTES_SPARSE: tuple[tuple[str, float], ...] = (
    ("C1", 32.7032),
    ("E1", 41.2034),
    ("G1", 48.9994),
    ("B1", 61.7354),
    ("C2", 65.4064),
    ("G2", 97.9989),
)

# Canonical bass harmonic amplitude profiles (H1, H2, H3, ...)
HARM_PURE: tuple[float, ...] = (1.0,)
HARM_H2_HOT_SAW: tuple[float, ...] = (1.0, 1.35, 0.70, 0.45, 0.30, 0.20, 0.15, 0.10)
HARM_H3_CARVED_H4_STRONG: tuple[float, ...] = (1.0, 1.20, 0.15, 1.10, 0.25, 0.15)
HARM_ODD_SQUARE: tuple[float, ...] = (1.0, 0.0, 1.0 / 3.0, 0.0, 1.0 / 5.0, 0.0, 1.0 / 7.0)
HARM_ODD_SQUARE_H3_HOT: tuple[float, ...] = (1.0, 0.0, 2.5)

STYLE_HANDOFF_FRAC: dict[str, float] = {
    "rolling_16th": 0.25,
    "offbeat_8th": 0.50,
    "sustained_sub": 0.125,
}


def wrap_angle_err_deg(got: float, expected: float) -> float:
    """Shortest angular distance between `got` and `expected` in degrees (in [0, 180])."""
    return abs((float(got) - float(expected) + 180.0) % 360.0 - 180.0)


def synth_kb_pair(
    bpm: float = 142.0,
    n_beats: int = 12,
    f0_hz: float = 49.0,
    *,
    sr: int = DEFAULT_SR,
    style: str = "rolling_16th",
    phase_deg: float = 0.0,
    f0_per_beat: list[float] | None = None,
    phase_deg_per_beat: list[float] | None = None,
    harmonics: tuple[float, ...] = HARM_PURE,
    harmonic_phases_deg: tuple[float, ...] | None = None,
    chirp: bool = True,
    click: bool = True,
    gated_kick_s: float | None = None,
    gated_floor_db: float | None = None,
    lpf_sweep: bool = False,
    rand_reset: bool = False,
    kick_amp: float = 0.55,
    bass_amp: float = 0.40,
    stereo_sub_side_db: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize deterministic 4/4 stereo `(kick_lr, bass_lr)` with exact known handoff phase.

    - Supports `rolling_16th`, `offbeat_8th`, and `sustained_sub`.
    - When `chirp=True`, the exponential pitch drop is asymptotically phase-aligned to `cos(2*pi*f0*t)`
      so the settled kick tail at the handoff matches the analytical reference phase.
    - When `gated_kick_s` is set, the kick body is gated after `gated_kick_s` seconds (either to 0.0
      or to `gated_floor_db` below body amplitude) to test `NO_OVERLAP` detection.
    - When `lpf_sweep=True` (rolling_16th), runs a realistic downward 4-pole LPF envelope sweep per 16th.
    """
    if style not in STYLE_HANDOFF_FRAC:
        raise ValueError(f"Unsupported style {style!r}")
    spb = 60.0 * sr / float(bpm)
    spb_i = int(round(spb))
    n = int(round((n_beats + 1) * spb))
    k = np.zeros(n, dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)

    frac = STYLE_HANDOFF_FRAC[style]
    q = int(round(spb * frac))
    t16 = spb / 4.0

    f0s = f0_per_beat if f0_per_beat is not None else [float(f0_hz)] * n_beats
    phs = phase_deg_per_beat if phase_deg_per_beat is not None else [float(phase_deg)] * n_beats

    min_f0 = min(f0s)
    q_s = q / float(sr)
    win_s = 3.0 / min_f0 + 0.02
    tail_end_s = max(0.24, q_s + win_s + 0.04)
    tail_decay = max(0.07, (tail_end_s - 0.06) / 2.2)

    for bi in range(n_beats):
        s0 = int(round(bi * spb))
        t = np.arange(spb_i, dtype=np.float64) / float(sr)
        f0 = float(f0s[bi])
        phi_h1 = float(phs[bi])

        # Kick
        clk = (0.60 * np.exp(-t / 0.0015) * np.sin(2.0 * math.pi * 3500.0 * t)) if click else 0.0
        if chirp:
            tau = 0.008 if style == "sustained_sub" else 0.015
            pk = 2.0 * math.pi * f0 * t - 2.0 * math.pi * 180.0 * tau * np.exp(-t / tau)
        else:
            pk = 2.0 * math.pi * f0 * t

        if gated_kick_s is not None:
            floor_lin = 0.0 if gated_floor_db is None else (10.0 ** (gated_floor_db / 20.0))
            ek = np.where(t < gated_kick_s, np.minimum(1.0, t / 0.002), floor_lin)
        else:
            ek = np.where(t < tail_end_s, np.minimum(1.0, t / 0.002) * np.exp(-np.maximum(0.0, t - 0.06) / tail_decay), 0.0)

        k_beat = clk + kick_amp * ek * np.cos(pk)
        e = min(n, s0 + spb_i)
        k[s0:e] += k_beat[: e - s0]

        # Bass
        if style == "rolling_16th":
            for ni in (1, 2, 3):
                a = int(round(ni * t16))
                c = min(spb_i, int(round((ni + 1) * t16)))
                ln = c - a
                if ln <= 4:
                    continue
                tt = np.arange(ln, dtype=np.float64) / float(sr)
                t_ref = tt if rand_reset else t[a:c]
                sig = np.zeros(ln, dtype=np.float64)
                for h_idx, h_amp in enumerate(harmonics, start=1):
                    if h_amp == 0.0:
                        continue
                    ph_d = phi_h1 if h_idx == 1 else (
                        harmonic_phases_deg[h_idx - 1]
                        if (harmonic_phases_deg is not None and h_idx - 1 < len(harmonic_phases_deg))
                        else phi_h1
                    )
                    sig += h_amp * np.cos(2.0 * math.pi * f0 * h_idx * t_ref + math.radians(ph_d))

                if lpf_sweep:
                    y = np.zeros(ln, dtype=np.float64)
                    zi = None
                    for i in range(0, ln, 64):
                        fc = 175.0 + (3200.0 - 175.0) * math.exp(-(i / float(sr)) / 0.015)
                        sos = butter(4, min(fc, 0.45 * sr), btype="lowpass", fs=float(sr), output="sos")
                        if zi is None:
                            zi = np.zeros((sos.shape[0], 2))
                        y[i : i + 64], zi = sosfilt(sos, sig[i : i + 64], zi=zi)
                    sig = y

                ramp = min(int(0.003 * sr), max(1, ln // 6))
                env = np.ones(ln, dtype=np.float64)
                env[:ramp] = np.linspace(0.0, 1.0, ramp)
                env[-ramp:] = np.linspace(1.0, 0.0, ramp)
                b_seg = bass_amp * env * sig
                e2 = min(n, s0 + c)
                if e2 > s0 + a:
                    b[s0 + a : e2] += b_seg[: e2 - (s0 + a)]
        else:
            a = q
            c = spb_i
            ln = c - a
            if ln > 4:
                sig = np.zeros(ln, dtype=np.float64)
                for h_idx, h_amp in enumerate(harmonics, start=1):
                    if h_amp == 0.0:
                        continue
                    ph_d = phi_h1 if h_idx == 1 else (
                        harmonic_phases_deg[h_idx - 1]
                        if (harmonic_phases_deg is not None and h_idx - 1 < len(harmonic_phases_deg))
                        else phi_h1
                    )
                    sig += h_amp * np.cos(2.0 * math.pi * f0 * h_idx * t[a:c] + math.radians(ph_d))
                ramp = min(int(0.005 * sr), max(1, ln // 6))
                env = np.ones(ln, dtype=np.float64)
                env[:ramp] = np.linspace(0.0, 1.0, ramp)
                env[-ramp:] = np.linspace(1.0, 0.0, ramp)
                b_seg = bass_amp * env * sig
                e2 = min(n, s0 + c)
                if e2 > s0 + a:
                    b[s0 + a : e2] += b_seg[: e2 - (s0 + a)]

    k_lr = np.column_stack([k, k])
    if stereo_sub_side_db is None:
        b_lr = np.column_stack([b, b])
    else:
        side_gain = 10.0 ** (stereo_sub_side_db / 20.0)
        # Quadrature side component in the sub band so L/R power stays symmetric
        tt_full = np.arange(n, dtype=np.float64) / float(sr)
        b_rms = math.sqrt(float(np.mean(b * b)) + 1e-24)
        side = (b_rms * math.sqrt(2.0) * side_gain) * np.sin(2.0 * math.pi * float(f0s[0]) * tt_full)
        b_lr = np.column_stack([b + side, b - side])

    return k_lr, b_lr


def synth_groove_drop(
    bpm: float = 142.0,
    n_beats: int = 16,
    sr: int = DEFAULT_SR,
    kick_gain_db: float = 0.0,
    hi_gain_db: float = -18.0,
    sub_40_db: float = -40.0,
) -> np.ndarray:
    """Deterministic stereo 4/4 drop with distinct kick Q0, bass Q2..Q3, and top-end energy."""
    spb = 60.0 * sr / float(bpm)
    spb_i = int(round(spb))
    n = int(round(n_beats * spb))
    y_l = np.zeros(n, dtype=np.float64)
    y_r = np.zeros(n, dtype=np.float64)
    kg = 10.0 ** (kick_gain_db / 20.0)
    hg = 10.0 ** (hi_gain_db / 20.0)
    sg = 10.0 ** (sub_40_db / 20.0)

    for bi in range(n_beats):
        s0 = int(round(bi * spb))
        t = np.arange(spb_i, dtype=np.float64) / float(sr)
        k_env = np.where(t < 0.085, np.exp(-t / 0.045), 0.0)
        kick = kg * 0.50 * (k_env * np.sin(2.0 * math.pi * 65.0 * t) + 0.5 * np.exp(-t / 0.002) * np.sin(2.0 * math.pi * 4000.0 * t))
        b_env = np.where(t >= 0.50 * (spb / float(sr)), 1.0, 0.0)
        bass = 0.32 * b_env * np.sin(2.0 * math.pi * 55.0 * t)
        rumble = sg * b_env * np.sin(2.0 * math.pi * 40.0 * t)
        # Mild stereo shimmer in highs so L and R are genuinely distinct
        hi_l = hg * np.sin(2.0 * math.pi * 3500.0 * t)
        hi_r = hg * np.cos(2.0 * math.pi * 3500.0 * t)
        e = min(n, s0 + spb_i)
        y_l[s0:e] += (kick + bass + rumble + hi_l)[: e - s0]
        y_r[s0:e] += (kick + bass + rumble + hi_r)[: e - s0]
    return np.column_stack([y_l, y_r])


# --------------------------------------------------------------------------------------
# Stereo / Phase / Mono Generators
# --------------------------------------------------------------------------------------

def broadband_source(dur_s: float = 2.0, sr: int = DEFAULT_SR, seed: int = 7) -> np.ndarray:
    """Deterministic multi-partial + light noise mono source (~-12 dBFS peak)."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(seed)
    x = sum(np.sin(2.0 * np.pi * f * t + i) / (1 + i) for i, f in enumerate((220.0, 330.0, 523.0, 880.0, 1760.0)))
    return 0.25 * x / max(float(np.max(np.abs(x))), 1e-12) + 0.01 * rng.standard_normal(n)


def white_noise(dur_s: float = 2.0, sr: int = DEFAULT_SR, seed: int = 1, amp: float = 0.1) -> np.ndarray:
    """Seeded deterministic white noise mono buffer."""
    n = int(round(dur_s * sr))
    return float(amp) * np.random.default_rng(seed).standard_normal(n)


def highpassed_hat(dur_s: float = 2.0, sr: int = DEFAULT_SR, cutoff_hz: float = 8000.0, seed: int = 5) -> np.ndarray:
    """Periodic brickwall-FFT high-passed noise with exact zero energy below `cutoff_hz`."""
    n = int(round(dur_s * sr))
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    spec[np.fft.rfftfreq(n, 1.0 / float(sr)) < float(cutoff_hz)] = 0.0
    y = np.fft.irfft(spec, n=n)
    return 0.10 * y / max(float(np.std(y)), 1e-12)


def antiphase_stereo(x: np.ndarray, right_gain: float = 1.0) -> np.ndarray:
    """Build `[x, -right_gain * x]` stereo buffer."""
    arr = np.asarray(x, dtype=np.float64)
    return np.column_stack([arr, -float(right_gain) * arr])


def haas_delay_stereo(x: np.ndarray, delay_ms: float, sr: int = DEFAULT_SR) -> np.ndarray:
    """Build `[x, delayed(x, delay_ms)]` stereo Haas-effect buffer."""
    arr = np.asarray(x, dtype=np.float64)
    d = max(0, int(round(float(delay_ms) * 1e-3 * sr)))
    r = np.zeros_like(arr)
    if d == 0:
        r[:] = arr
    elif d < len(arr):
        r[d:] = arr[:-d]
    return np.column_stack([arr, r])


def hard_pan_with_bleed(x: np.ndarray, bleed_db: float = -80.0, invert_bleed: bool = True) -> np.ndarray:
    """Hard-panned Left channel with tiny (`bleed_db`) in-phase or inverted bleed on Right."""
    arr = np.asarray(x, dtype=np.float64)
    g = 10.0 ** (float(bleed_db) / 20.0)
    if invert_bleed:
        g = -g
    return np.column_stack([arr, g * arr])


def hat_with_lowmid_antiphase(
    dur_s: float = 2.0,
    sr: int = DEFAULT_SR,
    residue_re_hat_db: float = -30.0,
    tone_hz: float = 200.0,
    seed: int = 5,
) -> np.ndarray:
    """Brickwall high-passed hat (mono) + pure anti-phase low-mid sine at exact `residue_re_hat_db`."""
    h = highpassed_hat(dur_s=dur_s, sr=sr, cutoff_hz=8000.0, seed=seed)
    t = np.arange(len(h), dtype=np.float64) / float(sr)
    hat_rms = float(np.std(h))
    res_amp = math.sqrt(2.0) * hat_rms * (10.0 ** (float(residue_re_hat_db) / 20.0))
    res = res_amp * np.sin(2.0 * math.pi * float(tone_hz) * t)
    return np.column_stack([h + res, h - res])


def stereo_sub_tone(
    f0_hz: float = 55.0,
    dur_s: float = 2.0,
    sr: int = DEFAULT_SR,
    side_re_mid_db: float = -6.0,
    mid_amp: float = 0.35,
    quadrature: bool = True,
) -> np.ndarray:
    """Stereo sub tone with exact controlled Side/Mid ratio (dB)."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = np.ones(n, dtype=np.float64)
    ramp = min(int(0.010 * sr), n // 8)
    env[:ramp] = np.linspace(0.0, 1.0, ramp)
    env[-ramp:] = np.linspace(1.0, 0.0, ramp)
    mid = float(mid_amp) * np.sin(2.0 * math.pi * float(f0_hz) * t) * env
    s_amp = float(mid_amp) * (10.0 ** (float(side_re_mid_db) / 20.0))
    side = s_amp * (np.cos if quadrature else np.sin)(2.0 * math.pi * float(f0_hz) * t) * env
    return np.column_stack([mid + side, mid - side])


# --------------------------------------------------------------------------------------
# Loudness / Mastering / I/O Generators
# --------------------------------------------------------------------------------------

def inter_sample_over_signal(
    dur_s: float = 2.0,
    sr: int = DEFAULT_SR,
    sample_peak_dbfs: float = -0.1,
) -> np.ndarray:
    """Exact `fs/4` cosine shifted by `pi/4` whose discrete peak is `sample_peak_dbfs` while 4x True Peak is ~+2.9 dBTP."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = np.ones(n, dtype=np.float64)
    ramp = min(int(0.010 * sr), n // 8)
    env[:ramp] = np.linspace(0.0, 1.0, ramp)
    env[-ramp:] = np.linspace(1.0, 0.0, ramp)
    sample_peak_lin = 10.0 ** (float(sample_peak_dbfs) / 20.0)
    cont_amp = sample_peak_lin / (math.sqrt(2.0) / 2.0)
    sig = cont_amp * np.cos(2.0 * math.pi * (float(sr) / 4.0) * t + math.pi / 4.0) * env
    return np.column_stack([sig, sig])


def dc_offset_signal(
    dc: float = 0.35,
    dur_s: float = 2.0,
    sr: int = DEFAULT_SR,
    ac_amp: float = 0.0,
    ac_hz: float = 440.0,
) -> np.ndarray:
    """Pure DC offset or AC sine + DC offset stereo buffer."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = np.full(n, float(dc), dtype=np.float64)
    if ac_amp != 0.0:
        sig = sig + float(ac_amp) * np.sin(2.0 * math.pi * float(ac_hz) * t)
    return np.column_stack([sig, sig])


def single_sample_clip_signal(
    dur_s: float = 2.0,
    sr: int = DEFAULT_SR,
    body_amp: float = 0.25,
    clip_val: float = 1.0,
    clip_offset: int = 0,
) -> np.ndarray:
    """Clean sine body (~-12 dBFS) with exactly one clipped sample (`clip_val`) in both channels."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = np.ones(n, dtype=np.float64)
    ramp = min(int(0.010 * sr), n // 8)
    env[:ramp] = np.linspace(0.0, 1.0, ramp)
    env[-ramp:] = np.linspace(1.0, 0.0, ramp)
    sig = float(body_amp) * np.sin(2.0 * math.pi * 220.0 * t) * env
    idx = min(n - 1, max(0, (n // 2) + int(clip_offset)))
    sig[idx] = float(clip_val)
    return np.column_stack([sig, sig])


def digital_silence(dur_s: float = 2.0, sr: int = DEFAULT_SR) -> np.ndarray:
    """Exact all-zero stereo buffer."""
    return np.zeros((int(round(dur_s * sr)), 2), dtype=np.float64)


def clean_master_signal(
    dur_s: float = 4.0,
    sr: int = DEFAULT_SR,
    peak_dbfs: float = -2.0,
    silent_tail_s: float = 1.0,
) -> np.ndarray:
    """Clean mono-sub + mid tone master peaking at `peak_dbfs` with optional silent tail."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = np.ones(n, dtype=np.float64)
    ramp = min(int(0.010 * sr), n // 8)
    env[:ramp] = np.linspace(0.0, 1.0, ramp)
    tail_n = int(round(silent_tail_s * sr))
    if 0 < tail_n < n - 2 * ramp:
        fade_end = n - tail_n
        fade_start = max(ramp, fade_end - int(0.05 * sr))
        env[fade_start:fade_end] = np.linspace(1.0, 0.0, fade_end - fade_start)
        env[fade_end:] = 0.0
    else:
        env[-ramp:] = np.linspace(1.0, 0.0, ramp)
    amp = 10.0 ** (float(peak_dbfs) / 20.0)
    sig = amp * env * (0.7 * np.sin(2.0 * math.pi * 60.0 * t) + 0.3 * np.sin(2.0 * math.pi * 1000.0 * t))
    return np.column_stack([sig, sig])


def write_pcm16_wav(path: str | Path, x: np.ndarray, sr: int = DEFAULT_SR) -> None:
    """Write 16-bit PCM WAV directly via stdlib wave (portable on POSIX & Windows)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    pcm = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(int(arr.shape[1]))
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())


def write_audio_format(path: str | Path, x_lr: np.ndarray, sr: int, fmt: str) -> Path:
    """Write stereo audio in one of: `wav_16`, `wav_24`, `wav_32f`, `flac_16`, `flac_24`, `mp3_320`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = ensure_stereo(x_lr)
    if fmt == "wav_16":
        write_pcm16_wav(p, arr, sr=sr)
        return p
    if fmt == "wav_24":
        write_pcm24_wav(p, arr, sr=sr)
        return p

    exe = require_ffmpeg("ffmpeg")
    codec_args = {
        "wav_32f": ["-c:a", "pcm_f32le"],
        "flac_16": ["-c:a", "flac", "-sample_fmt", "s16"],
        "flac_24": ["-c:a", "flac", "-sample_fmt", "s32"],
        "mp3_320": ["-c:a", "libmp3lame", "-b:a", "320k"],
    }
    if fmt not in codec_args:
        raise ValueError(f"Unsupported audio format {fmt!r}")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src.wav"
        write_pcm24_wav(src, arr, sr=sr)
        cmd = [exe, "-v", "error", "-y", "-i", str(src), *codec_args[fmt], str(p)]
        run_subprocess(cmd, text=True, check=True)
    return p


def write_corrupt_audio_files(folder: Path) -> dict[str, Path]:
    """Create a suite of malformed / corrupt audio files in `folder` for negative I/O tests."""
    folder.mkdir(parents=True, exist_ok=True)
    payloads = {
        "empty": b"",
        "garbage": b"NOT_AN_AUDIO_FILE_DROPCHECK_CORRUPT_TEST" * 16,
        "truncated_riff": b"RIFF\x24\x00\x00\x00WAVEfmt ",
        "bad_flac_magic": b"fLaC\x00\x00\x00\x22" + b"\xff" * 24,
    }
    out: dict[str, Path] = {}
    for name, data in payloads.items():
        ext = ".flac" if "flac" in name else ".wav"
        fp = folder / f"corrupt_{name}{ext}"
        fp.write_bytes(data)
        out[name] = fp
    return out


# --------------------------------------------------------------------------------------
# Mathematical Invariance Transforms
# --------------------------------------------------------------------------------------

def prepend_silence(x_lr: np.ndarray, ms: float, sr: int = DEFAULT_SR) -> np.ndarray:
    """Prepend `ms` milliseconds of exact digital silence to stereo `(N, 2)` audio."""
    arr = ensure_stereo(x_lr)
    n_pad = max(0, int(round(float(ms) * 1e-3 * sr)))
    if n_pad == 0:
        return arr.copy()
    return np.vstack([np.zeros((n_pad, 2), dtype=np.float64), arr])


def swap_lr(x_lr: np.ndarray) -> np.ndarray:
    """Swap Left and Right channels (`[L, R] -> [R, L]`)."""
    arr = ensure_stereo(x_lr)
    return arr[:, [1, 0]].copy()


def scale_db(x_lr: np.ndarray, db: float) -> np.ndarray:
    """Apply exact linear gain corresponding to `db` decibels."""
    return ensure_stereo(x_lr) * (10.0 ** (float(db) / 20.0))


def resample_stereo(x_lr: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality rational polyphase resampling of stereo `(N, 2)` audio between sample rates."""
    arr = ensure_stereo(x_lr)
    if int(orig_sr) == int(target_sr):
        return arr.copy()
    frac = Fraction(int(target_sr), int(orig_sr))
    return np.column_stack([
        resample_poly(arr[:, ch], frac.numerator, frac.denominator)
        for ch in range(2)
    ])
