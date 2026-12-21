"""Analytical closed-form and planted-fault truth tests for kick-bass phase & sub stereo."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dropcheck.core.beatgrid import estimate_bpm, estimate_f0_hz, hz_to_note, note_to_hz
from dropcheck.core.phase import (
    analyze_kb_phase,
    handoff_phase_deg,
    kb_cancellation_db,
    render_kb_preview_buffers,
    stereo_sub,
)

SR = 48000


def _synth_kb_beats(
    bpm: float = 142.0,
    n_beats: int = 16,
    f0_per_beat: list[float] | None = None,
    phase_deg_per_beat: list[float] | None = None,
    chirp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize clean deterministic 4/4 kick + rolling bass with exact known handoff phase."""
    spb = 60.0 * SR / bpm
    n = int(round((n_beats + 1) * spb))
    k = np.zeros(n, dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    q = int(round(spb / 4.0))
    f0s = f0_per_beat or [49.0] * n_beats
    phs = phase_deg_per_beat or [0.0] * n_beats

    for bi in range(n_beats):
        s0 = int(round(bi * spb))
        spb_i = int(round(spb))
        t = np.arange(spb_i, dtype=np.float64) / SR
        f0 = f0s[bi]
        phi = math.radians(phs[bi])

        # Kick: crisp click at t=0..2ms + optional chirp settling to f0 before boundary t=q/SR
        click = 0.6 * np.exp(-t / 0.0015) * np.sin(2.0 * math.pi * 3500.0 * t)
        if chirp:
            # Instantaneous phase of exponential pitch drop settling smoothly onto 2*pi*f0*t before handoff
            tau = 0.018
            f_add = 220.0 * np.exp(-t / tau)
            # Align asymptotic phase so at t >= 0.09s kick body equals cos(2*pi*f0*t)
            phase_k = 2.0 * math.pi * f0 * t - 2.0 * math.pi * 220.0 * tau * np.exp(-t / tau)
        else:
            phase_k = 2.0 * math.pi * f0 * t
        env_k = np.where(t < 0.22, np.exp(-np.maximum(0.0, t - 0.08) / 0.07), 0.0)
        k_beat = click + 0.55 * env_k * np.cos(phase_k)

        # Bass: starts smoothly at boundary q (N1..N3) with exact phase offset phi relative to cos(2*pi*f0*t)
        env_b = np.zeros(spb_i, dtype=np.float64)
        n_b = spb_i - q
        ramp = min(int(0.006 * SR), n_b // 4)
        env_b[q:] = 1.0
        env_b[q:q + ramp] = np.linspace(0.0, 1.0, ramp)
        env_b[-ramp:] = np.linspace(1.0, 0.0, ramp)
        b_beat = 0.45 * env_b * np.cos(2.0 * math.pi * f0 * t + phi)

        e = min(n, s0 + spb_i)
        k[s0:e] += k_beat[:e - s0]
        b[s0:e] += b_beat[:e - s0]

    return np.column_stack([k, k]), np.column_stack([b, b])


def test_note_parsing_roundtrip():
    assert abs(note_to_hz("G1") - 49.00) < 0.02
    assert abs(note_to_hz("A4") - 440.0) < 1e-6
    assert abs(note_to_hz("49.0") - 49.0) < 1e-6
    assert abs(note_to_hz("49 Hz") - 49.0) < 1e-6
    # Human key inputs without octave default to sub-bass octave 1
    assert abs(note_to_hz("G") - 49.00) < 0.02
    assert abs(note_to_hz("Gm") - 49.00) < 0.02
    assert abs(note_to_hz("G minor") - 49.00) < 0.02
    assert abs(note_to_hz("F# minor") - 46.25) < 0.05
    assert abs(note_to_hz("Bb") - 58.27) < 0.05
    assert abs(note_to_hz("Eb min") - 38.89) < 0.05
    assert hz_to_note(49.0) == "G1"
    assert hz_to_note(58.27) == "Bb1"


@pytest.mark.parametrize("true_bpm", [124.0, 128.0, 138.0, 142.0])
def test_estimate_bpm_recovers_four_on_the_floor_tempo(true_bpm: float):
    k, b = _synth_kb_beats(bpm=true_bpm, n_beats=24, chirp=True)
    got = estimate_bpm(k + b, sr=SR)
    assert got is not None
    assert abs(got - true_bpm) <= 0.6


def test_kb_preview_buffers_improve_out_of_phase_sum():
    # Plant a 150-degree cancellation error; preview 'fixed' sum must have dramatically higher low-end energy
    k, b = _synth_kb_beats(bpm=140.0, n_beats=12, phase_deg_per_beat=[150.0] * 12, chirp=False)
    diag = analyze_kb_phase(k, b, bpm=140.0, sr=SR, f0_hz=49.0, bass_style="rolling_16th", track_per_beat_f0=False)
    assert diag.status == "FAIL"
    bufs = render_kb_preview_buffers(k, b, bpm=140.0, fix_nudge_ms=diag.fix_nudge_ms, sr=SR, n_bars=2)
    assert set(bufs.keys()) == {"original", "fixed", "kick", "bass"}
    e_orig = float(np.mean(bufs["original"] ** 2))
    e_fix = float(np.mean(bufs["fixed"] ** 2))
    assert e_fix > e_orig * 1.15


@pytest.mark.parametrize("angle", [0.0, 45.0, -90.0, 135.0, 180.0])
def test_handoff_phase_deg_exact_angles(angle: float):
    n = SR
    t = np.arange(n, dtype=np.float64) / SR
    f0 = 49.0
    k = np.cos(2.0 * math.pi * f0 * t)
    b = np.cos(2.0 * math.pi * f0 * t + math.radians(angle))
    got = handoff_phase_deg(k, b, SR, boundary=n // 2, f0_hz=f0)
    assert got is not None
    # Wrap-aware angular error
    diff = abs((got - angle + 180.0) % 360.0 - 180.0)
    assert diff < 0.25


@pytest.mark.parametrize("angle", [0.0, 60.0, 90.0, 120.0])
def test_kb_cancellation_closed_form(angle: float):
    t = np.arange(SR, dtype=np.float64) / SR
    k = 0.5 * np.cos(2.0 * math.pi * 60.0 * t)
    b = 0.5 * np.cos(2.0 * math.pi * 60.0 * t + math.radians(angle))
    got = kb_cancellation_db(k, b, SR)
    expected = 10.0 * math.log10(1.0 + math.cos(math.radians(angle)))
    assert got is not None
    assert abs(got - expected) < 0.05


def test_chirping_kick_and_fix_nudge_self_consistency():
    # Plant a +65 deg phase error on a chirping kick + bass
    k, b = _synth_kb_beats(bpm=142.0, n_beats=12, phase_deg_per_beat=[65.0] * 12, chirp=True)
    diag = analyze_kb_phase(k, b, bpm=142.0, sr=SR, f0_hz=49.0, track_per_beat_f0=False)
    assert diag.beats_analyzed >= 10
    assert abs(diag.handoff_phase_signed_deg - 65.0) < 3.0
    # 65 deg with equal-ish levels still sums constructively over 80 ms -> alignment WARN, not a cancellation FAIL
    assert diag.handoff_cancel_80ms_db > 0.0
    assert diag.status == "WARN"

    # Apply the exact recommended fix_nudge_ms (delay bass by positive ms) and verify phase locks to ~0 deg!
    nudge_smp = int(round(diag.fix_nudge_ms * 1e-3 * SR))
    assert nudge_smp > 0
    b_fixed = np.zeros_like(b)
    b_fixed[nudge_smp:] = b[:-nudge_smp]
    diag_fixed = analyze_kb_phase(k, b_fixed, bpm=142.0, sr=SR, f0_hz=49.0, track_per_beat_f0=False)
    assert diag_fixed.handoff_phase_deg < 3.5
    assert diag_fixed.handoff_cancel_80ms_db > diag.handoff_cancel_80ms_db + 0.5
    assert diag_fixed.status == "PASS"


def test_multi_note_bassline_tracking():
    # Beats 0..7 on G1 (49 Hz @ 0 deg), Beats 8..15 shifted to Bb1 (58.27 Hz @ +90 deg)
    f0s = [49.0] * 8 + [58.27] * 8
    phs = [0.0] * 8 + [90.0] * 8
    k, b = _synth_kb_beats(bpm=142.0, n_beats=16, f0_per_beat=f0s, phase_deg_per_beat=phs, chirp=False)
    diag = analyze_kb_phase(k, b, bpm=142.0, sr=SR, f0_hz=49.0, track_per_beat_f0=True)
    assert "G1" in diag.per_note_phase_deg
    assert "Bb1" in diag.per_note_phase_deg
    assert diag.per_note_phase_deg["G1"]["phase_deg"] < 3.0
    assert abs(diag.per_note_phase_deg["Bb1"]["phase_signed_deg"] - 90.0) < 6.0


def test_stereo_sub_states():
    t = np.arange(SR, dtype=np.float64) / SR
    s = 0.5 * np.sin(2.0 * math.pi * 60.0 * t)
    c = 0.5 * np.cos(2.0 * math.pi * 60.0 * t)

    mono = stereo_sub(np.column_stack([s, s]), SR)
    assert mono["corr"] == pytest.approx(1.0, abs=1e-4)
    assert mono["side_to_mid_db"] < -90.0

    inv = stereo_sub(np.column_stack([s, -s]), SR)
    assert inv["corr"] == pytest.approx(-1.0, abs=1e-4)

    quad = stereo_sub(np.column_stack([s, c]), SR)
    assert abs(quad["corr"]) < 0.02
    assert abs(quad["side_to_mid_db"]) < 0.2
    assert abs(quad["mono_loss_db"] - (-3.01)) < 0.2

    sil = stereo_sub(np.zeros((SR, 2)), SR)
    assert sil["corr"] is None and sil["side_to_mid_db"] is None


def test_rolling16_comb_immune_auto_key_detection():
    # Reproduce real psytrance RAND=0 rolling-16th sawtooth at 142 BPM in G1 (49.00 Hz) with downward LPF sweep:
    # whole-clip FFT snaps to 5 * f_16th = 47.33 Hz (F#1), while settled-tail rolling-16th estimator recovers G1!
    from scipy.signal import butter, sosfilt

    bpm = 142.0
    spb = 60.0 * SR / bpm
    t16 = spb / 4.0
    f0_true = 49.00  # G1
    n_beats = 16
    n = int(round((n_beats + 1) * spb))
    k = np.zeros(n, dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for bi in range(n_beats):
        s0 = int(round(bi * spb))
        spb_i = int(round(spb))
        tk = np.arange(spb_i, dtype=np.float64) / SR
        e = min(n, s0 + spb_i)
        click = 0.5 * np.exp(-tk / 0.0015) * np.sin(2.0 * math.pi * 3500.0 * tk)
        body = 0.5 * np.where(tk < 0.20, np.exp(-np.maximum(0.0, tk - 0.08) / 0.06), 0.0) * np.cos(2.0 * math.pi * f0_true * tk)
        k[s0:e] += (click + body)[:e - s0]

        for ni in (1, 2, 3):
            ns = s0 + int(round(ni * t16))
            nl = int(round(t16))
            if ns + nl > n:
                continue
            tb = np.arange(nl, dtype=np.float64) / SR
            saw = sum((((-1) ** (h + 1)) / h) * np.sin(2.0 * math.pi * h * f0_true * tb) for h in range(1, 22))
            y = np.zeros(nl, dtype=np.float64)
            zi = None
            for i in range(0, nl, 64):
                fc = 175.0 + (3300.0 - 175.0) * math.exp(-(i / SR) / 0.015)
                sos = butter(4, min(fc, 0.45 * SR), btype="lowpass", fs=SR, output="sos")
                if zi is None:
                    zi = np.zeros((sos.shape[0], 2))
                y[i:i + 64], zi = sosfilt(sos, saw[i:i + 64], zi=zi)
            fade = int(0.005 * SR)
            y[-fade:] *= np.linspace(1.0, 0.0, fade)
            b[ns:ns + nl] += 0.4 * y

    whole_f0 = estimate_f0_hz(b, sr=SR)
    assert whole_f0 is not None and hz_to_note(whole_f0) == "F#1"  # confirms comb bug on naive FFT

    diag = analyze_kb_phase(
        np.column_stack([k, k]), np.column_stack([b, b]),
        bpm=bpm, sr=SR, f0_hz=None, bass_style="rolling_16th",
    )
    assert diag.key_detected is True
    assert diag.primary_note == "G1"
    assert abs(diag.primary_f0_hz - 49.0) < 1.2


def _synth_gliding_kick_beats(
    phi_deg: float,
    bpm: float = 142.0,
    n_beats: int = 16,
    f_hi: float = 55.0,
    f_lo: float = 49.0,
    t_a: float = 0.105,
    t_b: float = 0.160,
    bass_side: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Kick tail whose pitch glides `f_hi -> f_lo` across `[t_a, t_b]` (i.e. across the rolling-16th handoff).

    The bass (G1 = `f_lo`) starts at the handoff `q = spb / 4` phase-locked to the kick's *instantaneous* phase
    at `q` plus `phi_deg`. Because the kick keeps gliding after `q`, the f0-locked boundary angle drifts far
    from `phi_deg` while the real 80 ms sum can stay constructive. `bass_side` adds a quadrature Side component
    to the bass (stereo-sub defect).
    """
    spb = 60.0 * SR / bpm
    n = int(round((n_beats + 1) * spb))
    k = np.zeros(n, dtype=np.float64)
    b_mid = np.zeros(n, dtype=np.float64)
    b_side = np.zeros(n, dtype=np.float64)
    q = int(round(spb / 4.0))
    spb_i = int(round(spb))
    t = np.arange(spb_i, dtype=np.float64) / SR
    f_inst = np.where(t < t_a, f_hi, np.where(t < t_b, f_hi + (f_lo - f_hi) * (t - t_a) / (t_b - t_a), f_lo))
    ph_k = 2.0 * math.pi * np.cumsum(f_inst) / SR
    click = 0.6 * np.exp(-t / 0.0015) * np.sin(2.0 * math.pi * 3500.0 * t)
    env_k = np.where(t < 0.26, np.exp(-np.maximum(0.0, t - 0.08) / 0.09), 0.0)
    k_beat = click + 0.55 * env_k * np.cos(ph_k)
    env_b = np.zeros(spb_i, dtype=np.float64)
    ramp = int(0.006 * SR)
    env_b[q:] = 1.0
    env_b[q:q + ramp] = np.linspace(0.0, 1.0, ramp)
    env_b[-ramp:] = np.linspace(1.0, 0.0, ramp)
    arg = 2.0 * math.pi * f_lo * (t - t[q]) + ph_k[q] + math.radians(phi_deg)
    bm_beat = 0.45 * env_b * np.cos(arg)
    bs_beat = 0.45 * bass_side * env_b * np.sin(arg)
    for bi in range(n_beats):
        s0 = int(round(bi * spb))
        e = min(n, s0 + spb_i)
        k[s0:e] += k_beat[:e - s0]
        b_mid[s0:e] += bm_beat[:e - s0]
        b_side[s0:e] += bs_beat[:e - s0]
    return np.column_stack([k, k]), np.column_stack([b_mid + b_side, b_mid - b_side])


def test_gliding_kick_constructive_large_angle_is_warn_not_fail():
    # Planted psytrance case: kick tail glides 55 -> 49 Hz across 105-160 ms, so the 49 Hz-locked boundary angle
    # reads ~-58 deg, yet the measured 80 ms handoff sums constructively (+dB). That is an alignment check (WARN,
    # matching prescriptions.py), not a cancellation defect (FAIL).
    k, b = _synth_gliding_kick_beats(phi_deg=-15.0)
    d = analyze_kb_phase(k, b, bpm=142.0, sr=SR, f0_hz=49.0, track_per_beat_f0=False)
    assert d.beats_analyzed >= 14
    assert d.handoff_phase_deg > 45.0
    assert d.handoff_cancel_80ms_db > 0.5
    assert d.sub_stereo["side_to_mid_db"] is None or d.sub_stereo["side_to_mid_db"] <= -30.0
    assert d.status == "WARN"


def test_gliding_kick_destructive_pair_still_fails():
    # Same glide but bass rotated so the 80 ms handoff genuinely cancels (both moderate -0.8 dB and deep -6.6 dB):
    # both must stay FAIL (even a small negative cancellation with >35 deg phase is a real defect).
    for phi_deg, max_cancel in ((-60.0, -0.5), (-120.0, -3.0)):
        k, b = _synth_gliding_kick_beats(phi_deg=phi_deg)
        d = analyze_kb_phase(k, b, bpm=142.0, sr=SR, f0_hz=49.0, track_per_beat_f0=False)
        assert d.beats_analyzed >= 14
        assert d.handoff_phase_deg > 90.0
        assert d.handoff_cancel_80ms_db < max_cancel
        assert d.status == "FAIL"


def test_gliding_kick_constructive_but_stereo_sub_still_fails():
    # Constructive large-angle handoff does NOT excuse a stereo sub (Side/Mid > -30 dB): stays FAIL.
    k, b = _synth_gliding_kick_beats(phi_deg=-15.0, bass_side=0.5)
    d = analyze_kb_phase(k, b, bpm=142.0, sr=SR, f0_hz=49.0, track_per_beat_f0=False)
    assert d.handoff_phase_deg > 45.0
    assert d.handoff_cancel_80ms_db > 0.0
    assert d.sub_stereo["side_to_mid_db"] is not None and d.sub_stereo["side_to_mid_db"] > -30.0
    assert d.status == "FAIL"


def _rolling16_saw_bass(f0: float, bpm: float = 142.0, n_beats: int = 12, style: str = "rolling_16th") -> np.ndarray:
    """Clean phase-retriggered 5-harmonic saw bass (rolling 16ths N1..N3, or one offbeat-8th note per beat)."""
    spb = 60.0 * SR / bpm
    t16 = spb / 4.0
    b = np.zeros(int(round((n_beats + 1) * spb)), dtype=np.float64)
    notes = ((1, 1), (2, 1), (3, 1)) if style == "rolling_16th" else ((2, 2),)
    for bi in range(n_beats):
        s0 = int(round(bi * spb))
        for ni, ln in notes:
            ns = s0 + int(round(ni * t16))
            nl = int(round(ln * t16))
            tb = np.arange(nl, dtype=np.float64) / SR
            y = sum((((-1) ** (h + 1)) / h) * np.sin(2.0 * math.pi * h * f0 * tb) for h in range(1, 6))
            y[-240:] *= np.linspace(1.0, 0.0, 240)
            b[ns:ns + nl] += 0.4 * y
    return b


def test_wls_f0_one_cent_micro_refinement_is_not_quantized_to_5_cent_lattice():
    # The coarse+fine WLS search lives on a 5-cent lattice (30 Hz * 2^(k/240)), whose worst case is 2.5 cents
    # (~0.07 Hz at G1). The 1-cent micro-refinement must lock every detuning in 48.90..49.10 Hz within 0.025 Hz
    # (<= ~0.9 cent) for both the rolling-16th and the beat-synchronous estimators; exact G1 within 0.05 Hz.
    from dropcheck.core.beatgrid import estimate_beat_f0_hz, estimate_rolling16_f0_hz

    worst_r16 = 0.0
    worst_beat = 0.0
    for f0 in np.arange(48.90, 49.1001, 0.01):
        r = estimate_rolling16_f0_hz(_rolling16_saw_bass(float(f0)), bpm=142.0, sr=SR)
        o = estimate_beat_f0_hz(_rolling16_saw_bass(float(f0), style="offbeat_8th"), bpm=142.0, sr=SR, handoff_frac=0.5)
        assert r is not None and o is not None
        worst_r16 = max(worst_r16, abs(r - f0))
        worst_beat = max(worst_beat, abs(o - f0))
    assert worst_r16 < 0.025, worst_r16
    assert worst_beat < 0.025, worst_beat
    g1 = estimate_rolling16_f0_hz(_rolling16_saw_bass(49.0), bpm=142.0, sr=SR)
    assert g1 is not None and abs(g1 - 49.0) < 0.05
