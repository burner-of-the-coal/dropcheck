"""Analytical closed-form and planted-fault truth tests for kick-bass phase & sub stereo."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dropcheck.core.beatgrid import hz_to_note, note_to_hz
from dropcheck.core.phase import (
    analyze_kb_phase,
    handoff_phase_deg,
    kb_cancellation_db,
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
    assert hz_to_note(49.0) == "G1"
    assert hz_to_note(58.27) == "Bb1"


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
    assert diag.status == "FAIL"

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
