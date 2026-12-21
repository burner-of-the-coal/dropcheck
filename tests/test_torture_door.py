"""Tier 1 synthetic QA / torture-test 'Door Process' across all four DSP & I/O matrices.

- Default PR run (`pytest tests/test_torture_door.py -m "not slow"`) covers every matrix and bug
  class in < ~25 seconds.
- Pre-release dense sweeps (`pytest tests/test_torture_door.py -m slow`) execute full chromatic,
  Cartesian, format, and invariance sweeps.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from dropcheck.core.beatgrid import (
    detect_kick_beat_offset,
    estimate_beat_f0_hz,
    estimate_bpm,
    estimate_rolling16_f0_hz,
    hz_to_note,
    note_to_hz,
)
from dropcheck.core.cancel import CancelToken, JobCancelledError
from dropcheck.core.groove import measure_drop_telemetry
from dropcheck.core.io import (
    bs1770_lufs,
    count_native_clipped_samples,
    ebur128,
    load_audio,
    probe_duration_s,
    probe_sample_rate,
)
from dropcheck.core.master_qc import (
    check_release_readiness,
    detect_outro_abrupt_exit,
    measure_limiter_gr,
    measure_schroeder_rt60,
)
from dropcheck.core.phase import _round_signed_deg, analyze_kb_phase, handoff_phase_deg, stereo_sub
from dropcheck.core.prescriptions import generate_prescriptions
from dropcheck.core.stems import analyze_stems, ms_band_stats, parseval_sub_leak_db

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from _synth import (
    DEFAULT_SR as SR,
    HARM_H2_HOT_SAW,
    HARM_H3_CARVED_H4_STRONG,
    HARM_ODD_SQUARE,
    HARM_ODD_SQUARE_H3_HOT,
    NOTES_C1_TO_G2,
    NOTES_SPARSE,
    antiphase_stereo,
    broadband_source,
    clean_master_signal,
    dc_offset_signal,
    digital_silence,
    haas_delay_stereo,
    hard_pan_with_bleed,
    hat_with_lowmid_antiphase,
    inter_sample_over_signal,
    prepend_silence,
    resample_stereo,
    scale_db,
    single_sample_clip_signal,
    stereo_sub_tone,
    swap_lr,
    synth_groove_drop,
    synth_kb_pair,
    white_noise,
    wrap_angle_err_deg,
    write_audio_format,
    write_corrupt_audio_files,
)


def _assert_measured(diag, min_beats: int = 8) -> None:
    assert diag.status != "NO_OVERLAP" and diag.beats_analyzed >= min_beats, (
        diag.status,
        diag.beats_analyzed,
        diag.primary_note,
    )


def _rx_categories(prescs: list[dict]) -> list[tuple[str, str]]:
    return [(p["category"], p["severity"]) for p in prescs]


# ======================================================================================
# MATRIX 1: PITCH & K/B PHASE MATRIX
# ======================================================================================

@pytest.mark.parametrize(
    "note,bpm,style",
    [
        ("C1", 118.0, "rolling_16th"),
        ("C1", 174.0, "offbeat_8th"),
        ("C1", 138.0, "sustained_sub"),
        ("G1", 142.0, "rolling_16th"),
        ("G1", 118.0, "offbeat_8th"),
        ("B1", 150.0, "sustained_sub"),
        ("C2", 174.0, "rolling_16th"),
        ("G2", 118.0, "rolling_16th"),
        ("G2", 174.0, "offbeat_8th"),
        ("E1", 128.0, "sustained_sub"),
    ],
)
def test_m1_pitch_kb_boundary_corners(note: str, bpm: float, style: str):
    """Corner coverage of C1-G2 x 118-174 BPM x rolling_16th/offbeat_8th/sustained_sub."""
    f0 = note_to_hz(note)
    k, b = synth_kb_pair(bpm=bpm, n_beats=12, f0_hz=f0, style=style, phase_deg=30.0, chirp=False)
    d = analyze_kb_phase(k, b, bpm=bpm, sr=SR, f0_hz=None, bass_style=style, track_per_beat_f0=True)
    _assert_measured(d, min_beats=9)
    assert d.primary_note == note, (note, bpm, style, d.primary_note, d.primary_f0_hz)
    assert abs(d.handoff_phase_signed_deg - 30.0) <= 2.0


@pytest.mark.parametrize(
    "note,bpm,style,harmonics,h_phases",
    [
        ("C1", 174.0, "rolling_16th", HARM_H2_HOT_SAW, (0.0, -65.0, 20.0, -30.0, 10.0, 0.0, 0.0, 0.0)),
        ("C1", 138.0, "offbeat_8th", HARM_H2_HOT_SAW, (0.0, -65.0, 20.0, -30.0, 10.0, 0.0, 0.0, 0.0)),
        ("C1", 174.0, "sustained_sub", HARM_H2_HOT_SAW, (0.0, -65.0, 20.0, -30.0, 10.0, 0.0, 0.0, 0.0)),
        ("C1", 138.0, "rolling_16th", HARM_H3_CARVED_H4_STRONG, (0.0, -65.0, 0.0, 40.0, 0.0, 0.0)),
        ("C1", 174.0, "rolling_16th", HARM_H3_CARVED_H4_STRONG, (0.0, -65.0, 0.0, 40.0, 0.0, 0.0)),
        ("E1", 174.0, "rolling_16th", HARM_H3_CARVED_H4_STRONG, (0.0, -65.0, 0.0, 40.0, 0.0, 0.0)),
        ("G1", 142.0, "offbeat_8th", HARM_H3_CARVED_H4_STRONG, (0.0, -65.0, 0.0, 40.0, 0.0, 0.0)),
        ("C1", 118.0, "offbeat_8th", HARM_ODD_SQUARE_H3_HOT, (0.0, 0.0, -50.0)),
        ("C1", 174.0, "sustained_sub", HARM_ODD_SQUARE_H3_HOT, (0.0, 0.0, -50.0)),
        ("G1", 142.0, "rolling_16th", HARM_ODD_SQUARE, (0.0, 0.0, -50.0, 0.0, 30.0, 0.0, 10.0)),
    ],
)
def test_m1_harmonic_timbres_resist_octave_and_comb_jumps(
    note: str,
    bpm: float,
    style: str,
    harmonics: tuple[float, ...],
    h_phases: tuple[float, ...],
):
    """H2-hot sawtooth, H3-carved+H4-strong, and odd-harmonic square stay locked to true f0 across styles/BPMs."""
    f0 = note_to_hz(note)
    k, b = synth_kb_pair(
        bpm=bpm, n_beats=12, f0_hz=f0, style=style,
        phase_deg=0.0, harmonics=harmonics, harmonic_phases_deg=h_phases, chirp=False,
    )
    d = analyze_kb_phase(k, b, bpm=bpm, sr=SR, f0_hz=None, bass_style=style, track_per_beat_f0=True)
    _assert_measured(d, min_beats=9)
    assert d.primary_note == note, (note, bpm, style, d.primary_note, d.primary_f0_hz)
    assert abs(d.handoff_phase_signed_deg) <= 2.5
    assert d.status == "PASS"


@pytest.mark.parametrize(
    "phase_deg,expected_signed,expected_status",
    [
        (0.0, 0.0, "PASS"),
        (30.0, 30.0, "WARN"),
        (-30.0, -30.0, "WARN"),
        # +90 deg quadrature on this synth still sums +0.11 dB over 80 ms (constructive -> alignment WARN, mirroring
        # prescriptions.py); -90 deg sums -0.12 dB (cancellation -> FAIL). Quadrature sits on the 0 dB knife-edge.
        (90.0, 90.0, "WARN"),
        (-90.0, -90.0, "FAIL"),
        (180.0, 180.0, "FAIL"),
        (-180.0, 180.0, "FAIL"),
    ],
)
def test_m1_phase_wraps_and_fix_nudge_self_consistency(phase_deg: float, expected_signed: float, expected_status: str):
    """Exact angle recovery across 0 / +-30 / +-90 / +-180 wraps, plus fix_nudge_ms convergence to PASS."""
    k, b = synth_kb_pair(bpm=142.0, n_beats=12, f0_hz=49.0, style="rolling_16th", phase_deg=phase_deg, chirp=False)
    d = analyze_kb_phase(k, b, bpm=142.0, sr=SR, f0_hz=49.0, bass_style="rolling_16th", track_per_beat_f0=False)
    _assert_measured(d, min_beats=10)
    assert d.status == expected_status
    if abs(expected_signed) == 180.0:
        # Near +-180 deg, tiny +-0.02 deg rounding can sit on either side of the branch cut;
        # circular angular distance to 180 deg must stay <= 1 deg and analytic exact 180 returns +180.
        assert d.handoff_phase_deg == pytest.approx(180.0, abs=1.0)
        assert wrap_angle_err_deg(d.handoff_phase_signed_deg, 180.0) <= 1.0
        t_an = np.arange(SR, dtype=np.float64) / SR
        k_an = np.cos(2.0 * math.pi * 49.0 * t_an)
        b_an = np.cos(2.0 * math.pi * 49.0 * t_an + math.radians(phase_deg))
        assert handoff_phase_deg(k_an, b_an, SR, SR // 4, 49.0) == pytest.approx(180.0, abs=0.1)
    else:
        assert d.handoff_phase_signed_deg == pytest.approx(expected_signed, abs=1.0)

    if abs(phase_deg) >= 30.0:
        nudge_smp = int(round(d.fix_nudge_ms * 1e-3 * SR))
        b_fixed = np.roll(b, nudge_smp, axis=0)
        d_fix = analyze_kb_phase(k, b_fixed, bpm=142.0, sr=SR, f0_hz=49.0, bass_style="rolling_16th", track_per_beat_f0=False)
        _assert_measured(d_fix, min_beats=9)
        assert d_fix.handoff_phase_deg <= 3.0
        assert d_fix.status == "PASS"


@pytest.mark.parametrize("style", ["rolling_16th", "offbeat_8th", "sustained_sub"])
def test_m1_pitch_chirp_and_gated_kicks(style: str):
    """Pitch-chirping kicks measure accurately; gated kicks yield NO_OVERLAP with explicit INFO (never fake PASS)."""
    bpm = 138.0
    k_ch, b_ch = synth_kb_pair(bpm=bpm, n_beats=12, f0_hz=49.0, style=style, phase_deg=-30.0, chirp=True)
    d_ch = analyze_kb_phase(k_ch, b_ch, bpm=bpm, sr=SR, f0_hz=49.0, bass_style=style)
    _assert_measured(d_ch, min_beats=9)
    assert abs(d_ch.handoff_phase_signed_deg - (-30.0)) <= 4.0

    # Gated kick: hard 35 ms body + non-zero -50 dB residual floor
    k_gate, b_gate = synth_kb_pair(
        bpm=bpm, n_beats=12, f0_hz=49.0, style=style, phase_deg=0.0,
        chirp=True, gated_kick_s=0.035, gated_floor_db=-50.0,
    )
    d_gate = analyze_kb_phase(k_gate, b_gate, bpm=bpm, sr=SR, f0_hz=49.0, bass_style=style)
    assert d_gate.status == "NO_OVERLAP"
    assert d_gate.beats_analyzed == 0
    rxs = generate_prescriptions({"phase": d_gate.to_dict()})
    phase_rxs = [p for p in rxs if p["category"] == "phase"]
    assert len(phase_rxs) == 1 and phase_rxs[0]["severity"] == "INFO"
    assert "NOT measured" in phase_rxs[0]["measurement"]


@pytest.mark.parametrize("bpm,lo_note,hi_note", [(142.0, "G1", "G2"), (174.0, "C1", "C2")])
def test_m1_mixed_octave_bassline_tracking(bpm: float, lo_note: str, hi_note: str):
    """Mixed-octave basslines track per-beat octave shifts accurately even at 174 BPM."""
    f_lo, f_hi = note_to_hz(lo_note), note_to_hz(hi_note)
    f0s = [f_lo] * 6 + [f_hi] * 6
    phs = [0.0] * 6 + [90.0] * 6
    k, b = synth_kb_pair(bpm=bpm, n_beats=12, f0_per_beat=f0s, phase_deg_per_beat=phs, chirp=False)
    d = analyze_kb_phase(k, b, bpm=bpm, sr=SR, f0_hz=f_lo, track_per_beat_f0=True)
    assert lo_note in d.per_note_phase_deg and hi_note in d.per_note_phase_deg
    assert d.per_note_phase_deg[lo_note]["phase_deg"] <= 2.5
    assert abs(d.per_note_phase_deg[hi_note]["phase_signed_deg"] - 90.0) <= 4.0


def test_m1_rolling16_rand0_lpf_sweep_comb_immunity():
    """Phase-retriggered RAND=0 rolling-16th with downward LPF sweep recovers exact G1 fundamental."""
    k, b = synth_kb_pair(
        bpm=142.0, n_beats=14, f0_hz=49.0, style="rolling_16th",
        harmonics=HARM_H2_HOT_SAW, rand_reset=True, lpf_sweep=True, chirp=False,
    )
    est = estimate_rolling16_f0_hz(b[:, 0], bpm=142.0, beat_offset=0, sr=SR)
    assert est is not None and hz_to_note(est) == "G1" and abs(est - 49.0) <= 1.2


@pytest.mark.parametrize(
    "note,bpm,style,handoff_frac,harmonics,h_phases",
    [
        ("C1", 138.0, "offbeat_8th", 0.50, HARM_H2_HOT_SAW, (0.0, -65.0, 20.0, -30.0, 10.0, 0.0, 0.0, 0.0)),
        ("C1", 174.0, "sustained_sub", 0.125, HARM_H3_CARVED_H4_STRONG, (0.0, -65.0, 0.0, 40.0, 0.0, 0.0)),
        ("C1", 118.0, "offbeat_8th", 0.50, HARM_ODD_SQUARE_H3_HOT, (0.0, 0.0, -50.0)),
        ("G2", 174.0, "offbeat_8th", 0.50, (1.0,), None),
    ],
)
def test_m1_estimate_beat_f0_hz_direct_bass_only(
    note: str,
    bpm: float,
    style: str,
    handoff_frac: float,
    harmonics: tuple[float, ...],
    h_phases: tuple[float, ...] | None,
):
    """Direct unit test of estimate_beat_f0_hz() on bass-only audio (no kick fallback)."""
    f0 = note_to_hz(note)
    _, b = synth_kb_pair(
        bpm=bpm, n_beats=10, f0_hz=f0, style=style,
        harmonics=harmonics, harmonic_phases_deg=h_phases, chirp=False,
    )
    est = estimate_beat_f0_hz(b[:, 0], bpm=bpm, beat_offset=0, sr=SR, handoff_frac=handoff_frac)
    assert est is not None
    assert hz_to_note(est) == note and abs(est - f0) <= 1.0


def test_m1_round_signed_deg_unit_edge_cases():
    """Direct unit test for module-level _round_signed_deg across -180.0, rounding boundary, and -0.0."""
    assert _round_signed_deg(-180.0, 3) == 180.0
    assert _round_signed_deg(-180.0, 2) == 180.0
    assert _round_signed_deg(-179.9996, 3) == 180.0
    assert _round_signed_deg(-179.997, 2) == 180.0
    assert _round_signed_deg(-179.997, 3) == -179.997
    z3 = _round_signed_deg(-0.0, 3)
    assert z3 == 0.0 and math.copysign(1.0, z3) > 0.0
    z_tiny = _round_signed_deg(-1e-6, 3)
    assert z_tiny == 0.0 and math.copysign(1.0, z_tiny) > 0.0
    assert _round_signed_deg(180.0, 3) == 180.0
    assert _round_signed_deg(-45.125, 2) == -45.12


@pytest.mark.parametrize("phase_deg,expect_top_180", [(-180.0, True), (-179.9996, True), (-179.997, False)])
def test_m1_analyze_kb_phase_normalizes_minus_180_after_rounding(phase_deg: float, expect_top_180: bool):
    """analyze_kb_phase never emits -180.0 after rounding (both top-level 3dp and per-note 2dp normalize to +180.0)."""
    bpm = 142.0
    spb = 60.0 * SR / bpm
    n_beats = 8
    n = int(round((n_beats + 1) * spb))
    t = np.arange(n, dtype=np.float64) / float(SR)
    # Flat-amplitude analytic cosines eliminate envelope-slope phase shift so measured angle equals exact `phase_deg`
    k_m = 0.45 * np.cos(2.0 * math.pi * 49.0 * t)
    b_m = 0.45 * np.cos(2.0 * math.pi * 49.0 * t + math.radians(phase_deg))
    k = np.column_stack([k_m, k_m])
    b = np.column_stack([b_m, b_m])
    d = analyze_kb_phase(k, b, bpm=bpm, sr=SR, f0_hz=49.0, bass_style="rolling_16th", track_per_beat_f0=False)
    _assert_measured(d, min_beats=6)
    assert d.handoff_phase_signed_deg != -180.0
    assert d.per_note_phase_deg["G1"]["phase_signed_deg"] == 180.0
    if expect_top_180:
        assert d.handoff_phase_signed_deg == 180.0


@pytest.mark.slow
@pytest.mark.parametrize("style", ["rolling_16th", "offbeat_8th", "sustained_sub"])
@pytest.mark.parametrize("bpm", [118.0, 138.0, 174.0])
def test_m1_slow_full_chromatic_c1_to_g2_sweep(style: str, bpm: float):
    """Dense pre-release sweep: all 20 chromatic pitches C1..G2 x 3 BPMs x 3 bass styles (180 cases)."""
    for note, f0 in NOTES_C1_TO_G2:
        k, b = synth_kb_pair(bpm=bpm, n_beats=10, f0_hz=f0, style=style, phase_deg=30.0, chirp=False)
        d = analyze_kb_phase(k, b, bpm=bpm, sr=SR, f0_hz=None, bass_style=style, track_per_beat_f0=True)
        _assert_measured(d, min_beats=7)
        assert d.primary_note == note, (note, bpm, style, d.primary_note, d.primary_f0_hz)
        assert abs(d.handoff_phase_signed_deg - 30.0) <= 2.5, (note, bpm, style, d.handoff_phase_signed_deg)


@pytest.mark.slow
@pytest.mark.parametrize(
    "profile_name,harmonics,h_phases",
    [
        ("h2_hot_saw", HARM_H2_HOT_SAW, (0.0, -65.0, 20.0, -30.0, 10.0, 0.0, 0.0, 0.0)),
        ("h3_carved_h4_strong", HARM_H3_CARVED_H4_STRONG, (0.0, -65.0, 0.0, 40.0, 0.0, 0.0)),
        ("odd_square", HARM_ODD_SQUARE, (0.0, 0.0, -50.0, 0.0, 30.0, 0.0, 10.0)),
        ("odd_square_h3_hot", HARM_ODD_SQUARE_H3_HOT, (0.0, 0.0, -50.0)),
    ],
)
def test_m1_slow_dense_harmonic_timbre_bpm_style_cartesian(
    profile_name: str,
    harmonics: tuple[float, ...],
    h_phases: tuple[float, ...],
):
    """Dense Cartesian sweep of difficult harmonic spectra across C1..G2, 118..174 BPM, all 3 bass styles."""
    for note, f0 in NOTES_SPARSE:
        for bpm in (118.0, 138.0, 174.0):
            for style in ("rolling_16th", "offbeat_8th", "sustained_sub"):
                k, b = synth_kb_pair(
                    bpm=bpm, n_beats=10, f0_hz=f0, style=style,
                    phase_deg=-30.0, harmonics=harmonics, harmonic_phases_deg=h_phases, chirp=False,
                )
                d = analyze_kb_phase(k, b, bpm=bpm, sr=SR, f0_hz=None, bass_style=style, track_per_beat_f0=True)
                _assert_measured(d, min_beats=7)
                assert d.primary_note == note, (profile_name, note, bpm, style, d.primary_note, d.primary_f0_hz)
                assert abs(d.handoff_phase_signed_deg - (-30.0)) <= 3.0, (
                    profile_name, note, bpm, style, d.handoff_phase_signed_deg,
                )


# ======================================================================================
# MATRIX 2: STEREO / PHASE / MONO MATRIX
# ======================================================================================

def test_m2_exact_antiphase_full_cancellation():
    """Exact [x, -x] polarity flip triggers full mono cancellation WARN without sentinel >100 dB artifacts."""
    x = broadband_source(dur_s=2.0, sr=SR)
    st = analyze_stems({"pad": antiphase_stereo(x, 1.0)}, sr=SR)["stems"][0]
    assert st["fullband_corr"] == pytest.approx(-1.0, abs=1e-4)
    assert st["fullband_sm_db"] > 60.0
    assert st["fullband_mono_loss_db"] < -60.0
    rxs = generate_prescriptions({"stems": {"stems": [st]}})
    phase_w = [p for p in rxs if p["category"] == "stem_phase"]
    assert len(phase_w) == 1 and phase_w[0]["severity"] == "WARN"
    assert "full mono cancellation" in phase_w[0]["measurement"]
    assert "mono collapse" in phase_w[0]["title"]
    assert not any(p["category"] == "lowmid_width" for p in rxs)


@pytest.mark.parametrize("delay_ms", [0.5, 1.0, 2.0, 5.0, 10.0, 15.0])
def test_m2_haas_delays_comb_notch_and_broadband_physics(delay_ms: float):
    """Haas delays 0.5-15 ms produce exact anti-phase cancellation at half-period comb notch f = 1/(2*delay)."""
    t = np.arange(2 * SR, dtype=np.float64) / SR
    f_notch = 1.0 / (2.0 * delay_ms * 1e-3)
    # 1. Pure tone at comb-notch frequency cancels completely in mono!
    tone = 0.25 * np.sin(2.0 * math.pi * f_notch * t)
    haas_tone = haas_delay_stereo(tone, delay_ms=delay_ms, sr=SR)
    fb = ms_band_stats(haas_tone, 20.0, 16000.0, sr=SR)
    assert fb["corr"] < -0.95, (delay_ms, f_notch, fb)
    assert fb["mono_loss_db"] < -12.0, (delay_ms, f_notch, fb)

    # 2. Broadband pad with Haas delay stays physically well-bounded (and 2 ms hits 250 Hz lowmid notch!)
    pad = broadband_source(dur_s=2.0, sr=SR)
    st = analyze_stems({"lead": haas_delay_stereo(pad, delay_ms=delay_ms, sr=SR)}, sr=SR)["stems"][0]
    assert -1.0 <= st["fullband_corr"] <= 1.0
    assert st["fullband_mono_loss_db"] <= 0.05
    if delay_ms == 2.0:
        rxs = generate_prescriptions({"stems": {"stems": [st]}})
        assert any(p["category"] == "stem_phase" and p["severity"] == "WARN" for p in rxs)


@pytest.mark.parametrize("invert_bleed", [True, False])
def test_m2_hard_pan_with_minus80db_bleed_is_never_false_flagged(invert_bleed: bool):
    """Hard-panned stem + -80 dB inverted bleed has Pearson rho=-1 but only -3 dB mono loss -> NO WARN."""
    x = broadband_source(dur_s=2.0, sr=SR)
    st = analyze_stems({"arp": hard_pan_with_bleed(x, bleed_db=-80.0, invert_bleed=invert_bleed)}, sr=SR)["stems"][0]
    assert st["fullband_mono_loss_db"] == pytest.approx(-3.01, abs=0.08)
    assert abs(st["fullband_sm_db"]) <= 0.1
    rxs = generate_prescriptions({"stems": {"stems": [st]}})
    assert not any(p["category"] == "stem_phase" for p in rxs)


def test_m2_highpassed_hat_with_lowmid_antiphase_residue_energy_gate():
    """High-passed hat with anti-phase 200 Hz residue: suppressed below -24 dB gate, flagged above it."""
    # Below energy gate (-30 dB re hat) -> raw band metric WOULD flag severe collapse,
    # yet energy gate suppresses both stem_phase WARN and bogus lowmid_width INFO.
    st_quiet = analyze_stems({"hat": hat_with_lowmid_antiphase(residue_re_hat_db=-30.0, sr=SR)}, sr=SR)["stems"][0]
    assert st_quiet["lowmid_re_stem_db"] < -24.0
    assert st_quiet["lowmid_sm_db"] > 6.0 and st_quiet["lowmid_mono_loss_db"] < -6.99
    rxs_quiet = generate_prescriptions({"stems": {"stems": [st_quiet]}})
    assert not any(p["category"] in ("stem_phase", "lowmid_width") for p in rxs_quiet)

    # Above energy gate (-9 dB re hat) -> stem_phase WARN explicitly scoped to 150-350 Hz
    st_loud = analyze_stems({"hat": hat_with_lowmid_antiphase(residue_re_hat_db=-9.0, sr=SR)}, sr=SR)["stems"][0]
    assert st_loud["lowmid_re_stem_db"] > -24.0
    rxs_loud = generate_prescriptions({"stems": {"stems": [st_loud]}})
    (w,) = [p for p in rxs_loud if p["category"] == "stem_phase"]
    assert w["severity"] == "WARN" and "150-350 Hz" in w["title"] and w["measurement"].startswith("150-350 Hz:")


@pytest.mark.parametrize(
    "right_gain,expect_warn,expect_collapse",
    [
        (0.05, False, False),  # rho_e = -0.10 -> loss -3.47 dB > -4.0 dB (safe)
        (0.15, True, False),   # rho_e = -0.29 -> loss -4.52 dB (moderate, NOT collapse)
        (0.50, True, True),    # rho_e = -0.80 -> loss -10.0 dB, S/M +9.5 dB (collapse)
        (0.90, True, True),    # rho_e = -0.994 -> loss -25.6 dB, S/M +25.6 dB (collapse)
    ],
)
def test_m2_unequal_level_cancellation_closed_form_and_tiers(right_gain: float, expect_warn: bool, expect_collapse: bool):
    """Unequal-level [x, -g*x] matches closed-form S/M & mono-loss and triggers exact moderate vs collapse tiers."""
    x = broadband_source(dur_s=2.0, sr=SR)
    st = analyze_stems({"synth": antiphase_stereo(x, right_gain)}, sr=SR)["stems"][0]
    expected_sm = 20.0 * math.log10((1.0 + right_gain) / (1.0 - right_gain))
    expected_loss = 10.0 * math.log10(((1.0 - right_gain) ** 2) / (2.0 * (1.0 + right_gain ** 2)))
    assert st["fullband_sm_db"] == pytest.approx(expected_sm, abs=0.15)
    assert st["fullband_mono_loss_db"] == pytest.approx(expected_loss, abs=0.15)
    rxs = generate_prescriptions({"stems": {"stems": [st]}})
    phase_w = [p for p in rxs if p["category"] == "stem_phase"]
    assert bool(phase_w) is expect_warn
    if expect_warn:
        assert ("collapse" in phase_w[0]["title"]) is expect_collapse


def test_m2_stereo_sub_algebra_and_verdicts(tmp_path):
    """Stereo sub obeys exact S/M <-> mono_loss algebra and drives release_qc + analyze_kb_phase verdicts."""
    for sm_db in (-30.0, -10.0, -3.5, 0.0):
        buf = stereo_sub_tone(f0_hz=55.0, dur_s=2.0, sr=SR, side_re_mid_db=sm_db)
        st = stereo_sub(buf, sr=SR, band=(20.0, 100.0))
        expected_loss = -10.0 * math.log10(1.0 + 10.0 ** (sm_db / 10.0))
        assert st["side_to_mid_db"] == pytest.approx(sm_db, abs=0.2)
        assert st["mono_loss_db"] == pytest.approx(expected_loss, abs=0.1)

    # Severe stereo sub in release QC -> FAIL; in analyze_kb_phase -> FAIL + CRITICAL stereo_sub
    bad_wav = write_audio_format(tmp_path / "bad_sub.wav", stereo_sub_tone(side_re_mid_db=-3.0, sr=SR), SR, "wav_24")
    rel = check_release_readiness(bad_wav, target="distrokid", sr=SR, check_codecs=False)
    assert rel["sub_mono_tier"] == "fail" and rel["checks"]["sub_mono_safe"] is False and rel["passed"] is False

    k, b = synth_kb_pair(bpm=142.0, n_beats=10, f0_hz=49.0, phase_deg=0.0, chirp=False, stereo_sub_side_db=-6.0)
    d = analyze_kb_phase(k, b, bpm=142.0, sr=SR, f0_hz=49.0)
    assert d.status == "FAIL"
    rxs = generate_prescriptions({"phase": d.to_dict()})
    assert any(p["category"] == "stereo_sub" and p["severity"] == "CRITICAL" for p in rxs)


@pytest.mark.slow
def test_m2_slow_dense_haas_and_unequal_antiphase_grid():
    """Dense Haas delay sweep (0.5-15 ms) + 12 unequal-level anti-phase ratios verifying exact monotonicity."""
    x = broadband_source(dur_s=2.0, sr=SR)
    n1 = white_noise(dur_s=2.0, sr=SR, seed=11)
    for d_ms in np.linspace(0.5, 15.0, 15):
        st_n = ms_band_stats(haas_delay_stereo(n1, float(d_ms), sr=SR), 20.0, 16000.0, sr=SR)
        # Decorrelated white noise with >= 0.5 ms delay sits near uncorrelated stereo (-3 dB mono loss)
        assert -4.0 <= st_n["mono_loss_db"] <= -1.5, (d_ms, st_n)

    prev_loss = 0.0
    for g in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 0.90, 0.98):
        st = analyze_stems({"s": antiphase_stereo(x, g)}, sr=SR)["stems"][0]
        assert st["fullband_mono_loss_db"] <= prev_loss + 0.02
        prev_loss = st["fullband_mono_loss_db"]
        rxs = generate_prescriptions({"stems": {"stems": [st]}})
        has_w = any(p["category"] == "stem_phase" for p in rxs)
        assert has_w is (st["fullband_mono_loss_db"] < -4.0), (g, st["fullband_mono_loss_db"])


# ======================================================================================
# MATRIX 3: LOUDNESS / MASTERING / I/O MATRIX
# ======================================================================================

def test_m3_intersample_true_peak_over_behind_minus0p1_sample_peak(tmp_path):
    """Inter-sample True Peak (+2.9 dBTP) behind -0.10 dBFS sample peak fails True Peak while zero_clipped_samples passes."""
    iso = inter_sample_over_signal(dur_s=2.0, sr=SR, sample_peak_dbfs=-0.1)
    sample_pk_db = 20.0 * math.log10(float(np.max(np.abs(iso))))
    assert sample_pk_db == pytest.approx(-0.10, abs=0.02)

    p = write_audio_format(tmp_path / "iso.wav", iso, SR, "wav_24")
    rel = check_release_readiness(p, target="distrokid", sr=SR, check_codecs=False)
    assert rel["clipped_samples"] == 0
    assert rel["checks"]["zero_clipped_samples"] is True
    assert rel["ebur128"]["true_peak_db"] > 2.5
    assert rel["checks"]["true_peak_within_ceiling"] is False
    assert rel["passed"] is False

    rxs = generate_prescriptions({"profile": "distrokid", "master_ebur128": rel["ebur128"], "release_qc": rel})
    assert any(p["category"] == "true_peak" and p["severity"] == "CRITICAL" for p in rxs)


def test_m3_dc_offset_behavior(tmp_path):
    """Pure DC offset is rejected by BS.1770 K-weighting & sub-band stereo, raises True Peak, and flags hard EOF cut."""
    dc = dc_offset_signal(dc=0.35, dur_s=2.0, sr=SR)
    assert stereo_sub(dc, sr=SR)["corr"] is None
    # K-weighting has a 38 Hz HPF so pure DC has very low/gated BS.1770 loudness
    assert bs1770_lufs(dc, sr=SR) < -25.0

    # Constant DC at EOF is a 0.35 step discontinuity -> hard_cut_at_eof
    outro = detect_outro_abrupt_exit(dc, sr=SR)
    assert outro["abrupt_exit"] is True and outro["reason"] == "hard_cut_at_eof"

    # AC sine (-6 dBFS) + 0.45 DC offset pushes True Peak above -1.0 dBTP (actually ~ -0.4 dBTP)
    ac_dc = dc_offset_signal(dc=0.45, dur_s=2.0, sr=SR, ac_amp=0.50, ac_hz=440.0)
    p = write_audio_format(tmp_path / "ac_dc.wav", ac_dc, SR, "wav_24")
    rel = check_release_readiness(p, target="distrokid", sr=SR, check_codecs=False)
    assert rel["ebur128"]["true_peak_db"] > -1.0
    # Tiered TP gate: ceiling < TP <= 0.0 dBTP is a "warn" (check stays True); only TP > 0.0 dBTP fails
    gate = {g["id"]: g for g in rel["gate_details"]}["true_peak_within_ceiling"]
    assert gate["status"] == "warn" and rel["checks"]["true_peak_within_ceiling"] is True


@pytest.mark.parametrize("native_sr,clip_offset", [(44100, 1), (44100, 7), (48000, 0), (96000, 0)])
def test_m3_single_sample_clip_caught_across_sample_rates(tmp_path, native_sr: int, clip_offset: int):
    """Single-sample 0.0 dBFS clip in 44.1 / 48 / 96 kHz sources is NEVER masked by resampling to 48 kHz."""
    sig = single_sample_clip_signal(dur_s=1.5, sr=native_sr, body_amp=0.25, clip_val=1.0, clip_offset=clip_offset)
    p = write_audio_format(tmp_path / f"clip_{native_sr}_{clip_offset}.wav", sig, native_sr, "wav_24")
    assert probe_sample_rate(p) == native_sr
    assert count_native_clipped_samples(p) == 2  # 1 sample in L + 1 sample in R

    rel = check_release_readiness(p, target="distrokid", sr=48000, check_codecs=False)
    assert rel["clipped_samples"] == 2
    assert rel["checks"]["zero_clipped_samples"] is False
    assert rel["passed"] is False


def test_m3_digital_silence_clean_no_phantom_metrics(tmp_path):
    """Digital silence never crashes, emits no phantom stereo numbers, and keeps plr_db finite."""
    sil = digital_silence(dur_s=2.0, sr=SR)
    assert bs1770_lufs(sil, sr=SR) == float("-inf")
    sub = stereo_sub(sil, sr=SR)
    assert sub["corr"] is None and sub["side_to_mid_db"] is None and sub["mono_loss_db"] is None

    st = analyze_stems({"sil": sil}, sr=SR)["stems"][0]
    assert st["fullband_corr"] is None and st["lowmid_re_stem_db"] is None
    assert not any(p["category"] == "stem_phase" for p in generate_prescriptions({"stems": {"stems": [st]}}))

    p = write_audio_format(tmp_path / "silence.wav", sil, SR, "wav_24")
    ebu = ebur128(p)
    assert ebu.true_peak_db == float("-inf")
    assert math.isfinite(ebu.plr_db) and ebu.plr_db == 0.0
    rel = check_release_readiness(p, target="distrokid", sr=SR, check_codecs=False)
    assert rel["sub_mono_tier"] == "no_sub" and rel["clipped_samples"] == 0


@pytest.mark.parametrize(
    "fmt,ext,native_sr,tp_tol",
    [
        ("wav_16", ".wav", 44100, 0.20),
        ("wav_24", ".wav", 48000, 0.15),
        ("wav_32f", ".wav", 96000, 0.15),
        ("flac_16", ".flac", 44100, 0.20),
        ("flac_24", ".flac", 96000, 0.15),
        ("mp3_320", ".mp3", 48000, 0.50),
    ],
)
def test_m3_audio_formats_and_sample_rates_io_fidelity(tmp_path, fmt: str, ext: str, native_sr: int, tp_tol: float):
    """16/24/32f WAV, FLAC, and MP3 across 44.1 / 48 / 96 kHz decode & meter accurately, plus in-memory ebur128."""
    sig = clean_master_signal(dur_s=2.0, sr=native_sr, peak_dbfs=-3.0, silent_tail_s=0.3)
    p = write_audio_format(tmp_path / f"master_{fmt}_{native_sr}{ext}", sig, native_sr, fmt)
    assert probe_sample_rate(p) == native_sr
    assert probe_duration_s(p) == pytest.approx(2.0, abs=0.06)

    decoded = load_audio(p, sr=SR)
    assert abs(len(decoded) - 2 * SR) <= int(0.06 * SR)

    ebu_file = ebur128(p)
    ebu_mem = ebur128(sig, sr=native_sr)  # also exercises Windows-safe TemporaryDirectory ndarray path!
    assert abs(ebu_file.lufs - ebu_mem.lufs) <= 0.25
    assert abs(ebu_file.true_peak_db - ebu_mem.true_peak_db) <= tp_tol


def test_m3_probe_sample_rate_and_release_qc_without_ffprobe(tmp_path, monkeypatch):
    """imageio-ffmpeg-only environments (no ffprobe on PATH) still probe 32f WAV & FLAC and catch native clips."""
    real_which = shutil.which

    def _no_ffprobe(cmd: str, *args, **kwargs):
        if cmd == "ffprobe":
            return None
        return real_which(cmd, *args, **kwargs)

    sig_96 = single_sample_clip_signal(dur_s=1.0, sr=96000, body_amp=0.25, clip_val=1.0)
    p_32f = write_audio_format(tmp_path / "clip_96_32f.wav", sig_96, 96000, "wav_32f")
    sig_44 = single_sample_clip_signal(dur_s=1.0, sr=44100, body_amp=0.25, clip_val=1.0, clip_offset=3)
    p_flac = write_audio_format(tmp_path / "clip_44.flac", sig_44, 44100, "flac_24")

    monkeypatch.setattr(shutil, "which", _no_ffprobe)
    assert probe_sample_rate(p_32f) == 96000
    assert probe_sample_rate(p_flac) == 44100

    rel_32f = check_release_readiness(p_32f, target="distrokid", sr=48000, check_codecs=False)
    assert rel_32f["clipped_samples"] == 2 and rel_32f["checks"]["zero_clipped_samples"] is False

    rel_flac = check_release_readiness(p_flac, target="distrokid", sr=48000, check_codecs=False)
    assert rel_flac["clipped_samples"] == 2 and rel_flac["checks"]["zero_clipped_samples"] is False


def test_m3_count_native_clipped_samples_cancellation(tmp_path):
    """Both pre-cancelled and mid-stream read-loop cancellation raise JobCancelledError and clean up ffmpeg."""
    # 1. Pre-cancelled token
    p_short = write_audio_format(tmp_path / "clean_short.wav", clean_master_signal(dur_s=1.0, sr=SR), SR, "wav_24")
    tok_pre = CancelToken()
    tok_pre.cancel()
    with pytest.raises(JobCancelledError):
        count_native_clipped_samples(p_short, cancel_token=tok_pre)
    assert tok_pre.active_pids() == []

    # 2. Mid-stream read-loop cancellation on a multi-chunk (~4.6 MB f64le) audio file
    p_long = write_audio_format(tmp_path / "clean_long.wav", clean_master_signal(dur_s=6.0, sr=SR), SR, "wav_24")
    seen_pids: list[int] = []

    class _CancelMidStream(CancelToken):
        def __init__(self) -> None:
            super().__init__()
            self.checks = 0

        def track(self, proc) -> None:
            seen_pids.append(proc.pid)
            super().track(proc)

        def check(self) -> None:
            self.checks += 1
            if self.checks == 3:
                # 1 = pre-spawn, 2 = before chunk 1, 3 = after chunk 1 (mid-stream!)
                self.cancel()
            super().check()

    tok_mid = _CancelMidStream()
    with pytest.raises(JobCancelledError):
        count_native_clipped_samples(p_long, cancel_token=tok_mid)
    assert tok_mid.checks >= 3
    assert len(seen_pids) == 1
    assert tok_mid.active_pids() == []
    if os.name != "nt":
        with pytest.raises(ProcessLookupError):
            os.kill(seen_pids[0], 0)


def test_m3_corrupt_headers_fail_explicitly_never_silently_pass(tmp_path):
    """Corrupt / truncated / empty audio headers raise explicit decode errors (never masked by RuntimeError)."""
    bad_files = write_corrupt_audio_files(tmp_path / "corrupt")
    for name, fp in bad_files.items():
        assert probe_sample_rate(fp) is None, name
        with pytest.raises((subprocess.CalledProcessError, ValueError)):
            load_audio(fp, sr=SR)
        with pytest.raises((subprocess.CalledProcessError, ValueError)):
            ebur128(fp)
        with pytest.raises((subprocess.CalledProcessError, ValueError)):
            probe_duration_s(fp)
        with pytest.raises((subprocess.CalledProcessError, ValueError)):
            count_native_clipped_samples(fp)
        with pytest.raises((subprocess.CalledProcessError, ValueError)):
            check_release_readiness(fp, target="distrokid", sr=SR, check_codecs=False)


@pytest.mark.slow
def test_m3_slow_full_format_x_samplerate_and_clip_offset_cartesian(tmp_path):
    """Pre-release Cartesian I/O check: all formats x 44.1/48/96 kHz + 16 clip offsets at 44.1 kHz + codec round-trip."""
    for native_sr in (44100, 48000, 96000):
        sig = clean_master_signal(dur_s=2.0, sr=native_sr, peak_dbfs=-2.5, silent_tail_s=0.4)
        ebu_ref = ebur128(sig, sr=native_sr)
        fmts = [("wav_16", ".wav"), ("wav_24", ".wav"), ("wav_32f", ".wav"), ("flac_16", ".flac"), ("flac_24", ".flac")]
        if native_sr <= 48000:
            fmts.append(("mp3_320", ".mp3"))
        for fmt, ext in fmts:
            fp = write_audio_format(tmp_path / f"{fmt}_{native_sr}{ext}", sig, native_sr, fmt)
            assert probe_sample_rate(fp) == native_sr
            ebu = ebur128(fp)
            tol = 0.50 if fmt == "mp3_320" else 0.20
            assert abs(ebu.lufs - ebu_ref.lufs) <= tol, (fmt, native_sr)
            assert abs(ebu.true_peak_db - ebu_ref.true_peak_db) <= tol, (fmt, native_sr)

    # All 16 sample offsets at 44.1 kHz must be caught (15/16 previously failed when resampled to 48 kHz!)
    for off in range(16):
        sig = single_sample_clip_signal(dur_s=1.0, sr=44100, clip_offset=off)
        fp = write_audio_format(tmp_path / f"clip44_{off}.wav", sig, 44100, "wav_24")
        rel = check_release_readiness(fp, target="distrokid", sr=48000, check_codecs=False)
        assert rel["clipped_samples"] == 2 and rel["checks"]["zero_clipped_samples"] is False, off

    # Codec round-trip check on clean vs inter-sample-over master
    p_clean = write_audio_format(tmp_path / "clean_rt.wav", clean_master_signal(dur_s=3.0, sr=SR, peak_dbfs=-2.5), SR, "wav_24")
    r_clean = check_release_readiness(p_clean, target="distrokid", sr=SR, check_codecs=True)
    assert r_clean["passed"] is True and r_clean["codecs_checked"] is True

    p_iso = write_audio_format(tmp_path / "iso_rt.wav", inter_sample_over_signal(dur_s=2.0, sr=SR, sample_peak_dbfs=-0.1), SR, "wav_24")
    r_iso = check_release_readiness(p_iso, target="distrokid", sr=SR, check_codecs=True)
    assert r_iso["passed"] is False and r_iso["checks"]["true_peak_within_ceiling"] is False


# ======================================================================================
# MATRIX 4: MATHEMATICAL INVARIANCE LAWS
# ======================================================================================

@pytest.fixture(scope="module")
def _m4_preroll_baseline():
    bpm = 142.0
    k, b = synth_kb_pair(bpm=bpm, n_beats=14, f0_hz=49.0, style="rolling_16th", phase_deg=0.0, chirp=True)
    base_d = analyze_kb_phase(k, b, bpm=bpm, sr=SR, f0_hz=None)
    base_t = measure_drop_telemetry(k + b, bpm=bpm, sr=SR, aligned_beat0=False)
    return bpm, k, b, base_d, base_t


@pytest.fixture(scope="module")
def _m4_resample_baseline():
    k48, b48 = synth_kb_pair(bpm=142.0, n_beats=14, f0_hz=49.0, style="rolling_16th", phase_deg=30.0, chirp=True)
    d48 = analyze_kb_phase(k48, b48, bpm=142.0, sr=48000, f0_hz=None)
    t48 = measure_drop_telemetry(k48 + b48, bpm=142.0, sr=48000)
    sub48 = stereo_sub_tone(f0_hz=55.0, dur_s=2.0, sr=48000, side_re_mid_db=-8.0)
    s48 = stereo_sub(sub48, sr=48000)
    return k48, b48, d48, t48, sub48, s48


@pytest.fixture(scope="module")
def _m4_gain_baseline():
    k, b = synth_kb_pair(
        bpm=142.0, n_beats=12, f0_hz=49.0, style="rolling_16th",
        phase_deg=30.0, chirp=True, kick_amp=0.22, bass_amp=0.16,
    )
    base_d = analyze_kb_phase(k, b, bpm=142.0, sr=SR, f0_hz=None)
    drop = synth_groove_drop(bpm=142.0, n_beats=14, sr=SR) * 0.35
    t0 = measure_drop_telemetry(drop, bpm=142.0, sr=SR)
    bpm0 = estimate_bpm(drop, sr=SR)
    sub_base = stereo_sub_tone(side_re_mid_db=-8.0, mid_amp=0.15, sr=SR)
    sub0 = stereo_sub(sub_base, sr=SR)
    leak0 = parseval_sub_leak_db(b, k, sr=SR)
    t_ir = np.arange(int(3.0 * SR), dtype=np.float64) / SR
    ir = np.column_stack([np.exp(-t_ir * math.log(1000.0) / 1.5) * np.random.default_rng(9).standard_normal(len(t_ir))] * 2) * 0.2
    rt60_0 = measure_schroeder_rt60(ir, sr=SR)
    ebu0 = ebur128(drop, sr=SR)
    rng = np.random.default_rng(42)
    t_lim = np.arange(2 * SR, dtype=np.float64) / SR
    pm = 0.08 * np.sin(2.0 * math.pi * 120.0 * t_lim) + 0.015 * rng.standard_normal(len(t_lim))
    for idx in range(SR // 4, len(t_lim) - SR // 4, SR // 4):
        pm[idx : idx + 40] += 0.25 * np.hanning(40)
    pre = np.column_stack([pm, pm])
    ceil = float(np.max(np.abs(pre))) * (10.0 ** (-3.0 / 20.0))
    post = np.roll(np.clip(pre, -ceil, ceil), 144, axis=0)
    g0 = measure_limiter_gr(pre, post, gain_applied_db=0.0, sr=SR)
    return k, b, base_d, drop, t0, bpm0, sub_base, sub0, leak0, ir, rt60_0, ebu0, pre, post, g0


@pytest.mark.parametrize("pre_ms", [0.0, 7.3, 125.0, 418.04, 421.04, 500.0])
def test_m4_invariance_leading_silence_preroll_0_to_500ms(pre_ms: float, _m4_preroll_baseline):
    """0-500 ms leading silence preroll (including beat-4.5ms & beat-1.5ms wrap edges) never flips verdicts or drifts phase."""
    bpm, k, b, base_d, base_t = _m4_preroll_baseline
    _assert_measured(base_d, min_beats=11)

    kp, bp = prepend_silence(k, pre_ms, sr=SR), prepend_silence(b, pre_ms, sr=SR)
    d = analyze_kb_phase(kp, bp, bpm=bpm, sr=SR, f0_hz=None)
    t = measure_drop_telemetry(kp + bp, bpm=bpm, sr=SR, aligned_beat0=False)
    _assert_measured(d, min_beats=11)
    assert d.status == base_d.status
    assert d.primary_note == base_d.primary_note
    assert abs(d.handoff_phase_signed_deg - base_d.handoff_phase_signed_deg) <= 0.5, pre_ms
    assert abs(d.handoff_cancel_80ms_db - base_d.handoff_cancel_80ms_db) <= 0.05, pre_ms
    assert abs(t["k0_over_b23_db"] - base_t["k0_over_b23_db"]) <= 0.15, pre_ms

    # Verify detect_kick_beat_offset does not snap beat-4.5ms / beat-1.5ms falsely to 0
    spb_i = int(round(60.0 * SR / bpm))
    expected_k0 = int(round(pre_ms * 1e-3 * SR)) % spb_i
    k0 = detect_kick_beat_offset(kp, bpm=bpm, sr=SR)
    circ_err = ((k0 - expected_k0 + spb_i // 2) % spb_i) - spb_i // 2
    assert abs(circ_err) <= 30, (pre_ms, k0, expected_k0, circ_err)


def test_m4_invariance_lr_channel_swap(tmp_path):
    """L <-> R channel swap preserves all symmetric metrics, verdicts, and prescriptions, and negates lr_diff_db."""
    # 1. Asymmetric stereo groove drop
    drop = synth_groove_drop(bpm=142.0, n_beats=14, sr=SR)
    drop_sw = swap_lr(drop)
    t1 = measure_drop_telemetry(drop, bpm=142.0, sr=SR)
    t2 = measure_drop_telemetry(drop_sw, bpm=142.0, sr=SR)
    assert t1["lufs"] == pytest.approx(t2["lufs"], abs=0.01)
    assert t1["k0_over_b23_db"] == pytest.approx(t2["k0_over_b23_db"], abs=0.01)
    assert t1["hi_minus_low_db"] == pytest.approx(t2["hi_minus_low_db"], abs=0.01)
    for bnd in t1["spec_16band"]:
        assert t1["spec_16band"][bnd] == pytest.approx(t2["spec_16band"][bnd], abs=0.01)

    # 2. Asymmetric anti-phase + stereo sub stem
    x = broadband_source(dur_s=2.0, sr=SR)
    asym = antiphase_stereo(x, right_gain=0.45)
    sub1 = stereo_sub(asym, sr=SR)
    sub2 = stereo_sub(swap_lr(asym), sr=SR)
    assert sub1["corr"] == pytest.approx(sub2["corr"], abs=1e-5)
    assert sub1["side_to_mid_db"] == pytest.approx(sub2["side_to_mid_db"], abs=0.01)
    assert sub1["mono_loss_db"] == pytest.approx(sub2["mono_loss_db"], abs=0.005)
    assert sub1["lr_diff_db"] == pytest.approx(-sub2["lr_diff_db"], abs=0.02)

    st1 = analyze_stems({"lead": asym}, sr=SR)["stems"][0]
    st2 = analyze_stems({"lead": swap_lr(asym)}, sr=SR)["stems"][0]
    assert st1["fullband_corr"] == pytest.approx(st2["fullband_corr"], abs=1e-5)
    assert st1["fullband_mono_loss_db"] == pytest.approx(st2["fullband_mono_loss_db"], abs=0.01)
    assert _rx_categories(generate_prescriptions({"stems": {"stems": [st1]}})) == _rx_categories(
        generate_prescriptions({"stems": {"stems": [st2]}})
    )

    # 3. Release QC under L <-> R swap
    p1 = write_audio_format(tmp_path / "lr_orig.wav", drop * 0.6, SR, "wav_24")
    p2 = write_audio_format(tmp_path / "lr_swap.wav", drop_sw * 0.6, SR, "wav_24")
    r1 = check_release_readiness(p1, target="distrokid", sr=SR, check_codecs=False)
    r2 = check_release_readiness(p2, target="distrokid", sr=SR, check_codecs=False)
    assert r1["passed"] == r2["passed"] and r1["checks"] == r2["checks"]
    assert r1["ebur128"]["lufs"] == pytest.approx(r2["ebur128"]["lufs"], abs=0.05)


@pytest.mark.parametrize("target_sr", [44100, 96000])
def test_m4_invariance_resampling_44k1_48k_96k(target_sr: int, _m4_resample_baseline):
    """Resampling between 44.1 / 48 / 96 kHz preserves pitch, handoff phase, cancellation, groove, and LUFS."""
    k48, b48, d48, t48, sub48, s48 = _m4_resample_baseline

    kr = resample_stereo(k48, 48000, target_sr)
    br = resample_stereo(b48, 48000, target_sr)
    dr = analyze_kb_phase(kr, br, bpm=142.0, sr=target_sr, f0_hz=None)
    tr = measure_drop_telemetry(kr + br, bpm=142.0, sr=target_sr)

    assert dr.status == d48.status
    assert dr.primary_note == d48.primary_note
    assert abs(dr.handoff_phase_signed_deg - d48.handoff_phase_signed_deg) <= 0.6
    assert abs(dr.handoff_cancel_80ms_db - d48.handoff_cancel_80ms_db) <= 0.1
    assert abs(tr["k0_over_b23_db"] - t48["k0_over_b23_db"]) <= 0.15
    assert abs(tr["lufs"] - t48["lufs"]) <= 0.15

    # Stereo sub invariance under resampling
    sr_res = stereo_sub(resample_stereo(sub48, 48000, target_sr), sr=target_sr)
    assert abs(sr_res["side_to_mid_db"] - s48["side_to_mid_db"]) <= 0.15
    assert abs(sr_res["mono_loss_db"] - s48["mono_loss_db"]) <= 0.05


@pytest.mark.parametrize("gain_db", [-6.0, +6.0])
def test_m4_invariance_gain_scaling_plus_minus_6db(gain_db: float, _m4_gain_baseline):
    """+-6 dB gain scaling preserves all gain-invariant metrics and shifts LUFS / True Peak by exact +-6 dB."""
    k, b, base_d, drop, t0, bpm0, sub_base, sub0, leak0, ir, rt60_0, ebu0, pre, post, g0 = _m4_gain_baseline
    scaled_d = analyze_kb_phase(scale_db(k, gain_db), scale_db(b, gain_db), bpm=142.0, sr=SR, f0_hz=None)
    assert scaled_d.status == base_d.status
    assert scaled_d.primary_note == base_d.primary_note
    assert abs(scaled_d.handoff_phase_signed_deg - base_d.handoff_phase_signed_deg) <= 0.05
    assert abs(scaled_d.handoff_cancel_80ms_db - base_d.handoff_cancel_80ms_db) <= 0.01

    drop_s = scale_db(drop, gain_db)
    ts = measure_drop_telemetry(drop_s, bpm=142.0, sr=SR)
    assert ts["k0_over_b23_db"] == pytest.approx(t0["k0_over_b23_db"], abs=0.02)
    assert ts["k_full_mid_db"] == pytest.approx(t0["k_full_mid_db"], abs=0.02)
    assert ts["k_low_mid_db"] == pytest.approx(t0["k_low_mid_db"], abs=0.02)
    assert ts["low_pct_st"] == pytest.approx(t0["low_pct_st"], abs=0.1)
    assert ts["hi_minus_low_db"] == pytest.approx(t0["hi_minus_low_db"], abs=0.02)
    assert ts["lufs"] == pytest.approx(t0["lufs"] + gain_db, abs=0.05)
    for bnd in t0["spec_16band"]:
        assert ts["spec_16band"][bnd] == pytest.approx(t0["spec_16band"][bnd], abs=0.02)

    assert estimate_bpm(drop_s, sr=SR) == pytest.approx(bpm0, abs=0.1)
    assert stereo_sub(scale_db(sub_base, gain_db), sr=SR)["mono_loss_db"] == pytest.approx(sub0["mono_loss_db"], abs=0.01)
    assert parseval_sub_leak_db(scale_db(b, gain_db), scale_db(k, gain_db), sr=SR) == pytest.approx(leak0, abs=0.01)
    assert measure_schroeder_rt60(scale_db(ir, gain_db), sr=SR)["t30_s"] == pytest.approx(rt60_0["t30_s"], abs=0.01)

    ebus = ebur128(drop_s, sr=SR)
    assert ebus.lufs == pytest.approx(ebu0.lufs + gain_db, abs=0.15)
    assert ebus.true_peak_db == pytest.approx(ebu0.true_peak_db + gain_db, abs=0.15)
    assert ebus.plr_db == pytest.approx(ebu0.plr_db, abs=0.20)
    assert ebus.lra == pytest.approx(ebu0.lra, abs=0.20)

    gs = measure_limiter_gr(scale_db(pre, gain_db), scale_db(post, gain_db), gain_applied_db=0.0, sr=SR)
    assert gs["lag_samples"] == g0["lag_samples"]
    assert gs["sample_peak_gr_db"] == pytest.approx(g0["sample_peak_gr_db"], abs=0.05)
    assert gs["rms_gr_db"] == pytest.approx(g0["rms_gr_db"], abs=0.05)


@pytest.mark.slow
def test_m4_slow_dense_invariance_sweep():
    """Dense pre-release invariance sweep: 0-500 ms prerolls x 3 BPMs + resampling across all 3 bass styles."""
    for bpm in (118.0, 142.0, 174.0):
        beat_ms = 60000.0 / bpm
        k, b = synth_kb_pair(bpm=bpm, n_beats=12, f0_hz=49.0, style="rolling_16th", phase_deg=0.0, chirp=True)
        base = analyze_kb_phase(k, b, bpm=bpm, sr=SR, f0_hz=None)
        prerolls = [0.0, 15.0, 100.0, 250.0, 500.0] + [beat_ms + d for d in (-4.5, -3.0, -1.5, 0.0, 1.5)]
        for pre_ms in prerolls:
            if pre_ms < 0.0 or pre_ms > 520.0:
                continue
            d = analyze_kb_phase(prepend_silence(k, pre_ms, SR), prepend_silence(b, pre_ms, SR), bpm=bpm, sr=SR, f0_hz=None)
            assert d.status == base.status and d.primary_note == base.primary_note
            assert abs(d.handoff_phase_signed_deg - base.handoff_phase_signed_deg) <= 0.6, (bpm, pre_ms)

    for style in ("rolling_16th", "offbeat_8th", "sustained_sub"):
        k48, b48 = synth_kb_pair(bpm=138.0, n_beats=12, f0_hz=49.0, style=style, phase_deg=-30.0, chirp=True)
        d48 = analyze_kb_phase(k48, b48, bpm=138.0, sr=48000, f0_hz=None, bass_style=style)
        for target_sr in (44100, 96000):
            dr = analyze_kb_phase(
                resample_stereo(k48, 48000, target_sr),
                resample_stereo(b48, 48000, target_sr),
                bpm=138.0, sr=target_sr, f0_hz=None, bass_style=style,
            )
            assert dr.status == d48.status and dr.primary_note == d48.primary_note
            assert abs(dr.handoff_phase_signed_deg - d48.handoff_phase_signed_deg) <= 0.8, (style, target_sr)
