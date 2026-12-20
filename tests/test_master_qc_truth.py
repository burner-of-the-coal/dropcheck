"""Truth and planted-fault tests for lag-aligned limiter GR, seams, exits, RT60, and DistroKid release QC."""

from __future__ import annotations

import math

import numpy as np

from dropcheck.core.beatgrid import bar_sample, tempo_grid_ms
from dropcheck.core.io import write_pcm24_wav
from dropcheck.core.master_qc import (
    audit_predrop_vacuum,
    check_release_readiness,
    detect_boundary_seams,
    detect_unfade_exits,
    measure_limiter_gr,
    measure_schroeder_rt60,
)

SR = 48000


def test_limiter_gr_recovers_exact_lag_and_reduction():
    # Build a 2s signal with steady quiet body (amp=0.10) + sharp spikes (amp=0.50)
    rng = np.random.default_rng(42)
    n = 2 * SR
    t = np.arange(n, dtype=np.float64) / SR
    pre_m = 0.10 * np.sin(2.0 * math.pi * 120.0 * t) + 0.02 * rng.standard_normal(n)
    for idx in range(SR // 4, n - SR // 4, SR // 4):
        pre_m[idx:idx + 40] += 0.40 * np.hanning(40)
    pre = np.column_stack([pre_m, pre_m])

    # Apply +4.0 dB gain, limit peaks by exact 3.0 dB, and delay by +216 samples (+4.5 ms)
    gain_db = 4.0
    pre_g = pre * (10.0 ** (gain_db / 20.0))
    pk_pre = float(np.max(np.abs(pre_g)))
    ceil = pk_pre * (10.0 ** (-3.0 / 20.0))
    limited = np.clip(pre_g, -ceil, ceil)
    lag = 216
    post = np.zeros_like(limited)
    post[lag:] = limited[:-lag]

    # Exact gain mode
    res_exact = measure_limiter_gr(pre, post, gain_applied_db=gain_db, output_ceiling_db=0.0, sr=SR)
    assert res_exact["lag_samples"] == lag
    assert abs(res_exact["sample_peak_gr_db"] - 3.0) < 0.12

    # Auto-estimated gain mode (DAW user didn't pass limiter gain!)
    res_auto = measure_limiter_gr(pre, post, gain_applied_db=None, sr=SR)
    assert res_auto["lag_samples"] == lag
    assert res_auto["gain_estimated"] is True
    assert abs(res_auto["effective_gain_db"] - gain_db) < 0.35
    assert abs(res_auto["sample_peak_gr_db"] - 3.0) < 0.40


def test_seam_detector_catches_planted_step_and_passes_clean():
    bpm = 142.0
    n_bars = 8
    n = bar_sample(n_bars + 1, bpm=bpm, sr=SR)
    t = np.arange(n, dtype=np.float64) / SR
    # Smooth periodic low-end waveform (exact bar periodicity)
    bar_s = 240.0 / bpm
    clean = np.column_stack([0.4 * np.sin(2.0 * math.pi * (80.0 / bar_s) * t)] * 2)
    r_clean = detect_boundary_seams(clean, n_bars=n_bars, bpm=bpm, sr=SR)
    assert r_clean["n_flagged"] == 0

    # Plant a +0.10 step click right at bar 5 downbeat
    faulty = clean.copy()
    b5 = bar_sample(5, bpm=bpm, sr=SR)
    faulty[b5:b5 + 240] += 0.10
    r_fault = detect_boundary_seams(faulty, n_bars=n_bars, bpm=bpm, sr=SR)
    assert r_fault["n_flagged"] >= 1
    assert any(x["bar"] == 5 for x in r_fault["flagged"])


def test_unfade_exit_and_predrop_vacuum_truth():
    bpm = 142.0
    n_bars = 4
    n = bar_sample(n_bars + 1, bpm=bpm, sr=SR)
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.column_stack([0.3 * np.sin(2.0 * math.pi * 440.0 * t)] * 2)

    # Hard cut to silence at bar 3 (no fade-out!)
    b3 = bar_sample(3, bpm=bpm, sr=SR)
    hard = sig.copy()
    hard[b3:] = 0.0
    hits = detect_unfade_exits(hard, n_bars=n_bars, bpm=bpm, sr=SR)
    assert any(h["bar"] == 3 and h["unfade_to_silence"] for h in hits)

    # Clean 6 ms cosine fade-out before bar 3 -> zero unfaded exit hits & clean vacuum!
    clean = hard.copy()
    fn = int(round(0.006 * SR))
    w = 0.5 * (1.0 + np.cos(math.pi * np.linspace(0.0, 1.0, fn)))
    clean[b3 - fn - 30:b3 - 30] *= w[:, None]
    clean[b3 - 30:] = 0.0
    hits_clean = detect_unfade_exits(clean, n_bars=n_bars, bpm=bpm, sr=SR)
    assert not any(h["bar"] == 3 for h in hits_clean)
    vac = audit_predrop_vacuum(clean, drop_bars=[3], bpm=bpm, sr=SR)
    assert vac[0]["clean_vacuum"] is True


def test_schroeder_rt60_analytical_decay():
    t60_true = 2.0
    t = np.arange(int(3.5 * SR), dtype=np.float64) / SR
    # Deterministic broadband noise envelope decaying exactly 60 dB in 2.0 s
    rng = np.random.default_rng(7)
    ir = np.exp(-t * math.log(1000.0) / t60_true) * rng.standard_normal(len(t))
    res = measure_schroeder_rt60(np.column_stack([ir, ir]), sr=SR)
    assert res["t60_reached"] is True
    assert abs(res["t30_s"] - t60_true) < 0.08
    g = tempo_grid_ms(142.0)
    assert abs(g["beat_ms"] - 422.535) < 0.01


def test_distrokid_release_readiness_pass_and_fail(tmp_path):
    n = 4 * SR
    t = np.arange(n, dtype=np.float64) / SR
    # Fade edges to avoid Gibbs step overshoot at t=0
    env = np.ones(n, dtype=np.float64)
    env[:480] = np.linspace(0.0, 1.0, 480)
    # Last 2.1 s clean silence for outro check
    env[int(1.8 * SR):int(1.9 * SR)] = np.linspace(1.0, 0.0, int(0.1 * SR))
    env[int(1.9 * SR):] = 0.0

    # 1. Clean DistroKid master (-2.0 dBTP, mono sub, clean silent outro)
    amp_ok = 10.0 ** (-2.0 / 20.0)
    ok_sig = amp_ok * env * (0.7 * np.sin(2.0 * math.pi * 60.0 * t) + 0.3 * np.sin(2.0 * math.pi * 1000.0 * t))
    p_ok = tmp_path / "clean_distrokid.wav"
    write_pcm24_wav(p_ok, np.column_stack([ok_sig, ok_sig]), sr=SR)
    r_ok = check_release_readiness(p_ok, target="distrokid", sr=SR, check_codecs=True)
    assert r_ok["passed"] is True
    assert r_ok["checks"]["true_peak_within_ceiling"] is True
    assert r_ok["checks"]["aac_256k_no_clip"] is True
    assert r_ok["checks"]["opus_160k_no_clip"] is True

    # 2. Hot square-clipped master peaking at 0.0 dBFS (fails DistroKid -1.0 dBTP & AAC/Opus!)
    hot_sig = np.clip(2.0 * np.sin(2.0 * math.pi * 100.0 * t), -0.9999, 0.9999) * env
    p_hot = tmp_path / "hot_master.wav"
    write_pcm24_wav(p_hot, np.column_stack([hot_sig, hot_sig]), sr=SR)
    r_hot = check_release_readiness(p_hot, target="distrokid", sr=SR, check_codecs=True)
    assert r_hot["passed"] is False
    assert r_hot["checks"]["true_peak_within_ceiling"] is False
