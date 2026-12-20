"""Truth and planted-fault tests for per-stem sub-leak, peak-blame, and null routing checks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dropcheck.core.io import write_pcm24_wav, load_audio
from dropcheck.core.stems import (
    analyze_stems,
    attribute_peak_blame,
    classify_stem_role,
    parseval_sub_leak_db,
)

SR = 48000


@pytest.mark.parametrize("leak_db", [-60.0, -40.0, -20.0])
def test_planted_parseval_sub_leak(leak_db: float):
    t = np.arange(SR, dtype=np.float64) / SR
    ref = 0.5 * np.sin(2.0 * math.pi * 60.0 * t)
    # High tone at 1 kHz + exact planted sub leak at 80 Hz
    leak_amp = 0.5 * (10.0 ** (leak_db / 20.0))
    music = 0.4 * np.sin(2.0 * math.pi * 1000.0 * t) + leak_amp * np.sin(2.0 * math.pi * 80.0 * t)
    got = parseval_sub_leak_db(music, ref, sr=SR)
    assert abs(got - leak_db) < 0.15


def test_clean_high_tone_has_zero_fake_sub_leak():
    t = np.arange(SR, dtype=np.float64) / SR
    ref = 0.5 * np.sin(2.0 * math.pi * 50.0 * t)
    clean_lead = 0.5 * np.sin(2.0 * math.pi * 1200.0 * t)
    got = parseval_sub_leak_db(clean_lead, ref, sr=SR)
    assert got < -120.0


def test_peak_blame_exact_attribution():
    n = SR
    idx = SR // 2  # t = 0.500 s
    k = np.zeros((n, 2), dtype=np.float64)
    t_s = np.zeros((n, 2), dtype=np.float64)
    l_s = np.zeros((n, 2), dtype=np.float64)
    k[idx, 0] = 0.50
    t_s[idx, 0] = 0.30
    l_s[idx, 0] = 0.20
    peaks = attribute_peak_blame({"01_kick": k, "03_tops": t_s, "04_leads": l_s}, sr=SR, top_k=1)
    assert len(peaks) == 1
    p0 = peaks[0]
    assert abs(p0["time_s"] - 0.500) < 0.001
    assert abs(p0["peak_linear"] - 1.00) < 1e-4
    assert p0["shares_pct"]["01_kick"] == pytest.approx(50.0, abs=0.2)
    assert p0["shares_pct"]["03_tops"] == pytest.approx(30.0, abs=0.2)
    assert p0["shares_pct"]["04_leads"] == pytest.approx(20.0, abs=0.2)


def test_analyze_stems_clipping_null_and_roles(tmp_path):
    assert classify_stem_role("01_KICK_288") == "kick"
    assert classify_stem_role("02_BASS_288") == "bass"
    assert classify_stem_role("04_LEADS_288") == "leads"
    assert classify_stem_role("07_FX_TAIL_RETURNS") == "tails"

    t = np.arange(SR, dtype=np.float64) / SR
    k = np.column_stack([0.4 * np.sin(2 * math.pi * 55 * t)] * 2)
    b = np.column_stack([0.3 * np.sin(2 * math.pi * 49 * t)] * 2)
    lead = np.column_stack([0.2 * np.sin(2 * math.pi * 1500 * t) + 0.05 * np.sin(2 * math.pi * 90 * t)] * 2)
    pre = k + b + lead

    # PCM24 round-trip null check
    pre_path = tmp_path / "pre.wav"
    write_pcm24_wav(pre_path, pre, sr=SR)
    pre_rt = load_audio(pre_path, sr=SR)
    rep = analyze_stems({"01_kick": k, "02_bass": b, "04_leads": lead}, sr=SR, premaster_lr=pre_rt)
    assert rep["stem_sum_null_db"] < -115.0
    lead_row = next(s for s in rep["stems"] if s["name"] == "04_leads")
    assert lead_row["sub_leak_db"] > -30.0  # planted sub leak caught!

    # Planted +1.5 dB routing mismatch fails null check loudly
    rep_bad = analyze_stems({"01_kick": k, "02_bass": b, "04_leads": lead}, sr=SR, premaster_lr=pre_rt * 1.19)
    assert rep_bad["stem_sum_null_db"] > -20.0


def test_stem_role_classifier_edge_cases_and_overrides():
    # Mainstream club bass stem names must be recognized as bass (not flagged for sub-leak!)
    assert classify_stem_role("808") == "bass"
    assert classify_stem_role("808_Glide") == "bass"
    assert classify_stem_role("Rumble_Bus") == "bass"
    assert classify_stem_role("Reese_Layer") == "bass"
    assert classify_stem_role("Sub1") == "bass"
    assert classify_stem_role("Kick_808") == "kick"

    # Former substring false-positive traps ('bs' in stabs/absynth, 'sub' in subtle, 'bd' in subdivision)
    assert classify_stem_role("Stabs_Main") == "leads"
    assert classify_stem_role("Absynth_Arp") == "leads"
    assert classify_stem_role("Subtle_Pad") == "fx"
    assert classify_stem_role("Subdivision_Lead") == "leads"

    # Explicit role_overrides lets users reclassify ambiguous stems like 'Audio_1'
    t = np.arange(SR, dtype=np.float64) / SR
    k = np.column_stack([0.4 * np.sin(2 * math.pi * 55 * t)] * 2)
    mystery_sub = np.column_stack([0.35 * np.sin(2 * math.pi * 49 * t)] * 2)
    rep_default = analyze_stems({"01_kick": k, "Audio_1": mystery_sub}, sr=SR)
    row_def = next(s for s in rep_default["stems"] if s["name"] == "Audio_1")
    assert row_def["role"] == "other"
    assert row_def["sub_leak_db"] is not None

    rep_over = analyze_stems({"01_kick": k, "Audio_1": mystery_sub}, sr=SR, role_overrides={"Audio_1": "bass"})
    row_ov = next(s for s in rep_over["stems"] if s["name"] == "Audio_1")
    assert row_ov["role"] == "bass"
    assert row_ov["sub_leak_db"] is None
    assert "Audio_1" in rep_over["bass_stems"]
