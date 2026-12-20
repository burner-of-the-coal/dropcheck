"""Truth tests for 16-band spectrum, 16-slot beat groove, K0/B23 punch, and ref diff prescriptions."""

from __future__ import annotations

import math

import numpy as np

from dropcheck.core.groove import compare_to_references, measure_drop_telemetry, spec_16band_db
from dropcheck.core.prescriptions import generate_prescriptions

SR = 48000


def _synth_groove(bpm: float = 142.0, kick_gain_db: float = 0.0, hi_gain_db: float = -18.0, sub_38_db: float = -40.0) -> np.ndarray:
    spb = 60.0 * SR / bpm
    n_beats = 16
    n = int(round(n_beats * spb))
    y = np.zeros(n, dtype=np.float64)
    q = int(round(spb / 4.0))
    kg = 10.0 ** (kick_gain_db / 20.0)
    hg = 10.0 ** (hi_gain_db / 20.0)
    sg = 10.0 ** (sub_38_db / 20.0)

    for bi in range(n_beats):
        s0 = int(round(bi * spb))
        spb_i = int(round(spb))
        t = np.arange(spb_i, dtype=np.float64) / SR
        # Kick concentrated strictly in Q0
        k_env = np.where(t < 0.085, np.exp(-t / 0.045), 0.0)
        kick = kg * 0.55 * (k_env * np.sin(2.0 * math.pi * 65.0 * t) + 0.5 * np.exp(-t / 0.002) * np.sin(2.0 * math.pi * 4000.0 * t))
        # Bass concentrated strictly in Q2..Q3
        b_env = np.where(t >= 0.50 * (spb / SR), 1.0, 0.0)
        bass = 0.35 * b_env * np.sin(2.0 * math.pi * 55.0 * t)
        # Hi presence + optional 40 Hz bass sub bloat (during bass quarters Q2..Q3)
        hi = hg * np.sin(2.0 * math.pi * 3500.0 * t)
        rumble = sg * b_env * np.sin(2.0 * math.pi * 40.0 * t)
        e = min(n, s0 + spb_i)
        y[s0:e] += (kick + bass + hi + rumble)[:e - s0]
    return np.column_stack([y, y])


def test_spec_16band_localization():
    t = np.arange(SR, dtype=np.float64) / SR
    s100 = np.column_stack([0.5 * np.sin(2.0 * math.pi * 100.0 * t)] * 2)
    sp = spec_16band_db(s100, sr=SR)
    assert sp["88-115"] > -0.5
    assert sp["1800-3200"] < -80.0


def test_k0_over_b23_tracks_kick_gain_linearly():
    base = _synth_groove(kick_gain_db=0.0)
    hot_k = _synth_groove(kick_gain_db=+3.0)
    t_base = measure_drop_telemetry(base, bpm=142.0, sr=SR, aligned_beat0=True)
    t_hot = measure_drop_telemetry(hot_k, bpm=142.0, sr=SR, aligned_beat0=True)
    delta = t_hot["k0_over_b23_db"] - t_base["k0_over_b23_db"]
    assert abs(delta - 3.0) < 0.35
    assert len(t_base["env5_16slot"]["40-90"]) == 16


def test_ref_comparison_and_prescriptions_flag_planted_imbalances():
    ref1 = measure_drop_telemetry(_synth_groove(bpm=138.0, kick_gain_db=+3.0, hi_gain_db=-14.0, sub_38_db=-45.0), bpm=138.0, sr=SR, aligned_beat0=True)
    ref2 = measure_drop_telemetry(_synth_groove(bpm=144.0, kick_gain_db=+3.0, hi_gain_db=-14.0, sub_38_db=-45.0), bpm=144.0, sr=SR, aligned_beat0=True)
    ref3 = measure_drop_telemetry(_synth_groove(bpm=140.0, kick_gain_db=+3.0, hi_gain_db=-14.0, sub_38_db=-45.0), bpm=140.0, sr=SR, aligned_beat0=True)
    # Target has weaker kick (-3 dB), darker highs (-6 dB), and bloated 40 Hz sub!
    tgt = measure_drop_telemetry(_synth_groove(bpm=142.0, kick_gain_db=0.0, hi_gain_db=-20.0, sub_38_db=-8.0), bpm=142.0, sr=SR, aligned_beat0=True)

    # With 1-2 refs: softened strictly to informational INFO (no strong prescriptive WARN EQ cuts!)
    cmp2 = compare_to_references(tgt, {"ref1": ref1, "ref2": ref2})
    assert cmp2["spec_16band_diff_db"]["36-45"] > 3.0
    assert cmp2["spec_16band_diff_db"]["3200-6000"] < -3.0
    assert cmp2["k0_over_b23_db"]["delta"] < -2.0
    rxs2 = generate_prescriptions({"ref_comparison": cmp2})
    assert all(r["severity"] == "INFO" for r in rxs2 if r["category"] in ("spectral_balance", "groove_punch"))

    # With >= 3 refs: upgrades to prescriptive WARN for sub bloat & weak K0/B23 punch
    cmp3 = compare_to_references(tgt, {"ref1": ref1, "ref2": ref2, "ref3": ref3})
    rxs3 = generate_prescriptions({"ref_comparison": cmp3})
    by_cat3 = {r["category"]: r["severity"] for r in rxs3}
    assert by_cat3.get("groove_punch") == "WARN"
    assert any(r["category"] == "spectral_balance" and r["severity"] == "WARN" for r in rxs3)


def test_stem_sum_approx_limiter_prescription_label():
    rxs_approx = generate_prescriptions({
        "limiter_gr": {"peak_gr_db": 4.2, "rms_gr_db": 0.9, "source": "stem_sum_approx"},
    })
    assert len(rxs_approx) == 1
    assert "Approx." in rxs_approx[0]["target"]
    assert "approximate" in rxs_approx[0]["title"].lower()

    rxs_exact = generate_prescriptions({
        "limiter_gr": {"peak_gr_db": 4.2, "rms_gr_db": 0.9, "source": "explicit_premaster"},
    })
    assert len(rxs_exact) == 1
    assert rxs_exact[0]["target"] == "Master Limiter"
