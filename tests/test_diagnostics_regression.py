"""Regression tests for real-mix dogfooding findings F1 (--refs severity), F2 (anti-phase stems), F3 (kb preroll)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dropcheck.core.beatgrid import estimate_f0_hz, estimate_rolling16_f0_hz, hz_to_note
from dropcheck.core.groove import compare_to_references
from dropcheck.core.phase import analyze_kb_phase, handoff_phase_deg
from dropcheck.core.prescriptions import generate_prescriptions
from dropcheck.core.stems import analyze_stems

SR = 48000


# --------------------------------------------------------------------------------------
# F1: --refs envelope severity (presence / air / hi_minus_low)
# --------------------------------------------------------------------------------------

_REF_MED = {"25-36": -28.0, "36-45": -23.0, "1800-3200": -26.0, "3200-6000": -28.0, "6000-14000": -33.0}
_HML_MED = -17.5


def _env(spread: float) -> tuple[dict[str, float], dict[str, float]]:
    """Per-band ref min/max = median -/+ spread (symmetric, so the median is the midpoint)."""
    return ({b: m - spread for b, m in _REF_MED.items()}, {b: m + spread for b, m in _REF_MED.items()})


def _rc(deltas: dict[str, float], spread: float = 4.0, n_refs: int = 3, hml_delta: float | None = None) -> dict:
    """`ref_comparison` as `compare_to_references` emits it: target = median + delta, refs span median +/- spread."""
    spread = 0.0 if n_refs == 1 else spread  # a single reference has min == max == median
    lo, hi = _env(spread)
    out = {
        "n_refs": n_refs,
        "spec_16band_ref_median": dict(_REF_MED),
        "spec_16band_ref_min": lo,
        "spec_16band_ref_max": hi,
        "spec_16band_target": {b: round(_REF_MED[b] + deltas.get(b, 0.0), 2) for b in _REF_MED},
        "spec_16band_n_refs": {b: n_refs for b in _REF_MED},
        "spec_16band_diff_db": {b: round(deltas.get(b, 0.0), 2) for b in _REF_MED},
    }
    if hml_delta is not None:
        out["hi_minus_low_db"] = {
            "target": round(_HML_MED + hml_delta, 2), "ref_median": _HML_MED, "n_refs": n_refs,
            "ref_min": _HML_MED - spread, "ref_max": _HML_MED + spread, "delta": hml_delta,
        }
    return out


def _spectral(prescs: list[dict], needle: str) -> list[dict]:
    return [p for p in prescs if p["category"] == "spectral_balance" and needle in p["target"]]


def test_f1_dogfood_median_deficits_outside_ordinary_ref_spread_warn():
    """Dogfood numbers are MEDIAN-relative: -9.5 dB presence, -11.4 dB air, -11.6 dB hi_minus_low, +4 dB at 36-45 Hz,
    with an ordinary +/-4 dB reference spread (so each sits only ~5.5-7.6 dB beyond ref_min)."""
    rc = _rc({"1800-3200": -9.5, "3200-6000": -6.5, "6000-14000": -11.4, "36-45": 4.0}, spread=4.0, hml_delta=-11.6)
    prescs = generate_prescriptions({"ref_comparison": rc})
    pres, air, hml = _spectral(prescs, "Presence"), _spectral(prescs, "Air"), _spectral(prescs, "Brightness vs Sub Weight")
    assert len(pres) == 1 and pres[0]["severity"] == "WARN"
    assert len(air) == 1 and air[0]["severity"] == "WARN"
    assert len(hml) == 1 and hml[0]["severity"] == "WARN"
    # both the median delta and the envelope gap are cited
    assert "1800-3200" in pres[0]["measurement"] and "9.5 dB below" in pres[0]["measurement"]
    assert "5.5 dB below the lowest reference" in pres[0]["measurement"]
    assert "6000-14000" in air[0]["measurement"] and "11.4 dB below" in air[0]["measurement"]
    assert "7.4 dB below the lowest reference" in air[0]["measurement"]
    assert "11.6 dB below" in hml[0]["measurement"] and "7.6 dB below the lowest reference" in hml[0]["measurement"]
    # 6-14 kHz has a concrete action (corner start + A/B; no invented dB target curve)
    assert "6-8 kHz" in air[0]["action"] and "A/B" in air[0]["action"]
    # sub excess keeps its WARN and the legacy presence INFO is not duplicated
    assert any(p["severity"] == "WARN" and "Sub Floor" in p["target"] for p in prescs)
    assert not any(p["severity"] == "INFO" and "Presence" in p["target"] for p in prescs)


def test_f1_more_than_6db_from_median_but_inside_wide_envelope_is_not_warn():
    rc = _rc({"6000-14000": -7.0, "1800-3200": -7.0}, spread=10.0, hml_delta=-7.0)
    prescs = generate_prescriptions({"ref_comparison": rc})
    assert not [p for p in _spectral(prescs, "") if p["severity"] == "WARN" and ("Air" in p["target"] or "Presence" in p["target"] or "Brightness" in p["target"])]


def test_f1_outside_envelope_but_within_6db_of_median_is_not_warn():
    rc = _rc({"6000-14000": -5.0, "1800-3200": -5.0}, spread=1.0, hml_delta=-5.0)
    prescs = generate_prescriptions({"ref_comparison": rc})
    assert not [p for p in prescs if p["severity"] == "WARN"]
    assert _spectral(prescs, "Air")[0]["severity"] == "INFO"  # still surfaced, just not escalated


@pytest.mark.parametrize("delta,expect_warn", [(-6.0, False), (-6.1, True), (6.0, False), (6.1, True)])
def test_f1_six_db_boundary_both_directions(delta, expect_warn):
    prescs = generate_prescriptions({"ref_comparison": _rc({"6000-14000": delta}, spread=2.0, hml_delta=delta)})
    for needle in ("Air", "Brightness vs Sub Weight"):
        warns = [p for p in _spectral(prescs, needle) if p["severity"] == "WARN"]
        assert bool(warns) is expect_warn, (needle, delta)
        if expect_warn:
            assert len(warns) == 1


def test_f1_in_range_info_is_observational_not_a_boost_instruction():
    prescs = generate_prescriptions({"ref_comparison": _rc({"6000-14000": -3.0, "1800-3200": -3.0}, spread=10.0)})
    for needle in ("Air", "Presence"):
        (item,) = _spectral(prescs, needle)
        assert item["severity"] == "INFO"
        assert "Check by ear" in item["action"] and "lift" not in item["action"] and "boost" not in item["action"].lower()


def test_f1_presence_action_names_the_band_that_actually_failed():
    prescs = generate_prescriptions({"ref_comparison": _rc({"3200-6000": -9.0}, spread=2.0)})
    (item,) = _spectral(prescs, "Presence")
    assert item["severity"] == "WARN" and "3200-6000" in item["measurement"]
    assert "3.2-6 kHz" in item["action"] and "2-4 kHz" not in item["action"]


def test_f1_per_band_ref_count_gates_warn_and_is_what_gets_cited():
    rc = _rc({"6000-14000": -12.0}, spread=2.0, n_refs=3)
    rc["spec_16band_n_refs"]["6000-14000"] = 2  # only 2 of the 3 refs had this band
    (air,) = _spectral(generate_prescriptions({"ref_comparison": rc}), "Air")
    assert air["severity"] == "INFO" and "2-track" in air["measurement"]


def test_f1_hi_minus_low_without_envelope_keys_gets_explicit_info():
    rc = _rc({}, hml_delta=-9.0)
    del rc["hi_minus_low_db"]["ref_min"], rc["hi_minus_low_db"]["ref_max"]
    (hml,) = _spectral(generate_prescriptions({"ref_comparison": rc}), "Brightness vs Sub Weight")
    assert hml["severity"] == "INFO" and "envelope unavailable" in hml["plain_english"]


def test_f1_above_envelope_is_flagged_and_phrased_as_too_bright():
    prescs = generate_prescriptions({"ref_comparison": _rc({"6000-14000": 8.0}, spread=2.0, hml_delta=9.0)})
    air, hml = _spectral(prescs, "Air"), _spectral(prescs, "Brightness vs Sub Weight")
    assert air[0]["severity"] == "WARN" and "8.0 dB above" in air[0]["measurement"] and "brighter" in air[0]["title"]
    assert hml[0]["severity"] == "WARN" and "9.0 dB above" in hml[0]["measurement"]


@pytest.mark.parametrize("n_refs", [1, 2])
def test_f1_small_reference_pool_stays_info(n_refs):
    """Same rule as every other --refs WARN: fewer than 3 refs is informational only."""
    prescs = generate_prescriptions({"ref_comparison": _rc({"6000-14000": -12.0}, spread=2.0, n_refs=n_refs, hml_delta=-12.0)})
    rc = _rc({"6000-14000": -12.0}, spread=2.0, n_refs=n_refs, hml_delta=-12.0)
    if n_refs == 1:  # realistic single reference: the "envelope" is a point
        assert rc["spec_16band_ref_min"] == rc["spec_16band_ref_max"] == rc["spec_16band_ref_median"]
        assert rc["hi_minus_low_db"]["ref_min"] == rc["hi_minus_low_db"]["ref_max"] == rc["hi_minus_low_db"]["ref_median"]
    for needle in ("Air", "Brightness vs Sub Weight"):
        items = _spectral(prescs, needle)
        assert len(items) == 1 and items[0]["severity"] == "INFO"
        assert "Info only" in items[0]["plain_english"]


def test_f1_report_without_envelope_keys_gets_explicit_info_for_presence_and_air():
    rc = {
        "n_refs": 3,
        "spec_16band_diff_db": {"1800-3200": -9.0, "3200-6000": -9.0, "6000-14000": -11.0},
    }
    prescs = generate_prescriptions({"ref_comparison": rc})
    for needle in ("Presence", "Air"):
        items = _spectral(prescs, needle)
        assert len(items) == 1 and items[0]["severity"] == "INFO"
        assert "envelope unavailable" in items[0]["plain_english"] and "--refs" in items[0]["plain_english"]
    assert not [p for p in prescs if p["severity"] == "WARN"]


def test_f1_compare_to_references_emits_per_band_min_max():
    def _t(vals: dict[str, float], hml: float) -> dict:
        return {"spec_16band": vals, "hi_minus_low_db": hml, "k0_over_b23_db": 1.0, "k_full_mid_db": 0.0,
                "k_low_mid_db": 0.0, "low_pct_st": 10.0}
    target = _t({"6000-14000": -50.0}, -30.0)
    refs = {
        "a": _t({"6000-14000": -34.0}, -20.0),
        "b": _t({"6000-14000": -30.0}, -15.0),
        "c": _t({"6000-14000": -36.0}, -18.0),
    }
    out = compare_to_references(target, refs)
    assert out["spec_16band_ref_min"]["6000-14000"] == -36.0
    assert out["spec_16band_ref_max"]["6000-14000"] == -30.0
    assert out["spec_16band_ref_median"]["6000-14000"] == -34.0
    assert out["hi_minus_low_db"]["ref_min"] == -20.0 and out["hi_minus_low_db"]["ref_max"] == -15.0
    assert out["hi_minus_low_db"]["delta"] == -12.0  # target -30 vs median -18
    # end-to-end: the real comparison output drives the WARN
    prescs = generate_prescriptions({"ref_comparison": out})
    assert _spectral(prescs, "Air")[0]["severity"] == "WARN"
    assert _spectral(prescs, "Brightness vs Sub Weight")[0]["severity"] == "WARN"


# --------------------------------------------------------------------------------------
# F2: anti-phase / mono-collapsing stems
# --------------------------------------------------------------------------------------

def _pad_like(n: int = SR * 2, seed: int = 7) -> np.ndarray:
    """Deterministic broadband-ish mono source (sum of detuned partials + light noise)."""
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    x = sum(np.sin(2 * np.pi * f * t + i) / (1 + i) for i, f in enumerate((220.0, 330.0, 523.0, 880.0, 1760.0)))
    return 0.25 * x / np.max(np.abs(x)) + 0.01 * rng.standard_normal(n)


def _noise(seed: int, n: int = SR * 2) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n) * 0.1


def _stem(stem: np.ndarray) -> dict:
    return analyze_stems({"stem": stem}, sr=SR)["stems"][0]


def _prescs_for(st: dict) -> list[dict]:
    return generate_prescriptions({"stems": {"stems": [st]}})


def _phase_warns(prescs: list[dict]) -> list[dict]:
    return [p for p in prescs if p["category"] == "stem_phase"]


def test_f2_antiphase_stem_warns_with_exact_measured_numbers():
    x = _pad_like()
    g = 0.93
    st = _stem(np.column_stack([x, -g * x]))  # dogfood case: ~ +29 dB Side/Mid, correlation -1
    expected_sm = 20 * math.log10((1 + g) / (1 - g))  # 28.8 dB closed form
    assert st["fullband_sm_db"] == pytest.approx(expected_sm, abs=0.1)
    assert st["fullband_corr"] == pytest.approx(-1.0, abs=1e-4)
    prescs = _prescs_for(st)
    (w,) = _phase_warns(prescs)
    assert w["severity"] == "WARN" and w["target"] == "stem"
    assert f"Side/Mid = {st['fullband_sm_db']:+.1f} dB" in w["measurement"]
    assert "L/R correlation = -1.00" in w["measurement"]
    assert f"mono-sum loss = {st['fullband_mono_loss_db']:+.1f} dB" in w["measurement"]
    assert not any(p["category"] == "lowmid_width" for p in prescs)  # weaker duplicate INFO suppressed


def test_f2_unequal_level_antiphase_with_side_mid_below_6db_still_warns():
    st = _stem(np.column_stack([_pad_like(), -0.2 * _pad_like()]))  # S/M ~ +3.5 dB, corr -1, mono loses ~5 dB
    assert st["fullband_sm_db"] < 6.0
    (w,) = _phase_warns(_prescs_for(st))
    assert "mono-sum loss = -5." in w["measurement"]


def test_f2_side_mid_above_6db_always_implies_a_warn():
    """Side/Mid > +6 dB (S/M = (1-rho_e)/(1+rho_e)) mathematically means mono loss < -7 dB, inside the flag region."""
    x, y = _noise(1), _noise(2)
    for g in (0.45, 0.6, 0.8, 0.95, 1.0):
        for leak in (0.0, 0.1):
            st = _stem(np.column_stack([x, -g * x + leak * y]))
            if st["fullband_sm_db"] > 6.0:
                assert _phase_warns(_prescs_for(st)), (g, leak, st["fullband_sm_db"])


def test_f2_hard_pan_with_negligible_inverted_bleed_is_not_flagged():
    """Pearson rho = -1 but R is 1e-4 of L: S/M ~ 0 dB and the mono sum loses only the 3 dB of any hard pan."""
    x = _pad_like()
    st = _stem(np.column_stack([x, -1e-4 * x]))
    assert st["fullband_corr"] < -0.99 and abs(st["fullband_sm_db"]) < 0.1
    assert st["fullband_mono_loss_db"] == pytest.approx(-3.0, abs=0.1)
    assert not _phase_warns(_prescs_for(st))


def test_f2_equal_level_stem_with_barely_negative_correlation_is_not_flagged():
    """rho ~ -0.06 at equal level loses ~0.27 dB more than uncorrelated stereo in mono: noise-level, no WARN."""
    x, y = _noise(3), _noise(4)
    st = _stem(np.column_stack([x, -0.06 * x + math.sqrt(1 - 0.06**2) * y]))
    assert -0.09 < st["fullband_corr"] < -0.03
    assert st["fullband_mono_loss_db"] > -3.6
    assert not _phase_warns(_prescs_for(st))


def test_f2_exact_polarity_flip_reports_full_cancellation_not_floor_sentinels():
    x = _pad_like()
    (w,) = _phase_warns(_prescs_for(_stem(np.column_stack([x, -x]))))
    text = w["measurement"] + " " + w["plain_english"]
    assert "full mono cancellation" in text
    assert "Side/Mid > +60 dB" in w["measurement"] and "mono-sum loss < -60 dB" in w["measurement"]
    import re

    assert not [v for v in re.findall(r"[-+]?\d+\.\d+ dB", text) if abs(float(v.split()[0])) > 100.0]  # no +/-220 dB
    assert "mono collapse" in w["title"]


def test_f2_severity_wording_collapse_vs_moderate_and_lowmid_label():
    x = _pad_like()
    # severe: R = -0.5 L -> S/M +9.5 dB, loss ~ -10 dB
    (sev,) = _phase_warns(_prescs_for(_stem(np.column_stack([x, -0.5 * x]))))
    assert "mono collapse risk" in sev["title"] and "150-350" not in sev["title"]
    # moderate: R = -0.12 L -> rho_e ~ -0.24, loss ~ -4.2 dB, S/M only ~ +2 dB: must NOT claim it "will collapse"
    st = _stem(np.column_stack([x, -0.12 * x]))
    assert -6.9 < st["fullband_mono_loss_db"] < -4.0 and st["fullband_sm_db"] < 6.0
    (mod,) = _phase_warns(_prescs_for(st))
    assert "loses level in mono" in mod["title"] and "collapse" not in mod["title"] + mod["plain_english"]
    # low-mid-only trigger names the band in the title
    h = _hat()
    t = np.arange(len(h)) / SR
    res = 0.35 * float(np.std(h)) * np.sin(2 * np.pi * 200.0 * t)
    (lm,) = _phase_warns(_prescs_for(_stem(np.column_stack([h + res, h - res]))))
    assert "150-350 Hz" in lm["title"]


def _hat(seed: int = 5, n: int = SR * 2) -> np.ndarray:
    """Periodic noise with an exact spectral brick wall: zero energy below 8 kHz (no filter or window leakage)."""
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    spec[np.fft.rfftfreq(n, 1.0 / SR) < 8000.0] = 0.0
    return 0.1 * np.fft.irfft(spec, n=n) / np.std(np.fft.irfft(spec, n=n))


def test_f2_highpassed_hat_with_antiphase_lowmid_residue_below_energy_gate_is_not_flagged():
    h = _hat()
    t = np.arange(len(h)) / SR
    residue = 3e-2 * float(np.std(h)) * np.sin(2 * np.pi * 200.0 * t)  # ~ -30 dB re stem, anti-phase
    st = _stem(np.column_stack([h + residue, h - residue]))
    # the raw band metric alone WOULD flag it (pure anti-phase residue) ...
    assert st["lowmid_sm_db"] > 6.0 and st["lowmid_mono_loss_db"] < -4.0
    # ... but the band carries too little of the stem (< -24 dB re stem RMS), so no verdict is made
    assert st["lowmid_re_stem_db"] < -24.0
    prescs = _prescs_for(st)
    assert not _phase_warns(prescs)
    # and the weaker lowmid_width INFO must NOT emit bogus raw Side/Mid dB on an energy-gated hi-hat either
    assert not any(p["category"] == "lowmid_width" for p in prescs)


def test_f2_lowmid_only_antiphase_with_real_energy_is_flagged_even_though_full_band_is_fine():
    h = _hat()
    t = np.arange(len(h)) / SR
    residue = 0.35 * float(np.std(h)) * np.sin(2 * np.pi * 200.0 * t)  # ~ -9 dB re stem, anti-phase
    st = _stem(np.column_stack([h + residue, h - residue]))
    assert st["fullband_mono_loss_db"] > -4.0 and st["lowmid_re_stem_db"] > -24.0
    (w,) = _phase_warns(_prescs_for(st))
    assert w["measurement"].startswith("150-350 Hz:")


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda x: np.column_stack([x, x]), id="mono-dual"),
        pytest.param(lambda x: np.column_stack([x, 0.8 * x]), id="level-offset-in-phase"),
        pytest.param(lambda x: np.column_stack([x, np.zeros_like(x)]), id="hard-panned-left"),
        pytest.param(lambda x: np.zeros((len(x), 2)), id="digital-silence"),
        pytest.param(lambda x: 1e-5 * np.column_stack([x, -x]), id="antiphase-below-audible-floor"),
    ],
)
def test_f2_clean_silent_mono_and_inaudible_stems_never_warn(build):
    assert not _phase_warns(_prescs_for(_stem(build(_pad_like()))))


def test_f2_decorrelated_wide_stereo_is_not_flagged_as_antiphase():
    st = _stem(np.column_stack([_noise(8), _noise(9)]))  # independent L/R noise: corr ~ 0, S/M ~ 0 dB
    assert abs(st["fullband_corr"]) < 0.05 and abs(st["fullband_sm_db"]) < 1.0
    assert st["lowmid_re_stem_db"] > -24.0  # carries real 150-350 Hz energy
    prescs = _prescs_for(st)
    assert not _phase_warns(prescs)
    # positive control: a wide new-format stem WITH real 150-350 Hz energy still emits lowmid_width INFO
    assert any(p["category"] == "lowmid_width" and p["severity"] == "INFO" for p in prescs)


def test_f2_stem_metrics_are_none_for_silence_not_phantom_numbers():
    st = _stem(np.zeros((SR, 2)))
    for k in ("fullband_sm_db", "fullband_corr", "fullband_mono_loss_db", "lowmid_corr", "lowmid_mono_loss_db", "lowmid_re_stem_db"):
        assert st[k] is None, k


def test_f2_legacy_stem_dict_without_new_fields_neither_crashes_nor_warns():
    legacy = {"name": "pad", "role": "leads", "peak_dbfs": -6.0, "rms_dbfs": -20.0, "clipped_samples": 0,
              "sub_leak_db": None, "lowmid_sm_db": 29.0}
    prescs = _prescs_for(legacy)
    assert not _phase_warns(prescs)
    assert any(p["category"] == "lowmid_width" and p["severity"] == "INFO" for p in prescs)  # old behaviour kept


def test_f2_antiphase_bass_role_is_flagged_and_other_checks_still_run():
    x = _pad_like()
    st = _stem(np.column_stack([x, -x]))
    st = dict(st, name="bass", role="bass", clipped_samples=3)
    prescs = _prescs_for(st)
    assert [w["target"] for w in _phase_warns(prescs)] == ["bass"]
    assert any(p["category"] == "clipping" for p in prescs)


# --------------------------------------------------------------------------------------
# F3: kb handoff phase must not depend on leading silence / f0 estimation error
# --------------------------------------------------------------------------------------

def _synth_kb_beats(
    bpm: float = 142.0,
    n_beats: int = 16,
    f0_per_beat: list[float] | None = None,
    phase_deg_per_beat: list[float] | None = None,
    chirp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Self-contained 4/4 kick + rolling bass synthesizer (works under both prepend and importlib pytest modes)."""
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
        click = 0.6 * np.exp(-t / 0.0015) * np.sin(2.0 * math.pi * 3500.0 * t)
        if chirp:
            tau = 0.018
            phase_k = 2.0 * math.pi * f0 * t - 2.0 * math.pi * 220.0 * tau * np.exp(-t / tau)
        else:
            phase_k = 2.0 * math.pi * f0 * t
        env_k = np.where(t < 0.22, np.exp(-np.maximum(0.0, t - 0.08) / 0.07), 0.0)
        env_b = np.zeros(spb_i, dtype=np.float64)
        ramp = min(int(0.006 * SR), (spb_i - q) // 4)
        env_b[q:] = 1.0
        env_b[q:q + ramp] = np.linspace(0.0, 1.0, ramp)
        env_b[-ramp:] = np.linspace(1.0, 0.0, ramp)
        e = min(n, s0 + spb_i)
        k[s0:e] += (click + 0.55 * env_k * np.cos(phase_k))[:e - s0]
        b[s0:e] += (0.45 * env_b * np.cos(2.0 * math.pi * f0 * t + phi))[:e - s0]
    return np.column_stack([k, k]), np.column_stack([b, b])


def _synth_kb(phase_deg: float, chirp: bool, bpm: float = 142.0, n_beats: int = 16):
    return _synth_kb_beats(bpm=bpm, n_beats=n_beats, phase_deg_per_beat=[phase_deg] * n_beats, chirp=chirp)


def _preroll(arr: np.ndarray, ms: float) -> np.ndarray:
    return np.vstack([np.zeros((int(round(ms * 1e-3 * SR)), 2)), arr])


def _assert_measured(d, min_beats: int = 12):
    """Guard against vacuous passes: NO_OVERLAP reports 0.0 deg placeholders that sit within tolerance of ~0."""
    assert d.status != "NO_OVERLAP" and d.beats_analyzed >= min_beats, (d.status, d.beats_analyzed)


@pytest.mark.parametrize("chirp", [False, True])
def test_f3_preroll_does_not_change_kb_phase_or_cancellation(chirp):
    k, b = _synth_kb(0.15, chirp)
    base = analyze_kb_phase(k, b, 142.0, sr=SR)
    _assert_measured(base)
    for pre_ms in (1.0, 3.7, 10.0, 10.3, 25.0):
        d = analyze_kb_phase(_preroll(k, pre_ms), _preroll(b, pre_ms), 142.0, sr=SR)
        _assert_measured(d)
        assert abs(d.handoff_phase_signed_deg - base.handoff_phase_signed_deg) < 0.3, pre_ms
        assert abs(d.handoff_cancel_80ms_db - base.handoff_cancel_80ms_db) < 0.02, pre_ms
        assert d.beats_analyzed == base.beats_analyzed


def test_f3_clean_kb_handoff_reads_near_truth_with_10ms_preroll():
    """No-chirp synthetic with a true +0.15 deg handoff: reported angle stays within 0.5 deg (was ~+2 deg)."""
    k, b = _synth_kb(0.15, chirp=False)
    d = analyze_kb_phase(_preroll(k, 10.0), _preroll(b, 10.0), 142.0, sr=SR)
    _assert_measured(d)
    assert d.handoff_phase_max_deg > 0.0  # real per-beat angles, not the empty-set 0.0 placeholder
    assert abs(d.handoff_phase_signed_deg - 0.15) < 0.5


def test_f3_short_gated_kick_is_no_overlap_not_a_fake_zero_degree_pass():
    k, b = _synth_kb(0.0, chirp=False)
    spb = 60.0 * SR / 142.0
    k = k.copy()
    # gate the kick: keep only the first 40 ms of each beat (click + start of body); nothing left at the handoff
    for i in range(18):
        s0 = int(round(i * spb))
        k[s0 + int(0.040 * SR): s0 + int(round(spb))] = 0.0
    d = analyze_kb_phase(k, b, 142.0, sr=SR)
    assert d.status == "NO_OVERLAP" and d.beats_analyzed == 0
    assert d.handoff_cancel_80ms_db == 0.0  # placeholder, but flagged: prescriptions must say "not measured"
    prescs = generate_prescriptions({"phase": d.to_dict()})
    assert [p["severity"] for p in prescs if p["category"] == "phase"] == ["INFO"]
    assert "NOT measured" in prescs[0]["measurement"]
    assert not any(p["severity"] in ("CRITICAL", "WARN") and p["category"] == "phase" for p in prescs)


@pytest.mark.parametrize("df_hz", [-1.0, -0.5, 0.5, 1.0])
def test_f3_phase_is_robust_to_f0_estimation_error(df_hz):
    """Root cause: a Hann window centered on the boundary weights the (silent-then-starting) bass differently from
    the kick, so kernel-frequency error leaked ~4.5 deg/Hz into the angle. One-sided overlap window: < 1 deg/Hz."""
    spb = 60.0 * SR / 142.0
    q = int(round(spb / 4.0))
    k, b = _synth_kb(0.0, chirp=False)
    km, bm = k[:, 0], b[:, 0]
    truth = [handoff_phase_deg(km, bm, SR, int(round(i * spb)) + q, 49.0) for i in range(2, 12)]
    off = [handoff_phase_deg(km, bm, SR, int(round(i * spb)) + q, 49.0 + df_hz) for i in range(2, 12)]
    assert None not in truth and None not in off
    assert abs(float(np.mean(truth))) < 0.3
    assert abs(float(np.mean(off)) - float(np.mean(truth))) < 1.0


def _sines(f_hz: float, phase_deg: float, n: int = SR):
    t = np.arange(n) / SR
    return np.cos(2 * np.pi * f_hz * t), np.cos(2 * np.pi * f_hz * t + math.radians(phase_deg))


@pytest.mark.parametrize("f_hz", [50.0, 49.37, 43.65])  # on-bin and off-bin (non-integer cycles per window)
def test_f3_analytic_sine_handoff_is_exact_on_and_off_bin(f_hz):
    k, b = _sines(f_hz, 30.0)
    assert handoff_phase_deg(k, b, SR, 10000, f_hz) == pytest.approx(30.0, abs=0.1)
    assert handoff_phase_deg(k, b, SR, 0, f_hz) == pytest.approx(30.0, abs=0.1)  # boundary at array start is valid


def test_f3_handoff_wraps_at_plus_minus_180():
    k, b = _sines(50.0, 180.0)
    assert handoff_phase_deg(k, b, SR, 10000, 50.0) == pytest.approx(180.0, abs=0.1)  # +180, never -180
    for true, want in ((179.0, 179.0), (-179.0, -179.0), (181.0, -179.0)):
        k, b = _sines(50.0, true)
        assert handoff_phase_deg(k, b, SR, 10000, 50.0) == pytest.approx(want, abs=0.1)


def test_f3_never_fabricates_an_angle_for_silence_truncation_or_negative_boundary():
    k, b = _sines(50.0, 30.0)
    n = len(k)
    assert handoff_phase_deg(k, np.zeros(n), SR, 10000, 50.0) is None
    assert handoff_phase_deg(np.zeros(n), b, SR, 10000, 50.0) is None
    # window (3 periods = 60 ms = 2880 samples) not fully inside the arrays -> no angle, not a clamped/truncated one
    assert handoff_phase_deg(k, b, SR, n - 2879, 50.0) is None
    assert handoff_phase_deg(k, b, SR, n - 2880, 50.0) == pytest.approx(30.0, abs=0.1)
    assert handoff_phase_deg(k, b, SR, n + 100, 50.0) is None
    with pytest.raises(ValueError, match="boundary"):
        handoff_phase_deg(k, b, SR, -1, 50.0)


def _kick_with_tail(tail: np.ndarray, boundary: int, n: int = SR) -> np.ndarray:
    """Loud 50 Hz-ish attack ending 20 ms before `boundary`, then `tail` through the handoff window."""
    kick = np.zeros(n)
    t = np.arange(int(0.100 * SR)) / SR
    kick[boundary - int(0.120 * SR): boundary - int(0.020 * SR)] = np.cos(2 * np.pi * 50.0 * t)
    kick[boundary: boundary + len(tail)] = tail
    return kick


@pytest.mark.parametrize("tail_rms_db,measures", [(-39.0, True), (-41.0, False)])
def test_f3_kick_tail_gate_is_minus_40_db_re_local_peak(tail_rms_db, measures):
    boundary = 10000
    _, b = _sines(50.0, 30.0)
    n_win = 2880
    amp = math.sqrt(2.0) * 10.0 ** (tail_rms_db / 20.0)  # sine tail whose window RMS is `tail_rms_db` re attack peak 1.0
    tail = amp * np.cos(2 * np.pi * 50.0 * (boundary + np.arange(n_win)) / SR)  # same absolute-time phase ref as `b`
    kick = _kick_with_tail(tail, boundary)
    got = handoff_phase_deg(kick, b, SR, boundary, 50.0)
    if measures:
        assert got == pytest.approx(30.0, abs=0.5)
    else:
        assert got is None


def test_f3_broadband_noise_tail_without_f0_line_is_not_a_phase_measurement():
    boundary = 10000
    _, b = _sines(50.0, 30.0)
    noise = 0.3 * np.random.default_rng(1).standard_normal(2880)  # loud (-10 dB re attack) but no 50 Hz line
    kick = _kick_with_tail(noise, boundary)
    assert handoff_phase_deg(kick, b, SR, boundary, 50.0) is None


def test_f3_gate_uses_local_peak_not_whole_file_peak():
    """One huge transient far away must not gate every beat (and cost is O(window), not O(file))."""
    boundary = 10000
    k, b = _sines(50.0, 30.0, n=SR * 4)
    k = 0.05 * k
    k[SR * 3] = 50.0  # unrelated 1000x louder click seconds later
    assert handoff_phase_deg(k, b, SR, boundary, 50.0) == pytest.approx(30.0, abs=0.5)


# --------------------------------------------------------------------------------------
# Bass upper-mid carving octave-jump invariance, offbeat_8th lookback, & phase prescription text
# --------------------------------------------------------------------------------------

def _synth_harmonic_kb(
    h_amps: list[float],
    f0: float = 49.0,
    bpm: float = 142.0,
    n_beats: int = 16,
    phase_h1: float = 0.15,
    phase_h2: float = -65.0,
    kick_h2: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """4/4 kick + rolling-16th bass with explicit per-harmonic amplitudes and independent H2 phase."""
    spb = 60.0 * SR / bpm
    spb_i = int(round(spb))
    t16 = spb / 4.0
    n = int(round((n_beats + 1) * spb))
    k = np.zeros(n, dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for bi in range(n_beats):
        s0 = int(round(bi * spb))
        t = np.arange(spb_i, dtype=np.float64) / SR
        click = 0.5 * np.exp(-t / 0.0015) * np.sin(2.0 * np.pi * 3500.0 * t)
        tau = 0.015
        pk = 2.0 * np.pi * f0 * t - 2.0 * np.pi * 180.0 * tau * np.exp(-t / tau)
        ek = np.where(t < 0.22, np.exp(-np.maximum(0.0, t - 0.08) / 0.045), 0.0)
        k[s0:s0 + spb_i] += click + 0.55 * ek * (np.cos(pk) + kick_h2 * np.cos(2.0 * pk))
        for ni in (1, 2, 3):
            a = int(round(ni * t16))
            c = min(spb_i, int(round((ni + 1) * t16)))
            tt = np.arange(c - a, dtype=np.float64) / SR
            env = np.minimum(1.0, tt / 0.003) * np.exp(-tt / 0.08)
            sig = np.zeros_like(tt)
            for h, amp in enumerate(h_amps, start=1):
                ph = math.radians(phase_h1 if h == 1 else phase_h2)
                sig += amp * np.cos(2.0 * np.pi * f0 * h * t[a:c] + ph)
            b[s0 + a:s0 + c] += 0.45 * env * sig
    return np.column_stack([k, k]), np.column_stack([b, b])


@pytest.mark.parametrize("f0_arg", [49.0, None], ids=["explicit-G1", "auto-key"])
def test_f3_bass_upper_mid_carving_does_not_octave_jump_handoff_phase(f0_arg):
    """Planted fault: H2 (98 Hz) is +1.6 dB hotter than H1 (49 Hz) with a -65 deg H2 phase while the
    49 Hz sub handoff is locked at +0.15 deg. Carving H3 (147 Hz) / upper-mids previously tipped
    estimate_rolling16_f0_hz from 49 Hz -> 98 Hz (G2), making handoff_phase_deg jump ~80 deg."""
    h_uncarved = [1.0, 1.20, 0.70, 0.40, 0.25, 0.25, 0.20, 0.15]
    h_carved = [1.0, 1.20, 0.30, 0.15, 0.08, 0.05, 0.03, 0.02]
    h_boosted = [1.0, 1.20, 0.70, 0.80, 0.60, 0.50, 0.40, 0.30]

    k0, b_base = _synth_harmonic_kb(h_uncarved)
    base = analyze_kb_phase(k0, b_base, 142.0, sr=SR, f0_hz=f0_arg, track_per_beat_f0=True)
    _assert_measured(base)
    assert base.primary_note == "G1" and list(base.per_note_phase_deg.keys()) == ["G1"]
    assert abs(base.handoff_phase_signed_deg - 0.15) < 1.0
    assert base.status == "PASS"

    for label, ha in (("carved", h_carved), ("boosted", h_boosted)):
        k, b = _synth_harmonic_kb(ha)
        d = analyze_kb_phase(k, b, 142.0, sr=SR, f0_hz=f0_arg, track_per_beat_f0=True)
        _assert_measured(d)
        assert d.primary_note == "G1", (label, d.primary_note)
        assert list(d.per_note_phase_deg.keys()) == ["G1"], (label, d.per_note_phase_deg)
        assert abs(d.handoff_phase_signed_deg - 0.15) < 1.0, (label, d.handoff_phase_signed_deg)
        assert abs(d.handoff_phase_signed_deg - base.handoff_phase_signed_deg) < 0.5, label
        assert d.handoff_cancel_80ms_db > 0.0 and d.status == "PASS"


def test_f3_extreme_h2_hot_bass_still_stays_on_primary_f0_via_harmonic_guard():
    """Defense in depth: even when H2 (98 Hz) is +10 dB hotter than H1 (49 Hz), primary_f0=49 Hz still
    carries real fundamental energy so per-beat tracking must NOT jump to G2."""
    k, b = _synth_harmonic_kb([1.0, 3.16, 0.40, 0.30, 0.20, 0.15], phase_h1=0.15, phase_h2=-70.0)
    d = analyze_kb_phase(k, b, 142.0, sr=SR, f0_hz=49.0, track_per_beat_f0=True)
    _assert_measured(d)
    assert list(d.per_note_phase_deg.keys()) == ["G1"]
    assert abs(d.handoff_phase_signed_deg - 0.15) < 1.0


@pytest.mark.parametrize("bpm", [160.0, 174.0])
def test_f3_genuine_c1_to_c2_octave_jump_is_tracked_at_high_bpm(bpm):
    """Joint WLS eliminates Hann main-lobe leakage: a pure C2 (65.41 Hz) beat at 160-174 BPM is tracked as C2
    when primary_f0 = C1 (32.70 Hz), while an H2-hot (+10 dB) C1 bass stays locked on C1."""
    c1, c2 = 32.703, 65.406
    n_beats = 12
    f0s = [c1] * 6 + [c2] * 6
    phs = [0.0] * 6 + [45.0] * 6
    k, b = _synth_kb_beats(bpm=bpm, n_beats=n_beats, f0_per_beat=f0s, phase_deg_per_beat=phs, chirp=False)
    d = analyze_kb_phase(k, b, bpm=bpm, sr=SR, f0_hz=c1, track_per_beat_f0=True)
    assert "C2" in d.per_note_phase_deg, d.per_note_phase_deg
    assert d.per_note_phase_deg["C2"]["beats"] == 6
    assert abs(d.per_note_phase_deg["C2"]["phase_signed_deg"] - 45.0) < 1.5

    # Positive control at the same high BPM: H2 (+10 dB) over C1 fundamental stays locked on C1
    k_hot, b_hot = _synth_harmonic_kb(
        [1.0, 3.16, 0.40, 0.30], f0=c1, bpm=bpm, n_beats=12, phase_h1=0.15, phase_h2=-70.0
    )
    d_hot = analyze_kb_phase(k_hot, b_hot, bpm=bpm, sr=SR, f0_hz=c1, track_per_beat_f0=True)
    assert d_hot.status == "PASS" and d_hot.beats_analyzed >= 10
    assert list(d_hot.per_note_phase_deg.keys()) == ["C1"], d_hot.per_note_phase_deg
    # At 174 BPM, q = 86 ms has ~2.7 deg of residual kick chirp, well clear of the -70 deg H2 phase
    assert abs(d_hot.handoff_phase_signed_deg - 0.15) < 4.0


@pytest.mark.parametrize(
    "f0,expected_note",
    [(32.703, "C1"), (36.708, "D1"), (41.203, "E1"), (43.654, "F1")],
    ids=["C1", "D1", "E1", "F1"],
)
@pytest.mark.parametrize("bpm", [138.0, 142.0, 150.0])
def test_f3_rolling16_autokey_low_sub_notes_resist_h2_pull_across_h2_phases(f0, expected_note, bpm):
    """For f0 < 46 Hz (C1..F1), H2 sits < 2.15 Hann bins from H1 on a 46 ms settled 16th-note slice.
    Joint harmonic WLS must recover the exact fundamental note across all H2 phases even with H2 +4 dB hotter."""
    spb = 60.0 * SR / bpm
    t16 = spb / 4.0
    n_beats = 6
    n = int(round((n_beats + 1) * spb))
    h2 = 10.0 ** (4.0 / 20.0)
    for h2_phase in (0.0, math.pi / 3.0, 2.0 * math.pi / 3.0, math.pi):
        b = np.zeros(n, dtype=np.float64)
        for bi in range(n_beats):
            s0 = int(round(bi * spb))
            for ni in (1, 2, 3):
                a = s0 + int(round(ni * t16))
                c = min(n, s0 + int(round((ni + 1) * t16)))
                tt = np.arange(c - a, dtype=np.float64) / SR
                env = np.minimum(1.0, tt / 0.002) * np.exp(-tt / 0.08)
                sig = (
                    np.cos(2.0 * np.pi * f0 * tt)
                    + h2 * np.cos(2.0 * np.pi * 2.0 * f0 * tt + h2_phase)
                    + 0.4 * np.cos(2.0 * np.pi * 3.0 * f0 * tt + 0.5)
                )
                b[a:c] = 0.4 * env * sig
        got = estimate_rolling16_f0_hz(b, bpm=bpm, beat_offset=0, sr=SR)
        assert got is not None and hz_to_note(got) == expected_note, (expected_note, bpm, h2_phase, got)


@pytest.mark.parametrize("h2_db,expected_note", [(7.0, "G1"), (10.0, "G2")], ids=["H1-re-H2=-7dB-snaps", "H1-re-H2=-10dB-stays"])
def test_f3_rolling16_subharmonic_power_ratio_boundary(h2_db, expected_note):
    """SUBHARMONIC_POWER_RATIO = 0.15 (-8.2 dB): H1 at -7 dB re H2 locks onto G1; H1 at -10 dB re H2 stays G2."""
    bpm = 142.0
    spb = 60.0 * SR / bpm
    t16 = spb / 4.0
    n = int(round(7 * spb))
    b = np.zeros(n, dtype=np.float64)
    h2 = 10.0 ** (h2_db / 20.0)
    for bi in range(6):
        s0 = int(round(bi * spb))
        for ni in (1, 2, 3):
            a = s0 + int(round(ni * t16))
            c = min(n, s0 + int(round((ni + 1) * t16)))
            tt = np.arange(c - a, dtype=np.float64) / SR
            env = np.minimum(1.0, tt / 0.002) * np.exp(-tt / 0.08)
            b[a:c] = 0.4 * env * (np.cos(2.0 * np.pi * 49.0 * tt) + h2 * np.cos(2.0 * np.pi * 98.0 * tt))
    got = estimate_rolling16_f0_hz(b, bpm=bpm, beat_offset=0, sr=SR)
    assert got is not None and hz_to_note(got) == expected_note, (h2_db, got)


def test_f3_rolling16_h3_carved_with_strong_h4_does_not_octave_jump():
    """When H3 is carved while H4 stays strong ([1.0, 1.2, 0.15, 1.1] at G1=49 Hz), a 3-harmonic fit at
    98 Hz (H2+H4+H6) explains more energy than 49 Hz (H1+H2+H3); post-selection sub-harmonic WLS guard
    must snap back to G1 (~49 Hz) so handoff phase stays locked."""
    k, b = _synth_harmonic_kb([1.0, 1.2, 0.15, 1.1], f0=49.0, bpm=142.0, n_beats=12, phase_h1=0.15, phase_h2=-65.0)
    got = estimate_rolling16_f0_hz(b[:, 0], bpm=142.0, beat_offset=0, sr=SR)
    assert got is not None and abs(got - 49.0) < 1.0 and hz_to_note(got) == "G1"
    d = analyze_kb_phase(k, b, bpm=142.0, sr=SR, f0_hz=None, track_per_beat_f0=True)
    assert d.primary_note == "G1" and list(d.per_note_phase_deg.keys()) == ["G1"]
    assert abs(d.handoff_phase_signed_deg - 0.15) < 1.0 and d.status == "PASS"


@pytest.mark.parametrize("f0,note", [(61.735, "B1"), (65.406, "C2"), (87.307, "F2")])
def test_f3_rolling16_h2_hot_note_above_57hz_does_not_slide_off_pitch(f0, note):
    """For f0 > hi_hz / 2 (57.5 Hz) with H2 +10 dB hotter than H1, 2*f0 lies above hi_hz=115 Hz.
    Post-selection harmonic climb must keep true f0 rather than sliding off pitch to a detuned neighbor."""
    bpm = 142.0
    spb = 60.0 * SR / bpm
    t16 = spb / 4.0
    b = np.zeros(int(round(7 * spb)))
    for bi in range(6):
        s0 = int(round(bi * spb))
        for ni in (1, 2, 3):
            a, c = s0 + int(round(ni * t16)), s0 + int(round((ni + 1) * t16))
            tt = np.arange(c - a) / SR
            b[a:c] = 0.2 * (np.cos(2 * np.pi * f0 * tt) + 3.16 * np.cos(2 * np.pi * 2 * f0 * tt))
    got = estimate_rolling16_f0_hz(b, bpm=bpm, sr=SR)
    assert got is not None and hz_to_note(got) == note, got


def test_f3_rolling16_out_of_range_h3_does_not_climb_to_silent_h2():
    """Square/odd-harmonic bass at G1=49 Hz ([H1=1.0, H2=0.0, H3=3.16]): H3 (147 Hz) is above hi_hz=115 Hz
    and H2 (98 Hz) is silent, so upward climb must keep G1 rather than jumping to silent 98 Hz."""
    _, b = _synth_harmonic_kb([1.0, 0.0, 3.16], f0=49.0, bpm=142.0, n_beats=8)
    got = estimate_rolling16_f0_hz(b[:, 0], bpm=142.0, beat_offset=0, sr=SR)
    assert got is not None and abs(got - 49.0) < 1.0 and hz_to_note(got) == "G1", got


@pytest.mark.parametrize("true_hz", [98.0, 65.41], ids=["pure-G2-98Hz", "pure-C2-65Hz"])
def test_f3_pure_higher_octave_note_does_not_falsely_snap_down_to_subharmonic(true_hz):
    """Negative control: a genuine G2 (98 Hz) or C2 (65.4 Hz) bass with NO sub-octave energy keeps its true pitch."""
    spb = 60.0 * SR / 142.0
    spb_i = int(round(spb))
    t16 = spb / 4.0
    n = int(round(8 * spb))
    b = np.zeros(n, dtype=np.float64)
    for bi in range(7):
        s0 = int(round(bi * spb))
        for ni in (1, 2, 3):
            a = s0 + int(round(ni * t16))
            c = min(n, s0 + int(round((ni + 1) * t16)))
            tt = np.arange(c - a, dtype=np.float64) / SR
            b[a:c] = 0.4 * np.cos(2.0 * np.pi * true_hz * tt)
    got_r16 = estimate_rolling16_f0_hz(b, bpm=142.0, beat_offset=0, sr=SR)
    assert got_r16 == pytest.approx(true_hz, rel=0.02)
    # Test estimate_f0_hz on a sustained (non-comb-reset) note at the same higher octave
    sustained = 0.4 * np.cos(2.0 * np.pi * true_hz * np.arange(SR, dtype=np.float64) / SR)
    got_fft = estimate_f0_hz(sustained, sr=SR)
    assert got_fft == pytest.approx(true_hz, rel=0.02)


def test_f3_estimate_f0_hz_resists_h2_octave_jump():
    """estimate_f0_hz (used by offbeat_8th / sustained_sub) also prefers 49 Hz when H2 (98 Hz) is hotter."""
    t = np.arange(SR, dtype=np.float64) / SR
    sig = 0.5 * np.cos(2.0 * np.pi * 49.0 * t) + 0.8 * np.cos(2.0 * np.pi * 98.0 * t)
    assert estimate_f0_hz(sig, sr=SR) == pytest.approx(49.0, abs=0.5)


def test_f3_analyze_kb_phase_gates_nonzero_minus50db_tail_as_no_overlap():
    """End-to-end check of the -40 dB tail gate: non-zero -50 dB tail (not exact zeros) must yield NO_OVERLAP."""
    bpm = 142.0
    spb = 60.0 * SR / bpm
    spb_i = int(round(spb))
    q = int(round(spb * 0.25))
    k, b = _synth_kb(0.0, chirp=False, bpm=bpm)
    k = k.copy()
    for bi in range(18):
        s0 = int(round(bi * spb))
        # keep loud kick attack in [0..40 ms], attenuate tail after 40 ms by -50 dB (non-zero!)
        k[s0 + int(0.040 * SR): min(len(k), s0 + spb_i)] *= 10.0 ** (-50.0 / 20.0)
    assert float(np.max(np.abs(k[q:q + 2880]))) > 1e-5  # genuinely non-zero in the handoff window
    d = analyze_kb_phase(k, b, bpm, sr=SR, f0_hz=49.0)
    assert d.status == "NO_OVERLAP" and d.beats_analyzed == 0


def test_f3_offbeat_8th_slower_bpm_lookback_covers_kick_attack():
    """At 118 BPM offbeat_8th, q = 254 ms > 150 ms. Lookback derived from q still sees the kick attack:
    a sustained tail measures accurately, and a -50 dB decayed tail at 254 ms is properly gated."""
    bpm = 118.0
    spb = 60.0 * SR / bpm
    spb_i = int(round(spb))
    q = int(round(spb * 0.50))  # 254.2 ms > 150 ms
    assert q > int(0.240 * SR)
    n_beats = 12
    n = int(round((n_beats + 1) * spb))
    k_long = np.zeros(n, dtype=np.float64)
    k_short = np.zeros(n, dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for bi in range(n_beats):
        s0 = int(round(bi * spb))
        t = np.arange(spb_i, dtype=np.float64) / SR
        click = 0.6 * np.exp(-t / 0.0015) * np.sin(2.0 * np.pi * 3500.0 * t)
        body = 0.55 * np.cos(2.0 * np.pi * 49.0 * t)
        k_long[s0:s0 + spb_i] += click + body * np.where(t < 0.38, np.exp(-np.maximum(0.0, t - 0.10) / 0.14), 0.0)
        # End full-level body at 90 ms (< q - 150 ms = 104.2 ms!) so old 150 ms lookback would miss the attack
        k_short[s0:s0 + spb_i] += click + body * np.where(t < 0.090, 1.0, 10.0 ** (-50.0 / 20.0))
        env_b = np.zeros(spb_i, dtype=np.float64)
        env_b[q:] = 1.0
        env_b[q:q + 240] = np.linspace(0.0, 1.0, 240)
        b[s0:s0 + spb_i] += 0.45 * env_b * np.cos(2.0 * np.pi * 49.0 * t + math.radians(25.0))

    # Mutation proof: with the old 150 ms default lookback, k_short's attack at 0..90 ms is outside [104..254 ms],
    # so handoff_phase_deg WOULD falsely measure ~25 deg on the -50 dB tail; q-derived lookback gates it to None.
    assert handoff_phase_deg(k_short, b, SR, q, 49.0, ref_lookback_samples=None) == pytest.approx(25.0, abs=1.0)

    d_long = analyze_kb_phase(
        np.column_stack([k_long, k_long]), np.column_stack([b, b]),
        bpm=bpm, sr=SR, f0_hz=49.0, bass_style="offbeat_8th",
    )
    assert d_long.status != "NO_OVERLAP" and d_long.beats_analyzed >= 10
    assert abs(d_long.handoff_phase_signed_deg - 25.0) < 1.5

    d_short = analyze_kb_phase(
        np.column_stack([k_short, k_short]), np.column_stack([b, b]),
        bpm=bpm, sr=SR, f0_hz=49.0, bass_style="offbeat_8th",
    )
    assert d_short.status == "NO_OVERLAP" and d_short.beats_analyzed == 0


def test_phase_prescription_does_not_contradict_constructive_ho80():
    """Constructive ho80 > 0 never claims waves are cancelling / losing punch and downgrades large angle to WARN.
    Boundary ho80 == 0.0 is treated as non-constructive (never prints 'sums constructively (+0.00 dB)')."""
    base = {
        "beats_analyzed": 16,
        "handoff_phase_deg": 64.7,
        "handoff_phase_signed_deg": -64.7,
        "fix_nudge_ms": -3.669,
        "fix_shift_deg": 64.7,
        "primary_f0_hz": 49.0,
        "primary_note": "G1",
        "sub_stereo": {"side_to_mid_db": -229.0},
    }
    # Large angle with constructive +0.49 dB sum -> WARN (not CRITICAL), no cancellation claim
    (pos_large,) = [p for p in generate_prescriptions({"phase": {**base, "handoff_cancel_80ms_db": 0.49}}) if p["category"] == "phase"]
    assert pos_large["severity"] == "WARN"
    text_pos = (pos_large["title"] + " " + pos_large["plain_english"]).lower()
    assert "cancelling" not in text_pos and "push against each other" not in text_pos and "lose punch" not in text_pos
    assert "constructively" in text_pos and "+0.49 db" in text_pos

    # Exact 0.0 dB boundary with large angle -> CRITICAL, never claims "+0.00 dB constructive"
    (zero_large,) = [p for p in generate_prescriptions({"phase": {**base, "handoff_cancel_80ms_db": 0.0}}) if p["category"] == "phase"]
    assert zero_large["severity"] == "CRITICAL"
    assert "constructively" not in (zero_large["title"] + " " + zero_large["plain_english"]).lower()

    # Destructive -1.20 dB sum -> CRITICAL with cancellation wording
    (crit_neg,) = [p for p in generate_prescriptions({"phase": {**base, "handoff_cancel_80ms_db": -1.20}}) if p["category"] == "phase"]
    assert crit_neg["severity"] == "CRITICAL"
    assert "cancelling each other out" in crit_neg["title"]
    assert "push against each other and lose punch" in crit_neg["plain_english"]

    # WARN band (15..35 deg) with constructive +0.35 dB vs exact 0.0 dB vs destructive -0.20 dB
    warn_base = {**base, "handoff_phase_deg": 22.0, "handoff_phase_signed_deg": -22.0}
    (warn_pos,) = [p for p in generate_prescriptions({"phase": {**warn_base, "handoff_cancel_80ms_db": 0.35}}) if p["category"] == "phase"]
    assert warn_pos["severity"] == "WARN"
    assert "already +0.35 dB" in warn_pos["action"] and "for >0 dB constructive" not in warn_pos["action"]
    assert "sum constructively" in warn_pos["plain_english"]

    for ho in (0.0, -0.20):
        (warn_nonpos,) = [p for p in generate_prescriptions({"phase": {**warn_base, "handoff_cancel_80ms_db": ho}}) if p["category"] == "phase"]
        assert warn_nonpos["severity"] == "WARN"
        assert "for >0 dB constructive" in warn_nonpos["action"]
        assert "sum constructively" not in warn_nonpos["plain_english"]


# --------------------------------------------------------------------------------------
# v0.6.2 Finding #4: `dropcheck kb --drop-bar` reports the explicit window it actually measured
# --------------------------------------------------------------------------------------


def _write_kb_pair(tmp_path, n_beats: int, bpm: float = 142.0):
    from _synth import synth_kb_pair

    from dropcheck.core.io import write_pcm24_wav

    k, b = synth_kb_pair(bpm=bpm, n_beats=n_beats, f0_hz=49.0, chirp=False)
    kp, bp = tmp_path / "kick.wav", tmp_path / "bass.wav"
    write_pcm24_wav(kp, k, sr=SR)
    write_pcm24_wav(bp, b, sr=SR)
    return kp, bp


@pytest.mark.parametrize("bpm_arg", [142.0, None], ids=["explicit-bpm", "detected-bpm"])
def test_f4_kb_drop_bar_window_metadata_is_explicit_bar(tmp_path, bpm_arg):
    from dropcheck.core.pipeline import run_kb_check

    kp, bp = _write_kb_pair(tmp_path, n_beats=64)  # 16 bars @ 142 BPM
    rep = run_kb_check(kp, bp, bpm=bpm_arg, key="G1", drop_bar=3, drop_bars=4, sr=SR)
    win = rep["window"]
    assert win["mode"] == "explicit_bar"
    assert win["drop_bar"] == 3 and win["drop_bars"] == 4
    bar_s = 4.0 * 60.0 / float(rep["bpm"])
    assert abs(win["start_s"] - 2.0 * bar_s) < 0.01
    assert abs(win["dur_s"] - 4.0 * bar_s) < 0.01


def test_f4_kb_without_drop_bar_keeps_full_clip_and_auto_window_modes(tmp_path):
    from dropcheck.core.pipeline import run_kb_check

    short_dir = tmp_path / "short"
    short_dir.mkdir()
    kp, bp = _write_kb_pair(short_dir, n_beats=16)  # 4 bars <= drop_bars + 4 -> whole clip
    rep = run_kb_check(kp, bp, bpm=142.0, key="G1", drop_bars=4, sr=SR)
    assert rep["window"]["mode"] == "full_clip" and "drop_bar" not in rep["window"]

    long_dir = tmp_path / "long"
    long_dir.mkdir()
    kp, bp = _write_kb_pair(long_dir, n_beats=64)  # 16 bars > drop_bars + 4 -> auto-sliced loudest drop
    rep = run_kb_check(kp, bp, bpm=142.0, key="G1", drop_bars=4, sr=SR)
    assert rep["window"]["mode"] == "auto_active_drop" and "drop_bar" not in rep["window"]


# --------------------------------------------------------------------------------------
# v0.6.2 Finding #5: BPM confidence on long-breakdown 4/4 vs drumless ambient/synthapella
# --------------------------------------------------------------------------------------


def _bpm_pad(dur_s: float, sr: int = 24000, amp: float = 0.5, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(dur_s * sr)), dtype=np.float64) / sr
    y = np.zeros_like(t)
    for f in (55.0, 110.0, 164.8, 220.0, 261.6, 329.6, 440.0):
        y += np.sin(2.0 * math.pi * f * (1.0 + 0.002 * rng.standard_normal()) * t + rng.uniform(0.0, 6.28)) * (
            0.6 + 0.4 * np.sin(2.0 * math.pi * 0.07 * t + rng.uniform(0.0, 6.28))
        )
    return amp * y / float(np.max(np.abs(y)))


def _bpm_kb_groove(
    dur_s: float, bpm: float = 125.0, sr: int = 24000, amp: float = 0.35, click: bool = True
) -> np.ndarray:
    n = int(round(dur_s * sr))
    x = np.zeros(n, dtype=np.float64)
    spb = 60.0 * sr / bpm
    t = np.arange(int(round(0.28 * sr)), dtype=np.float64) / sr
    ph = 2.0 * math.pi * (50.0 * t + (120.0 * 0.025) * (1.0 - np.exp(-t / 0.025)))
    kick = np.exp(-t / 0.085) * np.sin(ph)
    if click:
        kick += 0.3 * np.exp(-t / 0.002) * np.sin(2.0 * math.pi * 3000.0 * t)
    b = 0
    while True:
        s = int(round(b * spb))
        if s >= n:
            break
        e = min(n, s + len(kick))
        x[s:e] += amp * kick[:e - s]
        bs = s + int(round(0.5 * spb))
        bl = int(round(0.45 * spb))
        if bs + bl <= n:
            tb = np.arange(bl, dtype=np.float64) / sr
            env = np.minimum(1.0, tb / 0.005) * np.minimum(1.0, (bl / sr - tb) / 0.005)
            x[bs:bs + bl] += 0.3 * amp * env * np.sin(2.0 * math.pi * 49.0 * tb)
        b += 1
    return x


def test_f5_bpm_long_breakdown_with_louder_pad_intro_outro_stays_confident():
    """A 4/4 kick+bass drop flanked by 3 minutes of louder beatless pads must still lock cleanly (confident=True)."""
    from dropcheck.core.beatgrid import estimate_bpm_with_confidence

    sr = 24000
    sig = np.concatenate([
        _bpm_pad(90.0, sr=sr, amp=0.75, seed=1),
        _bpm_kb_groove(120.0, bpm=125.0, sr=sr, amp=0.30),
        _bpm_pad(90.0, sr=sr, amp=0.75, seed=2),
    ])
    bpm, conf = estimate_bpm_with_confidence(sig, sr=sr)
    assert bpm is not None and abs(bpm - 125.0) <= 0.25
    assert conf >= 0.50


def _probe_bpm_window(sig: np.ndarray, sr: int = 24000) -> tuple[float, float, float, float, float]:
    """Run `_bpm_window_pulse` directly on a single <=24 s window and return `(bpm, acf, crest, width, lo_frac)`."""
    from scipy.signal import butter, sosfilt
    from dropcheck.core.beatgrid import _bpm_window_pulse

    mono = np.asarray(sig, dtype=np.float64)
    mono = mono - float(np.mean(mono))
    lo = sosfilt(butter(4, [30.0, 160.0], btype="bandpass", fs=float(sr), output="sos"), mono)
    hi = sosfilt(butter(4, [1500.0, min(8000.0, 0.45 * sr)], btype="bandpass", fs=float(sr), output="sos"), mono)
    hop = max(1, int(round(sr / 500.0)))
    eff_env_sr = float(sr) / float(hop)

    def _on(arr: np.ndarray, win_ms: float) -> np.ndarray:
        w_n = max(3, int(round(win_ms * 1e-3 * sr)))
        cs = np.concatenate([[0.0], np.cumsum(arr * arr)])
        idx = np.arange(0, len(arr) - w_n, hop)
        rms = np.sqrt(np.maximum((cs[idx + w_n] - cs[idx]) / float(w_n), 0.0) + 1e-24)
        d = np.maximum(0.0, rms[3:] - rms[:-3])
        std = float(np.std(d))
        return (d / std) if std > 1e-9 else np.zeros_like(d)

    res = _bpm_window_pulse(_on(lo, 26.0), _on(hi, 8.0), eff_env_sr, 95.0, 175.0)
    assert res is not None
    lo_frac = float(np.mean(lo * lo) / max(float(np.var(mono)), 1e-24))
    return (*res, lo_frac)


def test_f5_bpm_drumless_arpeggiated_pad_and_solo_piano_are_unconfident():
    """Drumless on-grid arpeggiated synth pads and solo treble piano chords must report bpm_confident=False (<0.25)."""
    from dropcheck.core.beatgrid import (
        _KICK_BAND_ENERGY_MIN,
        _KICK_CREST_MIN,
        _KICK_PULSE_WIDTH_MAX,
        _PULSE_ACF_MIN,
        estimate_bpm_with_confidence,
    )

    sr = 24000
    dur_s = 24.0
    n = int(round(dur_s * sr))

    # 1. Sustained pad + sub drone + sharp 16th-note plucked arpeggio (zero kick transients)
    arp = _bpm_pad(dur_s, sr=sr, amp=0.30, seed=3)
    t = np.arange(n, dtype=np.float64) / sr
    arp += 0.20 * np.sin(2.0 * math.pi * 41.2 * t)
    s16 = 60.0 * sr / 124.0 / 4.0
    notes = (329.6, 392.0, 493.9, 659.3, 493.9, 392.0)
    tn = np.arange(int(round(0.18 * sr)), dtype=np.float64) / sr
    k = 0
    while True:
        s = int(round(k * s16))
        if s >= n:
            break
        f = notes[k % len(notes)]
        pl = np.exp(-tn / 0.06) * sum(np.sin(2.0 * math.pi * h * f * tn) / h for h in range(1, 7))
        e = min(n, s + len(pl))
        arp[s:e] += 0.25 * pl[:e - s]
        k += 1
    _, acf_arp, crest_arp, width_arp, lf_arp = _probe_bpm_window(arp, sr=sr)
    assert acf_arp >= _PULSE_ACF_MIN and lf_arp >= _KICK_BAND_ENERGY_MIN
    assert crest_arp < _KICK_CREST_MIN or width_arp > _KICK_PULSE_WIDTH_MAX
    _, conf_arp = estimate_bpm_with_confidence(arp, sr=sr)
    assert conf_arp < 0.25

    # 2. Solo percussive treble piano chords on a strict 125 BPM grid: passes ACF, crest, AND width via filter
    # leakage, and is rejected ONLY by the 30-160 Hz energy share gate (`lo_frac < _KICK_BAND_ENERGY_MIN`).
    piano = np.zeros(n, dtype=np.float64)
    spb = 60.0 * sr / 125.0
    tp = np.arange(int(round(0.9 * sr)), dtype=np.float64) / sr
    chords = ((261.6, 329.6, 392.0), (293.7, 349.2, 440.0), (246.9, 293.7, 392.0), (261.6, 329.6, 440.0))
    b = 0
    while True:
        s = int(round(b * spb))
        if s >= n:
            break
        env = np.minimum(1.0, tp / 0.008) * np.exp(-tp / 0.35)
        ch = sum(np.sin(2.0 * math.pi * f * tp) + 0.35 * np.sin(4.0 * math.pi * f * tp) for f in chords[(b // 4) % 4])
        e = min(n, s + len(tp))
        piano[s:e] += 0.18 * (env * ch)[:e - s]
        b += 1
    _, acf_p, crest_p, width_p, lf_p = _probe_bpm_window(piano, sr=sr)
    assert acf_p >= _PULSE_ACF_MIN and crest_p >= _KICK_CREST_MIN and width_p <= _KICK_PULSE_WIDTH_MAX
    assert lf_p < _KICK_BAND_ENERGY_MIN
    _, conf_piano = estimate_bpm_with_confidence(piano, sr=sr)
    assert conf_piano < 0.25


def test_f5_bpm_slow_swelling_synthapella_and_isolated_drum_section_are_unconfident():
    """Verify each impulse gate in isolation via `_bpm_window_pulse`: broad synth swell fails ONLY width,
    diffuse low rumble fails ONLY crest, and brief isolated drum section fails ONLY coverage ramp."""
    from scipy.signal import butter, sosfilt
    from dropcheck.core.beatgrid import (
        _KICK_BAND_ENERGY_MIN,
        _KICK_CREST_MIN,
        _KICK_PULSE_WIDTH_MAX,
        _PULSE_ACF_MIN,
        estimate_bpm_with_confidence,
    )

    sr = 24000
    dur_s = 24.0
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    bpm = 121.0
    spb = 60.0 * sr / bpm
    tn = np.arange(int(round(0.05 * sr)), dtype=np.float64) / sr

    # 1. Broad synthapella rise (35% of beat ramp -> passes lo_frac, ACF, AND crest, fails ONLY width <= 0.20)
    ph = (t * bpm / 60.0) % 1.0
    env_wide = np.where(ph < 0.35, ph / 0.35, np.exp(-(ph - 0.35) / 0.15))
    swell = 0.50 * env_wide * np.sin(2.0 * math.pi * 65.4 * t)
    for bi in range(int(dur_s * bpm / 60.0)):
        s = int(round(bi * spb))
        e = min(n, s + len(tn))
        swell[s:e] += 0.20 * np.exp(-tn[:e - s] / 0.01) * np.sin(2.0 * math.pi * 3000.0 * tn[:e - s])
    _, acf_s, crest_s, width_s, lf_s = _probe_bpm_window(swell, sr=sr)
    assert acf_s >= _PULSE_ACF_MIN and lf_s >= _KICK_BAND_ENERGY_MIN and crest_s >= _KICK_CREST_MIN
    assert width_s > _KICK_PULSE_WIDTH_MAX
    _, conf_swell = estimate_bpm_with_confidence(swell, sr=sr)
    assert conf_swell < 0.25

    # 2. Diffuse 40-130 Hz rumble + faint beat tap + click -> passes lo_frac, ACF, AND width, fails ONLY crest >= 2.5
    rng = np.random.default_rng(11)
    rumble = 0.35 * sosfilt(butter(4, [40.0, 130.0], btype="bandpass", fs=sr, output="sos"), rng.standard_normal(n))
    for bi in range(int(dur_s * bpm / 60.0)):
        s = int(round(bi * spb))
        e = min(n, s + len(tn))
        rumble[s:e] += 0.20 * np.exp(-tn[:e - s] / 0.01) * np.sin(2.0 * math.pi * 3000.0 * tn[:e - s])
        tk = np.arange(min(int(0.06 * sr), n - s), dtype=np.float64) / sr
        rumble[s:s + len(tk)] += 0.055 * np.exp(-tk / 0.02) * np.sin(2.0 * math.pi * 70.0 * tk)
    _, acf_r, crest_r, width_r, lf_r = _probe_bpm_window(rumble, sr=sr)
    assert acf_r >= _PULSE_ACF_MIN and lf_r >= _KICK_BAND_ENERGY_MIN and width_r <= _KICK_PULSE_WIDTH_MAX
    assert crest_r < _KICK_CREST_MIN
    _, conf_rumble = estimate_bpm_with_confidence(rumble, sr=sr)
    assert conf_rumble < 0.25

    # 3. Isolated 30 s drum section inside a 5.5 min beatless piece (< 20% pulse coverage -> unconfident)
    isolated = np.concatenate([
        _bpm_pad(150.0, sr=sr, amp=0.45, seed=4),
        _bpm_kb_groove(30.0, bpm=116.0, sr=sr, amp=0.35),
        _bpm_pad(150.0, sr=sr, amp=0.45, seed=5),
    ])
    _, conf_iso = estimate_bpm_with_confidence(isolated, sr=sr)
    assert conf_iso < 0.25


def test_f5_bpm_clickless_sub_kick_short_drop_stays_confident():
    """A short 4/4 clickless pure-sub kick + bass drop must still pass the kick-band gate cleanly."""
    from dropcheck.core.beatgrid import estimate_bpm_with_confidence

    sr = 24000
    sig = _bpm_kb_groove(16.0, bpm=140.0, sr=sr, amp=0.4, click=False)
    bpm, conf = estimate_bpm_with_confidence(sig, sr=sr)
    assert bpm is not None and abs(bpm - 140.0) <= 0.25
    assert conf >= 0.50


@pytest.mark.parametrize("true_bpm", [138.0, 142.0, 145.0])
@pytest.mark.parametrize("bass_amp", [0.4, 0.7, 1.0])
def test_f5_bpm_rolling16_psytrance_full_level_bass_locks_confidently(true_bpm: float, bass_amp: float):
    """Rolling-16th psytrance kick + full-level bass (`synth_kb_pair`) must lock accurately with high confidence."""
    from _synth import synth_kb_pair
    from dropcheck.core.beatgrid import estimate_bpm_with_confidence

    k, b = synth_kb_pair(bpm=true_bpm, n_beats=24, f0_hz=49.0, sr=SR, style="rolling_16th", bass_amp=bass_amp)
    bpm, conf = estimate_bpm_with_confidence(k + b, sr=SR)
    assert bpm is not None and abs(bpm - true_bpm) <= 0.25
    assert conf >= 0.50


def test_f5_bpm_extreme_bounds_short_clip_and_dc_offset_guards():
    """Short clips with out-of-range BPM bounds return (None, 0.0) without crashing; invalid bounds raise ValueError;
    DC offset neither breaks kick-band energy share nor marks constant DC active."""
    from dropcheck.core.beatgrid import estimate_bpm_with_confidence

    sr = 24000
    # 3.1 s clip with min_bpm=10..15 (beat period 4..6 s > clip length -> lag1 >= len(acf)) must not crash
    short = _bpm_kb_groove(3.1, bpm=125.0, sr=sr, amp=0.4)
    assert estimate_bpm_with_confidence(short, sr=sr, min_bpm=10.0, max_bpm=15.0) == (None, 0.0)

    # Invalid BPM ranges fail loudly with ValueError
    for lo_b, hi_b in ((0.0, 120.0), (-10.0, 120.0), (140.0, 120.0), (float("nan"), 120.0)):
        with pytest.raises(ValueError, match="Invalid BPM range"):
            estimate_bpm_with_confidence(short, sr=sr, min_bpm=lo_b, max_bpm=hi_b)

    # Pure constant DC is not active audio -> (None, 0.0)
    assert estimate_bpm_with_confidence(np.full(sr * 10, 0.35, dtype=np.float64), sr=sr) == (None, 0.0)

    # Step DC offset (groove at 0 DC + 60 s silent tail at +0.50 DC) cannot be cancelled by global mean subtraction:
    # per-window DC-removed AC variance (`np.var`) keeps the groove's `lo_frac` intact and skips the silent DC tail.
    groove = _bpm_kb_groove(24.0, bpm=125.0, sr=sr, amp=0.10)
    dc_tail = np.full(sr * 60, 0.50, dtype=np.float64)
    bpm, conf = estimate_bpm_with_confidence(np.concatenate([groove, dc_tail]), sr=sr)
    assert bpm is not None and abs(bpm - 125.0) <= 0.25
    assert conf >= 0.50

    # A 1 s tail sliver past the last 12 s stride (37 s total) must not append a duplicate nearly-identical tail window.
    from dropcheck.core import beatgrid as _bg

    calls = 0
    orig_pulse = _bg._bpm_window_pulse

    def _counting_pulse(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_pulse(*args, **kwargs)

    _bg._bpm_window_pulse = _counting_pulse
    try:
        estimate_bpm_with_confidence(_bpm_kb_groove(37.0, bpm=125.0, sr=sr, amp=0.35), sr=sr)
    finally:
        _bg._bpm_window_pulse = orig_pulse
    assert calls == 2
