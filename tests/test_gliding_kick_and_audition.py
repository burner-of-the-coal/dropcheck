"""Closed-form & planted-fault truth tests for Gliding Kick Tail Detection and Tab 3 Multi-Fix Audition."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.signal import butter, sosfiltfilt, sosfreqz

from dropcheck.core.io import load_audio, write_pcm24_wav
from dropcheck.core.phase import (
    GLIDING_KICK_TAIL_HZ_PER_100MS,
    analyze_kb_phase,
    apply_allpass_phase_rotation,
    design_allpass_phase_rotator,
    measure_kick_tail_glide,
    render_kb_audition_buffers,
)
from dropcheck.core.prescriptions import generate_prescriptions
from dropcheck.web.app import create_app

SR = 48000
STATIC_DIR = Path(__file__).resolve().parent.parent / "src" / "dropcheck" / "web" / "static"


def _synth_kick_bass_custom(
    f_kick_fn,
    *,
    bpm: float = 142.0,
    n_beats: int = 12,
    f0_bass: float = 49.0,
    bass_phase_deg: float = 0.0,
    kick_h2: float = 0.0,
    kick_h3: float = 0.0,
    kick_tail_amp: float = 0.55,
    kick_decay_s: float = 0.09,
    rand_kick_phase: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize deterministic 4-on-the-floor kick + rolling-16th bass with arbitrary kick pitch trajectory."""
    spb = 60.0 * SR / bpm
    spb_i = int(round(spb))
    q = int(round(spb / 4.0))
    tq = q / float(SR)
    n = int(round((n_beats + 1) * spb))
    k = np.zeros(n, dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(1234)
    phi_b = math.radians(bass_phase_deg)

    for bi in range(n_beats):
        s0 = int(round(bi * spb))
        t = np.arange(spb_i, dtype=np.float64) / SR
        f_inst = f_kick_fn(t, tq)
        ph0 = float(rng.uniform(0.0, 2.0 * math.pi)) if rand_kick_phase else 0.0
        ph_k = ph0 + 2.0 * math.pi * np.cumsum(f_inst) / SR
        click = 0.6 * np.exp(-t / 0.0015) * np.sin(2.0 * math.pi * 3500.0 * t)
        env_k = np.where(t < 0.25, np.exp(-np.maximum(0.0, t - 0.08) / kick_decay_s), 0.0)
        body = kick_tail_amp * env_k * (
            np.cos(ph_k) + kick_h2 * np.cos(2.0 * ph_k + 0.7) + kick_h3 * np.cos(3.0 * ph_k + 1.3)
        )

        env_b = np.zeros(spb_i, dtype=np.float64)
        ramp = min(int(0.006 * SR), (spb_i - q) // 4)
        env_b[q:] = 1.0
        env_b[q:q + ramp] = np.linspace(0.0, 1.0, ramp)
        env_b[-ramp:] = np.linspace(1.0, 0.0, ramp)
        b_beat = 0.45 * env_b * np.cos(2.0 * math.pi * f0_bass * t + phi_b)

        e = min(n, s0 + spb_i)
        k[s0:e] += (click + body)[: e - s0]
        b[s0:e] += b_beat[: e - s0]

    return np.column_stack([k, k]), np.column_stack([b, b])


# --------------------------------------------------------------------------------------
# 1. Gliding Kick Tail Detection Truth Tests
# --------------------------------------------------------------------------------------


def test_flat_kick_tail_reports_not_gliding_and_near_zero_slope():
    # Pure steady 49 Hz kick tail
    k, b = _synth_kick_bass_custom(lambda t, _tq: np.full_like(t, 49.0))
    d = analyze_kb_phase(k, b, bpm=142.0, sr=SR, f0_hz=49.0, track_per_beat_f0=False)
    assert d.gliding_kick_tail is False
    assert d.kick_glide_hz_per_100ms is not None
    assert abs(d.kick_glide_hz_per_100ms) < 1.0

    # Early attack chirp already settled onto 49 Hz before handoff
    k_c, b_c = _synth_kick_bass_custom(lambda t, _tq: 49.0 + 220.0 * np.exp(-t / 0.018))
    d_c = analyze_kb_phase(k_c, b_c, bpm=142.0, sr=SR, f0_hz=49.0, track_per_beat_f0=False)
    assert d_c.gliding_kick_tail is False
    assert d_c.kick_glide_hz_per_100ms is not None
    assert abs(d_c.kick_glide_hz_per_100ms) < 2.5

    # Steady 49 Hz kick with heavy H2/H3 harmonic distortion must NOT falsely trigger glide
    k_h, b_h = _synth_kick_bass_custom(lambda t, _tq: np.full_like(t, 49.0), kick_h2=0.6, kick_h3=0.3)
    d_h = analyze_kb_phase(k_h, b_h, bpm=142.0, sr=SR, f0_hz=49.0, track_per_beat_f0=False)
    assert d_h.gliding_kick_tail is False
    assert d_h.kick_glide_hz_per_100ms is not None
    assert abs(d_h.kick_glide_hz_per_100ms) < 4.0

    # No gliding-tail prescription emitted for steady kicks
    prescs = generate_prescriptions({"phase": d.to_dict()})
    assert not any("Gliding Tail" in p["target"] for p in prescs)


@pytest.mark.parametrize(
    "f_start,f_end",
    [
        (70.0, 50.0),  # -20 Hz over 80 ms => -25.0 Hz / 100 ms (downward psytrance/techno glide)
        (75.0, 50.0),  # -25 Hz over 80 ms => -31.25 Hz / 100 ms
        (45.0, 70.0),  # +25 Hz over 80 ms => +31.25 Hz / 100 ms (upward sweep)
    ],
    ids=["down-20hz", "down-25hz", "up-25hz"],
)
def test_steeply_gliding_kick_tail_downward_and_upward_match_analytical_slope(f_start: float, f_end: float):
    expected_slope_100ms = (f_end - f_start) / 0.80  # Hz per 100 ms across 80 ms window
    k, b = _synth_kick_bass_custom(
        lambda t, tq: np.clip(f_start + (f_end - f_start) * (t - tq) / 0.080, 35.0, 125.0),
        f0_bass=50.0,
    )
    d = analyze_kb_phase(k, b, bpm=142.0, sr=SR, f0_hz=50.0, track_per_beat_f0=False)
    assert d.gliding_kick_tail is True
    assert d.kick_glide_hz_per_100ms is not None
    assert abs(d.kick_glide_hz_per_100ms) >= GLIDING_KICK_TAIL_HZ_PER_100MS
    assert abs(d.kick_glide_hz_per_100ms - expected_slope_100ms) < 2.5

    # Honest gliding-tail prescription emitted, advising 80 ms coherent sum + blind ear check
    prescs = generate_prescriptions({"phase": d.to_dict()})
    glide_rx = [p for p in prescs if "Gliding Tail" in p["target"]]
    assert len(glide_rx) == 1
    rx = glide_rx[0]
    assert rx["severity"] == "INFO"
    assert rx["category"] == "phase"
    combined_txt = (rx["title"] + " " + rx["measurement"] + " " + rx["action"] + " " + rx["plain_english"]).lower()
    assert "80 ms" in combined_txt
    assert "ear" in combined_txt
    assert "boundary" in combined_txt
    assert "sounds better" not in combined_txt


def test_gliding_kick_tail_resists_h2_distortion_and_random_beat_phase():
    # Downward -25 Hz / 80 ms (-31.25 Hz/100ms) with strong H2/H3 distortion and random beat start phase
    k, b = _synth_kick_bass_custom(
        lambda t, tq: np.clip(75.0 - 25.0 * (t - tq) / 0.080, 45.0, 120.0),
        f0_bass=50.0,
        kick_h2=0.45,
        kick_h3=0.20,
        rand_kick_phase=True,
    )
    d = analyze_kb_phase(k, b, bpm=142.0, sr=SR, f0_hz=50.0, track_per_beat_f0=False)
    assert d.gliding_kick_tail is True
    assert d.kick_glide_hz_per_100ms is not None
    assert abs(d.kick_glide_hz_per_100ms - (-31.25)) < 4.0


def test_gliding_kick_prescription_preserves_constructive_handoff_compatibility():
    # Constructive 80 ms sum (+0.85 dB) with large fixed boundary angle (-62 deg) AND gliding kick tail:
    # keeps existing constructive-handoff WARN intact AND emits honest gliding-tail INFO guidance.
    ph = {
        "beats_analyzed": 16,
        "handoff_phase_deg": 62.0,
        "handoff_phase_signed_deg": -62.0,
        "handoff_cancel_80ms_db": 0.85,
        "fix_nudge_ms": -3.51,
        "fix_shift_deg": 62.0,
        "primary_f0_hz": 49.0,
        "primary_note": "G1",
        "sub_stereo": {"side_to_mid_db": -120.0},
        "gliding_kick_tail": True,
        "kick_glide_hz_per_100ms": -28.4,
    }
    prescs = generate_prescriptions({"phase": ph})
    phase_rxs = [p for p in prescs if p["category"] == "phase"]
    warns = [p for p in phase_rxs if p["severity"] == "WARN"]
    infos = [p for p in phase_rxs if p["severity"] == "INFO"]
    assert len(warns) == 1
    assert "constructively" in warns[0]["plain_english"].lower()
    assert len(infos) == 1
    assert "-28.4 Hz / 100 ms" in infos[0]["measurement"]
    assert "+0.85 dB" in infos[0]["action"]
    assert "sounds better" not in (infos[0]["action"] + " " + infos[0]["plain_english"]).lower()


def test_low_energy_silent_and_noise_kick_tails_return_none_never_fabricated():
    bpm = 142.0
    spb = 60.0 * SR / bpm
    q = int(round(spb / 4.0))
    n_beats = 12
    n = int(round((n_beats + 1) * spb))
    bnds = [int(round(bi * spb)) + q for bi in range(n_beats)]

    # 1. Completely silent kick tail after 40 ms attack (gated kick)
    k, b = _synth_kick_bass_custom(lambda t, _tq: np.full_like(t, 49.0))
    k_gated = k.copy()
    for bi in range(n_beats):
        s0 = int(round(bi * spb))
        k_gated[s0 + int(0.040 * SR): min(len(k_gated), s0 + int(round(spb)))] = 0.0
    d_gated = analyze_kb_phase(k_gated, b, bpm=bpm, sr=SR, f0_hz=49.0)
    assert d_gated.gliding_kick_tail is False
    assert d_gated.kick_glide_hz_per_100ms is None

    # 2. Non-zero -50 dB decayed tail (below -40 dB gate)
    k_quiet = k.copy()
    for bi in range(n_beats):
        s0 = int(round(bi * spb))
        k_quiet[s0 + int(0.040 * SR): min(len(k_quiet), s0 + int(round(spb)))] *= 10.0 ** (-50.0 / 20.0)
    d_quiet = analyze_kb_phase(k_quiet, b, bpm=bpm, sr=SR, f0_hz=49.0)
    assert d_quiet.gliding_kick_tail is False
    assert d_quiet.kick_glide_hz_per_100ms is None

    # 3. Broadband white noise tail (no sub-band dominance)
    rng = np.random.default_rng(99)
    noise_wide = 0.25 * rng.standard_normal(n)
    assert measure_kick_tail_glide(noise_wide, bnds, sr=SR) is None

    # 4. Band-limited sub noise (25-130 Hz incoherent random noise)
    sos_bn = butter(4, [25.0, 130.0], btype="bandpass", fs=float(SR), output="sos")
    noise_band = sosfiltfilt(sos_bn, 0.25 * rng.standard_normal(n))
    assert measure_kick_tail_glide(noise_band, bnds, sr=SR) is None

    # 5. Tiny 10 ms tail blip followed by silence (insufficient time spread across 80 ms)
    k_blip = np.zeros(n, dtype=np.float64)
    spb_i = int(round(spb))
    for bi in range(n_beats):
        s0 = int(round(bi * spb))
        t = np.arange(spb_i, dtype=np.float64) / SR
        k_blip[s0:s0 + spb_i] = np.where(t < (q / SR + 0.010), 0.55 * np.cos(2.0 * math.pi * 55.0 * t), 0.0)
    assert measure_kick_tail_glide(k_blip, bnds, sr=SR) is None


# --------------------------------------------------------------------------------------
# 2. All-Pass Phase Rotation & Multi-Fix Audition Buffer Mathematical Proofs
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("shift_deg", [-179.5, -135.0, -90.0, -30.0, 0.0, 15.0, 45.0, 90.0, 135.0, 180.0])
def test_allpass_flat_unity_magnitude_and_exact_phase_at_f0(shift_deg: float):
    f0 = 49.0
    sos = design_allpass_phase_rotator(SR, f0, shift_deg)

    # Exact flat unity magnitude |H(f)| == 1.0 across full DC..Nyquist spectrum (zero EQ coloration)
    w_grid = np.linspace(0.0, math.pi, 8192)
    _, h = sosfreqz(sos, worN=w_grid)
    assert float(np.max(np.abs(np.abs(h) - 1.0))) < 1e-10

    # Exact analytical phase rotation at f0
    w0 = 2.0 * math.pi * f0 / SR
    _, h0 = sosfreqz(sos, worN=[w0])
    got_deg = math.degrees(np.angle(h0[0]))
    err_deg = abs(((got_deg - shift_deg + 180.0) % 360.0) - 180.0)
    assert err_deg < 1e-8

    # Time-domain steady-state verification on exact integer cycles of f0
    n_cycles = 40
    seg_len = int(round(n_cycles * SR / f0))
    total_len = seg_len * 3
    t = np.arange(total_len, dtype=np.float64) / SR
    x = np.cos(2.0 * math.pi * f0 * t)
    y = apply_allpass_phase_rotation(x, SR, f0, shift_deg, circular=True)
    # Periodic steady-state sine keeps exact unity amplitude & exact phase shift
    x_tail, y_tail, t_tail = x[-seg_len:], y[-seg_len:], t[-seg_len:]
    kern = np.exp(-2j * math.pi * f0 * t_tail)
    zx = np.sum(x_tail * kern)
    zy = np.sum(y_tail * kern)
    assert abs(abs(zy) / abs(zx) - 1.0) < 1e-4
    td_deg = math.degrees(np.angle(zy * np.conj(zx)))
    td_err = abs(((td_deg - shift_deg + 180.0) % 360.0) - 180.0)
    assert td_err < 0.05


def test_allpass_strict_linearity_zero_eq_coloration_and_invalid_input_guards():
    # 1. Strict linearity: T(a*x1 + b*x2) == a*T(x1) + b*T(x2)
    rng = np.random.default_rng(7)
    x1 = rng.standard_normal((SR, 2))
    x2 = rng.standard_normal((SR, 2))
    a_coef, b_coef = 2.35, -1.75
    for circ in (False, True):
        lhs = apply_allpass_phase_rotation(a_coef * x1 + b_coef * x2, SR, 55.0, -115.0, circular=circ)
        rhs = (
            a_coef * apply_allpass_phase_rotation(x1, SR, 55.0, -115.0, circular=circ)
            + b_coef * apply_allpass_phase_rotation(x2, SR, 55.0, -115.0, circular=circ)
        )
        assert float(np.max(np.abs(lhs - rhs))) < 1e-12

    # 2. Exact flat power spectrum (zero EQ coloration) on circular broadband noise
    x_noise = rng.standard_normal(SR)
    y_noise = apply_allpass_phase_rotation(x_noise, SR, 49.0, -120.0, circular=True)
    mag_x = np.abs(np.fft.rfft(x_noise))
    mag_y = np.abs(np.fft.rfft(y_noise))
    # Ignore tiny near-zero bins; across the entire spectrum |Y(k)| == |X(k)|
    sig_bins = mag_x > 1e-3 * float(np.max(mag_x))
    rel_mag_err = np.max(np.abs(mag_y[sig_bins] - mag_x[sig_bins]) / mag_x[sig_bins])
    assert float(rel_mag_err) < 1e-4

    # 3. Invalid parameters fail loudly (zero silent fallbacks)
    with pytest.raises(ValueError):
        design_allpass_phase_rotator(0, 49.0, -90.0)
    with pytest.raises(ValueError):
        design_allpass_phase_rotator(SR, 0.0, -90.0)
    with pytest.raises(ValueError):
        design_allpass_phase_rotator(SR, SR * 0.5, -90.0)
    with pytest.raises(ValueError):
        design_allpass_phase_rotator(SR, 49.0, float("nan"))


@pytest.mark.parametrize("planted_deg", [120.0, -120.0])
def test_allpass_locks_out_of_phase_kick_bass_and_audition_buffers_identical_gain(planted_deg: float):
    k, b = _synth_kick_bass_custom(
        lambda t, _tq: np.full_like(t, 49.0),
        bpm=140.0,
        n_beats=12,
        f0_bass=49.0,
        bass_phase_deg=planted_deg,
    )
    diag = analyze_kb_phase(k, b, bpm=140.0, sr=SR, f0_hz=49.0, track_per_beat_f0=False)
    assert diag.status == "FAIL"
    assert abs(diag.handoff_phase_signed_deg - planted_deg) < 2.0

    # All-pass phase rotation locks handoff back near 0 deg and restores constructive sum
    b_ap = apply_allpass_phase_rotation(b, SR, diag.primary_f0_hz, diag.fix_shift_deg, circular=False)
    diag_ap = analyze_kb_phase(k, b_ap, bpm=140.0, sr=SR, f0_hz=49.0, track_per_beat_f0=False)
    assert diag_ap.handoff_phase_deg < 3.0
    assert diag_ap.handoff_cancel_80ms_db > diag.handoff_cancel_80ms_db + 2.0
    assert diag_ap.status == "PASS"

    # Multi-fix audition buffer render checks:
    bufs = render_kb_audition_buffers(
        k, b, bpm=140.0, fix_nudge_ms=diag.fix_nudge_ms, fix_shift_deg=diag.fix_shift_deg, f0_hz=diag.primary_f0_hz, sr=SR
    )
    assert set(bufs.keys()) == {"original", "delay_nudge", "polarity_flip", "allpass", "kick", "bass"}
    lengths = {len(arr) for arr in bufs.values()}
    assert len(lengths) == 1

    # Shared linear scale: no buffer exceeds -1.5 dBFS target peak, and max peak hits target exactly
    target_pk = 10.0 ** (-1.5 / 20.0)
    peaks = [float(np.max(np.abs(arr))) for arr in bufs.values()]
    assert max(peaks) == pytest.approx(target_pk, rel=1e-6)
    assert all(p <= target_pk + 1e-9 for p in peaks)

    # Exact linear sum identity: original == kick + bass
    assert float(np.max(np.abs(bufs["original"] - (bufs["kick"] + bufs["bass"])))) < 1e-13

    # Exact -1.0 polarity flip identity: polarity_flip == kick - bass
    assert float(np.max(np.abs(bufs["polarity_flip"] - (bufs["kick"] - bufs["bass"])))) < 1e-13

    # Identical bass RMS across Original, Delay Nudge, Polarity Flip, and All-Pass (zero EQ / gain cheating!)
    # Check full loop (Parseval energy conservation of unity-magnitude periodic all-pass) and interior
    margin = int(round(0.002 * SR))
    bass_ref = bufs["bass"]
    bass_orig = bufs["original"] - bufs["kick"]
    bass_pol = bufs["polarity_flip"] - bufs["kick"]
    bass_ap = bufs["allpass"] - bufs["kick"]
    rms_ref = float(np.sqrt(np.mean(bass_ref ** 2)))
    assert float(np.sqrt(np.mean(bass_orig ** 2))) == pytest.approx(rms_ref, rel=1e-6)
    assert float(np.sqrt(np.mean(bass_pol ** 2))) == pytest.approx(rms_ref, rel=1e-6)
    # Full periodic all-pass preserves RMS energy to ~0.01 dB (only 0.5 ms edge-fade overlap differs)
    assert float(np.sqrt(np.mean(bass_ap ** 2))) == pytest.approx(rms_ref, rel=2e-3)
    assert float(np.sqrt(np.mean(bass_ap[margin:-margin] ** 2))) == pytest.approx(
        float(np.sqrt(np.mean(bass_ref[margin:-margin] ** 2))), rel=2e-3
    )

    # Both Delay Nudge and All-Pass restore low-end energy over the 120-deg cancelled Original
    e_orig = float(np.mean(bufs["original"] ** 2))
    e_delay = float(np.mean(bufs["delay_nudge"] ** 2))
    e_ap = float(np.mean(bufs["allpass"] ** 2))
    assert e_delay > e_orig * 1.10
    assert e_ap > e_orig * 1.10


# --------------------------------------------------------------------------------------
# 3. Web API Endpoint Tests (Tab 3 Multi-Fix Audition + Gliding Kick + Security Guard)
# --------------------------------------------------------------------------------------


def test_api_kb_multi_fix_audition_endpoints_and_guards(tmp_path: Path):
    # Plant a gliding kick tail (-25 Hz / 80 ms) + 120 deg offset bass
    k_g, b_g = _synth_kick_bass_custom(
        lambda t, tq: np.clip(75.0 - 25.0 * (t - tq) / 0.080, 45.0, 120.0),
        bpm=140.0,
        n_beats=12,
        f0_bass=50.0,
        bass_phase_deg=120.0,
    )
    p_kick = tmp_path / "01_kick.wav"
    p_bass = tmp_path / "02_bass.wav"
    write_pcm24_wav(p_kick, k_g, sr=SR)
    write_pcm24_wav(p_bass, b_g, sr=SR)

    app = create_app(workspace_dir=tmp_path / "ws")
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    # 1. Localhost security middleware remains strictly enforced on /api/kb
    assert client.post("/api/kb", headers={"host": "evil.example:8765"}).status_code == 403
    assert client.post("/api/kb", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/kb", headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert client.post("/api/kb", headers={"referer": "https://evil.example/page"}).status_code == 403

    # 2. Missing / invalid parameters explicitly rejected with HTTP 400
    assert client.post("/api/kb", data={"bpm": "140"}).status_code == 400
    assert client.post(
        "/api/kb",
        data={"kick_path": str(p_kick), "bass_path": str(p_bass), "bpm": "-120"},
    ).status_code == 400
    assert client.post(
        "/api/kb",
        data={"kick_path": str(p_kick), "bass_path": str(p_bass), "bpm": "140", "bass_style": "bogus_style"},
    ).status_code == 400
    assert client.post(
        "/api/kb",
        data={"kick_path": str(p_kick), "bass_path": str(p_bass), "bpm": "140", "handoff_frac": "2.5"},
    ).status_code == 400
    assert client.post(
        "/api/kb",
        data={"kick_path": str(p_kick), "bass_path": str(p_bass), "bpm": "140", "drop_bars": "0"},
    ).status_code == 400

    # 3. Full /api/kb request returns gliding kick telemetry + all 4 audition candidates + legacy tracks
    r = client.post(
        "/api/kb",
        data={"kick_path": str(p_kick), "bass_path": str(p_bass), "bpm": "140", "key": "50"},
    )
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["ear_check_required"] is True
    assert d["phase"]["gliding_kick_tail"] is True
    assert d["phase"]["kick_glide_hz_per_100ms"] is not None
    assert abs(d["phase"]["kick_glide_hz_per_100ms"] - (-31.25)) < 3.0
    assert any("Gliding Tail" in p["target"] for p in d["prescriptions"])

    prev = d["preview"]
    assert set(prev["tracks"].keys()) == {"original", "fixed", "kick", "bass"}
    assert set(prev["candidates"].keys()) == {"original", "delay_nudge", "polarity_flip", "allpass"}

    # Fetch and validate every audition WAV (all 4 candidates + legacy fixed + solos)
    wav_arrays: dict[str, np.ndarray] = {}
    for key_name, url in [
        ("original", prev["candidates"]["original"]["url"]),
        ("delay_nudge", prev["candidates"]["delay_nudge"]["url"]),
        ("polarity_flip", prev["candidates"]["polarity_flip"]["url"]),
        ("allpass", prev["candidates"]["allpass"]["url"]),
        ("fixed", prev["tracks"]["fixed"]),
        ("kick", prev["tracks"]["kick"]),
        ("bass", prev["tracks"]["bass"]),
    ]:
        rw = client.get(url)
        assert rw.status_code == 200, (key_name, rw.text)
        assert rw.content[:4] == b"RIFF"
        out_p = tmp_path / f"dl_{key_name}.wav"
        out_p.write_bytes(rw.content)
        wav_arrays[key_name] = load_audio(out_p, sr=SR)

    # Identical lengths across all served WAVs; fixed == delay_nudge; polarity_flip == kick - bass
    assert len({len(a) for a in wav_arrays.values()}) == 1
    assert float(np.max(np.abs(wav_arrays["fixed"] - wav_arrays["delay_nudge"]))) < 1e-6
    assert float(np.max(np.abs(wav_arrays["original"] - (wav_arrays["kick"] + wav_arrays["bass"])))) < 1e-5
    assert float(np.max(np.abs(wav_arrays["polarity_flip"] - (wav_arrays["kick"] - wav_arrays["bass"])))) < 1e-5

    # Invalid track name -> 400; unknown session -> 404; localhost guard on audio URL -> 403
    pid = prev["session_id"]
    assert client.get(f"/api/kb/{pid}/audio/eq_boost").status_code == 400
    assert client.get(f"/api/kb/{pid}/audio/..%2Fsecret").status_code in (400, 404)
    assert client.get("/api/kb/kbp_nonexistent/audio/original").status_code == 404
    assert client.get(
        f"/api/kb/{pid}/audio/allpass", headers={"host": "evil.example:8765"}
    ).status_code == 403

    # 4. Async job mode returns the exact same 4-candidate preview payload
    r_async = client.post(
        "/api/kb",
        data={"kick_path": str(p_kick), "bass_path": str(p_bass), "bpm": "140", "key": "50", "async_job": "true"},
    )
    assert r_async.status_code == 200, r_async.text
    jid = r_async.json()["job_id"]
    final_job = None
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        pj = client.get(f"/api/jobs/{jid}").json()
        if pj["status"] in ("done", "error", "cancelled"):
            final_job = pj
            break
        time.sleep(0.05)
    assert final_job is not None and final_job["status"] == "done"
    assert set(final_job["result"]["preview"]["candidates"].keys()) == {
        "original", "delay_nudge", "polarity_flip", "allpass"
    }


# --------------------------------------------------------------------------------------
# 4. Tab 3 UI Static & Tooltip Hygiene Tests
# --------------------------------------------------------------------------------------


def test_tab3_multi_fix_audition_ui_controls_tooltips_and_ear_check_stance(tmp_path: Path):
    app = create_app(workspace_dir=tmp_path / "ui_ws")
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    html = client.get("/").text
    js = client.get("/static/app.js").text
    css = client.get("/static/styles.css").text

    # All 4 audition candidate controls + solos present in Tab 3 HTML
    for attr in (
        'data-kb-track="original"',
        'data-kb-track="delay_nudge"',
        'data-kb-track="polarity_flip"',
        'data-kb-track="allpass"',
        'data-kb-track="kick"',
        'data-kb-track="bass"',
        'id="kb-aud-original"',
        'id="kb-aud-delay"',
        'id="kb-aud-polarity"',
        'id="kb-aud-allpass"',
        'id="kb-aud-stop"',
    ):
        assert attr in html, f"Missing Tab 3 audition control in index.html: {attr}"

    # All 4 candidates + gliding tail wired in app.js
    for token in (
        "delay_nudge",
        "polarity_flip",
        "allpass",
        "gliding_kick_tail",
        "kick_glide_hz_per_100ms",
        "Gliding Tail",
        "#kb-aud-delay",
        "#kb-aud-polarity",
        "#kb-aud-allpass",
    ):
        assert token in js, f"Missing expected Tab 3 token in app.js: {token!r}"

    # Custom #dc-tooltip popovers ONLY — ZERO native title="..." attributes anywhere in HTML or JS
    assert "dc-tooltip" in js
    assert "data-tip=" in html
    assert not re.search(r'\btitle="', html), 'Native title="..." found in index.html (must use data-tip)'
    assert not re.search(r'\btitle="', js), 'Native title="..." found in app.js (must use data-tip)'

    # Strictly ear_check_required stance: Tab 3 HTML & JS never claim any fix "sounds better"
    assert "sounds better" not in html.lower()
    tab3_js = js[js.index("TAB 3: KICK & BASS"):js.index("TAB 4: DEEP STEM AUDIT")]
    assert "sounds better" not in tab3_js.lower()
    assert "ear check" in html.lower()
    assert "ear check" in tab3_js.lower()

    # Zero silent fallback on Tab 3 audition audio load failure: surfaces warning in #kb-status
    assert "catch (_)" not in tab3_js
    assert "auditionLoadErr" in tab3_js
    assert "Live audition audio failed to load" in tab3_js
    assert '$("#kb-status").classList.add("err")' in tab3_js

    # Dark-theme CSS styles for all 4 candidates + gliding badge
    for cls in (".candidate-delay.active", ".candidate-polarity.active", ".candidate-allpass.active", ".badge.gliding"):
        assert cls in css, f"Missing CSS rule {cls!r} in styles.css"

    # Studio JS syntax verification via Node
    if shutil.which("node"):
        chk = subprocess.run(
            ["node", "--check", str(STATIC_DIR / "app.js")],
            capture_output=True,
            text=True,
        )
        assert chk.returncode == 0, f"node --check failed:\n{chk.stderr}"
