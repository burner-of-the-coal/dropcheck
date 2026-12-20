"""Truth tests for pure-linear Blind A/B studio, drop-window anchoring, DNA mining, and bounce diff."""

from __future__ import annotations

import math

import numpy as np

from dropcheck.core.blind_ab import (
    create_blind_session,
    linear_match_lufs,
    reveal_blind_session,
)
from dropcheck.core.diff import diff_audits
from dropcheck.core.io import bs1770_lufs, write_pcm24_wav

SR = 48000


def test_linear_match_lufs_is_strictly_linear_and_drop_anchored():
    # Quiet 2s break + loud 2s drop
    t = np.arange(4 * SR, dtype=np.float64) / SR
    sig = np.sin(2.0 * math.pi * 100.0 * t)
    env = np.where(t < 2.0, 0.05, 0.50)
    x = np.column_stack([sig * env, sig * env])

    drop_sl = slice(2 * SR, 4 * SR)
    y, lufs_in, gain_db, _ = linear_match_lufs(x, target_lufs=-11.50, sr=SR, anchor_slice=drop_sl)
    # Drop hits exact -11.50 LUFS
    assert abs(bs1770_lufs(y[drop_sl], sr=SR) - (-11.50)) < 0.05
    # Waveform is strictly linearly scaled (zero limiting/compression distortion!)
    expected = x * (10.0 ** (gain_db / 20.0))
    assert np.allclose(y, expected, atol=1e-4)
    # Break-to-drop ratio stays identically preserved (20 dB)
    ratio_before = float(np.sqrt(np.mean(x[drop_sl] ** 2)) / np.sqrt(np.mean(x[:2 * SR] ** 2)))
    ratio_after = float(np.sqrt(np.mean(y[drop_sl] ** 2)) / np.sqrt(np.mean(y[:2 * SR] ** 2)))
    assert abs(ratio_before - ratio_after) < 1e-6


def test_blind_ab_session_roundtrip_and_dna_mining(tmp_path):
    # Create two punchy ("winner") tracks and two muddy/weak-kick ("veto") tracks at different raw levels
    def _make_track(kick_amp: float, bass_amp: float, scale: float) -> np.ndarray:
        bpm = 142.0
        spb = 60.0 * SR / bpm
        n = int(round(16 * spb))
        y = np.zeros(n, dtype=np.float64)
        for bi in range(16):
            s0 = int(round(bi * spb))
            spb_i = int(round(spb))
            t = np.arange(spb_i, dtype=np.float64) / SR
            click = 0.5 * np.exp(-t / 0.0018) * np.sin(2 * math.pi * 3500 * t)
            k = click + kick_amp * np.where(t < 0.08, np.exp(-t / 0.04), 0.0) * np.sin(2 * math.pi * 65 * t)
            b = bass_amp * np.where(t >= 0.5 * spb / SR, 1.0, 0.0) * np.sin(2 * math.pi * 55 * t)
            e = min(n, s0 + spb_i)
            y[s0:e] += (k + b)[:e - s0] * scale
        return np.column_stack([y, y])

    p1 = tmp_path / "punchy_1.wav"
    p2 = tmp_path / "punchy_2.wav"
    p3 = tmp_path / "weak_1.wav"
    p4 = tmp_path / "weak_2.wav"
    write_pcm24_wav(p1, _make_track(0.80, 0.25, 0.8), sr=SR)
    write_pcm24_wav(p2, _make_track(0.75, 0.25, 0.4), sr=SR)
    write_pcm24_wav(p3, _make_track(0.25, 0.60, 0.9), sr=SR)
    write_pcm24_wav(p4, _make_track(0.25, 0.55, 0.5), sr=SR)

    sess_dir = tmp_path / "blind_out"
    res = create_blind_session(
        [("punchy_1", p1, 142.0), ("punchy_2", p2, 142.0), ("weak_1", p3, 142.0), ("weak_2", p4, 142.0)],
        out_dir=sess_dir, mode="linear115", clip_bars=4, seed=123, sr=SR,
    )
    assert res["n_clips"] == 4
    ts_text = (sess_dir / "SCAN_TIMESTAMPS.txt").read_text()
    # Zero spoiler names in blind timestamps file!
    assert "punchy_1" not in ts_text and "weak_1" not in ts_text

    # Simulate blind verdicts matching the punchy slots by reading sealed key only inside the test
    import json
    key = json.loads((sess_dir / ".spoiler_key.json").read_text())
    v_lines = ["slot\tverdict\tnotes"]
    for e in key["entries"]:
        v = "pass" if e["source_label"].startswith("punchy") else "veto"
        v_lines.append(f"{e['slot']}\t{v}\ttest")
    v_path = sess_dir / "verdicts.tsv"
    v_path.write_text("\n".join(v_lines) + "\n")

    rev = reveal_blind_session(sess_dir, verdicts_path=v_path)
    dna = rev["acoustic_dna_diff"]
    assert dna["n_liked"] == 2 and dna["n_vetoed"] == 2
    # Blind winners had significantly stronger kick-over-bass punch (K0/B23)!
    assert dna["scalar_deltas"]["k0_over_b23_db"]["liked_minus_vetoed"] > 4.0
    # Plain-English DNA labels exist for UI display
    assert len(dna["plain_deltas"]) >= 4
    assert any("Kick Punch" in p["label"] for p in dna["plain_deltas"])


def test_blind_ab_per_track_auto_bpm(tmp_path):
    def _pulse(bpm: float) -> np.ndarray:
        spb = 60.0 * SR / bpm
        n = int(round(20 * spb))
        y = np.zeros(n, dtype=np.float64)
        for bi in range(20):
            s0 = int(round(bi * spb))
            spb_i = int(round(spb))
            t = np.arange(spb_i, dtype=np.float64) / SR
            k = 0.5 * np.exp(-t / 0.002) * np.sin(2 * math.pi * 3500 * t) + 0.55 * np.where(t < 0.08, np.exp(-t / 0.04), 0.0) * np.sin(2 * math.pi * 60 * t)
            e = min(n, s0 + spb_i)
            y[s0:e] += k[:e - s0]
        return np.column_stack([y, y])

    p128 = tmp_path / "house_128.wav"
    p142 = tmp_path / "psy_142.wav"
    write_pcm24_wav(p128, _pulse(128.0), sr=SR)
    write_pcm24_wav(p142, _pulse(142.0), sr=SR)
    out = tmp_path / "multi_bpm_ab"
    create_blind_session([("house_128", p128, None), ("psy_142", p142, None)], out_dir=out, clip_bars=4, seed=9, sr=SR)
    rev = reveal_blind_session(out)
    by_name = {r["source_label"]: r["bpm"] for r in rev["revealed"]}
    assert abs(by_name["house_128"] - 128.0) <= 0.6
    assert abs(by_name["psy_142"] - 142.0) <= 0.6


def test_linear115_headroom_safe_no_hard_clipping(tmp_path):
    # Dynamic spiky premaster (PLR > 16 dB) + dense master: linear115 must trim BOTH uniformly, zero clipping!
    n = 4 * SR
    t = np.arange(n, dtype=np.float64) / SR
    spiky = 0.04 * np.sin(2.0 * math.pi * 100.0 * t)
    for idx in range(SR // 2, n - SR // 2, SR // 2):
        spiky[idx:idx + 60] += 0.45 * np.hanning(60)
    dense = 0.25 * np.sin(2.0 * math.pi * 100.0 * t)

    p_dyn = tmp_path / "dynamic_premaster.wav"
    p_mst = tmp_path / "dense_master.wav"
    write_pcm24_wav(p_dyn, np.column_stack([spiky, spiky]), sr=SR)
    write_pcm24_wav(p_mst, np.column_stack([dense, dense]), sr=SR)

    out = tmp_path / "headroom_ab"
    res = create_blind_session(
        [("dyn", p_dyn, 128.0), ("mst", p_mst, 128.0)],
        out_dir=out, mode="linear115", clip_bars=2, seed=4, sr=SR, write_scan_wav=False,
    )
    assert res["headroom_trim_db"] < -1.0
    assert res["scan_wav"] is None
    # Verify actual written WAVs never clip and share identical loudness!
    from dropcheck.core.io import load_audio
    wavs = sorted(out.glob("0*_*.wav"))
    assert len(wavs) == 2
    lufs_vals = []
    for w in wavs:
        arr = load_audio(w, sr=SR)
        assert float(np.max(np.abs(arr))) <= 0.99  # zero hard clipping!
        lufs_vals.append(bs1770_lufs(arr, sr=SR))
    assert abs(lufs_vals[0] - lufs_vals[1]) < 0.25


def test_diff_audits_detects_improvements_and_regressions():
    old = {
        "phase": {"handoff_phase_deg": 42.0, "handoff_cancel_80ms_db": -0.8, "sub_stereo": {"side_to_mid_db": -38.0}},
        "stems": {"all_music_sub_leak_db": -35.0},
        "limiter_gr": {"peak_gr_db": 2.2, "rms_gr_db": 0.3},
        "master_ebur128": {"lufs": -7.1, "true_peak_db": -0.5, "plr_db": 6.6},
        "seams": {"n_flagged": 2},
    }
    new = {
        "phase": {"handoff_phase_deg": 3.0, "handoff_cancel_80ms_db": +0.5, "sub_stereo": {"side_to_mid_db": -48.0}},
        "stems": {"all_music_sub_leak_db": -52.0},
        "limiter_gr": {"peak_gr_db": 4.1, "rms_gr_db": 0.9},  # REGRESSED!
        "master_ebur128": {"lufs": -7.0, "true_peak_db": -0.5, "plr_db": 6.5},
        "seams": {"n_flagged": 0},
    }
    d = diff_audits(old, new)
    by_name = {c["metric"]: c["status"] for c in d["changes"]}
    assert by_name["Handoff phase"] == "IMPROVED"
    assert by_name["All-music sub leak"] == "IMPROVED"
    assert by_name["Boundary seams flagged"] == "IMPROVED"
    assert by_name["Master Peak GR"] == "REGRESSED"
    assert by_name["Master RMS GR"] == "REGRESSED"
    assert d["has_regressions"] is True
