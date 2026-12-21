"""Truth and planted-fault tests for lag-aligned limiter GR, seams, exits, RT60, and DistroKid release QC."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from dropcheck.core import master_qc as mqc
from dropcheck.core.beatgrid import bar_sample, tempo_grid_ms
from dropcheck.core.cancel import (
    CancelToken,
    JobCancelledError,
    _windows_pid_is_alive,
    bind_cancel_token,
    is_pid_alive,
)
from dropcheck.core.io import run_subprocess, write_pcm24_wav
from dropcheck.core.master_qc import (
    AAC_ENCODER_PREFERENCE,
    apply_codec_results,
    audit_predrop_vacuum,
    check_release_readiness,
    codec_tp_tier,
    detect_boundary_seams,
    detect_outro_abrupt_exit,
    detect_unfade_exits,
    measure_limiter_gr,
    measure_schroeder_rt60,
    parse_ffmpeg_audio_encoders,
    probe_streaming_encoders,
    run_streaming_codec_checks,
    select_streaming_encoders,
    true_peak_tier,
)
from dropcheck.core.prescriptions import generate_prescriptions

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
    assert r_ok["checks"]["vorbis_160k_no_clip"] is True
    assert r_ok["checks"]["opus_160k_no_clip"] is True
    labels_joined = " | ".join(g["label"] for g in r_ok["gate_details"])
    assert "AAC 256k" in labels_joined
    assert "Ogg Vorbis 160k" in labels_joined
    assert "Opus 160k" in labels_joined
    assert "Spotify Opus" not in labels_joined

    # 2. Hot square-clipped master peaking at -0.001 dBFS (True Peak 0.0 dBTP, no 0 dBFS samples): above the -1.0 dBTP
    #    headroom guideline but not over 0.0 dBTP -> honest WARN (not a red FAIL); mild lossy overshoot -> codec WARNs.
    #    Real > 0.0 dBTP inter-sample clipping FAILs: see test_true_peak_headroom_warn_vs_intersample_clip_fail.
    hot_sig = np.clip(2.0 * np.sin(2.0 * math.pi * 100.0 * t), -0.9999, 0.9999) * env
    p_hot = tmp_path / "hot_master.wav"
    write_pcm24_wav(p_hot, np.column_stack([hot_sig, hot_sig]), sr=SR)
    r_hot = check_release_readiness(p_hot, target="distrokid", sr=SR, check_codecs=True)
    hot_st = {g["id"]: g["status"] for g in r_hot["gate_details"]}
    assert -1.0 < r_hot["ebur128"]["true_peak_db"] <= 0.0
    assert hot_st["true_peak_within_ceiling"] == "warn"
    assert r_hot["checks"]["true_peak_within_ceiling"] is True
    hot_choices, hot_err = probe_streaming_encoders()
    assert hot_err is None
    for key in ("aac_256k", "vorbis_160k", "opus_160k"):
        tp_c = r_hot["codec_roundtrip_tp_dbtp"][key]
        if hot_choices[key] is not None:
            assert tp_c is not None, f"Expected real measurement for available encoder {hot_choices[key]}"
            assert hot_st[f"{key}_no_clip"] == codec_tp_tier(tp_c) and hot_st[f"{key}_no_clip"] != "fail"
        else:
            assert tp_c is None and hot_st[f"{key}_no_clip"] == "info"
    assert r_hot["passed"] is True
    # Human-readable gate details exist for every gate
    assert len(r_hot["gate_details"]) == len(r_hot["checks"])
    assert all("_" not in g["label"] for g in r_hot["gate_details"])

    # 3. Clean short loop (< 30s) without silent outro should NOT falsely fail clean_outro_tail!
    loop_sig = amp_ok * (0.7 * np.sin(2.0 * math.pi * 60.0 * t) + 0.3 * np.sin(2.0 * math.pi * 1000.0 * t))
    loop_sig[:480] *= np.linspace(0.0, 1.0, 480)
    loop_sig[-480:] *= np.linspace(1.0, 0.0, 480)
    p_loop = tmp_path / "short_drop_loop.wav"
    write_pcm24_wav(p_loop, np.column_stack([loop_sig, loop_sig]), sr=SR)
    r_loop = check_release_readiness(p_loop, target="distrokid", sr=SR, check_codecs=False)
    assert r_loop["outro_check_applicable"] is False
    assert r_loop["checks"]["clean_outro_tail"] is True
    assert r_loop["passed"] is True

    # 4. Club mode skips lossy AAC/Opus transcoding (Club WAVs are lossless!)
    r_club = check_release_readiness(p_ok, target="club", sr=SR, check_codecs=True)
    assert r_club["passed"] is True
    assert r_club["codecs_checked"] is False
    assert r_club["codec_roundtrip_tp_dbtp"]["aac_256k"] is None

    # 5. Real-world psybient calibration (e.g. Shpongle Falls): mono 60 Hz sub + stereo 130 Hz warm percussion + -44 dBFS ambient tail PASSES!
    n32 = 32 * SR
    t32 = np.arange(n32, dtype=np.float64) / SR
    body = np.ones(n32, dtype=np.float64)
    body[:480] = np.linspace(0.0, 1.0, 480)
    # Quiet -44 dBFS ambient tail for final 2.5 s (sub_m+perc RMS is ~-15 dBFS, so -29 dB gain -> ~-44 dBFS!)
    tail_amp = 10.0 ** (-29.0 / 20.0)
    body[int(29.0 * SR):int(29.5 * SR)] = np.linspace(1.0, tail_amp, int(0.5 * SR))
    body[int(29.5 * SR):] = tail_amp
    sub_m = 0.25 * np.sin(2.0 * math.pi * 60.0 * t32)
    perc_l = 0.06 * np.sin(2.0 * math.pi * 130.0 * t32)
    perc_r = 0.06 * np.cos(2.0 * math.pi * 130.0 * t32)
    psybient = np.column_stack([(sub_m + perc_l) * body, (sub_m + perc_r) * body])
    p_psy = tmp_path / "psybient_album.wav"
    write_pcm24_wav(p_psy, psybient, sr=SR)
    r_psy = check_release_readiness(p_psy, target="distrokid", sr=SR, check_codecs=False)
    assert r_psy["passed"] is True
    assert r_psy["checks"]["sub_mono_safe"] is True
    assert r_psy["checks"]["clean_outro_tail"] is True
    assert r_psy["outro_quiet_ambience"] is True

    # 6. Truly broken inverted 55 Hz stereo sub MUST still fail sub_mono_safe!
    bad_sub = 0.3 * np.sin(2.0 * math.pi * 55.0 * t) * env
    p_bad_sub = tmp_path / "inverted_sub.wav"
    write_pcm24_wav(p_bad_sub, np.column_stack([bad_sub, -bad_sub]), sr=SR)
    r_bad_sub = check_release_readiness(p_bad_sub, target="distrokid", sr=SR, check_codecs=False)
    assert r_bad_sub["checks"]["sub_mono_safe"] is False
    assert r_bad_sub["sub_mono_tier"] == "fail"
    assert r_bad_sub["passed"] is False


def test_sub_mono_safe_calibrated_tiers(tmp_path):
    n = 4 * SR
    t = np.arange(n, dtype=np.float64) / SR
    env = np.ones(n, dtype=np.float64)
    env[:480] = np.linspace(0.0, 1.0, 480)
    env[-480:] = np.linspace(1.0, 0.0, 480)

    # 1. Wide 24-bit remaster style: ~-0.38 dB mono loss (Side/Mid ~ -10.4 dB) -> PASS with 'warn' warmth tier
    mid = 0.35 * np.sin(2.0 * math.pi * 55.0 * t) * env
    side = (0.35 * (10.0 ** (-10.4 / 20.0))) * np.cos(2.0 * math.pi * 55.0 * t) * env
    p_warm = tmp_path / "warm_remaster.wav"
    write_pcm24_wav(p_warm, np.column_stack([mid + side, mid - side]), sr=SR)
    r_warm = check_release_readiness(p_warm, target="distrokid", sr=SR, check_codecs=False)
    assert r_warm["sub_mono_tier"] == "warn"
    assert r_warm["checks"]["sub_mono_safe"] is True
    assert r_warm["passed"] is True

    # 2. Sub-free ambient pad (2 kHz only, no 20-100 Hz energy) -> 'no_sub', PASS
    pad_l = 0.2 * np.sin(2.0 * math.pi * 2000.0 * t) * env
    pad_r = 0.2 * np.cos(2.0 * math.pi * 2000.0 * t) * env
    p_nosub = tmp_path / "ambient_nosub.wav"
    write_pcm24_wav(p_nosub, np.column_stack([pad_l, pad_r]), sr=SR)
    r_nosub = check_release_readiness(p_nosub, target="distrokid", sr=SR, check_codecs=False)
    assert r_nosub["sub_mono_tier"] == "no_sub"
    assert r_nosub["checks"]["sub_mono_safe"] is True

    # 3. Genuine mono-collapse danger: ~-1.6 dB mono loss (Side/Mid ~ -3.5 dB) -> FAIL
    side_bad = (0.35 * (10.0 ** (-3.5 / 20.0))) * np.cos(2.0 * math.pi * 55.0 * t) * env
    p_bad = tmp_path / "wide_cancel_sub.wav"
    write_pcm24_wav(p_bad, np.column_stack([mid + side_bad, mid - side_bad]), sr=SR)
    r_bad = check_release_readiness(p_bad, target="distrokid", sr=SR, check_codecs=False)
    assert r_bad["sub_mono_tier"] == "fail"
    assert r_bad["checks"]["sub_mono_safe"] is False
    assert r_bad["passed"] is False


def test_outro_abrupt_exit_detector_truth(tmp_path):
    # Full 32s tracks so outro check is active in streaming ('distrokid') mode
    n32 = 32 * SR
    t32 = np.arange(n32, dtype=np.float64) / SR
    base = 0.25 * np.sin(2.0 * math.pi * 220.0 * t32)  # ~ -15 dBFS RMS
    base[:480] *= np.linspace(0.0, 1.0, 480)

    # 1. Loud smooth reverb fade-out: last-2s RMS is ~-18 dBFS (> -28 dBFS!), smooth 120 ms cosine fade to 0 -> PASS!
    smooth = base.copy()
    fn = int(round(0.120 * SR))
    smooth[-fn:] *= 0.5 * (1.0 + np.cos(math.pi * np.linspace(0.0, 1.0, fn)))
    d_smooth = detect_outro_abrupt_exit(np.column_stack([smooth, smooth]), sr=SR)
    assert d_smooth["abrupt_exit"] is False
    p_smooth = tmp_path / "loud_smooth_fade.wav"
    write_pcm24_wav(p_smooth, np.column_stack([smooth, smooth]), sr=SR)
    r_smooth = check_release_readiness(p_smooth, target="distrokid", sr=SR, check_codecs=False)
    assert r_smooth["outro_last2s_rms_dbfs"] > -28.0  # would have false-failed under v0.3.1!
    assert r_smooth["checks"]["clean_outro_tail"] is True
    assert r_smooth["passed"] is True

    # 2. True hard cut at EOF (no fade-out at all!) -> FAIL!
    d_eof = detect_outro_abrupt_exit(np.column_stack([base, base]), sr=SR)
    assert d_eof["abrupt_exit"] is True
    assert d_eof["reason"] == "hard_cut_at_eof"
    p_eof = tmp_path / "hard_cut_eof.wav"
    write_pcm24_wav(p_eof, np.column_stack([base, base]), sr=SR)
    r_eof = check_release_readiness(p_eof, target="distrokid", sr=SR, check_codecs=False)
    assert r_eof["checks"]["clean_outro_tail"] is False
    assert r_eof["passed"] is False

    # 3. True internal hard cut leaving 500 ms of digital zeros -> FAIL!
    internal = base.copy()
    internal[-int(0.5 * SR):] = 0.0
    d_int = detect_outro_abrupt_exit(np.column_stack([internal, internal]), sr=SR)
    assert d_int["abrupt_exit"] is True
    assert d_int["reason"] == "hard_cut_before_silence"


def test_cancel_token_kills_running_subprocess():
    tok = CancelToken()
    exc_box: list[BaseException] = []

    def _worker() -> None:
        try:
            with bind_cancel_token(tok):
                run_subprocess([sys.executable, "-c", "import time; time.sleep(30)"], text=True, check=True)
        except BaseException as exc:
            exc_box.append(exc)

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    pids: list[int] = []
    for _ in range(100):
        pids = tok.active_pids()
        if pids:
            break
        time.sleep(0.02)
    assert len(pids) == 1
    pid = pids[0]
    assert is_pid_alive(pid) is True

    killed = tok.cancel()
    assert killed == 1
    th.join(timeout=2.0)
    assert not th.is_alive()
    assert len(exc_box) == 1 and isinstance(exc_box[0], JobCancelledError)
    deadline = time.monotonic() + 5.0
    while is_pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert is_pid_alive(pid) is False


def test_is_pid_alive_cross_platform_and_windows_kernel32():
    assert is_pid_alive(os.getpid()) is True
    assert is_pid_alive(0) is False
    assert is_pid_alive(-42) is False

    class _FakeKernel32:
        def __init__(
            self,
            *,
            open_results,
            wait_result=0,
            wait_err=0,
            exit_code=0,
            exit_ok=True,
            exit_err=0,
        ):
            self._open_iter = iter(open_results)
            self._wait_result = wait_result
            self._wait_err = wait_err
            self._exit_code = exit_code
            self._exit_ok = exit_ok
            self._exit_err = exit_err
            self._last_err = 0
            self.open_calls: list[tuple[int, bool, int]] = []
            self.wait_calls: list[tuple[int, int]] = []
            self.closed: list[int] = []

        def OpenProcess(self, access, inherit, pid):
            self.open_calls.append((access, inherit, pid))
            handle, err = next(self._open_iter)
            self._last_err = err
            return handle

        def WaitForSingleObject(self, handle, timeout_ms):
            self.wait_calls.append((handle, timeout_ms))
            if self._wait_result == 0xFFFFFFFF:
                self._last_err = self._wait_err
            return self._wait_result

        def GetExitCodeProcess(self, handle, out_ptr):
            if self._exit_ok:
                out_ptr._obj.value = self._exit_code
                return 1
            self._last_err = self._exit_err
            return 0

        def CloseHandle(self, handle):
            self.closed.append(handle)
            return 1

        def get_last_error(self):
            return self._last_err

    # 0. Out-of-range Windows DWORD PID returns False without calling OpenProcess
    k_unused = _FakeKernel32(open_results=[])
    assert _windows_pid_is_alive(0, kernel32=k_unused) is False
    assert _windows_pid_is_alive(0x1_0000_0000, kernel32=k_unused) is False
    assert k_unused.open_calls == []

    # 1. Running process (WAIT_TIMEOUT) -> alive, exact access/inherit/timeout checked, handle closed
    k_alive = _FakeKernel32(open_results=[(101, 0)], wait_result=0x00000102)
    assert _windows_pid_is_alive(1234, kernel32=k_alive) is True
    assert k_alive.open_calls == [(0x00100000, False, 1234)]
    assert k_alive.wait_calls == [(101, 0)]
    assert k_alive.closed == [101]

    # 2. Terminated-but-unclosed process (WAIT_OBJECT_0) -> dead, handle closed
    k_dead_handle = _FakeKernel32(open_results=[(102, 0)], wait_result=0x00000000)
    assert _windows_pid_is_alive(1234, kernel32=k_dead_handle) is False
    assert k_dead_handle.wait_calls == [(102, 0)]
    assert k_dead_handle.closed == [102]

    # 3. WAIT_FAILED (0xFFFFFFFF) must raise (no silent False) and still close handle
    k_wait_fail = _FakeKernel32(open_results=[(109, 0)], wait_result=0xFFFFFFFF, wait_err=6)
    with pytest.raises(OSError):
        _windows_pid_is_alive(1234, kernel32=k_wait_fail)
    assert k_wait_fail.closed == [109]

    # 4. Already reaped PID (ERROR_INVALID_PARAMETER = 87) -> dead
    k_reaped = _FakeKernel32(open_results=[(0, 87)])
    assert _windows_pid_is_alive(1234, kernel32=k_reaped) is False
    assert k_reaped.closed == []

    # 5. Unexpected OpenProcess error (non-5, non-87) must raise (no silent False)
    k_open_err = _FakeKernel32(open_results=[(0, 1450)])
    with pytest.raises(OSError):
        _windows_pid_is_alive(1234, kernel32=k_open_err)
    assert k_open_err.closed == []

    # 6. SYNCHRONIZE denied (5), fallback PROCESS_QUERY_LIMITED_INFORMATION returns STILL_ACTIVE (259) -> alive
    k_fallback_alive = _FakeKernel32(open_results=[(0, 5), (103, 0)], exit_code=259)
    assert _windows_pid_is_alive(1234, kernel32=k_fallback_alive) is True
    assert k_fallback_alive.open_calls == [(0x00100000, False, 1234), (0x1000, False, 1234)]
    assert k_fallback_alive.closed == [103]

    # 7. SYNCHRONIZE denied (5), fallback returns non-STILL_ACTIVE exit code -> dead
    k_fallback_dead = _FakeKernel32(open_results=[(0, 5), (104, 0)], exit_code=1)
    assert _windows_pid_is_alive(1234, kernel32=k_fallback_dead) is False
    assert k_fallback_dead.closed == [104]

    # 8. SYNCHRONIZE denied (5), GetExitCodeProcess fails (0) -> must raise (no silent True) and close handle
    k_exit_fail = _FakeKernel32(open_results=[(0, 5), (105, 0)], exit_ok=False, exit_err=5)
    with pytest.raises(OSError):
        _windows_pid_is_alive(1234, kernel32=k_exit_fail)
    assert k_exit_fail.closed == [105]

    # 9. Both SYNCHRONIZE and QUERY denied (5) -> process exists (higher privilege) -> alive
    k_access_denied = _FakeKernel32(open_results=[(0, 5), (0, 5)])
    assert _windows_pid_is_alive(1234, kernel32=k_access_denied) is True
    assert k_access_denied.closed == []

    # 10. SYNCHRONIZE denied (5), then exited before QUERY (87) -> dead
    k_raced_exit = _FakeKernel32(open_results=[(0, 5), (0, 87)])
    assert _windows_pid_is_alive(1234, kernel32=k_raced_exit) is False
    assert k_raced_exit.closed == []

    # 11. SYNCHRONIZE denied (5), then unexpected error on QUERY -> raises
    k_fallback_err = _FakeKernel32(open_results=[(0, 5), (0, 1450)])
    with pytest.raises(OSError):
        _windows_pid_is_alive(1234, kernel32=k_fallback_err)
    assert k_fallback_err.closed == []

    # 12. Injected kernel32 missing get_last_error fails loudly (no silent lambda: 0)
    with pytest.raises(AttributeError):
        _windows_pid_is_alive(1234, kernel32=object())


def test_missing_codec_encoder_reports_explicit_unavailable_info():
    base_rel = {
        "target": "distrokid",
        "checks": {
            "true_peak_within_ceiling": True,
            "zero_clipped_samples": True,
            "sub_mono_safe": True,
            "clean_outro_tail": True,
        },
        "gate_details": [],
    }
    merged = apply_codec_results(
        base_rel,
        {"aac_256k": -1.8, "vorbis_160k": None, "opus_160k": -1.7},
        pending_keys=set(),
        run_codecs=True,
    )
    by_id = {g["id"]: g for g in merged["gate_details"]}
    assert merged["codecs_pending"] is False
    assert merged["codecs_checked"] is True
    assert merged["passed"] is True
    assert by_id["aac_256k_no_clip"]["status"] == "pass"
    assert by_id["aac_256k_no_clip"]["applicable"] is True
    assert by_id["opus_160k_no_clip"]["status"] == "pass"
    assert by_id["opus_160k_no_clip"]["applicable"] is True
    assert by_id["vorbis_160k_no_clip"]["status"] == "info"
    assert by_id["vorbis_160k_no_clip"]["applicable"] is False
    assert "unavailable" in by_id["vorbis_160k_no_clip"]["detail"].lower()


# ======================================================================================
# v0.6.2 Finding #1: best-available AAC encoder (no native twoloop+TNS blowup), recorded
# v0.6.2 Finding #2: headroom-guideline WARN vs hard-defect FAIL tiers
# ======================================================================================

_ENC_HEADER = "Encoders:\n A..... = Audio\n ------\n"


def _enc_listing(*rows: str) -> dict[str, bool]:
    return parse_ffmpeg_audio_encoders(_ENC_HEADER + "".join(f" {r}\n" for r in rows))


def test_aac_encoder_preference_selection_is_explicit():
    fast = ("-aac_coder", "fast", "-aac_tns", "0")
    # macOS: Apple CoreAudio preferred over FDK and native
    sel = select_streaming_encoders(_enc_listing(
        "A....D aac   AAC", "A..... aac_at  aac (AudioToolbox)", "A....D libfdk_aac  FDK",
        "A....D libvorbis  v", "A....D libopus  o",
    ))
    assert sel == {"aac_256k": ("aac_at", ()), "vorbis_160k": ("libvorbis", ()), "opus_160k": ("libopus", ())}
    # FDK preferred over native
    assert select_streaming_encoders(_enc_listing("A....D aac  AAC", "A....D libfdk_aac  FDK"))["aac_256k"] == ("libfdk_aac", ())
    # Native only -> fast coder + TNS off (never the default twoloop+TNS)
    assert select_streaming_encoders(_enc_listing("A....D aac  AAC"))["aac_256k"] == ("aac", fast)
    # Experimental encoders are never selected (ffmpeg refuses them without -strict)
    assert select_streaming_encoders(_enc_listing("A..X.D aac_at  x", "A....D aac  AAC"))["aac_256k"] == ("aac", fast)
    none_sel = select_streaming_encoders(_enc_listing("A..X.D aac  AAC", "A..X.D vorbis  V", "A..X.D opus  O"))
    assert none_sel == {"aac_256k": None, "vorbis_160k": None, "opus_160k": None}
    assert [e for e, _a, _d in AAC_ENCODER_PREFERENCE] == ["aac_at", "libfdk_aac", "aac"]


def test_native_aac_roundtrip_command_uses_fast_coder_without_tns(monkeypatch, tmp_path):
    seen: list[list[str]] = []

    def _fake_run(cmd, **kw):
        seen.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 1, "", "boom")

    monkeypatch.setattr(mqc, "run_subprocess", _fake_run)
    src = tmp_path / "x.wav"
    src.write_bytes(b"")
    tp = mqc._codec_roundtrip_true_peak(src, "aac", "256k", "m4a", extra_args=("-aac_coder", "fast", "-aac_tns", "0"))
    assert tp is None  # failed encode -> None, reported explicitly by the gate builder
    cmd = seen[0]
    i = cmd.index("-c:a")
    assert cmd[i:i + 8] == ["-c:a", "aac", "-aac_coder", "fast", "-aac_tns", "0", "-b:a", "256k"]


def test_streaming_codec_checks_use_selected_encoders_and_report_missing(monkeypatch, tmp_path):
    calls: list[tuple] = []

    def _fake_rt(path, codec, bitrate, ext, ffmpeg_bin="ffmpeg", cancel_token=None, extra_args=()):
        calls.append((codec, bitrate, ext, tuple(extra_args)))
        return {"aac": -0.4, "libopus": 0.6}[codec]

    monkeypatch.setattr(mqc, "_codec_roundtrip_true_peak", _fake_rt)
    done: list[tuple[str, float | None]] = []
    res = run_streaming_codec_checks(
        tmp_path / "x.wav",
        encoders={"aac_256k": ("aac", ("-aac_coder", "fast", "-aac_tns", "0")), "vorbis_160k": None,
                  "opus_160k": ("libopus", ())},
        on_codec_done=lambda k, tp, _r: done.append((k, tp)),
    )
    assert res == {"aac_256k": -0.4, "vorbis_160k": None, "opus_160k": 0.6}
    assert sorted(calls) == [
        ("aac", "256k", "m4a", ("-aac_coder", "fast", "-aac_tns", "0")),
        ("libopus", "160k", "opus", ()),
    ]
    # The unavailable codec still fires its callback (progressive UI never hangs on it)
    assert sorted(done, key=lambda x: x[0]) == [("aac_256k", -0.4), ("opus_160k", 0.6), ("vorbis_160k", None)]


def test_encoder_probe_failure_is_explicit_not_silent(monkeypatch):
    monkeypatch.setattr(mqc, "run_subprocess", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 3, "", "bad"))
    choices, err = probe_streaming_encoders()
    assert choices == {"aac_256k": None, "vorbis_160k": None, "opus_160k": None}
    assert err is not None and "exited with code 3" in err
    rel = {"target": "distrokid", "checks": {}, "gate_details": [], "codec_encoders_used": dict(choices),
           "codec_encoder_probe_error": err}
    merged = apply_codec_results(rel, {}, pending_keys=set(), run_codecs=True)
    for g in merged["gate_details"]:
        assert g["status"] == "info" and g["applicable"] is False
        assert "unavailable" in g["detail"].lower() and "exited with code 3" in g["detail"]
    assert merged["codecs_checked"] is False


def test_true_peak_and_codec_tier_boundaries():
    # Streaming guideline -1.0 dBTP (+0.05 meter tolerance)
    assert true_peak_tier(-3.0, -1.0) == "pass"
    assert true_peak_tier(-1.0, -1.0) == "pass"
    assert true_peak_tier(-0.95, -1.0) == "pass"
    assert true_peak_tier(-0.9, -1.0) == "warn"
    assert true_peak_tier(-0.2, -1.0) == "warn"
    assert true_peak_tier(0.0, -1.0) == "warn"
    assert true_peak_tier(0.1, -1.0) == "fail"
    assert true_peak_tier(2.2, -1.0) == "fail"
    # Club guideline -0.5 dBTP
    assert true_peak_tier(-0.5, -0.5) == "pass"
    assert true_peak_tier(-0.3, -0.5) == "warn"
    assert true_peak_tier(0.05, -0.5) == "fail"
    # Codec round trip: <= 0 pass, (0, +1.5] warn, > +1.5 fail
    assert codec_tp_tier(-1.5) == "pass"
    assert codec_tp_tier(0.0) == "pass"
    assert codec_tp_tier(0.01) == "warn"
    assert codec_tp_tier(1.0) == "warn"
    assert codec_tp_tier(1.4) == "warn"  # worst clean -0.0..-0.3 dBTP commercial master in calibration sweep
    assert codec_tp_tier(1.5) == "warn"
    assert codec_tp_tier(1.51) == "fail"
    assert codec_tp_tier(7.5) == "fail"


def test_codec_gate_tiers_warn_does_not_fail_release_fail_does():
    base = {
        "target": "distrokid",
        "checks": {"true_peak_within_ceiling": True, "zero_clipped_samples": True,
                   "sub_mono_safe": True, "clean_outro_tail": True},
        "gate_details": [],
        "codec_encoders_used": {"aac_256k": "aac_at", "vorbis_160k": "libvorbis", "opus_160k": "libopus"},
    }
    m_warn = apply_codec_results(base, {"aac_256k": 0.4, "vorbis_160k": -0.3, "opus_160k": 1.5})
    st = {g["id"]: g["status"] for g in m_warn["gate_details"]}
    assert st == {"aac_256k_no_clip": "warn", "vorbis_160k_no_clip": "pass", "opus_160k_no_clip": "warn"}
    assert all(m_warn["checks"].values()) and m_warn["passed"] is True
    assert m_warn["codec_encoders_used"]["aac_256k"] == "aac_at"
    aac_gate = next(g for g in m_warn["gate_details"] if g["id"] == "aac_256k_no_clip")
    assert aac_gate["encoder"] == "aac_at" and "aac_at" in aac_gate["detail"] and aac_gate["passed"] is True

    m_fail = apply_codec_results(base, {"aac_256k": 1.6, "vorbis_160k": -0.3, "opus_160k": 0.2})
    st_f = {g["id"]: g["status"] for g in m_fail["gate_details"]}
    assert st_f["aac_256k_no_clip"] == "fail" and st_f["opus_160k_no_clip"] == "warn"
    assert m_fail["checks"]["aac_256k_no_clip"] is False and m_fail["checks"]["opus_160k_no_clip"] is True
    assert m_fail["passed"] is False

    # Encoder present but encode failed -> explicit info naming the encoder
    m_err = apply_codec_results(base, {"aac_256k": None, "vorbis_160k": -0.3, "opus_160k": -0.3})
    g_err = next(g for g in m_err["gate_details"] if g["id"] == "aac_256k_no_clip")
    assert g_err["status"] == "info" and "aac_at" in g_err["detail"] and "failed" in g_err["detail"]


def _fs4_isp_signal(sample_peak: float, dur_s: float = 3.0) -> np.ndarray:
    """fs/4 sine at +45 deg phase: every sample = +-A/sqrt(2), so True Peak = sample peak + 3.01 dB (closed form)."""
    n = int(dur_s * SR)
    a = sample_peak * math.sqrt(2.0)
    x = a * np.sin(0.5 * math.pi * np.arange(n) + 0.25 * math.pi)
    fade = int(0.05 * SR)
    x[:fade] *= np.linspace(0.0, 1.0, fade)
    x[-fade:] *= np.linspace(1.0, 0.0, fade)
    return np.column_stack([x, x])


def test_true_peak_headroom_warn_vs_intersample_clip_fail(tmp_path):
    # 1. Commercial-style master: 1 kHz + 60 Hz peaking ~ -0.3 dBTP, 0 clipped samples -> WARN, release still passes
    n = 3 * SR
    t = np.arange(n, dtype=np.float64) / SR
    sig = 0.6 * np.sin(2.0 * math.pi * 60.0 * t) + 0.4 * np.sin(2.0 * math.pi * 1000.0 * t)
    sig *= (10.0 ** (-0.3 / 20.0)) / float(np.max(np.abs(sig)))
    fade = int(0.05 * SR)
    sig[:fade] *= np.linspace(0.0, 1.0, fade)
    sig[-fade:] *= np.linspace(1.0, 0.0, fade)
    p_warn = tmp_path / "hot_but_clean.wav"
    write_pcm24_wav(p_warn, np.column_stack([sig, sig]), sr=SR)
    for target, lim in (("distrokid", -1.0), ("club", -0.5)):
        r = check_release_readiness(p_warn, target=target, sr=SR, check_codecs=False)
        assert lim < r["ebur128"]["true_peak_db"] <= 0.0
        assert r["clipped_samples"] == 0
        gate = {g["id"]: g for g in r["gate_details"]}["true_peak_within_ceiling"]
        assert r["true_peak_tier"] == "warn" and gate["status"] == "warn"
        assert gate["passed"] is True and r["checks"]["true_peak_within_ceiling"] is True
        assert "guideline" in gate["detail"] and "not clipping" in gate["detail"]
        assert r["core_passed"] is True and r["passed"] is True
        rxs = generate_prescriptions({"profile": target, "master_ebur128": r["ebur128"], "release_qc": r})
        tp_rx = [p for p in rxs if p["category"] == "true_peak"]
        assert len(tp_rx) == 1 and tp_rx[0]["severity"] == "WARN"

    # 2. Inter-sample clipping: fs/4 tone, samples at -1.0 dBFS -> True Peak ~ +2.0 dBTP -> FAIL + CRITICAL
    p_isp = tmp_path / "isp_over.wav"
    write_pcm24_wav(p_isp, _fs4_isp_signal(10.0 ** (-1.0 / 20.0)), sr=SR)
    r_isp = check_release_readiness(p_isp, target="distrokid", sr=SR, check_codecs=False)
    assert r_isp["clipped_samples"] == 0
    assert r_isp["ebur128"]["true_peak_db"] == pytest.approx(2.0, abs=0.3)
    gate_isp = {g["id"]: g for g in r_isp["gate_details"]}["true_peak_within_ceiling"]
    assert r_isp["true_peak_tier"] == "fail" and gate_isp["status"] == "fail"
    assert r_isp["checks"]["true_peak_within_ceiling"] is False
    assert r_isp["core_passed"] is False and r_isp["passed"] is False
    rxs_isp = generate_prescriptions({"profile": "distrokid", "master_ebur128": r_isp["ebur128"], "release_qc": r_isp})
    assert [p["severity"] for p in rxs_isp if p["category"] == "true_peak"] == ["CRITICAL"]

    # 3. Same fs/4 tone with samples at -4.0 dBFS -> True Peak ~ -1.0 dBTP -> PASS, no true_peak prescription
    p_ok = tmp_path / "isp_ok.wav"
    write_pcm24_wav(p_ok, _fs4_isp_signal(10.0 ** (-4.2 / 20.0)), sr=SR)
    r_ok = check_release_readiness(p_ok, target="distrokid", sr=SR, check_codecs=False)
    assert r_ok["true_peak_tier"] == "pass" and r_ok["passed"] is True
    assert not [p for p in generate_prescriptions({"profile": "distrokid", "master_ebur128": r_ok["ebur128"],
                                                    "release_qc": r_ok}) if p["category"] == "true_peak"]


def test_codec_prescription_severity_matches_gate_tier():
    def _rx(tps: dict) -> list[dict]:
        rel = {"codec_roundtrip_tp_dbtp": tps, "clipped_samples": 0,
               "codec_encoders_used": {"aac_256k": "aac_at", "vorbis_160k": "libvorbis", "opus_160k": "libopus"}}
        return [p for p in generate_prescriptions({"profile": "distrokid", "release_qc": rel})
                if p["category"] == "codec_clip"]

    assert _rx({"aac_256k": -0.5, "vorbis_160k": 0.0, "opus_160k": -0.1}) == []
    warn = _rx({"aac_256k": 0.4, "vorbis_160k": -0.2, "opus_160k": 1.4})
    assert [p["severity"] for p in warn] == ["WARN"]
    assert "aac_at" in warn[0]["measurement"] and "Opus" in warn[0]["measurement"]
    both = _rx({"aac_256k": 1.6, "vorbis_160k": 1.5, "opus_160k": -0.2})
    assert sorted(p["severity"] for p in both) == ["CRITICAL", "WARN"]
    crit = next(p for p in both if p["severity"] == "CRITICAL")
    assert "AAC" in crit["measurement"] and "Vorbis" not in crit["measurement"]
    # Club profile never prescribes codec fixes (lossless WAV)
    assert [p for p in generate_prescriptions({"profile": "club", "release_qc": {
        "codec_roundtrip_tp_dbtp": {"aac_256k": 3.0}}}) if p["category"] == "codec_clip"] == []


def test_release_records_codec_encoders_used(tmp_path):
    n = 3 * SR
    t = np.arange(n, dtype=np.float64) / SR
    sig = 10.0 ** (-3.0 / 20.0) * np.sin(2.0 * math.pi * 440.0 * t)
    fade = int(0.05 * SR)
    sig[:fade] *= np.linspace(0.0, 1.0, fade)
    sig[-fade:] *= np.linspace(1.0, 0.0, fade)
    p = tmp_path / "clean.wav"
    write_pcm24_wav(p, np.column_stack([sig, sig]), sr=SR)
    choices, err = probe_streaming_encoders()
    assert err is None
    r = check_release_readiness(p, target="distrokid", sr=SR, check_codecs=True)
    used = r["codec_encoders_used"]
    assert set(used) == {"aac_256k", "vorbis_160k", "opus_160k"}
    assert used == {k: (c[0] if c else None) for k, c in choices.items()}
    assert used["aac_256k"] in ("aac_at", "libfdk_aac", "aac")
    host = subprocess.run([mqc.require_ffmpeg("ffmpeg"), "-hide_banner", "-encoders"], capture_output=True, text=True)
    avail = parse_ffmpeg_audio_encoders(host.stdout)
    best = next((e for e, _a, _d in AAC_ENCODER_PREFERENCE if avail.get(e) is False), None)
    assert used["aac_256k"] == best  # e.g. macOS ffmpeg with AudioToolbox -> aac_at
    by_id = {g["id"]: g for g in r["gate_details"]}
    for key, enc in used.items():
        g = by_id[f"{key}_no_clip"]
        assert g["encoder"] == enc
        if enc is not None:
            assert r["codec_roundtrip_tp_dbtp"][key] is not None, f"Expected non-None TP for available encoder {enc}"
            assert enc in g["detail"] and g["status"] == "pass"
        else:
            assert r["codec_roundtrip_tp_dbtp"][key] is None and g["status"] == "info"
    # Club / --no-codecs never claim an encoder
    r_club = check_release_readiness(p, target="club", sr=SR, check_codecs=True)
    assert r_club["codec_encoders_used"] == {"aac_256k": None, "vorbis_160k": None, "opus_160k": None}
    r_skip = check_release_readiness(p, target="distrokid", sr=SR, check_codecs=False)
    assert all(g["detail"] == "Codec check skipped" for g in r_skip["gate_details"] if g["id"].endswith("_no_clip"))


def test_cli_release_renders_warn_tier_banner_table_and_markup_safe_filename(monkeypatch, tmp_path):
    from typer.testing import CliRunner
    from dropcheck.cli import main as cli_main

    fake_path = tmp_path / "[LABEL101] Commercial Master.wav"
    fake_path.write_bytes(b"")
    fake_res = {
        "file": str(fake_path),
        "target": "distrokid",
        "tp_ceiling_dbtp": -1.0,
        "true_peak_tier": "warn",
        "duration_s": 240.0,
        "ebur128": {"lufs": -7.8, "true_peak_db": -0.2, "lra": 5.2, "plr_db": 7.6},
        "clipped_samples": 0,
        "sub_stereo_20_100": {"mono_loss_db": -0.05, "side_to_mid_db": -19.2, "corr": 0.99},
        "outro_exit": {"reason": "clean_fade_to_silence"},
        "codec_roundtrip_tp_dbtp": {"aac_256k": 0.5, "vorbis_160k": 1.0, "opus_160k": 1.2},
        "codec_encoders_used": {"aac_256k": "aac_at", "vorbis_160k": "libvorbis", "opus_160k": "libopus"},
        "streaming_normalization": {"spotify_gain_db": -6.2, "apple_music_gain_db": -8.2, "youtube_gain_db": -6.2},
        "checks": {
            "true_peak_within_ceiling": True,
            "zero_clipped_samples": True,
            "sub_mono_safe": True,
            "clean_outro_tail": True,
            "aac_256k_no_clip": True,
            "vorbis_160k_no_clip": True,
            "opus_160k_no_clip": True,
        },
        "gate_details": [
            {"id": "true_peak_within_ceiling", "label": "TP", "passed": True, "status": "warn", "applicable": True,
             "detail": "-0.20 dBTP — above the -1.0 dBTP headroom guideline but not clipping"},
            {"id": "zero_clipped_samples", "label": "Clips", "passed": True, "status": "pass", "applicable": True,
             "detail": "0 samples at 0.0 dBFS"},
            {"id": "sub_mono_safe", "label": "Sub", "passed": True, "status": "pass", "applicable": True,
             "detail": "tight mono lock"},
            {"id": "clean_outro_tail", "label": "Outro", "passed": True, "status": "pass", "applicable": True,
             "detail": "clean fade"},
            {"id": "aac_256k_no_clip", "label": "AAC", "passed": True, "status": "warn", "applicable": True,
             "detail": "Post-encode True Peak = +0.50 dBTP via aac_at"},
            {"id": "vorbis_160k_no_clip", "label": "Vorbis", "passed": True, "status": "warn", "applicable": True,
             "detail": "Post-encode True Peak = +1.00 dBTP via libvorbis"},
            {"id": "opus_160k_no_clip", "label": "Opus", "passed": True, "status": "warn", "applicable": True,
             "detail": "Post-encode True Peak = +1.20 dBTP via libopus"},
        ],
        "core_passed": True,
        "passed": True,
    }
    monkeypatch.setattr(cli_main, "check_release_readiness", lambda *a, **kw: fake_res)
    runner = CliRunner()
    res = runner.invoke(cli_main.app, ["release", str(fake_path), "--target", "distrokid"])
    assert res.exit_code == 0, res.stdout
    out = res.stdout
    assert "PASS (with guideline warnings)" in out
    assert "[LABEL101]" in out  # Rich markup-safe filename (brackets preserved literally)
    assert "[aac_at]" in out
    # Warn gates render WARN (not PASS) in the table
    for line in out.splitlines():
        if "true_peak_within_ceiling" in line or "opus_160k_no_clip" in line:
            assert "WARN" in line and "PASS" not in line
        if "zero_clipped_samples" in line:
            assert "PASS" in line and "WARN" not in line


def test_end_to_end_real_codecs_fail_on_heavy_intersample_clip(tmp_path):
    """End-to-end check_codecs=True FAIL test with real ffmpeg encoders (zero vacuous None guards)."""
    # fs/4 tone with samples at -0.1 dBFS -> source True Peak ~ +2.9 dBTP, 0 digital clips;
    # real lossy round-trips also overshoot well past +1.5 dBTP -> codec FAIL!
    p_isp = tmp_path / "heavy_isp.wav"
    write_pcm24_wav(p_isp, _fs4_isp_signal(10.0 ** (-0.1 / 20.0)), sr=SR)
    choices, err = probe_streaming_encoders()
    assert err is None and choices["aac_256k"] is not None
    r = check_release_readiness(p_isp, target="distrokid", sr=SR, check_codecs=True)
    by_id = {g["id"]: g for g in r["gate_details"]}
    assert r["clipped_samples"] == 0
    assert r["ebur128"]["true_peak_db"] > 2.5
    assert r["true_peak_tier"] == "fail" and by_id["true_peak_within_ceiling"]["status"] == "fail"
    assert r["checks"]["true_peak_within_ceiling"] is False
    assert r["core_passed"] is False and r["passed"] is False
    assert r["codecs_checked"] is True
    failed_codecs = []
    for key, choice in choices.items():
        tp_c = r["codec_roundtrip_tp_dbtp"][key]
        g = by_id[f"{key}_no_clip"]
        if choice is not None:
            assert tp_c is not None, f"Expected real measurement for {key} ({choice[0]})"
            assert g["status"] == codec_tp_tier(tp_c)
            if g["status"] == "fail":
                assert r["checks"][f"{key}_no_clip"] is False
                failed_codecs.append(key)
            else:
                assert r["checks"][f"{key}_no_clip"] is True
        else:
            assert tp_c is None and g["status"] == "info"
    assert len(failed_codecs) >= 1, f"Expected at least one real codec gate to FAIL on +2.9 dBTP ISP; got {r['codec_roundtrip_tp_dbtp']}"


def test_probe_streaming_encoders_cancellation_and_error_branches(monkeypatch, tmp_path):
    # 1. JobCancelledError MUST propagate (never swallowed by except RuntimeError!)
    tok = CancelToken()
    tok.cancel()
    with pytest.raises(JobCancelledError):
        probe_streaming_encoders(cancel_token=tok)
    with bind_cancel_token(tok):
        with pytest.raises(JobCancelledError):
            probe_streaming_encoders()

    # Also verify check_release_readiness propagates cancel during encoder probe
    p = tmp_path / "ok.wav"
    t = np.arange(SR, dtype=np.float64) / SR
    sig = 0.2 * np.sin(2.0 * math.pi * 440.0 * t)
    write_pcm24_wav(p, np.column_stack([sig, sig]), sr=SR)
    tok2 = CancelToken()
    real_probe = mqc.probe_streaming_encoders

    def _cancel_on_probe(*a, **kw):
        tok2.cancel()
        return real_probe(*a, **kw)

    monkeypatch.setattr(mqc, "probe_streaming_encoders", _cancel_on_probe)
    with bind_cancel_token(tok2):
        with pytest.raises(JobCancelledError):
            # defer_codecs=True isolates probe-stage cancellation independently of run_streaming_codec_checks
            check_release_readiness(p, target="distrokid", sr=SR, check_codecs=True, defer_codecs=True)
    monkeypatch.undo()

    # 2. OSError / RuntimeError from ffmpeg -> explicit probe error, all choices None
    monkeypatch.setattr(mqc, "require_ffmpeg", lambda exe="ffmpeg": (_ for _ in ()).throw(RuntimeError("ffmpeg missing")))
    ch_err, err_msg = probe_streaming_encoders()
    assert ch_err == {"aac_256k": None, "vorbis_160k": None, "opus_160k": None}
    assert err_msg is not None and "could not run" in err_msg and "ffmpeg missing" in err_msg
    monkeypatch.undo()

    # 3. Empty / unparseable encoder listing -> explicit probe error
    monkeypatch.setattr(mqc, "run_subprocess", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "garbage\n", ""))
    ch_empty, empty_msg = probe_streaming_encoders()
    assert ch_empty == {"aac_256k": None, "vorbis_160k": None, "opus_160k": None}
    assert empty_msg is not None and "no audio encoders" in empty_msg


def test_progressive_quick_master_probes_once_and_preserves_probe_and_encode_errors(monkeypatch, tmp_path):
    from dropcheck.core import pipeline as pipe

    p = tmp_path / "prog.wav"
    t = np.arange(2 * SR, dtype=np.float64) / SR
    sig = 0.25 * np.sin(2.0 * math.pi * 220.0 * t)
    fade = int(0.05 * SR)
    sig[:fade] *= np.linspace(0.0, 1.0, fade)
    sig[-fade:] *= np.linspace(1.0, 0.0, fade)
    write_pcm24_wav(p, np.column_stack([sig, sig]), sr=SR)

    # Case A: probe succeeds (native aac + libopus, no libvorbis), aac encode fails -> probes ONCE, preserves extra_args & failure
    probe_calls = 0
    rt_calls: list[tuple[str, tuple[str, ...]]] = []

    def _fake_probe(*a, **kw):
        nonlocal probe_calls
        probe_calls += 1
        return {
            "aac_256k": ("aac", ("-aac_coder", "fast", "-aac_tns", "0")),
            "vorbis_160k": None,
            "opus_160k": ("libopus", ()),
        }, None

    def _fake_rt(path, codec, bitrate, ext, ffmpeg_bin="ffmpeg", cancel_token=None, extra_args=()):
        rt_calls.append((codec, tuple(extra_args)))
        return None if codec == "aac" else -1.5

    monkeypatch.setattr(mqc, "probe_streaming_encoders", _fake_probe)
    monkeypatch.setattr(mqc, "_codec_roundtrip_true_peak", _fake_rt)
    partials: list[dict] = []
    rep = pipe.run_quick_master_check(p, target="distrokid", check_codecs=True, sr=SR, partial_cb=partials.append)
    assert probe_calls == 1, f"Progressive path double-probed ffmpeg ({probe_calls} times)"
    assert sorted(rt_calls) == [("aac", ("-aac_coder", "fast", "-aac_tns", "0")), ("libopus", ())]
    assert len(partials) >= 1 and partials[0]["release_qc"]["codecs_pending"] is True
    rel = rep["release_qc"]
    assert rel["codecs_pending"] is False and rel["codecs_checked"] is True
    assert rel["codec_encoders_used"] == {"aac_256k": "aac", "vorbis_160k": None, "opus_160k": "libopus"}
    by_id = {g["id"]: g for g in rel["gate_details"]}
    assert by_id["aac_256k_no_clip"]["status"] == "info" and "failed" in by_id["aac_256k_no_clip"]["detail"]
    assert by_id["vorbis_160k_no_clip"]["status"] == "info" and "unavailable" in by_id["vorbis_160k_no_clip"]["detail"].lower()
    assert by_id["opus_160k_no_clip"]["status"] == "pass"

    # Case B: probe error -> probes ONCE, never spawns roundtrip encodes, preserves codec_encoder_probe_error
    probe_calls_b = 0

    def _fake_probe_err(*a, **kw):
        nonlocal probe_calls_b
        probe_calls_b += 1
        return {"aac_256k": None, "vorbis_160k": None, "opus_160k": None}, "probe boom"

    monkeypatch.setattr(mqc, "probe_streaming_encoders", _fake_probe_err)
    monkeypatch.setattr(mqc, "_codec_roundtrip_true_peak", lambda *a, **kw: pytest.fail("should not encode on probe error"))
    partials_b: list[dict] = []
    rep_b = pipe.run_quick_master_check(p, target="distrokid", check_codecs=True, sr=SR, partial_cb=partials_b.append)
    assert probe_calls_b == 1
    rel_b = rep_b["release_qc"]
    assert rel_b["codecs_pending"] is False and rel_b["codecs_checked"] is False
    assert rel_b["codec_encoder_probe_error"] == "probe boom"
    for key in ("aac_256k", "vorbis_160k", "opus_160k"):
        g = next(x for x in rel_b["gate_details"] if x["id"] == f"{key}_no_clip")
        assert g["status"] == "info" and g["applicable"] is False and "probe boom" in g["detail"]


def test_standalone_probe_meta_and_apply_codec_results_probe_error(monkeypatch, tmp_path, caplog):
    import logging

    # 1. Standalone probe_meta={} captures both encoders_used and probe_error -> apply_codec_results surfaces it explicitly
    monkeypatch.setattr(
        mqc,
        "probe_streaming_encoders",
        lambda *a, **kw: ({"aac_256k": None, "vorbis_160k": None, "opus_160k": None}, "standalone probe failed"),
    )
    meta: dict[str, object] = {}
    tps = run_streaming_codec_checks(tmp_path / "x.wav", probe_meta=meta)
    assert tps == {"aac_256k": None, "vorbis_160k": None, "opus_160k": None}
    assert meta["encoders_used"] == {"aac_256k": None, "vorbis_160k": None, "opus_160k": None}
    assert meta["probe_error"] == "standalone probe failed"

    base_rel = {"target": "distrokid", "checks": {"true_peak_within_ceiling": True}, "gate_details": []}
    merged = apply_codec_results(
        base_rel,
        tps,
        run_codecs=True,
        encoders_used=meta["encoders_used"],
        probe_error=meta["probe_error"],
    )
    assert merged["codec_encoder_probe_error"] == "standalone probe failed"
    assert merged["codecs_checked"] is False
    for key in ("aac_256k", "vorbis_160k", "opus_160k"):
        g = next(x for x in merged["gate_details"] if x["id"] == f"{key}_no_clip")
        assert g["status"] == "info" and g["applicable"] is False and "standalone probe failed" in g["detail"]

    # 2. Standalone call without probe_meta logs a warning on probe error (never silently swallowed)
    with caplog.at_level(logging.WARNING, logger=mqc.__name__):
        run_streaming_codec_checks(tmp_path / "x.wav")
    assert any("standalone probe failed" in rec.getMessage() for rec in caplog.records)


def test_encoder_choices_from_used_round_trips_select_streaming_encoders():
    listings = [
        _enc_listing("A..... aac_at  at", "A....D aac  aac", "A....D libvorbis  v", "A....D libopus  o"),
        _enc_listing("A....D libfdk_aac  fdk", "A....D aac  aac", "A....D libopus  o"),
        _enc_listing("A....D aac  aac", "A....D libvorbis  v"),
        _enc_listing("A..X.D aac  aac", "A..X.D vorbis  v", "A..X.D opus  o"),
    ]
    for avail in listings:
        selected = select_streaming_encoders(avail)
        used = {k: (v[0] if v is not None else None) for k, v in selected.items()}
        assert mqc.encoder_choices_from_used(used) == selected
    assert mqc.encoder_choices_from_used(None) == {"aac_256k": None, "vorbis_160k": None, "opus_160k": None}
