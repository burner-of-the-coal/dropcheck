"""Truth and planted-fault tests for lag-aligned limiter GR, seams, exits, RT60, and DistroKid release QC."""

from __future__ import annotations

import math
import os
import sys
import threading
import time

import numpy as np
import pytest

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
    apply_codec_results,
    audit_predrop_vacuum,
    check_release_readiness,
    detect_boundary_seams,
    detect_outro_abrupt_exit,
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
    assert r_ok["checks"]["vorbis_160k_no_clip"] is True
    assert r_ok["checks"]["opus_160k_no_clip"] is True
    labels_joined = " | ".join(g["label"] for g in r_ok["gate_details"])
    assert "AAC 256k" in labels_joined
    assert "Ogg Vorbis 160k" in labels_joined
    assert "Opus 160k" in labels_joined
    assert "Spotify Opus" not in labels_joined

    # 2. Hot square-clipped master peaking at 0.0 dBFS (fails DistroKid -1.0 dBTP & AAC/Opus!)
    hot_sig = np.clip(2.0 * np.sin(2.0 * math.pi * 100.0 * t), -0.9999, 0.9999) * env
    p_hot = tmp_path / "hot_master.wav"
    write_pcm24_wav(p_hot, np.column_stack([hot_sig, hot_sig]), sr=SR)
    r_hot = check_release_readiness(p_hot, target="distrokid", sr=SR, check_codecs=True)
    assert r_hot["passed"] is False
    assert r_hot["checks"]["true_peak_within_ceiling"] is False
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
