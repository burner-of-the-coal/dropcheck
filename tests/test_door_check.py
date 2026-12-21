"""Unit & integration tests for scripts/door_check.py (Tier 2 local real-audio regression harness)."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import subprocess
import sys

import numpy as np
import pytest

from dropcheck.core.io import write_pcm24_wav

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "door_check.py"
SR = 48000
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _load_door_module():
    spec = importlib.util.spec_from_file_location("door_check_mod", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


door = _load_door_module()


def _synth_kb_and_master(
    bpm: float = 142.0,
    n_beats: int = 8,
    bass_phase_deg: float = 0.0,
    gain: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate tiny deterministic stereo kick, bass, lead, and master buffers."""
    spb = 60.0 * SR / bpm
    n = int(round(n_beats * spb))
    k = np.zeros(n, dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    lead = np.zeros(n, dtype=np.float64)
    q = int(round(spb / 4.0))
    phi = math.radians(bass_phase_deg)
    for bi in range(n_beats):
        s0 = int(round(bi * spb))
        spb_i = int(round(spb))
        t = np.arange(spb_i, dtype=np.float64) / SR
        e = min(n, s0 + spb_i)
        kb = 0.4 * np.where(t < 0.18, np.exp(-np.maximum(0.0, t - 0.08) / 0.06), 0.0) * np.cos(2.0 * math.pi * 49.0 * t)
        bb = 0.3 * np.where(t >= q / SR, 1.0, 0.0) * np.cos(2.0 * math.pi * 49.0 * t + phi)
        lb = 0.08 * np.sin(2.0 * math.pi * 1400.0 * t)
        k[s0:e] += kb[: e - s0]
        b[s0:e] += bb[: e - s0]
        lead[s0:e] += lb[: e - s0]

    k_st = np.column_stack([k, k])
    b_st = np.column_stack([b, b])
    l_st = np.column_stack([lead, lead])
    master_st = (k_st + b_st + l_st) * gain
    # Smooth fade-out + short tail so release QC checks are deterministic
    fade_n = int(0.05 * SR)
    master_st[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)[:, None]
    master_st = np.vstack([master_st, np.zeros((int(0.5 * SR), 2), dtype=np.float64)])
    return k_st, b_st, l_st, master_st


def _write_door_fixtures(door_dir: Path, *, bass_phase_deg: float = 0.0, master_gain: float = 0.75) -> None:
    door_dir.mkdir(parents=True, exist_ok=True)
    k_st, b_st, l_st, master_st = _synth_kb_and_master(bass_phase_deg=bass_phase_deg, gain=master_gain)

    # Case 1: single master WAV at top level
    write_pcm24_wav(door_dir / "solo_master.wav", master_st, sr=SR)

    # Case 2: stems + master subfolder
    sub = door_dir / "stems_track"
    sub.mkdir(exist_ok=True)
    write_pcm24_wav(sub / "01_kick.wav", k_st, sr=SR)
    write_pcm24_wav(sub / "02_bass.wav", b_st, sr=SR)
    write_pcm24_wav(sub / "04_leads.wav", l_st, sr=SR)
    write_pcm24_wav(sub / "master.wav", master_st, sr=SR)
    (sub / "case.json").write_text(
        json.dumps({"bpm": 142.0, "key": "G1", "drop_bar": 1, "drop_bars": 2}),
        encoding="utf-8",
    )


def _run_cli(
    args: list[str],
    *,
    force_color: bool = False,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if force_color:
        env["FORCE_COLOR"] = "1"
    else:
        env.pop("FORCE_COLOR", None)
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _make_snapshot(
    *,
    case_id: str = "demo_case",
    mode: str = "audit",
    profile: str = "club",
    check_codecs: bool = False,
    audio_files: list[str] | None = None,
    bpm: float = 142.0,
    phase_signed_deg: float = 4.0,
    phase_abs_deg: float | None = None,
    phase_status: str = "PASS",
    beats_analyzed: int = 16,
    primary_note: str = "G1",
    primary_f0_hz: float = 49.0,
    ho80_db: float = 2.1,
    kb_cancel_full_db: float = 1.8,
    sub_sm_db: float = -60.0,
    sub_mono_loss_db: float = 0.0,
    sub_corr: float = 1.0,
    lufs: float = -8.5,
    true_peak_db: float = -0.8,
    lra: float = 3.2,
    plr_db: float = 7.7,
    drop_lufs: float = -8.3,
    k0_over_b23_db: float = 2.4,
    k_full_mid_db: float = 9.1,
    k_low_mid_db: float = 6.5,
    hi_minus_low_db: float = -10.2,
    release_passed: bool = True,
    release_checks: dict[str, bool] | None = None,
    release_gates: dict[str, str] | None = None,
    sub_mono_tier: str = "clean",
    seams_flagged: bool = False,
    seams_n_flagged: int | None = None,
    prescriptions: list[dict[str, str]] | None = None,
) -> dict:
    abs_deg = abs(phase_signed_deg) if phase_abs_deg is None else phase_abs_deg
    n_seams = (1 if seams_flagged else 0) if seams_n_flagged is None else seams_n_flagged
    return {
        "schema_version": door.GOLDEN_SCHEMA_VERSION,
        "case_id": case_id,
        "case_kind": "stems_and_master_folder",
        "mode": mode,
        "profile": profile,
        "check_codecs": check_codecs,
        "audio_files": list(audio_files if audio_files is not None else ["01_kick.wav", "02_bass.wav", "master.wav"]),
        "bpm": bpm,
        "master_ebur128": {
            "lufs": lufs,
            "true_peak_db": true_peak_db,
            "lra": lra,
            "plr_db": plr_db,
        },
        "drop_telemetry": {
            "lufs": drop_lufs,
            "k0_over_b23_db": k0_over_b23_db,
            "k_full_mid_db": k_full_mid_db,
            "k_low_mid_db": k_low_mid_db,
            "hi_minus_low_db": hi_minus_low_db,
        },
        "phase": {
            "status": phase_status,
            "beats_analyzed": beats_analyzed,
            "primary_note": primary_note,
            "primary_f0_hz": primary_f0_hz,
            "handoff_phase_deg": abs_deg,
            "handoff_phase_signed_deg": phase_signed_deg,
            "handoff_cancel_80ms_db": ho80_db,
            "kb_cancel_full_db": kb_cancel_full_db,
            "sub_stereo": {
                "side_to_mid_db": sub_sm_db,
                "mono_loss_db": sub_mono_loss_db,
                "corr": sub_corr,
            },
        },
        "release_qc": {
            "passed": release_passed,
            "core_passed": release_passed,
            "sub_mono_tier": sub_mono_tier,
            "checks": dict(
                release_checks
                if release_checks is not None
                else {
                    "clean_outro_tail": True,
                    "sub_mono_safe": True,
                    "true_peak_within_ceiling": True,
                    "zero_clipped_samples": True,
                }
            ),
            "gate_statuses": dict(
                release_gates
                if release_gates is not None
                else {
                    "clean_outro_tail": "info",
                    "sub_mono_safe": "pass",
                    "true_peak_within_ceiling": "pass",
                    "zero_clipped_samples": "pass",
                }
            ),
        },
        "seams": {
            "n_flagged": n_seams,
            "has_flagged": bool(n_seams > 0),
        },
        "prescriptions": list(prescriptions or []),
    }


# ---------------------------------------------------------------------------
# Unit tests: circular phase math, exact boundaries, loudness/ho80, severities
# ---------------------------------------------------------------------------


def test_circular_angle_delta_wraparound():
    assert math.isclose(door.circular_angle_delta_deg(179.7, -179.6), 0.7, abs_tol=1e-9)
    assert math.isclose(door.circular_angle_delta_deg(-179.6, 179.7), 0.7, abs_tol=1e-9)
    assert math.isclose(door.circular_angle_delta_deg(179.8, -179.9), 0.3, abs_tol=1e-9)
    assert math.isclose(door.circular_angle_delta_deg(-179.9, 179.8), 0.3, abs_tol=1e-9)
    assert math.isclose(door.circular_angle_delta_deg(-180.0, 180.0), 0.0, abs_tol=1e-9)
    assert math.isclose(door.circular_angle_delta_deg(0.0, 180.0), 180.0, abs_tol=1e-9)
    assert math.isclose(door.circular_angle_delta_deg(10.0, 10.6), 0.6, abs_tol=1e-9)


def test_phase_drift_boundaries_and_wraparound():
    # Normal drift: 0.6 deg fails, 0.5 deg exact boundary passes, 0.4 deg passes
    g = _make_snapshot(phase_signed_deg=10.1, phase_abs_deg=10.1)
    c_pass_exact = _make_snapshot(phase_signed_deg=10.6, phase_abs_deg=10.6)
    assert door.compare_snapshots(g, c_pass_exact) == []

    c_fail = _make_snapshot(phase_signed_deg=10.7, phase_abs_deg=10.7)
    fails = door.compare_snapshots(g, c_fail)
    assert any(f["kind"] == "phase_drift" and f["field"] == "phase.handoff_phase_signed_deg" for f in fails)
    assert any(f["kind"] == "phase_drift" and f["field"] == "phase.handoff_phase_deg" for f in fails)

    # Wraparound FAIL: 179.7 vs -179.6 -> 0.7 deg > 0.5 deg (even though abs(179.7 - 179.6) is only 0.1!)
    g_wrap = _make_snapshot(phase_signed_deg=179.7, phase_abs_deg=179.7)
    c_wrap_fail = _make_snapshot(phase_signed_deg=-179.6, phase_abs_deg=179.6)
    wrap_fails = door.compare_snapshots(g_wrap, c_wrap_fail)
    assert len(wrap_fails) == 1
    assert wrap_fails[0]["kind"] == "phase_drift"
    assert wrap_fails[0]["field"] == "phase.handoff_phase_signed_deg"
    assert math.isclose(wrap_fails[0]["abs_delta"], 0.7, abs_tol=1e-6)

    # Wraparound PASS: 179.8 vs -179.9 -> 0.3 deg <= 0.5 deg
    g_wrap_ok = _make_snapshot(phase_signed_deg=179.8, phase_abs_deg=179.8)
    c_wrap_ok = _make_snapshot(phase_signed_deg=-179.9, phase_abs_deg=179.9)
    assert door.compare_snapshots(g_wrap_ok, c_wrap_ok) == []

    # Wraparound directly on handoff_phase_deg also works symmetrically
    g_raw = _make_snapshot(phase_signed_deg=0.0, phase_abs_deg=179.7)
    c_raw_fail = _make_snapshot(phase_signed_deg=0.0, phase_abs_deg=-179.6)
    raw_fails = door.compare_snapshots(g_raw, c_raw_fail)
    assert len(raw_fails) == 1
    assert raw_fails[0]["kind"] == "phase_drift"
    assert raw_fails[0]["field"] == "phase.handoff_phase_deg"

    g_raw_ok = _make_snapshot(phase_signed_deg=0.0, phase_abs_deg=179.8)
    c_raw_ok = _make_snapshot(phase_signed_deg=0.0, phase_abs_deg=-179.9)
    assert door.compare_snapshots(g_raw_ok, c_raw_ok) == []

    # Zero-crossing signed drift: +0.4 vs -0.4 -> 0.8 deg fails even though abs is 0.4 for both
    g_zero = _make_snapshot(phase_signed_deg=0.4, phase_abs_deg=0.4)
    c_zero_fail = _make_snapshot(phase_signed_deg=-0.4, phase_abs_deg=0.4)
    z_fails = door.compare_snapshots(g_zero, c_zero_fail)
    assert any(f["kind"] == "phase_drift" and f["field"] == "phase.handoff_phase_signed_deg" for f in z_fails)


def test_loudness_and_ho80_drift_boundaries():
    g = _make_snapshot(lufs=-8.1, true_peak_db=-0.8, lra=3.2, plr_db=7.3, drop_lufs=-8.0, ho80_db=2.1, kb_cancel_full_db=1.8)

    # 0.15 dB drift on every loudness & ho80 field passes cleanly
    c_ok = _make_snapshot(
        lufs=-8.25,
        true_peak_db=-0.95,
        lra=3.35,
        plr_db=7.45,
        drop_lufs=-8.15,
        ho80_db=1.95,
        kb_cancel_full_db=1.65,
    )
    assert door.compare_snapshots(g, c_ok) == []

    # Exact 0.20 dB boundary passes (even for IEEE-754 tricky values like -8.1 vs -8.3)
    c_exact = _make_snapshot(
        lufs=-8.3,
        true_peak_db=-1.0,
        lra=3.4,
        plr_db=7.5,
        drop_lufs=-8.2,
        ho80_db=2.3,
        kb_cancel_full_db=2.0,
    )
    assert door.compare_snapshots(g, c_exact) == []

    # 0.25 dB LUFS drift fails loudly
    c_lufs_fail = _make_snapshot(lufs=-8.35, true_peak_db=-0.8, lra=3.2, plr_db=7.3, drop_lufs=-8.0, ho80_db=2.1, kb_cancel_full_db=1.8)
    fails_lufs = door.compare_snapshots(g, c_lufs_fail)
    assert any(f["kind"] == "loudness_drift" and f["field"] == "master_ebur128.lufs" for f in fails_lufs)

    # 0.25 dB true_peak_db drift fails loudly
    c_tp_fail = _make_snapshot(lufs=-8.1, true_peak_db=-0.55, lra=3.2, plr_db=7.3, drop_lufs=-8.0, ho80_db=2.1, kb_cancel_full_db=1.8)
    fails_tp = door.compare_snapshots(g, c_tp_fail)
    assert any(f["kind"] == "loudness_drift" and f["field"] == "master_ebur128.true_peak_db" for f in fails_tp)

    # 0.25 dB drop_telemetry.lufs drift fails loudly
    c_drop_fail = _make_snapshot(lufs=-8.1, true_peak_db=-0.8, lra=3.2, plr_db=7.3, drop_lufs=-7.75, ho80_db=2.1, kb_cancel_full_db=1.8)
    fails_drop = door.compare_snapshots(g, c_drop_fail)
    assert any(f["kind"] == "loudness_drift" and f["field"] == "drop_telemetry.lufs" for f in fails_drop)

    # 0.25 dB ho80 (phase.handoff_cancel_80ms_db) drift fails loudly
    c_ho80_fail = _make_snapshot(lufs=-8.1, true_peak_db=-0.8, lra=3.2, plr_db=7.3, drop_lufs=-8.0, ho80_db=1.85, kb_cancel_full_db=1.8)
    fails_ho80 = door.compare_snapshots(g, c_ho80_fail)
    assert any(f["kind"] == "ho80_drift" and f["field"] == "phase.handoff_cancel_80ms_db" for f in fails_ho80)

    # 0.25 dB kb_cancel_full_db drift fails loudly
    c_kbfull_fail = _make_snapshot(lufs=-8.1, true_peak_db=-0.8, lra=3.2, plr_db=7.3, drop_lufs=-8.0, ho80_db=2.1, kb_cancel_full_db=1.55)
    fails_kbfull = door.compare_snapshots(g, c_kbfull_fail)
    assert any(f["kind"] == "ho80_drift" and f["field"] == "phase.kb_cancel_full_db" for f in fails_kbfull)


def test_severity_flips_and_finding_changes():
    base_presc = [{"category": "sub_leak", "target": "04_leads", "severity": "WARN"}]
    g = _make_snapshot(prescriptions=base_presc)

    # 1. Prescription severity flip: WARN -> CRITICAL
    c_sev = _make_snapshot(prescriptions=[{"category": "sub_leak", "target": "04_leads", "severity": "CRITICAL"}])
    f_sev = door.compare_snapshots(g, c_sev)
    assert any(f["kind"] == "severity_flip" and "sub_leak:04_leads" in f["field"] for f in f_sev)

    # 2. Prescription severity flip: WARN -> INFO
    c_info = _make_snapshot(prescriptions=[{"category": "sub_leak", "target": "04_leads", "severity": "INFO"}])
    f_info = door.compare_snapshots(g, c_info)
    assert any(f["kind"] == "severity_flip" and "sub_leak:04_leads" in f["field"] for f in f_info)

    # 3. Prescription removed (WARN -> OK/absent)
    c_removed = _make_snapshot(prescriptions=[])
    f_rem = door.compare_snapshots(g, c_removed)
    assert any(f["kind"] == "finding_removed" and "sub_leak:04_leads" in f["field"] for f in f_rem)

    # 4. Prescription added (OK -> WARN)
    c_added = _make_snapshot(
        prescriptions=base_presc + [{"category": "true_peak", "target": "Master Ceiling Guideline", "severity": "WARN"}]
    )
    f_add = door.compare_snapshots(g, c_added)
    assert any(f["kind"] == "finding_added" and "true_peak:Master Ceiling Guideline" in f["field"] for f in f_add)

    # 5. Phase status flip: PASS -> WARN
    c_ph = _make_snapshot(prescriptions=base_presc, phase_status="WARN")
    f_ph = door.compare_snapshots(g, c_ph)
    assert any(f["kind"] == "severity_flip" and f["field"] == "phase.status" for f in f_ph)

    # 6. Release QC check flip
    c_rel = _make_snapshot(
        prescriptions=base_presc,
        release_passed=False,
        release_checks={
            "clean_outro_tail": True,
            "sub_mono_safe": True,
            "true_peak_within_ceiling": False,
            "zero_clipped_samples": True,
        },
        release_gates={
            "clean_outro_tail": "info",
            "sub_mono_safe": "pass",
            "true_peak_within_ceiling": "fail",
            "zero_clipped_samples": "pass",
        },
    )
    f_rel = door.compare_snapshots(g, c_rel)
    fields = {f["field"] for f in f_rel}
    assert "release_qc.passed" in fields
    assert "release_qc.checks.true_peak_within_ceiling" in fields
    assert "release_qc.gate_statuses.true_peak_within_ceiling" in fields

    # 7. Sub mono tier flip: clean -> warn
    c_tier = _make_snapshot(prescriptions=base_presc, sub_mono_tier="warn")
    f_tier = door.compare_snapshots(g, c_tier)
    assert any(f["kind"] == "severity_flip" and f["field"] == "release_qc.sub_mono_tier" for f in f_tier)

    # 8. Seams verdict flip
    c_seams = _make_snapshot(prescriptions=base_presc, seams_flagged=True)
    f_seams = door.compare_snapshots(g, c_seams)
    assert any(f["kind"] == "severity_flip" and f["field"] == "seams.has_flagged" for f in f_seams)


def test_missing_metric_never_silently_passes():
    g = _make_snapshot()
    c = copy.deepcopy(g)
    c["phase"]["handoff_phase_signed_deg"] = None
    fails = door.compare_snapshots(g, c)
    assert any(f["kind"] == "metric_missing_or_invalid" and f["field"] == "phase.handoff_phase_signed_deg" for f in fails)

    c2 = copy.deepcopy(g)
    c2["master_ebur128"]["lufs"] = None
    fails2 = door.compare_snapshots(g, c2)
    assert any(f["kind"] == "metric_missing_or_invalid" and f["field"] == "master_ebur128.lufs" for f in fails2)

    c3 = copy.deepcopy(g)
    c3["phase"] = None
    fails3 = door.compare_snapshots(g, c3)
    assert any(f["kind"] == "section_mismatch" and f["field"] == "phase" for f in fails3)


def test_expanded_regression_fields_pitch_sub_telemetry_seams_profile_files():
    g = _make_snapshot()

    # Profile & check_codecs & audio_files mismatches
    f_prof = door.compare_snapshots(g, _make_snapshot(profile="distrokid"))
    assert any(f["kind"] == "profile_mismatch" and f["field"] == "profile" for f in f_prof)

    f_cod = door.compare_snapshots(g, _make_snapshot(check_codecs=True))
    assert any(f["kind"] == "codec_config_mismatch" and f["field"] == "check_codecs" for f in f_cod)

    f_files = door.compare_snapshots(g, _make_snapshot(audio_files=["01_kick.wav", "02_bass.wav"]))
    assert any(f["kind"] == "audio_files_mismatch" and f["field"] == "audio_files" for f in f_files)

    # BPM & beats_analyzed drift
    assert door.compare_snapshots(g, _make_snapshot(bpm=142.4)) == []
    f_bpm = door.compare_snapshots(g, _make_snapshot(bpm=142.8))
    assert any(f["kind"] == "bpm_drift" and f["field"] == "bpm" for f in f_bpm)

    f_beats = door.compare_snapshots(g, _make_snapshot(beats_analyzed=12))
    assert any(f["kind"] == "beats_analyzed_drift" and f["field"] == "phase.beats_analyzed" for f in f_beats)

    # Pitch drift: octave jump with identical phase angle fails loudly; <= 0.5 Hz passes
    assert door.compare_snapshots(g, _make_snapshot(primary_f0_hz=49.4)) == []
    f_f0 = door.compare_snapshots(g, _make_snapshot(primary_f0_hz=49.6))
    assert any(f["kind"] == "pitch_drift" and f["field"] == "phase.primary_f0_hz" for f in f_f0)

    f_oct = door.compare_snapshots(g, _make_snapshot(primary_note="G2", primary_f0_hz=98.0))
    assert any(f["kind"] == "pitch_drift" and f["field"] == "phase.primary_note" for f in f_oct)
    assert any(f["kind"] == "pitch_drift" and f["field"] == "phase.primary_f0_hz" for f in f_oct)

    # Sub-stereo drift (> 0.2 dB or > 0.02 corr fails; 0.15 dB and 0.02 corr pass)
    assert door.compare_snapshots(g, _make_snapshot(sub_sm_db=-59.85, sub_mono_loss_db=-0.15, sub_corr=0.98)) == []
    f_sub_sm = door.compare_snapshots(g, _make_snapshot(sub_sm_db=-59.5))
    assert any(f["kind"] == "sub_stereo_drift" and f["field"] == "phase.sub_stereo.side_to_mid_db" for f in f_sub_sm)
    f_sub_ml = door.compare_snapshots(g, _make_snapshot(sub_mono_loss_db=-0.3))
    assert any(f["kind"] == "sub_stereo_drift" and f["field"] == "phase.sub_stereo.mono_loss_db" for f in f_sub_ml)
    f_sub_corr = door.compare_snapshots(g, _make_snapshot(sub_corr=0.97))
    assert any(f["kind"] == "sub_stereo_drift" and f["field"] == "phase.sub_stereo.corr" for f in f_sub_corr)

    # Drop telemetry drift (> 0.2 dB fails, 0.15 dB passes)
    assert door.compare_snapshots(
        g,
        _make_snapshot(k0_over_b23_db=2.55, k_full_mid_db=9.25, k_low_mid_db=6.35, hi_minus_low_db=-10.05),
    ) == []
    for kw, field in (
        ({"k0_over_b23_db": 2.7}, "drop_telemetry.k0_over_b23_db"),
        ({"k_full_mid_db": 9.4}, "drop_telemetry.k_full_mid_db"),
        ({"k_low_mid_db": 6.2}, "drop_telemetry.k_low_mid_db"),
        ({"hi_minus_low_db": -9.9}, "drop_telemetry.hi_minus_low_db"),
    ):
        f_tel = door.compare_snapshots(g, _make_snapshot(**kw))
        assert any(f["kind"] == "telemetry_drift" and f["field"] == field for f in f_tel), field

    # Seams count change (even when both have has_flagged=True: 1 -> 2)
    g_seam1 = _make_snapshot(seams_n_flagged=1)
    c_seam2 = _make_snapshot(seams_n_flagged=2)
    f_seam_cnt = door.compare_snapshots(g_seam1, c_seam2)
    assert any(f["kind"] == "severity_flip" and f["field"] == "seams.n_flagged" for f in f_seam_cnt)


def test_case_config_strict_type_validation(tmp_path: Path):
    sub = tmp_path / "case_a"
    sub.mkdir()
    case = door.DoorCase(
        case_id="case_a",
        path=sub,
        case_kind="stems_folder",
        stems_dir=sub,
        master_path=None,
        premaster_path=None,
        audio_files=("01_kick.wav",),
    )

    bad_configs = [
        {"check_codecs": "false"},  # string "false" must NOT coerce to bool("false") == True
        {"check_codecs": 1},
        {"drop_bars": True},  # bool is subclass of int in Python; must be rejected
        {"drop_bars": 0},
        {"drop_bar": False},
        {"bpm": True},
        {"bpm": -120.0},
        {"profile": "invalid"},
        {"bass_style": "unknown"},
        {"unknown_key": 123},
    ]
    for cfg in bad_configs:
        (sub / "case.json").write_text(json.dumps(cfg), encoding="utf-8")
        with pytest.raises(ValueError):
            door._load_case_config(case)

    # check_codecs=true with profile=club must fail loudly in analyze_case
    (sub / "case.json").write_text(json.dumps({"profile": "club", "check_codecs": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="distrokid"):
        door.analyze_case(case, profile="club", check_codecs=False)

    # CLI --codecs conflicting with per-case profile='club' gives a clear conflict message
    (sub / "case.json").write_text(json.dumps({"profile": "club"}), encoding="utf-8")
    with pytest.raises(ValueError, match="CLI --codecs conflicts with case.json"):
        door.analyze_case(case, profile="distrokid", check_codecs=True)


# ---------------------------------------------------------------------------
# End-to-end integration tests with synthetic WAV fixtures inside tmp_path
# ---------------------------------------------------------------------------


def test_freeze_then_check_clean_pass_and_json_stdout(tmp_path: Path):
    door_dir = tmp_path / "door"
    _write_door_fixtures(door_dir)

    # Freeze with --json - under FORCE_COLOR=1 -> pure valid JSON on stdout, exit 0
    r_freeze = _run_cli(["freeze", "--dir", str(door_dir), "--json", "-"], force_color=True)
    assert r_freeze.returncode == 0, (r_freeze.stdout, r_freeze.stderr)
    assert not _ANSI_RE.search(r_freeze.stdout)
    freeze_data = json.loads(r_freeze.stdout)
    assert freeze_data["ok"] is True
    assert freeze_data["mode"] == "freeze"
    assert freeze_data["n_cases"] == 2
    assert (door_dir / ".goldens" / "solo_master.wav.json").is_file()
    assert (door_dir / ".goldens" / "stems_track.json").is_file()

    # Check frozen schema contents contain exact real dropcheck fields
    stems_golden = json.loads((door_dir / ".goldens" / "stems_track.json").read_text(encoding="utf-8"))
    assert stems_golden["phase"]["status"] == "PASS"
    assert isinstance(stems_golden["phase"]["handoff_phase_deg"], float)
    assert isinstance(stems_golden["phase"]["handoff_phase_signed_deg"], float)
    assert isinstance(stems_golden["phase"]["handoff_cancel_80ms_db"], float)
    assert isinstance(stems_golden["master_ebur128"]["lufs"], float)
    assert isinstance(stems_golden["master_ebur128"]["true_peak_db"], float)
    assert stems_golden["release_qc"]["passed"] is True

    # Default mode (no subcommand) = check -> exit 0, pure JSON under FORCE_COLOR=1
    r_check = _run_cli(["--dir", str(door_dir), "--json", "-"], force_color=True)
    assert r_check.returncode == 0, (r_check.stdout, r_check.stderr)
    assert not _ANSI_RE.search(r_check.stdout)
    check_data = json.loads(r_check.stdout)
    assert check_data["ok"] is True
    assert check_data["mode"] == "check"
    assert check_data["n_passed"] == 2
    assert check_data["n_failed"] == 0

    # Also verify --freeze alias works
    r_alias = _run_cli(["--freeze", "--dir", str(door_dir), "--json", "-"], force_color=True)
    assert r_alias.returncode == 0
    assert json.loads(r_alias.stdout)["mode"] == "freeze"


def test_real_audio_drift_fails_loudly(tmp_path: Path):
    door_dir = tmp_path / "door"
    _write_door_fixtures(door_dir, bass_phase_deg=0.0, master_gain=0.75)

    assert _run_cli(["freeze", "--dir", str(door_dir)]).returncode == 0

    # Mutate real audio: shift bass phase by +10 deg and boost master gain (+0.9 dB)
    _write_door_fixtures(door_dir, bass_phase_deg=10.0, master_gain=0.83)

    r_check = _run_cli(["check", "--dir", str(door_dir), "--json", "-"], force_color=True)
    assert r_check.returncode == 1
    assert not _ANSI_RE.search(r_check.stdout)
    data = json.loads(r_check.stdout)
    assert data["ok"] is False
    assert data["n_failed"] == 2
    by_case = {c["case_id"]: c for c in data["cases"]}
    stems_kinds = {f["kind"] for f in by_case["stems_track"]["failures"]}
    master_kinds = {f["kind"] for f in by_case["solo_master.wav"]["failures"]}
    assert "phase_drift" in stems_kinds
    assert "loudness_drift" in master_kinds


def test_missing_golden_corrupt_golden_and_missing_audio_case(tmp_path: Path):
    door_dir = tmp_path / "door"
    _write_door_fixtures(door_dir)

    # 1. Missing golden (never frozen yet) -> exit 1
    r_missing = _run_cli(["check", "--dir", str(door_dir), "--json", "-"], force_color=True)
    assert r_missing.returncode == 1
    data_m = json.loads(r_missing.stdout)
    assert all(
        any(f["kind"] == "missing_golden" for f in c["failures"])
        for c in data_m["cases"]
    )

    # Freeze cleanly
    assert _run_cli(["freeze", "--dir", str(door_dir)]).returncode == 0

    # 2. Corrupt golden (invalid JSON syntax) -> exit 1
    solo_golden = door_dir / ".goldens" / "solo_master.wav.json"
    orig_text = solo_golden.read_text(encoding="utf-8")
    solo_golden.write_text("{not valid json", encoding="utf-8")
    r_corrupt = _run_cli(["check", "--dir", str(door_dir), "--json", "-"], force_color=True)
    assert r_corrupt.returncode == 1
    data_c = json.loads(r_corrupt.stdout)
    by_case = {c["case_id"]: c for c in data_c["cases"]}
    assert any(f["kind"] == "corrupt_golden" for f in by_case["solo_master.wav"]["failures"])
    assert by_case["stems_track"]["status"] == "PASS"

    # 3. Corrupt golden (bad schema / wrong value type) -> exit 1
    bad_obj = json.loads(orig_text)
    bad_obj["master_ebur128"]["lufs"] = "not-a-float"
    solo_golden.write_text(json.dumps(bad_obj), encoding="utf-8")
    r_schema = _run_cli(["check", "--dir", str(door_dir), "--json", "-"])
    assert r_schema.returncode == 1
    by_case_s = {c["case_id"]: c for c in json.loads(r_schema.stdout)["cases"]}
    assert any(f["kind"] == "corrupt_golden" for f in by_case_s["solo_master.wav"]["failures"])

    # Restore valid golden, then delete the audio file -> missing_audio_case -> exit 1
    solo_golden.write_text(orig_text, encoding="utf-8")
    (door_dir / "solo_master.wav").unlink()
    r_orphan = _run_cli(["check", "--dir", str(door_dir), "--json", "-"])
    assert r_orphan.returncode == 1
    by_case_o = {c["case_id"]: c for c in json.loads(r_orphan.stdout)["cases"]}
    assert any(f["kind"] == "missing_audio_case" for f in by_case_o["solo_master.wav"]["failures"])

    # Delete ALL audio cases while goldens still exist -> exit 1 (missing_audio_case), NOT exit 2!
    import shutil
    shutil.rmtree(door_dir / "stems_track")
    r_all_gone = _run_cli(["check", "--dir", str(door_dir), "--json", "-"])
    assert r_all_gone.returncode == 1
    gone_data = json.loads(r_all_gone.stdout)
    assert gone_data["n_failed"] == 2
    assert all(
        any(f["kind"] == "missing_audio_case" for f in c["failures"])
        for c in gone_data["cases"]
    )


def test_empty_and_missing_door_dir_exit_2(tmp_path: Path):
    # Missing directory -> exit 2 (both human and --json - under FORCE_COLOR=1)
    missing = tmp_path / "does_not_exist"
    r_miss_human = _run_cli(["check", "--dir", str(missing)], force_color=True)
    assert r_miss_human.returncode == 2
    assert "freeze" in _ANSI_RE.sub("", r_miss_human.stdout)

    r_miss_json = _run_cli(["check", "--dir", str(missing), "--json", "-"], force_color=True)
    assert r_miss_json.returncode == 2
    assert not _ANSI_RE.search(r_miss_json.stdout)
    miss_payload = json.loads(r_miss_json.stdout)
    assert miss_payload["ok"] is False
    assert miss_payload["exit_code"] == 2

    # Empty directory -> exit 2 (never silently pass!)
    empty = tmp_path / "empty_door"
    empty.mkdir()
    r_empty = _run_cli(["check", "--dir", str(empty), "--json", "-"], force_color=True)
    assert r_empty.returncode == 2
    assert not _ANSI_RE.search(r_empty.stdout)
    assert json.loads(r_empty.stdout)["exit_code"] == 2

    r_empty_freeze = _run_cli(["freeze", "--dir", str(empty), "--json", "-"], force_color=True)
    assert r_empty_freeze.returncode == 2
    assert json.loads(r_empty_freeze.stdout)["exit_code"] == 2

    # Empty subfolder inside door dir -> fails loudly (exit 1, never silently skipped)
    (empty / "forgot_to_export").mkdir()
    r_sub_empty = _run_cli(["freeze", "--dir", str(empty), "--json", "-"])
    assert r_sub_empty.returncode == 1
    sub_data = json.loads(r_sub_empty.stdout)
    assert any(f["kind"] == "analysis_error" for f in sub_data["cases"][0]["failures"])


def _table_column_text(plain: str, col_idx: int) -> str:
    """Join wrapped Rich table lines for a given 0-based column index (UTF-8 '│' or ASCII '|' borders)."""
    parts: list[str] = []
    for line in plain.splitlines():
        for sep in ("│", "|"):
            if line.startswith(sep) and line.endswith(sep):
                cells = [c.strip() for c in line.strip(sep).split(sep)]
                if col_idx < len(cells) and cells[col_idx]:
                    parts.append(cells[col_idx])
                break
    return "".join(parts)


def test_rich_markup_escaping_under_force_color_and_usage_conflicts(tmp_path: Path):
    door_dir = tmp_path / "door_[markup]"
    door_dir.mkdir()
    _, _, _, master_st = _synth_kb_and_master()
    # Safe on POSIX and Windows (no '/' path separator) and verify it is actually a file
    tricky_name = "track_[bold red]v1[dim].wav"
    tricky_path = door_dir / tricky_name
    write_pcm24_wav(tricky_path, master_st, sr=SR)
    assert tricky_path.is_file()

    r_f = _run_cli(["freeze", "--dir", str(door_dir)], force_color=True)
    assert r_f.returncode == 0, (r_f.stdout, r_f.stderr)
    plain_f = _ANSI_RE.sub("", r_f.stdout)
    assert tricky_name.replace(" ", "") in _table_column_text(plain_f, 0).replace(" ", "")
    assert "[markup]" in plain_f.replace("\n", "")

    r_c = _run_cli(["check", "--dir", str(door_dir)], force_color=True)
    assert r_c.returncode == 0, (r_c.stdout, r_c.stderr)
    plain_c = _ANSI_RE.sub("", r_c.stdout)
    assert tricky_name.replace(" ", "") in _table_column_text(plain_c, 0).replace(" ", "")

    # Closing-tag escaping ('[/bold red]' and '[/]') in non-path error text under FORCE_COLOR=1
    bad_sub = door_dir / "case_markup_err"
    bad_sub.mkdir()
    write_pcm24_wav(bad_sub / "master.wav", master_st, sr=SR)
    (bad_sub / "case.json").write_text(
        json.dumps({"bad_[/bold red]_[/]_key": True}),
        encoding="utf-8",
    )
    r_err = _run_cli(["freeze", "--dir", str(door_dir)], force_color=True)
    assert r_err.returncode == 1
    assert "MarkupError" not in r_err.stderr
    plain_err = _ANSI_RE.sub("", r_err.stdout)
    assert "bad_[/bold red]_[/]_key".replace(" ", "") in _table_column_text(plain_err, 3).replace(" ", "")

    # Direct Console(force_terminal=True) check verifies exact verbatim strings without MarkupError
    wide = door.Console(width=240, force_terminal=True, record=True)
    door._render_human(
        {
            "mode": "check",
            "door_dir": str(door_dir),
            "ok": False,
            "n_cases": 1,
            "n_passed": 0,
            "n_failed": 1,
            "cases": [{
                "case_id": tricky_name,
                "case_kind": "master_file",
                "status": "FAIL",
                "golden_path": f".goldens/{tricky_name}.json",
                "failures": [{
                    "kind": "analysis_error",
                    "detail": "Unknown keys in case.json: bad_[/bold red]_[/]_key",
                }],
            }],
        },
        wide,
    )
    wide_plain = _ANSI_RE.sub("", wide.export_text())
    assert tricky_name.replace(" ", "") in _table_column_text(wide_plain, 0).replace(" ", "")
    assert "bad_[/bold red]_[/]_key" in wide_plain

    # Conflicting mode + flag -> exit 2
    r_conflict = _run_cli(["check", "--freeze", "--dir", str(door_dir)])
    assert r_conflict.returncode == 2

    # --codecs with --profile club (default) -> exit 2 (zero silent ignore!)
    r_club_codecs = _run_cli(["check", "--codecs", "--profile", "club", "--dir", str(door_dir)])
    assert r_club_codecs.returncode == 2
    assert "distrokid" in r_club_codecs.stderr


# ---------------------------------------------------------------------------
# Real-world album / nested-directory discovery (Finding #6)
# ---------------------------------------------------------------------------


def _touch(path: Path, data: bytes = b"\x00") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _try_symlink(link: Path, target: Path, *, target_is_directory: bool) -> bool:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except (OSError, NotImplementedError):
        return False
    return True


def _build_album_door(root: Path) -> dict[str, bool]:
    """Filename-only fixture tree mimicking a real door folder (albums, discs, stem packs, junk)."""
    door_dir = root / "door"
    _touch(door_dir / "solo.wav")
    # Numbered album whose track titles contain stem-role words ("Kick", "Bass") -> still album tracks
    album = door_dir / "Artist - Album (2020) [24-44,1]"
    for name in ("01. Intro.flac", "02. Kick It.flac", "03. Bass Line.flac"):
        _touch(album / name)
    for junk in ("Cover.jpg", "album.cue", "rip.log", "playlist.m3u", "foo_dr.txt"):
        _touch(album / junk)
    # Hyphen-numbered remix album ("01-Artist - Track") whose titles also contain stem words -> album tracks
    remixes = door_dir / "Artist - Remixes (2015)"
    _touch(remixes / "01-Captain Hook - Kick.flac")
    _touch(remixes / "02-Captain Hook - Bass.flac")
    # Hyphen-numbered DAW stem export ("01-kick", "02-bass") -> still a stem pack
    _touch(door_dir / "hyphen_stems" / "01-kick.wav")
    _touch(door_dir / "hyphen_stems" / "02-bass.wav")
    # Multi-disc ALAC box set with a non-audio scans folder
    box = door_dir / "(2013) Big Disco - Box (ALAC)"
    _touch(box / "Disc 1" / "01. Alpha.m4a")
    _touch(box / "Disc 1" / "02. Beta.m4a")
    _touch(box / "Disc 1" / "Disc 1.cue")
    _touch(box / "Disc 2" / "01. Gamma.m4a")
    _touch(box / "Сканы" / "Back.jpg")
    # Deep discography
    _touch(door_dir / "Techno Artist - Discography" / "EPs" / "(2022) Apollo (KN017)" / "01. Apollo.flac")
    _touch(door_dir / "Techno Artist - Discography" / "EPs" / "(2022) Apollo (KN017)" / "Cover.jpg")
    # Legacy top-level stem pack (no case.json): kick + bass + master
    _touch(door_dir / "my_song_stems" / "kick.wav")
    _touch(door_dir / "my_song_stems" / "bass.wav")
    _touch(door_dir / "my_song_stems" / "master.wav")
    # Nested stem pack without case.json (recognized kick + bass pair, DAW-style names)
    _touch(door_dir / "Projects" / "Song A" / "Song A Kick.wav")
    _touch(door_dir / "Projects" / "Song A" / "Song A Sub Bass.wav")
    _touch(door_dir / "Projects" / "Song A" / "Song A Lead Synth.wav")
    # Explicit overrides via case.json
    _touch(door_dir / "Forced Stems" / "01. Kick.wav")
    _touch(door_dir / "Forced Stems" / "02. Bass.wav")
    (door_dir / "Forced Stems" / "case.json").write_text(json.dumps({"mode": "stems"}), encoding="utf-8")
    _touch(door_dir / "Forced Tracks" / "kick.wav")
    _touch(door_dir / "Forced Tracks" / "bass.wav")
    (door_dir / "Forced Tracks" / "case.json").write_text(json.dumps({"stems": False}), encoding="utf-8")
    # Hidden / temp / alias junk that must be ignored without errors
    _touch(door_dir / ".0a2cb6319b2176e5ae2465460c52a19cfc5eb3a0.parts", b"partial")
    _touch(door_dir / ".DS_Store")
    _touch(door_dir / ".goldens" / "stale.json", b"{}")
    _touch(door_dir / "calibration_refs alias", b"book\x00\x00\x00\x00mark\x00\x00")  # macOS Finder alias blob
    _touch(album / "._02. Kick It.flac")  # AppleDouble resource fork
    _touch(album / "04. Unfinished.flac.part")

    caps = {"symlinks": False}
    outside = root / "outside_refs"
    _touch(outside / "Ref Album" / "01. Ref.flac")
    _touch(outside / "Ref Album" / ".DS_Store")
    if _try_symlink(door_dir / "linked_refs", outside, target_is_directory=True):
        caps["symlinks"] = True
        # Symlink loop back to an ancestor must not recurse forever
        _try_symlink(box / "Disc 1" / "loop", box, target_is_directory=True)
        _try_symlink(door_dir / "dangling_alias", root / "does_not_exist", target_is_directory=False)
    return caps


def test_discover_nested_albums_vs_stem_packs_and_ignores_junk(tmp_path: Path):
    caps = _build_album_door(tmp_path)
    door_dir = tmp_path / "door"
    res = door.discover(door_dir)
    kinds = {c.case_id: c.case_kind for c in res.cases}

    expected = {
        "solo.wav": "master_file",
        "Artist - Album (2020) [24-44,1]/01. Intro.flac": "album_track",
        "Artist - Album (2020) [24-44,1]/02. Kick It.flac": "album_track",
        "Artist - Album (2020) [24-44,1]/03. Bass Line.flac": "album_track",
        "Artist - Remixes (2015)/01-Captain Hook - Kick.flac": "album_track",
        "Artist - Remixes (2015)/02-Captain Hook - Bass.flac": "album_track",
        "hyphen_stems": "stems_folder",
        "(2013) Big Disco - Box (ALAC)/Disc 1/01. Alpha.m4a": "album_track",
        "(2013) Big Disco - Box (ALAC)/Disc 1/02. Beta.m4a": "album_track",
        "(2013) Big Disco - Box (ALAC)/Disc 2/01. Gamma.m4a": "album_track",
        "Techno Artist - Discography/EPs/(2022) Apollo (KN017)/01. Apollo.flac": "album_track",
        "my_song_stems": "stems_and_master_folder",
        "Projects/Song A": "stems_folder",
        "Forced Stems": "stems_folder",
        "Forced Tracks/bass.wav": "album_track",
        "Forced Tracks/kick.wav": "album_track",
    }
    if caps["symlinks"]:
        expected["linked_refs/Ref Album/01. Ref.flac"] = "album_track"
        expected["dangling_alias"] = "broken_link"
    assert kinds == expected

    # Deterministic sorted order and stable case ids
    assert [c.case_id for c in res.cases] == [c.case_id for c in door.discover(door_dir).cases]
    by_id = {c.case_id: c for c in res.cases}
    stem_pack = by_id["my_song_stems"]
    assert stem_pack.stems_dir == door_dir / "my_song_stems"
    assert stem_pack.master_path == door_dir / "my_song_stems" / "master.wav"
    assert sorted(stem_pack.audio_files) == ["bass.wav", "kick.wav", "master.wav"]
    track = by_id["(2013) Big Disco - Box (ALAC)/Disc 1/01. Alpha.m4a"]
    assert track.master_path == door_dir / "(2013) Big Disco - Box (ALAC)" / "Disc 1" / "01. Alpha.m4a"
    assert track.stems_dir is None
    assert track.audio_files == ("01. Alpha.m4a",)
    assert all(c.discovery_error is None for c in res.cases if c.case_kind != "broken_link")

    # Junk is ignored explicitly (counted, never silently dropped, never an error case)
    ign = res.ignored_paths()
    assert ".0a2cb6319b2176e5ae2465460c52a19cfc5eb3a0.parts" in ign["hidden_or_temp"]
    assert ".DS_Store" in ign["hidden_or_temp"]
    assert ".goldens" in ign["hidden_or_temp"]
    assert "Artist - Album (2020) [24-44,1]/._02. Kick It.flac" in ign["hidden_or_temp"]
    assert "Artist - Album (2020) [24-44,1]/04. Unfinished.flac.part" in ign["hidden_or_temp"]
    assert "calibration_refs alias" in ign["non_audio_files"]
    for junk in ("Cover.jpg", "album.cue", "rip.log", "playlist.m3u", "foo_dr.txt"):
        assert f"Artist - Album (2020) [24-44,1]/{junk}" in ign["non_audio_files"]
    assert "(2013) Big Disco - Box (ALAC)/Сканы" in ign["non_audio_dirs"]
    if caps["symlinks"]:
        assert "(2013) Big Disco - Box (ALAC)/Disc 1/loop" in ign["duplicate_or_looping_dirs"]
        dangling = by_id["dangling_alias"]
        assert dangling.discovery_error and "Broken symlink" in dangling.discovery_error
        with pytest.raises(ValueError, match="Broken symlink"):
            door.analyze_case(dangling)
    summary = res.summary()
    assert summary["n_discovered"] == len(expected)
    assert summary["ignored"]["non_audio_files"] == len(ign["non_audio_files"])

    # Backward-compatible wrapper returns the same cases
    assert [c.case_id for c in door.discover_cases(door_dir)] == [c.case_id for c in res.cases]


def test_discover_case_json_config_errors_fail_loudly(tmp_path: Path):
    door_dir = tmp_path / "door"
    # Tracks mode with per-case keys cannot apply to many tracks -> explicit config_error case
    _touch(door_dir / "Bad Tracks" / "01. A.flac")
    (door_dir / "Bad Tracks" / "case.json").write_text(json.dumps({"mode": "tracks", "bpm": 128}), encoding="utf-8")
    # Conflicting mode/stems -> config_error
    _touch(door_dir / "Conflict" / "a.wav")
    (door_dir / "Conflict" / "case.json").write_text(json.dumps({"mode": "stems", "stems": False}), encoding="utf-8")
    # Explicit stems mode but only a master bounce -> discovery error (never silently a master case)
    _touch(door_dir / "No Stems" / "master.wav")
    (door_dir / "No Stems" / "case.json").write_text(json.dumps({"stems": True}), encoding="utf-8")
    # Invalid mode value (string or unhashable JSON list) -> config_error immediately during discovery (never TypeError!)
    _touch(door_dir / "Bogus Mode" / "master.wav")
    (door_dir / "Bogus Mode" / "case.json").write_text(json.dumps({"mode": "album"}), encoding="utf-8")
    _touch(door_dir / "Unhashable Mode" / "master.wav")
    (door_dir / "Unhashable Mode" / "case.json").write_text(json.dumps({"mode": []}), encoding="utf-8")
    # Malformed JSON -> config_error immediately during discovery (so run_list fails loudly!)
    _touch(door_dir / "Broken JSON" / "master.wav")
    (door_dir / "Broken JSON" / "case.json").write_text("{not valid json", encoding="utf-8")
    # Unknown key -> config_error immediately during discovery
    _touch(door_dir / "Bad Key" / "master.wav")
    (door_dir / "Bad Key" / "case.json").write_text(json.dumps({"bogus_opt": 1}), encoding="utf-8")
    # Nested empty folder with explicit tracks case.json -> empty_folder error (configured, so reported)
    _touch(door_dir / "Shelf" / "01. Real.flac")
    (door_dir / "Shelf" / "Empty Disc").mkdir(parents=True)
    (door_dir / "Shelf" / "Empty Disc" / "case.json").write_text(json.dumps({"mode": "tracks"}), encoding="utf-8")

    by_id = {c.case_id: c for c in door.discover_cases(door_dir)}
    assert by_id["Bad Tracks"].case_kind == "config_error"
    assert "tracks mode only accepts" in by_id["Bad Tracks"].discovery_error
    assert by_id["Conflict"].case_kind == "config_error"
    assert "conflicting" in by_id["Conflict"].discovery_error
    assert by_id["No Stems"].case_kind == "master_file"
    assert "declares stems mode" in by_id["No Stems"].discovery_error
    assert by_id["Bogus Mode"].case_kind == "config_error"
    assert "'mode' must be one of" in by_id["Bogus Mode"].discovery_error
    assert by_id["Unhashable Mode"].case_kind == "config_error"
    assert "'mode' must be one of" in by_id["Unhashable Mode"].discovery_error
    assert by_id["Broken JSON"].case_kind == "config_error"
    assert "Invalid JSON" in by_id["Broken JSON"].discovery_error
    assert by_id["Bad Key"].case_kind == "config_error"
    assert "Unknown keys" in by_id["Bad Key"].discovery_error
    assert by_id["Shelf/01. Real.flac"].case_kind == "album_track"
    assert by_id["Shelf/Empty Disc"].case_kind == "empty_folder"

    for cid in ("Bad Tracks", "Conflict", "No Stems", "Bogus Mode", "Unhashable Mode", "Broken JSON", "Bad Key", "Shelf/Empty Disc"):
        with pytest.raises(ValueError):
            door.analyze_case(by_id[cid])

    # run_list MUST fail loudly (exit 1, ok=False) on invalid/broken case.json (never FOUND / exit 0)
    code, payload = door.run_list(door_dir)
    assert code == 1 and payload["ok"] is False
    list_by_id = {c["case_id"]: c for c in payload["cases"]}
    for cid in ("Bogus Mode", "Unhashable Mode", "Broken JSON", "Bad Key"):
        assert list_by_id[cid]["status"] == "FAIL"
        assert list_by_id[cid]["failures"][0]["kind"] == "discovery_error"
    assert list_by_id["Shelf/01. Real.flac"]["status"] == "FOUND"
    assert payload["discovery"]["n_discovery_errors"] == 8


def test_case_id_and_golden_filename_portable_and_collision_free(tmp_path: Path):
    # Windows and POSIX relative paths normalize to the same POSIX case_id
    win = door.case_id_for_relpath(PureWindowsPath("Album\\Disc 1\\01. A.flac"))
    posix = door.case_id_for_relpath(PurePosixPath("Album/Disc 1/01. A.flac"))
    assert win == posix == "Album/Disc 1/01. A.flac"
    # NFD (macOS) and NFC spellings map to one case_id and one golden
    nfd = door.case_id_for_relpath(PurePosixPath("Cafe\u0301/01. Song.flac"))
    nfc = door.case_id_for_relpath(PurePosixPath("Caf\u00e9/01. Song.flac"))
    assert nfd == nfc
    assert door.golden_filename_for("Cafe\u0301/01. Song.flac") == door.golden_filename_for(nfc)

    # Legacy top-level names keep their exact golden file names
    assert door.golden_filename_for("solo_master.wav") == "solo_master.wav.json"
    assert door.golden_filename_for("stems_track") == "stems_track.json"
    assert door.golden_filename_for("track_[bold red]v1[dim].wav") == "track_[bold red]v1[dim].wav.json"

    # Separators / escape char / Windows-illegal chars never collide and never leak into file names
    ids = ["a/b.wav", "a\\b.wav", "a%2Fb.wav", "a%5Cb.wav", "a_b.wav", "a:b.wav", 'a"b?.wav', "a|b*<>.wav"]
    names = [door.golden_filename_for(i) for i in ids]
    assert len(set(names)) == len(ids)
    for name in names:
        assert not set(name) & set('/\\:*?"<>|')
        assert name.endswith(".json")
    assert door.golden_filename_for("a/b.wav") == "a%2Fb.wav.json"
    assert door.golden_filename_for("a\\b.wav") == "a%5Cb.wav.json"
    for i in ids:
        assert door._decode_golden_stem(door.golden_filename_for(i)[:-5]) == i

    # Windows reserved device names (with or without extensions) are escaped & reversible
    reserved_ids = ["CON", "con.wav", "PRN.flac", "AUX", "NUL.wav", "COM1.flac", "lpt9.aiff", "%43ON"]
    reserved_names = [door.golden_filename_for(i) for i in reserved_ids]
    assert len(set(reserved_names)) == len(reserved_ids)
    for rid, rname in zip(reserved_ids, reserved_names):
        first_seg = rname.split(".", 1)[0].upper()
        assert first_seg not in door._WINDOWS_RESERVED_NAMES, (rid, rname)
        assert door._decode_golden_stem(rname[:-5]) == rid

    # Nested ids stay directly inside .goldens/
    goldens = tmp_path / "door" / ".goldens"
    gp = door.golden_path_for(tmp_path / "door", "Artist - Album/Disc 1/01. A.flac")
    assert gp.parent == goldens
    assert gp.name == "Artist - Album%2FDisc 1%2F01. A.flac.json"
    with pytest.raises(ValueError):
        door.golden_path_for(tmp_path / "door", "")

    # Very long nested ids are hash-truncated deterministically below file-name limits
    long_a = "Charlotte De Witte - Discography/" + "Сканы " * 40 + "/01. A.flac"
    long_b = "Charlotte De Witte - Discography/" + "Сканы " * 40 + "/01. B.flac"
    na, nb = door.golden_filename_for(long_a), door.golden_filename_for(long_b)
    assert na != nb
    assert na == door.golden_filename_for(long_a)
    assert len(na.encode("utf-8")) <= 200 and len(nb.encode("utf-8")) <= 200
    assert "/" not in na and "\\" not in na

    # Case-insensitive & NFC-identical collisions are flagged loudly on every colliding case (never empty `with []`)
    mk = lambda cid: door.DoorCase(  # noqa: E731
        case_id=cid, path=tmp_path / cid, case_kind="album_track", stems_dir=None,
        master_path=tmp_path / cid, premaster_path=None, audio_files=(cid,),
    )
    flagged = door._flag_golden_name_collisions([mk("Album/Track.flac"), mk("Album/track.flac"), mk("Album/Other.flac")])
    assert "collision" in (flagged[0].discovery_error or "")
    assert "collision" in (flagged[1].discovery_error or "")
    assert flagged[2].discovery_error is None
    dup_same = door._flag_golden_name_collisions([mk("Album/Caf\u00e9.flac"), mk("Album/Caf\u00e9.flac")])
    assert "with []" not in (dup_same[0].discovery_error or "")
    assert "Caf\u00e9.flac" in (dup_same[0].discovery_error or "")


def test_select_cases_filter_glob_substring_and_max_per_dir(tmp_path: Path):
    _build_album_door(tmp_path)
    cases = door.discover_cases(tmp_path / "door")
    ids = lambda cs: [c.case_id for c in cs]  # noqa: E731

    # Case-insensitive substring
    disc1 = ids(door.select_cases(cases, filters=["disc 1"]))
    assert disc1 == [
        "(2013) Big Disco - Box (ALAC)/Disc 1/01. Alpha.m4a",
        "(2013) Big Disco - Box (ALAC)/Disc 1/02. Beta.m4a",
    ]
    # Glob on the relative path
    assert ids(door.select_cases(cases, filters=["*/Disc ?/01.*"])) == [
        "(2013) Big Disco - Box (ALAC)/Disc 1/01. Alpha.m4a",
        "(2013) Big Disco - Box (ALAC)/Disc 2/01. Gamma.m4a",
    ]
    # Brackets in real album names work as a literal substring (not only as a glob class)
    assert len(door.select_cases(cases, filters=["[24-44,1]"])) == 3
    # Windows-style backslash filters match POSIX case ids
    assert ids(door.select_cases(cases, filters=["Big Disco - Box (ALAC)\\Disc 2"])) == [
        "(2013) Big Disco - Box (ALAC)/Disc 2/01. Gamma.m4a",
    ]
    # Multiple filters: any match selects
    assert ids(door.select_cases(cases, filters=["solo", "Gamma"])) == [
        "(2013) Big Disco - Box (ALAC)/Disc 2/01. Gamma.m4a",
        "solo.wav",
    ]
    assert door.select_cases(cases, filters=["zzz-no-match"]) == []

    # max_per_dir keeps the first N (sorted) per parent folder; stem packs count in their parent
    sampled = ids(door.select_cases(cases, max_per_dir=1))
    assert "Artist - Album (2020) [24-44,1]/01. Intro.flac" in sampled
    assert "Artist - Album (2020) [24-44,1]/02. Kick It.flac" not in sampled
    assert "(2013) Big Disco - Box (ALAC)/Disc 1/01. Alpha.m4a" in sampled
    assert "(2013) Big Disco - Box (ALAC)/Disc 1/02. Beta.m4a" not in sampled
    assert "(2013) Big Disco - Box (ALAC)/Disc 2/01. Gamma.m4a" in sampled
    parents = [door._case_parent_key(c) for c in sampled]
    assert len(parents) == len(set(parents))
    assert len(door.select_cases(cases, max_per_dir=2)) > len(sampled)
    # Filter then sample
    assert ids(door.select_cases(cases, filters=["Big Disco"], max_per_dir=1)) == [
        "(2013) Big Disco - Box (ALAC)/Disc 1/01. Alpha.m4a",
        "(2013) Big Disco - Box (ALAC)/Disc 2/01. Gamma.m4a",
    ]
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            door.select_cases(cases, max_per_dir=bad)


def _write_album_audio_door(door_dir: Path) -> None:
    """Tiny real-audio door: a numbered 2-disc album plus a top-level stem pack."""
    k_st, b_st, l_st, master_st = _synth_kb_and_master()
    album = door_dir / "Synth Artist - Album [FLAC]"
    write_pcm24_wav(album / "Disc 1" / "01. First.wav", master_st, sr=SR)
    write_pcm24_wav(album / "Disc 1" / "02. Kick Bass Anthem.wav", master_st * 0.9, sr=SR)
    write_pcm24_wav(album / "Disc 2" / "01. Third.wav", master_st * 0.8, sr=SR)
    _touch(album / "Disc 1" / "Cover.jpg")
    _touch(album / "Disc 1" / "Disc 1.cue")
    _touch(door_dir / ".abc123.parts", b"partial download")
    _touch(door_dir / "refs alias", b"book\x00\x00\x00\x00mark")
    stems = door_dir / "pack"
    write_pcm24_wav(stems / "kick.wav", k_st, sr=SR)
    write_pcm24_wav(stems / "bass.wav", b_st, sr=SR)
    write_pcm24_wav(stems / "master.wav", master_st, sr=SR)


def test_cli_album_list_filter_max_per_dir_subset_check_and_orphans(tmp_path: Path):
    door_dir = tmp_path / "door"
    _write_album_audio_door(door_dir)
    d1a = "Synth Artist - Album [FLAC]/Disc 1/01. First.wav"
    d1b = "Synth Artist - Album [FLAC]/Disc 1/02. Kick Bass Anthem.wav"
    d2a = "Synth Artist - Album [FLAC]/Disc 2/01. Third.wav"

    # list: read-only dry run, pure JSON under FORCE_COLOR=1, never creates .goldens/
    r_list = _run_cli(["list", "--dir", str(door_dir), "--json", "-"], force_color=True)
    assert r_list.returncode == 0, (r_list.stdout, r_list.stderr)
    assert not _ANSI_RE.search(r_list.stdout)
    lst = json.loads(r_list.stdout)
    assert {c["case_id"]: c["case_kind"] for c in lst["cases"]} == {
        d1a: "album_track",
        d1b: "album_track",
        d2a: "album_track",
        "pack": "stems_and_master_folder",
    }
    assert lst["discovery"]["ignored"]["hidden_or_temp"] >= 1
    assert "refs alias" in lst["ignored_paths"]["non_audio_files"]
    assert not (door_dir / ".goldens").exists()
    r_list_h = _run_cli(["list", "--dir", str(door_dir)], force_color=True)
    assert r_list_h.returncode == 0
    plain_list = _ANSI_RE.sub("", r_list_h.stdout)
    assert "Discovery: 4 cases" in plain_list.replace("\n", " ")
    assert not (door_dir / ".goldens").exists()

    # Usage errors: --max-per-dir 0, empty --filter, list + --freeze; zero-match selection -> exit 2
    assert _run_cli(["list", "--dir", str(door_dir), "--max-per-dir", "0"]).returncode == 2
    assert _run_cli(["list", "--dir", str(door_dir), "--filter", " "]).returncode == 2
    assert _run_cli(["list", "--freeze", "--dir", str(door_dir)]).returncode == 2
    r_nomatch = _run_cli(["check", "--dir", str(door_dir), "--filter", "zzz", "--json", "-"], force_color=True)
    assert r_nomatch.returncode == 2
    assert "matched zero" in json.loads(r_nomatch.stdout)["error"]

    # Freeze only Disc 1 (filter) -> exactly two nested goldens with flat percent-encoded names
    r_f1 = _run_cli(["freeze", "--dir", str(door_dir), "--filter", "disc 1", "--json", "-"], force_color=True)
    assert r_f1.returncode == 0, (r_f1.stdout, r_f1.stderr)
    f1 = json.loads(r_f1.stdout)
    assert [c["case_id"] for c in f1["cases"]] == [d1a, d1b]
    assert f1["selection"]["n_selected"] == 2 and f1["selection"]["n_unselected"] == 2
    gold_names = sorted(p.name for p in (door_dir / ".goldens").iterdir())
    assert gold_names == [door.golden_filename_for(d1a), door.golden_filename_for(d1b)]
    assert json.loads((door_dir / ".goldens" / door.golden_filename_for(d1a)).read_text(encoding="utf-8"))["case_id"] == d1a

    # Freeze a different subset must NOT delete the Disc 1 goldens
    r_f2 = _run_cli(["freeze", "--dir", str(door_dir), "--filter", "pack", "--json", "-"])
    assert r_f2.returncode == 0, (r_f2.stdout, r_f2.stderr)
    assert json.loads(r_f2.stdout)["removed_stale_goldens"] == []
    assert len(list((door_dir / ".goldens").iterdir())) == 3
    # Sampled freeze (--max-per-dir) inside the filter scope must keep the unsampled Disc 1 golden too
    r_f2b = _run_cli(["freeze", "--dir", str(door_dir), "--filter", "Disc 1", "--max-per-dir", "1", "--json", "-"])
    assert r_f2b.returncode == 0, (r_f2b.stdout, r_f2b.stderr)
    f2b = json.loads(r_f2b.stdout)
    assert [c["case_id"] for c in f2b["cases"]] == [d1a]
    assert f2b["removed_stale_goldens"] == []
    assert (door_dir / ".goldens" / door.golden_filename_for(d1b)).is_file()
    assert len(list((door_dir / ".goldens").iterdir())) == 3

    # Subset check passes and does not flag unselected goldens as orphans
    r_c1 = _run_cli(["check", "--dir", str(door_dir), "--filter", "Disc 1", "--json", "-"], force_color=True)
    assert r_c1.returncode == 0, (r_c1.stdout, r_c1.stderr)
    c1 = json.loads(r_c1.stdout)
    assert [c["case_id"] for c in c1["cases"]] == [d1a, d1b]
    assert all(c["status"] == "PASS" and c["notes"] == [] for c in c1["cases"])
    assert c1["selection"]["n_goldens_not_checked"] == 1

    # --max-per-dir 1 sampling: one case per folder; the unfrozen Disc 2 track honestly fails missing_golden
    r_s = _run_cli(["check", "--dir", str(door_dir), "--max-per-dir", "1", "--json", "-"], force_color=True)
    assert r_s.returncode == 1
    s = json.loads(r_s.stdout)
    by_s = {c["case_id"]: c for c in s["cases"]}
    assert set(by_s) == {d1a, d2a, "pack"}
    assert by_s[d1a]["status"] == "PASS" and by_s["pack"]["status"] == "PASS"
    assert [f["kind"] for f in by_s[d2a]["failures"]] == ["missing_golden"]
    assert not any(c["case_kind"] == "missing_audio_case" for c in s["cases"])

    # Full check: Disc 2 missing golden, everything else passes
    r_full = _run_cli(["check", "--dir", str(door_dir), "--json", "-"])
    by_full = {c["case_id"]: c for c in json.loads(r_full.stdout)["cases"]}
    assert r_full.returncode == 1
    assert by_full[d1b]["status"] == "PASS"
    assert [f["kind"] for f in by_full[d2a]["failures"]] == ["missing_golden"]

    # Remove a filtered track: in-scope filter flags the orphan; an out-of-scope filter does not
    (door_dir / "Synth Artist - Album [FLAC]" / "Disc 1" / "02. Kick Bass Anthem.wav").unlink()
    r_orph = _run_cli(["check", "--dir", str(door_dir), "--filter", "Disc 1", "--json", "-"], force_color=True)
    assert r_orph.returncode == 1
    by_o = {c["case_id"]: c for c in json.loads(r_orph.stdout)["cases"]}
    assert by_o[d1b]["case_kind"] == "missing_audio_case"
    assert by_o[d1a]["status"] == "PASS"
    r_other = _run_cli(["check", "--dir", str(door_dir), "--filter", "pack", "--json", "-"])
    assert r_other.returncode == 0, (r_other.stdout, r_other.stderr)
    assert [c["case_id"] for c in json.loads(r_other.stdout)["cases"]] == ["pack"]
    # Orphans are still reported under --max-per-dir sampling (the audio is gone from disk entirely)
    r_s2 = _run_cli(["check", "--dir", str(door_dir), "--max-per-dir", "1", "--filter", "Disc", "--json", "-"])
    by_s2 = {c["case_id"]: c for c in json.loads(r_s2.stdout)["cases"]}
    assert by_s2[d1b]["case_kind"] == "missing_audio_case"

    # Human output under FORCE_COLOR=1 shows nested ids verbatim and the selection summary
    r_h = _run_cli(["check", "--dir", str(door_dir), "--filter", "Disc 1"], force_color=True)
    plain = _ANSI_RE.sub("", r_h.stdout).replace("\n", " ")
    assert "Selection:" in plain
    assert "MarkupError" not in r_h.stderr

    # Full freeze now removes only the true orphan golden
    r_f3 = _run_cli(["freeze", "--dir", str(door_dir), "--json", "-"])
    assert r_f3.returncode == 0, (r_f3.stdout, r_f3.stderr)
    assert json.loads(r_f3.stdout)["removed_stale_goldens"] == [door.golden_filename_for(d1b)]


def _release_qc(gates: dict[str, str], encoders: object = "__absent__") -> dict:
    rel = {
        "passed": all(v != "fail" for v in gates.values()),
        "core_passed": all(v != "fail" for v in gates.values()),
        "sub_mono_tier": "clean",
        "checks": {k: v != "fail" for k, v in gates.items()},
        "gate_details": [{"id": k, "status": v, "passed": v != "fail"} for k, v in gates.items()],
    }
    if encoders != "__absent__":
        rel["codec_encoders_used"] = encoders
    return rel


def test_release_qc_codec_encoders_info_and_warn_fail_flips():
    report = {"mode": "quick", "prescriptions": []}
    base_gates = {"true_peak_within_ceiling": "pass", "sub_mono_safe": "warn", "codec_aac_roundtrip": "pass"}
    enc = {"opus": "libopus", "aac": "libfdk_aac", "vorbis": None}
    g = door.extract_golden(report, case_id="a", case_kind="album_track", audio_files=["a.flac"],
                            release_qc=_release_qc(base_gates, enc), profile="distrokid", check_codecs=True)
    assert g["release_qc"]["codec_encoders_used"] == {"aac": "libfdk_aac", "opus": "libopus", "vorbis": None}
    assert list(g["release_qc"]["codec_encoders_used"]) == ["aac", "opus", "vorbis"]
    assert g["release_qc"]["gate_statuses"]["sub_mono_safe"] == "warn"
    door.validate_golden_schema(g)

    same = copy.deepcopy(g)
    assert door.compare_snapshots(g, same) == []
    assert door.informational_notes(g, same) == []

    # Encoder change is informational only (no failure), but explicitly reported
    c_enc = copy.deepcopy(g)
    c_enc["release_qc"]["codec_encoders_used"] = {"aac": "aac", "opus": "libopus", "vorbis": None}
    assert door.compare_snapshots(g, c_enc) == []
    notes = door.informational_notes(g, c_enc)
    assert [n["kind"] for n in notes] == ["codec_encoders_changed"]
    assert "libfdk_aac" in notes[0]["detail"]

    # Old golden without the field vs new current with it -> tracking note, not a failure
    old = copy.deepcopy(g)
    del old["release_qc"]["codec_encoders_used"]
    assert door.compare_snapshots(old, g) == []
    assert [n["kind"] for n in door.informational_notes(old, g)] == ["codec_encoders_tracking_changed"]

    # List-shaped encoders are normalized (sorted) too
    g_list = door.extract_golden(report, case_id="a", case_kind="album_track", audio_files=["a.flac"],
                                 release_qc=_release_qc(base_gates, ["libopus", "aac"]))
    assert g_list["release_qc"]["codec_encoders_used"] == ["aac", "libopus"]

    # warn -> fail, pass -> warn, fail -> warn flips all fail loudly
    for gate, new_status in (("sub_mono_safe", "fail"), ("true_peak_within_ceiling", "warn"), ("codec_aac_roundtrip", "warn")):
        flipped = dict(base_gates, **{gate: new_status})
        cur = door.extract_golden(report, case_id="a", case_kind="album_track", audio_files=["a.flac"],
                                  release_qc=_release_qc(flipped, enc), profile="distrokid", check_codecs=True)
        fails = door.compare_snapshots(g, cur)
        assert any(f["kind"] == "severity_flip" and f["field"] == f"release_qc.gate_statuses.{gate}" for f in fails), gate
    g_fail = door.extract_golden(report, case_id="a", case_kind="album_track", audio_files=["a.flac"],
                                 release_qc=_release_qc(dict(base_gates, sub_mono_safe="fail"), enc),
                                 profile="distrokid", check_codecs=True)
    back = door.compare_snapshots(g_fail, g)
    assert any(f["field"] == "release_qc.gate_statuses.sub_mono_safe" and f["golden"] == "fail" and f["current"] == "warn" for f in back)

    # Malformed inputs fail loudly instead of being dropped
    bad_rel = _release_qc(base_gates, enc)
    bad_rel["gate_details"].append({"id": "orphan_gate"})
    with pytest.raises(ValueError, match="missing 'id' or 'status'"):
        door.extract_golden(report, case_id="a", case_kind="album_track", audio_files=["a.flac"], release_qc=bad_rel)
    with pytest.raises(ValueError, match="codec_encoders_used"):
        door.extract_golden(report, case_id="a", case_kind="album_track", audio_files=["a.flac"],
                            release_qc=_release_qc(base_gates, 5))
    corrupt = copy.deepcopy(g)
    corrupt["release_qc"]["codec_encoders_used"] = {"aac": 7}
    with pytest.raises(door.CorruptGoldenError, match="codec_encoders_used"):
        door.validate_golden_schema(corrupt)

    # true_peak_tier and codec_encoder_probe_error (added in v0.6.2 master_qc)
    rel_v62 = _release_qc(base_gates, enc)
    rel_v62["true_peak_tier"] = "warn"
    rel_v62["codec_encoder_probe_error"] = None
    g_v62 = door.extract_golden(
        report, case_id="a", case_kind="album_track", audio_files=["a.flac"],
        release_qc=rel_v62, profile="distrokid", check_codecs=True,
    )
    assert g_v62["release_qc"]["true_peak_tier"] == "warn"
    assert g_v62["release_qc"]["codec_encoder_probe_error"] is None
    door.validate_golden_schema(g_v62)
    # Old golden without true_peak_tier / codec_encoder_probe_error still passes cleanly when probe_error is None,
    # and surfaces true_peak_tier_tracking_changed as an explicit informational note
    assert door.compare_snapshots(g, g_v62) == []
    tpt_notes = door.informational_notes(g, g_v62)
    assert [n["kind"] for n in tpt_notes] == ["true_peak_tier_tracking_changed"]

    # true_peak_tier flip (warn -> fail) fails loudly
    c_tp_tier = copy.deepcopy(g_v62)
    c_tp_tier["release_qc"]["true_peak_tier"] = "fail"
    f_tp_tier = door.compare_snapshots(g_v62, c_tp_tier)
    assert any(f["kind"] == "severity_flip" and f["field"] == "release_qc.true_peak_tier" for f in f_tp_tier)

    # codec_encoder_probe_error appearing fails loudly (zero silent fallback!)
    c_probe_err = copy.deepcopy(g_v62)
    c_probe_err["release_qc"]["codec_encoder_probe_error"] = "ffmpeg -encoders timed out"
    f_probe = door.compare_snapshots(g_v62, c_probe_err)
    assert any(f["kind"] == "codec_probe_error" and f["field"] == "release_qc.codec_encoder_probe_error" for f in f_probe)
    # Identical non-null codec_encoder_probe_error in BOTH golden and current must STILL fail loudly!
    f_probe_same = door.compare_snapshots(c_probe_err, copy.deepcopy(c_probe_err))
    assert any(
        f["kind"] == "codec_probe_error"
        and f["field"] == "release_qc.codec_encoder_probe_error"
        and "active" in f["detail"]
        for f in f_probe_same
    )
    # Non-null codec_encoder_probe_error cleared since golden also fails loudly (must re-freeze)
    f_probe_cleared = door.compare_snapshots(c_probe_err, g_v62)
    assert any(
        f["kind"] == "codec_probe_error"
        and f["field"] == "release_qc.codec_encoder_probe_error"
        and "cleared" in f["detail"]
        for f in f_probe_cleared
    )
    # Even against an older golden lacking the key, a real probe error must fail loudly
    f_probe_old = door.compare_snapshots(g, c_probe_err)
    assert any(f["kind"] == "codec_probe_error" and f["field"] == "release_qc.codec_encoder_probe_error" for f in f_probe_old)

    # Corrupt types for true_peak_tier / codec_encoder_probe_error rejected
    bad_tpt = copy.deepcopy(g_v62)
    bad_tpt["release_qc"]["true_peak_tier"] = 123
    with pytest.raises(door.CorruptGoldenError, match="true_peak_tier"):
        door.validate_golden_schema(bad_tpt)
    bad_pe = copy.deepcopy(g_v62)
    bad_pe["release_qc"]["codec_encoder_probe_error"] = ["err"]
    with pytest.raises(door.CorruptGoldenError, match="codec_encoder_probe_error"):
        door.validate_golden_schema(bad_pe)


def test_render_human_windows_backslashes_and_rich_tags():
    """Text-based Rich rendering must preserve Windows trailing backslashes, brackets, and :100: verbatim."""
    wide = door.Console(width=240, force_terminal=True, record=True)
    door._render_human(
        {
            "mode": "check",
            "door_dir": r"C:\Tracks\[WIP]\\",
            "ok": True,
            "n_cases": 1,
            "n_passed": 1,
            "n_failed": 0,
            "cases": [{
                "case_id": r"Artist [bold]\Disc 1\01. Track.flac",
                "case_kind": "album_track",
                "status": "PASS",
                "golden_path": r".goldens/a.json",
                "failures": [],
                "notes": [{"kind": "codec_encoders_changed", "detail": r"trailing \[/dim] :100:"}],
            }],
        },
        wide,
    )
    plain = _ANSI_RE.sub("", wide.export_text())
    assert r"C:\Tracks\[WIP]\\" in plain
    assert r"trailing \[/dim] :100:".replace(" ", "") in _table_column_text(plain, 3).replace(" ", "")
    assert "💯" not in plain

    err_con = door.Console(width=240, force_terminal=True, record=True)
    door._render_human(
        {"mode": "check", "error": r"Missing C:\Door\\", "hint": r"Check [/bold red] :100:"},
        err_con,
    )
    err_plain = _ANSI_RE.sub("", err_con.export_text())
    assert r"Missing C:\Door\\" in err_plain
    assert r"Check [/bold red] :100:" in err_plain
    assert "💯" not in err_plain

    # Discovery errors are visibly surfaced in human output
    disc_con = door.Console(width=240, force_terminal=True, record=True)
    door._render_human(
        {
            "mode": "list",
            "door_dir": str(Path("door")),
            "ok": False,
            "n_cases": 1,
            "n_passed": 0,
            "n_failed": 1,
            "discovery": {
                "n_discovered": 1,
                "case_kinds": {"config_error": 1},
                "n_discovery_errors": 2,
                "ignored": {"hidden_or_temp": 0, "non_audio_files": 0, "non_audio_dirs": 0, "duplicate_or_looping_dirs": 0},
            },
            "cases": [{
                "case_id": "bad",
                "case_kind": "config_error",
                "status": "FAIL",
                "golden_path": ".goldens/bad.json",
                "failures": [{"kind": "discovery_error", "detail": "broken"}],
            }],
        },
        disc_con,
    )
    assert "[2 discovery errors]" in _ANSI_RE.sub("", disc_con.export_text())


def test_subset_freeze_preserves_goldens_when_unselected_discovery_errors_exist(tmp_path: Path):
    """Unselected discovery errors (e.g. broken case.json / unreadable subtree) must never trigger stale-golden unlinking."""
    door_dir = tmp_path / "door"
    _, _, _, master_st = _synth_kb_and_master()
    write_pcm24_wav(door_dir / "Album A" / "01. Good.wav", master_st, sr=SR)
    write_pcm24_wav(door_dir / "Album B" / "01. Hidden.wav", master_st * 0.9, sr=SR)

    code_f, _ = door.run_freeze(door_dir)
    assert code_f == 0
    hidden_golden = door.golden_path_for(door_dir, "Album B/01. Hidden.wav")
    assert hidden_golden.is_file()

    # Break Album B with a bad case.json -> discovery emits 1 config_error and hides Album B/01. Hidden.wav
    (door_dir / "Album B" / "case.json").write_text("{broken", encoding="utf-8")
    # Subset freeze on "01." selects ONLY Album A/01. Good.wav (n_failed == 0), while Album B's error is unselected
    code_sub, sub_payload = door.run_freeze(door_dir, filters=["01."])
    assert code_sub == 0
    assert sub_payload["discovery"]["n_discovery_errors"] == 1
    assert sub_payload["removed_stale_goldens"] == []
    assert hidden_golden.is_file()


def test_nfd_golden_filenames_preserved_on_freeze_and_check(tmp_path: Path, monkeypatch):
    """NFD-decomposed golden filenames (macOS HFS+) must match NFC case_ids in freeze and check."""
    door_dir = tmp_path / "door"
    _, _, _, master_st = _synth_kb_and_master()
    nfc_album = "Caf\u00e9"
    write_pcm24_wav(door_dir / nfc_album / "01. Track.wav", master_st, sr=SR)
    cid = f"{nfc_album}/01. Track.wav"

    code_f, _ = door.run_freeze(door_dir)
    assert code_f == 0
    gpath = door.golden_path_for(door_dir, cid)
    assert gpath.is_file()

    # Simulate an HFS+ volume whose directory listing returns NFD-decomposed filenames
    orig_list = door._list_golden_files
    nfd_name = gpath.name.replace("\u00e9", "e\u0301")
    assert nfd_name != gpath.name

    def _nfd_list(gdir: Path) -> list[Path]:
        files = orig_list(gdir)
        return [p.with_name(nfd_name) if p.name == gpath.name else p for p in files]

    # On macOS APFS, open(nfd_path) resolves to the same inode; on byte-exact POSIX/Linux,
    # create a real NFD-named file if distinct so read/unlink works cleanly on every OS.
    nfd_path = gpath.with_name(nfd_name)
    if not nfd_path.exists():
        gpath.rename(nfd_path)

    monkeypatch.setattr(door, "_list_golden_files", _nfd_list)

    # Check must NOT report missing_audio_case and must PASS
    code_c, chk = door.run_check(door_dir)
    assert code_c == 0, chk
    assert not any(c["case_kind"] == "missing_audio_case" for c in chk["cases"])
    assert chk["n_passed"] == 1

    # Re-freeze must NOT unlink the golden it just wrote
    code_f2, frz = door.run_freeze(door_dir)
    assert code_f2 == 0, frz
    assert frz["removed_stale_goldens"] == []
    assert nfd_path.exists() or gpath.exists()


def test_stems_case_json_subtree_accounting_and_real_dir_precedence(tmp_path: Path):
    door_dir = tmp_path / "door"
    # 1. case.json stems folder with non-audio subdir (recorded) vs nested audio subdir (fails loudly)
    clean_stems = door_dir / "clean_stems"
    _touch(clean_stems / "kick.wav")
    _touch(clean_stems / "bass.wav")
    _touch(clean_stems / "Artwork" / "cover.jpg")
    (clean_stems / "case.json").write_text(json.dumps({"mode": "stems"}), encoding="utf-8")

    nested_stems = door_dir / "nested_stems"
    _touch(nested_stems / "kick.wav")
    _touch(nested_stems / "bass.wav")
    _touch(nested_stems / "Extra" / "bonus.wav")
    (nested_stems / "case.json").write_text(json.dumps({"mode": "stems"}), encoding="utf-8")

    # 2. Real directory takes precedence over an alphabetically earlier symlink to the same directory
    real_album = door_dir / "zzz_real_album"
    _touch(real_album / "01. Real.flac")
    sym_ok = _try_symlink(door_dir / "aaa_alias", real_album, target_is_directory=True)

    res = door.discover(door_dir)
    by_id = {c.case_id: c for c in res.cases}
    ign = res.ignored_paths()

    assert by_id["clean_stems"].discovery_error is None
    assert "clean_stems/Artwork" in ign["non_audio_dirs"]
    assert by_id["nested_stems"].discovery_error is not None
    assert "nested_stems/Extra" in by_id["nested_stems"].discovery_error
    with pytest.raises(ValueError, match="nested_stems/Extra"):
        door.analyze_case(by_id["nested_stems"])

    if sym_ok:
        assert "zzz_real_album/01. Real.flac" in by_id
        assert "aaa_alias/01. Real.flac" not in by_id
        assert "aaa_alias" in ign["duplicate_or_looping_dirs"]


def test_real_check_release_readiness_end_to_end_golden_pipeline(tmp_path: Path):
    """Exercise real check_release_readiness -> extract_golden -> validate_golden_schema -> compare_snapshots."""
    _, _, _, master_st = _synth_kb_and_master()
    wav_path = tmp_path / "real_master.wav"
    write_pcm24_wav(wav_path, master_st, sr=SR)

    rel_club = door.check_release_readiness(wav_path, target="club", check_codecs=False)
    snap_club = door.extract_golden(
        {"mode": "quick", "prescriptions": []},
        case_id="real_master.wav",
        case_kind="master_file",
        audio_files=["real_master.wav"],
        release_qc=rel_club,
        profile="club",
        check_codecs=False,
    )
    door.validate_golden_schema(snap_club)
    assert snap_club["release_qc"]["true_peak_tier"] in ("pass", "warn", "fail")
    assert snap_club["release_qc"]["codec_encoder_probe_error"] is None
    assert door.compare_snapshots(snap_club, copy.deepcopy(snap_club)) == []

    rel_dk = door.check_release_readiness(wav_path, target="distrokid", check_codecs=True)
    snap_dk = door.extract_golden(
        {"mode": "quick", "prescriptions": []},
        case_id="real_master.wav",
        case_kind="master_file",
        audio_files=["real_master.wav"],
        release_qc=rel_dk,
        profile="distrokid",
        check_codecs=True,
    )
    door.validate_golden_schema(snap_dk)
    assert isinstance(snap_dk["release_qc"]["codec_encoders_used"], dict)
    assert set(snap_dk["release_qc"]["codec_encoders_used"]) == {"aac_256k", "vorbis_160k", "opus_160k"}
    assert snap_dk["release_qc"]["true_peak_tier"] in ("pass", "warn", "fail")
    assert door.compare_snapshots(snap_dk, copy.deepcopy(snap_dk)) == []
    assert door.informational_notes(snap_dk, copy.deepcopy(snap_dk)) == []
