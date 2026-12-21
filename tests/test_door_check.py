"""Unit & integration tests for scripts/door_check.py (Tier 2 local real-audio regression harness)."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
from pathlib import Path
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
