"""Comprehensive tests for Wave 2 (v0.6.0 Foundations): V4 Indexed Workspace + Windows Lock + V1 Clip Caching & Staleness."""

from __future__ import annotations

import errno
import json
import math
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from rich.console import Console
from typer.testing import CliRunner

from dropcheck.cli import main as cli_main
from dropcheck.cli.main import app as cli_app
from dropcheck.core import doctor as dr
from dropcheck.core import workspace as ws_mod
from dropcheck.core.blind_ab import create_blind_session
from dropcheck.core.cancel import JobCancelledError
from dropcheck.core.io import load_audio, write_pcm24_wav
from dropcheck.core.workspace import (
    DEFAULT_MAX_SNAPSHOTS,
    INDEX_VERSION,
    MAX_SNAPSHOTS_ENV,
    CorruptWorkspaceError,
    IncompatibleWorkspaceVersionError,
    WorkspaceStore,
    is_master_stale,
    is_safe_snap_id,
    resolve_ab_audio,
    snapshot_summary,
)
from dropcheck.web.app import create_app

SR = 48000
runner = CliRunner()


def _synth_master(
    bpm: float = 142.0,
    beats: int = 16,
    *,
    bass_amp: float = 0.35,
    high_amp: float = 0.05,
    high_freq: float = 2400.0,
    gain: float = 0.65,
) -> np.ndarray:
    """Synthesize a deterministic 4-on-the-floor kick/bass + selectable high-frequency signature."""
    spb = 60.0 * SR / bpm
    n = int(round(beats * spb))
    q = int(round(spb / 4.0))
    mono = np.zeros(n, dtype=np.float64)
    for bi in range(beats):
        s0 = int(round(bi * spb))
        spb_i = int(round(spb))
        t = np.arange(spb_i, dtype=np.float64) / SR
        e = min(n, s0 + spb_i)
        click = 0.45 * np.exp(-t / 0.0018) * np.sin(2.0 * math.pi * 3500.0 * t)
        kick = click + 0.42 * np.where(t < 0.19, np.exp(-np.maximum(0.0, t - 0.08) / 0.06), 0.0) * np.cos(
            2.0 * math.pi * 49.0 * t
        )
        bass = bass_amp * np.where(t >= q / SR, 1.0, 0.0) * np.cos(2.0 * math.pi * 49.0 * t)
        high = high_amp * np.sin(2.0 * math.pi * high_freq * t)
        mono[s0:e] += (kick + bass + high)[: e - s0]
    stereo = np.column_stack([mono, mono]) * gain
    return stereo


def _fake_report(lufs: float = -8.5, bpm: float | None = 142.0, tp: float = -1.0, bpm_confident: bool = True) -> dict:
    return {
        "bpm": bpm,
        "bpm_confident": bpm_confident,
        "master_ebur128": {"lufs": lufs, "true_peak_db": tp, "lra": 4.2, "plr_db": round(tp - lufs, 2)},
        "phase": {"handoff_phase_deg": 4.5, "handoff_phase_signed_deg": 4.5, "status": "PASS"},
        "limiter_gr": {"peak_gr_db": 1.8},
        "prescriptions": [],
        "ear_check_required": True,
    }


def _tree_snapshot(root: Path) -> list[tuple[str, bool, bytes | None]]:
    """Capture complete directory state for proving zero filesystem mutation."""
    if not root.exists():
        return []
    out: list[tuple[str, bool, bytes | None]] = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_file():
            out.append((rel, True, p.read_bytes()))
        else:
            out.append((rel, False, None))
    return out


def _band_energy_ratio(audio: np.ndarray, sr: int = SR) -> float:
    """Return high-band (1500-4000 Hz) to low-band (30-120 Hz) RMS energy ratio."""
    mono = np.mean(audio, axis=1)
    spec = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    low = float(np.sum(spec[(freqs >= 30.0) & (freqs <= 120.0)])) + 1e-18
    high = float(np.sum(spec[(freqs >= 1500.0) & (freqs <= 4000.0)])) + 1e-18
    return high / low


# ========================================================================== V4: Indexed storage, retention, migration


def test_indexed_layout_atomic_writes_and_revision(tmp_path: Path):
    ws = tmp_path / "ws"
    store = WorkspaceStore(ws)
    assert store.max_snapshots == DEFAULT_MAX_SNAPSHOTS
    assert store.revision() == (0, 0)
    assert store.count() == 0
    assert store.list_snapshots() == []
    assert store.list_summaries() == []
    assert store.latest_snapshot() is None

    s1 = store.append_snapshot(_fake_report(lufs=-9.0), label="bounce_1", source="cli")
    rev1 = store.revision()
    assert rev1 != (0, 0)
    assert (ws / "index.json").is_file()
    assert not (ws / "snapshots.json").exists()
    assert (ws / "snapshots" / f"{s1['id']}.json").is_file()
    assert not list(ws.rglob("*.tmp"))

    # index.json must stay lightweight (no embedded full `report` dicts!)
    idx = json.loads((ws / "index.json").read_text(encoding="utf-8"))
    assert idx["version"] == INDEX_VERSION
    assert idx["order"] == [s1["id"]]
    assert "report" not in idx["entries"][s1["id"]]
    assert idx["entries"][s1["id"]]["lufs"] == -9.0

    s2 = store.append_snapshot(_fake_report(lufs=-7.5), label="bounce_2", source="watch")
    rev2 = store.revision()
    assert rev2 != rev1
    assert store.count() == 2
    assert [s["id"] for s in store.list_snapshots()] == [s1["id"], s2["id"]]
    assert [s["id"] for s in store.list_summaries()] == [s1["id"], s2["id"]]
    assert store.latest_snapshot()["id"] == s2["id"]
    assert store.get_snapshot(s1["id"])["report"]["master_ebur128"]["lufs"] == -9.0
    assert store.get_snapshot("../escape") is None
    assert store.get_snapshot("missing_id") is None


def test_snap_id_strict_allowlist():
    for good in ("a", "snap_01_abcd", "v1.0-final", "Mix_2"):
        assert is_safe_snap_id(good) is True, good
    for bad in ("", ".", "..", "../evil", "a/b", "a\\b", "a:b", "snap.", "a..b", "CON", "nul.txt", "COM1", "lpt9.json", "-dash", "bad space"):
        assert is_safe_snap_id(bad) is False, bad


def test_retention_cap_prunes_oldest_json_and_cached_clips(tmp_path: Path, monkeypatch):
    ws = tmp_path / "cap_ws"
    master = tmp_path / "master.wav"
    write_pcm24_wav(master, _synth_master(gain=0.6), sr=SR)

    store = WorkspaceStore(ws, max_snapshots=3)
    ids: list[str] = []
    for i in range(5):
        entry = store.append_snapshot(
            _fake_report(lufs=-10.0 + i),
            label=f"v{i + 1}",
            master_path=master,
        )
        ids.append(entry["id"])

    # Only the newest 3 remain in index, snapshots/, and clips/
    assert store.count() == 3
    remaining_ids = [s["id"] for s in store.list_summaries()]
    assert remaining_ids == ids[2:]

    for pruned_id in ids[:2]:
        assert not (ws / "snapshots" / f"{pruned_id}.json").exists()
        assert not (ws / "clips" / f"{pruned_id}.wav").exists()
    for kept_id in ids[2:]:
        assert (ws / "snapshots" / f"{kept_id}.json").is_file()
        assert (ws / "clips" / f"{kept_id}.wav").is_file()

    # Original user master file must NEVER be deleted by retention pruning
    assert master.is_file()

    # Sequence numbers kept advancing monotonically (snap_04, snap_05)
    assert ids[3].startswith("snap_04_")
    assert ids[4].startswith("snap_05_")

    # Env var DROPCHECK_MAX_SNAPSHOTS works and rejects invalid values explicitly
    monkeypatch.setenv(MAX_SNAPSHOTS_ENV, "2")
    env_store = WorkspaceStore(tmp_path / "env_ws")
    assert env_store.max_snapshots == 2
    for i in range(4):
        env_store.append_snapshot(_fake_report(lufs=-9.0 + i), label=f"e{i}")
    assert env_store.count() == 2

    monkeypatch.setenv(MAX_SNAPSHOTS_ENV, "none")
    assert WorkspaceStore(tmp_path / "unlim_ws").max_snapshots is None

    for bad_env in ("0", "-3", "not_a_number"):
        monkeypatch.setenv(MAX_SNAPSHOTS_ENV, bad_env)
        with pytest.raises(ValueError, match=MAX_SNAPSHOTS_ENV):
            WorkspaceStore(tmp_path / "bad_env_ws")

    for bad_arg in (0, -5, True, "5"):
        with pytest.raises(ValueError, match="max_snapshots"):
            WorkspaceStore(tmp_path / "bad_arg_ws", max_snapshots=bad_arg)


def test_legacy_snapshots_json_atomic_migration_and_monotonic_seq(tmp_path: Path, monkeypatch):
    ws = tmp_path / "legacy_ws"
    ws.mkdir()
    # Simulate prior deletions (snap_01 and snap_05): next_seq must advance to 6, never go backwards to 3!
    legacy_payload = {
        "snap_01_aaaa": {
            "id": "wrong_id_normalized",
            "label": "legacy_v1",
            "created_at": 1000.0,
            "source": "cli",
            "master_path": None,
            "stems_dir": None,
            "prev_snapshot_id": None,
            "prev_label": None,
            "diff_vs_prev": None,
            "report": _fake_report(lufs=-10.0),
        },
        "snap_05_bbbb": {
            "label": "legacy_v5",
            "created_at": 2000.0,
            "source": "ui",
            "master_path": None,
            "stems_dir": None,
            "prev_snapshot_id": "snap_01_aaaa",
            "prev_label": "legacy_v1",
            "diff_vs_prev": None,
            "report": _fake_report(lufs=-8.5),
        },
    }
    (ws / "snapshots.json").write_text(json.dumps(legacy_payload, indent=2), encoding="utf-8")

    store = WorkspaceStore(ws)
    assert store.revision() != (0, 0)

    loaded = store.load_all()
    assert list(loaded.keys()) == ["snap_01_aaaa", "snap_05_bbbb"]
    assert loaded["snap_01_aaaa"]["id"] == "snap_01_aaaa"
    assert loaded["snap_05_bbbb"]["id"] == "snap_05_bbbb"
    assert loaded["snap_05_bbbb"]["report"]["master_ebur128"]["lufs"] == -8.5

    # Migration materialized index.json + snapshots/<id>.json and archived snapshots.json
    assert (ws / "index.json").is_file()
    assert (ws / "snapshots" / "snap_01_aaaa.json").is_file()
    assert (ws / "snapshots" / "snap_05_bbbb.json").is_file()
    assert not (ws / "snapshots.json").exists()
    assert (ws / "snapshots.legacy.json").is_file()

    # Subsequent append continues sequence monotonically at snap_06_ and auto-diffs against legacy_v5
    s6 = store.append_snapshot(_fake_report(lufs=-7.0), label="v6")
    assert s6["id"].startswith("snap_06_")
    assert s6["prev_snapshot_id"] == "snap_05_bbbb"
    assert s6["prev_label"] == "legacy_v5"
    assert s6["diff_vs_prev"] is not None

    # Failed archive os.replace during migration must raise explicitly (zero silent fallback)
    ws_fail = tmp_path / "mig_fail_ws"
    ws_fail.mkdir()
    (ws_fail / "snapshots.json").write_text(json.dumps({"s1": {"id": "s1"}}), encoding="utf-8")
    real_replace = os.replace

    def _fail_legacy_archive(src, dst):
        if Path(src).name == "snapshots.json":
            raise PermissionError("busy")
        return real_replace(src, dst)

    monkeypatch.setattr(ws_mod.os, "replace", _fail_legacy_archive)
    with pytest.raises(OSError, match="failed to archive legacy"):
        WorkspaceStore(ws_fail).load_all()


@pytest.mark.parametrize(
    "bad_index",
    [
        "{broken json",
        "[1, 2, 3]",
        json.dumps({"version": 1, "order": [], "entries": {}}),
        json.dumps({"version": INDEX_VERSION, "order": ["a"], "entries": {}}),
        json.dumps({"version": INDEX_VERSION, "order": ["a"], "entries": {"a": {}}}),
        json.dumps({"version": INDEX_VERSION, "order": ["a"], "entries": {"a": {"id": "b"}}}),
        json.dumps({"version": INDEX_VERSION, "order": ["../evil"], "entries": {"../evil": {"id": "../evil"}}}),
        json.dumps({"version": INDEX_VERSION, "order": ["a", "a"], "entries": {"a": {"id": "a"}}}),
    ],
)
def test_corrupt_index_json_quarantined_and_recovers(tmp_path: Path, bad_index: str):
    ws = tmp_path / "bad_idx"
    ws.mkdir()
    (ws / "index.json").write_text(bad_index, encoding="utf-8")

    # doctor reports FAIL with quarantine note on every corrupt index shape (including empty `{}` entry!)
    doc_r = dr.check_workspace_state(ws)
    assert doc_r.status == dr.FAIL and doc_r.hint == dr._QUARANTINE_NOTE

    store = WorkspaceStore(ws)
    with pytest.raises(CorruptWorkspaceError, match="quarantined"):
        store.load_all()

    backups = list(ws.glob("index.corrupt-*.json"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == bad_index
    assert not (ws / "index.json").exists()
    assert store.load_all() == {}


def test_newer_index_version_never_quarantined_and_honest_quarantine_failure(tmp_path: Path, monkeypatch):
    # 1. Newer schema version (version > INDEX_VERSION) must NOT be quarantined!
    ws = tmp_path / "future_ws"
    ws.mkdir()
    future_payload = json.dumps({"version": INDEX_VERSION + 1, "order": [], "entries": {}})
    (ws / "index.json").write_text(future_payload, encoding="utf-8")

    before = _tree_snapshot(ws)
    doc_r = dr.check_workspace_state(ws)
    assert doc_r.status == dr.FAIL
    assert doc_r.hint == dr._NEWER_VERSION_NOTE
    assert _tree_snapshot(ws) == before

    with pytest.raises(IncompatibleWorkspaceVersionError, match="Upgrade dropcheck"):
        WorkspaceStore(ws).load_all()
    assert (ws / "index.json").read_text(encoding="utf-8") == future_payload
    assert not list(ws.glob("index.corrupt-*.json"))

    # 2. If os.replace fails during quarantine, CorruptWorkspaceError must report that honestly!
    ws_q = tmp_path / "q_fail"
    ws_q.mkdir()
    (ws_q / "index.json").write_text("{corrupt", encoding="utf-8")
    monkeypatch.setattr(ws_mod.os, "replace", lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("locked")))
    with pytest.raises(CorruptWorkspaceError, match="could not be quarantined"):
        WorkspaceStore(ws_q).load_all()


def test_corrupt_latest_snapshot_does_not_brick_ingest_or_sse(tmp_path: Path):
    ws = tmp_path / "damaged_prev_ws"
    store = WorkspaceStore(ws)
    s1 = store.append_snapshot(_fake_report(lufs=-9.0), label="v1")

    # Corrupt latest snapshot JSON on disk
    (ws / "snapshots" / f"{s1['id']}.json").write_text("{corrupt_json", encoding="utf-8")

    # SSE endpoint must NOT crash with 500; it surfaces latest_error explicitly!
    app = create_app(workspace_dir=ws)
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    r_sse = client.get("/api/events?once=true")
    assert r_sse.status_code == 200
    data_line = next(ln for ln in r_sse.text.splitlines() if ln.startswith("data: "))
    evt = json.loads(data_line[len("data: "):])
    assert evt["snapshots_count"] == 1
    assert "latest_error" in evt and s1["id"] in evt["latest_error"]

    # New ingest must SUCCEED (not permanently bricked!) and record prev_diff_error explicitly
    s2 = store.append_snapshot(_fake_report(lufs=-8.0), label="v2")
    assert s2["diff_vs_prev"] is None
    assert s2["prev_snapshot_id"] == s1["id"]
    assert s2["prev_diff_error"] and s1["id"] in s2["prev_diff_error"]
    assert store.get_snapshot(s2["id"])["label"] == "v2"
    assert store.latest_snapshot()["id"] == s2["id"]


def test_corrupt_legacy_invalid_entry_quarantined(tmp_path: Path):
    ws = tmp_path / "bad_leg"
    ws.mkdir()
    (ws / "snapshots.json").write_text(json.dumps({"../evil": {"id": "../evil"}}), encoding="utf-8")

    store = WorkspaceStore(ws)
    with pytest.raises(CorruptWorkspaceError, match="quarantined"):
        store.load_all()
    assert len(list(ws.glob("snapshots.corrupt-*.json"))) == 1


# ========================================================================== V4: Windows msvcrt cross-process lock


def test_windows_msvcrt_lock_retry_reentrancy_timeout_and_fatal_errno(tmp_path: Path, monkeypatch):
    ws = tmp_path / "win_lock_ws"
    calls: list[tuple[int, int]] = []
    fail_budget = [3]

    def fake_locking(fd: int, mode: int, nbytes: int) -> None:
        calls.append((mode, nbytes))
        if mode == 2 and fail_budget[0] > 0:
            fail_budget[0] -= 1
            raise PermissionError(errno.EACCES, "locked by another process")

    fake_msvcrt = SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=fake_locking)
    monkeypatch.setattr(ws_mod, "_is_windows", lambda: True)
    monkeypatch.setattr(ws_mod, "msvcrt", fake_msvcrt)
    monkeypatch.setattr(ws_mod.time, "sleep", lambda _s: None)

    store = WorkspaceStore(ws, lock_timeout_s=1.0)
    with store._locked():
        with store._locked():
            assert store.lock_file.stat().st_size >= 1

    # 3 failed LK_NBLCK + 1 successful LK_NBLCK + 1 LK_UNLCK, all locking exactly 1 byte
    assert calls == [(2, 1), (2, 1), (2, 1), (2, 1), (0, 1)]

    # End-to-end append/load works cleanly under the Windows lock path
    fail_budget[0] = 1
    entry = store.append_snapshot(_fake_report(), label="win_snap")
    assert store.get_snapshot(entry["id"])["label"] == "win_snap"

    # Non-contention fatal OS errors (e.g. ENOSPC) must raise IMMEDIATELY without retrying!
    fatal_attempts = [0]

    def fatal_enospc(fd: int, mode: int, nbytes: int) -> None:
        fatal_attempts[0] += 1
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(ws_mod, "msvcrt", SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=fatal_enospc))
    with pytest.raises(OSError, match="No space left"):
        store.count()
    assert fatal_attempts[0] == 1

    # Permanent contention must raise TimeoutError (never hang or silently proceed unlocked!)
    def always_busy(fd: int, mode: int, nbytes: int) -> None:
        if mode == 2:
            raise PermissionError(errno.EACCES, "locked")

    monkeypatch.setattr(ws_mod, "msvcrt", SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=always_busy))
    short_store = WorkspaceStore(ws, lock_timeout_s=0.05)
    with pytest.raises(TimeoutError, match="Timed out waiting for workspace lock"):
        short_store.count()

    # Missing msvcrt on Windows must raise RuntimeError (ZERO silent no-op!)
    monkeypatch.setattr(ws_mod, "msvcrt", None)
    with pytest.raises(RuntimeError, match="msvcrt"):
        short_store.count()


# ========================================================================== V1: Clip caching, staleness & in-place overwrite A/B


def test_v1_inplace_overwrite_caching_staleness_portability_and_blind_ab(tmp_path: Path):
    ws = tmp_path / "v1_ws"
    master = tmp_path / "master.wav"

    # Bounce v1: bright high-frequency signature (weak sub, strong 2.4 kHz tone)
    v1_audio = _synth_master(bpm=142.0, beats=16, bass_amp=0.10, high_amp=0.45, high_freq=2400.0, gain=0.60)
    write_pcm24_wav(master, v1_audio, sr=SR)
    v1_ratio = _band_energy_ratio(v1_audio)

    store = WorkspaceStore(ws)
    snap1 = store.append_snapshot(
        _fake_report(lufs=-9.2, bpm=142.0),
        label="v1_bright",
        source="watch",
        master_path=master,
    )

    assert snap1["master_mtime_ns"] is not None
    assert snap1["master_size"] == master.stat().st_size
    # Stored as workspace-relative path for portability across moved workspaces
    assert snap1["cached_clip_path"] == f"clips/{snap1['id']}.wav"
    assert (ws / snap1["cached_clip_path"]).is_file()
    assert snap1["cached_clip_bars"] == 4.0  # truthful actual bars for 16-beat loop
    assert snap1["cached_clip_full_source"] is True
    assert snap1["cached_clip_bpm"] == 142.0
    assert snap1["cached_clip_error"] is None

    sum1_fresh = store.summarize(snap1)
    assert sum1_fresh["master_stale"] is False
    assert sum1_fresh["ab_eligible"] is True
    assert sum1_fresh["ab_source"] == "cached_clip"
    assert sum1_fresh["has_cached_clip"] is True

    # Overwrite master.wav IN PLACE with acoustically distinct v2 audio (heavy sub, zero high tone, different length)
    v2_audio = _synth_master(bpm=142.0, beats=20, bass_amp=0.55, high_amp=0.0, gain=0.62)
    write_pcm24_wav(master, v2_audio, sr=SR)
    v2_ratio = _band_energy_ratio(v2_audio)
    assert v1_ratio > v2_ratio * 20.0

    # Snapshot 1 is now stale on disk, yet STILL ab_eligible via its cached clip!
    assert is_master_stale(snap1) is True
    summaries_mid = store.list_summaries()
    assert summaries_mid[0]["master_stale"] is True
    assert summaries_mid[0]["ab_eligible"] is True
    assert summaries_mid[0]["ab_source"] == "cached_clip"

    # Append snapshot 2 from the SAME overwritten master.wav path
    snap2 = store.append_snapshot(
        _fake_report(lufs=-8.1, bpm=142.0),
        label="v2_subby",
        source="watch",
        master_path=master,
    )
    assert snap2["master_path"] == snap1["master_path"]
    assert snap2["cached_clip_path"] == f"clips/{snap2['id']}.wav"
    assert (ws / snap2["cached_clip_path"]).is_file()

    summaries = store.list_summaries()
    assert len(summaries) == 2
    assert summaries[0]["master_stale"] is True
    assert summaries[1]["master_stale"] is False
    assert all(s["ab_eligible"] is True and s["ab_source"] == "cached_clip" for s in summaries)

    # latest_ab_eligible_snapshots returns BOTH snapshots despite identical master_path!
    eligible = store.latest_ab_eligible_snapshots(count=3)
    assert [e["id"] for e in eligible] == [snap1["id"], snap2["id"]]
    ab_p1, src1 = store.resolve_ab_audio(eligible[0])
    ab_p2, src2 = store.resolve_ab_audio(eligible[1])
    assert src1 == "cached_clip" and src2 == "cached_clip"
    assert ab_p1 != ab_p2

    # Direct create_blind_session compares actual v1 vs v2 audio (NOT v2 vs v2!)
    blind_dir = tmp_path / "direct_ab"
    create_blind_session(
        [(eligible[0]["label"], ab_p1, 142.0), (eligible[1]["label"], ab_p2, 142.0)],
        out_dir=blind_dir,
        mode="linear115",
        clip_bars=4,
        seed=11,
        write_scan_wav=False,
    )
    slot_a = load_audio(blind_dir / "01_A.wav", sr=SR)
    slot_b = load_audio(blind_dir / "02_B.wav", sr=SR)
    ratios_direct = sorted([_band_energy_ratio(slot_a), _band_energy_ratio(slot_b)])
    assert ratios_direct[1] > ratios_direct[0] * 10.0, "Direct blind A/B compared identical audio instead of v1 vs v2!"

    # Move the entire workspace directory + delete master.wav -> relative cached clips STILL work seamlessly!
    moved_ws = tmp_path / "moved_v1_ws"
    shutil.move(str(ws), str(moved_ws))
    master.unlink()

    moved_store = WorkspaceStore(moved_ws)
    moved_summaries = moved_store.list_summaries()
    assert all(s["master_stale"] is True and s["ab_eligible"] is True and s["ab_source"] == "cached_clip" for s in moved_summaries)

    # Confinement check: a tampered cached_clip_path escaping clips/ MUST be rejected!
    tampered = dict(snap1)
    tampered["cached_clip_path"] = f"../{master.name}"
    assert resolve_ab_audio(tampered, workspace_root=moved_ws) == (None, None)

    # Studio API POST /api/ab/from-snapshots compares actual v1 vs v2 audio with ZERO spoilers!
    app = create_app(workspace_dir=moved_ws)
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    r_ab = client.post("/api/ab/from-snapshots", json={"count": 2, "mode": "linear115", "clip_bars": 4, "seed": 7})
    assert r_ab.status_code == 200, r_ab.text
    ab = r_ab.json()
    assert ab["n_queued"] == 2
    raw_ab = json.dumps(ab)
    for forbidden in ("v1_bright", "v2_subby", "snap_", "clips", str(tmp_path), "master.wav"):
        assert forbidden not in raw_ab

    # Download both anonymous WAV streams and prove they carry distinct v1 and v2 spectral signatures!
    wav_a_path = tmp_path / "served_A.wav"
    wav_b_path = tmp_path / "served_B.wav"
    wav_a_path.write_bytes(client.get(ab["slots"][0]["audio_url"]).content)
    wav_b_path.write_bytes(client.get(ab["slots"][1]["audio_url"]).content)
    ratios_api = sorted([
        _band_energy_ratio(load_audio(wav_a_path, sr=SR)),
        _band_energy_ratio(load_audio(wav_b_path, sr=SR)),
    ])
    assert ratios_api[1] > ratios_api[0] * 10.0, "Studio /api/ab/from-snapshots compared v2 vs v2 instead of v1 vs v2!"

    # Deleting a snapshot cleans up its snapshot JSON and cached clip WAV
    clip1 = moved_ws / snap1["cached_clip_path"]
    assert clip1.is_file()
    deleted, remaining = moved_store.delete_snapshot(snap1["id"])
    assert deleted is True and remaining == 1
    assert not (moved_ws / "snapshots" / f"{snap1['id']}.json").exists()
    assert not clip1.exists()
    assert (moved_ws / snap2["cached_clip_path"]).is_file()


def test_v1_stale_or_superseded_live_master_never_serves_wrong_audio(tmp_path: Path):
    """Regression test for CRITICAL Finding #1: uncached/failed/legacy v1 + overwritten master + cached v2 MUST NEVER play v2 vs v2."""
    # Case (a): Uncached v1 (cache_clip=False) + overwritten master.wav + cached v2
    ws_a = tmp_path / "uncached_overwrite_ws"
    master_a = tmp_path / "master_a.wav"
    write_pcm24_wav(master_a, _synth_master(beats=16, bass_amp=0.1, high_amp=0.45), sr=SR)

    store_a = WorkspaceStore(ws_a)
    v1 = store_a.append_snapshot(_fake_report(), label="v1_uncached", master_path=master_a, cache_clip=False)
    assert store_a.summarize(v1)["ab_source"] == "live_master"

    # Overwrite master_a.wav with v2 audio -> v1 is now STALE and MUST NOT fall back to live_master!
    write_pcm24_wav(master_a, _synth_master(beats=20, bass_amp=0.55, high_amp=0.0), sr=SR)
    assert is_master_stale(v1) is True
    assert store_a.resolve_ab_audio(v1) == (None, None)
    assert store_a.list_summaries()[0]["ab_eligible"] is False
    assert store_a.list_summaries()[0]["ab_source"] is None

    v2 = store_a.append_snapshot(_fake_report(), label="v2_cached", master_path=master_a, cache_clip=True)
    # Only v2 is eligible (v1 MUST NOT be paired with v2 to play v2 vs v2!)
    assert [e["id"] for e in store_a.latest_ab_eligible_snapshots(count=3)] == [v2["id"]]
    with pytest.raises(ValueError, match="superseded|modified"):
        store_a.latest_ab_eligible_snapshots(snapshot_ids=[v1["id"], v2["id"]])

    app_a = create_app(workspace_dir=ws_a)
    client_a = TestClient(app_a, base_url="http://127.0.0.1:8765")
    assert client_a.post("/api/ab/from-snapshots", json={"count": 2}).status_code == 400
    assert client_a.post("/api/ab/from-snapshots", json={"snapshot_ids": [v1["id"], v2["id"]]}).status_code == 400

    # Case (b): Legacy-migrated v1 (no fingerprint, no cached clip) + overwritten master + cached v2
    ws_b = tmp_path / "legacy_overwrite_ws"
    ws_b.mkdir()
    master_b = tmp_path / "master_b.wav"
    other_b = tmp_path / "alpha_distinct.wav"
    write_pcm24_wav(master_b, _synth_master(beats=16, bass_amp=0.1, high_amp=0.45), sr=SR)
    write_pcm24_wav(other_b, _synth_master(beats=16, bass_amp=0.4, high_amp=0.2), sr=SR)
    legacy = {
        "snap_01_leg1": {
            "id": "snap_01_leg1",
            "label": "legacy_alpha",
            "master_path": str(other_b.resolve()),
            "report": _fake_report(),
        },
        "snap_02_leg2": {
            "id": "snap_02_leg2",
            "label": "legacy_master_v1",
            "master_path": str(master_b.resolve()),
            "report": _fake_report(),
        },
    }
    (ws_b / "snapshots.json").write_text(json.dumps(legacy), encoding="utf-8")

    # Overwrite master_b.wav and append cached v2
    write_pcm24_wav(master_b, _synth_master(beats=20, bass_amp=0.55, high_amp=0.0), sr=SR)
    store_b = WorkspaceStore(ws_b)
    v2_b = store_b.append_snapshot(_fake_report(), label="new_master_v2", master_path=master_b)

    summaries_b = {s["id"]: s for s in store_b.list_summaries()}
    # legacy_master_v1 is superseded by new_master_v2 -> NOT ab_eligible, marked master_stale!
    assert summaries_b["snap_02_leg2"]["ab_eligible"] is False
    assert summaries_b["snap_02_leg2"]["ab_source"] is None
    assert summaries_b["snap_02_leg2"]["master_stale"] is True
    # Distinct untouched legacy_alpha remains eligible via live_master!
    assert summaries_b["snap_01_leg1"]["ab_eligible"] is True
    assert summaries_b["snap_01_leg1"]["ab_source"] == "live_master"
    assert summaries_b[v2_b["id"]]["ab_eligible"] is True
    assert summaries_b[v2_b["id"]]["ab_source"] == "cached_clip"

    assert [e["id"] for e in store_b.latest_ab_eligible_snapshots(count=3)] == ["snap_01_leg1", v2_b["id"]]
    with pytest.raises(ValueError, match="superseded"):
        store_b.latest_ab_eligible_snapshots(snapshot_ids=["snap_02_leg2", v2_b["id"]])


def test_v1_no_fabricated_bpm_toctou_and_explicit_clip_bars_rejection(tmp_path: Path, monkeypatch):
    ws = tmp_path / "edge_v1_ws"
    master = tmp_path / "master.wav"
    # 12-bar (48-beat) track so slicing clip_bars=4 truncates the source (cached_clip_full_source=False)
    write_pcm24_wav(master, _synth_master(bpm=142.0, beats=48), sr=SR)

    store = WorkspaceStore(ws)
    # 1. bpm_confident=False MUST NOT store a fabricated cached_clip_bpm or pass explicit BPM to create_blind_session
    s_unconf = store.append_snapshot(
        _fake_report(bpm=132.0, bpm_confident=False),
        label="unconf_bpm",
        master_path=master,
        clip_bars=4,
    )
    assert s_unconf["cached_clip_bpm"] is None
    assert s_unconf["cached_clip_bpm_source"] == "estimated"
    assert s_unconf["cached_clip_bars"] == 4.0
    assert s_unconf["cached_clip_dur_s"] is not None and s_unconf["cached_clip_dur_s"] > 5.0
    assert s_unconf["cached_clip_full_source"] is False
    summ_u = store.summarize(s_unconf)
    assert summ_u["cached_clip_bpm_source"] == "estimated"
    assert summ_u["cached_clip_dur_s"] == s_unconf["cached_clip_dur_s"]

    # Silent track with bpm=None (estimate_bpm -> None) records default_132 provenance & dur_s, NOT fabricated bpm!
    silent = tmp_path / "silent.wav"
    write_pcm24_wav(silent, np.zeros((2 * SR, 2), dtype=np.float64), sr=SR)
    s_sil = store.append_snapshot(_fake_report(bpm=None, bpm_confident=False), label="sil", master_path=silent)
    assert s_sil["cached_clip_bpm"] is None
    assert s_sil["cached_clip_bpm_source"] == "default_132"
    assert abs(s_sil["cached_clip_dur_s"] - 2.0) < 0.05

    # Report with confident BPM records bpm_source == "report"
    s_rep = store.append_snapshot(_fake_report(bpm=142.0, bpm_confident=True), label="rep_bpm", master_path=master, clip_bars=4)
    assert s_rep["cached_clip_bpm"] == 142.0
    assert s_rep["cached_clip_bpm_source"] == "report"

    # Verify /api/ab/from-snapshots passes bpm=None when bpm_confident is False (never fabricated 132.0)
    m_unconf2 = tmp_path / "master_unconf2.wav"
    write_pcm24_wav(m_unconf2, _synth_master(bpm=142.0, beats=16, bass_amp=0.5), sr=SR)
    s_unconf2 = store.append_snapshot(
        _fake_report(bpm=132.0, bpm_confident=False),
        label="unconf_bpm_2",
        master_path=m_unconf2,
        clip_bars=4,
    )
    app_u = create_app(workspace_dir=ws)
    client_u = TestClient(app_u, base_url="http://127.0.0.1:8765")
    r_u = client_u.post(
        "/api/ab/from-snapshots",
        json={"snapshot_ids": [s_unconf["id"], s_unconf2["id"]], "clip_bars": 4, "seed": 5},
    )
    assert r_u.status_code == 200, r_u.text
    spoilers = list(ws.rglob(".spoiler_key.json"))
    assert len(spoilers) == 1
    sp_data = json.loads(spoilers[0].read_text(encoding="utf-8"))
    assert all(e["bpm_detected"] is True for e in sp_data["entries"])

    # 2. Explicit clip_bars rejection: delete master after caching 4-bar truncated clips, then request clip_bars=8 -> HTTP 400!
    ws_bars = tmp_path / "bars_ws"
    store_bars = WorkspaceStore(ws_bars)
    m2 = tmp_path / "master2.wav"
    write_pcm24_wav(m2, _synth_master(bpm=142.0, beats=48, bass_amp=0.5), sr=SR)
    store_bars.append_snapshot(_fake_report(bpm=142.0), label="long_v1", master_path=master, clip_bars=4)
    store_bars.append_snapshot(_fake_report(bpm=142.0), label="long_v2", master_path=m2, clip_bars=4)
    master.unlink()
    m2.unlink()

    app = create_app(workspace_dir=ws_bars)
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    r_too_long = client.post("/api/ab/from-snapshots", json={"count": 2, "clip_bars": 8})
    assert r_too_long.status_code == 400
    assert "exceeds cached clip length" in r_too_long.json()["detail"]
    # Requesting <= 4 bars succeeds!
    r_ok = client.post("/api/ab/from-snapshots", json={"count": 2, "clip_bars": 4, "seed": 3})
    assert r_ok.status_code == 200, r_ok.text

    # 3. Mid-decode TOCTOU detection: if master.wav changes while load_audio is decoding, fail explicitly!
    ws_toctou = tmp_path / "toctou_ws"
    m_toctou = tmp_path / "m_toctou.wav"
    write_pcm24_wav(m_toctou, _synth_master(beats=16), sr=SR)
    real_load_audio = ws_mod.load_audio

    def _mutating_load_audio(path, sr=SR):
        arr = real_load_audio(path, sr=sr)
        # Simulate DAW overwriting master mid-decode!
        write_pcm24_wav(Path(path), _synth_master(beats=20), sr=SR)
        return arr

    monkeypatch.setattr(ws_mod, "load_audio", _mutating_load_audio)
    toctou_store = WorkspaceStore(ws_toctou)
    s_t = toctou_store.append_snapshot(_fake_report(), label="raced", master_path=m_toctou)
    assert s_t["cached_clip_path"] is None
    assert s_t["cached_clip_error"] and "TOCTOU" in s_t["cached_clip_error"]
    assert is_master_stale(s_t) is True
    assert toctou_store.summarize(s_t)["ab_eligible"] is False

    # 4. JobCancelledError during clip caching MUST propagate cleanly and NOT save a snapshot!
    ws_cancel = tmp_path / "cancel_ws"
    cancel_store = WorkspaceStore(ws_cancel)
    monkeypatch.setattr(ws_mod, "load_audio", lambda *_a, **_k: (_ for _ in ()).throw(JobCancelledError("cancelled")))
    with pytest.raises(JobCancelledError, match="cancelled"):
        cancel_store.append_snapshot(_fake_report(), label="should_not_save", master_path=m_toctou)
    assert cancel_store.count() == 0
    assert not list(ws_cancel.rglob("*.tmp"))

    # 5. Malformed paths (NUL bytes / bad ~user) in tampered index entries MUST NOT crash summaries or SSE!
    ws_mal = tmp_path / "malformed_path_ws"
    mal_store = WorkspaceStore(ws_mal)
    s_m = mal_store.append_snapshot(_fake_report(), label="clean", master_path=None)
    idx_data = json.loads((ws_mal / "index.json").read_text(encoding="utf-8"))
    idx_data["entries"][s_m["id"]]["master_path"] = "bad\x00path.wav"
    idx_data["entries"][s_m["id"]]["cached_clip_path"] = "bad\x00clip.wav"
    (ws_mal / "index.json").write_text(json.dumps(idx_data), encoding="utf-8")
    mal_summaries = mal_store.list_summaries()
    assert len(mal_summaries) == 1
    assert mal_summaries[0]["ab_eligible"] is False
    assert mal_summaries[0]["master_stale"] is True
    sse_sums, _diff, _err = mal_store.sse_state()
    assert len(sse_sums) == 1


def test_v1_staleness_mtime_only_and_explicit_clip_cache_failure(tmp_path: Path):
    ws = tmp_path / "stale_ws"
    master = tmp_path / "master.wav"
    write_pcm24_wav(master, _synth_master(beats=16), sr=SR)

    store = WorkspaceStore(ws)
    s1 = store.append_snapshot(_fake_report(), label="orig", master_path=master)
    assert is_master_stale(s1) is False

    # Touch mtime_ns ONLY (exact same byte size!) -> must still detect staleness
    st = master.stat()
    os.utime(master, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert is_master_stale(s1) is True

    # Explicit caching failure (corrupt non-audio file): zero silent fallbacks!
    bad_audio = tmp_path / "not_really_audio.wav"
    bad_audio.write_bytes(b"definitely not a wav file")
    s_bad = store.append_snapshot(_fake_report(), label="corrupt_audio", master_path=bad_audio)
    assert s_bad["cached_clip_path"] is None
    assert s_bad["cached_clip_bars"] is None
    assert s_bad["cached_clip_bpm"] is None
    assert isinstance(s_bad["cached_clip_error"], str) and len(s_bad["cached_clip_error"]) > 0

    summ = store.summarize(s_bad)
    assert summ["cached_clip_error"] == s_bad["cached_clip_error"]
    assert summ["has_cached_clip"] is False
    assert summ["ab_source"] == "live_master"
    assert summ["ab_eligible"] is True

    # Uncached snapshots pointing to the same file deduplicate cleanly (no A-vs-A self-compare)
    ws_uncached = tmp_path / "uncached_ws"
    u_store = WorkspaceStore(ws_uncached)
    u1 = u_store.append_snapshot(_fake_report(), label="u1", master_path=master, cache_clip=False)
    u2 = u_store.append_snapshot(_fake_report(), label="u2", master_path=master, cache_clip=False)
    assert [e["id"] for e in u_store.latest_ab_eligible_snapshots(count=3)] == [u2["id"]]
    with pytest.raises(ValueError, match="superseded|duplicate audio files"):
        u_store.latest_ab_eligible_snapshots(snapshot_ids=[u1["id"], u2["id"]])


# ========================================================================== V4: doctor.py read-only parity + FORCE_COLOR


def test_doctor_readonly_parity_indexed_legacy_and_dual_file(tmp_path: Path):
    # 1. Healthy indexed workspace
    ws = tmp_path / "healthy_indexed"
    master = tmp_path / "m.wav"
    write_pcm24_wav(master, _synth_master(beats=16), sr=SR)
    store = WorkspaceStore(ws)
    s1 = store.append_snapshot(_fake_report(), label="b1", master_path=master)
    s2 = store.append_snapshot(_fake_report(lufs=-7.8), label="b2", master_path=master)

    before = _tree_snapshot(ws)
    r_ok = dr.check_workspace_state(ws)
    assert r_ok.status == dr.PASS
    assert "index.json readable (2 snapshot(s))" in r_ok.detail
    assert _tree_snapshot(ws) == before  # ZERO mutation!

    # 1b. Dual-file state (both index.json and legacy snapshots.json present) -> explicit WARN without mutating!
    (ws / "snapshots.json").write_text("{}", encoding="utf-8")
    before_dual = _tree_snapshot(ws)
    r_dual = dr.check_workspace_state(ws)
    assert r_dual.status == dr.WARN
    assert "legacy snapshots.json is still present" in r_dual.detail
    assert _tree_snapshot(ws) == before_dual
    (ws / "snapshots.json").unlink()

    # 2. Legacy snapshots.json must PASS and MUST NOT migrate!
    leg_ws = tmp_path / "legacy_readonly"
    leg_ws.mkdir()
    (leg_ws / "snapshots.json").write_text(json.dumps({"s1": {"id": "s1", "label": "old"}}), encoding="utf-8")
    before_leg = _tree_snapshot(leg_ws)
    r_leg = dr.check_workspace_state(leg_ws)
    assert r_leg.status == dr.PASS
    assert "legacy snapshots.json" in r_leg.detail
    assert r_leg.detail.endswith("(1 snapshot(s))")
    assert not (leg_ws / "index.json").exists()
    assert _tree_snapshot(leg_ws) == before_leg  # ZERO mutation!

    # 3. Missing snapshots/<id>.json referenced by index.json -> FAIL without mutation + parity with WorkspaceStore
    (ws / "snapshots" / f"{s1['id']}.json").unlink()
    before_missing = _tree_snapshot(ws)
    r_miss = dr.check_workspace_state(ws)
    assert r_miss.status == dr.FAIL
    assert s1["id"] in r_miss.detail and "missing" in r_miss.detail
    assert "did not modify" in (r_miss.hint or "")
    assert _tree_snapshot(ws) == before_missing
    with pytest.raises(CorruptWorkspaceError, match="missing"):
        WorkspaceStore(ws).load_all()

    # 4. Corrupt snapshots/<id>.json -> FAIL without mutation + parity with WorkspaceStore
    (ws / "snapshots" / f"{s1['id']}.json").write_text("{truncated", encoding="utf-8")
    before_corrupt_snap = _tree_snapshot(ws)
    r_csnap = dr.check_workspace_state(ws)
    assert r_csnap.status == dr.FAIL
    assert s1["id"] in r_csnap.detail and "corrupt JSON" in r_csnap.detail
    assert _tree_snapshot(ws) == before_corrupt_snap
    with pytest.raises(CorruptWorkspaceError, match="Corrupt snapshot file"):
        WorkspaceStore(ws).get_snapshot(s1["id"])

    # 5. Non-dict snapshots/<id>.json -> FAIL without mutation + parity with WorkspaceStore
    (ws / "snapshots" / f"{s1['id']}.json").write_text("[1, 2]", encoding="utf-8")
    before_arr_snap = _tree_snapshot(ws)
    r_asnap = dr.check_workspace_state(ws)
    assert r_asnap.status == dr.FAIL
    assert s1["id"] in r_asnap.detail and "expected JSON object" in r_asnap.detail
    assert _tree_snapshot(ws) == before_arr_snap
    with pytest.raises(CorruptWorkspaceError):
        WorkspaceStore(ws).get_snapshot(s1["id"])

    # 6. Restore s1, then corrupt index.json -> FAIL with _QUARANTINE_NOTE without mutation + WorkspaceStore quarantines it
    (ws / "snapshots" / f"{s1['id']}.json").write_text(json.dumps(s1), encoding="utf-8")
    assert dr.check_workspace_state(ws).status == dr.PASS
    (ws / "index.json").write_text("{corrupt_index", encoding="utf-8")
    before_cidx = _tree_snapshot(ws)
    r_cidx = dr.check_workspace_state(ws)
    assert r_cidx.status == dr.FAIL
    assert r_cidx.hint == dr._QUARANTINE_NOTE
    assert _tree_snapshot(ws) == before_cidx
    assert s2["id"]
    with pytest.raises(CorruptWorkspaceError):
        WorkspaceStore(ws).load_all()
    assert any(p.name.startswith("index.corrupt-") for p in ws.iterdir())


def test_cli_doctor_audit_and_watch_force_color_rich_escaping(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setattr(dr, "require_ffmpeg", lambda exe="ffmpeg": "/fake/ffmpeg")

    class _FakeProc:
        returncode = 0

        def __init__(self, stdout: str):
            self.stdout = stdout
            self.stderr = ""

    monkeypatch.setattr(
        dr,
        "_run_ffmpeg",
        lambda exe, args: _FakeProc(
            "ffmpeg version 7.1.0\n"
            if args == ["-version"]
            else " A....D aac AAC\n A....D libvorbis v\n A....D libopus o\n"
        ),
    )

    ws = tmp_path / "[red]bracket_ws"
    ws.mkdir(parents=True)
    master = tmp_path / "m.wav"
    write_pcm24_wav(master, _synth_master(beats=16), sr=SR)
    WorkspaceStore(ws).append_snapshot(_fake_report(), label="[bold]v1[/bold]", master_path=master)

    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    # Pin POSIX check so this test passes on both POSIX and Windows CI
    monkeypatch.setattr(dr, "_is_windows", lambda: False)
    r_doc = runner.invoke(cli_app, ["doctor", "--workspace", str(ws), "--port", str(port)])
    assert r_doc.exit_code == 0, (r_doc.output, r_doc.exception)
    assert "index.json readable" in r_doc.stdout

    r_json = runner.invoke(cli_app, ["doctor", "--workspace", str(ws), "--port", str(port), "--json", "-"])
    assert r_json.exit_code == 0, (r_json.output, r_json.exception)
    parsed = json.loads(r_json.stdout)
    assert parsed["status"] == "PASS"
    assert parsed["workspace"] == str(ws)

    # Also verify Windows doctor status is WARN (exit 0) with workspace_state == PASS
    monkeypatch.setattr(dr, "_is_windows", lambda: True)
    r_win = runner.invoke(cli_app, ["doctor", "--workspace", str(ws), "--port", str(port), "--json", "-"])
    assert r_win.exit_code == 0, (r_win.output, r_win.exception)
    win_data = json.loads(r_win.stdout)
    assert win_data["status"] == "WARN"
    assert {c["name"]: c["status"] for c in win_data["checks"]}["workspace_state"] == "PASS"

    # CLI `audit --save-workspace` with bracketed label + workspace path under FORCE_COLOR=1
    r_aud = runner.invoke(
        cli_app,
        [
            "audit",
            "--master", str(master),
            "--bpm", "142",
            "--drop-bar", "1",
            "--drop-bars", "4",
            "--save-workspace",
            "--workspace", str(ws),
            "--label", "[/bold]v2[red]",
        ],
    )
    assert r_aud.exit_code == 0, (r_aud.output, r_aud.exception)
    assert "Saved workspace snapshot" in r_aud.stdout

    # CLI `watch` event renderer with closing Rich tags + cached_clip_error under FORCE_COLOR=1
    rec_console = Console(record=True, width=240, markup=True, force_terminal=True)
    monkeypatch.setattr(cli_main, "console", rec_console)
    cli_main._render_watch_event("detected", {"kind": "master_file", "label": "[/bold]track[red]"})
    cli_main._render_watch_event(
        "ingested",
        {
            "snapshot_id": "snap_03_abcd",
            "snapshot_label": "[/bold]track[red]",
            "prev_label": "[/dim]prev[cyan]",
            "report": _fake_report(),
            "summary": {"cached_clip_error": "RuntimeError: [/yellow]bad clip[bold]"},
            "diff_vs_prev": None,
        },
    )
    cli_main._render_watch_event("error", {"label": "[/red]broken", "error": "OSError: [/bold]boom"})
    rendered = rec_console.export_text()
    assert "[/bold]track[red]" in rendered
    assert "Active-drop clip caching failed" in rendered
    assert "[/yellow]bad clip[bold]" in rendered
    assert "[/bold]boom" in rendered

    # CLI `watch` ValueError handler escapes Rich closing tags cleanly under FORCE_COLOR=1
    watch_dir = tmp_path / "watch_dir"
    watch_dir.mkdir()
    r_watch_err = runner.invoke(
        cli_app,
        ["watch", str(watch_dir), "--studio-url", "http://evil.example.com/[/red]"],
    )
    assert r_watch_err.exit_code == 2, (r_watch_err.output, r_watch_err.exception)
    assert "Refusing non-localhost studio URL" in r_watch_err.stdout
    assert "[/red]" in r_watch_err.stdout
