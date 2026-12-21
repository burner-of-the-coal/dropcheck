"""Unit & integration tests for v0.5.0 Black-Box Bounce Gateway, Watcher, SSE & Auto-Blind-A/B Queue."""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from dropcheck.cli.main import app as cli_app
from dropcheck.core.io import write_pcm24_wav
from dropcheck.core.watcher import (
    StabilityTracker,
    classify_bounce_folder,
    ingest_bounce_target,
    is_audio_header_complete,
    watch_folder,
)
from dropcheck.core.workspace import CorruptWorkspaceError, WorkspaceStore
from dropcheck.web.app import create_app

SR = 48000
runner = CliRunner()


def _synth_track(bpm: float = 142.0, gain: float = 0.65, bass_scale: float = 1.0, beats: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spb = 60.0 * SR / bpm
    n = int(round(beats * spb))
    q = int(round(spb / 4.0))
    k = np.zeros(n, dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    lead = np.zeros(n, dtype=np.float64)
    for bi in range(beats):
        s0 = int(round(bi * spb))
        spb_i = int(round(spb))
        t = np.arange(spb_i, dtype=np.float64) / SR
        e = min(n, s0 + spb_i)
        click = 0.45 * np.exp(-t / 0.0018) * np.sin(2.0 * math.pi * 3500.0 * t)
        k_beat = click + 0.42 * np.where(t < 0.19, np.exp(-np.maximum(0.0, t - 0.08) / 0.06), 0.0) * np.cos(2.0 * math.pi * 49.0 * t)
        b_beat = 0.32 * bass_scale * np.where(t >= q / SR, 1.0, 0.0) * np.cos(2.0 * math.pi * 49.0 * t)
        l_beat = 0.10 * np.sin(2.0 * math.pi * 1500.0 * t)
        k[s0:e] += k_beat[:e - s0]
        b[s0:e] += b_beat[:e - s0]
        lead[s0:e] += l_beat[:e - s0]

    mix = np.column_stack([k + b + lead, k + b + lead]) * gain
    mix_tail = np.vstack([mix, np.zeros((int(1.6 * SR), 2))])
    return np.column_stack([k, k]), np.column_stack([b, b]), np.column_stack([lead, lead]), mix_tail


def test_stability_tracker_debounce_and_wav_header_guard(tmp_path: Path):
    watch_dir = tmp_path / "bounces"
    watch_dir.mkdir()

    now = [100.0]
    tracker = StabilityTracker(watch_dir, debounce_s=2.0, seed_existing=True, clock=lambda: now[0])

    # 1. Ignored DAW sidecars / temp files must never emit
    (watch_dir / ".DS_Store").write_bytes(b"junk")
    (watch_dir / "track_v14.wav.asd").write_bytes(b"ableton_analysis")
    (watch_dir / "track_v14.wav.reapeaks").write_bytes(b"reaper_peaks")
    (watch_dir / "rendering.wav.tmp").write_bytes(b"0" * 1024)
    assert tracker.poll() == []
    now[0] += 5.0
    assert tracker.poll() == []

    # 2. Half-written / truncated WAV header (declares 50,000 bytes, only 200 bytes on disk) must be held!
    wav_p = watch_dir / "track_v14.wav"
    bad_hdr = b"RIFF" + (50000).to_bytes(4, "little") + b"WAVE" + b"\x00" * 188
    wav_p.write_bytes(bad_hdr)
    assert is_audio_header_complete(wav_p) is False
    assert tracker.poll() == []
    now[0] += 10.0
    assert tracker.poll() == []  # still incomplete header -> NEVER read half-written WAV!

    # 2b. Streaming-writer placeholder WAV header (RIFF size == 36 while file > 44 bytes) must also be held!
    placeholder_hdr = b"RIFF" + (36).to_bytes(4, "little") + b"WAVE" + b"\x00" * 200
    wav_p.write_bytes(placeholder_hdr)
    assert is_audio_header_complete(wav_p) is False
    now[0] += 10.0
    assert tracker.poll() == []

    # 3. DAW finishes writing complete WAV -> must still wait full debounce_s after final change
    _, _, _, mix = _synth_track(gain=0.55)
    write_pcm24_wav(wav_p, mix, sr=SR)
    assert is_audio_header_complete(wav_p) is True

    now[0] = 120.0
    assert tracker.poll() == []  # poll 1 observes new sig
    now[0] = 121.0
    assert tracker.poll() == []  # only 1.0s elapsed (< 2.0s debounce)
    now[0] = 122.1
    emitted = tracker.poll()
    assert len(emitted) == 1
    assert emitted[0].kind == "master_file"
    assert emitted[0].label == "track_v14"
    assert emitted[0].master_path == wav_p.resolve()

    # 4. Unchanged file does not re-emit
    now[0] = 130.0
    assert tracker.poll() == []

    # 5. Re-exporting over the same filename with a different length re-triggers cleanly after debounce
    _, _, _, mix2 = _synth_track(gain=0.75, beats=20)
    write_pcm24_wav(wav_p, mix2, sr=SR)
    now[0] = 140.0
    assert tracker.poll() == []
    now[0] = 142.5
    emitted2 = tracker.poll()
    assert len(emitted2) == 1
    assert emitted2[0].label == "track_v14"

    # 6. Failed ingest retry backoff: schedule_retry re-emits after backoff + debounce
    tracker.schedule_retry(emitted2[0], backoff_s=5.0, now=150.0)
    now[0] = 152.0
    assert tracker.poll() == []  # still in backoff window
    now[0] = 156.0
    assert tracker.poll() == []  # first poll after backoff
    now[0] = 158.5
    retried = tracker.poll()
    assert len(retried) == 1
    assert retried[0].label == "track_v14"


def test_stability_tracker_stem_subfolder_and_master_exclusion(tmp_path: Path):
    watch_dir = tmp_path / "watch"
    ws_dir = tmp_path / "ws"
    watch_dir.mkdir()

    now = [10.0]
    tracker = StabilityTracker(watch_dir, debounce_s=2.0, seed_existing=True, clock=lambda: now[0])

    k, b, lead, mix = _synth_track(gain=0.60)
    sub = watch_dir / "track_v15_stems"
    sub.mkdir()
    write_pcm24_wav(sub / "01_kick.wav", k, sr=SR)
    # Simulate DAW still writing a temp file inside the stem folder
    tmp_f = sub / "02_bass.wav.tmp"
    tmp_f.write_bytes(b"writing...")

    assert tracker.poll() == []
    now[0] += 5.0
    assert tracker.poll() == []  # held while .tmp is active!

    # Complete export: remove .tmp, write remaining stems + master.wav inside same subfolder
    tmp_f.unlink()
    write_pcm24_wav(sub / "02_bass.wav", b, sr=SR)
    write_pcm24_wav(sub / "04_leads.wav", lead, sr=SR)
    write_pcm24_wav(sub / "master.wav", mix, sr=SR)

    sdir, mp, pre = classify_bounce_folder(sub)
    assert sdir == sub
    assert mp == sub / "master.wav"
    assert pre is None

    now[0] = 30.0
    assert tracker.poll() == []
    now[0] = 32.2
    targets = tracker.poll()
    assert len(targets) == 1
    tgt = targets[0]
    assert tgt.kind == "bounce_folder"
    assert tgt.label == "track_v15_stems"
    assert tgt.stems_dir == sub.resolve()
    assert tgt.master_path == (sub / "master.wav").resolve()

    res = ingest_bounce_target(tgt, workspace_dir=ws_dir, bpm=142.0, key="G1", drop_bar=1, drop_bars=4)
    rep = res["report"]
    # master.wav inside stems_dir MUST NOT be double-counted as a stem!
    stem_names = [row["name"] for row in rep["stems"]["stems"]]
    assert rep["stems"]["n_stems"] == 3
    assert "master" not in stem_names
    assert set(stem_names) == {"01_kick", "02_bass", "04_leads"}
    assert rep["master_ebur128"]["lufs"] is not None


def test_watch_folder_auto_ingest_and_regression_diff(tmp_path: Path):
    watch_dir = tmp_path / "watch"
    ws_dir = tmp_path / "ws"
    watch_dir.mkdir()

    # Non-localhost studio URL must be refused
    with pytest.raises(ValueError, match="non-localhost"):
        watch_folder(watch_dir, studio_url="https://evil.example.com", max_ingests=1)

    events: list[tuple[str, dict]] = []
    ready_ev = threading.Event()
    stop_ev = threading.Event()
    results_box: list[dict] = []

    def _on_ev(k: str, p: dict) -> None:
        events.append((k, p))
        if k == "ready":
            ready_ev.set()

    def _run_watch() -> None:
        res = watch_folder(
            watch_dir,
            workspace_dir=ws_dir,
            debounce_s=0.15,
            poll_interval_s=0.05,
            bpm=142.0,
            drop_bar=1,
            drop_bars=4,
            on_event=_on_ev,
            stop_event=stop_ev,
            max_ingests=2,
        )
        results_box.extend(res)

    t = threading.Thread(target=_run_watch, daemon=True)
    t.start()

    try:
        assert ready_ev.wait(timeout=5.0), "Watcher did not emit ready event"
        _, _, _, mix14 = _synth_track(gain=0.45)
        write_pcm24_wav(watch_dir / "track_v14.wav", mix14, sr=SR)

        # Wait for first ingest before writing v15 so order is deterministic
        deadline = time.monotonic() + 20.0
        while not any(k == "ingested" and p["snapshot_label"] == "track_v14" for k, p in events):
            assert time.monotonic() < deadline, f"Timed out waiting for track_v14 ingest: {events}"
            time.sleep(0.05)

        _, _, _, mix15 = _synth_track(gain=0.80)
        write_pcm24_wav(watch_dir / "track_v15.wav", mix15, sr=SR)
        t.join(timeout=25.0)
    finally:
        stop_ev.set()
        t.join(timeout=2.0)

    assert len(results_box) == 2
    assert results_box[0]["snapshot_label"] == "track_v14"
    assert results_box[0]["diff_vs_prev"] is None
    assert results_box[1]["snapshot_label"] == "track_v15"
    assert results_box[1]["prev_label"] == "track_v14"
    diff = results_box[1]["diff_vs_prev"]
    assert diff is not None
    lufs_row = next(c for c in diff["changes"] if c["metric"] == "Integrated LUFS")
    assert lufs_row["delta"] > 3.0  # gain 0.45 -> 0.80 is ~+5 dB

    # Persisted atomically in WorkspaceStore
    store = WorkspaceStore(ws_dir)
    assert store.count() == 2


def test_cli_audit_save_workspace_and_club_release_output(tmp_path: Path):
    ws_dir = tmp_path / "cli_ws"
    _, _, _, mix14 = _synth_track(gain=0.45)
    _, _, _, mix15 = _synth_track(gain=0.75)
    p14 = tmp_path / "mix_v14.wav"
    p15 = tmp_path / "mix_v15.wav"
    write_pcm24_wav(p14, mix14, sr=SR)
    write_pcm24_wav(p15, mix15, sr=SR)

    r1 = runner.invoke(
        cli_app,
        ["audit", "--master", str(p14), "--bpm", "142", "--drop-bar", "1", "--drop-bars", "4",
         "--save-workspace", "--workspace", str(ws_dir), "--label", "v14"],
    )
    assert r1.exit_code == 0, r1.stdout
    assert "Saved workspace snapshot" in r1.stdout

    r2 = runner.invoke(
        cli_app,
        ["audit", "--master", str(p15), "--bpm", "142", "--drop-bar", "1", "--drop-bars", "4",
         "--save-workspace", "--workspace", str(ws_dir), "--label", "v15"],
    )
    assert r2.exit_code == 0, r2.stdout
    assert "Auto-Diff: v14 → v15" in r2.stdout

    store = WorkspaceStore(ws_dir)
    snaps = store.list_snapshots()
    assert len(snaps) == 2
    assert snaps[1]["source"] == "cli"
    assert snaps[1]["prev_label"] == "v14"
    assert snaps[1]["diff_vs_prev"] is not None

    # Club release output polish: must say skipped instead of "None dBTP"
    r_club = runner.invoke(cli_app, ["release", str(p14), "--target", "club"])
    assert r_club.exit_code == 0, r_club.stdout
    assert "skipped (club lossless WAV)" in r_club.stdout
    assert "None dBTP" not in r_club.stdout


def test_studio_gateway_ingest_sse_and_auto_blind_ab_zero_spoilers(tmp_path: Path):
    ws_dir = tmp_path / "studio_ws"
    _, _, _, mix_a = _synth_track(gain=0.50, bass_scale=0.8)
    _, _, _, mix_b = _synth_track(gain=0.68, bass_scale=1.1)
    _, _, _, mix_c = _synth_track(gain=0.60, bass_scale=1.35)
    p_a = tmp_path / "secret_alpha_v14.wav"
    p_b = tmp_path / "secret_beta_v15.wav"
    p_c = tmp_path / "secret_gamma_v16.wav"
    write_pcm24_wav(p_a, mix_a, sr=SR)
    write_pcm24_wav(p_b, mix_b, sr=SR)
    write_pcm24_wav(p_c, mix_c, sr=SR)

    app = create_app(workspace_dir=ws_dir)
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    # 1. Localhost Host/Origin guard still enforced on new gateway endpoints!
    assert client.post("/api/ingest", json={"master_path": str(p_a)}, headers={"host": "evil.com:8765"}).status_code == 403
    assert client.post("/api/ingest", json={"master_path": str(p_a)}, headers={"origin": "https://evil.com"}).status_code == 403
    assert client.post("/api/ingest", json={"master_path": str(p_a)}, headers={"origin": "http://localhost:3000"}).status_code == 403
    assert client.post("/api/ingest", json={"master_path": str(p_a)}, headers={"origin": "null"}).status_code == 403
    assert client.post("/api/ingest", json={"master_path": str(p_a)}, headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert client.post("/api/ab/from-snapshots", json={"count": 2}, headers={"origin": "https://evil.com"}).status_code == 403
    assert client.get("/api/events?once=true", headers={"origin": "https://evil.com"}).status_code == 403
    assert client.get("/api/events?once=true", headers={"origin": "http://localhost:3000"}).status_code == 403

    # 2. Auto-Blind-A/B returns explicit HTTP 400 when < 2 bounces exist (no silent fallback)
    r_empty = client.post("/api/ab/from-snapshots", json={"count": 2})
    assert r_empty.status_code == 400

    # 3. POST /api/ingest (sync) for v14 and v15
    r1 = client.post(
        "/api/ingest",
        json={"master_path": str(p_a), "label": "secret_alpha_v14", "bpm": 142.0, "drop_bar": 1, "drop_bars": 4},
    )
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    assert d1["snapshot_label"] == "secret_alpha_v14"
    assert d1["diff_vs_prev"] is None

    r2 = client.post(
        "/api/ingest",
        json={"master_path": str(p_b), "label": "secret_beta_v15", "bpm": 142.0, "drop_bar": 1, "drop_bars": 4},
    )
    assert r2.status_code == 200, r2.text
    d2 = r2.json()
    assert d2["prev_label"] == "secret_alpha_v14"
    assert d2["diff_vs_prev"] is not None

    # 4. External cross-process write to WorkspaceStore (simulating `dropcheck watch` or `audit --save-workspace`)
    # is immediately visible via GET /api/snapshots and GET /api/events?once=true!
    ext_store = WorkspaceStore(ws_dir)
    ext_store.append_snapshot(
        d2["report"],
        label="secret_gamma_v16",
        source="watch",
        master_path=p_c,
        auto_diff=True,
    )

    snaps = client.get("/api/snapshots").json()
    assert len(snaps) == 3
    assert [s["label"] for s in snaps] == ["secret_alpha_v14", "secret_beta_v15", "secret_gamma_v16"]
    assert all(s["ab_eligible"] is True for s in snaps)
    assert snaps[2]["source"] == "watch"

    r_sse = client.get("/api/events?once=true")
    assert r_sse.status_code == 200
    assert r_sse.headers["content-type"].startswith("text/event-stream")
    data_line = next(ln for ln in r_sse.text.splitlines() if ln.startswith("data: "))
    evt = json.loads(data_line[len("data: "):])
    assert evt["event"] == "ready"
    assert evt["snapshots_count"] == 3
    assert evt["ab_eligible_count"] == 3
    assert evt["latest_snapshot"]["label"] == "secret_gamma_v16"

    # 5. Auto-Blind-A/B Queue: load latest 3 bounces with STRICT ZERO-SPOILER INVARIANT!
    r_ab = client.post(
        "/api/ab/from-snapshots",
        json={"count": 3, "mode": "linear115", "clip_bars": 4, "seed": 42},
    )
    assert r_ab.status_code == 200, r_ab.text
    ab = r_ab.json()
    assert ab["n_queued"] == 3
    assert len(ab["slots"]) == 3

    raw_ab = json.dumps(ab)
    for forbidden in (
        "secret_alpha_v14",
        "secret_beta_v15",
        "secret_gamma_v16",
        "alpha",
        "beta",
        "gamma",
        "snap_",
        "master_path",
        str(tmp_path),
    ):
        assert forbidden not in raw_ab, f"Spoiler leak in Auto-Blind-A/B response: {forbidden!r}"

    # Verify audio streaming works for Slot A and rejects glob metacharacters
    r_wav = client.get(ab["slots"][0]["audio_url"])
    assert r_wav.status_code == 200
    assert r_wav.content[:4] == b"RIFF"
    assert client.get(f"/api/ab/{ab['session_id']}/audio/*").status_code == 400
    assert client.get(f"/api/ab/{ab['session_id']}/audio/[A-Z]").status_code == 400

    # Duplicate explicit snapshot_ids resolving to the same file must be rejected (no A-vs-A self-compare)
    dup_id = snaps[0]["id"]
    assert client.post("/api/ab/from-snapshots", json={"snapshot_ids": [dup_id, dup_id]}).status_code == 400

    # Verify Reveal restores exact bounce labels and computes Acoustic DNA
    r_rev = client.post(
        f"/api/ab/{ab['session_id']}/reveal",
        json={
            "verdicts": {
                "A": {"verdict": "pass", "notes": "tighter punch"},
                "B": {"verdict": "veto", "notes": "too heavy"},
            }
        },
    )
    assert r_rev.status_code == 200, r_rev.text
    rev = r_rev.json()
    revealed_labels = {row["source_label"] for row in rev["revealed"]}
    assert revealed_labels == {"secret_alpha_v14", "secret_beta_v15", "secret_gamma_v16"}
    assert rev["acoustic_dna_diff"]["n_liked"] == 1
    assert rev["acoustic_dna_diff"]["n_vetoed"] == 1


def test_corrupt_workspace_quarantined_and_non_loopback_ui_host_refused(tmp_path: Path):
    ws_dir = tmp_path / "corrupt_ws"
    store = WorkspaceStore(ws_dir)
    store.snap_file.write_text("{truncated json", encoding="utf-8")

    with pytest.raises(CorruptWorkspaceError, match="quarantined"):
        store.list_snapshots()

    backups = list(ws_dir.glob("snapshots.corrupt-*.json"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == "{truncated json"
    # After quarantine, subsequent reads cleanly start empty rather than staying stuck
    assert store.list_snapshots() == []

    # Non-loopback LAN IP must be refused by `dropcheck ui --host`
    r_lan = runner.invoke(cli_app, ["ui", "--host", "192.168.1.50", "--no-browser"])
    assert r_lan.exit_code == 2
    assert "Refusing non-localhost bind host" in r_lan.stdout


def test_studio_ui_assets_expose_v05_controls():
    import shutil
    import subprocess

    client = TestClient(create_app(), base_url="http://127.0.0.1:8765")
    html = client.get("/").text
    assert "ab-auto-queue" in html
    assert "btn-ab-auto-load" in html
    assert "ab-auto-toggle" in html
    assert "live-sync-pill" in html

    js = client.get("/static/app.js").text
    assert "Copy for AI Mentor" in js
    assert "formatAiMentorPrompt" in js
    assert "basenameOnly" in js
    assert "/api/events" in js
    assert "/api/ab/from-snapshots" in js
    assert "dc-tooltip" in js
    assert "data-tip" in js

    # Runtime Node verification: AI Mentor prompt must strip full home directories to basenames
    if shutil.which("node"):
        m_start = js.index("const basenameOnly =")
        m_end = js.index("// Prevent accidental browser file-navigation")
        snippet = js[m_start:m_end]
        node_script = (
            snippet
            + """
const rep = {
  profile: "distrokid",
  bpm: 142,
  bpm_confident: true,
  master: "/Users/secretuser/private_studio/mytrack_v15.wav",
  master_ebur128: { lufs: -8.2, true_peak_db: -1.1, lra: 4.5, plr_db: 7.1 },
  release_qc: {
    passed: true, codecs_checked: true, clipped_samples: 0, sub_mono_tier: "clean",
    streaming_normalization: { spotify_gain_db: -5.8, apple_music_gain_db: -7.8, youtube_gain_db: -5.8 },
    codec_roundtrip_tp_dbtp: { aac_256k: -0.4, vorbis_160k: -0.5, opus_160k: -0.3 },
    sub_stereo_20_100: { mono_loss_db: -0.05, side_to_mid_db: -42.0, corr: 0.99 },
    outro_exit: { reason: "clean_fade" }
  },
  drop_telemetry: { low_pct_st: 48.2 },
  tonal_zones: [{ zone: "Sub & Bass", level_db: -10.2 }],
  prescriptions: []
};
const out = formatAiMentorPrompt("quick_master", rep);
if (!out.includes("mytrack_v15.wav")) { console.error("Missing basename"); process.exit(2); }
if (out.includes("/Users/secretuser") || out.includes("private_studio")) { console.error("Leaked path"); process.exit(3); }
console.log("AI_MENTOR_OK");
"""
        )
        proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=True)
        assert "AI_MENTOR_OK" in proc.stdout


def test_studio_shutdown_terminates_open_sse_stream_immediately(tmp_path: Path):
    """Regression test: shutdown notification must terminate open persistent /api/events SSE streams immediately."""
    app = create_app(workspace_dir=tmp_path / "sse_shutdown_ws")
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    got_ready = threading.Event()

    def _trigger_shutdown() -> None:
        assert got_ready.wait(timeout=5.0)
        app.state._notify_shutdown()

    t = threading.Thread(target=_trigger_shutdown, daemon=True)
    t.start()

    t0 = time.monotonic()
    lines: list[str] = []
    with client.stream("GET", "/api/events") as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            lines.append(line)
            if line.startswith("event: ready"):
                got_ready.set()
    t.join(timeout=2.0)
    elapsed = time.monotonic() - t0

    assert any(ln.startswith("event: ready") for ln in lines)
    assert elapsed < 1.5, f"Persistent SSE stream took too long to close on shutdown ({elapsed:.2f}s)"
