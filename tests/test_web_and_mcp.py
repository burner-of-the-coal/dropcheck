"""Automated integration tests for dropcheck Local Browser Studio (FastAPI) and Verified MCP Server."""

from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dropcheck.core.cancel import is_pid_alive
from dropcheck.core.doctor import parse_encoders
from dropcheck.core.io import require_ffmpeg, run_subprocess, write_pcm24_wav
from dropcheck.core.master_qc import STREAMING_CODECS
from dropcheck.mcp.server import build_mcp_server
from dropcheck.web.app import create_app


def _available_non_experimental_encoders() -> set[str]:
    exe = require_ffmpeg("ffmpeg")
    proc = subprocess.run(
        [exe, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return {name for name, is_exp in parse_encoders(proc.stdout or "").items() if not is_exp}

SR = 48000


def _build_fixture_pack(tmp_path: Path) -> dict[str, Path]:
    bpm = 142.0
    spb = 60.0 * SR / bpm
    n = int(round(16 * spb))
    q = int(round(spb / 4.0))

    k = np.zeros(n, dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    lead = np.zeros(n, dtype=np.float64)
    for bi in range(16):
        s0 = int(round(bi * spb))
        spb_i = int(round(spb))
        t = np.arange(spb_i, dtype=np.float64) / SR
        e = min(n, s0 + spb_i)
        click = 0.5 * np.exp(-t / 0.0018) * np.sin(2.0 * math.pi * 3500.0 * t)
        k_beat = click + 0.45 * np.where(t < 0.20, np.exp(-np.maximum(0.0, t - 0.08) / 0.06), 0.0) * np.cos(2.0 * math.pi * 49.0 * t)
        b_beat = 0.35 * np.where(t >= q / SR, 1.0, 0.0) * np.cos(2.0 * math.pi * 49.0 * t)
        l_beat = 0.12 * np.sin(2.0 * math.pi * 1500.0 * t)
        k[s0:e] += k_beat[:e - s0]
        b[s0:e] += b_beat[:e - s0]
        lead[s0:e] += l_beat[:e - s0]

    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    p_kick = stems_dir / "01_kick.wav"
    p_bass = stems_dir / "02_bass.wav"
    p_lead = stems_dir / "04_leads.wav"
    write_pcm24_wav(p_kick, np.column_stack([k, k]), sr=SR)
    write_pcm24_wav(p_bass, np.column_stack([b, b]), sr=SR)
    write_pcm24_wav(p_lead, np.column_stack([lead, lead]), sr=SR)

    # Clean master with 2.2s silent tail (passes DistroKid)
    mix = np.column_stack([k + b + lead, k + b + lead]) * 0.65
    mix_tail = np.vstack([mix, np.zeros((int(2.2 * SR), 2))])
    p_master = tmp_path / "master.wav"
    write_pcm24_wav(p_master, mix_tail, sr=SR)

    # Second distinct track for Blind A/B (bass-heavy weak kick)
    weak = np.column_stack([0.25 * k + 1.4 * b, 0.25 * k + 1.4 * b]) * 0.55
    p_weak = tmp_path / "weak_kick.wav"
    write_pcm24_wav(p_weak, weak, sr=SR)

    return {
        "stems_dir": stems_dir,
        "kick": p_kick,
        "bass": p_bass,
        "lead": p_lead,
        "master": p_master,
        "weak": p_weak,
    }


def test_web_studio_endpoints_end_to_end(tmp_path):
    fx = _build_fixture_pack(tmp_path)
    ws_dir = tmp_path / "ws"
    # Plant a legacy orphan and a dead-PID orphan, plus a live current-PID temp dir
    orphan = ws_dir / "ab_orphaned99"
    orphan.mkdir(parents=True)
    (orphan / "stale.txt").write_text("stale")
    dead_pid_dir = ws_dir / "tmp_99999999"
    dead_pid_dir.mkdir(parents=True)
    (dead_pid_dir / "stale.txt").write_text("dead")
    live_pid_dir = ws_dir / f"tmp_{os.getpid()}"
    live_pid_dir.mkdir(parents=True)
    keep_marker = live_pid_dir / "active.txt"
    keep_marker.write_text("keep")

    app = create_app(workspace_dir=ws_dir)
    assert not orphan.exists()
    assert not dead_pid_dir.exists()
    assert keep_marker.exists()
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    # 1. Index & health & grid
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "dropcheck Studio" in r_idx.text
    assert client.get("/api/health").json()["status"] == "ok"
    assert abs(client.get("/api/grid?bpm=142").json()["beat_ms"] - 422.535) < 0.01

    # 2. Kick + Bass Phase Microscope (file upload + forgiving key 'Gm' + auto-BPM + live preview WAVs!)
    with fx["kick"].open("rb") as fk, fx["bass"].open("rb") as fb:
        r_kb = client.post(
            "/api/kb",
            data={"key": "Gm", "bass_style": "rolling_16th"},
            files={"kick_file": ("01_kick.wav", fk, "audio/wav"), "bass_file": ("02_bass.wav", fb, "audio/wav")},
        )
    assert r_kb.status_code == 200, r_kb.text
    d_kb = r_kb.json()
    assert d_kb["phase"]["status"] == "PASS"
    assert d_kb["bpm_detected"] is True
    assert d_kb["bpm_confident"] is True
    assert d_kb["bpm_confidence"] >= 0.25
    assert abs(d_kb["bpm"] - 142.0) <= 0.6
    assert len(d_kb["waveform"]["kick"]) == 360
    assert len(d_kb["waveform"]["sum"]) == 360
    assert set(d_kb["preview"]["tracks"].keys()) == {"original", "fixed", "kick", "bass"}
    r_prev = client.get(d_kb["preview"]["tracks"]["fixed"])
    assert r_prev.status_code == 200 and r_prev.content[:4] == b"RIFF"

    # 2b. Stereo-First Tab 1: Quick Master Check (1 file, zero required inputs, optional uploaded ref!)
    with fx["master"].open("rb") as fm, fx["weak"].open("rb") as fref:
        r_q = client.post(
            "/api/quick",
            data={"target": "distrokid", "check_codecs": "true"},
            files=[
                ("master_file", ("master.wav", fm, "audio/wav")),
                ("ref_files", ("weak_kick.wav", fref, "audio/wav")),
            ],
        )
    assert r_q.status_code == 200, r_q.text
    dq = r_q.json()
    assert dq["release_qc"]["passed"] is True
    assert dq["bpm_detected"] is True
    assert len(dq["tonal_zones"]) == 6
    assert dq["ref_comparison"]["n_refs"] == 1
    assert "spotify_gain_db" in dq["release_qc"]["streaming_normalization"]

    # 2c. Non-blocking async_job live progress polling + silent WAV -inf JSON safety
    import time as _time
    r_async = client.post("/api/quick", data={"master_path": str(fx["master"]), "target": "club", "async_job": "true"})
    assert r_async.status_code == 200, r_async.text
    jid = r_async.json()["job_id"]
    final_job = None
    for _ in range(120):
        pj = client.get(f"/api/jobs/{jid}").json()
        if pj["status"] in ("done", "error", "cancelled"):
            final_job = pj
            break
        _time.sleep(0.05)
    assert final_job is not None and final_job["status"] == "done"
    assert final_job["result"]["release_qc"]["passed"] is True
    assert final_job["result"]["release_qc"]["codecs_checked"] is False

    p_sil = tmp_path / "silence.wav"
    write_pcm24_wav(p_sil, np.zeros((2 * SR, 2)), sr=SR)
    r_sil = client.post("/api/quick", data={"master_path": str(p_sil), "target": "club"})
    assert r_sil.status_code == 200, r_sil.text
    # ffmpeg ebur128 emits Peak: -inf dBTP on silence -> must sanitize to JSON null without HTTP 500!
    assert r_sil.json()["master_ebur128"]["true_peak_db"] is None

    # 3. Full Audit + Snapshot + Bounce Diff
    r_a1 = client.post(
        "/api/audit",
        data={
            "bpm": "142", "key": "G1", "label": "v1", "drop_bar": "1", "drop_bars": "4",
            "stems_dir": str(fx["stems_dir"]), "master_path": str(fx["master"]),
        },
    )
    assert r_a1.status_code == 200, r_a1.text
    assert r_a1.json()["bpm_confident"] is True
    s1 = r_a1.json()["snapshot_id"]

    r_a2 = client.post(
        "/api/audit",
        data={
            "bpm": "142", "key": "G1", "label": "v2", "drop_bar": "1", "drop_bars": "4",
            "stems_dir": str(fx["stems_dir"]), "master_path": str(fx["master"]),
        },
    )
    assert r_a2.status_code == 200
    s2 = r_a2.json()["snapshot_id"]
    assert len(client.get("/api/snapshots").json()) == 2

    r_diff = client.post("/api/diff", json={"old_id": s1, "new_id": s2})
    assert r_diff.status_code == 200
    assert r_diff.json()["has_regressions"] is False

    # 3b. Persistence across server restart + single-snapshot GET + delete snapshot
    app_restarted = create_app(workspace_dir=tmp_path / "ws")
    client2 = TestClient(app_restarted, base_url="http://127.0.0.1:8765")
    snaps_after = client2.get("/api/snapshots").json()
    assert len(snaps_after) == 2
    assert client2.get(f"/api/snapshots/{s1}").status_code == 200
    assert client2.post("/api/diff", json={"old_id": s1, "new_id": s2}).status_code == 200
    r_del = client2.delete(f"/api/snapshots/{s1}")
    assert r_del.status_code == 200 and r_del.json()["remaining"] == 1
    assert len(client2.get("/api/snapshots").json()) == 1

    # 4. DistroKid Release Check
    r_rel = client.post("/api/release", data={"master_path": str(fx["master"]), "target": "distrokid", "check_codecs": "true"})
    assert r_rel.status_code == 200, r_rel.text
    assert r_rel.json()["passed"] is True

    # 5. Blind A/B Room: create -> zero spoilers -> stream WAV -> reveal with DNA diff
    r_ab = client.post(
        "/api/ab/create",
        data={
            "bpm": "142", "mode": "linear115", "clip_bars": "4", "seed": "7",
            "local_paths": f"{fx['master']}\n{fx['weak']}",
        },
    )
    assert r_ab.status_code == 200, r_ab.text
    ab = r_ab.json()
    assert len(ab["slots"]) == 2
    # Strictly zero spoiler names leaked before reveal!
    raw_ab_str = json.dumps(ab)
    assert "master" not in raw_ab_str and "weak_kick" not in raw_ab_str

    # Stream audio for Slot A
    r_wav = client.get(ab["slots"][0]["audio_url"])
    assert r_wav.status_code == 200
    assert r_wav.headers["content-type"].startswith("audio/wav")
    assert r_wav.content[:4] == b"RIFF"

    # Reveal with verdicts
    r_rev = client.post(
        f"/api/ab/{ab['session_id']}/reveal",
        json={"verdicts": {"A": {"verdict": "pass", "notes": "tighter"}, "B": {"verdict": "veto", "notes": "muddy"}}},
    )
    assert r_rev.status_code == 200, r_rev.text
    rev = r_rev.json()
    assert len(rev["revealed"]) == 2
    assert rev["acoustic_dna_diff"]["n_liked"] == 1
    assert rev["acoustic_dna_diff"]["n_vetoed"] == 1


def test_localhost_host_and_origin_security_middleware(tmp_path):
    app = create_app(workspace_dir=tmp_path / "sec_ws")

    # 1. Valid loopback Hosts + matching Origin allowed
    for base in ("http://127.0.0.1:8765", "http://localhost:8765", "http://[::1]:8765"):
        c = TestClient(app, base_url=base)
        assert c.get("/api/health").status_code == 200
        assert c.get("/api/health", headers={"origin": base}).status_code == 200

    # 2. DNS rebinding / non-localhost Hosts rejected with 403 (including default testserver!)
    c_default = TestClient(app)
    assert c_default.get("/api/health").status_code == 403
    c_local = TestClient(app, base_url="http://127.0.0.1:8765")
    for bad_host in ("evil.com", "evil.com:8765", "127.0.0.1.evil.com:8765", "192.168.1.5:8765"):
        assert c_local.get("/api/health", headers={"host": bad_host}).status_code == 403

    # 3. Cross-origin / null / wrong-port Origin rejected with 403
    for bad_origin in ("https://evil.com", "http://evil.com:8765", "http://localhost:3000", "null"):
        assert c_local.post("/api/quick", headers={"origin": bad_origin}).status_code == 403

    # 4. Cross-site form POST (Sec-Fetch-Site or cross-origin Referer without Origin) rejected with 403
    assert c_local.post("/api/quick", headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert c_local.post("/api/quick", headers={"referer": "https://evil.com/form"}).status_code == 403


def test_progressive_quick_job_and_true_subprocess_cancel(tmp_path):
    fx = _build_fixture_pack(tmp_path)
    app = create_app(workspace_dir=tmp_path / "prog_ws")
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    # 1. Progressive Tab 1 async job: emits partial_result with codecs_pending=True BEFORE final done!
    r_start = client.post(
        "/api/quick",
        data={"master_path": str(fx["master"]), "target": "distrokid", "check_codecs": "true", "async_job": "true"},
    )
    assert r_start.status_code == 200, r_start.text
    assert r_start.json()["progress_pct"] == 0  # truthful 0% start (no fake floor!)
    jid = r_start.json()["job_id"]

    saw_partial = False
    final_job = None
    for _ in range(300):
        pj = client.get(f"/api/jobs/{jid}").json()
        if pj["status"] == "running" and pj.get("partial_result"):
            pr = pj["partial_result"]
            assert pr["release_qc"]["codecs_pending"] is True
            assert pr["master_ebur128"]["lufs"] is not None
            assert len(pr["tonal_zones"]) == 6
            saw_partial = True
        if pj["status"] in ("done", "error", "cancelled"):
            final_job = pj
            break
        time.sleep(0.02)

    assert saw_partial is True, "Expected progressive partial_result before streaming codecs finished"
    assert final_job is not None and final_job["status"] == "done"
    rel = final_job["result"]["release_qc"]
    assert rel["codecs_pending"] is False
    assert rel["codecs_checked"] is True
    avail_encoders = _available_non_experimental_encoders()
    assert "aac" in avail_encoders
    if sys.platform.startswith("linux") and os.environ.get("CI"):
        assert all(codec in avail_encoders for _, codec, *_ in STREAMING_CODECS), (
            f"Linux CI ffmpeg must include all streaming encoders; got {sorted(avail_encoders)}"
        )
    assert rel["codec_roundtrip_tp_dbtp"]["aac_256k"] is not None
    gate_by_id = {g["id"]: g for g in rel["gate_details"]}
    for key, codec, *_ in STREAMING_CODECS:
        gate = gate_by_id[f"{key}_no_clip"]
        if codec in avail_encoders:
            assert rel["codec_roundtrip_tp_dbtp"][key] is not None, f"Expected {key} ({codec}) measurement"
            assert gate["applicable"] is True
            assert gate["status"] == "pass"
        else:
            # Explicit non-silent unavailable reporting when host ffmpeg omits optional encoder
            # (e.g. Homebrew ffmpeg 9.1+ on macOS built without libvorbis).
            assert rel["codec_roundtrip_tp_dbtp"][key] is None
            assert gate["applicable"] is False
            assert gate["status"] == "info"
            assert "unavailable" in gate["detail"].lower()
    assert rel["passed"] is True

    # 2. True subprocess cancel: kill active tracked Popen immediately & keep worker pool unblocked!
    def _slow_subprocess_job(_prog, _part):
        run_subprocess([sys.executable, "-c", "import time; time.sleep(30)"], text=True, check=True)
        return {"unreachable": True}

    started = app.state._start_job(_slow_subprocess_job, initial_stage="Running slow subprocess...")
    slow_id = started["job_id"]
    cancel_tok = app.state._jobs[slow_id]["_cancel"]

    pids: list[int] = []
    for _ in range(100):
        pids = cancel_tok.active_pids()
        if pids:
            break
        time.sleep(0.02)
    assert len(pids) == 1
    child_pid = pids[0]
    assert is_pid_alive(child_pid) is True

    r_cancel = client.post(f"/api/jobs/{slow_id}/cancel")
    assert r_cancel.status_code == 200
    assert r_cancel.json()["status"] == "cancelled"
    assert r_cancel.json()["terminated_processes"] >= 1
    deadline = time.monotonic() + 5.0
    while is_pid_alive(child_pid) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert is_pid_alive(child_pid) is False

    # Worker pool remains healthy and immediately executes a fresh job!
    r_next = client.post("/api/quick", data={"master_path": str(fx["master"]), "target": "club", "async_job": "true"})
    next_id = r_next.json()["job_id"]
    done_next = None
    for _ in range(150):
        pj = client.get(f"/api/jobs/{next_id}").json()
        if pj["status"] in ("done", "error", "cancelled"):
            done_next = pj
            break
        time.sleep(0.03)
    assert done_next is not None and done_next["status"] == "done"


def _extract_mcp_result(raw) -> dict:
    """Handle mcp v2 `CallToolResult`, `(contents, structured_dict)` tuple, or plain content lists."""
    if getattr(raw, "structured_content", None) and isinstance(raw.structured_content, dict):
        return raw.structured_content
    if hasattr(raw, "content"):
        raw = raw.content
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict):
        return raw[1]
    if isinstance(raw, dict):
        return raw
    items = raw[0] if isinstance(raw, tuple) else raw
    for item in items:
        txt = getattr(item, "text", None)
        if txt:
            return json.loads(txt)
    raise AssertionError(f"Could not decode MCP tool result: {raw!r}")


def test_mcp_server_tools_and_provenance(tmp_path):
    fx = _build_fixture_pack(tmp_path)
    server = build_mcp_server()

    async def _run():
        tools = await server.list_tools()
        names = {t.name for t in tools}
        expected = {
            "tempo_grid", "quick_master_check", "analyze_kb_phase", "audit_mix",
            "diff_bounces", "check_release", "create_blind_ab", "reveal_blind_ab",
        }
        assert expected.issubset(names), f"Missing MCP tools: {expected - names}"

        qm = _extract_mcp_result(await server.call_tool("quick_master_check", {
            "master_path": str(fx["master"]), "target": "distrokid",
        }))
        assert qm["release_qc"]["passed"] is True
        assert qm["verified_truth_tested"] is True
        assert qm["ear_check_required"] is True

        g = _extract_mcp_result(await server.call_tool("tempo_grid", {"bpm": 142.0}))
        assert abs(g["beat_ms"] - 422.535) < 0.01
        assert g["verified_truth_tested"] is True
        assert g["ear_check_required"] is True

        kb = _extract_mcp_result(await server.call_tool("analyze_kb_phase", {
            "kick_path": str(fx["kick"]), "bass_path": str(fx["bass"]), "bpm": 142.0, "key": "G1",
        }))
        assert kb["phase"]["status"] == "PASS"
        assert kb["verified_truth_tested"] is True

        aud = _extract_mcp_result(await server.call_tool("audit_mix", {
            "bpm": 142.0, "stems_dir": str(fx["stems_dir"]), "master_path": str(fx["master"]),
            "key": "G1", "drop_bar": 1, "drop_bars": 4,
        }))
        assert aud["stems"]["n_stems"] == 3
        assert aud["ear_check_required"] is True

        rep1 = tmp_path / "r1.json"
        rep1.write_text(json.dumps(aud))
        df = _extract_mcp_result(await server.call_tool("diff_bounces", {
            "old_report_path": str(rep1), "new_report_path": str(rep1),
        }))
        assert df["has_regressions"] is False

        rel = _extract_mcp_result(await server.call_tool("check_release", {
            "master_path": str(fx["master"]), "target": "distrokid", "check_codecs": True,
        }))
        assert rel["passed"] is True

        ab_dir = tmp_path / "mcp_ab"
        ab = _extract_mcp_result(await server.call_tool("create_blind_ab", {
            "track_paths": [str(fx["master"]), str(fx["weak"])],
            "out_dir": str(ab_dir), "bpm": 142.0, "clip_bars": 4, "seed": 5,
        }))
        assert ab["n_clips"] == 2
        rev = _extract_mcp_result(await server.call_tool("reveal_blind_ab", {"session_dir": str(ab_dir)}))
        assert len(rev["revealed"]) == 2
        assert rev["verified_truth_tested"] is True

    asyncio.run(_run())
