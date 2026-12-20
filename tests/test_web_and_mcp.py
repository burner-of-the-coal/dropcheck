"""Automated integration tests for dropcheck Local Browser Studio (FastAPI) and Verified MCP Server."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from dropcheck.core.io import write_pcm24_wav
from dropcheck.mcp.server import build_mcp_server
from dropcheck.web.app import create_app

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
    app = create_app(workspace_dir=tmp_path / "ws")
    client = TestClient(app)

    # 1. Index & health & grid
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "dropcheck Studio" in r_idx.text
    assert client.get("/api/health").json()["status"] == "ok"
    assert abs(client.get("/api/grid?bpm=142").json()["beat_ms"] - 422.535) < 0.01

    # 2. Kick + Bass Phase Microscope (file upload mode) + zoomed waveform check
    with fx["kick"].open("rb") as fk, fx["bass"].open("rb") as fb:
        r_kb = client.post(
            "/api/kb",
            data={"bpm": "142", "key": "G1"},
            files={"kick_file": ("01_kick.wav", fk, "audio/wav"), "bass_file": ("02_bass.wav", fb, "audio/wav")},
        )
    assert r_kb.status_code == 200, r_kb.text
    d_kb = r_kb.json()
    assert d_kb["phase"]["status"] == "PASS"
    assert len(d_kb["waveform"]["kick"]) == 360
    assert len(d_kb["waveform"]["sum"]) == 360

    # 3. Full Audit + Snapshot + Bounce Diff
    r_a1 = client.post(
        "/api/audit",
        data={
            "bpm": "142", "key": "G1", "label": "v1", "drop_bar": "1", "drop_bars": "4",
            "stems_dir": str(fx["stems_dir"]), "master_path": str(fx["master"]),
        },
    )
    assert r_a1.status_code == 200, r_a1.text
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
            "tempo_grid", "analyze_kb_phase", "audit_mix",
            "diff_bounces", "check_release", "create_blind_ab", "reveal_blind_ab",
        }
        assert expected.issubset(names), f"Missing MCP tools: {expected - names}"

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
