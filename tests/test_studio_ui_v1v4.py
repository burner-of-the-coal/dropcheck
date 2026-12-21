"""Tests for Studio UI V1 (active-drop clip caching & staleness) and V4 (indexed workspace & diff UX)."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dropcheck.core.io import write_pcm24_wav
from dropcheck.core.workspace import WorkspaceStore
from dropcheck.web import app as web_app_mod
from dropcheck.web.app import create_app

SR = 48000
STATIC_DIR = Path(__file__).resolve().parent.parent / "src" / "dropcheck" / "web" / "static"


def _synth_master(
    bpm: float = 142.0,
    beats: int = 16,
    *,
    bass_amp: float = 0.35,
    high_amp: float = 0.08,
    gain: float = 0.60,
) -> np.ndarray:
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
        high = high_amp * np.sin(2.0 * math.pi * 2400.0 * t)
        mono[s0:e] += (kick + bass + high)[: e - s0]
    return np.column_stack([mono, mono]) * gain


def _fake_report(
    *,
    lufs: float = -8.5,
    bpm: float = 142.0,
    tp: float = -1.0,
    phase_deg: float = 5.0,
    peak_gr_db: float = 1.8,
) -> dict:
    return {
        "bpm": bpm,
        "bpm_confident": True,
        "master_ebur128": {"lufs": lufs, "true_peak_db": tp, "lra": 4.2, "plr_db": round(tp - lufs, 2)},
        "phase": {"handoff_phase_deg": phase_deg, "handoff_phase_signed_deg": phase_deg, "status": "PASS" if phase_deg <= 10 else "WARN"},
        "limiter_gr": {"peak_gr_db": peak_gr_db},
        "prescriptions": [],
        "ear_check_required": True,
    }


def test_studio_assets_serve_v1_v4_controls_and_custom_tooltips(tmp_path: Path):
    app = create_app(workspace_dir=tmp_path / "ws")
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    r_html = client.get("/")
    r_js = client.get("/static/app.js")
    r_css = client.get("/static/styles.css")
    assert r_html.status_code == 200
    assert r_js.status_code == 200
    assert r_css.status_code == 200

    html = r_html.text
    js = r_js.text
    css = r_css.text

    # Tab 2 Auto-Queue helper note + inline error container
    assert 'id="ab-cache-note"' in html
    assert 'id="ab-queue-error"' in html
    assert "master.wav" in html

    # Tab 4 arbitrary A vs B diff controls + explicit workspace warning banner
    assert 'id="diff-old"' in html
    assert 'id="diff-new"' in html
    assert "Compare A vs B" in html
    assert 'id="workspace-error-notice"' in html

    # Custom tooltip mechanism (data-tip / #dc-tooltip) with ZERO native title="..." regressions
    assert "data-tip=" in html
    assert "dc-tooltip" in js
    assert "data-tip" in js
    assert not re.search(r'\btitle="', html), "Found native title=\"...\" attribute in index.html (must use data-tip)"
    assert not re.search(r'\btitle="', js), "Found native title=\"...\" attribute in app.js (must use data-tip)"

    # V1/V4 metadata status pills & explicit error wiring in app.js
    for token in (
        "Cached clip",
        "Master updated",
        "Clip warn",
        "Diff warn",
        "ab_source",
        "master_stale",
        "has_cached_clip",
        "cached_clip_error",
        "prev_diff_error",
        "latest_error",
        "vs Latest",
        "renderSnapshotStatusPills",
        "renderAutoAbError",
        "setSseWorkspaceError",
    ):
        assert token in js, f"Missing expected V1/V4 UI token in app.js: {token!r}"

    # Consistent dark-theme CSS classes for new badges and inline notices
    for cls in (".badge.cached-clip", ".badge.stale", ".inline-alert", ".diff-header-bar", ".dc-tooltip"):
        assert cls in css, f"Missing expected CSS rule {cls!r} in styles.css"

    # Syntax check via Node (`node --check`) + runtime pill renderer + hostile XSS escaping check
    if not shutil.which("node"):
        pytest.skip("node not installed")

    chk = subprocess.run(
        ["node", "--check", str(STATIC_DIR / "app.js")],
        capture_output=True,
        text=True,
    )
    assert chk.returncode == 0, f"node --check failed:\n{chk.stderr}"

    # Extract and exercise renderSnapshotStatusPills in Node (normal + hostile XSS inputs)
    start_idx = js.index("function renderSnapshotStatusPills(s)")
    end_idx = js.index("async function refreshSnapshots()")
    fn_src = js[start_idx:end_idx]
    node_script = (
        'const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", \'"\': "&quot;" }[c]));\n'
        + fn_src
        + """
const html1 = renderSnapshotStatusPills({
  ab_source: "cached_clip",
  has_cached_clip: true,
  cached_clip_bars: 8,
  cached_clip_dur_s: 13.52,
  master_stale: true,
  cached_clip_error: null,
  prev_diff_error: null,
});
if (!html1.includes("Cached clip") || !html1.includes("Master updated")) {
  console.error("Missing expected cached/stale pills:", html1);
  process.exit(2);
}
if (html1.includes('title="') || !html1.includes('data-tip="')) {
  console.error("Tooltip attribute regression:", html1);
  process.exit(3);
}
const html2 = renderSnapshotStatusPills({
  ab_source: null,
  has_cached_clip: false,
  master_stale: true,
  cached_clip_error: "RuntimeError: TOCTOU mismatch",
  prev_diff_error: "Auto-diff skipped because previous snapshot is unreadable",
});
if (!html2.includes("Clip warn") || !html2.includes("Diff warn") || !html2.includes("TOCTOU")) {
  console.error("Missing explicit error warning pills:", html2);
  process.exit(4);
}
const xssHtml = renderSnapshotStatusPills({
  ab_source: null,
  has_cached_clip: false,
  master_stale: false,
  cached_clip_error: '"><img src=x onerror=alert(1)>',
  prev_diff_error: '<script>alert("xss")</script>',
});
if (xssHtml.includes("<img") || xssHtml.includes("<script>")) {
  console.error("Unescaped XSS payload in status pills:", xssHtml);
  process.exit(5);
}
if (!xssHtml.includes("&lt;img") || !xssHtml.includes("&lt;script&gt;") || !xssHtml.includes("&quot;")) {
  console.error("Expected HTML-escaped entities in status pills:", xssHtml);
  process.exit(6);
}
console.log("PILLS_OK");
"""
    )
    proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=True)
    assert "PILLS_OK" in proc.stdout


def test_workspace_snapshots_api_exposes_v1_v4_summary_fields(tmp_path: Path):
    ws = tmp_path / "ws"
    master = tmp_path / "master.wav"
    write_pcm24_wav(master, _synth_master(beats=16, bass_amp=0.15, high_amp=0.40), sr=SR)

    store = WorkspaceStore(ws)
    s1 = store.append_snapshot(_fake_report(lufs=-9.5), label="v1_initial", source="watch", master_path=master)

    # Overwrite master.wav in place so v1 becomes stale while staying Blind-A/B comparable via its cached clip
    write_pcm24_wav(master, _synth_master(beats=20, bass_amp=0.50, high_amp=0.05), sr=SR)
    s2 = store.append_snapshot(_fake_report(lufs=-8.3), label="v2_overwritten", source="watch", master_path=master)

    # Corrupt audio file -> explicit cached_clip_error (zero silent fallback)
    bad_audio = tmp_path / "broken_master.wav"
    bad_audio.write_bytes(b"not a wav file")
    s3 = store.append_snapshot(_fake_report(lufs=-7.9), label="v3_bad_clip", source="cli", master_path=bad_audio)

    # Corrupt v3 snapshot JSON on disk -> appending v4 records explicit prev_diff_error
    (ws / "snapshots" / f"{s3['id']}.json").write_text("{corrupt", encoding="utf-8")
    s4 = store.append_snapshot(_fake_report(lufs=-7.4), label="v4_after_corrupt", source="ui")

    app = create_app(workspace_dir=ws)
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    # Localhost security guard still enforced on /api/workspace/snapshots
    assert client.get("/api/workspace/snapshots", headers={"host": "evil.example:8765"}).status_code == 403
    assert client.get("/api/workspace/snapshots", headers={"origin": "https://evil.example"}).status_code == 403

    r_ws = client.get("/api/workspace/snapshots")
    r_legacy = client.get("/api/snapshots")
    assert r_ws.status_code == 200
    assert r_legacy.status_code == 200
    assert r_ws.json() == r_legacy.json()

    rows = {row["id"]: row for row in r_ws.json()}
    assert list(rows.keys()) == [s1["id"], s2["id"], s3["id"], s4["id"]]

    # v1: stale master on disk, cached clip intact
    assert rows[s1["id"]]["ab_source"] == "cached_clip"
    assert rows[s1["id"]]["has_cached_clip"] is True
    assert rows[s1["id"]]["master_stale"] is True
    assert rows[s1["id"]]["ab_eligible"] is True
    assert rows[s1["id"]]["cached_clip_error"] is None

    # v2: fresh master + cached clip
    assert rows[s2["id"]]["ab_source"] == "cached_clip"
    assert rows[s2["id"]]["has_cached_clip"] is True
    assert rows[s2["id"]]["master_stale"] is False
    assert rows[s2["id"]]["ab_eligible"] is True
    assert rows[s2["id"]]["cached_clip_error"] is None

    # v3: explicit cached_clip_error surfaced
    assert rows[s3["id"]]["has_cached_clip"] is False
    assert isinstance(rows[s3["id"]]["cached_clip_error"], str) and len(rows[s3["id"]]["cached_clip_error"]) > 0

    # v4: explicit prev_diff_error surfaced
    assert isinstance(rows[s4["id"]]["prev_diff_error"], str) and s3["id"] in rows[s4["id"]]["prev_diff_error"]


def test_api_diff_compares_arbitrary_non_adjacent_snapshots(tmp_path: Path):
    ws = tmp_path / "diff_ws"
    store = WorkspaceStore(ws)
    s1 = store.append_snapshot(_fake_report(lufs=-10.2, tp=-1.4, phase_deg=24.0, peak_gr_db=3.6), label="v11")
    _s2 = store.append_snapshot(_fake_report(lufs=-9.1, tp=-1.1, phase_deg=14.0, peak_gr_db=2.5), label="v12")
    s3 = store.append_snapshot(_fake_report(lufs=-8.0, tp=-0.9, phase_deg=3.5, peak_gr_db=1.4), label="v15")

    app = create_app(workspace_dir=ws)
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    # Cross-origin blocked on /api/diff
    assert client.post(
        "/api/diff",
        json={"old_id": s1["id"], "new_id": s3["id"]},
        headers={"origin": "https://evil.example"},
    ).status_code == 403

    # Arbitrary non-adjacent comparison v11 -> v15 (skipping v12)
    r = client.post("/api/diff", json={"old_id": s1["id"], "new_id": s3["id"]})
    assert r.status_code == 200, r.text
    diff = r.json()
    by_metric = {c["metric"]: c for c in diff["changes"]}
    assert by_metric["Integrated LUFS"]["old"] == -10.2
    assert by_metric["Integrated LUFS"]["new"] == -8.0
    assert abs(by_metric["Integrated LUFS"]["delta"] - 2.2) < 0.01
    assert by_metric["Handoff phase"]["old"] == 24.0
    assert by_metric["Handoff phase"]["new"] == 3.5
    assert by_metric["Handoff phase"]["status"] == "IMPROVED"
    assert by_metric["Master Peak GR"]["old"] == 3.6
    assert by_metric["Master Peak GR"]["new"] == 1.4
    assert by_metric["Master Peak GR"]["status"] == "IMPROVED"
    assert diff["n_improved"] >= 2

    # Reverse direction v15 -> v11 reports regression cleanly
    r_rev = client.post("/api/diff", json={"old_id": s3["id"], "new_id": s1["id"]})
    assert r_rev.status_code == 200
    assert r_rev.json()["has_regressions"] is True

    # Unknown snapshot ID returns 404
    assert client.post("/api/diff", json={"old_id": "missing_snap", "new_id": s3["id"]}).status_code == 404


def test_api_ab_from_snapshots_zero_spoilers_and_exceeded_clip_bars_error(tmp_path: Path):
    ws = tmp_path / "ab_ws"
    m1 = tmp_path / "secret_master_alpha.wav"
    m2 = tmp_path / "secret_master_beta.wav"
    # 12-bar (48-beat) masters cached at 4 bars so cached_clip_full_source is False
    write_pcm24_wav(m1, _synth_master(bpm=142.0, beats=48, bass_amp=0.15, high_amp=0.45), sr=SR)
    write_pcm24_wav(m2, _synth_master(bpm=142.0, beats=48, bass_amp=0.55, high_amp=0.02), sr=SR)

    store = WorkspaceStore(ws)
    s1 = store.append_snapshot(_fake_report(lufs=-9.0, bpm=142.0), label="secret_alpha_v1", master_path=m1, clip_bars=4)
    s2 = store.append_snapshot(_fake_report(lufs=-8.2, bpm=142.0), label="secret_beta_v2", master_path=m2, clip_bars=4)

    # Overwrite m1 in place and delete m2 so both snapshots are stale and rely on their 4-bar cached clips
    write_pcm24_wav(m1, _synth_master(bpm=142.0, beats=20, bass_amp=0.40), sr=SR)
    m2.unlink()

    app = create_app(workspace_dir=ws)
    client = TestClient(app, base_url="http://127.0.0.1:8765")

    # 1. Requesting clip_bars=8 exceeds 4-bar cached clip on stale master -> clean HTTP 400 with ZERO spoilers!
    r_err = client.post("/api/ab/from-snapshots", json={"count": 2, "mode": "linear115", "clip_bars": 8})
    assert r_err.status_code == 400
    err_body = r_err.json()
    assert "detail" in err_body
    assert "exceeds cached clip length" in err_body["detail"]
    assert "4 or fewer" in err_body["detail"]
    for forbidden in (
        "secret_alpha_v1",
        "secret_beta_v2",
        "secret_master_alpha",
        "secret_master_beta",
        s1["id"],
        s2["id"],
        str(tmp_path),
    ):
        assert forbidden not in err_body["detail"], f"Auto-queue 400 error leaked spoiler: {forbidden!r}"

    # 1b. Explicit snapshot_ids mode still includes the snapshot label on exceeded clip_bars 400
    r_explicit_err = client.post(
        "/api/ab/from-snapshots",
        json={"snapshot_ids": [s1["id"], s2["id"]], "mode": "linear115", "clip_bars": 8},
    )
    assert r_explicit_err.status_code == 400
    assert "exceeds cached clip length" in r_explicit_err.json()["detail"]
    assert "secret_alpha_v1" in r_explicit_err.json()["detail"]

    # 2. Requesting clip_bars=4 succeeds with STRICT zero-spoiler response!
    r_ok = client.post("/api/ab/from-snapshots", json={"count": 2, "mode": "linear115", "clip_bars": 4, "seed": 19})
    assert r_ok.status_code == 200, r_ok.text
    ab = r_ok.json()
    assert ab["n_queued"] == 2
    assert len(ab["slots"]) == 2
    raw_ab = json.dumps(ab)
    for forbidden in (
        "secret_alpha_v1",
        "secret_beta_v2",
        "secret_master_alpha",
        "secret_master_beta",
        s1["id"],
        s2["id"],
        "clips",
        str(tmp_path),
    ):
        assert forbidden not in raw_ab, f"Spoiler leak in /api/ab/from-snapshots response: {forbidden!r}"


def test_sse_events_surfaces_latest_error_explicitly(tmp_path: Path):
    ws = tmp_path / "sse_err_ws"
    store = WorkspaceStore(ws)
    s1 = store.append_snapshot(_fake_report(lufs=-8.8), label="corrupt_latest")
    (ws / "snapshots" / f"{s1['id']}.json").write_text("{broken json", encoding="utf-8")

    app = create_app(workspace_dir=ws)
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    r = client.get("/api/events?once=true")
    assert r.status_code == 200
    data_line = next(ln for ln in r.text.splitlines() if ln.startswith("data: "))
    evt = json.loads(data_line[len("data: "):])
    assert evt["snapshots_count"] == 1
    assert "latest_error" in evt and s1["id"] in evt["latest_error"]


def test_api_ab_from_snapshots_redacts_unexpected_exceptions_sync_and_async(tmp_path: Path, monkeypatch):
    ws = tmp_path / "ab_exc_ws"
    m1 = tmp_path / "secret_master_alpha.wav"
    m2 = tmp_path / "secret_master_beta.wav"
    write_pcm24_wav(m1, _synth_master(bpm=142.0, beats=16, bass_amp=0.15), sr=SR)
    write_pcm24_wav(m2, _synth_master(bpm=142.0, beats=16, bass_amp=0.50), sr=SR)

    store = WorkspaceStore(ws)
    s1 = store.append_snapshot(_fake_report(lufs=-9.0, bpm=142.0), label="secret_alpha_v1", master_path=m1, clip_bars=4)
    s2 = store.append_snapshot(_fake_report(lufs=-8.2, bpm=142.0), label="secret_beta_v2", master_path=m2, clip_bars=4)

    def _boom(*_args, **_kwargs):
        raise RuntimeError(f"decoder failed on {m1} (label=secret_alpha_v1, id={s1['id']})")

    monkeypatch.setattr(web_app_mod, "create_blind_session", _boom)

    app = create_app(workspace_dir=ws)
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    forbidden_tokens = (
        "secret_alpha_v1",
        "secret_beta_v2",
        "secret_master_alpha",
        "secret_master_beta",
        s1["id"],
        s2["id"],
        str(tmp_path),
    )

    # 1. Sync anonymous auto-queue catches unexpected exceptions without leaking spoilers
    r_sync = client.post("/api/ab/from-snapshots", json={"count": 2, "clip_bars": 4})
    assert r_sync.status_code == 400
    sync_detail = r_sync.json()["detail"]
    for tok in forbidden_tokens:
        assert tok not in sync_detail, f"Sync 400 leaked spoiler {tok!r}: {sync_detail!r}"

    # 2. Async anonymous auto-queue job error AND stage must NOT leak spoilers
    r_async = client.post("/api/ab/from-snapshots", json={"count": 2, "clip_bars": 4, "async_job": True})
    assert r_async.status_code == 200
    jid = r_async.json()["job_id"]
    deadline = time.monotonic() + 5.0
    job_state = None
    while time.monotonic() < deadline:
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] != "running":
            job_state = j
            break
        time.sleep(0.05)
    assert job_state is not None and job_state["status"] == "error"
    for field in ("error", "stage"):
        val = str(job_state.get(field) or "")
        for tok in forbidden_tokens:
            assert tok not in val, f"Async job {field!r} leaked spoiler {tok!r}: {val!r}"

    # 3. Generic "no readable clip" 400 when resolve_ab_audio returns (None, None) in anonymous mode
    monkeypatch.setattr(app.state._workspace, "resolve_ab_audio", lambda _s: (None, None))
    r_missing = client.post("/api/ab/from-snapshots", json={"count": 2, "clip_bars": 4})
    assert r_missing.status_code == 400
    missing_detail = r_missing.json()["detail"]
    assert "no readable cached clip" in missing_detail
    for tok in forbidden_tokens:
        assert tok not in missing_detail, f"Missing-clip 400 leaked spoiler {tok!r}: {missing_detail!r}"


def test_api_ab_from_snapshots_min_feasible_bars_hint_across_duration_and_multi_bounce(tmp_path: Path):
    # Case A: dur_exceeded only (8-bar clip cached at default 132 BPM = 14.5s, report BPM 120 -> floor(14.5*120/240) = 7 bars!)
    ws_dur = tmp_path / "dur_ws"
    m_a = tmp_path / "dur_a.wav"
    m_b = tmp_path / "dur_b.wav"
    write_pcm24_wav(m_a, _synth_master(bpm=142.0, beats=48), sr=SR)
    write_pcm24_wav(m_b, _synth_master(bpm=142.0, beats=48), sr=SR)

    store_dur = WorkspaceStore(ws_dur)
    s_a = store_dur.append_snapshot(_fake_report(bpm=120.0), label="secret_dur_a", master_path=m_a, clip_bars=8)
    s_b = store_dur.append_snapshot(_fake_report(bpm=120.0), label="secret_dur_b", master_path=m_b, clip_bars=8)
    # Simulate an 8-bar clip whose duration is only 14.5s (e.g. cached at 132 BPM) and truncated, with deleted masters
    for sid in (s_a["id"], s_b["id"]):
        sp = ws_dur / "snapshots" / f"{sid}.json"
        rec = json.loads(sp.read_text(encoding="utf-8"))
        rec["cached_clip_bars"] = 8.0
        rec["cached_clip_dur_s"] = 14.5
        rec["cached_clip_full_source"] = False
        sp.write_text(json.dumps(rec), encoding="utf-8")
    m_a.unlink()
    m_b.unlink()

    client_dur = TestClient(create_app(workspace_dir=ws_dur), base_url="http://127.0.0.1:8765")
    r_dur = client_dur.post("/api/ab/from-snapshots", json={"count": 2, "clip_bars": 8})
    assert r_dur.status_code == 400
    dur_detail = r_dur.json()["detail"]
    assert "exceeds cached clip length" in dur_detail
    assert "7 or fewer" in dur_detail
    assert "8 or fewer" not in dur_detail
    assert "secret_dur_a" not in dur_detail and "secret_dur_b" not in dur_detail

    # Case B: multi-bounce minimum cap (first failing bounce has 6 bars, second has 4 bars -> must recommend 4, not 6!)
    ws_multi = tmp_path / "multi_cap_ws"
    m1 = tmp_path / "m_6bar.wav"
    m2 = tmp_path / "m_4bar.wav"
    write_pcm24_wav(m1, _synth_master(bpm=142.0, beats=48), sr=SR)
    write_pcm24_wav(m2, _synth_master(bpm=142.0, beats=48), sr=SR)
    store_m = WorkspaceStore(ws_multi)
    store_m.append_snapshot(_fake_report(bpm=142.0), label="secret_six", master_path=m1, clip_bars=6)
    store_m.append_snapshot(_fake_report(bpm=142.0), label="secret_four", master_path=m2, clip_bars=4)
    m1.unlink()
    m2.unlink()

    client_m = TestClient(create_app(workspace_dir=ws_multi), base_url="http://127.0.0.1:8765")
    r_m = client_m.post("/api/ab/from-snapshots", json={"count": 2, "clip_bars": 8})
    assert r_m.status_code == 400
    m_detail = r_m.json()["detail"]
    assert "4 or fewer" in m_detail
    assert "6 or fewer" not in m_detail
    assert "secret_six" not in m_detail and "secret_four" not in m_detail



def test_release_warn_tier_badges_and_banner_in_app_js():
    """Studio UI renders warn gates as amber WARN (never green PASS) and uses custom data-tip (zero title=)."""
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert not re.search(r'\btitle="', js), 'Found native title="..." attribute in app.js (must use data-tip)'
    if not shutil.which("node"):
        pytest.skip("node not installed")

    chk = subprocess.run(["node", "--check", str(STATIC_DIR / "app.js")], capture_output=True, text=True)
    assert chk.returncode == 0, f"node --check failed:\n{chk.stderr}"

    s_badge = js.index("function badge(status, labelOverride)")
    e_badge = js.index("\n  function ", s_badge + 1)
    s_rel = js.index("function renderReleaseGateBadge(g)")
    e_rel = js.index("function renderQuickReport(")
    snippet = (
        'const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", \'"\': "&quot;" }[c]));\n'
        + js[s_badge:e_badge]
        + "\n"
        + js[s_rel:e_rel]
        + """
const bWarn = renderReleaseGateBadge({ status: "warn", passed: true, applicable: true });
const bPass = renderReleaseGateBadge({ status: "pass", passed: true, applicable: true });
const bFail = renderReleaseGateBadge({ status: "fail", passed: false, applicable: true });
const bInfo = renderReleaseGateBadge({ status: "info", passed: true, applicable: false });
const bPend = renderReleaseGateBadge({ status: "pending", passed: true, applicable: true });
if (!bWarn.includes('badge warn') || !bWarn.includes('>WARN<') || bWarn.includes('PASS')) {
  console.error("warn gate rendered wrongly:", bWarn); process.exit(2);
}
if (!bPass.includes('badge pass') || !bPass.includes('>PASS<')) { console.error("pass bad:", bPass); process.exit(3); }
if (!bFail.includes('badge fail') || !bFail.includes('>FAIL<')) { console.error("fail bad:", bFail); process.exit(4); }
if (!bInfo.includes('badge muted') || !bInfo.includes('>INFO<')) { console.error("info bad:", bInfo); process.exit(5); }
if (!bPend.includes('badge info') || !bPend.includes('TESTING')) { console.error("pend bad:", bPend); process.exit(6); }

const stWarn = releaseBannerState(
  { passed: true, core_passed: true, codecs_checked: true, gate_details: [{ id: "tp", status: "warn" }] },
  "Streaming Guidelines", false, 3.1
);
if (stWarn.bannerCls !== "warn" || !stWarn.bannerTitle.includes("PASS (with guideline warnings)") || !stWarn.bannerBadge.includes("badge warn") || stWarn.bannerBadge.includes('title="') || !stWarn.bannerBadge.includes('data-tip="')) {
  console.error("warn banner bad:", stWarn); process.exit(7);
}
const stPass = releaseBannerState(
  { passed: true, core_passed: true, codecs_checked: true, gate_details: [{ id: "tp", status: "pass" }] },
  "Streaming Guidelines", false, 3.1
);
if (stPass.bannerCls !== "pass" || !stPass.bannerBadge.includes("badge pass")) {
  console.error("pass banner bad:", stPass); process.exit(8);
}
const stFail = releaseBannerState(
  { passed: false, core_passed: false, codecs_checked: true, gate_details: [{ id: "tp", status: "fail" }] },
  "Streaming Guidelines", false, 3.1
);
if (stFail.bannerCls !== "fail" || !stFail.bannerBadge.includes("badge fail")) {
  console.error("fail banner bad:", stFail); process.exit(9);
}
const stPartialCodec = releaseBannerState(
  {
    passed: true, core_passed: true, codecs_checked: true,
    gate_details: [
      { id: "aac_256k_no_clip", status: "pass", applicable: true, detail: "ok" },
      { id: "vorbis_160k_no_clip", status: "info", applicable: false, detail: "Encoder unavailable in local ffmpeg" },
    ],
  },
  "Streaming Guidelines", false, 3.1
);
if (stPartialCodec.bannerSub.includes("all passed") || !stPartialCodec.bannerSub.includes("INFO")) {
  console.error("partial codec banner lied:", stPartialCodec); process.exit(10);
}
const stProbeErr = releaseBannerState(
  {
    passed: true, core_passed: true, codecs_checked: false, codec_encoder_probe_error: "ffmpeg exited 1",
    gate_details: [{ id: "aac_256k_no_clip", status: "info", applicable: false, detail: "Encoder unavailable: ffmpeg exited 1" }],
  },
  "Streaming Guidelines", false, 3.1
);
if (stProbeErr.bannerSub.includes("all passed") || !stProbeErr.bannerSub.includes("could not run")) {
  console.error("probe err banner bad:", stProbeErr); process.exit(11);
}
const sumProbeErr = releaseCodecSummary({ codec_encoder_probe_error: "boom", codecs_checked: false, gate_details: [] }, "distrokid", false);
if (!sumProbeErr.includes("probe error") || sumProbeErr.includes("skipped")) {
  console.error("probe err summary lied:", sumProbeErr); process.exit(12);
}
const sumFailed = releaseCodecSummary(
  { codecs_checked: false, gate_details: [{ id: "aac_256k_no_clip", status: "info", applicable: false, detail: "Encode failed" }] },
  "distrokid", false
);
if (!sumFailed.includes("unavailable / failed") || sumFailed.includes("skipped")) {
  console.error("failed codec summary lied:", sumFailed); process.exit(13);
}
const sumSkipped = releaseCodecSummary(
  { codecs_checked: false, gate_details: [{ id: "aac_256k_no_clip", status: "info", applicable: false, detail: "Codec check skipped" }] },
  "distrokid", false
);
if (sumSkipped !== "Lossy codec checks skipped") {
  console.error("skipped summary bad:", sumSkipped); process.exit(14);
}
console.log("OK");
"""
    )
    run = subprocess.run(["node", "-e", snippet], capture_output=True, text=True)
    assert run.returncode == 0, f"Node UI release-warn check failed:\n{run.stderr}\n{run.stdout}"
    assert run.stdout.strip() == "OK"
