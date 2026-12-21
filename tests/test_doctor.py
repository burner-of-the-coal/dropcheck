"""`dropcheck doctor`: environment & workspace diagnostics (pass / warn / fail / skip, JSON, exit codes)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time

import pytest
from rich.console import Console
from rich.text import Text
from typer.testing import CliRunner

from dropcheck.cli import main as cli_main
from dropcheck.cli.main import app
from dropcheck.core import doctor as dr
from dropcheck.core.master_qc import STREAMING_CODECS, select_streaming_encoders
from dropcheck.core.ref_packs import REF_PACKS_PATH_ENV, REF_PACKS_VERSION, add_ref_pack
from dropcheck.core.workspace import CorruptWorkspaceError, WorkspaceStore

runner = CliRunner()

ENCODERS_FULL = """Encoders:
 V..... = Video
 A..... = Audio
 ------
 A....D aac                  AAC (Advanced Audio Coding)
 A..X.D vorbis               Vorbis
 A....D libvorbis            libvorbis (codec vorbis)
 A..X.D opus                 Opus
 A....D libopus              libopus Opus (codec opus)
 V....D libx264              libx264 H.264
"""
ENCODERS_NATIVE_ONLY = """ A....D aac   AAC
 A..X.D vorbis  Vorbis
 A..X.D opus    Opus
"""
ENCODERS_EXPERIMENTAL_AAC = " A..X.D aac   AAC\n A....D libvorbis  v\n A....D libopus  o\n"
ENCODERS_NONE = " V....D libx264              libx264 H.264\n A....D pcm_s16le   PCM\n"
ENCODER_NAMES = ("encoder:aac", "encoder:libvorbis", "encoder:libopus")

_ORIG_STUDIO_PROBE_TIMEOUT_S = dr.STUDIO_PROBE_TIMEOUT_S

POSIX_NON_ROOT = pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0), reason="needs POSIX non-root"
)


@pytest.fixture(autouse=True)
def _fast_studio_probe_and_posix(monkeypatch, tmp_path):
    monkeypatch.setattr(dr, "STUDIO_PROBE_TIMEOUT_S", 0.3)
    # Pin POSIX behaviour so the suite is host-independent (Windows CI); Windows tests re-patch this to True.
    monkeypatch.setattr(dr, "_is_windows", lambda: False)
    # Isolate ref_packs.json so the developer's real ~/.dropcheck/ref_packs.json never affects doctor tests.
    monkeypatch.setenv(REF_PACKS_PATH_ENV, str(tmp_path / "_isolated_ref_packs" / "ref_packs.json"))


def _cp(stdout: str = "", returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=["ffmpeg"], returncode=returncode, stdout=stdout, stderr="")


def fake_ffmpeg(monkeypatch, encoders: str = ENCODERS_FULL, version_out: str | None = None, enc_rc: int = 0):
    """Make doctor see a deterministic ffmpeg regardless of the host."""
    monkeypatch.setattr(dr, "require_ffmpeg", lambda exe="ffmpeg": "/fake/bin/ffmpeg")
    vout = version_out if version_out is not None else "ffmpeg version 7.1.2 Copyright (c) the FFmpeg developers\n"

    def _run(exe, args):
        if args == ["-version"]:
            return _cp(vout)
        if args == ["-encoders"]:
            return _cp(encoders, enc_rc)
        raise AssertionError(args)

    monkeypatch.setattr(dr, "_run_ffmpeg", _run)


def by_name(report: dict) -> dict:
    return {c["name"]: c for c in report["checks"]}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Listener:
    """Loopback socket that listens but never answers HTTP (a 'foreign' process holding a port)."""

    def __enter__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port = self.sock.getsockname()[1]
        return self

    def __exit__(self, *exc):
        self.sock.close()


class _StubStudio:
    """Tiny loopback HTTP server answering GET /openapi.json with a configurable app title."""

    def __init__(self, title: str, payload=None):
        title_ = title

        class H(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                doc = payload if payload is not None else {"info": {"title": title_, "version": "9.9.9"}}
                body = json.dumps(doc).encode()
                self.send_response(200 if self.path == "/openapi.json" else 404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.srv = HTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]

    def __enter__(self):
        self.th = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *exc):
        self.srv.shutdown()
        self.srv.server_close()
        self.th.join(5)


# ------------------------------------------------------------------ happy path


def test_happy_path_all_pass(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    rep = dr.run_doctor(workspace=tmp_path, port=free_port())
    assert rep["status"] == dr.PASS
    assert (rep["n_fail"], rep["n_warn"], rep["n_skip"]) == (0, 0, 0)
    names = by_name(rep)
    assert set(names) == {"python", "ffmpeg", *ENCODER_NAMES, "workspace", "workspace_state", "ref_packs", "studio_port"}
    assert all(c["status"] == dr.PASS for c in rep["checks"])
    assert "7.1.2" in names["ffmpeg"]["detail"]
    assert "libvorbis" in names["encoder:libvorbis"]["detail"]
    assert dr.exit_code(rep) == 0


def test_doctor_does_not_mutate_workspace(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    ws = tmp_path / "ws"
    ws.mkdir()
    snap = ws / "snapshots.json"
    snap.write_text(json.dumps({"a": {"id": "a"}}))
    before = (snap.read_bytes(), sorted(p.name for p in ws.iterdir()), snap.stat().st_mtime_ns, ws.stat().st_mtime_ns)
    rep = dr.run_doctor(workspace=ws, port=free_port())
    assert by_name(rep)["workspace_state"]["detail"].endswith("(1 snapshot(s))")
    assert (snap.read_bytes(), sorted(p.name for p in ws.iterdir()), snap.stat().st_mtime_ns, ws.stat().st_mtime_ns) == before


def test_missing_workspace_is_not_created(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    ws = tmp_path / "new" / "deep"
    rep = dr.run_doctor(workspace=ws, port=free_port())
    c = by_name(rep)
    assert c["workspace"]["status"] == dr.PASS and "created on first use" in c["workspace"]["detail"]
    assert c["workspace_state"]["status"] == dr.PASS
    assert not (tmp_path / "new").exists()


def test_real_ffmpeg_smoke(tmp_path):
    """No mocks: the real subprocess path (encoding handling, flag parsing) works on this host's ffmpeg."""
    try:
        exe = dr.require_ffmpeg("ffmpeg")
    except RuntimeError:
        pytest.skip("ffmpeg not installed on this host")
    path, res = dr._locate_ffmpeg()
    assert path == exe and res.status in (dr.PASS, dr.WARN) and "ffmpeg" in res.detail
    enc = dr.check_encoders(exe)
    assert [c.name for c in enc] == list(ENCODER_NAMES)
    assert all(c.status in (dr.PASS, dr.WARN) for c in enc)  # explicit result, never FAIL/SKIP on a working ffmpeg


# ------------------------------------------------------------------ python


def test_python_too_old_fails():
    r = dr.check_python((3, 10, 9))
    assert r.status == dr.FAIL and "3.10.9" in r.detail
    assert dr.check_python((3, 11, 0)).status == dr.PASS
    assert dr.check_python((3, 13, 1)).status == dr.PASS


# ------------------------------------------------------------------ ffmpeg


def test_missing_ffmpeg_is_one_failure_and_encoders_skipped(monkeypatch, tmp_path):
    def _raise(exe="ffmpeg"):
        raise RuntimeError("'ffmpeg' was not found on PATH. Install ffmpeg")

    monkeypatch.setattr(dr, "require_ffmpeg", _raise)
    rep = dr.run_doctor(workspace=tmp_path, port=free_port())
    c = by_name(rep)
    assert c["ffmpeg"]["status"] == dr.FAIL and "not found" in c["ffmpeg"]["detail"]
    for n in ENCODER_NAMES:
        assert c[n]["status"] == dr.SKIP and "ffmpeg is unavailable" in c[n]["detail"]
    assert rep["n_fail"] == 1 and rep["n_skip"] == 3
    assert rep["status"] == dr.FAIL and dr.exit_code(rep) == 1


def test_ffmpeg_not_executable_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(dr, "require_ffmpeg", lambda exe="ffmpeg": "/fake/ffmpeg")

    def _boom(exe, args):
        raise OSError("Exec format error")

    monkeypatch.setattr(dr, "_run_ffmpeg", _boom)
    rep = dr.run_doctor(workspace=tmp_path, port=free_port())
    assert by_name(rep)["ffmpeg"]["status"] == dr.FAIL
    assert by_name(rep)["encoder:aac"]["status"] == dr.SKIP


def test_ffmpeg_timeout_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(dr, "require_ffmpeg", lambda exe="ffmpeg": "/fake/ffmpeg")

    def _slow(exe, args):
        raise subprocess.TimeoutExpired("ffmpeg", 8)

    monkeypatch.setattr(dr, "_run_ffmpeg", _slow)
    assert by_name(dr.run_doctor(workspace=tmp_path, port=free_port()))["ffmpeg"]["status"] == dr.FAIL


def test_ffmpeg_unrecognised_version_warns(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch, version_out="something weird\n")
    rep = dr.run_doctor(workspace=tmp_path, port=free_port())
    assert by_name(rep)["ffmpeg"]["status"] == dr.WARN
    assert rep["status"] == dr.WARN and dr.exit_code(rep) == 0 and dr.exit_code(rep, strict=True) == 1


def test_run_ffmpeg_tolerates_non_utf8_output(tmp_path):
    script = tmp_path / "fakeffmpeg"
    script.write_bytes(b"#!/bin/sh\nprintf 'ffmpeg version 1.2.3 caf\\351\\n'\n")
    script.chmod(0o755)
    if os.name == "nt":
        pytest.skip("shell-script fake ffmpeg is POSIX only")
    proc = dr._run_ffmpeg(str(script), ["-version"])
    assert "1.2.3" in proc.stdout  # invalid byte replaced, no UnicodeDecodeError


# ------------------------------------------------------------------ encoders


def test_encoder_checks_match_release_codecs():
    """doctor probes exactly the encoders `dropcheck release` round-trips (single source of truth)."""
    assert tuple(f"encoder:{codec}" for _k, codec, *_ in STREAMING_CODECS) == ENCODER_NAMES
    assert [c.name for c in dr.check_encoders(None)] == list(ENCODER_NAMES)


def test_native_only_encoders_warn_and_are_not_treated_as_release_encoders(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch, encoders=ENCODERS_NATIVE_ONLY)
    c = by_name(dr.run_doctor(workspace=tmp_path, port=free_port()))
    assert c["encoder:aac"]["status"] == dr.PASS
    for n in ("encoder:libvorbis", "encoder:libopus"):
        assert c[n]["status"] == dr.WARN and "missing" in c[n]["detail"]
        assert "Encoder unavailable in local ffmpeg" in c[n]["hint"]


def test_experimental_flag_is_parsed_from_ffmpeg(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch, encoders=ENCODERS_EXPERIMENTAL_AAC)
    c = by_name(dr.run_doctor(workspace=tmp_path, port=free_port()))
    assert c["encoder:aac"]["status"] == dr.WARN and "experimental" in c["encoder:aac"]["detail"]
    assert c["encoder:libvorbis"]["status"] == dr.PASS


def test_no_audio_encoders_listed_fails_unparseable(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch, encoders="garbage output\n")
    c = by_name(dr.run_doctor(workspace=tmp_path, port=free_port()))
    assert all(c[n]["status"] == dr.FAIL for n in ENCODER_NAMES)


def test_missing_encoders_warn_with_hint(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch, encoders=ENCODERS_NONE)
    rep = dr.run_doctor(workspace=tmp_path, port=free_port())
    c = by_name(rep)
    for n in ENCODER_NAMES:
        assert c[n]["status"] == dr.WARN, n
        assert "--no-codecs" in c[n]["hint"]
    assert rep["status"] == dr.WARN and rep["n_warn"] == 3
    assert dr.exit_code(rep) == 0
    assert dr.exit_code(rep, strict=True) == 1


def test_encoders_command_failure_is_explicit(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch, encoders="", enc_rc=1)
    c = by_name(dr.run_doctor(workspace=tmp_path, port=free_port()))
    assert c["encoder:aac"]["status"] == dr.FAIL and "exited with code 1" in c["encoder:aac"]["detail"]


def test_parse_encoders_flags_and_filtering():
    got = dr.parse_encoders(ENCODERS_FULL)
    assert got == {"aac": False, "vorbis": True, "libvorbis": False, "opus": True, "libopus": False}
    assert "libx264" not in got and "=" not in got


@pytest.mark.parametrize(
    "listing,expected_enc",
    [
        (" A....D aac  AAC\n A..... aac_at  aac (AudioToolbox)\n A....D libfdk_aac  FDK\n", "aac_at"),
        (" A....D aac  AAC\n A....D libfdk_aac  FDK\n", "libfdk_aac"),
        (" A..X.D aac_at  x\n A....D aac  AAC\n", "aac"),
        (" A....D aac  AAC\n", "aac"),
    ],
)
def test_aac_check_reports_encoder_release_will_use(monkeypatch, tmp_path, listing, expected_enc):
    fake_ffmpeg(monkeypatch, encoders=listing + " A....D libvorbis  v\n A....D libopus  o\n")
    c = by_name(dr.run_doctor(workspace=tmp_path, port=free_port()))["encoder:aac"]
    assert c["status"] == dr.PASS
    assert f"AAC 256k will use {expected_enc} " in c["detail"]
    # Same selection as `dropcheck release` (single source of truth)
    assert select_streaming_encoders(dr.parse_encoders(listing))["aac_256k"][0] == expected_enc
    if expected_enc == "aac":
        assert "-aac_coder fast -aac_tns 0" in c["detail"] and "aac_at" in c["hint"]
    else:
        assert c["hint"] is None and "-aac_coder" not in c["detail"]


def test_experimental_only_aac_and_vorbis_warn_release_will_not_use_them(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch, encoders=" A..X.D aac_at  x\n A..X.D libvorbis  v\n A....D libopus  o\n")
    c = by_name(dr.run_doctor(workspace=tmp_path, port=free_port()))
    assert c["encoder:aac"]["status"] == dr.WARN
    assert "aac_at" in c["encoder:aac"]["detail"] and "experimental" in c["encoder:aac"]["detail"]
    assert "Encoder unavailable in local ffmpeg" in c["encoder:aac"]["hint"]
    assert c["encoder:libvorbis"]["status"] == dr.WARN
    assert "does not use experimental" in c["encoder:libvorbis"]["hint"]
    assert c["encoder:libopus"]["status"] == dr.PASS


def test_missing_all_aac_encoders_warns_explicitly(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch, encoders=" A....D libvorbis  v\n A....D libopus  o\n")
    c = by_name(dr.run_doctor(workspace=tmp_path, port=free_port()))
    assert c["encoder:aac"]["status"] == dr.WARN
    assert "no AAC encoder (aac_at / libfdk_aac / aac)" in c["encoder:aac"]["detail"]
    assert "Encoder unavailable in local ffmpeg" in c["encoder:aac"]["hint"]
    assert c["encoder:libvorbis"]["status"] == dr.PASS
    assert c["encoder:libopus"]["status"] == dr.PASS


# ------------------------------------------------------------------ port


def test_foreign_process_on_port_fails(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    with _Listener() as lst:
        rep = dr.run_doctor(workspace=tmp_path, port=lst.port)
    r = by_name(rep)["studio_port"]
    assert r["status"] == dr.FAIL and f"127.0.0.1:{lst.port}" in r["detail"]
    assert "in use" in r["detail"] and "could not be confirmed as dropcheck Studio" in r["detail"]
    assert "held by another process" not in r["detail"]  # we did not prove who holds it
    assert "--port" in r["hint"]
    assert dr.exit_code(rep) == 1


def test_non_studio_http_service_on_port_fails():
    with _StubStudio("Some Other API") as stub:
        r = dr.check_port(stub.port)
    assert r.status == dr.FAIL and "not dropcheck Studio" in r.detail


@pytest.mark.parametrize("payload", [{"info": "oops"}, {"info": None}, {"info": [1]}, [1, 2], "str", {}])
def test_foreign_json_endpoint_never_crashes_probe(payload):
    with _StubStudio("x", payload=payload) as stub:
        r = dr.check_port(stub.port)
    assert r.status == dr.FAIL and "could not be confirmed" in r.detail


def test_running_studio_stub_on_port_passes():
    with _StubStudio(dr.STUDIO_TITLE) as stub:
        r = dr.check_port(stub.port)
    assert r.status == dr.PASS and "already running" in r.detail and "9.9.9" in r.detail


def test_real_studio_app_on_port_passes(tmp_path, monkeypatch):
    """Contract test against the real FastAPI app (title served in /openapi.json) running under uvicorn."""
    import uvicorn

    from dropcheck.web.app import create_app

    monkeypatch.setattr(dr, "STUDIO_PROBE_TIMEOUT_S", _ORIG_STUDIO_PROBE_TIMEOUT_S)  # production timeout: uvicorn may be cold
    port = free_port()
    ws = tmp_path / "studio_ws"
    studio = create_app(workspace_dir=ws, allowed_hosts={"127.0.0.1", "localhost", "::1"})
    server = uvicorn.Server(uvicorn.Config(studio, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    try:
        deadline = time.time() + 15
        while not server.started and time.time() < deadline:
            time.sleep(0.05)
        assert server.started, "uvicorn did not start"
        r = dr.check_port(port)
    finally:
        server.should_exit = True
        th.join(10)
    assert r.status == dr.PASS and "dropcheck Studio" in r.detail and "already running" in r.detail


def test_port_probe_closes_socket_cleanly():
    port = free_port()
    assert dr.check_port(port).status == dr.PASS
    assert dr.check_port(port).status == dr.PASS  # immediately re-bindable: probe left nothing behind
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))


@pytest.mark.parametrize("bad", [0, -1, 65536, 99999])
def test_invalid_port_fails(bad):
    assert dr.check_port(bad).status == dr.FAIL


# ------------------------------------------------------------------ workspace


def test_workspace_path_is_file_fails(tmp_path):
    f = tmp_path / "afile"
    f.write_text("x")
    r = dr.check_workspace_dir(f)
    assert r.status == dr.FAIL and "not a directory" in r.detail


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_dangling_symlink_workspace_fails(tmp_path):
    link = tmp_path / "ws"
    link.symlink_to(tmp_path / "gone")
    r = dr.check_workspace_dir(link)
    assert r.status == dr.FAIL and "dangling symlink" in r.detail
    assert not (tmp_path / "gone").exists()


@POSIX_NON_ROOT
def test_unwritable_workspace_fails(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    ws = tmp_path / "ro"
    ws.mkdir()
    ws.chmod(0o500)
    try:
        rep = dr.run_doctor(workspace=ws, port=free_port())
    finally:
        ws.chmod(0o700)
    c = by_name(rep)
    assert c["workspace"]["status"] == dr.FAIL
    assert "lacks" in c["workspace"]["detail"] and "write" in c["workspace"]["detail"]
    assert c["workspace_state"]["status"] == dr.SKIP and "not checked" in c["workspace_state"]["detail"]
    assert rep["n_fail"] == 1 and dr.exit_code(rep) == 1


@POSIX_NON_ROOT
def test_uncreatable_workspace_parent_unwritable_fails(tmp_path):
    parent = tmp_path / "ro"
    parent.mkdir()
    parent.chmod(0o500)
    try:
        r = dr.check_workspace_dir(parent / "child")
    finally:
        parent.chmod(0o700)
    assert r.status == dr.FAIL and "not writable" in r.detail


def test_windows_cannot_verify_write_permission_warns_without_writing(monkeypatch, tmp_path):
    """On Windows os.access(dir, W_OK) ignores ACLs: doctor must WARN, not claim PASS, and must not write."""
    monkeypatch.setattr(dr, "_is_windows", lambda: True)
    monkeypatch.setattr(dr.os, "access", lambda *a, **k: True)  # what CPython does for every dir on nt
    ws = tmp_path / "ws"
    ws.mkdir()
    before = sorted(p.name for p in tmp_path.iterdir()), sorted(p.name for p in ws.iterdir())
    r = dr.check_workspace_dir(ws)
    assert r.status == dr.WARN and "cannot be verified on Windows" in r.detail and "never writes" in r.hint
    new = dr.check_workspace_dir(tmp_path / "new" / "ws")
    assert new.status == dr.WARN and "does not exist yet" in new.detail
    assert (sorted(p.name for p in tmp_path.iterdir()), sorted(p.name for p in ws.iterdir())) == before
    # os.access is ACL-blind on Windows, so readability is proven by listing: a failing listing is a hard FAIL
    def _denied(path):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(dr.os, "scandir", _denied)
    r = dr.check_workspace_dir(ws)
    assert r.status == dr.FAIL and "cannot be listed" in r.detail


def test_windows_contract_warn_exit_0_and_strict_exit_1(monkeypatch, tmp_path):
    """Windows: everything else PASS -> overall WARN; default exit 0, --strict exit 1 (documented)."""
    fake_ffmpeg(monkeypatch)
    monkeypatch.setattr(dr, "_is_windows", lambda: True)
    args = ["doctor", "--workspace", str(tmp_path), "--port", str(free_port())]
    res = runner.invoke(app, [*args, "--json", "-"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["status"] == "WARN" and (data["n_warn"], data["n_fail"]) == (1, 0)
    assert by_name(data)["workspace"]["status"] == "WARN"
    assert all(c["status"] == "PASS" for c in data["checks"] if c["name"] != "workspace")
    assert runner.invoke(app, [*args, "--strict"]).exit_code == 1


def test_windows_workspace_still_gets_state_check(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    monkeypatch.setattr(dr, "_is_windows", lambda: True)
    (tmp_path / "snapshots.json").write_text("{broken")
    c = by_name(dr.run_doctor(workspace=tmp_path, port=free_port()))
    assert c["workspace"]["status"] == dr.WARN
    assert c["workspace_state"]["status"] == dr.FAIL


@pytest.mark.parametrize("content", ["{not json", "[1, 2, 3]", "null", ""])
def test_corrupt_state_fails_and_is_not_quarantined(tmp_path, content):
    snap = tmp_path / "snapshots.json"
    snap.write_text(content)
    r = dr.check_workspace_state(tmp_path)
    assert r.status == dr.FAIL and "corrupt" in r.detail and "did not modify" in r.hint
    assert snap.read_text() == content
    assert [p.name for p in tmp_path.iterdir()] == ["snapshots.json"]  # nothing quarantined / created


def _make_non_utf8(ws):
    (ws / "snapshots.json").write_bytes(b"\xff\xfe\x00bad")


def _make_dir_state(ws):
    (ws / "snapshots.json").mkdir()


def _make_garbage(ws):
    (ws / "snapshots.json").write_text("{nope")


def _make_array(ws):
    (ws / "snapshots.json").write_text("[1]")


def _make_empty(ws):
    (ws / "snapshots.json").write_text("")


def _make_null(ws):
    (ws / "snapshots.json").write_text("null")


def _make_unreadable(ws):
    if os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0):
        pytest.skip("needs POSIX non-root")
    (ws / "snapshots.json").write_text("{}")
    (ws / "snapshots.json").chmod(0)


@pytest.mark.parametrize(
    "maker",
    [_make_non_utf8, _make_dir_state, _make_garbage, _make_array, _make_empty, _make_null, _make_unreadable],
)
def test_doctor_fail_matches_workspace_store_quarantine(tmp_path, maker):
    """Parity: every case doctor reports as FAIL (with the quarantine warning) really is quarantined by WorkspaceStore."""
    maker(tmp_path)
    try:
        r = dr.check_workspace_state(tmp_path)
        assert r.status == dr.FAIL and r.hint == dr._QUARANTINE_NOTE
        assert [p.name for p in tmp_path.iterdir()] == ["snapshots.json"]  # doctor left it alone
        with pytest.raises(CorruptWorkspaceError):
            WorkspaceStore(tmp_path).load_all()
        assert any(p.name.startswith("snapshots.corrupt-") for p in tmp_path.iterdir())
    finally:
        snap = tmp_path / "snapshots.json"
        if snap.exists() and snap.is_file():
            snap.chmod(0o600)


def test_doctor_pass_matches_workspace_store_no_quarantine(tmp_path):
    (tmp_path / "snapshots.json").write_text("{}")
    assert dr.check_workspace_state(tmp_path).status == dr.PASS
    assert WorkspaceStore(tmp_path).load_all() == {}
    assert not any(p.name.startswith("snapshots.corrupt-") for p in tmp_path.iterdir())


@POSIX_NON_ROOT
def test_unreadable_state_fails_with_quarantine_warning(tmp_path):
    snap = tmp_path / "snapshots.json"
    snap.write_text("{}")
    snap.chmod(0)
    try:
        r = dr.check_workspace_state(tmp_path)
    finally:
        snap.chmod(0o600)
    assert r.status == dr.FAIL and "unreadable" in r.detail and "quarantine" in r.hint


# ------------------------------------------------------------------ CLI


def test_cli_json_stdout_is_pure_json_and_exit_0(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    res = runner.invoke(app, ["doctor", "--workspace", str(tmp_path), "--port", str(free_port()), "--json", "-"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["status"] == "PASS" and data["n_fail"] == 0 and data["n_skip"] == 0
    assert data["workspace"] == str(tmp_path)
    assert {"name", "status", "detail", "hint"} <= set(data["checks"][0])


def test_cli_json_file_and_table(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    out = tmp_path / "out" / "doctor.json"
    res = runner.invoke(app, ["doctor", "--workspace", str(tmp_path / "ws"), "--port", str(free_port()), "--json", str(out)])
    assert res.exit_code == 0, res.output
    assert "dropcheck doctor" in res.stdout and "ffmpeg" in res.stdout
    assert json.loads(out.read_text())["status"] == "PASS"


def test_cli_bracketed_workspace_path_is_not_parsed_as_rich_markup(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    monkeypatch.setattr(cli_main, "console", Console(width=400, height=50, markup=True))
    ws = tmp_path / "[/wip]" / "ws"  # contains a literal rich closing tag (and `\[\wip]` on Windows)
    ws.mkdir(parents=True)
    out = tmp_path / "[/wip]" / "report.json"
    res = runner.invoke(app, ["doctor", "--workspace", str(ws), "--port", str(free_port()), "--json", str(out)])
    assert res.exit_code == 0, (res.output, res.exception)
    plain = Text.from_ansi(res.stdout).plain.replace("\n", "")
    assert str(ws) in plain
    assert str(out) in plain  # "Wrote JSON report to ..." also preserves literal brackets/backslashes
    assert json.loads(out.read_text())["workspace"] == str(ws)


def test_cli_windows_backslash_bracket_paths_preserve_backslashes(monkeypatch, tmp_path):
    """Regression: Rich's `escape()` misses `\\[` before non-tag brackets like `[WIP]` or `\\wip]`
    and mishandles trailing backslashes (`C:\\`, `\\\\`, `\\\\\\`). Verify `doctor`, `_emit_json`,
    `_render_watch_event`, and `watch` preserve every literal backslash, bracket, and emoji code
    verbatim via `rich.text.Text` / `Text.assemble` under `force_terminal=True` and `FORCE_COLOR=1`."""
    tricky_strings = [
        r"C:\Tracks\[WIP]\ws",
        r"C:\Tracks\[142BPM]\ws",
        r"C:\Tracks\[\wip]\ws",
        r"C:\Tracks\[/wip]\ws",
        r"C:\Tracks\[bold]\ws",
        r"C:\Tracks\\[WIP]\ws",
        "C:\\",
        "Z:\\\\",
        "Z:\\\\\\",
        "[/dim] :100:",
    ]

    # 1. `doctor` table + `_emit_json` under force_terminal=True
    fake_report = {
        "status": dr.PASS,
        "workspace": r"C:\Tracks\[WIP]\ws",
        "n_pass": 1,
        "n_warn": 0,
        "n_fail": 0,
        "n_skip": 0,
        "checks": [
            {
                "name": "workspace",
                "status": dr.PASS,
                "detail": " | ".join(tricky_strings[:6]),
                "hint": " | ".join(tricky_strings[6:]),
            }
        ],
    }
    monkeypatch.setattr(cli_main, "run_doctor", lambda **_kw: fake_report)
    monkeypatch.setattr(cli_main, "console", Console(width=400, height=50, markup=True, force_terminal=True))
    out = tmp_path / "[WIP]" / "report.json"
    res = runner.invoke(app, ["doctor", "--json", str(out)])
    assert res.exit_code == 0, (res.output, res.exception)
    plain = Text.from_ansi(res.stdout).plain.replace("\n", "")
    for expected in tricky_strings:
        assert expected in plain, f"Missing {expected!r} in doctor output"
    assert str(out) in plain

    # 2. `_render_watch_event` with Windows paths + 1/2/3 trailing backslashes under force_terminal=True
    rec = Console(record=True, width=400, height=50, markup=True, force_terminal=True)
    monkeypatch.setattr(cli_main, "console", rec)
    for trail in ("C:\\", "Z:\\\\", "Z:\\\\\\", r"C:\Tracks\[WIP]\ws", "[/dim] :100:"):
        cli_main._render_watch_event("detected", {"kind": "master_file", "label": trail})
        cli_main._render_watch_event(
            "ingested",
            {
                "snapshot_id": trail,
                "snapshot_label": trail,
                "report": {},
                "summary": {"cached_clip_error": trail, "prev_diff_error": trail},
                "diff_vs_prev": None,
            },
        )
        cli_main._render_watch_event("error", {"label": trail, "error": trail})
    rendered = rec.export_text()
    # Trailing backslashes & `\[` brackets must neither be dropped nor doubled in any event kind
    for trail in ("C:\\", "Z:\\\\", "Z:\\\\\\", r"C:\Tracks\[WIP]\ws", "[/dim] :100:"):
        assert f"→ Stabilized master_file: {trail} — running audit..." in rendered
        assert f"✓ Ingested {trail} ({trail})" in rendered
        assert f"✕ Failed ingesting {trail}: {trail}" in rendered

    # 3. `watch` missing-folder error preserves trailing backslashes & brackets without MarkupError
    # (On Windows, Path() normalizes a trailing separator on non-root paths while preserving `\[WIP]`.)
    missing_path = str(tmp_path / "[WIP]" / "missing") + "\\"
    r_missing = runner.invoke(app, ["watch", missing_path])
    assert r_missing.exit_code == 2, (r_missing.output, r_missing.exception)
    expected_missing = str(Path(missing_path).expanduser())
    assert f"Watch folder not found: {expected_missing}" in Text.from_ansi(r_missing.stdout).plain


def test_cli_exit_1_on_failure_with_json(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    (tmp_path / "snapshots.json").write_text("{broken")
    res = runner.invoke(app, ["doctor", "--workspace", str(tmp_path), "--port", str(free_port()), "--json", "-"])
    assert res.exit_code == 1
    data = json.loads(res.stdout)
    assert data["status"] == "FAIL" and by_name(data)["workspace_state"]["status"] == "FAIL"


def test_cli_exit_1_when_ffmpeg_missing(monkeypatch, tmp_path):
    def _raise(exe="ffmpeg"):
        raise RuntimeError("not found")

    monkeypatch.setattr(dr, "require_ffmpeg", _raise)
    res = runner.invoke(app, ["doctor", "--workspace", str(tmp_path), "--port", str(free_port())])
    assert res.exit_code == 1
    assert "FAIL" in res.stdout and "SKIP" in res.stdout


def test_cli_warn_exit_0_and_strict_exit_1(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch, encoders=ENCODERS_NATIVE_ONLY)
    args = ["doctor", "--workspace", str(tmp_path), "--port", str(free_port())]
    assert runner.invoke(app, args).exit_code == 0
    r = runner.invoke(app, [*args, "--strict", "--json", "-"])
    assert r.exit_code == 1
    assert json.loads(r.stdout)["status"] == "WARN"


def test_cli_strict_with_failure_still_exit_1(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    (tmp_path / "snapshots.json").write_text("nope")
    r = runner.invoke(app, ["doctor", "--workspace", str(tmp_path), "--port", str(free_port()), "--strict", "--json", "-"])
    assert r.exit_code == 1 and json.loads(r.stdout)["n_fail"] == 1


def test_cli_foreign_busy_port_exit_1(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    with _Listener() as lst:
        res = runner.invoke(app, ["doctor", "--workspace", str(tmp_path), "--port", str(lst.port), "--json", "-"])
    assert res.exit_code == 1
    assert by_name(json.loads(res.stdout))["studio_port"]["status"] == "FAIL"


def test_cli_running_studio_is_not_a_failure(monkeypatch, tmp_path):
    """Documented troubleshooting flow: `doctor --port 8765` while `dropcheck ui` already holds the port."""
    fake_ffmpeg(monkeypatch)
    with _StubStudio(dr.STUDIO_TITLE) as stub:
        res = runner.invoke(app, ["doctor", "--workspace", str(tmp_path), "--port", str(stub.port), "--json", "-"])
    assert res.exit_code == 0, res.output
    assert by_name(json.loads(res.stdout))["studio_port"]["status"] == "PASS"


def test_cli_default_ports_and_workspace_match_ui():
    assert dr.DEFAULT_PORT == 8765
    assert dr.STUDIO_HOST == "127.0.0.1"
    import inspect

    from dropcheck.cli.main import doctor, ui
    from dropcheck.core.workspace import DEFAULT_WORKSPACE_DIR

    assert inspect.signature(ui).parameters["port"].default.default == dr.DEFAULT_PORT
    assert inspect.signature(doctor).parameters["port"].default.default == dr.DEFAULT_PORT
    assert dr.DEFAULT_WORKSPACE == DEFAULT_WORKSPACE_DIR


def test_doctor_listed_in_help():
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0 and "doctor" in res.stdout


# ------------------------------------------------------------------ ref_packs read-only parity


def test_doctor_ref_packs_absent_is_pass_and_creates_nothing(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    rp_dir = tmp_path / "fresh_home_dropcheck"
    rp_path = rp_dir / "ref_packs.json"
    rep = dr.run_doctor(workspace=tmp_path / "ws", port=free_port(), ref_packs_path=rp_path)
    c = by_name(rep)["ref_packs"]
    assert c["status"] == dr.PASS
    assert "no reference packs configured" in c["detail"]
    # Strictly read-only: never creates ~/.dropcheck, ref_packs.json, or .lock
    assert not rp_dir.exists()


def test_doctor_ref_packs_healthy_passes_with_counts(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    rp_dir = tmp_path / "cfg"
    rp_path = rp_dir / "ref_packs.json"
    refs1 = tmp_path / "refs1"
    refs1.mkdir()
    (refs1 / "a.wav").write_bytes(b"x")
    (refs1 / "b.flac").write_bytes(b"y")
    refs2 = tmp_path / "refs2"
    refs2.mkdir()
    (refs2 / "c.mp3").write_bytes(b"z")
    add_ref_pack("psy-club", refs1, store_path=rp_path)
    add_ref_pack("festival", refs2, store_path=rp_path)

    # Remove lockfile first to prove doctor never recreates it
    lock_file = rp_dir / ".ref_packs.json.lock"
    if lock_file.exists():
        lock_file.unlink()
    before_bytes = rp_path.read_bytes()
    before_names = sorted(p.name for p in rp_dir.iterdir())

    rep = dr.run_doctor(workspace=tmp_path / "ws", port=free_port(), ref_packs_path=rp_path)
    c = by_name(rep)["ref_packs"]
    assert c["status"] == dr.PASS
    assert "2 pack(s)" in c["detail"] and "3 audio file(s)" in c["detail"]
    assert rp_path.read_bytes() == before_bytes
    assert sorted(p.name for p in rp_dir.iterdir()) == before_names


def test_doctor_ref_packs_missing_or_empty_folder_warns_naming_packs(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    rp_dir = tmp_path / "cfg"
    rp_path = rp_dir / "ref_packs.json"
    d_miss = tmp_path / "gone"
    d_miss.mkdir()
    (d_miss / "t.wav").write_bytes(b"x")
    d_empty = tmp_path / "empty"
    d_empty.mkdir()
    (d_empty / "t.wav").write_bytes(b"x")
    d_ok = tmp_path / "ok"
    d_ok.mkdir()
    (d_ok / "t.wav").write_bytes(b"x")

    add_ref_pack("deleted-refs", d_miss, store_path=rp_path)
    add_ref_pack("emptied-refs", d_empty, store_path=rp_path)
    add_ref_pack("good-refs", d_ok, store_path=rp_path)

    (d_miss / "t.wav").unlink()
    d_miss.rmdir()
    (d_empty / "t.wav").unlink()

    before_bytes = rp_path.read_bytes()
    rep = dr.run_doctor(workspace=tmp_path / "ws", port=free_port(), ref_packs_path=rp_path)
    c = by_name(rep)["ref_packs"]
    assert c["status"] == dr.WARN
    assert "deleted-refs (missing)" in c["detail"]
    assert "emptied-refs (empty)" in c["detail"]
    assert "2/3 pack(s)" in c["detail"]
    assert "did not modify" in c["hint"]
    assert rep["status"] == dr.WARN
    assert dr.exit_code(rep) == 0
    assert dr.exit_code(rep, strict=True) == 1
    assert rp_path.read_bytes() == before_bytes


@pytest.mark.parametrize(
    "content",
    [
        "{corrupt json",
        "[1, 2, 3]",
        json.dumps({"version": 0, "packs": {}}),
        json.dumps({"version": 1, "packs": {"bad/name": {"path": "/tmp"}}}),
    ],
)
def test_doctor_ref_packs_corrupt_fails_without_modifying_or_quarantining(monkeypatch, tmp_path, content):
    fake_ffmpeg(monkeypatch)
    rp_dir = tmp_path / "cfg"
    rp_dir.mkdir()
    rp_path = rp_dir / "ref_packs.json"
    rp_path.write_text(content, encoding="utf-8")

    rep = dr.run_doctor(workspace=tmp_path / "ws", port=free_port(), ref_packs_path=rp_path)
    c = by_name(rep)["ref_packs"]
    assert c["status"] == dr.FAIL
    assert "did not modify" in c["hint"]
    assert rep["status"] == dr.FAIL and dr.exit_code(rep) == 1
    # Zero mutation, zero quarantine, zero lockfile created
    assert rp_path.read_text(encoding="utf-8") == content
    assert [p.name for p in rp_dir.iterdir()] == ["ref_packs.json"]


def test_doctor_ref_packs_newer_version_fails_without_modifying(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    rp_dir = tmp_path / "cfg"
    rp_dir.mkdir()
    rp_path = rp_dir / "ref_packs.json"
    future_text = json.dumps({"version": REF_PACKS_VERSION + 5, "packs": {}})
    rp_path.write_text(future_text, encoding="utf-8")

    rep = dr.run_doctor(workspace=tmp_path / "ws", port=free_port(), ref_packs_path=rp_path)
    c = by_name(rep)["ref_packs"]
    assert c["status"] == dr.FAIL
    assert f"version {REF_PACKS_VERSION + 5}" in c["detail"]
    assert "Upgrade dropcheck" in c["hint"] and "did not modify" in c["hint"]
    assert rep["status"] == dr.FAIL and dr.exit_code(rep) == 1
    assert rp_path.read_text(encoding="utf-8") == future_text
    assert [p.name for p in rp_dir.iterdir()] == ["ref_packs.json"]


def test_doctor_cli_respects_dropcheck_ref_packs_path_env(monkeypatch, tmp_path):
    fake_ffmpeg(monkeypatch)
    rp_path = tmp_path / "env_cfg" / "ref_packs.json"
    rp_path.parent.mkdir()
    rp_path.write_text("{broken", encoding="utf-8")
    monkeypatch.setenv(REF_PACKS_PATH_ENV, str(rp_path))

    res = runner.invoke(app, ["doctor", "--workspace", str(tmp_path / "ws"), "--port", str(free_port()), "--json", "-"])
    assert res.exit_code == 1
    data = json.loads(res.stdout)
    assert by_name(data)["ref_packs"]["status"] == "FAIL"
    assert [p.name for p in rp_path.parent.iterdir()] == ["ref_packs.json"]
