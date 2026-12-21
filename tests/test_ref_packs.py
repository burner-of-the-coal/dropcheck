"""Tests for user-owned reference packs store (`dropcheck.core.ref_packs`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import errno
import json
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest
from rich.console import Console
from rich.text import Text
from typer.testing import CliRunner

from dropcheck.cli import main as cli_main
from dropcheck.cli.main import app as cli_app
from dropcheck.core import ref_packs as rp
from dropcheck.core.io import write_pcm24_wav
from dropcheck.web.app import STATIC_DIR, create_app
from dropcheck.core.ref_packs import (
    REF_PACKS_PATH_ENV,
    REF_PACKS_VERSION,
    CorruptRefPacksError,
    IncompatibleRefPacksVersionError,
    InvalidRefPackFolderError,
    InvalidRefPackNameError,
    RefPackExistsError,
    RefPackNotFoundError,
    add_ref_pack,
    inspect_ref_packs_readonly,
    is_safe_pack_name,
    list_ref_packs,
    remove_ref_pack,
    resolve_ref_pack,
    resolve_ref_pack_files,
    resolve_store_path,
)

POSIX_NON_ROOT = pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX non-root",
)


def _make_ref_dir(base: Path, name: str, files: tuple[str, ...] = ("ref1.wav", "ref2.flac")) -> Path:
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    for fn in files:
        (d / fn).write_bytes(b"fake-audio-placeholder")
    return d


def _tree_snapshot(root: Path) -> list[tuple[str, bool, bytes | None]]:
    if not root.exists():
        return []
    out: list[tuple[str, bool, bytes | None]] = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink() and not p.exists():
            out.append((rel, False, None))
        elif p.is_file():
            out.append((rel, True, p.read_bytes()))
        else:
            out.append((rel, False, None))
    return out


# ------------------------------------------------------------------ name & path resolution


def test_pack_name_allowlist():
    for good in ("a", "psy-club", "techno_142", "My.Refs.v1", "09_club-mix"):
        assert is_safe_pack_name(good) is True, good
    for bad in ("", " ", "-lead", ".hidden", "trail.", "a..b", "../evil", "a/b", "a\\b", "has space", "x" * 65, 123, None):
        assert is_safe_pack_name(bad) is False, bad


def test_store_path_resolution_precedence(monkeypatch, tmp_path):
    default_p = tmp_path / "default" / "ref_packs.json"
    env_p = tmp_path / "env" / "custom.json"
    explicit_p = tmp_path / "explicit" / "override.json"

    monkeypatch.setattr(rp, "DEFAULT_REF_PACKS_PATH", default_p)
    monkeypatch.delenv(REF_PACKS_PATH_ENV, raising=False)
    assert resolve_store_path() == default_p

    monkeypatch.setenv(REF_PACKS_PATH_ENV, str(env_p))
    assert resolve_store_path() == env_p
    assert resolve_store_path(explicit_p) == explicit_p

    # Whitespace-only env var falls back to default
    monkeypatch.setenv(REF_PACKS_PATH_ENV, "   ")
    assert resolve_store_path() == default_p


# ------------------------------------------------------------------ CRUD & live status


def test_absent_store_is_strictly_read_only(tmp_path):
    store = tmp_path / "nonexistent_parent" / "ref_packs.json"
    assert list_ref_packs(store_path=store) == []
    info = inspect_ref_packs_readonly(store_path=store)
    assert info["state"] == "absent"
    assert info["pack_count"] == 0
    with pytest.raises(RefPackNotFoundError):
        resolve_ref_pack("missing", store_path=store)
    with pytest.raises(RefPackNotFoundError):
        remove_ref_pack("missing", store_path=store)
    # Neither parent dir, lockfile, nor JSON file was created
    assert not (tmp_path / "nonexistent_parent").exists()


def test_add_list_resolve_overwrite_remove_lifecycle(tmp_path):
    store = tmp_path / "cfg" / "ref_packs.json"
    refs_a = _make_ref_dir(tmp_path, "psy_refs", ("Track_A.WAV", "Track_B.flac", "._hidden.wav", "readme.txt"))
    refs_b = _make_ref_dir(tmp_path, "club_refs", ("club.mp3",))

    added_a = add_ref_pack("psy-club", refs_a, notes="142 BPM club masters", store_path=store)
    assert added_a["name"] == "psy-club"
    assert added_a["path"] == str(refs_a.resolve())
    assert added_a["audio_count"] == 2  # excludes ._hidden.wav and readme.txt
    assert added_a["ok"] is True
    assert added_a["status"] == "ok"
    assert added_a["notes"] == "142 BPM club masters"
    assert added_a["created_at"].endswith("Z")
    assert not list(store.parent.glob("*.tmp"))

    # Persisted schema is versioned, sorted, human-readable
    raw = json.loads(store.read_text(encoding="utf-8"))
    assert raw["version"] == REF_PACKS_VERSION
    assert list(raw["packs"].keys()) == ["psy-club"]

    # Duplicate without overwrite raises RefPackExistsError without clobbering
    with pytest.raises(RefPackExistsError):
        add_ref_pack("psy-club", refs_b, store_path=store)
    assert resolve_ref_pack("psy-club", store_path=store) == refs_a.resolve()

    # Add second pack & verify alphabetical sorting
    add_ref_pack("alpha-pack", refs_b, store_path=store)
    listed = list_ref_packs(store_path=store)
    assert [p["name"] for p in listed] == ["alpha-pack", "psy-club"]
    assert listed[0]["audio_count"] == 1
    assert listed[1]["audio_count"] == 2

    folder, files = resolve_ref_pack_files("psy-club", store_path=store)
    assert folder == refs_a.resolve()
    assert [f.name for f in files] == ["Track_A.WAV", "Track_B.flac"]

    # Overwrite existing pack
    updated = add_ref_pack("psy-club", refs_b, overwrite=True, notes="replaced", store_path=store)
    assert updated["path"] == str(refs_b.resolve())
    assert updated["audio_count"] == 1
    assert updated["notes"] == "replaced"
    assert resolve_ref_pack("psy-club", store_path=store) == refs_b.resolve()

    # Remove pack
    removed = remove_ref_pack("alpha-pack", store_path=store)
    assert removed["name"] == "alpha-pack"
    assert [p["name"] for p in list_ref_packs(store_path=store)] == ["psy-club"]
    with pytest.raises(RefPackNotFoundError):
        remove_ref_pack("alpha-pack", store_path=store)


def test_add_rejects_invalid_names_and_folders(tmp_path):
    store = tmp_path / "ref_packs.json"
    valid_dir = _make_ref_dir(tmp_path, "ok", ("a.wav",))

    with pytest.raises(InvalidRefPackNameError):
        add_ref_pack("../bad", valid_dir, store_path=store)
    with pytest.raises(InvalidRefPackNameError):
        add_ref_pack("", valid_dir, store_path=store)

    # Empty or whitespace-only folder string must never silently resolve to CWD
    with pytest.raises(InvalidRefPackFolderError, match="must not be empty"):
        add_ref_pack("empty-str", "", store_path=store)
    with pytest.raises(InvalidRefPackFolderError, match="must not be empty"):
        add_ref_pack("ws-str", "   ", store_path=store)

    # Missing folder
    with pytest.raises(InvalidRefPackFolderError, match="does not exist"):
        add_ref_pack("missing", tmp_path / "nope", store_path=store)

    # File instead of folder
    a_file = tmp_path / "single.wav"
    a_file.write_bytes(b"data")
    with pytest.raises(InvalidRefPackFolderError, match="not a directory"):
        add_ref_pack("notdir", a_file, store_path=store)

    # Empty folder / only hidden & non-audio files
    empty_dir = _make_ref_dir(tmp_path, "empty", ("._appledouble.wav", "notes.txt", "bpms.json"))
    with pytest.raises(InvalidRefPackFolderError, match="0 supported audio files"):
        add_ref_pack("empty", empty_dir, store_path=store)

    # Store was never created on failed adds
    assert not store.exists()


def test_live_broken_packs_are_surfaced_never_hidden(tmp_path):
    store = tmp_path / "ref_packs.json"
    d_missing = _make_ref_dir(tmp_path, "will_delete", ("a.wav",))
    d_empty = _make_ref_dir(tmp_path, "will_empty", ("b.flac",))
    d_file = _make_ref_dir(tmp_path, "will_become_file", ("c.wav",))
    d_good = _make_ref_dir(tmp_path, "stays_good", ("d.opus",))

    add_ref_pack("missing-pack", d_missing, store_path=store)
    add_ref_pack("empty-pack", d_empty, store_path=store)
    add_ref_pack("file-pack", d_file, store_path=store)
    add_ref_pack("good-pack", d_good, store_path=store)

    # Break the folders after registration
    (d_missing / "a.wav").unlink()
    d_missing.rmdir()
    (d_empty / "b.flac").unlink()
    (d_file / "c.wav").unlink()
    d_file.rmdir()
    d_file.write_text("now a file")

    listed = {p["name"]: p for p in list_ref_packs(store_path=store)}
    assert set(listed.keys()) == {"missing-pack", "empty-pack", "file-pack", "good-pack"}

    assert listed["good-pack"]["ok"] is True and listed["good-pack"]["status"] == "ok" and listed["good-pack"]["warning"] is None
    assert listed["missing-pack"]["ok"] is False and listed["missing-pack"]["status"] == "missing" and listed["missing-pack"]["exists"] is False
    assert listed["empty-pack"]["ok"] is False and listed["empty-pack"]["status"] == "empty" and listed["empty-pack"]["audio_count"] == 0
    assert listed["file-pack"]["ok"] is False and listed["file-pack"]["status"] == "not_a_dir" and listed["file-pack"]["is_dir"] is False

    # resolve_ref_pack refuses every broken pack explicitly
    for bad_name in ("missing-pack", "empty-pack", "file-pack"):
        with pytest.raises(InvalidRefPackFolderError):
            resolve_ref_pack(bad_name, store_path=store)
    assert resolve_ref_pack("good-pack", store_path=store) == d_good.resolve()


@POSIX_NON_ROOT
def test_unreadable_pack_folder_reported_explicitly(tmp_path):
    store = tmp_path / "ref_packs.json"
    d = _make_ref_dir(tmp_path, "locked", ("a.wav",))
    add_ref_pack("locked-pack", d, store_path=store)
    d.chmod(0o000)
    try:
        listed = list_ref_packs(store_path=store)
        assert listed[0]["status"] == "unreadable"
        assert listed[0]["ok"] is False
        assert listed[0]["warning"]
        with pytest.raises(InvalidRefPackFolderError, match="cannot be read"):
            resolve_ref_pack("locked-pack", store_path=store)
    finally:
        d.chmod(0o700)


# ------------------------------------------------------------------ error hygiene (corrupt & newer version)


@pytest.mark.parametrize(
    "payload",
    [
        "{not json",
        "",
        "null",
        "[1, 2, 3]",
        json.dumps({"packs": {}}),
        json.dumps({"version": 0, "packs": {}}),
        json.dumps({"version": True, "packs": {}}),
        json.dumps({"version": "1", "packs": {}}),
        json.dumps({"version": 1, "packs": []}),
        json.dumps({"version": 1, "packs": {"../evil": {"path": "/tmp"}}}),
        json.dumps({"version": 1, "packs": {"ok": "not-an-object"}}),
        json.dumps({"version": 1, "packs": {"ok": {"path": ""}}}),
        json.dumps({"version": 1, "packs": {"ok": {"path": "/tmp", "notes": 42}}}),
        json.dumps({"version": 1, "packs": {"ok": {"path": "/tmp", "created_at": 123}}}),
    ],
)
def test_corrupt_store_raises_and_never_silently_resets(tmp_path, payload):
    store_dir = tmp_path / "cfg"
    store_dir.mkdir()
    store = store_dir / "ref_packs.json"
    store.write_text(payload, encoding="utf-8")
    before_bytes = store.read_bytes()
    valid_refs = _make_ref_dir(tmp_path, "refs", ("a.wav",))

    # Read-only operations leave directory 100% untouched (zero lockfile, zero quarantine)
    before_tree = _tree_snapshot(store_dir)
    info = inspect_ref_packs_readonly(store_path=store)
    assert info["state"] == "corrupt" and info["error"]
    with pytest.raises(CorruptRefPacksError):
        list_ref_packs(store_path=store)
    with pytest.raises(CorruptRefPacksError):
        resolve_ref_pack("ok", store_path=store)
    assert _tree_snapshot(store_dir) == before_tree

    # Mutating operations also refuse to overwrite or quarantine corrupt ref_packs.json
    with pytest.raises(CorruptRefPacksError):
        add_ref_pack("new-pack", valid_refs, store_path=store)
    with pytest.raises(CorruptRefPacksError):
        remove_ref_pack("ok", store_path=store)
    assert store.read_bytes() == before_bytes


def test_non_utf8_and_directory_store_raise_corrupt(tmp_path):
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00not-utf8")
    with pytest.raises(CorruptRefPacksError, match="UTF-8"):
        list_ref_packs(store_path=bad_utf8)
    assert inspect_ref_packs_readonly(store_path=bad_utf8)["state"] == "corrupt"

    dir_store = tmp_path / "dir_store.json"
    dir_store.mkdir()
    with pytest.raises(CorruptRefPacksError, match="not a regular file"):
        list_ref_packs(store_path=dir_store)
    assert inspect_ref_packs_readonly(store_path=dir_store)["state"] == "corrupt"


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_dangling_symlink_store_raises_corrupt(tmp_path):
    link = tmp_path / "ref_packs.json"
    link.symlink_to(tmp_path / "missing_target.json")
    with pytest.raises(CorruptRefPacksError, match="dangling symlink"):
        list_ref_packs(store_path=link)
    assert inspect_ref_packs_readonly(store_path=link)["state"] == "corrupt"


def test_newer_schema_version_raises_without_modifying(tmp_path):
    store_dir = tmp_path / "cfg"
    store_dir.mkdir()
    store = store_dir / "ref_packs.json"
    future = json.dumps({"version": REF_PACKS_VERSION + 1, "packs": {"future": {"path": "/tmp"}}})
    store.write_text(future, encoding="utf-8")
    before_tree = _tree_snapshot(store_dir)
    valid_refs = _make_ref_dir(tmp_path, "refs", ("a.wav",))

    info = inspect_ref_packs_readonly(store_path=store)
    assert info["state"] == "incompatible_version"
    assert info["version"] == REF_PACKS_VERSION + 1
    assert _tree_snapshot(store_dir) == before_tree

    with pytest.raises(IncompatibleRefPacksVersionError) as exc_info:
        list_ref_packs(store_path=store)
    assert exc_info.value.found_version == REF_PACKS_VERSION + 1

    with pytest.raises(IncompatibleRefPacksVersionError):
        resolve_ref_pack("future", store_path=store)
    assert _tree_snapshot(store_dir) == before_tree

    with pytest.raises(IncompatibleRefPacksVersionError):
        add_ref_pack("new", valid_refs, store_path=store)
    with pytest.raises(IncompatibleRefPacksVersionError):
        remove_ref_pack("future", store_path=store)
    assert store.read_text(encoding="utf-8") == future


# ------------------------------------------------------------------ locking & concurrency


def test_concurrent_thread_adds_never_lose_updates(tmp_path):
    store = tmp_path / "ref_packs.json"
    folders = [_make_ref_dir(tmp_path, f"r{i}", (f"t{i}.wav",)) for i in range(12)]

    def _add(i: int):
        return add_ref_pack(f"pack-{i:02d}", folders[i], store_path=store)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_add, range(12)))

    assert len(results) == 12
    listed = list_ref_packs(store_path=store)
    assert [p["name"] for p in listed] == [f"pack-{i:02d}" for i in range(12)]
    assert not list(tmp_path.glob("*.tmp"))


def test_windows_locking_contention_timeout_and_fatal_errors(monkeypatch, tmp_path):
    store = tmp_path / "win_ref_packs.json"
    refs = _make_ref_dir(tmp_path, "refs", ("a.wav",))
    monkeypatch.setattr(rp, "_is_windows", lambda: True)

    # 1. Contention retries then succeeds
    attempts = {"lock": 0, "unlock": 0}

    def _flaky_locking(fd, mode, nbytes):
        if mode == 2:  # LK_NBLCK
            attempts["lock"] += 1
            if attempts["lock"] <= 2:
                raise OSError(errno.EACCES, "sharing violation")
        elif mode == 0:  # LK_UNLCK
            attempts["unlock"] += 1

    fake_msvcrt = SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=_flaky_locking)
    monkeypatch.setattr(rp, "msvcrt", fake_msvcrt)
    add_ref_pack("win-ok", refs, store_path=store, lock_timeout_s=1.0)
    assert attempts["lock"] == 3 and attempts["unlock"] == 1

    # 2. Persistent contention times out cleanly
    def _always_busy(fd, mode, nbytes):
        if mode == 2:
            raise OSError(errno.EACCES, "locked")

    monkeypatch.setattr(rp, "msvcrt", SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=_always_busy))
    with pytest.raises(TimeoutError, match="Timed out waiting for ref_packs lock"):
        add_ref_pack("win-timeout", refs, store_path=store, lock_timeout_s=0.06)

    # 3. Non-contention OSError fails immediately (not retried as contention)
    fatal_calls = {"n": 0}

    def _enospc(fd, mode, nbytes):
        fatal_calls["n"] += 1
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(rp, "msvcrt", SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=_enospc))
    with pytest.raises(OSError) as exc_info:
        add_ref_pack("win-fatal", refs, store_path=store, lock_timeout_s=5.0)
    assert exc_info.value.errno == errno.ENOSPC
    assert fatal_calls["n"] == 1

    # 4. Missing msvcrt raises RuntimeError (zero silent no-op locks)
    monkeypatch.setattr(rp, "msvcrt", None)
    with pytest.raises(RuntimeError, match="msvcrt missing"):
        add_ref_pack("win-nomsvcrt", refs, store_path=store)


def test_posix_missing_fcntl_raises_no_silent_noop(monkeypatch, tmp_path):
    store = tmp_path / "posix_ref_packs.json"
    refs = _make_ref_dir(tmp_path, "refs", ("a.wav",))
    monkeypatch.setattr(rp, "_is_windows", lambda: False)
    monkeypatch.setattr(rp, "fcntl", None)
    with pytest.raises(RuntimeError, match="fcntl missing"):
        add_ref_pack("posix-nofcntl", refs, store_path=store)


# ------------------------------------------------------------------ Wave 2A: CLI integration tests


runner = CliRunner()
_SR = 48000


def _write_synth_track(path: Path, *, bpm: float = 142.0, beats: int = 8, gain: float = 0.5, hi_amp: float = 0.08) -> Path:
    spb = 60.0 * _SR / bpm
    n = int(round(beats * spb))
    q = int(round(spb / 4.0))
    mono = np.zeros(n, dtype=np.float64)
    for bi in range(beats):
        s0 = int(round(bi * spb))
        spb_i = int(round(spb))
        t = np.arange(spb_i, dtype=np.float64) / _SR
        e = min(n, s0 + spb_i)
        kick = 0.42 * np.where(t < 0.18, np.exp(-np.maximum(0.0, t - 0.08) / 0.06), 0.0) * np.cos(2.0 * math.pi * 49.0 * t)
        bass = 0.30 * np.where(t >= q / _SR, 1.0, 0.0) * np.cos(2.0 * math.pi * 49.0 * t)
        hi = hi_amp * np.sin(2.0 * math.pi * 1800.0 * t)
        mono[s0:e] += (kick + bass + hi)[: e - s0]
    stereo = np.column_stack([mono, mono]) * gain
    # Add 1.2s silence tail for clean release checks
    padded = np.vstack([stereo, np.zeros((int(1.2 * _SR), 2), dtype=np.float64)])
    write_pcm24_wav(path, padded, sr=_SR)
    return path


def _write_synth_kb(folder: Path, *, bpm: float = 142.0, beats: int = 8) -> tuple[Path, Path]:
    spb = 60.0 * _SR / bpm
    n = int(round(beats * spb))
    q = int(round(spb / 4.0))
    k = np.zeros(n, dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for bi in range(beats):
        s0 = int(round(bi * spb))
        spb_i = int(round(spb))
        t = np.arange(spb_i, dtype=np.float64) / _SR
        e = min(n, s0 + spb_i)
        kb = 0.40 * np.where(t < 0.18, np.exp(-np.maximum(0.0, t - 0.08) / 0.06), 0.0) * np.cos(2.0 * math.pi * 49.0 * t)
        bb = 0.30 * np.where(t >= q / _SR, 1.0, 0.0) * np.cos(2.0 * math.pi * 49.0 * t)
        k[s0:e] += kb[: e - s0]
        b[s0:e] += bb[: e - s0]
    kp = folder / "01_kick.wav"
    bp = folder / "02_bass.wav"
    write_pcm24_wav(kp, np.column_stack([k, k]), sr=_SR)
    write_pcm24_wav(bp, np.column_stack([b, b]), sr=_SR)
    return kp, bp


def test_cli_refs_add_list_remove_and_json(monkeypatch, tmp_path):
    store = tmp_path / "cfg" / "ref_packs.json"
    monkeypatch.setenv(REF_PACKS_PATH_ENV, str(store))
    refs_a = _make_ref_dir(tmp_path, "refs_a", ("one.wav", "two.flac"))
    refs_b = _make_ref_dir(tmp_path, "refs_b", ("three.wav",))

    # Empty list -> exit 0, creates nothing
    r0 = runner.invoke(cli_app, ["refs", "list", "--json", "-"])
    assert r0.exit_code == 0, r0.output
    assert json.loads(r0.stdout)["packs"] == []
    assert not store.parent.exists()

    # Add pack with notes + --json -
    r_add = runner.invoke(cli_app, ["refs", "add", "psy-club", str(refs_a), "--notes", "Club refs", "--json", "-"])
    assert r_add.exit_code == 0, r_add.output
    added = json.loads(r_add.stdout)
    assert added["name"] == "psy-club" and added["audio_count"] == 2 and added["notes"] == "Club refs"

    # Duplicate without --overwrite -> exit 1
    r_dup = runner.invoke(cli_app, ["refs", "add", "psy-club", str(refs_b)])
    assert r_dup.exit_code == 1
    assert "already exists" in r_dup.output

    # Duplicate with --overwrite -> exit 0
    r_ov = runner.invoke(cli_app, ["refs", "add", "psy-club", str(refs_b), "--overwrite"])
    assert r_ov.exit_code == 0, r_ov.output
    assert "Saved reference pack:" in r_ov.output

    # Invalid name / empty folder -> exit 2
    assert runner.invoke(cli_app, ["refs", "add", "../evil", str(refs_a)]).exit_code == 2
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    assert runner.invoke(cli_app, ["refs", "add", "empty-one", str(empty_dir)]).exit_code == 2

    # Break folder -> refs list surfaces MISSING + warning (never hides it)
    (refs_b / "three.wav").unlink()
    refs_b.rmdir()
    r_list_tbl = runner.invoke(cli_app, ["refs", "list"])
    assert r_list_tbl.exit_code == 0, r_list_tbl.output
    assert "MISSING" in r_list_tbl.stdout and "Warning (psy-club)" in r_list_tbl.stdout

    r_list_json = runner.invoke(cli_app, ["refs", "list", "--json", "-"])
    assert r_list_json.exit_code == 0
    listed = json.loads(r_list_json.stdout)
    assert listed["count"] == 1 and listed["packs"][0]["status"] == "missing"

    # Remove pack -> exit 0; removing again -> exit 1
    r_rm = runner.invoke(cli_app, ["refs", "remove", "psy-club", "--json", "-"])
    assert r_rm.exit_code == 0, r_rm.output
    assert json.loads(r_rm.stdout)["removed"] is True
    assert runner.invoke(cli_app, ["refs", "remove", "psy-club"]).exit_code == 1


def test_cli_refs_corrupt_store_exits_1_and_keeps_json_stdout_clean(monkeypatch, tmp_path):
    store = tmp_path / "ref_packs.json"
    store.write_text("{corrupt", encoding="utf-8")
    monkeypatch.setenv(REF_PACKS_PATH_ENV, str(store))

    res = runner.invoke(cli_app, ["refs", "list", "--json", "-"])
    assert res.exit_code == 1
    assert res.stdout.strip() == ""  # error goes to stderr when --json -


def test_cli_refs_force_color_and_windows_bracket_paths(monkeypatch, tmp_path):
    store = tmp_path / "ref_packs.json"
    monkeypatch.setenv(REF_PACKS_PATH_ENV, str(store))
    monkeypatch.setenv("FORCE_COLOR", "1")
    rec = Console(width=400, height=50, markup=True, force_terminal=True)
    monkeypatch.setattr(cli_main, "console", rec)

    # Create a real folder with Rich-markup-like brackets in its name
    tricky_dir = tmp_path / "[WIP]" / "[/bold]refs[red]"
    tricky_dir.mkdir(parents=True)
    (tricky_dir / "track.wav").write_bytes(b"fake")
    tricky_note = r"C:\Refs\[142BPM]\[\wip]\ :100: Z:\\" + " Z:\\\\\\"

    r_add = runner.invoke(cli_app, ["refs", "add", "tricky-pack", str(tricky_dir), "--notes", tricky_note])
    assert r_add.exit_code == 0, (r_add.output, r_add.exception)
    plain_add = Text.from_ansi(r_add.stdout).plain.replace("\n", "")
    assert str(tricky_dir.resolve()) in plain_add
    assert tricky_note in plain_add

    r_list = runner.invoke(cli_app, ["refs", "list"])
    assert r_list.exit_code == 0, (r_list.output, r_list.exception)
    plain_list = Text.from_ansi(r_list.stdout).plain.replace("\n", "")
    assert str(tricky_dir.resolve()) in plain_list
    assert tricky_note in plain_list

    r_rm = runner.invoke(cli_app, ["refs", "remove", "tricky-pack"])
    assert r_rm.exit_code == 0, (r_rm.output, r_rm.exception)
    plain_rm = Text.from_ansi(r_rm.stdout).plain.replace("\n", "")
    assert str(tricky_dir.resolve()) in plain_rm


def test_cli_ref_pack_wiring_across_release_audit_kb_and_watch(monkeypatch, tmp_path):
    store = tmp_path / "ref_packs.json"
    monkeypatch.setenv(REF_PACKS_PATH_ENV, str(store))

    refs_dir = tmp_path / "my_refs"
    refs_dir.mkdir()
    _write_synth_track(refs_dir / "ref_1.wav", bpm=142.0, beats=8, gain=0.5, hi_amp=0.06)
    _write_synth_track(refs_dir / "ref_2.wav", bpm=142.0, beats=8, gain=0.55, hi_amp=0.10)
    add_ref_pack("psy-club", refs_dir, store_path=store)

    master = _write_synth_track(tmp_path / "master.wav", bpm=142.0, beats=8, gain=0.5, hi_amp=0.08)
    kick, bass = _write_synth_kb(tmp_path, bpm=142.0, beats=8)
    watch_dir = tmp_path / "bounces"
    watch_dir.mkdir()

    # 1. release --ref-pack
    r_rel = runner.invoke(cli_app, ["release", str(master), "--no-codecs", "--ref-pack", "psy-club", "--json", "-"])
    assert r_rel.exit_code == 0, r_rel.output
    d_rel = json.loads(r_rel.stdout)
    assert d_rel["passed"] is True
    assert d_rel["ref_pack"] == "psy-club"
    assert d_rel["ref_comparison"]["n_refs"] == 2
    assert d_rel["ear_check_required"] is True

    # 2. audit --ref-pack
    r_aud = runner.invoke(
        cli_app,
        ["audit", "--master", str(master), "--bpm", "142", "--drop-bar", "1", "--drop-bars", "2", "--ref-pack", "psy-club", "--json", "-"],
    )
    assert r_aud.exit_code == 0, r_aud.output
    d_aud = json.loads(r_aud.stdout)
    assert d_aud["ref_pack"] == "psy-club"
    assert d_aud["ref_comparison"]["n_refs"] == 2

    # 3. kb --ref-pack
    r_kb = runner.invoke(
        cli_app,
        ["kb", str(kick), str(bass), "--bpm", "142", "--key", "G1", "--ref-pack", "psy-club", "--json", "-"],
    )
    assert r_kb.exit_code == 0, r_kb.output
    d_kb = json.loads(r_kb.stdout)
    assert d_kb["ref_pack"] == "psy-club"
    assert d_kb["ref_comparison"]["n_refs"] == 2

    # 4. watch --ref-pack
    captured: dict = {}

    def _fake_watch_folder(folder, **kwargs):
        captured["folder"] = folder
        captured["refs_dir"] = kwargs.get("refs_dir")

    monkeypatch.setattr(cli_main, "watch_folder", _fake_watch_folder)
    r_watch = runner.invoke(cli_app, ["watch", str(watch_dir), "--ref-pack", "psy-club"])
    assert r_watch.exit_code == 0, r_watch.output
    assert captured["refs_dir"] == refs_dir.resolve()
    assert "psy-club" in r_watch.stdout

    # 5. Conflicting --refs AND --ref-pack -> exit 2 on all 4 commands
    for cmd in (
        ["release", str(master), "--no-codecs", "--refs", str(refs_dir), "--ref-pack", "psy-club"],
        ["audit", "--master", str(master), "--refs", str(refs_dir), "--ref-pack", "psy-club"],
        ["kb", str(kick), str(bass), "--refs", str(refs_dir), "--ref-pack", "psy-club"],
        ["watch", str(watch_dir), "--refs", str(refs_dir), "--ref-pack", "psy-club"],
    ):
        res = runner.invoke(cli_app, cmd)
        assert res.exit_code == 2, (cmd, res.output)
        assert "Cannot specify both --refs and --ref-pack" in res.output

    # 6. Unknown / broken ref pack -> exit 1 loudly (zero silent fallback) on all 4 commands
    for cmd in (
        ["release", str(master), "--no-codecs", "--ref-pack", "does-not-exist", "--json", "-"],
        ["audit", "--master", str(master), "--ref-pack", "does-not-exist", "--json", "-"],
        ["kb", str(kick), str(bass), "--ref-pack", "does-not-exist", "--json", "-"],
        ["watch", str(watch_dir), "--ref-pack", "does-not-exist"],
    ):
        res = runner.invoke(cli_app, cmd)
        assert res.exit_code == 1, (cmd, res.output)
        if "--json" in cmd:
            assert res.stdout.strip() == ""


# ------------------------------------------------------------------ Wave 2B: Studio API & UI tests


def _studio_client(tmp_path: Path) -> TestClient:
    studio = create_app(workspace_dir=tmp_path / "studio_ws", allowed_hosts={"127.0.0.1", "localhost", "::1"})
    return TestClient(studio, base_url="http://127.0.0.1:8765")


def test_studio_ref_packs_crud_and_localhost_guard(monkeypatch, tmp_path):
    store = tmp_path / "cfg" / "ref_packs.json"
    monkeypatch.setenv(REF_PACKS_PATH_ENV, str(store))
    refs_dir = _make_ref_dir(tmp_path, "psy_refs", ("a.wav", "b.flac"))
    refs_dir2 = _make_ref_dir(tmp_path, "club_refs", ("c.mp3",))

    with _studio_client(tmp_path) as client:
        # Localhost guard blocks bad Host, cross-origin Origin, and cross-site Sec-Fetch-Site
        assert client.get("/api/ref-packs", headers={"Host": "evil.example:8765"}).status_code == 403
        assert (
            client.post(
                "/api/ref-packs",
                json={"name": "psy-club", "folder": str(refs_dir)},
                headers={"Origin": "https://evil.example"},
            ).status_code
            == 403
        )
        assert (
            client.delete(
                "/api/ref-packs/psy-club",
                headers={"Sec-Fetch-Site": "cross-site"},
            ).status_code
            == 403
        )

        # Initially empty (and strictly read-only — does not create store dir)
        r0 = client.get("/api/ref-packs")
        assert r0.status_code == 200
        assert r0.json() == {"packs": [], "count": 0}
        assert not store.parent.exists()

        # Create pack
        r_add = client.post(
            "/api/ref-packs",
            json={"name": "psy-club", "folder": str(refs_dir), "notes": "142 BPM refs"},
        )
        assert r_add.status_code == 200, r_add.text
        body = r_add.json()
        assert body["name"] == "psy-club" and body["audio_count"] == 2 and body["ok"] is True

        # Duplicate without overwrite -> 409; with overwrite -> 200
        assert (
            client.post("/api/ref-packs", json={"name": "psy-club", "folder": str(refs_dir2)}).status_code == 409
        )
        r_ov = client.post(
            "/api/ref-packs",
            json={"name": "psy-club", "folder": str(refs_dir2), "overwrite": True},
        )
        assert r_ov.status_code == 200 and r_ov.json()["audio_count"] == 1

        # Invalid name / nonexistent folder / empty folder string -> 400
        assert client.post("/api/ref-packs", json={"name": "../bad", "folder": str(refs_dir)}).status_code == 400
        assert client.post("/api/ref-packs", json={"name": "missing", "folder": str(tmp_path / "nope")}).status_code == 400
        assert client.post("/api/ref-packs", json={"name": "blank", "folder": ""}).status_code == 400
        assert client.post("/api/ref-packs", json={"name": "spaces", "folder": "   "}).status_code == 400

        # List shows live status
        r_list = client.get("/api/ref-packs")
        assert r_list.status_code == 200 and r_list.json()["count"] == 1

        # Delete -> 200; deleting again -> 404
        assert client.delete("/api/ref-packs/psy-club").status_code == 200
        assert client.delete("/api/ref-packs/psy-club").status_code == 404


def test_studio_ref_packs_corrupt_store_returns_explicit_error(monkeypatch, tmp_path):
    store = tmp_path / "ref_packs.json"
    store.write_text("{corrupt", encoding="utf-8")
    monkeypatch.setenv(REF_PACKS_PATH_ENV, str(store))

    with _studio_client(tmp_path) as client:
        r = client.get("/api/ref-packs")
        assert r.status_code == 500
        assert "corrupt" in r.json()["detail"].lower()


def test_studio_tab1_quick_and_tab4_audit_ref_pack_wiring_and_errors(monkeypatch, tmp_path):
    store = tmp_path / "ref_packs.json"
    monkeypatch.setenv(REF_PACKS_PATH_ENV, str(store))

    refs_dir = tmp_path / "studio_refs"
    refs_dir.mkdir()
    _write_synth_track(refs_dir / "ref_a.wav", bpm=142.0, beats=8, gain=0.5, hi_amp=0.06)
    _write_synth_track(refs_dir / "ref_b.wav", bpm=142.0, beats=8, gain=0.55, hi_amp=0.09)
    add_ref_pack("psy-club", refs_dir, store_path=store)

    empty_refs = tmp_path / "will_empty"
    empty_refs.mkdir()
    (empty_refs / "temp.wav").write_bytes(b"x")
    add_ref_pack("broken-pack", empty_refs, store_path=store)
    (empty_refs / "temp.wav").unlink()

    master = _write_synth_track(tmp_path / "master.wav", bpm=142.0, beats=8, gain=0.5, hi_amp=0.08)

    with _studio_client(tmp_path) as client:
        # 1. Tab 1 /api/quick with valid ref_pack
        r_q = client.post(
            "/api/quick",
            data={
                "master_path": str(master),
                "target": "club",
                "bpm": "142",
                "drop_bars": "2",
                "check_codecs": "false",
                "ref_pack": "psy-club",
            },
        )
        assert r_q.status_code == 200, r_q.text
        dq = r_q.json()
        assert dq["ref_pack"] == "psy-club"
        assert dq["ref_comparison"]["n_refs"] == 2

        # 2. Tab 4 /api/audit with valid ref_pack
        r_a = client.post(
            "/api/audit",
            data={
                "master_path": str(master),
                "bpm": "142",
                "drop_bar": "1",
                "drop_bars": "2",
                "profile": "club",
                "ref_pack": "psy-club",
            },
        )
        assert r_a.status_code == 200, r_a.text
        da = r_a.json()
        assert da["ref_pack"] == "psy-club"
        assert da["ref_comparison"]["n_refs"] == 2

        # 3. Conflict: BOTH refs_dir/uploaded refs AND ref_pack -> HTTP 400 (zero silent precedence)
        for endpoint in ("/api/quick", "/api/audit"):
            r_conf = client.post(
                endpoint,
                data={
                    "master_path": str(master),
                    "refs_dir": str(refs_dir),
                    "ref_pack": "psy-club",
                    "check_codecs": "false",
                },
            )
            assert r_conf.status_code == 400, (endpoint, r_conf.text)
            assert "Cannot combine ref_pack" in r_conf.json()["detail"]

        # Uploaded ref_files + ref_pack also rejected with HTTP 400
        with master.open("rb") as fh:
            r_up_conf = client.post(
                "/api/quick",
                data={"master_path": str(master), "ref_pack": "psy-club", "check_codecs": "false"},
                files={"ref_files": ("ref_upload.wav", fh, "audio/wav")},
            )
        assert r_up_conf.status_code == 400
        assert "Cannot combine ref_pack" in r_up_conf.json()["detail"]

        # 4. Unknown ref_pack -> HTTP 404; empty/broken ref_pack -> HTTP 400 (zero silent fallback)
        for endpoint in ("/api/quick", "/api/audit"):
            r_miss = client.post(
                endpoint,
                data={"master_path": str(master), "ref_pack": "no-such-pack", "check_codecs": "false"},
            )
            assert r_miss.status_code == 404, (endpoint, r_miss.text)
            r_brk = client.post(
                endpoint,
                data={"master_path": str(master), "ref_pack": "broken-pack", "check_codecs": "false"},
            )
            assert r_brk.status_code == 400, (endpoint, r_brk.text)


def test_studio_ref_packs_ui_markup_and_zero_native_title_attrs():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    # Both Tab 1 and Tab 4 selectors + Reference Packs drawer wired
    assert 'id="quick-ref-pack"' in html
    assert 'id="audit-ref-pack"' in html
    assert 'id="rp-drawer"' in html
    assert "/api/ref-packs" in js

    # Guardrail: custom #dc-tooltip (data-tip) ONLY — ZERO native title="..." anywhere
    assert not re.search(r'\btitle="', html), 'Native title="..." found in index.html'
    assert not re.search(r'\btitle="', js), 'Native title="..." found in app.js'

    # CSS structural sanity: balanced braces (ignoring comments) and clean .diff-picker-label / .rp-item-warn blocks
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    css_no_comments = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    depth = 0
    for ch in css_no_comments:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, "Unmatched '}' in styles.css"
    assert depth == 0, f"Unbalanced braces in styles.css (final depth={depth})"
    assert ".diff-picker-label {\n  font-family: var(--mono);\n  font-size: 0.72rem;\n  font-weight: 700;\n  color: var(--muted);\n  text-transform: uppercase;\n  letter-spacing: 0.04em;\n}" in css


def test_add_ref_pack_empty_folder_string_never_uses_cwd(monkeypatch, tmp_path):
    store = tmp_path / "ref_packs.json"
    cwd_with_audio = _make_ref_dir(tmp_path, "cwd_audio", ("trap.wav",))
    monkeypatch.chdir(cwd_with_audio)
    with pytest.raises(InvalidRefPackFolderError, match="must not be empty"):
        add_ref_pack("cwd-trap", "", store_path=store)
    with pytest.raises(InvalidRefPackFolderError, match="must not be empty"):
        add_ref_pack("cwd-trap-ws", "   ", store_path=store)
    assert not store.exists()


