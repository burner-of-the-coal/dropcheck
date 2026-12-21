"""`dropcheck doctor`: fast, read-only environment & workspace diagnostics (100% local, DAW-agnostic).

Every check returns an explicit PASS / WARN / FAIL result (or SKIP when it depends on a check that already
failed, so one root cause is reported once). Nothing is silently skipped or defaulted: if a probe cannot run,
that is itself reported. The workspace checks never mutate user state: they do not use `WorkspaceStore`
(reading a corrupt store there quarantines it) and never write a probe file; they only stat and read.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import errno
import http.client
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from typing import Any

from dropcheck.core.io import require_ffmpeg
from dropcheck.core.master_qc import (
    AAC_ENCODER_PREFERENCE,
    STREAMING_CODECS,
    parse_ffmpeg_audio_encoders,
    select_streaming_encoders,
)
from dropcheck.core.ref_packs import inspect_ref_packs_readonly
from dropcheck.core.workspace import (
    DEFAULT_WORKSPACE_DIR,
    INDEX_VERSION,
    is_incompatible_index_version,
    validate_index_payload,
    validate_legacy_payload,
)

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
SKIP = "SKIP"  # dependent check not run because its prerequisite already FAILed (never counts as pass or fail)

MIN_PYTHON = (3, 11)
DEFAULT_PORT = 8765
DEFAULT_WORKSPACE = DEFAULT_WORKSPACE_DIR
STUDIO_HOST = "127.0.0.1"
STUDIO_TITLE = "dropcheck Studio"  # FastAPI app title served in /openapi.json by dropcheck.web.app
PROBE_TIMEOUT_S = 8.0  # ffmpeg subprocess probes
STUDIO_PROBE_TIMEOUT_S = 1.5  # loopback HTTP probe of a busy Studio port

# `ffmpeg -encoders` parsing lives in master_qc (single source shared with `dropcheck release` encoder selection).
_FFMPEG_VERSION = re.compile(r"version\s+(\S+)")

_QUARANTINE_NOTE = (
    "doctor did not modify it. The next dropcheck command that opens this workspace will quarantine it as "
    "index.corrupt-*.json or snapshots.corrupt-*.json (WorkspaceStore treats any unreadable or invalid "
    "workspace index/snapshots file as corrupt); back it up first if you need it."
)

_SNAPSHOT_FILES_NOTE = (
    "doctor did not modify the workspace. Restore the missing/corrupt file(s) under snapshots/ from backup, "
    "or remove the broken snapshot entry before continuing."
)

_NEWER_VERSION_NOTE = (
    "doctor did not modify the workspace. Upgrade dropcheck to open this newer workspace version "
    "(WorkspaceStore will NOT quarantine a newer-version index.json)."
)

_REF_PACKS_CORRUPT_NOTE = (
    "doctor did not modify ref_packs.json. Fix or remove the corrupt file (back it up first if needed); "
    "dropcheck will NOT silently treat a corrupt ref_packs.json as empty."
)

_REF_PACKS_NEWER_VERSION_NOTE = (
    "doctor did not modify ref_packs.json. Upgrade dropcheck to read or edit this newer ref_packs.json schema version."
)

_REF_PACKS_BROKEN_NOTE = (
    "doctor did not modify ref_packs.json. Restore the missing/empty reference folder(s) on disk, "
    "or remove/re-add the affected pack(s)."
)


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str
    hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _res(name: str, status: str, detail: str, hint: str | None = None) -> CheckResult:
    return CheckResult(name=name, status=status, detail=detail, hint=hint)


def _is_windows() -> bool:
    return os.name == "nt"


# --------------------------------------------------------------------------- python


def check_python(version_info: tuple[int, ...] | None = None) -> CheckResult:
    vi = tuple(version_info) if version_info is not None else tuple(sys.version_info[:3])
    text = ".".join(str(p) for p in vi[:3])
    if vi[:2] >= MIN_PYTHON:
        return _res("python", PASS, f"Python {text}")
    return _res(
        "python",
        FAIL,
        f"Python {text} is older than required {MIN_PYTHON[0]}.{MIN_PYTHON[1]}",
        f"Install Python >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]} (e.g. `uv python install {MIN_PYTHON[0]}.{MIN_PYTHON[1]}`).",
    )


# --------------------------------------------------------------------------- ffmpeg


def _run_ffmpeg(exe: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [exe, "-hide_banner", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",  # never crash on a non-UTF-8 locale / odd build banner
        timeout=PROBE_TIMEOUT_S,
        check=False,
    )


def _locate_ffmpeg() -> tuple[str | None, CheckResult]:
    """Return (path-or-None, check result). Same lookup as the audit pipeline (`require_ffmpeg`)."""
    try:
        exe = require_ffmpeg("ffmpeg")
    except RuntimeError as exc:
        return None, _res("ffmpeg", FAIL, "ffmpeg not found on PATH", f"{exc}")
    try:
        proc = _run_ffmpeg(exe, ["-version"])
    except (OSError, subprocess.SubprocessError) as exc:
        return None, _res("ffmpeg", FAIL, f"{exe} could not be executed: {exc}", "Reinstall ffmpeg.")
    if proc.returncode != 0:
        return None, _res("ffmpeg", FAIL, f"{exe} -version exited with code {proc.returncode}", "Reinstall ffmpeg.")
    first = (proc.stdout or "").splitlines()[0] if (proc.stdout or "").strip() else ""
    m = _FFMPEG_VERSION.search(first)
    if not m:
        return exe, _res(
            "ffmpeg",
            WARN,
            f"{exe} ran but its version string was not recognised: {first!r}",
            "Audits may still work; verify with `ffmpeg -version`.",
        )
    return exe, _res("ffmpeg", PASS, f"ffmpeg {m.group(1)} ({exe})")


def parse_encoders(output: str) -> dict[str, bool]:
    """Parse `ffmpeg -encoders` into `{audio_encoder_name: is_experimental}` using the real `X` flag."""
    return parse_ffmpeg_audio_encoders(output)


def _aac_encoder_check(name: str, desc: str, encoders: dict[str, bool]) -> CheckResult:
    """Report which AAC encoder `dropcheck release` will use (same selection as `select_streaming_encoders`)."""
    choice = select_streaming_encoders(encoders).get("aac_256k")
    pref = " -> ".join(enc for enc, _a, _d in AAC_ENCODER_PREFERENCE)
    if choice is None:
        experimental = [enc for enc, _a, _d in AAC_ENCODER_PREFERENCE if encoders.get(enc) is True]
        if experimental:
            return _res(
                name,
                WARN,
                f"no usable AAC encoder: {', '.join(experimental)} present but flagged experimental by ffmpeg ({desc})",
                "`dropcheck release` does not use experimental encoders and will report the AAC check as "
                "'Encoder unavailable in local ffmpeg' (run with --no-codecs to skip). "
                f"Install an ffmpeg build with a non-experimental AAC encoder (preference: {pref}).",
            )
        return _res(
            name,
            WARN,
            f"no AAC encoder (aac_at / libfdk_aac / aac) in this ffmpeg ({desc})",
            "`dropcheck release` will report this codec check as 'Encoder unavailable in local ffmpeg' "
            f"(run with --no-codecs to skip). Install an ffmpeg build that includes an AAC encoder (preference: {pref}).",
        )
    enc, args = choice
    enc_desc = next(d for e, _a, d in AAC_ENCODER_PREFERENCE if e == enc)
    args_txt = f" with {' '.join(args)}" if args else ""
    if enc == "aac":
        return _res(
            name,
            PASS,
            f"AAC 256k will use aac (FFmpeg native){args_txt}; aac_at / libfdk_aac not available ({desc})",
            "Optional: an ffmpeg with aac_at (macOS) or libfdk_aac tracks production AAC encoders more closely; "
            "native aac runs in fast-coder / TNS-off mode to avoid its default twoloop+TNS transient overshoot.",
        )
    return _res(name, PASS, f"AAC 256k will use {enc} ({enc_desc}){args_txt} ({desc})")


def check_encoders(exe: str | None) -> list[CheckResult]:
    """One check per lossy codec that `dropcheck release` round-trips (single source: `STREAMING_CODECS`).

    The AAC check reports the encoder `dropcheck release` will actually use (`aac_at` -> `libfdk_aac` -> native `aac`).
    """
    codecs = [(key, codec, desc) for key, codec, _br, _ext, desc in STREAMING_CODECS]
    names = [f"encoder:{codec}" for _key, codec, _desc in codecs]
    if exe is None:
        return [_res(n, SKIP, "not probed: ffmpeg is unavailable (see the ffmpeg check)") for n in names]
    try:
        proc = _run_ffmpeg(exe, ["-encoders"])
    except (OSError, subprocess.SubprocessError) as exc:
        return [_res(n, FAIL, f"`ffmpeg -encoders` failed to run: {exc}") for n in names]
    if proc.returncode != 0:
        return [_res(n, FAIL, f"`ffmpeg -encoders` exited with code {proc.returncode}") for n in names]
    encoders = parse_encoders(proc.stdout or "")
    if not encoders:
        return [
            _res(n, FAIL, "`ffmpeg -encoders` listed no audio encoders (unparseable output)", "Reinstall ffmpeg.")
            for n in names
        ]

    out: list[CheckResult] = []
    for (key, codec, desc), name in zip(codecs, names):
        if key == "aac_256k":
            out.append(_aac_encoder_check(name, desc, encoders))
            continue
        if codec in encoders:
            if encoders[codec]:
                out.append(
                    _res(
                        name,
                        WARN,
                        f"{codec} is present but flagged experimental by ffmpeg ({desc})",
                        "`dropcheck release` does not use experimental encoders and will report this codec check as "
                        "'Encoder unavailable in local ffmpeg' (run with --no-codecs to skip).",
                    )
                )
            else:
                out.append(_res(name, PASS, f"{codec} available ({desc})"))
        else:
            out.append(
                _res(
                    name,
                    WARN,
                    f"{codec} encoder missing from this ffmpeg ({desc})",
                    f"`dropcheck release` will report this codec check as 'Encoder unavailable in local ffmpeg' "
                    f"(run with --no-codecs to skip). Install an ffmpeg build that includes {codec}.",
                )
            )
    return out


# --------------------------------------------------------------------------- workspace


def _nearest_existing_ancestor(path: Path) -> Path | None:
    cur = path
    for _ in range(256):
        if cur.exists():
            return cur
        if cur.parent == cur:
            return None
        cur = cur.parent
    return None


def _windows_unverifiable(subject: str) -> CheckResult:
    """CPython's os.access(dir, W_OK) ignores ACLs on Windows, so writability cannot be proven read-only."""
    return _res(
        "workspace",
        WARN,
        f"{subject}: directory write permission cannot be verified on Windows without writing a file",
        "doctor never writes to your workspace. If dropcheck later fails to save snapshots, "
        "check the folder's Security/ACL settings or pass another --workspace.",
    )


def check_workspace_dir(ws: Path) -> CheckResult:
    """Directory existence and access. Read-only: never creates, writes or deletes anything."""
    try:
        if ws.is_symlink() and not ws.exists():
            return _res("workspace", FAIL, f"{ws} is a dangling symlink (target does not exist)", "Fix the link or pass another --workspace.")
        if ws.exists():
            if not ws.is_dir():
                return _res("workspace", FAIL, f"{ws} exists but is not a directory", "Choose a different --workspace.")
            if _is_windows():
                try:  # os.access is ACL-blind on Windows: prove readability by actually listing the directory
                    with os.scandir(ws):
                        pass
                except OSError as exc:
                    return _res("workspace", FAIL, f"{ws} cannot be listed: {exc}", "Fix folder permissions or pass another --workspace.")
                return _windows_unverifiable(f"{ws} is listable")
            missing = [
                label
                for label, mode in (("read", os.R_OK), ("write", os.W_OK), ("traverse", os.X_OK))
                if not os.access(ws, mode)
            ]
            if missing:
                return _res(
                    "workspace",
                    FAIL,
                    f"{ws} lacks {'/'.join(missing)} permission for the current user",
                    f"Fix permissions (e.g. `chmod u+rwx {ws}`) or pass another --workspace.",
                )
            return _res("workspace", PASS, f"{ws}: permission bits allow read/write/traverse (no probe file written)")
        anc = _nearest_existing_ancestor(ws)
        if anc is None or not anc.is_dir():
            return _res("workspace", FAIL, f"{ws} cannot be created: no existing parent directory", "Choose another --workspace.")
        if _is_windows():
            return _windows_unverifiable(f"{ws} does not exist yet (nearest existing parent: {anc})")
        if not (os.access(anc, os.W_OK) and os.access(anc, os.X_OK)):
            return _res(
                "workspace",
                FAIL,
                f"{ws} does not exist and its nearest parent {anc} is not writable",
                "Fix permissions or pass another --workspace.",
            )
        return _res("workspace", PASS, f"{ws} does not exist yet; it will be created on first use (parent {anc} permission bits allow it)")
    except OSError as exc:
        return _res("workspace", FAIL, f"cannot inspect {ws}: {exc}", "Choose another --workspace.")


def _validate_indexed_snapshot_files(ws: Path, order: list[str]) -> list[str]:
    """Read-only check of every `<ws>/snapshots/<id>.json` referenced by `index.json`."""
    snaps_dir = ws / "snapshots"
    issues: list[str] = []
    for sid in order:
        sp = snaps_dir / f"{sid}.json"
        try:
            if not (sp.exists() or sp.is_symlink()):
                issues.append(f"{sid}: missing {sp.name}")
                continue
            if not sp.is_file():
                issues.append(f"{sid}: {sp.name} is not a regular file")
                continue
            snap_raw = json.loads(sp.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            issues.append(f"{sid}: corrupt JSON ({exc.msg})")
            continue
        except UnicodeDecodeError as exc:
            issues.append(f"{sid}: invalid UTF-8 ({exc.reason})")
            continue
        except OSError as exc:
            issues.append(f"{sid}: unreadable ({exc})")
            continue
        if not isinstance(snap_raw, dict):
            issues.append(f"{sid}: expected JSON object, found {type(snap_raw).__name__}")
    return issues


def check_workspace_state(ws: Path) -> CheckResult:
    """Validate indexed (`index.json` + `snapshots/<id>.json`) or legacy `snapshots.json` read-only.

    Never creates, migrates, or quarantines any file in `ws`.
    """
    index_file = ws / "index.json"
    snap = ws / "snapshots.json"
    try:
        has_index = index_file.exists() or index_file.is_symlink()
    except OSError as exc:
        return _res("workspace_state", FAIL, f"cannot inspect {index_file}: {exc}", _QUARANTINE_NOTE)

    if has_index:
        try:
            if not index_file.is_file():
                return _res("workspace_state", FAIL, f"{index_file} is not a regular file", _QUARANTINE_NOTE)
            raw = json.loads(index_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return _res("workspace_state", FAIL, f"{index_file} is corrupt JSON: {exc}", _QUARANTINE_NOTE)
        except UnicodeDecodeError as exc:
            return _res("workspace_state", FAIL, f"{index_file} is not valid UTF-8 text: {exc}", _QUARANTINE_NOTE)
        except OSError as exc:
            return _res("workspace_state", FAIL, f"{index_file} is unreadable: {exc}", _QUARANTINE_NOTE)
        newer_ver = is_incompatible_index_version(raw)
        if newer_ver is not None:
            return _res(
                "workspace_state",
                FAIL,
                f"{index_file} uses newer schema version {newer_ver} (this dropcheck supports version {INDEX_VERSION})",
                _NEWER_VERSION_NOTE,
            )
        err = validate_index_payload(raw)
        if err is not None:
            return _res("workspace_state", FAIL, f"{index_file} is corrupt: {err}", _QUARANTINE_NOTE)
        issues = _validate_indexed_snapshot_files(ws, raw["order"])
        if issues:
            preview = "; ".join(issues[:3])
            extra = f" (+{len(issues) - 3} more)" if len(issues) > 3 else ""
            return _res(
                "workspace_state",
                FAIL,
                f"index.json references {len(issues)} missing/corrupt snapshot file(s): {preview}{extra}",
                _SNAPSHOT_FILES_NOTE,
            )
        try:
            has_legacy_also = snap.exists() or snap.is_symlink()
        except OSError:
            has_legacy_also = False
        if has_legacy_also:
            return _res(
                "workspace_state",
                WARN,
                f"index.json readable ({len(raw['order'])} snapshot(s)), but legacy snapshots.json is still present",
                "Workspace uses index.json; back up and remove leftover snapshots.json to avoid confusion.",
            )
        return _res("workspace_state", PASS, f"index.json readable ({len(raw['order'])} snapshot(s))")

    try:
        has_legacy = snap.exists() or snap.is_symlink()
    except OSError as exc:
        return _res("workspace_state", FAIL, f"cannot inspect {snap}: {exc}", _QUARANTINE_NOTE)
    try:
        if not has_legacy:
            return _res("workspace_state", PASS, "no workspace index yet (empty workspace)")
        if not snap.is_file():
            return _res("workspace_state", FAIL, f"{snap} is not a regular file", _QUARANTINE_NOTE)
        raw = json.loads(snap.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return _res("workspace_state", FAIL, f"{snap} is corrupt JSON: {exc}", _QUARANTINE_NOTE)
    except UnicodeDecodeError as exc:
        return _res("workspace_state", FAIL, f"{snap} is not valid UTF-8 text: {exc}", _QUARANTINE_NOTE)
    except OSError as exc:
        return _res("workspace_state", FAIL, f"{snap} is unreadable: {exc}", _QUARANTINE_NOTE)
    err = validate_legacy_payload(raw)
    if err is not None:
        return _res("workspace_state", FAIL, f"{snap} is corrupt: {err}", _QUARANTINE_NOTE)
    return _res(
        "workspace_state",
        PASS,
        f"legacy snapshots.json readable (will auto-migrate on next open) ({len(raw)} snapshot(s))",
    )


# --------------------------------------------------------------------------- ref_packs


def check_ref_packs(ref_packs_path: Path | str | None = None) -> CheckResult:
    """Validate user-owned reference packs store (`ref_packs.json`) strictly read-only.

    Never creates `~/.dropcheck`, `ref_packs.json`, or lockfiles, and never modifies or quarantines
    corrupt or newer-version files.
    """
    info = inspect_ref_packs_readonly(store_path=ref_packs_path)
    state = info["state"]
    if state == "absent":
        return _res("ref_packs", PASS, f"no reference packs configured yet ({info['path']} not present; optional)")
    if state == "incompatible_version":
        return _res("ref_packs", FAIL, info["error"], _REF_PACKS_NEWER_VERSION_NOTE)
    if state == "corrupt":
        return _res("ref_packs", FAIL, info["error"], _REF_PACKS_CORRUPT_NOTE)
    if state == "warn":
        broken = info["broken_packs"]
        preview = ", ".join(f"{p['name']} ({p['status']})" for p in broken[:5])
        extra = f" (+{len(broken) - 5} more)" if len(broken) > 5 else ""
        return _res(
            "ref_packs",
            WARN,
            f"ref_packs.json has {len(broken)}/{info['pack_count']} pack(s) with folder issues: {preview}{extra}",
            _REF_PACKS_BROKEN_NOTE,
        )
    pack_count = int(info["pack_count"])
    if pack_count == 0:
        return _res("ref_packs", PASS, "ref_packs.json readable (0 reference pack(s))")
    total_tracks = sum(int(p["audio_count"]) for p in info["packs"])
    return _res("ref_packs", PASS, f"ref_packs.json readable ({pack_count} pack(s), {total_tracks} audio file(s))")


# --------------------------------------------------------------------------- port


def _probe_studio(host: str, port: int) -> tuple[str | None, str]:
    """Identify a dropcheck Studio on `host:port` via the stateless `/openapi.json` (no workspace access).

    Returns `(studio_version_or_None, note)`; the note explains a negative result.
    """
    conn = http.client.HTTPConnection(host, port, timeout=STUDIO_PROBE_TIMEOUT_S)
    try:
        conn.request("GET", "/openapi.json")
        resp = conn.getresponse()
        if resp.status != 200:
            return None, f"GET /openapi.json returned HTTP {resp.status}"
        body = resp.read(4_000_000)
        doc = json.loads(body)
    except (OSError, http.client.HTTPException, ValueError) as exc:
        return None, f"no usable answer to a GET /openapi.json probe ({type(exc).__name__})"
    finally:
        conn.close()
    info = doc.get("info") if isinstance(doc, dict) else None
    if not isinstance(info, dict):
        return None, "GET /openapi.json did not return an OpenAPI document"
    if info.get("title") == STUDIO_TITLE:
        return str(info.get("version", "unknown version")), ""
    return None, f"the HTTP service there is not {STUDIO_TITLE} (title={info.get('title')!r})"


def check_port(port: int, host: str = STUDIO_HOST) -> CheckResult:
    if not isinstance(port, int) or isinstance(port, bool) or not (1 <= port <= 65535):
        return _res("studio_port", FAIL, f"invalid port {port!r} (must be 1-65535)", "Pass a valid --port.")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name != "nt":  # real host socket semantics (not the workspace seam): mirror uvicorn, tolerate TIME_WAIT
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
    except OSError as exc:
        reason = exc.strerror or str(exc)
        in_use = exc.errno in (errno.EADDRINUSE, getattr(errno, "WSAEADDRINUSE", errno.EADDRINUSE), 10048)
        if in_use:
            version, note = _probe_studio(host, port)
            if version is not None:
                return _res("studio_port", PASS, f"dropcheck Studio {version} is already running on {host}:{port}")
            return _res(
                "studio_port",
                FAIL,
                f"{host}:{port} is in use ({reason}) and could not be confirmed as {STUDIO_TITLE}: {note}",
                "If it is not your own Studio, stop that process or run `dropcheck ui --port <other>` (and `doctor --port <other>`).",
            )
        return _res(
            "studio_port",
            FAIL,
            f"{host}:{port} cannot be bound: {reason}",
            "Pick a different --port (ports below 1024 usually need elevated rights).",
        )
    finally:
        sock.close()
    return _res("studio_port", PASS, f"{host}:{port} is free")


# --------------------------------------------------------------------------- orchestration


def run_doctor(
    workspace: Path | str | None = None,
    port: int = DEFAULT_PORT,
    ref_packs_path: Path | str | None = None,
) -> dict[str, Any]:
    ws = Path(workspace).expanduser() if workspace else DEFAULT_WORKSPACE
    exe, ffmpeg_res = _locate_ffmpeg()
    checks: list[CheckResult] = [check_python(), ffmpeg_res, *check_encoders(exe)]
    dir_res = check_workspace_dir(ws)
    checks.append(dir_res)
    if dir_res.status == FAIL:
        checks.append(_res("workspace_state", SKIP, "not checked: workspace directory check failed"))
    else:
        checks.append(check_workspace_state(ws))
    checks.append(check_ref_packs(ref_packs_path))
    checks.append(check_port(port))

    counts = {s: sum(c.status == s for c in checks) for s in (PASS, WARN, FAIL, SKIP)}
    overall = FAIL if counts[FAIL] else WARN if counts[WARN] else PASS
    return {
        "status": overall,
        "n_pass": counts[PASS],
        "n_warn": counts[WARN],
        "n_fail": counts[FAIL],
        "n_skip": counts[SKIP],
        "workspace": str(ws),
        "port": port,
        "checks": [c.to_dict() for c in checks],
    }


def exit_code(report: dict[str, Any], strict: bool = False) -> int:
    """0 = no failures (warnings allowed unless strict), 1 = at least one FAIL (or WARN when strict)."""
    if report["n_fail"]:
        return 1
    if strict and report["n_warn"]:
        return 1
    return 0
