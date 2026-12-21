"""Atomic, cross-process-safe store for user-owned reference track packs.

Reference packs are strictly named pointers to local folders of the user's own reference audio files
(zero invented genre curves or target profiles). Persisted in `~/.dropcheck/ref_packs.json` by
default, or overridden via `DROPCHECK_REF_PACKS_PATH` or an explicit `store_path`.

Read-only inspection (`inspect_ref_packs_readonly`, `list_ref_packs`, `resolve_ref_pack`) never
creates directories, lockfiles, or JSON files, and never mutates or quarantines corrupt/newer files.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Iterator
import uuid

from dropcheck.core.pipeline import AUDIO_EXTS

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX platforms
    msvcrt = None  # type: ignore[assignment]

REF_PACKS_VERSION = 1
DEFAULT_REF_PACKS_PATH = Path.home() / ".dropcheck" / "ref_packs.json"
REF_PACKS_PATH_ENV = "DROPCHECK_REF_PACKS_PATH"
DEFAULT_LOCK_TIMEOUT_S = 30.0

_SAFE_PACK_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_WIN_LOCK_ERRNOS = frozenset({
    errno.EACCES,
    errno.EDEADLK,
    errno.EAGAIN,
    getattr(errno, "EWOULDBLOCK", errno.EAGAIN),
})
_WIN_LOCK_WINERRORS = frozenset({32, 33})  # ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.RLock] = {}
_LOCK_DEPTH = threading.local()


class RefPackError(RuntimeError):
    """Base error for reference pack store operations."""


class InvalidRefPackNameError(RefPackError, ValueError):
    """Raised when a reference pack name is empty or contains disallowed characters."""


class InvalidRefPackFolderError(RefPackError, ValueError):
    """Raised when a reference folder is missing, not a directory, unreadable, or has no audio files."""


class RefPackExistsError(RefPackError):
    """Raised when adding a reference pack name that already exists without `overwrite=True`."""


class RefPackNotFoundError(RefPackError):
    """Raised when a requested reference pack name does not exist in the store."""


class CorruptRefPacksError(RefPackError):
    """Raised when `ref_packs.json` is unreadable, invalid JSON, or fails schema validation."""


class IncompatibleRefPacksVersionError(RefPackError):
    """Raised when `ref_packs.json` uses a newer schema version than this dropcheck build supports."""

    def __init__(self, message: str, *, found_version: int | None = None) -> None:
        super().__init__(message)
        self.found_version = found_version


def _is_windows() -> bool:
    return os.name == "nt"


def _is_windows_lock_contention(exc: BaseException) -> bool:
    """Return True only for lock-contention errors, never for disk-full / bad-fd / fatal I/O errors."""
    winerr = getattr(exc, "winerror", None)
    if winerr is not None:
        return winerr in _WIN_LOCK_WINERRORS
    if isinstance(exc, OSError) and exc.errno is not None:
        return exc.errno in _WIN_LOCK_ERRNOS
    return False


def _get_thread_lock(lock_file: Path) -> threading.RLock:
    key = lock_file.expanduser().resolve(strict=False)
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[key] = lock
        return lock


def _lock_depth_map() -> dict[Path, int]:
    depths = getattr(_LOCK_DEPTH, "depths", None)
    if depths is None:
        depths = {}
        _LOCK_DEPTH.depths = depths
    return depths


def resolve_store_path(store_path: Path | str | None = None) -> Path:
    """Resolve `ref_packs.json` path from explicit argument, `DROPCHECK_REF_PACKS_PATH`, or default."""
    if store_path is not None:
        return Path(store_path).expanduser()
    env_val = os.environ.get(REF_PACKS_PATH_ENV)
    if env_val is not None and env_val.strip():
        return Path(env_val.strip()).expanduser()
    return DEFAULT_REF_PACKS_PATH


def is_safe_pack_name(name: Any) -> bool:
    """Return True if `name` is a non-empty pack identifier matching the safe allowlist."""
    if not isinstance(name, str) or not _SAFE_PACK_NAME_RE.fullmatch(name):
        return False
    if ".." in name or name.endswith("."):
        return False
    return True


def is_incompatible_ref_packs_version(raw: Any) -> int | None:
    """If `raw` is a store dict with `version > REF_PACKS_VERSION`, return that version; else None."""
    if not isinstance(raw, dict):
        return None
    version = raw.get("version")
    if isinstance(version, int) and not isinstance(version, bool) and version > REF_PACKS_VERSION:
        return version
    return None


def validate_ref_packs_payload(raw: Any) -> str | None:
    """Validate parsed `ref_packs.json` structure. Returns an error message string, or None if valid."""
    if not isinstance(raw, dict):
        return f"expected a JSON object, found {type(raw).__name__}"
    version = raw.get("version")
    if isinstance(version, bool) or version != REF_PACKS_VERSION:
        return f"unsupported or missing ref_packs version {version!r} (expected {REF_PACKS_VERSION})"
    packs = raw.get("packs")
    if not isinstance(packs, dict):
        return f"expected 'packs' to be an object, found {type(packs).__name__}"
    for name, meta in packs.items():
        if not is_safe_pack_name(name):
            return f"invalid pack name: {name!r}"
        if not isinstance(meta, dict):
            return f"pack {name!r} entry is not a JSON object"
        path_val = meta.get("path")
        if not isinstance(path_val, str) or not path_val.strip():
            return f"pack {name!r} has missing or invalid 'path'"
        created_at = meta.get("created_at")
        if created_at is not None and not isinstance(created_at, str):
            return f"pack {name!r} has invalid 'created_at'"
        notes = meta.get("notes")
        if notes is not None and not isinstance(notes, str):
            return f"pack {name!r} has invalid 'notes'"
    return None


def list_pack_audio_files(folder: Path | str) -> list[Path]:
    """Return sorted supported top-level audio files in `folder` (matching pipeline `_list_audio_files`)."""
    p = Path(folder)
    out: list[Path] = []
    for item in sorted(p.iterdir()):
        if item.is_file() and not item.name.startswith(".") and item.suffix.lower() in AUDIO_EXTS:
            out.append(item)
    return out


def inspect_pack_folder(path_str: str) -> dict[str, Any]:
    """Inspect a stored reference folder path read-only and report live availability & audio count."""
    try:
        folder = Path(path_str).expanduser()
        if folder.is_symlink() and not folder.exists():
            return {
                "exists": False,
                "is_dir": False,
                "audio_count": 0,
                "status": "missing",
                "ok": False,
                "warning": "Reference folder is a dangling symlink (target does not exist)",
            }
        if not folder.exists():
            return {
                "exists": False,
                "is_dir": False,
                "audio_count": 0,
                "status": "missing",
                "ok": False,
                "warning": "Reference folder does not exist on disk",
            }
        if not folder.is_dir():
            return {
                "exists": True,
                "is_dir": False,
                "audio_count": 0,
                "status": "not_a_dir",
                "ok": False,
                "warning": "Reference path is not a directory",
            }
        audio_files = list_pack_audio_files(folder)
    except OSError as exc:
        return {
            "exists": True,
            "is_dir": True,
            "audio_count": 0,
            "status": "unreadable",
            "ok": False,
            "warning": f"Reference folder cannot be read: {exc}",
        }

    if not audio_files:
        return {
            "exists": True,
            "is_dir": True,
            "audio_count": 0,
            "status": "empty",
            "ok": False,
            "warning": "Reference folder contains 0 supported audio files",
        }
    return {
        "exists": True,
        "is_dir": True,
        "audio_count": len(audio_files),
        "status": "ok",
        "ok": True,
        "warning": None,
    }


def _acquire_windows_lock(lf: Any, lock_file: Path, timeout_s: float) -> None:
    if msvcrt is None:
        raise RuntimeError("Cross-process Windows ref_packs locking unavailable (msvcrt missing)")
    deadline = time.monotonic() + max(0.05, float(timeout_s))
    delay = 0.005
    while True:
        try:
            lf.seek(0, os.SEEK_END)
            if lf.tell() == 0:
                lf.write(b"\0")
                lf.flush()
            lf.seek(0)
            msvcrt.locking(lf.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError as exc:
            if not _is_windows_lock_contention(exc):
                raise
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for ref_packs lock {lock_file} after {timeout_s:.1f}s"
                ) from exc
            time.sleep(delay)
            delay = min(delay * 1.5, 0.05)


def _release_windows_lock(lf: Any) -> None:
    if msvcrt is None:
        return
    lf.seek(0)
    msvcrt.locking(lf.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def _locked_store(target: Path, *, lock_timeout_s: float = DEFAULT_LOCK_TIMEOUT_S) -> Iterator[None]:
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_file = target.parent / f".{target.name}.lock"
    key = lock_file.expanduser().resolve(strict=False)
    tlock = _get_thread_lock(lock_file)
    depths = _lock_depth_map()
    with tlock:
        depth = depths.get(key, 0)
        if depth > 0:
            depths[key] = depth + 1
            try:
                yield
            finally:
                depths[key] = depth
            return

        with lock_file.open("a+b") as lf:
            if _is_windows():
                _acquire_windows_lock(lf, lock_file, lock_timeout_s)
                depths[key] = 1
                try:
                    yield
                finally:
                    depths.pop(key, None)
                    _release_windows_lock(lf)
            else:
                if fcntl is None:
                    raise RuntimeError("Cross-process POSIX ref_packs locking unavailable (fcntl missing)")
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                depths[key] = 1
                try:
                    yield
                finally:
                    depths.pop(key, None)
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f"{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.tmp"
    tmp = target.parent / tmp_name
    ordered_payload = {
        "version": payload["version"],
        "packs": {k: payload["packs"][k] for k in sorted(payload["packs"])},
    }
    text = json.dumps(ordered_payload, indent=2) + "\n"
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _empty_payload() -> dict[str, Any]:
    return {"version": REF_PACKS_VERSION, "packs": {}}


def _read_store_payload(target: Path) -> dict[str, Any] | None:
    """Read and validate `target` read-only. Returns `None` if absent; raises explicit errors if invalid."""
    try:
        exists_or_link = target.exists() or target.is_symlink()
    except OSError as exc:
        raise CorruptRefPacksError(f"Cannot inspect ref_packs store {target}: {exc}") from exc

    if not exists_or_link:
        return None

    if target.is_symlink() and not target.exists():
        raise CorruptRefPacksError(f"Ref packs store {target} is a dangling symlink (target does not exist)")
    if not target.is_file():
        raise CorruptRefPacksError(f"Ref packs store {target} is not a regular file")

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CorruptRefPacksError(f"Ref packs store {target} is corrupt JSON: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise CorruptRefPacksError(f"Ref packs store {target} is not valid UTF-8 text: {exc}") from exc
    except OSError as exc:
        raise CorruptRefPacksError(f"Ref packs store {target} is unreadable: {exc}") from exc

    newer_ver = is_incompatible_ref_packs_version(raw)
    if newer_ver is not None:
        raise IncompatibleRefPacksVersionError(
            f"Ref packs store {target} uses schema version {newer_ver}, which is newer than "
            f"supported version {REF_PACKS_VERSION}. Upgrade dropcheck to read or edit it (file left untouched).",
            found_version=newer_ver,
        )

    err = validate_ref_packs_payload(raw)
    if err is not None:
        raise CorruptRefPacksError(f"Ref packs store {target} is corrupt: {err}")

    return raw


def _build_pack_summary(name: str, meta: dict[str, Any]) -> dict[str, Any]:
    live = inspect_pack_folder(meta["path"])
    return {
        "name": name,
        "path": meta["path"],
        "created_at": meta.get("created_at"),
        "notes": meta.get("notes"),
        "exists": live["exists"],
        "is_dir": live["is_dir"],
        "audio_count": live["audio_count"],
        "status": live["status"],
        "ok": live["ok"],
        "warning": live["warning"],
    }


def add_ref_pack(
    name: str,
    folder: Path | str,
    *,
    overwrite: bool = False,
    notes: str | None = None,
    store_path: Path | str | None = None,
    lock_timeout_s: float = DEFAULT_LOCK_TIMEOUT_S,
) -> dict[str, Any]:
    """Register a named local folder of user-owned reference audio files."""
    if not is_safe_pack_name(name):
        raise InvalidRefPackNameError(
            f"Invalid reference pack name {name!r}: use 1-64 characters from [A-Za-z0-9._-], "
            "starting with a letter or digit, with no '..' or trailing '.'."
        )
    if notes is not None and not isinstance(notes, str):
        raise ValueError(f"notes must be a string or None, got {type(notes).__name__}")

    if not isinstance(folder, (str, Path)):
        raise InvalidRefPackFolderError(
            f"Reference folder must be a path string or Path, got {type(folder).__name__}"
        )
    if isinstance(folder, str):
        raw_folder = folder.strip()
        if not raw_folder:
            raise InvalidRefPackFolderError("Reference folder path must not be empty")
        folder_p = Path(raw_folder).expanduser()
    else:
        folder_p = folder.expanduser()
    if folder_p.is_symlink() and not folder_p.exists():
        raise InvalidRefPackFolderError(f"Reference folder is a dangling symlink: {folder_p}")
    if not folder_p.exists():
        raise InvalidRefPackFolderError(f"Reference folder does not exist: {folder_p}")
    if not folder_p.is_dir():
        raise InvalidRefPackFolderError(f"Reference path is not a directory: {folder_p}")

    try:
        resolved_folder = folder_p.resolve()
        audio_files = list_pack_audio_files(resolved_folder)
    except OSError as exc:
        raise InvalidRefPackFolderError(f"Reference folder cannot be read ({folder_p}): {exc}") from exc

    if not audio_files:
        exts = ", ".join(sorted(AUDIO_EXTS))
        raise InvalidRefPackFolderError(
            f"Reference folder contains 0 supported audio files ({exts}): {resolved_folder}"
        )

    target = resolve_store_path(store_path)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    record = {
        "path": str(resolved_folder),
        "created_at": now_iso,
        "notes": notes,
    }

    with _locked_store(target, lock_timeout_s=lock_timeout_s):
        payload = _read_store_payload(target)
        if payload is None:
            payload = _empty_payload()
        packs = dict(payload["packs"])
        if name in packs and not overwrite:
            raise RefPackExistsError(
                f"Reference pack '{name}' already exists (path: {packs[name]['path']}). "
                "Use overwrite=True / --overwrite to replace it."
            )
        packs[name] = record
        _atomic_write_json(target, {"version": REF_PACKS_VERSION, "packs": packs})

    return {
        "name": name,
        "path": str(resolved_folder),
        "created_at": now_iso,
        "notes": notes,
        "exists": True,
        "is_dir": True,
        "audio_count": len(audio_files),
        "status": "ok",
        "ok": True,
        "warning": None,
    }


def list_ref_packs(*, store_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return sorted reference pack records with live folder availability & audio count metadata.

    Read-only: never creates directories, lockfiles, or `ref_packs.json`.
    Raises `CorruptRefPacksError` or `IncompatibleRefPacksVersionError` on invalid files.
    """
    target = resolve_store_path(store_path)
    payload = _read_store_payload(target)
    if payload is None:
        return []
    packs = payload["packs"]
    return [_build_pack_summary(name, packs[name]) for name in sorted(packs)]


def remove_ref_pack(
    name: str,
    *,
    store_path: Path | str | None = None,
    lock_timeout_s: float = DEFAULT_LOCK_TIMEOUT_S,
) -> dict[str, Any]:
    """Remove a reference pack by name. Raises `RefPackNotFoundError` if missing."""
    target = resolve_store_path(store_path)
    try:
        exists_or_link = target.exists() or target.is_symlink()
    except OSError as exc:
        raise CorruptRefPacksError(f"Cannot inspect ref_packs store {target}: {exc}") from exc

    if not exists_or_link:
        raise RefPackNotFoundError(f"Reference pack '{name}' not found (no ref_packs.json at {target})")

    with _locked_store(target, lock_timeout_s=lock_timeout_s):
        payload = _read_store_payload(target)
        if payload is None or name not in payload["packs"]:
            raise RefPackNotFoundError(f"Reference pack '{name}' not found")
        packs = dict(payload["packs"])
        removed = packs.pop(name)
        _atomic_write_json(target, {"version": REF_PACKS_VERSION, "packs": packs})

    return {"name": name, **removed}


def resolve_ref_pack_files(
    name: str,
    *,
    store_path: Path | str | None = None,
) -> tuple[Path, list[Path]]:
    """Resolve a named reference pack into `(folder_path, audio_files)`.

    Read-only; raises explicit errors if the pack is unknown, folder is missing/unreadable, or
    contains 0 supported audio files (zero silent fallbacks).
    """
    target = resolve_store_path(store_path)
    payload = _read_store_payload(target)
    if payload is None or name not in payload["packs"]:
        raise RefPackNotFoundError(f"Reference pack '{name}' not found")

    raw_path = payload["packs"][name]["path"]
    folder = Path(raw_path).expanduser()
    if folder.is_symlink() and not folder.exists():
        raise InvalidRefPackFolderError(
            f"Reference pack '{name}' folder is a dangling symlink: {folder}"
        )
    if not folder.exists():
        raise InvalidRefPackFolderError(
            f"Reference pack '{name}' folder is missing on disk: {folder}"
        )
    if not folder.is_dir():
        raise InvalidRefPackFolderError(
            f"Reference pack '{name}' path is not a directory: {folder}"
        )
    try:
        resolved = folder.resolve()
        audio_files = list_pack_audio_files(resolved)
    except OSError as exc:
        raise InvalidRefPackFolderError(
            f"Reference pack '{name}' folder cannot be read ({folder}): {exc}"
        ) from exc

    if not audio_files:
        exts = ", ".join(sorted(AUDIO_EXTS))
        raise InvalidRefPackFolderError(
            f"Reference pack '{name}' folder contains 0 supported audio files ({exts}): {resolved}"
        )
    return resolved, audio_files


def resolve_ref_pack(name: str, *, store_path: Path | str | None = None) -> Path:
    """Resolve a named reference pack to its validated local folder `Path`."""
    folder, _audio_files = resolve_ref_pack_files(name, store_path=store_path)
    return folder


def inspect_ref_packs_readonly(*, store_path: Path | str | None = None) -> dict[str, Any]:
    """Strictly read-only inspection of `ref_packs.json` for `dropcheck doctor`.

    Never creates parent directories, lockfiles, or JSON files, and never modifies or quarantines
    corrupt or newer-version files.
    """
    target = resolve_store_path(store_path)
    base: dict[str, Any] = {
        "path": str(target),
        "supported_version": REF_PACKS_VERSION,
        "version": None,
        "pack_count": 0,
        "packs": [],
        "broken_packs": [],
        "error": None,
    }
    try:
        payload = _read_store_payload(target)
    except IncompatibleRefPacksVersionError as exc:
        return {
            **base,
            "state": "incompatible_version",
            "version": exc.found_version,
            "error": str(exc),
        }
    except CorruptRefPacksError as exc:
        return {
            **base,
            "state": "corrupt",
            "error": str(exc),
        }

    if payload is None:
        return {**base, "state": "absent"}

    packs = [_build_pack_summary(name, payload["packs"][name]) for name in sorted(payload["packs"])]
    broken = [p for p in packs if not p["ok"]]
    return {
        **base,
        "state": "warn" if broken else "ok",
        "version": REF_PACKS_VERSION,
        "pack_count": len(packs),
        "packs": packs,
        "broken_packs": broken,
        "error": None,
    }
