"""Atomic, cross-process-safe indexed workspace snapshot store shared by CLI, Watcher, and Web Studio."""

from __future__ import annotations

from contextlib import contextmanager
import errno
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Iterator
import uuid

from dropcheck.core.beatgrid import bars_length_samples, estimate_bpm
from dropcheck.core.blind_ab import _slice_clip_with_preroll
from dropcheck.core.cancel import JobCancelledError
from dropcheck.core.diff import diff_audits
from dropcheck.core.io import DEFAULT_SR, load_audio, write_pcm24_wav

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX platforms
    msvcrt = None  # type: ignore[assignment]

DEFAULT_WORKSPACE_DIR = Path.home() / ".dropcheck" / "studio_workspace"
DEFAULT_MAX_SNAPSHOTS = 200
MAX_SNAPSHOTS_ENV = "DROPCHECK_MAX_SNAPSHOTS"
DEFAULT_CACHED_CLIP_BARS = 8
INDEX_VERSION = 2
_UNSET = object()

_SAFE_SNAP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SNAP_SEQ_RE = re.compile(r"^snap_(\d+)(?:_|$)")
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_WIN_LOCK_ERRNOS = frozenset({
    errno.EACCES,
    errno.EDEADLK,
    errno.EAGAIN,
    getattr(errno, "EWOULDBLOCK", errno.EAGAIN),
})
_WIN_LOCK_WINERRORS = frozenset({32, 33})  # ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION


class CorruptWorkspaceError(RuntimeError):
    """Raised when workspace index/snapshots metadata is corrupt (corrupt file is quarantined when possible)."""


class IncompatibleWorkspaceVersionError(RuntimeError):
    """Raised when `index.json` has a newer schema version than this dropcheck build supports (never quarantined)."""


def sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf/-Inf floats with None so JSON serialization never fails."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [sanitize_json(v) for v in obj]
    return obj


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


def is_safe_snap_id(snap_id: Any) -> bool:
    """Return True if `snap_id` matches the strict cross-platform filename allowlist."""
    if not isinstance(snap_id, str) or not _SAFE_SNAP_ID_RE.fullmatch(snap_id):
        return False
    if ".." in snap_id or snap_id.endswith("."):
        return False
    stem = snap_id.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        return False
    return True


def is_incompatible_index_version(raw: Any) -> int | None:
    """If `raw` is an index dict with `version > INDEX_VERSION`, return that version; else None."""
    if not isinstance(raw, dict):
        return None
    version = raw.get("version")
    if isinstance(version, int) and not isinstance(version, bool) and version > INDEX_VERSION:
        return version
    return None


def validate_index_payload(raw: Any) -> str | None:
    """Validate parsed `index.json` structure. Returns an error message string, or None if valid."""
    if not isinstance(raw, dict):
        return f"expected a JSON object, found {type(raw).__name__}"
    version = raw.get("version")
    if isinstance(version, bool) or version != INDEX_VERSION:
        return f"unsupported or missing index version {version!r} (expected {INDEX_VERSION})"
    order = raw.get("order")
    if not isinstance(order, list):
        return f"expected 'order' to be a list, found {type(order).__name__}"
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        return f"expected 'entries' to be an object, found {type(entries).__name__}"
    seen: set[str] = set()
    for sid in order:
        if not is_safe_snap_id(sid):
            return f"invalid snapshot id in order: {sid!r}"
        if sid in seen:
            return f"duplicate snapshot id in order: {sid!r}"
        seen.add(sid)
    for sid, meta in entries.items():
        if not is_safe_snap_id(sid):
            return f"invalid snapshot id in entries: {sid!r}"
        if not isinstance(meta, dict):
            return f"entry {sid!r} is not a JSON object"
        if meta.get("id") != sid:
            return f"entry {sid!r} has missing or mismatched 'id' ({meta.get('id')!r})"
    if seen != set(entries.keys()):
        return "'order' and 'entries' snapshot id sets do not match"
    next_seq = raw.get("next_seq")
    if next_seq is not None and (isinstance(next_seq, bool) or not isinstance(next_seq, int) or next_seq < 1):
        return f"invalid 'next_seq': {next_seq!r}"
    return None


def validate_legacy_payload(raw: Any) -> str | None:
    """Validate parsed legacy `snapshots.json` structure. Returns an error message string, or None if valid."""
    if not isinstance(raw, dict):
        return f"expected a JSON object, found {type(raw).__name__}"
    for sid, entry in raw.items():
        if not is_safe_snap_id(sid):
            return f"invalid snapshot id: {sid!r}"
        if not isinstance(entry, dict):
            return f"snapshot {sid!r} is not a JSON object"
    return None


def _resolve_max_snapshots(max_snapshots: Any) -> int | None:
    if max_snapshots is not _UNSET:
        if max_snapshots is None:
            return None
        if isinstance(max_snapshots, bool) or not isinstance(max_snapshots, int) or max_snapshots < 1:
            raise ValueError(f"max_snapshots must be a positive integer or None, got {max_snapshots!r}")
        return max_snapshots

    raw_env = os.environ.get(MAX_SNAPSHOTS_ENV)
    if raw_env is None or not raw_env.strip():
        return DEFAULT_MAX_SNAPSHOTS
    token = raw_env.strip()
    if token.lower() in ("none", "unlimited"):
        return None
    try:
        val = int(token)
    except ValueError as exc:
        raise ValueError(
            f"{MAX_SNAPSHOTS_ENV} must be a positive integer or 'none', got {raw_env!r}"
        ) from exc
    if val < 1:
        raise ValueError(f"{MAX_SNAPSHOTS_ENV} must be >= 1 or 'none', got {raw_env!r}")
    return val


def _live_audio_path(raw: str | None) -> Path | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        p = Path(raw).expanduser()
        return p.resolve() if p.is_file() else None
    except (OSError, ValueError, RuntimeError):
        return None


def _resolve_cached_clip_path(
    entry: dict,
    workspace_root: Path | str | None = None,
) -> Path | None:
    """Resolve a snapshot's cached clip WAV strictly confined to `<workspace>/clips/` when root is known."""
    raw = entry.get("cached_clip_path")
    if not raw or not isinstance(raw, str):
        return None
    try:
        p_raw = Path(raw).expanduser()
    except (OSError, ValueError, RuntimeError):
        return None

    if workspace_root is not None:
        try:
            ws_root = Path(workspace_root).expanduser()
            clips_dir = ws_root / "clips"
            if not clips_dir.is_dir():
                return None
            clips_root = clips_dir.resolve()
        except (OSError, ValueError, RuntimeError):
            return None

        candidates: list[Path] = []
        if p_raw.is_absolute():
            candidates.append(p_raw)
            # Portability fallback if a workspace containing legacy absolute paths was moved
            sid = entry.get("id")
            if is_safe_snap_id(sid):
                candidates.append(clips_root / f"{sid}.wav")
        else:
            candidates.append(ws_root / p_raw)

        for cand in candidates:
            try:
                resolved = cand.resolve()
                if resolved.parent != clips_root:
                    continue
                if resolved.is_file():
                    return resolved
            except (OSError, ValueError, RuntimeError):
                continue
        return None

    # Standalone call without workspace_root: only accept an explicit absolute path on disk
    if p_raw.is_absolute():
        return _live_audio_path(raw)
    return None


def is_master_stale(entry: dict) -> bool:
    """Return True if a snapshot's `master_path` was modified (`mtime_ns` or `size`) or deleted since capture."""
    raw_master = entry.get("master_path")
    if not raw_master or not isinstance(raw_master, str):
        return False
    try:
        p = Path(raw_master).expanduser()
        if not p.is_file():
            return True
        st = p.stat()
    except (OSError, ValueError, RuntimeError):
        return True
    rec_mtime = entry.get("master_mtime_ns")
    rec_size = entry.get("master_size")
    if rec_mtime is not None and st.st_mtime_ns != rec_mtime:
        return True
    if rec_size is not None and st.st_size != rec_size:
        return True
    return False


def resolve_ab_audio(
    entry: dict,
    *,
    workspace_root: Path | str | None = None,
    superseded_master: bool = False,
) -> tuple[Path | None, str | None]:
    """Resolve the Blind A/B audio file for a snapshot.

    Prefers the snapshot's own cached active-drop WAV clip (`"cached_clip"`). Falls back to
    `live_master` ONLY when no cached clip exists AND the master file is NOT stale AND has not
    been superseded by a newer snapshot sharing the same `master_path` (preventing v2-vs-v2
    duplicate playback!).
    """
    clip_p = _resolve_cached_clip_path(entry, workspace_root=workspace_root)
    if clip_p is not None:
        return clip_p, "cached_clip"
    if superseded_master or is_master_stale(entry):
        return None, None
    master_p = _live_audio_path(entry.get("master_path"))
    if master_p is not None:
        return master_p, "live_master"
    return None, None


def _compute_superseded_ids(order: list[str], entries: dict[str, dict]) -> set[str]:
    """Return snapshot IDs whose `master_path` is also referenced by at least one newer snapshot."""
    superseded: set[str] = set()
    seen_newer: set[Path] = set()
    for sid in reversed(order):
        meta = entries.get(sid)
        if not isinstance(meta, dict):
            continue
        raw_m = meta.get("master_path")
        if not raw_m or not isinstance(raw_m, str):
            continue
        try:
            mp = Path(raw_m).expanduser().resolve()
        except (OSError, ValueError, RuntimeError):
            continue
        if mp in seen_newer:
            superseded.add(sid)
        else:
            seen_newer.add(mp)
    return superseded


def _extract_diff_summary(entry: dict) -> dict | None:
    diff = entry.get("diff_vs_prev")
    if isinstance(diff, dict):
        return {
            "n_improved": int(diff.get("n_improved", 0)),
            "n_regressed": int(diff.get("n_regressed", 0)),
            "has_regressions": bool(diff.get("has_regressions", False)),
        }
    pre = entry.get("diff_summary")
    if isinstance(pre, dict):
        return {
            "n_improved": int(pre.get("n_improved", 0)),
            "n_regressed": int(pre.get("n_regressed", 0)),
            "has_regressions": bool(pre.get("has_regressions", False)),
        }
    return None


def _build_index_entry(entry: dict) -> dict:
    """Build lightweight index metadata stored inside `<workspace>/index.json`."""
    rep = entry.get("report")
    if isinstance(rep, dict):
        ebu = rep.get("master_ebur128") or {}
        ph = rep.get("phase") or {}
        gr = rep.get("limiter_gr") or {}
        bpm = rep.get("bpm")
        lufs = ebu.get("lufs")
        true_peak_db = ebu.get("true_peak_db")
        handoff_deg = ph.get("handoff_phase_deg")
        peak_gr_db = gr.get("peak_gr_db")
    else:
        bpm = entry.get("bpm")
        lufs = entry.get("lufs")
        true_peak_db = entry.get("true_peak_db")
        handoff_deg = entry.get("handoff_deg")
        peak_gr_db = entry.get("peak_gr_db")

    snap_id = entry["id"]
    return {
        "id": snap_id,
        "label": entry.get("label", snap_id),
        "created_at": entry.get("created_at"),
        "source": entry.get("source", "ui"),
        "bpm": bpm,
        "lufs": lufs,
        "true_peak_db": true_peak_db,
        "handoff_deg": handoff_deg,
        "peak_gr_db": peak_gr_db,
        "prev_snapshot_id": entry.get("prev_snapshot_id"),
        "prev_label": entry.get("prev_label"),
        "prev_diff_error": entry.get("prev_diff_error"),
        "diff_summary": _extract_diff_summary(entry),
        "master_path": entry.get("master_path"),
        "master_mtime_ns": entry.get("master_mtime_ns"),
        "master_size": entry.get("master_size"),
        "stems_dir": entry.get("stems_dir"),
        "cached_clip_path": entry.get("cached_clip_path"),
        "cached_clip_bars": entry.get("cached_clip_bars"),
        "cached_clip_bpm": entry.get("cached_clip_bpm"),
        "cached_clip_bpm_source": entry.get("cached_clip_bpm_source"),
        "cached_clip_dur_s": entry.get("cached_clip_dur_s"),
        "cached_clip_full_source": entry.get("cached_clip_full_source"),
        "cached_clip_error": entry.get("cached_clip_error"),
        "snapshot_file": f"snapshots/{snap_id}.json",
    }


def snapshot_summary(
    entry: dict,
    *,
    workspace_root: Path | str | None = None,
    superseded_master: bool = False,
) -> dict:
    """Build lightweight metadata summary for snapshot lists and SSE workspace events.

    Accepts either a full snapshot record or an `index.json` metadata entry and dynamically
    evaluates live staleness (`master_stale`) and Blind A/B audio availability (`ab_eligible`,
    `ab_source`).
    """
    rep = entry.get("report")
    if isinstance(rep, dict):
        ebu = rep.get("master_ebur128") or {}
        ph = rep.get("phase") or {}
        gr = rep.get("limiter_gr") or {}
        bpm = rep.get("bpm")
        lufs = ebu.get("lufs")
        true_peak_db = ebu.get("true_peak_db")
        handoff_deg = ph.get("handoff_phase_deg")
        peak_gr_db = gr.get("peak_gr_db")
    else:
        bpm = entry.get("bpm")
        lufs = entry.get("lufs")
        true_peak_db = entry.get("true_peak_db")
        handoff_deg = entry.get("handoff_deg")
        peak_gr_db = entry.get("peak_gr_db")

    ab_path, ab_source = resolve_ab_audio(
        entry,
        workspace_root=workspace_root,
        superseded_master=superseded_master,
    )
    stale = is_master_stale(entry) or (
        superseded_master and entry.get("master_mtime_ns") is None and entry.get("master_size") is None
    )
    return {
        "id": entry["id"],
        "label": entry.get("label", entry["id"]),
        "created_at": entry.get("created_at"),
        "source": entry.get("source", "ui"),
        "bpm": bpm,
        "lufs": lufs,
        "true_peak_db": true_peak_db,
        "handoff_deg": handoff_deg,
        "peak_gr_db": peak_gr_db,
        "ab_eligible": ab_path is not None,
        "ab_source": ab_source,
        "master_stale": stale,
        "has_cached_clip": ab_source == "cached_clip",
        "cached_clip_bars": entry.get("cached_clip_bars"),
        "cached_clip_bpm": entry.get("cached_clip_bpm"),
        "cached_clip_bpm_source": entry.get("cached_clip_bpm_source"),
        "cached_clip_dur_s": entry.get("cached_clip_dur_s"),
        "cached_clip_error": entry.get("cached_clip_error"),
        "prev_snapshot_id": entry.get("prev_snapshot_id"),
        "prev_label": entry.get("prev_label"),
        "prev_diff_error": entry.get("prev_diff_error"),
        "diff_summary": _extract_diff_summary(entry),
    }


def _atomic_write_json(target: Path, payload: Any) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f"{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.tmp"
    tmp = target.parent / tmp_name
    text = json.dumps(sanitize_json(payload), indent=2) + "\n"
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


def _prepare_cached_clip_temp(
    master_path: Path,
    clips_dir: Path,
    *,
    report: dict,
    clip_bars: int = DEFAULT_CACHED_CLIP_BARS,
    sr: int = DEFAULT_SR,
) -> tuple[Path | None, float | None, float | None, str | None, float | None, bool | None, int | None, int | None, str | None]:
    """Slice an active-drop WAV clip from `master_path` into a temp file inside `clips_dir`.

    Stats `master_path` BOTH before and after decoding to catch mid-decode TOCTOU overwrites.
    Returns `(tmp_clip_path, actual_bars, confident_bpm, bpm_source, dur_s, full_source, mtime_ns, size, error_str)`.
    Re-raises `JobCancelledError` so Studio job cancellation is never swallowed.
    Never silently swallows errors or fabricates a confident BPM when `bpm_confident` is False.
    """
    clips_dir.mkdir(parents=True, exist_ok=True)
    tmp_clip = clips_dir / f".clip.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.wav.tmp"
    st_before_mtime: int | None = None
    st_before_size: int | None = None
    try:
        st_before = master_path.stat()
        st_before_mtime = st_before.st_mtime_ns
        st_before_size = st_before.st_size

        raw = load_audio(master_path, sr=sr)
        st_after = master_path.stat()
        if (st_after.st_mtime_ns, st_after.st_size) != (st_before_mtime, st_before_size):
            raise RuntimeError("Master audio file changed on disk while caching active-drop clip (TOCTOU)")
        if len(raw) == 0:
            raise ValueError("Master audio decoded to 0 samples")

        bpm_confident = report.get("bpm_confident")
        rep_bpm = report.get("bpm")
        has_valid_rep_bpm = (
            isinstance(rep_bpm, (int, float))
            and not isinstance(rep_bpm, bool)
            and math.isfinite(rep_bpm)
            and rep_bpm > 0
        )

        recorded_bpm: float | None
        bpm_source: str
        if bpm_confident is False:
            # Never store a fabricated BPM when audit flagged tempo as unconfident
            est = estimate_bpm(raw, sr=sr)
            if est is not None and math.isfinite(est) and est > 0:
                slice_bpm = float(est)
                bpm_source = "estimated"
            else:
                slice_bpm = 132.0
                bpm_source = "default_132"
            recorded_bpm = None
        elif has_valid_rep_bpm:
            slice_bpm = float(rep_bpm)
            recorded_bpm = round(slice_bpm, 2)
            bpm_source = "report"
        else:
            est = estimate_bpm(raw, sr=sr)
            if est is not None and math.isfinite(est) and est > 0:
                slice_bpm = float(est)
                recorded_bpm = round(slice_bpm, 2)
                bpm_source = "estimated"
            else:
                slice_bpm = 132.0
                recorded_bpm = None
                bpm_source = "default_132"

        clip_audio, _preroll_ms = _slice_clip_with_preroll(raw, bpm=slice_bpm, clip_bars=clip_bars, sr=sr)
        if len(clip_audio) == 0:
            raise ValueError("Active-drop clip slice produced 0 samples")
        write_pcm24_wav(tmp_clip, clip_audio, sr=sr)

        full_source = len(clip_audio) >= len(raw)
        dur_s = round(len(clip_audio) / float(sr), 3)
        one_bar_n = max(1, bars_length_samples(1, bpm=slice_bpm, sr=sr))
        actual_bars = float(clip_bars) if not full_source else round(len(clip_audio) / float(one_bar_n), 2)
        return tmp_clip, actual_bars, recorded_bpm, bpm_source, dur_s, full_source, st_before_mtime, st_before_size, None
    except JobCancelledError:
        if tmp_clip.exists():
            try:
                tmp_clip.unlink()
            except OSError:
                pass
        raise
    except Exception as exc:
        if tmp_clip.exists():
            try:
                tmp_clip.unlink()
            except OSError:
                pass
        return None, None, None, None, None, None, st_before_mtime, st_before_size, f"{type(exc).__name__}: {exc}"


class WorkspaceStore:
    """File-locked atomic indexed snapshot store backed by `<workspace_dir>/index.json` + `snapshots/<id>.json`."""

    def __init__(
        self,
        workspace_dir: Path | str | None = None,
        *,
        max_snapshots: Any = _UNSET,
        lock_timeout_s: float = 30.0,
    ) -> None:
        self.root = (
            Path(workspace_dir).expanduser()
            if workspace_dir is not None
            else DEFAULT_WORKSPACE_DIR
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_snapshots: int | None = _resolve_max_snapshots(max_snapshots)
        self._lock_timeout_s = max(0.05, float(lock_timeout_s))
        self.index_file = self.root / "index.json"
        self.snapshots_dir = self.root / "snapshots"
        self.clips_dir = self.root / "clips"
        self.snap_file = self.root / "snapshots.json"
        self.legacy_backup_file = self.root / "snapshots.legacy.json"
        self.lock_file = self.root / ".snapshots.lock"
        self._thread_lock = threading.RLock()
        self._lock_depth = 0

    def _acquire_windows_lock(self, lf: Any) -> None:
        if msvcrt is None:
            raise RuntimeError("Cross-process Windows workspace locking unavailable (msvcrt missing)")
        deadline = time.monotonic() + self._lock_timeout_s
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
                        f"Timed out waiting for workspace lock {self.lock_file} after {self._lock_timeout_s:.1f}s"
                    ) from exc
                time.sleep(delay)
                delay = min(delay * 1.5, 0.05)

    def _release_windows_lock(self, lf: Any) -> None:
        if msvcrt is None:
            return
        lf.seek(0)
        msvcrt.locking(lf.fileno(), msvcrt.LK_UNLCK, 1)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            if self._lock_depth > 0:
                self._lock_depth += 1
                try:
                    yield
                finally:
                    self._lock_depth -= 1
                return

            with self.lock_file.open("a+b") as lf:
                if _is_windows():
                    self._acquire_windows_lock(lf)
                    self._lock_depth = 1
                    try:
                        yield
                    finally:
                        self._lock_depth = 0
                        self._release_windows_lock(lf)
                else:
                    if fcntl is None:
                        raise RuntimeError("Cross-process POSIX workspace locking unavailable (fcntl missing)")
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                    self._lock_depth = 1
                    try:
                        yield
                    finally:
                        self._lock_depth = 0
                        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def revision(self) -> tuple[int, int]:
        """Cheap disk revision marker `(mtime_ns, size)` for live sync polling/SSE."""
        for path in (self.index_file, self.snap_file):
            try:
                st = path.stat()
                return (st.st_mtime_ns, st.st_size)
            except OSError:
                continue
        return (0, 0)

    def _quarantine_file_unlocked(self, target: Path, prefix: str) -> tuple[Path | None, str | None]:
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup = target.parent / f"{prefix}.corrupt-{ts}-{uuid.uuid4().hex[:4]}.json"
        try:
            os.replace(target, backup)
            return backup, None
        except OSError as exc:
            return None, str(exc)

    def _format_quarantine_error(self, kind: str, detail: str, backup: Path | None, q_err: str | None) -> str:
        if backup is not None:
            return f"Corrupt {kind} quarantined to {backup}: {detail}"
        return f"Corrupt {kind} could not be quarantined ({q_err}): {detail}"

    def _snapshot_path(self, snap_id: str) -> Path:
        if not is_safe_snap_id(snap_id):
            raise CorruptWorkspaceError(f"Unsafe snapshot id: {snap_id!r}")
        return self.snapshots_dir / f"{snap_id}.json"

    def _empty_index(self) -> dict[str, Any]:
        return {
            "version": INDEX_VERSION,
            "next_seq": 1,
            "order": [],
            "entries": {},
        }

    def _migrate_legacy_unlocked(self) -> dict[str, Any]:
        """Atomically migrate legacy `snapshots.json` into `index.json` + `snapshots/<id>.json`."""
        try:
            if not self.snap_file.is_file():
                raise ValueError(f"{self.snap_file} is not a regular file")
            raw = json.loads(self.snap_file.read_text(encoding="utf-8"))
        except Exception as exc:
            backup, q_err = self._quarantine_file_unlocked(self.snap_file, "snapshots")
            raise CorruptWorkspaceError(
                self._format_quarantine_error("workspace file", str(exc), backup, q_err)
            ) from exc

        err = validate_legacy_payload(raw)
        if err is not None:
            backup, q_err = self._quarantine_file_unlocked(self.snap_file, "snapshots")
            raise CorruptWorkspaceError(
                self._format_quarantine_error("workspace file", err, backup, q_err)
            )

        order: list[str] = []
        entries: dict[str, dict] = {}
        if raw:
            self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        max_seq = 0
        for sid, entry in raw.items():
            migrated = dict(entry)
            migrated["id"] = sid
            migrated.setdefault("label", sid)
            _atomic_write_json(self._snapshot_path(sid), migrated)
            order.append(sid)
            entries[sid] = _build_index_entry(migrated)
            m = _SNAP_SEQ_RE.match(sid)
            if m:
                max_seq = max(max_seq, int(m.group(1)))

        index_data = {
            "version": INDEX_VERSION,
            "next_seq": max(len(order), max_seq) + 1,
            "order": order,
            "entries": entries,
        }
        _atomic_write_json(self.index_file, index_data)
        try:
            os.replace(self.snap_file, self.legacy_backup_file)
        except OSError as exc:
            raise OSError(
                f"Migrated workspace to {self.index_file}, but failed to archive legacy "
                f"{self.snap_file} to {self.legacy_backup_file}: {exc}"
            ) from exc
        return index_data

    def _read_index_unlocked(self) -> dict[str, Any]:
        if self.index_file.exists() or self.index_file.is_symlink():
            try:
                if not self.index_file.is_file():
                    raise ValueError(f"{self.index_file} is not a regular file")
                raw = json.loads(self.index_file.read_text(encoding="utf-8"))
            except Exception as exc:
                backup, q_err = self._quarantine_file_unlocked(self.index_file, "index")
                raise CorruptWorkspaceError(
                    self._format_quarantine_error("workspace index", str(exc), backup, q_err)
                ) from exc

            newer_ver = is_incompatible_index_version(raw)
            if newer_ver is not None:
                raise IncompatibleWorkspaceVersionError(
                    f"Workspace index {self.index_file} uses schema version {newer_ver}, which is newer than "
                    f"supported version {INDEX_VERSION}. Upgrade dropcheck to open this workspace (file left untouched)."
                )

            err = validate_index_payload(raw)
            if err is not None:
                backup, q_err = self._quarantine_file_unlocked(self.index_file, "index")
                raise CorruptWorkspaceError(
                    self._format_quarantine_error("workspace index", err, backup, q_err)
                )
            raw.setdefault("next_seq", len(raw["order"]) + 1)
            return raw

        if self.snap_file.exists() or self.snap_file.is_symlink():
            return self._migrate_legacy_unlocked()

        return self._empty_index()

    def _read_snapshot_file_unlocked(self, snap_id: str) -> dict:
        p = self._snapshot_path(snap_id)
        if not (p.exists() or p.is_symlink()):
            raise CorruptWorkspaceError(f"Snapshot file missing for '{snap_id}': {p}")
        if not p.is_file():
            raise CorruptWorkspaceError(f"Snapshot path is not a regular file for '{snap_id}': {p}")
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CorruptWorkspaceError(f"Corrupt snapshot file for '{snap_id}' ({p}): {exc}") from exc
        if not isinstance(raw, dict):
            raise CorruptWorkspaceError(
                f"Corrupt snapshot file for '{snap_id}' ({p}): expected JSON object, found {type(raw).__name__}"
            )
        return raw

    def _safe_unlink_clip_unlocked(self, snap_id: str, cached_clip_path: str | None = None) -> None:
        if not self.clips_dir.exists():
            return
        try:
            clips_root = self.clips_dir.resolve()
        except OSError:
            return
        candidates: list[Path] = [self.clips_dir / f"{snap_id}.wav"]
        if cached_clip_path and isinstance(cached_clip_path, str):
            try:
                p = Path(cached_clip_path).expanduser()
                candidates.append(p if p.is_absolute() else (self.root / p))
            except (OSError, ValueError, RuntimeError):
                pass
        seen: set[Path] = set()
        for cand in candidates:
            try:
                resolved = cand.resolve()
            except (OSError, ValueError, RuntimeError):
                continue
            if resolved in seen or resolved.parent != clips_root:
                continue
            seen.add(resolved)
            try:
                if resolved.is_file():
                    resolved.unlink()
            except OSError:
                pass

    def _cleanup_snapshot_artifacts_unlocked(self, snap_id: str, meta: dict | None = None) -> None:
        p = self._snapshot_path(snap_id)
        try:
            if p.is_file():
                p.unlink()
        except OSError:
            pass
        clip_raw = meta.get("cached_clip_path") if isinstance(meta, dict) else None
        self._safe_unlink_clip_unlocked(snap_id, clip_raw)

    def resolve_ab_audio(self, entry: dict, *, superseded_master: bool = False) -> tuple[Path | None, str | None]:
        """Resolve Blind A/B audio for `entry` confined to this workspace's `clips/` directory."""
        return resolve_ab_audio(entry, workspace_root=self.root, superseded_master=superseded_master)

    def summarize(self, entry: dict, *, superseded_master: bool = False) -> dict:
        """Build a live summary for `entry` using this workspace's root."""
        return snapshot_summary(entry, workspace_root=self.root, superseded_master=superseded_master)

    def _summarize_index_unlocked_copy(self, order: list[str], entries: dict[str, dict]) -> list[dict]:
        superseded = _compute_superseded_ids(order, entries)
        return [
            snapshot_summary(
                entries[sid],
                workspace_root=self.root,
                superseded_master=(sid in superseded),
            )
            for sid in order
        ]

    def load_all(self) -> dict[str, dict]:
        with self._locked():
            idx = self._read_index_unlocked()
            out: dict[str, dict] = {}
            for sid in idx["order"]:
                out[sid] = self._read_snapshot_file_unlocked(sid)
            return out

    def get_snapshot(self, snap_id: str) -> dict | None:
        if not is_safe_snap_id(snap_id):
            return None
        with self._locked():
            idx = self._read_index_unlocked()
            if snap_id not in idx["entries"]:
                return None
            return self._read_snapshot_file_unlocked(snap_id)

    def list_snapshots(self) -> list[dict]:
        with self._locked():
            idx = self._read_index_unlocked()
            return [self._read_snapshot_file_unlocked(sid) for sid in idx["order"]]

    def list_summaries(self) -> list[dict]:
        with self._locked():
            idx = self._read_index_unlocked()
            order = list(idx["order"])
            entries = {sid: dict(idx["entries"][sid]) for sid in order}
        # Compute filesystem staleness/clip stats OUTSIDE the cross-process lock
        return self._summarize_index_unlocked_copy(order, entries)

    def sse_state(self) -> tuple[list[dict], dict | None, str | None]:
        """Single-lock read of index summaries + latest diff for SSE events without crashing on damaged latest JSON."""
        latest_diff: dict | None = None
        latest_error: str | None = None
        with self._locked():
            idx = self._read_index_unlocked()
            order = list(idx["order"])
            entries = {sid: dict(idx["entries"][sid]) for sid in order}
            if order:
                try:
                    latest_entry = self._read_snapshot_file_unlocked(order[-1])
                    latest_diff = latest_entry.get("diff_vs_prev")
                except CorruptWorkspaceError as exc:
                    latest_error = str(exc)
        summaries = self._summarize_index_unlocked_copy(order, entries)
        return summaries, latest_diff, latest_error

    def latest_snapshot(self) -> dict | None:
        with self._locked():
            idx = self._read_index_unlocked()
            if not idx["order"]:
                return None
            return self._read_snapshot_file_unlocked(idx["order"][-1])

    def count(self) -> int:
        with self._locked():
            idx = self._read_index_unlocked()
            return len(idx["order"])

    def append_snapshot(
        self,
        report: dict,
        *,
        label: str | None = None,
        source: str = "ui",
        master_path: Path | str | None = None,
        stems_dir: Path | str | None = None,
        auto_diff: bool = True,
        cache_clip: bool = True,
        clip_bars: int = DEFAULT_CACHED_CLIP_BARS,
    ) -> dict:
        """Atomically append a snapshot, cache its active-drop WAV clip, auto-diff, and enforce retention cap."""
        clean_rep = sanitize_json(report)
        resolved_master = _live_audio_path(str(master_path)) if master_path is not None else None
        master_mtime_ns: int | None = None
        master_size: int | None = None
        tmp_clip: Path | None = None
        cached_clip_bars: float | None = None
        cached_clip_bpm: float | None = None
        cached_clip_bpm_source: str | None = None
        cached_clip_dur_s: float | None = None
        cached_clip_full_source: bool | None = None
        cached_clip_error: str | None = None

        if resolved_master is not None:
            if cache_clip:
                (
                    tmp_clip,
                    cached_clip_bars,
                    cached_clip_bpm,
                    cached_clip_bpm_source,
                    cached_clip_dur_s,
                    cached_clip_full_source,
                    master_mtime_ns,
                    master_size,
                    cached_clip_error,
                ) = _prepare_cached_clip_temp(
                    resolved_master,
                    self.clips_dir,
                    report=clean_rep,
                    clip_bars=clip_bars,
                )
            else:
                try:
                    st = resolved_master.stat()
                    master_mtime_ns = st.st_mtime_ns
                    master_size = st.st_size
                except OSError:
                    master_mtime_ns = None
                    master_size = None

        resolved_stems: Path | None = None
        if stems_dir is not None:
            sd = Path(stems_dir).expanduser()
            try:
                if sd.is_dir():
                    resolved_stems = sd.resolve()
            except OSError:
                resolved_stems = None

        try:
            with self._locked():
                idx = self._read_index_unlocked()
                order: list[str] = list(idx["order"])
                entries: dict[str, dict] = dict(idx["entries"])
                prev_entry: dict | None = None
                prev_id: str | None = None
                prev_label: str | None = None
                prev_diff_error: str | None = None

                if order:
                    last_id = order[-1]
                    last_meta = entries.get(last_id) or {}
                    try:
                        prev_entry = self._read_snapshot_file_unlocked(last_id)
                    except CorruptWorkspaceError as exc:
                        # Do not brick future ingests when one older snapshot file is damaged; record explicitly!
                        prev_entry = None
                        if auto_diff:
                            prev_id = last_id
                            prev_label = last_meta.get("label", last_id)
                            prev_diff_error = f"Auto-diff skipped because previous snapshot '{last_id}' is unreadable: {exc}"

                seq = max(int(idx.get("next_seq", len(order) + 1)), len(order) + 1)
                snap_id = f"snap_{seq:02d}_{uuid.uuid4().hex[:4]}"
                while snap_id in entries:
                    snap_id = f"snap_{seq:02d}_{uuid.uuid4().hex[:6]}"

                inferred_label = (
                    (label or "").strip()
                    or (resolved_master.stem if resolved_master else "")
                    or (resolved_stems.name if resolved_stems else "")
                    or snap_id
                )

                cached_clip_path: str | None = None
                if tmp_clip is not None and tmp_clip.exists():
                    self.clips_dir.mkdir(parents=True, exist_ok=True)
                    clip_dst = self.clips_dir / f"{snap_id}.wav"
                    try:
                        os.replace(tmp_clip, clip_dst)
                        # Store workspace-relative path for portability across moved workspaces
                        cached_clip_path = f"clips/{snap_id}.wav"
                    except OSError as exc:
                        cached_clip_path = None
                        cached_clip_bars = None
                        cached_clip_bpm = None
                        cached_clip_bpm_source = None
                        cached_clip_dur_s = None
                        cached_clip_full_source = None
                        cached_clip_error = f"{type(exc).__name__}: {exc}"

                diff_vs_prev = None
                if auto_diff and prev_entry is not None and isinstance(prev_entry.get("report"), dict):
                    prev_id = prev_entry.get("id")
                    prev_label = prev_entry.get("label")
                    diff_vs_prev = sanitize_json(diff_audits(prev_entry["report"], clean_rep))

                entry = {
                    "id": snap_id,
                    "label": inferred_label,
                    "created_at": round(time.time(), 1),
                    "source": source,
                    "master_path": str(resolved_master) if resolved_master else None,
                    "master_mtime_ns": master_mtime_ns,
                    "master_size": master_size,
                    "cached_clip_path": cached_clip_path,
                    "cached_clip_bars": cached_clip_bars,
                    "cached_clip_bpm": cached_clip_bpm,
                    "cached_clip_bpm_source": cached_clip_bpm_source,
                    "cached_clip_dur_s": cached_clip_dur_s,
                    "cached_clip_full_source": cached_clip_full_source,
                    "cached_clip_error": cached_clip_error,
                    "stems_dir": str(resolved_stems) if resolved_stems else None,
                    "prev_snapshot_id": prev_id,
                    "prev_label": prev_label,
                    "prev_diff_error": prev_diff_error,
                    "diff_vs_prev": diff_vs_prev,
                    "report": clean_rep,
                }

                # Crash-safe write order: write new snapshot file -> commit index -> prune oldest artifacts
                _atomic_write_json(self._snapshot_path(snap_id), entry)
                order.append(snap_id)
                entries[snap_id] = _build_index_entry(entry)

                pruned: list[tuple[str, dict | None]] = []
                if self.max_snapshots is not None:
                    while len(order) > self.max_snapshots:
                        old_id = order.pop(0)
                        old_meta = entries.pop(old_id, None)
                        pruned.append((old_id, old_meta))

                new_index = {
                    "version": INDEX_VERSION,
                    "next_seq": seq + 1,
                    "order": order,
                    "entries": entries,
                }
                _atomic_write_json(self.index_file, new_index)

                for old_id, old_meta in pruned:
                    self._cleanup_snapshot_artifacts_unlocked(old_id, old_meta)

                return entry
        finally:
            if tmp_clip is not None and tmp_clip.exists():
                try:
                    tmp_clip.unlink()
                except OSError:
                    pass

    def delete_snapshot(self, snap_id: str) -> tuple[bool, int]:
        with self._locked():
            idx = self._read_index_unlocked()
            order: list[str] = list(idx["order"])
            entries: dict[str, dict] = dict(idx["entries"])
            if snap_id not in entries:
                return False, len(order)
            order = [sid for sid in order if sid != snap_id]
            removed_meta = entries.pop(snap_id, None)
            new_index = {
                "version": INDEX_VERSION,
                "next_seq": int(idx.get("next_seq", len(order) + 1)),
                "order": order,
                "entries": entries,
            }
            _atomic_write_json(self.index_file, new_index)
            self._cleanup_snapshot_artifacts_unlocked(snap_id, removed_meta)
            return True, len(order)

    def latest_ab_eligible_snapshots(
        self,
        count: int = 3,
        snapshot_ids: list[str] | None = None,
    ) -> list[dict]:
        """Return up to `count` recent snapshots backed by distinct readable cached clips or live master audio files.

        Each snapshot resolves its own cached active-drop clip when available (so overwriting
        `master.wav` in place across v1/v2/v3 bounces remains Blind-A/B comparable). Uncached or
        legacy snapshots NEVER fall back to a stale or superseded `master_path` (preventing
        duplicate v2-vs-v2 playback).
        """
        with self._locked():
            idx = self._read_index_unlocked()
            order: list[str] = list(idx["order"])
            entries: dict[str, dict] = {sid: dict(idx["entries"][sid]) for sid in order}
            superseded = _compute_superseded_ids(order, entries)

            if snapshot_ids is not None:
                selected_ids: list[str] = []
                seen_explicit: set[Path] = set()
                for sid in snapshot_ids:
                    meta = entries.get(sid)
                    if meta is None:
                        raise KeyError(f"Snapshot not found: {sid}")
                    is_sup = sid in superseded
                    ab_path, _ab_source = resolve_ab_audio(
                        meta,
                        workspace_root=self.root,
                        superseded_master=is_sup,
                    )
                    if ab_path is None:
                        if is_sup:
                            raise ValueError(
                                f"Snapshot '{meta.get('label', sid)}' has no cached clip and its master file "
                                "was superseded by a newer bounce; cannot compare without risking duplicate audio."
                            )
                        if is_master_stale(meta):
                            raise ValueError(
                                f"Snapshot '{meta.get('label', sid)}' has no cached clip and its original master "
                                "file on disk was modified or deleted."
                            )
                        raise ValueError(
                            f"Snapshot '{meta.get('label', sid)}' has no readable cached clip or local master audio file on disk."
                        )
                    if ab_path in seen_explicit:
                        raise ValueError(
                            "Selected snapshots resolve to duplicate audio files on disk; choose distinct bounces."
                        )
                    seen_explicit.add(ab_path)
                    selected_ids.append(sid)
                return [self._read_snapshot_file_unlocked(sid) for sid in selected_ids]

            chosen_rev: list[str] = []
            seen_paths: set[Path] = set()
            for sid in reversed(order):
                meta = entries[sid]
                ab_path, _ab_source = resolve_ab_audio(
                    meta,
                    workspace_root=self.root,
                    superseded_master=(sid in superseded),
                )
                if ab_path is None or ab_path in seen_paths:
                    continue
                seen_paths.add(ab_path)
                chosen_rev.append(sid)
                if len(chosen_rev) >= count:
                    break
            chosen_rev.reverse()
            return [self._read_snapshot_file_unlocked(sid) for sid in chosen_rev]
