"""Atomic, cross-process-safe workspace snapshot store shared by CLI, Watcher, and Web Studio."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Iterator
import uuid

from dropcheck.core.diff import diff_audits

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

DEFAULT_WORKSPACE_DIR = Path.home() / ".dropcheck" / "studio_workspace"


class CorruptWorkspaceError(RuntimeError):
    """Raised when snapshots.json is corrupt (the corrupt file is quarantined, never silently wiped)."""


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


def _live_audio_path(raw: str | None) -> Path | None:
    if not raw or not isinstance(raw, str):
        return None
    p = Path(raw).expanduser()
    try:
        return p.resolve() if p.is_file() else None
    except OSError:
        return None


def snapshot_summary(entry: dict) -> dict:
    """Build lightweight metadata summary for snapshot lists and SSE workspace events."""
    rep = entry.get("report") or {}
    ebu = rep.get("master_ebur128") or {}
    ph = rep.get("phase") or {}
    gr = rep.get("limiter_gr") or {}
    diff = entry.get("diff_vs_prev")
    diff_summary = None
    if isinstance(diff, dict):
        diff_summary = {
            "n_improved": int(diff.get("n_improved", 0)),
            "n_regressed": int(diff.get("n_regressed", 0)),
            "has_regressions": bool(diff.get("has_regressions", False)),
        }
    return {
        "id": entry["id"],
        "label": entry["label"],
        "created_at": entry.get("created_at"),
        "source": entry.get("source", "ui"),
        "bpm": rep.get("bpm"),
        "lufs": ebu.get("lufs"),
        "true_peak_db": ebu.get("true_peak_db"),
        "handoff_deg": ph.get("handoff_phase_deg"),
        "peak_gr_db": gr.get("peak_gr_db"),
        "ab_eligible": _live_audio_path(entry.get("master_path")) is not None,
        "prev_snapshot_id": entry.get("prev_snapshot_id"),
        "prev_label": entry.get("prev_label"),
        "diff_summary": diff_summary,
    }


class WorkspaceStore:
    """File-locked atomic snapshot store backed by `<workspace_dir>/snapshots.json`."""

    def __init__(self, workspace_dir: Path | str | None = None) -> None:
        self.root = (
            Path(workspace_dir).expanduser()
            if workspace_dir is not None
            else DEFAULT_WORKSPACE_DIR
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self.snap_file = self.root / "snapshots.json"
        self.lock_file = self.root / ".snapshots.lock"
        self._thread_lock = threading.RLock()

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            if fcntl is None:  # pragma: no cover
                yield
                return
            with self.lock_file.open("a+b") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def revision(self) -> tuple[int, int]:
        """Cheap disk revision marker `(mtime_ns, size)` for live sync polling/SSE."""
        try:
            st = self.snap_file.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return (0, 0)

    def _read_unlocked(self) -> dict[str, dict]:
        if not self.snap_file.exists():
            return {}
        try:
            raw = json.loads(self.snap_file.read_text(encoding="utf-8"))
        except Exception as exc:
            backup = self._quarantine_corrupt_unlocked()
            raise CorruptWorkspaceError(
                f"Corrupt workspace file quarantined to {backup}: {exc}"
            ) from exc
        if not isinstance(raw, dict):
            backup = self._quarantine_corrupt_unlocked()
            raise CorruptWorkspaceError(
                f"Corrupt workspace file (expected JSON object) quarantined to {backup}"
            )
        return raw

    def _quarantine_corrupt_unlocked(self) -> Path:
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup = self.snap_file.parent / f"snapshots.corrupt-{ts}-{uuid.uuid4().hex[:4]}.json"
        try:
            os.replace(self.snap_file, backup)
        except OSError:
            pass
        return backup

    def _write_unlocked(self, snapshots: dict[str, dict]) -> None:
        self.snap_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_name = f"snapshots.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.tmp"
        tmp = self.snap_file.parent / tmp_name
        payload = json.dumps(sanitize_json(snapshots), indent=2) + "\n"
        try:
            with tmp.open("w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.snap_file)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def load_all(self) -> dict[str, dict]:
        with self._locked():
            return self._read_unlocked()

    def get_snapshot(self, snap_id: str) -> dict | None:
        with self._locked():
            return self._read_unlocked().get(snap_id)

    def list_snapshots(self) -> list[dict]:
        with self._locked():
            return list(self._read_unlocked().values())

    def list_summaries(self) -> list[dict]:
        return [snapshot_summary(entry) for entry in self.list_snapshots()]

    def latest_snapshot(self) -> dict | None:
        snaps = self.list_snapshots()
        return snaps[-1] if snaps else None

    def count(self) -> int:
        with self._locked():
            return len(self._read_unlocked())

    def append_snapshot(
        self,
        report: dict,
        *,
        label: str | None = None,
        source: str = "ui",
        master_path: Path | str | None = None,
        stems_dir: Path | str | None = None,
        auto_diff: bool = True,
    ) -> dict:
        """Atomically append a snapshot and optionally auto-diff against the previous bounce."""
        clean_rep = sanitize_json(report)
        resolved_master = _live_audio_path(str(master_path)) if master_path is not None else None
        resolved_stems: Path | None = None
        if stems_dir is not None:
            sd = Path(stems_dir).expanduser()
            try:
                if sd.is_dir():
                    resolved_stems = sd.resolve()
            except OSError:
                resolved_stems = None

        with self._locked():
            snapshots = self._read_unlocked()
            prev_entry = list(snapshots.values())[-1] if snapshots else None

            seq = len(snapshots) + 1
            snap_id = f"snap_{seq:02d}_{uuid.uuid4().hex[:4]}"
            while snap_id in snapshots:
                snap_id = f"snap_{seq:02d}_{uuid.uuid4().hex[:6]}"

            inferred_label = (
                (label or "").strip()
                or (resolved_master.stem if resolved_master else "")
                or (resolved_stems.name if resolved_stems else "")
                or snap_id
            )

            diff_vs_prev = None
            prev_id = None
            prev_label = None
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
                "stems_dir": str(resolved_stems) if resolved_stems else None,
                "prev_snapshot_id": prev_id,
                "prev_label": prev_label,
                "diff_vs_prev": diff_vs_prev,
                "report": clean_rep,
            }
            snapshots[snap_id] = entry
            self._write_unlocked(snapshots)
            return entry

    def delete_snapshot(self, snap_id: str) -> tuple[bool, int]:
        with self._locked():
            snapshots = self._read_unlocked()
            if snap_id not in snapshots:
                return False, len(snapshots)
            del snapshots[snap_id]
            self._write_unlocked(snapshots)
            return True, len(snapshots)

    def latest_ab_eligible_snapshots(
        self,
        count: int = 3,
        snapshot_ids: list[str] | None = None,
    ) -> list[dict]:
        """Return up to `count` recent snapshots backed by live readable master audio files.

        When `snapshot_ids` is omitted, walks newest->oldest and deduplicates by resolved file path
        (keeping the newest snapshot for each unique file) before returning in chronological order.
        """
        with self._locked():
            snapshots = self._read_unlocked()

        if snapshot_ids is not None:
            selected: list[dict] = []
            seen_explicit: set[Path] = set()
            for sid in snapshot_ids:
                entry = snapshots.get(sid)
                if entry is None:
                    raise KeyError(f"Snapshot not found: {sid}")
                mp = _live_audio_path(entry.get("master_path"))
                if mp is None:
                    raise ValueError(
                        f"Snapshot '{entry.get('label', sid)}' has no readable local master audio file on disk."
                    )
                if mp in seen_explicit:
                    raise ValueError(
                        "Selected snapshots resolve to duplicate audio files on disk; choose distinct bounces."
                    )
                seen_explicit.add(mp)
                selected.append(entry)
            return selected

        chosen_rev: list[dict] = []
        seen_paths: set[Path] = set()
        for entry in reversed(list(snapshots.values())):
            mp = _live_audio_path(entry.get("master_path"))
            if mp is None or mp in seen_paths:
                continue
            seen_paths.add(mp)
            chosen_rev.append(entry)
            if len(chosen_rev) >= count:
                break
        chosen_rev.reverse()
        return chosen_rev
