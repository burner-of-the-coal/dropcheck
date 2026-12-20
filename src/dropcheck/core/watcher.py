"""Black-box debounced bounce folder watcher & auto-ingest engine (100% DAW-agnostic)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import ProxyHandler, Request, build_opener

from dropcheck.core.pipeline import AUDIO_EXTS, run_mix_audit
from dropcheck.core.workspace import WorkspaceStore, snapshot_summary

IGNORED_SUFFIXES = frozenset({
    ".tmp", ".part", ".crdownload", ".asd", ".reapeaks", ".pk", ".peak", ".ovw", ".bak",
})
ACTIVE_TEMP_SUFFIXES = frozenset({".tmp", ".part", ".crdownload"})
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def is_ignored_path(path: Path) -> bool:
    """Return True for hidden files, DAW peak/analysis sidecars, and temp download/export files."""
    name = path.name
    if not name or name.startswith(".") or name.startswith("~"):
        return True
    return path.suffix.lower() in IGNORED_SUFFIXES


def is_audio_file(path: Path) -> bool:
    return path.is_file() and not is_ignored_path(path) and path.suffix.lower() in AUDIO_EXTS


def is_audio_header_complete(path: Path) -> bool:
    """Verify non-empty file size and basic container header completeness (prevents half-written WAV reads)."""
    try:
        st = path.stat()
    except OSError:
        return False
    size = st.st_size
    if size <= 0:
        return False
    ext = path.suffix.lower()
    try:
        if ext == ".wav":
            if size < 44:
                return False
            with path.open("rb") as f:
                hdr = f.read(12)
            if len(hdr) < 12 or hdr[8:12] != b"WAVE":
                return False
            if hdr[:4] == b"RIFF":
                riff_size = int.from_bytes(hdr[4:8], "little")
                # Reject unfinalized streaming-writer placeholder headers (0 or 36 with payload > 44 bytes)
                # and truncated files where declared RIFF size exceeds bytes on disk.
                if riff_size < 36 or (riff_size + 8) > size:
                    return False
                if riff_size == 36 and size > 44:
                    return False
                return True
            if hdr[:4] == b"RF64":
                return size >= 80
            return False
        if ext == ".flac":
            if size < 42:
                return False
            with path.open("rb") as f:
                return f.read(4) == b"fLaC"
        if ext in (".aif", ".aiff"):
            if size < 12:
                return False
            with path.open("rb") as f:
                hdr = f.read(12)
            if len(hdr) < 12 or hdr[:4] != b"FORM" or hdr[8:12] not in (b"AIFF", b"AIFC"):
                return False
            form_size = int.from_bytes(hdr[4:8], "big")
            return form_size > 0 and (form_size + 8) <= size
    except OSError:
        return False
    return True


def _is_premaster_name(stem_lower: str) -> bool:
    return (
        stem_lower in ("premaster", "pre_master", "pre-master")
        or "premaster" in stem_lower
        or "pre_master" in stem_lower
        or "pre-master" in stem_lower
    )


def _is_master_name(stem_lower: str) -> bool:
    if _is_premaster_name(stem_lower):
        return False
    if stem_lower in ("master", "00_master", "mixdown", "full_mix", "final_master", "final"):
        return True
    tokens = stem_lower.replace("-", "_").replace(" ", "_").split("_")
    return "master" in tokens or "mixdown" in tokens


def classify_bounce_folder(folder: Path) -> tuple[Path | None, Path | None, Path | None]:
    """Classify audio files inside a watched bounce subfolder into `(stems_dir, master_path, premaster_path)`."""
    audio_files = sorted(p for p in folder.iterdir() if is_audio_file(p))
    if not audio_files:
        return None, None, None
    if len(audio_files) == 1:
        return None, audio_files[0], None

    premaster_p: Path | None = None
    master_p: Path | None = None
    for fp in audio_files:
        sl = fp.stem.lower()
        if premaster_p is None and _is_premaster_name(sl):
            premaster_p = fp
        elif master_p is None and _is_master_name(sl):
            master_p = fp

    remaining = [fp for fp in audio_files if fp != master_p and fp != premaster_p]
    stems_dir = folder if remaining else None
    return stems_dir, master_p, premaster_p


@dataclass(frozen=True)
class BounceTarget:
    path: Path
    kind: str  # "master_file" | "bounce_folder"
    label: str
    master_path: Path | None
    stems_dir: Path | None
    premaster_path: Path | None
    signature: Any


@dataclass
class _PendingState:
    signature: Any
    last_changed: float
    stable_polls: int


class StabilityTracker:
    """Debounced file- and folder-stability detector ensuring half-written bounces are never read."""

    def __init__(
        self,
        watch_dir: Path | str,
        *,
        debounce_s: float = 2.0,
        seed_existing: bool = True,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.watch_dir = Path(watch_dir).expanduser()
        if not self.watch_dir.exists() or not self.watch_dir.is_dir():
            raise FileNotFoundError(f"Watch folder not found: {self.watch_dir}")
        self.debounce_s = max(0.0, float(debounce_s))
        self._clock = clock or time.monotonic
        self._pending: dict[Path, _PendingState] = {}
        self._processed: dict[Path, Any] = {}
        self._retry_after: dict[Path, float] = {}
        if seed_existing:
            self.seed_existing()

    def schedule_retry(self, target: BounceTarget, backoff_s: float = 5.0, now: float | None = None) -> None:
        """Allow a failed bounce ingest to be retried after `backoff_s` seconds."""
        t = self._clock() if now is None else float(now)
        self._processed.pop(target.path, None)
        self._pending.pop(target.path, None)
        self._retry_after[target.path] = t + max(0.0, float(backoff_s))

    def _inspect_candidate(self, item: Path) -> tuple[Any | None, bool]:
        """Return `(signature, headers_complete)` for a top-level audio file or bounce subfolder."""
        if is_ignored_path(item):
            return None, False
        if item.is_file():
            if item.suffix.lower() not in AUDIO_EXTS:
                return None, False
            try:
                st = item.stat()
            except OSError:
                return None, False
            if st.st_size <= 0:
                return None, False
            return (st.st_size, st.st_mtime_ns), is_audio_header_complete(item)

        if item.is_dir():
            try:
                children = sorted(item.iterdir(), key=lambda p: p.name)
            except OSError:
                return None, False
            audio_sig: list[tuple[str, int, int]] = []
            headers_ok = True
            for ch in children:
                if ch.name.startswith("."):
                    continue
                if ch.is_file() and ch.suffix.lower() in ACTIVE_TEMP_SUFFIXES:
                    # Active temp/part export inside subfolder -> wait until writer finishes!
                    headers_ok = False
                    try:
                        st = ch.stat()
                        audio_sig.append((ch.name, st.st_size, st.st_mtime_ns))
                    except OSError:
                        pass
                    continue
                if is_audio_file(ch):
                    try:
                        st = ch.stat()
                    except OSError:
                        return None, False
                    if st.st_size <= 0:
                        return None, False
                    audio_sig.append((ch.name, st.st_size, st.st_mtime_ns))
                    if headers_ok and not is_audio_header_complete(ch):
                        headers_ok = False
            if not audio_sig:
                return None, False
            return tuple(audio_sig), headers_ok

        return None, False

    def seed_existing(self) -> int:
        """Record already-present items so only new or overwritten bounces trigger ingest."""
        count = 0
        for item in sorted(self.watch_dir.iterdir(), key=lambda p: p.name):
            sig, _ = self._inspect_candidate(item)
            if sig is not None:
                self._processed[item] = sig
                count += 1
        return count

    def poll(self, now: float | None = None) -> list[BounceTarget]:
        """Inspect `watch_dir` once and return any newly stabilized bounce targets."""
        t = self._clock() if now is None else float(now)
        try:
            items = sorted(self.watch_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            return []

        present = set(items)
        for stale in list(self._pending.keys()):
            if stale not in present:
                self._pending.pop(stale, None)
        for stale in list(self._processed.keys()):
            if stale not in present:
                self._processed.pop(stale, None)
        for stale in list(self._retry_after.keys()):
            if stale not in present:
                self._retry_after.pop(stale, None)

        emitted: list[BounceTarget] = []
        for item in items:
            retry_at = self._retry_after.get(item)
            if retry_at is not None and t < retry_at:
                continue
            sig, headers_ok = self._inspect_candidate(item)
            if sig is None:
                self._pending.pop(item, None)
                continue
            if self._processed.get(item) == sig:
                self._pending.pop(item, None)
                continue

            cur = self._pending.get(item)
            if cur is None or cur.signature != sig:
                self._pending[item] = _PendingState(signature=sig, last_changed=t, stable_polls=1)
                continue

            cur.stable_polls += 1
            if cur.stable_polls >= 2 and (t - cur.last_changed) >= self.debounce_s and headers_ok:
                target = self._build_target(item, sig)
                self._pending.pop(item, None)
                self._retry_after.pop(item, None)
                if target is not None:
                    self._processed[item] = sig
                    emitted.append(target)

        return emitted

    def _build_target(self, item: Path, sig: Any) -> BounceTarget | None:
        try:
            if item.is_file():
                return BounceTarget(
                    path=item,
                    kind="master_file",
                    label=item.stem,
                    master_path=item.resolve(),
                    stems_dir=None,
                    premaster_path=None,
                    signature=sig,
                )
            if item.is_dir():
                stems_dir, master_p, premaster_p = classify_bounce_folder(item)
                if stems_dir is None and master_p is None:
                    return None
                return BounceTarget(
                    path=item,
                    kind="bounce_folder",
                    label=item.name,
                    master_path=master_p.resolve() if master_p else None,
                    stems_dir=stems_dir.resolve() if stems_dir else None,
                    premaster_path=premaster_p.resolve() if premaster_p else None,
                    signature=sig,
                )
        except OSError:
            return None
        return None


def _validate_loopback_studio_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Invalid studio URL scheme: {url!r}")
    host = (parsed.hostname or "").lower()
    if host not in _LOCAL_HOSTS:
        raise ValueError(f"Refusing non-localhost studio URL: {url!r} (localhost only)")
    return url.strip().rstrip("/")


def ingest_bounce_target(
    target: BounceTarget,
    *,
    workspace_dir: Path | str | None = None,
    studio_url: str | None = None,
    bpm: float | None = None,
    key: str | None = None,
    bass_style: str = "rolling_16th",
    drop_bar: int | None = None,
    drop_bars: int = 8,
    refs_dir: Path | str | None = None,
    profile: str = "club",
    limiter_gain_db: float | None = None,
    limiter_ceiling_db: float = 0.0,
) -> dict:
    """Audit a stabilized bounce target and persist it to the shared workspace or localhost Studio."""
    if studio_url:
        base = _validate_loopback_studio_url(studio_url)
        body = {
            "label": target.label,
            "master_path": str(target.master_path) if target.master_path else None,
            "stems_dir": str(target.stems_dir) if target.stems_dir else None,
            "premaster_path": str(target.premaster_path) if target.premaster_path else None,
            "refs_dir": str(Path(refs_dir).expanduser().resolve()) if refs_dir else None,
            "bpm": bpm,
            "key": key,
            "bass_style": bass_style,
            "drop_bar": drop_bar,
            "drop_bars": drop_bars,
            "profile": profile,
            "limiter_gain": limiter_gain_db,
            "limiter_ceiling": limiter_ceiling_db,
            "source": "watch",
        }
        req = Request(
            f"{base}/api/ingest",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": base},
            method="POST",
        )
        opener = build_opener(ProxyHandler({}))
        try:
            with opener.open(req, timeout=300) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Studio ingest failed (HTTP {exc.code}): {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"Could not reach dropcheck Studio at {base}: {exc.reason}") from exc

    report = run_mix_audit(
        bpm=bpm,
        stems_dir=target.stems_dir,
        master_path=target.master_path,
        premaster_path=target.premaster_path,
        bass_style=bass_style,
        key=key,
        drop_bar=drop_bar,
        drop_bars=drop_bars,
        refs_dir=refs_dir,
        profile=profile,
        limiter_gain_db=limiter_gain_db,
        limiter_ceiling_db=limiter_ceiling_db,
    )
    store = WorkspaceStore(workspace_dir)
    entry = store.append_snapshot(
        report,
        label=target.label,
        source="watch",
        master_path=target.master_path,
        stems_dir=target.stems_dir,
        auto_diff=True,
    )
    return {
        "snapshot_id": entry["id"],
        "snapshot_label": entry["label"],
        "prev_snapshot_id": entry.get("prev_snapshot_id"),
        "prev_label": entry.get("prev_label"),
        "diff_vs_prev": entry.get("diff_vs_prev"),
        "summary": snapshot_summary(entry),
        "report": entry["report"],
    }


def watch_folder(
    folder: Path | str,
    *,
    workspace_dir: Path | str | None = None,
    studio_url: str | None = None,
    debounce_s: float = 2.0,
    poll_interval_s: float = 0.5,
    process_existing: bool = False,
    bpm: float | None = None,
    key: str | None = None,
    bass_style: str = "rolling_16th",
    drop_bar: int | None = None,
    drop_bars: int = 8,
    refs_dir: Path | str | None = None,
    profile: str = "club",
    on_event: Callable[[str, dict], None] | None = None,
    stop_event: threading.Event | None = None,
    max_ingests: int | None = None,
    retry_backoff_s: float = 5.0,
) -> list[dict]:
    """Continuously watch `folder` for stabilized audio bounces and auto-ingest with regression diff."""
    if studio_url:
        _validate_loopback_studio_url(studio_url)
    tracker = StabilityTracker(
        folder,
        debounce_s=debounce_s,
        seed_existing=not process_existing,
    )
    if on_event:
        on_event("ready", {"folder": str(tracker.watch_dir)})
    ingested: list[dict] = []
    poll_sleep = max(0.05, float(poll_interval_s))

    while True:
        if stop_event is not None and stop_event.is_set():
            break
        try:
            targets = tracker.poll()
        except OSError as exc:
            if on_event:
                on_event("error", {"label": str(folder), "path": str(folder), "error": str(exc)})
            targets = []
        for target in targets:
            if on_event:
                on_event("detected", {"label": target.label, "kind": target.kind, "path": str(target.path)})
            try:
                res = ingest_bounce_target(
                    target,
                    workspace_dir=workspace_dir,
                    studio_url=studio_url,
                    bpm=bpm,
                    key=key,
                    bass_style=bass_style,
                    drop_bar=drop_bar,
                    drop_bars=drop_bars,
                    refs_dir=refs_dir,
                    profile=profile,
                )
                ingested.append(res)
                if on_event:
                    on_event("ingested", res)
            except Exception as exc:
                tracker.schedule_retry(target, backoff_s=retry_backoff_s)
                if on_event:
                    on_event("error", {"label": target.label, "path": str(target.path), "error": str(exc)})
            if max_ingests is not None and len(ingested) >= max_ingests:
                return ingested

        if stop_event is not None:
            if stop_event.wait(poll_sleep):
                break
        else:
            time.sleep(poll_sleep)

    return ingested
