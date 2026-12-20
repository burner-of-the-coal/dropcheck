"""Thread-safe job cancellation and active subprocess (`Popen`) tracking."""

from __future__ import annotations

from contextlib import contextmanager
import subprocess
import threading
from typing import Iterator

_TLS = threading.local()


class JobCancelledError(RuntimeError):
    """Raised when an active analysis job is cancelled by the caller."""


def _terminate_proc(proc: subprocess.Popen, grace_s: float = 0.4) -> bool:
    """Terminate a running `Popen` cleanly, escalating to `kill()` if it does not exit promptly."""
    if proc.poll() is not None:
        return False
    try:
        proc.terminate()
    except OSError:
        return False
    try:
        proc.wait(timeout=grace_s)
        return True
    except subprocess.TimeoutExpired:
        pass
    try:
        proc.kill()
        proc.wait(timeout=1.0)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return True


class CancelToken:
    """Cooperative cancellation flag paired with active OS subprocess handles."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._procs: set[subprocess.Popen] = set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise JobCancelledError("Cancelled by user.")

    def track(self, proc: subprocess.Popen) -> None:
        with self._lock:
            if self._event.is_set():
                should_kill = True
            else:
                self._procs.add(proc)
                should_kill = False
        if should_kill:
            _terminate_proc(proc)
            raise JobCancelledError("Cancelled by user.")

    def untrack(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._procs.discard(proc)

    def active_pids(self) -> list[int]:
        with self._lock:
            return [p.pid for p in self._procs if p.poll() is None]

    def cancel(self) -> int:
        """Signal cancellation and terminate/kill every currently tracked subprocess."""
        self._event.set()
        with self._lock:
            procs = list(self._procs)
        killed = 0
        for p in procs:
            if _terminate_proc(p):
                killed += 1
        return killed


def get_active_cancel_token() -> CancelToken | None:
    """Return the `CancelToken` bound to the current thread, or None."""
    return getattr(_TLS, "token", None)


@contextmanager
def bind_cancel_token(token: CancelToken | None) -> Iterator[CancelToken | None]:
    """Bind a `CancelToken` to the current thread so nested ffmpeg calls register their `Popen`."""
    prev = getattr(_TLS, "token", None)
    _TLS.token = token
    try:
        yield token
    finally:
        _TLS.token = prev
