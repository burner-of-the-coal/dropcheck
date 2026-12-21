"""Thread-safe job cancellation and active subprocess (`Popen`) tracking."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from functools import lru_cache
import os
import subprocess
import threading
from typing import Iterator, NoReturn

_TLS = threading.local()

_WIN_SYNCHRONIZE = 0x00100000
_WIN_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_WIN_WAIT_OBJECT_0 = 0x00000000
_WIN_WAIT_TIMEOUT = 0x00000102
_WIN_STILL_ACTIVE = 259
_WIN_ERROR_ACCESS_DENIED = 5
_WIN_ERROR_INVALID_PARAMETER = 87
_WIN_MAX_PID = 0xFFFFFFFF


@lru_cache(maxsize=1)
def _get_windows_kernel32():
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.WaitForSingleObject.restype = wintypes.DWORD
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    return k32


def _raise_win_error(err: int, context: str) -> NoReturn:
    win_error = getattr(ctypes, "WinError", None)
    if win_error is not None:
        raise win_error(err)
    raise OSError(err, f"{context} failed (Win32 error {err})")


def _windows_pid_is_alive(pid: int, kernel32: object | None = None) -> bool:
    """Check whether a Windows PID is still running without using POSIX-only `os.kill(pid, 0)`."""
    if pid <= 0 or pid > _WIN_MAX_PID:
        return False
    if kernel32 is None:
        from ctypes import wintypes

        k32 = _get_windows_kernel32()
        get_last_error = ctypes.get_last_error
        dword_cls = wintypes.DWORD
    else:
        k32 = kernel32
        get_last_error = kernel32.get_last_error
        dword_cls = ctypes.c_uint32

    handle = k32.OpenProcess(_WIN_SYNCHRONIZE, False, pid)
    if handle:
        try:
            wait_res = k32.WaitForSingleObject(handle, 0)
            if wait_res == _WIN_WAIT_TIMEOUT:
                return True
            if wait_res == _WIN_WAIT_OBJECT_0:
                return False
            _raise_win_error(get_last_error(), f"WaitForSingleObject(pid={pid}, res={wait_res:#x})")
        finally:
            k32.CloseHandle(handle)

    err = get_last_error()
    if err == _WIN_ERROR_INVALID_PARAMETER:
        return False
    if err != _WIN_ERROR_ACCESS_DENIED:
        _raise_win_error(err, f"OpenProcess(SYNCHRONIZE, pid={pid})")

    # Process exists but SYNCHRONIZE was denied; try read-only exit-code query.
    handle = k32.OpenProcess(_WIN_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        err2 = get_last_error()
        if err2 == _WIN_ERROR_INVALID_PARAMETER:
            return False
        if err2 == _WIN_ERROR_ACCESS_DENIED:
            return True
        _raise_win_error(err2, f"OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, pid={pid})")
    try:
        exit_code = dword_cls()
        if not k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            _raise_win_error(get_last_error(), f"GetExitCodeProcess(pid={pid})")
        return exit_code.value == _WIN_STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def is_pid_alive(pid: int) -> bool:
    """Return True if OS process `pid` is currently running (cross-platform: POSIX + Windows)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        return _windows_pid_is_alive(pid)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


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
