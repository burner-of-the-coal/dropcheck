"""Localhost-only FastAPI backend for dropcheck Studio UI: non-blocking jobs, live progress & persistence."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import math
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from dropcheck import __version__
from dropcheck.core.beatgrid import tempo_grid_ms
from dropcheck.core.blind_ab import create_blind_session, reveal_blind_session
from dropcheck.core.cancel import CancelToken, JobCancelledError, bind_cancel_token, is_pid_alive
from dropcheck.core.diff import diff_audits
from dropcheck.core.io import DEFAULT_SR, load_audio, write_pcm24_wav
from dropcheck.core.master_qc import check_release_readiness
from dropcheck.core.phase import render_kb_audition_buffers
from dropcheck.core.pipeline import AUDIO_EXTS, run_kb_check, run_mix_audit, run_quick_master_check
from dropcheck.core.ref_packs import (
    CorruptRefPacksError,
    IncompatibleRefPacksVersionError,
    InvalidRefPackFolderError,
    InvalidRefPackNameError,
    RefPackExistsError,
    RefPackNotFoundError,
    add_ref_pack,
    list_ref_packs,
    remove_ref_pack,
    resolve_ref_pack,
)
from dropcheck.core.workspace import WorkspaceStore, is_master_stale, sanitize_json

STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger(__name__)
_ANON_AB_GENERIC_ERROR = (
    "Unable to build anonymous Blind A/B queue from workspace bounces. "
    "Check that cached clips or bounce audio files are readable on disk."
)
_MAX_PREVIEW_SESSIONS = 6
_MAX_AB_SESSIONS = 6
_MAX_JOB_HISTORY = 32
_EPHEMERAL_PREFIXES = ("quick_", "kb_", "kbp_", "audit_", "rel_", "ab_")
_DEFAULT_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _parse_host_header(raw: str | None) -> tuple[str, int | None]:
    """Parse an HTTP `Host` header into `(lowercase_hostname, optional_port)` without URL tricks."""
    if not raw:
        return "", None
    s = raw.strip()
    if not s or any(ch in s for ch in (" ", "\t", "/", "\\", "@")):
        return "", None
    if s.startswith("["):
        end = s.find("]")
        if end < 0:
            return "", None
        host = s[1:end].lower()
        rest = s[end + 1:]
        if not rest:
            return host, None
        if rest.startswith(":") and rest[1:].isdigit():
            return host, int(rest[1:])
        return "", None
    if ":" in s:
        h, p = s.rsplit(":", 1)
        if not h or not p.isdigit():
            return "", None
        return h.lower(), int(p)
    return s.lower(), None


def _is_allowed_origin_url(raw_url: str, allowed_hosts: set[str], req_port: int | None) -> bool:
    s = raw_url.strip()
    if not s or s.lower() == "null":
        return False
    try:
        parsed = urlparse(s)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if host not in allowed_hosts:
        return False
    if req_port is not None:
        eff_port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
        if eff_port != req_port:
            return False
    return True


class DiffPayload(BaseModel):
    old_id: Optional[str] = None
    new_id: Optional[str] = None
    old_report: Optional[dict] = None
    new_report: Optional[dict] = None


class VerdictItem(BaseModel):
    verdict: str = ""
    notes: str = ""


class RevealPayload(BaseModel):
    verdicts: dict[str, VerdictItem] = {}


class IngestPayload(BaseModel):
    master_path: Optional[str] = None
    stems_dir: Optional[str] = None
    premaster_path: Optional[str] = None
    refs_dir: Optional[str] = None
    ref_pack: Optional[str] = None
    label: Optional[str] = None
    bpm: Optional[float] = None
    key: Optional[str] = None
    bass_style: str = "rolling_16th"
    drop_bar: Optional[int] = None
    drop_bars: int = 8
    profile: str = "club"
    limiter_gain: Optional[float] = None
    limiter_ceiling: float = 0.0
    source: str = "ingest"
    async_job: bool = False


class RefPackCreatePayload(BaseModel):
    name: str
    folder: str
    overwrite: bool = False
    notes: Optional[str] = None


class AutoAbPayload(BaseModel):
    count: int = 3
    snapshot_ids: Optional[list[str]] = None
    mode: str = "linear115"
    clip_bars: int = 8
    seed: Optional[int] = None
    async_job: bool = False


_sanitize_json = sanitize_json


def _save_upload_sync(upload: UploadFile, dst_dir: Path, fallback_name: str) -> Path:
    safe_name = Path(upload.filename or fallback_name).name
    dst = dst_dir / safe_name
    if dst.exists():
        dst = dst_dir / f"{dst.stem}_{uuid.uuid4().hex[:4]}{dst.suffix}"
    upload.file.seek(0)
    with dst.open("wb") as f:
        shutil.copyfileobj(upload.file, f)
    return dst


def _resolve_optional_path(raw: str | None) -> Path | None:
    if not raw or not raw.strip():
        return None
    p = Path(raw.strip()).expanduser()
    if not p.exists():
        raise HTTPException(status_code=400, detail=f"Path not found: {p}")
    return p


def _resolve_web_ref_pack(
    ref_pack: str | None,
    refs_dir_path: Path | None,
    ref_paths: list[Path],
) -> tuple[Path | None, str | None]:
    """Resolve optional `ref_pack`, rejecting conflicts with uploaded/local refs or broken/missing packs."""
    pack_name = (ref_pack or "").strip() or None
    if pack_name is None:
        return refs_dir_path, None
    if refs_dir_path is not None or bool(ref_paths):
        raise HTTPException(
            status_code=400,
            detail="Cannot combine ref_pack with uploaded reference files or local refs_dir; choose one.",
        )
    try:
        resolved_dir = resolve_ref_pack(pack_name)
    except RefPackNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (InvalidRefPackFolderError, CorruptRefPacksError, IncompatibleRefPacksVersionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return resolved_dir, pack_name


def _parse_optional_float(raw: str | float | None) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    if not s or s.lower() == "auto":
        return None
    try:
        return float(s)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Expected a number (or blank for auto), got {raw!r}") from exc


def _parse_optional_int(raw: str | int | None) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, int):
        return raw
    s = str(raw).strip()
    if not s or s.lower() == "auto":
        return None
    try:
        return int(s)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Expected an integer (or blank for auto), got {raw!r}") from exc


def _pid_is_alive(pid: int) -> bool:
    try:
        return is_pid_alive(pid)
    except OSError as exc:
        logger.warning("Could not probe PID %s during temp cleanup: %s", pid, exc)
        return True


def _cleanup_orphaned_temp_dirs(work_root: Path) -> None:
    """Remove leftover ephemeral temp folders from dead server PIDs (and legacy v0.4.0 orphans)."""
    if not work_root.exists():
        return
    my_pid = os.getpid()
    for child in work_root.iterdir():
        if not child.is_dir():
            continue
        if child.name.startswith("tmp_"):
            suffix = child.name[4:]
            if suffix.isdigit():
                pid = int(suffix)
                if pid != my_pid and not _pid_is_alive(pid):
                    shutil.rmtree(child, ignore_errors=True)
        elif child.name.startswith(_EPHEMERAL_PREFIXES):
            shutil.rmtree(child, ignore_errors=True)


class _LocalhostOriginGuardMiddleware:
    """Pure ASGI middleware blocking DNS rebinding (`Host`) and cross-origin CSRF (`Origin`/`Referer`/`Sec-Fetch-Site`)."""

    def __init__(self, app: Any, allowed_hosts: set[str]) -> None:
        self.app = app
        self.allowed_hosts = allowed_hosts

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        req_host, req_port = _parse_host_header(headers.get("host"))
        if req_host not in self.allowed_hosts:
            resp = JSONResponse(
                status_code=403,
                content={"detail": "Forbidden Host header (dropcheck Studio only accepts localhost requests)."},
            )
            await resp(scope, receive, send)
            return
        origin = headers.get("origin")
        if origin is not None and not _is_allowed_origin_url(origin, self.allowed_hosts, req_port):
            resp = JSONResponse(
                status_code=403,
                content={"detail": "Forbidden Origin header (cross-origin requests are blocked)."},
            )
            await resp(scope, receive, send)
            return
        if str(scope.get("method", "GET")).upper() in _MUTATING_METHODS:
            if headers.get("sec-fetch-site", "").strip().lower() == "cross-site":
                resp = JSONResponse(
                    status_code=403,
                    content={"detail": "Forbidden cross-site request."},
                )
                await resp(scope, receive, send)
                return
            if origin is None:
                referer = headers.get("referer")
                if referer is not None and not _is_allowed_origin_url(referer, self.allowed_hosts, req_port):
                    resp = JSONResponse(
                        status_code=403,
                        content={"detail": "Forbidden Referer header (cross-origin requests are blocked)."},
                    )
                    await resp(scope, receive, send)
                    return
        await self.app(scope, receive, send)


def create_app(
    workspace_dir: Path | None = None,
    allowed_hosts: set[str] | None = None,
) -> FastAPI:
    """Create a self-contained localhost FastAPI app with Host/Origin protection, live progress & true cancel."""
    work_root = Path(workspace_dir) if workspace_dir else Path(tempfile.mkdtemp(prefix="dropcheck_ui_"))
    work_root.mkdir(parents=True, exist_ok=True)
    _cleanup_orphaned_temp_dirs(work_root)
    temp_root = work_root / f"tmp_{os.getpid()}"
    temp_root.mkdir(parents=True, exist_ok=True)

    workspace = WorkspaceStore(work_root)
    state_lock = threading.Lock()
    ab_sessions: dict[str, Path] = {}
    ab_session_order: list[str] = []
    kb_previews: dict[str, Path] = {}
    kb_preview_order: list[str] = []

    shutting_down = threading.Event()
    sse_lock = threading.Lock()
    sse_seq = 0
    sse_subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()

    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dropcheck_dsp")
    jobs: dict[str, dict] = {}
    job_order: list[str] = []

    def _wake_sse_subscribers() -> None:
        with sse_lock:
            subs = list(sse_subscribers)
        for loop, ev in subs:
            try:
                loop.call_soon_threadsafe(ev.set)
            except RuntimeError:
                pass

    def _notify_workspace_change() -> None:
        nonlocal sse_seq
        with sse_lock:
            sse_seq += 1
        _wake_sse_subscribers()

    def _notify_shutdown() -> None:
        shutting_down.set()
        _wake_sse_subscribers()
        with state_lock:
            active_tokens = [
                j["_cancel"] for j in jobs.values()
                if j.get("status") == "running" and isinstance(j.get("_cancel"), CancelToken)
            ]
        for tok in active_tokens:
            try:
                tok.cancel()
            except Exception:
                pass

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            _notify_shutdown()
            executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(
        title="dropcheck Studio",
        version=__version__,
        description="Local acoustic forensics, Live K+B Phase Preview, Blind A/B Room, and Streaming/Club QC.",
        lifespan=_lifespan,
    )
    allowed_host_set = {h.lower() for h in (allowed_hosts or set(_DEFAULT_LOCAL_HOSTS))}
    app.add_middleware(_LocalhostOriginGuardMiddleware, allowed_hosts=allowed_host_set)

    def _workspace_event_payload(event_name: str, rev: tuple[int, int]) -> dict:
        summaries, latest_diff, latest_error = workspace.sse_state()
        ab_eligible_count = sum(1 for s in summaries if s["ab_eligible"])
        payload: dict[str, Any] = {
            "event": event_name,
            "revision": f"{rev[0]}:{rev[1]}",
            "snapshots_count": len(summaries),
            "ab_eligible_count": ab_eligible_count,
            "latest_snapshot": summaries[-1] if summaries else None,
            "latest_diff": latest_diff,
        }
        if latest_error is not None:
            payload["latest_error"] = latest_error
        return _sanitize_json(payload)

    def _start_job(
        fn: Callable[[Callable[[int, str], None], Callable[[dict], None]], dict],
        initial_stage: str = "Queued...",
    ) -> dict:
        jid = f"job_{uuid.uuid4().hex[:10]}"
        cancel_tok = CancelToken()
        started = time.monotonic()
        with state_lock:
            jobs[jid] = {
                "job_id": jid,
                "status": "running",
                "progress_pct": 0,
                "stage": initial_stage,
                "started_at": started,
                "finished_at": None,
                "partial_result": None,
                "partial_seq": 0,
                "result": None,
                "error": None,
                "_cancel": cancel_tok,
            }
            job_order.append(jid)
            while len(job_order) > _MAX_JOB_HISTORY:
                old = job_order.pop(0)
                if jobs.get(old, {}).get("status") != "running":
                    jobs.pop(old, None)

        def _progress(pct: int, stage: str) -> None:
            cancel_tok.check()
            with state_lock:
                j = jobs.get(jid)
                if j is not None:
                    j["progress_pct"] = max(0, min(99, int(pct)))
                    j["stage"] = str(stage)

        def _partial(payload: dict) -> None:
            cancel_tok.check()
            clean_p = _sanitize_json(payload)
            with state_lock:
                j = jobs.get(jid)
                if j is not None and j["status"] == "running":
                    j["partial_result"] = clean_p
                    j["partial_seq"] = int(j["partial_seq"]) + 1

        def _runner() -> None:
            try:
                with bind_cancel_token(cancel_tok):
                    res = fn(_progress, _partial)
                cancel_tok.check()
                clean = _sanitize_json(res)
                with state_lock:
                    j = jobs.get(jid)
                    if j is not None:
                        if cancel_tok.is_cancelled or j["status"] == "cancelled":
                            j["status"] = "cancelled"
                            j["stage"] = "Cancelled."
                            if j["finished_at"] is None:
                                j["finished_at"] = time.monotonic()
                        else:
                            j["status"] = "done"
                            j["progress_pct"] = 100
                            j["stage"] = "Done."
                            j["finished_at"] = time.monotonic()
                            j["result"] = clean
            except JobCancelledError:
                with state_lock:
                    j = jobs.get(jid)
                    if j is not None:
                        j["status"] = "cancelled"
                        j["stage"] = "Cancelled."
                        j["finished_at"] = time.monotonic()
            except HTTPException as exc:
                with state_lock:
                    j = jobs.get(jid)
                    if j is not None:
                        j["status"] = "error"
                        j["error"] = str(exc.detail)
                        j["stage"] = f"Error: {exc.detail}"
                        j["finished_at"] = time.monotonic()
            except Exception as exc:
                if cancel_tok.is_cancelled:
                    with state_lock:
                        j = jobs.get(jid)
                        if j is not None:
                            j["status"] = "cancelled"
                            j["stage"] = "Cancelled."
                            j["finished_at"] = time.monotonic()
                else:
                    with state_lock:
                        j = jobs.get(jid)
                        if j is not None:
                            j["status"] = "error"
                            j["error"] = str(exc)
                            j["stage"] = f"Error: {exc}"
                            j["finished_at"] = time.monotonic()

        executor.submit(_runner)
        return {"job_id": jid, "status": "running", "progress_pct": 0, "stage": initial_stage}

    app.state._start_job = _start_job
    app.state._jobs = jobs
    app.state._workspace = workspace
    app.state._notify_shutdown = _notify_shutdown

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        idx = STATIC_DIR / "index.html"
        if not idx.exists():
            return HTMLResponse("<h1>dropcheck Studio UI assets missing</h1>", status_code=500)
        return HTMLResponse(idx.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "snapshots_count": workspace.count()}

    @app.get("/api/events")
    async def api_events(request: Request, once: bool = False) -> StreamingResponse:
        """Lightweight SSE stream notifying Studio tabs of new CLI/watch/ingest bounces live."""
        async def _stream():
            if shutting_down.is_set():
                return
            rev = await asyncio.to_thread(workspace.revision)
            initial = await asyncio.to_thread(_workspace_event_payload, "ready", rev)
            yield f"event: ready\ndata: {json.dumps(initial)}\n\n"
            if once or shutting_down.is_set():
                return

            loop = asyncio.get_running_loop()
            wake_ev = asyncio.Event()
            sub = (loop, wake_ev)
            with sse_lock:
                sse_subscribers.add(sub)
                last_seq = sse_seq
            last_rev = rev
            last_keepalive = time.monotonic()
            try:
                while not shutting_down.is_set():
                    if await request.is_disconnected():
                        return
                    try:
                        await asyncio.wait_for(wake_ev.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        pass
                    wake_ev.clear()

                    if shutting_down.is_set() or await request.is_disconnected():
                        return

                    cur_rev = await asyncio.to_thread(workspace.revision)
                    with sse_lock:
                        cur_seq = sse_seq
                    if cur_rev != last_rev or cur_seq != last_seq:
                        last_rev = cur_rev
                        last_seq = cur_seq
                        payload = await asyncio.to_thread(_workspace_event_payload, "workspace", cur_rev)
                        yield f"event: workspace\ndata: {json.dumps(payload)}\n\n"
                        last_keepalive = time.monotonic()
                    elif (time.monotonic() - last_keepalive) >= 15.0:
                        yield ": keepalive\n\n"
                        last_keepalive = time.monotonic()
            except asyncio.CancelledError:
                return
            finally:
                with sse_lock:
                    sse_subscribers.discard(sub)

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/jobs/{job_id}")
    def api_job_status(job_id: str) -> dict:
        with state_lock:
            j = jobs.get(job_id)
            if not j:
                raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
            end_t = j["finished_at"] if j["finished_at"] is not None else time.monotonic()
            elapsed = round(max(0.0, end_t - j["started_at"]), 2)
            out: dict[str, Any] = {
                "job_id": j["job_id"],
                "status": j["status"],
                "progress_pct": j["progress_pct"],
                "stage": j["stage"],
                "elapsed_s": elapsed,
            }
            if j["status"] == "running" and j["partial_result"] is not None:
                out["partial_result"] = j["partial_result"]
                out["partial_seq"] = j["partial_seq"]
            elif j["status"] == "done":
                out["result"] = j["result"]
            elif j["status"] == "error":
                out["error"] = j["error"]
            return out

    @app.post("/api/jobs/{job_id}/cancel")
    def api_job_cancel(job_id: str) -> dict:
        with state_lock:
            j = jobs.get(job_id)
            if not j:
                raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
            cancel_tok: CancelToken = j["_cancel"]
        killed = cancel_tok.cancel()
        with state_lock:
            j = jobs.get(job_id)
            if j is not None and j["status"] == "running":
                j["status"] = "cancelled"
                j["stage"] = "Cancelled."
                j["finished_at"] = time.monotonic()
            st = j["status"] if j is not None else "cancelled"
        return {"job_id": job_id, "status": st, "terminated_processes": killed}

    @app.get("/api/grid")
    def api_grid(bpm: float = 138.0) -> dict:
        try:
            return tempo_grid_ms(bpm)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/ref-packs")
    def api_list_ref_packs() -> dict:
        try:
            packs = list_ref_packs()
        except (CorruptRefPacksError, IncompatibleRefPacksVersionError, OSError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return _sanitize_json({"packs": packs, "count": len(packs)})

    @app.post("/api/ref-packs")
    def api_create_ref_pack(payload: RefPackCreatePayload) -> dict:
        try:
            pack = add_ref_pack(
                payload.name,
                payload.folder,
                overwrite=payload.overwrite,
                notes=payload.notes,
            )
        except (InvalidRefPackNameError, InvalidRefPackFolderError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RefPackExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (CorruptRefPacksError, IncompatibleRefPacksVersionError, TimeoutError, OSError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return _sanitize_json(pack)

    @app.delete("/api/ref-packs/{name}")
    def api_delete_ref_pack(name: str) -> dict:
        try:
            removed = remove_ref_pack(name)
        except RefPackNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (CorruptRefPacksError, IncompatibleRefPacksVersionError, TimeoutError, OSError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return _sanitize_json({"removed": True, **removed})

    @app.post("/api/quick")
    async def api_quick(
        target: str = Form("distrokid"),
        bpm: Optional[str] = Form(None),
        drop_bars: int = Form(8),
        check_codecs: bool = Form(True),
        async_job: bool = Form(False),
        master_path: Optional[str] = Form(None),
        refs_dir: Optional[str] = Form(None),
        ref_pack: Optional[str] = Form(None),
        master_file: Optional[UploadFile] = File(None),
        ref_files: list[UploadFile] = File(default=[]),
    ) -> dict:
        req_dir = temp_root / f"quick_{uuid.uuid4().hex[:8]}"
        req_dir.mkdir(parents=True, exist_ok=True)
        try:
            def _stage_files():
                mp = (
                    _save_upload_sync(master_file, req_dir, "master.wav")
                    if master_file and master_file.filename
                    else _resolve_optional_path(master_path)
                )
                if not mp:
                    raise HTTPException(status_code=400, detail="Drop a master audio file (WAV, FLAC, AIFF, or MP3) to analyze.")
                rd = _resolve_optional_path(refs_dir)
                rps: list[Path] = []
                if ref_files:
                    up_refs = req_dir / "refs"
                    up_refs.mkdir(parents=True, exist_ok=True)
                    for uf in ref_files:
                        if uf.filename:
                            rps.append(_save_upload_sync(uf, up_refs, "ref.wav"))
                eff_rd, active_pack = _resolve_web_ref_pack(ref_pack, rd, rps)
                return mp, eff_rd, rps, active_pack

            m_p, r_dir, r_paths, active_pack = await asyncio.to_thread(_stage_files)
            bpm_val = _parse_optional_float(bpm)

            def _work(
                progress_cb: Optional[Callable[[int, str], None]] = None,
                partial_cb: Optional[Callable[[dict], None]] = None,
            ) -> dict:
                try:
                    def _wrapped_partial(p_data: dict) -> None:
                        if partial_cb is not None:
                            if active_pack is not None:
                                p_data = {**p_data, "ref_pack": active_pack}
                            partial_cb(p_data)

                    rep = run_quick_master_check(
                        m_p, target=target, bpm=bpm_val, drop_bars=drop_bars,
                        refs_dir=r_dir, ref_paths=r_paths or None, check_codecs=check_codecs,
                        progress_cb=progress_cb, partial_cb=_wrapped_partial if partial_cb is not None else None,
                    )
                    if active_pack is not None:
                        rep["ref_pack"] = active_pack
                    return rep
                finally:
                    shutil.rmtree(req_dir, ignore_errors=True)

            if async_job:
                return _start_job(_work, initial_stage=f"Queued {m_p.name}...")
            return _sanitize_json(await asyncio.to_thread(_work, None, None))
        except HTTPException:
            shutil.rmtree(req_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(req_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/kb")
    async def api_kb(
        bpm: Optional[str] = Form(None),
        key: Optional[str] = Form(None),
        bass_style: str = Form("rolling_16th"),
        handoff_frac: Optional[str] = Form(None),
        drop_bar: Optional[str] = Form(None),
        drop_bars: int = Form(8),
        async_job: bool = Form(False),
        kick_path: Optional[str] = Form(None),
        bass_path: Optional[str] = Form(None),
        refs_dir: Optional[str] = Form(None),
        kick_file: Optional[UploadFile] = File(None),
        bass_file: Optional[UploadFile] = File(None),
    ) -> dict:
        req_dir = temp_root / f"kb_{uuid.uuid4().hex[:8]}"
        req_dir.mkdir(parents=True, exist_ok=True)
        try:
            def _stage_files():
                kp = _save_upload_sync(kick_file, req_dir, "kick.wav") if kick_file and kick_file.filename else _resolve_optional_path(kick_path)
                bp = _save_upload_sync(bass_file, req_dir, "bass.wav") if bass_file and bass_file.filename else _resolve_optional_path(bass_path)
                if not kp or not bp:
                    raise HTTPException(status_code=400, detail="Drop both Kick and Bass audio files (or provide local paths).")
                rd = _resolve_optional_path(refs_dir)
                return kp, bp, rd

            k_p, b_p, r_dir = await asyncio.to_thread(_stage_files)
            bpm_val = _parse_optional_float(bpm)
            hf_val = _parse_optional_float(handoff_frac)
            dbar_val = _parse_optional_int(drop_bar)
            if bpm_val is not None and (not math.isfinite(bpm_val) or bpm_val <= 0.0):
                raise HTTPException(status_code=400, detail=f"bpm must be positive, got {bpm_val}")
            if dbar_val is not None and dbar_val < 1:
                raise HTTPException(status_code=400, detail=f"drop_bar must be >= 1, got {dbar_val}")
            if drop_bars < 1:
                raise HTTPException(status_code=400, detail=f"drop_bars must be >= 1, got {drop_bars}")

            def _work(
                progress_cb: Optional[Callable[[int, str], None]] = None,
                _partial_cb: Optional[Callable[[dict], None]] = None,
            ) -> dict:
                try:
                    def _kb_progress(pct: int, stage: str) -> None:
                        if progress_cb is not None:
                            progress_cb(min(86, int(pct)), stage)

                    rep = run_kb_check(
                        k_p, b_p, bpm=bpm_val, key=(key or "").strip() or None,
                        drop_bar=dbar_val, drop_bars=drop_bars,
                        refs_dir=r_dir, bass_style=bass_style, handoff_frac=hf_val,
                        include_waveform=True, include_preview_buffers=False,
                        progress_cb=_kb_progress,
                    )
                    if progress_cb is not None:
                        progress_cb(90, "Rendering Original, Delay Nudge, Polarity Flip & All-Pass audition loops...")
                    win = rep.get("window") or {}
                    if win.get("mode") == "full_clip":
                        k_win = load_audio(k_p, sr=DEFAULT_SR)
                        b_win = load_audio(b_p, sr=DEFAULT_SR)
                    else:
                        w_start = float(win.get("start_s", 0.0))
                        w_dur = float(win.get("dur_s", 0.0))
                        k_win = load_audio(
                            k_p, sr=DEFAULT_SR, start_s=w_start, dur_s=w_dur if w_dur > 0.0 else None
                        )
                        b_win = load_audio(
                            b_p, sr=DEFAULT_SR, start_s=w_start, dur_s=w_dur if w_dur > 0.0 else None
                        )
                    ph = rep["phase"]
                    bufs = render_kb_audition_buffers(
                        k_win,
                        b_win,
                        bpm=rep["bpm"],
                        fix_nudge_ms=ph["fix_nudge_ms"],
                        fix_shift_deg=ph["fix_shift_deg"],
                        f0_hz=ph["primary_f0_hz"],
                        sr=DEFAULT_SR,
                        n_bars=2,
                    )
                    if isinstance(bufs, dict) and bufs:
                        pid = f"kbp_{uuid.uuid4().hex[:8]}"
                        pdir = temp_root / pid
                        pdir.mkdir(parents=True, exist_ok=True)
                        for name, arr in bufs.items():
                            write_pcm24_wav(pdir / f"{name}.wav", arr, sr=DEFAULT_SR)
                        with state_lock:
                            kb_previews[pid] = pdir
                            kb_preview_order.append(pid)
                            while len(kb_preview_order) > _MAX_PREVIEW_SESSIONS:
                                old_pid = kb_preview_order.pop(0)
                                old_dir = kb_previews.pop(old_pid, None)
                                if old_dir:
                                    shutil.rmtree(old_dir, ignore_errors=True)
                        nudge_ms = float(ph["fix_nudge_ms"])
                        shift_deg = float(ph["fix_shift_deg"])
                        f0_val = float(ph["primary_f0_hz"])
                        rep["preview"] = {
                            "session_id": pid,
                            "fix_nudge_ms": ph["fix_nudge_ms"],
                            "fix_shift_deg": ph["fix_shift_deg"],
                            "primary_f0_hz": ph["primary_f0_hz"],
                            "tracks": {
                                "original": f"/api/kb/{pid}/audio/original",
                                "fixed": f"/api/kb/{pid}/audio/fixed",
                                "kick": f"/api/kb/{pid}/audio/kick",
                                "bass": f"/api/kb/{pid}/audio/bass",
                            },
                            "candidates": {
                                "original": {
                                    "track": "original",
                                    "label": "Original",
                                    "url": f"/api/kb/{pid}/audio/original",
                                    "description": "Unmodified Kick + Bass sum (reference baseline)",
                                },
                                "delay_nudge": {
                                    "track": "delay_nudge",
                                    "label": f"Delay Nudge ({nudge_ms:+.2f} ms)",
                                    "url": f"/api/kb/{pid}/audio/delay_nudge",
                                    "fix_nudge_ms": ph["fix_nudge_ms"],
                                    "description": "Pure-linear time delay shift on bass stem",
                                },
                                "polarity_flip": {
                                    "track": "polarity_flip",
                                    "label": "Polarity Flip (180°)",
                                    "url": f"/api/kb/{pid}/audio/polarity_flip",
                                    "description": "Pure-linear -1.0 sign inversion on bass stem",
                                },
                                "allpass": {
                                    "track": "allpass",
                                    "label": f"All-Pass ({shift_deg:+.1f}° @ {f0_val:.1f} Hz)",
                                    "url": f"/api/kb/{pid}/audio/allpass",
                                    "fix_shift_deg": ph["fix_shift_deg"],
                                    "f0_hz": ph["primary_f0_hz"],
                                    "description": "Pure-linear flat-magnitude (|H(f)| = 1.0) all-pass phase rotation at f0",
                                },
                            },
                        }
                    return rep
                finally:
                    shutil.rmtree(req_dir, ignore_errors=True)

            if async_job:
                return _start_job(_work, initial_stage="Queued Kick + Bass phase analysis...")
            return _sanitize_json(await asyncio.to_thread(_work, None, None))
        except HTTPException:
            shutil.rmtree(req_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(req_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/kb/{preview_id}/audio/{track}")
    def api_kb_preview_audio(preview_id: str, track: str) -> FileResponse:
        with state_lock:
            pdir = kb_previews.get(preview_id)
        if not pdir or not pdir.exists():
            raise HTTPException(status_code=404, detail="Preview session expired")
        safe = track.strip().lower()
        if safe not in ("original", "fixed", "delay_nudge", "polarity_flip", "allpass", "kick", "bass"):
            raise HTTPException(status_code=400, detail=f"Invalid preview track: {track}")
        fname = "delay_nudge.wav" if safe == "fixed" else f"{safe}.wav"
        fp = pdir / fname
        if safe == "fixed" and not fp.exists():
            fp = pdir / "fixed.wav"
        if not fp.exists():
            raise HTTPException(status_code=404, detail="Preview WAV not found")
        return FileResponse(str(fp), media_type="audio/wav", filename=f"kb_{safe}.wav")

    @app.post("/api/audit")
    async def api_audit(
        bpm: Optional[str] = Form(None),
        label: Optional[str] = Form(None),
        key: Optional[str] = Form(None),
        bass_style: str = Form("rolling_16th"),
        drop_bar: Optional[str] = Form(None),
        drop_bars: int = Form(8),
        profile: str = Form("club"),
        limiter_gain: Optional[str] = Form(None),
        limiter_ceiling: float = Form(0.0),
        stem_roles: Optional[str] = Form(None),
        async_job: bool = Form(False),
        stems_dir: Optional[str] = Form(None),
        master_path: Optional[str] = Form(None),
        premaster_path: Optional[str] = Form(None),
        refs_dir: Optional[str] = Form(None),
        ref_pack: Optional[str] = Form(None),
        stem_files: list[UploadFile] = File(default=[]),
        ref_files: list[UploadFile] = File(default=[]),
        master_file: Optional[UploadFile] = File(None),
        premaster_file: Optional[UploadFile] = File(None),
    ) -> dict:
        req_dir = temp_root / f"audit_{uuid.uuid4().hex[:8]}"
        req_dir.mkdir(parents=True, exist_ok=True)
        try:
            def _stage_files():
                sd = _resolve_optional_path(stems_dir)
                uploaded_stems = False
                if stem_files:
                    up_stems = req_dir / "stems"
                    up_stems.mkdir(parents=True, exist_ok=True)
                    saved_any = False
                    for uf in stem_files:
                        if uf.filename:
                            _save_upload_sync(uf, up_stems, "stem.wav")
                            saved_any = True
                    if saved_any:
                        sd = up_stems
                        uploaded_stems = True
                uploaded_master = bool(master_file and master_file.filename)
                mp = _save_upload_sync(master_file, req_dir, "master.wav") if uploaded_master else _resolve_optional_path(master_path)
                pp = _save_upload_sync(premaster_file, req_dir, "premaster.wav") if premaster_file and premaster_file.filename else _resolve_optional_path(premaster_path)
                rd = _resolve_optional_path(refs_dir)
                rps: list[Path] = []
                if ref_files:
                    up_refs = req_dir / "refs"
                    up_refs.mkdir(parents=True, exist_ok=True)
                    for uf in ref_files:
                        if uf.filename:
                            rps.append(_save_upload_sync(uf, up_refs, "ref.wav"))
                eff_rd, active_pack = _resolve_web_ref_pack(ref_pack, rd, rps)
                if not sd and not mp:
                    raise HTTPException(status_code=400, detail="Provide at least stems (files/folder) or a master file.")
                persist_master = None if uploaded_master else mp
                persist_stems = None if uploaded_stems else sd
                return sd, mp, pp, eff_rd, rps, active_pack, persist_master, persist_stems

            s_dir, m_p, pre_p, r_dir, r_paths, active_pack, persist_master, persist_stems = await asyncio.to_thread(_stage_files)

            role_overrides: dict[str, str] | None = None
            if stem_roles and stem_roles.strip():
                try:
                    parsed = json.loads(stem_roles)
                    if isinstance(parsed, dict):
                        role_overrides = {str(k): str(v) for k, v in parsed.items()}
                except json.JSONDecodeError as exc:
                    raise HTTPException(status_code=400, detail=f"Invalid stem_roles JSON: {exc}") from exc

            bpm_val = _parse_optional_float(bpm)
            dbar_val = _parse_optional_int(drop_bar)
            lg_val = _parse_optional_float(limiter_gain)

            def _work(
                progress_cb: Optional[Callable[[int, str], None]] = None,
                _partial_cb: Optional[Callable[[dict], None]] = None,
            ) -> dict:
                try:
                    rep = run_mix_audit(
                        bpm=bpm_val, stems_dir=s_dir, master_path=m_p, premaster_path=pre_p,
                        role_overrides=role_overrides, bass_style=bass_style,
                        key=(key or "").strip() or None,
                        drop_bar=dbar_val, drop_bars=drop_bars, refs_dir=r_dir, ref_paths=r_paths or None,
                        profile=profile, limiter_gain_db=lg_val, limiter_ceiling_db=limiter_ceiling,
                        progress_cb=progress_cb,
                    )
                    if active_pack is not None:
                        rep["ref_pack"] = active_pack
                    inferred = (label or "").strip() or (m_p.stem if m_p else (s_dir.name if s_dir else ""))
                    entry = workspace.append_snapshot(
                        rep,
                        label=inferred or None,
                        source="ui",
                        master_path=persist_master,
                        stems_dir=persist_stems,
                        auto_diff=True,
                    )
                    _notify_workspace_change()
                    rep["snapshot_id"] = entry["id"]
                    rep["snapshot_label"] = entry["label"]
                    if entry.get("diff_vs_prev") is not None:
                        rep["prev_label"] = entry.get("prev_label")
                        rep["diff_vs_prev"] = entry["diff_vs_prev"]
                    return rep
                finally:
                    shutil.rmtree(req_dir, ignore_errors=True)

            if async_job:
                return _start_job(_work, initial_stage="Queued full mix & stem audit...")
            return _sanitize_json(await asyncio.to_thread(_work, None, None))
        except HTTPException:
            shutil.rmtree(req_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(req_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/ingest")
    async def api_ingest(payload: IngestPayload) -> dict:
        """Strictly black-box localhost ingest endpoint for external DAW render hooks, scripts, or `dropcheck watch`."""
        m_p = _resolve_optional_path(payload.master_path)
        s_dir = _resolve_optional_path(payload.stems_dir)
        pre_p = _resolve_optional_path(payload.premaster_path)
        r_dir = _resolve_optional_path(payload.refs_dir)
        r_dir, active_pack = _resolve_web_ref_pack(payload.ref_pack, r_dir, [])
        if not m_p and not s_dir:
            raise HTTPException(status_code=400, detail="Provide at least master_path or stems_dir.")
        if m_p is not None and not m_p.is_file():
            raise HTTPException(status_code=400, detail=f"master_path is not a file: {m_p}")
        if s_dir is not None and not s_dir.is_dir():
            raise HTTPException(status_code=400, detail=f"stems_dir is not a directory: {s_dir}")

        def _work(
            progress_cb: Optional[Callable[[int, str], None]] = None,
            _partial_cb: Optional[Callable[[dict], None]] = None,
        ) -> dict:
            rep = run_mix_audit(
                bpm=payload.bpm,
                stems_dir=s_dir,
                master_path=m_p,
                premaster_path=pre_p,
                bass_style=payload.bass_style,
                key=(payload.key or "").strip() or None,
                drop_bar=payload.drop_bar,
                drop_bars=payload.drop_bars,
                refs_dir=r_dir,
                profile=payload.profile,
                limiter_gain_db=payload.limiter_gain,
                limiter_ceiling_db=payload.limiter_ceiling,
                progress_cb=progress_cb,
            )
            if active_pack is not None:
                rep["ref_pack"] = active_pack
            entry = workspace.append_snapshot(
                rep,
                label=payload.label,
                source=(payload.source or "ingest").strip() or "ingest",
                master_path=m_p,
                stems_dir=s_dir,
                auto_diff=True,
            )
            _notify_workspace_change()
            return {
                "snapshot_id": entry["id"],
                "snapshot_label": entry["label"],
                "prev_snapshot_id": entry.get("prev_snapshot_id"),
                "prev_label": entry.get("prev_label"),
                "diff_vs_prev": entry.get("diff_vs_prev"),
                "summary": workspace.summarize(entry),
                "report": entry["report"],
            }

        if payload.async_job:
            lbl = payload.label or (m_p.stem if m_p else (s_dir.name if s_dir else "bounce"))
            return _start_job(_work, initial_stage=f"Ingesting {lbl}...")
        try:
            return _sanitize_json(await asyncio.to_thread(_work, None, None))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/snapshots")
    @app.get("/api/workspace/snapshots")
    def api_snapshots() -> list[dict]:
        return _sanitize_json(workspace.list_summaries())

    @app.get("/api/snapshots/{snap_id}")
    def api_get_snapshot(snap_id: str) -> dict:
        s = workspace.get_snapshot(snap_id)
        if not s:
            raise HTTPException(status_code=404, detail=f"Snapshot not found: {snap_id}")
        return _sanitize_json(s)

    @app.delete("/api/snapshots/{snap_id}")
    def api_delete_snapshot(snap_id: str) -> dict:
        deleted, remaining = workspace.delete_snapshot(snap_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Snapshot not found: {snap_id}")
        _notify_workspace_change()
        return {"deleted": snap_id, "remaining": remaining}

    @app.post("/api/diff")
    def api_diff(payload: DiffPayload) -> dict:
        old_rep = payload.old_report
        new_rep = payload.new_report
        if payload.old_id:
            s_old = workspace.get_snapshot(payload.old_id)
            if not s_old:
                raise HTTPException(status_code=404, detail=f"Snapshot not found: {payload.old_id}")
            old_rep = s_old["report"]
        if payload.new_id:
            s_new = workspace.get_snapshot(payload.new_id)
            if not s_new:
                raise HTTPException(status_code=404, detail=f"Snapshot not found: {payload.new_id}")
            new_rep = s_new["report"]
        if not old_rep or not new_rep:
            raise HTTPException(status_code=400, detail="Provide two snapshot IDs or two audit reports.")
        return _sanitize_json(diff_audits(old_rep, new_rep))

    @app.post("/api/release")
    async def api_release(
        target: str = Form("distrokid"),
        check_codecs: bool = Form(True),
        master_path: Optional[str] = Form(None),
        master_file: Optional[UploadFile] = File(None),
    ) -> dict:
        req_dir = temp_root / f"rel_{uuid.uuid4().hex[:8]}"
        req_dir.mkdir(parents=True, exist_ok=True)
        try:
            def _work() -> dict:
                try:
                    mp = _save_upload_sync(master_file, req_dir, "master.wav") if master_file and master_file.filename else _resolve_optional_path(master_path)
                    if not mp:
                        raise HTTPException(status_code=400, detail="Provide a master file (upload or local path).")
                    return check_release_readiness(mp, target=target, check_codecs=check_codecs)
                finally:
                    shutil.rmtree(req_dir, ignore_errors=True)

            return _sanitize_json(await asyncio.to_thread(_work))
        except HTTPException:
            shutil.rmtree(req_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(req_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/ab/create")
    async def api_ab_create(
        bpm: Optional[str] = Form(None),
        mode: str = Form("linear115"),
        clip_bars: int = Form(8),
        seed: Optional[str] = Form(None),
        async_job: bool = Form(False),
        local_paths: Optional[str] = Form(None),
        files: list[UploadFile] = File(default=[]),
    ) -> dict:
        sid = f"ab_{uuid.uuid4().hex[:8]}"
        sess_dir = temp_root / sid
        up_dir = sess_dir / "_uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        try:
            bpm_val = _parse_optional_float(bpm)
            seed_val = _parse_optional_int(seed)

            def _stage_files() -> list[tuple[str, Path, float | None]]:
                trks: list[tuple[str, Path, float | None]] = []
                for uf in files:
                    if uf.filename:
                        saved = _save_upload_sync(uf, up_dir, "clip.wav")
                        trks.append((Path(uf.filename).stem, saved, bpm_val))
                if local_paths:
                    for raw in local_paths.replace(",", "\n").splitlines():
                        line = raw.strip()
                        if not line:
                            continue
                        p = Path(line).expanduser()
                        if not p.exists():
                            raise HTTPException(status_code=400, detail=f"Path not found: {p}")
                        if p.is_dir():
                            for fp in sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() in AUDIO_EXTS):
                                trks.append((fp.stem, fp, bpm_val))
                        elif p.is_file():
                            trks.append((p.stem, p, bpm_val))
                if len(trks) < 2:
                    raise HTTPException(status_code=400, detail="Drop at least 2 tracks to start a Blind A/B session.")
                return trks

            tracks = await asyncio.to_thread(_stage_files)

            def _work(
                progress_cb: Optional[Callable[[int, str], None]] = None,
                _partial_cb: Optional[Callable[[dict], None]] = None,
            ) -> dict:
                try:
                    out_dir = sess_dir / "pack"
                    create_blind_session(
                        tracks, out_dir=out_dir, mode=mode, clip_bars=clip_bars, seed=seed_val,
                        write_scan_wav=False, progress_cb=progress_cb,
                    )
                    shutil.rmtree(up_dir, ignore_errors=True)
                    with state_lock:
                        ab_sessions[sid] = out_dir
                        ab_session_order.append(sid)
                        while len(ab_session_order) > _MAX_AB_SESSIONS:
                            old_sid = ab_session_order.pop(0)
                            old_dir = ab_sessions.pop(old_sid, None)
                            if old_dir:
                                shutil.rmtree(old_dir.parent, ignore_errors=True)

                    spoiler = json.loads((out_dir / ".spoiler_key.json").read_text())
                    anon_slots = [
                        {
                            "slot": e["slot"],
                            "dur_s": e["dur_s"],
                            "peak_dbfs": e["peak_dbfs"],
                            "audio_url": f"/api/ab/{sid}/audio/{e['slot']}",
                        }
                        for e in spoiler["entries"]
                    ]
                    return {
                        "session_id": sid,
                        "mode": spoiler["mode"],
                        "target_lufs": spoiler["target_lufs"],
                        "headroom_trim_db": spoiler.get("headroom_trim_db", 0.0),
                        "clip_bars": spoiler["clip_bars"],
                        "slots": anon_slots,
                    }
                except Exception:
                    shutil.rmtree(sess_dir, ignore_errors=True)
                    raise

            if async_job:
                return _start_job(_work, initial_stage=f"Queued {len(tracks)} tracks for Blind A/B...")
            return _sanitize_json(await asyncio.to_thread(_work, None, None))
        except HTTPException:
            shutil.rmtree(sess_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(sess_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/ab/from-snapshots")
    async def api_ab_from_snapshots(payload: AutoAbPayload) -> dict:
        """Auto-Blind-A/B Queue: load the latest 2-4 ingested bounces into an anonymous Blind A/B deck (ZERO spoilers)."""
        if payload.mode not in ("linear115", "drop7"):
            raise HTTPException(status_code=400, detail=f"mode must be 'linear115' or 'drop7', got {payload.mode!r}")
        if not (1 <= payload.clip_bars <= 32):
            raise HTTPException(status_code=400, detail="clip_bars must be between 1 and 32.")
        if payload.snapshot_ids is not None:
            if not (2 <= len(payload.snapshot_ids) <= 12):
                raise HTTPException(status_code=400, detail="Provide between 2 and 12 snapshot_ids.")
        elif not (2 <= payload.count <= 4):
            raise HTTPException(status_code=400, detail="count must be between 2 and 4.")
        try:
            selected = workspace.latest_ab_eligible_snapshots(
                count=payload.count,
                snapshot_ids=payload.snapshot_ids,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            if payload.snapshot_ids is None:
                logger.warning("Anonymous Blind A/B snapshot selection failed: %s", exc, exc_info=True)
                raise HTTPException(status_code=400, detail=_ANON_AB_GENERIC_ERROR) from exc
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            if payload.snapshot_ids is None:
                logger.warning("Anonymous Blind A/B snapshot selection failed: %s", exc, exc_info=True)
                raise HTTPException(status_code=400, detail=_ANON_AB_GENERIC_ERROR) from exc
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if len(selected) < 2:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Need at least 2 ingested bounces with audio files still on disk to build a Blind A/B queue "
                    f"(found {len(selected)}). Run `dropcheck watch <folder>` or `dropcheck audit --save-workspace`."
                ),
            )

        sid = f"ab_{uuid.uuid4().hex[:8]}"
        sess_dir = temp_root / sid
        tracks: list[tuple[str, Path, float | None]] = []
        used_paths: set[Path] = set()
        exceeded_failures: list[tuple[dict, str, int | None]] = []
        for s in selected:
            rep = s.get("report") or {}
            ab_path, ab_source = workspace.resolve_ab_audio(s)
            if ab_path is None:
                if payload.snapshot_ids is None:
                    detail_msg = "One of the queued bounces has no readable cached clip or master audio file on disk."
                else:
                    detail_msg = f"Snapshot '{s.get('label', s.get('id'))}' has no readable cached clip or master audio file on disk."
                raise HTTPException(
                    status_code=400,
                    detail=detail_msg,
                )
            if rep.get("bpm_confident") is False:
                snap_bpm = None
            else:
                snap_bpm = rep.get("bpm") or s.get("cached_clip_bpm")

            cached_bars = s.get("cached_clip_bars")
            cached_dur_s = s.get("cached_clip_dur_s")
            cached_bars_f: float | None = (
                float(cached_bars)
                if (
                    isinstance(cached_bars, (int, float))
                    and not isinstance(cached_bars, bool)
                    and math.isfinite(cached_bars)
                    and cached_bars > 0
                )
                else None
            )
            cached_dur_f: float | None = (
                float(cached_dur_s)
                if (
                    isinstance(cached_dur_s, (int, float))
                    and not isinstance(cached_dur_s, bool)
                    and math.isfinite(cached_dur_s)
                    and cached_dur_s > 0
                )
                else None
            )
            bars_exceeded = cached_bars_f is not None and payload.clip_bars > cached_bars_f
            dur_exceeded = False
            ref_bpm: float | None = None
            if cached_dur_f is not None:
                ref_bpm = (
                    float(snap_bpm)
                    if (
                        isinstance(snap_bpm, (int, float))
                        and not isinstance(snap_bpm, bool)
                        and math.isfinite(snap_bpm)
                        and snap_bpm > 0
                    )
                    else (132.0 if s.get("cached_clip_bpm_source") == "default_132" else None)
                )
                if ref_bpm is not None:
                    needed_s = payload.clip_bars * 4.0 * 60.0 / ref_bpm
                    if needed_s > cached_dur_f + 0.15:
                        dur_exceeded = True

            if ab_source == "cached_clip" and not s.get("cached_clip_full_source", False) and (bars_exceeded or dur_exceeded):
                # Requested more bars/duration than the truncated cached clip holds: use unmodified live master only if non-stale & unique
                raw_master = s.get("master_path")
                live_master: Path | None = None
                if raw_master and isinstance(raw_master, str):
                    try:
                        cand = Path(raw_master).expanduser()
                        if cand.is_file():
                            live_master = cand.resolve()
                    except (OSError, ValueError, RuntimeError):
                        live_master = None
                other_masters: set[Path] = set()
                for other in selected:
                    if other["id"] == s["id"] or not other.get("master_path"):
                        continue
                    try:
                        other_masters.add(Path(other["master_path"]).expanduser().resolve())
                    except (OSError, ValueError, RuntimeError):
                        pass
                if (
                    live_master is not None
                    and not is_master_stale(s)
                    and live_master not in used_paths
                    and live_master not in other_masters
                ):
                    ab_path = live_master
                else:
                    lim_desc = f"{cached_bars_f:g} bars" if cached_bars_f is not None else "cached window"
                    if cached_dur_f is not None:
                        lim_desc = f"{lim_desc} / {cached_dur_f:.1f}s"
                    caps: list[int] = []
                    if cached_bars_f is not None:
                        caps.append(math.floor(cached_bars_f))
                    if cached_dur_f is not None and ref_bpm is not None:
                        dur_bars = cached_dur_f * ref_bpm / 240.0
                        if math.isfinite(dur_bars):
                            caps.append(math.floor(dur_bars))
                    bounce_cap = min(caps) if caps else None
                    exceeded_failures.append((s, lim_desc, bounce_cap))
                    continue
            if ab_path in used_paths:
                raise HTTPException(
                    status_code=400,
                    detail="Selected snapshots resolve to duplicate audio files on disk; choose distinct bounces.",
                )
            used_paths.add(ab_path)
            tracks.append((str(s["label"]), ab_path, float(snap_bpm) if snap_bpm else None))

        if exceeded_failures:
            if payload.snapshot_ids is None:
                known_caps = [(cap, lim) for _, lim, cap in exceeded_failures if cap is not None]
                if known_caps:
                    min_cap, tight_lim_desc = min(known_caps, key=lambda x: x[0])
                else:
                    min_cap = None
                    tight_lim_desc = exceeded_failures[0][1]
                max_bars_hint = (
                    f" Lower Drop Clip Length (bars) to {min_cap} or fewer to compare via cached clips."
                    if (min_cap is not None and 1 <= min_cap < payload.clip_bars)
                    else ""
                )
                detail_msg = (
                    f"Requested clip_bars={payload.clip_bars} exceeds cached clip length ({tight_lim_desc}) "
                    f"for a queued bounce whose original master is stale or unavailable.{max_bars_hint}"
                )
            else:
                first_s, first_lim_desc, _ = exceeded_failures[0]
                detail_msg = (
                    f"Requested clip_bars={payload.clip_bars} exceeds cached clip length ({first_lim_desc}) "
                    f"for snapshot '{first_s.get('label', first_s.get('id'))}' whose original master is stale or unavailable."
                )
            raise HTTPException(
                status_code=400,
                detail=detail_msg,
            )

        def _work(
            progress_cb: Optional[Callable[[int, str], None]] = None,
            _partial_cb: Optional[Callable[[dict], None]] = None,
        ) -> dict:
            try:
                out_dir = sess_dir / "pack"
                create_blind_session(
                    tracks,
                    out_dir=out_dir,
                    mode=payload.mode,
                    clip_bars=payload.clip_bars,
                    seed=payload.seed,
                    write_scan_wav=False,
                    progress_cb=progress_cb,
                )
                with state_lock:
                    ab_sessions[sid] = out_dir
                    ab_session_order.append(sid)
                    while len(ab_session_order) > _MAX_AB_SESSIONS:
                        old_sid = ab_session_order.pop(0)
                        old_dir = ab_sessions.pop(old_sid, None)
                        if old_dir:
                            shutil.rmtree(old_dir.parent, ignore_errors=True)

                spoiler = json.loads((out_dir / ".spoiler_key.json").read_text())
                anon_slots = [
                    {
                        "slot": e["slot"],
                        "dur_s": e["dur_s"],
                        "peak_dbfs": e["peak_dbfs"],
                        "audio_url": f"/api/ab/{sid}/audio/{e['slot']}",
                    }
                    for e in spoiler["entries"]
                ]
                return {
                    "session_id": sid,
                    "mode": spoiler["mode"],
                    "target_lufs": spoiler["target_lufs"],
                    "headroom_trim_db": spoiler.get("headroom_trim_db", 0.0),
                    "clip_bars": spoiler["clip_bars"],
                    "n_queued": len(anon_slots),
                    "slots": anon_slots,
                }
            except (JobCancelledError, HTTPException):
                shutil.rmtree(sess_dir, ignore_errors=True)
                raise
            except Exception as exc:
                shutil.rmtree(sess_dir, ignore_errors=True)
                if payload.snapshot_ids is None:
                    logger.warning("Anonymous Blind A/B queue build failed: %s", exc, exc_info=True)
                    raise HTTPException(status_code=400, detail=_ANON_AB_GENERIC_ERROR) from exc
                raise

        if payload.async_job:
            return _start_job(_work, initial_stage=f"Queueing {len(tracks)} anonymous bounces for Blind A/B...")
        try:
            return _sanitize_json(await asyncio.to_thread(_work, None, None))
        except HTTPException:
            raise
        except Exception as exc:
            if payload.snapshot_ids is None:
                logger.warning("Anonymous Blind A/B queue build failed: %s", exc, exc_info=True)
                raise HTTPException(status_code=400, detail=_ANON_AB_GENERIC_ERROR) from exc
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/ab/{session_id}/audio/{slot}")
    def api_ab_audio(session_id: str, slot: str) -> FileResponse:
        with state_lock:
            out_dir = ab_sessions.get(session_id)
        if not out_dir or not out_dir.exists():
            raise HTTPException(status_code=404, detail="Blind session not found")
        code = slot.strip().upper()
        if not re.fullmatch(r"[A-Z]{1,2}", code):
            raise HTTPException(status_code=400, detail=f"Invalid slot code: {slot}")
        matches = [p for p in out_dir.iterdir() if p.is_file() and p.name.endswith(f"_{code}.wav")]
        if not matches:
            raise HTTPException(status_code=404, detail=f"Slot {code} not found")
        return FileResponse(str(matches[0]), media_type="audio/wav", filename=f"blind_{code}.wav")

    @app.post("/api/ab/{session_id}/reveal")
    def api_ab_reveal(session_id: str, payload: RevealPayload) -> dict:
        with state_lock:
            out_dir = ab_sessions.get(session_id)
        if not out_dir or not out_dir.exists():
            raise HTTPException(status_code=404, detail="Blind session not found")
        lines = ["slot\tverdict\tnotes"]
        for slot, item in payload.verdicts.items():
            v = item.verdict.strip().lower()
            if v in ("pass", "veto"):
                lines.append(f"{slot.strip().upper()}\t{v}\t{item.notes.replace(chr(9), ' ').strip()}")
        v_path = out_dir / "verdicts_ui.tsv"
        v_path.write_text("\n".join(lines) + "\n")
        return _sanitize_json(reveal_blind_session(out_dir, verdicts_path=v_path))

    return app
