"""Localhost-only FastAPI backend for dropcheck Studio UI & Blind A/B Listening Room."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from dropcheck import __version__
from dropcheck.core.beatgrid import tempo_grid_ms
from dropcheck.core.blind_ab import create_blind_session, reveal_blind_session
from dropcheck.core.diff import diff_audits
from dropcheck.core.master_qc import check_release_readiness
from dropcheck.core.pipeline import AUDIO_EXTS, run_kb_check, run_mix_audit

STATIC_DIR = Path(__file__).resolve().parent / "static"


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


def _save_upload(upload: UploadFile, dst_dir: Path, fallback_name: str) -> Path:
    safe_name = Path(upload.filename or fallback_name).name
    dst = dst_dir / safe_name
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


def create_app(workspace_dir: Path | None = None) -> FastAPI:
    """Create a self-contained localhost FastAPI app with isolated temp session storage."""
    app = FastAPI(
        title="dropcheck Studio",
        version=__version__,
        description="Local acoustic forensics, Blind A/B Listening Room, and DistroKid release QC.",
    )
    work_root = Path(workspace_dir) if workspace_dir else Path(tempfile.mkdtemp(prefix="dropcheck_ui_"))
    work_root.mkdir(parents=True, exist_ok=True)

    snapshots: dict[str, dict] = {}
    ab_sessions: dict[str, Path] = {}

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
        return {"status": "ok", "version": __version__}

    @app.get("/api/grid")
    def api_grid(bpm: float = 142.0) -> dict:
        try:
            return tempo_grid_ms(bpm)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/kb")
    async def api_kb(
        bpm: float = Form(...),
        key: Optional[str] = Form(None),
        drop_bar: Optional[int] = Form(None),
        drop_bars: int = Form(8),
        kick_path: Optional[str] = Form(None),
        bass_path: Optional[str] = Form(None),
        refs_dir: Optional[str] = Form(None),
        kick_file: Optional[UploadFile] = File(None),
        bass_file: Optional[UploadFile] = File(None),
    ) -> dict:
        req_dir = work_root / f"kb_{uuid.uuid4().hex[:8]}"
        req_dir.mkdir(parents=True, exist_ok=True)
        try:
            k_p = _save_upload(kick_file, req_dir, "kick.wav") if kick_file and kick_file.filename else _resolve_optional_path(kick_path)
            b_p = _save_upload(bass_file, req_dir, "bass.wav") if bass_file and bass_file.filename else _resolve_optional_path(bass_path)
            if not k_p or not b_p:
                raise HTTPException(status_code=400, detail="Provide both kick and bass audio (upload or local file path).")
            r_dir = _resolve_optional_path(refs_dir)
            return run_kb_check(
                k_p, b_p, bpm=bpm, key=key or None, drop_bar=drop_bar, drop_bars=drop_bars,
                refs_dir=r_dir, include_waveform=True,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            shutil.rmtree(req_dir, ignore_errors=True)

    @app.post("/api/audit")
    async def api_audit(
        bpm: float = Form(...),
        label: Optional[str] = Form(None),
        key: Optional[str] = Form(None),
        drop_bar: Optional[int] = Form(None),
        drop_bars: int = Form(8),
        profile: str = Form("club"),
        limiter_gain: Optional[float] = Form(None),
        limiter_ceiling: float = Form(0.0),
        stems_dir: Optional[str] = Form(None),
        master_path: Optional[str] = Form(None),
        premaster_path: Optional[str] = Form(None),
        refs_dir: Optional[str] = Form(None),
        stem_files: list[UploadFile] = File(default=[]),
        master_file: Optional[UploadFile] = File(None),
        premaster_file: Optional[UploadFile] = File(None),
    ) -> dict:
        req_dir = work_root / f"audit_{uuid.uuid4().hex[:8]}"
        req_dir.mkdir(parents=True, exist_ok=True)
        try:
            s_dir = _resolve_optional_path(stems_dir)
            if stem_files:
                up_stems = req_dir / "stems"
                up_stems.mkdir(parents=True, exist_ok=True)
                saved_any = False
                for uf in stem_files:
                    if uf.filename:
                        _save_upload(uf, up_stems, "stem.wav")
                        saved_any = True
                if saved_any:
                    s_dir = up_stems
            m_p = _save_upload(master_file, req_dir, "master.wav") if master_file and master_file.filename else _resolve_optional_path(master_path)
            pre_p = _save_upload(premaster_file, req_dir, "premaster.wav") if premaster_file and premaster_file.filename else _resolve_optional_path(premaster_path)
            r_dir = _resolve_optional_path(refs_dir)
            if not s_dir and not m_p:
                raise HTTPException(status_code=400, detail="Provide at least a stems folder/upload or a master file.")

            rep = run_mix_audit(
                bpm=bpm, stems_dir=s_dir, master_path=m_p, premaster_path=pre_p,
                key=key or None, drop_bar=drop_bar, drop_bars=drop_bars, refs_dir=r_dir,
                profile=profile, limiter_gain_db=limiter_gain, limiter_ceiling_db=limiter_ceiling,
            )
            snap_id = f"snap_{len(snapshots) + 1:02d}_{uuid.uuid4().hex[:4]}"
            snap_label = (label or "").strip() or (m_p.stem if m_p else (s_dir.name if s_dir else snap_id))
            snapshots[snap_id] = {
                "id": snap_id,
                "label": snap_label,
                "created_at": round(time.time(), 1),
                "report": rep,
            }
            rep["snapshot_id"] = snap_id
            rep["snapshot_label"] = snap_label
            return rep
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            shutil.rmtree(req_dir, ignore_errors=True)

    @app.get("/api/snapshots")
    def api_snapshots() -> list[dict]:
        return [
            {
                "id": s["id"],
                "label": s["label"],
                "created_at": s["created_at"],
                "lufs": (s["report"].get("master_ebur128") or {}).get("lufs"),
                "handoff_deg": (s["report"].get("phase") or {}).get("handoff_phase_deg"),
                "peak_gr_db": (s["report"].get("limiter_gr") or {}).get("peak_gr_db"),
            }
            for s in snapshots.values()
        ]

    @app.post("/api/diff")
    def api_diff(payload: DiffPayload) -> dict:
        old_rep = payload.old_report
        new_rep = payload.new_report
        if payload.old_id:
            if payload.old_id not in snapshots:
                raise HTTPException(status_code=404, detail=f"Snapshot not found: {payload.old_id}")
            old_rep = snapshots[payload.old_id]["report"]
        if payload.new_id:
            if payload.new_id not in snapshots:
                raise HTTPException(status_code=404, detail=f"Snapshot not found: {payload.new_id}")
            new_rep = snapshots[payload.new_id]["report"]
        if not old_rep or not new_rep:
            raise HTTPException(status_code=400, detail="Provide two snapshot IDs or two audit reports.")
        return diff_audits(old_rep, new_rep)

    @app.post("/api/release")
    async def api_release(
        target: str = Form("distrokid"),
        check_codecs: bool = Form(True),
        master_path: Optional[str] = Form(None),
        master_file: Optional[UploadFile] = File(None),
    ) -> dict:
        req_dir = work_root / f"rel_{uuid.uuid4().hex[:8]}"
        req_dir.mkdir(parents=True, exist_ok=True)
        try:
            m_p = _save_upload(master_file, req_dir, "master.wav") if master_file and master_file.filename else _resolve_optional_path(master_path)
            if not m_p:
                raise HTTPException(status_code=400, detail="Provide a master file (upload or local path).")
            return check_release_readiness(m_p, target=target, check_codecs=check_codecs)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            shutil.rmtree(req_dir, ignore_errors=True)

    @app.post("/api/ab/create")
    async def api_ab_create(
        bpm: float = Form(142.0),
        mode: str = Form("linear115"),
        clip_bars: int = Form(8),
        seed: Optional[int] = Form(None),
        local_paths: Optional[str] = Form(None),
        files: list[UploadFile] = File(default=[]),
    ) -> dict:
        sid = f"ab_{uuid.uuid4().hex[:8]}"
        sess_dir = work_root / sid
        up_dir = sess_dir / "_uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        tracks: list[tuple[str, Path, float]] = []
        try:
            for uf in files:
                if uf.filename:
                    saved = _save_upload(uf, up_dir, "clip.wav")
                    tracks.append((saved.stem, saved, bpm))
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
                            tracks.append((fp.stem, fp, bpm))
                    elif p.is_file():
                        tracks.append((p.stem, p, bpm))
            if len(tracks) < 2:
                raise HTTPException(status_code=400, detail="Provide at least 2 tracks for a blind A/B session.")

            out_dir = sess_dir / "pack"
            create_blind_session(tracks, out_dir=out_dir, mode=mode, clip_bars=clip_bars, seed=seed)
            ab_sessions[sid] = out_dir
            shutil.rmtree(up_dir, ignore_errors=True)

            # Read ONLY anonymous slot metadata (NEVER return source_label or source_path before reveal!)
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
                "clip_bars": spoiler["clip_bars"],
                "slots": anon_slots,
            }
        except HTTPException:
            shutil.rmtree(sess_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(sess_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/ab/{session_id}/audio/{slot}")
    def api_ab_audio(session_id: str, slot: str) -> FileResponse:
        out_dir = ab_sessions.get(session_id)
        if not out_dir or not out_dir.exists():
            raise HTTPException(status_code=404, detail="Blind session not found")
        code = slot.strip().upper()
        matches = list(out_dir.glob(f"*_{code}.wav"))
        if not matches:
            raise HTTPException(status_code=404, detail=f"Slot {code} not found")
        return FileResponse(str(matches[0]), media_type="audio/wav", filename=f"blind_{code}.wav")

    @app.post("/api/ab/{session_id}/reveal")
    def api_ab_reveal(session_id: str, payload: RevealPayload) -> dict:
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
        return reveal_blind_session(out_dir, verdicts_path=v_path)

    return app
