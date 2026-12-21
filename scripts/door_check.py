#!/usr/bin/env python3
"""Local real-audio regression harness ("Tier 2 door check") for dropcheck.

Runs dropcheck's real analysis pipeline against local DAW bounces/stems stored
in a gitignored folder (default: `.dropcheck_door/`), freezes deterministic
golden JSON snapshots under `<door_dir>/.goldens/<case>.json`, and fails
loudly on phase drift (> 0.5 deg circular), loudness / ho80 drift (> 0.2 dB),
any severity/status flip, missing/extra goldens, or corrupt snapshots.

Exit codes:
  0  Pass (all cases match frozen goldens, or freeze succeeded cleanly)
  1  Regression, missing/extra/corrupt golden, or analysis failure
  2  Usage error or missing/empty door folder
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

try:
    from dropcheck.core.master_qc import check_release_readiness
    from dropcheck.core.pipeline import AUDIO_EXTS, run_mix_audit, run_quick_master_check
    from dropcheck.core.watcher import classify_bounce_folder, is_audio_file, is_ignored_path
except ImportError:
    _SRC_DIR = Path(__file__).resolve().parent.parent / "src"
    if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))
    from dropcheck.core.master_qc import check_release_readiness
    from dropcheck.core.pipeline import AUDIO_EXTS, run_mix_audit, run_quick_master_check
    from dropcheck.core.watcher import classify_bounce_folder, is_audio_file, is_ignored_path

GOLDEN_SCHEMA_VERSION = 1
GOLDENS_DIRNAME = ".goldens"
CASE_CONFIG_FILENAME = "case.json"
DEFAULT_DOOR_DIR = Path(".dropcheck_door")
DEFAULT_PHASE_TOL_DEG = 0.5
DEFAULT_DB_TOL_DB = 0.2
DEFAULT_F0_TOL_HZ = 0.5
DEFAULT_BPM_TOL = 0.5
DEFAULT_CORR_TOL = 0.02
_EPS = 1e-9

_ALLOWED_CASE_CONFIG_KEYS = frozenset({
    "bpm",
    "key",
    "bass_style",
    "drop_bar",
    "drop_bars",
    "profile",
    "check_codecs",
    "kick_name",
    "bass_name",
})
_ALLOWED_BASS_STYLES = frozenset({"rolling_16th", "offbeat_8th", "sustained_sub"})


class CorruptGoldenError(ValueError):
    """Raised when a golden snapshot cannot be parsed or violates the golden schema."""


@dataclass(frozen=True)
class DoorCase:
    case_id: str
    path: Path
    case_kind: str  # "master_file" | "stems_folder" | "stems_and_master_folder" | "empty_folder"
    stems_dir: Path | None
    master_path: Path | None
    premaster_path: Path | None
    audio_files: tuple[str, ...]


def circular_angle_delta_deg(a: float, b: float) -> float:
    """Shortest unsigned circular angular distance between two angles in degrees, in [0, 180]."""
    diff = (float(b) - float(a) + 180.0) % 360.0 - 180.0
    return abs(diff)


def _finite_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write deterministic UTF-8 JSON (safe on Windows: closes temp file before replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_door_", suffix=".json", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def golden_path_for(door_dir: Path, case_id: str) -> Path:
    goldens_dir = door_dir / GOLDENS_DIRNAME
    candidate = goldens_dir / f"{case_id}.json"
    if candidate.parent != goldens_dir:
        raise ValueError(f"Invalid case_id for golden path: {case_id!r}")
    return candidate


def discover_cases(door_dir: Path) -> list[DoorCase]:
    """Discover all top-level audio files and bounce subfolders inside `door_dir`."""
    cases: list[DoorCase] = []
    for entry in sorted(door_dir.iterdir(), key=lambda p: p.name):
        if entry.name == GOLDENS_DIRNAME or is_ignored_path(entry):
            continue
        if entry.is_file():
            if entry.suffix.lower() not in AUDIO_EXTS:
                continue
            cases.append(
                DoorCase(
                    case_id=entry.name,
                    path=entry,
                    case_kind="master_file",
                    stems_dir=None,
                    master_path=entry,
                    premaster_path=None,
                    audio_files=(entry.name,),
                )
            )
        elif entry.is_dir():
            stems_dir, master_path, premaster_path = classify_bounce_folder(entry)
            rel_audio = tuple(
                p.relative_to(entry).as_posix()
                for p in sorted(entry.iterdir(), key=lambda x: x.name)
                if is_audio_file(p)
            )
            if stems_dir is None and master_path is None and premaster_path is None:
                case_kind = "empty_folder"
            elif stems_dir is not None and master_path is not None:
                case_kind = "stems_and_master_folder"
            elif stems_dir is not None:
                case_kind = "stems_folder"
            else:
                case_kind = "master_file"
            cases.append(
                DoorCase(
                    case_id=entry.name,
                    path=entry,
                    case_kind=case_kind,
                    stems_dir=stems_dir,
                    master_path=master_path,
                    premaster_path=premaster_path,
                    audio_files=rel_audio,
                )
            )
    return cases


def _load_case_config(case: DoorCase) -> dict[str, Any]:
    if not case.path.is_dir():
        return {}
    cfg_path = case.path / CASE_CONFIG_FILENAME
    if not cfg_path.exists():
        return {}
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid JSON in {cfg_path.name}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{cfg_path.name} must contain a JSON object")
    unknown = sorted(set(raw.keys()) - _ALLOWED_CASE_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"Unknown keys in {cfg_path.name}: {', '.join(unknown)}")

    if "bpm" in raw and raw["bpm"] is not None:
        if not _is_real_number(raw["bpm"]) or float(raw["bpm"]) <= 0.0:
            raise ValueError(f"{cfg_path.name}: 'bpm' must be a positive finite number or null")
    if "key" in raw and raw["key"] is not None:
        if not isinstance(raw["key"], str) or not raw["key"].strip():
            raise ValueError(f"{cfg_path.name}: 'key' must be a non-empty string or null")
    if "bass_style" in raw:
        if not isinstance(raw["bass_style"], str) or raw["bass_style"] not in _ALLOWED_BASS_STYLES:
            raise ValueError(
                f"{cfg_path.name}: 'bass_style' must be one of {sorted(_ALLOWED_BASS_STYLES)}"
            )
    if "drop_bar" in raw and raw["drop_bar"] is not None:
        if isinstance(raw["drop_bar"], bool) or not isinstance(raw["drop_bar"], int) or raw["drop_bar"] < 1:
            raise ValueError(f"{cfg_path.name}: 'drop_bar' must be an integer >= 1 or null")
    if "drop_bars" in raw:
        if isinstance(raw["drop_bars"], bool) or not isinstance(raw["drop_bars"], int) or raw["drop_bars"] < 1:
            raise ValueError(f"{cfg_path.name}: 'drop_bars' must be an integer >= 1")
    if "profile" in raw:
        if not isinstance(raw["profile"], str) or raw["profile"] not in ("club", "distrokid"):
            raise ValueError(f"{cfg_path.name}: 'profile' must be 'club' or 'distrokid'")
    if "check_codecs" in raw:
        if not isinstance(raw["check_codecs"], bool):
            raise ValueError(f"{cfg_path.name}: 'check_codecs' must be a boolean")
    for name_key in ("kick_name", "bass_name"):
        if name_key in raw and raw[name_key] is not None:
            if not isinstance(raw[name_key], str) or not raw[name_key].strip():
                raise ValueError(f"{cfg_path.name}: '{name_key}' must be a non-empty string or null")

    return raw


def extract_golden(
    report: dict[str, Any],
    *,
    case_id: str,
    case_kind: str,
    audio_files: list[str] | tuple[str, ...],
    release_qc: dict[str, Any] | None = None,
    profile: str | None = None,
    check_codecs: bool = False,
) -> dict[str, Any]:
    """Extract a deterministic, path-independent golden snapshot from a dropcheck report."""
    ebu = report.get("master_ebur128")
    telem = report.get("drop_telemetry")
    ph = report.get("phase")
    rel = release_qc if release_qc is not None else report.get("release_qc")
    seams = report.get("seams")

    ebu_snap: dict[str, float | None] | None = None
    if isinstance(ebu, dict):
        ebu_snap = {
            "lufs": _finite_or_none(ebu.get("lufs")),
            "true_peak_db": _finite_or_none(ebu.get("true_peak_db")),
            "lra": _finite_or_none(ebu.get("lra")),
            "plr_db": _finite_or_none(ebu.get("plr_db")),
        }

    telem_snap: dict[str, float | None] | None = None
    if isinstance(telem, dict):
        telem_snap = {
            "lufs": _finite_or_none(telem.get("lufs")),
            "k0_over_b23_db": _finite_or_none(telem.get("k0_over_b23_db")),
            "k_full_mid_db": _finite_or_none(telem.get("k_full_mid_db")),
            "k_low_mid_db": _finite_or_none(telem.get("k_low_mid_db")),
            "hi_minus_low_db": _finite_or_none(telem.get("hi_minus_low_db")),
        }

    phase_snap: dict[str, Any] | None = None
    if isinstance(ph, dict):
        sub = ph.get("sub_stereo") or {}
        phase_snap = {
            "status": str(ph["status"]) if ph.get("status") is not None else None,
            "beats_analyzed": int(ph.get("beats_analyzed", 0)),
            "primary_note": str(ph["primary_note"]) if ph.get("primary_note") is not None else None,
            "primary_f0_hz": _finite_or_none(ph.get("primary_f0_hz")),
            "handoff_phase_deg": _finite_or_none(ph.get("handoff_phase_deg")),
            "handoff_phase_signed_deg": _finite_or_none(ph.get("handoff_phase_signed_deg")),
            "handoff_cancel_80ms_db": _finite_or_none(ph.get("handoff_cancel_80ms_db")),
            "kb_cancel_full_db": _finite_or_none(ph.get("kb_cancel_full_db")),
            "sub_stereo": {
                "side_to_mid_db": _finite_or_none(sub.get("side_to_mid_db")),
                "mono_loss_db": _finite_or_none(sub.get("mono_loss_db")),
                "corr": _finite_or_none(sub.get("corr")),
            },
        }

    rel_snap: dict[str, Any] | None = None
    if isinstance(rel, dict):
        checks_raw = rel.get("checks") or {}
        gates_raw = rel.get("gate_details") or []
        rel_snap = {
            "passed": bool(rel.get("passed")),
            "core_passed": bool(rel.get("core_passed", rel.get("passed"))),
            "sub_mono_tier": str(rel["sub_mono_tier"]) if rel.get("sub_mono_tier") is not None else None,
            "checks": {str(k): bool(v) for k, v in sorted(checks_raw.items())},
            "gate_statuses": {
                str(g["id"]): str(g["status"])
                for g in gates_raw
                if isinstance(g, dict) and "id" in g and "status" in g
            },
        }

    seams_snap: dict[str, Any] | None = None
    if isinstance(seams, dict):
        n_flagged = int(seams.get("n_flagged", 0))
        seams_snap = {
            "n_flagged": n_flagged,
            "has_flagged": bool(n_flagged > 0),
        }

    prescriptions_raw = report.get("prescriptions") or []
    prescriptions_snap = sorted(
        [
            {
                "category": str(p["category"]),
                "target": str(p["target"]),
                "severity": str(p["severity"]),
            }
            for p in prescriptions_raw
        ],
        key=lambda item: (item["category"], item["target"], item["severity"]),
    )

    eff_profile_out = report.get("profile") if report.get("profile") is not None else profile
    return {
        "schema_version": GOLDEN_SCHEMA_VERSION,
        "case_id": case_id,
        "case_kind": case_kind,
        "mode": str(report.get("mode") or ""),
        "profile": str(eff_profile_out) if eff_profile_out is not None else None,
        "check_codecs": bool(check_codecs),
        "audio_files": sorted(str(f) for f in audio_files),
        "bpm": _finite_or_none(report.get("bpm")),
        "master_ebur128": ebu_snap,
        "drop_telemetry": telem_snap,
        "phase": phase_snap,
        "release_qc": rel_snap,
        "seams": seams_snap,
        "prescriptions": prescriptions_snap,
    }


def analyze_case(
    case: DoorCase,
    *,
    profile: str = "club",
    check_codecs: bool = False,
) -> dict[str, Any]:
    """Run dropcheck's real analysis pipeline on `case` and return its golden snapshot."""
    if case.case_kind == "empty_folder":
        raise ValueError(f"Case folder '{case.case_id}' contains no supported audio files")

    cfg = _load_case_config(case)
    eff_profile = cfg["profile"] if "profile" in cfg else profile
    if eff_profile not in ("club", "distrokid"):
        raise ValueError(f"Invalid profile {eff_profile!r} for case '{case.case_id}'")
    eff_codecs = cfg["check_codecs"] if "check_codecs" in cfg else check_codecs
    if not isinstance(eff_codecs, bool):
        raise ValueError(f"Invalid check_codecs {eff_codecs!r} for case '{case.case_id}'")
    if eff_codecs and eff_profile != "distrokid":
        if "check_codecs" not in cfg and "profile" in cfg:
            raise ValueError(
                f"Case '{case.case_id}': CLI --codecs conflicts with case.json profile={eff_profile!r} "
                "(set 'check_codecs': false in case.json or use profile='distrokid')"
            )
        raise ValueError(
            f"Case '{case.case_id}': check_codecs=true requires profile='distrokid' "
            "(club WAVs are lossless and skip codec checks)"
        )
    bpm = float(cfg["bpm"]) if cfg.get("bpm") is not None else None
    key = cfg.get("key")
    bass_style = cfg.get("bass_style", "rolling_16th")
    drop_bar = cfg.get("drop_bar")
    drop_bars = cfg.get("drop_bars", 8)

    if case.stems_dir is not None:
        report = run_mix_audit(
            bpm=bpm,
            stems_dir=case.stems_dir,
            master_path=case.master_path,
            premaster_path=case.premaster_path,
            kick_name=cfg.get("kick_name"),
            bass_name=cfg.get("bass_name"),
            bass_style=bass_style,
            key=key,
            drop_bar=drop_bar,
            drop_bars=drop_bars,
            profile=eff_profile,
        )
        rel_qc = (
            check_release_readiness(case.master_path, target=eff_profile, check_codecs=eff_codecs)
            if case.master_path is not None
            else None
        )
        return extract_golden(
            report,
            case_id=case.case_id,
            case_kind=case.case_kind,
            audio_files=case.audio_files,
            release_qc=rel_qc,
            profile=eff_profile,
            check_codecs=eff_codecs,
        )

    if case.master_path is None:
        raise ValueError(f"Case '{case.case_id}' has neither stems nor a master audio file")
    report = run_quick_master_check(
        case.master_path,
        target=eff_profile,
        bpm=bpm,
        drop_bars=drop_bars,
        check_codecs=eff_codecs,
    )
    return extract_golden(
        report,
        case_id=case.case_id,
        case_kind=case.case_kind,
        audio_files=case.audio_files,
        profile=eff_profile,
        check_codecs=eff_codecs,
    )


def validate_golden_schema(data: Any, *, source: str = "golden") -> dict[str, Any]:
    """Strictly validate a loaded golden snapshot dict; raise CorruptGoldenError on any defect."""
    if not isinstance(data, dict):
        raise CorruptGoldenError(f"{source}: expected JSON object, got {type(data).__name__}")
    if data.get("schema_version") != GOLDEN_SCHEMA_VERSION:
        raise CorruptGoldenError(
            f"{source}: unsupported or missing schema_version {data.get('schema_version')!r} "
            f"(expected {GOLDEN_SCHEMA_VERSION})"
        )
    for req_str in ("case_id", "mode"):
        if not isinstance(data.get(req_str), str) or not data[req_str]:
            raise CorruptGoldenError(f"{source}: missing or invalid string field '{req_str}'")

    if "profile" in data and data["profile"] is not None and not isinstance(data["profile"], str):
        raise CorruptGoldenError(f"{source}: 'profile' must be a string or null")
    if "check_codecs" in data and not isinstance(data["check_codecs"], bool):
        raise CorruptGoldenError(f"{source}: 'check_codecs' must be a boolean")
    if "audio_files" in data:
        af = data["audio_files"]
        if not isinstance(af, list) or not all(isinstance(x, str) and x for x in af):
            raise CorruptGoldenError(f"{source}: 'audio_files' must be a list of non-empty strings")
    if "bpm" in data and data["bpm"] is not None and not _is_real_number(data["bpm"]):
        raise CorruptGoldenError(f"{source}: 'bpm' must be a finite number or null")

    for section in ("master_ebur128", "drop_telemetry", "phase", "release_qc", "seams"):
        if section not in data:
            raise CorruptGoldenError(f"{source}: missing required section '{section}'")
        val = data[section]
        if val is not None and not isinstance(val, dict):
            raise CorruptGoldenError(f"{source}: section '{section}' must be an object or null")

    presc = data.get("prescriptions")
    if not isinstance(presc, list):
        raise CorruptGoldenError(f"{source}: 'prescriptions' must be a list")
    for idx, item in enumerate(presc):
        if not isinstance(item, dict):
            raise CorruptGoldenError(f"{source}: prescriptions[{idx}] must be an object")
        for k in ("category", "target", "severity"):
            if not isinstance(item.get(k), str) or not item[k]:
                raise CorruptGoldenError(f"{source}: prescriptions[{idx}].{k} must be a non-empty string")

    rel = data.get("release_qc")
    if isinstance(rel, dict):
        if not isinstance(rel.get("passed"), bool):
            raise CorruptGoldenError(f"{source}: release_qc.passed must be a boolean")
        checks = rel.get("checks")
        if not isinstance(checks, dict) or not all(isinstance(k, str) and isinstance(v, bool) for k, v in checks.items()):
            raise CorruptGoldenError(f"{source}: release_qc.checks must be a map of string -> bool")
        gates = rel.get("gate_statuses")
        if not isinstance(gates, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in gates.items()):
            raise CorruptGoldenError(f"{source}: release_qc.gate_statuses must be a map of string -> string")

    ebu = data.get("master_ebur128")
    if isinstance(ebu, dict):
        for k in ("lufs", "true_peak_db", "lra", "plr_db"):
            v = ebu.get(k)
            if v is not None and not _is_real_number(v):
                raise CorruptGoldenError(f"{source}: master_ebur128.{k} must be a finite number or null")

    tel = data.get("drop_telemetry")
    if isinstance(tel, dict):
        for k in ("lufs", "k0_over_b23_db", "k_full_mid_db", "k_low_mid_db", "hi_minus_low_db"):
            v = tel.get(k)
            if v is not None and not _is_real_number(v):
                raise CorruptGoldenError(f"{source}: drop_telemetry.{k} must be a finite number or null")

    ph = data.get("phase")
    if isinstance(ph, dict):
        if ph.get("status") is not None and not isinstance(ph.get("status"), str):
            raise CorruptGoldenError(f"{source}: phase.status must be a string or null")
        ba = ph.get("beats_analyzed")
        if ba is not None and (isinstance(ba, bool) or not isinstance(ba, int) or ba < 0):
            raise CorruptGoldenError(f"{source}: phase.beats_analyzed must be an integer >= 0")
        if ph.get("primary_note") is not None and not isinstance(ph.get("primary_note"), str):
            raise CorruptGoldenError(f"{source}: phase.primary_note must be a string or null")
        for k in (
            "primary_f0_hz",
            "handoff_phase_deg",
            "handoff_phase_signed_deg",
            "handoff_cancel_80ms_db",
            "kb_cancel_full_db",
        ):
            v = ph.get(k)
            if v is not None and not _is_real_number(v):
                raise CorruptGoldenError(f"{source}: phase.{k} must be a finite number or null")
        sub = ph.get("sub_stereo")
        if sub is not None:
            if not isinstance(sub, dict):
                raise CorruptGoldenError(f"{source}: phase.sub_stereo must be an object or null")
            for k in ("side_to_mid_db", "mono_loss_db", "corr"):
                v = sub.get(k)
                if v is not None and not _is_real_number(v):
                    raise CorruptGoldenError(f"{source}: phase.sub_stereo.{k} must be a finite number or null")

    seams = data.get("seams")
    if isinstance(seams, dict):
        nf = seams.get("n_flagged")
        if nf is not None and (isinstance(nf, bool) or not isinstance(nf, int) or nf < 0):
            raise CorruptGoldenError(f"{source}: seams.n_flagged must be an integer >= 0")
        if "has_flagged" in seams and not isinstance(seams["has_flagged"], bool):
            raise CorruptGoldenError(f"{source}: seams.has_flagged must be a boolean")

    return data


def load_golden(path: Path) -> dict[str, Any]:
    """Read and validate a golden snapshot JSON file."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CorruptGoldenError(f"Failed reading golden {path.name}: {exc}") from exc
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CorruptGoldenError(f"Corrupt JSON in {path.name}: {exc}") from exc
    return validate_golden_schema(parsed, source=path.name)


def _compare_scalar_db(
    failures: list[dict[str, Any]],
    *,
    kind: str,
    field: str,
    g_val: Any,
    c_val: Any,
    tol_db: float,
) -> None:
    if g_val is None and c_val is None:
        return
    if not (_is_real_number(g_val) and _is_real_number(c_val)):
        failures.append({
            "kind": "metric_missing_or_invalid",
            "field": field,
            "golden": g_val,
            "current": c_val,
            "detail": f"{field}: metric missing or non-finite (golden={g_val!r}, current={c_val!r})",
        })
        return
    gf = float(g_val)
    cf = float(c_val)
    delta = abs(cf - gf)
    if delta > tol_db + _EPS:
        failures.append({
            "kind": kind,
            "field": field,
            "golden": gf,
            "current": cf,
            "delta": round(cf - gf, 6),
            "abs_delta": round(delta, 6),
            "limit": tol_db,
            "detail": f"{field}: drifted by {cf - gf:+.3f} dB (|{delta:.3f}| > {tol_db:.3f} dB; golden={gf:.3f}, current={cf:.3f})",
        })


def _compare_phase_deg(
    failures: list[dict[str, Any]],
    *,
    field: str,
    g_val: Any,
    c_val: Any,
    tol_deg: float,
) -> None:
    if g_val is None and c_val is None:
        return
    if not (_is_real_number(g_val) and _is_real_number(c_val)):
        failures.append({
            "kind": "metric_missing_or_invalid",
            "field": field,
            "golden": g_val,
            "current": c_val,
            "detail": f"{field}: phase angle missing or non-finite (golden={g_val!r}, current={c_val!r})",
        })
        return
    gf = float(g_val)
    cf = float(c_val)
    delta = circular_angle_delta_deg(gf, cf)
    if delta > tol_deg + _EPS:
        failures.append({
            "kind": "phase_drift",
            "field": field,
            "golden": gf,
            "current": cf,
            "abs_delta": round(delta, 6),
            "limit": tol_deg,
            "detail": f"{field}: circular drift {delta:.3f} deg > {tol_deg:.3f} deg (golden={gf:+.3f} deg, current={cf:+.3f} deg)",
        })


def _compare_scalar_hz(
    failures: list[dict[str, Any]],
    *,
    field: str,
    g_val: Any,
    c_val: Any,
    tol_hz: float,
) -> None:
    if g_val is None and c_val is None:
        return
    if not (_is_real_number(g_val) and _is_real_number(c_val)):
        failures.append({
            "kind": "metric_missing_or_invalid",
            "field": field,
            "golden": g_val,
            "current": c_val,
            "detail": f"{field}: frequency metric missing or non-finite (golden={g_val!r}, current={c_val!r})",
        })
        return
    gf = float(g_val)
    cf = float(c_val)
    delta = abs(cf - gf)
    if delta > tol_hz + _EPS:
        failures.append({
            "kind": "pitch_drift",
            "field": field,
            "golden": gf,
            "current": cf,
            "delta": round(cf - gf, 6),
            "abs_delta": round(delta, 6),
            "limit": tol_hz,
            "detail": f"{field}: drifted by {cf - gf:+.3f} Hz (|{delta:.3f}| > {tol_hz:.3f} Hz; golden={gf:.2f}, current={cf:.2f})",
        })


def compare_snapshots(
    golden: dict[str, Any],
    current: dict[str, Any],
    *,
    phase_tol_deg: float = DEFAULT_PHASE_TOL_DEG,
    db_tol_db: float = DEFAULT_DB_TOL_DB,
    f0_tol_hz: float = DEFAULT_F0_TOL_HZ,
    bpm_tol: float = DEFAULT_BPM_TOL,
    corr_tol: float = DEFAULT_CORR_TOL,
) -> list[dict[str, Any]]:
    """Compare a current snapshot against a validated golden snapshot.

    Returns a list of structured regression/mismatch failure dicts (empty list = pass).
    """
    validate_golden_schema(golden, source="golden")
    validate_golden_schema(current, source="current")

    failures: list[dict[str, Any]] = []

    if golden["mode"] != current["mode"]:
        failures.append({
            "kind": "mode_mismatch",
            "field": "mode",
            "golden": golden["mode"],
            "current": current["mode"],
            "detail": f"mode changed: {golden['mode']!r} -> {current['mode']!r}",
        })

    if golden.get("profile") != current.get("profile"):
        failures.append({
            "kind": "profile_mismatch",
            "field": "profile",
            "golden": golden.get("profile"),
            "current": current.get("profile"),
            "detail": f"profile mismatch: golden={golden.get('profile')!r} vs current={current.get('profile')!r}",
        })

    if bool(golden.get("check_codecs", False)) != bool(current.get("check_codecs", False)):
        failures.append({
            "kind": "codec_config_mismatch",
            "field": "check_codecs",
            "golden": bool(golden.get("check_codecs", False)),
            "current": bool(current.get("check_codecs", False)),
            "detail": (
                f"check_codecs mismatch: golden={bool(golden.get('check_codecs', False))!r} "
                f"vs current={bool(current.get('check_codecs', False))!r}"
            ),
        })

    g_files = sorted(golden.get("audio_files") or [])
    c_files = sorted(current.get("audio_files") or [])
    if g_files != c_files:
        failures.append({
            "kind": "audio_files_mismatch",
            "field": "audio_files",
            "golden": g_files,
            "current": c_files,
            "detail": f"audio_files changed: golden={g_files} vs current={c_files}",
        })

    g_bpm = golden.get("bpm")
    c_bpm = current.get("bpm")
    if g_bpm is not None or c_bpm is not None:
        if not (_is_real_number(g_bpm) and _is_real_number(c_bpm)):
            failures.append({
                "kind": "metric_missing_or_invalid",
                "field": "bpm",
                "golden": g_bpm,
                "current": c_bpm,
                "detail": f"bpm: metric missing or non-finite (golden={g_bpm!r}, current={c_bpm!r})",
            })
        elif abs(float(c_bpm) - float(g_bpm)) > bpm_tol + _EPS:
            delta_bpm = float(c_bpm) - float(g_bpm)
            failures.append({
                "kind": "bpm_drift",
                "field": "bpm",
                "golden": float(g_bpm),
                "current": float(c_bpm),
                "delta": round(delta_bpm, 6),
                "abs_delta": round(abs(delta_bpm), 6),
                "limit": bpm_tol,
                "detail": f"bpm: drifted by {delta_bpm:+.2f} BPM (|{abs(delta_bpm):.2f}| > {bpm_tol:.2f} BPM)",
            })

    # 1. Phase angle (circular), pitch, ho80, sub-stereo & phase status
    g_ph = golden["phase"]
    c_ph = current["phase"]
    if (g_ph is None) != (c_ph is None):
        failures.append({
            "kind": "section_mismatch",
            "field": "phase",
            "golden": g_ph is not None,
            "current": c_ph is not None,
            "detail": f"phase section presence changed (golden={'present' if g_ph is not None else 'null'}, current={'present' if c_ph is not None else 'null'})",
        })
    elif isinstance(g_ph, dict) and isinstance(c_ph, dict):
        if g_ph.get("status") != c_ph.get("status"):
            failures.append({
                "kind": "severity_flip",
                "field": "phase.status",
                "golden": g_ph.get("status"),
                "current": c_ph.get("status"),
                "detail": f"phase.status flipped: {g_ph.get('status')!r} -> {c_ph.get('status')!r}",
            })
        if g_ph.get("beats_analyzed") != c_ph.get("beats_analyzed"):
            failures.append({
                "kind": "beats_analyzed_drift",
                "field": "phase.beats_analyzed",
                "golden": g_ph.get("beats_analyzed"),
                "current": c_ph.get("beats_analyzed"),
                "detail": f"phase.beats_analyzed changed: {g_ph.get('beats_analyzed')!r} -> {c_ph.get('beats_analyzed')!r}",
            })
        if g_ph.get("primary_note") != c_ph.get("primary_note"):
            failures.append({
                "kind": "pitch_drift",
                "field": "phase.primary_note",
                "golden": g_ph.get("primary_note"),
                "current": c_ph.get("primary_note"),
                "detail": f"phase.primary_note changed: {g_ph.get('primary_note')!r} -> {c_ph.get('primary_note')!r}",
            })
        _compare_scalar_hz(
            failures,
            field="phase.primary_f0_hz",
            g_val=g_ph.get("primary_f0_hz"),
            c_val=c_ph.get("primary_f0_hz"),
            tol_hz=f0_tol_hz,
        )
        _compare_phase_deg(
            failures,
            field="phase.handoff_phase_signed_deg",
            g_val=g_ph.get("handoff_phase_signed_deg"),
            c_val=c_ph.get("handoff_phase_signed_deg"),
            tol_deg=phase_tol_deg,
        )
        _compare_phase_deg(
            failures,
            field="phase.handoff_phase_deg",
            g_val=g_ph.get("handoff_phase_deg"),
            c_val=c_ph.get("handoff_phase_deg"),
            tol_deg=phase_tol_deg,
        )
        _compare_scalar_db(
            failures,
            kind="ho80_drift",
            field="phase.handoff_cancel_80ms_db",
            g_val=g_ph.get("handoff_cancel_80ms_db"),
            c_val=c_ph.get("handoff_cancel_80ms_db"),
            tol_db=db_tol_db,
        )
        _compare_scalar_db(
            failures,
            kind="ho80_drift",
            field="phase.kb_cancel_full_db",
            g_val=g_ph.get("kb_cancel_full_db"),
            c_val=c_ph.get("kb_cancel_full_db"),
            tol_db=db_tol_db,
        )
        g_sub = g_ph.get("sub_stereo")
        c_sub = c_ph.get("sub_stereo")
        if (g_sub is None) != (c_sub is None):
            failures.append({
                "kind": "section_mismatch",
                "field": "phase.sub_stereo",
                "golden": g_sub is not None,
                "current": c_sub is not None,
                "detail": "phase.sub_stereo presence changed",
            })
        elif isinstance(g_sub, dict) and isinstance(c_sub, dict):
            for sub_key in ("side_to_mid_db", "mono_loss_db"):
                _compare_scalar_db(
                    failures,
                    kind="sub_stereo_drift",
                    field=f"phase.sub_stereo.{sub_key}",
                    g_val=g_sub.get(sub_key),
                    c_val=c_sub.get(sub_key),
                    tol_db=db_tol_db,
                )
            g_corr = g_sub.get("corr")
            c_corr = c_sub.get("corr")
            if g_corr is not None or c_corr is not None:
                if not (_is_real_number(g_corr) and _is_real_number(c_corr)):
                    failures.append({
                        "kind": "metric_missing_or_invalid",
                        "field": "phase.sub_stereo.corr",
                        "golden": g_corr,
                        "current": c_corr,
                        "detail": f"phase.sub_stereo.corr: metric missing or non-finite (golden={g_corr!r}, current={c_corr!r})",
                    })
                elif abs(float(c_corr) - float(g_corr)) > corr_tol + _EPS:
                    d_corr = float(c_corr) - float(g_corr)
                    failures.append({
                        "kind": "sub_stereo_drift",
                        "field": "phase.sub_stereo.corr",
                        "golden": float(g_corr),
                        "current": float(c_corr),
                        "delta": round(d_corr, 6),
                        "abs_delta": round(abs(d_corr), 6),
                        "limit": corr_tol,
                        "detail": (
                            f"phase.sub_stereo.corr: drifted by {d_corr:+.4f} "
                            f"(|{abs(d_corr):.4f}| > {corr_tol:.4f}; golden={float(g_corr):+.4f}, current={float(c_corr):+.4f})"
                        ),
                    })

    # 2. Loudness (master EBU R128 + drop telemetry loudness, punch, crest, tilt)
    g_ebu = golden["master_ebur128"]
    c_ebu = current["master_ebur128"]
    if (g_ebu is None) != (c_ebu is None):
        failures.append({
            "kind": "section_mismatch",
            "field": "master_ebur128",
            "golden": g_ebu is not None,
            "current": c_ebu is not None,
            "detail": f"master_ebur128 presence changed (golden={'present' if g_ebu is not None else 'null'}, current={'present' if c_ebu is not None else 'null'})",
        })
    elif isinstance(g_ebu, dict) and isinstance(c_ebu, dict):
        for metric_key in ("lufs", "true_peak_db", "lra", "plr_db"):
            _compare_scalar_db(
                failures,
                kind="loudness_drift",
                field=f"master_ebur128.{metric_key}",
                g_val=g_ebu.get(metric_key),
                c_val=c_ebu.get(metric_key),
                tol_db=db_tol_db,
            )

    g_tel = golden["drop_telemetry"]
    c_tel = current["drop_telemetry"]
    if (g_tel is None) != (c_tel is None):
        failures.append({
            "kind": "section_mismatch",
            "field": "drop_telemetry",
            "golden": g_tel is not None,
            "current": c_tel is not None,
            "detail": f"drop_telemetry presence changed (golden={'present' if g_tel is not None else 'null'}, current={'present' if c_tel is not None else 'null'})",
        })
    elif isinstance(g_tel, dict) and isinstance(c_tel, dict):
        _compare_scalar_db(
            failures,
            kind="loudness_drift",
            field="drop_telemetry.lufs",
            g_val=g_tel.get("lufs"),
            c_val=c_tel.get("lufs"),
            tol_db=db_tol_db,
        )
        for tel_key in ("k0_over_b23_db", "k_full_mid_db", "k_low_mid_db", "hi_minus_low_db"):
            _compare_scalar_db(
                failures,
                kind="telemetry_drift",
                field=f"drop_telemetry.{tel_key}",
                g_val=g_tel.get(tel_key),
                c_val=c_tel.get(tel_key),
                tol_db=db_tol_db,
            )

    # 3. Release / Master QC checks and gate statuses
    g_rel = golden["release_qc"]
    c_rel = current["release_qc"]
    if (g_rel is None) != (c_rel is None):
        failures.append({
            "kind": "section_mismatch",
            "field": "release_qc",
            "golden": g_rel is not None,
            "current": c_rel is not None,
            "detail": f"release_qc presence changed (golden={'present' if g_rel is not None else 'null'}, current={'present' if c_rel is not None else 'null'})",
        })
    elif isinstance(g_rel, dict) and isinstance(c_rel, dict):
        for bkey in ("passed", "core_passed", "sub_mono_tier"):
            if g_rel.get(bkey) != c_rel.get(bkey):
                failures.append({
                    "kind": "severity_flip",
                    "field": f"release_qc.{bkey}",
                    "golden": g_rel.get(bkey),
                    "current": c_rel.get(bkey),
                    "detail": f"release_qc.{bkey} flipped: {g_rel.get(bkey)!r} -> {c_rel.get(bkey)!r}",
                })
        g_checks = g_rel["checks"]
        c_checks = c_rel["checks"]
        for ck in sorted(set(g_checks) | set(c_checks)):
            if ck not in g_checks:
                failures.append({
                    "kind": "severity_flip",
                    "field": f"release_qc.checks.{ck}",
                    "golden": None,
                    "current": c_checks[ck],
                    "detail": f"release_qc.checks.{ck} added (current={c_checks[ck]!r})",
                })
            elif ck not in c_checks:
                failures.append({
                    "kind": "severity_flip",
                    "field": f"release_qc.checks.{ck}",
                    "golden": g_checks[ck],
                    "current": None,
                    "detail": f"release_qc.checks.{ck} removed (golden={g_checks[ck]!r})",
                })
            elif g_checks[ck] != c_checks[ck]:
                failures.append({
                    "kind": "severity_flip",
                    "field": f"release_qc.checks.{ck}",
                    "golden": g_checks[ck],
                    "current": c_checks[ck],
                    "detail": f"release_qc.checks.{ck} flipped: {g_checks[ck]!r} -> {c_checks[ck]!r}",
                })

        g_gates = g_rel["gate_statuses"]
        c_gates = c_rel["gate_statuses"]
        for gk in sorted(set(g_gates) | set(c_gates)):
            if gk not in g_gates:
                failures.append({
                    "kind": "severity_flip",
                    "field": f"release_qc.gate_statuses.{gk}",
                    "golden": None,
                    "current": c_gates[gk],
                    "detail": f"release_qc.gate_statuses.{gk} added (current={c_gates[gk]!r})",
                })
            elif gk not in c_gates:
                failures.append({
                    "kind": "severity_flip",
                    "field": f"release_qc.gate_statuses.{gk}",
                    "golden": g_gates[gk],
                    "current": None,
                    "detail": f"release_qc.gate_statuses.{gk} removed (golden={g_gates[gk]!r})",
                })
            elif g_gates[gk] != c_gates[gk]:
                failures.append({
                    "kind": "severity_flip",
                    "field": f"release_qc.gate_statuses.{gk}",
                    "golden": g_gates[gk],
                    "current": c_gates[gk],
                    "detail": f"release_qc.gate_statuses.{gk} flipped: {g_gates[gk]!r} -> {c_gates[gk]!r}",
                })

    # 4. Seams verdict
    g_seams = golden["seams"]
    c_seams = current["seams"]
    if (g_seams is None) != (c_seams is None):
        failures.append({
            "kind": "section_mismatch",
            "field": "seams",
            "golden": g_seams is not None,
            "current": c_seams is not None,
            "detail": f"seams presence changed (golden={'present' if g_seams is not None else 'null'}, current={'present' if c_seams is not None else 'null'})",
        })
    elif isinstance(g_seams, dict) and isinstance(c_seams, dict):
        if bool(g_seams.get("has_flagged")) != bool(c_seams.get("has_flagged")):
            failures.append({
                "kind": "severity_flip",
                "field": "seams.has_flagged",
                "golden": bool(g_seams.get("has_flagged")),
                "current": bool(c_seams.get("has_flagged")),
                "detail": f"seams.has_flagged flipped: {bool(g_seams.get('has_flagged'))!r} -> {bool(c_seams.get('has_flagged'))!r}",
            })
        if g_seams.get("n_flagged") != c_seams.get("n_flagged"):
            failures.append({
                "kind": "severity_flip",
                "field": "seams.n_flagged",
                "golden": g_seams.get("n_flagged"),
                "current": c_seams.get("n_flagged"),
                "detail": f"seams.n_flagged changed: {g_seams.get('n_flagged')!r} -> {c_seams.get('n_flagged')!r}",
            })

    # 5. Prescriptions: any severity flip, added finding, or removed finding
    g_presc_map: dict[tuple[str, str], list[str]] = defaultdict(list)
    for item in golden["prescriptions"]:
        g_presc_map[(item["category"], item["target"])].append(item["severity"])
    c_presc_map: dict[tuple[str, str], list[str]] = defaultdict(list)
    for item in current["prescriptions"]:
        c_presc_map[(item["category"], item["target"])].append(item["severity"])

    for key in sorted(set(g_presc_map) | set(c_presc_map)):
        cat, tgt = key
        g_sevs = sorted(g_presc_map.get(key, []))
        c_sevs = sorted(c_presc_map.get(key, []))
        field = f"prescriptions[{cat}:{tgt}]"
        if not g_sevs and c_sevs:
            failures.append({
                "kind": "finding_added",
                "field": field,
                "golden": [],
                "current": c_sevs,
                "detail": f"new prescription added for ({cat}, {tgt}): {c_sevs}",
            })
        elif g_sevs and not c_sevs:
            failures.append({
                "kind": "finding_removed",
                "field": field,
                "golden": g_sevs,
                "current": [],
                "detail": f"prescription disappeared for ({cat}, {tgt}): was {g_sevs}",
            })
        elif g_sevs != c_sevs:
            failures.append({
                "kind": "severity_flip",
                "field": field,
                "golden": g_sevs,
                "current": c_sevs,
                "detail": f"prescription severity flipped for ({cat}, {tgt}): {g_sevs} -> {c_sevs}",
            })

    return failures


def run_freeze(
    door_dir: Path,
    *,
    profile: str = "club",
    check_codecs: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Analyze every case in `door_dir` and write golden snapshots under `<door_dir>/.goldens/`."""
    cases = discover_cases(door_dir)
    if not cases:
        return 2, _empty_dir_result("freeze", door_dir)

    goldens_dir = door_dir / GOLDENS_DIRNAME
    goldens_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    n_failed = 0
    written_names: set[str] = set()

    for case in cases:
        gpath = golden_path_for(door_dir, case.case_id)
        try:
            snap = analyze_case(case, profile=profile, check_codecs=check_codecs)
            _atomic_write_json(gpath, snap)
            written_names.add(gpath.name)
            results.append({
                "case_id": case.case_id,
                "case_kind": case.case_kind,
                "status": "FROZEN",
                "golden_path": gpath.relative_to(door_dir).as_posix(),
                "failures": [],
            })
        except Exception as exc:
            n_failed += 1
            results.append({
                "case_id": case.case_id,
                "case_kind": case.case_kind,
                "status": "FAIL",
                "golden_path": gpath.relative_to(door_dir).as_posix(),
                "failures": [{
                    "kind": "analysis_error",
                    "field": "analysis",
                    "detail": f"{type(exc).__name__}: {exc}",
                }],
            })

    # Clean up stale golden JSONs only when all discovered cases froze cleanly
    removed_stale: list[str] = []
    if n_failed == 0:
        for existing in sorted(goldens_dir.iterdir(), key=lambda p: p.name):
            if existing.is_file() and existing.suffix == ".json" and existing.name not in written_names:
                existing.unlink()
                removed_stale.append(existing.name)

    exit_code = 0 if n_failed == 0 else 1
    payload: dict[str, Any] = {
        "mode": "freeze",
        "door_dir": str(door_dir),
        "goldens_dir": str(goldens_dir),
        "profile": profile,
        "check_codecs": check_codecs,
        "ok": exit_code == 0,
        "exit_code": exit_code,
        "n_cases": len(results),
        "n_passed": len(results) - n_failed,
        "n_failed": n_failed,
        "removed_stale_goldens": removed_stale,
        "cases": results,
    }
    return exit_code, payload


def run_check(
    door_dir: Path,
    *,
    profile: str = "club",
    check_codecs: bool = False,
    phase_tol_deg: float = DEFAULT_PHASE_TOL_DEG,
    db_tol_db: float = DEFAULT_DB_TOL_DB,
) -> tuple[int, dict[str, Any]]:
    """Re-run analysis on every case in `door_dir` and compare against frozen goldens."""
    cases = discover_cases(door_dir)
    goldens_dir = door_dir / GOLDENS_DIRNAME
    golden_files = (
        sorted(p for p in goldens_dir.iterdir() if p.is_file() and p.suffix == ".json")
        if goldens_dir.is_dir()
        else []
    )

    if not cases and not golden_files:
        return 2, _empty_dir_result("check", door_dir)

    results: list[dict[str, Any]] = []
    n_failed = 0
    seen_golden_names: set[str] = set()

    for case in cases:
        gpath = golden_path_for(door_dir, case.case_id)
        seen_golden_names.add(gpath.name)
        case_failures: list[dict[str, Any]] = []

        golden: dict[str, Any] | None = None
        if not gpath.exists():
            case_failures.append({
                "kind": "missing_golden",
                "field": "golden",
                "detail": (
                    f"Missing golden snapshot '{gpath.relative_to(door_dir).as_posix()}'. "
                    f"Run `python scripts/door_check.py freeze --dir {door_dir}` to freeze baselines."
                ),
            })
        else:
            try:
                golden = load_golden(gpath)
            except CorruptGoldenError as exc:
                case_failures.append({
                    "kind": "corrupt_golden",
                    "field": "golden",
                    "detail": str(exc),
                })

        current: dict[str, Any] | None = None
        if golden is not None:
            try:
                current = analyze_case(case, profile=profile, check_codecs=check_codecs)
            except Exception as exc:
                case_failures.append({
                    "kind": "analysis_error",
                    "field": "analysis",
                    "detail": f"{type(exc).__name__}: {exc}",
                })

        if golden is not None and current is not None:
            case_failures.extend(
                compare_snapshots(
                    golden,
                    current,
                    phase_tol_deg=phase_tol_deg,
                    db_tol_db=db_tol_db,
                )
            )

        passed = len(case_failures) == 0
        if not passed:
            n_failed += 1
        results.append({
            "case_id": case.case_id,
            "case_kind": case.case_kind,
            "status": "PASS" if passed else "FAIL",
            "golden_path": gpath.relative_to(door_dir).as_posix(),
            "failures": case_failures,
        })

    # Detect orphaned goldens whose audio case disappeared from disk (zero silent fallbacks!)
    for gpath in golden_files:
        if gpath.name in seen_golden_names:
            continue
        n_failed += 1
        orphan_case_id = gpath.name[:-5]  # strip ".json"
        results.append({
            "case_id": orphan_case_id,
            "case_kind": "missing_audio_case",
            "status": "FAIL",
            "golden_path": gpath.relative_to(door_dir).as_posix(),
            "failures": [{
                "kind": "missing_audio_case",
                "field": "audio_case",
                "detail": (
                    f"Golden '{gpath.relative_to(door_dir).as_posix()}' exists, "
                    f"but audio case '{orphan_case_id}' is missing from {door_dir}"
                ),
            }],
        })

    exit_code = 0 if n_failed == 0 else 1
    payload: dict[str, Any] = {
        "mode": "check",
        "door_dir": str(door_dir),
        "goldens_dir": str(goldens_dir),
        "profile": profile,
        "check_codecs": check_codecs,
        "tolerances": {
            "phase_deg": phase_tol_deg,
            "db": db_tol_db,
        },
        "ok": exit_code == 0,
        "exit_code": exit_code,
        "n_cases": len(results),
        "n_passed": len(results) - n_failed,
        "n_failed": n_failed,
        "cases": results,
    }
    return exit_code, payload


def _missing_dir_result(mode: str, door_dir: Path) -> dict[str, Any]:
    hint = (
        f"Create '{door_dir}', place one or more real audio bounces (WAV/FLAC/MP3/AIFF) "
        f"or stem subfolders inside it, then freeze baselines with:\n"
        f"  uv run python scripts/door_check.py freeze --dir {door_dir}\n"
        f"and verify regressions with:\n"
        f"  uv run python scripts/door_check.py check --dir {door_dir}"
    )
    return {
        "mode": mode,
        "door_dir": str(door_dir),
        "ok": False,
        "exit_code": 2,
        "error": f"Door directory not found (or not a directory): {door_dir}",
        "hint": hint,
        "n_cases": 0,
        "n_passed": 0,
        "n_failed": 0,
        "cases": [],
    }


def _empty_dir_result(mode: str, door_dir: Path) -> dict[str, Any]:
    hint = (
        f"Add at least one audio file (WAV/FLAC/MP3/AIFF/M4A/OGG/OPUS) or stem subfolder "
        f"to '{door_dir}', then run:\n"
        f"  uv run python scripts/door_check.py freeze --dir {door_dir}"
    )
    return {
        "mode": mode,
        "door_dir": str(door_dir),
        "ok": False,
        "exit_code": 2,
        "error": f"Door directory contains zero audio cases: {door_dir}",
        "hint": hint,
        "n_cases": 0,
        "n_passed": 0,
        "n_failed": 0,
        "cases": [],
    }


def _emit_json_output(payload: dict[str, Any], json_out: Path | None, console: Console) -> None:
    if json_out is None:
        return
    txt = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    if str(json_out) == "-":
        sys.stdout.write(txt)
        sys.stdout.flush()
    else:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(txt, encoding="utf-8")
        console.print(f"[dim]Wrote JSON report to {escape(str(json_out))}[/dim]")


def _render_human(payload: dict[str, Any], console: Console) -> None:
    if payload.get("error"):
        msg = f"[bold red]{escape(str(payload['error']))}[/bold red]"
        if payload.get("hint"):
            msg += f"\n\n{escape(str(payload['hint']))}"
        console.print(Panel(msg, title="dropcheck door-check"))
        return

    mode = str(payload.get("mode", "check"))
    tbl = Table(
        title=f"dropcheck door-check ({escape(mode)}) - {escape(str(payload.get('door_dir', '')))}",
        show_lines=True,
        expand=True,
    )
    tbl.add_column("Case", ratio=2)
    tbl.add_column("Kind", no_wrap=True)
    tbl.add_column("Status", no_wrap=True)
    tbl.add_column("Details", ratio=4)

    color_map = {"PASS": "green", "FROZEN": "cyan", "FAIL": "red"}
    for row in payload.get("cases", []):
        st = str(row.get("status", "FAIL"))
        col = color_map.get(st, "white")
        fails = row.get("failures") or []
        if not fails:
            detail_str = escape(str(row.get("golden_path", "")))
        else:
            detail_str = "\n".join(
                escape(f"[{f.get('kind', 'fail')}] {f.get('detail', '')}")
                for f in fails
            )
        tbl.add_row(
            escape(str(row.get("case_id", ""))),
            escape(str(row.get("case_kind", ""))),
            f"[bold {col}]{escape(st)}[/bold {col}]",
            detail_str,
        )
    console.print(tbl)

    overall_col = "green" if payload.get("ok") else "red"
    overall_lbl = "PASS" if payload.get("ok") else "FAIL"
    console.print(
        f"[bold {overall_col}]{overall_lbl}[/bold {overall_col}]  "
        f"{payload.get('n_passed', 0)}/{payload.get('n_cases', 0)} passed, "
        f"{payload.get('n_failed', 0)} failed"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="door_check.py",
        description=(
            "Local real-audio regression harness for dropcheck. "
            "Freezes deterministic golden JSON snapshots and fails loudly on phase, loudness, ho80, or severity regressions."
        ),
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=("check", "freeze"),
        default=None,
        help="Mode: 'check' (default) verifies against frozen goldens; 'freeze' writes goldens.",
    )
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Alias for 'freeze' mode.",
    )
    parser.add_argument(
        "--dir",
        dest="door_dir",
        type=Path,
        default=DEFAULT_DOOR_DIR,
        help="Local folder containing real audio bounces/stems (default: .dropcheck_door).",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        type=Path,
        default=None,
        help="Write JSON summary to PATH, or '-' for pure JSON on stdout.",
    )
    parser.add_argument(
        "--profile",
        choices=("club", "distrokid"),
        default="club",
        help="Master QC profile: 'club' (-0.5 dBTP, default) or 'distrokid' (-1.0 dBTP).",
    )
    parser.add_argument(
        "--codecs",
        action="store_true",
        help="Include lossy streaming codec round-trip checks (only with --profile distrokid).",
    )
    parser.add_argument(
        "--phase-tol",
        type=float,
        default=DEFAULT_PHASE_TOL_DEG,
        help=f"Maximum circular phase drift in degrees (default: {DEFAULT_PHASE_TOL_DEG}).",
    )
    parser.add_argument(
        "--db-tol",
        type=float,
        default=DEFAULT_DB_TOL_DB,
        help=f"Maximum loudness / ho80 drift in dB (default: {DEFAULT_DB_TOL_DB}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode == "check" and args.freeze:
        parser.error("Cannot specify both 'check' and '--freeze'")

    if args.codecs and args.profile != "distrokid":
        parser.error("--codecs requires --profile distrokid (club WAVs are lossless and skip codec checks)")

    if not math.isfinite(args.phase_tol) or args.phase_tol < 0.0:
        parser.error("--phase-tol must be a finite number >= 0")
    if not math.isfinite(args.db_tol) or args.db_tol < 0.0:
        parser.error("--db-tol must be a finite number >= 0")

    mode = "freeze" if (args.freeze or args.mode == "freeze") else "check"
    door_dir = args.door_dir.expanduser()
    json_to_stdout = args.json_out is not None and str(args.json_out) == "-"
    console = Console()

    if not door_dir.exists() or not door_dir.is_dir():
        payload = _missing_dir_result(mode, door_dir)
        if not json_to_stdout:
            _render_human(payload, console)
        _emit_json_output(payload, args.json_out, console)
        return 2

    if mode == "freeze":
        code, payload = run_freeze(
            door_dir,
            profile=args.profile,
            check_codecs=bool(args.codecs),
        )
    else:
        code, payload = run_check(
            door_dir,
            profile=args.profile,
            check_codecs=bool(args.codecs),
            phase_tol_deg=float(args.phase_tol),
            db_tol_db=float(args.db_tol),
        )

    if not json_to_stdout:
        _render_human(payload, console)
    _emit_json_output(payload, args.json_out, console)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
