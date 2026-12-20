"""Bounce-over-bounce regression diff engine ("git diff / CI for your mix")."""

from __future__ import annotations

from typing import Any


def _get(d: dict, path: tuple[str, ...]) -> float | int | None:
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur if isinstance(cur, (int, float)) else None


# (label, json_path, direction: 'lower'|'higher'|'info', min_change_threshold, unit)
_METRIC_RULES: tuple[tuple[str, tuple[str, ...], str, float, str], ...] = (
    ("Handoff phase", ("phase", "handoff_phase_deg"), "lower", 1.5, "deg"),
    ("Handoff 80ms sum gain", ("phase", "handoff_cancel_80ms_db"), "higher", 0.15, "dB"),
    ("Sub stereo S/M", ("phase", "sub_stereo", "side_to_mid_db"), "lower", 2.0, "dB"),
    ("All-music sub leak", ("stems", "all_music_sub_leak_db"), "lower", 2.0, "dB"),
    ("Master Peak GR", ("limiter_gr", "peak_gr_db"), "lower", 0.25, "dB"),
    ("Master RMS GR", ("limiter_gr", "rms_gr_db"), "lower", 0.10, "dB"),
    ("True Peak", ("master_ebur128", "true_peak_db"), "lower", 0.15, "dBTP"),
    ("Integrated LUFS", ("master_ebur128", "lufs"), "info", 0.20, "LUFS"),
    ("Master PLR", ("master_ebur128", "plr_db"), "info", 0.25, "dB"),
    ("Ref spectral RMS err", ("ref_comparison", "spec_rms_err_db"), "lower", 0.20, "dB"),
    ("Kick/Bass K0/B23 punch", ("drop_telemetry", "k0_over_b23_db"), "info", 0.30, "dB"),
    ("Boundary seams flagged", ("seams", "n_flagged"), "lower", 0.5, "count"),
)


def diff_audits(old_report: dict, new_report: dict) -> dict:
    """Compare two `dropcheck audit` JSON reports and flag improvements vs regressions."""
    changes: list[dict] = []
    n_improved = 0
    n_regressed = 0
    for label, path, direction, tol, unit in _METRIC_RULES:
        v_old = _get(old_report, path)
        v_new = _get(new_report, path)
        if v_old is None or v_new is None:
            continue
        delta = round(float(v_new) - float(v_old), 3)
        if abs(delta) < tol:
            status = "UNCHANGED"
        elif direction == "info":
            status = "CHANGED"
        elif (direction == "lower" and delta < 0.0) or (direction == "higher" and delta > 0.0):
            status = "IMPROVED"
            n_improved += 1
        else:
            status = "REGRESSED"
            n_regressed += 1
        changes.append({
            "metric": label,
            "unit": unit,
            "old": round(float(v_old), 3),
            "new": round(float(v_new), 3),
            "delta": delta,
            "status": status,
        })

    return {
        "n_improved": n_improved,
        "n_regressed": n_regressed,
        "has_regressions": n_regressed > 0,
        "changes": changes,
        "ear_check_required": True,
    }
