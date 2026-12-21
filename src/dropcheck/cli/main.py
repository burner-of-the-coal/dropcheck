"""Typer CLI for dropcheck: kb, audit, diff, ab, release, grid."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from dropcheck import __version__
from dropcheck.core.beatgrid import tempo_grid_ms
from dropcheck.core.blind_ab import create_blind_session, reveal_blind_session
from dropcheck.core.diff import diff_audits
from dropcheck.core.doctor import DEFAULT_PORT as DOCTOR_DEFAULT_PORT, exit_code as doctor_exit_code, run_doctor
from dropcheck.core.master_qc import check_release_readiness
from dropcheck.core.pipeline import AUDIO_EXTS, run_kb_check, run_mix_audit
from dropcheck.core.watcher import watch_folder
from dropcheck.core.workspace import DEFAULT_WORKSPACE_DIR, WorkspaceStore

app = typer.Typer(
    name="dropcheck",
    help="Truth-tested acoustic forensics, blind A/B studio, and release QC for electronic music producers.",
    no_args_is_help=True,
)
ab_app = typer.Typer(help="Create and reveal pure-linear loudness-matched blind A/B listening sessions.")
app.add_typer(ab_app, name="ab")

console = Console()


def _emit_json(data: dict, json_out: Path | None) -> None:
    if json_out is None:
        return
    txt = json.dumps(data, indent=2) + "\n"
    if str(json_out) == "-":
        sys.stdout.write(txt)
    else:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(txt)
        console.print(Text(f"Wrote JSON report to {json_out}", style="dim"))


def _render_prescriptions(prescriptions: list[dict]) -> None:
    if not prescriptions:
        console.print(Panel("[bold green]No physical mix defects flagged by automated gates.[/bold green]\n[dim]Reminder: measurements catch defects, not musicality — always run a blind ear check.[/dim]", title="Action Plan"))
        return
    tbl = Table(title="Ranked DAW Action Plan (Verified Physical Findings)", show_lines=True, expand=True)
    tbl.add_column("Sev", no_wrap=True)
    tbl.add_column("Target", ratio=2)
    tbl.add_column("Measured Fact", ratio=3)
    tbl.add_column("Recommended Fix", ratio=4)
    color_map = {"CRITICAL": "bold red", "WARN": "bold yellow", "INFO": "cyan"}
    for p in prescriptions:
        sev = p["severity"]
        c = color_map.get(sev, "white")
        tbl.add_row(f"[{c}]{sev}[/{c}]", p["target"], p["measurement"], p["action"])
    console.print(tbl)


def _render_phase(ph: dict) -> None:
    st = ph["status"]
    color = {"PASS": "green", "WARN": "yellow", "FAIL": "red"}.get(st, "white")
    sub = ph.get("sub_stereo") or {}
    lines = [
        f"Status: [bold {color}]{st}[/bold {color}]   |   Beats analyzed: {ph['beats_analyzed']}   |   Primary pitch: {ph['primary_note']} ({ph['primary_f0_hz']:.2f} Hz)",
        f"Handoff Phase: [bold]{ph['handoff_phase_signed_deg']:+.2f}°[/bold] (abs {ph['handoff_phase_deg']:.2f}°, max {ph['handoff_phase_max_deg']:.2f}°)   |   80 ms Sum Gain: [bold]{ph['handoff_cancel_80ms_db']:+.2f} dB[/bold]",
        f"DAW Fix Offset: shift bass phase [bold]{ph['fix_shift_deg']:+.1f}°[/bold]  OR  nudge bass timing [bold]{ph['fix_nudge_ms']:+.2f} ms[/bold]",
        f"Sub Stereo (20-150 Hz): S/M = {sub.get('side_to_mid_db')} dB   |   corr = {sub.get('corr')}   |   mono loss = {sub.get('mono_loss_db')} dB",
    ]
    if len(ph.get("per_note_phase_deg") or {}) > 1:
        notes_str = "  ".join(
            f"{nk}: {v['phase_signed_deg']:+.1f}° ({v['beats']}b)"
            for nk, v in ph["per_note_phase_deg"].items()
        )
        lines.append(f"Multi-note breakdown: {notes_str}")
    console.print(Panel("\n".join(lines), title="Kick + Bass Phase Microscope"))


def _render_diff_table(res: dict, title: str | Text | None = None) -> None:
    hdr = title or f"Bounce Regression Diff (Improved: {res['n_improved']}, Regressed: {res['n_regressed']})"
    tbl = Table(title=hdr)
    tbl.add_column("Metric")
    tbl.add_column("Old", justify="right")
    tbl.add_column("New", justify="right")
    tbl.add_column("Delta", justify="right")
    tbl.add_column("Status")
    c_map = {"IMPROVED": "bold green", "REGRESSED": "bold red", "CHANGED": "cyan", "UNCHANGED": "dim"}
    for row in res.get("changes", []):
        c = c_map.get(row["status"], "white")
        tbl.add_row(
            row["metric"],
            f"{row['old']} {row['unit']}",
            f"{row['new']} {row['unit']}",
            f"{row['delta']:+.3f}",
            f"[{c}]{row['status']}[/{c}]",
        )
    console.print(tbl)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"dropcheck {__version__}")
        raise typer.Exit(0)


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show dropcheck version and exit.",
    ),
) -> None:
    """Truth-tested acoustic forensics, blind A/B studio, and release QC for electronic music producers."""


@app.command()
def version() -> None:
    """Show dropcheck version."""
    console.print(f"dropcheck {__version__}")


@app.command()
def grid(bpm: float = typer.Argument(..., help="Track tempo in BPM (e.g. 142.0)")) -> None:
    """Print exact tempo-locked delay taps, pre-delays, and reverb RT60 targets."""
    g = tempo_grid_ms(bpm)
    tbl = Table(title=f"Tempo-Locked Time Grid @ {g['bpm']} BPM")
    tbl.add_column("Division / Role")
    tbl.add_column("Time", justify="right")
    rows = [
        ("1/64 (drop-pocket pre-delay)", f"{g['div_1_64_ms']:.3f} ms"),
        ("1/32 (break/pad pre-delay)", f"{g['div_1_32_ms']:.3f} ms"),
        ("1/16 (bass/arp step)", f"{g['div_1_16_ms']:.3f} ms"),
        ("1/8 (fast ping-pong / dual R)", f"{g['div_1_8_ms']:.3f} ms"),
        ("3/16 (dotted-8th psy delay)", f"{g['div_3_16_ms']:.3f} ms"),
        ("1/4 (1 beat)", f"{g['beat_ms']:.3f} ms"),
        ("1 bar", f"{g['bar_ms']:.3f} ms"),
        ("0.5-bar RT60 (tight drop room)", f"{g['rt60_half_bar_s']:.4f} s"),
        ("1-bar RT60 (lead/vocal throw)", f"{g['rt60_1bar_s']:.4f} s"),
        ("2-bar RT60 (break/transition wash)", f"{g['rt60_2bar_s']:.4f} s"),
        ("4-bar RT60 (outro hall)", f"{g['rt60_4bar_s']:.4f} s"),
    ]
    for k, v in rows:
        tbl.add_row(k, v)
    console.print(tbl)


@app.command()
def kb(
    kick: Path = typer.Argument(..., help="Solo kick WAV/FLAC"),
    bass: Path = typer.Argument(..., help="Solo bass WAV/FLAC"),
    bpm: Optional[float] = typer.Option(None, "--bpm", help="Track BPM (auto-detected if omitted)"),
    key: Optional[str] = typer.Option(None, "--key", help="Root bass key or Hz (e.g. Gm, G1, 49.0); auto-detected if omitted"),
    bass_style: str = typer.Option("rolling_16th", "--bass-style", help="Bass timing: rolling_16th | offbeat_8th | sustained_sub"),
    drop_bar: Optional[int] = typer.Option(None, "--drop-bar", help="1-based bar to start analysis window"),
    drop_bars: int = typer.Option(8, "--drop-bars", help="Number of bars in drop window"),
    refs: Optional[Path] = typer.Option(None, "--refs", help="Optional folder of commercial reference tracks"),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write JSON output to path (or '-' for stdout)"),
) -> None:
    """Analyze Kick + Bass phase handoff, sub-stereo integrity, and punch against references."""
    report = run_kb_check(
        kick, bass, bpm=bpm, key=key, bass_style=bass_style,
        drop_bar=drop_bar, drop_bars=drop_bars, refs_dir=refs,
    )
    if str(json_out) == "-":
        _emit_json(report, json_out)
        return
    _render_phase(report["phase"])
    telem = report["drop_telemetry"]
    console.print(
        f"[bold]Drop Punch:[/bold] K0/B23 = {telem['k0_over_b23_db']:+.2f} dB  |  "
        f"K_full = {telem['k_full_mid_db']:.2f} dB  |  K_low = {telem['k_low_mid_db']:.2f} dB  |  "
        f"Low share = {telem['low_pct_st']:.1f}%"
    )
    _render_prescriptions(report["prescriptions"])
    _emit_json(report, json_out)


@app.command()
def audit(
    stems: Optional[Path] = typer.Option(None, "--stems", help="Folder containing exported track stems"),
    master: Optional[Path] = typer.Option(None, "--master", help="Mastered stereo WAV/FLAC"),
    premaster: Optional[Path] = typer.Option(None, "--premaster", help="Optional pre-limiter bounce WAV/FLAC"),
    bpm: Optional[float] = typer.Option(None, "--bpm", help="Track BPM (auto-detected if omitted)"),
    key: Optional[str] = typer.Option(None, "--key", help="Root bass key or Hz (e.g. Gm, G1; auto-detected if omitted)"),
    kick_name: Optional[str] = typer.Option(None, "--kick-name", help="Explicit kick stem filename (without extension)"),
    bass_name: Optional[str] = typer.Option(None, "--bass-name", help="Explicit bass stem filename (without extension)"),
    drop_bar: Optional[int] = typer.Option(None, "--drop-bar", help="1-based bar to start drop audit window"),
    drop_bars: int = typer.Option(8, "--drop-bars", help="Bars in drop audit window"),
    refs: Optional[Path] = typer.Option(None, "--refs", help="Optional folder of commercial reference tracks"),
    profile: str = typer.Option("club", "--profile", help="True Peak engineering guideline: 'club' (-0.5 dBTP) or 'distrokid' (-1.0 dBTP streaming)"),
    limiter_gain: Optional[float] = typer.Option(None, "--limiter-gain", help="Exact limiter input gain (dB) if known; auto-estimated if omitted"),
    limiter_ceiling: float = typer.Option(0.0, "--limiter-ceiling", help="Limiter output ceiling (dB), e.g. -0.5"),
    save_workspace: bool = typer.Option(False, "--save-workspace", help="Atomically save snapshot + auto-diff to dropcheck Studio workspace"),
    label: Optional[str] = typer.Option(None, "--label", help="Bounce label when saving to workspace (defaults to master/folder name)"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", help="Override Studio workspace directory (default: ~/.dropcheck/studio_workspace)"),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write full JSON report to path (or '-' for stdout)"),
) -> None:
    """Run full mix forensics: phase handoff, per-stem sub-leak, peak blame, limiter GR, refs & seams."""
    report = run_mix_audit(
        bpm=bpm, stems_dir=stems, master_path=master, premaster_path=premaster,
        kick_name=kick_name, bass_name=bass_name, key=key, drop_bar=drop_bar, drop_bars=drop_bars,
        refs_dir=refs, profile=profile, limiter_gain_db=limiter_gain, limiter_ceiling_db=limiter_ceiling,
    )
    saved_entry: dict | None = None
    if save_workspace:
        store = WorkspaceStore(workspace)
        saved_entry = store.append_snapshot(
            report,
            label=label,
            source="cli",
            master_path=master,
            stems_dir=stems,
            auto_diff=True,
        )
        report["snapshot_id"] = saved_entry["id"]
        report["snapshot_label"] = saved_entry["label"]
        if saved_entry.get("diff_vs_prev") is not None:
            report["prev_label"] = saved_entry.get("prev_label")
            report["diff_vs_prev"] = saved_entry["diff_vs_prev"]

    if str(json_out) == "-":
        _emit_json(report, json_out)
        return

    if report.get("master_ebur128"):
        e = report["master_ebur128"]
        console.print(Panel(
            f"Integrated: [bold]{e['lufs']:.2f} LUFS[/bold]  |  True Peak: [bold]{e['true_peak_db']:+.2f} dBTP[/bold]  |  "
            f"LRA: {e['lra']:.1f} LU  |  PLR: {e['plr_db']:.2f} dB  |  Profile: {profile}",
            title="Master Loudness (EBU R128)",
        ))

    if report.get("phase"):
        _render_phase(report["phase"])

    if report.get("limiter_gr"):
        g = report["limiter_gr"]
        est = " (auto-est)" if g["gain_estimated"] else ""
        is_approx = g.get("source") == "stem_sum_approx"
        gr_hdr = "Master Bus Dynamics (Approx., Stems -> Master)" if is_approx else "Limiter GR"
        console.print(
            f"[bold]{gr_hdr}:[/bold] Peak = {g['peak_gr_db']:.2f} dB (4x TP: {g['true_peak_gr_db']:.2f} dB)  |  "
            f"RMS = {g['rms_gr_db']:.2f} dB  |  1ms 99p = {g['gr_1ms_99p_db']:.2f} dB  |  "
            f"Gain = {g['effective_gain_db']:+.2f} dB{est}  |  Lag = {g['lag_samples']} smp"
        )

    if report.get("stems"):
        st = report["stems"]
        tbl = Table(title=f"Stem Forensics (All-Music Sub Leak = {st.get('all_music_sub_leak_db')} dB re K+B)")
        tbl.add_column("Stem")
        tbl.add_column("Role", width=8)
        tbl.add_column("Peak", justify="right")
        tbl.add_column("Clips", justify="right")
        tbl.add_column("Sub Leak", justify="right")
        tbl.add_column("150-400", justify="right")
        tbl.add_column("LM S/M", justify="right")
        for row in st["stems"]:
            leak_s = "-" if row["sub_leak_db"] is None else f"{row['sub_leak_db']:+.1f} dB"
            sm_s = "-" if row["lowmid_sm_db"] is None else f"{row['lowmid_sm_db']:+.1f} dB"
            tbl.add_row(
                row["name"], row["role"], f"{row['peak_dbfs']:+.1f}",
                str(row["clipped_samples"]), leak_s, f"{row['lowmid_re_kb_db']:+.1f} dB", sm_s,
            )
        console.print(tbl)

        if st.get("peak_blame"):
            pb0 = st["peak_blame"][0]
            shares = ", ".join(f"{k}: {v:.0f}%" for k, v in list(pb0["shares_pct"].items())[:4])
            loc = f"bar {pb0['bar']}" if "bar" in pb0 else f"{pb0['time_s']}s"
            console.print(f"[bold]Worst Summed Peak ({loc}, {pb0['peak_dbfs']:+.2f} dBFS):[/bold] {shares}")

    if report.get("ref_comparison") and report["ref_comparison"].get("n_refs", 0) > 0:
        rc = report["ref_comparison"]
        tbl = Table(title=f"Reference Diff vs {rc['n_refs']} Refs (16-Band RMS Err = {rc['spec_rms_err_db']:.2f} dB)")
        tbl.add_column("Band (Hz)")
        tbl.add_column("Delta vs Ref Med (dB)", justify="right")
        for b, d in rc["spec_16band_diff_db"].items():
            color = "red" if abs(d) >= 3.0 else ("yellow" if abs(d) >= 2.0 else "green")
            tbl.add_row(b, f"[{color}]{d:+.2f}[/{color}]")
        console.print(tbl)

    _render_prescriptions(report["prescriptions"])
    if saved_entry is not None:
        ws_path = (workspace.expanduser() if workspace else DEFAULT_WORKSPACE_DIR)
        console.print(Text.assemble(
            ("Saved workspace snapshot: ", "bold green"),
            str(saved_entry["label"]),
            " (",
            (f"{saved_entry['id']} → {ws_path}", "dim"),
            ")",
        ))
        if saved_entry.get("cached_clip_error"):
            console.print(Text.assemble(
                ("Warning: ", "bold yellow"),
                f"Active-drop clip caching failed ({saved_entry['cached_clip_error']})",
            ))
        if saved_entry.get("prev_diff_error"):
            console.print(Text.assemble(
                ("Warning: ", "bold yellow"),
                str(saved_entry["prev_diff_error"]),
            ))
        if saved_entry.get("diff_vs_prev"):
            d_prev = saved_entry["diff_vs_prev"]
            _render_diff_table(
                d_prev,
                title=Text(
                    f"Auto-Diff: {saved_entry.get('prev_label')} → {saved_entry['label']} "
                    f"(Improved: {d_prev['n_improved']}, Regressed: {d_prev['n_regressed']})"
                ),
            )
    _emit_json(report, json_out)


def _render_watch_event(kind: str, payload: dict) -> None:
    if kind == "detected":
        console.print(Text.assemble(
            (f"→ Stabilized {payload['kind']}:", "cyan"),
            " ",
            (str(payload["label"]), "bold"),
            " — running audit...",
        ))
    elif kind == "ingested":
        rep = payload.get("report") or {}
        ebu = rep.get("master_ebur128") or {}
        ph = rep.get("phase") or {}
        line = Text.assemble(
            (f"✓ Ingested {payload['snapshot_label']}", "bold green"),
            " (",
            (str(payload["snapshot_id"]), "dim"),
            ")",
        )
        if ebu.get("lufs") is not None:
            line.append(f"  |  {ebu['lufs']:.2f} LUFS / {ebu.get('true_peak_db', 0.0):+.2f} dBTP")
        if ph.get("handoff_phase_deg") is not None:
            line.append(f"  |  K+B {ph['handoff_phase_signed_deg']:+.1f}° ({ph['status']})")
        console.print(line)
        summ = payload.get("summary") or {}
        if summ.get("cached_clip_error"):
            console.print(Text.assemble(
                ("Warning: ", "bold yellow"),
                f"Active-drop clip caching failed ({summ['cached_clip_error']})",
            ))
        if summ.get("prev_diff_error"):
            console.print(Text.assemble(
                ("Warning: ", "bold yellow"),
                str(summ["prev_diff_error"]),
            ))
        d_prev = payload.get("diff_vs_prev")
        if isinstance(d_prev, dict):
            _render_diff_table(
                d_prev,
                title=Text(
                    f"Bounce Diff: {payload.get('prev_label')} → {payload['snapshot_label']} "
                    f"(Improved: {d_prev['n_improved']}, Regressed: {d_prev['n_regressed']})"
                ),
            )
    elif kind == "error":
        console.print(Text.assemble(
            (f"✕ Failed ingesting {payload.get('label')}:", "bold red"),
            " ",
            str(payload.get("error")),
        ))


@app.command()
def watch(
    folder: Path = typer.Argument(..., help="Bounce folder to watch for new master WAVs or stem subfolders"),
    workspace: Optional[Path] = typer.Option(
        None, "--workspace", help="Studio workspace dir (default: ~/.dropcheck/studio_workspace)"
    ),
    studio_url: Optional[str] = typer.Option(
        None, "--studio-url", help="Optional localhost Studio URL (e.g. http://127.0.0.1:8765) to POST /api/ingest"
    ),
    debounce: float = typer.Option(2.0, "--debounce", help="Seconds a bounce must remain unchanged before ingesting"),
    poll_interval: float = typer.Option(0.5, "--poll-interval", help="Folder poll interval in seconds"),
    process_existing: bool = typer.Option(False, "--process-existing", help="Ingest bounces already present at startup"),
    bpm: Optional[float] = typer.Option(None, "--bpm", help="Track BPM (auto-detected if omitted)"),
    key: Optional[str] = typer.Option(None, "--key", help="Root bass key or Hz (auto-detected if omitted)"),
    bass_style: str = typer.Option("rolling_16th", "--bass-style", help="Bass timing: rolling_16th | offbeat_8th | sustained_sub"),
    drop_bar: Optional[int] = typer.Option(None, "--drop-bar", help="1-based bar to start drop audit window"),
    drop_bars: int = typer.Option(8, "--drop-bars", help="Bars in drop audit window"),
    refs: Optional[Path] = typer.Option(None, "--refs", help="Optional folder of commercial reference tracks"),
    profile: str = typer.Option("club", "--profile", help="True Peak guideline: 'club' (-0.5 dBTP) or 'distrokid' (-1.0 dBTP)"),
) -> None:
    """Watch a DAW bounce folder with debounced file-stability detection, auto-audit, auto-diff, and live Studio sync."""
    watch_dir = folder.expanduser()
    if not watch_dir.exists() or not watch_dir.is_dir():
        console.print(Text.assemble(
            ("Watch folder not found: ", "bold red"),
            str(watch_dir),
        ))
        raise typer.Exit(code=2)

    ws_dir = workspace.expanduser() if workspace else DEFAULT_WORKSPACE_DIR
    dest_prefix, dest_val = (
        ("Studio API: ", str(studio_url))
        if studio_url
        else ("Workspace: ", str(ws_dir))
    )
    console.print(Panel(
        Text.assemble(
            "Watching ",
            (str(watch_dir.resolve()), "bold cyan"),
            f" (debounce {debounce:.1f}s · poll {poll_interval:.2f}s)\n",
            dest_prefix,
            (dest_val, "cyan"),
            "\n",
            (
                "Drop any DAW master bounce or stem subfolder here — half-written WAVs are held until stable. Ctrl+C to stop.",
                "dim",
            ),
        ),
        title="dropcheck Bounce Watch",
    ))

    try:
        watch_folder(
            watch_dir,
            workspace_dir=ws_dir,
            studio_url=studio_url,
            debounce_s=debounce,
            poll_interval_s=poll_interval,
            process_existing=process_existing,
            bpm=bpm,
            key=key,
            bass_style=bass_style,
            drop_bar=drop_bar,
            drop_bars=drop_bars,
            refs_dir=refs,
            profile=profile,
            on_event=_render_watch_event,
        )
    except ValueError as exc:
        console.print(Text.assemble(("Error: ", "bold red"), str(exc)))
        raise typer.Exit(code=2) from exc
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped watching.[/dim]")


@app.command()
def diff(
    old_json: Path = typer.Argument(..., help="Baseline audit JSON (e.g. bounce v13)"),
    new_json: Path = typer.Argument(..., help="Updated audit JSON (e.g. bounce v14)"),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write diff JSON to path (or '-' for stdout)"),
) -> None:
    """Compare two bounce audit JSONs to catch mix regressions and verify gains."""
    d_old = json.loads(old_json.read_text())
    d_new = json.loads(new_json.read_text())
    res = diff_audits(d_old, d_new)
    if str(json_out) == "-":
        _emit_json(res, json_out)
        return
    _render_diff_table(res)
    _emit_json(res, json_out)


@app.command()
def release(
    master: Path = typer.Argument(..., help="Final master WAV/FLAC to verify before release"),
    target: str = typer.Option("distrokid", "--target", help="Guideline profile: 'distrokid' (-1.0 dBTP streaming + AAC/Vorbis/Opus check) or 'club' (-0.5 dBTP lossless WAV)"),
    no_codecs: bool = typer.Option(False, "--no-codecs", help="Skip AAC/Vorbis/Opus lossy transcode round-trip checks"),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write JSON report to path (or '-' for stdout)"),
) -> None:
    """Verify master against Streaming (-1.0 dBTP + AAC/Vorbis/Opus check) or Club (-0.5 dBTP) engineering guidelines."""
    res = check_release_readiness(master, target=target, check_codecs=not no_codecs)
    if str(json_out) == "-":
        _emit_json(res, json_out)
        return
    e = res["ebur128"]
    c = res["codec_roundtrip_tp_dbtp"]
    enc_used = res.get("codec_encoders_used") or {}
    sn = res["streaming_normalization"]
    sub100 = res.get("sub_stereo_20_100") or {}
    gate_details = res.get("gate_details") or []
    gate_by_id = {g["id"]: g for g in gate_details if "id" in g}
    has_warn = any(g.get("status") == "warn" for g in gate_details)
    if not res["passed"]:
        overall_badge = ("FAIL", "bold red")
    elif has_warn:
        overall_badge = ("PASS (with guideline warnings)", "bold yellow")
    else:
        overall_badge = ("PASS", "bold green")
    target_lbl = "STREAMING" if target == "distrokid" else "CLUB WAV"
    if target == "club":
        codec_parts: tuple = ("Lossy Round-Trip TP: ", ("skipped (club lossless WAV)", "dim"))
    elif no_codecs:
        codec_parts = ("Lossy Round-Trip TP: ", ("skipped (--no-codecs)", "dim"))
    else:
        def _fmt_tp(key: str, v: float | None) -> str:
            enc = enc_used.get(key)
            enc_txt = f" [{enc}]" if enc else ""
            return f"{v:+.2f} dBTP{enc_txt}" if v is not None else "unavailable"

        codec_parts = (
            f"Lossy Round-Trip TP: AAC 256k = {_fmt_tp('aac_256k', c.get('aac_256k'))}  |  "
            f"Vorbis 160k = {_fmt_tp('vorbis_160k', c.get('vorbis_160k'))}  |  "
            f"Opus 160k = {_fmt_tp('opus_160k', c.get('opus_160k'))}",
        )
    console.print(Panel(
        Text.assemble(
            f"Overall ({target_lbl}): ",
            overall_badge,
            "\n",
            f"EBU R128: I = {e['lufs']:.2f} LUFS  |  TP = {e['true_peak_db']:+.2f} dBTP (guideline <= {res['tp_ceiling_dbtp']:.1f})  |  LRA = {e['lra']:.1f} LU\n",
            *codec_parts,
            "\n",
            f"Streaming Norm Estimate: Spotify {sn['spotify_gain_db']:+.1f} dB  |  Apple {sn['apple_music_gain_db']:+.1f} dB  |  YouTube {sn['youtube_gain_db']:+.1f} dB\n",
            f"Clipped Samples: {res['clipped_samples']}  |  20-100 Hz Mono Loss: {sub100.get('mono_loss_db')} dB (S/M {sub100.get('side_to_mid_db')} dB)  |  Ending: {(res.get('outro_exit') or {}).get('reason', '-')}",
        ),
        title=Text(f"Release QC — {master.name}"),
    ))
    tbl = Table(title="Release Gates")
    tbl.add_column("Gate", no_wrap=True)
    tbl.add_column("Result", no_wrap=True)
    tbl.add_column("Detail")
    status_style = {
        "pass": ("PASS", "green"),
        "warn": ("WARN", "yellow"),
        "fail": ("FAIL", "red"),
        "info": ("INFO", "dim"),
        "pending": ("TESTING", "cyan"),
    }
    for k, ok in res["checks"].items():
        g = gate_by_id.get(k)
        st = (g.get("status") if g else None) or ("pass" if ok else "fail")
        lbl, style = status_style.get(st, ("PASS", "green") if ok else ("FAIL", "red"))
        tbl.add_row(Text(k), Text(lbl, style=style), Text(str(g.get("detail") or "") if g else ""))
    console.print(tbl)
    _emit_json(res, json_out)


@ab_app.command("create")
def ab_create(
    inputs: list[Path] = typer.Argument(..., help="Audio files or folders to shuffle into a blind A/B pack"),
    out: Path = typer.Option(..., "--out", help="Output folder for anonymous A/B/C WAVs + scan file"),
    bpm: Optional[float] = typer.Option(None, "--bpm", help="Optional fixed BPM (auto-detected per track if omitted)"),
    mode: str = typer.Option("linear115", "--mode", help="'linear115' (pure linear -11.5 LUFS) or 'drop7' (-7.0 LUFS TP-guarded)"),
    clip_bars: int = typer.Option(8, "--clip-bars", help="Bars per excerpt"),
    seed: Optional[int] = typer.Option(None, "--seed", help="Optional RNG seed for reproducible shuffling"),
) -> None:
    """Generate a shuffled, pure-linear loudness-matched blind A/B listening pack."""
    tracks: list[tuple[str, Path, float | None]] = []
    for p in inputs:
        if p.is_dir():
            for fp in sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() in AUDIO_EXTS):
                tracks.append((fp.stem, fp, bpm))
        elif p.is_file():
            tracks.append((p.stem, p, bpm))
    res = create_blind_session(tracks, out_dir=out, mode=mode, clip_bars=clip_bars, seed=seed)
    console.print(Panel(
        f"Created [bold]{res['n_clips']}[/bold] blind clips in [bold]{res['out_dir']}[/bold] ({res['mode']} @ {res['target_lufs']} LUFS)\n"
        f"1. Listen blind to: [cyan]{res['scan_wav']}[/cyan] (timestamps: {res['timestamps_txt']})\n"
        f"2. Fill pass/veto in: [cyan]{res['verdicts_template']}[/cyan]\n"
        f"3. Reveal & mine Acoustic DNA: [bold]dropcheck ab reveal {res['out_dir']} --verdicts {res['verdicts_template']}[/bold]",
        title="Blind A/B Pack Ready (Zero Spoilers Printed)",
    ))


@ab_app.command("reveal")
def ab_reveal(
    session_dir: Path = typer.Argument(..., help="Folder created by `dropcheck ab create`"),
    verdicts: Optional[Path] = typer.Option(None, "--verdicts", help="Filled verdicts TSV file"),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write reveal JSON to path (or '-' for stdout)"),
) -> None:
    """Reveal blind spoiler key and compare Acoustic DNA of liked vs vetoed tracks."""
    res = reveal_blind_session(session_dir, verdicts_path=verdicts)
    if str(json_out) == "-":
        _emit_json(res, json_out)
        return
    tbl = Table(title="Blind A/B Reveal")
    tbl.add_column("Slot", width=6)
    tbl.add_column("Verdict", width=8)
    tbl.add_column("Track")
    tbl.add_column("In LUFS", justify="right")
    tbl.add_column("Gain", justify="right")
    tbl.add_column("K0/B23", justify="right")
    tbl.add_column("Notes")
    for r in res["revealed"]:
        v = r["verdict"] or "-"
        vc = "green" if v == "pass" else ("red" if v == "veto" else "dim")
        tbl.add_row(
            r["slot"], f"[{vc}]{v}[/{vc}]", r["source_label"],
            f"{r['lufs_in']:.1f}", f"{r['gain_db']:+.1f} dB",
            f"{r['k0_over_b23_db']:+.2f}" if r["k0_over_b23_db"] is not None else "-",
            r["notes"],
        )
    console.print(tbl)
    dna = res.get("acoustic_dna_diff") or {}
    if dna.get("scalar_deltas"):
        dtbl = Table(title=f"Acoustic DNA: Blind Winners ({dna['n_liked']}) vs Vetoed ({dna['n_vetoed']})")
        dtbl.add_column("Metric")
        dtbl.add_column("Liked Med", justify="right")
        dtbl.add_column("Vetoed Med", justify="right")
        dtbl.add_column("Liked - Vetoed", justify="right")
        for k, v in dna["scalar_deltas"].items():
            dtbl.add_row(k, f"{v['liked_median']:.2f}", f"{v['vetoed_median']:.2f}", f"{v['liked_minus_vetoed']:+.2f}")
        console.print(dtbl)
    _emit_json(res, json_out)


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host (default localhost only)"),
    port: int = typer.Option(8765, "--port", help="Bind port"),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not auto-open browser tab"),
    workspace: Optional[Path] = typer.Option(
        None, "--workspace", help="Directory for persistent bounce snapshots (default: ~/.dropcheck/studio_workspace)"
    ),
) -> None:
    """Launch the 100% local dropcheck Studio UI & Blind A/B Listening Room in your browser."""
    import uvicorn
    from dropcheck.web.app import create_app

    allowed = {"127.0.0.1", "localhost", "::1"}
    norm_host = host.strip().lower().strip("[]")
    if norm_host not in allowed:
        console.print(
            "[bold red]Refusing non-localhost bind host.[/bold red] dropcheck Studio accepts local file paths and is "
            "designed strictly for loopback hosts (`127.0.0.1`, `localhost`, or `::1`)."
        )
        raise typer.Exit(code=2)

    ws_dir = (workspace.expanduser() if workspace else DEFAULT_WORKSPACE_DIR)
    url_host = f"[{norm_host}]" if ":" in norm_host else norm_host
    url = f"http://{url_host}:{port}"
    console.print(Panel(
        f"Starting local dropcheck Studio at [bold cyan]{url}[/bold cyan]\n"
        f"[dim]100% local · Zero cloud uploads · Bounce history saved in {ws_dir} · Ctrl+C to stop[/dim]",
        title="dropcheck Studio",
    ))
    if not no_browser:
        import threading
        import webbrowser

        def _open() -> None:
            import time
            time.sleep(0.8)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    studio_app = create_app(workspace_dir=ws_dir, allowed_hosts=allowed)

    class _GracefulStudioServer(uvicorn.Server):
        def handle_exit(self, sig: int, frame: object) -> None:
            notify_fn = getattr(studio_app.state, "_notify_shutdown", None)
            if callable(notify_fn):
                notify_fn()
            super().handle_exit(sig, frame)

    config = uvicorn.Config(
        studio_app,
        host=norm_host,
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=1,
    )
    server = _GracefulStudioServer(config)
    server.run()


@app.command()
def doctor(
    workspace: Optional[Path] = typer.Option(
        None, "--workspace", help="Studio workspace dir to check (default: ~/.dropcheck/studio_workspace)"
    ),
    port: int = typer.Option(DOCTOR_DEFAULT_PORT, "--port", help="Studio port to check on 127.0.0.1"),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Exit 1 on warnings as well as failures (on Windows the workspace check is never better than WARN, so --strict always exits 1 on Windows)",
    ),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Write JSON report to path (or '-' for stdout)"),
) -> None:
    """Fast read-only check of Python, ffmpeg, audio encoders, workspace health, and the Studio port. Exit 0 = ok, 1 = problems."""
    report = run_doctor(workspace=workspace, port=port)
    if str(json_out) != "-":
        color = {"PASS": "green", "WARN": "yellow", "FAIL": "red", "SKIP": "dim"}
        tbl = Table(title="dropcheck doctor", show_lines=True, expand=True)
        tbl.add_column("Check", no_wrap=True)
        tbl.add_column("Status", no_wrap=True)
        tbl.add_column("Detail", ratio=3)
        tbl.add_column("Fix", ratio=3)
        for c in report["checks"]:
            col = color[c["status"]]
            tbl.add_row(
                Text(c["name"]),
                f"[bold {col}]{c['status']}[/bold {col}]",
                Text(c["detail"]),
                Text(c["hint"] or ""),
            )
        console.print(tbl)
        col = color[report["status"]]
        console.print(
            f"[bold {col}]{report['status']}[/bold {col}]  "
            f"{report['n_pass']} passed, {report['n_warn']} warning(s), {report['n_fail']} failure(s), "
            f"{report['n_skip']} skipped"
        )
    _emit_json(report, json_out)
    code = doctor_exit_code(report, strict=strict)
    if code:
        raise typer.Exit(code=code)


@app.command()
def mcp() -> None:
    """Start the Verified MCP server (stdio) for Claude, Gemini, Cursor, or ableton-mcp workflows."""
    try:
        from dropcheck.mcp.server import run_stdio_server
    except ImportError as exc:
        console.print(
            "[bold red]MCP extras not installed.[/bold red] Run: [cyan]uv sync --extra mcp[/cyan] "
            "or [cyan]pip install 'dropcheck[mcp]'[/cyan]"
        )
        raise typer.Exit(code=1) from exc
    run_stdio_server()


if __name__ == "__main__":
    app()
