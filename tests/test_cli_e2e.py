"""End-to-end CLI smoke tests using Typer CliRunner on synthetic WAVs."""

from __future__ import annotations

import json
import math
import re

import numpy as np
from typer.testing import CliRunner

from dropcheck import __version__
from dropcheck.cli.main import app
from dropcheck.core.io import write_pcm24_wav

SR = 48000
runner = CliRunner()
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def test_cli_version_flags_and_help():
    for flag in ("--version", "-V", "version"):
        r = runner.invoke(app, [flag])
        assert r.exit_code == 0, (flag, r.output)
        assert f"dropcheck {__version__}" in _ANSI_RE.sub("", r.stdout)

    r_help = runner.invoke(app, ["--help"])
    assert r_help.exit_code == 0
    help_plain = _ANSI_RE.sub("", r_help.stdout)
    assert "--version" in help_plain and "-V" in help_plain

    r_noargs = runner.invoke(app, [])
    assert r_noargs.exit_code == 2
    assert "Usage:" in _ANSI_RE.sub("", r_noargs.output)

    r_grid = runner.invoke(app, ["grid", "142.0"])
    assert r_grid.exit_code == 0
    assert "422.535 ms" in r_grid.stdout


def test_cli_end_to_end(tmp_path):
    # 1. grid
    r_grid = runner.invoke(app, ["grid", "142.0"])
    assert r_grid.exit_code == 0
    assert "422.535 ms" in r_grid.stdout

    # Build clean 8-beat synthetic stems + master
    bpm = 142.0
    spb = 60.0 * SR / bpm
    n = int(round(16 * spb))
    k = np.zeros(n, dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    lead = np.zeros(n, dtype=np.float64)
    q = int(round(spb / 4.0))
    for bi in range(16):
        s0 = int(round(bi * spb))
        spb_i = int(round(spb))
        t = np.arange(spb_i, dtype=np.float64) / SR
        e = min(n, s0 + spb_i)
        kb = 0.4 * np.where(t < 0.18, np.exp(-np.maximum(0, t - 0.08) / 0.06), 0.0) * np.cos(2 * math.pi * 49 * t)
        bb = 0.3 * np.where(t >= q / SR, 1.0, 0.0) * np.cos(2 * math.pi * 49 * t)
        lb = 0.1 * np.sin(2 * math.pi * 1400 * t)
        k[s0:e] += kb[:e - s0]
        b[s0:e] += bb[:e - s0]
        lead[s0:e] += lb[:e - s0]

    stems = tmp_path / "stems"
    stems.mkdir()
    write_pcm24_wav(stems / "01_kick.wav", np.column_stack([k, k]), sr=SR)
    write_pcm24_wav(stems / "02_bass.wav", np.column_stack([b, b]), sr=SR)
    write_pcm24_wav(stems / "04_leads.wav", np.column_stack([lead, lead]), sr=SR)
    master = tmp_path / "master.wav"
    # Pad 2.2 s silence tail for clean release check
    tot = np.column_stack([k + b + lead, k + b + lead]) * 0.8
    tot_tail = np.vstack([tot, np.zeros((int(2.2 * SR), 2))])
    write_pcm24_wav(master, tot_tail, sr=SR)

    # 2. kb
    kb_json = tmp_path / "kb.json"
    r_kb = runner.invoke(app, ["kb", str(stems / "01_kick.wav"), str(stems / "02_bass.wav"), "--bpm", "142", "--key", "G1", "--json", str(kb_json)])
    assert r_kb.exit_code == 0, r_kb.stdout
    d_kb = json.loads(kb_json.read_text())
    assert d_kb["phase"]["status"] == "PASS"

    # 3. audit
    aud_json = tmp_path / "audit.json"
    r_aud = runner.invoke(app, ["audit", "--stems", str(stems), "--master", str(master), "--bpm", "142", "--key", "G1", "--drop-bar", "1", "--drop-bars", "4", "--json", str(aud_json)])
    assert r_aud.exit_code == 0, r_aud.stdout
    d_aud = json.loads(aud_json.read_text())
    assert d_aud["stems"]["n_stems"] == 3
    assert d_aud["ear_check_required"] is True

    # 4. diff
    r_diff = runner.invoke(app, ["diff", str(aud_json), str(aud_json)])
    assert r_diff.exit_code == 0

    # 5. release --target distrokid
    rel_json = tmp_path / "rel.json"
    r_rel = runner.invoke(app, ["release", str(master), "--target", "distrokid", "--json", str(rel_json)])
    assert r_rel.exit_code == 0, r_rel.stdout
    d_rel = json.loads(rel_json.read_text())
    assert d_rel["passed"] is True
