# DAW Export → Watch Recipes

`dropcheck` is 100% DAW-agnostic and strictly black-box: it never talks to, scripts, or reads project files from any DAW. It only sees **audio files that land in a folder**. Every recipe below is the same three steps: *render into the folder → dropcheck waits for the file to finish → audit and diff appear*.

Menu names below follow current DAW versions; they differ slightly between releases. The only contract is: **uncompressed audio (WAV/AIFF/FLAC, 24-bit), written into the watched folder**. Turn off normalisation/limiting in the export dialog if your DAW offers it, so you measure your actual mix.

## One-time setup (any DAW)

```bash
dropcheck doctor                       # verify ffmpeg, encoders, workspace, port 8765
dropcheck watch ~/Bounces/mytrack      # terminal 1: CLI audit + diff on every new bounce
dropcheck ui                           # terminal 2 (optional): Studio at http://127.0.0.1:8765
```

Add `--studio-url http://127.0.0.1:8765` to `watch` to also push bounces into a running Studio.

## How the watcher reads the folder

- A **single audio file** in the watched folder, or a subfolder holding exactly one audio file, is treated as a **master**. File name does not matter.
- A **subfolder with several audio files** is one bounce: dropcheck looks for one master and one pre-master, and treats everything else as stems.
  - Pre-master: any file name containing `premaster`, `pre_master` or `pre-master`.
  - Master: the file name is exactly `master`, `00_master`, `mixdown`, `full_mix`, `final_master` or `final`, **or** splitting the name on `-`, `_` and spaces yields the word `master` or `mixdown` (`Song v3 master.wav` matches; `Song Main.wav` and `mastering_bus.wav` do not).
  - **First match wins, in alphabetical order.** Never put the word `master` or `mixdown` in a stem's file name (for example `Master Bus FX.wav`), or that stem is taken as the master.
- **Overwriting `master.wav` in place works for Blind A/B too**: each ingested master snapshot caches its own 24-bit active-drop WAV clip inside the workspace (`<workspace>/clips/<snap_id>.wav`) and fingerprints the source file (`mtime` + size). When you overwrite `master.wav` with v2 or v3, snapshot summary/API metadata flags earlier snapshots as `master_stale: true` while keeping their cached active-drop clips Blind-A/B comparable in Studio (v1 vs v2 vs v3, not v3 vs v3).
- For **stem exports**, still use a **new subfolder per iteration** (`v01/`, `v02/`, …) so each bounce is one self-contained snapshot.
- Half-written files are held until stable (`--debounce`, default 2 s). `.tmp`, `.part`, `.reapeaks`, `.asd`, `.pk` and similar sidecars are ignored.

## Ableton Live

1. `File ▸ Export Audio/Video…`, set *Rendered Track* to **Main** (Live 12; **Master** in Live 11 and earlier). For stems choose **All Individual Tracks**, which also renders the Group, Return and Main tracks, so remove the Group files (and keep only one Main file) to avoid counting audio twice.
2. Set file type to WAV, bit depth 24, then click **Export** and pick the destination folder in the dialog that follows (`~/Bounces/mytrack/`, or a fresh `v02/` for stems).
3. The rendered Main file's name may not contain the word `master`. Alone in the folder that is fine; next to stems, rename it so it does (for example `master.wav`).

## Reaper

1. `File ▸ Render…`, set *Source* to **Master mix** (or **Stems (selected tracks)**), and the output format to WAV, 24-bit.
2. Set the directory to `~/Bounces/mytrack/` (stems: `~/Bounces/mytrack/v02/`) and the file name to `master` (stems: `$track`).
3. Click **Render 1 file** (or **Render N files**). The `.reapeaks` sidecars are ignored automatically.

## Logic Pro

1. `File ▸ Bounce ▸ Project or Section…`, choose PCM / WAV, 24-bit, Normalize **Off**. For stems use `File ▸ Export ▸ All Tracks as Audio Files…` instead.
2. Save into `~/Bounces/mytrack/` (stems: a fresh `v02/` folder), naming the master `master.wav`.
3. Click **Bounce**. The watcher picks it up once the file is complete.

## FL Studio

1. `File ▸ Export ▸ Wave file…`. For stems tick **Split mixer tracks**.
2. Choose 24-bit (dithering only applies at 16-bit) and review **Tail** (`Cut`, `Leave` or `Wrap remainder`) and **Trim PDC silence** so the bounce length is what you intend.
3. Save into `~/Bounces/mytrack/` and click **Start**. A standalone master can be named `master.wav`; for split stems, save under the song/track name in a fresh `v02/` folder (never `master`, so no stem is picked as the master file) — **Split mixer tracks** bypasses the Master, so export the standalone master separately (named with `master` or `mixdown`) if you also want a master in that folder.

## Bitwig Studio

1. `File ▸ Export Audio…`, and in the *Tracks* section tick **Project Master** (for stems tick the individual tracks instead).
2. Pick WAV and 24-bit in the export profile, and point the export at `~/Bounces/mytrack/` (stems: a fresh `v02/` folder).
3. Click **Ok**. Next to stems, make sure the master file's name contains the word `master` (rename it afterwards if needed).

## Local real-audio regression gate (`.dropcheck_door/`)

When you want to regression-check `dropcheck` against your own real DAW bounces/stems locally (without ever committing copyrighted audio to git), drop master audio files (WAV/FLAC/MP3/AIFF) and/or stem subfolders into the gitignored `.dropcheck_door/` folder and run `scripts/door_check.py`:

```bash
uv run python scripts/door_check.py freeze              # analyze all cases & write .dropcheck_door/.goldens/*.json
uv run python scripts/door_check.py check               # (default) re-run & fail loudly on drift/flips
uv run python scripts/door_check.py --dir path/to/door --json -   # custom folder + pure JSON on stdout
```

- Fails loudly (exit `1`) on `> 0.5°` circular phase drift (`±180°` wraparound-safe), `> 0.5 Hz` / note pitch drift (`primary_f0_hz`, `primary_note`), `> 0.5 BPM` drift, `beats_analyzed` drift, `> 0.2 dB` loudness (`lufs`, `true_peak_db`, `lra`, `plr_db`, `drop_telemetry.lufs`), `ho80` (`handoff_cancel_80ms_db`, `kb_cancel_full_db`), sub-stereo (`side_to_mid_db`, `mono_loss_db`, plus `> 0.02` `corr`), or drop-telemetry (`k0_over_b23_db`, `k_full_mid_db`, `k_low_mid_db`, `hi_minus_low_db`) drift, **any** severity/status/QC-gate/seam-count flip or added/removed finding, profile/codec/file-list mismatch, or missing/orphaned/corrupt goldens.
- Missing or empty `.dropcheck_door/` exits `2` with setup instructions (never silently passes). Optional flags: `--freeze` (alias for `freeze`), `--profile club|distrokid`, `--codecs` (requires `--profile distrokid`), `--phase-tol`, `--db-tol`.

## Troubleshooting

- Nothing ingested? Run `dropcheck doctor` (add `--workspace <dir>` or `--port <port>` if you changed them). Exit code `1` means at least one `FAIL`; `--strict` also fails on warnings (on Windows the `workspace` check is never better than WARN because write permission cannot be verified without writing, so `--strict` always exits 1 on Windows); `--json -` prints machine-readable output.
- If Studio is already running on the port, `doctor` reports it as running rather than as a conflict. A different program holding the port is a `FAIL`: use `dropcheck ui --port 8766` and `dropcheck doctor --port 8766`.
- Studio only ever binds loopback (`127.0.0.1`, `localhost`, `::1`); `--host` with anything else is refused.
