# AGENTS.md

Guidance for AI agents and contributors working on `dropcheck`.

## Non-negotiable guardrails

1. **100% DAW-agnostic, strictly black-box.** Only read audio files that land in a folder. Never script, query, or parse any DAW or its project files.
2. **Zero invented AI target curves.** Spectral and loudness findings compare only against the user's own references (or published engineering guidelines framed honestly as guidelines). Never add genre "ideal" curves or magic dB targets.
3. **Zero AI API/SDK bloat.** No LLM SDKs, API keys, or network calls to AI services. The "Copy for AI Mentor" button only copies text to the clipboard.
4. **Zero silent fallbacks.** If a probe, parse, or measurement cannot run or data is missing, say so explicitly (INFO/WARN/FAIL or an error). Never default quietly, never swallow exceptions into a "pass".
5. **Strict localhost guard.** Studio binds loopback only (`127.0.0.1`, `localhost`, `::1`) and keeps the `Host` + `Origin` / `Referer` / `Sec-Fetch-Site` allowlist middleware. Do not weaken or bypass it, and never add `0.0.0.0` binds.
6. **Measurements catch defects, not musicality.** Keep the `ear_check_required` stance: no claim that something "sounds better".
7. **Never mutate user state in read-only paths.** Diagnostics (e.g. `dropcheck doctor`) must not create, quarantine, or rewrite workspace files.

## Code conventions

- Python 3.11+, managed with `uv`. Core DSP lives in `src/dropcheck/core/`, CLI in `src/dropcheck/cli/main.py`, Studio in `src/dropcheck/web/`.
- CLI conventions: `--json PATH|-` for JSON output (`-` = pure JSON on stdout), `--workspace` for the snapshot directory, clear exit codes (`0` ok, `1` findings/failure, `2` usage error).
- DSP changes need closed-form / planted-fault truth tests with synthetic signals. No copyrighted audio in the repo.
- Keep changes minimal and scoped; reuse existing helpers (`require_ffmpeg`, `WorkspaceStore`, `_emit_json`).

## Required verification gates (before any merge)

```bash
uv run pytest -v                                   # full suite must pass
node --check src/dropcheck/web/static/app.js       # Studio JS syntax
uv build                                           # then confirm dist/*.whl bundles
                                                   #   dropcheck/web/static/{index.html,app.js,styles.css}
```

CI (`.github/workflows/ci.yml`) runs the same gates on Python 3.11-3.13 plus a release-tag/version match check.

## Review workflow

- Every change gets an independent critic review of the uncommitted diff before merge: a ping-pong loop with a Fable-Opus critic (`claude -p --model claude-fable-5-2 --effort high`) and an Opus critic. Author fixes, critic re-reviews, repeat until approved.
- Reviewers verify claims against the code and tests (not the author's summary) and re-run the gates themselves.
- Parallel agents in one working tree own disjoint files, and never run `git add` / `commit` / `stash` / `checkout` / `restore` on each other's work.
- Update `CHANGELOG.md` and `docs/` for user-visible changes.
