# Electronic Mix Physics Cheatsheet

Hard-won, empirically verified DSP principles behind `dropcheck`—applicable to psytrance, techno, trance, house, and bass-driven club music in any DAW.

## 1. Kick & Bass Phase Handoff Beats Whole-Clip Correlation
- Measuring phase correlation across an entire bar hides a **180° phase flip** because kick and bass only overlap for ~15–20% of the beat.
- Always measure phase at the **kick-tail → bass handoff boundary** (`~1/16th` beat after kick onset) and check coherent sum gain inside `[boundary, boundary + 80 ms]`.
- Keep synth oscillator phase **deterministic (retrigger ON, random phase OFF)**.
- **Multi-note basslines:** When the bass jumps pitch (`G1 → Ab1 / Bb1`), phase alignment shifts slightly at the new fundamental—verify shifted bars don't dip below `0 dB` handoff sum gain.

## 2. Sub-Bass Filter Traps
- **Minimum-phase HPF on a sawtooth bass spikes crest factor (`+3–4 dB`):** A causal 12 dB/oct HPF at `24–28 Hz` rotates fundamental phase relative to H2/H3, wasting massive limiter headroom. Use a **linear-phase / zero-phase 12 dB/oct HPF** for sub-floor tightening—or fix it at the synth oscillator.
- **Causal HPF AFTER a limiter/clipper re-peaks `+4–5 dB`:** Allpass phase dispersion undoes brickwall limiting. Always HPF **before** saturation, clipping, and limiting.
- **Saturation AFTER an HPF injects sub IMD (`-15..-25 dB`):** Non-linear distortion creates difference tones (`f2 - f1`) right back inside `20–150 Hz`. Place a clean sub-guard HPF after heavy distortion on leads/FX (before limiting).

## 3. Clean Perceived Loudness Without Limiter Crush
- Pushing a master limiter past `~2.5–3.0 dB` peak GR (`> 0.5–0.6 dB` RMS GR) flattens kick punch and smears stereo imaging.
- Recover headroom **at the source** before the master bus:
  1. High-pass non-low-end stems (`160–220 Hz`) until Parseval `20–150 Hz` leak sits `<= -45 dB` re Kick+Bass.
  2. Tame transient outliers (claps, loud lead spikes) with gentle 4x-oversampled soft clipping **before** kick-slot sidechain ducking (clipping *after* ducking erases the kick pocket!).
  3. Use `dropcheck audit` **Peak Blame** to see which exact 2–3 stems collide at your worst bar peak.

## 4. Contrast in Every Mixing Decision
- Ask first: *"What is the single most important element in this moment?"*—then push supporting layers opposite:
  - **Drop impact:** build tension into true `5 ms + 0.5 ms` dead-air vacuum right before the downbeat (cut reverb/delay throws cleanly at the drop bar).
  - **Low-end authority:** band-limit (`HPF + LPF`) and mono-tighten low-mid Sides (`< 250–320 Hz`) on supporting layers so Kick+Bass own weight and punch.
  - **Wild / distorted focal lead:** keep background arps/pads softer, wider, and band-limited so two elements never fight on the same spotlight axis.

## 5. Streaming (`-1.0 dBTP`) vs. Club WAV (`-0.5 dBTP`) Headroom Guidelines
- `-1.0 dBTP` and `-0.5 dBTP` are **mastering engineering headroom guidelines**, not official distributor or CDJ upload rejection rules.
- Lossless Club WAVs at `-0.5 dBTP` leave comfortable reconstruction headroom for Pioneer CDJ / club DACs — but lossy psychoacoustic encoders (**AAC 256k** on Apple Music / YouTube / Spotify Web, **Ogg Vorbis 160k/320k** on Spotify Desktop / Mobile, and **Opus 160k** on YouTube) routinely add **`+0.8 to +1.7 dB`** of inter-sample peak overshoot on dense electronic drops!
- Export **two dedicated masters** from the exact same verified mix when you want zero codec clipping on streaming AND full punch in the club:
  - **Club / DJ WAV:** `TP <= -0.5 dBTP` (`dropcheck release master.wav --target club`)
  - **Streaming Master WAV:** `TP <= -1.0..-1.2 dBTP` (`dropcheck release master.wav --target distrokid` — verifies real AAC 256k, Ogg Vorbis 160k, and Opus 160k round-trip peaks stay `<= 0.0 dBTP`).

## 6. Never Trust Sighted or Unmatched A/Bs
- Even `+0.4 dB` louder sounds "punchier and clearer" to human ears, and seeing the commercial artist's name biases every judgment.
- Always compare **blind**, beat-aligned, anchored on the active drop window at **strictly pure-linear `-11.5 LUFS`** (zero re-limiting!), then inspect the **Acoustic DNA** of what your ears actually preferred blind.
