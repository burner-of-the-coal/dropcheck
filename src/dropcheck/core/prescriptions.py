"""Deterministic rule engine translating verified DSP measurements into concrete DAW fix actions."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from dropcheck.core.master_qc import CODEC_TP_WARN_MAX_DBTP, codec_tp_tier, true_peak_tier


@dataclass(frozen=True)
class Prescription:
    severity: str  # CRITICAL | WARN | INFO
    category: str
    target: str
    measurement: str
    action: str
    title: str = ""
    plain_english: str = ""

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _nudge_direction_text(nudge_ms: float) -> str:
    if nudge_ms >= 0.0:
        return f"delay your bass track later by +{nudge_ms:.2f} ms"
    return f"shift your bass track earlier by {nudge_ms:.2f} ms"


_TONAL_WARN_DB = 6.0  # dB from the ref median (while also outside the whole ref min-max range) before presence/air/brightness is a WARN
# Stem mono-collapse verdict. `mono_loss_db = 10*log10(P_mono / mean(P_L, P_R)) = 10*log10((1 + rho_e) / 2)` where
# rho_e = 2<LR> / (<L^2> + <R^2>) is the level-aware (energy-weighted) L/R correlation, so it is blind to neither
# level (a hard-panned stem with a trace of inverted bleed has rho_e ~ 0) nor sign. Independent/uncorrelated wide
# stereo sits at -3.01 dB (rho_e = 0) and a mono stem at 0 dB. A stem is flagged when its mono sum loses more than
# 4.0 dB (rho_e < -0.2), i.e. >= 1 dB worse than uncorrelated stereo = real negative correlation beyond noise.
# Side/Mid > +6 dB is the same condition seen from the other side (S/M = (1 - rho_e) / (1 + rho_e) > 4 means
# rho_e < -0.6, mono loss < -6.99 dB), so it is covered by this gate and reported in the message, not a separate
# branch. Severity wording: loss < -6.99 dB (= 10*log10(0.2); includes every S/M > +6 dB stem) is "mono collapse";
# -4 .. -6.99 dB is "mono phase loss".
_STEM_MONO_LOSS_FLAG_DB = -4.0
_STEM_MONO_COLLAPSE_DB = 10.0 * math.log10(0.2)
_FULL_CANCEL_DB = 60.0  # |S/M| or |mono loss| beyond this is a near-total mid cancellation, not a precise number
_STEM_AUDIBLE_PEAK_DBFS = -60.0  # stems peaking below this are treated as silent: no phase verdict
_BAND_MIN_RE_STEM_DB = -24.0  # a sub-band is only judged if it carries >= -24 dB of the stem's own RMS ...
_BAND_AUDIBLE_DBFS = -60.0  # ... and is itself above -60 dBFS (no verdict on -80 dB residue in a high-passed stem)


def _lowmid_has_energy(s: dict) -> bool:
    """True when the 150-350 Hz band carries real energy (above both relative and absolute floors)."""
    rms, lm_rel = s.get("rms_dbfs"), s.get("lowmid_re_stem_db")
    return lm_rel is not None and rms is not None and lm_rel > _BAND_MIN_RE_STEM_DB and (rms + lm_rel) > _BAND_AUDIBLE_DBFS


def _stem_phase_risk(s: dict) -> dict[str, object] | None:
    """Return measured-number strings when a stem is anti-phase / mono-collapsing, else None.

    Judged on the full band (20 Hz-16 kHz) and on 150-350 Hz (only when that band carries real energy).
    Silent/inaudible stems, mono or hard-panned stems, and legacy reports lacking the measurements never trigger.
    """
    peak = s.get("peak_dbfs")
    if peak is None or peak <= _STEM_AUDIBLE_PEAK_DBFS:
        return None
    lowmid_judged = _lowmid_has_energy(s)
    worst: dict | None = None
    for label, prefix, judged in (
        ("full-band 20 Hz-16 kHz", "fullband", True),
        ("150-350 Hz", "lowmid", lowmid_judged),
    ):
        loss = s.get(f"{prefix}_mono_loss_db")
        if not judged or loss is None or loss >= _STEM_MONO_LOSS_FLAG_DB:
            continue
        if worst is None or loss < worst["loss"]:
            worst = {"band": label, "loss": loss, "sm": s.get(f"{prefix}_sm_db"), "corr": s.get(f"{prefix}_corr")}
    if worst is None:
        return None
    parts = []
    full_cancel = (worst["sm"] is not None and worst["sm"] > _FULL_CANCEL_DB) or worst["loss"] < -_FULL_CANCEL_DB
    if worst["sm"] is not None:
        parts.append(
            f"Side/Mid > +{_FULL_CANCEL_DB:.0f} dB" if worst["sm"] > _FULL_CANCEL_DB else f"Side/Mid = {worst['sm']:+.1f} dB"
        )
    if worst["corr"] is not None:
        parts.append(f"L/R correlation = {worst['corr']:+.2f}")
    parts.append(
        f"mono-sum loss < -{_FULL_CANCEL_DB:.0f} dB" if worst["loss"] < -_FULL_CANCEL_DB else f"mono-sum loss = {worst['loss']:+.1f} dB"
    )
    nums = ", ".join(parts) + (" (full mono cancellation)" if full_cancel else "")
    return {
        "measurement": (
            f"{worst['band']}: {nums} (flag: mono sum loses > {abs(_STEM_MONO_LOSS_FLAG_DB):.0f} dB re channel power; "
            "uncorrelated stereo loses 3 dB, mono 0 dB; implies negative L/R correlation; any Side/Mid > +6 dB always lands here)"
        ),
        "plain": f"{worst['band']}: {nums}",
        "severe": worst["loss"] < _STEM_MONO_COLLAPSE_DB,
        "lowmid_only": worst["band"] == "150-350 Hz",
    }


def generate_prescriptions(audit: dict) -> list[dict[str, str]]:
    """Produce ranked, zero-fluff DAW fix instructions strictly from verified numbers in `audit`."""
    items: list[Prescription] = []

    # 1. Kick-Bass Phase Handoff & Sub Stereo
    ph = audit.get("phase")
    if isinstance(ph, dict):
        abs_deg = ph.get("handoff_phase_deg", 0.0)
        signed_deg = ph.get("handoff_phase_signed_deg", 0.0)
        ho_db = ph.get("handoff_cancel_80ms_db", 0.0)
        nudge = ph.get("fix_nudge_ms", 0.0)
        shift = ph.get("fix_shift_deg", 0.0)
        f0 = ph.get("primary_f0_hz", 49.0)
        note = ph.get("primary_note", "?")
        if ph.get("status") == "NO_OVERLAP" or ph.get("beats_analyzed") == 0:
            items.append(Prescription(
                severity="INFO",
                category="phase",
                target="Kick + Bass",
                measurement=(
                    f"Handoff phase NOT measured: 0 beats had both a kick tail and a bass note with real {f0:.1f} Hz content "
                    "at the handoff (0.0 deg / 0.0 dB in the report are placeholders, not measurements)"
                ),
                action="Check that the kick and bass stems are solo, correctly named/assigned, and that BPM / bass style match the track; a very short or gated kick has no tail to compare against.",
                title="Kick-to-bass handoff could not be measured",
                plain_english="No beat had both a kick tail and a bass note to compare at the handoff, so no phase verdict is given. Make sure the kick and bass stems are the right files and the BPM is correct.",
            ))
        nudge_txt = _nudge_direction_text(nudge)
        if ph.get("beats_analyzed", 0) > 0 and (abs_deg > 35.0 or ho_db < -0.5):
            if ho_db <= 0.0:
                items.append(Prescription(
                    severity="CRITICAL",
                    category="phase",
                    target="Kick + Bass",
                    measurement=f"Handoff @ {note} ({f0:.1f} Hz) is {signed_deg:+.1f} deg ({ho_db:+.2f} dB over 80 ms)",
                    action=f"Nudge bass timing ({nudge_txt}) OR adjust bass synth start phase by ~{shift:+.1f} deg (knob polarity varies by synth — verify by ear).",
                    title="Kick and bass are cancelling each other out",
                    plain_english=(
                        f"Where your kick tail meets your bass ({note}), the two waves push against each other and lose "
                        f"punch ({ho_db:+.2f} dB over 80 ms). In your DAW, {nudge_txt} (for example using Track Delay), "
                        "or rotate your bass synth's Phase knob and re-check."
                    ),
                ))
            else:
                items.append(Prescription(
                    severity="WARN",
                    category="phase",
                    target="Kick + Bass",
                    measurement=f"Handoff @ {note} ({f0:.1f} Hz) is {signed_deg:+.1f} deg ({ho_db:+.2f} dB over 80 ms)",
                    action=f"Optional alignment check: test bass timing ({nudge_txt}) or bass synth start phase (~{shift:+.1f} deg; already {ho_db:+.2f} dB constructive over 80 ms — verify by ear).",
                    title="Kick and bass show a large phase offset at the handoff",
                    plain_english=(
                        f"At {note} ({f0:.1f} Hz), your kick tail and bass sit {signed_deg:+.1f}° apart, even though the "
                        f"80 ms handoff still sums constructively ({ho_db:+.2f} dB). Test whether tightening alignment "
                        f"improves the transition — {nudge_txt} or rotate your bass synth's Phase knob — and verify by ear."
                    ),
                ))
        elif ph.get("beats_analyzed", 0) > 0 and (abs_deg > 15.0 or ho_db <= 0.0):
            if ho_db <= 0.0:
                action_w = f"Fine-tune bass timing ({nudge_txt}) or phase (~{shift:+.1f} deg) for >0 dB constructive low-end handoff."
                plain_w = (
                    f"Your kick and bass are slightly out of sync at the handoff ({signed_deg:+.0f}° off, {ho_db:+.2f} dB "
                    f"over 80 ms). Try to {nudge_txt} so they reinforce each other cleanly."
                )
            else:
                action_w = (
                    f"Optional fine-tune: test bass timing ({nudge_txt}) or phase (~{shift:+.1f} deg) for an even "
                    f"tighter constructive handoff (already {ho_db:+.2f} dB over 80 ms; verify by ear)."
                )
                plain_w = (
                    f"Your kick and bass already sum constructively over 80 ms ({ho_db:+.2f} dB), with a slight "
                    f"{signed_deg:+.0f}° offset at {note}. You can try to {nudge_txt} and verify by ear."
                )
            items.append(Prescription(
                severity="WARN",
                category="phase",
                target="Kick + Bass",
                measurement=f"Handoff @ {note} ({f0:.1f} Hz) is {signed_deg:+.1f} deg ({ho_db:+.2f} dB over 80 ms)",
                action=action_w,
                title="Kick-to-bass transition can lock tighter",
                plain_english=plain_w,
            ))

        if ph.get("gliding_kick_tail") is True and ph.get("beats_analyzed", 0) > 0:
            glide_val = ph.get("kick_glide_hz_per_100ms")
            if glide_val is not None:
                glide_dir = "downward" if float(glide_val) < 0.0 else "upward"
                glide_meas = f"{float(glide_val):+.1f} Hz / 100 ms ({glide_dir})"
                glide_plain = (
                    f"Your kick tail pitch is still gliding steeply ({float(glide_val):+.1f} Hz per 100 ms) across "
                    f"the 80 ms handoff window, so its phase relative to {note} ({f0:.1f} Hz) shifts continuously."
                )
            else:
                glide_meas = "steep kick-tail pitch glide detected"
                glide_plain = (
                    f"Your kick tail pitch is gliding steeply across the 80 ms handoff window, so its phase "
                    f"relative to {note} ({f0:.1f} Hz) shifts continuously."
                )
            items.append(Prescription(
                severity="INFO",
                category="phase",
                target="Kick + Bass (Gliding Tail)",
                measurement=(
                    f"Gliding kick tail: {glide_meas} across [bnd, bnd+80 ms]; "
                    f"80 ms coherent sum = {ho_db:+.2f} dB, fixed {note} ({f0:.1f} Hz) boundary angle = {signed_deg:+.1f} deg"
                ),
                action=(
                    f"Trust the 80 ms coherent sum ({ho_db:+.2f} dB) and a blind ear check rather than chasing a fixed "
                    f"boundary phase angle ({signed_deg:+.1f} deg). Compare Original, Delay Nudge, Polarity Flip (180 deg), "
                    "and All-Pass phase rotation at identical gain and verify by ear."
                ),
                title="Gliding kick tail — trust 80 ms sum and blind ear check",
                plain_english=(
                    f"{glide_plain} Do not chase a fixed 0° boundary angle ({signed_deg:+.1f}°); trust the 80 ms "
                    f"coherent sum ({ho_db:+.2f} dB) and audition Original, Delay Nudge, Polarity Flip, and All-Pass "
                    "rotation blind by ear."
                ),
            ))

        sub_st = ph.get("sub_stereo") or {}
        sm = sub_st.get("side_to_mid_db")
        if sm is not None and sm > -30.0:
            items.append(Prescription(
                severity="CRITICAL",
                category="stereo_sub",
                target="Kick + Bass (20-150 Hz)",
                measurement=f"Sub Side/Mid = {sm:+.1f} dB (corr={sub_st.get('corr')}, mono loss={sub_st.get('mono_loss_db')} dB)",
                action="Mono-sum or M/S Side-HPF everything below 130-150 Hz; disable chorus/unison/stereo delay on bass sub.",
                title="Sub-bass is too wide for club mono systems",
                plain_english="There is stereo width below 150 Hz, which makes bass vanish or wobble on club subwoofers and phones. Put your bass/sub strictly in mono below 130–150 Hz and turn off chorus or stereo spread on the sub layer.",
            ))
        elif sm is not None and sm > -40.0:
            items.append(Prescription(
                severity="WARN",
                category="stereo_sub",
                target="Kick + Bass (20-150 Hz)",
                measurement=f"Sub Side/Mid = {sm:+.1f} dB (target <= -40 dB for club mono lock)",
                action="Tighten M/S Side-HPF on low-end bus to >= 130 Hz.",
                title="Small stereo bleed in the sub-bass",
                plain_english="Your low end is mostly mono, with a little stereo energy sneaking below 150 Hz. Tighten your Mid/Side high-pass on the Side channel to 130–150 Hz for rock-solid club sub translation.",
            ))

    # 2. Per-stem sub leaks, clipping, and peak blame
    stems = audit.get("stems")
    if isinstance(stems, dict):
        for s in stems.get("stems", []):
            name = s["name"]
            if s.get("clipped_samples", 0) > 0:
                items.append(Prescription(
                    severity="CRITICAL",
                    category="clipping",
                    target=name,
                    measurement=f"{s['clipped_samples']} clipped samples (peak {s['peak_dbfs']:+.2f} dBFS)",
                    action=f"Pull down {name} gain by at least 1.0 dB before export to eliminate digital clipping.",
                    title=f"Digital clipping inside stem '{name}'",
                    plain_english=f"Your '{name}' stem hits 0 dBFS and hard-clips {s['clipped_samples']} times. Turn its channel fader or clip gain down by at least 1–2 dB before exporting.",
                ))
            leak = s.get("sub_leak_db")
            if leak is not None and leak > -35.0:
                items.append(Prescription(
                    severity="CRITICAL",
                    category="sub_leak",
                    target=name,
                    measurement=f"20-150 Hz sub leak = {leak:+.1f} dB re K+B low (target <= -45 dB)",
                    action=f"Add a clean 12-24 dB/oct HPF around 160-200 Hz on {name} (place BEFORE saturation/clipping to avoid sub IMD).",
                    title=f"Hidden bass rumble leaking from '{name}'",
                    plain_english=f"'{name}' is putting unwanted bass energy into 20–150 Hz, muddying your kick/bass and stealing loudness headroom. High-pass '{name}' around 160–200 Hz (and check again if you have heavy distortion after your EQ).",
                ))
            elif leak is not None and leak > -45.0:
                items.append(Prescription(
                    severity="WARN",
                    category="sub_leak",
                    target=name,
                    measurement=f"20-150 Hz sub leak = {leak:+.1f} dB re K+B low (target <= -45 dB)",
                    action=f"Steepen or raise the HPF on {name} (160-220 Hz) to clear sub headroom.",
                    title=f"Mild low-end bleed on '{name}'",
                    plain_english=f"'{name}' still has a bit of rumble in the sub-bass zone. Raise or steepen its high-pass filter to 160–220 Hz to free up headroom.",
                ))
            risk = _stem_phase_risk(s)
            if risk is not None:
                items.append(Prescription(
                    severity="WARN",
                    category="stem_phase",
                    target=name,
                    measurement=risk["measurement"],
                    action=(
                        f"Solo '{name}' and sum it to mono: if it thins out or vanishes, check for an inverted-polarity "
                        "channel, a stereo widener / Haas delay / chorus, or mismatched L/R plugin latency, then fix it at the "
                        "source (flip polarity on one channel, narrow or bypass the widener, or mono-sum the problem range)."
                    ),
                    title=(
                        f"Stem '{name}' is out of phase{' in 150-350 Hz' if risk['lowmid_only'] else ''}: mono collapse risk"
                        if risk["severe"]
                        else f"Stem '{name}' loses level in mono{' in 150-350 Hz' if risk['lowmid_only'] else ''} (phase cancellation)"
                    ),
                    plain_english=(
                        f"'{name}' has its left and right channels fighting each other ({risk['plain']}). On a mono "
                        + (
                            "system, phone, or club PA it will lose level or disappear. "
                            if risk["severe"]
                            else "system, phone, or club PA it will lose noticeably more level than ordinary stereo width does. "
                        )
                        + "Solo it, check mono, and fix polarity or stereo-widening on that track."
                    ),
                ))
            lm_sm = s.get("lowmid_sm_db")
            peak = s.get("peak_dbfs")
            audible_stem = peak is None or peak > _STEM_AUDIBLE_PEAK_DBFS
            # When lowmid_re_stem_db is present, gate lowmid_width on real 150-350 Hz energy too so an
            # energy-gated hi-hat never prints bogus raw Side/Mid dB for -30/-80 dB residue.
            lowmid_audible = _lowmid_has_energy(s) if "lowmid_re_stem_db" in s else audible_stem
            # the weaker "wide low-mids" INFO is suppressed only when the stronger phase WARN already covers this stem
            if risk is None and lowmid_audible and s.get("role") not in ("kick", "bass") and lm_sm is not None and lm_sm > -3.0:
                sm_txt = f"> +{_FULL_CANCEL_DB:.0f} dB" if lm_sm > _FULL_CANCEL_DB else f"{lm_sm:+.1f} dB"
                items.append(Prescription(
                    severity="INFO",
                    category="lowmid_width",
                    target=name,
                    measurement=f"150-350 Hz Side/Mid = {sm_txt} (wide low-mid energy)",
                    action=f"Consider a Side-only HPF around 250-320 Hz on {name} to keep punch tight in mono.",
                    title=f"Wide low-mids on '{name}'",
                    plain_english=f"'{name}' is very wide in the 150–350 Hz body range. Trimming the Side channel below ~250–300 Hz keeps your drop punchier on club systems.",
                ))

        null_db = stems.get("stem_sum_null_db")
        if null_db is not None and null_db > -60.0:
            items.append(Prescription(
                severity="WARN",
                category="routing",
                target="Stem Sum vs Premaster",
                measurement=f"Stem-sum residual = {null_db:+.1f} dB (expected <= -90 dB for bit-accurate routing)",
                action="Check DAW bus processing, return tracks, or mismatched fader levels between stem exports and premaster.",
                title="Stems don't add up identically to your premaster",
                plain_english="Adding your exported stems together differs from your premaster bounce—usually because a group bus compressor, return FX track, or master-bus plugin wasn't captured identically.",
            ))

    # 3. Limiter Gain Reduction / Master Bus Dynamics & Peak Blame
    gr = audit.get("limiter_gr")
    if isinstance(gr, dict):
        pk_gr = gr.get("peak_gr_db", 0.0)
        rms_gr = gr.get("rms_gr_db", 0.0)
        is_approx = gr.get("source") == "stem_sum_approx"
        target_lbl = "Master Bus Dynamics (Approx., Stems -> Master)" if is_approx else "Master Limiter"
        if pk_gr > 3.5 or rms_gr > 0.8:
            top_blame = ""
            top_blame_plain = ""
            if isinstance(stems, dict) and stems.get("peak_blame"):
                pb = stems["peak_blame"][0]
                top2 = list(pb["shares_pct"].items())[:2]
                share_txt = ", ".join(f"{k} {v:.0f}%" for k, v in top2)
                loc = f"bar {pb['bar']}" if "bar" in pb else f"{pb['time_s']}s"
                top_blame = f" Worst peak at {loc} ({pb['peak_dbfs']:+.1f} dBFS) driven by {share_txt}."
                top_blame_plain = f" Your biggest spike at {loc} is driven by {share_txt}."
            approx_note = (
                " Note: measured from Stem Sum -> Master (approximate — includes any master-bus EQ/compression before your limiter because no separate premaster was supplied)."
                if is_approx
                else ""
            )
            title_lbl = (
                "Master bus dynamics show heavy peak reduction (approximate)"
                if is_approx
                else "Your master limiter is squashing transients hard"
            )
            items.append(Prescription(
                severity="CRITICAL" if pk_gr > 5.0 else "WARN",
                category="limiter_gr",
                target=target_lbl,
                measurement=f"Peak reduction = {pk_gr:.2f} dB, RMS reduction = {rms_gr:.2f} dB ({'approx. stems -> master' if is_approx else 'exact premaster -> master'}; guideline <= 2.5-3.0 dB peak, <= 0.5 dB RMS)",
                action=f"Tame transient spikes on individual stems (pre-HPF soft clip on drums/leads, ducking on kick slot) instead of pushing the master bus harder.{top_blame}",
                title=title_lbl,
                plain_english=f"Your master bus is shaving off {pk_gr:.1f} dB on peaks, which flattens kick punch and shrinks stereo width.{top_blame_plain} Tame the spikiest tracks individually with gentle saturation or soft clipping instead of slamming the master limiter.{approx_note}",
            ))

    # 4. Reference Spectral & Punch Diffs (require n_refs >= 3 for strong prescriptive WARN cuts!)
    ref = audit.get("ref_comparison")
    if isinstance(ref, dict) and ref.get("n_refs", 0) > 0:
        n_refs = int(ref.get("n_refs", 0))
        strong_pool = n_refs >= 3
        pool_lbl = f"your {n_refs}-track reference median" if strong_pool else f"your {n_refs} reference track{'s' if n_refs != 1 else ''}"
        small_pool_note = (
            ""
            if strong_pool
            else f" (Info only: based on {n_refs} reference track{'s' if n_refs != 1 else ''} — add 3+ refs before treating tonal diffs as broad mix-balance rules.)"
        )
        sdiff = ref.get("spec_16band_diff_db") or {}
        sub_excess = [sdiff[b] for b in ("25-36", "36-45") if b in sdiff]
        if sub_excess and max(sub_excess) > 2.5:
            items.append(Prescription(
                severity="WARN" if strong_pool else "INFO",
                category="spectral_balance",
                target="Sub Floor (25-45 Hz)",
                measurement=f"Deep sub is +{max(sub_excess):.1f} dB hotter than {pool_lbl} (n_refs={n_refs})",
                action=(
                    "Tighten sub floor with a zero-phase 12 dB/oct HPF around 24-28 Hz (avoid min-phase HPF on saw bass, which spikes crest)."
                    if strong_pool
                    else "Compare against 3+ diverse references before cutting; if still excessive, tighten below 24-28 Hz with a linear-phase HPF."
                ),
                title=(
                    "Too much ultra-low rumble compared to your references"
                    if strong_pool
                    else f"Deep sub is hotter than your {n_refs} reference track{'s' if n_refs != 1 else ''}"
                ),
                plain_english=(
                    f"Your deepest sub (25–45 Hz) is +{max(sub_excess):.1f} dB heavier than {pool_lbl}. "
                    + (
                        "That extra ultra-low weight eats limiter headroom fast—gently tighten below ~26 Hz using a linear-phase high-pass filter."
                        if strong_pool
                        else f"Check whether that extra sub weight is intentional for this track.{small_pool_note}"
                    )
                ),
            ))
        mud_bands = [sdiff[b] for b in ("150-210", "210-300", "300-450") if b in sdiff]
        if mud_bands and max(mud_bands) > 2.5:
            items.append(Prescription(
                severity="WARN" if strong_pool else "INFO",
                category="spectral_balance",
                target="Low-Mid Mud (150-450 Hz)",
                measurement=f"Low-mids sit +{max(mud_bands):.1f} dB hotter than {pool_lbl} (n_refs={n_refs})",
                action=(
                    "Carve 200-400 Hz buildup on pads, synths, and reverb tails so the mix clears up."
                    if strong_pool
                    else "Verify against 3+ references and blind A/B before carving 200-400 Hz on pads or reverb returns."
                ),
                title=(
                    "Mix is muddier in the low-mids than your references"
                    if strong_pool
                    else f"Low-mids are warmer/thicker than your {n_refs} reference track{'s' if n_refs != 1 else ''}"
                ),
                plain_english=(
                    f"The 150–450 Hz zone is +{max(mud_bands):.1f} dB thicker than {pool_lbl}. "
                    + (
                        "Cut a couple dB in this region on background pads, leads, or reverb returns so your track opens up."
                        if strong_pool
                        else f"Listen blind to check if it reads as warmth or mud.{small_pool_note}"
                    )
                ),
            ))
        # Presence / air / brightness-vs-sub: judged against the user's own references only.
        # WARN = the target sits OUTSIDE the whole [ref_min, ref_max] range AND more than _TONAL_WARN_DB away from the
        # ref median, with >= 3 references actually contributing to that band. Both numbers are cited; no target
        # curve is ever invented. 1-2 refs stay INFO. Reports lacking the min-max keys get an explicit INFO.
        spec_med = ref.get("spec_16band_ref_median") or {}
        spec_lo = ref.get("spec_16band_ref_min") or {}
        spec_hi = ref.get("spec_16band_ref_max") or {}
        spec_tgt = ref.get("spec_16band_target") or {}
        spec_n = ref.get("spec_16band_n_refs") or {}
        no_env_note = " (Min-max reference envelope unavailable in this report — re-run with --refs to judge it against your whole reference range.)"

        def _pool_note(n: int) -> str:
            return "" if n >= 3 else f" (Info only: only {n} reference track{'s' if n != 1 else ''} — add 3+ refs so the min-max range is a trustworthy envelope.)"

        def _band_hz(bnd: str) -> str:
            lo_hz, hi_hz = (float(x) for x in bnd.split("-"))
            return f"{lo_hz / 1000.0:g}-{hi_hz / 1000.0:g} kHz"

        def _band_verdict(bnd: str) -> tuple[float, float, float, float, float, int] | None:
            """(target, median, ref_min, ref_max, delta_vs_median, n_refs_in_band), or None without envelope data."""
            if not all(bnd in d for d in (sdiff, spec_med, spec_lo, spec_hi)):
                return None
            med = float(spec_med[bnd])
            tgt = float(spec_tgt[bnd]) if bnd in spec_tgt else med + float(sdiff[bnd])
            return tgt, med, float(spec_lo[bnd]), float(spec_hi[bnd]), float(sdiff[bnd]), int(spec_n.get(bnd, n_refs))

        tonal_zones = (
            (
                "Presence / Bite (1.8-6 kHz)", "1.8-6 kHz", ("1800-3200", "3200-6000"),
                "Upper-mid energy is darker than your references", "Upper-mid energy is harsher than your references",
                "Carve 200-450 Hz mud on supporting layers first, then lift focal lead / hat / snare presence "
                "(gentle bell around {rng} on the lead or tops bus) so the lead cuts without crowding.",
                "Tame {rng} on the busiest leads/tops (narrow dynamic EQ, or less saturation/exciter) "
                "and re-check against your references.",
                "Check by ear, blind A/B against your references, whether the 1.8-6 kHz gap is intentional before changing anything.",
            ),
            (
                "Air / Top-End (6-14 kHz)", "6-14 kHz", ("6000-14000",),
                "Top-end air is darker than your references", "Top-end air is brighter than your references",
                "Check for a low-pass or filter-cutoff ceiling on hats, cymbals, reverb returns, and the master chain; "
                "raise top-layer (hats/shaker/cymbal) level or add a high-shelf / air-band lift (start ~6-8 kHz corner on the "
                "master or tops bus) in small steps, A/B-ing against the closest reference after each step.",
                "Pull back top-layer level or add a gentle high-shelf cut (start ~6-8 kHz corner) on the tops bus / master, "
                "and check for harsh saturation or exciter plugins adding top-end.",
                "Check by ear, blind A/B against your references, whether the 6-14 kHz gap is intentional before changing anything.",
            ),
        )
        for zone_target, zone_lbl, zone_bands, ttl_dark, ttl_bright, act_dark, act_bright, act_info in tonal_zones:
            best = None  # worst band by distance from median, counting only bands outside the whole ref range
            for bnd in zone_bands:
                v = _band_verdict(bnd)
                if v is None:
                    continue
                tgt, med, lo, hi, dlt, band_n = v
                if (tgt < lo and -dlt > _TONAL_WARN_DB) or (tgt > hi and dlt > _TONAL_WARN_DB):
                    if best is None or abs(dlt) > abs(best[5]):
                        best = (bnd, tgt, lo, hi, med, dlt, band_n)
            if best is not None:
                bnd, tgt, lo, hi, med, dlt, band_n = best
                dark = dlt < 0
                edge = lo if dark else hi
                rng = _band_hz(bnd)
                items.append(Prescription(
                    severity="WARN" if band_n >= 3 else "INFO",
                    category="spectral_balance",
                    target=zone_target,
                    measurement=(
                        f"{bnd} Hz band = {tgt:+.1f} dB re total RMS: {abs(dlt):.1f} dB {'below' if dark else 'above'} your "
                        f"{band_n}-track reference median ({med:+.1f} dB) and {abs(tgt - edge):.1f} dB {'below' if dark else 'above'} "
                        f"the {'lowest' if dark else 'highest'} reference ({edge:+.1f} dB; ref range {lo:+.1f} .. {hi:+.1f} dB, n_refs={band_n})"
                    ),
                    action=(act_dark if dark else act_bright).format(rng=rng),
                    title=ttl_dark if dark else ttl_bright,
                    plain_english=(
                        f"Your {rng} level is {abs(dlt):.1f} dB {'below' if dark else 'above'} the median of your {band_n} "
                        f"reference tracks and even {abs(tgt - edge):.1f} dB {'below' if dark else 'above'} the "
                        f"{'lowest' if dark else 'highest'} one, so it is outside your own reference range.{_pool_note(band_n)}"
                    ),
                ))
                continue
            # No envelope breach: keep an observational median-relative INFO when clearly darker than the median.
            zone_diffs = [sdiff[b] for b in zone_bands if b in sdiff]
            has_env = all(_band_verdict(b) is not None for b in zone_bands if b in sdiff)
            if zone_diffs and min(zone_diffs) < -2.0:
                items.append(Prescription(
                    severity="INFO",
                    category="spectral_balance",
                    target=zone_target,
                    measurement=f"{zone_lbl} sits {min(zone_diffs):+.1f} dB below {pool_lbl} (n_refs={n_refs})",
                    action=act_info,
                    title=ttl_dark,
                    plain_english=(
                        f"Your track has {abs(min(zone_diffs)):.1f} dB less level in the {zone_lbl} range than {pool_lbl}."
                        f"{small_pool_note}{'' if has_env else no_env_note}"
                    ),
                ))

        hml = ref.get("hi_minus_low_db")
        if isinstance(hml, dict) and hml.get("target") is not None and hml.get("delta") is not None:
            h_t, h_d = float(hml["target"]), float(hml["delta"])
            h_n = int(hml.get("n_refs", n_refs))
            h_med = float(hml["ref_median"]) if hml.get("ref_median") is not None else h_t - h_d
            has_env = hml.get("ref_min") is not None and hml.get("ref_max") is not None
            h_lo = float(hml["ref_min"]) if has_env else 0.0
            h_hi = float(hml["ref_max"]) if has_env else 0.0
            breach = has_env and ((h_t < h_lo and -h_d > _TONAL_WARN_DB) or (h_t > h_hi and h_d > _TONAL_WARN_DB))
            if breach:
                dark = h_d < 0
                edge = h_lo if dark else h_hi
                items.append(Prescription(
                    severity="WARN" if h_n >= 3 else "INFO",
                    category="spectral_balance",
                    target="Brightness vs Sub Weight (2.5-16 kHz re 20-150 Hz)",
                    measurement=(
                        f"hi-minus-low = {h_t:+.1f} dB: {abs(h_d):.1f} dB {'below' if dark else 'above'} your {h_n}-track reference "
                        f"median ({h_med:+.1f} dB) and {abs(h_t - edge):.1f} dB {'below' if dark else 'above'} the "
                        f"{'lowest' if dark else 'highest'} reference ({edge:+.1f} dB; ref range {h_lo:+.1f} .. {h_hi:+.1f} dB, n_refs={h_n})"
                    ),
                    action=(
                        "Either the top end is too quiet or the low end too hot relative to your references: check the "
                        "6-14 kHz / presence findings, and trim sub/bass level (or tighten the sub floor) if those are in range."
                        if dark
                        else "Either the top end is too hot or the low end too thin relative to your references: tame tops/exciter "
                        "level, or check that kick/bass sub weight isn't over-filtered."
                    ),
                    title=(
                        "Mix is darker / more sub-heavy than your whole reference set"
                        if dark
                        else "Mix is brighter / thinner in the low end than your whole reference set"
                    ),
                    plain_english=(
                        f"The balance of highs to lows is {abs(h_d):.1f} dB {'below' if dark else 'above'} the median of your "
                        f"{h_n} reference tracks and outside their whole range.{_pool_note(h_n)}"
                    ),
                ))
            elif h_d < -2.0:
                items.append(Prescription(
                    severity="INFO",
                    category="spectral_balance",
                    target="Brightness vs Sub Weight (2.5-16 kHz re 20-150 Hz)",
                    measurement=f"hi-minus-low = {h_t:+.1f} dB, {abs(h_d):.1f} dB below your {h_n}-track reference median ({h_med:+.1f} dB, n_refs={h_n})",
                    action="Check by ear, blind A/B against your references, whether the brightness-vs-sub balance is intentional before changing anything.",
                    title="Mix is darker / more sub-heavy than your reference median",
                    plain_english=(
                        f"The balance of highs to lows is {abs(h_d):.1f} dB below the median of your {h_n} reference tracks."
                        f"{_pool_note(h_n)}{'' if has_env else no_env_note}"
                    ),
                ))

        k0b = ref.get("k0_over_b23_db")
        if isinstance(k0b, dict) and k0b["delta"] < -1.2:
            items.append(Prescription(
                severity="WARN" if strong_pool else "INFO",
                category="groove_punch",
                target="Kick-over-Bass Punch (K0/B23)",
                measurement=f"K0/B23 = {k0b['target']:+.2f} dB vs {pool_lbl} {k0b['ref_median']:+.2f} dB ({k0b['delta']:+.2f} dB, n_refs={n_refs})",
                action=(
                    "Increase kick-over-bass balance (~+0.5 to +1.0 dB) or tighten N1 bass ducking so beat-1 kick dominates."
                    if strong_pool
                    else "Compare kick-over-bass balance against 3+ references in a blind A/B before adjusting kick level or ducking."
                ),
                title="Kick punches softer over the bass than your references",
                plain_english=f"Your kick stands out {abs(k0b['delta']):.1f} dB less over your bassline than {pool_lbl}. Try nudging the kick up ~0.5–1 dB or tightening sidechain ducking right after the kick hit.{small_pool_note}",
            ))

    # 5. Master True Peak / Release Guideline, Codec Clipping & Seams
    # Tiers come from master_qc (single source): guideline miss (ceiling < TP <= 0.0 dBTP) = WARN,
    # real inter-sample clipping (TP > 0.0 dBTP) = CRITICAL; codec round-trip (0, +1.5] = WARN, > +1.5 = CRITICAL.
    ebu = audit.get("master_ebur128")
    profile = audit.get("profile", "club")
    tp_lim = -1.0 if profile == "distrokid" else -0.5
    if isinstance(ebu, dict) and ebu.get("true_peak_db") is not None:
        tp = ebu["true_peak_db"]
        tp_tier = true_peak_tier(tp, tp_lim)
        if tp_tier != "pass":
            profile_lbl = "Streaming (-1.0 dBTP guideline)" if profile == "distrokid" else "Club / DJ WAV (-0.5 dBTP guideline)"
            measurement = f"True Peak = {tp:+.2f} dBTP (engineering guideline <= {tp_lim:.1f} dBTP for {profile_lbl})"
            if tp_tier == "fail":
                items.append(Prescription(
                    severity="CRITICAL",
                    category="true_peak",
                    target="Master Ceiling Guideline",
                    measurement=measurement,
                    action=f"Enable 4x oversampling + True Peak limiting on your master limiter and pull the output ceiling to {tp_lim:.1f} dBTP.",
                    title="Master inter-sample peaks exceed 0.0 dBTP (real clipping)",
                    plain_english=(
                        f"Your True Peak hits {tp:+.2f} dBTP: reconstructed peaks go above 0.0 dBTP, so DACs and lossy "
                        f"encoders will clip. Turn on True Peak mode on your master limiter and set the ceiling to {tp_lim:.1f} dB."
                    ),
                ))
            else:
                items.append(Prescription(
                    severity="WARN",
                    category="true_peak",
                    target="Master Ceiling Guideline",
                    measurement=measurement,
                    action=(
                        f"Optional: pull the True Peak limiter ceiling toward {tp_lim:.1f} dBTP to leave headroom for "
                        f"{'lossy encoders' if profile == 'distrokid' else 'CDJ/DAC reconstruction'}."
                    ),
                    title=f"Master peaks sit above the {tp_lim:.1f} dBTP headroom guideline (no clipping)",
                    plain_english=(
                        f"Your True Peak is {tp:+.2f} dBTP: above the recommended {tp_lim:.1f} dBTP headroom guideline but "
                        f"not over 0.0 dBTP, so it is fine for playback (many commercial masters sit here). It is not a "
                        f"distributor/CDJ rejection rule; the only risk is a small inter-sample overshoot after lossy encoding."
                    ),
                ))

    rel = audit.get("release_qc")
    if isinstance(rel, dict):
        if rel.get("clipped_samples", 0) > 0:
            items.append(Prescription(
                severity="CRITICAL",
                category="clipping",
                target="Master Audio",
                measurement=f"{rel['clipped_samples']} digital samples hit 0.0 dBFS",
                action="Lower master limiter output ceiling below -0.5 dBTP (Club WAV guideline) or -1.0 dBTP (Streaming guideline) and re-export.",
                title="Master file contains full-scale digital clips",
                plain_english=f"Your exported file has {rel['clipped_samples']} samples hitting 0.0 dBFS. Pull your limiter ceiling down to -1.0 dBTP (streaming) or -0.5 dBTP (club) and bounce again.",
            ))
        codecs = rel.get("codec_roundtrip_tp_dbtp") or {}
        enc_used = rel.get("codec_encoders_used") or {}

        def _enc_sfx(key: str) -> str:
            return f" via {enc_used[key]}" if enc_used.get(key) else ""

        codec_labels = (
            ("AAC 256k (Apple/YouTube/Spotify Web)", "aac_256k"),
            ("Ogg Vorbis 160k (Spotify Desktop/Mobile)", "vorbis_160k"),
            ("Opus 160k (YouTube)", "opus_160k"),
        )
        hot_by_tier: dict[str, list[str]] = {"warn": [], "fail": []}
        for lbl, key in codec_labels:
            val = codecs.get(key)
            if val is None:
                continue
            c_tier = codec_tp_tier(val)
            if c_tier in hot_by_tier:
                hot_by_tier[c_tier].append(f"{lbl}{_enc_sfx(key)} ({val:+.2f} dBTP)")
        if hot_by_tier["fail"] and profile == "distrokid":
            hot = hot_by_tier["fail"]
            items.append(Prescription(
                severity="CRITICAL",
                category="codec_clip",
                target="Lossy Streaming Codecs",
                measurement=f"Post-encode True Peak exceeded +{CODEC_TP_WARN_MAX_DBTP:.1f} dBTP: " + ", ".join(hot),
                action="Lower master True Peak ceiling to -1.0..-1.5 dBTP for your streaming master so lossy transcoding stays below 0.0 dBTP.",
                title=f"Lossy streaming transcode clips heavily (more than +{CODEC_TP_WARN_MAX_DBTP:.1f} dBTP)",
                plain_english=f"Real lossy codec round-trips push inter-sample peaks well past 0 dBTP ({', '.join(hot)}). Export a dedicated streaming master with your True Peak limiter ceiling around -1.0 to -1.5 dBTP.",
            ))
        if hot_by_tier["warn"] and profile == "distrokid":
            mild = hot_by_tier["warn"]
            items.append(Prescription(
                severity="WARN",
                category="codec_clip",
                target="Lossy Streaming Codecs",
                measurement=f"Post-encode True Peak in (0.0, +{CODEC_TP_WARN_MAX_DBTP:.1f}] dBTP: " + ", ".join(mild),
                action="Optional: pull the master True Peak ceiling toward -1.0 dBTP to eliminate the mild lossy overshoot.",
                title=f"Mild lossy-codec peak overshoot (up to +{CODEC_TP_WARN_MAX_DBTP:.1f} dBTP)",
                plain_english=f"Lossy round-trips overshoot 0 dBTP slightly ({', '.join(mild)}), which is typical of commercial masters peaking around -0.1 to -0.3 dBTP. Pulling your limiter ceiling toward -1.0 dBTP removes it.",
            ))
        sub_rel = rel.get("sub_stereo_20_100") or rel.get("sub_stereo_20_150") or {}
        sm_rel = sub_rel.get("side_to_mid_db")
        loss_rel = sub_rel.get("mono_loss_db")
        tier = rel.get("sub_mono_tier")
        if ph is None and loss_rel is not None:
            if tier == "fail" or (tier is None and loss_rel < -1.0):
                items.append(Prescription(
                    severity="CRITICAL",
                    category="stereo_sub",
                    target="Master Sub-Bass (20-100 Hz)",
                    measurement=f"20-100 Hz mono loss = {loss_rel:+.2f} dB (Side/Mid = {sm_rel:+.1f} dB, corr={sub_rel.get('corr')})",
                    action="Apply a Mid/Side high-pass filter on the Side channel around 90-120 Hz on your mix or bass bus.",
                    title="Master sub-bass loses over 1 dB in mono",
                    plain_english="Your true sub-bass (20–100 Hz) has heavy stereo width that cancels out on club subwoofers and mono speakers. Mono-sum everything below ~100 Hz in your mix.",
                ))
            elif tier == "warn":
                items.append(Prescription(
                    severity="INFO",
                    category="stereo_sub",
                    target="Master Sub-Bass (20-100 Hz)",
                    measurement=f"20-100 Hz mono loss = {loss_rel:+.2f} dB (Side/Mid = {sm_rel:+.1f} dB, corr={sub_rel.get('corr')})",
                    action="Safe for streaming and albums; tighten Side-HPF around 90-110 Hz if targeting mono club sub arrays.",
                    title="Mild stereo warmth in the sub-bass (safe)",
                    plain_english="There is moderate stereo width in 20–100 Hz with under 1 dB of mono loss—totally fine for albums and streaming; optionally mono below 100 Hz for big club sound systems.",
                ))
        if rel.get("outro_check_applicable") and not (rel.get("checks") or {}).get("clean_outro_tail", True):
            oe = rel.get("outro_exit") or {}
            items.append(Prescription(
                severity="WARN",
                category="outro_tail",
                target="Track Ending",
                measurement=(
                    f"Abrupt unfaded exit ({oe.get('reason', 'hard_cut')}: final 50 ms = {oe.get('pre_50ms_db')} dBFS, "
                    f"0.5 ms peak = {oe.get('pre_05ms_pk_db')} dBFS, jump = {oe.get('exit_jump')})"
                ),
                action="Add a smooth fade-out (at least 10-50 ms cosine fade, or 1-2 bars for reverb tails) so the ending does not chop or click.",
                title="Track ending cuts off abruptly without a fade-out",
                plain_english="An unfaded hard cut or sample jump was detected at the end of your file. Add a smooth fade-out or extend your export range so reverb tails finish cleanly without clicking.",
            ))

    seams = audit.get("seams")
    if isinstance(seams, dict) and seams.get("n_flagged", 0) > 0:
        bars = ", ".join(str(x["bar"]) for x in seams.get("flagged", [])[:6])
        items.append(Prescription(
            severity="WARN",
            category="seams",
            target="Arrangement Transitions",
            measurement=f"{seams['n_flagged']} bar boundary click/step seams flagged (bars: {bars})",
            action="Add 2-5 ms raised-cosine crossfades at loop wraps and active->silent cuts.",
            title="Audible click or hard edit detected on bar lines",
            plain_english=f"Sharp waveform jumps showed up right on bar boundaries (bars: {bars}). Add tiny 2–5 ms fade-ins/crossfades on audio clip edges to eliminate clicks.",
        ))

    order = {"CRITICAL": 0, "WARN": 1, "INFO": 2}
    items.sort(key=lambda p: order.get(p.severity, 3))
    return [p.to_dict() for p in items]
