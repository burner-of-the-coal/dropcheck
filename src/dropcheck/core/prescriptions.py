"""Deterministic rule engine translating verified DSP measurements into concrete DAW fix actions."""

from __future__ import annotations

from dataclasses import asdict, dataclass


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
        nudge_txt = _nudge_direction_text(nudge)
        if ph.get("beats_analyzed", 0) > 0 and (abs_deg > 35.0 or ho_db < -0.5):
            items.append(Prescription(
                severity="CRITICAL",
                category="phase",
                target="Kick + Bass",
                measurement=f"Handoff @ {note} ({f0:.1f} Hz) is {signed_deg:+.1f} deg ({ho_db:+.2f} dB over 80 ms)",
                action=f"Nudge bass timing ({nudge_txt}) OR adjust bass synth start phase by ~{shift:+.1f} deg (knob polarity varies by synth — verify by ear).",
                title="Kick and bass are cancelling each other out",
                plain_english=f"Where your kick tail meets your bass ({note}), the two waves push against each other and lose punch. In your DAW, {nudge_txt} (for example using Track Delay), or rotate your bass synth's Phase knob and re-check.",
            ))
        elif ph.get("beats_analyzed", 0) > 0 and (abs_deg > 15.0 or ho_db <= 0.0):
            items.append(Prescription(
                severity="WARN",
                category="phase",
                target="Kick + Bass",
                measurement=f"Handoff @ {note} ({f0:.1f} Hz) is {signed_deg:+.1f} deg ({ho_db:+.2f} dB over 80 ms)",
                action=f"Fine-tune bass timing ({nudge_txt}) or phase (~{shift:+.1f} deg) for >0 dB constructive low-end handoff.",
                title="Kick-to-bass transition can lock tighter",
                plain_english=f"Your kick and bass are slightly out of sync at the handoff ({signed_deg:+.0f}° off). Try to {nudge_txt} so they reinforce each other cleanly.",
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
            lm_sm = s.get("lowmid_sm_db")
            if s.get("role") not in ("kick", "bass") and lm_sm is not None and lm_sm > -3.0:
                items.append(Prescription(
                    severity="INFO",
                    category="lowmid_width",
                    target=name,
                    measurement=f"150-350 Hz Side/Mid = {lm_sm:+.1f} dB (wide low-mid energy)",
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
        pres_bands = [sdiff[b] for b in ("1800-3200", "3200-6000") if b in sdiff]
        if pres_bands and min(pres_bands) < -2.0:
            items.append(Prescription(
                severity="INFO",
                category="spectral_balance",
                target="Presence / Bite (1.8-6 kHz)",
                measurement=f"Upper-mid presence sits {min(pres_bands):+.1f} dB below {pool_lbl} (n_refs={n_refs})",
                action="Carve 200-450 Hz mud on supporting layers before boosting focal lead presence so the lead cuts without crowding.",
                title="Upper-mid energy is darker than your references",
                plain_english=f"Your track has {abs(min(pres_bands)):.1f} dB less bite in the 1.8–6 kHz range than {pool_lbl}. Clear out low-mid mud first, then check by ear if your focal lead or hi-hats need lift.{small_pool_note}",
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
    ebu = audit.get("master_ebur128")
    profile = audit.get("profile", "club")
    tp_lim = -1.0 if profile == "distrokid" else -0.5
    if isinstance(ebu, dict) and ebu.get("true_peak_db") is not None:
        tp = ebu["true_peak_db"]
        if tp > tp_lim + 0.05:
            profile_lbl = "Streaming (-1.0 dBTP guideline)" if profile == "distrokid" else "Club / DJ WAV (-0.5 dBTP guideline)"
            items.append(Prescription(
                severity="CRITICAL" if tp > 0.0 else "WARN",
                category="true_peak",
                target="Master Ceiling Guideline",
                measurement=f"True Peak = {tp:+.2f} dBTP (engineering guideline <= {tp_lim:.1f} dBTP for {profile_lbl})",
                action=f"Enable 4x oversampling + True Peak limiting on your master limiter and pull the output ceiling to {tp_lim:.1f} dBTP.",
                title=f"Master peaks exceed the {tp_lim:.1f} dBTP engineering ceiling",
                plain_english=(
                    f"Your True Peak hits {tp:+.2f} dBTP, above the recommended {tp_lim:.1f} dBTP headroom guideline "
                    f"(not a distributor/CDJ upload rejection rule, but leaving headroom prevents DAC and lossy codec inter-sample clipping). "
                    f"Turn on True Peak mode on your master limiter and set the ceiling to {tp_lim:.1f} dB."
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
        codec_labels = (
            ("AAC 256k (Apple/YouTube/Spotify Web)", codecs.get("aac_256k")),
            ("Ogg Vorbis 160k (Spotify Desktop/Mobile)", codecs.get("vorbis_160k")),
            ("Opus 160k (YouTube)", codecs.get("opus_160k")),
        )
        hot_codecs = [
            f"{lbl} ({val:+.2f} dBTP)"
            for lbl, val in codec_labels
            if val is not None and val > 0.0
        ]
        if hot_codecs and profile == "distrokid":
            items.append(Prescription(
                severity="CRITICAL",
                category="codec_clip",
                target="Lossy Streaming Codecs",
                measurement="Post-encode True Peak exceeded 0.0 dBTP: " + ", ".join(hot_codecs),
                action="Lower master True Peak ceiling to -1.2..-1.5 dBTP for your streaming master so lossy transcoding stays below 0.0 dBTP.",
                title="Lossy streaming transcode pushes peaks past 0.0 dBTP",
                plain_english=f"Real lossy codec round-trips push inter-sample peaks past 0 dBTP ({', '.join(hot_codecs)}). Export a dedicated streaming master with your True Peak limiter ceiling around -1.2 dBTP.",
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
