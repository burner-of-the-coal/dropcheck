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

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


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
        if ph.get("beats_analyzed", 0) > 0 and (abs_deg > 35.0 or ho_db < -0.5):
            items.append(Prescription(
                severity="CRITICAL",
                category="phase",
                target="Kick + Bass",
                measurement=f"Handoff @ {note} ({f0:.1f} Hz) is {signed_deg:+.1f} deg ({ho_db:+.2f} dB over 80 ms)",
                action=f"Shift bass synth oscillator phase by {shift:+.1f} deg OR nudge bass timing by {nudge:+.2f} ms so kick tail reinforces bass.",
            ))
        elif ph.get("beats_analyzed", 0) > 0 and (abs_deg > 15.0 or ho_db <= 0.0):
            items.append(Prescription(
                severity="WARN",
                category="phase",
                target="Kick + Bass",
                measurement=f"Handoff @ {note} ({f0:.1f} Hz) is {signed_deg:+.1f} deg ({ho_db:+.2f} dB over 80 ms)",
                action=f"Fine-tune bass phase by {shift:+.1f} deg (or {nudge:+.2f} ms) for >0 dB constructive low-end handoff.",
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
            ))
        elif sm is not None and sm > -40.0:
            items.append(Prescription(
                severity="WARN",
                category="stereo_sub",
                target="Kick + Bass (20-150 Hz)",
                measurement=f"Sub Side/Mid = {sm:+.1f} dB (target <= -40 dB for club mono lock)",
                action="Tighten M/S Side-HPF on low-end bus to >= 130 Hz.",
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
                ))
            leak = s.get("sub_leak_db")
            if leak is not None and leak > -35.0:
                items.append(Prescription(
                    severity="CRITICAL",
                    category="sub_leak",
                    target=name,
                    measurement=f"20-150 Hz sub leak = {leak:+.1f} dB re K+B low (target <= -45 dB)",
                    action=f"Add a clean 12-24 dB/oct HPF around 160-200 Hz on {name} (place BEFORE saturation/clipping to avoid sub IMD).",
                ))
            elif leak is not None and leak > -45.0:
                items.append(Prescription(
                    severity="WARN",
                    category="sub_leak",
                    target=name,
                    measurement=f"20-150 Hz sub leak = {leak:+.1f} dB re K+B low (target <= -45 dB)",
                    action=f"Steepen or raise the HPF on {name} (160-220 Hz) to clear sub headroom.",
                ))
            lm_sm = s.get("lowmid_sm_db")
            if s.get("role") not in ("kick", "bass") and lm_sm is not None and lm_sm > -3.0:
                items.append(Prescription(
                    severity="INFO",
                    category="lowmid_width",
                    target=name,
                    measurement=f"150-350 Hz Side/Mid = {lm_sm:+.1f} dB (wide low-mid energy)",
                    action=f"Consider a Side-only HPF around 250-320 Hz on {name} to keep punch tight in mono.",
                ))

        null_db = stems.get("stem_sum_null_db")
        if null_db is not None and null_db > -60.0:
            items.append(Prescription(
                severity="WARN",
                category="routing",
                target="Stem Sum vs Premaster",
                measurement=f"Stem-sum residual = {null_db:+.1f} dB (expected <= -90 dB for bit-accurate routing)",
                action="Check DAW bus processing, return tracks, or mismatched fader levels between stem exports and premaster.",
            ))

    # 3. Limiter Gain Reduction & Peak Blame
    gr = audit.get("limiter_gr")
    if isinstance(gr, dict):
        pk_gr = gr.get("peak_gr_db", 0.0)
        rms_gr = gr.get("rms_gr_db", 0.0)
        if pk_gr > 3.5 or rms_gr > 0.8:
            top_blame = ""
            if isinstance(stems, dict) and stems.get("peak_blame"):
                pb = stems["peak_blame"][0]
                top2 = list(pb["shares_pct"].items())[:2]
                share_txt = ", ".join(f"{k} {v:.0f}%" for k, v in top2)
                loc = f"bar {pb['bar']}" if "bar" in pb else f"{pb['time_s']}s"
                top_blame = f" Worst peak at {loc} ({pb['peak_dbfs']:+.1f} dBFS) driven by {share_txt}."
            items.append(Prescription(
                severity="CRITICAL" if pk_gr > 5.0 else "WARN",
                category="limiter_gr",
                target="Master Limiter",
                measurement=f"Peak GR = {pk_gr:.2f} dB, RMS GR = {rms_gr:.2f} dB (target <= 2.5-3.0 dB peak, <= 0.5 dB RMS)",
                action=f"Tame transient spikes on individual stems (pre-HPF soft clip on drums/leads, ducking on kick slot) instead of pushing the limiter harder.{top_blame}",
            ))

    # 4. Reference Spectral & Punch Diffs
    ref = audit.get("ref_comparison")
    if isinstance(ref, dict) and ref.get("n_refs", 0) > 0:
        sdiff = ref.get("spec_16band_diff_db") or {}
        sub_excess = [sdiff[b] for b in ("25-36", "36-45") if b in sdiff]
        if sub_excess and max(sub_excess) > 2.5:
            items.append(Prescription(
                severity="WARN",
                category="spectral_balance",
                target="Sub Floor (25-45 Hz)",
                measurement=f"Deep sub is +{max(sub_excess):.1f} dB hotter than your reference median",
                action="Tighten sub floor with a zero-phase 12 dB/oct HPF around 24-28 Hz (avoid min-phase HPF on saw bass, which spikes crest).",
            ))
        pres_bands = [sdiff[b] for b in ("1800-3200", "3200-6000") if b in sdiff]
        if pres_bands and min(pres_bands) < -2.0:
            items.append(Prescription(
                severity="INFO",
                category="spectral_balance",
                target="Presence / Bite (1.8-6 kHz)",
                measurement=f"Upper-mid presence sits {min(pres_bands):+.1f} dB below your reference median",
                action="Carve 200-450 Hz mud on supporting layers before boosting focal lead presence so the lead cuts without crowding.",
            ))
        k0b = ref.get("k0_over_b23_db")
        if isinstance(k0b, dict) and k0b["delta"] < -1.2:
            items.append(Prescription(
                severity="WARN",
                category="groove_punch",
                target="Kick-over-Bass Punch (K0/B23)",
                measurement=f"K0/B23 = {k0b['target']:+.2f} dB vs ref median {k0b['ref_median']:+.2f} dB ({k0b['delta']:+.2f} dB)",
                action="Increase kick-over-bass balance (~+0.5 to +1.0 dB) or tighten N1 bass ducking so beat-1 kick dominates.",
            ))

    # 5. Master True Peak / Release Ceiling & Seams
    ebu = audit.get("master_ebur128")
    profile = audit.get("profile", "club")
    tp_lim = -1.0 if profile == "distrokid" else -0.5
    if isinstance(ebu, dict) and ebu.get("true_peak_db") is not None:
        tp = ebu["true_peak_db"]
        if tp > tp_lim + 0.05:
            items.append(Prescription(
                severity="CRITICAL" if tp > 0.0 else "WARN",
                category="true_peak",
                target="Master Ceiling",
                measurement=f"True Peak = {tp:+.2f} dBTP (profile '{profile}' ceiling <= {tp_lim:.1f} dBTP)",
                action=f"Enable 4x oversampling + True Peak limiting on your master limiter and set ceiling to {tp_lim:.1f} dB.",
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
        ))

    order = {"CRITICAL": 0, "WARN": 1, "INFO": 2}
    items.sort(key=lambda p: order.get(p.severity, 3))
    return [p.to_dict() for p in items]
