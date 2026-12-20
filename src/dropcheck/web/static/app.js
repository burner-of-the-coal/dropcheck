/* dropcheck Local Browser Studio — Offline JS + Canvas + Web Audio API Blind Player */
(() => {
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // ---------------- Tabs ----------------
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`#tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  function badge(status) {
    const cls = String(status || "").toLowerCase();
    return `<span class="badge ${esc(cls)}">${esc(status)}</span>`;
  }

  function renderPrescriptions(el, rxs) {
    if (!rxs || !rxs.length) {
      el.innerHTML = `<h3>Action Plan</h3><p class="badge pass">NO PHYSICAL DEFECTS FLAGGED</p><p class="hint">Measurements catch defects, not musicality — always verify with a blind ear check.</p>`;
      return;
    }
    const rows = rxs.map((r) => `
      <tr>
        <td>${badge(r.severity)}</td>
        <td><strong>${esc(r.target)}</strong></td>
        <td class="mono">${esc(r.measurement)}</td>
        <td>${esc(r.action)}</td>
      </tr>`).join("");
    el.innerHTML = `<h3>Ranked DAW Action Plan</h3><table><thead><tr><th>Sev</th><th>Target</th><th>Measured Fact</th><th>Action</th></tr></thead><tbody>${rows}</tbody></table>`;
  }

  // ---------------- Tab 1: Kick & Bass Microscope ----------------
  let lastWf = null;
  function drawWaveform(wf) {
    if (!wf) return;
    const canvas = $("#kb-waveform");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#090c12";
    ctx.fillRect(0, 0, W, H);

    // Center line + grid
    ctx.strokeStyle = "#1d2636";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2);
    ctx.stroke();

    // Handoff boundary vertical dashed gold line
    const bx = (wf.boundary_ms / Math.max(wf.beat_ms, 1)) * W;
    ctx.save();
    ctx.strokeStyle = "#f59e0b";
    ctx.setLineDash([6, 4]);
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(bx, 0); ctx.lineTo(bx, H); ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#f59e0b";
    ctx.font = "12px monospace";
    ctx.fillText(`Handoff ${wf.boundary_ms} ms`, Math.min(W - 140, bx + 6), 18);

    const drawLine = (arr, color, width) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = (i / Math.max(arr.length - 1, 1)) * W;
        const y = H / 2 - arr[i] * (H * 0.43);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };
    if ($("#wf-kick").checked) drawLine(wf.kick, "#38bdf8", 2.0);
    if ($("#wf-bass").checked) drawLine(wf.bass, "#a855f7", 2.0);
    if ($("#wf-sum").checked) drawLine(wf.sum, "#f8fafc", 1.6);
  }
  ["#wf-kick", "#wf-bass", "#wf-sum"].forEach((id) => $(id).addEventListener("change", () => drawWaveform(lastWf)));

  $("#kb-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const st = $("#kb-status");
    st.textContent = "Analyzing...";
    const fd = new FormData(e.target);
    try {
      const resp = await fetch("/api/kb", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Analysis failed");
      st.textContent = "Done.";
      $("#kb-results").classList.remove("hidden");

      const ph = data.phase;
      const sub = ph.sub_stereo || {};
      const tel = data.drop_telemetry || {};
      $("#kb-kpis").innerHTML = `
        <div class="kpi"><div class="k-label">Handoff Status</div><div class="k-val">${badge(ph.status)}</div><div class="k-sub">${esc(ph.primary_note)} (${ph.primary_f0_hz} Hz) · ${ph.beats_analyzed} beats</div></div>
        <div class="kpi"><div class="k-label">Handoff Phase</div><div class="k-val">${ph.handoff_phase_signed_deg >= 0 ? "+" : ""}${ph.handoff_phase_signed_deg}°</div><div class="k-sub">80 ms Sum Gain: ${ph.handoff_cancel_80ms_db >= 0 ? "+" : ""}${ph.handoff_cancel_80ms_db} dB</div></div>
        <div class="kpi"><div class="k-label">DAW Fix Offset</div><div class="k-val">${ph.fix_shift_deg >= 0 ? "+" : ""}${ph.fix_shift_deg}°</div><div class="k-sub">or nudge bass ${ph.fix_nudge_ms >= 0 ? "+" : ""}${ph.fix_nudge_ms} ms</div></div>
        <div class="kpi"><div class="k-label">Sub Stereo (20–150 Hz)</div><div class="k-val">${sub.side_to_mid_db ?? "-"} dB</div><div class="k-sub">corr ${sub.corr ?? "-"} · K0/B23 ${tel.k0_over_b23_db ?? "-"} dB</div></div>
      `;
      lastWf = data.waveform;
      drawWaveform(lastWf);

      const mn = ph.per_note_phase_deg || {};
      const keys = Object.keys(mn);
      if (keys.length > 1) {
        const rows = keys.map((k) => `<tr><td class="mono">${esc(k)}</td><td class="num">${mn[k].beats}</td><td class="num">${mn[k].phase_signed_deg >= 0 ? "+" : ""}${mn[k].phase_signed_deg}°</td><td class="num">${mn[k].cancel_80ms_db >= 0 ? "+" : ""}${mn[k].cancel_80ms_db} dB</td></tr>`).join("");
        $("#kb-multinote").innerHTML = `<h3>Multi-Note Bassline Breakdown</h3><table><thead><tr><th>Note</th><th class="num">Beats</th><th class="num">Signed Phase</th><th class="num">80ms Sum</th></tr></thead><tbody>${rows}</tbody></table>`;
        $("#kb-multinote").classList.remove("hidden");
      } else {
        $("#kb-multinote").classList.add("hidden");
      }
      renderPrescriptions($("#kb-rx"), data.prescriptions);
    } catch (err) {
      st.textContent = `Error: ${err.message}`;
    }
  });

  // ---------------- Tab 2: Full Mix Audit, Groove Heatmap, Release QC & Diff ----------------
  function drawSpecDiff(diffMap) {
    const canvas = $("#audit-spec-canvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#090c12";
    ctx.fillRect(0, 0, W, H);
    const entries = Object.entries(diffMap || {});
    if (!entries.length) {
      ctx.fillStyle = "#8b9bb4";
      ctx.font = "13px monospace";
      ctx.fillText("Supply a References folder to plot 16-band diff vs ref median.", 20, H / 2);
      return;
    }
    const midY = H * 0.52;
    ctx.strokeStyle = "#2b364d";
    ctx.beginPath(); ctx.moveTo(0, midY); ctx.lineTo(W, midY); ctx.stroke();
    const bw = (W - 24) / entries.length;
    entries.forEach(([band, val], i) => {
      const clamped = Math.max(-8, Math.min(8, val));
      const bh = (clamped / 8) * (H * 0.38);
      const x = 12 + i * bw + 3;
      const y = bh >= 0 ? midY - bh : midY;
      ctx.fillStyle = Math.abs(val) >= 3 ? "#ef4444" : (Math.abs(val) >= 2 ? "#f59e0b" : "#10b981");
      ctx.fillRect(x, y, Math.max(8, bw - 6), Math.max(2, Math.abs(bh)));
      ctx.fillStyle = "#8b9bb4";
      ctx.font = "9px monospace";
      ctx.fillText(band.split("-")[0], x, H - 6);
    });
  }

  function drawGrooveHeatmap(env5) {
    const canvas = $("#audit-groove-canvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#090c12";
    ctx.fillRect(0, 0, W, H);
    const bands = Object.entries(env5 || {}).reverse();
    if (!bands.length) return;
    const leftPad = 100, topPad = 24;
    const cw = (W - leftPad - 12) / 16;
    const ch = (H - topPad - 16) / bands.length;

    for (let s = 0; s < 16; s++) {
      ctx.fillStyle = s % 4 === 0 ? "#38bdf8" : "#8b9bb4";
      ctx.font = "11px monospace";
      ctx.fillText(`S${s}`, leftPad + s * cw + 12, 16);
    }
    bands.forEach(([band, slots], r) => {
      ctx.fillStyle = "#e6edf7";
      ctx.font = "11px monospace";
      ctx.fillText(`${band} Hz`, 8, topPad + r * ch + ch * 0.6);
      slots.forEach((db, c) => {
        const norm = Math.max(0, Math.min(1, (db + 45) / 45));
        const hue = 210 - norm * 165; // deep blue -> emerald -> warm gold
        const light = 12 + norm * 46;
        ctx.fillStyle = `hsl(${hue}, 82%, ${light}%)`;
        ctx.fillRect(leftPad + c * cw + 1, topPad + r * ch + 2, cw - 3, ch - 4);
        ctx.fillStyle = norm > 0.55 ? "#06080c" : "#cbd5e1";
        ctx.font = "10px monospace";
        ctx.fillText(db.toFixed(0), leftPad + c * cw + 6, topPad + r * ch + ch * 0.62);
      });
    });
  }

  async function refreshSnapshots() {
    const resp = await fetch("/api/snapshots");
    const list = await resp.json();
    if (list.length < 2) return;
    $("#diff-box").classList.remove("hidden");
    const opts = list.map((s) => `<option value="${esc(s.id)}">${esc(s.label)} (${s.id})</option>`).join("");
    $("#diff-old").innerHTML = opts;
    $("#diff-new").innerHTML = opts;
    $("#diff-old").selectedIndex = Math.max(0, list.length - 2);
    $("#diff-new").selectedIndex = list.length - 1;
  }

  $("#diff-run").addEventListener("click", async () => {
    const resp = await fetch("/api/diff", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ old_id: $("#diff-old").value, new_id: $("#diff-new").value }),
    });
    const d = await resp.json();
    const rows = (d.changes || []).map((c) => `
      <tr>
        <td>${esc(c.metric)}</td>
        <td class="num">${c.old} ${esc(c.unit)}</td>
        <td class="num">${c.new} ${esc(c.unit)}</td>
        <td class="num">${c.delta >= 0 ? "+" : ""}${c.delta}</td>
        <td>${badge(c.status)}</td>
      </tr>`).join("");
    $("#diff-results").innerHTML = `<table><thead><tr><th>Metric</th><th class="num">Old</th><th class="num">New</th><th class="num">Delta</th><th>Status</th></tr></thead><tbody>${rows}</tbody></table>`;
  });

  $("#audit-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const st = $("#audit-status");
    st.textContent = "Running full audit...";
    const fd = new FormData(e.target);
    try {
      const resp = await fetch("/api/audit", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Audit failed");
      st.textContent = `Saved as ${data.snapshot_label}`;
      $("#audit-results").classList.remove("hidden");

      const ebu = data.master_ebur128 || {};
      const gr = data.limiter_gr || {};
      const ph = data.phase || {};
      const stems = data.stems || {};
      $("#audit-kpis").innerHTML = `
        <div class="kpi"><div class="k-label">Master Loudness</div><div class="k-val">${ebu.lufs != null ? ebu.lufs.toFixed(2) + " LUFS" : "-"}</div><div class="k-sub">TP ${ebu.true_peak_db ?? "-"} dBTP · LRA ${ebu.lra ?? "-"} LU</div></div>
        <div class="kpi"><div class="k-label">Limiter GR</div><div class="k-val">${gr.peak_gr_db != null ? gr.peak_gr_db.toFixed(2) + " dB" : "-"}</div><div class="k-sub">RMS GR ${gr.rms_gr_db ?? "-"} dB · Lag ${gr.lag_samples ?? "-"} smp</div></div>
        <div class="kpi"><div class="k-label">K+B Handoff</div><div class="k-val">${ph.handoff_phase_signed_deg != null ? ph.handoff_phase_signed_deg + "°" : "-"}</div><div class="k-sub">80 ms Sum ${ph.handoff_cancel_80ms_db ?? "-"} dB · ${ph.status ?? "-"}</div></div>
        <div class="kpi"><div class="k-label">All-Music Sub Leak</div><div class="k-val">${stems.all_music_sub_leak_db ?? "-"} dB</div><div class="k-sub">Seams flagged: ${(data.seams || {}).n_flagged ?? 0}</div></div>
      `;

      renderPrescriptions($("#audit-rx"), data.prescriptions);

      if (stems.stems && stems.stems.length) {
        const srows = stems.stems.map((r) => `
          <tr>
            <td class="mono">${esc(r.name)}</td>
            <td>${esc(r.role)}</td>
            <td class="num">${r.peak_dbfs}</td>
            <td class="num">${r.clipped_samples}</td>
            <td class="num">${r.sub_leak_db == null ? "-" : r.sub_leak_db + " dB"}</td>
          </tr>`).join("");
        const pb0 = (stems.peak_blame || [])[0];
        const pbTxt = pb0 ? `<p class="hint"><strong>Worst Summed Peak</strong> (${pb0.bar ? "bar " + pb0.bar : pb0.time_s + "s"}, ${pb0.peak_dbfs} dBFS): ${Object.entries(pb0.shares_pct).slice(0, 4).map(([k, v]) => `${esc(k)} ${v}%`).join(", ")}</p>` : "";
        $("#audit-stems").innerHTML = `<h3>Stem Sub-Leak &amp; Clipping</h3><table><thead><tr><th>Stem</th><th>Role</th><th class="num">Peak</th><th class="num">Clips</th><th class="num">Sub Leak</th></tr></thead><tbody>${srows}</tbody></table>${pbTxt}`;
      } else {
        $("#audit-stems").innerHTML = `<h3>Stem Forensics</h3><p class="hint">No stems folder provided (master-only audit).</p>`;
      }

      const rc = data.ref_comparison || {};
      drawSpecDiff(rc.spec_16band_diff_db);
      $("#audit-spec-note").textContent = rc.n_refs ? `Compared against ${rc.n_refs} refs · 16-band RMS err = ${rc.spec_rms_err_db} dB` : "";
      drawGrooveHeatmap((data.drop_telemetry || {}).env5_16slot);
      await refreshSnapshots();
    } catch (err) {
      st.textContent = `Error: ${err.message}`;
    }
  });

  $("#release-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const st = $("#release-status");
    st.textContent = "Checking release gates...";
    const fd = new FormData(e.target);
    try {
      const resp = await fetch("/api/release", { method: "POST", body: fd });
      const d = await resp.json();
      if (!resp.ok) throw new Error(d.detail || "Release check failed");
      st.textContent = d.passed ? "PASS" : "FAIL";
      const gates = Object.entries(d.checks || {}).map(([k, ok]) => `<tr><td class="mono">${esc(k)}</td><td>${badge(ok ? "PASS" : "FAIL")}</td></tr>`).join("");
      const c = d.codec_roundtrip_tp_dbtp || {};
      const el = $("#release-results");
      el.classList.remove("hidden");
      el.innerHTML = `
        <p style="margin:8px 0">${badge(d.passed ? "PASS" : "FAIL")} <span class="mono">I=${d.ebur128.lufs} LUFS · TP=${d.ebur128.true_peak_db} dBTP · AAC256=${c.aac_256k ?? "-"} · Opus160=${c.opus_160k ?? "-"}</span></p>
        <table><thead><tr><th>Gate</th><th>Result</th></tr></thead><tbody>${gates}</tbody></table>`;
    } catch (err) {
      st.textContent = `Error: ${err.message}`;
    }
  });

  // ---------------- Tab 3: Gapless Web Audio Blind A/B Listening Room ----------------
  let abSession = null;
  let audioCtx = null;
  let buffers = {};
  let activeSlot = null;
  let playing = false;
  let playStartCtxTime = 0;
  let playOffset = 0;
  let currentSrc = null;
  let verdicts = {};
  let rafId = null;

  function stopSource() {
    if (currentSrc) {
      try { currentSrc.stop(); } catch (_) {}
      try { currentSrc.disconnect(); } catch (_) {}
      currentSrc = null;
    }
  }

  function currentOffset(dur) {
    if (!playing || !audioCtx || !dur) return playOffset % (dur || 1);
    return (playOffset + (audioCtx.currentTime - playStartCtxTime)) % dur;
  }

  function startSlot(slot, preserveOffset = true) {
    if (!buffers[slot] || !audioCtx) return;
    const dur = buffers[slot].duration;
    const off = preserveOffset && activeSlot && buffers[activeSlot] ? currentOffset(buffers[activeSlot].duration) % dur : 0;
    stopSource();
    const src = audioCtx.createBufferSource();
    src.buffer = buffers[slot];
    src.loop = true;
    src.connect(audioCtx.destination);
    src.start(0, off);
    currentSrc = src;
    activeSlot = slot;
    playOffset = off;
    playStartCtxTime = audioCtx.currentTime;
    playing = true;
    $("#ab-play").textContent = "❚❚ Pause";
    updateSlotHighlights();
    tickClock();
  }

  function togglePlay() {
    if (!abSession || !abSession.slots.length) return;
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume();
    if (playing) {
      const dur = buffers[activeSlot]?.duration || 1;
      playOffset = currentOffset(dur);
      stopSource();
      playing = false;
      $("#ab-play").textContent = "▶ Play";
      if (rafId) cancelAnimationFrame(rafId);
    } else {
      startSlot(activeSlot || abSession.slots[0].slot, true);
    }
  }

  function tickClock() {
    if (!playing || !activeSlot || !buffers[activeSlot]) return;
    const dur = buffers[activeSlot].duration;
    const cur = currentOffset(dur);
    $("#ab-clock").textContent = `${String(Math.floor(cur / 60)).padStart(2, "0")}:${(cur % 60).toFixed(1).padStart(4, "0")}`;
    $("#ab-progress").style.width = `${(cur / dur) * 100}%`;
    rafId = requestAnimationFrame(tickClock);
  }

  function updateSlotHighlights() {
    document.querySelectorAll(".slot-card").forEach((c) => {
      c.classList.toggle("playing", c.dataset.slot === activeSlot && playing);
    });
  }

  $("#ab-play").addEventListener("click", togglePlay);
  $("#ab-stop").addEventListener("click", () => {
    stopSource();
    playing = false;
    playOffset = 0;
    $("#ab-play").textContent = "▶ Play";
    $("#ab-clock").textContent = "00:00.0";
    $("#ab-progress").style.width = "0%";
    updateSlotHighlights();
  });

  window.addEventListener("keydown", (e) => {
    if (!$("#tab-ab").classList.contains("active") || !abSession) return;
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
    if (e.code === "Space") { e.preventDefault(); togglePlay(); }
    const num = parseInt(e.key, 10);
    if (num >= 1 && num <= abSession.slots.length) {
      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      if (audioCtx.state === "suspended") audioCtx.resume();
      startSlot(abSession.slots[num - 1].slot, true);
    }
  });

  $("#ab-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const st = $("#ab-status");
    st.textContent = "Building shuffled pure-linear clips...";
    stopSource(); playing = false; buffers = {}; verdicts = {}; activeSlot = null;
    $("#ab-revealed").classList.add("hidden");
    const fd = new FormData(e.target);
    try {
      const resp = await fetch("/api/ab/create", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Failed creating blind session");
      abSession = data;
      $("#ab-mode-badge").textContent = `${data.mode} @ ${data.target_lufs} LUFS`;
      $("#ab-room").classList.remove("hidden");

      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      st.textContent = "Decoding audio for gapless switching...";
      await Promise.all(data.slots.map(async (s) => {
        const abuf = await (await fetch(s.audio_url)).arrayBuffer();
        buffers[s.slot] = await audioCtx.decodeAudioData(abuf);
        verdicts[s.slot] = { verdict: "", notes: "" };
      }));
      st.textContent = `Ready (${data.slots.length} anonymous slots loaded).`;

      $("#ab-slots").innerHTML = data.slots.map((s, idx) => `
        <div class="slot-card" data-slot="${esc(s.slot)}">
          <div class="slot-top">
            <span class="slot-letter">Slot ${esc(s.slot)} <span class="hint">[Key ${idx + 1}]</span></span>
            <button type="button" class="btn secondary btn-listen" data-slot="${esc(s.slot)}">Listen</button>
          </div>
          <div class="hint mono">${s.dur_s}s · peak ${s.peak_dbfs} dBFS</div>
          <div class="verdict-row">
            <button type="button" class="vbtn" data-slot="${esc(s.slot)}" data-v="pass">PASS</button>
            <button type="button" class="vbtn" data-slot="${esc(s.slot)}" data-v="veto">VETO</button>
          </div>
          <input type="text" class="vnote" data-slot="${esc(s.slot)}" placeholder="Blind ear notes..." style="width:100%" />
        </div>`).join("");

      document.querySelectorAll(".btn-listen").forEach((b) => {
        b.addEventListener("click", () => {
          if (audioCtx.state === "suspended") audioCtx.resume();
          startSlot(b.dataset.slot, true);
        });
      });
      document.querySelectorAll(".vbtn").forEach((b) => {
        b.addEventListener("click", () => {
          const sl = b.dataset.slot, v = b.dataset.v;
          verdicts[sl].verdict = verdicts[sl].verdict === v ? "" : v;
          document.querySelectorAll(`.vbtn[data-slot="${sl}"]`).forEach((x) => {
            x.classList.remove("sel-pass", "sel-veto");
            if (x.dataset.v === verdicts[sl].verdict) x.classList.add(v === "pass" ? "sel-pass" : "sel-veto");
          });
        });
      });
      document.querySelectorAll(".vnote").forEach((inp) => {
        inp.addEventListener("input", () => { verdicts[inp.dataset.slot].notes = inp.value; });
      });
    } catch (err) {
      st.textContent = `Error: ${err.message}`;
    }
  });

  $("#ab-reveal").addEventListener("click", async () => {
    if (!abSession) return;
    const resp = await fetch(`/api/ab/${abSession.session_id}/reveal`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ verdicts }),
    });
    const d = await resp.json();
    const rows = (d.revealed || []).map((r) => `
      <tr>
        <td class="mono"><strong>${esc(r.slot)}</strong></td>
        <td>${r.verdict ? badge(r.verdict) : "-"}</td>
        <td><strong>${esc(r.source_label)}</strong></td>
        <td class="num">${r.lufs_in}</td>
        <td class="num">${r.gain_db >= 0 ? "+" : ""}${r.gain_db} dB</td>
        <td class="num">${r.k0_over_b23_db ?? "-"}</td>
        <td>${esc(r.notes)}</td>
      </tr>`).join("");
    let dnaHtml = "";
    const dna = d.acoustic_dna_diff || {};
    if (dna.scalar_deltas) {
      const drows = Object.entries(dna.scalar_deltas).map(([k, v]) => `
        <tr><td class="mono">${esc(k)}</td><td class="num">${v.liked_median}</td><td class="num">${v.vetoed_median}</td><td class="num"><strong>${v.liked_minus_vetoed >= 0 ? "+" : ""}${v.liked_minus_vetoed}</strong></td></tr>`).join("");
      dnaHtml = `<h3 style="margin-top:18px">Acoustic DNA: Blind Winners (${dna.n_liked}) vs Vetoed (${dna.n_vetoed})</h3><table><thead><tr><th>Metric</th><th class="num">Liked Med</th><th class="num">Vetoed Med</th><th class="num">Liked − Vetoed</th></tr></thead><tbody>${drows}</tbody></table>`;
    }
    const el = $("#ab-revealed");
    el.classList.remove("hidden");
    el.innerHTML = `<h3>Spoiler Key Revealed</h3><table><thead><tr><th>Slot</th><th>Verdict</th><th>Track</th><th class="num">In LUFS</th><th class="num">Gain</th><th class="num">K0/B23</th><th>Notes</th></tr></thead><tbody>${rows}</tbody></table>${dnaHtml}`;
  });

  // ---------------- Tab 4: Tempo Grid ----------------
  async function loadGrid() {
    const bpm = parseFloat($("#grid-bpm").value) || 142.0;
    const g = await (await fetch(`/api/grid?bpm=${encodeURIComponent(bpm)}`)).json();
    const items = [
      ["1/64 (drop-pocket pre-delay)", `${g.div_1_64_ms} ms`],
      ["1/32 (break/pad pre-delay)", `${g.div_1_32_ms} ms`],
      ["1/16 (rolling bass/arp step)", `${g.div_1_16_ms} ms`],
      ["1/8 (fast ping-pong / dual R)", `${g.div_1_8_ms} ms`],
      ["3/16 (dotted-8th psy delay)", `${g.div_3_16_ms} ms`],
      ["1/4 (1 beat)", `${g.beat_ms} ms`],
      ["1 bar", `${g.bar_ms} ms`],
      ["0.5-bar RT60 (tight drop room)", `${g.rt60_half_bar_s} s`],
      ["1-bar RT60 (lead/vocal throw)", `${g.rt60_1bar_s} s`],
      ["2-bar RT60 (break wash)", `${g.rt60_2bar_s} s`],
      ["4-bar RT60 (outro hall)", `${g.rt60_4bar_s} s`],
    ];
    $("#grid-table").innerHTML = `<table><thead><tr><th>Musical Division / Role</th><th class="num">Exact Time @ ${g.bpm} BPM</th></tr></thead><tbody>${items.map(([k, v]) => `<tr><td>${k}</td><td class="num">${v}</td></tr>`).join("")}</tbody></table>`;
  }
  $("#grid-go").addEventListener("click", loadGrid);
  loadGrid();
})();
