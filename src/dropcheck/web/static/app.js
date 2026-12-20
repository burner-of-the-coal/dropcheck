/* dropcheck Studio v0.4.0 — Progressive Tab 1, True Subprocess Cancel, Retina Canvas & Calibrated QC */
(() => {
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // Prevent accidental browser file-navigation if user drops slightly outside a dropzone
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());

  // ---------------- Shared Audio Decks (auto-stopped on tab switch!) ----------------
  function createLoopDeck() {
    let ctx = null;
    let buffers = {};
    let activeKey = null;
    let activeNode = null;
    let activeGain = null;
    let playing = false;
    let startCtxTime = 0;
    let offset = 0;
    const FADE_S = 0.010;

    function ensureCtx() {
      if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)();
      if (ctx.state === "suspended") ctx.resume();
      return ctx;
    }

    function curOffset(dur) {
      if (!playing || !ctx || !dur) return offset % (dur || 1);
      return (offset + (ctx.currentTime - startCtxTime)) % dur;
    }

    function fadeOutAndStop(node, gain) {
      if (!node || !gain || !ctx) return;
      const now = ctx.currentTime;
      try {
        gain.gain.cancelScheduledValues(now);
        gain.gain.setValueAtTime(gain.gain.value, now);
        gain.gain.linearRampToValueAtTime(0.0, now + FADE_S);
        node.stop(now + FADE_S + 0.005);
      } catch (_) {}
    }

    return {
      async loadUrls(urlMap) {
        const c = ensureCtx();
        this.stop();
        buffers = {};
        await Promise.all(Object.entries(urlMap).map(async ([k, url]) => {
          const resp = await fetch(url);
          if (!resp.ok) throw new Error(`Failed loading audio preview (${resp.status})`);
          const ab = await resp.arrayBuffer();
          buffers[k] = await c.decodeAudioData(ab);
        }));
      },
      play(key, preservePos = true, explicitOffset = null) {
        if (!buffers[key]) return;
        const c = ensureCtx();
        const dur = buffers[key].duration;
        const off = explicitOffset != null
          ? Math.max(0, Math.min(dur - 0.01, explicitOffset))
          : (preservePos && activeKey && buffers[activeKey] ? curOffset(buffers[activeKey].duration) % dur : 0);

        fadeOutAndStop(activeNode, activeGain);

        const src = c.createBufferSource();
        src.buffer = buffers[key];
        src.loop = true;
        const g = c.createGain();
        const now = c.currentTime;
        g.gain.setValueAtTime(0.0, now);
        g.gain.linearRampToValueAtTime(1.0, now + FADE_S);
        src.connect(g);
        g.connect(c.destination);
        src.start(now, off);

        activeNode = src;
        activeGain = g;
        activeKey = key;
        offset = off;
        startCtxTime = now;
        playing = true;
      },
      seek(frac) {
        if (!activeKey || !buffers[activeKey]) return;
        const dur = buffers[activeKey].duration;
        const target = Math.max(0, Math.min(dur - 0.01, frac * dur));
        if (playing) {
          this.play(activeKey, false, target);
        } else {
          offset = target;
        }
      },
      pause() {
        if (!playing || !activeKey || !buffers[activeKey]) return;
        offset = curOffset(buffers[activeKey].duration);
        fadeOutAndStop(activeNode, activeGain);
        activeNode = null;
        activeGain = null;
        playing = false;
      },
      stop() {
        fadeOutAndStop(activeNode, activeGain);
        activeNode = null;
        activeGain = null;
        playing = false;
        offset = 0;
      },
      hasBuffer: (k) => Boolean(buffers[k]),
      isPlaying: () => playing,
      activeKey: () => activeKey,
      position() {
        if (!activeKey || !buffers[activeKey]) return { cur: 0, dur: 1 };
        const dur = buffers[activeKey].duration;
        return { cur: curOffset(dur), dur };
      },
    };
  }

  const abDeck = createLoopDeck();
  const kbDeck = createLoopDeck();

  // ---------------- Global Controls: Tabs, Tech Numbers Toggle, BPM Sync ----------------
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      // Stop both decks when leaving tabs so audio never overlaps across tabs
      abDeck.stop();
      kbDeck.stop();
      updateAbUi();
      updateKbAuditionButtons();
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`#tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  const techBtn = $("#btn-tech-toggle");
  techBtn.addEventListener("click", () => {
    const on = document.body.classList.toggle("show-tech");
    techBtn.classList.toggle("active", on);
    techBtn.textContent = on ? "DSP Numbers: On" : "DSP Numbers: Off";
  });

  function syncGridBpm(bpm) {
    if (bpm && isFinite(bpm) && bpm > 40 && bpm < 240) {
      $("#grid-bpm").value = Number(bpm).toFixed(1);
    }
  }

  function wireSegmented(groupId, inputName) {
    const grp = $(groupId);
    if (!grp) return;
    const form = grp.closest("form");
    const hidden = form.querySelector(`input[name="${inputName}"]`);
    grp.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        grp.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        hidden.value = btn.dataset.val;
      });
    });
  }
  wireSegmented("#quick-target-seg", "target");
  wireSegmented("#ab-mode-seg", "mode");
  wireSegmented("#kb-style-seg", "bass_style");
  wireSegmented("#audit-prof-seg", "profile");

  // ---------------- Drag & Drop Dropzones ----------------
  const dzState = new Map();
  let currentRoleOverrides = {};

  document.querySelectorAll(".dropzone").forEach((dz) => {
    const key = dz.dataset.dz;
    const multi = dz.dataset.multiple === "true";
    const inp = dz.querySelector('input[type="file"]');
    const listEl = dz.querySelector(".dz-files");
    dzState.set(key, []);

    const renderChips = () => {
      const files = dzState.get(key) || [];
      dz.classList.toggle("has-files", files.length > 0);
      listEl.innerHTML = files.map((f, idx) => `
        <span class="file-chip">${esc(f.name)}<button type="button" data-rm="${idx}" title="Remove">×</button></span>
      `).join("");
      listEl.querySelectorAll("button[data-rm]").forEach((b) => {
        b.addEventListener("click", (ev) => {
          ev.stopPropagation();
          const cur = dzState.get(key) || [];
          cur.splice(parseInt(b.dataset.rm, 10), 1);
          dzState.set(key, cur);
          if (key === "audit-stems") currentRoleOverrides = {};
          renderChips();
        });
      });
    };

    const addFiles = (fileList) => {
      const incoming = Array.from(fileList || []).filter((f) => f && f.name && f.size > 0);
      if (!incoming.length) return;
      if (multi) {
        const cur = dzState.get(key) || [];
        const seen = new Set(cur.map((x) => `${x.name}:${x.size}`));
        incoming.forEach((f) => {
          const sig = `${f.name}:${f.size}`;
          if (!seen.has(sig)) { cur.push(f); seen.add(sig); }
        });
        dzState.set(key, cur);
      } else {
        dzState.set(key, [incoming[0]]);
      }
      if (key === "audit-stems") currentRoleOverrides = {};
      renderChips();
    };

    dz.addEventListener("click", (e) => {
      if (e.target.closest("button[data-rm]")) return;
      inp.click();
    });
    inp.addEventListener("change", () => {
      addFiles(inp.files);
      inp.value = "";
    });
    ["dragenter", "dragover"].forEach((ev) => {
      dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("dragover"); });
    });
    ["dragleave", "drop"].forEach((ev) => {
      dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("dragover"); });
    });
    dz.addEventListener("drop", (e) => addFiles(e.dataTransfer?.files));
  });

  function appendDropzoneFiles(fd, dzKey, fieldName) {
    fd.delete(fieldName);
    const files = dzState.get(dzKey) || [];
    files.forEach((f) => fd.append(fieldName, f, f.name));
  }

  // ---------------- Live Non-Blocking Job Runner (XHR upload + Server Step Polling + Progressive Partial + Cancel) ----------------
  async function runTrackedJob({ endpoint, formData, submitBtn, statusEl, progressEl, resultsEl, busyLabel, onPartial }) {
    const origLabel = submitBtn ? submitBtn.innerHTML : "";
    let activeXhr = null;
    let activeJobId = null;
    let cancelled = false;
    let lastPct = 0;
    let lastPartialSeq = 0;
    const t0 = performance.now();

    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.innerHTML = `<span class="btn-spinner"></span>${esc(busyLabel || "Working...")}`;
    }
    if (statusEl) {
      statusEl.classList.remove("err");
      statusEl.textContent = "";
    }
    if (resultsEl && !resultsEl.classList.contains("hidden")) {
      resultsEl.classList.add("loading-dim");
    }

    progressEl.classList.remove("hidden");
    progressEl.innerHTML = `
      <div class="job-top">
        <span class="job-stage"><span class="job-dot"></span><span class="js-stage">Starting local analysis...</span></span>
        <div class="job-right">
          <span class="js-pct">0%</span>
          <span class="js-time">0.0s</span>
          <button type="button" class="btn secondary sm js-cancel">Cancel</button>
        </div>
      </div>
      <div class="job-bar-track"><div class="job-bar-fill" style="width:0%"></div></div>
    `;
    const stageSpan = progressEl.querySelector(".js-stage");
    const pctSpan = progressEl.querySelector(".js-pct");
    const timeSpan = progressEl.querySelector(".js-time");
    const fillEl = progressEl.querySelector(".job-bar-fill");
    const cancelBtn = progressEl.querySelector(".js-cancel");

    const setBar = (pct, msg) => {
      const clamped = Math.max(0, Math.min(100, Math.round(pct)));
      lastPct = Math.max(lastPct, clamped);
      fillEl.style.width = `${lastPct}%`;
      pctSpan.textContent = `${lastPct}%`;
      if (msg) stageSpan.textContent = msg;
    };

    const timerId = setInterval(() => {
      timeSpan.textContent = `${((performance.now() - t0) / 1000).toFixed(1)}s`;
    }, 100);

    cancelBtn.addEventListener("click", async () => {
      cancelled = true;
      cancelBtn.disabled = true;
      stageSpan.textContent = "Stopping ffmpeg & cancelling...";
      if (activeXhr) {
        try { activeXhr.abort(); } catch (_) {}
      }
      if (activeJobId) {
        try { await fetch(`/api/jobs/${encodeURIComponent(activeJobId)}/cancel`, { method: "POST" }); } catch (_) {}
      }
    });

    const cleanup = () => {
      clearInterval(timerId);
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.innerHTML = origLabel;
      }
      if (resultsEl) resultsEl.classList.remove("loading-dim");
    };

    try {
      formData.set("async_job", "true");
      const startResp = await new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        activeXhr = xhr;
        xhr.open("POST", endpoint, true);
        xhr.upload.onprogress = (ev) => {
          if (ev.lengthComputable && ev.total > 4096) {
            const frac = ev.loaded / ev.total;
            const mb = (ev.total / (1024 * 1024)).toFixed(1);
            setBar(frac * 8, `Transferring ${mb} MB locally (${Math.round(frac * 100)}%)...`);
          }
        };
        xhr.onload = () => {
          activeXhr = null;
          let parsed = {};
          try { parsed = JSON.parse(xhr.responseText || "{}"); } catch (_) {}
          if (xhr.status >= 200 && xhr.status < 300) resolve(parsed);
          else reject(new Error(parsed.detail || `Server returned HTTP ${xhr.status}`));
        };
        xhr.onerror = () => { activeXhr = null; reject(new Error("Local server connection error")); };
        xhr.onabort = () => { activeXhr = null; reject(new Error("__CANCELLED__")); };
        xhr.send(formData);
      });

      if (cancelled) throw new Error("__CANCELLED__");
      if (!startResp.job_id) {
        setBar(100, "Done.");
        progressEl.classList.add("hidden");
        cleanup();
        return { data: startResp, elapsed_s: ((performance.now() - t0) / 1000).toFixed(1), setBar, hideProgress: () => progressEl.classList.add("hidden") };
      }

      activeJobId = startResp.job_id;
      setBar(startResp.progress_pct || 0, startResp.stage || "Starting DSP engine...");

      while (!cancelled) {
        await new Promise((r) => setTimeout(r, 200));
        if (cancelled) break;
        const poll = await fetch(`/api/jobs/${encodeURIComponent(activeJobId)}`);
        const j = await poll.json();
        if (!poll.ok) throw new Error(j.detail || "Job status check failed");

        setBar(j.progress_pct ?? lastPct, j.stage || "Analyzing...");

        if (j.status === "running" && j.partial_result && (j.partial_seq || 0) > lastPartialSeq) {
          lastPartialSeq = j.partial_seq || 0;
          if (resultsEl) resultsEl.classList.remove("loading-dim");
          if (typeof onPartial === "function") {
            const elapsedNow = ((performance.now() - t0) / 1000).toFixed(1);
            onPartial(j.partial_result, elapsedNow);
          }
        }

        if (j.status === "done") {
          const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
          cleanup();
          return { data: j.result, elapsed_s: elapsed, setBar, hideProgress: () => progressEl.classList.add("hidden") };
        }
        if (j.status === "error") {
          throw new Error(j.error || "Analysis failed");
        }
        if (j.status === "cancelled") {
          throw new Error("__CANCELLED__");
        }
      }
      throw new Error("__CANCELLED__");
    } catch (err) {
      cleanup();
      progressEl.classList.add("hidden");
      if (err.message === "__CANCELLED__") {
        if (statusEl) { statusEl.classList.remove("err"); statusEl.textContent = "Cancelled."; }
        return null;
      }
      if (statusEl) {
        statusEl.classList.add("err");
        statusEl.textContent = `Error: ${err.message}`;
      }
      return null;
    }
  }

  // ---------------- Shared Render Helpers & Retina HiDPI Canvas ----------------
  function prepareRetinaCanvas(canvasId, cssHeight) {
    const canvas = $(canvasId);
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const cssW = Math.max(300, Math.round(canvas.getBoundingClientRect().width || parseInt(canvas.getAttribute("width"), 10) || 560));
    const cssH = cssHeight || parseInt(canvas.getAttribute("height"), 10) || 250;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, W: cssW, H: cssH };
  }

  function badge(status, labelOverride) {
    const cls = String(status || "").toLowerCase();
    return `<span class="badge ${esc(cls)}">${esc(labelOverride || status)}</span>`;
  }

  function tip(text) {
    return `<span class="tip" title="${esc(text)}">?</span>`;
  }

  function renderPrescriptions(el, rxs) {
    if (!rxs || !rxs.length) {
      el.innerHTML = `
        <h3>Action Plan</h3>
        <p>${badge("pass", "ALL PHYSICAL CHECKS CLEAN")}</p>
        <p class="hint">No clipping, phase cancellation, or release defects detected. Always trust your ears with a blind A/B check for musicality.</p>
      `;
      return;
    }
    const cards = rxs.map((r) => {
      const sev = String(r.severity || "INFO").toLowerCase();
      const title = r.title || r.target;
      const plain = r.plain_english || r.action;
      return `
        <div class="rx-item ${esc(sev)}">
          <div class="rx-head">
            ${badge(r.severity)}
            <span class="rx-title">${esc(title)}</span>
            <span class="rx-target">${esc(r.target)}</span>
          </div>
          <p class="rx-plain">${esc(plain)}</p>
          <div class="rx-tech tech-only"><strong>Measured:</strong> ${esc(r.measurement)} &nbsp;·&nbsp; <strong>DSP:</strong> ${esc(r.action)}</div>
        </div>
      `;
    }).join("");
    el.innerHTML = `<h3>What To Fix Next (${rxs.length})</h3><div class="rx-list">${cards}</div>`;
  }

  function drawSpectrumOrDiff(canvasId, diffMap, rawSpecMap) {
    const { ctx, W, H } = prepareRetinaCanvas(canvasId, 250);
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#080b11";
    ctx.fillRect(0, 0, W, H);

    const diffEntries = Object.entries(diffMap || {});
    const padL = 40, padR = 12, padT = 18, padB = 26;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    if (diffEntries.length) {
      const midY = padT + plotH * 0.5;
      [-6, -3, 0, 3, 6].forEach((db) => {
        const y = midY - (db / 8) * (plotH * 0.46);
        ctx.strokeStyle = db === 0 ? "#384866" : "#182133";
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
        ctx.fillStyle = "#8b9bb6";
        ctx.font = "10px monospace";
        ctx.fillText(`${db > 0 ? "+" : ""}${db}`, 6, y + 3);
      });
      const bw = plotW / diffEntries.length;
      diffEntries.forEach(([band, val], i) => {
        const clamped = Math.max(-8, Math.min(8, val));
        const bh = (clamped / 8) * (plotH * 0.46);
        const x = padL + i * bw + 3;
        const y = bh >= 0 ? midY - bh : midY;
        ctx.fillStyle = Math.abs(val) >= 3 ? "#ef4444" : (Math.abs(val) >= 2 ? "#f59e0b" : "#10b981");
        ctx.fillRect(x, y, Math.max(8, bw - 6), Math.max(2, Math.abs(bh)));
        if (i % 2 === 0 || i === diffEntries.length - 1) {
          ctx.fillStyle = "#8b9bb6";
          ctx.font = "10px monospace";
          const lo = parseInt(band.split("-")[0], 10);
          ctx.fillText(lo >= 1000 ? `${(lo / 1000).toFixed(1)}k` : String(lo), x, H - 7);
        }
      });
      return "diff";
    }

    const rawEntries = Object.entries(rawSpecMap || {});
    if (!rawEntries.length) {
      ctx.fillStyle = "#8b9bb6";
      ctx.font = "13px monospace";
      ctx.fillText("No spectral data available.", padL, H / 2);
      return "empty";
    }

    [-30, -20, -10, 0].forEach((db) => {
      const norm = (db + 36) / 36;
      const y = padT + (1 - norm) * plotH;
      ctx.strokeStyle = "#182133";
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
      ctx.fillStyle = "#8b9bb6";
      ctx.font = "10px monospace";
      ctx.fillText(`${db}dB`, 4, y + 3);
    });

    const bw = plotW / rawEntries.length;
    rawEntries.forEach(([band, val], i) => {
      const norm = Math.max(0.03, Math.min(1, (val + 36) / 36));
      const bh = norm * plotH;
      const x = padL + i * bw + 3;
      const y = padT + plotH - bh;
      const lo = parseInt(band.split("-")[0], 10);
      ctx.fillStyle = lo < 150 ? "#a855f7" : (lo < 450 ? "#f59e0b" : (lo < 1800 ? "#38bdf8" : "#10b981"));
      ctx.fillRect(x, y, Math.max(8, bw - 6), bh);
      if (i % 2 === 0 || i === rawEntries.length - 1) {
        ctx.fillStyle = "#8b9bb6";
        ctx.font = "10px monospace";
        ctx.fillText(lo >= 1000 ? `${(lo / 1000).toFixed(1)}k` : String(lo), x, H - 7);
      }
    });
    return "profile";
  }

  // ---------------- TAB 1: QUICK MASTER & RELEASE CHECK (PROGRESSIVE ~7s CORE + LIVE CODECS) ----------------
  function renderQuickReport(d, { isPartial = false, elapsed_s = null } = {}) {
    if (d.bpm_confident) syncGridBpm(d.bpm);
    $("#quick-results").classList.remove("hidden");

    const rel = d.release_qc || {};
    const ebu = d.master_ebur128 || {};
    const sn = rel.streaming_normalization || {};
    const c = rel.codec_roundtrip_tp_dbtp || {};
    const sub = rel.sub_stereo_20_100 || rel.sub_stereo_20_150 || {};
    const tel = d.drop_telemetry || {};
    const targetName = d.profile === "distrokid" ? "Streaming Guidelines" : "Club / DJ WAV Guidelines";
    const pendingCodecs = Boolean(isPartial || rel.codecs_pending);

    const bpmPill = d.bpm_confident
      ? `<span class="badge info">${d.bpm} BPM${d.bpm_detected ? " (auto)" : ""}</span>`
      : `<span class="badge muted" title="Non-4/4 or downtempo groove detected">~${d.bpm} BPM (non-4/4)</span>`;

    let bannerCls = rel.passed ? "pass" : "fail";
    let bannerTitle = rel.passed ? `✓ Meets ${targetName}` : `✕ Needs Attention Before Release`;
    let bannerSub = rel.passed
      ? (rel.codecs_checked
          ? "True Peak headroom, digital clipping, 20–100 Hz mono sub, ending fade, and real AAC/Vorbis/Opus round-trips all passed."
          : `True Peak headroom, digital clipping, and 20–100 Hz mono sub checks passed for ${targetName}.`)
      : "Review the ranked engineering findings below before releasing or playing out.";
    let bannerBadge = badge(rel.passed ? "pass" : "fail", rel.passed ? "PASS" : "FIX NEEDED");

    if (pendingCodecs) {
      const coreOk = rel.core_passed !== false;
      bannerCls = coreOk ? "info" : "fail";
      bannerTitle = coreOk
        ? `✓ Core Telemetry Ready (${elapsed_s ?? ""}s) — Testing Streaming Codecs...`
        : `✕ Core Checks Flagged (${elapsed_s ?? ""}s) — Finishing Codec Checks...`;
      bannerSub = "Loudness, True Peak, 20–100 Hz mono sub, and tonal profile are ready now. AAC 256k, Ogg Vorbis 160k, and Opus 160k rows are filling in live below.";
      bannerBadge = badge("info", "TESTING CODECS");
    }

    $("#quick-banner").innerHTML = `
      <div class="verdict-banner ${bannerCls}">
        <div>
          <div class="verdict-title">${bannerTitle}</div>
          <div class="hint" style="margin-top:2px">${esc(bannerSub)}</div>
        </div>
        <div class="verdict-meta">
          ${bannerBadge}
          ${bpmPill}
          <span class="badge muted">${rel.duration_s}s</span>
        </div>
      </div>
    `;

    const tier = rel.sub_mono_tier || "clean";
    const subBadgeType = tier === "fail" ? "fail" : (tier === "warn" ? "info" : "pass");
    const subLabel = tier === "no_sub"
      ? "Minimal Sub (Safe)"
      : (tier === "clean" ? "Tight Mono Lock" : (tier === "warn" ? "Safe (Mild Warmth)" : "Mono Collapse Risk"));

    const fmtTp = (v, isPending) => (v != null ? `${v >= 0 ? "+" : ""}${v}` : (isPending ? "…" : "-"));
    let codecSummary = "";
    if (d.profile === "club") {
      codecSummary = "Lossless Club WAV (no lossy encode)";
    } else if (pendingCodecs || rel.codecs_checked) {
      const gateById = Object.fromEntries((rel.gate_details || []).map((g) => [g.id, g]));
      const aacP = gateById.aac_256k_no_clip?.status === "pending";
      const vorP = gateById.vorbis_160k_no_clip?.status === "pending";
      const opuP = gateById.opus_160k_no_clip?.status === "pending";
      codecSummary = `AAC ${fmtTp(c.aac_256k, aacP)} · Vorbis ${fmtTp(c.vorbis_160k, vorP)} · Opus ${fmtTp(c.opus_160k, opuP)} dBTP`;
    } else {
      codecSummary = "Lossy codec checks skipped";
    }

    $("#quick-kpis").innerHTML = `
      <div class="kpi">
        <div class="k-label">Loudness &amp; Streaming ${tip("Integrated LUFS measures perceived loudness. Streaming apps normalize playback volume automatically.")}</div>
        <div class="k-val">${ebu.lufs != null ? ebu.lufs.toFixed(1) + " LUFS" : "-"}</div>
        <div class="k-sub">Spotify ${sn.spotify_gain_db != null ? (sn.spotify_gain_db >= 0 ? "+" : "") + sn.spotify_gain_db + " dB" : "-"} · Apple ${sn.apple_music_gain_db != null ? (sn.apple_music_gain_db >= 0 ? "+" : "") + sn.apple_music_gain_db + " dB" : "-"}</div>
      </div>
      <div class="kpi">
        <div class="k-label">True Peak &amp; Lossy Codecs ${tip("True Peak catches hidden inter-sample spikes that overshoot 0 dBTP during AAC, Ogg Vorbis, and Opus encoding.")}</div>
        <div class="k-val">${ebu.true_peak_db != null ? (ebu.true_peak_db >= 0 ? "+" : "") + ebu.true_peak_db.toFixed(2) + " dBTP" : "-"}</div>
        <div class="k-sub">${esc(codecSummary)}</div>
      </div>
      <div class="kpi">
        <div class="k-label">Sub-Bass Mono (20–100 Hz) ${tip("Checks real mono-sum energy loss in 20–100 Hz (fails only if mono loss exceeds 1.0 dB or phase correlation goes negative).")}</div>
        <div class="k-val">${badge(subBadgeType, subLabel)}</div>
        <div class="k-sub">Mono loss ${sub.mono_loss_db != null ? sub.mono_loss_db + " dB" : "-"} · Side/Mid ${sub.side_to_mid_db != null ? sub.side_to_mid_db + " dB" : "-"} <span class="tech-only">· corr ${sub.corr ?? "-"}</span></div>
      </div>
      <div class="kpi">
        <div class="k-label">Punch &amp; Low Weight ${tip("PLR = Peak-to-Loudness Ratio (headroom/dynamics). Sub share = energy in 20–150 Hz.")}</div>
        <div class="k-val">PLR ${ebu.plr_db != null ? ebu.plr_db.toFixed(1) + " dB" : "-"}</div>
        <div class="k-sub">Sub share ${tel.low_pct_st ?? "-"}% · Dynamic range ${ebu.lra ?? "-"} LU</div>
      </div>
    `;

    renderPrescriptions($("#quick-rx"), d.prescriptions);

    const gRows = (rel.gate_details || []).map((g) => {
      let cellBadge;
      if (g.status === "pending") {
        cellBadge = badge("info", "TESTING…");
      } else if (!g.applicable || g.status === "info") {
        cellBadge = badge("muted", "INFO");
      } else {
        cellBadge = badge(g.passed ? "pass" : "fail", g.passed ? "PASS" : "FAIL");
      }
      return `
        <tr>
          <td><strong>${esc(g.label)}</strong><div class="hint" style="margin-top:2px">${esc(g.detail)}</div></td>
          <td class="num">${cellBadge}</td>
        </tr>
      `;
    }).join("");
    $("#quick-gates").innerHTML = `
      <h3>Engineering Readiness Checklist</h3>
      <table><tbody>${gRows}</tbody></table>
      <div class="pill-row">
        <div class="metric-pill"><span>Spotify Norm (-14)</span><strong>${sn.spotify_gain_db != null ? (sn.spotify_gain_db >= 0 ? "+" : "") + sn.spotify_gain_db + " dB" : "-"}</strong></div>
        <div class="metric-pill"><span>Apple Music Norm (-16)</span><strong>${sn.apple_music_gain_db != null ? (sn.apple_music_gain_db >= 0 ? "+" : "") + sn.apple_music_gain_db + " dB" : "-"}</strong></div>
        <div class="metric-pill"><span>YouTube Norm (-14 cap)</span><strong>${sn.youtube_gain_db != null ? (sn.youtube_gain_db >= 0 ? "+" : "") + sn.youtube_gain_db + " dB" : "-"}</strong></div>
      </div>
    `;

    const rc = d.ref_comparison || {};
    const mode = drawSpectrumOrDiff("#quick-spec-canvas", rc.spec_16band_diff_db, tel.spec_16band);
    if (mode === "diff") {
      $("#quick-spec-title").textContent = `16-Band Diff vs. Your ${rc.n_refs} Reference(s)`;
      $("#quick-spec-badge").textContent = `RMS err ${rc.spec_rms_err_db} dB`;
      const poolHint = rc.n_refs < 3 ? " (Add 3+ refs for prescriptive EQ advice.)" : "";
      $("#quick-spec-note").textContent = `Green = within ±2 dB of your refs (${(rc.ref_names || []).join(", ")}). Red above line = louder than refs; red below = thinner.${poolHint}`;
    } else {
      $("#quick-spec-title").textContent = "16-Band Tonal Profile (Your Track)";
      $("#quick-spec-badge").textContent = "Pure Measurement";
      $("#quick-spec-note").textContent = "Showing your drop's measured energy profile across 25 Hz – 14 kHz. Drop 1+ of your own reference tracks above to switch to Red/Green Reference Diff bars.";
    }

    $("#quick-zones").innerHTML = (d.tonal_zones || []).map((z) => `
      <div class="metric-pill"><span>${esc(z.zone)} (${esc(z.range)})</span><strong>${z.level_db} dB</strong></div>
    `).join("");
  }

  $("#quick-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const form = e.target;
    const fd = new FormData(form);
    appendDropzoneFiles(fd, "quick-master", "master_file");
    appendDropzoneFiles(fd, "quick-refs", "ref_files");

    let coreReadyTime = null;
    const job = await runTrackedJob({
      endpoint: "/api/quick",
      formData: fd,
      submitBtn: form.querySelector('button[type="submit"]'),
      statusEl: $("#quick-status"),
      progressEl: $("#quick-progress"),
      resultsEl: $("#quick-results"),
      busyLabel: "Analyzing Master...",
      onPartial: (partialData, elapsedNow) => {
        if (coreReadyTime == null) coreReadyTime = elapsedNow;
        $("#quick-status").textContent = `Core ready in ${coreReadyTime}s — streaming codec checks running...`;
        renderQuickReport(partialData, { isPartial: true, elapsed_s: coreReadyTime });
      },
    });
    if (!job) return;
    job.hideProgress();
    const coreTxt = coreReadyTime ? ` (core in ${coreReadyTime}s)` : "";
    $("#quick-status").textContent = `Done in ${job.elapsed_s}s${coreTxt}.`;
    renderQuickReport(job.data, { isPartial: false, elapsed_s: job.elapsed_s });
  });

  // ---------------- TAB 2: CLICK-FREE BLIND A/B LISTENING ROOM ----------------
  let abSession = null;
  let abVerdicts = {};
  let abRaf = null;

  function tickAbClock() {
    if (!abDeck.isPlaying()) return;
    const { cur, dur } = abDeck.position();
    $("#ab-clock").textContent = `${String(Math.floor(cur / 60)).padStart(2, "0")}:${(cur % 60).toFixed(1).padStart(4, "0")}`;
    $("#ab-progress").style.width = `${(cur / Math.max(dur, 0.01)) * 100}%`;
    abRaf = requestAnimationFrame(tickAbClock);
  }

  function updateAbUi() {
    const active = abDeck.activeKey();
    const playing = abDeck.isPlaying();
    const playBtn = $("#ab-play");
    if (playBtn) playBtn.textContent = playing ? "❚❚ Pause" : "▶ Play";
    document.querySelectorAll(".slot-card").forEach((c) => {
      c.classList.toggle("playing", c.dataset.slot === active && playing);
    });
  }

  function playAbSlot(slot) {
    if (!abDeck.hasBuffer(slot)) return;
    abDeck.play(slot, true);
    updateAbUi();
    if (abRaf) cancelAnimationFrame(abRaf);
    tickAbClock();
  }

  function toggleAbPlay() {
    if (!abSession || !abSession.slots.length) return;
    if (abDeck.isPlaying()) {
      abDeck.pause();
      if (abRaf) cancelAnimationFrame(abRaf);
      updateAbUi();
    } else {
      playAbSlot(abDeck.activeKey() || abSession.slots[0].slot);
    }
  }

  $("#ab-play").addEventListener("click", toggleAbPlay);
  $("#ab-stop").addEventListener("click", () => {
    abDeck.stop();
    if (abRaf) cancelAnimationFrame(abRaf);
    $("#ab-clock").textContent = "00:00.0";
    $("#ab-progress").style.width = "0%";
    updateAbUi();
  });

  $("#ab-progress-wrap").addEventListener("click", (e) => {
    if (!abSession) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
    abDeck.seek(frac);
    const { cur, dur } = abDeck.position();
    $("#ab-clock").textContent = `${String(Math.floor(cur / 60)).padStart(2, "0")}:${(cur % 60).toFixed(1).padStart(4, "0")}`;
    $("#ab-progress").style.width = `${(cur / Math.max(dur, 0.01)) * 100}%`;
  });

  $("#ab-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const form = e.target;
    abDeck.stop();
    abSession = null;
    abVerdicts = {};
    $("#ab-revealed").classList.add("hidden");

    const fd = new FormData(form);
    appendDropzoneFiles(fd, "ab-tracks", "files");
    const job = await runTrackedJob({
      endpoint: "/api/ab/create",
      formData: fd,
      submitBtn: form.querySelector('button[type="submit"]'),
      statusEl: $("#ab-status"),
      progressEl: $("#ab-progress-job"),
      resultsEl: $("#ab-room"),
      busyLabel: "Building Blind Pack...",
    });
    if (!job) return;

    const data = job.data;
    try {
      // Keep progress bar open while decoding WAV buffers (zero dead clicks!)
      job.setBar(96, `Decoding ${data.slots.length} audio clips for click-free switching...`);
      const urlMap = {};
      data.slots.forEach((s) => {
        urlMap[s.slot] = s.audio_url;
        abVerdicts[s.slot] = { verdict: "", notes: "" };
      });
      await abDeck.loadUrls(urlMap);
      job.hideProgress();
    } catch (err) {
      job.hideProgress();
      $("#ab-status").classList.add("err");
      $("#ab-status").textContent = `Audio decode failed: ${err.message}`;
      return;
    }

    abSession = data;
    const trimNote = data.headroom_trim_db && data.headroom_trim_db < 0 ? ` (headroom-safe ${data.target_lufs} LUFS)` : ` @ ${data.target_lufs} LUFS`;
    const modeLbl = (data.mode === "linear115" ? "Fair Volume Match" : "Club Loudness Check") + trimNote;
    $("#ab-mode-badge").textContent = modeLbl;
    $("#ab-room").classList.remove("hidden");
    $("#ab-status").textContent = `Ready in ${job.elapsed_s}s (${data.slots.length} anonymous slots). Press Space or keys 1–${Math.min(9, data.slots.length)}.`;

    $("#ab-slots").innerHTML = data.slots.map((s, idx) => `
      <div class="slot-card" data-slot="${esc(s.slot)}">
        <div class="slot-top">
          <span class="slot-letter">Slot ${esc(s.slot)} ${idx < 9 ? `<span class="hint">[Key ${idx + 1}]</span>` : ""}</span>
          <button type="button" class="btn secondary sm btn-listen" data-slot="${esc(s.slot)}">Listen</button>
        </div>
        <div class="hint mono">${s.dur_s}s <span class="tech-only">· peak ${s.peak_dbfs} dBFS</span></div>
        <div class="verdict-row">
          <button type="button" class="vbtn" data-slot="${esc(s.slot)}" data-v="pass">PASS</button>
          <button type="button" class="vbtn" data-slot="${esc(s.slot)}" data-v="veto">VETO</button>
        </div>
        <input type="text" class="vnote" data-slot="${esc(s.slot)}" placeholder="Blind ear notes (e.g. punchier kick, muddy mids)..." />
      </div>
    `).join("");

    document.querySelectorAll(".btn-listen").forEach((b) => {
      b.addEventListener("click", () => playAbSlot(b.dataset.slot));
    });
    document.querySelectorAll(".vbtn").forEach((b) => {
      b.addEventListener("click", () => {
        const sl = b.dataset.slot, v = b.dataset.v;
        abVerdicts[sl].verdict = abVerdicts[sl].verdict === v ? "" : v;
        document.querySelectorAll(`.vbtn[data-slot="${sl}"]`).forEach((x) => {
          x.classList.remove("sel-pass", "sel-veto");
          if (x.dataset.v === abVerdicts[sl].verdict) x.classList.add(v === "pass" ? "sel-pass" : "sel-veto");
        });
      });
    });
    document.querySelectorAll(".vnote").forEach((inp) => {
      inp.addEventListener("input", () => { abVerdicts[inp.dataset.slot].notes = inp.value; });
    });
  });

  $("#ab-reveal").addEventListener("click", async () => {
    if (!abSession) return;
    try {
      const resp = await fetch(`/api/ab/${abSession.session_id}/reveal`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ verdicts: abVerdicts }),
      });
      const d = await resp.json();
      if (!resp.ok) throw new Error(d.detail || "Reveal failed");

      const rows = (d.revealed || []).map((r) => `
        <tr>
          <td class="mono"><strong>${esc(r.slot)}</strong></td>
          <td>${r.verdict ? badge(r.verdict) : "-"}</td>
          <td><strong>${esc(r.source_label)}</strong> <span class="hint">(${r.bpm} BPM)</span></td>
          <td class="num">${r.lufs_in} LUFS</td>
          <td class="num">${r.gain_db >= 0 ? "+" : ""}${r.gain_db} dB</td>
          <td>${esc(r.notes)}</td>
        </tr>
      `).join("");

      let dnaHtml = "";
      const dna = d.acoustic_dna_diff || {};
      if (dna.plain_deltas && dna.plain_deltas.length) {
        const drows = dna.plain_deltas.map((p) => `
          <tr>
            <td><strong>${esc(p.label)}</strong> <span class="tech-only hint mono">(${esc(p.key)})</span></td>
            <td class="num">${p.liked_median} ${esc(p.unit)}</td>
            <td class="num">${p.vetoed_median} ${esc(p.unit)}</td>
            <td class="num"><strong>${p.liked_minus_vetoed >= 0 ? "+" : ""}${p.liked_minus_vetoed} ${esc(p.unit)}</strong></td>
          </tr>
        `).join("");
        dnaHtml = `
          <h3 style="margin-top:18px">What Your Ears Preferred Blind (${dna.n_liked} Passed vs ${dna.n_vetoed} Vetoed)</h3>
          <table><thead><tr><th>Sound Trait</th><th class="num">Liked Median</th><th class="num">Vetoed Median</th><th class="num">Difference</th></tr></thead><tbody>${drows}</tbody></table>
        `;
      }
      const el = $("#ab-revealed");
      el.classList.remove("hidden");
      el.innerHTML = `
        <h3>Spoiler Key Revealed</h3>
        <table><thead><tr><th>Slot</th><th>Your Vote</th><th>Track</th><th class="num">Original Loudness</th><th class="num">Matched Gain</th><th>Your Notes</th></tr></thead><tbody>${rows}</tbody></table>
        ${dnaHtml}
      `;
    } catch (err) {
      $("#ab-status").classList.add("err");
      $("#ab-status").textContent = `Reveal error: ${err.message}`;
    }
  });

  // ---------------- TAB 3: KICK & BASS PHASE MICROSCOPE + LIVE AUDITION ----------------
  let lastWf = null;
  let kbPreviewReady = false;
  const KB_KEY_MAP = { "1": "original", "2": "fixed", "3": "kick", "4": "bass" };

  function drawWaveform(wf) {
    if (!wf) return;
    const { ctx, W, H } = prepareRetinaCanvas("#kb-waveform", 290);
    const padB = 26, plotH = H - padB;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#080b11";
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = "#1a2335";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, plotH / 2); ctx.lineTo(W, plotH / 2); ctx.stroke();

    const beatMs = Math.max(wf.beat_ms || 422, 1);
    const stepMs = beatMs > 500 ? 100 : 50;
    for (let ms = 0; ms <= beatMs; ms += stepMs) {
      const x = (ms / beatMs) * W;
      ctx.strokeStyle = "#141c2b";
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, plotH); ctx.stroke();
      ctx.fillStyle = "#8b9bb6";
      ctx.font = "11px monospace";
      ctx.fillText(`${ms} ms`, Math.min(W - 46, x + 3), H - 8);
    }

    const bx = (wf.boundary_ms / beatMs) * W;
    ctx.save();
    ctx.strokeStyle = "#f59e0b";
    ctx.setLineDash([6, 4]);
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(bx, 0); ctx.lineTo(bx, plotH); ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#f59e0b";
    ctx.font = "12px monospace";
    ctx.fillText(`Handoff @ ${wf.boundary_ms} ms`, Math.min(W - 160, bx + 8), 18);

    const drawLine = (arr, color, width) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = (i / Math.max(arr.length - 1, 1)) * W;
        const y = plotH / 2 - arr[i] * (plotH * 0.43);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };
    if ($("#wf-kick").checked) drawLine(wf.kick, "#38bdf8", 2.1);
    if ($("#wf-bass").checked) drawLine(wf.bass, "#a855f7", 2.1);
    if ($("#wf-sum").checked) drawLine(wf.sum, "#f8fafc", 1.7);
  }
  ["#wf-kick", "#wf-bass", "#wf-sum"].forEach((id) => $(id).addEventListener("change", () => drawWaveform(lastWf)));

  function updateKbAuditionButtons() {
    const active = kbDeck.isPlaying() ? kbDeck.activeKey() : null;
    document.querySelectorAll(".aud-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.kbTrack === active);
      b.disabled = !kbPreviewReady;
    });
  }
  document.querySelectorAll(".aud-btn").forEach((b) => {
    b.addEventListener("click", () => {
      if (!kbPreviewReady) return;
      kbDeck.play(b.dataset.kbTrack, true);
      updateKbAuditionButtons();
    });
  });
  $("#kb-aud-stop").addEventListener("click", () => {
    kbDeck.stop();
    updateKbAuditionButtons();
  });

  // Unified keyboard shortcuts for Tab 2 (Blind A/B) and Tab 3 (Live K+B Audition)
  window.addEventListener("keydown", (e) => {
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
    if ($("#tab-ab").classList.contains("active") && abSession) {
      if (e.code === "Space") { e.preventDefault(); toggleAbPlay(); }
      const num = parseInt(e.key, 10);
      if (num >= 1 && num <= Math.min(9, abSession.slots.length)) {
        playAbSlot(abSession.slots[num - 1].slot);
      }
    } else if ($("#tab-kb").classList.contains("active") && kbPreviewReady) {
      if (e.code === "Space") {
        e.preventDefault();
        if (kbDeck.isPlaying()) kbDeck.pause();
        else kbDeck.play(kbDeck.activeKey() || "original", true);
        updateKbAuditionButtons();
      } else if (KB_KEY_MAP[e.key]) {
        kbDeck.play(KB_KEY_MAP[e.key], true);
        updateKbAuditionButtons();
      }
    }
  });

  $("#kb-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const form = e.target;
    kbDeck.stop();
    kbPreviewReady = false;
    updateKbAuditionButtons();

    const fd = new FormData(form);
    appendDropzoneFiles(fd, "kb-kick", "kick_file");
    appendDropzoneFiles(fd, "kb-bass", "bass_file");

    const job = await runTrackedJob({
      endpoint: "/api/kb",
      formData: fd,
      submitBtn: form.querySelector('button[type="submit"]'),
      statusEl: $("#kb-status"),
      progressEl: $("#kb-progress"),
      resultsEl: $("#kb-results"),
      busyLabel: "Analyzing K+B...",
    });
    if (!job) return;
    const data = job.data;

    if (data.preview && data.preview.tracks) {
      try {
        job.setBar(96, "Decoding live Original vs. Phase-Fixed audio loop...");
        await kbDeck.loadUrls(data.preview.tracks);
        kbPreviewReady = true;
      } catch (_) {
        kbPreviewReady = false;
      }
    }
    job.hideProgress();
    const kbBpmTxt = data.bpm_confident === false ? `~${data.bpm} BPM low conf` : `${data.bpm} BPM${data.bpm_detected ? " auto" : ""}`;
    $("#kb-status").textContent = `Done in ${job.elapsed_s}s (${kbBpmTxt}).`;
    if (data.bpm_confident !== false) syncGridBpm(data.bpm);
    $("#kb-results").classList.remove("hidden");

    const ph = data.phase;
    const sub = ph.sub_stereo || {};
    const nudgeDir = ph.fix_nudge_ms >= 0 ? `Delay bass +${ph.fix_nudge_ms} ms` : `Shift bass earlier ${ph.fix_nudge_ms} ms`;
    const subMonoGood = sub.side_to_mid_db == null || sub.side_to_mid_db <= -40;
    const keyTag = ph.key_detected ? " auto" : "";

    $("#kb-kpis").innerHTML = `
      <div class="kpi">
        <div class="k-label">Handoff Verdict ${tip("Checks whether kick tail and bass push together or cancel out at the transition.")}</div>
        <div class="k-val">${badge(ph.status)}</div>
        <div class="k-sub">Root ${esc(ph.primary_note)} (${ph.primary_f0_hz} Hz${keyTag}) · ${esc(kbBpmTxt)} · ${ph.beats_analyzed} beats</div>
      </div>
      <div class="kpi">
        <div class="k-label">Phase &amp; Bass Gain ${tip("0° = perfect lock; ±180° = full cancellation. Positive dB means kick + bass reinforce each other.")}</div>
        <div class="k-val">${ph.handoff_phase_signed_deg >= 0 ? "+" : ""}${ph.handoff_phase_signed_deg}°</div>
        <div class="k-sub">Transition gain: <strong>${ph.handoff_cancel_80ms_db >= 0 ? "+" : ""}${ph.handoff_cancel_80ms_db} dB</strong></div>
      </div>
      <div class="kpi">
        <div class="k-label">Exact DAW Fix ${tip("Apply Track Delay in your DAW by this exact millisecond value, or adjust synth Phase knob and verify by ear.")}</div>
        <div class="k-val">${ph.fix_nudge_ms >= 0 ? "+" : ""}${ph.fix_nudge_ms} ms</div>
        <div class="k-sub">${esc(nudgeDir)} <span class="tech-only">(or ${ph.fix_shift_deg >= 0 ? "+" : ""}${ph.fix_shift_deg}°)</span></div>
      </div>
      <div class="kpi">
        <div class="k-label">Sub-Bass Mono Lock ${tip("Isolated Kick+Bass stems below 150 Hz should stay strictly mono for club systems.")}</div>
        <div class="k-val">${badge(subMonoGood ? "pass" : (sub.side_to_mid_db <= -30 ? "warn" : "fail"), subMonoGood ? "Mono Locked" : "Check Width")}</div>
        <div class="k-sub">Side/Mid ${sub.side_to_mid_db ?? "-"} dB <span class="tech-only">· corr ${sub.corr ?? "-"}</span></div>
      </div>
    `;

    lastWf = data.waveform;
    drawWaveform(lastWf);

    if (kbPreviewReady) {
      $("#kb-aud-fixed").textContent = `[2] ▶ Phase-Fixed (${ph.fix_nudge_ms >= 0 ? "+" : ""}${ph.fix_nudge_ms} ms)`;
      $("#kb-audition").classList.remove("hidden");
      updateKbAuditionButtons();
    } else {
      $("#kb-audition").classList.add("hidden");
    }

    const mn = ph.per_note_phase_deg || {};
    const keys = Object.keys(mn);
    if (keys.length > 1) {
      const rows = keys.map((k) => `<tr><td class="mono">${esc(k)}</td><td class="num">${mn[k].beats}</td><td class="num">${mn[k].phase_signed_deg >= 0 ? "+" : ""}${mn[k].phase_signed_deg}°</td><td class="num">${mn[k].cancel_80ms_db >= 0 ? "+" : ""}${mn[k].cancel_80ms_db} dB</td></tr>`).join("");
      $("#kb-multinote").innerHTML = `<h3>Multi-Note Bassline Breakdown</h3><table><thead><tr><th>Bass Note</th><th class="num">Beats</th><th class="num">Phase Offset</th><th class="num">80ms Sum Gain</th></tr></thead><tbody>${rows}</tbody></table>`;
      $("#kb-multinote").classList.remove("hidden");
    } else {
      $("#kb-multinote").classList.add("hidden");
    }
    renderPrescriptions($("#kb-rx"), data.prescriptions);
  });

  // ---------------- TAB 4: DEEP STEM AUDIT & PERSISTENT BOUNCE HISTORY ----------------
  const VALID_ROLES = ["kick", "bass", "tops", "leads", "vocals", "tails", "fx", "other"];

  function drawGrooveHeatmap(env5) {
    const { ctx, W, H } = prepareRetinaCanvas("#audit-groove-canvas", 220);
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#080b11";
    ctx.fillRect(0, 0, W, H);
    const bands = Object.entries(env5 || {}).reverse();
    if (!bands.length) return;
    const leftPad = 100, topPad = 24;
    const cw = (W - leftPad - 12) / 16;
    const ch = (H - topPad - 16) / bands.length;

    for (let s = 0; s < 16; s++) {
      ctx.fillStyle = s % 4 === 0 ? "#38bdf8" : "#8b9bb6";
      ctx.font = "11px monospace";
      ctx.fillText(`S${s}`, leftPad + s * cw + 12, 16);
    }
    bands.forEach(([band, slots], r) => {
      ctx.fillStyle = "#eaf0f9";
      ctx.font = "11px monospace";
      ctx.fillText(`${band} Hz`, 8, topPad + r * ch + ch * 0.6);
      slots.forEach((db, c) => {
        const norm = Math.max(0, Math.min(1, (db + 45) / 45));
        const hue = 210 - norm * 165;
        const light = 12 + norm * 46;
        ctx.fillStyle = `hsl(${hue}, 82%, ${light}%)`;
        ctx.fillRect(leftPad + c * cw + 1, topPad + r * ch + 2, cw - 3, ch - 4);
        ctx.fillStyle = norm > 0.55 ? "#06080c" : "#cbd5e1";
        ctx.font = "10px monospace";
        ctx.fillText(db.toFixed(0), leftPad + c * cw + 6, topPad + r * ch + ch * 0.62);
      });
    });
  }

  function renderAuditReport(data) {
    $("#audit-results").classList.remove("hidden");
    const ebu = data.master_ebur128;
    const gr = data.limiter_gr;
    const ph = data.phase;
    const stems = data.stems;
    const kpis = [];
    if (ebu) {
      kpis.push(`<div class="kpi"><div class="k-label">Master Loudness</div><div class="k-val">${ebu.lufs != null ? ebu.lufs.toFixed(1) + " LUFS" : "-"}</div><div class="k-sub">TP ${ebu.true_peak_db != null ? (ebu.true_peak_db >= 0 ? "+" : "") + ebu.true_peak_db + " dBTP" : "-"} · LRA ${ebu.lra ?? "-"} LU</div></div>`);
    }
    if (gr) {
      const approx = gr.source === "stem_sum_approx";
      kpis.push(`<div class="kpi"><div class="k-label">${approx ? "Master Bus Dynamics (Approx.)" : "Exact Limiter GR"} ${tip(approx ? "Approximate: measured from Stem Sum -> Master (includes master-bus EQ/compression + limiter because no separate premaster was supplied)." : "Exact: measured from explicit Premaster -> Master.")}</div><div class="k-val">${gr.peak_gr_db.toFixed(2)} dB peak</div><div class="k-sub">RMS ${gr.rms_gr_db} dB${approx ? " · Approx. Stems→Master" : " · Premaster→Master"} <span class="tech-only">· lag ${gr.lag_samples} smp</span></div></div>`);
    }
    if (ph) {
      kpis.push(`<div class="kpi"><div class="k-label">Kick + Bass Handoff (${esc(ph.bass_style || "rolling_16th")})</div><div class="k-val">${ph.handoff_phase_signed_deg >= 0 ? "+" : ""}${ph.handoff_phase_signed_deg}° ${badge(ph.status)}</div><div class="k-sub">80ms gain ${ph.handoff_cancel_80ms_db >= 0 ? "+" : ""}${ph.handoff_cancel_80ms_db} dB · fix ${ph.fix_nudge_ms >= 0 ? "+" : ""}${ph.fix_nudge_ms} ms</div></div>`);
    }
    if (stems) {
      const leakVal = stems.all_music_sub_leak_db;
      const leakStatus = leakVal == null ? "info" : (leakVal <= -45 ? "pass" : (leakVal <= -35 ? "warn" : "fail"));
      kpis.push(`<div class="kpi"><div class="k-label">Non-Bass Sub Rumble ${tip("Combined 20–150 Hz energy leaking from non-kick/non-bass stems. Target <= -45 dB.")}</div><div class="k-val">${leakVal != null ? leakVal + " dB" : "-"} ${badge(leakStatus, leakStatus === "pass" ? "CLEAN" : (leakStatus === "warn" ? "MILD" : "MUDDY"))}</div><div class="k-sub">${stems.n_stems} stems · Seams flagged: ${(data.seams || {}).n_flagged ?? 0}</div></div>`);
    } else {
      kpis.push(`<div class="kpi"><div class="k-label">Transitions &amp; Seams</div><div class="k-val">${(data.seams || {}).n_flagged ?? 0} flagged</div><div class="k-sub">Drop stems above to unlock Per-Stem Sub Leak &amp; Peak Blame</div></div>`);
    }
    $("#audit-kpis").innerHTML = kpis.join("");

    renderPrescriptions($("#audit-rx"), data.prescriptions);

    if (stems && stems.stems && stems.stems.length) {
      const srows = stems.stems.map((r) => {
        const roleOpts = VALID_ROLES.map((rl) => `<option value="${rl}"${rl === r.role ? " selected" : ""}>${rl}</option>`).join("");
        const leakBadge = r.sub_leak_db == null ? "-" : (r.sub_leak_db <= -45 ? badge("pass", `${r.sub_leak_db} dB`) : (r.sub_leak_db <= -35 ? badge("warn", `${r.sub_leak_db} dB`) : badge("fail", `${r.sub_leak_db} dB`)));
        return `
          <tr>
            <td class="mono">${esc(r.name)}</td>
            <td><select class="role-sel" data-stem="${esc(r.name)}">${roleOpts}</select></td>
            <td class="num">${r.peak_dbfs} dB</td>
            <td class="num">${r.clipped_samples > 0 ? badge("fail", String(r.clipped_samples)) : "0"}</td>
            <td class="num">${leakBadge}</td>
          </tr>
        `;
      }).join("");
      $("#audit-stems").innerHTML = `
        <div class="card-head">
          <h3>Per-Stem Health &amp; Editable Roles</h3>
          <button id="btn-rerun-roles" type="button" class="btn primary sm hidden">Re-run with Updated Roles</button>
        </div>
        <table><thead><tr><th>Stem</th><th>Role</th><th class="num">Peak</th><th class="num">Clips</th><th class="num">Sub Rumble</th></tr></thead><tbody>${srows}</tbody></table>
        <p class="hint">Wrong role guess (e.g. an 808 or synth)? Change any dropdown and click Re-run.</p>
      `;
      document.querySelectorAll(".role-sel").forEach((sel) => {
        sel.addEventListener("change", () => {
          currentRoleOverrides[sel.dataset.stem] = sel.value;
          $("#btn-rerun-roles").classList.remove("hidden");
        });
      });
      $("#btn-rerun-roles").addEventListener("click", () => {
        $("#audit-form").scrollIntoView({ behavior: "smooth", block: "start" });
        runAuditSubmit(null);
      });

      const pb0 = (stems.peak_blame || [])[0];
      if (pb0) {
        const bars = Object.entries(pb0.shares_pct).slice(0, 5).map(([k, v]) => `
          <div class="blame-row">
            <span class="blame-name" title="${esc(k)}">${esc(k)}</span>
            <div class="blame-track"><div class="blame-fill" style="width:${Math.max(2, Math.min(100, v))}%"></div></div>
            <span class="blame-pct">${v}%</span>
          </div>
        `).join("");
        const loc = pb0.bar ? `Bar ${pb0.bar}` : `${pb0.time_s}s`;
        $("#audit-peak-blame").innerHTML = `<h3 style="margin-bottom:6px">Worst Peak Blame (${esc(loc)} · ${pb0.peak_dbfs} dBFS)</h3>${bars}`;
      } else {
        $("#audit-peak-blame").innerHTML = "";
      }
    } else {
      $("#audit-stems").innerHTML = `<h3>Per-Stem Health</h3><p class="hint">No stems dropped — running master-only audit. Drop exported stems above for sub-rumble &amp; Peak Blame attribution.</p>`;
      $("#audit-peak-blame").innerHTML = "";
    }

    const rc = data.ref_comparison || {};
    const specMode = drawSpectrumOrDiff("#audit-spec-canvas", rc.spec_16band_diff_db, (data.drop_telemetry || {}).spec_16band);
    if (specMode === "diff") {
      $("#audit-spec-title").textContent = `16-Band Diff vs. ${rc.n_refs} Ref(s)`;
      $("#audit-spec-badge").textContent = `RMS err ${rc.spec_rms_err_db} dB`;
      $("#audit-spec-note").textContent = `Compared against: ${(rc.ref_names || []).join(", ")}`;
    } else {
      $("#audit-spec-title").textContent = "16-Band Tonal Profile";
      $("#audit-spec-badge").textContent = "Pure Measurement";
      $("#audit-spec-note").textContent = "Drop 1+ reference tracks above to compare against your own reference pool.";
    }
    drawGrooveHeatmap((data.drop_telemetry || {}).env5_16slot);
  }

  async function refreshSnapshots() {
    try {
      const resp = await fetch("/api/snapshots");
      if (!resp.ok) return;
      const list = await resp.json();
      if (!list.length) {
        $("#diff-box").classList.add("hidden");
        return;
      }
      $("#diff-box").classList.remove("hidden");
      const opts = list.map((s) => `<option value="${esc(s.id)}">${esc(s.label)} (${s.lufs != null ? s.lufs.toFixed(1) + " LUFS" : s.id})</option>`).join("");
      $("#diff-old").innerHTML = opts;
      $("#diff-new").innerHTML = opts;
      $("#diff-old").selectedIndex = Math.max(0, list.length - 2);
      $("#diff-new").selectedIndex = list.length - 1;
      $("#diff-run").disabled = list.length < 2;

      const sRows = list.slice().reverse().map((s) => `
        <tr class="snap-row" data-snap-id="${esc(s.id)}" title="Click to load this saved report">
          <td><strong>${esc(s.label)}</strong></td>
          <td class="num">${s.bpm ?? "-"}</td>
          <td class="num">${s.lufs != null ? s.lufs.toFixed(1) + " LUFS" : "-"}</td>
          <td class="num">${s.handoff_deg != null ? s.handoff_deg.toFixed(1) + "°" : "-"}</td>
          <td class="num">${s.peak_gr_db != null ? s.peak_gr_db.toFixed(2) + " dB" : "-"}</td>
          <td class="num"><button type="button" class="btn danger-ghost btn-del-snap" data-id="${esc(s.id)}">Delete</button></td>
        </tr>
      `).join("");
      $("#snap-list").innerHTML = `
        <table><thead><tr><th>Saved Bounce (click to view)</th><th class="num">BPM</th><th class="num">Loudness</th><th class="num">K+B Phase</th><th class="num">Peak GR</th><th></th></tr></thead><tbody>${sRows}</tbody></table>
      `;
      document.querySelectorAll(".snap-row").forEach((tr) => {
        tr.addEventListener("click", async (ev) => {
          if (ev.target.closest(".btn-del-snap")) return;
          const r = await fetch(`/api/snapshots/${encodeURIComponent(tr.dataset.snapId)}`);
          if (r.ok) {
            const snap = await r.json();
            renderAuditReport(snap.report);
            $("#audit-status").textContent = `Viewing saved bounce "${snap.label}"`;
          }
        });
      });
      document.querySelectorAll(".btn-del-snap").forEach((b) => {
        b.addEventListener("click", async (ev) => {
          ev.stopPropagation();
          await fetch(`/api/snapshots/${encodeURIComponent(b.dataset.id)}`, { method: "DELETE" });
          $("#diff-results").innerHTML = "";
          await refreshSnapshots();
        });
      });
    } catch (_) {}
  }

  $("#diff-run").addEventListener("click", async () => {
    try {
      const resp = await fetch("/api/diff", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ old_id: $("#diff-old").value, new_id: $("#diff-new").value }),
      });
      const d = await resp.json();
      if (!resp.ok) throw new Error(d.detail || "Diff failed");
      const rows = (d.changes || []).map((c) => `
        <tr>
          <td>${esc(c.metric)}</td>
          <td class="num">${c.old} ${esc(c.unit)}</td>
          <td class="num">${c.new} ${esc(c.unit)}</td>
          <td class="num">${c.delta >= 0 ? "+" : ""}${c.delta}</td>
          <td>${badge(c.status)}</td>
        </tr>
      `).join("");
      $("#diff-results").innerHTML = `<table><thead><tr><th>Metric</th><th class="num">Old</th><th class="num">New</th><th class="num">Change</th><th>Result</th></tr></thead><tbody>${rows}</tbody></table>`;
    } catch (err) {
      $("#diff-results").innerHTML = `<p class="status-msg err">Diff error: ${esc(err.message)}</p>`;
    }
  });

  async function runAuditSubmit(e) {
    if (e) e.preventDefault();
    const form = $("#audit-form");
    $("#audit-stem-roles").value = Object.keys(currentRoleOverrides).length ? JSON.stringify(currentRoleOverrides) : "";
    const fd = new FormData(form);
    appendDropzoneFiles(fd, "audit-stems", "stem_files");
    appendDropzoneFiles(fd, "audit-master", "master_file");
    appendDropzoneFiles(fd, "audit-refs", "ref_files");

    const job = await runTrackedJob({
      endpoint: "/api/audit",
      formData: fd,
      submitBtn: form.querySelector('button[type="submit"]'),
      statusEl: $("#audit-status"),
      progressEl: $("#audit-progress"),
      resultsEl: $("#audit-results"),
      busyLabel: "Auditing Stems...",
    });
    if (!job) return;
    job.hideProgress();
    const data = job.data;
    const audBpmTxt = data.bpm_confident === false ? `~${data.bpm} BPM low conf` : `${data.bpm} BPM${data.bpm_detected ? " auto" : ""}`;
    $("#audit-status").textContent = `Saved "${data.snapshot_label}" in ${job.elapsed_s}s (${audBpmTxt}).`;
    if (data.bpm_confident !== false) syncGridBpm(data.bpm);
    renderAuditReport(data);
    await refreshSnapshots();
  }
  $("#audit-form").addEventListener("submit", runAuditSubmit);

  // ---------------- SLIDE-OUT BPM SYNC DRAWER ----------------
  async function loadGrid() {
    const bpm = parseFloat($("#grid-bpm").value);
    if (!bpm || !isFinite(bpm) || bpm <= 0) {
      $("#grid-table").innerHTML = `<p class="status-msg err">Enter a positive BPM (e.g. 138.0).</p>`;
      return;
    }
    try {
      const resp = await fetch(`/api/grid?bpm=${encodeURIComponent(bpm)}`);
      const g = await resp.json();
      if (!resp.ok) throw new Error(g.detail || "Invalid BPM");
      const items = [
        ["1/64 (tight drop pre-delay)", `${g.div_1_64_ms} ms`],
        ["1/32 (pad / break pre-delay)", `${g.div_1_32_ms} ms`],
        ["1/16 (rolling bass / arp)", `${g.div_1_16_ms} ms`],
        ["1/8 (fast ping-pong delay)", `${g.div_1_8_ms} ms`],
        ["3/16 (dotted-8th club delay)", `${g.div_3_16_ms} ms`],
        ["1/4 (1 beat)", `${g.beat_ms} ms`],
        ["1 bar", `${g.bar_ms} ms`],
        ["0.5-bar RT60 (tight room)", `${g.rt60_half_bar_s} s`],
        ["1-bar RT60 (lead / vocal)", `${g.rt60_1bar_s} s`],
        ["2-bar RT60 (break wash)", `${g.rt60_2bar_s} s`],
        ["4-bar RT60 (outro hall)", `${g.rt60_4bar_s} s`],
      ];
      $("#grid-table").innerHTML = `
        <table><thead><tr><th>Musical Role</th><th class="num">Time @ ${g.bpm} BPM</th><th></th></tr></thead>
        <tbody>${items.map(([k, v]) => `<tr><td>${k}</td><td class="num">${v}</td><td class="num"><button type="button" class="btn secondary sm btn-copy" data-copy="${esc(v)}">Copy</button></td></tr>`).join("")}</tbody></table>
      `;
      document.querySelectorAll(".btn-copy").forEach((b) => {
        b.addEventListener("click", () => {
          navigator.clipboard?.writeText(b.dataset.copy);
          const orig = b.textContent;
          b.textContent = "Copied!";
          setTimeout(() => { b.textContent = orig; }, 900);
        });
      });
    } catch (err) {
      $("#grid-table").innerHTML = `<p class="status-msg err">${esc(err.message)}</p>`;
    }
  }

  function openGridDrawer() {
    $("#grid-backdrop").classList.remove("hidden");
    $("#grid-drawer").classList.remove("hidden");
    loadGrid();
  }
  function closeGridDrawer() {
    $("#grid-backdrop").classList.add("hidden");
    $("#grid-drawer").classList.add("hidden");
  }
  $("#btn-grid-drawer").addEventListener("click", openGridDrawer);
  $("#grid-close").addEventListener("click", closeGridDrawer);
  $("#grid-backdrop").addEventListener("click", closeGridDrawer);
  $("#grid-go").addEventListener("click", loadGrid);

  refreshSnapshots();
})();
