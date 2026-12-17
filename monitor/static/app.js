// Live dashboard: polls /api/status and /api/history, renders tables and small canvas charts.
// Plain JavaScript, no dependencies, so the page works offline.
(function () {
  "use strict";

  const cfg = JSON.parse(document.getElementById("config").textContent);
  const POLL_MS = Math.max(500, cfg.poll_s * 1000);
  const HISTORY_S = cfg.history_s;
  let history = [];
  let lastT = null;
  let failures = 0;

  // ------------------------------------------------------------ formatting
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  function num(v, d) {
    if (v === null || v === undefined || v === "" || Number.isNaN(v)) return "-";
    if (typeof v !== "number") return esc(v);
    if (d === undefined) d = Number.isInteger(v) ? 0 : 1;
    return v.toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
  }
  function big(v) {
    if (v === null || v === undefined) return "-";
    if (v >= 1e9) return (v / 1e9).toFixed(2) + "G";
    if (v >= 1e6) return (v / 1e6).toFixed(2) + "M";
    if (v >= 1e4) return (v / 1e3).toFixed(1) + "k";
    return num(v, 0);
  }
  function clock(t) {
    if (!t) return "-";
    const d = new Date(t * 1000);
    return d.toLocaleTimeString([], { hour12: false });
  }
  function ago(t) {
    if (!t) return "";
    let s = Math.max(0, Date.now() / 1000 - t);
    if (s < 90) return Math.round(s) + " s";
    if (s < 5400) return Math.round(s / 60) + " min";
    if (s < 172800) return (s / 3600).toFixed(1) + " h";
    return (s / 86400).toFixed(1) + " d";
  }
  function dur(s) {
    if (s === null || s === undefined) return "-";
    if (s < 60) return s.toFixed(1) + " s";
    return Math.floor(s / 60) + "m " + Math.round(s % 60) + "s";
  }
  function bar(frac, label, hot) {
    const p = Math.max(0, Math.min(1, frac || 0)) * 100;
    return `<span class="bar${hot ? " hot" : ""}"><i style="width:${p.toFixed(1)}%"></i></span><span class="barlabel">${label}</span>`;
  }
  function table(head, rows) {
    const th = head.map((h) => `<th${h.r ? ' class="r"' : ""}>${h.t || h}</th>`).join("");
    return `<table class="data"><thead><tr>${th}</tr></thead><tbody>${rows.join("")}</tbody></table>`;
  }

  // ------------------------------------------------------------ status rendering
  function render(s) {
    if (!s || !s.server) return;
    const srv = s.server;
    const state = srv.state || "unknown";
    const badge = $("state");
    badge.className = "badge badge-" + state;
    badge.textContent = { ok: "up", loading: "loading", down: "down", error: "error" }[state] || state;
    let txt = state === "ok" ? "healthy" : (srv.message || "");
    if (srv.state_since) txt += (txt ? " - " : "") + "for " + ago(srv.state_since);
    $("state-text").textContent = txt;
    $("updated").textContent = "updated " + clock(s.time) + (srv.latency_ms != null ? " - health " + srv.latency_ms + " ms" : "");

    const info = [];
    const add = (k, v) => { if (v !== null && v !== undefined && v !== "") info.push(`<span>${k} <b>${esc(v)}</b></span>`); };
    add("model", srv.model);
    if (srv.model_file && srv.model_file !== srv.model) add("file", srv.model_file);
    add("build", srv.build);
    add("slots", srv.total_slots);
    add("replicas", srv.replicas);
    if (Array.isArray(srv.slot_n_ctx) && srv.slot_n_ctx.length) add("slot ctx", srv.slot_n_ctx.map((c) => num(c)).join(" / "));
    else if (srv.n_ctx != null) add("n_ctx", num(srv.n_ctx));
    if (srv.is_sleeping) add("sleeping", "yes");
    $("server-info").innerHTML = info.join("");

    const q = s.queue || {}, r = s.rates || {}, t = s.totals || {};
    $("t-queue").textContent = num(q.deferred);
    $("t-queue").parentElement.classList.toggle("alert", (q.deferred || 0) > 0);
    $("t-active").textContent = num(q.processing);
    $("t-active-s").textContent = q.slots_total != null ? `of ${q.slots_total} slots` : "requests processing";
    $("t-gen").textContent = num(r.gen_tps);
    $("t-prompt").textContent = num(r.prompt_tps);
    $("t-avg-gen").textContent = num(t.avg_gen_tps);
    $("t-avg-gen-s").textContent = t.avg_prompt_tps != null ? `gen tok/s per request; prompt ${num(t.avg_prompt_tps)}` : "avg gen tok/s while decoding";
    $("t-draft").textContent = t.draft_accept_pct != null ? num(t.draft_accept_pct) + "%" : "-";
    $("t-gen-total").textContent = big(t.gen_tokens);
    $("t-gen-total-s").textContent = t.prompt_tokens != null ? `gen tokens; prompt ${big(t.prompt_tokens)}` : "tokens since server start";
    $("t-finished").textContent = num(s.finished_count);

    renderSlots(s);
    renderGpus(s);
    renderFinished(s);
    renderEndpoints(s);
    renderMetrics(s);
  }

  function renderSlots(s) {
    const slots = s.slots || [];
    if (!slots.length) {
      const e = (s.endpoints || {}).slots || {};
      $("slots").innerHTML = `<p class="muted">no slot data${e.error ? " (" + esc(e.error) + ")" : ""}</p>`;
      return;
    }
    const grouped = (s.replica_groups || []).length > 1;
    const rows = [];
    let lastRep = undefined;
    for (const sl of slots) {
      if (grouped && sl.replica !== lastRep) {
        lastRep = sl.replica;
        const g = (s.replica_groups || []).find((x) => x.replica === sl.replica) || {};
        let label = sl.replica === null || sl.replica === undefined ? "replica ?" : "replica " + sl.replica;
        if (sl.replica_source === "even split") label += " (assumed: slots split evenly in order)";
        rows.push(`<tr class="group"><td colspan="8">${esc(label)} - ${g.busy || 0}/${(g.slots || []).length} busy</td></tr>`);
      }
      const st = sl.processing ? '<span class="pill busy">processing</span>' : '<span class="pill idle">idle</span>';
      let gen = "";
      if (sl.processing) {
        gen = num(sl.n_decoded);
        if (sl.n_predict && sl.n_predict > 0) gen += ` / ${num(sl.n_predict)}`;
      }
      let ctx = num(sl.n_ctx);
      if (sl.ctx_used != null && sl.n_ctx) ctx = bar(sl.ctx_used / sl.n_ctx, `${big(sl.ctx_used)} / ${big(sl.n_ctx)}`);
      // prompt size, and how much of it was evaluated vs reused from the prompt cache
      let prompt = sl.prompt_n != null ? num(sl.prompt_n) : "";
      if (sl.prompt_processed != null || sl.prompt_cached != null) {
        const parts = [];
        if (sl.prompt_processed != null) parts.push(num(sl.prompt_processed) + " eval");
        if (sl.prompt_cached) parts.push(num(sl.prompt_cached) + " cache");
        prompt += ` <span class="muted">(${parts.join(", ")})</span>`;
      }
      const sid = esc(sl.id) + (sl.local_id != null && grouped ? ` <span class="muted">(local ${esc(sl.local_id)})</span>` : "");
      rows.push(`<tr><td>${sid}</td><td>${st}</td><td>${sl.task != null ? esc(sl.task) : ""}</td>` +
        `<td class="r">${prompt}</td><td class="r">${gen}</td>` +
        `<td class="r">${sl.processing && sl.n_remain != null && sl.n_remain >= 0 ? num(sl.n_remain) : ""}</td>` +
        `<td>${ctx}</td><td>${sl.speculative ? "yes" : sl.speculative === false ? "no" : ""}</td></tr>`);
    }
    $("slots").innerHTML = table(["Slot", "State", "Task", { t: "Prompt", r: 1 }, { t: "Generated", r: 1 }, { t: "Remain", r: 1 },
      "Context", "Spec"], rows);
  }

  function renderGpus(s) {
    const gpus = s.gpus || [];
    if (!gpus.length) {
      $("gpus").innerHTML = `<p class="muted">${esc(s.gpu_error || "no GPU data")}</p>`;
      return;
    }
    const rows = gpus.map((g) => {
      const mem = g.mem_total ? bar(g.mem_used / g.mem_total, `${(g.mem_used / 1024).toFixed(1)} / ${(g.mem_total / 1024).toFixed(1)} GiB`, g.mem_used / g.mem_total > 0.95) : num(g.mem_used);
      return `<tr><td>${esc(g.index)}</td><td>${esc(g.name)}</td><td>${bar((g.util || 0) / 100, num(g.util, 0) + " %")}</td>` +
        `<td>${mem}</td><td class="r">${num(g.power, 0)} W</td><td class="r">${num(g.temp, 0)} C</td><td class="r">${num(g.sm_clock, 0)} MHz</td></tr>`;
    });
    $("gpus").innerHTML = table(["GPU", "Name", "Util", "Memory", { t: "Power", r: 1 }, { t: "Temp", r: 1 }, { t: "SM clock", r: 1 }], rows);
  }

  function renderFinished(s) {
    const items = s.finished || [];
    if (!items.length) { $("finished").innerHTML = '<p class="muted">none yet</p>'; return; }
    const rows = items.map((f) => {
      const exact = f.source === "counters";
      const genPrefix = exact ? "" : "&ge; ";
      return `<tr><td>${clock(f.end)}</td><td>${esc(f.task)}</td><td>${esc(f.slot)}</td><td>${f.replica != null ? esc(f.replica) : ""}</td>` +
        `<td class="r">${num(f.prompt_n)}</td><td class="r">${num(f.prompt_processed)}</td><td class="r">${num(f.prompt_cached)}</td>` +
        `<td class="r">${num(f.prompt_tps)}</td>` +
        `<td class="r">${f.gen_n != null ? genPrefix + num(f.gen_n) : "-"}</td><td class="r">${num(f.gen_tps)}</td>` +
        `<td class="r">${dur(f.duration_s)}</td>` +
        `<td><span class="pill ${exact ? "exact" : "approx"}">${exact ? "exact" : "approx"}</span>${f.partial ? ' <span class="muted">started before monitor</span>' : ""}</td></tr>`;
    });
    $("finished").innerHTML = table(["Ended", "Task", "Slot", "Replica", { t: "Prompt tok", r: 1 }, { t: "Evaluated", r: 1 }, { t: "Cached", r: 1 }, { t: "Prompt tok/s", r: 1 },
      { t: "Gen tok", r: 1 }, { t: "Gen tok/s", r: 1 }, { t: "Seen for", r: 1 }, "Source"], rows);
  }

  function renderEndpoints(s) {
    const eps = s.endpoints || {};
    const rows = Object.keys(eps).map((k) => {
      const e = eps[k] || {};
      const st = e.ok ? '<span class="pill ok">ok</span>' : e.status == null && !e.error ? '<span class="pill idle">-</span>' : '<span class="pill bad">fail</span>';
      return `<tr><td>/${esc(k)}</td><td>${st}</td><td class="r">${e.status != null ? e.status : ""}</td>` +
        `<td class="r">${e.latency_ms != null ? e.latency_ms + " ms" : ""}</td><td class="wrap err">${esc(e.error || "")}</td></tr>`;
    });
    $("endpoints").innerHTML = table(["Endpoint", "State", { t: "HTTP", r: 1 }, { t: "Latency", r: 1 }, "Error"], rows);
    const ev = s.events || [];
    $("events").innerHTML = ev.length
      ? table(["Time", "Event"], ev.map((e) => `<tr><td>${clock(e.t)}</td><td class="wrap ${e.level === "warn" ? "err" : ""}">${esc(e.text)}</td></tr>`))
      : '<p class="muted">none</p>';
  }

  function renderMetrics(s) {
    const m = s.metrics || {};
    const keys = Object.keys(m).sort();
    if (!keys.length) {
      const e = (s.endpoints || {}).metrics || {};
      $("metrics").innerHTML = `<p class="muted">no /metrics data${e.error ? " (" + esc(e.error) + ")" : ""}; start llama-server with --metrics</p>`;
      return;
    }
    $("metrics").innerHTML = table(["Metric", { t: "Value", r: 1 }],
      keys.map((k) => `<tr><td><code>${esc(k)}</code></td><td class="r">${num(m[k], Number.isInteger(m[k]) ? 0 : 2)}</td></tr>`));
  }

  // ------------------------------------------------------------ charts
  function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
  const COLORS = () => [cssVar("--s1"), cssVar("--s2"), cssVar("--s3"), cssVar("--s4")];

  function niceMax(v) {
    if (!(v > 0)) return 1;
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
    return 10 * p;
  }

  function drawChart(id, series, opts) {
    opts = opts || {};
    const cv = $("c-" + id);
    if (!cv) return;
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    }
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const padL = 44, padR = 8, padT = 6, padB = 18;
    const pw = w - padL - padR, ph = h - padT - padB;
    const now = Date.now() / 1000;
    const t1 = history.length ? Math.max(history[history.length - 1].t, now - 1) : now;
    // show the data span, at least 5 minutes, at most the configured history
    const span = history.length ? t1 - history[0].t : 0;
    const t0 = t1 - Math.min(HISTORY_S, Math.max(300, span));
    let vmax = opts.max || 0;
    if (!opts.max) for (const s of series) for (const p of s.points) if (p[1] != null && p[1] > vmax) vmax = p[1];
    vmax = opts.max || niceMax(vmax * 1.05);
    const x = (t) => padL + ((t - t0) / (t1 - t0)) * pw;
    const y = (v) => padT + ph - (v / vmax) * ph;

    const grid = cssVar("--grid"), muted = cssVar("--muted");
    ctx.font = "11px system-ui, sans-serif";
    ctx.fillStyle = muted; ctx.strokeStyle = grid; ctx.lineWidth = 1;
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const v = (vmax * i) / 4, yy = Math.round(y(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
      ctx.fillText(v >= 1000 ? (v / 1000).toFixed(v % 1000 ? 1 : 0) + "k" : (Number.isInteger(v) ? v : v.toFixed(1)), padL - 4, yy);
    }
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (let i = 0; i <= 4; i++) {
      const t = t0 + ((t1 - t0) * i) / 4;
      const d = new Date(t * 1000);
      const lab = d.getHours().toString().padStart(2, "0") + ":" + d.getMinutes().toString().padStart(2, "0");
      ctx.fillText(lab, Math.min(w - padR - 14, Math.max(padL + 14, x(t))), padT + ph + 4);
    }
    const gapS = Math.max(3 * cfg.poll_s, 10);
    ctx.lineWidth = 1.5; ctx.lineJoin = "round";
    const legend = [];
    series.forEach((s) => {
      ctx.strokeStyle = s.color;
      ctx.beginPath();
      let prevT = null;
      for (const p of s.points) {
        if (p[0] < t0) continue;
        if (p[1] == null) { prevT = null; continue; }
        const xx = x(p[0]), yy = y(Math.min(p[1], vmax));
        if (prevT === null || p[0] - prevT > gapS) ctx.moveTo(xx, yy); else ctx.lineTo(xx, yy);
        prevT = p[0];
      }
      ctx.stroke();
      let last = null;
      for (let i = s.points.length - 1; i >= 0; i--) if (s.points[i][1] != null) { last = s.points[i][1]; break; }
      legend.push(`<span><i style="background:${s.color}"></i>${esc(s.label)} ${last == null ? "-" : num(last, opts.digits === undefined ? (Number.isInteger(last) ? 0 : 1) : opts.digits)}</span>`);
    });
    const lg = $("l-" + id);
    if (lg) lg.innerHTML = legend.join("");
  }

  function drawAll() {
    const c = COLORS();
    const pts = (f) => history.map((h) => [h.t, f(h)]);
    drawChart("queue", [
      { label: "queued", color: c[1], points: pts((h) => h.queue) },
      { label: "active", color: c[0], points: pts((h) => h.active) },
    ], { digits: 0 });
    drawChart("tps", [
      { label: "generation", color: c[0], points: pts((h) => h.gen_tps) },
      { label: "prompt", color: c[1], points: pts((h) => h.prompt_tps) },
    ]);
    const idx = new Set();
    history.forEach((h) => (h.gpus || []).forEach((g) => idx.add(g.index)));
    const gpuSeries = (field, scale) => [...idx].sort().map((i, k) => ({
      label: "GPU " + i, color: c[k % c.length],
      points: history.map((h) => {
        const g = (h.gpus || []).find((x) => x.index === i);
        return [h.t, g && g[field] != null ? g[field] * (scale || 1) : null];
      }),
    }));
    drawChart("util", gpuSeries("util"), { max: 100, digits: 0 });
    let memMax = 0;
    history.forEach((h) => (h.gpus || []).forEach((g) => { if (g.mem_total > memMax) memMax = g.mem_total; }));
    drawChart("mem", gpuSeries("mem_used", 1 / 1024), { max: memMax ? memMax / 1024 : undefined, digits: 1 });
    drawChart("power", gpuSeries("power"), { digits: 0 });
    drawChart("temp", gpuSeries("temp"), { digits: 0 });
  }

  // ------------------------------------------------------------ polling
  async function getJSON(url) {
    const r = await fetch(url, { cache: "no-store" });
    if (!r.ok) throw new Error("HTTP " + r.status);
    return r.json();
  }

  async function loadHistory() {
    const url = lastT == null ? "/api/history" : "/api/history?since=" + lastT;
    const h = await getJSON(url);
    const fresh = h.samples || [];
    if (fresh.length) {
      history = history.concat(fresh);
      lastT = fresh[fresh.length - 1].t;
    }
    const cut = Date.now() / 1000 - HISTORY_S;
    let i = 0;
    while (i < history.length && history[i].t < cut) i++;
    if (i) history = history.slice(i);
  }

  async function tick() {
    try {
      const [s] = await Promise.all([getJSON("/api/status"), loadHistory()]);
      failures = 0;
      render(s);
      drawAll();
    } catch (e) {
      failures++;
      if (failures >= 2) {
        const b = $("state");
        b.className = "badge badge-unknown";
        b.textContent = "no monitor";
        $("state-text").textContent = "cannot reach the monitor itself (" + e.message + ")";
      }
    } finally {
      setTimeout(tick, POLL_MS);
    }
  }

  $("hist-span").textContent = HISTORY_S >= 3600 ? (HISTORY_S / 3600).toFixed(HISTORY_S % 3600 ? 1 : 0) + " h" : Math.round(HISTORY_S / 60) + " min";
  try { render(JSON.parse(document.getElementById("initial").textContent)); } catch (e) { /* first poll fills it */ }
  window.addEventListener("resize", drawAll);
  tick();
})();
