const $ = (sel) => document.querySelector(sel);
let currentRunId = null;
let timer = null;
let pendingRunPrev = null;
let config = { stream_host: "", live_port: 8211 };
let lastManifest = null;
const expanded = new Set();
let dataflowOpen = false;
let recentOpen = false;
let lastRuns = null;
let snapping = false;
let prevSig = null;
let autoSnapN = 0;
let autoExportedRun = null;
const seenActive = new Set();

async function autoExportOnComplete(m) {
  await new Promise((r) => setTimeout(r, 400));
  try { await buildReportPDF(m); } catch (e) { console.error(e); }
  try {
    const blob = new Blob([JSON.stringify(m, null, 2)], { type: "application/json" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `${m.run_id}__data.json`; a.click();
  } catch (e) { /* ignore */ }
  const va = (m.reports || []).find((r) => r.stage === "validate");
  const v = va && (va.artifacts || []).find((a) => a.kind === "video" && a.path);
  if (v) { const a = document.createElement("a"); a.href = `/api/artifact?path=${encodeURIComponent(v.path)}&name=${encodeURIComponent(m.run_id + "__rollout.mp4")}&dl=1`; a.click(); }
  // checkpoints, datasets, policies — every file artifact except the video (already grabbed above)
  const seen = new Set();
  (m.reports || []).forEach((r) => (r.artifacts || []).forEach((art) => {
    if (!art.path || art.kind === "video") return;
    const ext = (art.path.split(".").pop() || "bin").split(/[?#]/)[0];
    const name = `${m.run_id}__${r.stage}-${art.kind}.${ext}`;
    if (seen.has(name)) return; seen.add(name);
    const a = document.createElement("a");
    a.href = `/api/artifact?path=${encodeURIComponent(art.path)}&name=${encodeURIComponent(name)}&dl=1`;
    a.click();
  }));
  try { await snapshot("full"); } catch (e) { /* ignore */ }
}

function hhmmss() { return new Date().toTimeString().slice(0, 8).replace(/:/g, ""); }
function runId() { return (lastManifest && lastManifest.run_id) || "run"; }
async function doCapture(fnameBase) {
  if (typeof html2canvas === "undefined" || snapping) return;
  snapping = true;
  try {
    const bg = getComputedStyle(document.body).backgroundColor || "#ffffff";
    const canvas = await html2canvas(document.body, { backgroundColor: bg, scale: 2, windowWidth: document.body.scrollWidth });
    const a = document.createElement("a");
    a.download = `${fnameBase}.png`;
    a.href = canvas.toDataURL("image/png");
    a.click();
  } catch (e) { console.error("snapshot failed", e); }
  snapping = false;
}
async function snapshot(mode) {
  const savedExp = new Set(expanded), savedDf = dataflowOpen, savedRc = recentOpen;
  if (mode === "full") { ((lastManifest && lastManifest.order) || []).forEach((n) => expanded.add(n)); dataflowOpen = true; recentOpen = true; }
  else { expanded.clear(); dataflowOpen = false; recentOpen = false; }
  if (lastManifest) render(lastManifest);
  renderRecent(lastRuns);
  await new Promise((r) => setTimeout(r, 150));
  await doCapture(`${runId()}__snapshot-${mode}-${hhmmss()}`);
  expanded.clear(); savedExp.forEach((n) => expanded.add(n)); dataflowOpen = savedDf; recentOpen = savedRc;
  if (lastManifest) render(lastManifest);
  renderRecent(lastRuns);
}
function totalSeconds(m) {
  const ts = Object.values(m.timings || {}).filter((x) => x.started && x.ended);
  if (!ts.length) return null;
  return (Math.max(...ts.map((x) => Date.parse(x.ended))) - Math.min(...ts.map((x) => Date.parse(x.started)))) / 1000;
}
function loadImage(url) {
  return new Promise((res) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => res(null); im.src = url; });
}
function overviewText(m, byStage) {
  const tr = byStage.train || {}; const fw = (tr.metrics || {}).framework;
  const tt = totalSeconds(m) != null ? mmss(totalSeconds(m)) : "—";
  if (fw === "robomimic") {
    const seeds = (byStage.capture || {}).metrics ? byStage.capture.metrics.seed_demos : null;
    const gen = (byStage.simulate || {}).metrics ? (byStage.simulate.metrics.generated_demos || byStage.simulate.metrics.generation_num_trials) : null;
    const succ = (byStage.validate || {}).metrics ? byStage.validate.metrics.success_rate : null;
    return `This run carried the ${m.task_label} task around the full five-stage loop using IMITATION learning. ${seeds || "A few"} seed demonstrations were amplified by Isaac Lab Mimic into ${gen || "many"} generated demos, a behaviour-cloning policy was trained with robomimic, and evaluated in simulation${succ != null ? " at " + Math.round(succ * 100) + "% success" : ""}. The BC training is offline (from the recorded demos); Isaac Sim is used to generate and to validate. Total wall-clock: ${tt}.`;
  }
  const de = byStage.deploy || {}; const rew = (tr.metrics || {}).final_reward;
  return `This run carried the ${m.task_label} task around the full five-stage loop using REINFORCEMENT learning. A PPO policy was trained in simulation (rsl_rl)${rew != null ? " to reward " + rew : ""}, evaluated with rollouts, and exported${(de.metrics || {}).latency_p50_ms != null ? " to ONNX with " + de.metrics.latency_p50_ms + " ms/step p50 inference latency" : ""}. For RL the training happens in the simulator (learning is interacting). Total wall-clock: ${tt}.`;
}
async function buildReportPDF(m) {
  if (!m || !window.jspdf) { alert("No run loaded, or PDF library not available."); return; }
  const doc = new window.jspdf.jsPDF({ unit: "pt", format: "a4" });
  const L = 40, W = 515; let y = 50;
  const put = (t, o = {}) => {
    doc.setFont("helvetica", o.bold ? "bold" : "normal"); doc.setFontSize(o.size || 10);
    doc.setTextColor.apply(doc, o.color || [30, 30, 30]);
    doc.splitTextToSize(String(t), W).forEach((ln) => { if (y > 800) { doc.addPage(); y = 50; } doc.text(ln, L, y); y += (o.size || 10) + (o.lh || 4); });
  };
  const gap = (h = 8) => { y += h; };
  const byStage = {}; (m.reports || []).forEach((r) => { byStage[r.stage] = r; });
  const totalS = totalSeconds(m);

  put("Robot Training Loop — Run Report", { size: 17, bold: true });
  put(`${m.task_label || m.task}    ·    run ${m.run_id}`, { size: 10, color: [110, 110, 110] });
  put(`${m.real_stages && m.real_stages.length ? "real (" + m.real_stages.join(", ") + ")" : "mode " + m.mode}   ·   iteration ${m.iteration}   ·   total ${totalS != null ? mmss(totalS) : "—"}   ·   generated ${new Date().toLocaleString()}`, { size: 9, color: [110, 110, 110] });
  gap(8);

  put("Overview", { size: 12, bold: true }); gap(2);
  put(overviewText(m, byStage), { size: 9, color: [70, 70, 70] });
  gap(8);

  const asset = await loadImage(`/asset-${m.task}.png`);
  let ringData = null, ringRatio = 1;
  try {
    const ringEl = document.getElementById("ring");
    if (ringEl && typeof html2canvas !== "undefined") {
      const cv = await html2canvas(ringEl, { backgroundColor: "#ffffff", scale: 2 });
      ringData = cv.toDataURL("image/png"); ringRatio = cv.height / cv.width;
    }
  } catch (e) { /* ignore */ }
  if (asset || ringData) {
    put("The task & the loop", { size: 12, bold: true }); gap(4);
    let rowH = 0;
    if (asset) { const iw = 150, ih = iw * (asset.height / asset.width); doc.addImage(asset, "PNG", L, y, iw, ih); rowH = ih; }
    if (ringData) {
      const rw = asset ? W - 170 : W, rx = asset ? L + 170 : L, rh = rw * ringRatio;
      doc.addImage(ringData, "PNG", rx, y, rw, rh); rowH = Math.max(rowH, rh);
    }
    y += rowH + 12;
  }

  put("Configuration", { size: 12, bold: true }); gap(2);
  const c = m.config || {};
  put(`environments: ${c.num_envs != null ? c.num_envs : "default"}     training iters: ${c.max_iterations != null ? c.max_iterations : "—"}     DR scale: ${c.dr_scale != null ? c.dr_scale : "—"}`);
  if (c.capture_source || c.generation_num_trials) put(`capture source: ${c.capture_source || "—"}     Mimic trials: ${c.generation_num_trials || "default"}`);
  gap(8);

  put("Results", { size: 12, bold: true }); gap(2);
  const tr = byStage.train, va = byStage.validate, de = byStage.deploy;
  const res = [`total time: ${totalS != null ? mmss(totalS) : "—"}`];
  if (tr && tr.metrics) { if (tr.metrics.final_reward != null) res.push(`train reward: ${tr.metrics.final_reward}`); else if (tr.metrics.best_success_rate != null) res.push(`BC success: ${Math.round(tr.metrics.best_success_rate * 100)}%`); }
  if (va && va.metrics) { if (va.metrics.eval_reward != null) res.push(`eval reward: ${va.metrics.eval_reward}`); else if (va.metrics.success_rate != null) res.push(`eval success: ${Math.round(va.metrics.success_rate * 100)}%`); }
  if (de && de.metrics && de.metrics.latency_p50_ms != null) res.push(`deploy latency: p50 ${de.metrics.latency_p50_ms} ms, p99 ${de.metrics.latency_p99_ms} ms`);
  res.forEach((r) => put(r));
  gap(8);

  put("Stages", { size: 12, bold: true }); gap(2);
  (m.order || []).forEach((name, i) => {
    const r = byStage[name] || {};
    const t = (m.timings || {})[name];
    const dur = t && t.started && t.ended ? mmss((Date.parse(t.ended) - Date.parse(t.started)) / 1000) : "—";
    put(`${i + 1}. ${name} — ${r.status || "—"}  (${dur})`, { size: 11, bold: true, lh: 3 });
    put(`tech / service: ${stageTech(name, r)}`, { size: 9, color: [90, 90, 90], lh: 2 });
    if (r.summary) put(`did: ${r.summary}`, { size: 9, color: [90, 90, 90], lh: 2 });
    const mm = r.metrics || {};
    const mtext = Object.entries(mm).filter(([k, v]) => v != null && !Array.isArray(v) && typeof v !== "object" && k !== "reason").map(([k, v]) => `${k}: ${v}`).join("     ");
    if (mtext) put(mtext, { size: 8, color: [125, 125, 125], lh: 2 });
    if ((r.artifacts || []).length) put(`artifacts: ${r.artifacts.map((a) => a.kind).join(", ")}`, { size: 8, color: [125, 125, 125], lh: 2 });
    if (r.notes) put(`note: ${r.notes}`, { size: 8, color: [150, 120, 70], lh: 2 });
    gap(6);
  });

  put("Data flow (handshake)", { size: 12, bold: true }); gap(2);
  put("capture → dataset → simulate → training data → train → checkpoint → validate → eval + video → deploy → policy / next_run → ↩ back to capture (the return belt closes the loop).", { size: 9, color: [90, 90, 90] });
  gap(8);

  put("Scope & honest notes", { size: 12, bold: true }); gap(2);
  put(`on-robot deployment: ${(de && de.metrics && de.metrics.on_robot) ? "yes" : "no — deploy-as-inference only (needs robot hardware)"}`, { size: 9, color: [90, 90, 90] });
  put(`safety certification: ${(va && va.metrics && va.metrics.safety_certified) ? "yes" : "no — sim-eval only (production-safety proof is unsolved industry-wide)"}`, { size: 9, color: [90, 90, 90] });
  put("Orchestrated by a lightweight OSMO-style single-node runner; NVIDIA stack: Isaac Sim 6 + Isaac Lab (rsl_rl / Mimic + robomimic).", { size: 9, color: [90, 90, 90] });

  doc.save(`${m.run_id || "run"}__report.pdf`);
}

function stageTech(name, r) {
  const m = r.metrics || {};
  if (name === "capture") return (r.status || "").indexOf("skip") === 0
    ? "reward-based RL — no demos" : `robomimic HDF5 · ${m.source === "download" ? "NVIDIA seed set" : "teleop / existing"}`;
  if (name === "simulate") return m.synthesizer || "Isaac Lab env + domain randomization";
  if (name === "train") return m.framework ? `Isaac Lab ${m.framework}${m.algo ? " (" + m.algo + ")" : ""}` : "Isaac Lab rsl_rl (PPO)";
  if (name === "validate") return `Isaac Lab ${m.framework ? m.framework + " " : ""}play — sim rollouts`;
  if (name === "deploy") return m.export_format ? `${String(m.export_format).toUpperCase()} export + onnxruntime` : "policy export + latency";
  return "";
}
function metricRows(m) {
  if (!m) return "";
  return Object.entries(m)
    .filter(([k, v]) => v != null && !Array.isArray(v) && typeof v !== "object" && k !== "reason" && k !== "checkpoint" && k !== "dataset" && k !== "export_path")
    .map(([k, v]) => `<div class="crow"><span>${k}</span><b>${v}</b></div>`).join("");
}
function artifactLink(a) {
  if (!a.path) return a.kind;
  const ext = a.path.split(".").pop();
  const name = `${runId()}__${a.kind}.${ext}`;
  return `<a href="/api/artifact?path=${encodeURIComponent(a.path)}&name=${encodeURIComponent(name)}&dl=1" rel="noopener">${a.kind} ⬇</a>`;
}
function stageCardHTML(name, title, value, sub, r) {
  const open = expanded.has(name);
  const arts = (r.artifacts || []).map(artifactLink).join(", ");
  const detail = open ? `<div class="cdetail">
      <div class="crow"><span>status</span><b>${r.status || "-"}</b></div>
      <div class="crow"><span>tech / service</span><b>${stageTech(name, r)}</b></div>
      ${r.summary ? `<div class="crow"><span>did</span><b>${r.summary}</b></div>` : ""}
      ${metricRows(r.metrics)}
      ${arts ? `<div class="crow"><span>artifacts</span><b>${arts}</b></div>` : ""}
      ${r.notes ? `<div class="cnote">${r.notes}</div>` : ""}
    </div>` : "";
  return `<div class="c expandable" data-stage="${name}">
      <div class="h"><span>${title}</span><span class="cexp">${open ? "▾" : "▸"}</span></div>
      <div class="v">${value}</div>${sub ? `<div class="sub">${sub}</div>` : ""}${detail}</div>`;
}
const HANDSHAKE = [
  ["capture", "dataset"],
  ["simulate", "training data"],
  ["train", "checkpoint"],
  ["validate", "eval + video"],
  ["deploy", "policy + next_run"],
];
function renderDataflow(m) {
  const el = document.getElementById("dataflow");
  if (!el || !m) { if (el) el.innerHTML = ""; return; }
  const head = `<button type="button" class="dftoggle">${dataflowOpen ? "▾" : "▸"} data flow &amp; handshake</button>`;
  if (!dataflowOpen) { el.innerHTML = head; return; }
  const st = m.stages || {};
  const byStage = {};
  (m.reports || []).forEach((r) => { byStage[r.stage] = r; });
  const parts = [];
  HANDSHAKE.forEach(([name, out], i) => {
    const status = st[name] || "pending";
    const tech = byStage[name] ? stageTech(name, byStage[name]) : "";
    parts.push(`<span class="dfstage ${statusClass(status)}" title="${status}${tech ? " · " + tech : ""}">${name}</span>`);
    if (i < HANDSHAKE.length - 1) {
      parts.push(`<span class="dfhand"><span class="dfarrow">▶</span><span class="dfart">${out}</span></span>`);
    }
  });
  const belt = `<div class="dfbeltline">↩ deploy writes <code>next_run</code> ▶ back to capture — the return belt closes the loop</div>`;
  el.innerHTML = head + `<div class="dfbody"><div class="dfchain">${parts.join("")}</div>${belt}` +
    `<div class="dfhint">each box is a stage (colored by status); the label on each arrow is the artifact handed to the next stage. Hover a stage for its tech.</div></div>`;
}

function mmss(sec) {
  sec = Math.max(0, Math.round(sec));
  return Math.floor(sec / 60) + ":" + String(sec % 60).padStart(2, "0");
}
function isTerminal(s) { return !!s && (s === "done" || s === "failed" || s.indexOf("skip") === 0); }
function isActive(m) { return !!(m && m.order && m.order.some((s) => !isTerminal(m.stages[s]))); }
function stageElapsed(m, name) {
  const t = (m.timings || {})[name];
  if (!t || !t.started) return "";
  const start = Date.parse(t.started);
  const end = t.ended ? Date.parse(t.ended) : Date.now();
  return mmss((end - start) / 1000);
}
function renderStatus(m) {
  const el = document.getElementById("runstatus");
  if (!m) { el.innerHTML = ""; return; }
  if (isActive(m)) {
    const running = (m.order || []).find((s) => m.stages[s] === "running");
    el.className = "runstatus active";
    el.innerHTML = running
      ? `<span class="pulse"></span> running · <b>${running}</b> ${stageElapsed(m, running)}`
      : `<span class="pulse"></span> starting…`;
  } else {
    const ts = Object.values(m.timings || {}).filter((x) => x.started && x.ended);
    el.className = "runstatus done";
    if (ts.length) {
      const start = Math.min(...ts.map((x) => Date.parse(x.started)));
      const end = Math.max(...ts.map((x) => Date.parse(x.ended)));
      el.innerHTML = `✓ complete · ${mmss((end - start) / 1000)} total`;
    } else { el.innerHTML = ""; }
  }
}
function setButton(m) {
  const b = document.getElementById("run-btn");
  const active = isActive(m);
  b.disabled = active;
  b.textContent = active ? "Running…" : "Run loop";
}
function renderSummary(m, byStage) {
  const el = document.getElementById("summary");
  if (!el) return;
  const ts = Object.values(m.timings || {}).filter((x) => x.started && x.ended);
  const total = ts.length
    ? mmss((Math.max(...ts.map((x) => Date.parse(x.ended))) - Math.min(...ts.map((x) => Date.parse(x.started)))) / 1000)
    : null;
  const tr = byStage.train, va = byStage.validate, de = byStage.deploy;
  const tiles = [];
  if (total) tiles.push(["total time", total]);
  tiles.push(["iteration", m.iteration != null ? String(m.iteration) : "-"]);
  if (m.config && m.config.num_envs != null) tiles.push(["envs", m.config.num_envs]);
  if (m.config && m.config.max_iterations != null) tiles.push(["train iters", m.config.max_iterations]);
  if (tr && tr.metrics && tr.metrics.final_reward != null) tiles.push(["train reward", tr.metrics.final_reward]);
  else if (tr && tr.metrics && tr.metrics.best_success_rate != null) tiles.push(["BC success", Math.round(tr.metrics.best_success_rate * 100) + "%"]);
  if (tr && tr.metrics && tr.metrics.wall_clock_s != null) tiles.push(["train time", mmss(tr.metrics.wall_clock_s)]);
  if (va && va.metrics) tiles.push(["eval", va.metrics.eval_reward != null ? va.metrics.eval_reward : (va.metrics.episodes ? va.metrics.episodes + " ep" : "done")]);
  if (de && de.metrics) tiles.push(["deploy p50", de.metrics.latency_p50_ms != null ? de.metrics.latency_p50_ms + " ms" : "—"]);
  el.innerHTML = tiles.map(([k, v]) => `<div class="tile"><div class="tk">${k}</div><div class="tv">${v}</div></div>`).join("");
}
const STAGE_COLORS = { capture: "#b4b2a9", simulate: "#378add", train: "#1d9e75", validate: "#ef9f27", deploy: "#8b5cf6" };
function renderTiming(m) {
  const el = document.getElementById("timing");
  if (!el) return;
  const segs = (m.order || []).map((name) => {
    const t = (m.timings || {})[name];
    if (!t || !t.started) return null;
    const start = Date.parse(t.started), end = t.ended ? Date.parse(t.ended) : Date.now();
    return { name, sec: Math.max(0, (end - start) / 1000) };
  }).filter(Boolean);
  const total = segs.reduce((a, s) => a + s.sec, 0);
  if (total <= 0) { el.innerHTML = ""; return; }
  const bar = segs.map((s) => `<div class="tseg" style="width:${(s.sec / total * 100).toFixed(1)}%;background:${STAGE_COLORS[s.name] || "#888"}" title="${s.name} ${mmss(s.sec)}"></div>`).join("");
  const legend = segs.filter((s) => s.sec >= 1).map((s) => `<span><span class="tdot" style="background:${STAGE_COLORS[s.name] || "#888"}"></span>${s.name} ${mmss(s.sec)}</span>`).join("");
  el.innerHTML = `<div class="tk" style="margin-bottom:5px">time per stage</div><div class="tbar">${bar}</div><div class="tlegend">${legend}</div>`;
}
function renderRecent(runs) {
  const el = document.getElementById("recent");
  if (!el) return;
  lastRuns = runs;
  if (!runs || runs.length < 2) { el.innerHTML = ""; return; }
  const head = `<button type="button" class="rctoggle">${recentOpen ? "▾" : "▸"} recent runs (${runs.length})</button>`;
  if (!recentOpen) { el.innerHTML = head; return; }
  const fmtEval = (v) => v == null ? "—" : (typeof v === "number" && v <= 1 ? Math.round(v * 100) + "%" : v);
  const rows = runs.slice(0, 8).map((r) => {
    const cls = r.run_id === currentRunId ? ' class="sel"' : "";
    return `<tr data-run="${r.run_id}"${cls}>` +
      `<td>${r.task || "-"}</td><td>${r.real ? "real" : "mock"}</td>` +
      `<td>${r.reward != null ? r.reward : "—"}</td><td>${fmtEval(r.eval)}</td>` +
      `<td>${r.latency_p50_ms != null ? r.latency_p50_ms + " ms" : "—"}</td>` +
      `<td>${r.total_s != null ? mmss(r.total_s) : "—"}</td></tr>`;
  }).join("");
  el.innerHTML = `${head}<table class="rtable"><thead><tr><th>task</th><th>mode</th><th>reward</th><th>eval</th><th>deploy p50</th><th>time</th></tr></thead><tbody>${rows}</tbody></table>`;
  el.querySelectorAll("tr[data-run]").forEach((tr) => tr.onclick = () => {
    currentRunId = tr.getAttribute("data-run");
    document.getElementById("run-select").value = currentRunId;
    poll();
  });
}

async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(r.status);
  return r.json();
}

async function refreshRuns(selectNewest = false) {
  let runs;
  try { runs = await getJSON("/api/runs"); } catch (e) { return; }
  const sel = $("#run-select");
  const prev = currentRunId;
  sel.innerHTML = runs.map((r) => `<option value="${r.run_id}">${r.run_id}  (iter ${r.iteration})</option>`).join("");
  renderRecent(runs);
  if (runs.length === 0) { render(null); return; }
  let pick = null;
  if (pendingRunPrev) {                       // a run was just launched — grab the new id
    const fresh = runs.find((r) => !pendingRunPrev.has(r.run_id));
    if (fresh) { pick = fresh.run_id; pendingRunPrev = null; }
  }
  if (!pick) pick = selectNewest ? runs[0].run_id
    : (prev && runs.some((r) => r.run_id === prev)) ? prev : runs[0].run_id;
  currentRunId = pick;
  sel.value = currentRunId;
}

function statusClass(s) {
  if (!s) return "pending";
  if (s.indexOf("skip") === 0) return "skipped";
  return s;
}

function sparkline(curve) {
  if (!curve || !curve.length) return "";
  const ys = curve.map((p) => p[1]);
  const max = Math.max(...ys), min = Math.min(...ys), span = max - min || 1;
  const w = 140, h = 34;
  const pts = curve.map((p, i) => {
    const x = (i / (curve.length - 1)) * w;
    const y = h - ((p[1] - min) / span) * (h - 4) - 2;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  return `<svg class="spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><polyline points="${pts}" fill="none" stroke="#1d9e75" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}

function card(title, valueHTML, sub) {
  return `<div class="c"><div class="h"><span>${title}</span></div><div class="v">${valueHTML}</div>${sub ? `<div class="sub">${sub}</div>` : ""}</div>`;
}

function render(m) {
  if (!m) {
    $("#meta").innerHTML = "";
    $("#ring").innerHTML = "";
    $("#belt").innerHTML = "";
    $("#cards").innerHTML = '<div class="empty">No runs yet. Pick a task and hit “Run loop”.</div>';
    $("#history").innerHTML = "";
    return;
  }
  const byStage = {};
  (m.reports || []).forEach((r) => { byStage[r.stage] = r; });

  const realTag = (m.real_stages && m.real_stages.length)
    ? `<span>real: <b>${m.real_stages.join(", ")}</b></span>`
    : `<span>mode <b>${m.mode}</b></span>`;
  $("#meta").innerHTML =
    `<span><b>${m.task_label || m.task}</b></span>` +
    `<span>iteration <b>${m.iteration}</b></span>` +
    realTag +
    `<span>run <b>${m.run_id}</b></span>`;

  $("#ring").innerHTML = (m.order || []).map((name, i) => {
    const st = m.stages[name] || "pending";
    return `<div class="stage ${statusClass(st)}"><div class="n">stage ${i + 1}</div>` +
      `<div class="name">${name}</div><div class="st">${st.replace("-", " ")}</div>` +
      `<div class="tm" data-tm="${name}">${stageElapsed(m, name)}</div></div>`;
  }).join("");

  renderSummary(m, byStage);
  renderTiming(m);
  lastManifest = m;
  renderStatus(m);
  setButton(m);

  const sig = JSON.stringify(m.stages) + "|" + m.iteration;
  const auto = document.getElementById("autosnap");
  if (auto && auto.checked && prevSig !== null && sig !== prevSig && !snapping) {
    doCapture(`${m.run_id || "run"}__autosnap-${String(++autoSnapN).padStart(2, "0")}`);
  }
  prevSig = sig;

  if (auto && auto.checked && m.run_id) {
    if (isActive(m)) { seenActive.add(m.run_id); }
    else if (seenActive.has(m.run_id) && autoExportedRun !== m.run_id) {
      autoExportedRun = m.run_id;   // once per run, on the running→complete edge
      autoExportOnComplete(m);
    }
  }

  const armed = !!m.next;
  $("#belt").className = "belt" + (armed ? " armed" : "");
  $("#belt").innerHTML = armed
    ? `↩ return belt armed — ${m.next.suggest}`
    : "↩ return belt — deploy writes next_run to close the loop";

  const lp = $("#live-panel");
  if (m.livestream) {
    lp.innerHTML = `<div class="live-note"><b>Live view on.</b> This run streams over WebRTC — open the <b>Isaac Sim WebRTC Streaming Client</b> and connect to your server host while a sim stage is running. (Host address hidden; in-browser embedding needs the Docker web-viewer — a later add.)</div>`;
  } else {
    lp.innerHTML = "";
  }

  const cap = byStage.capture, sim = byStage.simulate, tr = byStage.train, va = byStage.validate, de = byStage.deploy;
  const cards = [];
  if (cap) {
    const skip = cap.status.indexOf("skip") === 0;
    const val = skip ? "skipped (RL)"
      : cap.metrics.seed_demos != null ? `${cap.metrics.seed_demos} seed demos`
      : cap.metrics.after_mimic != null ? `${cap.metrics.after_mimic} trajectories` : "demos captured";
    const sub = skip ? cap.metrics.reason
      : cap.metrics.source ? `${cap.metrics.format || "demos"} · ${cap.metrics.source}` : cap.metrics.format;
    cards.push(stageCardHTML("capture", "Capture", val, sub, cap));
  }
  if (sim) {
    let val, sub;
    if (sim.metrics.generated_demos != null || sim.metrics.synthesizer) {
      val = `${sim.metrics.generated_demos != null ? sim.metrics.generated_demos : (sim.metrics.generation_num_trials || "")} demos`;
      sub = `Mimic · ${sim.metrics.gen_envs || "?"} envs`;
    } else {
      val = `${sim.metrics.num_envs} envs`;
      sub = `DR scale ${sim.metrics.dr_scale}` + (sim.metrics.synthetic_samples ? ` · ${sim.metrics.synthetic_samples} synthetic` : "");
    }
    cards.push(stageCardHTML("simulate", "Simulate &amp; Synthesize", val, sub, sim));
  }
  if (tr) {
    let val, sub;
    if (tr.metrics.final_reward != null) {
      val = `reward ${tr.metrics.final_reward}` + sparkline(tr.metrics.reward_curve);
      sub = `${tr.metrics.algo} · ${tr.metrics.wall_clock_s != null ? tr.metrics.wall_clock_s + "s" : ""}`;
    } else {
      const bs = tr.metrics.best_success_rate;
      val = bs != null ? `BC success ${Math.round(bs * 100)}%` : "BC trained";
      sub = `${tr.metrics.framework || "robomimic"}`;
    }
    cards.push(stageCardHTML("train", "Train", val, sub, tr));
  }
  if (va) {
    const val = (va.metrics.eval_reward != null) ? `eval reward ${va.metrics.eval_reward}`
      : (va.metrics.success_rate != null) ? `${Math.round(va.metrics.success_rate * 100)}% success`
      : "eval complete";
    const videoArt = (va.artifacts || []).find((a) => a.kind === "video" && a.path);
    const vlink = videoArt ? ` · <a href="/api/artifact?path=${encodeURIComponent(videoArt.path)}" target="_blank" rel="noopener">▶ video</a>` : "";
    cards.push(stageCardHTML("validate", "Validate", val,
      `${va.metrics.episodes || "?"} episodes${vlink} · safety-certified: ${va.metrics.safety_certified}`, va));
  }
  if (de) {
    const val = (de.metrics.latency_p50_ms != null) ? `${de.metrics.latency_p50_ms} ms/step p50`
      : (de.metrics.note || "deployed");
    const p99 = de.metrics.latency_p99_ms != null ? ` · p99 ${de.metrics.latency_p99_ms}ms` : "";
    cards.push(stageCardHTML("deploy", "Deploy", val, `${de.metrics.export_format || "-"}${p99} · on-robot: ${de.metrics.on_robot}`, de));
  }
  $("#cards").innerHTML = cards.join("") || '<div class="empty">Running…</div>';
  renderDataflow(m);

  const hist = m.history || [];
  $("#history").innerHTML = hist.length > 1
    ? `<h3>flywheel — success rate across iterations</h3>` + hist.map((h) => {
        const pct = h.success_rate ? Math.round(h.success_rate * 100) : 0;
        return `<div class="hrow"><span>iter ${h.iteration}</span><div class="hbar"><span style="width:${pct}%"></span></div><span>${pct}%</span></div>`;
      }).join("")
    : "";
}

async function poll() {
  if (currentRunId) {
    try { render(await getJSON("/api/runs/" + currentRunId)); } catch (e) { /* run may be mid-write */ }
  }
}

document.querySelectorAll(".reset").forEach((b) => b.addEventListener("click", () => {
  const t = document.getElementById(b.dataset.target);
  if (t) t.value = b.dataset.default;
}));
document.getElementById("cards").addEventListener("click", (e) => {
  if (e.target.closest("a")) return;
  const c = e.target.closest(".expandable");
  if (!c) return;
  const n = c.dataset.stage;
  expanded.has(n) ? expanded.delete(n) : expanded.add(n);
  if (lastManifest) render(lastManifest);
});
document.getElementById("dataflow").addEventListener("click", (e) => {
  if (e.target.closest(".dftoggle")) { dataflowOpen = !dataflowOpen; if (lastManifest) render(lastManifest); }
});
document.getElementById("recent").addEventListener("click", (e) => {
  if (e.target.closest(".rctoggle")) { recentOpen = !recentOpen; renderRecent(lastRuns); }
});
document.getElementById("snap-btn").addEventListener("click", () => snapshot(document.getElementById("snap-mode").value));
document.getElementById("report-btn").addEventListener("click", () => buildReportPDF(lastManifest));
document.getElementById("video-btn").addEventListener("click", () => {
  const reports = (lastManifest && lastManifest.reports) || [];
  const va = reports.find((r) => r.stage === "validate");
  const v = va && (va.artifacts || []).find((a) => a.kind === "video" && a.path);
  if (!v) { alert("No rollout video for this run yet."); return; }
  const a = document.createElement("a");
  a.href = `/api/artifact?path=${encodeURIComponent(v.path)}&name=${encodeURIComponent(runId() + "__rollout.mp4")}&dl=1`;
  a.click();
});
$("#run-select").addEventListener("change", (e) => { currentRunId = e.target.value; poll(); });
$("#run-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = $("#run-btn");
  btn.disabled = true;
  btn.textContent = "Running…";
  document.getElementById("runstatus").className = "runstatus active";
  document.getElementById("runstatus").innerHTML = `<span class="pulse"></span> starting…`;
  pendingRunPrev = new Set(Array.from(document.querySelectorAll("#run-select option")).map((o) => o.value));
  const real = $("#trainmode").value === "real";
  await fetch("/api/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      task: $("#task").value,
      mode: "mock",
      real_stages: real ? "capture,simulate,train,validate,deploy" : "",
      livestream: $("#live").checked,
      iterations: Number($("#iterations").value),
      num_envs: $("#envs").value ? Number($("#envs").value) : "",
      max_iterations: $("#trainiters").value ? Number($("#trainiters").value) : "",
      capture_source: $("#capture-source") ? $("#capture-source").value : "",
      generation_num_trials: $("#trials") && $("#trials").value ? Number($("#trials").value) : "",
    }),
  });
  setTimeout(() => { refreshRuns(); poll(); }, 1200);
});

(async function init() {
  try { config = await getJSON("/api/config"); } catch (e) { /* keep defaults */ }
  try {
    const tasks = await getJSON("/api/tasks");
    if (tasks && tasks.length) {
      $("#task").innerHTML = tasks.map((t) =>
        `<option value="${t.key}">${t.key}${t.kind === "manipulation" ? " (manip)" : ""}</option>`).join("");
    }
  } catch (e) { /* keep static options */ }
  await refreshRuns(true);
  poll();
  timer = setInterval(poll, 1500);
  setInterval(() => refreshRuns(), 2500);   // keep the run list fresh; auto-selects a just-launched run
  setInterval(() => {
    if (!lastManifest) return;
    renderStatus(lastManifest);
    setButton(lastManifest);
    (lastManifest.order || []).forEach((name) => {
      const t = (lastManifest.timings || {})[name];
      if (t && t.started && !t.ended) {
        const el = document.querySelector(`[data-tm="${name}"]`);
        if (el) el.textContent = stageElapsed(lastManifest, name);
      }
    });
  }, 1000);
})();
