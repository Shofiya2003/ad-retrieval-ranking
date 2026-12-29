// Status page for the serving layer. No build step and no dependencies:
// plain DOM and hand-drawn SVG charts, so the page ships inside the Go binary.
"use strict";

const $ = (sel) => document.querySelector(sel);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 1) => (v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
const fmtInt = (v) => (v == null ? "–" : Math.round(v).toLocaleString());
const pctf = (v, d = 1) => (v == null ? "–" : (v * 100).toFixed(d) + "%");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// The SLO: SLO_SHARE of requests answered within the request deadline.
const SLO_SHARE = 0.99;

let system = null;   // last /debug/system
let evalData = null; // /debug/eval, kept to re-render once the config is known
const deadlineMS = () => (system ? parseDuration(system.request.deadline) : 100);

function parseDuration(s) {
  // Go durations as the config marshals them: "100ms", "2s", "1m30s".
  let ms = 0;
  for (const [, n, u] of String(s).matchAll(/([\d.]+)(ms|us|µs|s|m|h)/g)) {
    ms += Number(n) * { h: 3600e3, m: 60e3, s: 1e3, ms: 1, us: 1e-3, "µs": 1e-3 }[u];
  }
  return ms;
}

async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  const text = await r.text();
  let body = null;
  try { body = text ? JSON.parse(text) : null; } catch { body = { error: text }; }
  if (!r.ok) {
    const msg = body?.error?.message || body?.error || r.statusText;
    throw Object.assign(new Error(typeof msg === "string" ? msg : JSON.stringify(msg)), { status: r.status });
  }
  return body;
}

// ---------- charts ----------

// lineChart draws series of [x, y] points. opts: {xMax, hline: {y, label}, yFmt}
function lineChart(el, series, opts = {}) {
  if (!series.some((s) => s.points.length)) {
    el.innerHTML = `<div class="empty">Press Run to start a test</div>`;
    return;
  }
  const W = el.clientWidth || 400, H = el.clientHeight || 180;
  const m = { l: 44, r: 10, t: 8, b: 20 };
  const pts = series.flatMap((s) => s.points);
  const xMax = opts.xMax ?? Math.max(1, ...pts.map((p) => p[0]));
  const yMax = niceCeil(Math.max(1, ...pts.map((p) => p[1]), opts.hline ? opts.hline.y * 1.15 : 0));
  const x = (v) => m.l + (v / xMax) * (W - m.l - m.r);
  const y = (v) => H - m.b - (v / yMax) * (H - m.t - m.b);
  const yf = opts.yFmt || fmtInt;
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img"><g class="grid">`;
  for (let i = 0; i <= 4; i++) {
    const v = (yMax * i) / 4;
    svg += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}"/><text x="${m.l - 6}" y="${y(v) + 3}" text-anchor="end">${yf(v)}</text>`;
  }
  svg += `</g>`;
  for (let i = 0; i <= 4; i++) {
    const v = (xMax * i) / 4;
    svg += `<text x="${x(v)}" y="${H - 5}" text-anchor="middle">${fmt(v, xMax < 8 ? 1 : 0)}s</text>`;
  }
  if (opts.hline) {
    svg += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(opts.hline.y)}" y2="${y(opts.hline.y)}" stroke="${css("--bad")}" stroke-dasharray="4 4"/>`;
    svg += `<text x="${W - m.r}" y="${y(opts.hline.y) - 4}" text-anchor="end" style="fill:${css("--bad")}">${esc(opts.hline.label)}</text>`;
  }
  for (const s of series) {
    if (!s.points.length) continue;
    const d = s.points.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(Math.min(p[1], yMax)).toFixed(1)}`).join("");
    svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round"/>`;
    const last = s.points[s.points.length - 1];
    svg += `<circle cx="${x(last[0])}" cy="${y(Math.min(last[1], yMax))}" r="3" fill="${s.color}"/>`;
  }
  el.innerHTML = svg + `</svg>`;
}

function niceCeil(v) {
  if (v <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  for (const f of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (f * p >= v) return f * p;
  return 10 * p;
}

function kpi(label, value, unit = "", cls = "") {
  return `<div class="kpi"><div class="v ${cls}">${value}<small>${unit}</small></div><div class="l">${label}</div></div>`;
}

function table(head, rows, opts = {}) {
  let h = `<div class="scroll"><table><thead><tr>${head.map((c, i) => `<th class="${i ? "num" : ""}">${c}</th>`).join("")}</tr></thead><tbody>`;
  rows.forEach((r, ri) => { h += `<tr class="${opts.hl?.(ri) ? "hl" : ""}">${r.map((c, i) => `<td class="${i ? "num" : ""}">${c}</td>`).join("")}</tr>`; });
  return h + `</tbody></table></div>`;
}

// ---------- 1. try a query ----------

const EXAMPLES = ["waterproof hiking boots", "how do I lower my tax bill", "noise cancelling headphones for flights",
  "gift for a cat owner", "spanish lessons", "redi whip cream", "what's the weather tomorrow"];

// Similarity bands, from the human-labelled Amazon queries: the median
// exact match scores 0.52 and the median irrelevant product 0.36.
function band(sim) {
  if (sim >= 0.6) return ["strong", "strong match"];
  if (sim >= 0.5) return ["ok", "good match"];
  return ["weak", "weak match"];
}

// A request's time, split into the stages a person cares about.
function stageParts(t) {
  return [
    ["Waiting for a batch", t.queue, "--s5"],
    ["Network (gRPC)", t.transport, "--s4"],
    ["Embedding the query", t.embed, "--s1"],
    ["HNSW search", t.search, "--s2"],
    ["Other", Math.max(0, t.total - t.queue - t.transport - t.embed - t.search), "--s3"],
  ];
}

function stageBar(parts, total) {
  const bar = parts.map(([l, v, c]) => `<span style="width:${(v / total) * 100}%;background:${css(c)}" title="${l}: ${fmt(v, 1)} ms"></span>`).join("");
  const key = parts.map(([l, v, c]) => `<span><i style="background:${css(c)}"></i>${l} <b>${fmt(v, 1)}</b> ms</span>`).join("");
  return `<div class="stagebar">${bar}</div><div class="stagekey">${key}</div>`;
}

async function runQuery(e) {
  e?.preventDefault();
  const out = $("#query-out");
  const query = $("#q").value.trim();
  if (!query) return;
  out.innerHTML = `<p class="note">Searching…</p>`;
  try {
    const r = await getJSON("/v1/rank", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, k: Number($("#k").value) || 5, include_text: true }),
    });
    const t = r.timings_ms;
    let html = `<div class="query-meta"><span>Answered in <b>${fmt(t.total, 1)} ms</b></span></div>`;
    if (t.queue != null) html += stageBar(stageParts(t), t.total);
    if (r.text_error) html += `<div class="callout warn">Couldn't load the ads' text (${esc(r.text_error)}); showing ids.</div>`;
    if (!r.ads.length) {
      html += `<div class="callout warn">No ad is relevant enough to show (all below the ${system?.ranking.min_similarity ?? "minimum"} similarity cutoff). For an off-topic query, showing nothing is the right answer.</div>`;
    } else {
      html += `<div class="ads">` + r.ads.map((a, i) => {
        const [cls, label] = band(a.similarity);
        const width = Math.max(4, Math.min(100, ((a.similarity - 0.3) / 0.6) * 100));
        return `<div class="ad"><div class="rank">${i + 1}</div>
          <div><div class="headline">${esc(a.headline || a.ad_id)}</div>
            ${a.description ? `<div class="desc">${esc(a.description)}</div>` : ""}
            <div class="sub2">${esc(a.category || "real Amazon product")} · ${esc(a.advertiser_id)} · <span class="mono">${esc(a.ad_id)}</span></div></div>
          <div class="meta"><span class="tag ${cls}">${label}</span> <span class="mono">${fmt(a.similarity, 2)}</span>
            <div class="meter"><span style="width:${width}%;background:${css(cls === "strong" ? "--good" : cls === "ok" ? "--accent" : "--warn")}"></span></div>
            bid $${fmt(a.bid_cpm_usd, 2)} · score ${fmt(a.score, 2)}</div></div>`;
      }).join("") + `</div>`;
      html += `<p class="note small">Similarity: ≥ 0.60 strong · 0.50–0.60 good · below 0.50 weak. On human-labelled Amazon queries the typical exact match scores 0.52 and the typical irrelevant product 0.36. Score = similarity × bid, so a higher bid can outrank a closer match.</p>`;
    }
    out.innerHTML = html;
  } catch (err) {
    out.innerHTML = `<p class="err">${err.status ?? ""} ${esc(err.message)}</p>`;
  }
}

// ---------- 2. load test ----------

const runs = []; // finished runs in this page, as summaries
let polling = false;
let stopSweep = false;

function renderLoad(state) {
  const pts = state.points || [];
  const s = state.summary;
  const live = pts.slice(-4);
  const okps = s ? s.ok_per_s : live.length ? avg(live.map((p) => p.ok_per_s)) : null;
  const p99 = s ? s.p99_ms : live.length ? Math.max(...live.map((p) => p.p99_ms)) : null;
  const onTime = s ? s.ok_share : share(pts);
  const dl = deadlineMS();
  const met = onTime != null && onTime >= SLO_SHARE;
  $("#load-kpis").innerHTML =
    kpi("requests answered / second", fmtInt(okps)) +
    kpi("p99: the slowest 1% take this long", fmt(p99, 0), p99 == null ? "" : " ms", p99 > dl ? "bad" : "") +
    kpi(`answered within ${fmtInt(dl)} ms (SLO: ${SLO_SHARE * 100}%)`, onTime == null ? "–" : pctf(onTime), onTime == null ? "" : met ? "  ✓ SLO met" : "  ✗ SLO missed", onTime == null ? "" : met ? "good" : "bad");

  const xMax = state.seconds || 10;
  lineChart($("#chart-tput"), [{ color: css("--s1"), points: pts.map((p) => [p.t, p.ok_per_s]) }], { xMax });
  lineChart($("#chart-lat"), [{ color: css("--s2"), points: pts.map((p) => [p.t, p.p99_ms]) }],
    { xMax, hline: { y: dl, label: `deadline ${fmtInt(dl)} ms` }, yFmt: (v) => fmt(v, 0) });
}

const avg = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
function share(pts) {
  const ok = pts.reduce((n, p) => n + (p.statuses?.["200"] || 0), 0);
  const all = pts.reduce((n, p) => n + Object.values(p.statuses || {}).reduce((a, b) => a + b, 0), 0);
  return all ? ok / all : null;
}

function renderRuns() {
  if (!runs.length) return;
  const sorted = [...runs].sort((a, b) => a.clients - b.clients);
  const best = runs.filter((r) => r.ok_share >= SLO_SHARE).sort((a, b) => b.ok_per_s - a.ok_per_s)[0];
  $("#verdict").innerHTML = best
    ? `<div class="verdict"><span class="big">${fmtInt(best.ok_per_s)} requests/s</span><span>is the most this server handled while meeting the SLO (at ${best.clients} clients), out of the runs on this page.</span></div>`
    : `<div class="verdict"><span>No run on this page met the SLO yet. Try fewer clients.</span></div>`;
  $("#runs").innerHTML = table(["Clients", "Requests / s", "p99", "Within deadline", "SLO"], sorted.map((r) => [
    r.clients, `<b>${fmtInt(r.ok_per_s)}</b>`, `${fmt(r.p99_ms, 0)} ms`, pctf(r.ok_share),
    r.ok_share >= SLO_SHARE ? `<span class="good">✓ met</span>` : `<span class="bad">✗ missed</span>`,
  ]));
}

function setBusy(busy, msg = "") {
  $("#run").disabled = busy; $("#sweep").disabled = busy; $("#stop").disabled = !busy;
  $("#load-status").textContent = msg;
}

async function startRun(clients, seconds, label) {
  await getJSON("/debug/load", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ clients, seconds }) });
  setBusy(true, label);
  return pollLoad();
}

async function pollLoad() {
  polling = true;
  try {
    for (;;) {
      const st = await getJSON("/debug/load");
      renderLoad(st);
      if (!st.running) {
        if (st.summary) { runs.push(st.summary); renderRuns(); }
        if (st.error) $("#load-status").textContent = st.error;
        return st;
      }
      await sleep(500);
    }
  } finally { polling = false; }
}

async function onRun() {
  try {
    const c = Number($("#clients").value), s = Number($("#seconds").value);
    await startRun(c, s, `running: ${c} clients for ${s} s…`);
    setBusy(false);
  } catch (err) { setBusy(false, err.message); }
}

async function onSweep() {
  stopSweep = false;
  const steps = [1, 8, 32, 64, 128, 256];
  try {
    for (const [i, c] of steps.entries()) {
      if (stopSweep) break;
      await startRun(c, 5, `finding capacity (${i + 1}/${steps.length}): ${c} clients…`);
      await sleep(800); // let queues drain so one step doesn't bleed into the next
    }
    setBusy(false, stopSweep ? "stopped" : "done");
  } catch (err) { setBusy(false, err.message); }
}

async function onStop() {
  stopSweep = true;
  await fetch("/debug/load", { method: "DELETE" });
}

// ---------- 3. live system ----------

function renderChips(s) {
  const up = s.replicas.filter((r) => r.in_rotation).length;
  $("#chips").innerHTML = [
    s.mode === "batched" ? `<span class="chip ${up === s.replicas.length ? "ok" : "down"}">${up}/${s.replicas.length} replicas up</span>` : `<span class="chip">${esc(s.mode)}</span>`,
    s.ads ? `<span class="chip">${fmtInt(s.ads)} ads</span>` : "",
    `<span class="chip">SLO: ${SLO_SHARE * 100}% within ${esc(s.request.deadline)}</span>`,
  ].join("");
}

function renderSystem(s) {
  if (s.mode !== "batched") {
    $("#system-out").innerHTML = `<p class="note">Running ${esc(s.mode)}: replica and batch details are only available with the batcher.</p>`;
    return;
  }
  const st = s.stats;
  const groups = Object.fromEntries((s.timings?.groups || []).map((g) => [g.outcome, g]));
  const total = Object.values(groups).reduce((n, g) => n + g.count, 0);
  const ok = groups.ok?.count || 0;

  let html = `<div class="replicas">`;
  for (const r of s.replicas) {
    const slots = Array.from({ length: r.max_inflight }, (_, i) => `<span class="${i < r.inflight ? "busy" : ""}"></span>`).join("");
    html += `<div class="replica"><div class="name">${esc(r.name)}<span class="chip ${r.in_rotation ? "ok" : "down"}">${r.in_rotation ? "up" : "down"}</span></div>
      <div class="slots" title="batches being processed">${slots}</div>
      <div class="note">${r.inflight} of ${r.max_inflight} batches busy · up to ${r.max_batch} queries each</div></div>`;
  }
  html += `</div><div class="kpis three">` +
    kpi("requests waiting for a batch now", fmtInt(s.queued)) +
    kpi("queries per batch, on average", fmt(st.batches ? st.queries / st.batches : 0, 1)) +
    kpi("answered within the deadline (since the last test)", total ? pctf(ok / total) : "–", "", total && ok / total < SLO_SHARE ? "bad" : "") +
    `</div>`;

  const g = groups.ok;
  if (g) {
    const p = Object.fromEntries(g.stages.map((x) => [x.stage, x.p50]));
    const p99 = g.stages.find((x) => x.stage === "total")?.p99;
    html += `<h3>Where a typical request's time goes (median ${fmt(p.total, 1)} ms, p99 ${fmt(p99, 0)} ms)</h3>`;
    html += stageBar(stageParts({ total: p.total, queue: p.queue, transport: p.transport, embed: p.embed, search: p.search }), p.total);
    html += `<p class="note small">Embedding and search times are for the whole batch the request travelled in.</p>`;
  }
  $("#system-out").innerHTML = html;
}

async function pollSystem() {
  for (;;) {
    try {
      const first = !system;
      system = await getJSON("/debug/system");
      if (first) {
        $("#slo-text").textContent = `${SLO_SHARE * 100}% of requests answered within ${system.request.deadline}.`;
        if (evalData) renderOffline(evalData);
      }
      renderChips(system);
      renderSystem(system);
    } catch {
      $("#chips").innerHTML = `<span class="chip down">server unreachable</span>`;
    }
    await sleep(1000);
  }
}

// ---------- 4. quality & speed ----------

function stat(title, big, from, text) {
  return `<div class="stat"><h4>${title}</h4><div class="big">${from != null ? `<span class="from">${from}</span>` : ""}${big}</div><p>${text}</p></div>`;
}

function renderOffline(e) {
  const cards = [];
  if (e.coherence) {
    const [o, n] = Object.keys(e.coherence).sort().map((k) => e.coherence[k]);
    if (o && n && o.names_other_product_rate != null) {
      cards.push(stat("Generated ads whose description is about a different product than the headline",
        pctf(n.names_other_product_rate, 0), pctf(o.names_other_product_rate, 0),
        `Fixed generator. Headline and description now agree: their similarity went from ${fmt(o.headline_description_cosine["50"], 2)} to ${fmt(n.headline_description_cosine["50"], 2)}.`));
    }
  }
  const b = e.bench;
  if (b) {
    const q = b.quality.esci;
    cards.push(stat("HNSW finds the same top 10 as exact search", pctf(q.hnsw["recall@10"]), null,
      `On ${fmtInt(q.queries)} real Amazon searches (${pctf(q["fallback_0.4"]["recall@10"])} with the exact-search fallback). Search takes ${fmt(b.latency.hnsw_k10.p50_us / 1000, 1)} ms vs ${fmt(b.latency.exact_k10.p50_us / 1000, 1)} ms for exact search over ${fmtInt(b.config.count)} ads.`));
  }
  if (e.similarity) {
    const [o, , n] = Object.values(e.similarity);
    if (o && n) {
      cards.push(stat("How similar the best ad is to a product query", fmt(n.product_queries_top1_similarity.p50, 2), fmt(o.product_queries_top1_similarity.p50, 2),
        `Median over 78 hand-written product queries. For off-catalogue queries it rose from ${fmt(o.other_queries_top1_similarity.p50, 2)} to ${fmt(n.other_queries_top1_similarity.p50, 2)}, thanks to the real Amazon products.`));
    }
  }
  let html = cards.length ? `<div class="stats">${cards.join("")}</div>` : "";

  if (b) {
    const names = { esci: "Real Amazon searches", unseen: "Unseen Amazon searches", product: "Hand-written product queries", other: "Off-catalogue queries", headline: "Ad headlines as queries" };
    html += `<details><summary>HNSW accuracy by query set</summary>` + table(["Query set", "Queries", "Same top 10 as exact", "With exact fallback"],
      Object.entries(b.quality).map(([k, v]) => [names[k] || k, fmtInt(v.queries), pctf(v.hnsw["recall@10"]), pctf(v["fallback_0.4"]?.["recall@10"])])) +
      `<p class="note small">Settings: M=${b.config.m}, ef_construction=${b.config.ef_construction}, ef_search=${b.config.ef_search}. The fallback searches exactly when HNSW's best score is below 0.40.</p></details>`;

    const L = b.latency, T = b.throughput_qps;
    html += `<details><summary>Speed of one Python replica</summary>` + table(["", "Time per query", "Queries / s"], [
      ["Embed + search, one query at a time", `${fmt(L.embed_plus_hnsw_batch1.p50_us / 1000, 1)} ms`, fmtInt(T.embed_plus_hnsw_batch1_1t)],
      ["Embed in a batch of 32, then search", `${fmt(L.embed_batch32_per_query_us / 1000 + L.hnsw_k10.p50_us / 1000, 1)} ms`, `${fmtInt(T.embed_plus_hnsw_batch32_1t)} (1 thread) · ${fmtInt(T.embed_plus_hnsw_batch32_8t)} (8 threads)`],
      ["HNSW search only", `${fmt(L.hnsw_k10.p50_us / 1000, 1)} ms`, fmtInt(T.hnsw_search_batch1_8t) + " (8 threads)"],
    ]) + `<p class="note small">Embedding is most of the cost, which is why the server batches queries. Memory: ${fmtInt(b.memory.rss_final_mb)} MB per replica, including the model and index.</p></details>`;
  }

  const r = e.relevance;
  if (r?.cutoffs) {
    const current = system?.ranking.min_similarity;
    const rows = r.cutoffs.filter((c) => c.cutoff >= 0.35 && c.cutoff <= 0.6);
    html += `<details><summary>Choosing the similarity cutoff (now ${current ?? "?"})</summary>` + table(
      ["Cutoff", "Relevance (nDCG@10)", "Unseen queries left with no ads", "Irrelevant ads still shown"],
      rows.map((c) => [fmt(c.cutoff, 2), fmt(c["ndcg@10"], 3), pctf(c.unseen_queries_with_no_ads, 0), pctf(c.irrelevant_ads_kept, 0)]),
      { hl: (i) => current != null && Math.abs(rows[i].cutoff - current) < 1e-9 }) +
      `<p class="note small">From ${fmtInt(r.queries)} human-labelled Amazon queries. A higher cutoff shows fewer irrelevant ads but leaves more queries with nothing.</p></details>`;
  }
  $("#offline-out").innerHTML = html || `<p class="note">No measurements found. Run <code>make bench</code> and <code>make eval</code>.</p>`;
}

// ---------- start ----------

$("#examples").innerHTML = EXAMPLES.map((q) => `<button type="button">${esc(q)}</button>`).join("");
$("#examples").addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") { $("#q").value = e.target.textContent; runQuery(); } });
$("#query-form").addEventListener("submit", runQuery);
$("#run").addEventListener("click", onRun);
$("#sweep").addEventListener("click", onSweep);
$("#stop").addEventListener("click", onStop);
renderLoad({ points: [] });

pollSystem();
getJSON("/debug/eval").then((e) => { evalData = e; renderOffline(e); }).catch((err) => { $("#offline-out").innerHTML = `<p class="err">${esc(err.message)}</p>`; });
// If a run was already going (e.g. the page was reloaded), follow it.
getJSON("/debug/load").then((st) => {
  if (st.running && !polling) { setBusy(true, "following a run in progress…"); pollLoad().then(() => setBusy(false)); }
  else if (st.summary) { renderLoad(st); runs.push(st.summary); renderRuns(); } // the last run, from before this page opened
});
runQuery();
