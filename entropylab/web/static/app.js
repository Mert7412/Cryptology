/* EntropyLab offline dashboard client (vanilla ES2022, zero external dependencies). */
"use strict";

const SHORT_TESTS = {
  monobit: "Monobit",
  block_frequency: "BlockFrq",
  runs: "Runs",
  longest_run: "LongRun",
  matrix_rank: "MatRank",
  spectral: "Spectral",
  non_overlapping_template: "NonOvlp",
  overlapping_template: "Overlap",
  maurer_universal: "Maurer",
  linear_complexity: "LinComp",
  serial: "Serial",
  approximate_entropy: "ApEn",
  cumulative_sums: "Cusum",
  random_excursions: "RandExc",
  random_excursions_variant: "ExcVar",
};

let cachedExperiment = null;

function el(tag, attrs = {}, text = "") {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "className") node.className = v;
    else node.setAttribute(k, v);
  }
  if (text !== "") node.textContent = text;
  return node;
}

async function apiGet(url) {
  const res = await fetch(url);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

async function apiPost(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function drawBitmap(canvas, hexStr) {
  const ctx = canvas.getContext("2d");
  const size = 64;
  const scale = canvas.width / size;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#111827";

  const bytes = new Uint8Array(hexStr.length / 2);
  for (let i = 0; i < bytes.length; i++) {
    bytes[i] = parseInt(hexStr.slice(i * 2, i * 2 + 2), 16);
  }
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const bitIdx = r * size + c;
      const byteIdx = bitIdx >> 3;
      if (byteIdx >= bytes.length) continue;
      const bit = (bytes[byteIdx] >> (7 - (bitIdx & 7))) & 1;
      if (bit) ctx.fillRect(c * scale, r * scale, scale, scale);
    }
  }
}

function renderAutocorrSvg(container, lags) {
  container.replaceChildren();
  if (!lags || !lags.length) return;
  const w = 520, h = 150, pad = 34;
  const maxAbs = Math.max(0.08, ...lags.map((v) => Math.abs(v)));
  const zeroY = h / 2;

  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.style.width = "100%";
  svg.style.maxHeight = "165px";

  const axis = document.createElementNS(ns, "line");
  axis.setAttribute("x1", pad); axis.setAttribute("x2", w - 10);
  axis.setAttribute("y1", zeroY); axis.setAttribute("y2", zeroY);
  axis.setAttribute("stroke", "#64748b"); axis.setAttribute("stroke-dasharray", "4,3");
  svg.appendChild(axis);

  const pts = lags.map((v, idx) => {
    const x = pad + (idx / Math.max(1, lags.length - 1)) * (w - pad - 14);
    const y = zeroY - (v / maxAbs) * (h * 0.4);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");

  const poly = document.createElementNS(ns, "polyline");
  poly.setAttribute("fill", "none");
  poly.setAttribute("stroke", "var(--accent)");
  poly.setAttribute("stroke-width", "2.2");
  poly.setAttribute("points", pts);
  svg.appendChild(poly);

  for (const [lbl, yPos] of [[`+${maxAbs.toFixed(2)}`, 14], ["0.00", zeroY + 4], [`-${maxAbs.toFixed(2)}`, h - 6]]) {
    const t = document.createElementNS(ns, "text");
    t.setAttribute("x", pad - 4); t.setAttribute("y", yPos);
    t.setAttribute("text-anchor", "end"); t.setAttribute("font-size", "10");
    t.setAttribute("fill", "var(--muted)");
    t.textContent = lbl;
    svg.appendChild(t);
  }
  container.appendChild(svg);
}

function makeKpis(container, items) {
  container.replaceChildren();
  for (const [label, value] of items) {
    const card = el("div", { className: "kpi" });
    card.append(el("div", { className: "kpi-label" }, label), el("div", { className: "kpi-value" }, value));
    container.appendChild(card);
  }
}

/* -------------------- Tab 1: Full Experiment Overview -------------------- */

async function loadExperiment() {
  try {
    const res = await apiGet("/api/experiment");
    if (!res.available) {
      document.getElementById("expEmpty").classList.remove("hidden");
      document.getElementById("expMeta").textContent = "No experiment_results.json generated yet.";
      return;
    }
    cachedExperiment = res.data;
    document.getElementById("downloadJsonBtn").disabled = false;
    document.getElementById("expContent").classList.remove("hidden");

    const meta = res.data.metadata;
    document.getElementById("expMeta").textContent =
      `${meta.num_streams} streams × ${meta.num_bits_per_stream.toLocaleString()} bits/generator ` +
      `(${(meta.total_bits_tested / 1e9).toFixed(2)} Gbits total) · ${meta.cpu_model} · Python ${meta.python_version}`;

    const fullPass = res.data.nist_800_22.filter((e) => e.tests_passed === e.tests_total).length;
    makeKpis(document.getElementById("expKpis"), [
      ["Generators Evaluated", String(res.data.nist_800_22.length)],
      ["Full 15/15 NIST Pass", `${fullPass} / ${res.data.nist_800_22.length}`],
      ["Total Bits Tested", `${(meta.total_bits_tested / 1e9).toFixed(2)} Gbits`],
      ["Crypto Attacks Verified", `${res.data.crypto_demos.filter((d) => d.succeeded).length} / ${res.data.crypto_demos.length}`],
    ]);

    renderHeatmap(res.data.nist_800_22);
    renderBenchmarkSummary(res.data);
  } catch (err) {
    document.getElementById("expMeta").textContent = `Error: ${err.message}`;
  }
}

function renderHeatmap(entries) {
  const wrap = document.getElementById("heatmapWrap");
  wrap.replaceChildren();
  const table = el("table");
  const thead = el("thead");
  const hrow = el("tr");
  hrow.appendChild(el("th", {}, "Generator"));
  for (const r of entries[0].results) {
    hrow.appendChild(el("th", { className: "num" }, SHORT_TESTS[r.test_id] || r.test_id));
  }
  hrow.appendChild(el("th", { className: "num" }, "Score"));
  thead.appendChild(hrow);
  table.appendChild(thead);

  const tbody = el("tbody");
  for (const entry of entries) {
    const tr = el("tr");
    tr.appendChild(el("td", {}, entry.generator.name));
    for (const r of entry.results) {
      const td = el("td");
      if (r.applicable_sequences === 0) {
        td.className = "heat-cell heat-na";
        td.textContent = "N/A";
      } else {
        const cls = r.overall_passed ? "heat-pass" : (r.pass_proportion >= 0.90 ? "heat-warn" : "heat-fail");
        td.className = `heat-cell ${cls}`;
        const mark = (r.proportion_passed && !r.uniformity_passed) ? "u" : "";
        td.textContent = `${Math.round(r.pass_proportion * 100)}%${mark}`;
        td.title = `${r.name}: pass ${(r.pass_proportion * 100).toFixed(1)}%, P_T=${r.p_value_uniformity.toFixed(4)}`;
      }
      tr.appendChild(td);
    }
    tr.appendChild(el("td", { className: "num" }, `${entry.tests_passed}/${entry.tests_total}`));
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  wrap.appendChild(table);
}

function renderBenchmarkSummary(data) {
  const wrap = document.getElementById("summaryTableWrap");
  wrap.replaceChildren();
  const benchMap = Object.fromEntries(data.benchmarks.map((b) => [b.generator.id, b]));
  const table = el("table");
  const thead = el("thead");
  const hr = el("tr");
  for (const h of ["Generator", "Category", "Throughput (MB/s)", "Shannon H1", "MCV H∞ (B)", "Ones P(1)", "RCT / APT", "NIST"]) {
    hr.appendChild(el("th", {}, h));
  }
  thead.appendChild(hr);
  table.appendChild(thead);

  const tbody = el("tbody");
  for (const entry of data.nist_800_22) {
    const b = benchMap[entry.generator.id];
    const e = b.entropy_90b;
    const tr = el("tr");
    tr.append(
      el("td", {}, entry.generator.name),
      el("td", {}, entry.generator.category),
      el("td", { className: "num" }, b.throughput_mb_s.toFixed(2)),
      el("td", { className: "num" }, e.shannon_entropy_byte.toFixed(4)),
      el("td", { className: "num" }, e.mcv_min_entropy_byte.toFixed(3)),
      el("td", { className: "num" }, e.ones_ratio.toFixed(5)),
      el("td", {}, `${e.rct_passed ? "PASS" : "FAIL"} / ${e.apt_passed ? "PASS" : "FAIL"}`),
      el("td", { className: "num" }, `${entry.tests_passed}/${entry.tests_total}`),
    );
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  wrap.appendChild(table);
}

/* -------------------- Tab 2: Live NIST & Entropy Lab -------------------- */

async function loadGenerators() {
  const res = await apiGet("/api/generators");
  const sel = document.getElementById("generatorSelect");
  sel.replaceChildren();
  for (const g of res.generators) {
    const opt = el("option", { value: g.id }, `[${g.category}] ${g.name}`);
    sel.appendChild(opt);
  }
  sel.value = "csprng_hash_drbg";
}

async function handleLiveSubmit(evt) {
  evt.preventDefault();
  const btn = document.getElementById("runLiveBtn");
  const status = document.getElementById("liveStatus");
  btn.disabled = true;
  status.textContent = "Running NIST SP 800-22 & SP 800-90B tests...";
  try {
    const mode = document.getElementById("inputMode").value;
    const payload = {
      mode,
      alpha: parseFloat(document.getElementById("alphaInput").value),
    };
    if (mode === "generator") {
      payload.generator_id = document.getElementById("generatorSelect").value;
      payload.bits = parseInt(document.getElementById("bitsSelect").value, 10);
    } else if (mode === "bitstring") {
      payload.bitstring = document.getElementById("customInput").value;
    } else {
      payload.hex_data = document.getElementById("customInput").value;
    }

    const res = await apiPost("/api/test", payload);
    document.getElementById("liveResults").classList.remove("hidden");
    status.textContent = `Completed ${res.source} in ${res.elapsed_ms.toFixed(1)} ms.`;

    const e = res.entropy_90b;
    makeKpis(document.getElementById("liveKpis"), [
      ["NIST Tests Passed", `${res.passed_count} / ${res.applicable_count}`],
      ["Bits Analyzed", res.n_bits.toLocaleString()],
      ["Shannon Entropy", e ? `${e.shannon_entropy_byte.toFixed(4)} b/B` : "N/A"],
      ["MCV Min-Entropy", e ? `${e.mcv_min_entropy_byte.toFixed(3)} b/B` : "N/A"],
      ["Ones Ratio P(1)", e ? e.ones_ratio.toFixed(5) : "N/A"],
    ]);

    drawBitmap(document.getElementById("bitmapCanvas"), res.bitmap_hex);
    if (e) {
      renderAutocorrSvg(document.getElementById("autocorrSvg"), e.autocorrelation_lags);
      const badges = document.getElementById("healthBadges");
      badges.replaceChildren(
        el("span", { className: `badge ${e.rct_passed ? "badge-pass" : "badge-fail"}` }, `RCT: ${e.rct_passed ? "PASS" : "FAIL"} (max ${e.rct_max_run}/${e.rct_cutoff})`),
        el("span", { className: `badge ${e.apt_passed ? "badge-pass" : "badge-fail"}` }, `APT: ${e.apt_passed ? "PASS" : "FAIL"} (max ${e.apt_max_count}/${e.apt_cutoff})`),
        el("span", { className: "badge badge-warn" }, `Markov H∞: ${e.markov_min_entropy_bit.toFixed(3)} b/bit`),
        el("span", { className: "badge badge-warn" }, `Collision H∞: ${e.collision_min_entropy_bit.toFixed(3)} b/bit`),
      );
    }

    const wrap = document.getElementById("liveNistTable");
    wrap.replaceChildren();
    const table = el("table");
    const thead = el("thead");
    const hr = el("tr");
    for (const h of ["§", "NIST Test", "P-Value", "Distribution", "Status"]) hr.appendChild(el("th", {}, h));
    thead.appendChild(hr);
    table.appendChild(thead);

    const tbody = el("tbody");
    for (const t of res.nist_tests) {
      const tr = el("tr");
      const barTd = el("td");
      const track = el("span", { className: "pbar-track" });
      const fill = el("span", { className: `pbar-fill${t.passed ? "" : " fail"}` });
      fill.style.width = `${Math.round((t.applicable ? t.p_value : 0) * 100)}%`;
      track.appendChild(fill);
      barTd.appendChild(track);

      const statusBadge = !t.applicable
        ? el("span", { className: "badge badge-warn" }, "N/A (short n)")
        : el("span", { className: `badge ${t.passed ? "badge-pass" : "badge-fail"}` }, t.passed ? "PASS" : "FAIL");
      const stTd = el("td");
      stTd.appendChild(statusBadge);

      tr.append(
        el("td", {}, t.nist_section),
        el("td", {}, t.name),
        el("td", { className: "num" }, t.applicable ? t.p_value.toFixed(6) : "—"),
        barTd,
        stTd,
      );
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    wrap.appendChild(table);
  } catch (err) {
    status.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

/* -------------------- Tab 3: TRNG Conditioning Lab -------------------- */

async function runJitterAblation() {
  const btn = document.getElementById("runJitterBtn");
  const status = document.getElementById("jitterStatus");
  btn.disabled = true;
  status.textContent = "Harvesting live CPU nanosecond timing jitter across all 3 conditioning stages...";
  try {
    const res = await apiPost("/api/jitter-ablation", { bytes: 8192 });
    document.getElementById("jitterResults").classList.remove("hidden");
    status.textContent = `Captured ${res.sample_bytes.toLocaleString()} bytes per stage.`;

    // Render delta histogram SVG
    const histDiv = document.getElementById("deltaHistSvg");
    histDiv.replaceChildren();
    const hist = res.deltas.histogram;
    const maxCnt = Math.max(1, ...hist.map((d) => d.count));
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 640 160");
    svg.style.width = "100%";
    svg.style.maxHeight = "175px";
    const bw = 580 / Math.max(1, hist.length);
    hist.forEach((d, idx) => {
      const bh = (d.count / maxCnt) * 115;
      const x = 35 + idx * bw + 3;
      const rect = document.createElementNS(ns, "rect");
      rect.setAttribute("x", x.toFixed(1));
      rect.setAttribute("y", (130 - bh).toFixed(1));
      rect.setAttribute("width", Math.max(4, bw - 6).toFixed(1));
      rect.setAttribute("height", bh.toFixed(1));
      rect.setAttribute("fill", "var(--accent)");
      svg.appendChild(rect);

      const lbl = document.createElementNS(ns, "text");
      lbl.setAttribute("x", (x + (bw - 6) / 2).toFixed(1));
      lbl.setAttribute("y", "146");
      lbl.setAttribute("text-anchor", "middle");
      lbl.setAttribute("font-size", "9");
      lbl.setAttribute("fill", "var(--muted)");
      lbl.textContent = `${d.ns}`;
      svg.appendChild(lbl);
    });
    histDiv.appendChild(svg);
    document.getElementById("deltaSummary").textContent =
      `Delta range: min ${res.deltas.min_ns} ns · median ${res.deltas.median_ns} ns · max ${res.deltas.max_ns} ns (${res.deltas.distinct_values} distinct nanosecond bins)`;

    const cards = document.getElementById("jitterCards");
    cards.replaceChildren();
    for (const st of res.stages) {
      const e = st.entropy_90b;
      const card = el("article", { className: "card" });
      card.appendChild(el("h3", {}, st.generator.name));
      const cnv = el("canvas", { width: "192", height: "192" });
      drawBitmap(cnv, st.bitmap_hex);
      card.appendChild(cnv);

      const tbl = el("table", { className: "kv-table" });
      for (const [k, v] of [
        ["NIST Passed", `${st.nist_passed} / ${st.nist_applicable}`],
        ["Ones Ratio P(1)", e.ones_ratio.toFixed(5)],
        ["MCV H∞ (Byte)", `${e.mcv_min_entropy_byte.toFixed(3)} bits/B`],
        ["Lag-1 Autocorr", e.autocorrelation_lags[0].toFixed(5)],
        ["Throughput", `${st.throughput_kb_s.toFixed(1)} KiB/s`],
      ]) {
        const tr = el("tr");
        tr.append(el("td", {}, k), el("td", {}, v));
        tbl.appendChild(tr);
      }
      card.appendChild(tbl);
      cards.appendChild(card);
    }
  } catch (err) {
    status.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

/* -------------------- Tab 4: Cryptographic Failure Demos -------------------- */

async function runDemo(demoId) {
  const status = document.getElementById("demoStatus");
  status.textContent = `Executing ${demoId}...`;
  try {
    const res = await apiPost("/api/demo", { demo_id: demoId });
    status.textContent = `Executed ${res.demos.length} demonstration(s).`;
    const container = document.getElementById("demoContainer");
    container.replaceChildren();
    for (const d of res.demos) {
      const card = el("article", { className: "card" });
      const hdr = el("div", { className: "panel-header" });
      hdr.append(
        el("h3", {}, d.title),
        el("span", { className: `badge ${d.succeeded ? "badge-pass" : "badge-fail"}` }, d.succeeded ? `ATTACK VERIFIED (${d.elapsed_ms.toFixed(1)} ms)` : "FAILED"),
      );
      card.append(
        hdr,
        el("p", {}, d.summary),
        el("p", { className: "muted small" }, `Mitigation: ${d.mitigation}`),
      );
      const tbl = el("table", { className: "kv-table" });
      for (const [k, v] of Object.entries(d.artifacts)) {
        const tr = el("tr");
        tr.append(el("td", {}, k), el("td", {}, String(v)));
        tbl.appendChild(tr);
      }
      card.appendChild(tbl);
      container.appendChild(card);
    }
  } catch (err) {
    status.textContent = `Error: ${err.message}`;
  }
}

/* -------------------- Initialization & Event Wiring -------------------- */

function initTheme() {
  const saved = localStorage.getItem("entropylab-theme");
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = saved || (prefersDark ? "dark" : "light");
  document.getElementById("themeToggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("entropylab-theme", next);
  });
}

function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => {
        t.classList.remove("active");
        t.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initTabs();
  loadGenerators();
  loadExperiment();

  document.getElementById("inputMode").addEventListener("change", (e) => {
    const isGen = e.target.value === "generator";
    document.getElementById("genSelectWrap").classList.toggle("hidden", !isGen);
    document.getElementById("bitsSelectWrap").classList.toggle("hidden", !isGen);
    document.getElementById("customInputWrap").classList.toggle("hidden", isGen);
  });

  document.getElementById("liveForm").addEventListener("submit", handleLiveSubmit);
  document.getElementById("runJitterBtn").addEventListener("click", runJitterAblation);
  document.querySelectorAll("[data-demo]").forEach((btn) => {
    btn.addEventListener("click", () => runDemo(btn.dataset.demo));
  });

  document.getElementById("downloadJsonBtn").addEventListener("click", () => {
    if (!cachedExperiment) return;
    const blob = new Blob([JSON.stringify(cachedExperiment, null, 2)], { type: "application/json" });
    const a = el("a", { href: URL.createObjectURL(blob), download: "experiment_results.json" });
    a.click();
  });
});
