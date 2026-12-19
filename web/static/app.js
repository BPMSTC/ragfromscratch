/* RAG From Scratch — Visual Two-Phase Glass-Box Teaching Lab Frontend */

const state = {
  docs: [],
  selectedDocName: null,
  chunkStrategy: "paragraph",
  chunkView: "ribbon", // "ribbon" | "cards"
  searchMode: "hybrid",
  coords2d: [],
  lastQuery2d: null,
  lastSelectedChunkIds: [],
  indexMeta: {},
  staleness: { is_stale: false },
  mapHitPoints: {}, // canvasId -> array of { cx, cy, p }
};

const CHUNK_PALETTE = [
  { bg: "#dbeafe", soft: "rgba(59,130,246,0.16)", border: "#2563eb", solid: "#2563eb" },
  { bg: "#dcfce7", soft: "rgba(22,163,74,0.16)", border: "#16a34a", solid: "#16a34a" },
  { bg: "#fce7f3", soft: "rgba(219,39,119,0.15)", border: "#db2777", solid: "#db2777" },
  { bg: "#e0e7ff", soft: "rgba(79,70,229,0.15)", border: "#4f46e5", solid: "#4f46e5" },
  { bg: "#ffedd5", soft: "rgba(234,88,12,0.15)", border: "#ea580c", solid: "#ea580c" },
  { bg: "#ccfbf1", soft: "rgba(13,148,136,0.16)", border: "#0d9488", solid: "#0d9488" },
];

const SOURCE_COLORS = [
  "#2563eb", "#059669", "#7c3aed", "#ea580c", "#dc2626", "#0891b2",
];

function $(id) { return document.getElementById(id); }

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function showToast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => t.classList.add("hidden"), 3400);
}

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
  return data;
}

/* ==================== PIPELINE FLOWCHARTS (SVG) ==================== */
function renderPhase1Pipeline() {
  const steps = [
    { label: "Raw Files", sub: ".html .md .txt .pdf", fill: "#f1f5f9", stroke: "#94a3b8", text: "#334155", target: "step-1-card" },
    { label: "1. Clean", sub: "Strip junk & fix", fill: "#fef2f2", stroke: "#ef4444", text: "#991b1b", target: "step-1-card" },
    { label: "2. Chunk", sub: "Slice + overlap", fill: "#eff6ff", stroke: "#2563eb", text: "#1e40af", target: "step-2-card" },
    { label: "3. Embed", sub: "Text -> floats", fill: "#f5f3ff", stroke: "#7c3aed", text: "#5b21b6", target: "step-3-card" },
    { label: "4. Store", sub: "JSON + SHA-256", fill: "#ecfdf5", stroke: "#059669", text: "#065f46", target: "step-4-card" },
  ];
  const nodeW = 148, gap = 28, h = 64, totalW = steps.length * nodeW + (steps.length - 1) * gap;
  const parts = steps.map((s, i) => {
    const x = i * (nodeW + gap);
    const arrow = i < steps.length - 1
      ? `<line x1="${x + nodeW + 3}" y1="${h / 2}" x2="${x + nodeW + gap - 5}" y2="${h / 2}" stroke="#64748b" stroke-width="2" marker-end="url(#arrP1)"/>`
      : "";
    return `<g class="pipeline-node" data-scroll="${s.target}">
      <rect x="${x}" y="6" width="${nodeW}" height="${h - 12}" rx="10" fill="${s.fill}" stroke="${s.stroke}" stroke-width="2"/>
      <text x="${x + nodeW / 2}" y="29" text-anchor="middle" font-size="13" font-weight="800" fill="${s.text}">${s.label}</text>
      <text x="${x + nodeW / 2}" y="46" text-anchor="middle" font-size="11" fill="#475569">${s.sub}</text>
    </g>${arrow}`;
  });
  $("phase1-pipeline-svg").innerHTML = `
    <svg viewBox="0 0 ${totalW} ${h}" width="${totalW}" height="${h}">
      <defs>
        <marker id="arrP1" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
          <path d="M0,0 L0,6 L7,3 z" fill="#64748b"/>
        </marker>
      </defs>
      ${parts.join("")}
    </svg>`;
  $("phase1-pipeline-svg").querySelectorAll(".pipeline-node").forEach((n) => {
    n.addEventListener("click", () => $(n.dataset.scroll)?.scrollIntoView({ behavior: "smooth", block: "start" }));
  });
}

function renderPhase2Pipeline(res = null) {
  const abstained = res?.threshold_check?.abstained;
  const steps = [
    { label: "Question", sub: "User input", fill: "#fef3c7", stroke: "#d97706", text: "#92400e", target: "query-input" },
    { label: "5+6. Search", sub: "Vector + BM25", fill: "#f5f3ff", stroke: "#7c3aed", text: "#5b21b6", target: "step-5-6-card" },
    { label: "7. Rerank", sub: "Pickier judge", fill: "#eff6ff", stroke: "#2563eb", text: "#1e40af", target: "step-7-card" },
    { label: "10. Gate", sub: abstained ? "BLOCKED!" : "Cutoff check", fill: abstained ? "#fef2f2" : "#ecfdf5", stroke: abstained ? "#dc2626" : "#059669", text: abstained ? "#991b1b" : "#065f46", target: "step-10-card" },
    { label: "8. Prompt", sub: "Copy & paste", fill: "#e0f2fe", stroke: "#0284c7", text: "#075985", target: "step-8-card" },
    { label: "9. Answer", sub: "With [S#] cites", fill: abstained ? "#f1f5f9" : "#dcfce7", stroke: abstained ? "#94a3b8" : "#16a34a", text: abstained ? "#64748b" : "#166534", target: "step-9-card" },
  ];
  const nodeW = 126, gap = 22, h = 64, totalW = steps.length * nodeW + (steps.length - 1) * gap;
  const parts = steps.map((s, i) => {
    const x = i * (nodeW + gap);
    const arrow = i < steps.length - 1
      ? `<line x1="${x + nodeW + 3}" y1="${h / 2}" x2="${x + nodeW + gap - 5}" y2="${h / 2}" stroke="#64748b" stroke-width="2" marker-end="url(#arrP2)"/>`
      : "";
    return `<g class="pipeline-node" data-scroll="${s.target}">
      <rect x="${x}" y="6" width="${nodeW}" height="${h - 12}" rx="10" fill="${s.fill}" stroke="${s.stroke}" stroke-width="2"/>
      <text x="${x + nodeW / 2}" y="29" text-anchor="middle" font-size="12.5" font-weight="800" fill="${s.text}">${s.label}</text>
      <text x="${x + nodeW / 2}" y="46" text-anchor="middle" font-size="10.5" fill="#475569">${s.sub}</text>
    </g>${arrow}`;
  });
  $("phase2-pipeline-svg").innerHTML = `
    <svg viewBox="0 0 ${totalW} ${h}" width="${totalW}" height="${h}">
      <defs>
        <marker id="arrP2" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
          <path d="M0,0 L0,6 L7,3 z" fill="#64748b"/>
        </marker>
      </defs>
      ${parts.join("")}
    </svg>`;
  $("phase2-pipeline-svg").querySelectorAll(".pipeline-node").forEach((n) => {
    n.addEventListener("click", () => $(n.dataset.scroll)?.scrollIntoView({ behavior: "smooth", block: "start" }));
  });
}

/* ==================== TABS & STATUS ==================== */
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "phase1") {
      drawMeaningMap("canvas-meaning-p1", "map-legend-p1", null, []);
    }
    if (btn.dataset.tab === "phase2" && state.lastQuery2d) {
      drawMeaningMap("canvas-meaning-p2", null, state.lastQuery2d, state.lastSelectedChunkIds);
    }
  });
});

async function refreshStatus() {
  const data = await api("/api/status");
  $("active-provider-label").textContent = data.active_provider.toUpperCase();
  $("chk-outdated-doc").checked = !!data.outdated_doc_enabled;
  state.coords2d = data.coords_2d || [];
  state.indexMeta = data.index_meta || {};
  state.staleness = data.staleness || { is_stale: false };

  const meta = state.indexMeta;
  const banner = $("stale-banner");
  const statusText = $("index-status-text");
  if (state.staleness.is_stale) {
    banner.className = "status-pill status-stale";
    statusText.textContent = `STALE INDEX — ${state.staleness.reason}`;
  } else {
    banner.className = "status-pill status-fresh";
    statusText.textContent = `${meta.num_chunks || 0} chunks indexed (${meta.num_documents || 0} docs)`;
  }

  $("prov-select").value = data.config.provider || "auto";
  $("prov-ollama-url").value = data.config.ollama_base_url || "http://localhost:11434";
  $("prov-ollama-embed").value = data.config.ollama_embed_model || "nomic-embed-text";
  $("prov-ollama-chat").value = data.config.ollama_chat_model || "llama3.2";

  renderVectorStoreDiagram();
  drawMeaningMap("canvas-meaning-p1", "map-legend-p1", null, []);
}

/* ==================== STEP 1: CLEANING VISUALS ==================== */
function renderCleaningFunnel(doc) {
  const st = doc.stats;
  const raw = Math.max(1, st.raw_chars);
  const kept = st.cleaned_chars;
  const htmlEst = st.html_blocks_removed * 115 + st.html_tags_removed * 8;
  const hdrEst = st.noise_lines_removed * 62;
  const tblEst = st.table_lines_normalized * 18;
  const hypEst = st.hyphenations_repaired * 14;
  const removed = Math.max(0, raw - kept);

  // Scale estimates to sum exactly to `removed`
  const estSum = htmlEst + hdrEst + tblEst + hypEst;
  const scale = estSum > 0 ? removed / estSum : 0;
  const segs = [
    { label: "Clean Signal", val: kept, color: "#10b981" },
    { label: "HTML Junk", val: Math.round(htmlEst * scale), color: "#ef4444" },
    { label: "Headers/Footers", val: Math.round(hdrEst * scale), color: "#f59e0b" },
    { label: "Hyphens", val: Math.round(hypEst * scale), color: "#8b5cf6" },
    { label: "Table Noise", val: Math.round(tblEst * scale), color: "#3b82f6" },
  ].filter((s) => s.val > 0);

  const W = 740, barH = 30;
  let x = 0;
  const rects = segs.map((s) => {
    const w = Math.max(4, (s.val / raw) * W);
    const pct = Math.round((s.val / raw) * 100);
    const txt = w > 72 ? `<text x="${x + w / 2}" y="${barH / 2 + 4}" text-anchor="middle" fill="#fff" font-size="11" font-weight="700">${pct}% ${s.label}</text>` : "";
    const r = `<rect x="${x}" y="2" width="${w}" height="${barH}" fill="${s.color}" rx="3"><title>${s.label}: ~${s.val} chars (${pct}%)</title></rect>${txt}`;
    x += w;
    return r;
  });

  $("clean-funnel-svg").innerHTML = `
    <svg viewBox="0 0 ${W} ${barH + 22}" width="100%" height="${barH + 22}">
      <rect x="0" y="2" width="${W}" height="${barH}" rx="6" fill="#e2e8f0"/>
      ${rects.join("")}
      <text x="0" y="${barH + 17}" font-size="11" fill="#475569">Raw: ${raw.toLocaleString()} chars</text>
      <text x="${W}" y="${barH + 17}" text-anchor="end" font-size="11" font-weight="700" fill="#065f46">After Cleaning: ${kept.toLocaleString()} chars (${st.reduction_pct}% junk stripped)</text>
    </svg>`;
}

function highlightRawJunk(rawText, fileType) {
  let html = escapeHtml(rawText);
  if (fileType === "html" || fileType === "htm") {
    // Highlight noisy HTML boilerplate blocks
    html = html.replace(
      /(&lt;(?:script|style|nav|footer|aside)\b[\s\S]*?&lt;\/(?:script|style|nav|footer|aside)&gt;)/gi,
      `<span class="junk-html" title="Stripped HTML boilerplate block">$1</span>`
    );
    html = html.replace(
      /(&lt;div\b[^&]*cookie[\s\S]*?&lt;\/div&gt;)/gi,
      `<span class="junk-html" title="Stripped cookie banner">$1</span>`
    );
  }
  // Highlight repeating print headers/footers
  html = html.replace(
    /^([^\n]*(?:Page\s+\d+\s+of\s+\d+|CONFIDENTIAL\s*-\s*INTERNAL\s+PORTAL|Last\s+printed\s+\d{2}\/\d{2}\/\d{4})[^\n]*)$/gim,
    `<span class="junk-header" title="Stripped repeating header/footer">$1</span>`
  );
  // Highlight broken hyphenations across line wraps
  html = html.replace(
    /([A-Za-z]{2,}-\s*\n\s*[a-z]{2,})/g,
    `<span class="junk-hyphen" title="Repaired broken hyphenation">$1</span>`
  );
  // Highlight ASCII / Markdown table borders
  html = html.replace(
    /^(\s*\+[-+=]+\+\s*)$/gm,
    `<span class="junk-table" title="Removed ASCII table border">$1</span>`
  );
  return html;
}

/* ==================== STEP 2: CHUNKING VISUALS (RULER + RIBBON + CARDS) ==================== */
function updateGoldilocksStrip(size) {
  const items = $("goldilocks-strip").querySelectorAll(".tradeoff-item");
  items.forEach((el) => el.classList.remove("active-zone"));
  if (size < 220) items[0].classList.add("active-zone");
  else if (size <= 720) items[1].classList.add("active-zone");
  else items[2].classList.add("active-zone");
}

function renderChunkRuler(doc) {
  const chunks = doc.chunks || [];
  const docLen = Math.max(1, doc.active_text.length);
  const W = 780, padL = 44, padR = 20, plotW = W - padL - padR;
  const rowH = 18, rowGap = 6, topPad = 26;
  const displayRows = Math.min(chunks.length, 4); // Stagger across 4 neat tracks
  const H = topPad + displayRows * (rowH + rowGap) + 34;

  const toX = (c) => padL + (c / docLen) * plotW;

  // Ruler ticks
  const tickCount = 6;
  const ticks = Array.from({ length: tickCount + 1 }, (_, i) => {
    const ch = Math.round((docLen * i) / tickCount);
    const x = toX(ch);
    return `<line x1="${x}" y1="14" x2="${x}" y2="${H - 22}" stroke="#e2e8f0" stroke-width="1"/>
      <text x="${x}" y="11" text-anchor="middle" font-size="9.5" fill="#64748b">${ch}</text>`;
  }).join("");

  // Overlap vertical bands between consecutive chunks
  const overlapBands = chunks.slice(1).map((c, idx) => {
    const prev = chunks[idx];
    if (prev.end_char <= c.start_char) return "";
    const ox1 = toX(c.start_char), ox2 = toX(prev.end_char);
    return `<rect x="${ox1}" y="18" width="${Math.max(2, ox2 - ox1)}" height="${H - 42}" fill="rgba(250, 204, 21, 0.35)" stroke="#ca8a04" stroke-dasharray="3,2" stroke-width="0.9">
      <title>Overlap C${idx + 1} ∩ C${idx + 2}: ${prev.end_char - c.start_char} shared chars</title>
    </rect>`;
  }).join("");

  // Chunk bars staggered across tracks
  const bars = chunks.map((c, idx) => {
    const pal = CHUNK_PALETTE[idx % CHUNK_PALETTE.length];
    const row = idx % displayRows;
    const y = topPad + row * (rowH + rowGap);
    const x1 = toX(c.start_char);
    const bw = Math.max(10, toX(c.end_char) - x1);
    const cutMark = c.cut_mid_word || c.cut_mid_sentence
      ? `<text x="${x1 + bw}" y="${y + 13}" text-anchor="middle" font-size="11" fill="#b91c1c" font-weight="800">&#9986;</text>`
      : "";
    return `<g class="ruler-bar" data-chunk-idx="${idx}">
      <rect x="${x1}" y="${y}" width="${bw}" height="${rowH}" rx="4" fill="${pal.bg}" stroke="${pal.solid}" stroke-width="1.6">
        <title>Chunk ${idx + 1}: chars ${c.start_char}..${c.end_char} (${c.char_count} chars · status: ${c.boundary_status})</title>
      </rect>
      <text x="${x1 + bw / 2}" y="${y + 12.5}" text-anchor="middle" font-size="9.5" font-weight="800" fill="#0f172a">${bw > 24 ? `C${idx + 1}` : ""}</text>
      ${cutMark}
    </g>`;
  }).join("");

  $("chunk-ruler-svg").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">
      ${ticks}
      ${overlapBands}
      ${bars}
      <rect x="${padL}" y="${H - 16}" width="12" height="8" rx="2" fill="rgba(250,204,21,0.55)" stroke="#ca8a04"/>
      <text x="${padL + 17}" y="${H - 8}" font-size="10" fill="#475569">Yellow vertical bands = overlap shared by adjacent chunks</text>
      <text x="${W - padR}" y="${H - 8}" text-anchor="end" font-size="10" fill="#b91c1c">&#9986; = sliced word or sentence boundary</text>
    </svg>`;

  $("chunk-ruler-svg").querySelectorAll(".ruler-bar").forEach((bar) => {
    bar.addEventListener("click", () => {
      const idx = Number(bar.dataset.chunkIdx);
      const target = document.querySelector(`[data-chunk-card="${idx}"]`);
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "center" });
        target.classList.add("flash-focus", "chunk-focus");
        setTimeout(() => target.classList.remove("flash-focus", "chunk-focus"), 1800);
      }
    });
  });
}

function renderChunkRibbon(doc) {
  const text = doc.active_text;
  const chunks = doc.chunks || [];
  if (!chunks.length) {
    $("chunk-highlight-view").innerHTML = "<p class='muted'>No chunks generated.</p>";
    return;
  }

  // Sweep character spans cleanly to show continuous text + dual-color overlap bridges!
  let html = `<div class="ribbon-prose">`;
  let cursor = 0;

  chunks.forEach((c, idx) => {
    const pal = CHUNK_PALETTE[idx % CHUNK_PALETTE.length];
    const next = chunks[idx + 1];

    // Emit any skipped gap (e.g. blank lines between paragraphs)
    if (c.start_char > cursor) {
      html += escapeHtml(text.slice(cursor, c.start_char));
    }

    const startPin = `<span class="pin-tag" data-chunk-card="${idx}" style="background:${pal.solid};">┌ C${idx + 1} (${c.start_char})</span>`;
    const coreStart = Math.max(c.start_char, cursor);
    const hasNextOverlap = next && next.start_char < c.end_char;
    const coreEnd = hasNextOverlap ? next.start_char : c.end_char;

    html += startPin;
    if (coreEnd > coreStart) {
      html += `<span class="ribbon-seg" style="background:${pal.soft}; border-bottom:2px solid ${pal.solid};">${escapeHtml(text.slice(coreStart, coreEnd))}</span>`;
    }

    if (hasNextOverlap) {
      const ovText = text.slice(next.start_char, c.end_char);
      html += `<span class="pin-tag pin-overlap" title="These ${ovText.length} characters appear in BOTH Chunk ${idx + 1} and Chunk ${idx + 2}!">⇄ C${idx + 1}∩C${idx + 2} (${ovText.length}ch)</span>`;
      html += `<span class="ribbon-overlap">${escapeHtml(ovText)}</span>`;
      cursor = c.end_char;
    } else {
      cursor = c.end_char;
    }

    const endIcon = c.cut_mid_word
      ? `<span class="cut-pin" title="Word sliced right in half!">✂ WORD CUT</span>`
      : c.cut_mid_sentence
      ? `<span class="cut-pin" title="Sentence sliced before punctuation!">✂ SENTENCE CUT</span>`
      : "";
    html += `<span class="pin-tag" style="background:${pal.solid}; opacity:0.85;">C${idx + 1}┘</span>${endIcon}`;
  });

  if (cursor < text.length) {
    html += escapeHtml(text.slice(cursor));
  }
  html += `</div>`;
  $("chunk-highlight-view").innerHTML = html;
}

function renderChunkCardDeck(doc) {
  const chunks = doc.chunks || [];
  if (!chunks.length) {
    $("chunk-highlight-view").innerHTML = "<p class='muted'>No chunks generated.</p>";
    return;
  }
  const cards = chunks.map((c, idx) => {
    const pal = CHUNK_PALETTE[idx % CHUNK_PALETTE.length];
    const full = doc.active_text.slice(c.start_char, c.end_char);
    const prevOv = Math.min(full.length, c.overlap_from_prev_chars || 0);
    const nextOv = Math.min(Math.max(0, full.length - prevOv), c.overlap_to_next_chars || 0);
    const coreLen = Math.max(0, full.length - prevOv - nextOv);
    const tot = Math.max(1, full.length);

    const prevTxt = full.slice(0, prevOv);
    const coreTxt = full.slice(prevOv, prevOv + coreLen);
    const nextTxt = full.slice(prevOv + coreLen);

    const statusLabel = {
      paragraph: `<span class="bnd-ok">✓ Clean paragraph break</span>`,
      sentence: `<span class="bnd-warn">○ Clean sentence break</span>`,
      mid_sentence: `<span class="bnd-bad">✂ Cut mid-sentence</span>`,
      mid_word: `<span class="bnd-bad">✂ Cut mid-word!</span>`,
      end_of_doc: `<span class="bnd-ok">✓ End of document</span>`,
    }[c.boundary_status] || "";

    return `<div class="index-card" data-chunk-card="${idx}" style="border-top: 4px solid ${pal.solid};">
      <div class="index-card-head">
        <strong style="color:${pal.solid};">Chunk ${idx + 1}</strong>
        <span class="badge-subtle">chars ${c.start_char}–${c.end_char}</span>
      </div>
      <div class="card-anatomy-bar" title="Yellow = overlap from previous · Blue = unique core · Orange = shared with next">
        ${prevOv > 0 ? `<div class="anat-prev" style="width:${(prevOv / tot) * 100}%"></div>` : ""}
        <div class="anat-core" style="width:${(coreLen / tot) * 100}%"></div>
        ${nextOv > 0 ? `<div class="anat-next" style="width:${(nextOv / tot) * 100}%"></div>` : ""}
      </div>
      <div class="index-card-body">${prevOv > 0 ? `<span class="ov-prev-text" title="Inherited overlap from Chunk ${idx}">${escapeHtml(prevTxt)}</span>` : ""}${escapeHtml(coreTxt)}${nextOv > 0 ? `<span class="ov-next-text" title="Passed forward to Chunk ${idx + 2}">${escapeHtml(nextTxt)}</span>` : ""}</div>
      <div class="card-meta-foot">
        <span>${c.char_count} chars · ~${c.approx_tokens} tok</span>
        ${statusLabel}
      </div>
    </div>`;
  });
  $("chunk-highlight-view").innerHTML = `<div class="cards-deck">${cards.join("")}</div>`;
}

function renderChunkVisualizer(doc) {
  const chunks = doc.chunks || [];
  const size = Number($("rng-chunk-size").value);
  updateGoldilocksStrip(size);
  renderChunkRuler(doc);

  const midWords = doc.cut_mid_word_count || 0;
  const midSents = doc.cut_mid_sentence_count || 0;
  $("chunk-summary-bar").innerHTML = `
    <span><strong>${chunks.length}</strong> chunks</span>
    <span>Strategy: <strong>${state.chunkStrategy === "fixed_chars" ? "Fixed Char Count" : "Paragraph Breaks"}</strong></span>
    <span class="${midWords > 0 ? "pill bad" : "pill good"}">Mid-word cuts: ${midWords}</span>
    <span class="${midSents > 0 ? "pill warn" : "pill good"}">Mid-sentence cuts: ${midSents}</span>
  `;

  if (state.chunkView === "cards") renderChunkCardDeck(doc);
  else renderChunkRibbon(doc);
}

/* ==================== STEP 3: PROTRACTOR + HEATMAP ==================== */
function renderCosineProtractor(cos) {
  const clamped = Math.max(-1, Math.min(1, cos));
  const angleRad = Math.acos(clamped);
  const angleDeg = (angleRad * 180) / Math.PI;
  const cx = 150, cy = 118, R = 90;

  // Vector A pinned near 12° above horizontal; Vector B rotated by `angleRad`
  const baseA = (12 * Math.PI) / 180;
  const ax = cx + R * Math.cos(baseA), ay = cy - R * Math.sin(baseA);
  const angB = Math.min(Math.PI - 0.08, baseA + angleRad);
  const bx = cx + R * Math.cos(angB), by = cy - R * Math.sin(angB);

  // Arc wedge showing angle theta between A and B
  const arcR = 40;
  const sx = cx + arcR * Math.cos(baseA), sy = cy - arcR * Math.sin(baseA);
  const ex = cx + arcR * Math.cos(angB), ey = cy - arcR * Math.sin(angB);
  const arcColor = clamped >= 0.65 ? "#10b981" : clamped >= 0.35 ? "#f59e0b" : "#ef4444";

  $("sim-protractor-svg").innerHTML = `
    <svg viewBox="0 0 300 140" width="100%" height="140">
      <defs>
        <marker id="arrVecA" markerWidth="7" markerHeight="7" refX="5" refY="3" orient="auto">
          <path d="M0,0 L0,6 L6,3 z" fill="#2563eb"/>
        </marker>
        <marker id="arrVecB" markerWidth="7" markerHeight="7" refX="5" refY="3" orient="auto">
          <path d="M0,0 L0,6 L6,3 z" fill="#7c3aed"/>
        </marker>
      </defs>
      <path d="M ${cx - R} ${cy} A ${R} ${R} 0 0 1 ${cx + R} ${cy}" fill="#f8fafc" stroke="#cbd5e1" stroke-dasharray="4,3"/>
      <line x1="${cx - R - 10}" y1="${cy}" x2="${cx + R + 10}" y2="${cy}" stroke="#cbd5e1"/>
      <path d="M ${cx} ${cy} L ${sx} ${sy} A ${arcR} ${arcR} 0 0 0 ${ex} ${ey} Z" fill="${arcColor}" fill-opacity="0.22" stroke="${arcColor}" stroke-width="1.5"/>
      <line x1="${cx}" y1="${cy}" x2="${ax}" y2="${ay}" stroke="#2563eb" stroke-width="3" marker-end="url(#arrVecA)"/>
      <line x1="${cx}" y1="${cy}" x2="${bx}" y2="${by}" stroke="#7c3aed" stroke-width="3" marker-end="url(#arrVecB)"/>
      <circle cx="${cx}" cy="${cy}" r="3.5" fill="#0f172a"/>
      <text x="${ax + 8}" y="${ay + 4}" font-size="11" font-weight="800" fill="#2563eb">A</text>
      <text x="${bx - 16}" y="${by + 2}" font-size="11" font-weight="800" fill="#7c3aed">B</text>
      <text x="${cx}" y="${cy - 52}" text-anchor="middle" font-size="12" font-weight="800" fill="#0f172a">&theta; = ${angleDeg.toFixed(1)}&deg;</text>
      <text x="${cx - R}" y="${cy + 13}" font-size="9.5" fill="#64748b">180&deg; (opposite)</text>
      <text x="${cx + R}" y="${cy + 13}" text-anchor="end" font-size="9.5" fill="#64748b">0&deg; (same meaning)</text>
    </svg>`;
}

function heatColor(val, maxAbs = 0.5) {
  const n = Math.max(-1, Math.min(1, val / Math.max(maxAbs, 1e-4)));
  if (n >= 0) {
    const a = Math.round(n * 255);
    return `rgb(255, ${Math.round(255 - a * 0.58)}, ${Math.round(255 - a * 0.85)})`;
  }
  const a = Math.round(-n * 255);
  return `rgb(${Math.round(255 - a * 0.78)}, ${Math.round(255 - a * 0.45)}, 255)`;
}

function renderVectorHeatmap(va, vb) {
  const count = Math.min(va.length, vb.length, 48);
  const prod = va.slice(0, count).map((x, i) => x * vb[i]);
  const maxAbs = Math.max(0.2, ...va.slice(0, count).map(Math.abs), ...vb.slice(0, count).map(Math.abs));
  const maxProd = Math.max(0.05, ...prod.map(Math.abs));

  const cellW = 10, gap = 1, labelW = 54, startX = labelW, totalW = labelW + count * (cellW + gap);
  const row = (label, arr, y, scaleMax) =>
    `<text x="0" y="${y + 11}" font-size="9.5" font-weight="700" fill="#334155">${label}</text>` +
    arr.slice(0, count).map((v, i) =>
      `<rect x="${startX + i * (cellW + gap)}" y="${y}" width="${cellW}" height="14" rx="1.5" fill="${heatColor(v, scaleMax)}" stroke="#e2e8f0" stroke-width="0.4">
        <title>dim[${i}] = ${v.toFixed(4)}</title>
      </rect>`
    ).join("");

  $("sim-heatmap-svg").innerHTML = `
    <svg viewBox="0 0 ${totalW} 58" width="100%" height="58">
      ${row("Vec A", va, 2, maxAbs)}
      ${row("Vec B", vb, 21, maxAbs)}
      ${row("A × B", prod, 40, maxProd)}
    </svg>`;
}

/* ==================== STEP 4: VECTOR STORE ARCHITECTURE DIAGRAM ==================== */
function renderVectorStoreDiagram() {
  const dims = state.indexMeta.dimensions || 128;
  const nChunks = state.indexMeta.num_chunks || 0;
  const isStale = state.staleness?.is_stale;

  $("vector-store-diagram-svg").innerHTML = `
    <svg viewBox="0 0 820 118" width="100%" height="118">
      <!-- Box 1: Stored Record Anatomy -->
      <rect x="6" y="8" width="256" height="102" rx="9" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.5"/>
      <text x="18" y="26" font-size="11" font-weight="800" fill="#0f172a">ANATOMY OF 1 CATALOG RECORD</text>
      <rect x="18" y="34" width="232" height="19" rx="4" fill="#dbeafe"/><text x="26" y="47" font-size="10.5" fill="#1e40af" font-weight="700">chunk_id: "02_hardware::chunk_001"</text>
      <rect x="18" y="57" width="232" height="19" rx="4" fill="#dcfce7"/><text x="26" y="70" font-size="10.5" fill="#166534" font-weight="700">text + metadata { source, date }</text>
      <rect x="18" y="80" width="232" height="19" rx="4" fill="#f5f3ff"/><text x="26" y="93" font-size="10.5" fill="#5b21b6" font-weight="700">embedding: [ ${dims} float numbers ]</text>

      <!-- Box 2: Brute-Force vs ANN -->
      <rect x="282" y="8" width="256" height="102" rx="9" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.5"/>
      <text x="294" y="26" font-size="11" font-weight="800" fill="#1e40af">SEARCH: PLAIN LOOP vs. VECTOR DB</text>
      <text x="294" y="47" font-size="10.5" fill="#0f172a" font-weight="700">This Lab (Exact for-loop): O(N)</text>
      <text x="294" y="61" font-size="10" fill="#475569">Checks all ${nChunks} chunks one-by-one (~1 ms!)</text>
      <line x1="294" y1="70" x2="526" y2="70" stroke="#bfdbfe"/>
      <text x="294" y="85" font-size="10.5" fill="#0f172a" font-weight="700">FAISS / Chroma / pgvector: O(log N)</text>
      <text x="294" y="99" font-size="10" fill="#475569">Same math, indexed shortcuts for 10M+ chunks</text>

      <!-- Box 3: SHA-256 Staleness Monitor -->
      <rect x="558" y="8" width="256" height="102" rx="9" fill="${isStale ? "#fffbeb" : "#ecfdf5"}" stroke="${isStale ? "#f59e0b" : "#10b981"}" stroke-width="1.5"/>
      <text x="570" y="26" font-size="11" font-weight="800" fill="${isStale ? "#92400e" : "#065f46"}">STALE INDEX DETECTOR (SHA-256)</text>
      <text x="570" y="48" font-size="10.5" fill="#0f172a" font-weight="700">${isStale ? "⚠ MISMATCH DETECTED!" : "✓ All file hashes match catalog"}</text>
      <text x="570" y="64" font-size="10" fill="#475569">${isStale ? "Files changed on disk since indexing." : "Disk files == snapshot in vector_store.json."}</text>
      <rect x="570" y="75" width="232" height="22" rx="5" fill="${isStale ? "#fde68a" : "#d1fae5"}"/>
      <text x="686" y="90" text-anchor="middle" font-size="10" font-weight="700" fill="${isStale ? "#78350f" : "#065f46"}">${isStale ? "Click 'Re-Index Library' in Step 2!" : "Try 'Simulate File Edit' in top bar"}</text>
    </svg>`;
}

/* ==================== STEPS 5 & 6: LIVE RRF FUSION DIAGRAM ==================== */
function renderRRFFunnelSVG(bm25, vec, hyb) {
  const bTop = (bm25 || []).slice(0, 4);
  const vTop = (vec || []).slice(0, 4);
  const hTop = (hyb || []).slice(0, 4);
  const W = 780, H = 200, colW = 205;
  const colX = { b: 14, v: 286, h: 560 };
  const rowY = (i) => 38 + i * 38;
  const shortId = (id) => id.length > 22 ? id.slice(0, 21) + "…" : id;

  // Draw curves connecting matching chunk_ids from BM25 & Vector into Hybrid
  const lines = [];
  hTop.forEach((hItem, hi) => {
    const ty = rowY(hi) + 14;
    const bi = bTop.findIndex((b) => b.chunk_id === hItem.chunk_id);
    if (bi >= 0) {
      const sy = rowY(bi) + 14;
      lines.push(`<path d="M ${colX.b + colW} ${sy} C ${colX.b + colW + 40} ${sy}, ${colX.v - 30} ${ty}, ${colX.h} ${ty}" fill="none" stroke="rgba(15,118,110,0.32)" stroke-width="2.2"/>`);
    }
    const vi = vTop.findIndex((v) => v.chunk_id === hItem.chunk_id);
    if (vi >= 0) {
      const sy = rowY(vi) + 14;
      lines.push(`<path d="M ${colX.v + colW} ${sy} C ${colX.v + colW + 35} ${sy}, ${colX.h - 35} ${ty}, ${colX.h} ${ty}" fill="none" stroke="rgba(109,40,217,0.42)" stroke-width="2.2"/>`);
    }
  });

  const drawCol = (items, x, header, fill, stroke, scoreKey, txtColor) => {
    let s = `<text x="${x + colW / 2}" y="20" text-anchor="middle" font-size="11.5" font-weight="800" fill="${txtColor}">${header}</text>`;
    items.forEach((it, i) => {
      const y = rowY(i);
      const sc = Number(it[scoreKey] || 0).toFixed(2);
      s += `<rect x="${x}" y="${y}" width="${colW}" height="28" rx="6" fill="${fill}" stroke="${stroke}" stroke-width="1.4"/>
        <text x="${x + 8}" y="${y + 18}" font-size="10.5" font-weight="700" fill="#0f172a">#${i + 1} ${escapeHtml(shortId(it.chunk_id))}</text>
        <text x="${x + colW - 8}" y="${y + 18}" text-anchor="end" font-size="10" fill="${txtColor}" font-weight="700">${sc}</text>`;
    });
    return s;
  };

  $("rrf-funnel-svg").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
      ${lines.join("")}
      ${drawCol(bTop, colX.b, "BM25 Keyword Hits", "#f0fdfa", "#0f766e", "bm25_score", "#0f766e")}
      ${drawCol(vTop, colX.v, "Vector Meaning Hits", "#f5f3ff", "#6d28d9", "vector_score", "#6d28d9")}
      ${drawCol(hTop, colX.h, "Hybrid RRF Winner", "#eff6ff", "#1d4ed8", "hybrid_score", "#1d4ed8")}
    </svg>`;
}

/* ==================== STEP 7: BEFORE -> AFTER SLOPE GRAPH ==================== */
function renderRerankSlopeSVG(comparison) {
  const rows = (comparison || []).slice(0, 7);
  if (!rows.length) {
    $("rerank-slope-svg").innerHTML = `<p class="muted tiny" style="margin:4px;">Reranker is OFF — toggle <strong>Step 7: Reranker</strong> ON to see Before &rarr; After movement.</p>`;
    return;
  }
  const maxRank = Math.max(rows.length, ...rows.map((r) => Math.max(r.rank_before, r.rank_after)));
  const W = 480, rowH = 26, top = 28, H = top + rows.length * rowH + 14;
  const xL = 132, xR = 348;
  const posY = (rank) => top + (Math.min(rank, maxRank) - 1) * ((H - top - 16) / Math.max(1, maxRank - 1));
  const shortId = (id) => id.length > 16 ? id.slice(0, 15) + "…" : id;

  const edges = rows.map((r) => {
    const y1 = posY(r.rank_before), y2 = posY(r.rank_after);
    const col = r.rank_delta > 0 ? "#059669" : r.rank_delta < 0 ? "#dc2626" : "#94a3b8";
    const sw = r.rank_delta !== 0 ? 2.6 : 1.6;
    const badge = r.rank_delta > 0 ? `▲+${r.rank_delta}` : r.rank_delta < 0 ? `▼${r.rank_delta}` : "=";
    return `<line x1="${xL}" y1="${y1}" x2="${xR}" y2="${y2}" stroke="${col}" stroke-width="${sw}"/>
      <circle cx="${xL}" cy="${y1}" r="4.5" fill="${col}"/>
      <circle cx="${xR}" cy="${y2}" r="4.5" fill="${col}"/>
      <text x="${xL - 8}" y="${y1 + 4}" text-anchor="end" font-size="10" fill="#334155">#${r.rank_before} ${escapeHtml(shortId(r.chunk_id))}</text>
      <text x="${xR + 8}" y="${y2 + 4}" font-size="10" font-weight="700" fill="${col}">#${r.rank_after} (${badge})</text>`;
  }).join("");

  $("rerank-slope-svg").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
      <text x="${xL}" y="15" text-anchor="middle" font-size="11" font-weight="800" fill="#475569">Initial Rank</text>
      <text x="${xR}" y="15" text-anchor="middle" font-size="11" font-weight="800" fill="#1d4ed8">After Rerank</text>
      ${edges}
    </svg>`;
}

/* ==================== STEP 8: PROMPT SANDWICH & U-CURVE ==================== */
function renderPromptVisuals(res) {
  const exact = res.exact_prompt || "";
  const sysPart = exact.split("=== USER PROMPT ===")[0] || "";
  const qChars = (res.question || "").length + 24;
  const sysChars = sysPart.length;
  const ctxChars = Math.max(0, exact.length - sysChars - qChars);
  const total = Math.max(1, exact.length);

  const pSys = Math.round((sysChars / total) * 100);
  const pCtx = Math.round((ctxChars / total) * 100);
  const pQ = Math.max(1, 100 - pSys - pCtx);
  const W = 380;

  $("prompt-sandwich-svg").innerHTML = `
    <svg viewBox="0 0 ${W} 118" width="100%" height="118">
      <rect x="6" y="8" width="${W - 12}" height="28" rx="6" fill="#4f46e5"/>
      <text x="16" y="26" font-size="11.5" font-weight="700" fill="#fff">1. System Rules (${pSys}% · ${sysChars} chars)</text>

      <rect x="6" y="42" width="${W - 12}" height="38" rx="6" fill="#059669"/>
      <text x="16" y="65" font-size="11.5" font-weight="700" fill="#fff">2. Retrieved Chunks [S1]..[S${res.selected_passages.length}] (${pCtx}% · ${ctxChars} chars)</text>

      <rect x="6" y="86" width="${W - 12}" height="24" rx="6" fill="#0284c7"/>
      <text x="16" y="102" font-size="11.5" font-weight="700" fill="#fff">3. User Question (${pQ}% · ${qChars} chars)</text>
    </svg>`;

  // U-shaped LLM Attention Curve with pinned passage positions
  const n = Math.max(1, res.selected_passages.length);
  const uW = 380, uH = 118, pl = 28, pr = 18, pt = 18, pb = 22;
  const xFor = (i) => n === 1 ? (pl + uW - pr) / 2 : pl + (i / (n - 1)) * (uW - pl - pr);
  const yFor = (t) => {
    // Classic U-shape: high at t=0 and t=1, valley at t=0.5
    const attn = 0.25 + 0.75 * Math.pow(2 * t - 1, 2);
    return uH - pb - attn * (uH - pt - pb);
  };
  const curvePts = Array.from({ length: 24 }, (_, k) => {
    const t = k / 23;
    return `${(pl + t * (uW - pl - pr)).toFixed(1)},${yFor(t).toFixed(1)}`;
  }).join(" ");

  const buriedPos = res.buried_position; // 1-based if buried
  const pins = res.selected_passages.map((p, i) => {
    const t = n === 1 ? 0 : i / (n - 1);
    const px = xFor(i), py = yFor(t);
    const isBuried = buriedPos === i + 1;
    return `<circle cx="${px}" cy="${py}" r="${isBuried ? 7 : 4.5}" fill="${isBuried ? "#dc2626" : "#2563eb"}" stroke="#fff" stroke-width="1.5">
      <title>${p.tag}: ${p.chunk_id}${isBuried ? " (BURIED IN MIDDLE!)" : ""}</title>
    </circle>
    ${isBuried ? `<text x="${px}" y="${py - 10}" text-anchor="middle" font-size="9.5" font-weight="800" fill="#dc2626">${p.tag} BURIED!</text>` : ""}`;
  }).join("");

  $("attention-ucurve-svg").innerHTML = `
    <svg viewBox="0 0 ${uW} ${uH}" width="100%" height="${uH}">
      <rect x="${(pl + uW - pr) / 2 - 48}" y="${pt}" width="96" height="${uH - pt - pb}" fill="#fef2f2" opacity="0.8"/>
      <text x="${(pl + uW - pr) / 2}" y="${uH - pb - 6}" text-anchor="middle" font-size="9" fill="#b91c1c">Blind Spot</text>
      <polyline points="${curvePts}" fill="none" stroke="#64748b" stroke-width="2.2"/>
      ${pins}
      <text x="${pl}" y="${uH - 6}" font-size="9.5" fill="#475569">Start (S1)</text>
      <text x="${uW - pr}" y="${uH - 6}" text-anchor="end" font-size="9.5" fill="#475569">End (S${n})</text>
    </svg>`;
}

/* ==================== STEP 10: CONFIDENCE GATE THERMOMETER ==================== */
function renderThresholdGaugeSVG(tc) {
  const W = 760, H = 82, pl = 20, pr = 20, barW = W - pl - pr, barY = 36, barH = 22;
  const xScore = (v) => pl + Math.max(0, Math.min(1, v)) * barW;
  const cutoffX = xScore(tc.threshold);
  const bestX = xScore(tc.best_vector_score);
  const pinColor = tc.abstained ? "#dc2626" : (!tc.passed && !tc.enabled) ? "#d97706" : "#059669";
  const bestAnchor = tc.best_vector_score > 0.82 ? "end" : tc.best_vector_score < 0.18 ? "start" : "middle";
  const bestLabelX = tc.best_vector_score > 0.82 ? bestX + 6 : tc.best_vector_score < 0.18 ? bestX - 6 : bestX;
  const cutY = Math.abs(bestX - cutoffX) < 95 ? 12 : 24;

  $("threshold-gauge-svg").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
      <rect x="${pl}" y="${barY}" width="${cutoffX - pl}" height="${barH}" rx="4" fill="#fee2e2"/>
      <rect x="${cutoffX}" y="${barY}" width="${pl + barW - cutoffX}" height="${barH}" rx="4" fill="#dcfce7"/>
      <line x1="${cutoffX}" y1="${barY - 6}" x2="${cutoffX}" y2="${barY + barH + 6}" stroke="#0f172a" stroke-width="2.5" stroke-dasharray="4,2"/>
      <text x="${cutoffX}" y="${cutY}" text-anchor="middle" font-size="10.5" font-weight="800" fill="#0f172a">Cutoff: ${tc.threshold.toFixed(2)}</text>

      <circle cx="${bestX}" cy="${barY + barH / 2}" r="9" fill="${pinColor}" stroke="#fff" stroke-width="2.2"/>
      <text x="${bestLabelX}" y="${barY - 12}" text-anchor="${bestAnchor}" font-size="10.5" font-weight="800" fill="${pinColor}">Best Score: ${tc.best_vector_score.toFixed(2)}</text>

      <text x="${pl}" y="${barY + barH + 17}" font-size="9.5" fill="#991b1b">0.00 (Unrelated)</text>
      <text x="${pl + barW}" y="${barY + barH + 17}" text-anchor="end" font-size="9.5" fill="#065f46">1.00 (Exact Match)</text>
    </svg>`;
}

/* ==================== STEP 11: TWO-STAGE DIAGNOSTIC SVG ==================== */
function renderEvalDiagnosticSVG(report = null) {
  const total = report ? report.total_questions : 25;
  const retPass = report ? report.retrieval_passes : "—";
  const retMiss = report ? (report.verdict_counts["Retrieval Miss"] || 0) : "—";
  const bothPass = report ? (report.verdict_counts["Both Passed"] || 0) : "—";
  const abstainOk = report ? (report.verdict_counts["Correct Abstention"] || 0) : "—";
  const genMiss = report ? (report.verdict_counts["Generation Miss"] || 0) : "—";
  const falseGuess = report ? (report.verdict_counts["False Guess"] || 0) : "—";

  $("eval-diagnostic-svg").innerHTML = `
    <svg viewBox="0 0 800 116" width="100%" height="116">
      <defs>
        <marker id="arrEval" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
          <path d="M0,0 L0,6 L7,3 z" fill="#64748b"/>
        </marker>
      </defs>
      <rect x="10" y="34" width="138" height="48" rx="9" fill="#eff6ff" stroke="#2563eb" stroke-width="2"/>
      <text x="79" y="55" text-anchor="middle" font-size="12" font-weight="800" fill="#1e40af">${total} Questions</text>
      <text x="79" y="71" text-anchor="middle" font-size="10" fill="#475569">22 Answerable · 3 Traps</text>

      <line x1="150" y1="58" x2="188" y2="58" stroke="#64748b" stroke-width="2" marker-end="url(#arrEval)"/>

      <rect x="192" y="14" width="190" height="40" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.8"/>
      <text x="287" y="32" text-anchor="middle" font-size="11.5" font-weight="800" fill="#065f46">Stage 1: Retrieval PASS</text>
      <text x="287" y="46" text-anchor="middle" font-size="10" fill="#047857">${retPass} passed (found right chunk)</text>

      <rect x="192" y="66" width="190" height="40" rx="8" fill="#fef2f2" stroke="#dc2626" stroke-width="1.8"/>
      <text x="287" y="84" text-anchor="middle" font-size="11.5" font-weight="800" fill="#991b1b">Retrieval MISS</text>
      <text x="287" y="98" text-anchor="middle" font-size="10" fill="#b91c1c">${retMiss} failed before LLM saw it!</text>

      <line x1="384" y1="34" x2="430" y2="26" stroke="#64748b" stroke-width="2" marker-end="url(#arrEval)"/>
      <line x1="384" y1="34" x2="430" y2="66" stroke="#64748b" stroke-width="2" marker-end="url(#arrEval)"/>
      <line x1="384" y1="86" x2="430" y2="96" stroke="#64748b" stroke-width="1.6" stroke-dasharray="3,2"/>

      <rect x="434" y="6" width="352" height="32" rx="7" fill="#dcfce7" stroke="#16a34a" stroke-width="1.5"/>
      <text x="448" y="26" font-size="11" font-weight="800" fill="#166534">✓ Both Passed: ${bothPass}   |   ✓ Safe "I Don't Know": ${abstainOk}</text>

      <rect x="434" y="44" width="352" height="30" rx="7" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.5"/>
      <text x="448" y="63" font-size="11" font-weight="800" fill="#92400e">⚠ Generation Miss: ${genMiss} (chunk found, answer missed fact)</text>

      <rect x="434" y="80" width="352" height="30" rx="7" fill="#fee2e2" stroke="#ef4444" stroke-width="1.5"/>
      <text x="448" y="99" font-size="11" font-weight="800" fill="#991b1b">✗ False Guess on Unanswerable: ${falseGuess}</text>
    </svg>`;
}

/* ==================== 2D MEANING MAP + HOVER TOOLTIPS ==================== */
function drawMeaningMap(canvasId, legendId, queryPoint, highlightIds) {
  const canvas = $(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const pts = state.coords2d || [];
  if (!pts.length) {
    ctx.fillStyle = "#64748b";
    ctx.font = "13px sans-serif";
    ctx.fillText("Run Phase 1 ingestion to plot chunk embeddings.", 24, 40);
    return;
  }

  const sources = [...new Set(pts.map((p) => p.source))];
  const colorMap = {};
  sources.forEach((s, i) => (colorMap[s] = SOURCE_COLORS[i % SOURCE_COLORS.length]));

  const allX = pts.map((p) => p.x).concat(queryPoint ? [queryPoint.x] : []);
  const allY = pts.map((p) => p.y).concat(queryPoint ? [queryPoint.y] : []);
  const minX = Math.min(...allX), maxX = Math.max(...allX);
  const minY = Math.min(...allY), maxY = Math.max(...allY);
  const pad = 34;

  const toCanvas = (x, y) => ({
    cx: pad + ((x - minX) / Math.max(maxX - minX, 1e-6)) * (W - pad * 2),
    cy: H - pad - ((y - minY) / Math.max(maxY - minY, 1e-6)) * (H - pad * 2),
  });

  // Grid & axes
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, H / 2); ctx.lineTo(W - pad, H / 2);
  ctx.moveTo(W / 2, pad); ctx.lineTo(W / 2, H - pad);
  ctx.stroke();

  // Subtle translucent topic cluster halos per document
  sources.forEach((src) => {
    const group = pts.filter((p) => p.source === src).map((p) => toCanvas(p.x, p.y));
    if (group.length < 2) return;
    const mx = group.reduce((a, g) => a + g.cx, 0) / group.length;
    const my = group.reduce((a, g) => a + g.cy, 0) / group.length;
    const r = Math.min(95, Math.max(28, Math.max(...group.map((g) => Math.hypot(g.cx - mx, g.cy - my))) + 14));
    ctx.beginPath();
    ctx.arc(mx, my, r, 0, Math.PI * 2);
    ctx.fillStyle = colorMap[src];
    ctx.globalAlpha = 0.06;
    ctx.fill();
    ctx.globalAlpha = 1.0;
  });

  const highlightSet = new Set(highlightIds || []);
  if (queryPoint) {
    const qPos = toCanvas(queryPoint.x, queryPoint.y);
    ctx.strokeStyle = "rgba(37, 99, 235, 0.5)";
    ctx.lineWidth = 1.8;
    ctx.setLineDash([4, 4]);
    pts.forEach((p) => {
      if (highlightSet.has(p.chunk_id)) {
        const pPos = toCanvas(p.x, p.y);
        ctx.beginPath();
        ctx.moveTo(qPos.cx, qPos.cy);
        ctx.lineTo(pPos.cx, pPos.cy);
        ctx.stroke();
      }
    });
    ctx.setLineDash([]);
  }

  const hits = [];
  pts.forEach((p) => {
    const { cx, cy } = toCanvas(p.x, p.y);
    const isHit = highlightSet.has(p.chunk_id);
    hits.push({ cx, cy, p });
    ctx.beginPath();
    ctx.arc(cx, cy, isHit ? 8 : 5.5, 0, Math.PI * 2);
    ctx.fillStyle = colorMap[p.source] || "#334155";
    ctx.globalAlpha = isHit ? 1.0 : 0.78;
    ctx.fill();
    ctx.globalAlpha = 1.0;
    if (isHit) {
      ctx.lineWidth = 2.2;
      ctx.strokeStyle = "#0f172a";
      ctx.stroke();
    }
  });
  state.mapHitPoints[canvasId] = hits;

  if (queryPoint) {
    const qPos = toCanvas(queryPoint.x, queryPoint.y);
    ctx.fillStyle = "#f59e0b";
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(qPos.cx, qPos.cy, 9.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 11.5px sans-serif";
    const flipLeft = qPos.cx > W - 82;
    ctx.textAlign = flipLeft ? "right" : "left";
    ctx.fillText("★ Query", flipLeft ? qPos.cx - 13 : qPos.cx + 12, qPos.cy + 4);
    ctx.textAlign = "left";
  }

  if (legendId && $(legendId)) {
    $(legendId).innerHTML = sources
      .map((s) => `<span class="legend-item"><span class="legend-dot" style="background:${colorMap[s]}"></span>${escapeHtml(s)}</span>`)
      .join("");
  }
}

function attachMapTooltip(canvasId, tooltipId) {
  const canvas = $(canvasId);
  const tip = $(tooltipId);
  if (!canvas || !tip) return;
  canvas.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const mx = (e.clientX - rect.left) * scaleX;
    const my = (e.clientY - rect.top) * scaleY;
    const hits = state.mapHitPoints[canvasId] || [];
    const found = hits.find((h) => Math.hypot(h.cx - mx, h.cy - my) <= 10);
    if (!found) {
      tip.classList.add("hidden");
      return;
    }
    const p = found.p;
    tip.innerHTML = `<strong>${escapeHtml(p.chunk_id)}</strong><br/><em>${escapeHtml(p.source)}</em><br/>(${p.x.toFixed(2)}, ${p.y.toFixed(2)})<br/><span style="opacity:0.85;">${escapeHtml(p.preview)}…</span>`;
    tip.style.left = `${Math.min(rect.width - 230, e.clientX - rect.left + 12)}px`;
    tip.style.top = `${Math.max(8, e.clientY - rect.top - 12)}px`;
    tip.classList.remove("hidden");
  });
  canvas.addEventListener("mouseleave", () => tip.classList.add("hidden"));
}

/* ==================== DATA LOADING & PHASE 1 HANDLERS ==================== */
async function refreshDocuments() {
  const clean = $("chk-clean-enabled").checked;
  const size = Number($("rng-chunk-size").value);
  const overlap = Number($("rng-chunk-overlap").value);

  const data = await api(
    `/api/documents?clean_enabled=${clean}&strategy=${state.chunkStrategy}&chunk_size=${size}&chunk_overlap=${overlap}`
  );
  state.docs = data.documents || [];
  const select = $("doc-select");
  const prev = state.selectedDocName;
  select.innerHTML = state.docs
    .map((d) => `<option value="${escapeHtml(d.filename)}">${escapeHtml(d.filename)} (${d.chunk_count} chunks)</option>`)
    .join("");

  if (prev && state.docs.some((d) => d.filename === prev)) {
    select.value = prev;
  } else if (state.docs.length) {
    state.selectedDocName = state.docs[0].filename;
    select.value = state.selectedDocName;
  }
  renderSelectedDoc();
}

function renderSelectedDoc() {
  const doc = state.docs.find((d) => d.filename === state.selectedDocName) || state.docs[0];
  if (!doc) return;
  state.selectedDocName = doc.filename;

  $("raw-doc-view").innerHTML = highlightRawJunk(doc.raw_text, doc.metadata?.file_type || "txt");
  $("clean-doc-view").textContent = $("chk-clean-enabled").checked ? doc.cleaned_text : doc.raw_text;

  const st = doc.stats;
  $("clean-stats-pills").innerHTML = [
    `<span class="pill ${st.reduction_pct > 5 ? "good" : ""}">${st.reduction_pct}% noise removed</span>`,
    `<span class="pill">HTML blocks: ${st.html_blocks_removed}</span>`,
    `<span class="pill">Headers/footers: ${st.noise_lines_removed}</span>`,
    `<span class="pill">Hyphens fixed: ${st.hyphenations_repaired}</span>`,
    `<span class="pill">Table lines: ${st.table_lines_normalized}</span>`,
  ].join("");

  renderCleaningFunnel(doc);
  renderChunkVisualizer(doc);
}

async function refreshCatalog() {
  const data = await api("/api/catalog");
  state.coords2d = data.coords_2d || [];
  state.indexMeta = data.meta || {};
  state.staleness = data.staleness || { is_stale: false };

  $("catalog-tbody").innerHTML = (data.records || [])
    .map((r) => {
      const outdatedTag = r.is_outdated ? ` <span class="pill warn">OUTDATED</span>` : "";
      return `<tr>
        <td><code>${escapeHtml(r.chunk_id)}</code></td>
        <td>${escapeHtml(r.source)}${outdatedTag}</td>
        <td>${escapeHtml(r.effective_date)}</td>
        <td>${r.char_count}</td>
        <td><code>[${r.vector_preview.slice(0, 6).join(", ")}, ...]</code></td>
        <td>${escapeHtml(r.text.slice(0, 105))}${r.text.length > 105 ? "..." : ""}</td>
      </tr>`;
    })
    .join("");
  renderVectorStoreDiagram();
  drawMeaningMap("canvas-meaning-p1", "map-legend-p1", null, []);
}

$("doc-select").addEventListener("change", (e) => {
  state.selectedDocName = e.target.value;
  renderSelectedDoc();
});
$("chk-clean-enabled").addEventListener("change", refreshDocuments);
$("rng-chunk-size").addEventListener("input", (e) => {
  $("lbl-chunk-size").textContent = e.target.value;
  refreshDocuments();
});
$("rng-chunk-overlap").addEventListener("input", (e) => {
  $("lbl-chunk-overlap").textContent = e.target.value;
  refreshDocuments();
});

document.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.chunkStrategy = btn.dataset.strategy;
    refreshDocuments();
  });
});

document.querySelectorAll(".chunk-view-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".chunk-view-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.chunkView = btn.dataset.view;
    renderSelectedDoc();
  });
});

$("btn-chunk-trap").addEventListener("click", () => {
  state.chunkStrategy = "fixed_chars";
  document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.strategy === "fixed_chars"));
  $("rng-chunk-size").value = 180;
  $("lbl-chunk-size").textContent = "180";
  $("rng-chunk-overlap").value = 0;
  $("lbl-chunk-overlap").textContent = "0";
  state.selectedDocName = "03_academic_policies_fall_2026.txt";
  refreshDocuments();
  showToast("Broken slice loaded (Fixed 180 chars / 0 overlap). Look for the red scissors on the ruler & ribbon!");
});

$("btn-reindex").addEventListener("click", async () => {
  const btn = $("btn-reindex");
  btn.disabled = true;
  btn.textContent = "Indexing...";
  try {
    const res = await api("/api/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        clean_enabled: $("chk-clean-enabled").checked,
        strategy: state.chunkStrategy,
        chunk_size: Number($("rng-chunk-size").value),
        chunk_overlap: Number($("rng-chunk-overlap").value),
      }),
    });
    await refreshStatus();
    await refreshCatalog();
    showToast(`Indexed ${res.documents_processed} docs -> ${res.chunks_created} chunks in ${res.elapsed_ms} ms!`);
  } catch (err) {
    showToast(`Error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Phase 1: Re-Index Library";
  }
});

$("chk-outdated-doc").addEventListener("change", async (e) => {
  await api("/api/toggle-outdated", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled: e.target.checked }),
  });
  await refreshStatus();
  await refreshDocuments();
  showToast(e.target.checked ? "Added outdated Fall 2025 policy! Re-index to test the lookalike trap." : "Removed outdated Fall 2025 policy.");
});

$("upload-doc-input").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await api("/api/documents/upload", { method: "POST", body: fd });
    await refreshStatus();
    await refreshDocuments();
    showToast(`Uploaded ${res.uploaded}. Watch the STALE INDEX warning — click Re-Index!`);
  } catch (err) {
    showToast(`Upload failed: ${err.message}`);
  }
});

$("btn-sim-edit").addEventListener("click", async () => {
  const res = await api("/api/simulate-edit", { method: "POST" });
  await refreshStatus();
  showToast(`${res.file} ${res.action} on disk — watch the Stale Index badge!`);
});

/* Step 3 Similarity Demo */
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("sim-a").value = chip.dataset.a;
    $("sim-b").value = chip.dataset.b;
    runSimilarityDemo();
  });
});
$("btn-compare-sim").addEventListener("click", runSimilarityDemo);

async function runSimilarityDemo() {
  try {
    const data = await api("/api/similarity-demo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text_a: $("sim-a").value, text_b: $("sim-b").value }),
    });
    const cos = data.cosine_similarity;
    $("sim-result").classList.remove("hidden");
    $("sim-cosine-val").textContent = cos.toFixed(3);
    $("sim-verdict").textContent = cos >= 0.7 ? "Very Similar Meaning" : cos >= 0.4 ? "Somewhat Related" : "Unrelated Ideas";
    $("sim-extra-metrics").textContent = `Provider: ${data.provider} (${data.model}) · dot=${data.dot_product} · Euclidean dist=${data.euclidean_distance}`;
    $("sim-dim-label").textContent = `(${data.dimensions} dims, showing first 10)`;
    $("sim-vec-a").textContent = `[${data.vec_a_preview.slice(0, 10).join(", ")}, ...]`;
    $("sim-vec-b").textContent = `[${data.vec_b_preview.slice(0, 10).join(", ")}, ...]`;

    renderCosineProtractor(cos);
    renderVectorHeatmap(data.vec_a_preview, data.vec_b_preview);
  } catch (err) {
    showToast(err.message);
  }
}

/* ==================== PHASE 2 QUERY & EXPERIMENTS ==================== */
document.querySelectorAll(".q-mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".q-mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.searchMode = btn.dataset.mode;
  });
});
$("rng-top-k").addEventListener("input", (e) => ($("lbl-top-k").textContent = e.target.value));
$("rng-threshold").addEventListener("input", (e) => ($("lbl-threshold").textContent = Number(e.target.value).toFixed(2)));

function setSearchModeUI(mode) {
  state.searchMode = mode;
  document.querySelectorAll(".q-mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
}

document.querySelectorAll(".exp-card").forEach((card) => {
  card.addEventListener("click", async () => {
    const exp = card.dataset.exp;
    $("chk-bury-middle").checked = false;
    $("chk-loose-prompt").checked = false;
    $("chk-threshold").checked = true;
    $("rng-threshold").value = 0.35;
    $("lbl-threshold").textContent = "0.35";
    $("rng-top-k").value = 4;
    $("lbl-top-k").textContent = "4";
    setSearchModeUI("hybrid");

    if (exp === "synonym") {
      $("query-input").value = "I forgot my login — how do I regain access to my campus account?";
    } else if (exp === "exact_code") {
      $("query-input").value = "What voltage and shelf bay is part ZX-4821?";
    } else if (exp === "sliced_chunk") {
      $("query-input").value = "Who approves emergency lab keycard overrides and which form is required?";
    } else if (exp === "lost_middle") {
      $("query-input").value = "What optical density rating must laser goggles have on optical bench OPT-2?";
      $("rng-top-k").value = 12;
      $("lbl-top-k").textContent = "12";
      $("chk-bury-middle").checked = true;
    } else if (exp === "idk_gate") {
      $("query-input").value = "Does the campus cafeteria serve gluten-free pepperoni pizza on Fridays?";
    } else if (exp === "outdated") {
      if (!$("chk-outdated-doc").checked) {
        $("chk-outdated-doc").checked = true;
        await api("/api/toggle-outdated", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled: true }),
        });
        await api("/api/ingest", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ clean_enabled: true, strategy: "paragraph", chunk_size: 480, chunk_overlap: 80 }),
        });
        await refreshStatus();
      }
      $("query-input").value = "What is the late submission grace period policy?";
    } else if (exp === "big_picture") {
      $("query-input").value = "Summarize all documents and count every safety rule across the entire institute.";
    } else if (exp === "counter_memory") {
      $("query-input").value = "Which port must local HTTP dev servers bind to under the Northstar Green Compute Charter?";
      $("chk-closed-book").checked = true;
    }
    runQuery();
  });
});

$("btn-ask").addEventListener("click", runQuery);
$("query-input").addEventListener("keydown", (e) => { if (e.key === "Enter") runQuery(); });

async function runQuery() {
  const btn = $("btn-ask");
  btn.disabled = true;
  btn.textContent = "Searching...";
  try {
    const res = await api("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: $("query-input").value,
        search_mode: state.searchMode,
        top_k: Number($("rng-top-k").value),
        use_reranker: $("chk-reranker").checked,
        reranker_type: "feature",
        threshold_enabled: $("chk-threshold").checked,
        threshold: Number($("rng-threshold").value),
        prompt_mode: $("chk-loose-prompt").checked ? "loose" : "strict",
        bury_in_middle: $("chk-bury-middle").checked,
        include_closed_book: $("chk-closed-book").checked,
      }),
    });
    renderQueryResult(res);
  } catch (err) {
    showToast(`Query failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Ask Open-Book RAG";
  }
}

function renderRankColumn(containerId, items, scoreKey, maxScore, fillColor, showTerms) {
  $(containerId).innerHTML = (items || [])
    .map((item, idx) => {
      const sc = Number(item[scoreKey] || 0);
      const pct = maxScore > 0 ? Math.min(100, Math.round((sc / maxScore) * 100)) : 0;
      const termsHtml = showTerms && item.matched_terms?.length
        ? item.matched_terms.map((t) => `<span class="term-tag">${escapeHtml(t)}</span>`).join("")
        : "";
      return `<div class="rank-item">
        <div class="rank-top">
          <span>#${idx + 1} ${escapeHtml(item.chunk_id)}</span>
          <span>${sc.toFixed(3)}</span>
        </div>
        <div class="rank-score-bar"><div class="rank-score-fill" style="width:${pct}%; background:${fillColor};"></div></div>
        <div class="rank-snippet">${escapeHtml(item.text.slice(0, 110))}...</div>
        ${termsHtml}
      </div>`;
    })
    .join("");
}

function scrollToPassage(chunkId) {
  const el = document.querySelector(`[data-passage-id="${CSS.escape(chunkId)}"]`);
  if (el) {
    el.scrollIntoView({ behavior: "smooth", block: "center" });
    el.classList.add("highlight-flash");
    setTimeout(() => el.classList.remove("highlight-flash"), 2100);
  }
}

function renderQueryResult(res) {
  $("answer-section").classList.remove("hidden");
  renderPhase2Pipeline(res);

  // Warnings
  const wBox = $("warnings-box");
  if (res.warnings?.length) {
    wBox.classList.remove("hidden");
    wBox.innerHTML = res.warnings
      .map((w) => `<div class="warning-item"><strong>${escapeHtml(w.title)}:</strong> ${escapeHtml(w.detail)}</div>`)
      .join("");
  } else {
    wBox.classList.add("hidden");
  }

  // Step 10 Threshold Gate & Gauge
  const tc = res.threshold_check;
  const pill = $("threshold-pill");
  if (tc.abstained) {
    pill.className = "threshold-status threshold-stop";
    pill.textContent = `GATE CLOSED: Abstained (${tc.best_vector_score.toFixed(2)} < ${tc.threshold.toFixed(2)})`;
  } else {
    pill.className = "threshold-status threshold-ok";
    pill.textContent = `GATE OPEN: Vector ${tc.best_vector_score.toFixed(2)} · BM25 ${tc.best_bm25_score.toFixed(2)}`;
  }
  renderThresholdGaugeSVG(tc);

  // Step 9 Answer with inline clickable [S#] citation pills!
  $("answer-meta").textContent = `${res.gen_provider}/${res.gen_model} · ${res.elapsed_ms} ms`;
  const tagMap = {};
  (res.selected_passages || []).forEach((p) => { tagMap[p.tag] = p.chunk_id; });
  const answerHtml = escapeHtml(res.answer).replace(/\[S(\d+)\]/g, (full, n) => {
    const cid = tagMap[`S${n}`];
    if (!cid) return full;
    return `<button type="button" class="inline-cite" data-chunk="${escapeHtml(cid)}">[S${n}]</button>`;
  });
  $("rag-answer-body").innerHTML = answerHtml;

  $("citations-bar").innerHTML = (res.citations || [])
    .map((c) => `<button class="cite-btn" data-chunk="${escapeHtml(c.chunk_id)}">[${escapeHtml(c.tag)}] ${escapeHtml(c.source)}${c.is_outdated ? " (OUTDATED)" : ""}</button>`)
    .join("");

  document.querySelectorAll(".cite-btn, .inline-cite").forEach((btn) => {
    btn.addEventListener("click", () => scrollToPassage(btn.dataset.chunk));
  });

  if (res.closed_book_answer) {
    $("closed-book-panel").classList.remove("hidden");
    $("closed-book-body").textContent = res.closed_book_answer;
  } else {
    $("closed-book-panel").classList.add("hidden");
  }

  // Step 5 & 6 RRF Funnel SVG + 3-Column Comparison
  renderRRFFunnelSVG(res.bm25_results, res.vector_results, res.hybrid_results);
  const maxBm25 = Math.max(1, ...(res.bm25_results || []).map((x) => x.bm25_score || 0));
  const maxHyb = Math.max(0.5, ...(res.hybrid_results || []).map((x) => x.hybrid_score || 0));
  renderRankColumn("col-bm25-list", res.bm25_results.slice(0, 6), "bm25_score", maxBm25, "#0f766e", true);
  renderRankColumn("col-vec-list", res.vector_results.slice(0, 6), "vector_score", 1.0, "#6d28d9", false);
  renderRankColumn("col-hyb-list", res.hybrid_results.slice(0, 6), "hybrid_score", maxHyb, "#1d4ed8", true);

  // Step 7 Reranker Slope Graph + Detail List
  $("rerank-mode-badge").textContent = `Mode: ${res.rerank.mode_used}`;
  renderRerankSlopeSVG(res.rerank.comparison);
  const comps = res.rerank.comparison || [];
  $("rerank-list").innerHTML = comps.length
    ? comps.slice(0, 7).map((r) => {
        const cls = r.rank_delta > 0 ? "delta-up" : r.rank_delta < 0 ? "delta-down" : "delta-same";
        const arrow = r.rank_delta > 0 ? `▲ +${r.rank_delta}` : r.rank_delta < 0 ? `▼ ${r.rank_delta}` : "= 0";
        return `<div class="rerank-row">
          <div><strong>#${r.rank_after}</strong> <span class="muted">(was #${r.rank_before})</span> <code>${escapeHtml(r.chunk_id)}</code>
          <div class="muted tiny">${escapeHtml((r.reasons || []).join(" · "))}</div></div>
          <span class="delta-badge ${cls}">${arrow}</span>
        </div>`;
      }).join("")
    : "";

  // Step 8 Prompt Sandwich + Lost in the Middle U-Curve + Raw Prompt
  renderPromptVisuals(res);
  $("exact-prompt-view").textContent = res.exact_prompt;
  $("prompt-size-badge").textContent = `${res.prompt_chars} chars · ~${res.prompt_tokens_approx} tokens`;

  // Full passages list
  $("selected-passages-list").innerHTML = (res.selected_passages || [])
    .map((p) => {
      const outdated = p.metadata?.is_outdated ? ` <span class="pill warn">OUTDATED</span>` : "";
      return `<div class="passage-card" data-passage-id="${escapeHtml(p.chunk_id)}">
        <div class="passage-head">
          <span>[${escapeHtml(p.tag)}] ${escapeHtml(p.source)} &mdash; <code>${escapeHtml(p.chunk_id)}</code>${outdated}</span>
          <span class="muted">Date: ${escapeHtml(p.metadata?.effective_date || "unknown")}</span>
        </div>
        <div class="passage-body">${escapeHtml(p.text)}</div>
      </div>`;
    }).join("");

  state.lastQuery2d = res.query_2d;
  state.lastSelectedChunkIds = (res.selected_passages || []).map((p) => p.chunk_id);
  drawMeaningMap("canvas-meaning-p2", null, state.lastQuery2d, state.lastSelectedChunkIds);
}

/* ==================== STEP 11 EVALUATION ==================== */
$("btn-run-eval").addEventListener("click", async () => {
  const btn = $("btn-run-eval");
  btn.disabled = true;
  btn.textContent = "Running 25 Questions...";
  try {
    const report = await api("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        search_mode: state.searchMode,
        top_k: Number($("rng-top-k").value),
        use_reranker: $("chk-reranker").checked,
        threshold_enabled: $("chk-threshold").checked,
        threshold: Number($("rng-threshold").value),
        prompt_mode: $("chk-loose-prompt").checked ? "loose" : "strict",
      }),
    });

    renderEvalDiagnosticSVG(report);
    $("eval-kpi-row").classList.remove("hidden");
    $("kpi-retrieval").textContent = `${report.retrieval_score_pct}%`;
    $("kpi-retrieval-sub").textContent = `${report.retrieval_passes} / ${report.total_questions} passed`;
    $("kpi-generation").textContent = `${report.generation_score_pct}%`;
    $("kpi-generation-sub").textContent = `${report.generation_passes} / ${report.total_questions} passed`;
    $("kpi-mrr").textContent = report.mrr.toFixed(3);
    $("eval-verdict-pills").innerHTML = Object.entries(report.verdict_counts)
      .filter(([, count]) => count > 0)
      .map(([label, count]) => `<span class="pill">${escapeHtml(label)}: ${count}</span>`)
      .join("");

    $("eval-tbody").innerHTML = report.results.map((r) => {
      const retBadge = r.retrieval_pass ? `<span class="pill good">PASS</span>` : `<span class="pill bad">MISS</span>`;
      const genBadge = r.generation_pass ? `<span class="pill good">PASS</span>` : `<span class="pill bad">FAIL</span>`;
      return `<tr>
        <td><strong>${escapeHtml(r.id)}</strong></td>
        <td>${escapeHtml(r.category)}</td>
        <td>${escapeHtml(r.question)}</td>
        <td>${retBadge}</td>
        <td>${genBadge}</td>
        <td>${r.rank_found ? `#${r.rank_found}` : "-"}</td>
        <td>${r.best_vector_score.toFixed(2)}</td>
        <td><strong>${escapeHtml(r.verdict)}</strong><div class="muted tiny">${escapeHtml(r.diagnosis)}</div></td>
      </tr>`;
    }).join("");
    showToast(`Evaluation done: Retrieval ${report.retrieval_score_pct}% | Generation ${report.generation_score_pct}%`);
  } catch (err) {
    showToast(`Eval failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run 25-Question Evaluation";
  }
});

/* ==================== PROVIDER MODAL ==================== */
$("btn-open-provider").addEventListener("click", () => $("provider-modal").classList.remove("hidden"));
$("btn-close-modal").addEventListener("click", () => $("provider-modal").classList.add("hidden"));
$("btn-save-provider").addEventListener("click", async () => {
  try {
    const res = await api("/api/provider", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider: $("prov-select").value,
        ollama_base_url: $("prov-ollama-url").value,
        ollama_embed_model: $("prov-ollama-embed").value,
        ollama_chat_model: $("prov-ollama-chat").value,
        gemini_api_key: $("prov-gemini-key").value || null,
        openai_api_key: $("prov-openai-key").value || null,
      }),
    });
    $("provider-modal").classList.add("hidden");
    await refreshStatus();
    showToast(`Provider set to ${res.active_provider.toUpperCase()}. Re-index if you changed embedding models.`);
  } catch (err) {
    showToast(err.message);
  }
});

/* ==================== BOOT ==================== */
(async () => {
  renderPhase1Pipeline();
  renderPhase2Pipeline();
  renderEvalDiagnosticSVG(null);
  attachMapTooltip("canvas-meaning-p1", "map-tooltip-p1");
  attachMapTooltip("canvas-meaning-p2", "map-tooltip-p2");
  await refreshStatus();
  await refreshDocuments();
  await refreshCatalog();
  runSimilarityDemo();
})();
