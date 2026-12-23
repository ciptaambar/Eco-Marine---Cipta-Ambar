import { renderCategoryDonut, renderDailyTrendChart, renderEfficiencyCompareChart } from "./charts.js";
import { renderDetectionCanvas } from "./detection-canvas.js";
import { initGreenChat } from "./green-chat.js";
import { computeFileSha256, optimizeImageForGreenAI } from "./green-optimizer.js";

const VIEW_META = {
  dashboard: {
    title: "Dashboard Pemantauan Polusi Laut",
    subtitle: "Ringkasan kondisi pesisir, tingkat keparahan, dan telemetri komputasi hemat energi",
  },
  detect: {
    title: "Deteksi AI & Unggah Citra",
    subtitle: "Inferensi ringan INT8 dengan kompresi input dan deduplikasi cache SHA-256",
  },
  data: {
    title: "Pengelolaan Data Pemantauan",
    subtitle: "Basis data lokal SQLite dengan filter multi-kriteria, verifikasi, dan operasi CRUD",
  },
  analytics: {
    title: "Visualisasi Grafik & Tren",
    subtitle: "Distribusi kategori pencemaran, tren observasi, dan perbandingan performa model",
  },
  reports: {
    title: "Laporan Hasil Pemantauan",
    subtitle: "Pratinjau laporan terstruktur serta ekspor CSV, JSON, dan cetak PDF",
  },
  green: {
    title: "Evaluasi Green Computing & Keberlanjutan",
    subtitle: "Manfaat konservasi laut dan audit efisiensi komputasi sistem AquaGreen AI",
  },
};

const state = {
  config: null,
  analytics: null,
  records: [],
  currentDetection: null,
  highlightedBoxId: null,
  batchFiles: [],
  deleteTargetId: null,
  editMode: "edit", // "edit" | "create"
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function showToast(message, isError = false) {
  const region = $("#toast-region");
  const el = document.createElement("div");
  el.className = `toast ${isError ? "is-error" : ""}`;
  el.textContent = message;
  region.appendChild(el);
  setTimeout(() => {
    el.remove();
  }, 3600);
}

function formatBytes(bytes) {
  if (!bytes || bytes < 1024) return `${bytes || 0} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function severityBadgeClass(sev) {
  if (sev === "Kritis") return "badge-danger";
  if (sev === "Tinggi") return "badge-warning";
  if (sev === "Sedang") return "badge-info";
  return "badge-success";
}

function statusBadgeClass(st) {
  if (st === "Ditindaklanjuti") return "badge-success";
  if (st === "Terverifikasi") return "badge-info";
  if (st === "False Positive") return "badge-neutral";
  return "badge-warning";
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch (_) {
      // keep default msg
    }
    throw new Error(msg);
  }
  return res.json();
}

function switchView(viewName) {
  $$(".view-section").forEach((sec) => {
    const active = sec.id === `view-${viewName}`;
    sec.hidden = !active;
    sec.classList.toggle("is-active", active);
  });

  $$(".nav-item").forEach((btn) => {
    const active = btn.dataset.view === viewName;
    btn.classList.toggle("is-active", active);
    if (active) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  });

  const meta = VIEW_META[viewName] || VIEW_META.dashboard;
  $("#page-title").textContent = meta.title;
  $("#page-subtitle").textContent = meta.subtitle;

  if (viewName === "analytics" && state.analytics) {
    renderAnalyticsCharts();
  } else if (viewName === "reports") {
    loadReportData();
  } else if (viewName === "green") {
    renderGreenEvaluation();
  }
}

function populateCategorySelects() {
  if (!state.config) return;
  const classes = state.config.pollution_classes;
  const selects = ["#filter-category", "#report-category", "#edit-category"];
  selects.forEach((selId) => {
    const el = $(selId);
    if (!el) return;
    const keepFirst = selId !== "#edit-category";
    el.innerHTML = keepFirst ? `<option value="all">Semua Kategori</option>` : "";
    Object.entries(classes).forEach(([key, meta]) => {
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = meta.label_id;
      el.appendChild(opt);
    });
  });
}

function renderHeaderModelInfo() {
  const m = state.config?.model_info;
  if (!m) return;
  const hdrMeta = $("#header-model-meta");
  if (hdrMeta) hdrMeta.textContent = `${m.name} · ${m.size_kb} KB`;
  const evalSize = $("#eval-model-size");
  if (evalSize) evalSize.textContent = `${m.size_kb} KB (${m.size_mb} MB)`;
}

function renderSamplesGrid() {
  const wrap = $("#sample-cards");
  if (!wrap || !state.config) return;
  const samples = state.config.demo_samples || [];
  wrap.innerHTML = samples
    .map((s) => {
      const catLabel = state.config.pollution_classes[s.expected_category]?.label_id || s.expected_category;
      const thumbHtml = s.available
        ? `<img class="sample-thumb" src="${esc(s.url)}" alt="${esc(s.title)}" loading="lazy" />`
        : `<div class="sample-thumb" style="display:grid;place-items:center;font-size:0.75rem;color:#5f7880;">Sampel Siap</div>`;
      return `
        <button type="button" class="sample-card" data-sample-id="${esc(s.id)}">
          ${thumbHtml}
          <div class="sample-title">${esc(s.title)}</div>
          <div class="sample-meta">${esc(catLabel)} · ${s.size_kb} KB</div>
        </button>
      `;
    })
    .join("");
}

function renderDashboard() {
  const a = state.analytics;
  if (!a) return;
  const t = a.totals;
  const g = a.green_efficiency;

  $("#kpi-total-images").textContent = String(t.total_images);
  $("#kpi-total-objects").textContent = `${t.total_objects} objek polusi terdeteksi (${t.polluted_images} zona tercemar)`;
  $("#kpi-high-risk").textContent = String(t.high_alert_areas);
  $("#kpi-pending-verify").textContent = `${t.pending_verification} menunggu verifikasi petugas`;
  $("#kpi-avg-latency").textContent = `${g.avg_latency_ms} ms`;
  $("#kpi-cache-rate").textContent = `Rasio cache hit: ${g.cache_hit_rate_pct}% (${g.cache_hits} dari ${g.total_inferences})`;
  $("#kpi-energy-saved").textContent = `${g.energy_saved_pct}%`;
  $("#kpi-bandwidth-saved").textContent = `Bandwidth dihemat: ${g.total_bandwidth_saved_mb} MB (${g.bandwidth_saved_pct}%)`;

  const catWrap = $("#dashboard-category-bars");
  catWrap.innerHTML = a.category_distribution
    .map(
      (c) => `
      <div class="cat-bar-row">
        <div class="cat-bar-meta">
          <span>${esc(c.label)}</span>
          <span class="tabular-nums">${c.count} (${c.percentage}%)</span>
        </div>
        <div class="cat-bar-track">
          <div class="cat-bar-fill" style="width:${Math.max(c.percentage, c.count ? 4 : 0)}%;background:${esc(c.color)};"></div>
        </div>
      </div>
    `
    )
    .join("");

  const telWrap = $("#dashboard-telemetry");
  telWrap.innerHTML = `
    <div class="tel-item">
      <div class="tel-label">Latensi Model INT8 (Tanpa Cache)</div>
      <div class="tel-val tabular-nums">${g.avg_model_latency_ms} ms</div>
    </div>
    <div class="tel-item">
      <div class="tel-label">Hash Unik Tersimpan di Cache</div>
      <div class="tel-val tabular-nums">${g.cached_unique_hashes} citra</div>
    </div>
    <div class="tel-item">
      <div class="tel-label">Energi Terpakai vs Baseline Cloud</div>
      <div class="tel-val tabular-nums">${g.total_energy_mwh} / ${g.total_baseline_mwh} mWh</div>
    </div>
    <div class="tel-item">
      <div class="tel-label">Estimasi Emisi CO2 Dihemat</div>
      <div class="tel-val tabular-nums">${g.total_co2_saved_mg} mgCO2e</div>
    </div>
  `;

  const recentBody = $("#dashboard-recent-body");
  const recent = state.records.slice(0, 6);
  if (!recent.length) {
    recentBody.innerHTML = `<tr><td colspan="8" class="empty-state">Belum ada riwayat inspeksi.</td></tr>`;
    return;
  }

  recentBody.innerHTML = recent
    .map((r) => {
      const m = r.metrics || {};
      const cacheTag = m.cache_hit ? `<span class="badge badge-success">Cache Hit</span>` : `${m.inference_ms} ms`;
      return `
        <tr>
          <td class="tabular-nums">${esc(r.observed_at)}</td>
          <td>
            <div class="cell-main">${esc(r.location)}</div>
            <div class="cell-sub">${esc(r.filename)}</div>
          </td>
          <td>${esc(r.dominant_label)}</td>
          <td class="tabular-nums">${Math.round(r.confidence_avg * 100)}%</td>
          <td><span class="badge ${severityBadgeClass(r.severity)}">${esc(r.severity)}</span></td>
          <td class="tabular-nums">${cacheTag} · -${m.bandwidth_saved_pct}%</td>
          <td><span class="badge ${statusBadgeClass(r.verification_status)}">${esc(r.verification_status)}</span></td>
          <td class="text-right">
            <button type="button" class="btn btn-secondary btn-xs" data-inspect-id="${r.id}">Lihat</button>
          </td>
        </tr>
      `;
    })
    .join("");
}

function renderDataTable() {
  const tbody = $("#data-table-body");
  $("#data-count-label").textContent = `Menampilkan ${state.records.length} catatan pemantauan`;

  if (!state.records.length) {
    tbody.innerHTML = `<tr><td colspan="9"><div class="empty-state"><h3>Tidak ada data sesuai filter</h3><p>Ubah kriteria pencarian atau unggah citra baru pada tab Deteksi AI.</p></div></td></tr>`;
    return;
  }

  tbody.innerHTML = state.records
    .map((r) => {
      const m = r.metrics || {};
      const speedText = m.cache_hit ? `Cache (${m.inference_ms} ms)` : `${m.inference_ms} ms`;
      return `
        <tr>
          <td class="tabular-nums">#${r.id}</td>
          <td class="tabular-nums">${esc(r.observed_at)}</td>
          <td>
            <div class="cell-main">${esc(r.location)}</div>
            <div class="cell-sub">${esc(r.filename)}</div>
          </td>
          <td>${esc(r.dominant_label)}</td>
          <td class="tabular-nums">${Math.round(r.confidence_avg * 100)}% (${r.detection_count} area)</td>
          <td><span class="badge ${severityBadgeClass(r.severity)}">${esc(r.severity)}</span></td>
          <td><span class="badge ${statusBadgeClass(r.verification_status)}">${esc(r.verification_status)}</span></td>
          <td class="tabular-nums">
            <div>${speedText}</div>
            <div class="cell-sub">${formatBytes(m.original_bytes)} &rarr; ${formatBytes(m.optimized_bytes)}</div>
          </td>
          <td class="text-right">
            <div class="row-actions">
              <button type="button" class="btn btn-secondary btn-xs" data-inspect-id="${r.id}">Visual</button>
              <button type="button" class="btn btn-secondary btn-xs" data-edit-id="${r.id}">Edit</button>
              <button type="button" class="btn btn-ghost btn-xs text-danger" data-delete-id="${r.id}">Hapus</button>
            </div>
          </td>
        </tr>
      `;
    })
    .join("");
}

function renderCurrentDetection() {
  const rec = state.currentDetection;
  if (!rec) {
    $("#detect-empty-state").hidden = false;
    $("#detect-result-content").hidden = true;
    return;
  }

  $("#detect-empty-state").hidden = true;
  $("#detect-result-content").hidden = false;

  const m = rec.metrics || {};
  const cacheBadge = $("#result-cache-badge");
  if (m.cache_hit) {
    cacheBadge.className = "badge badge-success";
    cacheBadge.textContent = `Cache Hit (${m.inference_ms} ms · 0% Beban Model)`;
  } else {
    cacheBadge.className = "badge badge-info";
    cacheBadge.textContent = `Inferensi Baru (${m.inference_ms} ms · ${m.quantization})`;
  }

  $("#res-category").textContent = rec.dominant_label;
  $("#res-confidence").textContent = `${(rec.confidence_avg * 100).toFixed(1)}%`;

  const sevEl = $("#res-severity");
  sevEl.className = `badge ${severityBadgeClass(rec.severity)}`;
  sevEl.textContent = rec.severity;

  $("#res-verify-select").value = rec.verification_status;

  renderDetectionCanvas($("#detection-canvas"), rec.image_url, rec.detections, state.highlightedBoxId);

  const boxWrap = $("#res-boxes-list");
  if (!rec.detections || !rec.detections.length) {
    boxWrap.innerHTML = `<span class="badge badge-success">Tidak ada area polusi terdeteksi (Zona Bersih)</span>`;
  } else {
    boxWrap.innerHTML = rec.detections
      .map(
        (b, i) => `
        <button type="button" class="box-chip ${state.highlightedBoxId === b.box_id ? "is-highlighted" : ""}" data-box-id="${esc(b.box_id)}">
          <span class="box-swatch" style="background:${esc(b.color)};"></span>
          <span>#${i + 1} ${esc(b.label_id)} · ${Math.round(b.confidence * 100)}%</span>
        </button>
      `
      )
      .join("");
  }

  $("#res-green-metrics").innerHTML = `
    <div class="kv-card"><div class="k">Ukuran Asli &rarr; Optimasi</div><div class="v">${formatBytes(m.original_bytes)} &rarr; ${formatBytes(m.optimized_bytes)} (-${m.bandwidth_saved_pct}%)</div></div>
    <div class="kv-card"><div class="k">Dimensi Input Model</div><div class="v">${esc(m.original_dimensions)} &rarr; ${esc(m.processed_dimensions)}</div></div>
    <div class="kv-card"><div class="k">Latensi Pra-proses / AI</div><div class="v">${m.preprocess_ms} ms / ${m.inference_ms} ms</div></div>
    <div class="kv-card"><div class="k">Model Aktif</div><div class="v">${esc(m.model_name)} (${(m.model_size_mb * 1024).toFixed(1)} KB)</div></div>
    <div class="kv-card"><div class="k">Energi vs Baseline Cloud</div><div class="v">${m.estimated_energy_mwh} vs ${m.baseline_energy_mwh} mWh</div></div>
    <div class="kv-card"><div class="k">Penghematan Energi &amp; CO2</div><div class="v">${m.energy_saved_pct}% (${m.co2_saved_mg} mgCO2e)</div></div>
  `;

  const catInfo = state.config?.pollution_classes?.[rec.dominant_category];
  if (catInfo) {
    $("#res-impact-box").innerHTML = `
      <strong>Dampak Ekologis:</strong> ${esc(catInfo.env_impact)}<br>
      <strong>Rekomendasi Tindakan:</strong> ${esc(catInfo.mitigation)}
    `;
  }
}

function renderAnalyticsCharts() {
  if (!state.analytics || !state.config) return;
  renderCategoryDonut($("#chart-category-donut"), state.analytics.category_distribution);
  renderEfficiencyCompareChart($("#chart-efficiency-compare"), state.config.benchmarks, state.analytics.green_efficiency);
  renderDailyTrendChart($("#chart-daily-trend"), state.analytics.daily_trend);
}

function renderGreenEvaluation() {
  const g = state.analytics?.green_efficiency;
  if (!g) return;
  $("#green-audit-kpis").innerHTML = `
    <article class="kpi-card">
      <div class="kpi-label">Total Inferensi Dijalankan</div>
      <div class="kpi-value tabular-nums">${g.total_inferences}</div>
      <div class="kpi-foot">${g.cache_hits} diselesaikan via cache (${g.cache_hit_rate_pct}%)</div>
    </article>
    <article class="kpi-card">
      <div class="kpi-label">Penghematan Bandwidth Input</div>
      <div class="kpi-value tabular-nums text-accent">${g.bandwidth_saved_pct}%</div>
      <div class="kpi-foot">${g.total_original_mb} MB asli &rarr; ${g.total_optimized_mb} MB diproses</div>
    </article>
    <article class="kpi-card">
      <div class="kpi-label">Rata-rata Latensi Sistem</div>
      <div class="kpi-value tabular-nums">${g.avg_latency_ms} ms</div>
      <div class="kpi-foot">Model INT8 tanpa cache: ${g.avg_model_latency_ms} ms</div>
    </article>
    <article class="kpi-card">
      <div class="kpi-label">Total Energi &amp; Emisi Dihemat</div>
      <div class="kpi-value tabular-nums text-accent">${g.energy_saved_pct}%</div>
      <div class="kpi-foot">${g.total_co2_saved_mg} mgCO2e lebih hemat vs cloud baseline</div>
    </article>
  `;
}

function getReportFilterQuery() {
  const params = new URLSearchParams();
  const cat = $("#report-category").value;
  const st = $("#report-status").value;
  const df = $("#report-from").value;
  const dt = $("#report-to").value;
  if (cat && cat !== "all") params.set("category", cat);
  if (st && st !== "all") params.set("status", st);
  if (df) params.set("date_from", df);
  if (dt) params.set("date_to", dt);
  return params.toString();
}

async function loadReportData() {
  const q = getReportFilterQuery();
  const res = await apiFetch(`/api/detections?${q}&limit=500`);
  const items = res.items || [];
  const total = items.length;
  const highRisk = items.filter((r) => r.severity === "Tinggi" || r.severity === "Kritis").length;
  const cacheHits = items.filter((r) => r.metrics?.cache_hit).length;
  const avgLat = total ? (items.reduce((a, r) => a + (r.metrics?.inference_ms || 0), 0) / total).toFixed(2) : "0.00";
  const totalCo2 = items.reduce((a, r) => a + (r.metrics?.co2_saved_mg || 0), 0).toFixed(1);

  $("#report-generated-meta").textContent = `Tanggal Cetak: ${new Date().toLocaleString("id-ID")} · Model: ${state.config?.model_info?.name || "EcoMarine-INT8"}`;
  const catText = $("#report-category").selectedOptions[0]?.textContent || "Semua";
  $("#report-scope-badge").textContent = `Cakupan: ${catText} (${total} Data)`;

  $("#report-kpis").innerHTML = `
    <div class="kv-card"><div class="k">Total Catatan</div><div class="v">${total}</div></div>
    <div class="kv-card"><div class="k">Risiko Tinggi / Kritis</div><div class="v text-danger">${highRisk}</div></div>
    <div class="kv-card"><div class="k">Rata-rata Latensi / Cache Hit</div><div class="v">${avgLat} ms (${cacheHits} hit)</div></div>
    <div class="kv-card"><div class="k">Total CO2 Dihemat</div><div class="v text-accent">${totalCo2} mgCO2e</div></div>
  `;

  const catCounts = {};
  Object.keys(state.config?.pollution_classes || {}).forEach((k) => (catCounts[k] = 0));
  items.forEach((r) => {
    catCounts[r.dominant_category] = (catCounts[r.dominant_category] || 0) + 1;
  });

  $("#report-category-body").innerHTML = Object.entries(state.config?.pollution_classes || {})
    .map(([k, meta]) => {
      const cnt = catCounts[k] || 0;
      const pct = total ? ((cnt / total) * 100).toFixed(1) : "0.0";
      return `
        <tr>
          <td><strong>${esc(meta.label_id)}</strong></td>
          <td class="tabular-nums">${cnt}</td>
          <td class="tabular-nums">${pct}%</td>
          <td>${esc(meta.mitigation)}</td>
        </tr>
      `;
    })
    .join("");

  const recBody = $("#report-records-body");
  if (!items.length) {
    recBody.innerHTML = `<tr><td colspan="7" style="text-align:center;">Tidak ada data pada rentang filter laporan ini.</td></tr>`;
    return;
  }

  recBody.innerHTML = items
    .map((r) => {
      const m = r.metrics || {};
      return `
        <tr>
          <td class="tabular-nums">${esc(r.observed_at)}</td>
          <td>${esc(r.location)}</td>
          <td>${esc(r.dominant_label)}</td>
          <td class="tabular-nums">${Math.round(r.confidence_avg * 100)}%</td>
          <td>${esc(r.severity)}</td>
          <td>${esc(r.verification_status)}</td>
          <td class="tabular-nums">${m.inference_ms} ms / -${m.bandwidth_saved_pct}%</td>
        </tr>
      `;
    })
    .join("");
}

async function refreshData() {
  const params = new URLSearchParams();
  const search = $("#filter-search")?.value?.trim();
  const cat = $("#filter-category")?.value;
  const sev = $("#filter-severity")?.value;
  const st = $("#filter-status")?.value;
  const df = $("#filter-date-from")?.value;
  const dt = $("#filter-date-to")?.value;

  if (search) params.set("search", search);
  if (cat && cat !== "all") params.set("category", cat);
  if (sev && sev !== "all") params.set("severity", sev);
  if (st && st !== "all") params.set("status", st);
  if (df) params.set("date_from", df);
  if (dt) params.set("date_to", dt);

  const [analytics, listRes] = await Promise.all([
    apiFetch("/api/analytics"),
    apiFetch(`/api/detections?${params.toString()}`),
  ]);
  state.analytics = analytics;
  state.records = listRes.items || [];

  renderDashboard();
  renderDataTable();
  renderGreenEvaluation();
  if (!$("#view-analytics").hidden) {
    renderAnalyticsCharts();
  }
  if (!$("#view-reports").hidden) {
    loadReportData();
  }
}

async function analyzeSingleFile(fileOrBlob, meta = {}) {
  const resolutionMode = $("#detect-resolution").value;
  const compressEnabled = $("#toggle-compress").checked;
  const useCache = $("#toggle-cache").checked;
  const hasPillow = Boolean(state.config?.model_info?.has_pillow);
  const locationVal = meta.location || $("#detect-location").value || "Zona Pemantauan Pesisir";
  const observedVal = $("#detect-date").value || new Date().toISOString().slice(0, 10);
  const notesVal = meta.notes || $("#detect-notes").value || "";
  const fnameVal = meta.filename || fileOrBlob.name || "capture.png";

  // Jalur nol-unggah (zero-upload) jika SHA-256 cocok di cache server
  if (useCache) {
    const tHash0 = performance.now();
    const { hash, sizeBytes } = await computeFileSha256(fileOrBlob);
    const hashMs = Math.max(0.1, performance.now() - tHash0);
    const cacheForm = new FormData();
    cacheForm.append("original_hash", hash);
    cacheForm.append("filename", fnameVal);
    cacheForm.append("location", locationVal);
    cacheForm.append("observed_at", observedVal);
    cacheForm.append("resolution_mode", resolutionMode);
    cacheForm.append("original_size_bytes", String(sizeBytes));
    cacheForm.append("client_preprocess_ms", hashMs.toFixed(2));
    cacheForm.append("notes", notesVal);
    if (meta.storedPath) {
      cacheForm.append("stored_path_override", meta.storedPath);
    }

    const cacheRes = await apiFetch("/api/analyze-cached", { method: "POST", body: cacheForm });
    if (cacheRes.hit && cacheRes.record) {
      state.currentDetection = cacheRes.record;
      state.highlightedBoxId = null;
      renderCurrentDetection();
      await refreshData();
      return cacheRes.record;
    }
  }

  const opt = await optimizeImageForGreenAI(fileOrBlob, {
    filename: fnameVal,
    resolutionMode,
    compressEnabled,
    hasPillow,
  });

  const form = new FormData();
  form.append("file", opt.optimizedBlob, opt.filename);
  form.append("location", locationVal);
  form.append("observed_at", observedVal);
  form.append("resolution_mode", resolutionMode);
  form.append("use_cache", String(useCache));
  form.append("save_to_db", "true");
  form.append("original_size_bytes", String(opt.originalSizeBytes));
  form.append("original_width", String(opt.originalWidth));
  form.append("original_height", String(opt.originalHeight));
  form.append("client_preprocess_ms", String(opt.clientPreprocessMs));
  form.append("original_hash", opt.originalHash);
  form.append("notes", notesVal);

  const result = await apiFetch("/api/analyze", { method: "POST", body: form });
  state.currentDetection = result;
  state.highlightedBoxId = null;
  renderCurrentDetection();
  await refreshData();
  return result;
}

async function runSampleDemo(sampleId) {
  const sample = (state.config?.demo_samples || []).find((s) => s.id === sampleId);
  if (!sample) return;
  try {
    showToast(`Mengoptimalkan & menganalisis sampel "${sample.title}"...`);
    $("#detect-location").value = sample.location;
    $("#detect-notes").value = sample.description;

    if (sample.available) {
      const resp = await fetch(sample.url);
      const blob = await resp.blob();
      const res = await analyzeSingleFile(blob, {
        filename: sample.filename,
        location: sample.location,
        notes: sample.description,
        storedPath: sample.url,
      });
      const modeMsg = res.metrics?.cache_hit ? "Cache Hit (<1 ms, 0 B diunggah ulang)!" : `Terdeteksi: ${res.dominant_label}`;
      showToast(modeMsg);
    } else {
      const form = new FormData();
      form.append("sample_id", sampleId);
      form.append("resolution_mode", $("#detect-resolution").value);
      form.append("use_cache", String($("#toggle-cache").checked));
      const res = await apiFetch("/api/analyze-sample", { method: "POST", body: form });
      state.currentDetection = res;
      renderCurrentDetection();
      await refreshData();
      showToast(`Sampel dianalisis: ${res.dominant_label}`);
    }
  } catch (err) {
    showToast(`Gagal menganalisis sampel: ${err.message}`, true);
  }
}

function handleSelectedFiles(fileList) {
  const files = Array.from(fileList || []).filter((f) => f.type.startsWith("image/"));
  if (!files.length) {
    showToast("Pilih berkas gambar yang valid (JPG/PNG/WebP).", true);
    return;
  }

  if (files.length === 1) {
    $("#batch-queue-box").hidden = true;
    state.batchFiles = [];
    analyzeSingleFile(files[0])
      .then((res) => {
        const note = res.metrics?.cache_hit ? "Cache Hit! Gambar identik dimuat instan." : `Analisis selesai: ${res.dominant_label}`;
        showToast(note);
      })
      .catch((err) => showToast(`Gagal menganalisis: ${err.message}`, true));
  } else {
    state.batchFiles = files;
    $("#batch-queue-box").hidden = false;
    $("#batch-summary-text").textContent = `${files.length} berkas siap dianalisis batch`;
    $("#batch-file-list").innerHTML = files
      .map((f) => `<li>${esc(f.name)} (${formatBytes(f.size)})</li>`)
      .join("");
  }
}

async function runBatchQueue() {
  if (!state.batchFiles.length) return;
  const btn = $("#btn-run-batch");
  btn.disabled = true;
  btn.textContent = "Memproses...";
  let okCount = 0;
  try {
    for (const file of state.batchFiles) {
      await analyzeSingleFile(file);
      okCount += 1;
    }
    showToast(`Batch selesai: ${okCount} citra berhasil dianalisis dan disimpan.`);
    state.batchFiles = [];
    $("#batch-queue-box").hidden = true;
  } catch (err) {
    showToast(`Batch terhenti (${okCount} berhasil): ${err.message}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Analisis Semua Antrean";
  }
}

function openInspectDialog(id) {
  const rec = state.records.find((r) => r.id === id) || (state.currentDetection?.id === id ? state.currentDetection : null);
  if (!rec) return;
  $("#detail-title").textContent = `Inspeksi #${rec.id} — ${rec.dominant_label}`;
  renderDetectionCanvas($("#detail-canvas"), rec.image_url, rec.detections, null);
  const m = rec.metrics || {};
  $("#detail-meta-grid").innerHTML = `
    <div class="kv-card"><div class="k">Lokasi</div><div class="v">${esc(rec.location)}</div></div>
    <div class="kv-card"><div class="k">Tanggal &amp; Berkas</div><div class="v">${esc(rec.observed_at)} · ${esc(rec.filename)}</div></div>
    <div class="kv-card"><div class="k">Confidence / Keparahan</div><div class="v">${(rec.confidence_avg * 100).toFixed(1)}% · ${esc(rec.severity)}</div></div>
    <div class="kv-card"><div class="k">Status Verifikasi</div><div class="v">${esc(rec.verification_status)}</div></div>
    <div class="kv-card"><div class="k">Kompresi Input</div><div class="v">${formatBytes(m.original_bytes)} &rarr; ${formatBytes(m.optimized_bytes)} (-${m.bandwidth_saved_pct}%)</div></div>
    <div class="kv-card"><div class="k">Latensi &amp; Cache</div><div class="v">${m.inference_ms} ms (${m.cache_hit ? "Cache Hit" : "Model INT8"})</div></div>
  `;
  $("#dialog-detail").showModal();
}

function openEditDialog(id = null) {
  const dialog = $("#dialog-edit");
  if (id === null) {
    state.editMode = "create";
    $("#edit-title").textContent = "Tambah Catatan Pemantauan Manual";
    $("#edit-filename-wrap").hidden = false;
    $("#edit-id").value = "";
    $("#edit-filename").value = `patroli_${new Date().toISOString().slice(0, 10)}.jpg`;
    $("#edit-location").value = "";
    $("#edit-date").value = new Date().toISOString().slice(0, 10);
    $("#edit-category").value = "plastic_debris";
    $("#edit-severity").value = "Sedang";
    $("#edit-status").value = "Belum Diverifikasi";
    $("#edit-notes").value = "";
  } else {
    const rec = state.records.find((r) => r.id === id);
    if (!rec) return;
    state.editMode = "edit";
    $("#edit-title").textContent = `Perbarui Data #${rec.id}`;
    $("#edit-filename-wrap").hidden = true;
    $("#edit-id").value = String(rec.id);
    $("#edit-location").value = rec.location;
    $("#edit-date").value = rec.observed_at;
    $("#edit-category").value = rec.dominant_category;
    $("#edit-severity").value = rec.severity;
    $("#edit-status").value = rec.verification_status;
    $("#edit-notes").value = rec.notes || "";
  }
  dialog.showModal();
}

function openDeleteDialog(id) {
  state.deleteTargetId = id;
  const rec = state.records.find((r) => r.id === id);
  $("#delete-message").textContent = rec
    ? `Hapus catatan #${rec.id} (${rec.dominant_label} di ${rec.location}) secara permanen?`
    : "Hapus catatan pemantauan ini secara permanen?";
  $("#dialog-delete").showModal();
}

function bindEvents() {
  // Navigasi
  $$(".nav-item").forEach((btn) =>
    btn.addEventListener("click", () => switchView(btn.dataset.view))
  );
  $$("[data-goto]").forEach((btn) =>
    btn.addEventListener("click", () => switchView(btn.dataset.goto))
  );

  $("#btn-refresh-all").addEventListener("click", async () => {
    await refreshData();
    showToast("Data dan telemetri berhasil diperbarui.");
  });

  // Dropzone & Upload
  const dz = $("#dropzone");
  const fileInput = $("#file-input");
  dz.addEventListener("click", () => fileInput.click());
  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("is-dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("is-dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("is-dragover");
    handleSelectedFiles(e.dataTransfer.files);
  });
  fileInput.addEventListener("change", (e) => {
    handleSelectedFiles(e.target.files);
    fileInput.value = "";
  });

  $("#btn-run-batch").addEventListener("click", runBatchQueue);

  // Sample Cards Click
  $("#sample-cards").addEventListener("click", (e) => {
    const card = e.target.closest("[data-sample-id]");
    if (card) runSampleDemo(card.dataset.sampleId);
  });

  // Clear Cache
  $("#btn-clear-cache").addEventListener("click", async () => {
    const res = await apiFetch("/api/cache/clear", { method: "POST" });
    await refreshData();
    showToast(`Cache dibersihkan (${res.cleared_entries} entri dihapus).`);
  });

  // Box Highlight
  $("#res-boxes-list").addEventListener("click", (e) => {
    const chip = e.target.closest("[data-box-id]");
    if (!chip || !state.currentDetection) return;
    const bid = chip.dataset.boxId;
    state.highlightedBoxId = state.highlightedBoxId === bid ? null : bid;
    renderCurrentDetection();
  });

  // Simpan status verifikasi cepat
  $("#btn-save-verify").addEventListener("click", async () => {
    if (!state.currentDetection || !state.currentDetection.id) return;
    const newStatus = $("#res-verify-select").value;
    const updated = await apiFetch(`/api/detections/${state.currentDetection.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ verification_status: newStatus }),
    });
    state.currentDetection = updated;
    await refreshData();
    showToast(`Status verifikasi diperbarui menjadi "${newStatus}".`);
  });

  // Filter Data Table
  ["#filter-search", "#filter-category", "#filter-severity", "#filter-status", "#filter-date-from", "#filter-date-to"].forEach(
    (sel) => {
      $(sel).addEventListener("input", () => refreshData());
    }
  );

  $("#btn-reset-filters").addEventListener("click", () => {
    $("#filter-search").value = "";
    $("#filter-category").value = "all";
    $("#filter-severity").value = "all";
    $("#filter-status").value = "all";
    $("#filter-date-from").value = "";
    $("#filter-date-to").value = "";
    refreshData();
  });

  // Delegasi tombol aksi di tabel (Dashboard & Pengelolaan Data)
  document.body.addEventListener("click", (e) => {
    const inspectBtn = e.target.closest("[data-inspect-id]");
    if (inspectBtn) {
      openInspectDialog(Number(inspectBtn.dataset.inspectId));
      return;
    }
    const editBtn = e.target.closest("[data-edit-id]");
    if (editBtn) {
      openEditDialog(Number(editBtn.dataset.editId));
      return;
    }
    const delBtn = e.target.closest("[data-delete-id]");
    if (delBtn) {
      openDeleteDialog(Number(delBtn.dataset.deleteId));
      return;
    }
    const closeBtn = e.target.closest("[data-close-dialog]");
    if (closeBtn) {
      const dlg = document.getElementById(closeBtn.dataset.closeDialog);
      if (dlg) dlg.close();
    }
  });

  $("#btn-open-manual").addEventListener("click", () => openEditDialog(null));

  $("#form-edit-record").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      if (state.editMode === "create") {
        await apiFetch("/api/detections/manual", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filename: $("#edit-filename").value.trim() || "patroli_manual.jpg",
            location: $("#edit-location").value.trim(),
            observed_at: $("#edit-date").value,
            dominant_category: $("#edit-category").value,
            severity: $("#edit-severity").value,
            verification_status: $("#edit-status").value,
            notes: $("#edit-notes").value,
          }),
        });
        showToast("Catatan pemantauan manual berhasil ditambahkan.");
      } else {
        const id = Number($("#edit-id").value);
        await apiFetch(`/api/detections/${id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            location: $("#edit-location").value.trim(),
            observed_at: $("#edit-date").value,
            dominant_category: $("#edit-category").value,
            severity: $("#edit-severity").value,
            verification_status: $("#edit-status").value,
            notes: $("#edit-notes").value,
          }),
        });
        showToast(`Data #${id} berhasil diperbarui.`);
      }
      $("#dialog-edit").close();
      await refreshData();
    } catch (err) {
      showToast(`Gagal menyimpan: ${err.message}`, true);
    }
  });

  $("#btn-confirm-delete").addEventListener("click", async () => {
    if (!state.deleteTargetId) return;
    try {
      await apiFetch(`/api/detections/${state.deleteTargetId}`, { method: "DELETE" });
      $("#dialog-delete").close();
      showToast(`Catatan #${state.deleteTargetId} berhasil dihapus.`);
      state.deleteTargetId = null;
      await refreshData();
    } catch (err) {
      showToast(`Gagal menghapus: ${err.message}`, true);
    }
  });

  // Laporan Filter & Ekspor
  ["#report-category", "#report-status", "#report-from", "#report-to"].forEach((sel) => {
    $(sel).addEventListener("change", () => loadReportData());
  });

  $("#btn-export-csv").addEventListener("click", () => {
    window.location.href = `/api/export/csv?${getReportFilterQuery()}`;
    showToast("Mengunduh laporan CSV...");
  });

  $("#btn-export-json").addEventListener("click", () => {
    window.location.href = `/api/export/json?${getReportFilterQuery()}`;
    showToast("Mengunduh laporan JSON...");
  });

  $("#btn-print-report").addEventListener("click", () => {
    window.print();
  });
}

async function init() {
  const today = new Date().toISOString().slice(0, 10);
  const dateInput = $("#detect-date");
  if (dateInput) dateInput.value = today;

  bindEvents();
  initGreenChat({ apiFetch, showToast });

  try {
    state.config = await apiFetch("/api/config");
    populateCategorySelects();
    renderHeaderModelInfo();
    renderSamplesGrid();
    await refreshData();
  } catch (err) {
    showToast(`Gagal menginisialisasi aplikasi: ${err.message}`, true);
  }
}

init();
