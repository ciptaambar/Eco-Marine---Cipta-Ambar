/**
 * Engine visualisasi grafik SVG interaktif tanpa dependensi CDN (100% offline-ready).
 */

function createSvgEl(tag, attrs = {}) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
  return el;
}

function attachTooltip(container) {
  let tip = container.querySelector(".chart-tooltip");
  if (!tip) {
    tip = document.createElement("div");
    tip.className = "chart-tooltip";
    tip.hidden = true;
    container.appendChild(tip);
  }
  return {
    show(html, x, y) {
      tip.innerHTML = html;
      tip.hidden = false;
      const rect = container.getBoundingClientRect();
      const left = Math.min(Math.max(8, x + 12), Math.max(8, rect.width - 175));
      const top = Math.max(8, y - 34);
      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
    },
    hide() {
      tip.hidden = true;
    },
  };
}

export function renderCategoryDonut(container, distribution = []) {
  container.innerHTML = "";
  const total = distribution.reduce((acc, d) => acc + (d.count || 0), 0);
  if (total === 0) {
    container.innerHTML = `<div class="empty-state"><p>Belum ada data untuk divisualisasikan.</p></div>`;
    return;
  }

  const wrap = document.createElement("div");
  wrap.style.cssText = "display:flex;flex-wrap:wrap;align-items:center;gap:1.25rem;justify-content:center;";

  const svg = createSvgEl("svg", { viewBox: "0 0 240 240", width: "220", height: "220", role: "img", "aria-label": "Grafik donat distribusi kategori polusi" });
  const cx = 120;
  const cy = 120;
  const r = 82;
  const circ = 2 * Math.PI * r;
  let offset = 0;

  container.appendChild(wrap);
  wrap.appendChild(svg);
  const tip = attachTooltip(container);

  distribution.forEach((item) => {
    if (!item.count) return;
    const frac = item.count / total;
    const segLen = frac * circ;
    const circle = createSvgEl("circle", {
      cx,
      cy,
      r,
      fill: "transparent",
      stroke: item.color,
      "stroke-width": 30,
      "stroke-dasharray": `${segLen} ${circ}`,
      "stroke-dashoffset": -offset,
      transform: `rotate(-90 ${cx} ${cy})`,
      style: "cursor:pointer;transition:stroke-width 150ms ease;",
    });
    offset += segLen;

    circle.addEventListener("mouseenter", (e) => {
      circle.setAttribute("stroke-width", "35");
      const rect = container.getBoundingClientRect();
      tip.show(`<strong>${item.label}</strong><br>${item.count} citra (${item.percentage}%)`, e.clientX - rect.left, e.clientY - rect.top);
    });
    circle.addEventListener("mousemove", (e) => {
      const rect = container.getBoundingClientRect();
      tip.show(`<strong>${item.label}</strong><br>${item.count} citra (${item.percentage}%)`, e.clientX - rect.left, e.clientY - rect.top);
    });
    circle.addEventListener("mouseleave", () => {
      circle.setAttribute("stroke-width", "30");
      tip.hide();
    });

    svg.appendChild(circle);
  });

  const centerNum = createSvgEl("text", {
    x: cx,
    y: cy - 4,
    "text-anchor": "middle",
    fill: "#0f242b",
    "font-size": "26",
    "font-weight": "700",
  });
  centerNum.textContent = String(total);
  const centerLbl = createSvgEl("text", {
    x: cx,
    y: cy + 16,
    "text-anchor": "middle",
    fill: "#5f7880",
    "font-size": "11",
    "font-weight": "600",
  });
  centerLbl.textContent = "Total Citra";
  svg.append(centerNum, centerLbl);

  const legend = document.createElement("div");
  legend.style.cssText = "display:flex;flex-direction:column;gap:0.5rem;min-width:210px;flex:1;";
  distribution.forEach((item) => {
    const row = document.createElement("div");
    row.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:0.6rem;font-size:0.84rem;";
    row.innerHTML = `
      <span style="display:flex;align-items:center;gap:0.45rem;">
        <span style="width:10px;height:10px;border-radius:3px;background:${item.color};display:inline-block;"></span>
        <span>${item.label}</span>
      </span>
      <span class="tabular-nums" style="font-weight:700;">${item.count} (${item.percentage}%)</span>
    `;
    legend.appendChild(row);
  });
  wrap.appendChild(legend);
}

export function renderEfficiencyCompareChart(container, benchmarks = [], greenEfficiency = {}) {
  container.innerHTML = "";
  if (!benchmarks.length) return;

  const liveModelMs = greenEfficiency.avg_model_latency_ms || 18;
  const rows = benchmarks.map((b) => {
    if (b.name.includes("Cache Hit")) {
      return { ...b, latency: greenEfficiency.cache_hits ? 0.5 : b.typical_latency_ms };
    }
    if (b.name.includes("Aktif")) {
      return { ...b, latency: liveModelMs };
    }
    return { ...b, latency: b.typical_latency_ms };
  });

  const maxLat = Math.max(...rows.map((r) => r.latency), 100);
  const width = 540;
  const rowH = 48;
  const height = rows.length * rowH + 34;

  const svg = createSvgEl("svg", {
    viewBox: `0 0 ${width} ${height}`,
    width: "100%",
    height: String(height),
    role: "img",
    "aria-label": "Grafik perbandingan latensi dan ukuran model",
  });
  container.appendChild(svg);
  const tip = attachTooltip(container);

  rows.forEach((r, i) => {
    const y = 16 + i * rowH;
    const barMaxW = 310;
    const barW = Math.max(4, (r.latency / maxLat) * barMaxW);
    const isGreen = r.name.includes("Aktif") || r.name.includes("Cache");
    const color = r.name.includes("Cache") ? "#059669" : isGreen ? "#0b7a62" : "#7b939b";

    const label = createSvgEl("text", {
      x: 4,
      y: y + 12,
      fill: "#0f242b",
      "font-size": "11.5",
      "font-weight": isGreen ? "700" : "500",
    });
    label.textContent = r.name;

    const track = createSvgEl("rect", {
      x: 4,
      y: y + 18,
      width: barMaxW,
      height: 14,
      rx: 4,
      fill: "#e9f0ed",
    });

    const bar = createSvgEl("rect", {
      x: 4,
      y: y + 18,
      width: barW,
      height: 14,
      rx: 4,
      fill: color,
      style: "cursor:pointer;",
    });

    const valText = createSvgEl("text", {
      x: 324,
      y: y + 29,
      fill: "#0f242b",
      "font-size": "11.5",
      "font-weight": "700",
    });
    valText.textContent = `${r.latency} ms · ${r.size_mb} MB`;

    bar.addEventListener("mouseenter", (e) => {
      const rect = container.getBoundingClientRect();
      tip.show(`<strong>${r.name}</strong><br>Latensi: ${r.latency} ms | Bobot: ${r.size_mb} MB (${r.precision})`, e.clientX - rect.left, e.clientY - rect.top);
    });
    bar.addEventListener("mouseleave", () => tip.hide());

    svg.append(label, track, bar, valText);
  });
}

export function renderDailyTrendChart(container, dailyTrend = []) {
  container.innerHTML = "";
  if (!dailyTrend.length) {
    container.innerHTML = `<div class="empty-state"><p>Belum ada data historis tren harian.</p></div>`;
    return;
  }

  const W = 760;
  const H = 290;
  const padL = 44;
  const padR = 24;
  const padT = 26;
  const padB = 46;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxY = Math.max(4, ...dailyTrend.map((d) => d.total));
  const svg = createSvgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    width: "100%",
    height: String(H),
    role: "img",
    "aria-label": "Grafik tren pemantauan harian",
  });
  container.appendChild(svg);
  const tip = attachTooltip(container);

  // Horizontal grid lines
  const ticks = 4;
  for (let i = 0; i <= ticks; i++) {
    const val = Math.round((maxY * i) / ticks);
    const y = padT + plotH - (i / ticks) * plotH;
    svg.appendChild(
      createSvgEl("line", {
        x1: padL,
        y1: y,
        x2: W - padR,
        y2: y,
        stroke: "#dce5e1",
        "stroke-dasharray": i === 0 ? "none" : "3 3",
      })
    );
    const t = createSvgEl("text", {
      x: padL - 8,
      y: y + 4,
      "text-anchor": "end",
      fill: "#5f7880",
      "font-size": "11",
    });
    t.textContent = String(val);
    svg.appendChild(t);
  }

  const ptsTotal = [];
  const ptsRisk = [];
  const n = dailyTrend.length;

  dailyTrend.forEach((d, idx) => {
    const x = n === 1 ? padL + plotW / 2 : padL + (idx / (n - 1)) * plotW;
    const yTot = padT + plotH - (d.total / maxY) * plotH;
    const yRisk = padT + plotH - (d.high_risk / maxY) * plotH;
    ptsTotal.push([x, yTot, d]);
    ptsRisk.push([x, yRisk, d]);

    const xLabel = createSvgEl("text", {
      x,
      y: H - 18,
      "text-anchor": "middle",
      fill: "#435c64",
      "font-size": "11",
    });
    xLabel.textContent = d.date.slice(5);
    svg.appendChild(xLabel);
  });

  if (ptsTotal.length > 1) {
    const areaD = `M ${ptsTotal[0][0]},${padT + plotH} ` +
      ptsTotal.map((p) => `L ${p[0]},${p[1]}`).join(" ") +
      ` L ${ptsTotal[ptsTotal.length - 1][0]},${padT + plotH} Z`;
    svg.appendChild(createSvgEl("path", { d: areaD, fill: "rgba(11, 122, 98, 0.12)" }));

    svg.appendChild(
      createSvgEl("polyline", {
        fill: "none",
        stroke: "#0b7a62",
        "stroke-width": 2.6,
        points: ptsTotal.map((p) => `${p[0]},${p[1]}`).join(" "),
      })
    );
    svg.appendChild(
      createSvgEl("polyline", {
        fill: "none",
        stroke: "#dc2626",
        "stroke-width": 2.2,
        "stroke-dasharray": "5 3",
        points: ptsRisk.map((p) => `${p[0]},${p[1]}`).join(" "),
      })
    );
  }

  ptsTotal.forEach(([x, y, d], idx) => {
    const cTot = createSvgEl("circle", { cx: x, cy: y, r: 4.5, fill: "#0b7a62", stroke: "#fff", "stroke-width": 1.5, style: "cursor:pointer;" });
    const [rx, ry] = ptsRisk[idx];
    const cRisk = createSvgEl("circle", { cx: rx, cy: ry, r: 4, fill: "#dc2626", stroke: "#fff", "stroke-width": 1.5, style: "cursor:pointer;" });

    const showTip = (e) => {
      const rect = container.getBoundingClientRect();
      tip.show(
        `<strong>${d.date}</strong><br>Total Pemantauan: ${d.total}<br>Risiko Tinggi/Kritis: ${d.high_risk}`,
        e.clientX - rect.left,
        e.clientY - rect.top
      );
    };
    cTot.addEventListener("mouseenter", showTip);
    cRisk.addEventListener("mouseenter", showTip);
    cTot.addEventListener("mouseleave", () => tip.hide());
    cRisk.addEventListener("mouseleave", () => tip.hide());

    svg.append(cTot, cRisk);
  });

  // Legenda ringkas kanan atas
  const leg = document.createElement("div");
  leg.style.cssText = "display:flex;gap:1rem;font-size:0.78rem;color:#435c64;margin-top:0.25rem;justify-content:flex-end;";
  leg.innerHTML = `
    <span style="display:inline-flex;align-items:center;gap:0.35rem;"><span style="width:12px;height:3px;background:#0b7a62;"></span> Total Citra Dianalisis</span>
    <span style="display:inline-flex;align-items:center;gap:0.35rem;"><span style="width:12px;height:3px;background:#dc2626;"></span> Kasus Risiko Tinggi / Kritis</span>
  `;
  container.appendChild(leg);
}
