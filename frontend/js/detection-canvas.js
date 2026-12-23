/**
 * Renderer kanvas visualisasi hasil deteksi (bounding box, label kelas, confidence score).
 */

export function renderDetectionCanvas(canvas, imageUrl, detections = [], highlightedBoxId = null) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  if (!imageUrl) {
    canvas.width = 640;
    canvas.height = 360;
    ctx.fillStyle = "#122a32";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#9eb9be";
    ctx.font = "600 15px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Tidak ada pratinjau citra (entri input manual)", canvas.width / 2, canvas.height / 2);
    return;
  }

  const img = new Image();
  img.crossOrigin = "anonymous";
  img.onload = () => {
    const maxRenderW = 760;
    const scale = img.naturalWidth > maxRenderW ? maxRenderW / img.naturalWidth : 1;
    const w = Math.max(320, Math.round(img.naturalWidth * scale));
    const h = Math.max(200, Math.round(img.naturalHeight * scale));

    canvas.width = w;
    canvas.height = h;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);

    if (!detections || detections.length === 0) {
      // Lencana status bersih pada sudut kanan atas kanvas
      const tag = "Perairan Bersih · Tidak Ada Anomali Polusi";
      ctx.font = "600 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
      const tw = ctx.measureText(tag).width + 20;
      ctx.fillStyle = "rgba(5, 150, 105, 0.92)";
      ctx.beginPath();
      ctx.roundRect(12, 12, tw, 28, 6);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.textBaseline = "middle";
      ctx.fillText(tag, 22, 26);
      return;
    }

    detections.forEach((det, idx) => {
      const [nx, ny, nw, nh] = det.bbox;
      const x = Math.round(nx * w);
      const y = Math.round(ny * h);
      const bw = Math.max(18, Math.round(nw * w));
      const bh = Math.max(18, Math.round(nh * h));

      const isActive = highlightedBoxId && highlightedBoxId === det.box_id;
      const color = det.color || "#d97706";

      ctx.save();
      // Isi transparan lembut
      ctx.fillStyle = color;
      ctx.globalAlpha = isActive ? 0.28 : 0.13;
      ctx.fillRect(x, y, bw, bh);

      // Garis kotak utama
      ctx.globalAlpha = 1;
      ctx.strokeStyle = color;
      ctx.lineWidth = isActive ? 3.5 : 2.2;
      ctx.strokeRect(x, y, bw, bh);

      // Penanda sudut presisi
      const tick = Math.min(12, bw * 0.25, bh * 0.25);
      ctx.lineWidth = isActive ? 4 : 3;
      ctx.beginPath();
      ctx.moveTo(x, y + tick);
      ctx.lineTo(x, y);
      ctx.lineTo(x + tick, y);
      ctx.moveTo(x + bw - tick, y);
      ctx.lineTo(x + bw, y);
      ctx.lineTo(x + bw, y + tick);
      ctx.moveTo(x, y + bh - tick);
      ctx.lineTo(x, y + bh);
      ctx.lineTo(x + tick, y + bh);
      ctx.moveTo(x + bw - tick, y + bh);
      ctx.lineTo(x + bw, y + bh);
      ctx.lineTo(x + bw, y + bh - tick);
      ctx.stroke();

      // Label pill tidak terpotong di tepi atas
      const pct = Math.round((det.confidence || 0) * 100);
      const label = `#${idx + 1} ${det.label_id} (${pct}%)`;
      ctx.font = "600 12px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
      const textW = ctx.measureText(label).width;
      const pillW = Math.min(w - 8, textW + 14);
      const pillH = 22;
      const pillX = Math.max(4, Math.min(x, w - pillW - 4));
      const pillY = y >= pillH + 4 ? y - pillH - 2 : y + 4;

      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.roundRect(pillX, pillY, pillW, pillH, 4);
      ctx.fill();

      ctx.fillStyle = "#ffffff";
      ctx.textBaseline = "middle";
      ctx.fillText(label, pillX + 7, pillY + pillH / 2);
      ctx.restore();
    });
  };
  img.onerror = () => {
    canvas.width = 640;
    canvas.height = 300;
    ctx.fillStyle = "#182c33";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#fca5a5";
    ctx.font = "600 14px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Gagal memuat berkas pratinjau citra.", canvas.width / 2, canvas.height / 2);
  };
  img.src = imageUrl;
}
