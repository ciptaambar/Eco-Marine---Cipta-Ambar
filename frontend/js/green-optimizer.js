/**
 * Modul pra-optimasi citra sisi klien (Green Computing):
 * - Menghitung hash SHA-256 untuk deduplikasi/cache sebelum pemrosesan berat
 * - Mengompresi & mengecilkan dimensi citra di browser (HTML5 Canvas) sebelum transmisi
 */

const RESOLUTION_MAP = {
  eco: 256,
  balanced: 320,
  detail: 416,
};

async function computeSha256Hex(buffer) {
  if (window.crypto && window.crypto.subtle) {
    const hashBuf = await window.crypto.subtle.digest("SHA-256", buffer);
    const arr = Array.from(new Uint8Array(hashBuf));
    return arr.map((b) => b.toString(16).padStart(2, "0")).join("");
  }
  // Fallback FNV-1a 64-bit hex padded ke 64 char bila browser non-HTTPS membatasi subtle
  const bytes = new Uint8Array(buffer);
  let h1 = 0x811c9dc5;
  let h2 = 0x1000193;
  for (let i = 0; i < bytes.length; i++) {
    h1 = Math.imul(h1 ^ bytes[i], 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (bytes[i] + i), 0x85ebca6b) >>> 0;
  }
  return (h1.toString(16).padStart(8, "0") + h2.toString(16).padStart(8, "0")).repeat(4);
}

function loadBitmap(blob) {
  if (typeof createImageBitmap === "function") {
    return createImageBitmap(blob);
  }
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = (err) => {
      URL.revokeObjectURL(url);
      reject(err);
    };
    img.src = url;
  });
}

export async function computeFileSha256(fileOrBlob) {
  const rawBuffer = await fileOrBlob.arrayBuffer();
  const hash = await computeSha256Hex(rawBuffer);
  return { hash, sizeBytes: rawBuffer.byteLength };
}

export async function optimizeImageForGreenAI(fileOrBlob, options = {}) {
  const {
    filename = "upload.png",
    resolutionMode = "balanced",
    compressEnabled = true,
    hasPillow = false,
  } = options;

  const t0 = performance.now();
  const rawBuffer = await fileOrBlob.arrayBuffer();
  const originalSizeBytes = rawBuffer.byteLength;
  const originalHash = await computeSha256Hex(rawBuffer);

  const bitmap = await loadBitmap(fileOrBlob);
  const origW = bitmap.width;
  const origH = bitmap.height;

  const maxDim = RESOLUTION_MAP[resolutionMode] || 320;
  const needsResize = compressEnabled && Math.max(origW, origH) > maxDim;

  let targetW = origW;
  let targetH = origH;
  if (needsResize) {
    const scale = maxDim / Math.max(origW, origH);
    targetW = Math.max(16, Math.round(origW * scale));
    targetH = Math.max(16, Math.round(origH * scale));
  }

  let optimizedBlob = fileOrBlob;
  let outName = filename;

  const isPng = (fileOrBlob.type || "").toLowerCase().includes("png") || filename.toLowerCase().endsWith(".png");

  if (compressEnabled || (!hasPillow && !isPng)) {
    const canvas = document.createElement("canvas");
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d", { alpha: false });
    ctx.drawImage(bitmap, 0, 0, targetW, targetH);

    // Jika Pillow tersedia di server, gunakan WebP super ringan; jika tanpa dependensi, gunakan PNG teresize
    const mime = hasPillow && compressEnabled ? "image/webp" : "image/png";
    const quality = hasPillow ? 0.80 : undefined;

    optimizedBlob = await new Promise((resolve) => canvas.toBlob(resolve, mime, quality));
    const baseName = filename.replace(/\.[^.]+$/, "");
    outName = mime === "image/webp" ? `${baseName}.webp` : `${baseName}.png`;
  }

  if (typeof bitmap.close === "function") {
    bitmap.close();
  }

  const clientPreprocessMs = Math.max(0.2, performance.now() - t0);

  return {
    optimizedBlob,
    filename: outName,
    originalSizeBytes,
    optimizedSizeBytes: optimizedBlob.size,
    originalWidth: origW,
    originalHeight: origH,
    processedWidth: targetW,
    processedHeight: targetH,
    clientPreprocessMs: Number(clientPreprocessMs.toFixed(2)),
    originalHash,
  };
}
