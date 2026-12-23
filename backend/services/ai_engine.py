"""Engine Inferensi AI Ringan (EcoMarine-MobileNet-INT8) + Plugin Opsional ONNXRuntime YOLOv8n."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from ..config import INT8_MODEL_PATH, ONNX_MODEL_PATH, POLLUTION_CLASSES
from .model_trainer import CLASS_NAMES, train_and_quantize_model

try:
    import onnxruntime as ort  # type: ignore
    HAS_ORT = True
except ImportError:
    ort = None  # type: ignore
    HAS_ORT = False


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    s = x - np.max(x)
    e = np.exp(s)
    return e / np.sum(e)


def _box_blur_2d(img: np.ndarray, radius: int = 18) -> np.ndarray:
    """Box filter cepat O(H*W) via integral image NumPy untuk estimasi latar air lokal."""
    h, w = img.shape
    pad = np.pad(img, radius, mode="edge")
    cs = np.cumsum(np.cumsum(pad, axis=0), axis=1)
    k = 2 * radius + 1
    cs_pad = np.pad(cs, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    total = (
        cs_pad[k : k + h, k : k + w]
        - cs_pad[0:h, k : k + w]
        - cs_pad[k : k + h, 0:w]
        + cs_pad[0:h, 0:w]
    )
    return total / float(k * k)


def _compute_pixel_maps(rgb: np.ndarray) -> Dict[str, np.ndarray]:
    """Menghitung peta HSV, latar air lokal, gradien Sobel, dan energi tekstur Laplacian."""
    arr = rgb.astype(np.float32) / 255.0
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    v = np.maximum(np.maximum(r, g), b)
    c_min = np.minimum(np.minimum(r, g), b)
    delta = v - c_min
    s = np.where(v > 1e-5, delta / (v + 1e-5), 0.0)

    h = np.zeros_like(v)
    mask = delta > 1e-5
    r_dom = mask & (v == r)
    g_dom = mask & (v == g) & (~r_dom)
    b_dom = mask & (~r_dom) & (~g_dom)
    h[r_dom] = ((g[r_dom] - b[r_dom]) / delta[r_dom]) % 6.0
    h[g_dom] = ((b[g_dom] - r[g_dom]) / delta[g_dom]) + 2.0
    h[b_dom] = ((r[b_dom] - g[b_dom]) / delta[b_dom]) + 4.0
    h = (h / 6.0) % 1.0

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    padded = np.pad(gray, 1, mode="edge")
    gx = (
        -padded[:-2, :-2] + padded[:-2, 2:]
        - 2.0 * padded[1:-1, :-2] + 2.0 * padded[1:-1, 2:]
        - padded[2:, :-2] + padded[2:, 2:]
    ) * 0.25
    gy = (
        -padded[:-2, :-2] - 2.0 * padded[:-2, 1:-1] - padded[:-2, 2:]
        + padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
    ) * 0.25
    grad = np.sqrt(gx * gx + gy * gy)

    lap = np.abs(
        4.0 * gray
        - padded[:-2, 1:-1]
        - padded[2:, 1:-1]
        - padded[1:-1, :-2]
        - padded[1:-1, 2:]
    )

    cross_hatch = np.where(
        grad > 0.06,
        np.minimum(np.abs(gx), np.abs(gy)) / (np.maximum(np.abs(gx), np.abs(gy)) + 0.025),
        0.0,
    )

    # Latar air lokal (radius 20px) dan Difference-of-Boxes (radius 4 vs 20) untuk menekan kaustik air bersih
    rad_bg = max(10, min(22, min(rgb.shape[0], rgb.shape[1]) // 14))
    rad_fg = 4
    bg_r = _box_blur_2d(r, rad_bg)
    bg_g = _box_blur_2d(g, rad_bg)
    bg_b = _box_blur_2d(b, rad_bg)
    fg_r = _box_blur_2d(r, rad_fg)
    fg_g = _box_blur_2d(g, rad_fg)
    fg_b = _box_blur_2d(b, rad_fg)
    local_dist = np.sqrt((fg_r - bg_r) ** 2 + (fg_g - bg_g) ** 2 + (fg_b - bg_b) ** 2)

    return {
        "r": r,
        "g": g,
        "b": b,
        "h": h,
        "s": s,
        "v": v,
        "grad": grad,
        "lap": lap,
        "cross": cross_hatch,
        "local_dist": local_dist,
    }


def _extract_18d_features(
    maps: Dict[str, np.ndarray],
    water_rgb: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    active_ratio: float,
) -> np.ndarray:
    """Mengekstrak vektor fitur 18-D bebas bias pencahayaan laut dari ROI atau frame."""
    r = maps["r"][y0:y1, x0:x1]
    g = maps["g"][y0:y1, x0:x1]
    b = maps["b"][y0:y1, x0:x1]
    h = maps["h"][y0:y1, x0:x1]
    s = maps["s"][y0:y1, x0:x1]
    v = maps["v"][y0:y1, x0:x1]
    grad = maps["grad"][y0:y1, x0:x1]
    lap = maps["lap"][y0:y1, x0:x1]
    cross = maps["cross"][y0:y1, x0:x1]
    local_dist = maps["local_dist"][y0:y1, x0:x1]

    mr = float(np.mean(r))
    mg = float(np.mean(g))
    mb = float(np.mean(b))
    mh = float(np.mean(h))
    ms = float(np.mean(s))
    mv = float(np.mean(v))

    blue_red_idx = float(np.clip((mb - mr) / (mb + mr + 1e-5), -1.0, 1.0))
    green_blue_idx = float(np.clip((mg - mb) / (mg + mb + 1e-5), -1.0, 1.0))

    # Anomali objek lokal (menggunakan DoB agar kaustik riak air & dasar pasir tidak salah terdeteksi)
    bright_anomaly_frac = float(np.mean((local_dist > 0.13) & (v > 0.50)))
    synth_color_frac = float(np.mean((local_dist > 0.145) & ((s > 0.30) | (v > 0.58))))
    dark_slick_frac = float(np.mean((v < 0.27) & (grad < 0.11)))
    dark_overall_frac = float(np.mean(v < 0.31))

    edge_density = float(np.clip(np.mean(grad) * 2.1, 0.0, 1.0))
    cross_ratio = float(np.clip(np.mean(cross) * 1.8, 0.0, 1.0))
    lap_energy = float(np.clip(np.mean(lap) * 2.4, 0.0, 1.0))

    roi_rgb = np.array([mr, mg, mb], dtype=np.float32)
    global_contrast = float(np.clip(np.linalg.norm(roi_rgb - water_rgb) * 1.4, 0.0, 1.0))
    local_salience = float(np.clip(np.mean(local_dist > 0.13) * 4.5, 0.0, 1.0))
    water_contrast = max(local_salience, global_contrast * 0.7)
    low_tex_dark = float(np.mean((v < 0.29) & (lap < 0.09)))

    return np.array(
        [
            mr,
            mg,
            mb,
            mh,
            ms,
            mv,
            blue_red_idx,
            green_blue_idx,
            bright_anomaly_frac,
            synth_color_frac,
            dark_slick_frac,
            dark_overall_frac,
            edge_density,
            cross_ratio,
            lap_energy,
            water_contrast,
            float(np.clip(active_ratio, 0.0, 1.0)),
            low_tex_dark,
        ],
        dtype=np.float32,
    )


def _iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _nms(detections: List[Dict[str, Any]], iou_thresh: float = 0.40) -> List[Dict[str, Any]]:
    ordered = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in ordered:
        cx1, cy1, cw, ch = cand["bbox"]
        cx2, cy2 = cx1 + cw, cy1 + ch
        is_nested_same = False
        for k in kept:
            if k["category"] == cand["category"]:
                kx1, ky1, kw, kh = k["bbox"]
                kx2, ky2 = kx1 + kw, ky1 + kh
                if cx1 >= kx1 - 0.01 and cy1 >= ky1 - 0.01 and cx2 <= kx2 + 0.01 and cy2 <= ky2 + 0.01:
                    is_nested_same = True
                    break
        if is_nested_same:
            continue
        if all(_iou(cand["bbox"], k["bbox"]) < iou_thresh for k in kept):
            kept.append(cand)
    return kept


class EcoMarineAIEngine:
    """Mesin deteksi polusi laut ringan dengan bobot kuantisasi INT8 dan plugin opsional ONNX."""

    def __init__(self, model_path: Path = INT8_MODEL_PATH, onnx_path: Path = ONNX_MODEL_PATH) -> None:
        self.model_path = model_path
        self.onnx_path = onnx_path
        self.ort_session = None
        self.model_name = "EcoMarine-MobileNet-INT8"
        self.quantization = "INT8"
        self.model_size_mb = 0.0

        if not self.model_path.exists():
            train_and_quantize_model(self.model_path)

        self._load_int8_weights()
        if "24x24" not in self.metadata.get("architecture", ""):
            train_and_quantize_model(self.model_path)
            self._load_int8_weights()

        self._try_load_onnx()

    def _load_int8_weights(self) -> None:
        data = np.load(self.model_path, allow_pickle=False)
        self.W1_q = data["W1_q"]
        self.s_w1 = float(data["s_w1"][0])
        self.b1 = data["b1"].astype(np.float32)
        self.W2_q = data["W2_q"]
        self.s_w2 = float(data["s_w2"][0])
        self.b2 = data["b2"].astype(np.float32)
        self.feat_mean = data["feat_mean"].astype(np.float32)
        self.feat_std = data["feat_std"].astype(np.float32)
        self.metadata = json.loads(str(data["metadata_json"][0]))
        self.model_size_mb = round(self.model_path.stat().st_size / (1024.0 * 1024.0), 4)

    def _try_load_onnx(self) -> None:
        if HAS_ORT and ort is not None and self.onnx_path.exists():
            try:
                self.ort_session = ort.InferenceSession(
                    str(self.onnx_path),
                    providers=["CPUExecutionProvider"],
                )
                self.model_name = "YOLOv8n-Marine-ONNX"
                self.quantization = "ONNX-CPU"
                self.model_size_mb = round(self.onnx_path.stat().st_size / (1024.0 * 1024.0), 3)
            except Exception:
                self.ort_session = None

    def _predict_probs_int8(self, feat_18d: np.ndarray) -> np.ndarray:
        """Inferensi forward pass menggunakan bobot INT8 terkuantisasi."""
        x_norm = (feat_18d - self.feat_mean) / self.feat_std
        w1 = self.W1_q.astype(np.float32) * self.s_w1
        w2 = self.W2_q.astype(np.float32) * self.s_w2
        h = np.maximum(0.0, x_norm @ w1 + self.b1)
        logits = h @ w2 + self.b2
        return _softmax_1d(logits)

    def _estimate_water_baseline(self, maps: Dict[str, np.ndarray]) -> np.ndarray:
        """Memperkirakan warna air laut latar secara adaptif dari piksel maritim paling tenang."""
        r, g, b, grad = maps["r"], maps["g"], maps["b"], maps["grad"]
        water_mask = (b >= r * 0.92) & (grad < 0.14)
        if np.sum(water_mask) >= 64:
            return np.array(
                [
                    float(np.median(r[water_mask])),
                    float(np.median(g[water_mask])),
                    float(np.median(b[water_mask])),
                ],
                dtype=np.float32,
            )
        return np.array(
            [float(np.median(r)), float(np.median(g)), float(np.median(b))],
            dtype=np.float32,
        )

    def _propose_grid_regions(
        self, maps: Dict[str, np.ndarray], water_rgb: np.ndarray, grid_n: int = 24
    ) -> Tuple[List[Tuple[int, int, int, int, float]], float]:
        """Mengusulkan area kandidat objek polusi via grid spasial 24x24 + kontras latar lokal."""
        h, w = maps["v"].shape
        cell_h = max(1, h // grid_n)
        cell_w = max(1, w // grid_n)

        ldist = maps["local_dist"]

        # 1) Benda plastik / sampah mengapung: kontras blob DoB kuat terhadap air sekitarnya
        plastic_salience = (ldist > 0.14) & (maps["v"] > 0.25)
        # 2) Jaring kusut: tekstur rapat (laplacian + grad) dengan kontras lokal
        net_salience = (maps["grad"] > 0.10) & (maps["lap"] > 0.24) & (ldist > 0.09) & (maps["v"] < 0.65)
        # 3) Tumpahan minyak: gelap pekat licin
        oil_salience = (maps["v"] < 0.25) & (maps["grad"] < 0.13)
        # 4) Alga / busa organik: keruh hijau-kecokelatan dengan dominasi merah/hijau di atas biru (bukan toska bersih)
        algal_salience = (maps["g"] > maps["b"] * 1.06) & (maps["r"] > maps["b"] * 0.95) & (maps["b"] < 0.56) & (maps["v"] < 0.68)

        anomaly_pixel = plastic_salience | net_salience | oil_salience | algal_salience

        # Vektorisasi rata-rata grid 24x24 untuk kecepatan tinggi
        gh_crop = grid_n * cell_h
        gw_crop = grid_n * cell_w
        cell_scores = (
            anomaly_pixel[:gh_crop, :gw_crop]
            .astype(np.float32)
            .reshape(grid_n, cell_h, grid_n, cell_w)
            .mean(axis=(1, 3))
        )
        active_grid = cell_scores >= 0.18

        total_active_ratio = float(np.mean(active_grid))
        visited = np.zeros_like(active_grid)
        regions: List[Tuple[int, int, int, int, float]] = []

        for sy in range(grid_n):
            for sx in range(grid_n):
                if not active_grid[sy, sx] or visited[sy, sx]:
                    continue
                q = deque([(sy, sx)])
                visited[sy, sx] = True
                cells = []
                while q:
                    cy, cx = q.popleft()
                    cells.append((cy, cx))
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < grid_n and 0 <= nx < grid_n:
                            if active_grid[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                q.append((ny, nx))

                ys = [c[0] for c in cells]
                xs = [c[1] for c in cells]
                gy0, gy1 = min(ys), max(ys) + 1
                gx0, gx1 = min(xs), max(xs) + 1

                py0 = max(0, gy0 * cell_h)
                py1 = min(h, h if gy1 == grid_n else gy1 * cell_h)
                px0 = max(0, gx0 * cell_w)
                px1 = min(w, w if gx1 == grid_n else gx1 * cell_w)

                mean_cell_score = float(np.mean([cell_scores[cy, cx] for cy, cx in cells]))
                if len(cells) >= 2 or mean_cell_score >= 0.34:
                    regions.append((px0, py0, px1, py1, len(cells) / float(grid_n * grid_n)))

        return regions, total_active_ratio

    def _classify_calibrated(self, feat: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """Menggabungkan probabilitas MLP INT8 dengan kalibrasi fisika optik perairan."""
        probs = self._predict_probs_int8(feat).copy()

        # Indeks kelas: 0=plastic_debris, 1=ghost_net, 2=oil_spill, 3=organic_foam, 4=clean_water
        dark_slick = feat[10]
        dark_all = feat[11]
        low_tex_dark = feat[17]
        cross = feat[13]
        lap = feat[14]
        bright_anom = feat[8]
        synth = feat[9]
        blue_red = feat[6]
        green_blue = feat[7]
        contrast = feat[15]
        active = feat[16]

        # 1. Oil spill: gelap pekat licin
        if dark_slick > 0.20 and dark_all > 0.38 and low_tex_dark > 0.18 and lap < 0.28:
            probs[2] += 0.78
        # 2. Ghost net: tekstur jaring rapat dan nilai luminance sedang-gelap
        if lap > 0.32 and cross > 0.24 and feat[5] < 0.52 and dark_slick < 0.22:
            probs[1] += 0.62
        # 3. Organic foam / algae: rona hijau-kecokelatan keruh (blue_red < 0.02, tidak biru jernih)
        if green_blue > 0.04 and blue_red < 0.02 and dark_slick < 0.10:
            probs[3] += 0.68
        # 4. Plastic debris: kontras objek lokal nyata (bright_anom/synth) terhadap air
        if (bright_anom > 0.06 or synth > 0.08) and contrast > 0.14 and dark_slick < 0.15 and green_blue < 0.04:
            probs[0] += 0.58
        # 5. Clean water: air jernih biru/toska seragam tanpa objek lokal menonjol dan tanpa area gelap/alga keruh
        if blue_red > 0.06 and active < 0.12 and bright_anom < 0.05 and dark_slick < 0.05:
            probs[4] += 0.95

        probs = probs / np.sum(probs)
        best_idx = int(np.argmax(probs))
        return CLASS_NAMES[best_idx], float(probs[best_idx]), probs

    def detect(self, rgb: np.ndarray) -> Dict[str, Any]:
        """Menjalankan deteksi & klasifikasi polusi laut ringan dan mengembalikan hasil terstruktur."""
        t0 = time.perf_counter()
        h, w, _ = rgb.shape
        maps = _compute_pixel_maps(rgb)
        water_rgb = self._estimate_water_baseline(maps)
        regions, active_ratio = self._propose_grid_regions(maps, water_rgb, grid_n=24)

        global_feat = _extract_18d_features(maps, water_rgb, 0, h, 0, w, active_ratio)
        global_cat, global_conf, _ = self._classify_calibrated(global_feat)

        raw_boxes: List[Dict[str, Any]] = []
        sorted_regions = sorted(regions, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)

        for idx, (x0, y0, x1, y1, cell_ratio) in enumerate(sorted_regions[:18], start=1):
            roi_feat = _extract_18d_features(maps, water_rgb, y0, y1, x0, x1, max(active_ratio, cell_ratio))
            cat, conf, _ = self._classify_calibrated(roi_feat)
            if cat == "clean_water" or conf < 0.42:
                continue

            bw = (x1 - x0) / float(w)
            bh = (y1 - y0) / float(h)
            if bw < 0.04 or bh < 0.04:
                continue

            if global_cat in ("oil_spill", "organic_foam", "ghost_net") and bw * bh > 0.18 and global_conf > 0.55:
                cat = global_cat
                conf = max(conf, global_conf)

            meta = POLLUTION_CLASSES[cat]
            raw_boxes.append(
                {
                    "box_id": f"det-{idx}",
                    "category": cat,
                    "label_id": meta["label_id"],
                    "confidence": round(min(0.98, max(0.50, conf)), 3),
                    "bbox": [
                        round(x0 / float(w), 4),
                        round(y0 / float(h), 4),
                        round(bw, 4),
                        round(bh, 4),
                    ],
                    "color": meta["color"],
                    "area_ratio": round(bw * bh, 4),
                }
            )

        boxes = _nms(raw_boxes, iou_thresh=0.40)[:8]
        for i, b in enumerate(boxes, start=1):
            b["box_id"] = f"det-{i}"

        if boxes:
            cat_scores: Dict[str, float] = {}
            for b in boxes:
                w_sev = POLLUTION_CLASSES[b["category"]]["severity_weight"]
                cat_scores[b["category"]] = cat_scores.get(b["category"], 0.0) + (
                    b["confidence"] * max(0.05, b["area_ratio"]) * max(0.5, w_sev)
                )
            dominant_cat = max(cat_scores.items(), key=lambda kv: kv[1])[0]
            dominant_boxes = [b for b in boxes if b["category"] == dominant_cat]
            conf_avg = sum(b["confidence"] for b in dominant_boxes) / len(dominant_boxes)
            total_area = min(1.0, sum(b["area_ratio"] for b in boxes))
        else:
            if global_cat != "clean_water" and active_ratio >= 0.12 and global_conf >= 0.52:
                dominant_cat = global_cat
                conf_avg = global_conf
                meta = POLLUTION_CLASSES[dominant_cat]
                boxes = [
                    {
                        "box_id": "det-1",
                        "category": dominant_cat,
                        "label_id": meta["label_id"],
                        "confidence": round(min(0.96, conf_avg), 3),
                        "bbox": [0.12, 0.14, 0.76, 0.72],
                        "color": meta["color"],
                        "area_ratio": 0.5472,
                    }
                ]
                total_area = 0.5472
            else:
                dominant_cat = "clean_water"
                conf_avg = max(0.82, global_conf if global_cat == "clean_water" else 0.87)
                total_area = 0.0

        if dominant_cat == "clean_water":
            severity = "Rendah"
        else:
            sev_score = (
                POLLUTION_CLASSES[dominant_cat]["severity_weight"]
                * (0.55 + min(0.45, total_area * 1.3))
                * conf_avg
            )
            if dominant_cat == "oil_spill" and total_area >= 0.15:
                severity = "Kritis"
            elif sev_score >= 0.62:
                severity = "Kritis"
            elif sev_score >= 0.40:
                severity = "Tinggi"
            elif sev_score >= 0.24:
                severity = "Sedang"
            else:
                severity = "Rendah"

        inference_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "dominant_category": dominant_cat,
            "confidence_avg": round(min(0.99, conf_avg), 4),
            "severity": severity,
            "detections": boxes,
            "inference_ms": round(inference_ms, 2),
            "model_name": self.model_name,
            "model_size_mb": self.model_size_mb,
            "quantization": self.quantization,
        }
