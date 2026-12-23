"""Modul perhitungan metrik efisiensi Green Computing & estimasi jejak karbon."""

from __future__ import annotations

from typing import Dict

from ..config import (
    BASELINE_LATENCY_MS,
    CLOUD_GPU_WATTS,
    EDGE_CPU_WATTS,
    GRID_CO2_G_PER_KWH,
    NETWORK_MWH_PER_MB,
)


def compute_green_metrics(
    *,
    original_bytes: int,
    optimized_bytes: int,
    orig_w: int,
    orig_h: int,
    proc_w: int,
    proc_h: int,
    resolution_mode: str,
    preprocess_ms: float,
    inference_ms: float,
    cache_hit: bool,
    model_name: str,
    model_size_mb: float,
    quantization: str,
) -> Dict:
    """Menghitung metrik efisiensi komputasi dan penghematan energi dibanding baseline cloud."""
    orig_b = max(1, original_bytes)
    opt_b = max(1, optimized_bytes)
    saved_b = max(0, orig_b - opt_b)
    saved_pct = round((saved_b / orig_b) * 100.0, 1)

    total_ms = round(preprocess_ms + inference_ms, 2)

    # Energi inferensi lokal (mWh) = Daya (W) * waktu (jam) * 1000
    compute_energy_mwh = EDGE_CPU_WATTS * (inference_ms / 3_600_000.0) * 1000.0
    # Energi transfer jaringan untuk data teroptimasi (0 jika cache hit pada citra identik)
    net_energy_mwh = 0.0 if cache_hit else (opt_b / (1024.0 * 1024.0)) * NETWORK_MWH_PER_MB
    estimated_energy_mwh = round(max(0.0005, compute_energy_mwh + net_energy_mwh), 4)

    # Baseline pipeline berat tanpa optimasi (Cloud GPU 220W, 420ms, tanpa kompresi citra)
    baseline_compute_mwh = CLOUD_GPU_WATTS * (BASELINE_LATENCY_MS / 3_600_000.0) * 1000.0
    baseline_net_mwh = (orig_b / (1024.0 * 1024.0)) * NETWORK_MWH_PER_MB
    baseline_energy_mwh = round(baseline_compute_mwh + baseline_net_mwh, 4)

    energy_saved_mwh = max(0.0, baseline_energy_mwh - estimated_energy_mwh)
    energy_saved_pct = round(
        (energy_saved_mwh / baseline_energy_mwh) * 100.0 if baseline_energy_mwh > 0 else 0.0,
        1,
    )

    # Konversi mWh -> kWh (* 1e-6), lalu * faktor emisi gCO2e/kWh -> g -> * 1000 -> mgCO2e
    co2_saved_mg = round(energy_saved_mwh * 1e-6 * GRID_CO2_G_PER_KWH * 1000.0, 2)

    return {
        "original_bytes": orig_b,
        "optimized_bytes": opt_b,
        "bandwidth_saved_bytes": saved_b,
        "bandwidth_saved_pct": saved_pct,
        "original_dimensions": f"{orig_w}x{orig_h}",
        "processed_dimensions": f"{proc_w}x{proc_h}",
        "resolution_mode": resolution_mode,
        "preprocess_ms": round(preprocess_ms, 2),
        "inference_ms": round(inference_ms, 2),
        "total_ms": total_ms,
        "cache_hit": cache_hit,
        "model_name": model_name,
        "model_size_mb": round(model_size_mb, 3),
        "quantization": quantization,
        "estimated_energy_mwh": estimated_energy_mwh,
        "baseline_energy_mwh": baseline_energy_mwh,
        "energy_saved_pct": energy_saved_pct,
        "co2_saved_mg": co2_saved_mg,
    }
