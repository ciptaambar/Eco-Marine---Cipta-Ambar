"""Aplikasi utama FastAPI untuk AquaGreen AI (Deteksi Polusi Laut Berbasis Green Computing)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import database
from .config import (
    DEMO_SAMPLES,
    FRONTEND_DIR,
    INT8_MODEL_PATH,
    MODEL_BENCHMARK_REFERENCE,
    POLLUTION_CLASSES,
    RESOLUTION_PROFILES,
    SAMPLES_DIR,
    SEVERITY_LEVELS,
    UPLOAD_DIR,
    VERIFICATION_STATUSES,
)
from .schemas import DetectionCreateManualIn, DetectionUpdateIn, GreenChatRequest
from .services.ai_engine import EcoMarineAIEngine
from .services.green_metrics import compute_green_metrics
from .services.sustainable_ai import answer_sustainable_chat
from .services.image_codec import (
    HAS_PIL,
    decode_image_rgb,
    encode_png_rgb,
    resize_rgb_bilinear,
)

WIB = timezone(timedelta(hours=7))
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

app = FastAPI(
    title="AquaGreen AI — Marine Pollution Detection",
    description="Prototipe sistem deteksi polusi laut berbasis Green Computing & Sustainable AI.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

database.init_db()
ai_engine = EcoMarineAIEngine()

app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")
app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")


def _today_str() -> str:
    return datetime.now(WIB).strftime("%Y-%m-%d")


def _sanitize_filename(name: str) -> str:
    base = Path(name or "capture.png").name
    clean = re.sub(r"[^a-zA-Z0-9._-]", "_", base)
    return clean[:120] or "capture.png"


def _save_optimized_upload(image_hash: str, raw_bytes: bytes, rgb_resized) -> str:
    """Menyimpan citra teroptimasi sekali per hash unik untuk menghemat ruang penyimpanan."""
    target = UPLOAD_DIR / f"{image_hash[:20]}.png"
    if not target.exists():
        png_bytes = encode_png_rgb(rgb_resized)
        target.write_bytes(png_bytes)
    return f"/uploads/{target.name}"


@app.get("/", include_in_schema=False)
def serve_home() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_name": ai_engine.model_name,
        "model_size_mb": ai_engine.model_size_mb,
        "model_size_kb": round(ai_engine.model_size_mb * 1024.0, 2),
        "quantization": ai_engine.quantization,
        "has_pillow": HAS_PIL,
        "has_onnxruntime": ai_engine.ort_session is not None,
    }


@app.get("/api/config")
def get_config() -> Dict[str, Any]:
    available_samples = []
    for sample in DEMO_SAMPLES:
        sample_path = SAMPLES_DIR / sample["filename"]
        size_kb = round(sample_path.stat().st_size / 1024.0, 1) if sample_path.exists() else 0.0
        available_samples.append(
            {
                **sample,
                "url": f"/samples/{sample['filename']}",
                "available": sample_path.exists(),
                "size_kb": size_kb,
            }
        )

    benchmarks = []
    for row in MODEL_BENCHMARK_REFERENCE:
        item = {
            **row,
            "size_mb": max(0.001, ai_engine.model_size_mb) if "Aktif" in row["name"] else row["size_mb"],
        }
        benchmarks.append(item)

    return {
        "pollution_classes": POLLUTION_CLASSES,
        "severity_levels": list(SEVERITY_LEVELS),
        "verification_statuses": list(VERIFICATION_STATUSES),
        "resolution_profiles": RESOLUTION_PROFILES,
        "demo_samples": available_samples,
        "model_info": {
            "name": ai_engine.model_name,
            "quantization": ai_engine.quantization,
            "size_mb": ai_engine.model_size_mb,
            "size_kb": round(ai_engine.model_size_mb * 1024.0, 2),
            "validation_accuracy_int8": ai_engine.metadata.get("int8_val_accuracy", 0.96),
            "has_pillow": HAS_PIL,
            "has_onnxruntime": ai_engine.ort_session is not None,
        },
        "benchmarks": benchmarks,
    }


def _run_analysis_pipeline(
    *,
    raw_bytes: bytes,
    filename: str,
    location: str,
    observed_at: str,
    resolution_mode: str,
    use_cache: bool,
    save_to_db: bool,
    original_size_bytes: Optional[int],
    original_width: Optional[int],
    original_height: Optional[int],
    client_preprocess_ms: Optional[float],
    original_hash: Optional[str],
    notes: str,
    stored_path_override: Optional[str] = None,
) -> Dict[str, Any]:
    if resolution_mode not in RESOLUTION_PROFILES:
        resolution_mode = "balanced"
    profile = RESOLUTION_PROFILES[resolution_mode]
    target_dim = profile["max_dim"]

    content_hash = (
        original_hash.lower()
        if original_hash and SHA256_RE.match(original_hash)
        else hashlib.sha256(raw_bytes).hexdigest()
    )
    cache_key = f"{content_hash}:{resolution_mode}:{ai_engine.model_name}"

    t_start = time.perf_counter()
    cached = database.get_cached_inference(cache_key) if use_cache else None

    if cached is not None:
        cache_hit = True
        lookup_ms = (time.perf_counter() - t_start) * 1000.0
        proc_w = cached["proc_w"]
        proc_h = cached["proc_h"]
        orig_w = original_width or cached["orig_w"]
        orig_h = original_height or cached["orig_h"]
        stored_path = stored_path_override or cached.get("stored_image_path")
        # Pastikan file tersimpan tetap valid bila ada
        if stored_path and stored_path.startswith("/uploads/"):
            disk_file = UPLOAD_DIR / Path(stored_path).name
            if not disk_file.exists():
                rgb_arr, _, _ = decode_image_rgb(raw_bytes)
                rgb_res = resize_rgb_bilinear(rgb_arr, target_dim)
                stored_path = _save_optimized_upload(content_hash, raw_bytes, rgb_res)

        metrics = compute_green_metrics(
            original_bytes=original_size_bytes or cached.get("original_bytes", len(raw_bytes)),
            optimized_bytes=len(raw_bytes),
            orig_w=orig_w,
            orig_h=orig_h,
            proc_w=proc_w,
            proc_h=proc_h,
            resolution_mode=resolution_mode,
            preprocess_ms=round(client_preprocess_ms or 0.5, 2),
            inference_ms=round(max(0.15, lookup_ms), 2),
            cache_hit=True,
            model_name=ai_engine.model_name,
            model_size_mb=ai_engine.model_size_mb,
            quantization=ai_engine.quantization,
        )
        result_payload = {
            "dominant_category": cached["dominant_category"],
            "confidence_avg": cached["confidence_avg"],
            "severity": cached["severity"],
            "detections": cached["detections"],
        }
    else:
        cache_hit = False
        t_dec0 = time.perf_counter()
        try:
            rgb_arr, dec_w, dec_h = decode_image_rgb(raw_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc

        rgb_res = resize_rgb_bilinear(rgb_arr, target_dim)
        proc_h, proc_w, _ = rgb_res.shape
        server_prep_ms = (time.perf_counter() - t_dec0) * 1000.0
        total_prep_ms = round((client_preprocess_ms or 0.0) + server_prep_ms, 2)

        ai_out = ai_engine.detect(rgb_res)
        orig_w = original_width or dec_w
        orig_h = original_height or dec_h

        stored_path = stored_path_override or _save_optimized_upload(content_hash, raw_bytes, rgb_res)
        cache_record = {
            "dominant_category": ai_out["dominant_category"],
            "confidence_avg": ai_out["confidence_avg"],
            "severity": ai_out["severity"],
            "detections": ai_out["detections"],
            "proc_w": proc_w,
            "proc_h": proc_h,
            "orig_w": orig_w,
            "orig_h": orig_h,
            "original_bytes": original_size_bytes or len(raw_bytes),
            "stored_image_path": stored_path,
        }
        database.save_cached_inference(cache_key, content_hash, resolution_mode, cache_record)

        metrics = compute_green_metrics(
            original_bytes=original_size_bytes or len(raw_bytes),
            optimized_bytes=len(raw_bytes),
            orig_w=orig_w,
            orig_h=orig_h,
            proc_w=proc_w,
            proc_h=proc_h,
            resolution_mode=resolution_mode,
            preprocess_ms=total_prep_ms,
            inference_ms=ai_out["inference_ms"],
            cache_hit=False,
            model_name=ai_out["model_name"],
            model_size_mb=ai_out["model_size_mb"],
            quantization=ai_out["quantization"],
        )
        result_payload = {
            "dominant_category": ai_out["dominant_category"],
            "confidence_avg": ai_out["confidence_avg"],
            "severity": ai_out["severity"],
            "detections": ai_out["detections"],
        }

    database.log_telemetry(
        event_type="cache_hit" if cache_hit else "analyze",
        image_hash=content_hash,
        dominant_category=result_payload["dominant_category"],
        metrics=metrics,
    )

    clean_name = _sanitize_filename(filename)
    obs_date = (observed_at or _today_str())[:10]
    loc = (location or "Zona Pesisir Tidak Bernama").strip()

    if save_to_db:
        saved = database.insert_detection(
            image_hash=content_hash,
            filename=clean_name,
            stored_image_path=stored_path,
            location=loc,
            observed_at=obs_date,
            dominant_category=result_payload["dominant_category"],
            confidence_avg=result_payload["confidence_avg"],
            severity=result_payload["severity"],
            verification_status="Belum Diverifikasi",
            notes=notes.strip(),
            detections=result_payload["detections"],
            metrics=metrics,
        )
        return saved

    cat_meta = POLLUTION_CLASSES.get(result_payload["dominant_category"], POLLUTION_CLASSES["clean_water"])
    return {
        "id": 0,
        "image_hash": content_hash,
        "filename": clean_name,
        "image_url": stored_path,
        "location": loc,
        "observed_at": obs_date,
        "dominant_category": result_payload["dominant_category"],
        "dominant_label": cat_meta["label_id"],
        "confidence_avg": result_payload["confidence_avg"],
        "severity": result_payload["severity"],
        "verification_status": "Belum Diverifikasi",
        "notes": notes.strip(),
        "detections": result_payload["detections"],
        "detection_count": len(result_payload["detections"]),
        "metrics": metrics,
        "created_at": _today_str(),
        "updated_at": _today_str(),
    }


@app.post("/api/analyze-cached")
def analyze_from_cache(
    original_hash: str = Form(...),
    filename: str = Form("upload.png"),
    location: str = Form("Zona Pemantauan Pesisir"),
    observed_at: str = Form(""),
    resolution_mode: str = Form("balanced"),
    original_size_bytes: int = Form(0),
    original_width: Optional[int] = Form(None),
    original_height: Optional[int] = Form(None),
    client_preprocess_ms: Optional[float] = Form(None),
    notes: str = Form(""),
    stored_path_override: Optional[str] = Form(None),
) -> Dict[str, Any]:
    """Jalur nol-unggah (zero-upload) saat SHA-256 citra sudah tersedia pada inference_cache."""
    if resolution_mode not in RESOLUTION_PROFILES:
        resolution_mode = "balanced"
    if not SHA256_RE.match(original_hash):
        return {"hit": False}

    content_hash = original_hash.lower()
    cache_key = f"{content_hash}:{resolution_mode}:{ai_engine.model_name}"
    t0 = time.perf_counter()
    cached = database.get_cached_inference(cache_key)
    if cached is None:
        return {"hit": False}

    lookup_ms = (time.perf_counter() - t0) * 1000.0
    stored_path = stored_path_override or cached.get("stored_image_path")
    metrics = compute_green_metrics(
        original_bytes=original_size_bytes or cached.get("original_bytes", 1024),
        optimized_bytes=0,
        orig_w=original_width or cached["orig_w"],
        orig_h=original_height or cached["orig_h"],
        proc_w=cached["proc_w"],
        proc_h=cached["proc_h"],
        resolution_mode=resolution_mode,
        preprocess_ms=round(client_preprocess_ms or 0.3, 2),
        inference_ms=round(max(0.15, lookup_ms), 2),
        cache_hit=True,
        model_name=ai_engine.model_name,
        model_size_mb=ai_engine.model_size_mb,
        quantization=ai_engine.quantization,
    )
    database.log_telemetry(
        event_type="cache_hit",
        image_hash=content_hash,
        dominant_category=cached["dominant_category"],
        metrics=metrics,
    )
    saved = database.insert_detection(
        image_hash=content_hash,
        filename=_sanitize_filename(filename),
        stored_image_path=stored_path,
        location=(location or "Zona Pesisir Tidak Bernama").strip(),
        observed_at=(observed_at or _today_str())[:10],
        dominant_category=cached["dominant_category"],
        confidence_avg=cached["confidence_avg"],
        severity=cached["severity"],
        verification_status="Belum Diverifikasi",
        notes=notes.strip(),
        detections=cached["detections"],
        metrics=metrics,
    )
    return {"hit": True, "record": saved}


@app.post("/api/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    location: str = Form("Zona Pemantauan Pesisir"),
    observed_at: str = Form(""),
    resolution_mode: str = Form("balanced"),
    use_cache: bool = Form(True),
    save_to_db: bool = Form(True),
    original_size_bytes: Optional[int] = Form(None),
    original_width: Optional[int] = Form(None),
    original_height: Optional[int] = Form(None),
    client_preprocess_ms: Optional[float] = Form(None),
    original_hash: Optional[str] = Form(None),
    notes: str = Form(""),
) -> Dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Berkas citra kosong.")
    if len(raw_bytes) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Ukuran berkas melebihi batas 15 MB.")

    return _run_analysis_pipeline(
        raw_bytes=raw_bytes,
        filename=file.filename or "upload.png",
        location=location,
        observed_at=observed_at or _today_str(),
        resolution_mode=resolution_mode,
        use_cache=use_cache,
        save_to_db=save_to_db,
        original_size_bytes=original_size_bytes,
        original_width=original_width,
        original_height=original_height,
        client_preprocess_ms=client_preprocess_ms,
        original_hash=original_hash,
        notes=notes,
    )


@app.post("/api/analyze-sample")
def analyze_sample(
    sample_id: str = Form(...),
    location: Optional[str] = Form(None),
    observed_at: str = Form(""),
    resolution_mode: str = Form("balanced"),
    use_cache: bool = Form(True),
    save_to_db: bool = Form(True),
) -> Dict[str, Any]:
    sample = next((s for s in DEMO_SAMPLES if s["id"] == sample_id), None)
    if not sample:
        raise HTTPException(status_code=404, detail="Sampel tidak ditemukan.")
    sample_path = SAMPLES_DIR / sample["filename"]
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="File sampel belum tersedia di server.")

    raw_bytes = sample_path.read_bytes()
    return _run_analysis_pipeline(
        raw_bytes=raw_bytes,
        filename=sample["filename"],
        location=location or sample["location"],
        observed_at=observed_at or _today_str(),
        resolution_mode=resolution_mode,
        use_cache=use_cache,
        save_to_db=save_to_db,
        original_size_bytes=len(raw_bytes),
        original_width=None,
        original_height=None,
        client_preprocess_ms=0.0,
        original_hash=hashlib.sha256(raw_bytes).hexdigest(),
        notes=sample["description"],
        stored_path_override=f"/samples/{sample['filename']}",
    )


@app.get("/api/detections")
def get_detections(
    category: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    limit: int = Query(200, ge=1, le=1000),
) -> Dict[str, Any]:
    items = database.list_detections(
        category=category,
        severity=severity,
        status=status,
        search=search,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
    )
    return {"items": items, "count": len(items)}


@app.post("/api/detections/manual")
def create_manual_detection(payload: DetectionCreateManualIn) -> Dict[str, Any]:
    if payload.dominant_category not in POLLUTION_CLASSES:
        raise HTTPException(status_code=400, detail="Kategori polusi tidak valid.")
    if payload.severity not in SEVERITY_LEVELS:
        raise HTTPException(status_code=400, detail="Tingkat keparahan tidak valid.")
    if payload.verification_status not in VERIFICATION_STATUSES:
        raise HTTPException(status_code=400, detail="Status verifikasi tidak valid.")

    synthetic_hash = hashlib.sha256(
        f"manual:{payload.filename}:{payload.location}:{time.time()}".encode()
    ).hexdigest()
    metrics = compute_green_metrics(
        original_bytes=120_000,
        optimized_bytes=120_000,
        orig_w=640,
        orig_h=480,
        proc_w=320,
        proc_h=240,
        resolution_mode="balanced",
        preprocess_ms=0.0,
        inference_ms=0.0,
        cache_hit=False,
        model_name="Input Manual Petugas",
        model_size_mb=0.0,
        quantization="Manual",
    )
    return database.insert_detection(
        image_hash=synthetic_hash,
        filename=_sanitize_filename(payload.filename),
        stored_image_path=None,
        location=payload.location.strip(),
        observed_at=payload.observed_at[:10],
        dominant_category=payload.dominant_category,
        confidence_avg=payload.confidence_avg,
        severity=payload.severity,
        verification_status=payload.verification_status,
        notes=payload.notes.strip(),
        detections=[],
        metrics=metrics,
    )


@app.get("/api/detections/{record_id}")
def get_detection_detail(record_id: int) -> Dict[str, Any]:
    item = database.get_detection(record_id)
    if not item:
        raise HTTPException(status_code=404, detail="Data deteksi tidak ditemukan.")
    return item


@app.patch("/api/detections/{record_id}")
def patch_detection(record_id: int, payload: DetectionUpdateIn) -> Dict[str, Any]:
    if payload.dominant_category and payload.dominant_category not in POLLUTION_CLASSES:
        raise HTTPException(status_code=400, detail="Kategori polusi tidak valid.")
    if payload.severity and payload.severity not in SEVERITY_LEVELS:
        raise HTTPException(status_code=400, detail="Tingkat keparahan tidak valid.")
    if payload.verification_status and payload.verification_status not in VERIFICATION_STATUSES:
        raise HTTPException(status_code=400, detail="Status verifikasi tidak valid.")

    updated = database.update_detection(record_id, payload.model_dump(exclude_unset=True))
    if not updated:
        raise HTTPException(status_code=404, detail="Data deteksi tidak ditemukan.")
    return updated


@app.delete("/api/detections/{record_id}")
def remove_detection(record_id: int) -> Dict[str, Any]:
    deleted = database.delete_detection(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Data deteksi tidak ditemukan.")
    return {"deleted": True, "id": record_id}


@app.post("/api/cache/clear")
def clear_cache() -> Dict[str, Any]:
    removed = database.clear_inference_cache()
    return {"cleared_entries": removed}


@app.get("/api/analytics")
def get_analytics() -> Dict[str, Any]:
    return database.get_analytics_summary()


@app.get("/api/export/csv")
def export_csv(
    category: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
) -> StreamingResponse:
    items = database.list_detections(
        category=category,
        severity=severity,
        status=status,
        date_from=date_from,
        date_to=date_to,
        limit=1000,
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "ID",
            "Tanggal",
            "Lokasi",
            "Nama File",
            "Kategori Polusi",
            "Confidence (%)",
            "Jumlah Objek",
            "Tingkat Keparahan",
            "Status Verifikasi",
            "Cache Hit",
            "Latensi Inferensi (ms)",
            "Ukuran Asli (KB)",
            "Ukuran Teroptimasi (KB)",
            "Hemat Bandwidth (%)",
            "Energi Estimasi (mWh)",
            "CO2 Dihemat (mg)",
            "Catatan",
        ]
    )
    for item in items:
        m = item["metrics"]
        writer.writerow(
            [
                item["id"],
                item["observed_at"],
                item["location"],
                item["filename"],
                item["dominant_label"],
                round(item["confidence_avg"] * 100.0, 1),
                item["detection_count"],
                item["severity"],
                item["verification_status"],
                "Ya" if m.get("cache_hit") else "Tidak",
                m.get("inference_ms", 0),
                round(m.get("original_bytes", 0) / 1024.0, 1),
                round(m.get("optimized_bytes", 0) / 1024.0, 1),
                m.get("bandwidth_saved_pct", 0),
                m.get("estimated_energy_mwh", 0),
                m.get("co2_saved_mg", 0),
                item["notes"],
            ]
        )

    buf.seek(0)
    headers = {"Content-Disposition": 'attachment; filename="laporan_polusi_laut_aquagreen.csv"'}
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv; charset=utf-8", headers=headers)


@app.get("/api/export/json")
def export_json(
    category: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
) -> Response:
    items = database.list_detections(
        category=category,
        severity=severity,
        status=status,
        date_from=date_from,
        date_to=date_to,
        limit=1000,
    )
    summary = database.get_analytics_summary()
    payload = {
        "generated_at": datetime.now(WIB).isoformat(),
        "application": "AquaGreen AI — Green Marine Pollution Detection",
        "model": {
            "name": ai_engine.model_name,
            "quantization": ai_engine.quantization,
            "size_mb": ai_engine.model_size_mb,
        },
        "summary": summary,
        "records": items,
    }
    headers = {"Content-Disposition": 'attachment; filename="laporan_polusi_laut_aquagreen.json"'}
    return Response(
        content=json.dumps(payload, indent=2, ensure_ascii=False),
        media_type="application/json; charset=utf-8",
        headers=headers,
    )


@app.post("/api/green-chat")
def green_chat(payload: GreenChatRequest) -> Dict[str, Any]:
    return answer_sustainable_chat(
        message=payload.message,
        history=[{"role": h.role, "content": h.content} for h in payload.history],
        provider=payload.provider,
        model_id=payload.model_id,
        api_key=payload.api_key,
        ollama_url=payload.ollama_url or "http://127.0.0.1:11434",
    )
